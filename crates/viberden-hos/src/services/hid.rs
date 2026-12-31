//! Horizon OS `hid` pure Layer 1 service (`#![forbid(unsafe_code)]`).
//!
//! Implements:
//! - Authentic Switch Pro Controller (`NpadStyleTag::Fullkey`, Player 1 `entry_idx = 0`) and
//!   optional Handheld (`entry_idx = 8`) mirror in `NpadSharedMemoryFormat` (`0x9A00`), plus
//!   Switch HID Keyboard LIFO (`0x3800`, `KeyboardState` = `0x30` B).
//! - [`HidServer`] (`hid::IHidServer`): `CreateAppletResource` (0), device activation (`1`, `11`,
//!   `21`, `31`), stateful Npad configuration/query (`100..=104`, `106..=109`, `120..=124`, `128`,
//!   `129`), and vibration (`200..=206`).
//! - [`AppletResource`] (`hid::IAppletResource`): `GetSharedMemoryHandle` (0) returning a
//!   persistent service-owned `KSharedMemory` (`0x40000` bytes, `Perm_R` user).
//! - [`ActiveVibrationDeviceList`] (`hid::IActiveVibrationDeviceList`).

use std::collections::BTreeMap;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

use viberden_types::{ByteLen, KernelObjectHandle};

use crate::handle_table::ResolvedHandle;
use crate::ipc::{
    IpcContext, IpcRequest, IpcResponse, OutObject, ServiceCmdMeta, ServiceCmdStatus,
    ServiceHandler,
};
use crate::kernel_objects::KSharedMemory;
use crate::memory_types::MemoryPermission;
use crate::result::ResultCode;

/// Exact Horizon OS HID shared memory size (`0x40000` bytes = 256 KiB).
pub const HID_SHARED_MEMORY_SIZE: usize = 0x40000;
/// Byte offset of `TouchScreenSharedMemoryFormat` inside `SharedMemoryFormat` (`0x0400`).
pub const HID_TOUCH_SCREEN_SHM_OFFSET: usize = 0x0400;
/// Byte size of `Lifo<TouchScreenState, 17>` (`0x2C38` = `0x20` header + `17 * 0x298`).
pub const HID_TOUCH_SCREEN_LIFO_SIZE: usize = 0x2C38;
/// Byte size of `AtomicStorage<TouchScreenState>` (`0x298` = `8` outer seq + `0x290` state).
pub const HID_TOUCH_SCREEN_ATOMIC_STORAGE_SIZE: usize = 0x298;
/// Maximum simultaneous touch fingers per `TouchScreenState` (`16`).
pub const HID_TOUCH_MAX_FINGERS: usize = 16;
/// Byte size of a single `nn::hid::TouchState` (`0x28`).
pub const HID_TOUCH_STATE_SIZE: usize = 0x28;
/// Touch sensor width in pixels (`1280`).
pub const HID_TOUCH_SENSOR_WIDTH: u32 = 1280;
/// Touch sensor height in pixels (`720`).
pub const HID_TOUCH_SENSOR_HEIGHT: u32 = 720;
/// Byte offset of `KeyboardSharedMemoryFormat` inside `SharedMemoryFormat` (`0x3800`).
pub const HID_KEYBOARD_SHM_OFFSET: usize = 0x3800;
/// Byte size of `Lifo<KeyboardState, 17>` (`0x3D8` = `0x20` header + `17 * 0x38`).
pub const HID_KEYBOARD_LIFO_SIZE: usize = 0x3D8;
/// Byte size of `AtomicStorage<KeyboardState>` (`0x38` = `8` outer seq + `0x30` state).
pub const HID_KEYBOARD_ATOMIC_STORAGE_SIZE: usize = 0x38;
/// Byte offset of `NpadSharedMemoryFormat` inside `SharedMemoryFormat` (`0x9A00`).
pub const HID_NPAD_SHM_OFFSET: usize = 0x9A00;
/// Number of `NpadSharedMemoryEntry` slots (`10`: No1..No8, Handheld, Other).
pub const HID_NPAD_ENTRY_COUNT: usize = 10;
/// Number of player Npad slots (`Player1..=Player8`).
pub const HID_NPAD_PLAYER_SLOT_COUNT: usize = 8;
/// Byte stride of each `NpadSharedMemoryEntry` (`0x5000`).
pub const HID_NPAD_ENTRY_STRIDE: usize = 0x5000;
/// Byte offset of `assignment_mode` inside `NpadInternalState` (`0x04`).
pub const HID_NPAD_ASSIGNMENT_MODE_OFFSET: usize = 0x04;
/// Byte offset of `fullkey_color` (`NpadFullKeyColorState`) inside `NpadInternalState` (`0x08`).
pub const HID_NPAD_FULLKEY_COLOR_OFFSET: usize = 0x08;
/// Byte offset of `joycon_color` (`NpadJoyColorState`) inside `NpadInternalState` (`0x14`).
pub const HID_NPAD_JOYCON_COLOR_OFFSET: usize = 0x14;
/// Byte offset of `fullkey_lifo` inside `NpadInternalState` (`0x28`).
pub const HID_NPAD_FIRST_LIFO_OFFSET: usize = 0x28;
/// Number of generic `Lifo<NPadGenericState, 17>` rings per `NpadInternalState` (`7`).
pub const HID_NPAD_GENERIC_LIFO_COUNT: usize = 7;
/// Byte size of a single `Lifo<NPadGenericState, 17>` (`0x350` = `0x20` header + `17 * 0x30`).
pub const HID_NPAD_GENERIC_LIFO_SIZE: usize = 0x350;
/// Byte offset of `sixaxis_fullkey_lifo` inside `NpadInternalState` (`0x1758`).
pub const HID_NPAD_SIXAXIS_FIRST_LIFO_OFFSET: usize = 0x1758;
/// Number of `NpadSixAxisSensorLifo` rings per `NpadInternalState` (`6`: fullkey, handheld,
/// dual-left, dual-right, left, right).
pub const HID_NPAD_SIXAXIS_LIFO_COUNT: usize = 6;
/// Byte size of a single `Lifo<SixAxisSensorState, 17>` (`0x708` = `0x20` header + `17 * 0x68`).
pub const HID_NPAD_SIXAXIS_LIFO_SIZE: usize = 0x708;
/// Byte size of `AtomicStorage<SixAxisSensorState>` (`0x68` = `8` outer seq + `0x60` state).
pub const HID_NPAD_SIXAXIS_ATOMIC_STORAGE_SIZE: usize = 0x68;
/// Byte offset of `device_type` inside `NpadInternalState` (`0x4188`).
pub const HID_NPAD_DEVICE_TYPE_OFFSET: usize = 0x4188;
/// Byte offset of `system_properties` inside `NpadInternalState` (`0x4190`).
pub const HID_NPAD_SYSTEM_PROPERTIES_OFFSET: usize = 0x4190;
/// Byte offset of `battery_level_dual` inside `NpadInternalState` (`0x419C`).
pub const HID_NPAD_BATTERY_LEVEL_DUAL_OFFSET: usize = 0x419C;
/// Byte offset of `applet_footer_type` inside `NpadInternalState` (`0x41AC`).
pub const HID_NPAD_APPLET_FOOTER_TYPE_OFFSET: usize = 0x41AC;
/// Total ring buffer capacity of each HID LIFO (`17` entries).
pub const HID_LIFO_TOTAL_BUFFER_COUNT: i64 = 17;
/// Offset of `nn::hid::NpadCondition` (`0x10` bytes) inside HID shared memory.
pub const HID_NPAD_CONDITION_SHM_OFFSET: usize = 0x3_E200;
/// Byte size of `AtomicStorage<NPadGenericState>` (`0x30` = `8` outer seq + `0x28` state).
pub const HID_NPAD_ATOMIC_STORAGE_SIZE: usize = 0x30;
/// Entry index for Player 1 (`NpadIdType::Player1 = 0`).
pub const HID_NPAD_PLAYER1_ENTRY_IDX: usize = 0;
/// Entry index for Handheld (`NpadIdType::Handheld = 0x20` -> slot `8`).
pub const HID_NPAD_HANDHELD_ENTRY_IDX: usize = 8;
/// `NpadAttribute` bits: `IsConnected (1 << 0) | IsWired (1 << 1)`.
pub const HID_NPAD_ATTR_CONNECTED_WIRED: u32 = 0x03;
/// `NpadAttribute` bits for `Handheld`: all 6 bits (`IsConnected | IsWired | Left/Right Connected & Wired`).
pub const HID_NPAD_ATTR_HANDHELD: u32 = 0x3F;
/// `NpadAttribute` bits for `JoyDual`: `IsConnected | IsLeftConnected | IsRightConnected`.
pub const HID_NPAD_ATTR_JOY_DUAL: u32 = 0x15;
/// `NpadAttribute` bits for `JoyLeft`: `IsConnected | IsLeftConnected`.
pub const HID_NPAD_ATTR_JOY_LEFT: u32 = 0x05;
/// `NpadAttribute` bits for `JoyRight`: `IsConnected | IsRightConnected`.
pub const HID_NPAD_ATTR_JOY_RIGHT: u32 = 0x11;
/// `NpadBatteryLevel::Full` (`4`).
pub const HID_NPAD_BATTERY_FULL: u32 = 4;
/// Maximum absolute analog stick axis magnitude (`32767`).
pub const HID_NPAD_STICK_AXIS_MAX: i32 = 32_767;
/// Analog stick threshold (`16384`) for deriving digital `StickL*` / `StickR*` button bits.
pub const HID_NPAD_STICK_DIGITAL_THRESHOLD: i32 = 16_384;
/// Default Switch Pro Controller body RGBA color (`#323232FF`).
pub const HID_NPAD_PRO_BODY_COLOR: u32 = 0xFF32_3232;
/// Default Switch Pro Controller button RGBA color (`#E6E6E6FF`).
pub const HID_NPAD_PRO_BUTTON_COLOR: u32 = 0xFFE6_E6E6;
/// Authentic Nintendo Left Joy-Con Neon Blue body color (`#0AB9E6FF` in little-endian RGBA).
pub const HID_NPAD_JOYCON_LEFT_BODY_COLOR: u32 = 0xFFE6_B90A;
/// Authentic Nintendo Left Joy-Con Neon Blue button color (`#001E1EFF`).
pub const HID_NPAD_JOYCON_LEFT_BUTTON_COLOR: u32 = 0xFF1E_1E00;
/// Authentic Nintendo Right Joy-Con Neon Red body color (`#FF3C28FF` in little-endian RGBA).
pub const HID_NPAD_JOYCON_RIGHT_BODY_COLOR: u32 = 0xFF28_3CFF;
/// Authentic Nintendo Right Joy-Con Neon Red button color (`#1E0A0AFF`).
pub const HID_NPAD_JOYCON_RIGHT_BUTTON_COLOR: u32 = 0xFF0A_0A1E;

/// Horizon OS `nn::hid::NpadButton` bit masks (`hid_types.h`).
pub mod npad_button {
    /// A button (`1 << 0`).
    pub const A: u64 = 0x0000_0001;
    /// B button (`1 << 1`).
    pub const B: u64 = 0x0000_0002;
    /// X button (`1 << 2`).
    pub const X: u64 = 0x0000_0004;
    /// Y button (`1 << 3`).
    pub const Y: u64 = 0x0000_0008;
    /// Left stick click (`1 << 4`).
    pub const STICK_L: u64 = 0x0000_0010;
    /// Right stick click (`1 << 5`).
    pub const STICK_R: u64 = 0x0000_0020;
    /// L shoulder button (`1 << 6`).
    pub const L: u64 = 0x0000_0040;
    /// R shoulder button (`1 << 7`).
    pub const R: u64 = 0x0000_0080;
    /// ZL trigger button (`1 << 8`).
    pub const ZL: u64 = 0x0000_0100;
    /// ZR trigger button (`1 << 9`).
    pub const ZR: u64 = 0x0000_0200;
    /// Plus (`+`) button (`1 << 10`).
    pub const PLUS: u64 = 0x0000_0400;
    /// Minus (`-`) button (`1 << 11`).
    pub const MINUS: u64 = 0x0000_0800;
    /// D-Pad Left (`1 << 12`).
    pub const LEFT: u64 = 0x0000_1000;
    /// D-Pad Up (`1 << 13`).
    pub const UP: u64 = 0x0000_2000;
    /// D-Pad Right (`1 << 14`).
    pub const RIGHT: u64 = 0x0000_4000;
    /// D-Pad Down (`1 << 15`).
    pub const DOWN: u64 = 0x0000_8000;
    /// Left stick virtual Left (`1 << 16`).
    pub const STICK_L_LEFT: u64 = 0x0001_0000;
    /// Left stick virtual Up (`1 << 17`).
    pub const STICK_L_UP: u64 = 0x0002_0000;
    /// Left stick virtual Right (`1 << 18`).
    pub const STICK_L_RIGHT: u64 = 0x0004_0000;
    /// Left stick virtual Down (`1 << 19`).
    pub const STICK_L_DOWN: u64 = 0x0008_0000;
    /// Right stick virtual Left (`1 << 20`).
    pub const STICK_R_LEFT: u64 = 0x0010_0000;
    /// Right stick virtual Up (`1 << 21`).
    pub const STICK_R_UP: u64 = 0x0020_0000;
    /// Right stick virtual Right (`1 << 22`).
    pub const STICK_R_RIGHT: u64 = 0x0040_0000;
    /// Right stick virtual Down (`1 << 23`).
    pub const STICK_R_DOWN: u64 = 0x0080_0000;
    /// Left Joy-Con SL side shoulder button (`1 << 24`).
    pub const LEFT_SL: u64 = 0x0100_0000;
    /// Left Joy-Con SR side shoulder button (`1 << 25`).
    pub const LEFT_SR: u64 = 0x0200_0000;
    /// Right Joy-Con SL side shoulder button (`1 << 26`).
    pub const RIGHT_SL: u64 = 0x0400_0000;
    /// Right Joy-Con SR side shoulder button (`1 << 27`).
    pub const RIGHT_SR: u64 = 0x0800_0000;
    /// Alias for [`LEFT_SL`] (`1 << 24`).
    pub const SL: u64 = LEFT_SL;
    /// Alias for [`LEFT_SR`] (`1 << 25`).
    pub const SR: u64 = LEFT_SR;
}

/// Controller input sample written into Horizon OS `NPadGenericState` LIFO rings.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct HidInputSample {
    /// Physical `nn::hid::NpadButton` bitmask (bits `0..16`, plus any explicit extended bits).
    pub buttons: u64,
    /// Left analog stick X axis (clamped to `-32767..=32767`).
    pub left_x: i32,
    /// Left analog stick Y axis (clamped to `-32767..=32767`).
    pub left_y: i32,
    /// Right analog stick X axis (clamped to `-32767..=32767`).
    pub right_x: i32,
    /// Right analog stick Y axis (clamped to `-32767..=32767`).
    pub right_y: i32,
}

impl HidInputSample {
    /// Clamps all 4 analog stick axes to Horizon's valid `-32767..=32767` range.
    #[must_use]
    pub fn clamped_sticks(&self) -> (i32, i32, i32, i32) {
        (
            clamp_stick(self.left_x),
            clamp_stick(self.left_y),
            clamp_stick(self.right_x),
            clamp_stick(self.right_y),
        )
    }

    /// Returns `self.buttons` combined with digital stick pseudo-buttons (`StickL*`/`StickR*`)
    /// derived automatically at `±16384`.
    #[must_use]
    pub fn effective_buttons(&self) -> u64 {
        let (lx, ly, rx, ry) = self.clamped_sticks();
        let mut bits = self.buttons;
        if lx <= -HID_NPAD_STICK_DIGITAL_THRESHOLD {
            bits |= npad_button::STICK_L_LEFT;
        }
        if lx >= HID_NPAD_STICK_DIGITAL_THRESHOLD {
            bits |= npad_button::STICK_L_RIGHT;
        }
        if ly >= HID_NPAD_STICK_DIGITAL_THRESHOLD {
            bits |= npad_button::STICK_L_UP;
        }
        if ly <= -HID_NPAD_STICK_DIGITAL_THRESHOLD {
            bits |= npad_button::STICK_L_DOWN;
        }
        if rx <= -HID_NPAD_STICK_DIGITAL_THRESHOLD {
            bits |= npad_button::STICK_R_LEFT;
        }
        if rx >= HID_NPAD_STICK_DIGITAL_THRESHOLD {
            bits |= npad_button::STICK_R_RIGHT;
        }
        if ry >= HID_NPAD_STICK_DIGITAL_THRESHOLD {
            bits |= npad_button::STICK_R_UP;
        }
        if ry <= -HID_NPAD_STICK_DIGITAL_THRESHOLD {
            bits |= npad_button::STICK_R_DOWN;
        }
        bits
    }
}

/// Switch HID keyboard sample written into `KeyboardSharedMemoryFormat` (`0x3800`).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct HidKeyboardSample {
    /// Keyboard modifier bitmask (low 32 bits match `nn::hid::KeyboardModifier`).
    pub modifier: u64,
    /// 256-bit USB HID keycode bitset (`[u64; 4]`).
    pub keys: [u64; 4],
}

fn clamp_stick(v: i32) -> i32 {
    v.clamp(-HID_NPAD_STICK_AXIS_MAX, HID_NPAD_STICK_AXIS_MAX)
}

/// Horizon OS Npad controller style written into `NpadInternalState`.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, Hash, viberden_state::SaveState)]
pub enum HidNpadStyle {
    /// Pro Controller (`NpadStyleSet::Fullkey = 0x01`, ring 0).
    #[default]
    Fullkey,
    /// Handheld attached Joy-Cons (`NpadStyleSet::Handheld = 0x02`, ring 1).
    Handheld,
    /// Dual Joy-Con pair (`NpadStyleSet::JoyDual = 0x04`, ring 2).
    JoyDual,
    /// Single Left Joy-Con (`NpadStyleSet::JoyLeft = 0x08`, ring 3).
    JoyLeft,
    /// Single Right Joy-Con (`NpadStyleSet::JoyRight = 0x10`, ring 4).
    JoyRight,
    /// `GameCube` controller (`NpadStyleSet::Gc = 0x20`, `fullkey_lifo` ring 0).
    Gc,
}

impl HidNpadStyle {
    /// Returns the `nn::hid::NpadStyleSet` bitmask for this style.
    #[must_use]
    pub const fn style_bit(self) -> u32 {
        match self {
            Self::Fullkey => 0x01,
            Self::Handheld => 0x02,
            Self::JoyDual => 0x04,
            Self::JoyLeft => 0x08,
            Self::JoyRight => 0x10,
            Self::Gc => 0x20,
        }
    }

    /// Returns the generic `Lifo<NPadGenericState, 17>` ring index (`0..=4`) for this style.
    ///
    /// In Horizon OS, `GameCube` (`NpadStyleSet::Gc`) shares `fullkey_lifo` (index `0`); index `5`
    /// is reserved for `palma_lifo` (Poké Ball Plus).
    #[must_use]
    pub const fn lifo_index(self) -> usize {
        match self {
            Self::Fullkey | Self::Gc => 0,
            Self::Handheld => 1,
            Self::JoyDual => 2,
            Self::JoyLeft => 3,
            Self::JoyRight => 4,
        }
    }

    /// Returns the authentic Horizon OS `nn::hid::NpadAttribute` bitmask for this active style.
    #[must_use]
    pub const fn connection_attr(self) -> u32 {
        match self {
            Self::Fullkey | Self::Gc => HID_NPAD_ATTR_CONNECTED_WIRED,
            Self::Handheld => HID_NPAD_ATTR_HANDHELD,
            Self::JoyDual => HID_NPAD_ATTR_JOY_DUAL,
            Self::JoyLeft => HID_NPAD_ATTR_JOY_LEFT,
            Self::JoyRight => HID_NPAD_ATTR_JOY_RIGHT,
        }
    }

    /// Returns `true` for single Joy-Con styles (`JoyLeft` or `JoyRight`).
    #[must_use]
    pub const fn is_single_joycon(self) -> bool {
        matches!(self, Self::JoyLeft | Self::JoyRight)
    }

    /// Returns the `nn::hid::NpadStyleIndex` byte used in `SixAxisSensorHandle`.
    #[must_use]
    pub const fn npad_style_index(self) -> u8 {
        match self {
            Self::Fullkey => 3,
            Self::Handheld => 4,
            Self::JoyDual => 5,
            Self::JoyLeft => 6,
            Self::JoyRight => 7,
            Self::Gc => 8,
        }
    }
}

/// Rotates analog stick axes by 90 degrees when a single Joy-Con is held horizontally
/// (`NpadJoyHoldType::Horizontal`).
#[must_use]
pub fn rotate_stick_for_single_joycon(
    style: HidNpadStyle,
    horizontal: bool,
    axis_x: i32,
    axis_y: i32,
) -> (i32, i32) {
    let clamped_x = clamp_stick(axis_x);
    let clamped_y = clamp_stick(axis_y);
    if !horizontal {
        return (clamped_x, clamped_y);
    }
    match style {
        HidNpadStyle::JoyLeft => (clamp_stick(clamped_y.saturating_neg()), clamped_x),
        HidNpadStyle::JoyRight => (clamped_y, clamp_stick(clamped_x.saturating_neg())),
        HidNpadStyle::Fullkey
        | HidNpadStyle::Handheld
        | HidNpadStyle::JoyDual
        | HidNpadStyle::Gc => (clamped_x, clamped_y),
    }
}

/// Encodes authentic Horizon OS `nn::hid::SixAxisSensorHandle` words for `(npad_id, style)`.
///
/// - `Fullkey`, `Handheld`, `JoyLeft`, `JoyRight`: 1 sensor handle.
/// - `JoyDual`: 2 sensor handles (Left = `device_index 0`, Right = `device_index 1`).
/// - `Gc` or invalid `npad_id`: empty list.
#[must_use]
pub fn get_six_axis_sensor_handles(npad_id: u32, style: HidNpadStyle) -> Vec<u32> {
    if !is_valid_npad_id_type(npad_id) {
        return Vec::new();
    }
    let Ok(id_byte) = u8::try_from(npad_id) else {
        return Vec::new();
    };
    let style_idx = style.npad_style_index();
    let pack = |dev_idx: u8| -> u32 { u32::from_le_bytes([style_idx, id_byte, dev_idx, 0]) };
    match style {
        HidNpadStyle::Fullkey | HidNpadStyle::Handheld | HidNpadStyle::JoyLeft => vec![pack(0)],
        HidNpadStyle::JoyRight => vec![pack(1)],
        HidNpadStyle::JoyDual => vec![pack(0), pack(1)],
        HidNpadStyle::Gc => Vec::new(),
    }
}

/// Single finger contact written into `TouchScreenSharedMemoryFormat` (`0x0400`).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct HidTouchPoint {
    /// Touch contact finger identifier.
    pub finger_id: u32,
    /// Horizontal touch coordinate in pixels (clamped to `0..=1280`).
    pub x: u32,
    /// Vertical touch coordinate in pixels (clamped to `0..=720`).
    pub y: u32,
    /// Horizontal contact diameter in pixels.
    pub diameter_x: u32,
    /// Vertical contact diameter in pixels.
    pub diameter_y: u32,
    /// Contact rotation angle in degrees.
    pub rotation_angle: i32,
    /// Touch attribute bitmask (`1 = start`, `2 = end`).
    pub attribute: u32,
}

/// Per-player Npad slot publication status and active style.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct HidNpadSlotConfig {
    /// Whether this player slot is currently enabled for HID shared-memory publication.
    pub enabled: bool,
    /// Active Horizon OS controller style for this player slot.
    pub style: HidNpadStyle,
}

impl Default for HidNpadSlotConfig {
    fn default() -> Self {
        Self {
            enabled: false,
            style: HidNpadStyle::Fullkey,
        }
    }
}

/// Pure Layer 1 snapshot of which Npad entries are currently enabled for HID shared-memory
/// publication, tagged with the monotonic [`HidSharedState`] commit generation.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct HidNpadPublicationConfig {
    /// Monotonic generation bumped strictly on committed Npad config/activation mutations.
    pub generation: u64,
    /// Whether Player 1 (`NpadIdType::Player1 = 0`, `entry_idx = 0`) publication is enabled.
    pub player1_fullkey_enabled: bool,
    /// Whether Handheld (`NpadIdType::Handheld = 0x20`, `entry_idx = 8`) publication is enabled:
    /// never together with Player 1, which is the same controller.
    pub handheld_enabled: bool,
    /// Per-player publication configs for `Player1..=Player8` (`entry_idx = 0..8`).
    pub players: [HidNpadSlotConfig; HID_NPAD_PLAYER_SLOT_COUNT],
    /// Whether `NpadJoyHoldType::Horizontal` is active (rotates single Joy-Con sticks).
    pub joy_hold_horizontal: bool,
}

impl Default for HidNpadPublicationConfig {
    fn default() -> Self {
        let mut players = [HidNpadSlotConfig::default(); HID_NPAD_PLAYER_SLOT_COUNT];
        players[0] = HidNpadSlotConfig {
            enabled: true,
            style: HidNpadStyle::Fullkey,
        };
        Self {
            generation: 0,
            player1_fullkey_enabled: true,
            handheld_enabled: false,
            players,
            joy_hold_horizontal: false,
        }
    }
}

/// Byte range `[offset, offset + len)` inside the `0x40000`-byte HID shared memory image.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct HidShmDirtyRange {
    /// Byte offset from the start of HID shared memory.
    pub offset: usize,
    /// Byte length of the dirty region.
    pub len: usize,
}

/// Byte range of `KeyboardSharedMemoryFormat` (`0x3800`, `0x3D8` bytes) inside HID shared memory.
pub const HID_KEYBOARD_SHM_RANGE: HidShmDirtyRange = HidShmDirtyRange {
    offset: HID_KEYBOARD_SHM_OFFSET,
    len: HID_KEYBOARD_LIFO_SIZE,
};

impl HidNpadPublicationConfig {
    /// Returns the byte offset and length of the active generic LIFO ring inside HID shared memory
    /// for `entry_idx` under `self`, or `None` if that entry is disabled or out of bounds.
    #[must_use]
    pub fn active_lifo_range(self, entry_idx: usize) -> Option<HidShmDirtyRange> {
        let style = self.effective_slot(entry_idx)?;
        let entry_base =
            HID_NPAD_SHM_OFFSET.checked_add(entry_idx.checked_mul(HID_NPAD_ENTRY_STRIDE)?)?;
        let offset = entry_base
            .checked_add(HID_NPAD_FIRST_LIFO_OFFSET)?
            .checked_add(style.lifo_index().checked_mul(HID_NPAD_GENERIC_LIFO_SIZE)?)?;
        let end = offset.checked_add(HID_NPAD_GENERIC_LIFO_SIZE)?;
        (end <= HID_SHARED_MEMORY_SIZE).then_some(HidShmDirtyRange {
            offset,
            len: HID_NPAD_GENERIC_LIFO_SIZE,
        })
    }

    fn effective_slot(self, entry_idx: usize) -> Option<HidNpadStyle> {
        match entry_idx {
            0 => {
                if self.player1_fullkey_enabled && self.players[0].enabled {
                    Some(self.players[0].style)
                } else {
                    None
                }
            }
            1..=7 => self
                .players
                .get(entry_idx)
                .filter(|slot| slot.enabled)
                .map(|slot| slot.style),
            HID_NPAD_HANDHELD_ENTRY_IDX => {
                if self.handheld_enabled {
                    Some(HidNpadStyle::Handheld)
                } else {
                    None
                }
            }
            _ => None,
        }
    }
}

/// Allocates and initializes a deterministic `0x40000`-byte Horizon OS HID shared memory image
/// with authentic Switch Pro Controller metadata on Player 1 (`entry_idx = 0`) and an initialized
/// Switch Keyboard LIFO at `0x3800`.
#[must_use]
pub fn encode_hid_shared_memory() -> Vec<u8> {
    encode_hid_shared_memory_for_config(HidNpadPublicationConfig::default())
}

/// Allocates and initializes a deterministic `0x40000`-byte Horizon OS HID shared memory image
/// matching `cfg` (enabling only the Player 1 / Handheld entries permitted by `cfg`).
#[must_use]
pub fn encode_hid_shared_memory_for_config(cfg: HidNpadPublicationConfig) -> Vec<u8> {
    let mut buf = vec![0u8; HID_SHARED_MEMORY_SIZE];
    init_hid_shared_memory_for_config(&mut buf, cfg);
    buf
}

/// Initializes an existing `0x40000`-byte HID shared memory buffer in place with valid Keyboard
/// (`0x3800`) and Npad (`0x9A00`) LIFO entries (`2` consecutive untorn states per ring).
pub fn init_hid_shared_memory(buf: &mut [u8]) {
    init_hid_shared_memory_for_config(buf, HidNpadPublicationConfig::default());
}

#[derive(Debug, Clone, Copy)]
struct NpadHeaderSpec {
    style_tag: u32,
    assignment_mode: u32,
    fk_color_attr: u32,
    fk_body_color: u32,
    fk_button_color: u32,
    joy_color_attr: u32,
    joy_left_body: u32,
    joy_left_button: u32,
    joy_right_body: u32,
    joy_right_button: u32,
    device_type: u32,
    sys_props: i64,
    battery: u32,
    footer: u8,
}

const fn npad_header_spec(style: Option<HidNpadStyle>, horizontal: bool) -> NpadHeaderSpec {
    match style {
        Some(HidNpadStyle::Fullkey) => NpadHeaderSpec {
            style_tag: 0x01,
            assignment_mode: 0,
            fk_color_attr: 0,
            fk_body_color: HID_NPAD_PRO_BODY_COLOR,
            fk_button_color: HID_NPAD_PRO_BUTTON_COLOR,
            joy_color_attr: 2,
            joy_left_body: 0,
            joy_left_button: 0,
            joy_right_body: 0,
            joy_right_button: 0,
            device_type: 0x01,
            sys_props: 0x09,
            battery: HID_NPAD_BATTERY_FULL,
            footer: 12, // SwitchProController
        },
        Some(HidNpadStyle::Handheld) => NpadHeaderSpec {
            style_tag: 0x02,
            assignment_mode: 0,
            fk_color_attr: 2,
            fk_body_color: 0,
            fk_button_color: 0,
            joy_color_attr: 0,
            joy_left_body: HID_NPAD_JOYCON_LEFT_BODY_COLOR,
            joy_left_button: HID_NPAD_JOYCON_LEFT_BUTTON_COLOR,
            joy_right_body: HID_NPAD_JOYCON_RIGHT_BODY_COLOR,
            joy_right_button: HID_NPAD_JOYCON_RIGHT_BUTTON_COLOR,
            device_type: 0x0C,
            sys_props: 0x09,
            battery: HID_NPAD_BATTERY_FULL,
            footer: 4, // HandheldJoyConLeftJoyConRight
        },
        Some(HidNpadStyle::JoyDual) => NpadHeaderSpec {
            style_tag: 0x04,
            assignment_mode: 0,
            fk_color_attr: 2,
            fk_body_color: 0,
            fk_button_color: 0,
            joy_color_attr: 0,
            joy_left_body: HID_NPAD_JOYCON_LEFT_BODY_COLOR,
            joy_left_button: HID_NPAD_JOYCON_LEFT_BUTTON_COLOR,
            joy_right_body: HID_NPAD_JOYCON_RIGHT_BODY_COLOR,
            joy_right_button: HID_NPAD_JOYCON_RIGHT_BUTTON_COLOR,
            device_type: 0x30,
            sys_props: 0x09,
            battery: HID_NPAD_BATTERY_FULL,
            footer: 5, // JoyDual
        },
        Some(HidNpadStyle::JoyLeft) => NpadHeaderSpec {
            style_tag: 0x08,
            assignment_mode: 1,
            fk_color_attr: 2,
            fk_body_color: 0,
            fk_button_color: 0,
            joy_color_attr: 0,
            joy_left_body: HID_NPAD_JOYCON_LEFT_BODY_COLOR,
            joy_left_button: HID_NPAD_JOYCON_LEFT_BUTTON_COLOR,
            joy_right_body: 0,
            joy_right_button: 0,
            device_type: 0x10,
            sys_props: if horizontal { 0x1012 } else { 0x0812 },
            battery: HID_NPAD_BATTERY_FULL,
            footer: if horizontal { 8 } else { 9 },
        },
        Some(HidNpadStyle::JoyRight) => NpadHeaderSpec {
            style_tag: 0x10,
            assignment_mode: 1,
            fk_color_attr: 2,
            fk_body_color: 0,
            fk_button_color: 0,
            joy_color_attr: 0,
            joy_left_body: 0,
            joy_left_button: 0,
            joy_right_body: HID_NPAD_JOYCON_RIGHT_BODY_COLOR,
            joy_right_button: HID_NPAD_JOYCON_RIGHT_BUTTON_COLOR,
            device_type: 0x20,
            sys_props: if horizontal { 0x1024 } else { 0x0824 },
            battery: HID_NPAD_BATTERY_FULL,
            footer: if horizontal { 10 } else { 11 },
        },
        Some(HidNpadStyle::Gc) => NpadHeaderSpec {
            style_tag: 0x20,
            assignment_mode: 0,
            fk_color_attr: 0,
            fk_body_color: HID_NPAD_PRO_BODY_COLOR,
            fk_button_color: HID_NPAD_PRO_BUTTON_COLOR,
            joy_color_attr: 2,
            joy_left_body: 0,
            joy_left_button: 0,
            joy_right_body: 0,
            joy_right_button: 0,
            device_type: 0x01,
            sys_props: 0x09,
            battery: HID_NPAD_BATTERY_FULL,
            footer: 13, // CompatibleProController
        },
        None => NpadHeaderSpec {
            style_tag: 0,
            assignment_mode: 0,
            fk_color_attr: 2,
            fk_body_color: 0,
            fk_button_color: 0,
            joy_color_attr: 2,
            joy_left_body: 0,
            joy_left_button: 0,
            joy_right_body: 0,
            joy_right_button: 0,
            device_type: 0,
            sys_props: 0,
            battery: 0,
            footer: 0,
        },
    }
}

fn write_npad_entry_header(
    buf: &mut [u8],
    entry_idx: usize,
    style: Option<HidNpadStyle>,
    horizontal: bool,
) {
    let Some(entry_base) =
        HID_NPAD_SHM_OFFSET.checked_add(entry_idx.saturating_mul(HID_NPAD_ENTRY_STRIDE))
    else {
        return;
    };
    let spec = npad_header_spec(style, horizontal);
    write_u32_le(buf, entry_base, spec.style_tag);
    write_u32_le(
        buf,
        entry_base.saturating_add(HID_NPAD_ASSIGNMENT_MODE_OFFSET),
        spec.assignment_mode,
    );
    write_u32_le(
        buf,
        entry_base.saturating_add(HID_NPAD_FULLKEY_COLOR_OFFSET),
        spec.fk_color_attr,
    );
    write_u32_le(
        buf,
        entry_base.saturating_add(HID_NPAD_FULLKEY_COLOR_OFFSET + 4),
        spec.fk_body_color,
    );
    write_u32_le(
        buf,
        entry_base.saturating_add(HID_NPAD_FULLKEY_COLOR_OFFSET + 8),
        spec.fk_button_color,
    );
    write_u32_le(
        buf,
        entry_base.saturating_add(HID_NPAD_JOYCON_COLOR_OFFSET),
        spec.joy_color_attr,
    );
    write_u32_le(
        buf,
        entry_base.saturating_add(HID_NPAD_JOYCON_COLOR_OFFSET + 4),
        spec.joy_left_body,
    );
    write_u32_le(
        buf,
        entry_base.saturating_add(HID_NPAD_JOYCON_COLOR_OFFSET + 8),
        spec.joy_left_button,
    );
    write_u32_le(
        buf,
        entry_base.saturating_add(HID_NPAD_JOYCON_COLOR_OFFSET + 12),
        spec.joy_right_body,
    );
    write_u32_le(
        buf,
        entry_base.saturating_add(HID_NPAD_JOYCON_COLOR_OFFSET + 16),
        spec.joy_right_button,
    );
    write_u32_le(
        buf,
        entry_base.saturating_add(HID_NPAD_DEVICE_TYPE_OFFSET),
        spec.device_type,
    );
    write_i64_le(
        buf,
        entry_base.saturating_add(HID_NPAD_SYSTEM_PROPERTIES_OFFSET),
        spec.sys_props,
    );
    write_u32_le(
        buf,
        entry_base.saturating_add(HID_NPAD_BATTERY_LEVEL_DUAL_OFFSET),
        spec.battery,
    );
    write_u32_le(
        buf,
        entry_base.saturating_add(HID_NPAD_BATTERY_LEVEL_DUAL_OFFSET + 4),
        spec.battery,
    );
    write_u32_le(
        buf,
        entry_base.saturating_add(HID_NPAD_BATTERY_LEVEL_DUAL_OFFSET + 8),
        spec.battery,
    );
    if let Some(slot) = buf.get_mut(entry_base.saturating_add(HID_NPAD_APPLET_FOOTER_TYPE_OFFSET)) {
        *slot = spec.footer;
    }
}

fn init_npad_sixaxis_lifos(buf: &mut [u8], entry_base: usize, connected: bool) {
    let attr = u32::from(connected);
    for ring_idx in 0..HID_NPAD_SIXAXIS_LIFO_COUNT {
        let lifo_base = entry_base
            .saturating_add(HID_NPAD_SIXAXIS_FIRST_LIFO_OFFSET)
            .saturating_add(ring_idx.saturating_mul(HID_NPAD_SIXAXIS_LIFO_SIZE));
        write_i64_le(buf, lifo_base, 0);
        write_i64_le(
            buf,
            lifo_base.saturating_add(0x08),
            HID_LIFO_TOTAL_BUFFER_COUNT,
        );
        write_i64_le(buf, lifo_base.saturating_add(0x10), 1);
        write_i64_le(buf, lifo_base.saturating_add(0x18), 2);

        for slot in 0..2_usize {
            let seq = i64::try_from(slot.saturating_add(1)).unwrap_or(1);
            let slot_base = lifo_base
                .saturating_add(0x20)
                .saturating_add(slot.saturating_mul(HID_NPAD_SIXAXIS_ATOMIC_STORAGE_SIZE));
            // AtomicStorage<SixAxisSensorState>: outer_seq (+0x00), delta_time (+0x08),
            // sampling_number (+0x10), accel (+0x18), gyro (+0x24), rotation (+0x30),
            // orientation 3x3 (+0x3C), attribute (+0x60).
            write_i64_le(buf, slot_base, seq.wrapping_shl(1));
            write_i64_le(buf, slot_base.saturating_add(0x08), 0);
            write_i64_le(buf, slot_base.saturating_add(0x10), seq);
            write_f32_le(buf, slot_base.saturating_add(0x18), 0.0);
            write_f32_le(buf, slot_base.saturating_add(0x1C), 0.0);
            write_f32_le(buf, slot_base.saturating_add(0x20), -1.0); // neutral gravity Z = -1g
            // Identity orientation matrix: row0=(1,0,0), row1=(0,1,0), row2=(0,0,1)
            write_f32_le(buf, slot_base.saturating_add(0x3C), 1.0);
            write_f32_le(buf, slot_base.saturating_add(0x4C), 1.0);
            write_f32_le(buf, slot_base.saturating_add(0x5C), 1.0);
            write_u32_le(buf, slot_base.saturating_add(0x60), attr);
        }
    }
}

fn init_touch_screen_shared_memory(buf: &mut [u8]) {
    let base = HID_TOUCH_SCREEN_SHM_OFFSET;
    write_i64_le(buf, base, 0);
    write_i64_le(buf, base.saturating_add(0x08), HID_LIFO_TOTAL_BUFFER_COUNT);
    write_i64_le(buf, base.saturating_add(0x10), 1);
    write_i64_le(buf, base.saturating_add(0x18), 2);
    for slot in 0..2_usize {
        let seq = i64::try_from(slot.saturating_add(1)).unwrap_or(1);
        let slot_base = base
            .saturating_add(0x20)
            .saturating_add(slot.saturating_mul(HID_TOUCH_SCREEN_ATOMIC_STORAGE_SIZE));
        write_i64_le(buf, slot_base, seq.wrapping_shl(1));
        write_i64_le(buf, slot_base.saturating_add(0x08), seq);
        write_i32_le(buf, slot_base.saturating_add(0x10), 0); // entry_count = 0
    }
}

fn push_npad_sixaxis_connected(buf: &mut [u8], entry_idx: usize, connected: bool) {
    let Some(entry_base) =
        HID_NPAD_SHM_OFFSET.checked_add(entry_idx.saturating_mul(HID_NPAD_ENTRY_STRIDE))
    else {
        return;
    };
    let attr = u32::from(connected);
    for ring_idx in 0..HID_NPAD_SIXAXIS_LIFO_COUNT {
        let lifo_base = entry_base
            .saturating_add(HID_NPAD_SIXAXIS_FIRST_LIFO_OFFSET)
            .saturating_add(ring_idx.saturating_mul(HID_NPAD_SIXAXIS_LIFO_SIZE));
        let prev_tail = read_i64_le(buf, lifo_base.saturating_add(0x10)).unwrap_or(0);
        let prev_count = read_i64_le(buf, lifo_base.saturating_add(0x18)).unwrap_or(0);
        let prev_slot_idx =
            usize::try_from(prev_tail.rem_euclid(HID_LIFO_TOTAL_BUFFER_COUNT)).unwrap_or(0);
        let prev_slot_base = lifo_base
            .saturating_add(0x20)
            .saturating_add(prev_slot_idx.saturating_mul(HID_NPAD_SIXAXIS_ATOMIC_STORAGE_SIZE));
        let prev_seq = read_i64_le(buf, prev_slot_base.saturating_add(0x10)).unwrap_or(0);
        let next_seq = prev_seq.saturating_add(1);
        let next_tail = prev_tail
            .saturating_add(1)
            .rem_euclid(HID_LIFO_TOTAL_BUFFER_COUNT);
        let next_count = prev_count
            .saturating_add(1)
            .min(HID_LIFO_TOTAL_BUFFER_COUNT);
        let next_slot_idx = usize::try_from(next_tail).unwrap_or(0);
        let slot_base = lifo_base
            .saturating_add(0x20)
            .saturating_add(next_slot_idx.saturating_mul(HID_NPAD_SIXAXIS_ATOMIC_STORAGE_SIZE));
        write_i64_le(buf, slot_base, next_seq.wrapping_shl(1));
        write_i64_le(buf, slot_base.saturating_add(0x08), 0);
        write_i64_le(buf, slot_base.saturating_add(0x10), next_seq);
        write_f32_le(buf, slot_base.saturating_add(0x18), 0.0);
        write_f32_le(buf, slot_base.saturating_add(0x1C), 0.0);
        write_f32_le(buf, slot_base.saturating_add(0x20), -1.0);
        write_f32_le(buf, slot_base.saturating_add(0x3C), 1.0);
        write_f32_le(buf, slot_base.saturating_add(0x4C), 1.0);
        write_f32_le(buf, slot_base.saturating_add(0x5C), 1.0);
        write_u32_le(buf, slot_base.saturating_add(0x60), attr);
        write_i64_le(buf, lifo_base.saturating_add(0x10), next_tail);
        write_i64_le(buf, lifo_base.saturating_add(0x18), next_count);
    }
}

/// Writes `nn::hid::NpadCondition`: `{ reserved, is_initialized, hold_type, is_valid }`.
///
/// Newer SDKs answer `GetNpadJoyHoldType` from this block instead of `IHidServer` command 121, and
/// abort the game with `202-710` while `is_valid` is not `1`.
fn write_npad_condition(buf: &mut [u8], horizontal: bool) {
    for (field_offset, value) in [(0x0, 0), (0x4, 1), (0x8, u32::from(horizontal)), (0xC, 1)] {
        write_u32_le(
            buf,
            HID_NPAD_CONDITION_SHM_OFFSET.saturating_add(field_offset),
            value,
        );
    }
}

fn init_hid_shared_memory_for_config(buf: &mut [u8], cfg: HidNpadPublicationConfig) {
    init_touch_screen_shared_memory(buf);
    init_keyboard_shared_memory(buf);
    write_npad_condition(buf, cfg.joy_hold_horizontal);
    for entry_idx in 0..HID_NPAD_ENTRY_COUNT {
        let Some(entry_base) =
            HID_NPAD_SHM_OFFSET.checked_add(entry_idx.saturating_mul(HID_NPAD_ENTRY_STRIDE))
        else {
            continue;
        };
        let active_style = cfg.effective_slot(entry_idx);
        write_npad_entry_header(buf, entry_idx, active_style, cfg.joy_hold_horizontal);

        for lifo_idx in 0..HID_NPAD_GENERIC_LIFO_COUNT {
            let slot_attr = match active_style {
                Some(style) if style.lifo_index() == lifo_idx => style.connection_attr(),
                _ => 0,
            };
            let lifo_base = entry_base
                .saturating_add(HID_NPAD_FIRST_LIFO_OFFSET)
                .saturating_add(lifo_idx.saturating_mul(HID_NPAD_GENERIC_LIFO_SIZE));
            write_i64_le(buf, lifo_base, 0);
            write_i64_le(
                buf,
                lifo_base.saturating_add(0x08),
                HID_LIFO_TOTAL_BUFFER_COUNT,
            );
            write_i64_le(buf, lifo_base.saturating_add(0x10), 1);
            write_i64_le(buf, lifo_base.saturating_add(0x18), 2);

            for slot in 0..2_usize {
                let seq = i64::try_from(slot.saturating_add(1)).unwrap_or(1);
                let slot_base = lifo_base
                    .saturating_add(0x20)
                    .saturating_add(slot.saturating_mul(HID_NPAD_ATOMIC_STORAGE_SIZE));
                write_i64_le(buf, slot_base, seq.wrapping_shl(1));
                write_i64_le(buf, slot_base.saturating_add(0x08), seq);
                write_u32_le(buf, slot_base.saturating_add(0x28), slot_attr);
            }
        }
        init_npad_sixaxis_lifos(
            buf,
            entry_base,
            active_style.is_some_and(|s| s != HidNpadStyle::Gc),
        );
    }
}

/// Applies a deterministic HID Npad config transition (`prev_cfg -> next_cfg`) and/or live sample
/// update to `buf`, returning `true` if any byte in `buf` was updated.
///
/// Supports all 8 player slots (`0..8`) plus `Handheld` (`8`) and all 6 controller styles
/// (`Fullkey`, `Handheld`, `JoyDual`, `JoyLeft`, `JoyRight`, `Gc`), applying horizontal stick
/// rotation for single Joy-Cons when `next_cfg.joy_hold_horizontal` is active.
pub fn apply_hid_npad_publication(
    buf: &mut [u8],
    prev_cfg: HidNpadPublicationConfig,
    next_cfg: HidNpadPublicationConfig,
    sample: Option<HidInputSample>,
    sample_changed: bool,
) -> bool {
    if buf.len() < HID_SHARED_MEMORY_SIZE {
        return false;
    }
    let eff = sample.unwrap_or_default();
    let hold_changed = prev_cfg.joy_hold_horizontal != next_cfg.joy_hold_horizontal;
    let mut mutated = false;
    if hold_changed {
        write_npad_condition(buf, next_cfg.joy_hold_horizontal);
        mutated = true;
    }
    for entry_idx in 0..=HID_NPAD_HANDHELD_ENTRY_IDX {
        let prev_style = prev_cfg.effective_slot(entry_idx);
        let next_style = next_cfg.effective_slot(entry_idx);
        let prev_sixaxis = prev_style.is_some_and(|s| s != HidNpadStyle::Gc);
        let next_sixaxis = next_style.is_some_and(|s| s != HidNpadStyle::Gc);
        if prev_sixaxis != next_sixaxis {
            push_npad_sixaxis_connected(buf, entry_idx, next_sixaxis);
            mutated = true;
        }
        match (prev_style, next_style) {
            (Some(_), None) => {
                write_npad_entry_header(buf, entry_idx, None, next_cfg.joy_hold_horizontal);
                for lifo_idx in 0..HID_NPAD_GENERIC_LIFO_COUNT {
                    push_npad_entry_lifo_with_attr(buf, entry_idx, lifo_idx, 0, 0, 0, 0, 0, 0);
                }
                mutated = true;
            }
            (None, Some(style)) => {
                let is_primary_target = entry_idx == HID_NPAD_PLAYER1_ENTRY_IDX
                    || entry_idx == HID_NPAD_HANDHELD_ENTRY_IDX;
                let slot_sample = if is_primary_target {
                    eff
                } else {
                    HidInputSample::default()
                };
                write_npad_entry_header(buf, entry_idx, Some(style), next_cfg.joy_hold_horizontal);
                push_style_sample_to_entry(
                    buf,
                    entry_idx,
                    style,
                    slot_sample,
                    next_cfg.joy_hold_horizontal,
                    true,
                );
                mutated = true;
            }
            (Some(old_style), Some(new_style)) => {
                let style_or_hold_changed =
                    old_style != new_style || (hold_changed && new_style.is_single_joycon());
                if style_or_hold_changed {
                    write_npad_entry_header(
                        buf,
                        entry_idx,
                        Some(new_style),
                        next_cfg.joy_hold_horizontal,
                    );
                }
                let is_primary_target = entry_idx == HID_NPAD_PLAYER1_ENTRY_IDX
                    || entry_idx == HID_NPAD_HANDHELD_ENTRY_IDX;
                if style_or_hold_changed {
                    let slot_sample = if is_primary_target {
                        eff
                    } else {
                        HidInputSample::default()
                    };
                    push_style_sample_to_entry(
                        buf,
                        entry_idx,
                        new_style,
                        slot_sample,
                        next_cfg.joy_hold_horizontal,
                        true,
                    );
                    mutated = true;
                } else if sample_changed && is_primary_target {
                    push_style_sample_to_entry(
                        buf,
                        entry_idx,
                        new_style,
                        eff,
                        next_cfg.joy_hold_horizontal,
                        false,
                    );
                    mutated = true;
                }
            }
            (None, None) => {}
        }
    }
    mutated
}

/// Applies a sample-only Npad update (without config changes) into `buf` and returns up to two
/// dirty generic-LIFO byte ranges (`Player1` and/or `Handheld`) modified in `buf`.
///
/// The modified bytes are strictly confined to the returned [`HidShmDirtyRange`] slices and match
/// [`apply_hid_npad_publication`] with `prev_cfg == next_cfg` byte for byte.
#[must_use]
pub fn apply_hid_npad_sample_dirty_ranges(
    buf: &mut [u8],
    cfg: HidNpadPublicationConfig,
    sample: HidInputSample,
) -> ([Option<HidShmDirtyRange>; 2], bool) {
    if buf.len() < HID_SHARED_MEMORY_SIZE {
        return ([None, None], false);
    }
    let mut ranges = [None, None];
    let mut mutated = false;
    for (slot_idx, entry_idx) in [HID_NPAD_PLAYER1_ENTRY_IDX, HID_NPAD_HANDHELD_ENTRY_IDX]
        .into_iter()
        .enumerate()
    {
        if let Some(style) = cfg.effective_slot(entry_idx) {
            push_style_sample_to_entry(
                buf,
                entry_idx,
                style,
                sample,
                cfg.joy_hold_horizontal,
                false,
            );
            if let Some(slot) = ranges.get_mut(slot_idx) {
                *slot = cfg.active_lifo_range(entry_idx);
            }
            mutated = true;
        }
    }
    (ranges, mutated)
}

fn push_style_sample_to_entry(
    buf: &mut [u8],
    entry_idx: usize,
    style: HidNpadStyle,
    sample: HidInputSample,
    horizontal: bool,
    neutralize_other_rings: bool,
) {
    let primary_lifo = style.lifo_index();
    let conn_attr = style.connection_attr();
    let (horiz_l, vert_l, horiz_r, vert_r) = sample.clamped_sticks();
    let (lx, ly, rx, ry) = match style {
        HidNpadStyle::JoyLeft => {
            let (rot_x, rot_y) = rotate_stick_for_single_joycon(style, horizontal, horiz_l, vert_l);
            (rot_x, rot_y, 0, 0)
        }
        HidNpadStyle::JoyRight => {
            let (src_x, src_y) = if horiz_r != 0 || vert_r != 0 {
                (horiz_r, vert_r)
            } else {
                (horiz_l, vert_l)
            };
            let (rot_x, rot_y) = rotate_stick_for_single_joycon(style, horizontal, src_x, src_y);
            (0, 0, rot_x, rot_y)
        }
        HidNpadStyle::Fullkey
        | HidNpadStyle::Handheld
        | HidNpadStyle::JoyDual
        | HidNpadStyle::Gc => (horiz_l, vert_l, horiz_r, vert_r),
    };
    let eff_sample = HidInputSample {
        buttons: sample.buttons,
        left_x: lx,
        left_y: ly,
        right_x: rx,
        right_y: ry,
    };
    let buttons = eff_sample.effective_buttons();
    if neutralize_other_rings {
        for lifo_idx in 0..HID_NPAD_GENERIC_LIFO_COUNT {
            if lifo_idx == primary_lifo {
                push_npad_entry_lifo_with_attr(
                    buf, entry_idx, lifo_idx, buttons, lx, ly, rx, ry, conn_attr,
                );
            } else {
                push_npad_entry_lifo_with_attr(buf, entry_idx, lifo_idx, 0, 0, 0, 0, 0, 0);
            }
        }
    } else {
        push_npad_entry_lifo_with_attr(
            buf,
            entry_idx,
            primary_lifo,
            buttons,
            lx,
            ly,
            rx,
            ry,
            conn_attr,
        );
    }
}

fn init_keyboard_shared_memory(buf: &mut [u8]) {
    let base = HID_KEYBOARD_SHM_OFFSET;
    write_i64_le(buf, base, 0);
    write_i64_le(buf, base.saturating_add(0x08), HID_LIFO_TOTAL_BUFFER_COUNT);
    write_i64_le(buf, base.saturating_add(0x10), 1);
    write_i64_le(buf, base.saturating_add(0x18), 2);
    for slot in 0..2_usize {
        let seq = i64::try_from(slot.saturating_add(1)).unwrap_or(1);
        let slot_base = base
            .saturating_add(0x20)
            .saturating_add(slot.saturating_mul(HID_KEYBOARD_ATOMIC_STORAGE_SIZE));
        write_i64_le(buf, slot_base, seq.wrapping_shl(1));
        write_i64_le(buf, slot_base.saturating_add(0x08), seq);
        // KeyboardAttribute::is_connected (bit 0) at +0x14 inside AtomicStorage (+0x0C in KeyboardState).
        write_u32_le(buf, slot_base.saturating_add(0x14), 1);
    }
}

/// Pushes a new controller sample into the Npad LIFO ring for `entry_idx` (`0..10`), optionally
/// mirroring to `Handheld` (`entry_idx = 8`) so handheld-only titles/homebrews receive input too.
///
/// Returns `false` if `entry_idx >= HID_NPAD_ENTRY_COUNT` or `buf` is smaller than
/// `HID_SHARED_MEMORY_SIZE`.
pub fn push_hid_npad_sample(
    buf: &mut [u8],
    entry_idx: usize,
    sample: HidInputSample,
    mirror_handheld: bool,
) -> bool {
    if entry_idx >= HID_NPAD_ENTRY_COUNT || buf.len() < HID_SHARED_MEMORY_SIZE {
        return false;
    }
    let buttons = sample.effective_buttons();
    let (lx, ly, rx, ry) = sample.clamped_sticks();
    let (primary_lifo, attr) = if entry_idx == HID_NPAD_HANDHELD_ENTRY_IDX {
        (1, HID_NPAD_ATTR_HANDHELD)
    } else {
        (0, HID_NPAD_ATTR_CONNECTED_WIRED)
    };
    push_npad_entry_lifo_with_attr(buf, entry_idx, primary_lifo, buttons, lx, ly, rx, ry, attr);
    if mirror_handheld && entry_idx != HID_NPAD_HANDHELD_ENTRY_IDX {
        push_npad_entry_lifo_with_attr(
            buf,
            HID_NPAD_HANDHELD_ENTRY_IDX,
            1,
            buttons,
            lx,
            ly,
            rx,
            ry,
            HID_NPAD_ATTR_HANDHELD,
        );
    }
    true
}

#[expect(
    clippy::too_many_arguments,
    reason = "internal helper writing NPadGenericState fields directly into HID shared memory"
)]
fn push_npad_entry_lifo_with_attr(
    buf: &mut [u8],
    entry_idx: usize,
    lifo_idx: usize,
    buttons: u64,
    lx: i32,
    ly: i32,
    rx: i32,
    ry: i32,
    attributes: u32,
) {
    let entry_base =
        HID_NPAD_SHM_OFFSET.saturating_add(entry_idx.saturating_mul(HID_NPAD_ENTRY_STRIDE));
    let lifo_base = entry_base
        .saturating_add(HID_NPAD_FIRST_LIFO_OFFSET)
        .saturating_add(lifo_idx.saturating_mul(HID_NPAD_GENERIC_LIFO_SIZE));
    let prev_tail = read_i64_le(buf, lifo_base.saturating_add(0x10)).unwrap_or(0);
    let prev_count = read_i64_le(buf, lifo_base.saturating_add(0x18)).unwrap_or(0);
    let prev_slot_idx =
        usize::try_from(prev_tail.rem_euclid(HID_LIFO_TOTAL_BUFFER_COUNT)).unwrap_or(0);
    let prev_slot_base = lifo_base
        .saturating_add(0x20)
        .saturating_add(prev_slot_idx.saturating_mul(HID_NPAD_ATOMIC_STORAGE_SIZE));
    let prev_seq = read_i64_le(buf, prev_slot_base.saturating_add(0x08)).unwrap_or(0);
    let next_seq = prev_seq.saturating_add(1);
    let next_tail = prev_tail
        .saturating_add(1)
        .rem_euclid(HID_LIFO_TOTAL_BUFFER_COUNT);
    let next_count = prev_count
        .saturating_add(1)
        .min(HID_LIFO_TOTAL_BUFFER_COUNT);
    let next_slot_idx = usize::try_from(next_tail).unwrap_or(0);
    let slot_base = lifo_base
        .saturating_add(0x20)
        .saturating_add(next_slot_idx.saturating_mul(HID_NPAD_ATOMIC_STORAGE_SIZE));

    write_i64_le(buf, slot_base, next_seq.wrapping_shl(1));
    write_i64_le(buf, slot_base.saturating_add(0x08), next_seq);
    write_u64_le(buf, slot_base.saturating_add(0x10), buttons);
    write_i32_le(buf, slot_base.saturating_add(0x18), lx);
    write_i32_le(buf, slot_base.saturating_add(0x1C), ly);
    write_i32_le(buf, slot_base.saturating_add(0x20), rx);
    write_i32_le(buf, slot_base.saturating_add(0x24), ry);
    write_u32_le(buf, slot_base.saturating_add(0x28), attributes);
    write_i64_le(buf, lifo_base.saturating_add(0x10), next_tail);
    write_i64_le(buf, lifo_base.saturating_add(0x18), next_count);
}

/// Pushes a new Switch HID keyboard sample into `KeyboardSharedMemoryFormat` (`0x3800`).
///
/// Returns `false` if `buf` is too small to hold the keyboard LIFO.
pub fn push_hid_keyboard_sample(buf: &mut [u8], sample: HidKeyboardSample) -> bool {
    let min_len = HID_KEYBOARD_SHM_OFFSET.saturating_add(HID_KEYBOARD_LIFO_SIZE);
    if buf.len() < min_len {
        return false;
    }
    let lifo_base = HID_KEYBOARD_SHM_OFFSET;
    let prev_tail = read_i64_le(buf, lifo_base.saturating_add(0x10)).unwrap_or(0);
    let prev_count = read_i64_le(buf, lifo_base.saturating_add(0x18)).unwrap_or(0);
    let prev_slot_idx =
        usize::try_from(prev_tail.rem_euclid(HID_LIFO_TOTAL_BUFFER_COUNT)).unwrap_or(0);
    let prev_slot_base = lifo_base
        .saturating_add(0x20)
        .saturating_add(prev_slot_idx.saturating_mul(HID_KEYBOARD_ATOMIC_STORAGE_SIZE));
    let prev_seq = read_i64_le(buf, prev_slot_base.saturating_add(0x08)).unwrap_or(0);
    let next_seq = prev_seq.saturating_add(1);
    let next_tail = prev_tail
        .saturating_add(1)
        .rem_euclid(HID_LIFO_TOTAL_BUFFER_COUNT);
    let next_count = prev_count
        .saturating_add(1)
        .min(HID_LIFO_TOTAL_BUFFER_COUNT);
    let next_slot_idx = usize::try_from(next_tail).unwrap_or(0);
    let slot_base = lifo_base
        .saturating_add(0x20)
        .saturating_add(next_slot_idx.saturating_mul(HID_KEYBOARD_ATOMIC_STORAGE_SIZE));

    write_i64_le(buf, slot_base, next_seq.wrapping_shl(1));
    write_i64_le(buf, slot_base.saturating_add(0x08), next_seq);
    let modifier_lo = u32::try_from(sample.modifier & u64::from(u32::MAX)).unwrap_or(0);
    write_u32_le(buf, slot_base.saturating_add(0x10), modifier_lo);
    write_u32_le(buf, slot_base.saturating_add(0x14), 1); // is_connected
    for (idx, &word) in sample.keys.iter().enumerate() {
        write_u64_le(
            buf,
            slot_base
                .saturating_add(0x18)
                .saturating_add(idx.saturating_mul(8)),
            word,
        );
    }
    write_i64_le(buf, lifo_base.saturating_add(0x10), next_tail);
    write_i64_le(buf, lifo_base.saturating_add(0x18), next_count);
    true
}

/// Pushes a new controller sample into the exact style LIFO ring of `entry_idx` (`0..10`),
/// applying single Joy-Con horizontal stick rotation when `horizontal` is `true`.
pub fn push_hid_npad_sample_for_style(
    buf: &mut [u8],
    entry_idx: usize,
    style: HidNpadStyle,
    sample: HidInputSample,
    horizontal: bool,
) -> bool {
    if entry_idx >= HID_NPAD_ENTRY_COUNT || buf.len() < HID_SHARED_MEMORY_SIZE {
        return false;
    }
    push_style_sample_to_entry(buf, entry_idx, style, sample, horizontal, false);
    true
}

/// Pushes a new touch-screen frame into `TouchScreenSharedMemoryFormat` (`0x0400`).
///
/// Caps contacts at [`HID_TOUCH_MAX_FINGERS`] (`16`) and clamps coordinates to `1280x720`.
/// Returns `false` if `buf` is smaller than `HID_TOUCH_SCREEN_SHM_OFFSET + HID_TOUCH_SCREEN_LIFO_SIZE`.
pub fn push_touch_screen_sample(buf: &mut [u8], touches: &[HidTouchPoint]) -> bool {
    let min_len = HID_TOUCH_SCREEN_SHM_OFFSET.saturating_add(HID_TOUCH_SCREEN_LIFO_SIZE);
    if buf.len() < min_len {
        return false;
    }
    let lifo_base = HID_TOUCH_SCREEN_SHM_OFFSET;
    let prev_tail = read_i64_le(buf, lifo_base.saturating_add(0x10)).unwrap_or(0);
    let prev_count = read_i64_le(buf, lifo_base.saturating_add(0x18)).unwrap_or(0);
    let prev_slot_idx =
        usize::try_from(prev_tail.rem_euclid(HID_LIFO_TOTAL_BUFFER_COUNT)).unwrap_or(0);
    let prev_slot_base = lifo_base
        .saturating_add(0x20)
        .saturating_add(prev_slot_idx.saturating_mul(HID_TOUCH_SCREEN_ATOMIC_STORAGE_SIZE));
    let prev_seq = read_i64_le(buf, prev_slot_base.saturating_add(0x08)).unwrap_or(0);
    let next_seq = prev_seq.saturating_add(1);
    let next_tail = prev_tail
        .saturating_add(1)
        .rem_euclid(HID_LIFO_TOTAL_BUFFER_COUNT);
    let next_count = prev_count
        .saturating_add(1)
        .min(HID_LIFO_TOTAL_BUFFER_COUNT);
    let next_slot_idx = usize::try_from(next_tail).unwrap_or(0);
    let slot_base = lifo_base
        .saturating_add(0x20)
        .saturating_add(next_slot_idx.saturating_mul(HID_TOUCH_SCREEN_ATOMIC_STORAGE_SIZE));

    let count = touches.len().min(HID_TOUCH_MAX_FINGERS);
    write_i64_le(buf, slot_base, next_seq.wrapping_shl(1));
    write_i64_le(buf, slot_base.saturating_add(0x08), next_seq);
    write_i32_le(
        buf,
        slot_base.saturating_add(0x10),
        i32::try_from(count).unwrap_or(0),
    );
    // Clear all 16 TouchState slots before populating active touches.
    let states_base = slot_base.saturating_add(0x18);
    let states_end =
        states_base.saturating_add(HID_TOUCH_MAX_FINGERS.saturating_mul(HID_TOUCH_STATE_SIZE));
    if let Some(slice) = buf.get_mut(states_base..states_end) {
        slice.fill(0);
    }
    for (idx, pt) in touches.iter().take(HID_TOUCH_MAX_FINGERS).enumerate() {
        let off = states_base.saturating_add(idx.saturating_mul(HID_TOUCH_STATE_SIZE));
        write_u64_le(buf, off, 0); // delta_time
        write_u32_le(buf, off.saturating_add(0x08), pt.attribute);
        write_u32_le(buf, off.saturating_add(0x0C), pt.finger_id);
        write_u32_le(
            buf,
            off.saturating_add(0x10),
            pt.x.min(HID_TOUCH_SENSOR_WIDTH),
        );
        write_u32_le(
            buf,
            off.saturating_add(0x14),
            pt.y.min(HID_TOUCH_SENSOR_HEIGHT),
        );
        write_u32_le(buf, off.saturating_add(0x18), pt.diameter_x);
        write_u32_le(buf, off.saturating_add(0x1C), pt.diameter_y);
        write_i32_le(buf, off.saturating_add(0x20), pt.rotation_angle);
    }
    write_i64_le(buf, lifo_base.saturating_add(0x10), next_tail);
    write_i64_le(buf, lifo_base.saturating_add(0x18), next_count);
    true
}

fn write_f32_le(dst: &mut [u8], offset: usize, val: f32) {
    if let Some(end) = offset.checked_add(4)
        && let Some(slice) = dst.get_mut(offset..end)
    {
        slice.copy_from_slice(&val.to_le_bytes());
    }
}

fn write_i32_le(dst: &mut [u8], offset: usize, val: i32) {
    if let Some(end) = offset.checked_add(4)
        && let Some(slice) = dst.get_mut(offset..end)
    {
        slice.copy_from_slice(&val.to_le_bytes());
    }
}

fn write_u32_le(dst: &mut [u8], offset: usize, val: u32) {
    if let Some(end) = offset.checked_add(4)
        && let Some(slice) = dst.get_mut(offset..end)
    {
        slice.copy_from_slice(&val.to_le_bytes());
    }
}

fn write_u64_le(dst: &mut [u8], offset: usize, val: u64) {
    if let Some(end) = offset.checked_add(8)
        && let Some(slice) = dst.get_mut(offset..end)
    {
        slice.copy_from_slice(&val.to_le_bytes());
    }
}

fn write_i64_le(dst: &mut [u8], offset: usize, val: i64) {
    if let Some(end) = offset.checked_add(8)
        && let Some(slice) = dst.get_mut(offset..end)
    {
        slice.copy_from_slice(&val.to_le_bytes());
    }
}

fn read_i64_le(bytes: &[u8], offset: usize) -> Option<i64> {
    let end = offset.checked_add(8)?;
    let arr: [u8; 8] = bytes.get(offset..end)?.try_into().ok()?;
    Some(i64::from_le_bytes(arr))
}

/// Static command table for `hid::IHidServer`.
pub const HID_SERVER_COMMANDS: &[ServiceCmdMeta] = &[
    ServiceCmdMeta {
        cmd_id: 0,
        name: "CreateAppletResource",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 1,
        name: "ActivateDebugPad",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 11,
        name: "ActivateTouchScreen",
        status: ServiceCmdStatus::StubOk,
    },
    ServiceCmdMeta {
        cmd_id: 21,
        name: "ActivateMouse",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 31,
        name: "ActivateKeyboard",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 60,
        name: "ActivateSixAxisSensor",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 61,
        name: "DeactivateSixAxisSensor",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 62,
        name: "GetSixAxisSensorLifoHandle",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 63,
        name: "ActivateJoySixAxisSensor",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 64,
        name: "DeactivateJoySixAxisSensor",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 65,
        name: "GetJoySixAxisSensorLifoHandle",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 66,
        name: "StartSixAxisSensor",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 67,
        name: "StopSixAxisSensor",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 68,
        name: "IsSixAxisSensorFusionEnabled",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 69,
        name: "EnableSixAxisSensorFusion",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 70,
        name: "SetSixAxisSensorFusionParameters",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 71,
        name: "GetSixAxisSensorFusionParameters",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 72,
        name: "ResetSixAxisSensorFusionParameters",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 79,
        name: "SetGyroscopeZeroDriftMode",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 80,
        name: "GetGyroscopeZeroDriftMode",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 81,
        name: "ResetGyroscopeZeroDriftMode",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 82,
        name: "IsSixAxisSensorAtRest",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 83,
        name: "IsFirmwareUpdateAvailableForSixAxisSensor",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 84,
        name: "EnableSixAxisSensorUnalteredPassthrough",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 85,
        name: "IsSixAxisSensorUnalteredPassthroughEnabled",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 87,
        name: "LoadSixAxisSensorCalibrationParameter",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 88,
        name: "GetSixAxisSensorIcInformation",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 89,
        name: "ResetIsSixAxisSensorDeviceNewlyAssigned",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 91,
        name: "ActivateGesture",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 92,
        name: "SetGestureOutputRanges",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 100,
        name: "SetSupportedNpadStyleSet",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 101,
        name: "GetSupportedNpadStyleSet",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 102,
        name: "SetSupportedNpadIdType",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 103,
        name: "ActivateNpad",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 104,
        name: "DeactivateNpad",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 106,
        name: "AcquireNpadStyleSetUpdateEventHandle",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 107,
        name: "DisconnectNpad",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 108,
        name: "GetPlayerLedPattern",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 109,
        name: "ActivateNpadWithRevision",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 120,
        name: "SetNpadJoyHoldType",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 121,
        name: "GetNpadJoyHoldType",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 122,
        name: "SetNpadJoyAssignmentModeSingleByDefault",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 123,
        name: "SetNpadJoyAssignmentModeSingle",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 124,
        name: "SetNpadJoyAssignmentModeDual",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 125,
        name: "MergeSingleJoyAsDualJoy",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 126,
        name: "StartLrAssignmentMode",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 127,
        name: "StopLrAssignmentMode",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 128,
        name: "SetNpadHandheldActivationMode",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 129,
        name: "GetNpadHandheldActivationMode",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 130,
        name: "SwapNpadAssignment",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 131,
        name: "IsUnintendedHomeButtonInputProtectionEnabled",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 132,
        name: "EnableUnintendedHomeButtonInputProtection",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 133,
        name: "SetNpadJoyAssignmentModeSingleWithDestination",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 134,
        name: "SetNpadAnalogStickUseCenterClamp",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 135,
        name: "SetNpadCaptureButtonAssignment",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 136,
        name: "ClearNpadCaptureButtonAssignment",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 200,
        name: "GetVibrationDeviceInfo",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 201,
        name: "SendVibrationValue",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 202,
        name: "GetActualVibrationValue",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 203,
        name: "CreateActiveVibrationDeviceList",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 204,
        name: "PermitVibration",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 205,
        name: "IsVibrationPermitted",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 206,
        name: "SendVibrationValues",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 207,
        name: "SendVibrationGcErmCommand",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 208,
        name: "GetActualVibrationGcErmCommand",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 209,
        name: "BeginPermitVibrationSession",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 210,
        name: "EndPermitVibrationSession",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 211,
        name: "IsVibrationDeviceMounted",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 212,
        name: "SendVibrationValueInBool",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 300,
        name: "ActivateConsoleSixAxisSensor",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 301,
        name: "StartConsoleSixAxisSensor",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 302,
        name: "StopConsoleSixAxisSensor",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 303,
        name: "ActivateSevenSixAxisSensor",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 304,
        name: "StartSevenSixAxisSensor",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 305,
        name: "StopSevenSixAxisSensor",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 306,
        name: "InitializeSevenSixAxisSensor",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 307,
        name: "FinalizeSevenSixAxisSensor",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 310,
        name: "ResetSevenSixAxisSensorTimestamp",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 400,
        name: "IsUsbFullKeyControllerEnabled",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 522,
        name: "SetIsPalmaAllConnectable",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 523,
        name: "SetIsPalmaPairedConnectable",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 525,
        name: "SetPalmaBoostMode",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 527,
        name: "EnablePalmaBoostMode",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 1000,
        name: "SetNpadCommunicationMode",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 1001,
        name: "GetNpadCommunicationMode",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 1002,
        name: "SetTouchScreenConfiguration",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 1003,
        name: "IsFirmwareUpdateNeededForNotification",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 1004,
        name: "SetTouchScreenResolution",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 214,
        name: "SendNativeVibrationValues",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 3110,
        name: "RegisterJcmsMemory",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 3136,
        name: "SetNmouseButtonConfigJoyLeftJcms",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 3137,
        name: "SetNmouseButtonConfigJoyRightJcms",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 3138,
        name: "SetMergedNmouseSourceTypes",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 3139,
        name: "RegisterNativeInputMemory",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 3150,
        name: "SetMouseLibraryVersion",
        status: ServiceCmdStatus::Implemented,
    },
];

/// Static command table for `hid::IAppletResource`.
pub const HID_APPLET_RESOURCE_COMMANDS: &[ServiceCmdMeta] = &[ServiceCmdMeta {
    cmd_id: 0,
    name: "GetSharedMemoryHandle",
    status: ServiceCmdStatus::Implemented,
}];

/// Static command table for `hid::IActiveVibrationDeviceList`.
pub const HID_ACTIVE_VIBRATION_DEVICE_LIST_COMMANDS: &[ServiceCmdMeta] = &[ServiceCmdMeta {
    cmd_id: 0,
    name: "ActivateVibrationDevice",
    status: ServiceCmdStatus::Implemented,
}];

/// Maximum active vibration device handles tracked per `IActiveVibrationDeviceList` (`100`).
pub const MAX_ACTIVE_VIBRATION_DEVICES: usize = 100;
/// Maximum entries accepted by `IHidServer::SetSupportedNpadIdType` (`MaxSupportedNpadIdTypes = 10`).
pub const HID_MAX_SUPPORTED_NPAD_ID_TYPES: usize = 10;
/// Default Horizon OS supported `NpadIdType` list (`Player1..Player8`, `Other`, `Handheld`).
pub const HID_DEFAULT_SUPPORTED_NPAD_ID_TYPES: [u32; HID_MAX_SUPPORTED_NPAD_ID_TYPES] =
    [0, 1, 2, 3, 4, 5, 6, 7, 0x10, 0x20];
/// Horizon OS HID `ResultNpadDeviceIndexOutOfRange` (`module = 202, desc = 107`).
pub const HID_NPAD_DEVICE_INDEX_OUT_OF_RANGE: ResultCode = match ResultCode::from_parts(202, 107) {
    Some(rc) => rc,
    None => ResultCode::KERNEL_INVALID_ARGUMENT,
};
/// Horizon OS HID `ResultVibrationArraySizeMismatch` (`module = 202, desc = 123`).
pub const HID_VIBRATION_ARRAY_SIZE_MISMATCH: ResultCode = match ResultCode::from_parts(202, 123) {
    Some(rc) => rc,
    None => ResultCode::KERNEL_INVALID_ARGUMENT,
};
/// Horizon OS HID `ResultInvalidSixAxisFusionRange` (`module = 202, desc = 423`).
pub const HID_INVALID_SIXAXIS_FUSION_RANGE: ResultCode = match ResultCode::from_parts(202, 423) {
    Some(rc) => rc,
    None => ResultCode::KERNEL_INVALID_ARGUMENT,
};
/// Horizon OS HID `ResultInvalidNpadId` (`module = 202, desc = 709`).
pub const HID_INVALID_NPAD_ID: ResultCode = match ResultCode::from_parts(202, 709) {
    Some(rc) => rc,
    None => ResultCode::KERNEL_INVALID_ARGUMENT,
};
/// Horizon OS HID `ResultInvalidArraySize` (`module = 202, desc = 715`).
pub const HID_INVALID_ARRAY_SIZE: ResultCode = match ResultCode::from_parts(202, 715) {
    Some(rc) => rc,
    None => ResultCode::KERNEL_INVALID_ARGUMENT,
};

const fn is_valid_npad_id_type(npad_id: u32) -> bool {
    matches!(npad_id, 0..=7 | 0x10 | 0x20)
}

/// Horizon OS `nn::hid::VibrationValue` (`16` bytes: low/high band amplitude and frequency).
#[derive(Debug, Clone, Copy, PartialEq, viberden_state::SaveState)]
pub struct VibrationValue {
    pub amp_low: f32,
    pub freq_low: f32,
    pub amp_high: f32,
    pub freq_high: f32,
}

impl VibrationValue {
    /// Neutral resting `VibrationValue` (`0.0, 160.0, 0.0, 320.0`).
    pub const DEFAULT: Self = Self {
        amp_low: 0.0,
        freq_low: 160.0,
        amp_high: 0.0,
        freq_high: 320.0,
    };

    /// Decodes a 16-byte little-endian `VibrationValue` at `offset`.
    #[must_use]
    pub fn from_le_bytes(src: &[u8], offset: usize) -> Option<Self> {
        let end = offset.checked_add(16)?;
        let bytes = src.get(offset..end)?;
        let f = |off: usize| -> Option<f32> {
            let chunk: [u8; 4] = bytes.get(off..off.checked_add(4)?)?.try_into().ok()?;
            Some(f32::from_le_bytes(chunk))
        };
        Some(Self {
            amp_low: f(0)?,
            freq_low: f(4)?,
            amp_high: f(8)?,
            freq_high: f(12)?,
        })
    }

    /// Returns `true` when all four vibration parameters are finite IEEE-754 floats.
    #[must_use]
    pub const fn is_finite(self) -> bool {
        self.amp_low.is_finite()
            && self.freq_low.is_finite()
            && self.amp_high.is_finite()
            && self.freq_high.is_finite()
    }

    /// Encodes this `VibrationValue` into 16 little-endian bytes.
    #[must_use]
    pub fn to_le_bytes(self) -> [u8; 16] {
        let mut out = [0_u8; 16];
        out[0..4].copy_from_slice(&self.amp_low.to_le_bytes());
        out[4..8].copy_from_slice(&self.freq_low.to_le_bytes());
        out[8..12].copy_from_slice(&self.amp_high.to_le_bytes());
        out[12..16].copy_from_slice(&self.freq_high.to_le_bytes());
        out
    }
}

/// Default `SixAxis` sensor fusion parameter 1 (`0.03`).
pub const HID_SIXAXIS_DEFAULT_FUSION_PARAM1: f32 = 0.03;
/// Default `SixAxis` sensor fusion parameter 2 (`0.4`).
pub const HID_SIXAXIS_DEFAULT_FUSION_PARAM2: f32 = 0.4;
/// Maximum tracked `SixAxis` sensor handles per `IHidServer` session (`64`).
pub const MAX_SIXAXIS_SENSOR_HANDLES: usize = 64;

const SIXAXIS_FLAG_ACTIVATED: u8 = 1 << 0;
const SIXAXIS_FLAG_STARTED: u8 = 1 << 1;
const SIXAXIS_FLAG_FUSION_ENABLED: u8 = 1 << 2;
const SIXAXIS_FLAG_UNALTERED_PASSTHROUGH: u8 = 1 << 3;

#[derive(Debug, Clone, Copy, PartialEq, viberden_state::SaveState)]
struct SixAxisSensorSessionState {
    flags: u8,
    fusion_param1: f32,
    fusion_param2: f32,
    zero_drift_mode: u32,
}

impl SixAxisSensorSessionState {
    const fn has_flag(self, bit: u8) -> bool {
        (self.flags & bit) != 0
    }

    fn set_flag(&mut self, bit: u8, enabled: bool) {
        if enabled {
            self.flags |= bit;
        } else {
            self.flags &= !bit;
        }
    }
}

impl Default for SixAxisSensorSessionState {
    fn default() -> Self {
        Self {
            flags: SIXAXIS_FLAG_FUSION_ENABLED,
            fusion_param1: HID_SIXAXIS_DEFAULT_FUSION_PARAM1,
            fusion_param2: HID_SIXAXIS_DEFAULT_FUSION_PARAM2,
            zero_drift_mode: 1, // Standard
        }
    }
}

#[derive(Debug, viberden_state::SaveState)]
struct HidNpadConfigInner {
    supported_npad_style_set: u32,
    supported_npad_id_types: [u32; HID_MAX_SUPPORTED_NPAD_ID_TYPES],
    supported_npad_id_count: usize,
    npad_revision: u32,
    npad_joy_hold_type: u64,
    handheld_activation_mode: u64,
    communication_mode: u64,
    active_devices_mask: u8,
    npad_deactivated: bool,
    player_connected: [bool; HID_NPAD_PLAYER_SLOT_COUNT],
    player_styles: [HidNpadStyle; HID_NPAD_PLAYER_SLOT_COUNT],
    player_disconnected: [bool; HID_NPAD_PLAYER_SLOT_COUNT],
    handheld_disconnected: bool,
    unintended_home_protection: [bool; HID_NPAD_PLAYER_SLOT_COUNT],
    analog_stick_use_center_clamp: bool,
    capture_button_assignment: u64,
    native_input_memories: Vec<NativeInputMemoryRegistration>,
    /// Events of the open sessions that tell a controller changed.
    style_update_events: Vec<KernelObjectHandle>,
}

impl Default for HidNpadConfigInner {
    fn default() -> Self {
        let mut player_connected = [false; HID_NPAD_PLAYER_SLOT_COUNT];
        player_connected[0] = true;
        Self {
            supported_npad_style_set: 0x07, // Fullkey | Handheld | JoyDual
            supported_npad_id_types: HID_DEFAULT_SUPPORTED_NPAD_ID_TYPES,
            supported_npad_id_count: HID_MAX_SUPPORTED_NPAD_ID_TYPES,
            npad_revision: 0,
            npad_joy_hold_type: 0,       // Vertical
            handheld_activation_mode: 0, // Dual
            communication_mode: 3,       // Default (NpadCommunicationMode::Default)
            active_devices_mask: 0,
            npad_deactivated: false,
            player_connected,
            player_styles: [HidNpadStyle::Fullkey; HID_NPAD_PLAYER_SLOT_COUNT],
            player_disconnected: [false; HID_NPAD_PLAYER_SLOT_COUNT],
            handheld_disconnected: false,
            unintended_home_protection: [false; HID_NPAD_PLAYER_SLOT_COUNT],
            analog_stick_use_center_clamp: false,
            capture_button_assignment: 0,
            native_input_memories: Vec::new(),
            style_update_events: Vec::new(),
        }
    }
}

/// Per-session shared HID Npad configuration state owned by [`crate::services::ServiceSet`] and
/// shared across all `hid::IHidServer` sessions.
///
/// Exposes a lock-free [`Self::generation`] (`AtomicU64`, `Acquire`/`Release`) bumped strictly on
/// committed config/activation/deactivation mutations so the SHM publisher can skip locking on
/// idle quanta.
#[derive(Debug, viberden_state::SaveState)]
#[state(shared)]
pub struct HidSharedState {
    inner: Mutex<HidNpadConfigInner>,
    generation: AtomicU64,
    /// Npad buttons seen down since the cheat engine last looked.
    npad_pressed: AtomicU64,
}

impl Default for HidSharedState {
    fn default() -> Self {
        Self::new()
    }
}

impl HidSharedState {
    /// Creates a fresh per-session [`HidSharedState`] with default Pro Controller + Handheld
    /// Npad configuration and generation `0`.
    #[must_use]
    pub fn new() -> Self {
        Self {
            inner: Mutex::new(HidNpadConfigInner::default()),
            generation: AtomicU64::new(0),
            npad_pressed: AtomicU64::new(0),
        }
    }

    /// Accumulates the Npad buttons held in the current sample.
    pub fn record_npad_pressed(&self, buttons: u64) {
        if buttons != 0 {
            let _ = self.npad_pressed.fetch_or(buttons, Ordering::Relaxed);
        }
    }

    /// Returns and clears the buttons accumulated since the previous call.
    #[must_use]
    pub fn take_npad_pressed(&self) -> u64 {
        self.npad_pressed.swap(0, Ordering::Relaxed)
    }

    /// Events to signal when a controller changed outside of a `hid` session.
    pub(super) fn style_update_events(&self) -> Vec<KernelObjectHandle> {
        self.inner
            .lock()
            .map_or_else(|_| Vec::new(), |guard| guard.style_update_events.clone())
    }

    /// Lock-free read of the committed Npad configuration generation (`Ordering::Acquire`).
    #[must_use]
    pub fn generation(&self) -> u64 {
        self.generation.load(Ordering::Acquire)
    }

    /// Configures a player slot (`0..8`) connection state and controller style, bumping
    /// [`Self::generation`] if the slot changed. Returns `false` if `player_idx >= 8`.
    pub fn set_player_slot(&self, player_idx: usize, connected: bool, style: HidNpadStyle) -> bool {
        if player_idx >= HID_NPAD_PLAYER_SLOT_COUNT {
            return false;
        }
        let Ok(mut guard) = self.inner.lock() else {
            return false;
        };
        let Some(conn_slot) = guard.player_connected.get_mut(player_idx) else {
            return false;
        };
        let prev_conn = *conn_slot;
        *conn_slot = connected;
        let Some(style_slot) = guard.player_styles.get_mut(player_idx) else {
            return false;
        };
        let prev_style = *style_slot;
        *style_slot = style;
        if connected && let Some(disc) = guard.player_disconnected.get_mut(player_idx) {
            *disc = false;
        }
        if prev_conn != connected || prev_style != style {
            self.bump_generation();
        }
        true
    }

    /// Keeps up to `max` players whose controller is `usable`, disconnects the others, and connects
    /// players with the controller `offer` names until there are `min`. Returns who is connected.
    pub(super) fn connect_players(
        &self,
        usable: impl Fn(HidNpadStyle) -> bool,
        offer: impl Fn(usize) -> Option<HidNpadStyle>,
        min: usize,
        max: usize,
    ) -> Vec<usize> {
        let Ok(mut guard) = self.inner.lock() else {
            return Vec::new();
        };
        let inner = &mut *guard;
        let slots = || {
            inner
                .player_styles
                .iter()
                .zip(&inner.player_connected)
                .zip(&inner.player_disconnected)
                .map(|((&style, &connected), &disconnected)| {
                    (connected && !disconnected).then_some(style)
                })
        };
        let before: Vec<Option<HidNpadStyle>> = slots().collect();
        let mut free = max;
        let mut after: Vec<Option<HidNpadStyle>> = before
            .iter()
            .map(|&style| {
                let kept = style.filter(|&style| free > 0 && usable(style));
                free = free.saturating_sub(usize::from(kept.is_some()));
                kept
            })
            .collect();
        for index in 0..after.len() {
            if after.iter().flatten().count() >= min {
                break;
            }
            if let Some(slot) = after.get_mut(index)
                && slot.is_none()
            {
                *slot = offer(index);
            }
        }
        for (index, &style) in after.iter().enumerate() {
            if let Some(connected) = inner.player_connected.get_mut(index) {
                *connected = style.is_some();
            }
            if let Some(style) = style {
                if let Some(slot) = inner.player_styles.get_mut(index) {
                    *slot = style;
                }
                if let Some(slot) = inner.player_disconnected.get_mut(index) {
                    *slot = false;
                }
            }
        }
        if after != before {
            self.bump_generation();
        }
        after
            .iter()
            .enumerate()
            .filter_map(|(index, style)| style.map(|_| index))
            .collect()
    }

    /// Snapshots the current [`HidNpadPublicationConfig`] consistently under the config lock.
    #[must_use]
    pub fn publication_config(&self) -> HidNpadPublicationConfig {
        let Ok(guard) = self.inner.lock() else {
            return HidNpadPublicationConfig::default();
        };
        let ids = guard
            .supported_npad_id_types
            .get(..guard.supported_npad_id_count)
            .unwrap_or(&[]);
        let mut players = [HidNpadSlotConfig::default(); HID_NPAD_PLAYER_SLOT_COUNT];
        for (idx, dst) in players.iter_mut().enumerate() {
            let connected = guard.player_connected.get(idx).copied().unwrap_or(false);
            let disconnected = guard.player_disconnected.get(idx).copied().unwrap_or(false);
            let style = guard
                .player_styles
                .get(idx)
                .copied()
                .unwrap_or(HidNpadStyle::Fullkey);
            let npad_id = u32::try_from(idx).unwrap_or(u32::MAX);
            let enabled = !guard.npad_deactivated
                && connected
                && !disconnected
                && (guard.supported_npad_style_set & style.style_bit()) != 0
                && ids.contains(&npad_id);
            *dst = HidNpadSlotConfig { enabled, style };
        }
        // The player holds one controller. It stands in for the console's own, attached to its
        // sides, only while the program takes it in no other form: a program that finds the same
        // buttons down on two controllers at once cannot tell which one the player picked.
        let handheld_enabled = !guard.npad_deactivated
            && !guard.handheld_disconnected
            && !players[0].enabled
            && (guard.supported_npad_style_set & HidNpadStyle::Handheld.style_bit()) != 0
            && ids.contains(&0x20);
        HidNpadPublicationConfig {
            generation: self.generation.load(Ordering::Acquire),
            player1_fullkey_enabled: players[0].enabled,
            handheld_enabled,
            players,
            joy_hold_horizontal: guard.npad_joy_hold_type == 1,
        }
    }

    fn bump_generation(&self) {
        self.generation.fetch_add(1, Ordering::Release);
    }
}

const HID_FLAG_VIBRATION_PERMITTED: u8 = 1 << 0;
const HID_FLAG_PERMIT_VIBRATION_SESSION_ACTIVE: u8 = 1 << 1;
const HID_FLAG_CONSOLE_SIXAXIS_STARTED: u8 = 1 << 2;
const HID_FLAG_SEVEN_SIXAXIS_INITIALIZED: u8 = 1 << 3;
const HID_FLAG_SEVEN_SIXAXIS_STARTED: u8 = 1 << 4;
const HID_FLAG_GESTURE_ACTIVATED: u8 = 1 << 5;

const MAX_NATIVE_INPUT_MEMORY_REGISTRATIONS: usize = 64;
const MAX_NATIVE_INPUT_MEMORY_SIZE: u64 = 0x100_0000;

#[derive(Debug, Clone, Copy, PartialEq, Eq, viberden_state::SaveState)]
struct NativeInputMemoryRegistration {
    tmem_handle: KernelObjectHandle,
    aruid: u64,
    size: u64,
    mode: u8,
    parameter0: u32,
    parameter1: u32,
    parameter2: u32,
    merged_source_types: u32,
    jcms_button_configurations: [u64; 2],
}

/// Horizon OS `hid::IHidServer` service handler.
#[derive(Debug, viberden_state::SaveState)]
pub struct HidServer {
    shared: Arc<HidSharedState>,
    flags: u8,
    vibration_values: BTreeMap<u32, VibrationValue>,
    gc_erm_commands: BTreeMap<u32, u64>,
    sixaxis_sensors: BTreeMap<u32, SixAxisSensorSessionState>,
    seven_sixaxis_timestamp_resets: u64,
    /// The event of each controller that the program asked for, by its `NpadIdType`.
    npad_style_update_events: Vec<(u32, KernelObjectHandle)>,
    sixaxis_lifo_shm: Option<KernelObjectHandle>,
    owned_native_input_tmem: Vec<KernelObjectHandle>,
}

impl Default for HidServer {
    fn default() -> Self {
        Self::new()
    }
}

impl HidServer {
    /// Creates a standalone `hid::IHidServer` session handler with its own [`HidSharedState`].
    #[must_use]
    pub fn new() -> Self {
        Self::with_state(Arc::new(HidSharedState::new()))
    }

    /// Creates a `hid::IHidServer` session handler sharing `shared` across the session.
    #[must_use]
    pub const fn with_state(shared: Arc<HidSharedState>) -> Self {
        Self {
            shared,
            flags: HID_FLAG_VIBRATION_PERMITTED,
            vibration_values: BTreeMap::new(),
            gc_erm_commands: BTreeMap::new(),
            sixaxis_sensors: BTreeMap::new(),
            seven_sixaxis_timestamp_resets: 0,
            npad_style_update_events: Vec::new(),
            sixaxis_lifo_shm: None,
            owned_native_input_tmem: Vec::new(),
        }
    }

    const fn has_flag(&self, bit: u8) -> bool {
        (self.flags & bit) != 0
    }

    fn set_flag(&mut self, bit: u8, enabled: bool) {
        if enabled {
            self.flags |= bit;
        } else {
            self.flags &= !bit;
        }
    }

    /// Returns a shared handle to the underlying [`HidSharedState`].
    #[must_use]
    pub fn shared_state(&self) -> Arc<HidSharedState> {
        Arc::clone(&self.shared)
    }

    /// Returns the currently configured `NpadStyleSet` bitmask (`SetSupportedNpadStyleSet`).
    #[must_use]
    pub fn supported_npad_style_set(&self) -> u32 {
        self.shared
            .inner
            .lock()
            .map_or(0x07, |g| g.supported_npad_style_set)
    }

    /// Returns the currently configured supported `NpadIdType` list (`SetSupportedNpadIdType`).
    #[must_use]
    pub fn supported_npad_id_types(&self) -> Vec<u32> {
        self.shared.inner.lock().map_or_else(
            |_| HID_DEFAULT_SUPPORTED_NPAD_ID_TYPES.to_vec(),
            |g| {
                g.supported_npad_id_types
                    .get(..g.supported_npad_id_count)
                    .unwrap_or(&[])
                    .to_vec()
            },
        )
    }

    /// Returns the active `NpadRevision` (`ActivateNpad` resets to `0`; `ActivateNpadWithRevision`
    /// stores the guest-supplied revision).
    #[must_use]
    pub fn npad_revision(&self) -> u32 {
        self.shared.inner.lock().map_or(0, |g| g.npad_revision)
    }

    /// Returns `true` if Npad has been activated on this `IHidServer` session.
    #[must_use]
    pub fn is_npad_active(&self) -> bool {
        self.shared
            .inner
            .lock()
            .is_ok_and(|g| (g.active_devices_mask & 0x08) != 0)
    }

    #[cfg(test)]
    fn active_devices_mask(&self) -> u8 {
        self.shared
            .inner
            .lock()
            .map_or(0, |g| g.active_devices_mask)
    }

    /// Computes the Horizon OS `LedPattern` (`hid_server.cpp:743-771`) for `npad_id`.
    #[must_use]
    pub const fn player_led_pattern(npad_id: u32) -> u64 {
        match npad_id {
            0 => 0b0001,
            1 => 0b0011,
            2 => 0b0111,
            3 => 0b1111,
            4 => 0b1001,
            5 => 0b0101,
            6 => 0b1101,
            7 => 0b0110,
            _ => 0,
        }
    }

    /// `AcquireNpadStyleSetUpdateEventHandle`: every controller has an event of its own, and it comes
    /// signaled. Programs read what a controller is only once its event tells them to.
    fn handle_acquire_npad_style_update_event(
        &mut self,
        ctx: &mut IpcContext<'_>,
        req: &IpcRequest<'_>,
    ) -> IpcResponse {
        let Some(npad_id) = read_u32_le(req.raw_in, 0) else {
            return IpcResponse::err(ResultCode::CMIF_INVALID_IN_RAW_SIZE);
        };
        if !is_valid_npad_id_type(npad_id) {
            return IpcResponse::err(HID_INVALID_NPAD_ID);
        }
        let known = (self.npad_style_update_events.iter()).find(|&&(id, _)| id == npad_id);
        let event = if let Some(&(_, event)) = known {
            if let Err(rc) = ctx.signal_event(event) {
                return IpcResponse::err(rc);
            }
            event
        } else {
            match ctx.create_owned_event(true) {
                Ok(event) => {
                    self.npad_style_update_events.push((npad_id, event));
                    if let Ok(mut guard) = self.shared.inner.lock() {
                        guard.style_update_events.push(event);
                    }
                    event
                }
                Err(rc) => return IpcResponse::err(rc),
            }
        };
        IpcResponse {
            result: ResultCode::SUCCESS,
            raw_out: Vec::new(),
            out_buffers_b: Vec::new(),
            out_buffers_c: Vec::new(),
            out_objects: vec![OutObject::CopyHandle(event)],
            always_move_handles: false,
        }
    }

    /// Signals the event of every controller that is another one for the program than `before`.
    fn signal_changed_controllers(
        &self,
        ctx: &mut IpcContext<'_>,
        before: HidNpadPublicationConfig,
    ) {
        let after = self.shared.publication_config();
        for &(id, event) in &self.npad_style_update_events {
            let slot = match id {
                0x20 => HID_NPAD_HANDHELD_ENTRY_IDX,
                id => usize::try_from(id).unwrap_or(HID_NPAD_ENTRY_COUNT),
            };
            if before.effective_slot(slot) != after.effective_slot(slot) {
                let _ = ctx.signal_event(event);
            }
        }
    }

    /// Signals the events of all controllers, after the program chose which ones it takes.
    fn signal_all_controllers(&self, ctx: &mut IpcContext<'_>) {
        for &(_, event) in &self.npad_style_update_events {
            let _ = ctx.signal_event(event);
        }
    }

    fn handle_activation_cmd(&mut self, cmd_id: u32) -> Option<IpcResponse> {
        let Ok(mut guard) = self.shared.inner.lock() else {
            return Some(IpcResponse::err(ResultCode::KERNEL_INVALID_STATE));
        };
        match cmd_id {
            1 => {
                guard.active_devices_mask |= 0x01;
                Some(IpcResponse::ok())
            }
            21 => {
                guard.active_devices_mask |= 0x02;
                Some(IpcResponse::ok())
            }
            31 => {
                guard.active_devices_mask |= 0x04;
                Some(IpcResponse::ok())
            }
            103 => {
                guard.npad_revision = 0;
                guard.active_devices_mask |= 0x08;
                guard.npad_deactivated = false;
                guard.player_disconnected = [false; HID_NPAD_PLAYER_SLOT_COUNT];
                guard.handheld_disconnected = false;
                self.shared.bump_generation();
                Some(IpcResponse::ok())
            }
            104 => {
                guard.active_devices_mask &= !0x08;
                guard.npad_deactivated = true;
                self.shared.bump_generation();
                Some(IpcResponse::ok())
            }
            _ => None,
        }
    }

    fn apply_supported_npad_id_types(
        &mut self,
        raw_in: &[u8],
        list_bytes: &[u8],
    ) -> Result<(), ResultCode> {
        if raw_in.len() < 8 {
            return Err(ResultCode::CMIF_INVALID_IN_RAW_SIZE);
        }
        let (chunks, rem) = list_bytes.as_chunks::<4>();
        if !rem.is_empty() {
            return Err(ResultCode::KERNEL_INVALID_ARGUMENT);
        }
        if chunks.len() > HID_MAX_SUPPORTED_NPAD_ID_TYPES {
            return Err(HID_INVALID_ARRAY_SIZE);
        }
        let mut staged = [0_u32; HID_MAX_SUPPORTED_NPAD_ID_TYPES];
        for (dst, chunk) in staged.iter_mut().zip(chunks.iter()) {
            let npad_id = u32::from_le_bytes(*chunk);
            if !is_valid_npad_id_type(npad_id) {
                return Err(HID_INVALID_NPAD_ID);
            }
            *dst = npad_id;
        }
        let Ok(mut guard) = self.shared.inner.lock() else {
            return Err(ResultCode::KERNEL_INVALID_STATE);
        };
        guard.supported_npad_id_types = staged;
        guard.supported_npad_id_count = chunks.len();
        self.shared.bump_generation();
        Ok(())
    }

    fn apply_activate_npad_with_revision(&mut self, raw_in: &[u8]) -> Result<(), ResultCode> {
        let Some(revision) = read_u32_le(raw_in, 0) else {
            return Err(ResultCode::CMIF_INVALID_IN_RAW_SIZE);
        };
        let Ok(mut guard) = self.shared.inner.lock() else {
            return Err(ResultCode::KERNEL_INVALID_STATE);
        };
        guard.npad_revision = revision;
        guard.active_devices_mask |= 0x08;
        guard.npad_deactivated = false;
        guard.player_disconnected = [false; HID_NPAD_PLAYER_SLOT_COUNT];
        guard.handheld_disconnected = false;
        self.shared.bump_generation();
        Ok(())
    }

    fn handle_disconnect_npad(
        &self,
        ctx: &mut IpcContext<'_>,
        req: &IpcRequest<'_>,
    ) -> IpcResponse {
        let Some(npad_id) = read_u32_le(req.raw_in, 0) else {
            return IpcResponse::err(ResultCode::CMIF_INVALID_IN_RAW_SIZE);
        };
        if !is_valid_npad_id_type(npad_id) {
            return IpcResponse::err(HID_INVALID_NPAD_ID);
        }
        let before = self.shared.publication_config();
        {
            let Ok(mut guard) = self.shared.inner.lock() else {
                return IpcResponse::err(ResultCode::KERNEL_INVALID_STATE);
            };
            let idx = usize::try_from(npad_id).unwrap_or(usize::MAX);
            let is_connected = guard.player_connected.get(idx).copied().unwrap_or(false);
            let disconnected = if npad_id == 0x20 {
                Some(&mut guard.handheld_disconnected)
            } else {
                (guard.player_disconnected.get_mut(idx)).filter(|_| is_connected)
            };
            if let Some(disconnected) = disconnected
                && !*disconnected
            {
                *disconnected = true;
                self.shared.bump_generation();
            }
        }
        self.signal_changed_controllers(ctx, before);
        IpcResponse::ok()
    }

    fn handle_joy_assignment_mode(
        &mut self,
        ctx: &mut IpcContext<'_>,
        req: &IpcRequest<'_>,
    ) -> IpcResponse {
        let Some(npad_id) = read_u32_le(req.raw_in, 0) else {
            return IpcResponse::err(ResultCode::CMIF_INVALID_IN_RAW_SIZE);
        };
        if !is_valid_npad_id_type(npad_id) {
            return IpcResponse::err(HID_INVALID_NPAD_ID);
        }
        let joy_device_type = if req.cmd_id == 123 {
            let Some(dev_type) = read_u64_le(req.raw_in, 16) else {
                return IpcResponse::err(ResultCode::CMIF_INVALID_IN_RAW_SIZE);
            };
            if dev_type > 1 {
                return IpcResponse::err(ResultCode::KERNEL_INVALID_ENUM_VALUE);
            }
            dev_type
        } else {
            0
        };
        let Ok(player_idx) = usize::try_from(npad_id) else {
            return IpcResponse::ok();
        };
        if player_idx >= HID_NPAD_PLAYER_SLOT_COUNT {
            return IpcResponse::ok();
        }
        let before = self.shared.publication_config();
        {
            let Ok(mut guard) = self.shared.inner.lock() else {
                return IpcResponse::err(ResultCode::KERNEL_INVALID_STATE);
            };
            if !guard.npad_deactivated {
                let target_style = match req.cmd_id {
                    122 => HidNpadStyle::JoyLeft,
                    123 => {
                        if joy_device_type == 0 {
                            HidNpadStyle::JoyLeft
                        } else {
                            HidNpadStyle::JoyRight
                        }
                    }
                    124 => {
                        if (guard.supported_npad_style_set & HidNpadStyle::JoyDual.style_bit()) != 0
                        {
                            HidNpadStyle::JoyDual
                        } else {
                            HidNpadStyle::Fullkey
                        }
                    }
                    _ => return IpcResponse::ok(),
                };
                let is_supported = (guard.supported_npad_style_set & target_style.style_bit()) != 0;
                if let Some(slot) = guard.player_styles.get_mut(player_idx)
                    && is_supported
                    && *slot != target_style
                {
                    *slot = target_style;
                    self.shared.bump_generation();
                }
            }
        }
        self.signal_changed_controllers(ctx, before);
        IpcResponse::ok()
    }

    fn handle_npad_config(
        &mut self,
        ctx: &mut IpcContext<'_>,
        req: &IpcRequest<'_>,
    ) -> IpcResponse {
        if matches!(req.cmd_id, 122..=124) {
            return self.handle_joy_assignment_mode(ctx, req);
        }
        let before = self.shared.publication_config();
        if let Some(resp) = self.handle_activation_cmd(req.cmd_id) {
            self.signal_changed_controllers(ctx, before);
            return resp;
        }
        match req.cmd_id {
            100 => {
                let Some(style_set) = read_u32_le(req.raw_in, 0) else {
                    return IpcResponse::err(ResultCode::CMIF_INVALID_IN_RAW_SIZE);
                };
                {
                    let Ok(mut guard) = self.shared.inner.lock() else {
                        return IpcResponse::err(ResultCode::KERNEL_INVALID_STATE);
                    };
                    guard.supported_npad_style_set = style_set;
                    self.shared.bump_generation();
                }
                self.signal_all_controllers(ctx);
                IpcResponse::ok()
            }
            101 => IpcResponse::ok_raw(self.supported_npad_style_set().to_le_bytes().to_vec()),
            102 => {
                let list_bytes = req
                    .buffers_x
                    .first()
                    .or_else(|| req.buffers_a.first())
                    .map_or(&[][..], Vec::as_slice);
                match self.apply_supported_npad_id_types(req.raw_in, list_bytes) {
                    Ok(()) => {
                        self.signal_all_controllers(ctx);
                        IpcResponse::ok()
                    }
                    Err(rc) => IpcResponse::err(rc),
                }
            }
            106 => self.handle_acquire_npad_style_update_event(ctx, req),
            107 => self.handle_disconnect_npad(ctx, req),
            108 => {
                let Some(npad_id) = read_u32_le(req.raw_in, 0) else {
                    return IpcResponse::err(ResultCode::CMIF_INVALID_IN_RAW_SIZE);
                };
                IpcResponse::ok_raw(Self::player_led_pattern(npad_id).to_le_bytes().to_vec())
            }
            109 => match self.apply_activate_npad_with_revision(req.raw_in) {
                Ok(()) => {
                    self.signal_changed_controllers(ctx, before);
                    IpcResponse::ok()
                }
                Err(rc) => IpcResponse::err(rc),
            },
            120 => {
                let Some(hold_type) = read_u64_le(req.raw_in, 8) else {
                    return IpcResponse::err(ResultCode::CMIF_INVALID_IN_RAW_SIZE);
                };
                if hold_type > 1 {
                    return IpcResponse::err(ResultCode::KERNEL_INVALID_ENUM_VALUE);
                }
                let Ok(mut guard) = self.shared.inner.lock() else {
                    return IpcResponse::err(ResultCode::KERNEL_INVALID_STATE);
                };
                if guard.npad_joy_hold_type != hold_type {
                    guard.npad_joy_hold_type = hold_type;
                    self.shared.bump_generation();
                }
                IpcResponse::ok()
            }
            121 => {
                let Ok(guard) = self.shared.inner.lock() else {
                    return IpcResponse::err(ResultCode::KERNEL_INVALID_STATE);
                };
                IpcResponse::ok_raw(guard.npad_joy_hold_type.to_le_bytes().to_vec())
            }
            128 => {
                let Some(mode) = read_u64_le(req.raw_in, 8) else {
                    return IpcResponse::err(ResultCode::CMIF_INVALID_IN_RAW_SIZE);
                };
                if mode >= 3 {
                    return IpcResponse::err(ResultCode::KERNEL_INVALID_ENUM_VALUE);
                }
                let Ok(mut guard) = self.shared.inner.lock() else {
                    return IpcResponse::err(ResultCode::KERNEL_INVALID_STATE);
                };
                guard.handheld_activation_mode = mode;
                IpcResponse::ok()
            }
            129 => {
                let Ok(guard) = self.shared.inner.lock() else {
                    return IpcResponse::err(ResultCode::KERNEL_INVALID_STATE);
                };
                IpcResponse::ok_raw(guard.handheld_activation_mode.to_le_bytes().to_vec())
            }
            125..=127 | 130..=136 => self.handle_npad_extended_cmd(req),
            1000..=1004 => self.handle_npad_comm_and_touch_cmd(req),
            // Palma (Poké Ball Plus) policy setters: SetIsPalmaAllConnectable (522),
            // SetIsPalmaPairedConnectable (523), SetPalmaBoostMode (525) and
            // EnablePalmaBoostMode (527) succeed with no Palma paired; they only matter to a
            // connected Palma, which this session never has.
            522 | 523 | 525 | 527 => IpcResponse::ok(),
            _ => {
                ctx.record_unimplemented(self.interface_name(), req.cmd_id, req);
                IpcResponse::err(ResultCode::KERNEL_NOT_IMPLEMENTED)
            }
        }
    }

    fn handle_npad_comm_and_touch_cmd(&self, req: &IpcRequest<'_>) -> IpcResponse {
        match req.cmd_id {
            1000 => {
                let (Some(_aruid), Some(mode)) =
                    (read_u64_le(req.raw_in, 0), read_u64_le(req.raw_in, 8))
                else {
                    return IpcResponse::err(ResultCode::CMIF_INVALID_IN_RAW_SIZE);
                };
                let Ok(mut guard) = self.shared.inner.lock() else {
                    return IpcResponse::err(ResultCode::KERNEL_INVALID_STATE);
                };
                guard.communication_mode = mode;
                IpcResponse::ok()
            }
            1001 => {
                if read_u64_le(req.raw_in, 0).is_none() {
                    return IpcResponse::err(ResultCode::CMIF_INVALID_IN_RAW_SIZE);
                }
                let Ok(guard) = self.shared.inner.lock() else {
                    return IpcResponse::err(ResultCode::KERNEL_INVALID_STATE);
                };
                IpcResponse::ok_raw(guard.communication_mode.to_le_bytes().to_vec())
            }
            1002 => IpcResponse::ok(),
            1003 => IpcResponse::ok_raw(vec![0]),
            1004 => {
                if req.raw_in.len() < 16 {
                    return IpcResponse::err(ResultCode::CMIF_INVALID_IN_RAW_SIZE);
                }
                IpcResponse::ok()
            }
            _ => IpcResponse::err(ResultCode::KERNEL_NOT_IMPLEMENTED),
        }
    }

    fn handle_npad_extended_cmd(&self, req: &IpcRequest<'_>) -> IpcResponse {
        match req.cmd_id {
            125 => {
                let (Some(npad1), Some(npad2)) =
                    (read_u32_le(req.raw_in, 0), read_u32_le(req.raw_in, 4))
                else {
                    return IpcResponse::err(ResultCode::CMIF_INVALID_IN_RAW_SIZE);
                };
                if !is_valid_npad_id_type(npad1) || !is_valid_npad_id_type(npad2) {
                    return IpcResponse::err(HID_INVALID_NPAD_ID);
                }
                IpcResponse::ok()
            }
            126 | 127 | 136 => {
                if read_u64_le(req.raw_in, 0).is_none() {
                    return IpcResponse::err(ResultCode::CMIF_INVALID_IN_RAW_SIZE);
                }
                if req.cmd_id == 136 {
                    let Ok(mut guard) = self.shared.inner.lock() else {
                        return IpcResponse::err(ResultCode::KERNEL_INVALID_STATE);
                    };
                    guard.capture_button_assignment = 0;
                }
                IpcResponse::ok()
            }
            130 => {
                let (Some(npad1), Some(npad2)) =
                    (read_u32_le(req.raw_in, 0), read_u32_le(req.raw_in, 4))
                else {
                    return IpcResponse::err(ResultCode::CMIF_INVALID_IN_RAW_SIZE);
                };
                if !is_valid_npad_id_type(npad1) || !is_valid_npad_id_type(npad2) {
                    return IpcResponse::err(HID_INVALID_NPAD_ID);
                }
                if let (Ok(i1), Ok(i2)) = (usize::try_from(npad1), usize::try_from(npad2))
                    && i1 < HID_NPAD_PLAYER_SLOT_COUNT
                    && i2 < HID_NPAD_PLAYER_SLOT_COUNT
                    && i1 != i2
                    && let Ok(mut guard) = self.shared.inner.lock()
                {
                    guard.player_connected.swap(i1, i2);
                    guard.player_styles.swap(i1, i2);
                    guard.player_disconnected.swap(i1, i2);
                    self.shared.bump_generation();
                }
                IpcResponse::ok()
            }
            131 => {
                let Some(npad_id) = read_u32_le(req.raw_in, 0) else {
                    return IpcResponse::err(ResultCode::CMIF_INVALID_IN_RAW_SIZE);
                };
                if !is_valid_npad_id_type(npad_id) {
                    return IpcResponse::err(HID_INVALID_NPAD_ID);
                }
                let enabled = if let Ok(idx) = usize::try_from(npad_id)
                    && idx < HID_NPAD_PLAYER_SLOT_COUNT
                {
                    self.shared.inner.lock().is_ok_and(|g| {
                        g.unintended_home_protection
                            .get(idx)
                            .copied()
                            .unwrap_or(false)
                    })
                } else {
                    false
                };
                IpcResponse::ok_raw(vec![u8::from(enabled)])
            }
            132 => {
                let (Some(&flag), Some(npad_id)) = (req.raw_in.first(), read_u32_le(req.raw_in, 4))
                else {
                    return IpcResponse::err(ResultCode::CMIF_INVALID_IN_RAW_SIZE);
                };
                if !is_valid_npad_id_type(npad_id) {
                    return IpcResponse::err(HID_INVALID_NPAD_ID);
                }
                if let Ok(idx) = usize::try_from(npad_id)
                    && idx < HID_NPAD_PLAYER_SLOT_COUNT
                {
                    let Ok(mut guard) = self.shared.inner.lock() else {
                        return IpcResponse::err(ResultCode::KERNEL_INVALID_STATE);
                    };
                    if let Some(slot) = guard.unintended_home_protection.get_mut(idx) {
                        *slot = flag != 0;
                    }
                }
                IpcResponse::ok()
            }
            133 => {
                if req.raw_in.len() < 24 {
                    return IpcResponse::err(ResultCode::CMIF_INVALID_IN_RAW_SIZE);
                }
                let (Some(npad_id), Some(joy_device_type)) =
                    (read_u32_le(req.raw_in, 0), read_u32_le(req.raw_in, 16))
                else {
                    return IpcResponse::err(ResultCode::CMIF_INVALID_IN_RAW_SIZE);
                };
                if !is_valid_npad_id_type(npad_id) {
                    return IpcResponse::err(HID_INVALID_NPAD_ID);
                }
                if joy_device_type > 1 {
                    return IpcResponse::err(ResultCode::KERNEL_INVALID_ENUM_VALUE);
                }
                let mut raw_out = Vec::with_capacity(8);
                raw_out.extend_from_slice(&0_u32.to_le_bytes()); // is_reassigned = false
                raw_out.extend_from_slice(&npad_id.to_le_bytes());
                IpcResponse::ok_raw(raw_out)
            }
            134 => {
                let Some(&clamp) = req.raw_in.first() else {
                    return IpcResponse::err(ResultCode::CMIF_INVALID_IN_RAW_SIZE);
                };
                let Ok(mut guard) = self.shared.inner.lock() else {
                    return IpcResponse::err(ResultCode::KERNEL_INVALID_STATE);
                };
                guard.analog_stick_use_center_clamp = clamp != 0;
                IpcResponse::ok()
            }
            135 => {
                let (Some(_style_set), Some(button)) =
                    (read_u32_le(req.raw_in, 0), read_u64_le(req.raw_in, 16))
                else {
                    return IpcResponse::err(ResultCode::CMIF_INVALID_IN_RAW_SIZE);
                };
                let Ok(mut guard) = self.shared.inner.lock() else {
                    return IpcResponse::err(ResultCode::KERNEL_INVALID_STATE);
                };
                guard.capture_button_assignment = button;
                IpcResponse::ok()
            }
            _ => IpcResponse::err(ResultCode::KERNEL_NOT_IMPLEMENTED),
        }
    }

    fn validate_sixaxis_handle(handle: u32) -> Result<(), ResultCode> {
        let [_npad_type, npad_id, device_index, _pad] = handle.to_le_bytes();
        if !is_valid_npad_id_type(u32::from(npad_id)) {
            return Err(HID_INVALID_NPAD_ID);
        }
        if device_index >= 3 {
            return Err(HID_NPAD_DEVICE_INDEX_OUT_OF_RANGE);
        }
        Ok(())
    }

    fn get_or_insert_sixaxis_mut(
        &mut self,
        handle: u32,
    ) -> Result<&mut SixAxisSensorSessionState, ResultCode> {
        if !self.sixaxis_sensors.contains_key(&handle)
            && self.sixaxis_sensors.len() >= MAX_SIXAXIS_SENSOR_HANDLES
        {
            return Err(ResultCode::KERNEL_OUT_OF_RESOURCE);
        }
        Ok(self.sixaxis_sensors.entry(handle).or_default())
    }

    fn handle_get_sixaxis_lifo_handle(
        &mut self,
        ctx: &mut IpcContext<'_>,
        req: &IpcRequest<'_>,
    ) -> IpcResponse {
        if read_u32_le(req.raw_in, 0).is_none() {
            return IpcResponse::err(ResultCode::CMIF_INVALID_IN_RAW_SIZE);
        }
        let obj_h = if let Some(existing) = self.sixaxis_lifo_shm {
            existing
        } else {
            let Some(paddr) = ctx.hid_shared_memory_paddr() else {
                return IpcResponse::err(ResultCode::KERNEL_INVALID_STATE);
            };
            let shm = KSharedMemory {
                paddr,
                size: ByteLen::new(HID_SHARED_MEMORY_SIZE as u64),
                owner_permission: MemoryPermission::READ_WRITE,
                user_permission: MemoryPermission::READ,
            };
            match ctx.create_owned_shared_memory(shm) {
                Ok(h) => {
                    self.sixaxis_lifo_shm = Some(h);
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

    fn handle_sixaxis_cmd(&mut self, req: &IpcRequest<'_>) -> IpcResponse {
        match req.cmd_id {
            60 | 61 | 63 | 64 => {
                let Some(handle) = read_u32_le(req.raw_in, 0) else {
                    return IpcResponse::err(ResultCode::CMIF_INVALID_IN_RAW_SIZE);
                };
                match self.get_or_insert_sixaxis_mut(handle) {
                    Ok(state) => {
                        state.set_flag(SIXAXIS_FLAG_ACTIVATED, matches!(req.cmd_id, 60 | 63));
                        IpcResponse::ok()
                    }
                    Err(rc) => IpcResponse::err(rc),
                }
            }
            66 | 67 => {
                let Some(handle) = read_u32_le(req.raw_in, 0) else {
                    return IpcResponse::err(ResultCode::CMIF_INVALID_IN_RAW_SIZE);
                };
                if let Err(rc) = Self::validate_sixaxis_handle(handle) {
                    return IpcResponse::err(rc);
                }
                match self.get_or_insert_sixaxis_mut(handle) {
                    Ok(state) => {
                        state.set_flag(SIXAXIS_FLAG_STARTED, req.cmd_id == 66);
                        IpcResponse::ok()
                    }
                    Err(rc) => IpcResponse::err(rc),
                }
            }
            68 => {
                let Some(handle) = read_u32_le(req.raw_in, 0) else {
                    return IpcResponse::err(ResultCode::CMIF_INVALID_IN_RAW_SIZE);
                };
                if let Err(rc) = Self::validate_sixaxis_handle(handle) {
                    return IpcResponse::err(rc);
                }
                let enabled = self
                    .sixaxis_sensors
                    .get(&handle)
                    .is_none_or(|s| s.has_flag(SIXAXIS_FLAG_FUSION_ENABLED));
                IpcResponse::ok_raw(vec![u8::from(enabled)])
            }
            69 => {
                let (Some(&flag), Some(handle)) = (req.raw_in.first(), read_u32_le(req.raw_in, 4))
                else {
                    return IpcResponse::err(ResultCode::CMIF_INVALID_IN_RAW_SIZE);
                };
                if let Err(rc) = Self::validate_sixaxis_handle(handle) {
                    return IpcResponse::err(rc);
                }
                match self.get_or_insert_sixaxis_mut(handle) {
                    Ok(state) => {
                        state.set_flag(SIXAXIS_FLAG_FUSION_ENABLED, (flag & 1) != 0);
                        IpcResponse::ok()
                    }
                    Err(rc) => IpcResponse::err(rc),
                }
            }
            70 => {
                let (Some(handle), Some(p1_bits), Some(p2_bits)) = (
                    read_u32_le(req.raw_in, 0),
                    read_u32_le(req.raw_in, 4),
                    read_u32_le(req.raw_in, 8),
                ) else {
                    return IpcResponse::err(ResultCode::CMIF_INVALID_IN_RAW_SIZE);
                };
                if let Err(rc) = Self::validate_sixaxis_handle(handle) {
                    return IpcResponse::err(rc);
                }
                let param1 = f32::from_bits(p1_bits);
                let param2 = f32::from_bits(p2_bits);
                if !param1.is_finite() || !(0.0..=1.0).contains(&param1) {
                    return IpcResponse::err(HID_INVALID_SIXAXIS_FUSION_RANGE);
                }
                if !param2.is_finite() || param2 < 0.0 {
                    return IpcResponse::err(ResultCode::KERNEL_INVALID_ARGUMENT);
                }
                match self.get_or_insert_sixaxis_mut(handle) {
                    Ok(state) => {
                        state.fusion_param1 = param1;
                        state.fusion_param2 = param2;
                        IpcResponse::ok()
                    }
                    Err(rc) => IpcResponse::err(rc),
                }
            }
            71 => {
                let Some(handle) = read_u32_le(req.raw_in, 0) else {
                    return IpcResponse::err(ResultCode::CMIF_INVALID_IN_RAW_SIZE);
                };
                if let Err(rc) = Self::validate_sixaxis_handle(handle) {
                    return IpcResponse::err(rc);
                }
                let state = self
                    .sixaxis_sensors
                    .get(&handle)
                    .copied()
                    .unwrap_or_default();
                let mut out = Vec::with_capacity(8);
                out.extend_from_slice(&state.fusion_param1.to_le_bytes());
                out.extend_from_slice(&state.fusion_param2.to_le_bytes());
                IpcResponse::ok_raw(out)
            }
            72 => {
                let Some(handle) = read_u32_le(req.raw_in, 0) else {
                    return IpcResponse::err(ResultCode::CMIF_INVALID_IN_RAW_SIZE);
                };
                if let Err(rc) = Self::validate_sixaxis_handle(handle) {
                    return IpcResponse::err(rc);
                }
                match self.get_or_insert_sixaxis_mut(handle) {
                    Ok(state) => {
                        state.set_flag(SIXAXIS_FLAG_FUSION_ENABLED, true);
                        state.fusion_param1 = HID_SIXAXIS_DEFAULT_FUSION_PARAM1;
                        state.fusion_param2 = HID_SIXAXIS_DEFAULT_FUSION_PARAM2;
                        IpcResponse::ok()
                    }
                    Err(rc) => IpcResponse::err(rc),
                }
            }
            79..=85 | 87..=89 => self.handle_sixaxis_gyro_and_calib(req),
            300..=307 | 310 => self.handle_console_and_seven_sixaxis(req),
            _ => IpcResponse::err(ResultCode::KERNEL_NOT_IMPLEMENTED),
        }
    }

    fn handle_sixaxis_gyro_and_calib(&mut self, req: &IpcRequest<'_>) -> IpcResponse {
        match req.cmd_id {
            79 => {
                let (Some(handle), Some(mode)) =
                    (read_u32_le(req.raw_in, 0), read_u32_le(req.raw_in, 4))
                else {
                    return IpcResponse::err(ResultCode::CMIF_INVALID_IN_RAW_SIZE);
                };
                if let Err(rc) = Self::validate_sixaxis_handle(handle) {
                    return IpcResponse::err(rc);
                }
                if mode > 2 {
                    return IpcResponse::err(ResultCode::KERNEL_INVALID_ENUM_VALUE);
                }
                match self.get_or_insert_sixaxis_mut(handle) {
                    Ok(state) => {
                        state.zero_drift_mode = mode;
                        IpcResponse::ok()
                    }
                    Err(rc) => IpcResponse::err(rc),
                }
            }
            80 => {
                let Some(handle) = read_u32_le(req.raw_in, 0) else {
                    return IpcResponse::err(ResultCode::CMIF_INVALID_IN_RAW_SIZE);
                };
                if let Err(rc) = Self::validate_sixaxis_handle(handle) {
                    return IpcResponse::err(rc);
                }
                let mode = self
                    .sixaxis_sensors
                    .get(&handle)
                    .map_or(1, |s| s.zero_drift_mode);
                IpcResponse::ok_raw(mode.to_le_bytes().to_vec())
            }
            81 => {
                let Some(handle) = read_u32_le(req.raw_in, 0) else {
                    return IpcResponse::err(ResultCode::CMIF_INVALID_IN_RAW_SIZE);
                };
                if let Err(rc) = Self::validate_sixaxis_handle(handle) {
                    return IpcResponse::err(rc);
                }
                match self.get_or_insert_sixaxis_mut(handle) {
                    Ok(state) => {
                        state.zero_drift_mode = 1;
                        IpcResponse::ok()
                    }
                    Err(rc) => IpcResponse::err(rc),
                }
            }
            82 | 83 => {
                let Some(handle) = read_u32_le(req.raw_in, 0) else {
                    return IpcResponse::err(ResultCode::CMIF_INVALID_IN_RAW_SIZE);
                };
                if let Err(rc) = Self::validate_sixaxis_handle(handle) {
                    return IpcResponse::err(rc);
                }
                IpcResponse::ok_raw(vec![u8::from(req.cmd_id == 82)])
            }
            84 => {
                let (Some(&flag), Some(handle), Some(_aruid)) = (
                    req.raw_in.first(),
                    read_u32_le(req.raw_in, 4),
                    read_u64_le(req.raw_in, 8),
                ) else {
                    return IpcResponse::err(ResultCode::CMIF_INVALID_IN_RAW_SIZE);
                };
                if let Err(rc) = Self::validate_sixaxis_handle(handle) {
                    return IpcResponse::err(rc);
                }
                match self.get_or_insert_sixaxis_mut(handle) {
                    Ok(state) => {
                        state.set_flag(SIXAXIS_FLAG_UNALTERED_PASSTHROUGH, (flag & 1) != 0);
                        IpcResponse::ok()
                    }
                    Err(rc) => IpcResponse::err(rc),
                }
            }
            85 => {
                let Some(handle) = read_u32_le(req.raw_in, 0) else {
                    return IpcResponse::err(ResultCode::CMIF_INVALID_IN_RAW_SIZE);
                };
                if let Err(rc) = Self::validate_sixaxis_handle(handle) {
                    return IpcResponse::err(rc);
                }
                let enabled = self
                    .sixaxis_sensors
                    .get(&handle)
                    .is_some_and(|s| s.has_flag(SIXAXIS_FLAG_UNALTERED_PASSTHROUGH));
                IpcResponse::ok_raw(vec![u8::from(enabled)])
            }
            87 => {
                let Some(handle) = read_u32_le(req.raw_in, 0) else {
                    return IpcResponse::err(ResultCode::CMIF_INVALID_IN_RAW_SIZE);
                };
                if let Err(rc) = Self::validate_sixaxis_handle(handle) {
                    return IpcResponse::err(rc);
                }
                let Some(&out_len) = req.buffer_b_lens.first() else {
                    return IpcResponse::err(ResultCode::HIPC_INVALID_MESSAGE);
                };
                if out_len < 0x744 {
                    return IpcResponse::err(ResultCode::HIPC_INVALID_MESSAGE);
                }
                IpcResponse {
                    result: ResultCode::SUCCESS,
                    raw_out: Vec::new(),
                    out_buffers_b: vec![(0, vec![0u8; 0x744])],
                    out_buffers_c: Vec::new(),
                    out_objects: Vec::new(),
                    always_move_handles: false,
                }
            }
            88 => {
                let Some(handle) = read_u32_le(req.raw_in, 0) else {
                    return IpcResponse::err(ResultCode::CMIF_INVALID_IN_RAW_SIZE);
                };
                if let Err(rc) = Self::validate_sixaxis_handle(handle) {
                    return IpcResponse::err(rc);
                }
                let Some(&out_len) = req.buffer_c_lens.first() else {
                    return IpcResponse::err(ResultCode::HIPC_INVALID_MESSAGE);
                };
                if out_len < 0xC8 {
                    return IpcResponse::err(ResultCode::HIPC_INVALID_MESSAGE);
                }
                IpcResponse {
                    result: ResultCode::SUCCESS,
                    raw_out: Vec::new(),
                    out_buffers_b: Vec::new(),
                    out_buffers_c: vec![(0, vec![0u8; 0xC8])],
                    out_objects: Vec::new(),
                    always_move_handles: false,
                }
            }
            89 => {
                let Some(handle) = read_u32_le(req.raw_in, 0) else {
                    return IpcResponse::err(ResultCode::CMIF_INVALID_IN_RAW_SIZE);
                };
                if let Err(rc) = Self::validate_sixaxis_handle(handle) {
                    return IpcResponse::err(rc);
                }
                IpcResponse::ok()
            }
            _ => IpcResponse::err(ResultCode::KERNEL_NOT_IMPLEMENTED),
        }
    }

    fn handle_console_and_seven_sixaxis(&mut self, req: &IpcRequest<'_>) -> IpcResponse {
        match req.cmd_id {
            300 | 303 => {
                if read_u64_le(req.raw_in, 0).is_none() {
                    return IpcResponse::err(ResultCode::CMIF_INVALID_IN_RAW_SIZE);
                }
                IpcResponse::ok()
            }
            301 | 302 => {
                if req.raw_in.len() < 16 {
                    return IpcResponse::err(ResultCode::CMIF_INVALID_IN_RAW_SIZE);
                }
                self.set_flag(HID_FLAG_CONSOLE_SIXAXIS_STARTED, req.cmd_id == 301);
                IpcResponse::ok()
            }
            304 | 305 => {
                if read_u64_le(req.raw_in, 0).is_none() {
                    return IpcResponse::err(ResultCode::CMIF_INVALID_IN_RAW_SIZE);
                }
                self.set_flag(HID_FLAG_SEVEN_SIXAXIS_STARTED, req.cmd_id == 304);
                IpcResponse::ok()
            }
            306 => {
                let (Some(_aruid), Some(sz1), Some(sz2)) = (
                    read_u64_le(req.raw_in, 0),
                    read_u64_le(req.raw_in, 8),
                    read_u64_le(req.raw_in, 16),
                ) else {
                    return IpcResponse::err(ResultCode::CMIF_INVALID_IN_RAW_SIZE);
                };
                if sz1 != 0x1000 || sz2 != 0x7F000 {
                    return IpcResponse::err(ResultCode::KERNEL_INVALID_SIZE);
                }
                if req.copy_handles.len() < 2 {
                    return IpcResponse::err(ResultCode::KERNEL_INVALID_HANDLE);
                }
                self.set_flag(HID_FLAG_SEVEN_SIXAXIS_INITIALIZED, true);
                IpcResponse::ok()
            }
            307 => {
                if read_u64_le(req.raw_in, 0).is_none() {
                    return IpcResponse::err(ResultCode::CMIF_INVALID_IN_RAW_SIZE);
                }
                self.set_flag(HID_FLAG_SEVEN_SIXAXIS_INITIALIZED, false);
                IpcResponse::ok()
            }
            310 => {
                if req.raw_in.len() < 8 {
                    return IpcResponse::err(ResultCode::CMIF_INVALID_IN_RAW_SIZE);
                }
                self.seven_sixaxis_timestamp_resets =
                    self.seven_sixaxis_timestamp_resets.saturating_add(1);
                IpcResponse::ok()
            }
            _ => IpcResponse::err(ResultCode::KERNEL_NOT_IMPLEMENTED),
        }
    }

    fn store_vibration_value(
        &mut self,
        handle: u32,
        val: VibrationValue,
    ) -> Result<(), ResultCode> {
        if !val.is_finite() {
            return Err(ResultCode::KERNEL_INVALID_ARGUMENT);
        }
        if !self.vibration_values.contains_key(&handle)
            && self.vibration_values.len() >= MAX_ACTIVE_VIBRATION_DEVICES
        {
            return Err(ResultCode::KERNEL_OUT_OF_RESOURCE);
        }
        let effective = if self.has_flag(HID_FLAG_VIBRATION_PERMITTED) {
            val
        } else {
            VibrationValue::DEFAULT
        };
        self.vibration_values.insert(handle, effective);
        Ok(())
    }

    fn handle_send_vibration_value(&mut self, req: &IpcRequest<'_>) -> IpcResponse {
        let (Some(handle), Some(val)) = (
            read_u32_le(req.raw_in, 0),
            VibrationValue::from_le_bytes(req.raw_in, 4),
        ) else {
            return IpcResponse::err(ResultCode::CMIF_INVALID_IN_RAW_SIZE);
        };
        match self.store_vibration_value(handle, val) {
            Ok(()) => IpcResponse::ok(),
            Err(rc) => IpcResponse::err(rc),
        }
    }

    fn handle_get_actual_vibration_value(&self, req: &IpcRequest<'_>) -> IpcResponse {
        let Some(handle) = read_u32_le(req.raw_in, 0) else {
            return IpcResponse::err(ResultCode::CMIF_INVALID_IN_RAW_SIZE);
        };
        let val = if self.has_flag(HID_FLAG_VIBRATION_PERMITTED) {
            self.vibration_values
                .get(&handle)
                .copied()
                .unwrap_or(VibrationValue::DEFAULT)
        } else {
            VibrationValue::DEFAULT
        };
        IpcResponse::ok_raw(val.to_le_bytes().to_vec())
    }

    fn handle_send_vibration_values(&mut self, req: &IpcRequest<'_>) -> IpcResponse {
        let (handles_buf, values_buf) = match (req.buffers_x.first(), req.buffers_x.get(1)) {
            (Some(h), Some(v)) => (h.as_slice(), v.as_slice()),
            _ => match (req.buffers_a.first(), req.buffers_a.get(1)) {
                (Some(h), Some(v)) => (h.as_slice(), v.as_slice()),
                _ => return IpcResponse::err(ResultCode::CMIF_INVALID_IN_RAW_SIZE),
            },
        };
        let (handle_chunks, handle_rem) = handles_buf.as_chunks::<4>();
        let (value_chunks, value_rem) = values_buf.as_chunks::<16>();
        if !handle_rem.is_empty() || !value_rem.is_empty() {
            return IpcResponse::err(ResultCode::KERNEL_INVALID_ARGUMENT);
        }
        if handle_chunks.len() != value_chunks.len() {
            return IpcResponse::err(HID_VIBRATION_ARRAY_SIZE_MISMATCH);
        }
        for v_chunk in value_chunks {
            let Some(val) = VibrationValue::from_le_bytes(v_chunk, 0) else {
                return IpcResponse::err(ResultCode::KERNEL_INVALID_ARGUMENT);
            };
            if !val.is_finite() {
                return IpcResponse::err(ResultCode::KERNEL_INVALID_ARGUMENT);
            }
        }
        let mut staged: BTreeMap<u32, VibrationValue> = BTreeMap::new();
        let mut new_keys = 0_usize;
        for (h_chunk, v_chunk) in handle_chunks.iter().zip(value_chunks.iter()) {
            let handle = u32::from_le_bytes(*h_chunk);
            let Some(val) = VibrationValue::from_le_bytes(v_chunk, 0) else {
                return IpcResponse::err(ResultCode::KERNEL_INVALID_ARGUMENT);
            };
            if !self.vibration_values.contains_key(&handle) && !staged.contains_key(&handle) {
                new_keys = new_keys.saturating_add(1);
                if self.vibration_values.len().saturating_add(new_keys)
                    > MAX_ACTIVE_VIBRATION_DEVICES
                {
                    return IpcResponse::err(ResultCode::KERNEL_OUT_OF_RESOURCE);
                }
            }
            staged.insert(handle, val);
        }
        for (handle, val) in staged {
            let effective = if self.has_flag(HID_FLAG_VIBRATION_PERMITTED) {
                val
            } else {
                VibrationValue::DEFAULT
            };
            self.vibration_values.insert(handle, effective);
        }
        IpcResponse::ok()
    }

    fn check_native_input_aruid(ctx: &IpcContext<'_>, aruid: u64) -> Result<(), ResultCode> {
        if aruid == 0 || aruid == ctx.process_id() {
            Ok(())
        } else {
            Err(ResultCode::from_raw(0x60A))
        }
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "one parameter per field of the registration"
    )]
    fn register_native_input_memory(
        &mut self,
        ctx: &mut IpcContext<'_>,
        req: &IpcRequest<'_>,
        mode: u8,
        parameter0: u32,
        parameter1: u32,
        parameter2: u32,
        aruid: u64,
        size: u64,
    ) -> IpcResponse {
        let eff_aruid = req.caller_pid.unwrap_or(aruid);
        if eff_aruid != ctx.process_id() {
            return IpcResponse::err(ResultCode::KERNEL_INVALID_HANDLE);
        }
        let Some(ResolvedHandle::Object(obj_h)) = req.copy_handles.first().copied() else {
            return IpcResponse::err(ResultCode::KERNEL_INVALID_HANDLE);
        };
        let Some(tmem) = ctx.transfer_memory_info(obj_h) else {
            return IpcResponse::err(ResultCode::KERNEL_INVALID_HANDLE);
        };
        if mode > 1 || size == 0 || size != tmem.size.get() || size > MAX_NATIVE_INPUT_MEMORY_SIZE {
            return IpcResponse::err(ResultCode::KERNEL_INVALID_SIZE);
        }
        let Ok(mut guard) = self.shared.inner.lock() else {
            return IpcResponse::err(ResultCode::KERNEL_INVALID_STATE);
        };
        if guard.native_input_memories.len() >= MAX_NATIVE_INPUT_MEMORY_REGISTRATIONS {
            return IpcResponse::err(ResultCode::KERNEL_OUT_OF_RESOURCE);
        }
        if guard
            .native_input_memories
            .iter()
            .any(|reg| reg.tmem_handle == obj_h)
        {
            return IpcResponse::err(ResultCode::KERNEL_INVALID_STATE);
        }
        if let Err(rc) = ctx.acquire_service_ref(obj_h) {
            return IpcResponse::err(rc);
        }
        guard
            .native_input_memories
            .push(NativeInputMemoryRegistration {
                tmem_handle: obj_h,
                aruid: eff_aruid,
                size,
                mode,
                parameter0,
                parameter1,
                parameter2,
                merged_source_types: 0,
                jcms_button_configurations: [0; 2],
            });
        self.owned_native_input_tmem.push(obj_h);
        IpcResponse::ok()
    }

    #[expect(clippy::too_many_lines, reason = "one arm per IPC command")]
    fn handle_nx2_native_input_cmd(
        &mut self,
        ctx: &mut IpcContext<'_>,
        req: &IpcRequest<'_>,
    ) -> IpcResponse {
        const INVALID_FLAGS_LO: ResultCode = ResultCode::from_raw(0x0028_5ACA);
        const INVALID_FLAGS_HI: ResultCode = ResultCode::from_raw(0x0028_5CCA);

        match req.cmd_id {
            138 | 3143 => {
                let (Some(aruid), Some(_value)) =
                    (read_u64_le(req.raw_in, 0), read_u64_le(req.raw_in, 8))
                else {
                    return IpcResponse::err(ResultCode::CMIF_INVALID_IN_RAW_SIZE);
                };
                match Self::check_native_input_aruid(ctx, aruid) {
                    Ok(()) => IpcResponse::ok(),
                    Err(rc) => IpcResponse::err(rc),
                }
            }
            213 => {
                if req.raw_in.len() < 32 {
                    return IpcResponse::err(ResultCode::CMIF_INVALID_IN_RAW_SIZE);
                }
                let Some(aruid) = read_u64_le(req.raw_in, 24) else {
                    return IpcResponse::err(ResultCode::CMIF_INVALID_IN_RAW_SIZE);
                };
                match Self::check_native_input_aruid(ctx, aruid) {
                    Ok(()) => IpcResponse::ok(),
                    Err(rc) => IpcResponse::err(rc),
                }
            }
            214 => {
                let (Some(&[f0, f1]), true) =
                    (req.raw_in.first_chunk::<2>(), req.raw_in.len() >= 16)
                else {
                    return IpcResponse::err(ResultCode::CMIF_INVALID_IN_RAW_SIZE);
                };
                let flags = u16::from_le_bytes([f0, f1]);
                if flags != 0 && flags != 2 {
                    return IpcResponse::err(ResultCode::KERNEL_NOT_IMPLEMENTED);
                }
                self.handle_send_vibration_values(req)
            }
            220 => {
                let (Some(_val), Some(aruid)) =
                    (read_u32_le(req.raw_in, 0), read_u64_le(req.raw_in, 8))
                else {
                    return IpcResponse::err(ResultCode::CMIF_INVALID_IN_RAW_SIZE);
                };
                match Self::check_native_input_aruid(ctx, aruid) {
                    Ok(()) => IpcResponse::ok_raw(vec![0]),
                    Err(rc) => IpcResponse::err(rc),
                }
            }
            3110 => {
                let (Some(aruid), Some(size)) =
                    (read_u64_le(req.raw_in, 0), read_u64_le(req.raw_in, 8))
                else {
                    return IpcResponse::err(ResultCode::CMIF_INVALID_IN_RAW_SIZE);
                };
                self.register_native_input_memory(ctx, req, 1, 0, 0, 0, aruid, size)
            }
            3111 | 3131 => {
                let Some(aruid) = read_u64_le(req.raw_in, 0) else {
                    return IpcResponse::err(ResultCode::CMIF_INVALID_IN_RAW_SIZE);
                };
                match Self::check_native_input_aruid(ctx, aruid) {
                    Ok(()) => IpcResponse::ok(),
                    Err(rc) => IpcResponse::err(rc),
                }
            }
            3112 | 3113 => {
                let (Some(flags), Some(aruid)) =
                    (read_u32_le(req.raw_in, 0), read_u64_le(req.raw_in, 8))
                else {
                    return IpcResponse::err(ResultCode::CMIF_INVALID_IN_RAW_SIZE);
                };
                if let Err(rc) = Self::check_native_input_aruid(ctx, aruid) {
                    return IpcResponse::err(rc);
                }
                if (flags & 0xF8) != 0 {
                    return IpcResponse::err(INVALID_FLAGS_LO);
                }
                if (flags & 0xFE00) != 0 {
                    return IpcResponse::err(INVALID_FLAGS_HI);
                }
                IpcResponse::ok()
            }
            3132 | 3135 => {
                let Some(aruid) = read_u64_le(req.raw_in, 8) else {
                    return IpcResponse::err(ResultCode::CMIF_INVALID_IN_RAW_SIZE);
                };
                match Self::check_native_input_aruid(ctx, aruid) {
                    Ok(()) => IpcResponse::ok(),
                    Err(rc) => IpcResponse::err(rc),
                }
            }
            3133 => {
                let Some(aruid) = read_u64_le(req.raw_in, 0) else {
                    return IpcResponse::err(ResultCode::CMIF_INVALID_IN_RAW_SIZE);
                };
                match Self::check_native_input_aruid(ctx, aruid) {
                    Ok(()) => IpcResponse::ok_raw(0_u64.to_le_bytes().to_vec()),
                    Err(rc) => IpcResponse::err(rc),
                }
            }
            3136 | 3137 => {
                let (Some(aruid), Some(config)) =
                    (read_u64_le(req.raw_in, 0), read_u64_le(req.raw_in, 8))
                else {
                    return IpcResponse::err(ResultCode::CMIF_INVALID_IN_RAW_SIZE);
                };
                let eff_aruid = req.caller_pid.unwrap_or(aruid);
                let side = usize::from(req.cmd_id == 3137);
                let Ok(mut guard) = self.shared.inner.lock() else {
                    return IpcResponse::err(ResultCode::KERNEL_INVALID_STATE);
                };
                let Some(reg) = guard
                    .native_input_memories
                    .iter_mut()
                    .find(|r| r.aruid == eff_aruid && r.mode == 0)
                else {
                    return IpcResponse::err(ResultCode::KERNEL_NOT_FOUND);
                };
                let Some(slot) = reg.jcms_button_configurations.get_mut(side) else {
                    return IpcResponse::err(ResultCode::KERNEL_INVALID_STATE);
                };
                *slot = config;
                IpcResponse::ok()
            }
            3138 => {
                let (Some(source_types), Some(aruid)) =
                    (read_u32_le(req.raw_in, 0), read_u64_le(req.raw_in, 8))
                else {
                    return IpcResponse::err(ResultCode::CMIF_INVALID_IN_RAW_SIZE);
                };
                if (source_types & !6) != 0 {
                    return IpcResponse::err(ResultCode::KERNEL_INVALID_COMBINATION);
                }
                let eff_aruid = req.caller_pid.unwrap_or(aruid);
                let Ok(mut guard) = self.shared.inner.lock() else {
                    return IpcResponse::err(ResultCode::KERNEL_INVALID_STATE);
                };
                let Some(reg) = guard
                    .native_input_memories
                    .iter_mut()
                    .find(|r| r.aruid == eff_aruid && r.mode == 0)
                else {
                    return IpcResponse::err(ResultCode::KERNEL_NOT_FOUND);
                };
                reg.merged_source_types = source_types;
                IpcResponse::ok()
            }
            3139 => {
                let (Some(&mode), Some(p0), Some(p1), Some(p2), Some(aruid), Some(size)) = (
                    req.raw_in.first(),
                    read_u32_le(req.raw_in, 4),
                    read_u32_le(req.raw_in, 8),
                    read_u32_le(req.raw_in, 12),
                    read_u64_le(req.raw_in, 16),
                    read_u64_le(req.raw_in, 24),
                ) else {
                    return IpcResponse::err(ResultCode::CMIF_INVALID_IN_RAW_SIZE);
                };
                self.register_native_input_memory(ctx, req, mode, p0, p1, p2, aruid, size)
            }
            3150 => {
                if read_u64_le(req.raw_in, 0).is_none() {
                    return IpcResponse::err(ResultCode::CMIF_INVALID_IN_RAW_SIZE);
                }
                IpcResponse::ok()
            }
            3140 | 3141 => {
                let (Some(aruid), Some(_val)) =
                    (read_u64_le(req.raw_in, 8), read_u64_le(req.raw_in, 16))
                else {
                    return IpcResponse::err(ResultCode::CMIF_INVALID_IN_RAW_SIZE);
                };
                match Self::check_native_input_aruid(ctx, aruid) {
                    Ok(()) => IpcResponse::ok(),
                    Err(rc) => IpcResponse::err(rc),
                }
            }
            3142 => {
                let Some(aruid) = read_u64_le(req.raw_in, 16) else {
                    return IpcResponse::err(ResultCode::CMIF_INVALID_IN_RAW_SIZE);
                };
                match Self::check_native_input_aruid(ctx, aruid) {
                    Ok(()) => IpcResponse::ok(),
                    Err(rc) => IpcResponse::err(rc),
                }
            }
            _ => IpcResponse::err(ResultCode::KERNEL_NOT_IMPLEMENTED),
        }
    }
}

impl ServiceHandler for HidServer {
    crate::ipc::saved_service!(HidServer);

    fn service_name(&self) -> &'static str {
        "hid"
    }

    fn interface_name(&self) -> &'static str {
        "hid::IHidServer"
    }

    fn command_table(&self) -> &'static [ServiceCmdMeta] {
        HID_SERVER_COMMANDS
    }

    fn handle_request(&mut self, ctx: &mut IpcContext<'_>, req: &IpcRequest<'_>) -> IpcResponse {
        match req.cmd_id {
            0 => {
                if req.caller_pid.is_none() {
                    return IpcResponse::err(ResultCode::KERNEL_INVALID_ARGUMENT);
                }
                let Some(aruid) = read_u64_le(req.raw_in, 0) else {
                    return IpcResponse::err(ResultCode::CMIF_INVALID_IN_RAW_SIZE);
                };
                IpcResponse {
                    result: ResultCode::SUCCESS,
                    raw_out: Vec::new(),
                    out_buffers_b: Vec::new(),
                    out_buffers_c: Vec::new(),
                    out_objects: vec![OutObject::Interface(Box::new(AppletResource::new(aruid)))],
                    always_move_handles: false,
                }
            }
            11 => {
                ctx.record_stub_ok(self.interface_name(), req.cmd_id);
                IpcResponse::ok()
            }
            1
            | 21
            | 31
            | 100..=104
            | 106..=109
            | 120..=136
            | 522
            | 523
            | 525
            | 527
            | 1000..=1004 => self.handle_npad_config(ctx, req),
            62 | 65 => self.handle_get_sixaxis_lifo_handle(ctx, req),
            60 | 61 | 63 | 64 | 66..=72 | 79..=85 | 87..=89 | 300..=307 | 310 => {
                self.handle_sixaxis_cmd(req)
            }
            91 => {
                if req.raw_in.len() < 16 {
                    return IpcResponse::err(ResultCode::CMIF_INVALID_IN_RAW_SIZE);
                }
                self.set_flag(HID_FLAG_GESTURE_ACTIVATED, true);
                IpcResponse::ok()
            }
            92 => IpcResponse::ok(),
            // GetVibrationDeviceInfo (200): returns 8-byte VibrationDeviceInfo (LinearResonantActuator, None).
            200 => {
                if req.raw_in.len() < 4 {
                    return IpcResponse::err(ResultCode::CMIF_INVALID_IN_RAW_SIZE);
                }
                let mut out = Vec::with_capacity(8);
                out.extend_from_slice(&1_u32.to_le_bytes()); // LinearResonantActuator
                out.extend_from_slice(&0_u32.to_le_bytes()); // VibrationDevicePosition::None
                IpcResponse::ok_raw(out)
            }
            // SendVibrationValue (201): validates and stores per-device vibration state.
            201 => self.handle_send_vibration_value(req),
            // GetActualVibrationValue (202): returns stored (or neutral default) 16-byte VibrationValue.
            202 => self.handle_get_actual_vibration_value(req),
            // CreateActiveVibrationDeviceList (203): spawns `hid::IActiveVibrationDeviceList`.
            203 => IpcResponse {
                result: ResultCode::SUCCESS,
                raw_out: Vec::new(),
                out_buffers_b: Vec::new(),
                out_buffers_c: Vec::new(),
                out_objects: vec![OutObject::Interface(Box::new(
                    ActiveVibrationDeviceList::new(),
                ))],
                always_move_handles: false,
            },
            // PermitVibration (204): sets session vibration permission flag.
            204 => {
                let Some(&flag) = req.raw_in.first() else {
                    return IpcResponse::err(ResultCode::CMIF_INVALID_IN_RAW_SIZE);
                };
                self.set_flag(HID_FLAG_VIBRATION_PERMITTED, flag != 0);
                IpcResponse::ok()
            }
            // IsVibrationPermitted (205): returns current vibration permission boolean.
            205 => IpcResponse::ok_raw(vec![u8::from(self.has_flag(HID_FLAG_VIBRATION_PERMITTED))]),
            // SendVibrationValues (206): validates and stores batched per-device vibration state.
            206 => self.handle_send_vibration_values(req),
            // SendVibrationGcErmCommand (207): stores GC ERM command for device handle (capped).
            207 => {
                let (Some(handle), Some(cmd)) =
                    (read_u32_le(req.raw_in, 0), read_u64_le(req.raw_in, 16))
                else {
                    return IpcResponse::err(ResultCode::CMIF_INVALID_IN_RAW_SIZE);
                };
                if !self.gc_erm_commands.contains_key(&handle)
                    && self.gc_erm_commands.len() >= MAX_ACTIVE_VIBRATION_DEVICES
                {
                    return IpcResponse::err(ResultCode::KERNEL_OUT_OF_RESOURCE);
                }
                self.gc_erm_commands.insert(handle, cmd);
                IpcResponse::ok()
            }
            // GetActualVibrationGcErmCommand (208): returns stored GC ERM command.
            208 => {
                let Some(handle) = read_u32_le(req.raw_in, 0) else {
                    return IpcResponse::err(ResultCode::CMIF_INVALID_IN_RAW_SIZE);
                };
                let cmd = self.gc_erm_commands.get(&handle).copied().unwrap_or(0);
                IpcResponse::ok_raw(cmd.to_le_bytes().to_vec())
            }
            // BeginPermitVibrationSession (209).
            209 => {
                if read_u64_le(req.raw_in, 0).is_none() {
                    return IpcResponse::err(ResultCode::CMIF_INVALID_IN_RAW_SIZE);
                }
                self.set_flag(HID_FLAG_PERMIT_VIBRATION_SESSION_ACTIVE, true);
                IpcResponse::ok()
            }
            // EndPermitVibrationSession (210).
            210 => {
                self.set_flag(HID_FLAG_PERMIT_VIBRATION_SESSION_ACTIVE, false);
                IpcResponse::ok()
            }
            // IsVibrationDeviceMounted (211): returns mounted = true.
            211 => {
                if read_u32_le(req.raw_in, 0).is_none() {
                    return IpcResponse::err(ResultCode::CMIF_INVALID_IN_RAW_SIZE);
                }
                IpcResponse::ok_raw(vec![1])
            }
            // SendVibrationValueInBool (212).
            212 => {
                if req.raw_in.len() < 16 {
                    return IpcResponse::err(ResultCode::CMIF_INVALID_IN_RAW_SIZE);
                }
                IpcResponse::ok()
            }
            // Switch 2 (NX2) native input / vibration commands.
            138 | 213 | 214 | 220 | 3110..=3113 | 3131..=3133 | 3135..=3143 | 3150 => {
                self.handle_nx2_native_input_cmd(ctx, req)
            }
            // IsUsbFullKeyControllerEnabled (400): returns false.
            400 => IpcResponse::ok_raw(vec![0]),
            _ => {
                ctx.record_unimplemented(self.interface_name(), req.cmd_id, req);
                IpcResponse::err(ResultCode::KERNEL_NOT_IMPLEMENTED)
            }
        }
    }

    fn on_close(&mut self, ctx: &mut IpcContext<'_>) {
        for (_, obj_h) in std::mem::take(&mut self.npad_style_update_events) {
            if let Ok(mut guard) = self.shared.inner.lock() {
                guard.style_update_events.retain(|&event| event != obj_h);
            }
            let _ = ctx.release_service_ref(obj_h);
        }
        if let Some(obj_h) = self.sixaxis_lifo_shm.take() {
            let _ = ctx.release_service_ref(obj_h);
        }
        let drained: Vec<KernelObjectHandle> = std::mem::take(&mut self.owned_native_input_tmem);
        if !drained.is_empty() {
            if let Ok(mut guard) = self.shared.inner.lock() {
                guard
                    .native_input_memories
                    .retain(|reg| !drained.contains(&reg.tmem_handle));
            }
            for obj_h in drained {
                let _ = ctx.release_service_ref(obj_h);
            }
        }
    }
}

/// Horizon OS `hid::IAppletResource` sub-interface owning a persistent `KSharedMemory` handle.
#[derive(Debug, viberden_state::SaveState)]
pub struct AppletResource {
    aruid: u64,
    shm_handle: Option<KernelObjectHandle>,
}

impl AppletResource {
    /// Creates a new `hid::IAppletResource` for `aruid`.
    #[must_use]
    pub const fn new(aruid: u64) -> Self {
        Self {
            aruid,
            shm_handle: None,
        }
    }

    /// Returns the Applet Resource User ID (`ARUID`) bound to this resource.
    #[must_use]
    pub const fn aruid(&self) -> u64 {
        self.aruid
    }

    fn handle_get_shared_memory_handle(&mut self, ctx: &mut IpcContext<'_>) -> IpcResponse {
        let obj_h = if let Some(existing) = self.shm_handle {
            existing
        } else {
            let Some(paddr) = ctx.hid_shared_memory_paddr() else {
                return IpcResponse::err(ResultCode::KERNEL_INVALID_STATE);
            };
            let shm = KSharedMemory {
                paddr,
                size: ByteLen::new(HID_SHARED_MEMORY_SIZE as u64),
                owner_permission: MemoryPermission::READ_WRITE,
                user_permission: MemoryPermission::READ,
            };
            match ctx.create_owned_shared_memory(shm) {
                Ok(h) => {
                    self.shm_handle = Some(h);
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

impl ServiceHandler for AppletResource {
    crate::ipc::saved_service!(AppletResource);

    fn service_name(&self) -> &'static str {
        "hid"
    }

    fn interface_name(&self) -> &'static str {
        "hid::IAppletResource"
    }

    fn command_table(&self) -> &'static [ServiceCmdMeta] {
        HID_APPLET_RESOURCE_COMMANDS
    }

    fn handle_request(&mut self, ctx: &mut IpcContext<'_>, req: &IpcRequest<'_>) -> IpcResponse {
        if req.cmd_id == 0 {
            self.handle_get_shared_memory_handle(ctx)
        } else {
            ctx.record_unimplemented(self.interface_name(), req.cmd_id, req);
            IpcResponse::err(ResultCode::KERNEL_NOT_IMPLEMENTED)
        }
    }

    fn on_close(&mut self, ctx: &mut IpcContext<'_>) {
        if let Some(obj_h) = self.shm_handle.take() {
            let _ = ctx.release_service_ref(obj_h);
        }
    }
}

/// Horizon OS `hid::IActiveVibrationDeviceList` sub-interface tracking activated vibration handles.
#[derive(Debug, Default, viberden_state::SaveState)]
pub struct ActiveVibrationDeviceList {
    handles: Vec<u32>,
}

impl ActiveVibrationDeviceList {
    /// Creates a new empty [`ActiveVibrationDeviceList`].
    #[must_use]
    pub const fn new() -> Self {
        Self {
            handles: Vec::new(),
        }
    }

    /// Returns the number of unique activated vibration device handles.
    #[must_use]
    pub const fn len(&self) -> usize {
        self.handles.len()
    }

    /// Returns `true` if no vibration devices have been activated yet.
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.handles.is_empty()
    }
}

impl ServiceHandler for ActiveVibrationDeviceList {
    crate::ipc::saved_service!(ActiveVibrationDeviceList);

    fn service_name(&self) -> &'static str {
        "hid"
    }

    fn interface_name(&self) -> &'static str {
        "hid::IActiveVibrationDeviceList"
    }

    fn command_table(&self) -> &'static [ServiceCmdMeta] {
        HID_ACTIVE_VIBRATION_DEVICE_LIST_COMMANDS
    }

    fn handle_request(&mut self, ctx: &mut IpcContext<'_>, req: &IpcRequest<'_>) -> IpcResponse {
        if req.cmd_id != 0 {
            ctx.record_unimplemented(self.interface_name(), req.cmd_id, req);
            return IpcResponse::err(ResultCode::KERNEL_NOT_IMPLEMENTED);
        }
        let Some(handle) = read_u32_le(req.raw_in, 0) else {
            return IpcResponse::err(ResultCode::CMIF_INVALID_IN_RAW_SIZE);
        };
        if !self.handles.contains(&handle) {
            if self.handles.len() >= MAX_ACTIVE_VIBRATION_DEVICES {
                return IpcResponse::err(ResultCode::KERNEL_OUT_OF_RESOURCE);
            }
            self.handles.push(handle);
        }
        IpcResponse::ok()
    }
}

fn read_u32_le(bytes: &[u8], offset: usize) -> Option<u32> {
    let end = offset.checked_add(4)?;
    let slice = bytes.get(offset..end)?;
    let arr: [u8; 4] = slice.try_into().ok()?;
    Some(u32::from_le_bytes(arr))
}

fn read_u64_le(bytes: &[u8], offset: usize) -> Option<u64> {
    let end = offset.checked_add(8)?;
    let slice = bytes.get(offset..end)?;
    let arr: [u8; 8] = slice.try_into().ok()?;
    Some(u64::from_le_bytes(arr))
}

#[cfg(test)]
mod tests {
    use viberden_hw_spec::PlatformFacts;

    use super::*;
    use crate::handle_table::ResolvedHandle;
    use crate::ipc::{IpcBridge, IpcRouter, ServiceGapKind};
    use crate::kernel_objects::KObject;
    use crate::services::test_harness::{
        HID_SHM_PADDR, MockGuestMem, build_cmif_req, make_kernel, open_direct_session,
        resolve_move_session, send_cmif,
    };

    #[test]
    fn hid_applet_resource_shmem_lifecycle_and_pad_configure_stubs() {
        let (mut kernel, caller) = make_kernel(PlatformFacts::SWITCH1);
        let mut router = IpcRouter::new().expect("router");
        router.set_hid_shared_memory_paddr(Some(HID_SHM_PADDR));
        router
            .registry_mut()
            .register("hid", || Box::new(HidServer::new()))
            .expect("register hid");
        let (_gh, hid_sess) = open_direct_session(&mut kernel, &mut router, "hid");
        let mut mem = MockGuestMem::new();

        // CreateAppletResource (0) validation: missing send_pid and truncated raw_in fail.
        assert_eq!(
            send_cmif(
                &mut router,
                &mut kernel,
                caller,
                hid_sess,
                &mut mem,
                &build_cmif_req(false, &[], &[], &[], &[], &[], 0, &0x42_u64.to_le_bytes()),
            )
            .result,
            ResultCode::KERNEL_INVALID_ARGUMENT
        );
        assert_eq!(
            send_cmif(
                &mut router,
                &mut kernel,
                caller,
                hid_sess,
                &mut mem,
                &build_cmif_req(true, &[], &[], &[], &[], &[], 0, &[]),
            )
            .result,
            ResultCode::CMIF_INVALID_IN_RAW_SIZE
        );
        assert_eq!(
            read_u64_le(&0x1122_3344_5566_7788_u64.to_le_bytes(), 0),
            Some(0x1122_3344_5566_7788)
        );
        assert_eq!(read_u64_le(&[0u8; 7], 0), None);
        assert_eq!(AppletResource::new(0x42).aruid(), 0x42);

        // CreateAppletResource (0) -> IAppletResource
        let create_req = build_cmif_req(true, &[], &[], &[], &[], &[], 0, &0x42_u64.to_le_bytes());
        let resp = send_cmif(
            &mut router,
            &mut kernel,
            caller,
            hid_sess,
            &mut mem,
            &create_req,
        );
        assert_eq!(resp.result, ResultCode::SUCCESS);
        let res_sess = resolve_move_session(&kernel, resp.move_handles[0]);

        // GetSharedMemoryHandle (0) -> persistent owned KSharedMemory (0x40000 B, Perm_R user).
        let shm_req = build_cmif_req(false, &[], &[], &[], &[], &[], 0, &[]);
        let r1 = send_cmif(
            &mut router,
            &mut kernel,
            caller,
            res_sess,
            &mut mem,
            &shm_req,
        );
        assert_eq!(r1.result, ResultCode::SUCCESS);
        let gh1 = r1.copy_handles[0];
        let obj1 = match kernel.handle_table().resolve(gh1).expect("resolve") {
            ResolvedHandle::Object(o) => o,
            other => panic!("expected SharedMemory, got {other:?}"),
        };
        match kernel.objects().get(obj1).expect("obj") {
            KObject::SharedMemory(shm) => {
                assert_eq!(shm.paddr, HID_SHM_PADDR);
                assert_eq!(shm.size, ByteLen::new(0x40000));
                assert_eq!(shm.user_permission, MemoryPermission::READ);
            }
            other => panic!("expected SharedMemory, got {other:?}"),
        }

        // Closing guest handle keeps service-owned object alive for redelivery.
        let _ = kernel.dispatch_svc(
            caller,
            crate::svc::SvcRequest::CloseHandle { handle: gh1 },
            None,
        );
        assert!(kernel.objects().get(obj1).is_ok());
        let r2 = send_cmif(
            &mut router,
            &mut kernel,
            caller,
            res_sess,
            &mut mem,
            &shm_req,
        );
        let gh2 = r2.copy_handles[0];
        let obj2 = match kernel.handle_table().resolve(gh2).expect("resolve") {
            ResolvedHandle::Object(o) => o,
            other => panic!("expected SharedMemory, got {other:?}"),
        };
        assert_eq!(obj1, obj2);

        // Close guest copy + reclaim IAppletResource -> on_close reclaims kernel slot.
        let _ = kernel.dispatch_svc(
            caller,
            crate::svc::SvcRequest::CloseHandle { handle: gh2 },
            None,
        );
        router.reclaim_session(&mut kernel, res_sess);
        assert!(kernel.objects().get(obj1).is_err());

        // ActivateTouchScreen (11) stays StubOkCommand; padConfigureInput commands are Implemented.
        let touch_req = build_cmif_req(true, &[], &[], &[], &[], &[], 11, &[0u8; 8]);
        assert_eq!(
            send_cmif(
                &mut router,
                &mut kernel,
                caller,
                hid_sess,
                &mut mem,
                &touch_req
            )
            .result,
            ResultCode::SUCCESS
        );
        assert!(
            router
                .gaps()
                .ranked_entries()
                .into_iter()
                .any(|e| e.key.cmd_id == 11 && e.key.gap_kind == ServiceGapKind::StubOkCommand)
        );
        for cmd_id in [100_u32, 102, 103, 109, 120, 122] {
            let req = build_cmif_req(true, &[], &[], &[], &[], &[], cmd_id, &[0u8; 16]);
            let resp = send_cmif(&mut router, &mut kernel, caller, hid_sess, &mut mem, &req);
            assert_eq!(resp.result, ResultCode::SUCCESS);
        }
    }

    #[test]
    fn hid_npad_shared_memory_has_two_consecutive_untorn_states_per_entry() {
        let shm = encode_hid_shared_memory();
        assert_eq!(shm.len(), HID_SHARED_MEMORY_SIZE);

        for entry_idx in 0..HID_NPAD_ENTRY_COUNT {
            let entry_base = HID_NPAD_SHM_OFFSET + entry_idx * HID_NPAD_ENTRY_STRIDE;
            let style =
                u32::from_le_bytes(shm[entry_base..entry_base + 4].try_into().expect("u32"));
            assert_eq!(style, u32::from(entry_idx == 0));

            for lifo_idx in 0..HID_NPAD_GENERIC_LIFO_COUNT {
                let lifo_base =
                    entry_base + HID_NPAD_FIRST_LIFO_OFFSET + lifo_idx * HID_NPAD_GENERIC_LIFO_SIZE;
                let total = i64::from_le_bytes(
                    shm[lifo_base + 0x08..lifo_base + 0x10]
                        .try_into()
                        .expect("i64"),
                );
                let tail = i64::from_le_bytes(
                    shm[lifo_base + 0x10..lifo_base + 0x18]
                        .try_into()
                        .expect("i64"),
                );
                let count = i64::from_le_bytes(
                    shm[lifo_base + 0x18..lifo_base + 0x20]
                        .try_into()
                        .expect("i64"),
                );
                assert_eq!(total, HID_LIFO_TOTAL_BUFFER_COUNT);
                assert_eq!(tail, 1);
                assert_eq!(count, 2);

                let s0_base = lifo_base + 0x20;
                let s1_base = s0_base + HID_NPAD_ATOMIC_STORAGE_SIZE;
                let outer0 = i64::from_le_bytes(shm[s0_base..s0_base + 8].try_into().expect("i64"));
                let inner0 =
                    i64::from_le_bytes(shm[s0_base + 8..s0_base + 16].try_into().expect("i64"));
                let outer1 = i64::from_le_bytes(shm[s1_base..s1_base + 8].try_into().expect("i64"));
                let inner1 =
                    i64::from_le_bytes(shm[s1_base + 8..s1_base + 16].try_into().expect("i64"));
                assert_eq!(inner0, 1);
                assert_eq!(inner1, 2);
                assert_eq!(outer0, inner0 * 2);
                assert_eq!(outer1, inner1 * 2);
                assert_eq!(inner1 - inner0, 1);
            }
        }
    }

    /// Builds a valid CMIF Request message with zero `raw_in` bytes (`pad_before = 8`,
    /// `SFCI` = 16 bytes, `pad_after = 0`), exercising `CMIF_INVALID_IN_RAW_SIZE` guards
    /// for small (`1..=4` byte) command payloads.
    fn build_unpadded_empty_cmif(cmd_id: u32) -> [u8; 256] {
        let mut buf = [0_u8; 256];
        // Header word 0: type = 4 (Request), 0 buffers.
        buf[0..4].copy_from_slice(&4_u32.to_le_bytes());
        // Header word 1: raw_data_words = 6 (2 words pad_before + 4 words SFCI header).
        buf[4..8].copy_from_slice(&6_u32.to_le_bytes());
        // 16-byte SFCI header at offset 16: magic, version=0, cmd_id, token=0.
        buf[16..20].copy_from_slice(b"SFCI");
        buf[24..28].copy_from_slice(&cmd_id.to_le_bytes());
        buf
    }

    struct HidTestEnv {
        kernel: crate::svc::KernelState,
        caller: viberden_types::KernelObjectHandle,
        router: IpcRouter,
        hid_sess: viberden_types::KernelObjectHandle,
        mem: MockGuestMem,
    }

    impl HidTestEnv {
        fn new() -> Self {
            let (mut kernel, caller) = make_kernel(PlatformFacts::SWITCH1);
            let mut router = IpcRouter::new().unwrap();
            router
                .registry_mut()
                .register("hid", || Box::new(HidServer::default()))
                .unwrap();
            let (_gh, hid_sess) = open_direct_session(&mut kernel, &mut router, "hid");
            Self {
                kernel,
                caller,
                router,
                hid_sess,
                mem: MockGuestMem::new(),
            }
        }

        fn cmd(
            &mut self,
            cmd_id: u32,
            raw_in: &[u8],
        ) -> crate::services::test_harness::DecodedCmifResp {
            let req = build_cmif_req(false, &[], &[], &[], &[], &[], cmd_id, raw_in);
            send_cmif(
                &mut self.router,
                &mut self.kernel,
                self.caller,
                self.hid_sess,
                &mut self.mem,
                &req,
            )
        }

        fn cmd_206_x(&mut self, h_bytes: &[u8], v_bytes: &[u8]) -> ResultCode {
            use crate::ipc::wire::BufferDescriptorX;
            use crate::services::test_harness::BUF_X0_VA;
            let v_va = BUF_X0_VA.saturating_add(u64::try_from(h_bytes.len()).unwrap().max(0x400));
            self.mem.write_raw(BUF_X0_VA, h_bytes);
            self.mem.write_raw(v_va, v_bytes);
            let x = [
                BufferDescriptorX {
                    counter: 0,
                    size: u16::try_from(h_bytes.len()).unwrap(),
                    address: BUF_X0_VA,
                },
                BufferDescriptorX {
                    counter: 1,
                    size: u16::try_from(v_bytes.len()).unwrap(),
                    address: v_va,
                },
            ];
            let req = build_cmif_req(false, &[], &x, &[], &[], &[], 206, &[]);
            send_cmif(
                &mut self.router,
                &mut self.kernel,
                self.caller,
                self.hid_sess,
                &mut self.mem,
                &req,
            )
            .result
        }
    }

    #[test]
    fn hid_vibration_commands_and_active_vibration_device_list() {
        let (mut kernel, caller) = make_kernel(PlatformFacts::SWITCH1);
        let mut router = IpcRouter::new().unwrap();
        router
            .registry_mut()
            .register("hid", || Box::new(HidServer::default()))
            .unwrap();
        let (_gh, hid_sess) = open_direct_session(&mut kernel, &mut router, "hid");
        let mut mem = MockGuestMem::new();

        // GetVibrationDeviceInfo (200)
        assert_eq!(
            send_cmif(
                &mut router,
                &mut kernel,
                caller,
                hid_sess,
                &mut mem,
                &build_unpadded_empty_cmif(200),
            )
            .result,
            ResultCode::CMIF_INVALID_IN_RAW_SIZE
        );
        // Exact 4-byte raw_in (no trailing CMIF padding) also succeeds.
        let mut exact4 = build_unpadded_empty_cmif(200);
        exact4[4..8].copy_from_slice(&7_u32.to_le_bytes());
        exact4[32..36].copy_from_slice(&1_u32.to_le_bytes());
        assert_eq!(
            send_cmif(
                &mut router,
                &mut kernel,
                caller,
                hid_sess,
                &mut mem,
                &exact4
            )
            .result,
            ResultCode::SUCCESS
        );
        let info = send_cmif(
            &mut router,
            &mut kernel,
            caller,
            hid_sess,
            &mut mem,
            &build_cmif_req(false, &[], &[], &[], &[], &[], 200, &1_u32.to_le_bytes()),
        );
        assert_eq!(info.result, ResultCode::SUCCESS);
        assert_eq!(&info.raw_out[0..4], &1_u32.to_le_bytes());
        assert_eq!(&info.raw_out[4..8], &0_u32.to_le_bytes());

        // SendVibrationValue (201) -> GetActualVibrationValue (202) round-trip + malformed rejection.
        let mut env = HidTestEnv::new();
        let sample = super::VibrationValue {
            amp_low: 0.5,
            freq_low: 170.0,
            amp_high: 0.25,
            freq_high: 310.0,
        };
        let mut send_in = Vec::with_capacity(20);
        send_in.extend_from_slice(&1_u32.to_le_bytes());
        send_in.extend_from_slice(&sample.to_le_bytes());
        assert_eq!(env.cmd(201, &send_in).result, ResultCode::SUCCESS);
        let actual_stored = env.cmd(202, &1_u32.to_le_bytes());
        assert_eq!(actual_stored.result, ResultCode::SUCCESS);
        assert_eq!(&actual_stored.raw_out[0..16], &sample.to_le_bytes());
        let actual_default = env.cmd(202, &9_u32.to_le_bytes());
        assert_eq!(actual_default.result, ResultCode::SUCCESS);
        assert_eq!(
            &actual_default.raw_out[0..16],
            &super::VibrationValue::DEFAULT.to_le_bytes()
        );
        assert_eq!(
            env.cmd(201, &[0_u8; 8]).result,
            ResultCode::CMIF_INVALID_IN_RAW_SIZE
        );
        assert_eq!(
            send_cmif(
                &mut env.router,
                &mut env.kernel,
                env.caller,
                env.hid_sess,
                &mut env.mem,
                &build_unpadded_empty_cmif(202),
            )
            .result,
            ResultCode::CMIF_INVALID_IN_RAW_SIZE
        );
        assert_eq!(
            env.cmd(206, &[]).result,
            ResultCode::CMIF_INVALID_IN_RAW_SIZE
        );
        assert_eq!(env.router.gaps().ranked_entries().len(), 0);

        // PermitVibration (204) & IsVibrationPermitted (205)
        assert_eq!(
            send_cmif(
                &mut router,
                &mut kernel,
                caller,
                hid_sess,
                &mut mem,
                &build_unpadded_empty_cmif(204),
            )
            .result,
            ResultCode::CMIF_INVALID_IN_RAW_SIZE
        );
        assert_eq!(
            send_cmif(
                &mut router,
                &mut kernel,
                caller,
                hid_sess,
                &mut mem,
                &build_cmif_req(false, &[], &[], &[], &[], &[], 205, &[]),
            )
            .raw_out[0],
            1
        );
        assert_eq!(
            send_cmif(
                &mut router,
                &mut kernel,
                caller,
                hid_sess,
                &mut mem,
                &build_cmif_req(false, &[], &[], &[], &[], &[], 204, &[0_u8, 0, 0, 0]),
            )
            .result,
            ResultCode::SUCCESS
        );
        assert_eq!(
            send_cmif(
                &mut router,
                &mut kernel,
                caller,
                hid_sess,
                &mut mem,
                &build_cmif_req(false, &[], &[], &[], &[], &[], 205, &[]),
            )
            .raw_out[0],
            0
        );
    }

    #[test]
    fn hid_active_vibration_device_list_dedup_and_cap() {
        let (mut kernel, caller) = make_kernel(PlatformFacts::SWITCH1);
        let mut router = IpcRouter::new().unwrap();
        router
            .registry_mut()
            .register("hid", || Box::new(HidServer::default()))
            .unwrap();
        let (_gh, hid_sess) = open_direct_session(&mut kernel, &mut router, "hid");
        let mut mem = MockGuestMem::new();

        // CreateActiveVibrationDeviceList (203) -> IActiveVibrationDeviceList::ActivateVibrationDevice (0)
        let list_resp = send_cmif(
            &mut router,
            &mut kernel,
            caller,
            hid_sess,
            &mut mem,
            &build_cmif_req(false, &[], &[], &[], &[], &[], 203, &[]),
        );
        assert_eq!(list_resp.result, ResultCode::SUCCESS);
        let list_sess = resolve_move_session(&kernel, list_resp.move_handles[0]);
        assert_eq!(
            send_cmif(
                &mut router,
                &mut kernel,
                caller,
                list_sess,
                &mut mem,
                &build_unpadded_empty_cmif(0),
            )
            .result,
            ResultCode::CMIF_INVALID_IN_RAW_SIZE
        );
        assert_eq!(
            send_cmif(
                &mut router,
                &mut kernel,
                caller,
                list_sess,
                &mut mem,
                &build_cmif_req(false, &[], &[], &[], &[], &[], 99, &[]),
            )
            .result,
            ResultCode::KERNEL_NOT_IMPLEMENTED
        );
        // Deduplication + exact MAX_ACTIVE_VIBRATION_DEVICES cap.
        for h in 0..super::MAX_ACTIVE_VIBRATION_DEVICES {
            let h_u32 = u32::try_from(h).unwrap();
            assert_eq!(
                send_cmif(
                    &mut router,
                    &mut kernel,
                    caller,
                    list_sess,
                    &mut mem,
                    &build_cmif_req(false, &[], &[], &[], &[], &[], 0, &h_u32.to_le_bytes()),
                )
                .result,
                ResultCode::SUCCESS
            );
        }
        // Duplicate existing handle succeeds even when full.
        assert_eq!(
            send_cmif(
                &mut router,
                &mut kernel,
                caller,
                list_sess,
                &mut mem,
                &build_cmif_req(false, &[], &[], &[], &[], &[], 0, &0_u32.to_le_bytes()),
            )
            .result,
            ResultCode::SUCCESS
        );
        // Distinct handle past cap fails closed.
        assert_eq!(
            send_cmif(
                &mut router,
                &mut kernel,
                caller,
                list_sess,
                &mut mem,
                &build_cmif_req(false, &[], &[], &[], &[], &[], 0, &999_u32.to_le_bytes()),
            )
            .result,
            ResultCode::KERNEL_OUT_OF_RESOURCE
        );

        let mut list = super::ActiveVibrationDeviceList::default();
        assert!(list.is_empty());
        assert_eq!(list.len(), 0);
        list.handles.push(7);
        assert!(!list.is_empty());
        assert_eq!(list.len(), 1);
        assert_eq!(list.service_name(), "hid");
        assert_eq!(list.interface_name(), "hid::IActiveVibrationDeviceList");
        assert_eq!(
            list.command_table().len(),
            super::HID_ACTIVE_VIBRATION_DEVICE_LIST_COMMANDS.len()
        );
        for cmd_id in 200..=206_u32 {
            assert!(
                super::HID_SERVER_COMMANDS
                    .iter()
                    .any(|m| m.cmd_id == cmd_id && m.status == ServiceCmdStatus::Implemented),
                "HID_SERVER_COMMANDS missing implemented cmd_id {cmd_id}"
            );
        }
    }

    #[test]
    fn hid_send_vibration_values_batch_roundtrip_and_validation() {
        use crate::ipc::wire::BufferDescriptorABW;
        use crate::services::test_harness::BUF_A0_VA;

        let mut env = HidTestEnv::new();
        let v1 = super::VibrationValue {
            amp_low: 0.4,
            freq_low: 150.0,
            amp_high: 0.6,
            freq_high: 300.0,
        };
        let v2 = super::VibrationValue {
            amp_low: 0.8,
            freq_low: 180.0,
            amp_high: 0.2,
            freq_high: 340.0,
        };
        let mut handles = Vec::new();
        handles.extend_from_slice(&10_u32.to_le_bytes());
        handles.extend_from_slice(&11_u32.to_le_bytes());
        let mut values = Vec::new();
        values.extend_from_slice(&v1.to_le_bytes());
        values.extend_from_slice(&v2.to_le_bytes());

        // Valid batch via HipcPointer (buffers_x) round-trips through cmd 202.
        assert_eq!(env.cmd_206_x(&handles, &values), ResultCode::SUCCESS);
        assert_eq!(
            &env.cmd(202, &10_u32.to_le_bytes()).raw_out[0..16],
            &v1.to_le_bytes()
        );
        assert_eq!(
            &env.cmd(202, &11_u32.to_le_bytes()).raw_out[0..16],
            &v2.to_le_bytes()
        );

        // Valid batch via MapAlias fallback (buffers_a).
        env.mem.write_raw(BUF_A0_VA, &handles);
        env.mem.write_raw(BUF_A0_VA.saturating_add(0x400), &values);
        let a = [
            BufferDescriptorABW {
                size: u64::try_from(handles.len()).unwrap(),
                address: BUF_A0_VA,
                flags: 0,
            },
            BufferDescriptorABW {
                size: u64::try_from(values.len()).unwrap(),
                address: BUF_A0_VA.saturating_add(0x400),
                flags: 0,
            },
        ];
        assert_eq!(
            send_cmif(
                &mut env.router,
                &mut env.kernel,
                env.caller,
                env.hid_sess,
                &mut env.mem,
                &build_cmif_req(false, &[], &[], &a, &[], &[], 206, &[]),
            )
            .result,
            ResultCode::SUCCESS
        );

        // Mismatched count -> HID_VIBRATION_ARRAY_SIZE_MISMATCH; misaligned / NaN -> INVALID_ARGUMENT.
        assert_eq!(
            env.cmd_206_x(&10_u32.to_le_bytes(), &values),
            super::HID_VIBRATION_ARRAY_SIZE_MISMATCH
        );
        assert_eq!(
            env.cmd_206_x(&[0_u8; 3], &values),
            ResultCode::KERNEL_INVALID_ARGUMENT
        );
        assert_eq!(
            env.cmd_206_x(&handles, &[0_u8; 15]),
            ResultCode::KERNEL_INVALID_ARGUMENT
        );
        let nan_val = super::VibrationValue {
            amp_low: f32::NAN,
            ..v1
        };
        let mut bad_201 = Vec::new();
        bad_201.extend_from_slice(&10_u32.to_le_bytes());
        bad_201.extend_from_slice(&nan_val.to_le_bytes());
        assert_eq!(
            env.cmd(201, &bad_201).result,
            ResultCode::KERNEL_INVALID_ARGUMENT
        );
        let mut bad_vals = v2.to_le_bytes().to_vec();
        bad_vals.extend_from_slice(&nan_val.to_le_bytes());
        assert_eq!(
            env.cmd_206_x(&handles, &bad_vals),
            ResultCode::KERNEL_INVALID_ARGUMENT
        );
        assert_eq!(
            &env.cmd(202, &10_u32.to_le_bytes()).raw_out[0..16],
            &v1.to_le_bytes()
        );
        assert_eq!(env.router.gaps().ranked_entries().len(), 0);
    }

    #[test]
    fn hid_vibration_permission_gating_and_capacity_cap() {
        let mut env = HidTestEnv::new();
        let v1 = super::VibrationValue {
            amp_low: 0.4,
            freq_low: 150.0,
            amp_high: 0.6,
            freq_high: 300.0,
        };
        let mut raw_10 = Vec::new();
        raw_10.extend_from_slice(&10_u32.to_le_bytes());
        raw_10.extend_from_slice(&v1.to_le_bytes());
        assert_eq!(env.cmd(201, &raw_10).result, ResultCode::SUCCESS);

        // PermitVibration(false) silences cmd 202 and writes DEFAULT on 201.
        assert_eq!(env.cmd(204, &[0, 0, 0, 0]).result, ResultCode::SUCCESS);
        assert_eq!(
            &env.cmd(202, &10_u32.to_le_bytes()).raw_out[0..16],
            &super::VibrationValue::DEFAULT.to_le_bytes()
        );
        let mut raw_12 = Vec::new();
        raw_12.extend_from_slice(&12_u32.to_le_bytes());
        raw_12.extend_from_slice(&v1.to_le_bytes());
        assert_eq!(env.cmd(201, &raw_12).result, ResultCode::SUCCESS);
        assert_eq!(env.cmd(204, &[1, 0, 0, 0]).result, ResultCode::SUCCESS);
        assert_eq!(
            &env.cmd(202, &12_u32.to_le_bytes()).raw_out[0..16],
            &super::VibrationValue::DEFAULT.to_le_bytes()
        );

        // Fill to 99 slots (handles 10, 12 + 100..197).
        for h in 100..197_u32 {
            let mut raw = Vec::new();
            raw.extend_from_slice(&h.to_le_bytes());
            raw.extend_from_slice(&v1.to_le_bytes());
            assert_eq!(env.cmd(201, &raw).result, ResultCode::SUCCESS);
        }
        let v2 = super::VibrationValue {
            amp_low: 0.75,
            freq_low: 200.0,
            amp_high: 0.25,
            freq_high: 350.0,
        };
        // Atomic rejection on cap overflow: existing handle 10 + 100th handle 500 + 101st handle 501
        // must fail with KERNEL_OUT_OF_RESOURCE without mutating handle 10 or inserting handle 500.
        let mut over_batch_h = Vec::new();
        for h in [10_u32, 500_u32, 501_u32] {
            over_batch_h.extend_from_slice(&h.to_le_bytes());
        }
        let mut over_batch_v = Vec::new();
        for v in [v2, v2, v2] {
            over_batch_v.extend_from_slice(&v.to_le_bytes());
        }
        assert_eq!(
            env.cmd_206_x(&over_batch_h, &over_batch_v),
            ResultCode::KERNEL_OUT_OF_RESOURCE
        );
        assert_eq!(
            &env.cmd(202, &10_u32.to_le_bytes()).raw_out[0..16],
            &v1.to_le_bytes()
        );
        assert_eq!(
            &env.cmd(202, &500_u32.to_le_bytes()).raw_out[0..16],
            &super::VibrationValue::DEFAULT.to_le_bytes()
        );

        // Send a batch via cmd 206 with duplicate new handle 500 (v1 then v2 -> last-write-wins) +
        // existing handle 10 to hit exact capacity 100 without overflow.
        let mut exact_cap_h = Vec::new();
        for h in [500_u32, 500_u32, 10_u32] {
            exact_cap_h.extend_from_slice(&h.to_le_bytes());
        }
        let mut exact_cap_v = Vec::new();
        for v in [v1, v2, v2] {
            exact_cap_v.extend_from_slice(&v.to_le_bytes());
        }
        assert_eq!(
            env.cmd_206_x(&exact_cap_h, &exact_cap_v),
            ResultCode::SUCCESS
        );
        assert_eq!(
            &env.cmd(202, &500_u32.to_le_bytes()).raw_out[0..16],
            &v2.to_le_bytes()
        );
        assert_eq!(
            &env.cmd(202, &10_u32.to_le_bytes()).raw_out[0..16],
            &v2.to_le_bytes()
        );
        let mut over = Vec::new();
        over.extend_from_slice(&999_u32.to_le_bytes());
        over.extend_from_slice(&v1.to_le_bytes());
        assert_eq!(
            env.cmd(201, &over).result,
            ResultCode::KERNEL_OUT_OF_RESOURCE
        );
        assert_eq!(
            env.cmd_206_x(&999_u32.to_le_bytes(), &v1.to_le_bytes()),
            ResultCode::KERNEL_OUT_OF_RESOURCE
        );
        // PermitVibration(false) also gates cmd 206 writes to DEFAULT.
        assert_eq!(env.cmd(204, &[0, 0, 0, 0]).result, ResultCode::SUCCESS);
        assert_eq!(
            env.cmd_206_x(&500_u32.to_le_bytes(), &v1.to_le_bytes()),
            ResultCode::SUCCESS
        );
        assert_eq!(env.cmd(204, &[1, 0, 0, 0]).result, ResultCode::SUCCESS);
        assert_eq!(
            &env.cmd(202, &500_u32.to_le_bytes()).raw_out[0..16],
            &super::VibrationValue::DEFAULT.to_le_bytes()
        );
        assert_eq!(env.router.gaps().ranked_entries().len(), 0);
    }

    #[test]
    fn hid_send_vibration_values_precedence_and_bounded_duplicates() {
        let mut env = HidTestEnv::new();
        let v1 = super::VibrationValue {
            amp_low: 0.3,
            freq_low: 155.0,
            amp_high: 0.5,
            freq_high: 315.0,
        };
        let v2 = super::VibrationValue {
            amp_low: 0.9,
            freq_low: 190.0,
            amp_high: 0.1,
            freq_high: 360.0,
        };
        let mut raw_10 = Vec::new();
        raw_10.extend_from_slice(&10_u32.to_le_bytes());
        raw_10.extend_from_slice(&v1.to_le_bytes());
        assert_eq!(env.cmd(201, &raw_10).result, ResultCode::SUCCESS);

        // Batch that both exceeds MAX_ACTIVE_VIBRATION_DEVICES and contains a later non-finite
        // entry must reject with KERNEL_INVALID_ARGUMENT (not OUT_OF_RESOURCE) atomically.
        let mut mixed_h = Vec::new();
        let mut mixed_v = Vec::new();
        mixed_h.extend_from_slice(&10_u32.to_le_bytes());
        mixed_v.extend_from_slice(&v2.to_le_bytes());
        for h in
            1_000_u32..(1_000 + u32::try_from(super::MAX_ACTIVE_VIBRATION_DEVICES).unwrap() + 8)
        {
            mixed_h.extend_from_slice(&h.to_le_bytes());
            mixed_v.extend_from_slice(&v2.to_le_bytes());
        }
        let inf_val = super::VibrationValue {
            freq_high: f32::INFINITY,
            ..v2
        };
        mixed_h.extend_from_slice(&2_000_u32.to_le_bytes());
        mixed_v.extend_from_slice(&inf_val.to_le_bytes());
        assert_eq!(
            env.cmd_206_x(&mixed_h, &mixed_v),
            ResultCode::KERNEL_INVALID_ARGUMENT
        );
        assert_eq!(
            &env.cmd(202, &10_u32.to_le_bytes()).raw_out[0..16],
            &v1.to_le_bytes()
        );
        assert_eq!(
            &env.cmd(202, &1_000_u32.to_le_bytes()).raw_out[0..16],
            &super::VibrationValue::DEFAULT.to_le_bytes()
        );

        // Large batch (> MAX_ACTIVE_VIBRATION_DEVICES entries) repeating 2 handles succeeds with
        // bounded temporary staging and last-write-wins semantics.
        let mut dup_h = Vec::new();
        let mut dup_v = Vec::new();
        for idx in 0..512_u32 {
            let h = if idx % 2 == 0 { 10_u32 } else { 20_u32 };
            let val = if idx >= 510 { v2 } else { v1 };
            dup_h.extend_from_slice(&h.to_le_bytes());
            dup_v.extend_from_slice(&val.to_le_bytes());
        }
        assert_eq!(env.cmd_206_x(&dup_h, &dup_v), ResultCode::SUCCESS);
        assert_eq!(
            &env.cmd(202, &10_u32.to_le_bytes()).raw_out[0..16],
            &v2.to_le_bytes()
        );
        assert_eq!(
            &env.cmd(202, &20_u32.to_le_bytes()).raw_out[0..16],
            &v2.to_le_bytes()
        );
        assert_eq!(env.router.gaps().ranked_entries().len(), 0);
    }

    #[test]
    fn hid_pro_controller_metadata_npad_push_and_keyboard_lifo() {
        let shm = encode_hid_shared_memory();
        let p1 = HID_NPAD_SHM_OFFSET;
        assert_eq!(u32::from_le_bytes(shm[p1..p1 + 4].try_into().unwrap()), 1);
        assert_eq!(
            u32::from_le_bytes(
                shm[p1 + HID_NPAD_FULLKEY_COLOR_OFFSET..p1 + HID_NPAD_FULLKEY_COLOR_OFFSET + 4]
                    .try_into()
                    .unwrap()
            ),
            0
        );
        assert_eq!(
            u32::from_le_bytes(
                shm[p1 + HID_NPAD_FULLKEY_COLOR_OFFSET + 4..p1 + HID_NPAD_FULLKEY_COLOR_OFFSET + 8]
                    .try_into()
                    .unwrap()
            ),
            HID_NPAD_PRO_BODY_COLOR
        );
        assert_eq!(
            u32::from_le_bytes(
                shm[p1 + HID_NPAD_FULLKEY_COLOR_OFFSET + 8
                    ..p1 + HID_NPAD_FULLKEY_COLOR_OFFSET + 12]
                    .try_into()
                    .unwrap()
            ),
            HID_NPAD_PRO_BUTTON_COLOR
        );
        assert_eq!(
            u32::from_le_bytes(
                shm[p1 + HID_NPAD_DEVICE_TYPE_OFFSET..p1 + HID_NPAD_DEVICE_TYPE_OFFSET + 4]
                    .try_into()
                    .unwrap()
            ),
            1
        );
        assert_eq!(
            u32::from_le_bytes(
                shm[p1 + HID_NPAD_BATTERY_LEVEL_DUAL_OFFSET
                    ..p1 + HID_NPAD_BATTERY_LEVEL_DUAL_OFFSET + 4]
                    .try_into()
                    .unwrap()
            ),
            HID_NPAD_BATTERY_FULL
        );
        assert_eq!(
            u32::from_le_bytes(
                shm[p1 + HID_NPAD_BATTERY_LEVEL_DUAL_OFFSET + 4
                    ..p1 + HID_NPAD_BATTERY_LEVEL_DUAL_OFFSET + 8]
                    .try_into()
                    .unwrap()
            ),
            HID_NPAD_BATTERY_FULL
        );
        assert_eq!(
            u32::from_le_bytes(
                shm[p1 + HID_NPAD_BATTERY_LEVEL_DUAL_OFFSET + 8
                    ..p1 + HID_NPAD_BATTERY_LEVEL_DUAL_OFFSET + 12]
                    .try_into()
                    .unwrap()
            ),
            HID_NPAD_BATTERY_FULL
        );
        assert_eq!(shm[p1 + HID_NPAD_APPLET_FOOTER_TYPE_OFFSET], 12);
    }

    #[test]
    fn hid_npad_push_sample_clamping_stick_bits_and_handheld_mirror() {
        let mut shm = encode_hid_shared_memory();
        let p1 = HID_NPAD_SHM_OFFSET;
        let sample = HidInputSample {
            buttons: npad_button::A | npad_button::ZL | npad_button::PLUS,
            left_x: -40_000,
            left_y: 20_000,
            right_x: 16_384,
            right_y: -16_384,
        };
        assert_eq!(sample.clamped_sticks(), (-32_767, 20_000, 16_384, -16_384));
        let eff = sample.effective_buttons();
        assert_eq!(
            eff,
            npad_button::A
                | npad_button::ZL
                | npad_button::PLUS
                | npad_button::STICK_L_LEFT
                | npad_button::STICK_L_UP
                | npad_button::STICK_R_RIGHT
                | npad_button::STICK_R_DOWN
        );
        let below = HidInputSample {
            buttons: 0,
            left_x: 16_383,
            left_y: -16_383,
            right_x: -16_383,
            right_y: 16_383,
        };
        assert_eq!(below.effective_buttons(), 0);
        let opp = HidInputSample {
            buttons: 0,
            left_x: 40_000,
            left_y: -40_000,
            right_x: -40_000,
            right_y: 40_000,
        };
        assert_eq!(opp.clamped_sticks(), (32_767, -32_767, -32_767, 32_767));
        assert_eq!(
            opp.effective_buttons(),
            npad_button::STICK_L_RIGHT
                | npad_button::STICK_L_DOWN
                | npad_button::STICK_R_LEFT
                | npad_button::STICK_R_UP
        );

        assert!(!push_hid_npad_sample(
            &mut shm,
            HID_NPAD_ENTRY_COUNT,
            sample,
            true
        ));
        assert!(!push_hid_npad_sample(&mut [0u8; 16], 0, sample, true));
        assert!(push_hid_npad_sample(&mut shm, 0, sample, true));

        let p1_lifo = p1 + HID_NPAD_FIRST_LIFO_OFFSET;
        assert_eq!(
            i64::from_le_bytes(shm[p1_lifo + 0x10..p1_lifo + 0x18].try_into().unwrap()),
            2
        );
        assert_eq!(
            i64::from_le_bytes(shm[p1_lifo + 0x18..p1_lifo + 0x20].try_into().unwrap()),
            3
        );
        let slot2 = p1_lifo + 0x20 + 2 * HID_NPAD_ATOMIC_STORAGE_SIZE;
        assert_eq!(
            i64::from_le_bytes(shm[slot2..slot2 + 8].try_into().unwrap()),
            6
        );
        assert_eq!(
            i64::from_le_bytes(shm[slot2 + 8..slot2 + 16].try_into().unwrap()),
            3
        );
        assert_eq!(
            u64::from_le_bytes(shm[slot2 + 16..slot2 + 24].try_into().unwrap()),
            eff
        );
        assert_eq!(
            i32::from_le_bytes(shm[slot2 + 24..slot2 + 28].try_into().unwrap()),
            -32_767
        );
        assert_eq!(
            i32::from_le_bytes(shm[slot2 + 28..slot2 + 32].try_into().unwrap()),
            20_000
        );
        assert_eq!(
            u32::from_le_bytes(shm[slot2 + 0x28..slot2 + 0x2C].try_into().unwrap()),
            3
        );

        let hh_lifo = HID_NPAD_SHM_OFFSET
            + HID_NPAD_HANDHELD_ENTRY_IDX * HID_NPAD_ENTRY_STRIDE
            + HID_NPAD_FIRST_LIFO_OFFSET
            + HID_NPAD_GENERIC_LIFO_SIZE;
        assert_eq!(
            i64::from_le_bytes(shm[hh_lifo + 0x10..hh_lifo + 0x18].try_into().unwrap()),
            2
        );
        let hh_slot2 = hh_lifo + 0x20 + 2 * HID_NPAD_ATOMIC_STORAGE_SIZE;
        assert_eq!(
            u64::from_le_bytes(shm[hh_slot2 + 16..hh_slot2 + 24].try_into().unwrap()),
            eff
        );

        // Push without mirror does not advance Handheld lifo.
        assert!(push_hid_npad_sample(&mut shm, 0, below, false));
        assert_eq!(
            i64::from_le_bytes(shm[p1_lifo + 0x10..p1_lifo + 0x18].try_into().unwrap()),
            3
        );
        assert_eq!(
            i64::from_le_bytes(shm[hh_lifo + 0x10..hh_lifo + 0x18].try_into().unwrap()),
            2
        );
    }

    #[test]
    fn hid_keyboard_lifo_init_and_push_sample() {
        let mut shm = encode_hid_shared_memory();
        assert!(!push_hid_keyboard_sample(
            &mut [0u8; 16],
            HidKeyboardSample::default()
        ));
        let mut exact_kb_buf = vec![0u8; HID_KEYBOARD_SHM_OFFSET + HID_KEYBOARD_LIFO_SIZE];
        init_keyboard_shared_memory(&mut exact_kb_buf);
        assert!(push_hid_keyboard_sample(
            &mut exact_kb_buf,
            HidKeyboardSample::default()
        ));
        let kb = HidKeyboardSample {
            modifier: 0x02,
            keys: [1 << 4, 0, 0, 1 << 63],
        };
        assert!(push_hid_keyboard_sample(&mut shm, kb));
        let kb_base = HID_KEYBOARD_SHM_OFFSET;
        assert_eq!(
            i64::from_le_bytes(shm[kb_base + 0x10..kb_base + 0x18].try_into().unwrap()),
            2
        );
        assert_eq!(
            i64::from_le_bytes(shm[kb_base + 0x18..kb_base + 0x20].try_into().unwrap()),
            3
        );
        let kb_slot2 = kb_base + 0x20 + 2 * HID_KEYBOARD_ATOMIC_STORAGE_SIZE;
        assert_eq!(
            i64::from_le_bytes(shm[kb_slot2..kb_slot2 + 8].try_into().unwrap()),
            6
        );
        assert_eq!(
            i64::from_le_bytes(shm[kb_slot2 + 8..kb_slot2 + 16].try_into().unwrap()),
            3
        );
        assert_eq!(
            u32::from_le_bytes(shm[kb_slot2 + 16..kb_slot2 + 20].try_into().unwrap()),
            0x02
        );
        assert_eq!(
            u32::from_le_bytes(shm[kb_slot2 + 20..kb_slot2 + 24].try_into().unwrap()),
            1
        );
        assert_eq!(
            u64::from_le_bytes(shm[kb_slot2 + 24..kb_slot2 + 32].try_into().unwrap()),
            1 << 4
        );
        assert_eq!(
            u64::from_le_bytes(shm[kb_slot2 + 48..kb_slot2 + 56].try_into().unwrap()),
            1 << 63
        );
    }

    #[test]
    fn hid_server_stateful_npad_commands_and_led_pattern() {
        let (mut kernel, caller) = make_kernel(PlatformFacts::SWITCH1);
        let mut router = IpcRouter::new().unwrap();
        router
            .registry_mut()
            .register("hid", || Box::new(HidServer::new()))
            .unwrap();
        let (_gh, hid_sess) = open_direct_session(&mut kernel, &mut router, "hid");
        let mut mem = MockGuestMem::new();

        for cmd_id in [1_u32, 21, 31, 104, 107, 123, 124] {
            let resp = send_cmif(
                &mut router,
                &mut kernel,
                caller,
                hid_sess,
                &mut mem,
                &build_cmif_req(true, &[], &[], &[], &[], &[], cmd_id, &[0u8; 24]),
            );
            assert_eq!(resp.result, ResultCode::SUCCESS);
        }

        assert_eq!(
            send_cmif(
                &mut router,
                &mut kernel,
                caller,
                hid_sess,
                &mut mem,
                &build_unpadded_empty_cmif(100)
            )
            .result,
            ResultCode::CMIF_INVALID_IN_RAW_SIZE
        );
        assert_eq!(
            send_cmif(
                &mut router,
                &mut kernel,
                caller,
                hid_sess,
                &mut mem,
                &build_cmif_req(true, &[], &[], &[], &[], &[], 100, &0x1F_u32.to_le_bytes())
            )
            .result,
            ResultCode::SUCCESS
        );
        let style_resp = send_cmif(
            &mut router,
            &mut kernel,
            caller,
            hid_sess,
            &mut mem,
            &build_cmif_req(true, &[], &[], &[], &[], &[], 101, &[0u8; 8]),
        );
        assert_eq!(
            u32::from_le_bytes(style_resp.raw_out[..4].try_into().unwrap()),
            0x1F
        );

        let ev1 = send_cmif(
            &mut router,
            &mut kernel,
            caller,
            hid_sess,
            &mut mem,
            &build_cmif_req(true, &[], &[], &[], &[], &[], 106, &[0u8; 16]),
        );
        let ev2 = send_cmif(
            &mut router,
            &mut kernel,
            caller,
            hid_sess,
            &mut mem,
            &build_cmif_req(true, &[], &[], &[], &[], &[], 106, &[0u8; 16]),
        );
        assert_eq!(ev1.result, ResultCode::SUCCESS);
        assert_eq!(ev2.result, ResultCode::SUCCESS);
        let obj1 = match kernel.handle_table().resolve(ev1.copy_handles[0]).unwrap() {
            ResolvedHandle::Object(o) => o,
            other => panic!("expected event, got {other:?}"),
        };
        let obj2 = match kernel.handle_table().resolve(ev2.copy_handles[0]).unwrap() {
            ResolvedHandle::Object(o) => o,
            other => panic!("expected event, got {other:?}"),
        };
        assert_eq!(obj1, obj2);
        let _ = kernel.dispatch_svc(
            caller,
            crate::svc::SvcRequest::CloseHandle {
                handle: ev1.copy_handles[0],
            },
            None,
        );
        let _ = kernel.dispatch_svc(
            caller,
            crate::svc::SvcRequest::CloseHandle {
                handle: ev2.copy_handles[0],
            },
            None,
        );
        router.reclaim_session(&mut kernel, hid_sess);
        assert!(kernel.objects().get(obj1).is_err());

        // Direct unit check on HidServer active_devices_mask transitions.
        let mut srv = HidServer::new();
        assert_eq!(srv.active_devices_mask(), 0);
        assert_eq!(
            srv.handle_activation_cmd(1).unwrap().result,
            ResultCode::SUCCESS
        );
        assert_eq!(srv.active_devices_mask(), 0b0001);
        assert_eq!(
            srv.handle_activation_cmd(21).unwrap().result,
            ResultCode::SUCCESS
        );
        assert_eq!(srv.active_devices_mask(), 0b0011);
        assert_eq!(
            srv.handle_activation_cmd(31).unwrap().result,
            ResultCode::SUCCESS
        );
        assert_eq!(srv.active_devices_mask(), 0b0111);
        assert_eq!(
            srv.handle_activation_cmd(103).unwrap().result,
            ResultCode::SUCCESS
        );
        assert_eq!(srv.active_devices_mask(), 0b1111);
        assert_eq!(
            srv.handle_activation_cmd(104).unwrap().result,
            ResultCode::SUCCESS
        );
        assert_eq!(srv.active_devices_mask(), 0b0111);
        assert!(srv.handle_activation_cmd(999).is_none());
    }

    #[test]
    fn npad_condition_is_valid_from_the_start_and_follows_the_hold_type() {
        let condition = |shm: &[u8]| {
            [0x0, 0x4, 0x8, 0xC]
                .map(|field| read_u32_le(shm, HID_NPAD_CONDITION_SHM_OFFSET + field).unwrap())
        };
        let vertical = HidNpadPublicationConfig::default();
        let horizontal = HidNpadPublicationConfig {
            joy_hold_horizontal: true,
            ..vertical
        };
        assert_eq!(condition(&encode_hid_shared_memory()), [0, 1, 0, 1]);
        assert_eq!(
            condition(&encode_hid_shared_memory_for_config(horizontal)),
            [0, 1, 1, 1]
        );

        // A Pro Controller is not affected by the hold type, but the game still has to read it.
        let mut shm = encode_hid_shared_memory();
        assert!(apply_hid_npad_publication(
            &mut shm, vertical, horizontal, None, false
        ));
        assert_eq!(condition(&shm), [0, 1, 1, 1]);
        assert!(!apply_hid_npad_publication(
            &mut shm, horizontal, horizontal, None, false
        ));
        assert!(apply_hid_npad_publication(
            &mut shm, horizontal, vertical, None, false
        ));
        assert_eq!(condition(&shm), [0, 1, 0, 1]);
    }

    #[test]
    fn hid_server_led_pattern_hold_type_and_handheld_mode() {
        let (mut kernel, caller) = make_kernel(PlatformFacts::SWITCH1);
        let mut router = IpcRouter::new().unwrap();
        router
            .registry_mut()
            .register("hid", || Box::new(HidServer::new()))
            .unwrap();
        let (_gh, hid_sess) = open_direct_session(&mut kernel, &mut router, "hid");
        let mut mem = MockGuestMem::new();

        assert_eq!(
            send_cmif(
                &mut router,
                &mut kernel,
                caller,
                hid_sess,
                &mut mem,
                &build_unpadded_empty_cmif(108)
            )
            .result,
            ResultCode::CMIF_INVALID_IN_RAW_SIZE
        );
        for (id, pat) in [
            (0_u32, 0b0001_u64),
            (1, 0b0011),
            (2, 0b0111),
            (3, 0b1111),
            (4, 0b1001),
            (5, 0b0101),
            (6, 0b1101),
            (7, 0b0110),
            (0x20, 0),
        ] {
            let resp = send_cmif(
                &mut router,
                &mut kernel,
                caller,
                hid_sess,
                &mut mem,
                &build_cmif_req(false, &[], &[], &[], &[], &[], 108, &id.to_le_bytes()),
            );
            assert_eq!(
                u64::from_le_bytes(resp.raw_out[..8].try_into().unwrap()),
                pat
            );
        }

        let mut raw16 = [0u8; 16];
        raw16[8..16].copy_from_slice(&1_u64.to_le_bytes());
        assert_eq!(
            send_cmif(
                &mut router,
                &mut kernel,
                caller,
                hid_sess,
                &mut mem,
                &build_cmif_req(true, &[], &[], &[], &[], &[], 120, &raw16)
            )
            .result,
            ResultCode::SUCCESS
        );
        let hold_get = send_cmif(
            &mut router,
            &mut kernel,
            caller,
            hid_sess,
            &mut mem,
            &build_cmif_req(true, &[], &[], &[], &[], &[], 121, &[0u8; 8]),
        );
        assert_eq!(
            u64::from_le_bytes(hold_get.raw_out[..8].try_into().unwrap()),
            1
        );
        raw16[8..16].copy_from_slice(&2_u64.to_le_bytes());
        assert_eq!(
            send_cmif(
                &mut router,
                &mut kernel,
                caller,
                hid_sess,
                &mut mem,
                &build_cmif_req(true, &[], &[], &[], &[], &[], 120, &raw16)
            )
            .result,
            ResultCode::KERNEL_INVALID_ENUM_VALUE
        );
        assert_eq!(
            send_cmif(
                &mut router,
                &mut kernel,
                caller,
                hid_sess,
                &mut mem,
                &build_cmif_req(true, &[], &[], &[], &[], &[], 128, &raw16)
            )
            .result,
            ResultCode::SUCCESS
        );
        let hh_get = send_cmif(
            &mut router,
            &mut kernel,
            caller,
            hid_sess,
            &mut mem,
            &build_cmif_req(true, &[], &[], &[], &[], &[], 129, &[0u8; 8]),
        );
        assert_eq!(
            u64::from_le_bytes(hh_get.raw_out[..8].try_into().unwrap()),
            2
        );
        raw16[8..16].copy_from_slice(&3_u64.to_le_bytes());
        assert_eq!(
            send_cmif(
                &mut router,
                &mut kernel,
                caller,
                hid_sess,
                &mut mem,
                &build_cmif_req(true, &[], &[], &[], &[], &[], 128, &raw16)
            )
            .result,
            ResultCode::KERNEL_INVALID_ENUM_VALUE
        );
        router.reclaim_session(&mut kernel, hid_sess);
    }

    #[test]
    fn hid_stateful_npad_direct_validation_and_getters() {
        let mut srv = HidServer::new();
        assert_eq!(srv.supported_npad_style_set(), 0x07);
        assert_eq!(
            srv.supported_npad_id_types(),
            &HID_DEFAULT_SUPPORTED_NPAD_ID_TYPES
        );
        assert_eq!(srv.npad_revision(), 0);
        assert!(!srv.is_npad_active());

        assert_eq!(
            srv.apply_supported_npad_id_types(&[0_u8; 7], &[]),
            Err(ResultCode::CMIF_INVALID_IN_RAW_SIZE)
        );
        assert_eq!(
            srv.apply_supported_npad_id_types(&[0_u8; 8], &[0, 0, 0]),
            Err(ResultCode::KERNEL_INVALID_ARGUMENT)
        );
        let eleven_ids: Vec<u8> = [0_u32; 11].iter().flat_map(|id| id.to_le_bytes()).collect();
        assert_eq!(
            srv.apply_supported_npad_id_types(&[0_u8; 8], &eleven_ids),
            Err(HID_INVALID_ARRAY_SIZE)
        );
        let invalid_ids: Vec<u8> = [0_u32, 8].iter().flat_map(|id| id.to_le_bytes()).collect();
        assert_eq!(
            srv.apply_supported_npad_id_types(&[0_u8; 8], &invalid_ids),
            Err(HID_INVALID_NPAD_ID)
        );
        // State remained untouched on atomic rejection.
        assert_eq!(
            srv.supported_npad_id_types(),
            &HID_DEFAULT_SUPPORTED_NPAD_ID_TYPES
        );
        assert!(!srv.is_npad_active());

        // Valid subset (Player1, Other, Handheld) succeeds without activating Npad (#216 D-W21-4).
        let valid_ids: Vec<u8> = [0_u32, 0x10, 0x20]
            .iter()
            .flat_map(|id| id.to_le_bytes())
            .collect();
        assert_eq!(
            srv.apply_supported_npad_id_types(&[0_u8; 8], &valid_ids),
            Ok(())
        );
        assert_eq!(srv.supported_npad_id_types(), &[0, 0x10, 0x20]);
        assert!(!srv.is_npad_active());
        assert_eq!(srv.shared_state().generation(), 1);

        // Exact max capacity (10 valid IDs) succeeds (boundary against > vs >=).
        let ten_ids: Vec<u8> = HID_DEFAULT_SUPPORTED_NPAD_ID_TYPES
            .iter()
            .flat_map(|id| id.to_le_bytes())
            .collect();
        assert_eq!(
            srv.apply_supported_npad_id_types(&[0_u8; 8], &ten_ids),
            Ok(())
        );
        assert_eq!(
            srv.supported_npad_id_types(),
            &HID_DEFAULT_SUPPORTED_NPAD_ID_TYPES
        );

        // Fresh HidServer: ActivateNpadWithRevision activates Npad from inactive state.
        let mut rev_srv = HidServer::new();
        assert!(!rev_srv.is_npad_active());
        assert_eq!(
            rev_srv.apply_activate_npad_with_revision(&[0_u8; 3]),
            Err(ResultCode::CMIF_INVALID_IN_RAW_SIZE)
        );
        assert!(!rev_srv.is_npad_active());
        assert_eq!(
            rev_srv.apply_activate_npad_with_revision(&3_u32.to_le_bytes()),
            Ok(())
        );
        assert!(rev_srv.is_npad_active());
        assert_eq!(rev_srv.npad_revision(), 3);
        assert_eq!(
            rev_srv.handle_activation_cmd(103).unwrap().result,
            ResultCode::SUCCESS
        );
        assert_eq!(rev_srv.npad_revision(), 0);
    }

    fn spawn_running_thread(
        kernel: &mut crate::svc::KernelState,
        dummy_caller: viberden_types::KernelObjectHandle,
    ) -> viberden_types::KernelObjectHandle {
        use crate::svc::{SvcPayload, SvcRequest};
        let create_resp = kernel.dispatch_svc(
            dummy_caller,
            SvcRequest::CreateThread(crate::scheduler::ThreadCreateParams {
                entry: viberden_types::GuestVAddr::new(0x8000_0000),
                arg: 0,
                stack_top: viberden_types::GuestVAddr::new(0x8001_0000),
                tls_addr: viberden_types::GuestVAddr::new(0x1000_0000),
                priority: 44,
                ideal_core: 0,
                affinity_mask: 0xF,
            }),
            None,
        );
        let SvcPayload::Handle(thread_gh) = create_resp.payload else {
            panic!("expected thread handle");
        };
        let caller = kernel
            .handle_table()
            .resolve_without_pseudo(thread_gh.raw())
            .unwrap();
        assert_eq!(
            kernel
                .dispatch_svc(
                    caller,
                    SvcRequest::StartThread {
                        handle: thread_gh.raw()
                    },
                    None
                )
                .result,
            ResultCode::SUCCESS
        );
        caller
    }

    #[test]
    fn hid_stateful_npad_0x64_0x66_0x6d_cmif_events_and_zero_gaps() {
        use crate::ipc::wire::{BufferDescriptorABW, BufferDescriptorX};
        use crate::services::test_harness::{BUF_A0_VA, BUF_X0_VA};
        use crate::svc::SvcRequest;

        let valid_ids: Vec<u8> = [0_u32, 0x10, 0x20]
            .iter()
            .flat_map(|id| id.to_le_bytes())
            .collect();
        let invalid_ids: Vec<u8> = [0_u32, 8].iter().flat_map(|id| id.to_le_bytes()).collect();
        let (mut kernel, dummy_caller) = make_kernel(PlatformFacts::SWITCH1);
        let caller = spawn_running_thread(&mut kernel, dummy_caller);
        let mut router = IpcRouter::new().unwrap();
        router
            .registry_mut()
            .register("hid", || Box::new(HidServer::new()))
            .unwrap();
        let (_gh, hid_sess) = open_direct_session(&mut kernel, &mut router, "hid");
        let mut mem = MockGuestMem::new();

        let f106 = build_cmif_req(true, &[], &[], &[], &[], &[], 106, &[0u8; 16]);
        let ev_h =
            send_cmif(&mut router, &mut kernel, caller, hid_sess, &mut mem, &f106).copy_handles[0];
        let poll_ev = |k: &mut crate::svc::KernelState| {
            k.dispatch_svc(
                caller,
                SvcRequest::WaitSynchronization {
                    handles: vec![ev_h],
                    timeout_ns: 0,
                },
                None,
            )
            .result
        };
        let _ = kernel.dispatch_svc(caller, SvcRequest::ResetSignal { handle: ev_h }, None);
        assert_eq!(poll_ev(&mut kernel), ResultCode::KERNEL_TIMED_OUT);

        // 0x64 SetSupportedNpadStyleSet signals event and updates 101 query.
        let f100 = build_cmif_req(true, &[], &[], &[], &[], &[], 100, &0x23_u32.to_le_bytes());
        assert_eq!(
            send_cmif(&mut router, &mut kernel, caller, hid_sess, &mut mem, &f100).result,
            ResultCode::SUCCESS
        );
        assert_eq!(poll_ev(&mut kernel), ResultCode::SUCCESS);
        let _ = kernel.dispatch_svc(caller, SvcRequest::ResetSignal { handle: ev_h }, None);
        let f101 = build_cmif_req(true, &[], &[], &[], &[], &[], 101, &[0u8; 8]);
        let style_q = send_cmif(&mut router, &mut kernel, caller, hid_sess, &mut mem, &f101);
        assert_eq!(
            u32::from_le_bytes(style_q.raw_out[..4].try_into().unwrap()),
            0x23
        );

        // 0x66 SetSupportedNpadIdType via Buffer X signals event; Buffer A invalid ID rejects cleanly.
        mem.write_raw(BUF_X0_VA, &valid_ids);
        let x_valid = BufferDescriptorX {
            counter: 0,
            size: u16::try_from(valid_ids.len()).unwrap(),
            address: BUF_X0_VA,
        };
        let f102_x = build_cmif_req(true, &[], &[x_valid], &[], &[], &[], 102, &[0u8; 8]);
        assert_eq!(
            send_cmif(
                &mut router,
                &mut kernel,
                caller,
                hid_sess,
                &mut mem,
                &f102_x
            )
            .result,
            ResultCode::SUCCESS
        );
        assert_eq!(poll_ev(&mut kernel), ResultCode::SUCCESS);
        let _ = kernel.dispatch_svc(caller, SvcRequest::ResetSignal { handle: ev_h }, None);

        mem.write_raw(BUF_A0_VA, &invalid_ids);
        let a_invalid = BufferDescriptorABW {
            size: u64::try_from(invalid_ids.len()).unwrap(),
            address: BUF_A0_VA,
            flags: 0,
        };
        let f102_a = build_cmif_req(true, &[], &[], &[a_invalid], &[], &[], 102, &[0u8; 8]);
        assert_eq!(
            send_cmif(
                &mut router,
                &mut kernel,
                caller,
                hid_sess,
                &mut mem,
                &f102_a
            )
            .result,
            HID_INVALID_NPAD_ID
        );
        assert_eq!(poll_ev(&mut kernel), ResultCode::KERNEL_TIMED_OUT);
        let f102_empty = build_unpadded_empty_cmif(102);
        assert_eq!(
            send_cmif(
                &mut router,
                &mut kernel,
                caller,
                hid_sess,
                &mut mem,
                &f102_empty
            )
            .result,
            ResultCode::CMIF_INVALID_IN_RAW_SIZE
        );

        // 0x6d ActivateNpadWithRevision + 0x67 ActivateNpad.
        let f109_empty = build_unpadded_empty_cmif(109);
        assert_eq!(
            send_cmif(
                &mut router,
                &mut kernel,
                caller,
                hid_sess,
                &mut mem,
                &f109_empty
            )
            .result,
            ResultCode::CMIF_INVALID_IN_RAW_SIZE
        );
        let mut rev_raw = [0_u8; 16];
        rev_raw[0..4].copy_from_slice(&3_u32.to_le_bytes());
        let f109 = build_cmif_req(true, &[], &[], &[], &[], &[], 109, &rev_raw);
        assert_eq!(
            send_cmif(&mut router, &mut kernel, caller, hid_sess, &mut mem, &f109).result,
            ResultCode::SUCCESS
        );
        let f103 = build_cmif_req(true, &[], &[], &[], &[], &[], 103, &[0u8; 8]);
        assert_eq!(
            send_cmif(&mut router, &mut kernel, caller, hid_sess, &mut mem, &f103).result,
            ResultCode::SUCCESS
        );

        assert_eq!(router.gaps().ranked_entries().len(), 0);
        let _ = kernel.dispatch_svc(caller, SvcRequest::CloseHandle { handle: ev_h }, None);
        router.reclaim_session(&mut kernel, hid_sess);
    }

    fn read_entry_header_and_lifos(
        buf: &[u8],
        entry_idx: usize,
        primary_lifo: usize,
    ) -> (u32, u32, u32, u64, u32, bool) {
        let base =
            HID_NPAD_SHM_OFFSET.saturating_add(entry_idx.saturating_mul(HID_NPAD_ENTRY_STRIDE));
        let style_tag = read_u32_le(buf, base).unwrap_or(0);
        let dev_type =
            read_u32_le(buf, base.saturating_add(HID_NPAD_DEVICE_TYPE_OFFSET)).unwrap_or(0);
        let footer = u32::from(
            buf.get(base.saturating_add(HID_NPAD_APPLET_FOOTER_TYPE_OFFSET))
                .copied()
                .unwrap_or(0),
        );
        let mut any_lifo_connected = false;
        let mut primary_buttons = 0_u64;
        let mut primary_attr = 0_u32;
        for lifo_idx in 0..HID_NPAD_GENERIC_LIFO_COUNT {
            let lifo_base = base
                .saturating_add(HID_NPAD_FIRST_LIFO_OFFSET)
                .saturating_add(lifo_idx.saturating_mul(HID_NPAD_GENERIC_LIFO_SIZE));
            let tail = read_i64_le(buf, lifo_base.saturating_add(0x10)).unwrap_or(0);
            let slot_idx =
                usize::try_from(tail.rem_euclid(HID_LIFO_TOTAL_BUFFER_COUNT)).unwrap_or(0);
            let slot_base = lifo_base
                .saturating_add(0x20)
                .saturating_add(slot_idx.saturating_mul(HID_NPAD_ATOMIC_STORAGE_SIZE));
            let buttons = read_u64_le(buf, slot_base.saturating_add(0x10)).unwrap_or(0);
            let attr = read_u32_le(buf, slot_base.saturating_add(0x28)).unwrap_or(0);
            if attr != 0 {
                any_lifo_connected = true;
            }
            if lifo_idx == primary_lifo {
                primary_buttons = buttons;
                primary_attr = attr;
            }
        }
        (
            style_tag,
            dev_type,
            footer,
            primary_buttons,
            primary_attr,
            any_lifo_connected,
        )
    }

    #[test]
    fn hid_shared_state_ipc_to_shm_fullkey_handheld_switch_and_deactivate() {
        use crate::ipc::wire::BufferDescriptorX;
        use crate::services::ServiceSet;
        use crate::services::test_harness::BUF_X0_VA;

        let (mut kernel, caller) = make_kernel(PlatformFacts::SWITCH1);
        let mut router = IpcRouter::new().unwrap();
        let set = ServiceSet::new();
        set.register_into(router.registry_mut()).unwrap();
        let shared = set.hid_state();
        let (_g1, hid_s1) = open_direct_session(&mut kernel, &mut router, "hid");
        let (_g2, hid_s2) = open_direct_session(&mut kernel, &mut router, "hid");
        let mut mem = MockGuestMem::new();

        // Short buffer rejected cleanly.
        assert!(!apply_hid_npad_publication(
            &mut [0_u8; 64],
            HidNpadPublicationConfig::default(),
            HidNpadPublicationConfig::default(),
            None,
            true,
        ));

        let mut shm = encode_hid_shared_memory_for_config(shared.publication_config());
        let mut applied_cfg = shared.publication_config();
        assert_eq!(applied_cfg.generation, 0);
        assert!(applied_cfg.player1_fullkey_enabled && !applied_cfg.handheld_enabled);

        let a_pressed = HidInputSample {
            buttons: npad_button::A,
            ..HidInputSample::default()
        };

        // (a) Fullkey-only via session 1 (`100` mask=1, `102` [0], `103`) + A pressed.
        let ids_p1: Vec<u8> = [0_u32].iter().flat_map(|id| id.to_le_bytes()).collect();
        mem.write_raw(BUF_X0_VA, &ids_p1);
        let x_p1 = BufferDescriptorX {
            counter: 0,
            size: u16::try_from(ids_p1.len()).unwrap(),
            address: BUF_X0_VA,
        };
        let f100_fk = build_cmif_req(true, &[], &[], &[], &[], &[], 100, &1_u32.to_le_bytes());
        let f102_p1 = build_cmif_req(true, &[], &[x_p1], &[], &[], &[], 102, &[0_u8; 8]);
        let f103 = build_cmif_req(true, &[], &[], &[], &[], &[], 103, &[0_u8; 8]);
        assert_eq!(
            send_cmif(&mut router, &mut kernel, caller, hid_s1, &mut mem, &f100_fk).result,
            ResultCode::SUCCESS
        );
        assert_eq!(
            send_cmif(&mut router, &mut kernel, caller, hid_s1, &mut mem, &f102_p1).result,
            ResultCode::SUCCESS
        );
        assert_eq!(
            send_cmif(&mut router, &mut kernel, caller, hid_s1, &mut mem, &f103).result,
            ResultCode::SUCCESS
        );

        // (f) Second session observes exact same shared style set (1).
        let f101 = build_cmif_req(true, &[], &[], &[], &[], &[], 101, &[0_u8; 8]);
        let q2 = send_cmif(&mut router, &mut kernel, caller, hid_s2, &mut mem, &f101);
        assert_eq!(u32::from_le_bytes(q2.raw_out[..4].try_into().unwrap()), 1);

        let next_cfg = shared.publication_config();
        assert!(next_cfg.player1_fullkey_enabled && !next_cfg.handheld_enabled);
        assert_eq!(next_cfg.generation, 3);
        assert!(apply_hid_npad_publication(
            &mut shm,
            applied_cfg,
            next_cfg,
            Some(a_pressed),
            true
        ));
        applied_cfg = next_cfg;
        assert_eq!(
            read_entry_header_and_lifos(&shm, HID_NPAD_PLAYER1_ENTRY_IDX, 0),
            (
                1,
                1,
                12,
                npad_button::A,
                HID_NPAD_ATTR_CONNECTED_WIRED,
                true
            )
        );
        assert_eq!(
            read_entry_header_and_lifos(&shm, HID_NPAD_HANDHELD_ENTRY_IDX, 1),
            (0, 0, 0, 0, 0, false)
        );

        // (b)+(c) Switch to Handheld-only while A is held (sample_changed = false!):
        // Player 1 clears to neutral disconnected; Handheld enables and receives held A.
        let ids_hh: Vec<u8> = [0x20_u32].iter().flat_map(|id| id.to_le_bytes()).collect();
        mem.write_raw(BUF_X0_VA, &ids_hh);
        let x_hh = BufferDescriptorX {
            counter: 0,
            size: u16::try_from(ids_hh.len()).unwrap(),
            address: BUF_X0_VA,
        };
        let f100_hh = build_cmif_req(true, &[], &[], &[], &[], &[], 100, &2_u32.to_le_bytes());
        let f102_hh = build_cmif_req(true, &[], &[x_hh], &[], &[], &[], 102, &[0_u8; 8]);
        assert_eq!(
            send_cmif(&mut router, &mut kernel, caller, hid_s2, &mut mem, &f100_hh).result,
            ResultCode::SUCCESS
        );
        assert_eq!(
            send_cmif(&mut router, &mut kernel, caller, hid_s2, &mut mem, &f102_hh).result,
            ResultCode::SUCCESS
        );
        let next_cfg = shared.publication_config();
        assert!(!next_cfg.player1_fullkey_enabled && next_cfg.handheld_enabled);
        assert!(apply_hid_npad_publication(
            &mut shm,
            applied_cfg,
            next_cfg,
            Some(a_pressed),
            false
        ));
        assert_eq!(
            read_entry_header_and_lifos(&shm, HID_NPAD_PLAYER1_ENTRY_IDX, 0),
            (0, 0, 0, 0, 0, false)
        );
        assert_eq!(
            read_entry_header_and_lifos(&shm, HID_NPAD_HANDHELD_ENTRY_IDX, 1),
            (2, 0x0C, 4, npad_button::A, HID_NPAD_ATTR_HANDHELD, true)
        );

        // encode_hid_shared_memory_for_config respects disabled entries from initial boot.
        let boot_p1_only = encode_hid_shared_memory_for_config(HidNpadPublicationConfig {
            generation: 0,
            player1_fullkey_enabled: true,
            handheld_enabled: false,
            ..HidNpadPublicationConfig::default()
        });
        assert_eq!(
            read_entry_header_and_lifos(&boot_p1_only, HID_NPAD_PLAYER1_ENTRY_IDX, 0),
            (1, 1, 12, 0, HID_NPAD_ATTR_CONNECTED_WIRED, true)
        );
        assert_eq!(
            read_entry_header_and_lifos(&boot_p1_only, HID_NPAD_HANDHELD_ENTRY_IDX, 1),
            (0, 0, 0, 0, 0, false)
        );
    }

    #[test]
    fn hid_shared_state_ipc_to_shm_invalid_102_and_deactivate_reactivate() {
        use crate::ipc::wire::BufferDescriptorX;
        use crate::services::ServiceSet;
        use crate::services::test_harness::BUF_X0_VA;

        let (mut kernel, caller) = make_kernel(PlatformFacts::SWITCH1);
        let mut router = IpcRouter::new().unwrap();
        let set = ServiceSet::new();
        set.register_into(router.registry_mut()).unwrap();
        let shared = set.hid_state();
        let (_g1, hid_s1) = open_direct_session(&mut kernel, &mut router, "hid");
        let (_g2, hid_s2) = open_direct_session(&mut kernel, &mut router, "hid");
        let mut mem = MockGuestMem::new();
        let mut shm = encode_hid_shared_memory();
        let mut applied_cfg = shared.publication_config();
        let a_pressed = HidInputSample {
            buttons: npad_button::A,
            ..HidInputSample::default()
        };
        assert!(apply_hid_npad_publication(
            &mut shm,
            applied_cfg,
            applied_cfg,
            Some(a_pressed),
            true
        ));

        // (e) Invalid 102 rejects atomically and preserves config, generation, and SHM bytes.
        let gen_before_err = shared.generation();
        let shm_before_err = shm.clone();
        let bad_ids: Vec<u8> = [99_u32].iter().flat_map(|id| id.to_le_bytes()).collect();
        mem.write_raw(BUF_X0_VA, &bad_ids);
        let x_bad = BufferDescriptorX {
            counter: 0,
            size: u16::try_from(bad_ids.len()).unwrap(),
            address: BUF_X0_VA,
        };
        let f102_bad = build_cmif_req(true, &[], &[x_bad], &[], &[], &[], 102, &[0_u8; 8]);
        assert_eq!(
            send_cmif(
                &mut router,
                &mut kernel,
                caller,
                hid_s1,
                &mut mem,
                &f102_bad
            )
            .result,
            HID_INVALID_NPAD_ID
        );
        assert_eq!(shared.generation(), gen_before_err);
        assert_eq!(shared.publication_config(), applied_cfg);
        assert!(!apply_hid_npad_publication(
            &mut shm,
            applied_cfg,
            shared.publication_config(),
            Some(a_pressed),
            false
        ));
        assert_eq!(shm, shm_before_err);

        // (d) Deactivate (104) while A is held -> release A -> reactivate (109): zero stuck A / zero resurrection.
        let f104 = build_cmif_req(true, &[], &[], &[], &[], &[], 104, &[0_u8; 8]);
        assert_eq!(
            send_cmif(&mut router, &mut kernel, caller, hid_s1, &mut mem, &f104).result,
            ResultCode::SUCCESS
        );
        let off_cfg = shared.publication_config();
        assert!(!off_cfg.player1_fullkey_enabled && !off_cfg.handheld_enabled);
        assert!(apply_hid_npad_publication(
            &mut shm,
            applied_cfg,
            off_cfg,
            Some(a_pressed),
            false
        ));
        applied_cfg = off_cfg;
        assert_eq!(
            read_entry_header_and_lifos(&shm, HID_NPAD_HANDHELD_ENTRY_IDX, 1),
            (0, 0, 0, 0, 0, false)
        );
        // While deactivated, disabled -> disabled does not touch SHM even if sample_changed = true.
        let shm_while_off = shm.clone();
        assert!(!apply_hid_npad_publication(
            &mut shm,
            applied_cfg,
            applied_cfg,
            Some(HidInputSample::default()),
            true
        ));
        assert_eq!(shm, shm_while_off);

        let mut rev3 = [0_u8; 16];
        rev3[0..4].copy_from_slice(&3_u32.to_le_bytes());
        let f109 = build_cmif_req(true, &[], &[], &[], &[], &[], 109, &rev3);
        assert_eq!(
            send_cmif(&mut router, &mut kernel, caller, hid_s2, &mut mem, &f109).result,
            ResultCode::SUCCESS
        );
        let on_cfg = shared.publication_config();
        assert!(on_cfg.player1_fullkey_enabled && !on_cfg.handheld_enabled);
        assert!(apply_hid_npad_publication(
            &mut shm,
            applied_cfg,
            on_cfg,
            Some(HidInputSample::default()),
            false
        ));
        assert_eq!(
            read_entry_header_and_lifos(&shm, HID_NPAD_PLAYER1_ENTRY_IDX, 0),
            (1, 1, 12, 0, HID_NPAD_ATTR_CONNECTED_WIRED, true)
        );
        assert_eq!(
            read_entry_header_and_lifos(&shm, HID_NPAD_HANDHELD_ENTRY_IDX, 1),
            (0, 0, 0, 0, 0, false)
        );
    }

    #[test]
    fn hid_publication_mutant_killers_init_generation_style_mask_and_122() {
        // 1. init_hid_shared_memory populates the header of Player 1 in place.
        let mut buf = vec![0_u8; HID_SHARED_MEMORY_SIZE];
        init_hid_shared_memory(&mut buf);
        assert_eq!(
            read_entry_header_and_lifos(&buf, HID_NPAD_PLAYER1_ENTRY_IDX, 0),
            (1, 1, 12, 0, HID_NPAD_ATTR_CONNECTED_WIRED, true)
        );
        assert_eq!(
            read_entry_header_and_lifos(&buf, HID_NPAD_HANDHELD_ENTRY_IDX, 1),
            (0, 0, 0, 0, 0, false)
        );

        // 2. HidSharedState::generation starts at 0 and 122..=124 are no longer in handle_activation_cmd.
        let mut srv = HidServer::new();
        let shared = srv.shared_state();
        assert_eq!(shared.generation(), 0);
        assert!(!srv.is_npad_active());
        for cmd in 122..=124_u32 {
            assert!(srv.handle_activation_cmd(cmd).is_none());
            assert!(!srv.is_npad_active());
            assert_eq!(shared.generation(), 0);
        }

        // 3. Style bitmask filtering independent of supported ID list (both 0 and 0x20 present).
        {
            let mut guard = shared.inner.lock().unwrap();
            guard.supported_npad_style_set = 0x01; // Fullkey only, while ids still include 0x20.
        }
        let cfg_fk = shared.publication_config();
        assert!(cfg_fk.player1_fullkey_enabled && !cfg_fk.handheld_enabled);
        {
            let mut guard = shared.inner.lock().unwrap();
            guard.supported_npad_style_set = 0x02; // Handheld only, while ids still include 0.
        }
        let cfg_hh = shared.publication_config();
        assert!(!cfg_hh.player1_fullkey_enabled && cfg_hh.handheld_enabled);
    }

    #[test]
    fn hid_disconnect_npad_107_p2_noop_and_p1_reconnect_103() {
        use crate::services::ServiceSet;

        let (mut kernel, caller) = make_kernel(PlatformFacts::SWITCH1);
        let mut router = IpcRouter::new().unwrap();
        let set = ServiceSet::new();
        set.register_into(router.registry_mut()).unwrap();
        let shared = set.hid_state();
        let (_g, hid_sess) = open_direct_session(&mut kernel, &mut router, "hid");
        let mut mem = MockGuestMem::new();
        let mut shm = encode_hid_shared_memory();
        let mut applied_cfg = shared.publication_config();
        let a_pressed = HidInputSample {
            buttons: npad_button::A,
            ..HidInputSample::default()
        };
        assert!(apply_hid_npad_publication(
            &mut shm,
            applied_cfg,
            applied_cfg,
            Some(a_pressed),
            true
        ));

        // 1. 107(npad_id = 1) keeps Player 1 connected and does NOT bump generation.
        let gen0 = shared.generation();
        let f107_p2 = build_cmif_req(true, &[], &[], &[], &[], &[], 107, &1_u32.to_le_bytes());
        assert_eq!(
            send_cmif(
                &mut router,
                &mut kernel,
                caller,
                hid_sess,
                &mut mem,
                &f107_p2
            )
            .result,
            ResultCode::SUCCESS
        );
        assert_eq!(shared.generation(), gen0);
        let cfg_p2 = shared.publication_config();
        assert!(cfg_p2.player1_fullkey_enabled && !cfg_p2.handheld_enabled);
        assert_eq!(
            read_entry_header_and_lifos(&shm, HID_NPAD_PLAYER1_ENTRY_IDX, 0),
            (
                1,
                1,
                12,
                npad_button::A,
                HID_NPAD_ATTR_CONNECTED_WIRED,
                true
            )
        );

        // 2. 107(npad_id = 0) disconnects Player 1; the console's own controller takes over, with A.
        let f107_p1 = build_cmif_req(true, &[], &[], &[], &[], &[], 107, &0_u32.to_le_bytes());
        assert_eq!(
            send_cmif(
                &mut router,
                &mut kernel,
                caller,
                hid_sess,
                &mut mem,
                &f107_p1
            )
            .result,
            ResultCode::SUCCESS
        );
        let cfg_no_p1 = shared.publication_config();
        assert!(!cfg_no_p1.player1_fullkey_enabled && cfg_no_p1.handheld_enabled);
        assert!(apply_hid_npad_publication(
            &mut shm,
            applied_cfg,
            cfg_no_p1,
            Some(a_pressed),
            true
        ));
        applied_cfg = cfg_no_p1;
        assert_eq!(
            read_entry_header_and_lifos(&shm, HID_NPAD_PLAYER1_ENTRY_IDX, 0),
            (0, 0, 0, 0, 0, false)
        );
        assert_eq!(
            read_entry_header_and_lifos(&shm, HID_NPAD_HANDHELD_ENTRY_IDX, 1),
            (2, 0x0C, 4, npad_button::A, HID_NPAD_ATTR_HANDHELD, true)
        );

        // 3. 103 reconnects previously 107-disconnected Player 1.
        let f103 = build_cmif_req(true, &[], &[], &[], &[], &[], 103, &[0_u8; 8]);
        assert_eq!(
            send_cmif(&mut router, &mut kernel, caller, hid_sess, &mut mem, &f103).result,
            ResultCode::SUCCESS
        );
        let cfg_re103 = shared.publication_config();
        assert!(cfg_re103.player1_fullkey_enabled && !cfg_re103.handheld_enabled);
        assert!(apply_hid_npad_publication(
            &mut shm,
            applied_cfg,
            cfg_re103,
            Some(a_pressed),
            false
        ));
        assert_eq!(
            read_entry_header_and_lifos(&shm, HID_NPAD_PLAYER1_ENTRY_IDX, 0),
            (
                1,
                1,
                12,
                npad_button::A,
                HID_NPAD_ATTR_CONNECTED_WIRED,
                true
            )
        );
    }

    #[test]
    fn hid_disconnect_npad_107_handheld_and_reconnect_109() {
        use crate::services::ServiceSet;

        let (mut kernel, caller) = make_kernel(PlatformFacts::SWITCH1);
        let mut router = IpcRouter::new().unwrap();
        let set = ServiceSet::new();
        set.register_into(router.registry_mut()).unwrap();
        let shared = set.hid_state();
        let (_g, hid_sess) = open_direct_session(&mut kernel, &mut router, "hid");
        let mut mem = MockGuestMem::new();
        let f100_hh = build_cmif_req(true, &[], &[], &[], &[], &[], 100, &2_u32.to_le_bytes());
        assert_eq!(
            send_cmif(
                &mut router,
                &mut kernel,
                caller,
                hid_sess,
                &mut mem,
                &f100_hh
            )
            .result,
            ResultCode::SUCCESS
        );
        let mut applied_cfg = shared.publication_config();
        let mut shm = encode_hid_shared_memory_for_config(applied_cfg);
        let a_pressed = HidInputSample {
            buttons: npad_button::A,
            ..HidInputSample::default()
        };
        assert!(apply_hid_npad_publication(
            &mut shm,
            applied_cfg,
            applied_cfg,
            Some(a_pressed),
            true
        ));

        // 1. 107(npad_id = 0x20) disconnects Handheld, the only one this program takes.
        let f107_hh = build_cmif_req(true, &[], &[], &[], &[], &[], 107, &0x20_u32.to_le_bytes());
        assert_eq!(
            send_cmif(
                &mut router,
                &mut kernel,
                caller,
                hid_sess,
                &mut mem,
                &f107_hh
            )
            .result,
            ResultCode::SUCCESS
        );
        let cfg_no_hh = shared.publication_config();
        assert!(!cfg_no_hh.player1_fullkey_enabled && !cfg_no_hh.handheld_enabled);
        assert!(apply_hid_npad_publication(
            &mut shm,
            applied_cfg,
            cfg_no_hh,
            Some(a_pressed),
            true
        ));
        applied_cfg = cfg_no_hh;
        assert_eq!(
            read_entry_header_and_lifos(&shm, HID_NPAD_PLAYER1_ENTRY_IDX, 0),
            (0, 0, 0, 0, 0, false)
        );
        assert_eq!(
            read_entry_header_and_lifos(&shm, HID_NPAD_HANDHELD_ENTRY_IDX, 1),
            (0, 0, 0, 0, 0, false)
        );

        // 2. 109 reconnects previously 107-disconnected Handheld.
        let mut rev3 = [0_u8; 16];
        rev3[0..4].copy_from_slice(&3_u32.to_le_bytes());
        let f109 = build_cmif_req(true, &[], &[], &[], &[], &[], 109, &rev3);
        assert_eq!(
            send_cmif(&mut router, &mut kernel, caller, hid_sess, &mut mem, &f109).result,
            ResultCode::SUCCESS
        );
        let cfg_re109 = shared.publication_config();
        assert!(!cfg_re109.player1_fullkey_enabled && cfg_re109.handheld_enabled);
        assert!(apply_hid_npad_publication(
            &mut shm,
            applied_cfg,
            cfg_re109,
            Some(a_pressed),
            false
        ));
        assert_eq!(
            read_entry_header_and_lifos(&shm, HID_NPAD_HANDHELD_ENTRY_IDX, 1),
            (2, 0x0C, 4, npad_button::A, HID_NPAD_ATTR_HANDHELD, true)
        );
    }

    #[test]
    fn hid_disconnect_npad_107_invalid_and_122_124_no_reactivate() {
        use crate::services::ServiceSet;

        let (mut kernel, caller) = make_kernel(PlatformFacts::SWITCH1);
        let mut router = IpcRouter::new().unwrap();
        let set = ServiceSet::new();
        set.register_into(router.registry_mut()).unwrap();
        let shared = set.hid_state();
        let (_g, hid_sess) = open_direct_session(&mut kernel, &mut router, "hid");
        let mut mem = MockGuestMem::new();
        let applied_cfg = shared.publication_config();

        // Invalid 107 (0x99) & short raw_in reject cleanly without bumping generation or mutating config.
        let gen_before_err = shared.generation();
        let f107_bad = build_cmif_req(true, &[], &[], &[], &[], &[], 107, &0x99_u32.to_le_bytes());
        assert_eq!(
            send_cmif(
                &mut router,
                &mut kernel,
                caller,
                hid_sess,
                &mut mem,
                &f107_bad
            )
            .result,
            HID_INVALID_NPAD_ID
        );
        let f107_short = build_unpadded_empty_cmif(107);
        assert_eq!(
            send_cmif(
                &mut router,
                &mut kernel,
                caller,
                hid_sess,
                &mut mem,
                &f107_short
            )
            .result,
            ResultCode::CMIF_INVALID_IN_RAW_SIZE
        );
        assert_eq!(shared.generation(), gen_before_err);
        assert_eq!(shared.publication_config(), applied_cfg);

        // 104 followed by 122/123/124 stays deactivated until 103/109.
        let f104 = build_cmif_req(true, &[], &[], &[], &[], &[], 104, &[0_u8; 8]);
        assert_eq!(
            send_cmif(&mut router, &mut kernel, caller, hid_sess, &mut mem, &f104).result,
            ResultCode::SUCCESS
        );
        let gen_after_104 = shared.generation();
        for cmd in 122..=124_u32 {
            let f_mode = build_cmif_req(true, &[], &[], &[], &[], &[], cmd, &[0_u8; 24]);
            assert_eq!(
                send_cmif(
                    &mut router,
                    &mut kernel,
                    caller,
                    hid_sess,
                    &mut mem,
                    &f_mode
                )
                .result,
                ResultCode::SUCCESS
            );
        }
        assert_eq!(shared.generation(), gen_after_104);
        let cfg_still_off = shared.publication_config();
        assert!(!cfg_still_off.player1_fullkey_enabled && !cfg_still_off.handheld_enabled);
        let f103 = build_cmif_req(true, &[], &[], &[], &[], &[], 103, &[0_u8; 8]);
        assert_eq!(
            send_cmif(&mut router, &mut kernel, caller, hid_sess, &mut mem, &f103).result,
            ResultCode::SUCCESS
        );
        let cfg_back_on = shared.publication_config();
        assert!(cfg_back_on.player1_fullkey_enabled && !cfg_back_on.handheld_enabled);
    }

    /// The Legend of Zelda: Link's Awakening saw L+R on two controllers at once and stayed at its
    /// title.
    #[test]
    fn the_program_sees_one_controller_whatever_it_takes() {
        let shared = HidSharedState::new();
        let sample = HidInputSample {
            buttons: npad_button::L | npad_button::R,
            ..HidInputSample::default()
        };
        // Bits of `NpadStyleSet`, and the slot where the player's controller shows up.
        for (styles, slot) in [
            (0x1F, HID_NPAD_PLAYER1_ENTRY_IDX),
            (0x03, HID_NPAD_PLAYER1_ENTRY_IDX),
            (0x02, HID_NPAD_HANDHELD_ENTRY_IDX),
        ] {
            shared.inner.lock().unwrap().supported_npad_style_set = styles;
            let cfg = shared.publication_config();
            let mut shm = encode_hid_shared_memory_for_config(cfg);
            assert!(apply_hid_npad_publication(
                &mut shm,
                cfg,
                cfg,
                Some(sample),
                true
            ));
            for (other, ring_of) in [
                (HID_NPAD_PLAYER1_ENTRY_IDX, 0),
                (HID_NPAD_HANDHELD_ENTRY_IDX, 1),
            ] {
                let buttons = read_entry_header_and_lifos(&shm, other, ring_of).3;
                let expected = if other == slot { sample.buttons } else { 0 };
                assert_eq!(buttons, expected, "styles {styles:#x}, slot {other}");
            }
        }
    }

    #[test]
    fn every_controller_has_its_own_event_which_comes_signaled() {
        use crate::svc::SvcRequest;

        let (mut kernel, dummy_caller) = make_kernel(PlatformFacts::SWITCH1);
        let caller = spawn_running_thread(&mut kernel, dummy_caller);
        let mut router = IpcRouter::new().unwrap();
        let set = crate::services::ServiceSet::new();
        set.register_into(router.registry_mut()).unwrap();
        let (_g, hid) = open_direct_session(&mut kernel, &mut router, "hid");
        let mut mem = MockGuestMem::new();
        let mut call = |kernel: &mut crate::svc::KernelState, command: u32, npad_id: u32| {
            let mut raw = [0_u8; 24];
            raw[..4].copy_from_slice(&npad_id.to_le_bytes());
            let request = build_cmif_req(true, &[], &[], &[], &[], &[], command, &raw);
            send_cmif(&mut router, kernel, caller, hid, &mut mem, &request)
        };
        let ask = |kernel: &mut crate::svc::KernelState, request: SvcRequest| {
            kernel.dispatch_svc(caller, request, None).result
        };
        let takes = |kernel: &mut crate::svc::KernelState, handle: u32| {
            ask(kernel, SvcRequest::ResetSignal { handle }) == ResultCode::SUCCESS
        };

        let ids = [0, 1, 2, 3, 4, 5, 6, 7, 0x20];
        let events = ids.map(|id| call(&mut kernel, 106, id).copy_handles[0]);
        for (id, &event) in ids.iter().zip(&events) {
            assert!(takes(&mut kernel, event), "controller {id:#x}");
        }
        for (id, &event) in ids.iter().zip(&events) {
            assert!(!takes(&mut kernel, event), "controller {id:#x} twice");
        }

        // The other controllers stay quiet when one changes. The console's own takes the place of the
        // first one that goes, and leaves again.
        let changed = |kernel: &mut crate::svc::KernelState| {
            let mut which = Vec::new();
            for (&id, &event) in ids.iter().zip(&events) {
                if takes(kernel, event) {
                    which.push(id);
                }
            }
            which
        };
        assert_eq!(call(&mut kernel, 124, 0).result, ResultCode::SUCCESS);
        assert_eq!(changed(&mut kernel), [0]);
        assert_eq!(call(&mut kernel, 107, 0).result, ResultCode::SUCCESS);
        assert_eq!(changed(&mut kernel), [0, 0x20]);
        assert_eq!(call(&mut kernel, 107, 0).result, ResultCode::SUCCESS);
        assert_eq!(changed(&mut kernel), []);
        for activate in [103, 109] {
            assert_eq!(call(&mut kernel, activate, 0).result, ResultCode::SUCCESS);
            assert_eq!(changed(&mut kernel), [0, 0x20]);
            assert_eq!(call(&mut kernel, 107, 0).result, ResultCode::SUCCESS);
            assert_eq!(changed(&mut kernel), [0, 0x20]);
        }
        // What the program takes changes: any of them may have.
        assert_eq!(call(&mut kernel, 100, 0x07).result, ResultCode::SUCCESS);
        assert!(events.iter().all(|&event| takes(&mut kernel, event)));

        // Asking again gives the same event, signaled again.
        let again = call(&mut kernel, 106, 3).copy_handles[0];
        assert!(takes(&mut kernel, again) && !takes(&mut kernel, events[3]));
        assert_eq!(call(&mut kernel, 106, 8).result, HID_INVALID_NPAD_ID);
    }

    #[test]
    fn hid_disconnect_npad_signals_event_is_idempotent_and_cross_pairs_reconnect() {
        use crate::services::ServiceSet;
        use crate::svc::SvcRequest;

        let (mut kernel, dummy_caller) = make_kernel(PlatformFacts::SWITCH1);
        let caller = spawn_running_thread(&mut kernel, dummy_caller);
        let mut router = IpcRouter::new().unwrap();
        let set = ServiceSet::new();
        set.register_into(router.registry_mut()).unwrap();
        let shared = set.hid_state();
        let (_g, hid_sess) = open_direct_session(&mut kernel, &mut router, "hid");
        let mut mem = MockGuestMem::new();

        let f100_hh = build_cmif_req(true, &[], &[], &[], &[], &[], 100, &2_u32.to_le_bytes());
        assert_eq!(
            send_cmif(
                &mut router,
                &mut kernel,
                caller,
                hid_sess,
                &mut mem,
                &f100_hh
            )
            .result,
            ResultCode::SUCCESS
        );
        let f106 = build_cmif_req(true, &[], &[], &[], &[], &[], 106, &0x20_u128.to_le_bytes());
        let ev_h =
            send_cmif(&mut router, &mut kernel, caller, hid_sess, &mut mem, &f106).copy_handles[0];
        let poll_ev = |k: &mut crate::svc::KernelState| {
            k.dispatch_svc(
                caller,
                SvcRequest::WaitSynchronization {
                    handles: vec![ev_h],
                    timeout_ns: 0,
                },
                None,
            )
            .result
        };
        let clear_ev = |k: &mut crate::svc::KernelState| {
            assert_eq!(
                k.dispatch_svc(caller, SvcRequest::ResetSignal { handle: ev_h }, None)
                    .result,
                ResultCode::SUCCESS
            );
        };
        clear_ev(&mut kernel);
        assert_eq!(poll_ev(&mut kernel), ResultCode::KERNEL_TIMED_OUT);

        // 1. 107(0x20) disconnects handheld, bumps generation, signals event; repeated 107(0x20) is idempotent.
        let gen0 = shared.generation();
        let f107_hh = build_cmif_req(true, &[], &[], &[], &[], &[], 107, &0x20_u32.to_le_bytes());
        assert_eq!(
            send_cmif(
                &mut router,
                &mut kernel,
                caller,
                hid_sess,
                &mut mem,
                &f107_hh
            )
            .result,
            ResultCode::SUCCESS
        );
        let gen1 = shared.generation();
        assert_eq!(gen1, gen0 + 1);
        assert!(!shared.publication_config().handheld_enabled);
        assert_eq!(poll_ev(&mut kernel), ResultCode::SUCCESS);
        clear_ev(&mut kernel);

        // Second 107(0x20) must NOT bump generation or re-signal event.
        assert_eq!(
            send_cmif(
                &mut router,
                &mut kernel,
                caller,
                hid_sess,
                &mut mem,
                &f107_hh
            )
            .result,
            ResultCode::SUCCESS
        );
        assert_eq!(shared.generation(), gen1);
        assert_eq!(poll_ev(&mut kernel), ResultCode::KERNEL_TIMED_OUT);

        // Cross-pair: 107(0x20) -> 103 reconnects handheld.
        let f103 = build_cmif_req(true, &[], &[], &[], &[], &[], 103, &[0_u8; 8]);
        assert_eq!(
            send_cmif(&mut router, &mut kernel, caller, hid_sess, &mut mem, &f103).result,
            ResultCode::SUCCESS
        );
        assert!(shared.publication_config().handheld_enabled);
        assert_eq!(poll_ev(&mut kernel), ResultCode::SUCCESS);

        // 2. 107(0) disconnects player1, bumps generation; repeated 107(0) is idempotent.
        let f100_all = build_cmif_req(true, &[], &[], &[], &[], &[], 100, &7_u32.to_le_bytes());
        assert_eq!(
            send_cmif(
                &mut router,
                &mut kernel,
                caller,
                hid_sess,
                &mut mem,
                &f100_all
            )
            .result,
            ResultCode::SUCCESS
        );
        let gen2 = shared.generation();
        let f107_p1 = build_cmif_req(true, &[], &[], &[], &[], &[], 107, &0_u32.to_le_bytes());
        assert_eq!(
            send_cmif(
                &mut router,
                &mut kernel,
                caller,
                hid_sess,
                &mut mem,
                &f107_p1
            )
            .result,
            ResultCode::SUCCESS
        );
        let gen3 = shared.generation();
        assert_eq!(gen3, gen2 + 1);
        assert!(!shared.publication_config().player1_fullkey_enabled);

        // Second 107(0) must NOT bump generation.
        assert_eq!(
            send_cmif(
                &mut router,
                &mut kernel,
                caller,
                hid_sess,
                &mut mem,
                &f107_p1
            )
            .result,
            ResultCode::SUCCESS
        );
        assert_eq!(shared.generation(), gen3);

        // Cross-pair: 107(0) -> 109 reconnects player1.
        let mut raw_109 = Vec::new();
        raw_109.extend_from_slice(&3_u32.to_le_bytes());
        raw_109.extend_from_slice(&0_u32.to_le_bytes());
        let f109 = build_cmif_req(true, &[], &[], &[], &[], &[], 109, &raw_109);
        assert_eq!(
            send_cmif(&mut router, &mut kernel, caller, hid_sess, &mut mem, &f109).result,
            ResultCode::SUCCESS
        );
        assert!(shared.publication_config().player1_fullkey_enabled);
    }

    #[test]
    fn w28a1_all_six_styles_eight_players_colors_sl_sr_and_horizontal_rotation() {
        let mut cfg = HidNpadPublicationConfig::default();
        let styles = [
            HidNpadStyle::Fullkey,
            HidNpadStyle::JoyDual,
            HidNpadStyle::JoyLeft,
            HidNpadStyle::JoyRight,
            HidNpadStyle::Gc,
            HidNpadStyle::Fullkey,
            HidNpadStyle::JoyLeft,
            HidNpadStyle::JoyRight,
        ];
        for (idx, style) in styles.into_iter().enumerate() {
            cfg.players[idx] = HidNpadSlotConfig {
                enabled: true,
                style,
            };
        }
        cfg.joy_hold_horizontal = true;
        let mut shm = encode_hid_shared_memory_for_config(cfg);

        // Verify all 8 player slots + Handheld (entry 8) headers & colors
        let p2_base = HID_NPAD_SHM_OFFSET + HID_NPAD_ENTRY_STRIDE; // Player 2 = JoyDual
        assert_eq!(read_u32_le(&shm, p2_base), Some(0x04)); // style_tag JoyDual
        assert_eq!(
            read_u32_le(&shm, p2_base + HID_NPAD_JOYCON_COLOR_OFFSET),
            Some(0)
        ); // Ok
        assert_eq!(
            read_u32_le(&shm, p2_base + HID_NPAD_JOYCON_COLOR_OFFSET + 4),
            Some(HID_NPAD_JOYCON_LEFT_BODY_COLOR)
        );
        assert_eq!(
            read_u32_le(&shm, p2_base + HID_NPAD_JOYCON_COLOR_OFFSET + 8),
            Some(HID_NPAD_JOYCON_LEFT_BUTTON_COLOR)
        );
        assert_eq!(
            read_u32_le(&shm, p2_base + HID_NPAD_JOYCON_COLOR_OFFSET + 12),
            Some(HID_NPAD_JOYCON_RIGHT_BODY_COLOR)
        );
        assert_eq!(
            read_u32_le(&shm, p2_base + HID_NPAD_JOYCON_COLOR_OFFSET + 16),
            Some(HID_NPAD_JOYCON_RIGHT_BUTTON_COLOR)
        );
        assert_eq!(
            read_u32_le(&shm, p2_base + HID_NPAD_DEVICE_TYPE_OFFSET),
            Some(0x30)
        );
        assert_eq!(shm[p2_base + HID_NPAD_APPLET_FOOTER_TYPE_OFFSET], 5);

        // Player 3 = JoyLeft Horizontal (style 0x08, assignment_mode=1, footer=8)
        let p3_base = HID_NPAD_SHM_OFFSET + 2 * HID_NPAD_ENTRY_STRIDE;
        assert_eq!(read_u32_le(&shm, p3_base), Some(0x08));
        assert_eq!(
            read_u32_le(&shm, p3_base + HID_NPAD_ASSIGNMENT_MODE_OFFSET),
            Some(1)
        );
        assert_eq!(
            read_u32_le(&shm, p3_base + HID_NPAD_DEVICE_TYPE_OFFSET),
            Some(0x10)
        );
        assert_eq!(shm[p3_base + HID_NPAD_APPLET_FOOTER_TYPE_OFFSET], 8);

        // Player 4 = JoyRight Horizontal (style 0x10, assignment_mode=1, footer=10)
        let p4_base = HID_NPAD_SHM_OFFSET + 3 * HID_NPAD_ENTRY_STRIDE;
        assert_eq!(read_u32_le(&shm, p4_base), Some(0x10));
        assert_eq!(
            read_u32_le(&shm, p4_base + HID_NPAD_ASSIGNMENT_MODE_OFFSET),
            Some(1)
        );
        assert_eq!(
            read_u32_le(&shm, p4_base + HID_NPAD_DEVICE_TYPE_OFFSET),
            Some(0x20)
        );
        assert_eq!(shm[p4_base + HID_NPAD_APPLET_FOOTER_TYPE_OFFSET], 10);

        // Player 5 = Gc (style 0x20, ring 5, footer=13)
        let p5_base = HID_NPAD_SHM_OFFSET + 4 * HID_NPAD_ENTRY_STRIDE;
        assert_eq!(read_u32_le(&shm, p5_base), Some(0x20));
        assert_eq!(shm[p5_base + HID_NPAD_APPLET_FOOTER_TYPE_OFFSET], 13);

        // Push SL/SR + stick to JoyLeft (ring 3) and JoyRight (ring 4) with horizontal rotation
        let sample = HidInputSample {
            buttons: npad_button::SL | npad_button::SR,
            left_x: 10_000,
            left_y: 20_000,
            right_x: 0,
            right_y: 0,
        };
        assert_eq!(
            rotate_stick_for_single_joycon(HidNpadStyle::JoyLeft, true, 10_000, 20_000),
            (-20_000, 10_000)
        );
        assert_eq!(
            rotate_stick_for_single_joycon(HidNpadStyle::JoyRight, true, 10_000, 20_000),
            (20_000, -10_000)
        );
        assert_eq!(
            rotate_stick_for_single_joycon(HidNpadStyle::JoyLeft, false, 10_000, 20_000),
            (10_000, 20_000)
        );
        assert_eq!(
            rotate_stick_for_single_joycon(HidNpadStyle::Fullkey, true, 10_000, 20_000),
            (10_000, 20_000)
        );

        assert!(HidNpadStyle::JoyLeft.is_single_joycon());
        assert!(HidNpadStyle::JoyRight.is_single_joycon());
        assert!(!HidNpadStyle::Fullkey.is_single_joycon());
        assert!(!HidNpadStyle::Handheld.is_single_joycon());
        assert!(!HidNpadStyle::JoyDual.is_single_joycon());
        assert!(!HidNpadStyle::Gc.is_single_joycon());

        let mut p1_slot_off = HidNpadPublicationConfig::default();
        p1_slot_off.players[0].enabled = false;
        assert_eq!(p1_slot_off.effective_slot(0), None);

        let mut tiny_buf = [0u8; 64];
        assert!(!push_hid_npad_sample_for_style(
            &mut tiny_buf,
            2,
            HidNpadStyle::JoyLeft,
            sample,
            true
        ));
        assert!(push_hid_npad_sample_for_style(
            &mut shm,
            2,
            HidNpadStyle::JoyLeft,
            sample,
            true
        ));
        assert!(!push_hid_npad_sample_for_style(
            &mut shm,
            HID_NPAD_ENTRY_COUNT,
            HidNpadStyle::JoyLeft,
            sample,
            true
        ));
        // Read latest slot in ring 3 of entry 2 (tail moved from 1 to 2)
        let ring3_base = p3_base + HID_NPAD_FIRST_LIFO_OFFSET + 3 * HID_NPAD_GENERIC_LIFO_SIZE;
        let slot2 = ring3_base + 0x20 + 2 * HID_NPAD_ATOMIC_STORAGE_SIZE;
        let btns = read_u64_le(&shm, slot2 + 0x10).unwrap();
        assert_ne!(btns & npad_button::SL, 0);
        assert_ne!(btns & npad_button::SR, 0);
        assert_ne!(btns & npad_button::STICK_L_LEFT, 0); // rotated lx = -20_000 <= -16384
        assert_eq!(
            i32::from_le_bytes(shm[slot2 + 0x18..slot2 + 0x1C].try_into().unwrap()),
            -20_000
        );
        assert_eq!(
            i32::from_le_bytes(shm[slot2 + 0x1C..slot2 + 0x20].try_into().unwrap()),
            10_000
        );
    }

    #[test]
    fn w28a1_touch_screen_lifo_init_push_clamp_and_cap() {
        let mut shm = encode_hid_shared_memory();
        let base = HID_TOUCH_SCREEN_SHM_OFFSET;
        assert_eq!(
            read_i64_le(&shm, base + 0x08),
            Some(HID_LIFO_TOTAL_BUFFER_COUNT)
        );
        assert_eq!(read_i64_le(&shm, base + 0x10), Some(1));
        assert_eq!(read_i64_le(&shm, base + 0x18), Some(2));
        // Slot 1 has untorn outer_seq = 4, sampling_number = 2, entry_count = 0
        let slot1 = base + 0x20 + HID_TOUCH_SCREEN_ATOMIC_STORAGE_SIZE;
        assert_eq!(read_i64_le(&shm, slot1), Some(4));
        assert_eq!(read_i64_le(&shm, slot1 + 0x08), Some(2));
        assert_eq!(read_u32_le(&shm, slot1 + 0x10), Some(0));

        // Too-small buffer fails closed; exact minimum buffer succeeds
        let mut tiny = [0u8; 64];
        assert!(!push_touch_screen_sample(&mut tiny, &[]));
        let mut exact_touch_buf =
            vec![0u8; HID_TOUCH_SCREEN_SHM_OFFSET + HID_TOUCH_SCREEN_LIFO_SIZE];
        assert!(push_touch_screen_sample(&mut exact_touch_buf, &[]));

        // Push 18 touches (capped to 16) with out-of-range coordinates (clamped to 1280x720)
        let mut pts = Vec::new();
        for idx in 0..18_u32 {
            pts.push(HidTouchPoint {
                finger_id: idx,
                x: if idx == 0 {
                    2000
                } else {
                    idx.saturating_mul(10)
                },
                y: if idx == 0 {
                    999
                } else {
                    idx.saturating_mul(20)
                },
                diameter_x: 12,
                diameter_y: 14,
                rotation_angle: 45,
                attribute: 1,
            });
        }
        assert!(push_touch_screen_sample(&mut shm, &pts));
        assert_eq!(read_i64_le(&shm, base + 0x10), Some(2));
        assert_eq!(read_i64_le(&shm, base + 0x18), Some(3));
        let slot2 = base + 0x20 + 2 * HID_TOUCH_SCREEN_ATOMIC_STORAGE_SIZE;
        assert_eq!(read_i64_le(&shm, slot2), Some(6));
        assert_eq!(read_i64_le(&shm, slot2 + 0x08), Some(3));
        assert_eq!(read_u32_le(&shm, slot2 + 0x10), Some(16));
        let st0 = slot2 + 0x18;
        assert_eq!(read_u32_le(&shm, st0 + 0x08), Some(1)); // attribute
        assert_eq!(read_u32_le(&shm, st0 + 0x0C), Some(0)); // finger_id
        assert_eq!(read_u32_le(&shm, st0 + 0x10), Some(HID_TOUCH_SENSOR_WIDTH));
        assert_eq!(read_u32_le(&shm, st0 + 0x14), Some(HID_TOUCH_SENSOR_HEIGHT));
        assert_eq!(read_u32_le(&shm, st0 + 0x18), Some(12));
        assert_eq!(read_u32_le(&shm, st0 + 0x1C), Some(14));
        assert_eq!(
            i32::from_le_bytes(shm[st0 + 0x20..st0 + 0x24].try_into().unwrap()),
            45
        );
    }

    #[test]
    fn w28a1_sixaxis_lifo_rings_and_handles() {
        // 1. Verify SixAxis LIFOs in SHM have neutral gravity (0, 0, -1) and identity orientation
        let mut cfg = HidNpadPublicationConfig::default();
        cfg.players[1] = HidNpadSlotConfig {
            enabled: true,
            style: HidNpadStyle::Gc,
        };
        let shm = encode_hid_shared_memory_for_config(cfg);
        let p1_six = HID_NPAD_SHM_OFFSET + HID_NPAD_SIXAXIS_FIRST_LIFO_OFFSET;
        assert_eq!(
            read_i64_le(&shm, p1_six + 0x08),
            Some(HID_LIFO_TOTAL_BUFFER_COUNT)
        );
        assert_eq!(read_i64_le(&shm, p1_six + 0x10), Some(1));
        assert_eq!(read_i64_le(&shm, p1_six + 0x18), Some(2));
        let s1 = p1_six + 0x20 + HID_NPAD_SIXAXIS_ATOMIC_STORAGE_SIZE;
        assert_eq!(read_i64_le(&shm, s1), Some(4));
        assert_eq!(read_i64_le(&shm, s1 + 0x10), Some(2));
        assert_eq!(
            f32::from_le_bytes(shm[s1 + 0x20..s1 + 0x24].try_into().unwrap()),
            -1.0
        );
        assert_eq!(
            f32::from_le_bytes(shm[s1 + 0x3C..s1 + 0x40].try_into().unwrap()),
            1.0
        );
        assert_eq!(
            f32::from_le_bytes(shm[s1 + 0x4C..s1 + 0x50].try_into().unwrap()),
            1.0
        );
        assert_eq!(
            f32::from_le_bytes(shm[s1 + 0x5C..s1 + 0x60].try_into().unwrap()),
            1.0
        );
        assert_eq!(read_u32_le(&shm, s1 + 0x60), Some(1)); // connected

        // Gc has no SixAxis motion -> attribute is_connected == 0
        let p2_six =
            HID_NPAD_SHM_OFFSET + HID_NPAD_ENTRY_STRIDE + HID_NPAD_SIXAXIS_FIRST_LIFO_OFFSET;
        let p2_s1 = p2_six + 0x20 + HID_NPAD_SIXAXIS_ATOMIC_STORAGE_SIZE;
        assert_eq!(read_u32_le(&shm, p2_s1 + 0x60), Some(0));

        // 2. Verify get_six_axis_sensor_handles
        assert_eq!(
            get_six_axis_sensor_handles(0, HidNpadStyle::Fullkey).len(),
            1
        );
        assert_eq!(
            get_six_axis_sensor_handles(0, HidNpadStyle::JoyDual).len(),
            2
        );
        assert_eq!(
            get_six_axis_sensor_handles(0, HidNpadStyle::JoyRight),
            vec![u32::from_le_bytes([7, 0, 1, 0])]
        );
        assert_eq!(
            get_six_axis_sensor_handles(0, HidNpadStyle::Gc),
            Vec::<u32>::new()
        );
        assert_eq!(
            get_six_axis_sensor_handles(99, HidNpadStyle::Fullkey),
            Vec::<u32>::new()
        );
    }

    fn make_sixaxis_raw_req(cmd_id: u32, raw_in: &[u8]) -> IpcRequest<'_> {
        IpcRequest {
            cmd_id,
            raw_in,
            caller_pid: Some(1),
            buffers_x: &[],
            buffers_a: &[],
            buffer_b_lens: &[],
            buffer_c_lens: &[],
            copy_handles: &[],
            move_handles: &[],
            domain_in_objects: &[],
            is_tipc: false,
        }
    }

    #[test]
    fn w28a1_sixaxis_ipc_raw_boundaries_and_cap() {
        let handle = get_six_axis_sensor_handles(0, HidNpadStyle::Fullkey)[0];
        let h_bytes = handle.to_le_bytes();
        let mut raw_srv = HidServer::new();
        assert_eq!(
            raw_srv
                .handle_sixaxis_cmd(&make_sixaxis_raw_req(66, &h_bytes))
                .result,
            ResultCode::SUCCESS
        );
        assert!(
            raw_srv
                .sixaxis_sensors
                .get(&handle)
                .expect("h")
                .has_flag(SIXAXIS_FLAG_STARTED)
        );
        assert_eq!(
            raw_srv
                .handle_sixaxis_cmd(&make_sixaxis_raw_req(67, &h_bytes))
                .result,
            ResultCode::SUCCESS
        );
        assert!(
            !raw_srv
                .sixaxis_sensors
                .get(&handle)
                .expect("h")
                .has_flag(SIXAXIS_FLAG_STARTED)
        );
        assert_eq!(
            raw_srv
                .handle_sixaxis_cmd(&make_sixaxis_raw_req(310, &[0u8; 8]))
                .result,
            ResultCode::SUCCESS
        );
        // Valid handles for 64-entry cap: vary (npad_type, npad_id, device_index) within valid bounds
        let mut extra_count = 1_usize;
        'fill: for style_idx in 3_u8..=34 {
            for npad_id in 0_u8..=7 {
                for dev_idx in 0_u8..=2 {
                    let eh = u32::from_le_bytes([style_idx, npad_id, dev_idx, 0]);
                    if eh == handle {
                        continue;
                    }
                    assert_eq!(
                        raw_srv
                            .handle_sixaxis_cmd(&make_sixaxis_raw_req(66, &eh.to_le_bytes()))
                            .result,
                        ResultCode::SUCCESS
                    );
                    extra_count = extra_count.saturating_add(1);
                    if extra_count >= MAX_SIXAXIS_SENSOR_HANDLES {
                        break 'fill;
                    }
                }
            }
        }
        assert_eq!(
            raw_srv
                .handle_sixaxis_cmd(&make_sixaxis_raw_req(66, &h_bytes))
                .result,
            ResultCode::SUCCESS
        );
        let overflow_h = u32::from_le_bytes([33, 0x20, 2, 0]).to_le_bytes();
        assert_eq!(
            raw_srv
                .handle_sixaxis_cmd(&make_sixaxis_raw_req(66, &overflow_h))
                .result,
            ResultCode::KERNEL_OUT_OF_RESOURCE
        );
        // Invalid SixAxisSensorHandle checks: bad npad_id -> HID_INVALID_NPAD_ID; dev_idx >= 3 -> OutOfRange
        let bad_npad_h = u32::from_le_bytes([3, 99, 0, 0]).to_le_bytes();
        let bad_dev_h = u32::from_le_bytes([3, 0, 3, 0]).to_le_bytes();
        for cmd in [66_u32, 67, 68, 71, 72] {
            assert_eq!(
                raw_srv
                    .handle_sixaxis_cmd(&make_sixaxis_raw_req(cmd, &bad_npad_h))
                    .result,
                HID_INVALID_NPAD_ID
            );
            assert_eq!(
                raw_srv
                    .handle_sixaxis_cmd(&make_sixaxis_raw_req(cmd, &bad_dev_h))
                    .result,
                HID_NPAD_DEVICE_INDEX_OUT_OF_RANGE
            );
        }
        let mut raw_69_bad = [0u8; 8];
        raw_69_bad[4..8].copy_from_slice(&bad_npad_h);
        assert_eq!(
            raw_srv
                .handle_sixaxis_cmd(&make_sixaxis_raw_req(69, &raw_69_bad))
                .result,
            HID_INVALID_NPAD_ID
        );
        let mut raw_70_bad = [0u8; 12];
        raw_70_bad[0..4].copy_from_slice(&bad_dev_h);
        assert_eq!(
            raw_srv
                .handle_sixaxis_cmd(&make_sixaxis_raw_req(70, &raw_70_bad))
                .result,
            HID_NPAD_DEVICE_INDEX_OUT_OF_RANGE
        );
        for (cmd, bad_len) in [
            (66_u32, 3_usize),
            (67, 3),
            (68, 3),
            (69, 7),
            (70, 11),
            (71, 3),
            (72, 3),
            (310, 7),
        ] {
            let bad_bytes = vec![0u8; bad_len];
            assert_eq!(
                raw_srv
                    .handle_sixaxis_cmd(&make_sixaxis_raw_req(cmd, &bad_bytes))
                    .result,
                ResultCode::CMIF_INVALID_IN_RAW_SIZE
            );
        }
    }

    #[test]
    fn w28a1_sixaxis_ipc_commands() {
        // 3. Stateful SixAxis IPC commands (66..=72, 310)
        let (mut kernel, caller) = make_kernel(PlatformFacts::SWITCH1);
        let mut router = IpcRouter::new().unwrap();
        let set = crate::services::ServiceSet::new();
        set.register_into(router.registry_mut()).unwrap();
        let (_gh, hid_sess) = open_direct_session(&mut kernel, &mut router, "hid");
        let mut mem = MockGuestMem::new();
        let handle = get_six_axis_sensor_handles(0, HidNpadStyle::Fullkey)[0];
        let h_bytes = handle.to_le_bytes();

        // Start(66) & Stop(67) via CMIF + exact raw_in truncation & started flag checks
        for cmd in [66_u32, 67] {
            let f = build_cmif_req(true, &[], &[], &[], &[], &[], cmd, &h_bytes);
            assert_eq!(
                send_cmif(&mut router, &mut kernel, caller, hid_sess, &mut mem, &f).result,
                ResultCode::SUCCESS
            );
        }

        // IsFusionEnabled(68) defaults true -> EnableFusion(69, false) -> IsFusionEnabled(68) == false
        let f68 = build_cmif_req(true, &[], &[], &[], &[], &[], 68, &h_bytes);
        let r68_def = send_cmif(&mut router, &mut kernel, caller, hid_sess, &mut mem, &f68);
        assert_eq!(r68_def.result, ResultCode::SUCCESS);
        assert_eq!(r68_def.raw_out.first().copied(), Some(1));

        let mut raw_69 = vec![0u8; 8];
        raw_69[0] = 0; // disable
        raw_69[4..8].copy_from_slice(&h_bytes);
        let f69 = build_cmif_req(true, &[], &[], &[], &[], &[], 69, &raw_69);
        assert_eq!(
            send_cmif(&mut router, &mut kernel, caller, hid_sess, &mut mem, &f69).result,
            ResultCode::SUCCESS
        );
        let r68_off = send_cmif(&mut router, &mut kernel, caller, hid_sess, &mut mem, &f68);
        assert_eq!(r68_off.raw_out.first().copied(), Some(0));

        // SetFusionParameters(70) -> GetFusionParameters(71) -> ResetFusionParameters(72)
        let mut raw_70 = Vec::new();
        raw_70.extend_from_slice(&h_bytes);
        raw_70.extend_from_slice(&0.5_f32.to_le_bytes());
        raw_70.extend_from_slice(&1.25_f32.to_le_bytes());
        let f70 = build_cmif_req(true, &[], &[], &[], &[], &[], 70, &raw_70);
        assert_eq!(
            send_cmif(&mut router, &mut kernel, caller, hid_sess, &mut mem, &f70).result,
            ResultCode::SUCCESS
        );
        let f71 = build_cmif_req(true, &[], &[], &[], &[], &[], 71, &h_bytes);
        let r71 = send_cmif(&mut router, &mut kernel, caller, hid_sess, &mut mem, &f71);
        assert_eq!(r71.result, ResultCode::SUCCESS);
        assert_eq!(
            f32::from_le_bytes(r71.raw_out[0..4].try_into().unwrap()),
            0.5
        );
        assert_eq!(
            f32::from_le_bytes(r71.raw_out[4..8].try_into().unwrap()),
            1.25
        );

        // Boundary (0.0, 0.0) succeeds; out-of-range param1 -> HID_INVALID_SIXAXIS_FUSION_RANGE;
        // negative / NaN param2 -> KERNEL_INVALID_ARGUMENT
        for (p1, p2, expected_rc) in [
            (0.0_f32, 0.0_f32, ResultCode::SUCCESS),
            (1.5_f32, 0.4_f32, HID_INVALID_SIXAXIS_FUSION_RANGE),
            (0.5_f32, -0.1_f32, ResultCode::KERNEL_INVALID_ARGUMENT),
            (0.5_f32, f32::NAN, ResultCode::KERNEL_INVALID_ARGUMENT),
        ] {
            let mut raw_70_case = Vec::new();
            raw_70_case.extend_from_slice(&h_bytes);
            raw_70_case.extend_from_slice(&p1.to_le_bytes());
            raw_70_case.extend_from_slice(&p2.to_le_bytes());
            let f70_case = build_cmif_req(true, &[], &[], &[], &[], &[], 70, &raw_70_case);
            assert_eq!(
                send_cmif(
                    &mut router,
                    &mut kernel,
                    caller,
                    hid_sess,
                    &mut mem,
                    &f70_case
                )
                .result,
                expected_rc
            );
        }

        let f72 = build_cmif_req(true, &[], &[], &[], &[], &[], 72, &h_bytes);
        assert_eq!(
            send_cmif(&mut router, &mut kernel, caller, hid_sess, &mut mem, &f72).result,
            ResultCode::SUCCESS
        );
        // cmd 72 also restores fusion_enabled = true
        let r68_after_72 = send_cmif(&mut router, &mut kernel, caller, hid_sess, &mut mem, &f68);
        assert_eq!(r68_after_72.raw_out.first().copied(), Some(1));
        let r71_rst = send_cmif(&mut router, &mut kernel, caller, hid_sess, &mut mem, &f71);
        assert_eq!(
            f32::from_le_bytes(r71_rst.raw_out[0..4].try_into().unwrap()),
            HID_SIXAXIS_DEFAULT_FUSION_PARAM1
        );

        // ResetSevenSixAxisSensorTimestamp(310)
        let f310 = build_cmif_req(true, &[], &[], &[], &[], &[], 310, &[0u8; 8]);
        assert_eq!(
            send_cmif(&mut router, &mut kernel, caller, hid_sess, &mut mem, &f310).result,
            ResultCode::SUCCESS
        );
    }

    #[test]
    fn w28a1_style_set_and_joy_assignment_single_dual_no_excluded_leak() {
        let (mut kernel, caller) = make_kernel(PlatformFacts::SWITCH1);
        let mut router = IpcRouter::new().unwrap();
        let set = crate::services::ServiceSet::new();
        set.register_into(router.registry_mut()).unwrap();
        let shared = set.hid_state();
        let (_gh, hid_sess) = open_direct_session(&mut kernel, &mut router, "hid");
        let mut mem = MockGuestMem::new();

        // Connect Player 2 as Fullkey (only connected changes), then JoyDual (only style changes),
        // then idempotent repeat (generation stays unchanged); reject player_idx = 8
        let g0 = shared.generation();
        assert!(shared.set_player_slot(1, true, HidNpadStyle::Fullkey));
        assert_eq!(shared.generation(), g0 + 1);
        assert!(shared.set_player_slot(1, true, HidNpadStyle::JoyDual));
        assert_eq!(shared.generation(), g0 + 2);
        assert!(shared.set_player_slot(1, true, HidNpadStyle::JoyDual));
        assert_eq!(shared.generation(), g0 + 2);
        assert!(!shared.set_player_slot(8, true, HidNpadStyle::Fullkey));

        // Allow Fullkey | JoyDual | JoyLeft | JoyRight (0x1D)
        let f100 = build_cmif_req(true, &[], &[], &[], &[], &[], 100, &0x1D_u32.to_le_bytes());
        assert_eq!(
            send_cmif(&mut router, &mut kernel, caller, hid_sess, &mut mem, &f100).result,
            ResultCode::SUCCESS
        );
        let prev_cfg = shared.publication_config();
        let mut shm = encode_hid_shared_memory_for_config(prev_cfg);

        // Switch Player 1 to Single Right Joy-Con (cmd 123, npad_id=0, device_type=1)
        let mut raw_123_right = [0u8; 24];
        raw_123_right[16..24].copy_from_slice(&1_u64.to_le_bytes());
        let f123 = build_cmif_req(true, &[], &[], &[], &[], &[], 123, &raw_123_right);
        assert_eq!(
            send_cmif(&mut router, &mut kernel, caller, hid_sess, &mut mem, &f123).result,
            ResultCode::SUCCESS
        );
        let cfg_right = shared.publication_config();
        assert_eq!(cfg_right.players[0].style, HidNpadStyle::JoyRight);
        assert!(cfg_right.players[0].enabled);

        let a_sample = HidInputSample {
            buttons: npad_button::A,
            ..HidInputSample::default()
        };
        assert!(apply_hid_npad_publication(
            &mut shm,
            prev_cfg,
            cfg_right,
            Some(a_sample),
            true
        ));
        // Ring 4 (JoyRight) receives A with HID_NPAD_ATTR_JOY_RIGHT (0x11); Ring 0 (Fullkey) neutralized (attr=0)
        assert_eq!(
            read_entry_header_and_lifos(&shm, 0, 4),
            (
                0x10,
                0x20,
                11,
                npad_button::A,
                HID_NPAD_ATTR_JOY_RIGHT,
                true
            )
        );
        assert_eq!(read_entry_header_and_lifos(&shm, 0, 0).3, 0);
        assert_eq!(read_entry_header_and_lifos(&shm, 0, 0).4, 0);

        // Switch Player 1 back to Dual (cmd 124 -> JoyDual since 0x04 is in style_set)
        let f124 = build_cmif_req(true, &[], &[], &[], &[], &[], 124, &[0u8; 16]);
        assert_eq!(
            send_cmif(&mut router, &mut kernel, caller, hid_sess, &mut mem, &f124).result,
            ResultCode::SUCCESS
        );
        let cfg_dual = shared.publication_config();
        assert_eq!(cfg_dual.players[0].style, HidNpadStyle::JoyDual);

        // Exclude JoyDual (keep only Fullkey = 0x01) -> both P1 and P2 disable (zero leak!)
        let f100_fk = build_cmif_req(true, &[], &[], &[], &[], &[], 100, &0x01_u32.to_le_bytes());
        assert_eq!(
            send_cmif(
                &mut router,
                &mut kernel,
                caller,
                hid_sess,
                &mut mem,
                &f100_fk
            )
            .result,
            ResultCode::SUCCESS
        );
        let cfg_excluded = shared.publication_config();
        assert!(!cfg_excluded.players[0].enabled);
        assert!(!cfg_excluded.players[1].enabled);
        assert!(apply_hid_npad_publication(
            &mut shm,
            cfg_dual,
            cfg_excluded,
            Some(a_sample),
            true
        ));
        assert_eq!(read_entry_header_and_lifos(&shm, 0, 2).0, 0);
        assert_eq!(read_entry_header_and_lifos(&shm, 1, 2).0, 0);

        // Invalid joy_device_type in cmd 123 fails closed
        let mut raw_123_bad = [0u8; 24];
        raw_123_bad[16..24].copy_from_slice(&2_u64.to_le_bytes());
        let f123_bad = build_cmif_req(true, &[], &[], &[], &[], &[], 123, &raw_123_bad);
        assert_eq!(
            send_cmif(
                &mut router,
                &mut kernel,
                caller,
                hid_sess,
                &mut mem,
                &f123_bad
            )
            .result,
            ResultCode::KERNEL_INVALID_ENUM_VALUE
        );
    }

    #[test]
    fn w28a1_joy_assignment_modes_and_horizontal_hold_transitions() {
        let (mut kernel, caller) = make_kernel(PlatformFacts::SWITCH1);
        let mut router = IpcRouter::new().unwrap();
        let set = crate::services::ServiceSet::new();
        set.register_into(router.registry_mut()).unwrap();
        let shared = set.hid_state();
        let (_gh, hid_sess) = open_direct_session(&mut kernel, &mut router, "hid");
        let mut mem = MockGuestMem::new();

        // Allow Fullkey | JoyLeft | JoyRight (0x19, NO JoyDual)
        let f100_no_dual =
            build_cmif_req(true, &[], &[], &[], &[], &[], 100, &0x19_u32.to_le_bytes());
        assert_eq!(
            send_cmif(
                &mut router,
                &mut kernel,
                caller,
                hid_sess,
                &mut mem,
                &f100_no_dual
            )
            .result,
            ResultCode::SUCCESS
        );

        // cmd 122 switches Player 1 to JoyLeft
        let f122 = build_cmif_req(true, &[], &[], &[], &[], &[], 122, &[0u8; 16]);
        assert_eq!(
            send_cmif(&mut router, &mut kernel, caller, hid_sess, &mut mem, &f122).result,
            ResultCode::SUCCESS
        );
        let cfg_left = shared.publication_config();
        assert_eq!(cfg_left.players[0].style, HidNpadStyle::JoyLeft);

        // Horizontal hold toggle updates JoyLeft footer (9 -> 8) even with sample_changed=false
        let mut shm = encode_hid_shared_memory_for_config(cfg_left);
        let mut cfg_left_horiz = cfg_left;
        cfg_left_horiz.joy_hold_horizontal = true;
        assert!(apply_hid_npad_publication(
            &mut shm,
            cfg_left,
            cfg_left_horiz,
            None,
            false
        ));
        assert_eq!(
            shm[HID_NPAD_SHM_OFFSET + HID_NPAD_APPLET_FOOTER_TYPE_OFFSET],
            8
        );

        // cmd 123 with device_type=1 -> JoyRight, then device_type=0 -> JoyLeft
        let mut raw_123_r = [0u8; 24];
        raw_123_r[16..24].copy_from_slice(&1_u64.to_le_bytes());
        let f123_r = build_cmif_req(true, &[], &[], &[], &[], &[], 123, &raw_123_r);
        assert_eq!(
            send_cmif(
                &mut router,
                &mut kernel,
                caller,
                hid_sess,
                &mut mem,
                &f123_r
            )
            .result,
            ResultCode::SUCCESS
        );
        assert_eq!(
            shared.publication_config().players[0].style,
            HidNpadStyle::JoyRight
        );
        let f123_l = build_cmif_req(true, &[], &[], &[], &[], &[], 123, &[0u8; 24]);
        assert_eq!(
            send_cmif(
                &mut router,
                &mut kernel,
                caller,
                hid_sess,
                &mut mem,
                &f123_l
            )
            .result,
            ResultCode::SUCCESS
        );
        assert_eq!(
            shared.publication_config().players[0].style,
            HidNpadStyle::JoyLeft
        );

        // cmd 124 with NO JoyDual in style_set falls back to Fullkey
        let f124 = build_cmif_req(true, &[], &[], &[], &[], &[], 124, &[0u8; 16]);
        assert_eq!(
            send_cmif(&mut router, &mut kernel, caller, hid_sess, &mut mem, &f124).result,
            ResultCode::SUCCESS
        );
        let cfg_fk = shared.publication_config();
        assert_eq!(cfg_fk.players[0].style, HidNpadStyle::Fullkey);

        // Horizontal hold toggle on Fullkey changes the global hold type and no Npad entry.
        let mut cfg_fk_horiz = cfg_fk;
        cfg_fk_horiz.joy_hold_horizontal = true;
        let mut expected = shm.clone();
        write_u32_le(&mut expected, HID_NPAD_CONDITION_SHM_OFFSET + 0x8, 1);
        assert!(apply_hid_npad_publication(
            &mut shm,
            cfg_fk,
            cfg_fk_horiz,
            None,
            false
        ));
        assert!(
            shm == expected,
            "only NpadCondition::hold_type may change for a Pro Controller"
        );

        // Style set without JoyLeft (0x01 only): cmd 122 must NOT switch or bump generation
        let f100_fk = build_cmif_req(true, &[], &[], &[], &[], &[], 100, &0x01_u32.to_le_bytes());
        assert_eq!(
            send_cmif(
                &mut router,
                &mut kernel,
                caller,
                hid_sess,
                &mut mem,
                &f100_fk
            )
            .result,
            ResultCode::SUCCESS
        );
        let g_before = shared.generation();
        assert_eq!(
            send_cmif(&mut router, &mut kernel, caller, hid_sess, &mut mem, &f122).result,
            ResultCode::SUCCESS
        );
        assert_eq!(shared.generation(), g_before);
        assert_eq!(
            shared.publication_config().players[0].style,
            HidNpadStyle::Fullkey
        );
    }

    #[test]
    fn w28a1_review_fixes_gc_ring0_joyright_rstick_sixaxis_transitions_and_122_124_truncation() {
        // [B1] Gc publishes on fullkey_lifo (ring 0) with style_tag 0x20, leaving palma_lifo (ring 5) untouched
        let mut cfg_gc = HidNpadPublicationConfig::default();
        cfg_gc.players[0] = HidNpadSlotConfig {
            enabled: true,
            style: HidNpadStyle::Gc,
        };
        let mut shm = encode_hid_shared_memory_for_config(cfg_gc);
        let gc_sample = HidInputSample {
            buttons: npad_button::A,
            left_x: 12_000,
            left_y: -8_000,
            right_x: 0,
            right_y: 0,
        };
        assert!(push_hid_npad_sample_for_style(
            &mut shm,
            0,
            HidNpadStyle::Gc,
            gc_sample,
            false
        ));
        assert_eq!(
            read_entry_header_and_lifos(&shm, 0, 0),
            (
                0x20,
                0x01,
                13,
                npad_button::A,
                HID_NPAD_ATTR_CONNECTED_WIRED,
                true
            )
        );
        assert_eq!(read_entry_header_and_lifos(&shm, 0, 5).3, 0);
        assert_eq!(read_entry_header_and_lifos(&shm, 0, 5).4, 0);

        // [B2] JoyRight writes rotated stick to r_stick (+0x20/+0x24) with STICK_R_* and zeros l_stick;
        // JoyLeft zeros r_stick; RIGHT_SL/RIGHT_SR bits and per-style NpadAttribute match Horizon OS
        assert_eq!(npad_button::LEFT_SL, 1 << 24);
        assert_eq!(npad_button::LEFT_SR, 1 << 25);
        assert_eq!(npad_button::RIGHT_SL, 1 << 26);
        assert_eq!(npad_button::RIGHT_SR, 1 << 27);
        assert_eq!(HidNpadStyle::Fullkey.connection_attr(), 0x03);
        assert_eq!(HidNpadStyle::Gc.connection_attr(), 0x03);
        assert_eq!(HidNpadStyle::JoyDual.connection_attr(), 0x15);
        assert_eq!(HidNpadStyle::JoyLeft.connection_attr(), 0x05);
        assert_eq!(HidNpadStyle::JoyRight.connection_attr(), 0x11);
        assert_eq!(HidNpadStyle::Handheld.connection_attr(), 0x3F);

        let mut cfg_jr = HidNpadPublicationConfig::default();
        cfg_jr.players[0] = HidNpadSlotConfig {
            enabled: true,
            style: HidNpadStyle::JoyRight,
        };
        let mut shm_jr = encode_hid_shared_memory_for_config(cfg_jr);
        let jr_sample = HidInputSample {
            buttons: npad_button::RIGHT_SL | npad_button::RIGHT_SR,
            left_x: 0,
            left_y: 0,
            right_x: 10_000,
            right_y: 20_000,
        };
        assert!(push_hid_npad_sample_for_style(
            &mut shm_jr,
            0,
            HidNpadStyle::JoyRight,
            jr_sample,
            true
        ));
        let ring4 =
            HID_NPAD_SHM_OFFSET + HID_NPAD_FIRST_LIFO_OFFSET + 4 * HID_NPAD_GENERIC_LIFO_SIZE;
        let slot2 = ring4 + 0x20 + 2 * HID_NPAD_ATOMIC_STORAGE_SIZE;
        let jr_btns = read_u64_le(&shm_jr, slot2 + 0x10).unwrap();
        assert_ne!(jr_btns & npad_button::RIGHT_SL, 0);
        assert_ne!(jr_btns & npad_button::RIGHT_SR, 0);
        assert_ne!(jr_btns & npad_button::STICK_R_RIGHT, 0); // rotated rx = +20_000
        assert_eq!(jr_btns & npad_button::STICK_L_RIGHT, 0);
        assert_eq!(read_u32_le(&shm_jr, slot2 + 0x18), Some(0)); // l_stick.x == 0
        assert_eq!(read_u32_le(&shm_jr, slot2 + 0x1C), Some(0)); // l_stick.y == 0
        assert_eq!(
            i32::from_le_bytes(shm_jr[slot2 + 0x20..slot2 + 0x24].try_into().unwrap()),
            20_000
        );
        assert_eq!(
            i32::from_le_bytes(shm_jr[slot2 + 0x24..slot2 + 0x28].try_into().unwrap()),
            -10_000
        );
        assert_eq!(
            read_u32_le(&shm_jr, slot2 + 0x28),
            Some(HID_NPAD_ATTR_JOY_RIGHT)
        );
        // JoyRight also picks single-axis right_x/right_y independently and falls back to left_x/left_y
        for (lx_in, ly_in, rx_in, ry_in, exp_rx, exp_ry) in [
            (0, 0, 10_000, 0, 0, -10_000),
            (0, 0, 0, 20_000, 20_000, 0),
            (10_000, 20_000, 0, 0, 20_000, -10_000),
        ] {
            let s = HidInputSample {
                buttons: 0,
                left_x: lx_in,
                left_y: ly_in,
                right_x: rx_in,
                right_y: ry_in,
            };
            assert!(push_hid_npad_sample_for_style(
                &mut shm_jr,
                0,
                HidNpadStyle::JoyRight,
                s,
                true
            ));
            let tail = usize::try_from(read_i64_le(&shm_jr, ring4 + 0x10).unwrap()).unwrap();
            let sb = ring4 + 0x20 + tail * HID_NPAD_ATOMIC_STORAGE_SIZE;
            assert_eq!(
                i32::from_le_bytes(shm_jr[sb + 0x20..sb + 0x24].try_into().unwrap()),
                exp_rx
            );
            assert_eq!(
                i32::from_le_bytes(shm_jr[sb + 0x24..sb + 0x28].try_into().unwrap()),
                exp_ry
            );
        }
    }

    #[test]
    fn w28a1_review_fixes_sixaxis_transitions_and_122_124_truncation() {
        // [B3] apply_hid_npad_publication updates SixAxis LIFOs on disconnect -> reconnect and Gc swap
        let mut cfg_gc = HidNpadPublicationConfig::default();
        cfg_gc.players[0] = HidNpadSlotConfig {
            enabled: true,
            style: HidNpadStyle::Gc,
        };
        let cfg_fk = HidNpadPublicationConfig::default();
        let mut shm_six = encode_hid_shared_memory_for_config(cfg_fk);
        let six0 = HID_NPAD_SHM_OFFSET + HID_NPAD_SIXAXIS_FIRST_LIFO_OFFSET;
        let read_six_connected = |b: &[u8]| -> (u32, f32) {
            let tail = usize::try_from(read_i64_le(b, six0 + 0x10).unwrap()).unwrap();
            let sbase = six0 + 0x20 + tail * HID_NPAD_SIXAXIS_ATOMIC_STORAGE_SIZE;
            let z = f32::from_le_bytes(b[sbase + 0x20..sbase + 0x24].try_into().unwrap());
            (read_u32_le(b, sbase + 0x60).unwrap(), z)
        };
        assert_eq!(read_six_connected(&shm_six), (1, -1.0));
        let mut cfg_off = cfg_fk;
        cfg_off.player1_fullkey_enabled = false;
        assert!(apply_hid_npad_publication(
            &mut shm_six,
            cfg_fk,
            cfg_off,
            None,
            false
        ));
        assert_eq!(read_six_connected(&shm_six), (0, -1.0));
        assert!(apply_hid_npad_publication(
            &mut shm_six,
            cfg_off,
            cfg_fk,
            None,
            false
        ));
        assert_eq!(read_six_connected(&shm_six), (1, -1.0));
        assert!(apply_hid_npad_publication(
            &mut shm_six,
            cfg_fk,
            cfg_gc,
            None,
            false
        ));
        assert_eq!(read_six_connected(&shm_six), (0, -1.0));

        // [B4] handle_joy_assignment_mode fails closed on truncated raw_in for 122, 123, 124
        let (mut kernel, caller) = make_kernel(PlatformFacts::SWITCH1);
        let mut router = IpcRouter::new().unwrap();
        let set = crate::services::ServiceSet::new();
        set.register_into(router.registry_mut()).unwrap();
        let (_gh, hid_sess) = open_direct_session(&mut kernel, &mut router, "hid");
        let mut mem = MockGuestMem::new();
        for cmd in [122_u32, 124] {
            assert_eq!(
                send_cmif(
                    &mut router,
                    &mut kernel,
                    caller,
                    hid_sess,
                    &mut mem,
                    &build_unpadded_empty_cmif(cmd)
                )
                .result,
                ResultCode::CMIF_INVALID_IN_RAW_SIZE
            );
        }
        let f123_short = build_cmif_req(true, &[], &[], &[], &[], &[], 123, &[0u8; 16]);
        assert_eq!(
            send_cmif(
                &mut router,
                &mut kernel,
                caller,
                hid_sess,
                &mut mem,
                &f123_short
            )
            .result,
            ResultCode::CMIF_INVALID_IN_RAW_SIZE
        );
    }

    #[test]
    fn hid_server_expanded_sixaxis_and_gesture() {
        use crate::ipc::wire::{BufferDescriptorABW, BufferDescriptorC};
        use crate::services::test_harness::{BUF_B0_VA, BUF_C0_VA, HID_SHM_PADDR};

        let mut env = HidTestEnv::new();
        env.router.set_hid_shared_memory_paddr(Some(HID_SHM_PADDR));
        let sixaxis_handle = u32::from_le_bytes([0, 0, 0, 0]);

        for cmd in [60_u32, 61, 63, 64] {
            assert_eq!(
                env.cmd(cmd, &sixaxis_handle.to_le_bytes()).result,
                ResultCode::SUCCESS
            );
        }
        for cmd in [62_u32, 65] {
            let r = env.cmd(cmd, &sixaxis_handle.to_le_bytes());
            assert_eq!(r.result, ResultCode::SUCCESS);
            assert_eq!(r.copy_handles.len(), 1);
        }

        let mut raw_79 = Vec::new();
        raw_79.extend_from_slice(&sixaxis_handle.to_le_bytes());
        raw_79.extend_from_slice(&2_u32.to_le_bytes());
        assert_eq!(env.cmd(79, &raw_79).result, ResultCode::SUCCESS);
        assert_eq!(
            env.cmd(80, &sixaxis_handle.to_le_bytes()).raw_out.get(0..4),
            Some(2_u32.to_le_bytes().as_slice())
        );
        assert_eq!(
            env.cmd(81, &sixaxis_handle.to_le_bytes()).result,
            ResultCode::SUCCESS
        );
        assert_eq!(
            env.cmd(80, &sixaxis_handle.to_le_bytes()).raw_out.get(0..4),
            Some(1_u32.to_le_bytes().as_slice())
        );
        assert_eq!(
            env.cmd(82, &sixaxis_handle.to_le_bytes())
                .raw_out
                .first()
                .copied(),
            Some(1)
        );
        assert_eq!(
            env.cmd(83, &sixaxis_handle.to_le_bytes())
                .raw_out
                .first()
                .copied(),
            Some(0)
        );

        let mut raw_84 = Vec::new();
        raw_84.extend_from_slice(&1_u32.to_le_bytes()); // flag at 0
        raw_84.extend_from_slice(&sixaxis_handle.to_le_bytes()); // handle at 4
        raw_84.extend_from_slice(&1_u64.to_le_bytes()); // aruid at 8
        assert_eq!(env.cmd(84, &raw_84).result, ResultCode::SUCCESS);
        assert_eq!(
            env.cmd(85, &sixaxis_handle.to_le_bytes())
                .raw_out
                .first()
                .copied(),
            Some(1)
        );

        let b_desc = [BufferDescriptorABW {
            size: 0x744,
            address: BUF_B0_VA,
            flags: 0,
        }];
        let r87 = send_cmif(
            &mut env.router,
            &mut env.kernel,
            env.caller,
            env.hid_sess,
            &mut env.mem,
            &build_cmif_req(
                false,
                &[],
                &[],
                &[],
                &b_desc,
                &[],
                87,
                &sixaxis_handle.to_le_bytes(),
            ),
        );
        assert_eq!(r87.result, ResultCode::SUCCESS);

        let c_desc = [BufferDescriptorC {
            address: BUF_C0_VA,
            size: 0xC8,
        }];
        let r88 = send_cmif(
            &mut env.router,
            &mut env.kernel,
            env.caller,
            env.hid_sess,
            &mut env.mem,
            &build_cmif_req(
                false,
                &[],
                &[],
                &[],
                &[],
                &c_desc,
                88,
                &sixaxis_handle.to_le_bytes(),
            ),
        );
        assert_eq!(r88.result, ResultCode::SUCCESS);
        assert_eq!(
            env.cmd(89, &sixaxis_handle.to_le_bytes()).result,
            ResultCode::SUCCESS
        );
        assert_eq!(env.cmd(91, &[0u8; 16]).result, ResultCode::SUCCESS);
        assert_eq!(env.cmd(92, &[]).result, ResultCode::SUCCESS);
    }

    #[test]
    fn hid_server_expanded_npad_commands() {
        let mut env = HidTestEnv::new();
        let mut raw_pair = Vec::new();
        raw_pair.extend_from_slice(&0_u32.to_le_bytes());
        raw_pair.extend_from_slice(&1_u32.to_le_bytes());
        raw_pair.extend_from_slice(&1_u64.to_le_bytes());
        assert_eq!(env.cmd(125, &raw_pair).result, ResultCode::SUCCESS);
        assert_eq!(env.cmd(130, &raw_pair).result, ResultCode::SUCCESS);
        assert_eq!(env.cmd(130, &raw_pair).result, ResultCode::SUCCESS);
        for cmd in [126_u32, 127, 136] {
            assert_eq!(
                env.cmd(cmd, &1_u64.to_le_bytes()).result,
                ResultCode::SUCCESS
            );
        }

        let mut raw_132 = Vec::new();
        raw_132.extend_from_slice(&1_u32.to_le_bytes());
        raw_132.extend_from_slice(&0_u32.to_le_bytes());
        raw_132.extend_from_slice(&1_u64.to_le_bytes());
        assert_eq!(env.cmd(132, &raw_132).result, ResultCode::SUCCESS);

        let mut raw_131 = Vec::new();
        raw_131.extend_from_slice(&0_u32.to_le_bytes());
        raw_131.extend_from_slice(&1_u64.to_le_bytes());
        assert_eq!(env.cmd(131, &raw_131).raw_out.first().copied(), Some(1));

        let mut raw_133 = Vec::new();
        raw_133.extend_from_slice(&0_u32.to_le_bytes()); // npad_id
        raw_133.extend_from_slice(&0_u32.to_le_bytes()); // pad
        raw_133.extend_from_slice(&1_u64.to_le_bytes()); // aruid
        raw_133.extend_from_slice(&0_u32.to_le_bytes()); // joy_device_type
        raw_133.extend_from_slice(&0_u32.to_le_bytes()); // pad
        assert_eq!(env.cmd(133, &raw_133).result, ResultCode::SUCCESS);
        assert_eq!(env.cmd(134, &[1]).result, ResultCode::SUCCESS);
        assert_eq!(env.cmd(135, &[0u8; 24]).result, ResultCode::SUCCESS);

        assert_eq!(
            env.cmd(1001, &1_u64.to_le_bytes()).raw_out.get(0..8),
            Some(3_u64.to_le_bytes().as_slice())
        );
        let mut raw_1000 = Vec::new();
        raw_1000.extend_from_slice(&1_u64.to_le_bytes());
        raw_1000.extend_from_slice(&2_u64.to_le_bytes());
        assert_eq!(env.cmd(1000, &raw_1000).result, ResultCode::SUCCESS);
        assert_eq!(
            env.cmd(1001, &1_u64.to_le_bytes()).raw_out.get(0..8),
            Some(2_u64.to_le_bytes().as_slice())
        );
        assert_eq!(env.cmd(1002, &[]).result, ResultCode::SUCCESS);
        assert_eq!(env.cmd(1003, &[]).raw_out.first().copied(), Some(0));
        assert_eq!(env.cmd(1004, &[0u8; 16]).result, ResultCode::SUCCESS);
        for palma_setter in [522, 523, 525, 527] {
            assert_eq!(
                env.cmd(
                    palma_setter,
                    &[1, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0]
                )
                .result,
                ResultCode::SUCCESS
            );
        }
    }

    #[test]
    fn hid_server_expanded_vibration_seven_sixaxis_and_usb() {
        let mut env = HidTestEnv::new();

        let mut raw_207 = Vec::with_capacity(24);
        raw_207.extend_from_slice(&1_u32.to_le_bytes());
        raw_207.resize(16, 0);
        raw_207.extend_from_slice(&0xCAFE_BABE_u64.to_le_bytes());
        assert_eq!(env.cmd(207, &raw_207).result, ResultCode::SUCCESS);
        assert_eq!(
            env.cmd(208, &1_u32.to_le_bytes()).raw_out.get(0..8),
            Some(0xCAFE_BABE_u64.to_le_bytes().as_slice())
        );
        assert_eq!(
            env.cmd(209, &1_u64.to_le_bytes()).result,
            ResultCode::SUCCESS
        );
        assert_eq!(env.cmd(210, &[]).result, ResultCode::SUCCESS);
        assert_eq!(
            env.cmd(211, &1_u32.to_le_bytes()).raw_out.first().copied(),
            Some(1)
        );
        assert_eq!(env.cmd(212, &[0u8; 16]).result, ResultCode::SUCCESS);

        for (cmd, raw) in [
            (300_u32, 1_u64.to_le_bytes().as_slice()),
            (301, &[0u8; 16]),
            (302, &[0u8; 16]),
            (303, &1_u64.to_le_bytes()),
            (304, &1_u64.to_le_bytes()),
            (305, &1_u64.to_le_bytes()),
            (307, &1_u64.to_le_bytes()),
        ] {
            assert_eq!(env.cmd(cmd, raw).result, ResultCode::SUCCESS);
        }

        let t1 = env.kernel.create_event_object(false).expect("t1");
        let t2 = env.kernel.create_event_object(false).expect("t2");
        let gh1 = env.kernel.insert_ipc_handle(t1).expect("g1");
        let gh2 = env.kernel.insert_ipc_handle(t2).expect("g2");
        let mut raw_306 = Vec::new();
        raw_306.extend_from_slice(&1_u64.to_le_bytes());
        raw_306.extend_from_slice(&0x1000_u64.to_le_bytes());
        raw_306.extend_from_slice(&0x7F000_u64.to_le_bytes());
        let r306 = send_cmif(
            &mut env.router,
            &mut env.kernel,
            env.caller,
            env.hid_sess,
            &mut env.mem,
            &build_cmif_req(
                false,
                &[gh1.raw(), gh2.raw()],
                &[],
                &[],
                &[],
                &[],
                306,
                &raw_306,
            ),
        );
        assert_eq!(r306.result, ResultCode::SUCCESS);
        assert_eq!(env.cmd(400, &[]).raw_out.first().copied(), Some(0));
    }

    #[test]
    fn apply_hid_npad_sample_dirty_ranges_matches_full_publication_byte_for_byte() {
        // Both at once, which no session does, for a range of either kind.
        let cfg = HidNpadPublicationConfig {
            handheld_enabled: true,
            ..HidNpadPublicationConfig::default()
        };
        let mut full_buf = encode_hid_shared_memory_for_config(cfg);
        let mut dirty_buf = full_buf.clone();
        let sample = HidInputSample {
            buttons: npad_button::A | npad_button::ZR,
            left_x: 18_000,
            left_y: -12_000,
            right_x: -20_000,
            right_y: 9_000,
        };

        assert!(apply_hid_npad_publication(
            &mut full_buf,
            cfg,
            cfg,
            Some(sample),
            true,
        ));
        let (ranges, mutated) = apply_hid_npad_sample_dirty_ranges(&mut dirty_buf, cfg, sample);
        assert!(mutated);
        assert_eq!(dirty_buf, full_buf);

        let present: Vec<HidShmDirtyRange> = ranges.into_iter().flatten().collect();
        assert_eq!(present.len(), 2);
        let total_bytes: usize = present.iter().map(|r| r.len).sum();
        assert_eq!(total_bytes, 2 * HID_NPAD_GENERIC_LIFO_SIZE);
        assert!(total_bytes < 4096);

        // Verify no byte outside the reported dirty ranges was modified.
        let baseline = encode_hid_shared_memory_for_config(cfg);
        for (idx, (&before, &after)) in baseline.iter().zip(dirty_buf.iter()).enumerate() {
            if before != after {
                assert!(
                    present
                        .iter()
                        .any(|r| idx >= r.offset && idx < r.offset + r.len),
                    "byte at offset {idx:#x} modified outside reported dirty ranges"
                );
            }
        }

        // Undersized buffer fails closed without mutating.
        let mut short_buf = [0u8; 64];
        assert_eq!(
            apply_hid_npad_sample_dirty_ranges(&mut short_buf, cfg, sample),
            ([None, None], false)
        );
    }

    #[test]
    fn hid_nx2_native_input_commands_validate_aruid_and_flags() {
        let mut env = HidTestEnv::new();
        let pid = env.kernel.process_id();
        let bad_aruid_rc = ResultCode::from_raw(0x60A);

        // cmd 138 & 3143: (aruid, value)
        for cmd_id in [138_u32, 3143] {
            let mut ok_in = [0u8; 16];
            ok_in[0..8].copy_from_slice(&pid.to_le_bytes());
            assert_eq!(env.cmd(cmd_id, &ok_in).result, ResultCode::SUCCESS);
            ok_in[0..8].copy_from_slice(&0xDEAD_BEEFu64.to_le_bytes());
            assert_eq!(env.cmd(cmd_id, &ok_in).result, bad_aruid_rc);
        }

        // cmd 213: 32 bytes with aruid at offset 24
        let mut in213 = [0u8; 32];
        in213[24..32].copy_from_slice(&pid.to_le_bytes());
        assert_eq!(env.cmd(213, &in213).result, ResultCode::SUCCESS);
        in213[24..32].copy_from_slice(&999u64.to_le_bytes());
        assert_eq!(env.cmd(213, &in213).result, bad_aruid_rc);

        // cmd 220: (u32, aruid) -> bool(false)
        let mut in220 = [0u8; 16];
        in220[8..16].copy_from_slice(&pid.to_le_bytes());
        let r220 = env.cmd(220, &in220);
        assert_eq!(r220.result, ResultCode::SUCCESS);
        assert_eq!(r220.raw_out.first().copied(), Some(0));

        // cmd 3111, 3131, 3133
        assert_eq!(
            env.cmd(3111, &0u64.to_le_bytes()).result,
            ResultCode::SUCCESS
        );
        assert_eq!(
            env.cmd(3131, &pid.to_le_bytes()).result,
            ResultCode::SUCCESS
        );
        let r3133 = env.cmd(3133, &pid.to_le_bytes());
        assert_eq!(r3133.result, ResultCode::SUCCESS);
        assert_eq!(&r3133.raw_out[0..8], &0u64.to_le_bytes());

        // cmd 3112 & 3113: valid flags (bits 0..2, 8) succeed; bits 3..7 -> 0x285ACA, bits 9..15 -> 0x285CCA.
        for cmd_id in [3112_u32, 3113] {
            let mut raw = [0u8; 16];
            raw[0..4].copy_from_slice(&0x0107u32.to_le_bytes());
            raw[8..16].copy_from_slice(&pid.to_le_bytes());
            assert_eq!(env.cmd(cmd_id, &raw).result, ResultCode::SUCCESS);

            raw[0..4].copy_from_slice(&0x0008u32.to_le_bytes());
            assert_eq!(
                env.cmd(cmd_id, &raw).result,
                ResultCode::from_raw(0x0028_5ACA)
            );

            raw[0..4].copy_from_slice(&0x0200u32.to_le_bytes());
            assert_eq!(
                env.cmd(cmd_id, &raw).result,
                ResultCode::from_raw(0x0028_5CCA)
            );
        }

        // cmd 3132, 3135, 3140, 3141, 3142
        let mut in16 = [0u8; 16];
        in16[8..16].copy_from_slice(&pid.to_le_bytes());
        assert_eq!(env.cmd(3132, &in16).result, ResultCode::SUCCESS);
        assert_eq!(env.cmd(3135, &in16).result, ResultCode::SUCCESS);

        let mut in24 = [0u8; 24];
        in24[8..16].copy_from_slice(&pid.to_le_bytes());
        assert_eq!(env.cmd(3140, &in24).result, ResultCode::SUCCESS);
        assert_eq!(env.cmd(3141, &in24).result, ResultCode::SUCCESS);

        let mut in24_f = [0u8; 24];
        in24_f[16..24].copy_from_slice(&pid.to_le_bytes());
        assert_eq!(env.cmd(3142, &in24_f).result, ResultCode::SUCCESS);
    }
}
