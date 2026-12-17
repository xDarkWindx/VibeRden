//! Native Windows `XInput` Xbox controller poller (simulating a Switch Pro Controller),
//! radial deadzone scaling, remappable keyboard sampling, and seamless Xbox+Keyboard merging.

use std::collections::BTreeMap;
use std::time::{Duration, Instant};

use eframe::egui;
use viberden_theme::{
    GamepadLayout, GamepadSlot, GuiSettings, KeyAction, MAX_GAMEPAD_DEADZONE_PCT,
    MIN_GAMEPAD_DEADZONE_PCT,
};

use crate::runner::{
    BTN_A, BTN_B, BTN_DOWN, BTN_L, BTN_LEFT, BTN_MINUS, BTN_PLUS, BTN_R, BTN_RIGHT, BTN_STICK_L,
    BTN_STICK_R, BTN_UP, BTN_X, BTN_Y, BTN_ZL, BTN_ZR, ControllerInputState, format_active_buttons,
};

/// `XInput` button bitmasks (`XInput.h`).
pub(crate) const XINPUT_DPAD_UP: u16 = 0x0001;
pub(crate) const XINPUT_DPAD_DOWN: u16 = 0x0002;
pub(crate) const XINPUT_DPAD_LEFT: u16 = 0x0004;
pub(crate) const XINPUT_DPAD_RIGHT: u16 = 0x0008;
pub(crate) const XINPUT_START: u16 = 0x0010;
pub(crate) const XINPUT_BACK: u16 = 0x0020;
pub(crate) const XINPUT_LEFT_THUMB: u16 = 0x0040;
pub(crate) const XINPUT_RIGHT_THUMB: u16 = 0x0080;
pub(crate) const XINPUT_LEFT_SHOULDER: u16 = 0x0100;
pub(crate) const XINPUT_RIGHT_SHOULDER: u16 = 0x0200;
pub(crate) const XINPUT_A: u16 = 0x1000;
pub(crate) const XINPUT_B: u16 = 0x2000;
pub(crate) const XINPUT_X: u16 = 0x4000;
pub(crate) const XINPUT_Y: u16 = 0x8000;
/// `XInput` analog trigger threshold for digital `ZL`/`ZR` press (`XINPUT_GAMEPAD_TRIGGER_THRESHOLD`).
pub(crate) const XINPUT_TRIGGER_THRESHOLD: u8 = 30;

const STICK_MAX: i32 = 32_767;
const STICK_DIAGONAL: i32 = 23_170;
const DISCONNECTED_REPROBE_INTERVAL: Duration = Duration::from_millis(500);

/// Raw `XINPUT_GAMEPAD` wire layout (`XInput.h`).
#[repr(C)]
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub(crate) struct XInputGamepad {
    pub(crate) buttons: u16,
    pub(crate) left_trigger: u8,
    pub(crate) right_trigger: u8,
    pub(crate) thumb_lx: i16,
    pub(crate) thumb_ly: i16,
    pub(crate) thumb_rx: i16,
    pub(crate) thumb_ry: i16,
}

#[cfg(windows)]
#[repr(C)]
#[derive(Debug, Default, Clone, Copy)]
struct XInputState {
    packet_number: u32,
    gamepad: XInputGamepad,
}

#[cfg(windows)]
type XInputGetStateFn = unsafe extern "system" fn(u32, *mut XInputState) -> u32;

#[cfg(windows)]
struct XInputBackend {
    _lib: libloading::Library,
    get_state: XInputGetStateFn,
}

#[cfg(windows)]
impl std::fmt::Debug for XInputBackend {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("XInputBackend").finish_non_exhaustive()
    }
}

#[cfg(windows)]
impl XInputBackend {
    #[expect(
        unsafe_code,
        reason = "dynamic loading of Windows system XInput DLL and resolving XInputGetState symbol"
    )]
    fn load() -> Option<Self> {
        const DLLS: &[&str] = &["xinput1_4.dll", "xinput1_3.dll", "xinput9_1_0.dll"];
        for dll in DLLS {
            // SAFETY: Loading a well-known Windows system XInput DLL by literal name.
            let Ok(lib) = (unsafe { libloading::Library::new(dll) }) else {
                continue;
            };
            // SAFETY: `XInputGetState` has the exact Win32 ABI `extern "system" fn(u32, *mut XInputState) -> u32`,
            // and `_lib` is retained inside `Self` so the symbol pointer outlives every call.
            let symbol_res = unsafe { lib.get::<XInputGetStateFn>(b"XInputGetState\0") };
            if let Ok(sym) = symbol_res {
                let get_state = *sym;
                return Some(Self {
                    _lib: lib,
                    get_state,
                });
            }
        }
        None
    }

    #[expect(
        unsafe_code,
        reason = "invoking Windows XInputGetState with a valid stack-allocated XInputState pointer"
    )]
    fn poll_slot(&self, slot: u32) -> Option<XInputGamepad> {
        if slot >= 4 {
            return None;
        }
        let mut state = XInputState::default();
        // SAFETY: `self.get_state` is valid while `self._lib` is alive, `slot < 4`, and
        // `&mut state` points to a valid, properly aligned `XInputState`.
        let res = unsafe { (self.get_state)(slot, &raw mut state) };
        (res == 0).then_some(state.gamepad)
    }
}

/// Snapshot returned by [`GamepadPoller::poll`].
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub(crate) struct GamepadPollResult {
    /// 1-based connected Xbox controller slot (`Some(1..=4)`) when active.
    pub(crate) connected_slot: Option<u8>,
    /// Mapped Switch Pro Controller state (zeroed when disconnected or disabled).
    pub(crate) state: ControllerInputState,
}

/// Manages non-blocking `XInput` hotplug polling across slots `0..=3`.
#[derive(Debug)]
pub(crate) struct GamepadPoller {
    #[cfg(windows)]
    backend: Option<XInputBackend>,
    last_connected: [bool; 4],
    last_probe: Instant,
}

impl Default for GamepadPoller {
    fn default() -> Self {
        Self::new()
    }
}

impl GamepadPoller {
    /// Initializes the `XInput` DLL loader without stalling if no controller is attached.
    #[must_use]
    pub(crate) fn new() -> Self {
        Self {
            #[cfg(windows)]
            backend: XInputBackend::load(),
            last_connected: [false; 4],
            last_probe: Instant::now()
                .checked_sub(DISCONNECTED_REPROBE_INTERVAL)
                .unwrap_or_else(Instant::now),
        }
    }

    /// Polls the configured Xbox slot(s) and maps raw `XInput` state to a Switch Pro Controller.
    pub(crate) fn poll(&mut self, settings: &GuiSettings) -> GamepadPollResult {
        if settings.gamepad_slot == GamepadSlot::Disabled {
            return GamepadPollResult::default();
        }
        #[cfg(not(windows))]
        {
            let _ = (&self.last_connected, &self.last_probe);
            GamepadPollResult::default()
        }
        #[cfg(windows)]
        {
            let Some(ref backend) = self.backend else {
                return GamepadPollResult::default();
            };
            let slots: &[u32] = match settings.gamepad_slot {
                GamepadSlot::Auto => &[0, 1, 2, 3],
                GamepadSlot::Slot1 => &[0],
                GamepadSlot::Slot2 => &[1],
                GamepadSlot::Slot3 => &[2],
                GamepadSlot::Slot4 => &[3],
                GamepadSlot::Disabled => &[],
            };
            let reprobe_disconnected = self.last_probe.elapsed() >= DISCONNECTED_REPROBE_INTERVAL;
            if reprobe_disconnected {
                self.last_probe = Instant::now();
            }

            for &slot in slots {
                let idx = usize::try_from(slot).unwrap_or(0);
                let was_connected = self.last_connected.get(idx).copied().unwrap_or(false);
                if !was_connected && !reprobe_disconnected {
                    continue;
                }
                if let Some(raw) = backend.poll_slot(slot) {
                    if let Some(flag) = self.last_connected.get_mut(idx) {
                        *flag = true;
                    }
                    let mapped = map_xinput_to_pro_controller(
                        &raw,
                        settings.gamepad_layout,
                        settings.gamepad_deadzone_pct,
                    );
                    let display_slot = u8::try_from(slot.saturating_add(1)).unwrap_or(1);
                    return GamepadPollResult {
                        connected_slot: Some(display_slot),
                        state: mapped,
                    };
                }
                if let Some(flag) = self.last_connected.get_mut(idx) {
                    *flag = false;
                }
            }
            GamepadPollResult::default()
        }
    }
}

/// Applies a smooth radial deadzone (`5%..=40%`) and rescales into `-32767..=32767`.
#[must_use]
pub(crate) fn apply_radial_deadzone(raw_x: i16, raw_y: i16, deadzone_pct: u8) -> (i32, i32) {
    let clamped_x = i32::from(raw_x).clamp(-STICK_MAX, STICK_MAX);
    let clamped_y = i32::from(raw_y).clamp(-STICK_MAX, STICK_MAX);
    let norm_x = f32::from(i16::try_from(clamped_x).unwrap_or(0)) / 32_767.0;
    let norm_y = f32::from(i16::try_from(clamped_y).unwrap_or(0)) / 32_767.0;
    let mag = norm_x.hypot(norm_y);
    let dz =
        f32::from(deadzone_pct.clamp(MIN_GAMEPAD_DEADZONE_PCT, MAX_GAMEPAD_DEADZONE_PCT)) / 100.0;
    if mag <= dz || mag <= f32::EPSILON {
        return (0, 0);
    }
    let scaled = ((mag - dz) / (1.0 - dz)).clamp(0.0, 1.0);
    let out_x = f32_to_stick_i32((norm_x / mag) * scaled * 32_767.0);
    let out_y = f32_to_stick_i32((norm_y / mag) * scaled * 32_767.0);
    (out_x, out_y)
}

#[expect(
    clippy::cast_possible_truncation,
    reason = "value is explicitly rounded and clamped to -32767.0..=32767.0 before i32 cast"
)]
fn f32_to_stick_i32(val: f32) -> i32 {
    if !val.is_finite() {
        return 0;
    }
    (val.round().clamp(-32_767.0, 32_767.0) as i32).clamp(-STICK_MAX, STICK_MAX)
}

/// Maps raw `XInputGamepad` buttons, triggers, and sticks to a Switch Pro Controller state.
#[must_use]
pub(crate) fn map_xinput_to_pro_controller(
    raw: &XInputGamepad,
    layout: GamepadLayout,
    deadzone_pct: u8,
) -> ControllerInputState {
    let mut buttons = 0u64;
    let b = raw.buttons;

    match layout {
        GamepadLayout::Switch => {
            if (b & XINPUT_B) != 0 {
                buttons |= BTN_A;
            }
            if (b & XINPUT_A) != 0 {
                buttons |= BTN_B;
            }
            if (b & XINPUT_Y) != 0 {
                buttons |= BTN_X;
            }
            if (b & XINPUT_X) != 0 {
                buttons |= BTN_Y;
            }
        }
        GamepadLayout::Xbox => {
            if (b & XINPUT_A) != 0 {
                buttons |= BTN_A;
            }
            if (b & XINPUT_B) != 0 {
                buttons |= BTN_B;
            }
            if (b & XINPUT_X) != 0 {
                buttons |= BTN_X;
            }
            if (b & XINPUT_Y) != 0 {
                buttons |= BTN_Y;
            }
        }
    }

    if (b & XINPUT_LEFT_THUMB) != 0 {
        buttons |= BTN_STICK_L;
    }
    if (b & XINPUT_RIGHT_THUMB) != 0 {
        buttons |= BTN_STICK_R;
    }
    if (b & XINPUT_LEFT_SHOULDER) != 0 {
        buttons |= BTN_L;
    }
    if (b & XINPUT_RIGHT_SHOULDER) != 0 {
        buttons |= BTN_R;
    }
    if raw.left_trigger >= XINPUT_TRIGGER_THRESHOLD {
        buttons |= BTN_ZL;
    }
    if raw.right_trigger >= XINPUT_TRIGGER_THRESHOLD {
        buttons |= BTN_ZR;
    }
    if (b & XINPUT_START) != 0 {
        buttons |= BTN_PLUS;
    }
    if (b & XINPUT_BACK) != 0 {
        buttons |= BTN_MINUS;
    }
    if (b & XINPUT_DPAD_UP) != 0 {
        buttons |= BTN_UP;
    }
    if (b & XINPUT_DPAD_DOWN) != 0 {
        buttons |= BTN_DOWN;
    }
    if (b & XINPUT_DPAD_LEFT) != 0 {
        buttons |= BTN_LEFT;
    }
    if (b & XINPUT_DPAD_RIGHT) != 0 {
        buttons |= BTN_RIGHT;
    }

    let (left_x, left_y) = apply_radial_deadzone(raw.thumb_lx, raw.thumb_ly, deadzone_pct);
    let (right_x, right_y) = apply_radial_deadzone(raw.thumb_rx, raw.thumb_ry, deadzone_pct);

    ControllerInputState {
        buttons,
        left_x,
        left_y,
        right_x,
        right_y,
    }
}

/// Merges live Xbox gamepad input with keyboard input seamlessly (both work simultaneously).
#[must_use]
pub(crate) const fn merge_controller_inputs(
    gamepad: ControllerInputState,
    keyboard: ControllerInputState,
) -> ControllerInputState {
    ControllerInputState {
        buttons: gamepad.buttons | keyboard.buttons,
        left_x: if gamepad.left_x != 0 {
            gamepad.left_x
        } else {
            keyboard.left_x
        },
        left_y: if gamepad.left_y != 0 {
            gamepad.left_y
        } else {
            keyboard.left_y
        },
        right_x: if gamepad.right_x != 0 {
            gamepad.right_x
        } else {
            keyboard.right_x
        },
        right_y: if gamepad.right_y != 0 {
            gamepad.right_y
        } else {
            keyboard.right_y
        },
    }
}

/// Formats the active controller source and pressed controls for status/runner bars.
#[must_use]
pub(crate) fn format_input_source_label(
    controller: viberden_session::ControllerStyle,
    connected_slot: Option<u8>,
    state: &ControllerInputState,
) -> String {
    let style_label = controller.spec().label;
    let base = match connected_slot {
        Some(slot) => format!("{style_label} (Xbox #{slot})"),
        None => format!("{style_label} (Teclado)"),
    };
    let mut active = Vec::new();
    let btns = format_active_buttons(state.buttons);
    if !btns.is_empty() {
        active.push(btns);
    }
    if state.left_x != 0 || state.left_y != 0 {
        active.push(String::from("LS"));
    }
    if state.right_x != 0 || state.right_y != 0 {
        active.push(String::from("RS"));
    }
    if active.is_empty() {
        base
    } else {
        format!("{base} [{}]", active.join(" "))
    }
}

const BUTTON_BINDING_SPECS: [(KeyAction, u64); 16] = [
    (KeyAction::ButtonA, BTN_A),
    (KeyAction::ButtonB, BTN_B),
    (KeyAction::ButtonX, BTN_X),
    (KeyAction::ButtonY, BTN_Y),
    (KeyAction::ButtonL, BTN_L),
    (KeyAction::ButtonR, BTN_R),
    (KeyAction::ButtonZL, BTN_ZL),
    (KeyAction::ButtonZR, BTN_ZR),
    (KeyAction::ButtonL3, BTN_STICK_L),
    (KeyAction::ButtonR3, BTN_STICK_R),
    (KeyAction::ButtonPlus, BTN_PLUS),
    (KeyAction::ButtonMinus, BTN_MINUS),
    (KeyAction::DpadUp, BTN_UP),
    (KeyAction::DpadDown, BTN_DOWN),
    (KeyAction::DpadLeft, BTN_LEFT),
    (KeyAction::DpadRight, BTN_RIGHT),
];

/// Precompiled `egui::Key` bindings rebuilt only when `GuiSettings::key_bindings` changes,
/// eliminating ~1,500 per-frame ASCII string scans in `sample_keyboard_input`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct CompiledKeyBindings {
    source: BTreeMap<KeyAction, String>,
    buttons: [(Option<egui::Key>, u64); 16],
    l_stick: [Option<egui::Key>; 4],
    r_stick: [Option<egui::Key>; 4],
    enter_alias_a: bool,
    backspace_alias_b: bool,
}

impl CompiledKeyBindings {
    /// Compiles a fixed key lookup table from persisted key bindings (falling back to defaults).
    #[must_use]
    pub(crate) fn from_bindings(bindings: &BTreeMap<KeyAction, String>) -> Self {
        let key_for = |action: KeyAction| -> Option<egui::Key> {
            let token = bindings
                .get(&action)
                .map_or(action.default_key(), String::as_str);
            parse_egui_key(token)
        };
        let is_token_bound =
            |needle: &str| -> bool { bindings.values().any(|v| v.eq_ignore_ascii_case(needle)) };

        let mut buttons = [(None, 0u64); 16];
        for (slot, &(action, mask)) in buttons.iter_mut().zip(BUTTON_BINDING_SPECS.iter()) {
            *slot = (key_for(action), mask);
        }

        Self {
            source: bindings.clone(),
            buttons,
            l_stick: [
                key_for(KeyAction::LStickLeft),
                key_for(KeyAction::LStickRight),
                key_for(KeyAction::LStickUp),
                key_for(KeyAction::LStickDown),
            ],
            r_stick: [
                key_for(KeyAction::RStickLeft),
                key_for(KeyAction::RStickRight),
                key_for(KeyAction::RStickUp),
                key_for(KeyAction::RStickDown),
            ],
            enter_alias_a: !is_token_bound("Enter"),
            backspace_alias_b: !is_token_bound("Backspace"),
        }
    }

    /// Recompiles the lookup table only if `bindings` changed since the last compile.
    pub(crate) fn sync(&mut self, bindings: &BTreeMap<KeyAction, String>) {
        if &self.source != bindings {
            *self = Self::from_bindings(bindings);
        }
    }

    /// Samples the current keyboard state from `ctx` using the precompiled key table.
    #[must_use]
    pub(crate) fn sample(&self, ctx: &egui::Context) -> ControllerInputState {
        ctx.input(|inp| self.sample_from_input(inp))
    }

    #[must_use]
    fn sample_from_input(&self, inp: &egui::InputState) -> ControllerInputState {
        let mut buttons = 0u64;
        for &(key, mask) in &self.buttons {
            if key.is_some_and(|k| inp.key_down(k)) {
                buttons |= mask;
            }
        }
        // Built-in ergonomic aliases: Enter -> A and Backspace -> B when not bound elsewhere.
        if self.enter_alias_a && inp.key_down(egui::Key::Enter) {
            buttons |= BTN_A;
        }
        if self.backspace_alias_b && inp.key_down(egui::Key::Backspace) {
            buttons |= BTN_B;
        }

        let (left_x, left_y) = digital_axes_to_stick(
            [
                self.l_stick[0].is_some_and(|k| inp.key_down(k)),
                self.l_stick[1].is_some_and(|k| inp.key_down(k)),
            ],
            [
                self.l_stick[2].is_some_and(|k| inp.key_down(k)),
                self.l_stick[3].is_some_and(|k| inp.key_down(k)),
            ],
        );
        let (right_x, right_y) = digital_axes_to_stick(
            [
                self.r_stick[0].is_some_and(|k| inp.key_down(k)),
                self.r_stick[1].is_some_and(|k| inp.key_down(k)),
            ],
            [
                self.r_stick[2].is_some_and(|k| inp.key_down(k)),
                self.r_stick[3].is_some_and(|k| inp.key_down(k)),
            ],
        );

        ControllerInputState {
            buttons,
            left_x,
            left_y,
            right_x,
            right_y,
        }
    }
}

/// Samples the current keyboard state using `settings.key_bindings` (with conflict-free defaults).
#[cfg(test)]
#[must_use]
pub(crate) fn sample_keyboard_input(
    ctx: &egui::Context,
    settings: &GuiSettings,
) -> ControllerInputState {
    CompiledKeyBindings::from_bindings(&settings.key_bindings).sample(ctx)
}

const fn digital_axes_to_stick(horiz: [bool; 2], vert: [bool; 2]) -> (i32, i32) {
    let sx: i32 = match (horiz[0], horiz[1]) {
        (true, false) => -1,
        (false, true) => 1,
        _ => 0,
    };
    let sy: i32 = match (vert[1], vert[0]) {
        (true, false) => -1,
        (false, true) => 1,
        _ => 0,
    };
    let scale = if sx != 0 && sy != 0 {
        STICK_DIAGONAL
    } else {
        STICK_MAX
    };
    (sx.saturating_mul(scale), sy.saturating_mul(scale))
}

/// Outcome of polling for a new key binding during interactive remapping.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum KeyCapture {
    /// No key pressed this frame.
    None,
    /// User pressed `Escape` to cancel remapping.
    Cancelled,
    /// User pressed a bindable key token.
    Captured(&'static str),
}

/// Captures the first newly pressed bindable key for interactive remapping (`Escape` cancels).
#[must_use]
pub(crate) fn capture_pressed_key(ctx: &egui::Context) -> KeyCapture {
    ctx.input(|inp| {
        if inp.key_pressed(egui::Key::Escape) {
            return KeyCapture::Cancelled;
        }
        for &(key, token) in BINDABLE_KEYS {
            if inp.key_pressed(key) {
                return KeyCapture::Captured(token);
            }
        }
        KeyCapture::None
    })
}

/// Parses a persisted key token into an `egui::Key`.
#[must_use]
pub(crate) fn parse_egui_key(raw: &str) -> Option<egui::Key> {
    BINDABLE_KEYS
        .iter()
        .find(|&&(_, tok)| tok.eq_ignore_ascii_case(raw))
        .map(|&(key, _)| key)
}

/// Friendly short display label for a persisted key token.
#[must_use]
pub(crate) fn friendly_key_label(token: &str) -> &str {
    match token {
        "ArrowUp" => "Seta ↑",
        "ArrowDown" => "Seta ↓",
        "ArrowLeft" => "Seta ←",
        "ArrowRight" => "Seta →",
        "Space" => "Espaço",
        "Num0" => "0",
        "Num1" => "1",
        "Num2" => "2",
        "Num3" => "3",
        "Num4" => "4",
        "Num5" => "5",
        "Num6" => "6",
        "Num7" => "7",
        "Num8" => "8",
        "Num9" => "9",
        other => other,
    }
}

const BINDABLE_KEYS: &[(egui::Key, &str)] = &[
    (egui::Key::A, "A"),
    (egui::Key::B, "B"),
    (egui::Key::C, "C"),
    (egui::Key::D, "D"),
    (egui::Key::E, "E"),
    (egui::Key::F, "F"),
    (egui::Key::G, "G"),
    (egui::Key::H, "H"),
    (egui::Key::I, "I"),
    (egui::Key::J, "J"),
    (egui::Key::K, "K"),
    (egui::Key::L, "L"),
    (egui::Key::M, "M"),
    (egui::Key::N, "N"),
    (egui::Key::O, "O"),
    (egui::Key::P, "P"),
    (egui::Key::Q, "Q"),
    (egui::Key::R, "R"),
    (egui::Key::S, "S"),
    (egui::Key::T, "T"),
    (egui::Key::U, "U"),
    (egui::Key::V, "V"),
    (egui::Key::W, "W"),
    (egui::Key::X, "X"),
    (egui::Key::Y, "Y"),
    (egui::Key::Z, "Z"),
    (egui::Key::Num0, "Num0"),
    (egui::Key::Num1, "Num1"),
    (egui::Key::Num2, "Num2"),
    (egui::Key::Num3, "Num3"),
    (egui::Key::Num4, "Num4"),
    (egui::Key::Num5, "Num5"),
    (egui::Key::Num6, "Num6"),
    (egui::Key::Num7, "Num7"),
    (egui::Key::Num8, "Num8"),
    (egui::Key::Num9, "Num9"),
    (egui::Key::ArrowUp, "ArrowUp"),
    (egui::Key::ArrowDown, "ArrowDown"),
    (egui::Key::ArrowLeft, "ArrowLeft"),
    (egui::Key::ArrowRight, "ArrowRight"),
    (egui::Key::Space, "Space"),
    (egui::Key::Tab, "Tab"),
    (egui::Key::Enter, "Enter"),
    (egui::Key::Backspace, "Backspace"),
    (egui::Key::F1, "F1"),
    (egui::Key::F2, "F2"),
    (egui::Key::F3, "F3"),
    (egui::Key::F4, "F4"),
    (egui::Key::F5, "F5"),
    (egui::Key::F6, "F6"),
    (egui::Key::F7, "F7"),
    (egui::Key::F8, "F8"),
    (egui::Key::F9, "F9"),
    (egui::Key::F10, "F10"),
    (egui::Key::F11, "F11"),
    (egui::Key::F12, "F12"),
    (egui::Key::Minus, "Minus"),
    (egui::Key::Plus, "Plus"),
    (egui::Key::Comma, "Comma"),
    (egui::Key::Period, "Period"),
    (egui::Key::Slash, "Slash"),
    (egui::Key::Semicolon, "Semicolon"),
    (egui::Key::Backslash, "Backslash"),
    (egui::Key::OpenBracket, "OpenBracket"),
    (egui::Key::CloseBracket, "CloseBracket"),
];

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn radial_deadzone_zeroes_inside_and_rescales_smoothly_to_max() {
        // Inside 15% deadzone (~4915) -> (0, 0)
        assert_eq!(apply_radial_deadzone(3_000, -3_000, 15), (0, 0));
        // Full deflection -> +/-32767 (including i16::MIN clamped to -32767)
        assert_eq!(apply_radial_deadzone(32_767, 0, 15), (32_767, 0));
        assert_eq!(apply_radial_deadzone(i16::MIN, 0, 15), (-32_767, 0));
        // Mid deflection outside 15% deadzone rescales smoothly (> 0 and < raw)
        let (mx, my) = apply_radial_deadzone(16_384, 0, 15);
        assert!(mx > 10_000 && mx < 16_384);
        assert_eq!(my, 0);
    }

    #[test]
    fn xinput_maps_switch_physical_and_xbox_direct_layouts() {
        let raw = XInputGamepad {
            buttons: XINPUT_B
                | XINPUT_Y
                | XINPUT_LEFT_THUMB
                | XINPUT_RIGHT_THUMB
                | XINPUT_LEFT_SHOULDER
                | XINPUT_START
                | XINPUT_DPAD_UP,
            left_trigger: 30,
            right_trigger: 29,
            thumb_lx: 32_767,
            thumb_ly: 0,
            thumb_rx: 0,
            thumb_ry: i16::MIN,
        };

        let sw = map_xinput_to_pro_controller(&raw, GamepadLayout::Switch, 15);
        assert_ne!(sw.buttons & BTN_A, 0); // Xbox B -> Switch A
        assert_eq!(sw.buttons & BTN_B, 0);
        assert_ne!(sw.buttons & BTN_X, 0); // Xbox Y -> Switch X
        assert_ne!(sw.buttons & BTN_STICK_L, 0);
        assert_ne!(sw.buttons & BTN_STICK_R, 0);
        assert_ne!(sw.buttons & BTN_L, 0);
        assert_ne!(sw.buttons & BTN_ZL, 0); // LT == 30 >= threshold
        assert_eq!(sw.buttons & BTN_ZR, 0); // RT == 29 < threshold
        assert_ne!(sw.buttons & BTN_PLUS, 0);
        assert_ne!(sw.buttons & BTN_UP, 0);
        assert_eq!(sw.left_x, 32_767);
        assert_eq!(sw.right_y, -32_767);

        let xb = map_xinput_to_pro_controller(&raw, GamepadLayout::Xbox, 15);
        assert_ne!(xb.buttons & BTN_B, 0); // Xbox B -> Switch B
        assert_eq!(xb.buttons & BTN_A, 0);
        assert_ne!(xb.buttons & BTN_Y, 0); // Xbox Y -> Switch Y
    }

    #[test]
    fn merge_inputs_combines_buttons_and_prioritizes_active_gamepad_stick() {
        let gp = ControllerInputState {
            buttons: BTN_A,
            left_x: 15_000,
            left_y: 0,
            right_x: 0,
            right_y: 0,
        };
        let kb = ControllerInputState {
            buttons: BTN_PLUS,
            left_x: -32_767,
            left_y: 32_767,
            right_x: 0,
            right_y: -32_767,
        };
        let merged = merge_controller_inputs(gp, kb);
        assert_eq!(merged.buttons, BTN_A | BTN_PLUS);
        assert_eq!(merged.left_x, 15_000);
        assert_eq!(merged.left_y, 32_767);
        assert_eq!(merged.right_y, -32_767);
    }

    #[test]
    fn default_key_bindings_all_parse_and_have_no_duplicates() {
        let defaults = viberden_theme::default_key_bindings();
        let mut seen = std::collections::BTreeSet::new();
        for (action, token) in &defaults {
            assert!(
                parse_egui_key(token).is_some(),
                "unparseable default key `{token}` for {action:?}"
            );
            assert!(
                seen.insert(token.clone()),
                "duplicate default key `{token}` for {action:?}"
            );
        }
    }

    #[test]
    fn format_input_source_label_reflects_controller_style_and_active_controls() {
        let idle = ControllerInputState::default();
        assert_eq!(
            format_input_source_label(
                viberden_session::ControllerStyle::ProController,
                None,
                &idle
            ),
            "Pro Controller (Teclado)"
        );
        let active = ControllerInputState {
            buttons: BTN_A,
            left_x: 10_000,
            left_y: 0,
            right_x: 0,
            right_y: -5_000,
        };
        assert_eq!(
            format_input_source_label(
                viberden_session::ControllerStyle::Handheld,
                Some(1),
                &active
            ),
            "Handheld (Xbox #1) [A LS RS]"
        );
    }

    fn legacy_sample_from_input(
        inp: &egui::InputState,
        settings: &GuiSettings,
    ) -> ControllerInputState {
        let key_for = |action: KeyAction| -> Option<egui::Key> {
            let token = settings
                .key_bindings
                .get(&action)
                .map_or(action.default_key(), String::as_str);
            parse_egui_key(token)
        };
        let is_token_bound = |needle: &str| -> bool {
            settings
                .key_bindings
                .values()
                .any(|v| v.eq_ignore_ascii_case(needle))
        };
        let down = |action: KeyAction| -> bool { key_for(action).is_some_and(|k| inp.key_down(k)) };
        let mut buttons = 0u64;
        for &(action, mask) in &BUTTON_BINDING_SPECS {
            if down(action) {
                buttons |= mask;
            }
        }
        if !is_token_bound("Enter") && inp.key_down(egui::Key::Enter) {
            buttons |= BTN_A;
        }
        if !is_token_bound("Backspace") && inp.key_down(egui::Key::Backspace) {
            buttons |= BTN_B;
        }
        let (left_x, left_y) = digital_axes_to_stick(
            [down(KeyAction::LStickLeft), down(KeyAction::LStickRight)],
            [down(KeyAction::LStickUp), down(KeyAction::LStickDown)],
        );
        let (right_x, right_y) = digital_axes_to_stick(
            [down(KeyAction::RStickLeft), down(KeyAction::RStickRight)],
            [down(KeyAction::RStickUp), down(KeyAction::RStickDown)],
        );
        ControllerInputState {
            buttons,
            left_x,
            left_y,
            right_x,
            right_y,
        }
    }

    #[test]
    fn compiled_key_bindings_match_legacy_lookup_across_all_actions_and_aliases() {
        let mut settings = GuiSettings::default();
        let mut compiled = CompiledKeyBindings::from_bindings(&settings.key_bindings);

        // Verify every single bindable action + Enter/Backspace aliases with default bindings.
        let all_keys = [
            egui::Key::Enter,
            egui::Key::Backspace,
            egui::Key::Z,
            egui::Key::X,
            egui::Key::C,
            egui::Key::V,
            egui::Key::Q,
            egui::Key::E,
            egui::Key::Num1,
            egui::Key::Num3,
            egui::Key::F,
            egui::Key::G,
            egui::Key::Space,
            egui::Key::Tab,
            egui::Key::ArrowUp,
            egui::Key::ArrowDown,
            egui::Key::ArrowLeft,
            egui::Key::ArrowRight,
            egui::Key::W,
            egui::Key::A,
            egui::Key::S,
            egui::Key::D,
            egui::Key::I,
            egui::Key::J,
            egui::Key::K,
            egui::Key::L,
        ];
        for key in all_keys {
            let mut inp = egui::InputState::default();
            inp.keys_down.insert(key);
            assert_eq!(
                compiled.sample_from_input(&inp),
                legacy_sample_from_input(&inp, &settings),
                "mismatch for default binding key {key:?}"
            );
        }

        // Remap Enter -> ButtonPlus and Backspace -> ButtonMinus: aliases must be suppressed.
        settings
            .key_bindings
            .insert(KeyAction::ButtonPlus, String::from("Enter"));
        settings
            .key_bindings
            .insert(KeyAction::ButtonMinus, String::from("Backspace"));
        settings
            .key_bindings
            .insert(KeyAction::LStickUp, String::from("T"));
        compiled.sync(&settings.key_bindings);

        for key in [
            egui::Key::Enter,
            egui::Key::Backspace,
            egui::Key::T,
            egui::Key::W,
        ] {
            let mut inp = egui::InputState::default();
            inp.keys_down.insert(key);
            let got = compiled.sample_from_input(&inp);
            let expected = legacy_sample_from_input(&inp, &settings);
            assert_eq!(got, expected, "mismatch after remap for key {key:?}");
        }
        let mut enter_inp = egui::InputState::default();
        enter_inp.keys_down.insert(egui::Key::Enter);
        let enter_state = compiled.sample_from_input(&enter_inp);
        assert_eq!(enter_state.buttons, BTN_PLUS);
        assert_eq!(enter_state.buttons & BTN_A, 0);

        let ctx = egui::Context::default();
        assert_eq!(
            sample_keyboard_input(&ctx, &settings),
            compiled.sample(&ctx)
        );
    }
}
