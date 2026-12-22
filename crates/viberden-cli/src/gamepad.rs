//! Windows `XInput` Xbox-to-Switch-Pro-Controller input poller and pure cross-platform mapper.
//!
//! Dynamically loads `xinput1_4.dll` -> `xinput1_3.dll` -> `xinput9_1_0.dll` via `kernel32`
//! (`LoadLibraryExW(..., LOAD_LIBRARY_SEARCH_SYSTEM32)`/`GetProcAddress`/`FreeLibrary`) with
//! zero external crate dependencies.

use viberden_hos::{HidInputSample, npad_button};

/// Standard `XInput` trigger press threshold (`XINPUT_GAMEPAD_TRIGGER_THRESHOLD = 30`).
pub(crate) const XINPUT_TRIGGER_THRESHOLD: u8 = 30;
/// Standard `XInput` left thumbstick deadzone (`XINPUT_GAMEPAD_LEFT_THUMB_DEADZONE = 7849`).
pub(crate) const XINPUT_LEFT_THUMB_DEADZONE: u64 = 7_849;
/// Standard `XInput` right thumbstick deadzone (`XINPUT_GAMEPAD_RIGHT_THUMB_DEADZONE = 8689`).
pub(crate) const XINPUT_RIGHT_THUMB_DEADZONE: u64 = 8_689;
/// Maximum `XInput` controller slot count (`0..4`).
pub(crate) const XINPUT_MAX_SLOTS: u8 = 4;

const STICK_AXIS_MAX_I32: i32 = 32_767;
const STICK_AXIS_MAX_U64: u64 = 32_767;

/// CLI `--gamepad` selection mode.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum GamepadSelection {
    /// Disabled (default for deterministic headless runs).
    Off,
    /// Automatically poll the first connected `XInput` controller (`0..4`).
    Auto,
    /// Poll a specific `XInput` controller slot (`0..=3`).
    Slot(u8),
}

/// Face button mapping between Xbox and Nintendo Switch Pro Controller.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(crate) enum GamepadLayout {
    /// Physical Pro Controller layout: Xbox B->A, A->B, Y->X, X->Y (default).
    #[default]
    Nintendo,
    /// 1:1 label layout: Xbox A->A, B->B, X->X, Y->Y.
    Xbox,
}

/// Raw `XINPUT_GAMEPAD` state mirror (pure cross-platform data for deterministic tests).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
#[repr(C)]
pub(crate) struct RawXInputGamepad {
    pub(crate) buttons: u16,
    pub(crate) left_trigger: u8,
    pub(crate) right_trigger: u8,
    pub(crate) thumb_lx: i16,
    pub(crate) thumb_ly: i16,
    pub(crate) thumb_rx: i16,
    pub(crate) thumb_ry: i16,
}

/// Rescales a 2D analog stick `(x, y)` using a radial deadzone (`deadzone` in `0..32767`) onto
/// Horizon's `-32767..=32767` range using exact integer arithmetic.
#[must_use]
pub(crate) fn rescale_radial_deadzone(x: i16, y: i16, deadzone: u64) -> (i32, i32) {
    let x64 = i64::from(x);
    let y64 = i64::from(y);
    let mag_sq = x64
        .saturating_mul(x64)
        .saturating_add(y64.saturating_mul(y64));
    let mag = u64::try_from(mag_sq).unwrap_or(0).isqrt();
    if mag <= deadzone {
        return (0, 0);
    }
    let clamped_mag = mag.min(STICK_AXIS_MAX_U64);
    let denom = STICK_AXIS_MAX_U64.saturating_sub(deadzone).max(1);
    let target_mag = clamped_mag
        .saturating_sub(deadzone)
        .saturating_mul(STICK_AXIS_MAX_U64)
        .checked_div(denom)
        .unwrap_or(0);
    let target_i64 = i64::try_from(target_mag).unwrap_or(0);
    let mag_i64 = i64::try_from(mag).unwrap_or(1).max(1);
    let out_x = i32::try_from(
        x64.saturating_mul(target_i64)
            .checked_div(mag_i64)
            .unwrap_or(0),
    )
    .unwrap_or(0)
    .clamp(-STICK_AXIS_MAX_I32, STICK_AXIS_MAX_I32);
    let out_y = i32::try_from(
        y64.saturating_mul(target_i64)
            .checked_div(mag_i64)
            .unwrap_or(0),
    )
    .unwrap_or(0)
    .clamp(-STICK_AXIS_MAX_I32, STICK_AXIS_MAX_I32);
    (out_x, out_y)
}

/// Maps a raw `XInput` Xbox controller state onto a Switch Pro Controller [`HidInputSample`].
#[must_use]
pub(crate) fn map_xinput_to_pro_controller(
    raw: RawXInputGamepad,
    layout: GamepadLayout,
) -> HidInputSample {
    let mut buttons = 0_u64;
    // D-Pad
    if (raw.buttons & 0x0001) != 0 {
        buttons |= npad_button::UP;
    }
    if (raw.buttons & 0x0002) != 0 {
        buttons |= npad_button::DOWN;
    }
    if (raw.buttons & 0x0004) != 0 {
        buttons |= npad_button::LEFT;
    }
    if (raw.buttons & 0x0008) != 0 {
        buttons |= npad_button::RIGHT;
    }
    // Start/Back, Stick clicks, Shoulders
    if (raw.buttons & 0x0010) != 0 {
        buttons |= npad_button::PLUS;
    }
    if (raw.buttons & 0x0020) != 0 {
        buttons |= npad_button::MINUS;
    }
    if (raw.buttons & 0x0040) != 0 {
        buttons |= npad_button::STICK_L;
    }
    if (raw.buttons & 0x0080) != 0 {
        buttons |= npad_button::STICK_R;
    }
    if (raw.buttons & 0x0100) != 0 {
        buttons |= npad_button::L;
    }
    if (raw.buttons & 0x0200) != 0 {
        buttons |= npad_button::R;
    }
    // Face buttons (Xbox A=0x1000, B=0x2000, X=0x4000, Y=0x8000)
    let (a_btn, b_btn, x_btn, y_btn) = match layout {
        GamepadLayout::Nintendo => (
            npad_button::B,
            npad_button::A,
            npad_button::Y,
            npad_button::X,
        ),
        GamepadLayout::Xbox => (
            npad_button::A,
            npad_button::B,
            npad_button::X,
            npad_button::Y,
        ),
    };
    if (raw.buttons & 0x1000) != 0 {
        buttons |= a_btn;
    }
    if (raw.buttons & 0x2000) != 0 {
        buttons |= b_btn;
    }
    if (raw.buttons & 0x4000) != 0 {
        buttons |= x_btn;
    }
    if (raw.buttons & 0x8000) != 0 {
        buttons |= y_btn;
    }
    // Analog triggers -> ZL / ZR
    if raw.left_trigger >= XINPUT_TRIGGER_THRESHOLD {
        buttons |= npad_button::ZL;
    }
    if raw.right_trigger >= XINPUT_TRIGGER_THRESHOLD {
        buttons |= npad_button::ZR;
    }

    let (left_x, left_y) =
        rescale_radial_deadzone(raw.thumb_lx, raw.thumb_ly, XINPUT_LEFT_THUMB_DEADZONE);
    let (right_x, right_y) =
        rescale_radial_deadzone(raw.thumb_rx, raw.thumb_ry, XINPUT_RIGHT_THUMB_DEADZONE);
    HidInputSample {
        buttons,
        left_x,
        left_y,
        right_x,
        right_y,
    }
}

/// Merges two [`HidInputSample`] sources (e.g., local `XInput` + remote `VRIN` GUI keyboard/pad)
/// by OR-ing button masks and selecting the non-zero stick axis with larger magnitude.
#[must_use]
pub(crate) fn merge_hid_samples(a: HidInputSample, b: HidInputSample) -> HidInputSample {
    let pick_axis = |va: i32, vb: i32| {
        if vb.unsigned_abs() > va.unsigned_abs() {
            vb
        } else {
            va
        }
    };
    HidInputSample {
        buttons: a.buttons | b.buttons,
        left_x: pick_axis(a.left_x, b.left_x),
        left_y: pick_axis(a.left_y, b.left_y),
        right_x: pick_axis(a.right_x, b.right_x),
        right_y: pick_axis(a.right_y, b.right_y),
    }
}

/// Pure cross-platform slot selection helper dispatching `selection` against `read_slot`.
#[must_use]
pub(crate) fn poll_with_reader(
    selection: GamepadSelection,
    layout: GamepadLayout,
    mut read_slot: impl FnMut(u8) -> Option<RawXInputGamepad>,
) -> Option<HidInputSample> {
    match selection {
        GamepadSelection::Slot(slot) if slot < XINPUT_MAX_SLOTS => {
            read_slot(slot).map(|raw| map_xinput_to_pro_controller(raw, layout))
        }
        GamepadSelection::Off | GamepadSelection::Slot(_) => None,
        GamepadSelection::Auto => {
            for slot in 0..XINPUT_MAX_SLOTS {
                if let Some(raw) = read_slot(slot) {
                    return Some(map_xinput_to_pro_controller(raw, layout));
                }
            }
            None
        }
    }
}

#[cfg(windows)]
#[expect(
    unsafe_code,
    reason = "isolated Layer 2 Win32 dynamic loader for xinput1_4/1_3/9_1_0 via kernel32"
)]
mod win_xinput {
    use core::ffi::c_void;

    use super::RawXInputGamepad;

    pub(super) type HModule = *mut c_void;
    pub(super) type XInputGetStateFn = unsafe extern "system" fn(u32, *mut XInputState) -> u32;

    const ERROR_SUCCESS: u32 = 0;
    const LOAD_LIBRARY_SEARCH_SYSTEM32: u32 = 0x0000_0800;

    #[repr(C)]
    #[derive(Default)]
    pub(super) struct XInputState {
        pub(super) packet_number: u32,
        pub(super) gamepad: RawXInputGamepad,
    }

    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn LoadLibraryExW(lp_lib_file_name: *const u16, h_file: HModule, dw_flags: u32) -> HModule;
        fn GetProcAddress(h_module: HModule, lp_proc_name: *const u8) -> *const c_void;
        fn FreeLibrary(h_lib_module: HModule) -> i32;
    }

    pub(super) fn load_dll() -> Option<(HModule, XInputGetStateFn)> {
        const CANDIDATES: [&[u16]; 3] = [
            &[
                b'x' as u16,
                b'i' as u16,
                b'n' as u16,
                b'p' as u16,
                b'u' as u16,
                b't' as u16,
                b'1' as u16,
                b'_' as u16,
                b'4' as u16,
                b'.' as u16,
                b'd' as u16,
                b'l' as u16,
                b'l' as u16,
                0,
            ],
            &[
                b'x' as u16,
                b'i' as u16,
                b'n' as u16,
                b'p' as u16,
                b'u' as u16,
                b't' as u16,
                b'1' as u16,
                b'_' as u16,
                b'3' as u16,
                b'.' as u16,
                b'd' as u16,
                b'l' as u16,
                b'l' as u16,
                0,
            ],
            &[
                b'x' as u16,
                b'i' as u16,
                b'n' as u16,
                b'p' as u16,
                b'u' as u16,
                b't' as u16,
                b'9' as u16,
                b'_' as u16,
                b'1' as u16,
                b'_' as u16,
                b'0' as u16,
                b'.' as u16,
                b'd' as u16,
                b'l' as u16,
                b'l' as u16,
                0,
            ],
        ];
        for dll in CANDIDATES {
            // SAFETY: `dll` is a static NUL-terminated UTF-16 string, `h_file` is NULL as required,
            // and `LOAD_LIBRARY_SEARCH_SYSTEM32` restricts lookup to System32; returns NULL on failure.
            let module = unsafe {
                LoadLibraryExW(
                    dll.as_ptr(),
                    core::ptr::null_mut(),
                    LOAD_LIBRARY_SEARCH_SYSTEM32,
                )
            };
            if module.is_null() {
                continue;
            }
            // SAFETY: `module` is a valid HMODULE and symbol name is static NUL-terminated ASCII.
            let sym = unsafe { GetProcAddress(module, c"XInputGetState".as_ptr().cast::<u8>()) };
            if sym.is_null() {
                // SAFETY: `module` was returned non-null by `LoadLibraryExW` and is not reused.
                let _ = unsafe { FreeLibrary(module) };
                continue;
            }
            // SAFETY: `XInputGetState` has the documented Win32 ABI `extern "system" fn(u32, *mut XInputState) -> u32`.
            let get_state: XInputGetStateFn = unsafe { core::mem::transmute(sym) };
            return Some((module, get_state));
        }
        None
    }

    pub(super) fn read_slot(get_state: XInputGetStateFn, slot: u8) -> Option<RawXInputGamepad> {
        let mut state = XInputState::default();
        // SAFETY: `get_state` is valid for the lifetime of its loaded module; `&mut state` is valid.
        let rc = unsafe { get_state(u32::from(slot), &raw mut state) };
        (rc == ERROR_SUCCESS).then_some(state.gamepad)
    }

    pub(super) fn free_dll(module: HModule) -> bool {
        if module.is_null() {
            return false;
        }
        // SAFETY: `module` was obtained non-null from `LoadLibraryExW` and is freed once on drop.
        unsafe { FreeLibrary(module) != 0 }
    }
}

/// Live `XInput` poller (dynamically loads `xinput*.dll` on Windows; no-op elsewhere).
pub(crate) struct XInputPoller {
    #[cfg(windows)]
    module: win_xinput::HModule,
    #[cfg(windows)]
    get_state: win_xinput::XInputGetStateFn,
    #[cfg(windows)]
    free_module: fn(win_xinput::HModule) -> bool,
}

#[cfg(windows)]
#[expect(
    unsafe_code,
    reason = "HModule and XInputGetState function pointer are process-wide thread-safe handles"
)]
// SAFETY: `HModule` from `LoadLibraryExW` and `XInputGetState` are process-wide thread-safe handles.
unsafe impl Send for XInputPoller {}

impl XInputPoller {
    /// Opens the first available `XInput` DLL on Windows; returns `None` on non-Windows.
    pub(crate) fn open() -> Option<Self> {
        #[cfg(windows)]
        {
            let (module, get_state) = win_xinput::load_dll()?;
            Some(Self {
                module,
                get_state,
                free_module: win_xinput::free_dll,
            })
        }
        #[cfg(not(windows))]
        {
            None
        }
    }

    /// Polls the configured controller slot(s) and maps onto a Switch Pro Controller sample.
    #[cfg_attr(
        not(windows),
        expect(clippy::unused_self, reason = "only Windows has controllers to read")
    )]
    pub(crate) fn poll(
        &self,
        selection: GamepadSelection,
        layout: GamepadLayout,
    ) -> Option<HidInputSample> {
        poll_with_reader(selection, layout, |slot| {
            #[cfg(windows)]
            {
                win_xinput::read_slot(self.get_state, slot)
            }
            #[cfg(not(windows))]
            {
                let _ = slot;
                None
            }
        })
    }
}

#[cfg(windows)]
impl Drop for XInputPoller {
    fn drop(&mut self) {
        let _ = (self.free_module)(self.module);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn radial_deadzone_zeroes_inside_and_rescales_linearly_to_full_range() {
        assert_eq!(
            rescale_radial_deadzone(0, 0, XINPUT_LEFT_THUMB_DEADZONE),
            (0, 0)
        );
        assert_eq!(
            rescale_radial_deadzone(7_849, 0, XINPUT_LEFT_THUMB_DEADZONE),
            (0, 0)
        );
        assert_eq!(
            rescale_radial_deadzone(32_767, 0, XINPUT_LEFT_THUMB_DEADZONE),
            (32_767, 0)
        );
        assert_eq!(
            rescale_radial_deadzone(-32_768, 0, XINPUT_LEFT_THUMB_DEADZONE),
            (-32_767, 0)
        );
        let (mid_x, mid_y) = rescale_radial_deadzone(20_308, 0, XINPUT_LEFT_THUMB_DEADZONE);
        assert!(mid_x > 15_000 && mid_x < 17_500);
        assert_eq!(mid_y, 0);
        let (diag_x, diag_y) = rescale_radial_deadzone(0, -32_768, XINPUT_RIGHT_THUMB_DEADZONE);
        assert_eq!((diag_x, diag_y), (0, -32_767));
    }

    #[test]
    fn map_xinput_supports_nintendo_and_xbox_layouts_triggers_and_all_buttons() {
        let raw_face = RawXInputGamepad {
            buttons: 0x1000 | 0x4000, // Xbox A + X
            left_trigger: 29,
            right_trigger: 30,
            thumb_lx: 32_767,
            thumb_ly: 0,
            thumb_rx: 0,
            thumb_ry: -32_768,
        };
        let nin = map_xinput_to_pro_controller(raw_face, GamepadLayout::Nintendo);
        assert_eq!(
            nin.buttons,
            npad_button::B | npad_button::Y | npad_button::ZR
        );
        assert_eq!((nin.left_x, nin.left_y), (32_767, 0));
        assert_eq!((nin.right_x, nin.right_y), (0, -32_767));

        let xbx = map_xinput_to_pro_controller(raw_face, GamepadLayout::Xbox);
        assert_eq!(
            xbx.buttons,
            npad_button::A | npad_button::X | npad_button::ZR
        );

        let raw_other = RawXInputGamepad {
            buttons: 0x0001
                | 0x0002
                | 0x0004
                | 0x0008
                | 0x0010
                | 0x0020
                | 0x0040
                | 0x0080
                | 0x0100
                | 0x0200
                | 0x2000
                | 0x8000,
            left_trigger: 30,
            right_trigger: 29,
            ..RawXInputGamepad::default()
        };
        let mapped_n = map_xinput_to_pro_controller(raw_other, GamepadLayout::Nintendo);
        assert_eq!(
            mapped_n.buttons,
            npad_button::UP
                | npad_button::DOWN
                | npad_button::LEFT
                | npad_button::RIGHT
                | npad_button::PLUS
                | npad_button::MINUS
                | npad_button::STICK_L
                | npad_button::STICK_R
                | npad_button::L
                | npad_button::R
                | npad_button::A
                | npad_button::X
                | npad_button::ZL
        );
        let mapped_x = map_xinput_to_pro_controller(raw_other, GamepadLayout::Xbox);
        assert_eq!(
            mapped_x.buttons & (npad_button::B | npad_button::Y),
            npad_button::B | npad_button::Y
        );
    }

    #[test]
    fn merge_hid_samples_combines_buttons_and_picks_stronger_stick_axis() {
        let a = HidInputSample {
            buttons: npad_button::A,
            left_x: 10_000,
            left_y: -25_000,
            right_x: 0,
            right_y: 5_000,
        };
        let b = HidInputSample {
            buttons: npad_button::A | npad_button::PLUS,
            left_x: -20_000,
            left_y: 12_000,
            right_x: 15_000,
            right_y: -5_000,
        };
        let merged = merge_hid_samples(a, b);
        assert_eq!(merged.buttons, npad_button::A | npad_button::PLUS);
        assert_eq!(merged.left_x, -20_000);
        assert_eq!(merged.left_y, -25_000);
        assert_eq!(merged.right_x, 15_000);
        assert_eq!(merged.right_y, 5_000);

        let reader = |slot: u8| {
            (slot == 2).then_some(RawXInputGamepad {
                buttons: 0x2000, // Xbox B -> Switch A in Nintendo layout
                ..RawXInputGamepad::default()
            })
        };
        assert_eq!(
            poll_with_reader(GamepadSelection::Off, GamepadLayout::Nintendo, reader),
            None
        );
        assert_eq!(
            poll_with_reader(GamepadSelection::Slot(4), GamepadLayout::Nintendo, |_| {
                Some(RawXInputGamepad {
                    buttons: 0x2000,
                    ..RawXInputGamepad::default()
                })
            }),
            None
        );
        assert_eq!(
            poll_with_reader(GamepadSelection::Slot(5), GamepadLayout::Nintendo, |_| {
                Some(RawXInputGamepad {
                    buttons: 0x2000,
                    ..RawXInputGamepad::default()
                })
            }),
            None
        );
        assert_eq!(
            poll_with_reader(GamepadSelection::Slot(1), GamepadLayout::Nintendo, reader),
            None
        );
        assert_eq!(
            poll_with_reader(GamepadSelection::Slot(2), GamepadLayout::Nintendo, reader)
                .unwrap()
                .buttons,
            npad_button::A
        );
        assert_eq!(
            poll_with_reader(GamepadSelection::Auto, GamepadLayout::Nintendo, reader)
                .unwrap()
                .buttons,
            npad_button::A
        );
        assert_eq!(
            poll_with_reader(GamepadSelection::Slot(3), GamepadLayout::Nintendo, |s| {
                (s == 3).then_some(RawXInputGamepad {
                    buttons: 0x0010,
                    ..RawXInputGamepad::default()
                })
            })
            .unwrap()
            .buttons,
            npad_button::PLUS
        );

        #[cfg(windows)]
        {
            let poller = XInputPoller::open().expect("Windows ships xinput1_4.dll");
            assert_eq!(
                poller.poll(GamepadSelection::Off, GamepadLayout::Nintendo),
                None
            );
            assert_eq!(
                poller.poll(GamepadSelection::Slot(4), GamepadLayout::Nintendo),
                None
            );
            // Calling live poll(Auto) exercises Win32 XInputGetState cleanly regardless of attached pad.
            let _ = poller.poll(GamepadSelection::Auto, GamepadLayout::Nintendo);
            drop(poller);
        }
    }

    #[cfg(windows)]
    #[test]
    #[expect(
        unsafe_code,
        reason = "unit test fake XInputGetState ABI callback for deterministic Win32 poller verification"
    )]
    fn win_xinput_read_slot_free_dll_and_poller_drop_semantics() {
        use std::sync::atomic::{AtomicBool, Ordering};

        static DROPPED: AtomicBool = AtomicBool::new(false);

        unsafe extern "system" fn fake_get_state(
            slot: u32,
            out: *mut win_xinput::XInputState,
        ) -> u32 {
            if slot == 0 && !out.is_null() {
                // SAFETY: caller (`win_xinput::read_slot`) passes a valid writable `&mut XInputState`.
                unsafe {
                    *out = win_xinput::XInputState {
                        packet_number: 1,
                        gamepad: RawXInputGamepad {
                            buttons: 0x2000, // Xbox B -> Switch A in Nintendo layout
                            ..RawXInputGamepad::default()
                        },
                    };
                }
                0
            } else {
                1167
            }
        }

        fn record_free(_module: win_xinput::HModule) -> bool {
            DROPPED.store(true, Ordering::SeqCst);
            true
        }

        assert_eq!(
            win_xinput::read_slot(fake_get_state, 0),
            Some(RawXInputGamepad {
                buttons: 0x2000,
                ..RawXInputGamepad::default()
            })
        );
        assert_eq!(win_xinput::read_slot(fake_get_state, 1), None);

        DROPPED.store(false, Ordering::SeqCst);
        let poller = XInputPoller {
            module: core::ptr::null_mut(),
            get_state: fake_get_state,
            free_module: record_free,
        };
        assert_eq!(
            poller
                .poll(GamepadSelection::Auto, GamepadLayout::Nintendo)
                .unwrap()
                .buttons,
            npad_button::A
        );
        assert_eq!(
            poller.poll(GamepadSelection::Slot(1), GamepadLayout::Nintendo),
            None
        );
        drop(poller);
        assert!(DROPPED.load(Ordering::SeqCst));

        assert!(!win_xinput::free_dll(core::ptr::null_mut()));
        let (module, _get_state) = win_xinput::load_dll().expect("Windows ships xinput1_4.dll");
        assert!(win_xinput::free_dll(module));
    }
}
