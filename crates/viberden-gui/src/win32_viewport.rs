//! Focusless Win32 child `HWND` viewport host for zero-copy Vulkan swapchain presentation.
//!
//! On Windows, `viberden-cli` creates a `VK_KHR_win32_surface` directly on this child window so
//! GPU frames present without CPU readback or TCP pixel streaming. Mouse hits pass through via
//! `HTTRANSPARENT` and `MA_NOACTIVATE` so clicking the game never steals keyboard focus from the
//! parent `eframe` window.

use eframe::egui;

/// Client-area physical pixel rectangle for positioning the native child viewport.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub(crate) struct ViewportPhysicalRect {
    /// Left edge in parent client-area physical pixels.
    pub(crate) x: i32,
    /// Top edge in parent client-area physical pixels.
    pub(crate) y: i32,
    /// Width in physical pixels (`>= 1` for a valid visible viewport).
    pub(crate) width: i32,
    /// Height in physical pixels (`>= 1` for a valid visible viewport).
    pub(crate) height: i32,
}

impl ViewportPhysicalRect {
    /// Returns `true` when both width and height are at least 1 physical pixel.
    #[must_use]
    pub(crate) const fn is_valid(self) -> bool {
        self.width >= 1 && self.height >= 1
    }
}

/// Converts a logical `egui::Rect` into parent client-area physical pixels.
///
/// Returns `None` when coordinates or DPI scale are non-finite, scale is non-positive, or the
/// resulting physical width or height is smaller than 1 pixel.
#[must_use]
pub(crate) fn egui_rect_to_physical(
    rect: egui::Rect,
    pixels_per_point: f32,
) -> Option<ViewportPhysicalRect> {
    if !(pixels_per_point.is_finite() && pixels_per_point > 0.0) {
        return None;
    }
    if !(rect.width() > 0.0 && rect.height() > 0.0) {
        return None;
    }
    let x0 = f32_to_i32_checked((rect.min.x * pixels_per_point).round())?;
    let y0 = f32_to_i32_checked((rect.min.y * pixels_per_point).round())?;
    let x1 = f32_to_i32_checked((rect.max.x * pixels_per_point).round())?;
    let y1 = f32_to_i32_checked((rect.max.y * pixels_per_point).round())?;
    let width = x1.checked_sub(x0)?;
    let height = y1.checked_sub(y0)?;
    if width < 1 || height < 1 {
        return None;
    }
    Some(ViewportPhysicalRect {
        x: x0,
        y: y0,
        width,
        height,
    })
}

#[expect(
    clippy::cast_possible_truncation,
    reason = "val is verified finite and within the exact representable i32 range before cast"
)]
fn f32_to_i32_checked(val: f32) -> Option<i32> {
    // 2_147_483_520.0 is the largest f32 strictly below i32::MAX (2^31 - 128).
    const MAX_EXACT_I32_F32: f32 = 2_147_483_520.0;
    const MIN_EXACT_I32_F32: f32 = -2_147_483_648.0;
    if !val.is_finite() || !(MIN_EXACT_I32_F32..=MAX_EXACT_I32_F32).contains(&val) {
        return None;
    }
    Some(val as i32)
}

/// Minimal Win32 state-change actions emitted by [`ViewportSyncState::plan`].
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub(crate) struct ViewportSyncActions {
    /// When `Some`, update child window geometry via `SetWindowPos`.
    pub(crate) set_rect: Option<ViewportPhysicalRect>,
    /// When `Some(true)`, show without activating; when `Some(false)`, hide.
    pub(crate) set_visible: Option<bool>,
}

/// Pure deduplication state ensuring `SetWindowPos` and `ShowWindow` run only on real changes.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub(crate) struct ViewportSyncState {
    last_rect: Option<ViewportPhysicalRect>,
    last_visible: bool,
}

impl ViewportSyncState {
    /// Computes the minimal geometry and visibility transitions needed for `(rect, visible)`.
    ///
    /// A degenerate (`width < 1 || height < 1`) rectangle never triggers a resize and forces the
    /// viewport hidden so the swapchain is never resized to zero dimensions.
    #[must_use]
    pub(crate) fn plan(
        &mut self,
        rect: ViewportPhysicalRect,
        visible: bool,
    ) -> ViewportSyncActions {
        let effective_visible = visible && rect.is_valid();
        let set_rect = if effective_visible && self.last_rect != Some(rect) {
            self.last_rect = Some(rect);
            Some(rect)
        } else {
            None
        };
        let set_visible = if self.last_visible == effective_visible {
            None
        } else {
            self.last_visible = effective_visible;
            Some(effective_visible)
        };
        ViewportSyncActions {
            set_rect,
            set_visible,
        }
    }
}

#[cfg(windows)]
mod imp {
    use std::ffi::c_void;
    use std::marker::PhantomData;
    use std::ptr;

    use super::{ViewportPhysicalRect, ViewportSyncState};

    const CS_OWNDC: u32 = 0x0020;
    const WS_CHILD: u32 = 0x4000_0000;
    const WS_CLIPSIBLINGS: u32 = 0x0400_0000;
    const WS_EX_NOPARENTNOTIFY: u32 = 0x0000_0004;
    const WS_EX_NOACTIVATE: u32 = 0x0800_0000;
    const GW_OWNER: u32 = 4;

    const WM_ERASEBKGND: u32 = 0x0014;
    const WM_MOUSEACTIVATE: u32 = 0x0021;
    const WM_NCHITTEST: u32 = 0x0084;
    const MA_NOACTIVATE: isize = 3;
    const HTTRANSPARENT: isize = -1;

    const SW_HIDE: i32 = 0;
    const SW_SHOWNOACTIVATE: i32 = 4;
    const SWP_NOZORDER: u32 = 0x0004;
    const SWP_NOREDRAW: u32 = 0x0008;
    const SWP_NOACTIVATE: u32 = 0x0010;
    const ERROR_CLASS_ALREADY_EXISTS: u32 = 1410;

    const VIEWPORT_CLASS_NAME: &str = "VibeRdenVulkanViewportChild";

    type WndProc = unsafe extern "system" fn(isize, u32, usize, isize) -> isize;
    type EnumWindowsProc = unsafe extern "system" fn(isize, *mut isize) -> i32;

    #[repr(C)]
    struct WndClassExW {
        cb_size: u32,
        style: u32,
        lpfn_wnd_proc: WndProc,
        cb_cls_extra: i32,
        cb_wnd_extra: i32,
        h_instance: isize,
        h_icon: isize,
        h_cursor: isize,
        hbr_background: isize,
        lpsz_menu_name: *const u16,
        lpsz_class_name: *const u16,
        h_icon_sm: isize,
    }

    #[expect(
        unsafe_code,
        reason = "Win32 kernel32 imports for current thread ID, module handle, and error check"
    )]
    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn GetCurrentThreadId() -> u32;
        fn GetModuleHandleW(lp_module_name: *const u16) -> isize;
        fn GetLastError() -> u32;
    }

    #[expect(
        unsafe_code,
        reason = "Win32 user32 imports for focusless child HWND lifecycle and placement"
    )]
    #[link(name = "user32")]
    unsafe extern "system" {
        fn EnumThreadWindows(dw_thread_id: u32, lpfn: EnumWindowsProc, l_param: *mut isize) -> i32;
        fn IsWindowVisible(h_wnd: isize) -> i32;
        fn GetParent(h_wnd: isize) -> isize;
        fn GetWindow(h_wnd: isize, u_cmd: u32) -> isize;
        fn RegisterClassExW(lpwcx: *const WndClassExW) -> u16;
        fn CreateWindowExW(
            dw_ex_style: u32,
            lp_class_name: *const u16,
            lp_window_name: *const u16,
            dw_style: u32,
            x: i32,
            y: i32,
            n_width: i32,
            n_height: i32,
            h_wnd_parent: isize,
            h_menu: isize,
            h_instance: isize,
            lp_param: *mut c_void,
        ) -> isize;
        fn DestroyWindow(h_wnd: isize) -> i32;
        fn SetWindowPos(
            h_wnd: isize,
            h_wnd_insert_after: isize,
            x: i32,
            y: i32,
            cx: i32,
            cy: i32,
            u_flags: u32,
        ) -> i32;
        fn ShowWindow(h_wnd: isize, n_cmd_show: i32) -> i32;
        fn DefWindowProcW(h_wnd: isize, msg: u32, w_param: usize, l_param: isize) -> isize;
    }

    #[expect(
        unsafe_code,
        reason = "Win32 child viewport WndProc forwards unhandled messages to DefWindowProcW"
    )]
    unsafe extern "system" fn viewport_wnd_proc(
        hwnd: isize,
        msg: u32,
        w_param: usize,
        l_param: isize,
    ) -> isize {
        match msg {
            // Pass all pointer hit tests to the parent GUI window so clicks never steal focus.
            WM_NCHITTEST => HTTRANSPARENT,
            WM_MOUSEACTIVATE => MA_NOACTIVATE,
            // Vulkan owns the swapchain surface; skip GDI erase to prevent white flashes on resize.
            WM_ERASEBKGND => 1,
            _ => {
                // SAFETY: Forwarding unhandled messages with the exact parameters supplied by
                // Windows message dispatch is always valid.
                unsafe { DefWindowProcW(hwnd, msg, w_param, l_param) }
            }
        }
    }

    #[expect(
        unsafe_code,
        reason = "EnumThreadWindows callback queries window visibility/ownership and writes out slot"
    )]
    unsafe extern "system" fn enum_top_level_cb(hwnd: isize, out_ptr: *mut isize) -> i32 {
        if hwnd == 0 || out_ptr.is_null() {
            return 1;
        }
        // SAFETY: `hwnd` is a valid window handle supplied by `EnumThreadWindows`.
        let visible = unsafe { IsWindowVisible(hwnd) };
        if visible == 0 {
            return 1;
        }
        // SAFETY: `hwnd` is a valid window handle supplied by `EnumThreadWindows`.
        let parent = unsafe { GetParent(hwnd) };
        if parent != 0 {
            return 1;
        }
        // SAFETY: `hwnd` is a valid window handle supplied by `EnumThreadWindows`.
        let owner = unsafe { GetWindow(hwnd, GW_OWNER) };
        if owner != 0 {
            return 1;
        }
        // SAFETY: `out_ptr` points to the live stack slot owned by `find_parent_hwnd` for the
        // duration of this synchronous `EnumThreadWindows` call.
        unsafe {
            *out_ptr = hwnd;
        }
        0
    }

    #[expect(
        unsafe_code,
        reason = "Win32 thread-window enumeration discovers the visible top-level GUI HWND"
    )]
    fn find_parent_hwnd() -> Option<isize> {
        // SAFETY: `GetCurrentThreadId` has no preconditions and always succeeds.
        let tid = unsafe { GetCurrentThreadId() };
        let mut found: isize = 0;
        // SAFETY: `enum_top_level_cb` matches `WNDENUMPROC` ABI and `&raw mut found` remains valid
        // for the synchronous duration of `EnumThreadWindows`.
        let _ = unsafe { EnumThreadWindows(tid, enum_top_level_cb, &raw mut found) };
        (found != 0).then_some(found)
    }

    #[expect(
        unsafe_code,
        reason = "registers the focusless Vulkan child viewport WNDCLASSEXW once per process"
    )]
    fn ensure_window_class(h_instance: isize, class_wide: &[u16]) -> bool {
        let Ok(cb_size) = u32::try_from(std::mem::size_of::<WndClassExW>()) else {
            return false;
        };
        let wc = WndClassExW {
            cb_size,
            style: CS_OWNDC,
            lpfn_wnd_proc: viewport_wnd_proc,
            cb_cls_extra: 0,
            cb_wnd_extra: 0,
            h_instance,
            h_icon: 0,
            h_cursor: 0,
            hbr_background: 0,
            lpsz_menu_name: ptr::null(),
            lpsz_class_name: class_wide.as_ptr(),
            h_icon_sm: 0,
        };
        // SAFETY: `wc` is a properly initialized `WNDCLASSEXW` whose `lpsz_class_name` points to
        // a valid NUL-terminated UTF-16 slice for the duration of `RegisterClassExW`.
        let atom = unsafe { RegisterClassExW(&raw const wc) };
        if atom != 0 {
            return true;
        }
        // SAFETY: `GetLastError` reads the calling thread's last Win32 error code safely.
        let err = unsafe { GetLastError() };
        err == ERROR_CLASS_ALREADY_EXISTS
    }

    /// Thread-affine Win32 child `HWND` hosting `viberden-cli`'s Vulkan swapchain surface.
    pub(crate) struct Win32ChildViewport {
        hwnd: isize,
        hwnd_raw: u64,
        sync_state: ViewportSyncState,
        // Win32 HWNDs are thread-affine and must only be mutated/destroyed on the creating UI thread.
        _thread_affine: PhantomData<*mut ()>,
    }

    impl std::fmt::Debug for Win32ChildViewport {
        fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            f.debug_struct("Win32ChildViewport")
                .field("hwnd_raw", &self.hwnd_raw)
                .field("sync_state", &self.sync_state)
                .finish_non_exhaustive()
        }
    }

    impl Win32ChildViewport {
        /// Discovers the GUI thread's main visible top-level `HWND` and creates a hidden focusless
        /// child viewport window inside it.
        #[expect(
            unsafe_code,
            reason = "creates a Win32 child HWND attached to the current GUI thread's top-level window"
        )]
        #[must_use]
        pub(crate) fn try_create_for_current_thread() -> Option<Self> {
            let parent_hwnd = find_parent_hwnd()?;
            // SAFETY: Passing NULL retrieves the HMODULE of the current executable image.
            let h_instance = unsafe { GetModuleHandleW(ptr::null()) };
            if h_instance == 0 {
                return None;
            }
            let class_wide: Vec<u16> = VIEWPORT_CLASS_NAME
                .encode_utf16()
                .chain(std::iter::once(0))
                .collect();
            if !ensure_window_class(h_instance, &class_wide) {
                return None;
            }
            let empty_title: [u16; 1] = [0];
            // SAFETY: `class_wide` and `empty_title` are valid NUL-terminated UTF-16 buffers,
            // `parent_hwnd` is an owned visible top-level window on the current thread, and the
            // child starts hidden (`WS_CHILD | WS_CLIPSIBLINGS` without `WS_VISIBLE`).
            let hwnd = unsafe {
                CreateWindowExW(
                    WS_EX_NOACTIVATE | WS_EX_NOPARENTNOTIFY,
                    class_wide.as_ptr(),
                    empty_title.as_ptr(),
                    WS_CHILD | WS_CLIPSIBLINGS,
                    0,
                    0,
                    1,
                    1,
                    parent_hwnd,
                    0,
                    h_instance,
                    ptr::null_mut(),
                )
            };
            if hwnd == 0 {
                return None;
            }
            let hwnd_usize = usize::from_ne_bytes(hwnd.to_ne_bytes());
            let hwnd_raw = u64::try_from(hwnd_usize).ok()?;
            Some(Self {
                hwnd,
                hwnd_raw,
                sync_state: ViewportSyncState::default(),
                _thread_affine: PhantomData,
            })
        }

        /// Returns the raw non-zero child `HWND` integer value for `--present-hwnd`.
        #[must_use]
        pub(crate) const fn hwnd_u64(&self) -> u64 {
            self.hwnd_raw
        }

        /// Synchronizes child window geometry and visibility, issuing Win32 calls only on changes.
        #[expect(
            unsafe_code,
            reason = "positions and shows/hides the owned Win32 child HWND via SetWindowPos/ShowWindow"
        )]
        pub(crate) fn sync(&mut self, rect: ViewportPhysicalRect, visible: bool) {
            let actions = self.sync_state.plan(rect, visible);
            // Reposition BEFORE showing so the swapchain surface never flashes at stale coordinates.
            if let Some(r) = actions.set_rect {
                // SAFETY: `self.hwnd` is a live child HWND owned by `self` on this UI thread.
                let _ = unsafe {
                    SetWindowPos(
                        self.hwnd,
                        0,
                        r.x,
                        r.y,
                        r.width,
                        r.height,
                        SWP_NOZORDER | SWP_NOACTIVATE | SWP_NOREDRAW,
                    )
                };
            }
            if let Some(show) = actions.set_visible {
                let cmd = if show { SW_SHOWNOACTIVATE } else { SW_HIDE };
                // SAFETY: `self.hwnd` is a live child HWND owned by `self` on this UI thread.
                let _ = unsafe { ShowWindow(self.hwnd, cmd) };
            }
        }
    }

    impl Drop for Win32ChildViewport {
        #[expect(
            unsafe_code,
            reason = "destroys the owned Win32 child HWND when the GUI app drops"
        )]
        fn drop(&mut self) {
            if self.hwnd != 0 {
                // SAFETY: `self.hwnd` was created by `CreateWindowExW` on this thread and has not
                // yet been destroyed.
                let _ = unsafe { DestroyWindow(self.hwnd) };
                self.hwnd = 0;
            }
        }
    }
}

#[cfg(not(windows))]
mod imp {
    use super::{ViewportPhysicalRect, ViewportSyncState};

    /// No-op non-Windows stub so Linux/cross-checks compile cleanly without Win32 APIs.
    #[derive(Debug, Default)]
    pub(crate) struct Win32ChildViewport {
        sync_state: ViewportSyncState,
    }

    impl Win32ChildViewport {
        /// Always returns `None` outside Windows so the GUI falls back to `--frame-tcp`.
        #[must_use]
        pub(crate) const fn try_create_for_current_thread() -> Option<Self> {
            None
        }

        /// Returns `0` on non-Windows targets.
        #[must_use]
        pub(crate) const fn hwnd_u64(&self) -> u64 {
            0
        }

        /// Updates local dedup state without issuing OS calls.
        pub(crate) fn sync(&mut self, rect: ViewportPhysicalRect, visible: bool) {
            let _ = self.sync_state.plan(rect, visible);
        }
    }
}

pub(crate) use imp::Win32ChildViewport;

#[cfg(test)]
mod tests {
    use eframe::egui::{Rect, Vec2, pos2};

    use super::*;

    #[test]
    fn egui_rect_to_physical_scales_dpi_and_rejects_invalid_rects() {
        let base = Rect::from_min_size(pos2(12.0, 24.0), Vec2::new(640.0, 360.0));
        assert_eq!(
            egui_rect_to_physical(base, 1.0),
            Some(ViewportPhysicalRect {
                x: 12,
                y: 24,
                width: 640,
                height: 360,
            })
        );
        assert_eq!(
            egui_rect_to_physical(base, 1.5),
            Some(ViewportPhysicalRect {
                x: 18,
                y: 36,
                width: 960,
                height: 540,
            })
        );
        assert_eq!(
            egui_rect_to_physical(base, 2.0),
            Some(ViewportPhysicalRect {
                x: 24,
                y: 48,
                width: 1280,
                height: 720,
            })
        );

        // Fractional rounding at 1.5x preserves edge-aligned integer dimensions.
        let frac = Rect::from_min_max(pos2(10.5, 20.5), pos2(110.5, 80.5));
        assert_eq!(
            egui_rect_to_physical(frac, 1.5),
            Some(ViewportPhysicalRect {
                x: 16,
                y: 31,
                width: 150,
                height: 90,
            })
        );

        // Zero, negative, sub-pixel, non-finite rects and invalid DPI scales return None.
        assert_eq!(egui_rect_to_physical(Rect::ZERO, 1.0), None);
        assert_eq!(egui_rect_to_physical(Rect::NOTHING, 1.0), None);
        assert_eq!(
            egui_rect_to_physical(
                Rect::from_min_max(pos2(100.0, 100.0), pos2(50.0, 200.0)),
                1.0
            ),
            None
        );
        assert_eq!(
            egui_rect_to_physical(
                Rect::from_min_size(pos2(10.0, 10.0), Vec2::new(0.2, 50.0)),
                1.0
            ),
            None
        );
        assert_eq!(
            egui_rect_to_physical(
                Rect::from_min_size(pos2(10.0, 10.0), Vec2::new(50.0, 0.2)),
                1.0
            ),
            None
        );
        assert_eq!(
            egui_rect_to_physical(
                Rect::from_min_max(pos2(100.0, 200.0), pos2(200.0, 100.0)),
                1.0
            ),
            None
        );
        assert_eq!(
            egui_rect_to_physical(
                Rect::from_min_size(pos2(5.0, 6.0), Vec2::new(1.0, 1.0)),
                1.0
            ),
            Some(ViewportPhysicalRect {
                x: 5,
                y: 6,
                width: 1,
                height: 1,
            })
        );
        assert_eq!(
            egui_rect_to_physical(
                Rect::from_min_size(pos2(f32::NAN, 0.0), Vec2::new(100.0, 100.0)),
                1.0
            ),
            None
        );
        assert_eq!(
            egui_rect_to_physical(
                Rect::from_min_size(pos2(0.0, 0.0), Vec2::new(f32::INFINITY, 100.0)),
                1.0
            ),
            None
        );
        assert_eq!(egui_rect_to_physical(base, 0.0), None);
        assert_eq!(egui_rect_to_physical(base, -1.5), None);
        assert_eq!(egui_rect_to_physical(base, f32::NAN), None);
        assert_eq!(egui_rect_to_physical(base, f32::INFINITY), None);
    }

    #[test]
    fn viewport_sync_state_deduplicates_resize_show_and_hide_transitions() {
        let mut state = ViewportSyncState::default();
        let r1 = ViewportPhysicalRect {
            x: 10,
            y: 40,
            width: 800,
            height: 450,
        };
        let r2 = ViewportPhysicalRect {
            x: 10,
            y: 40,
            width: 1280,
            height: 720,
        };

        // Hidden initially -> hidden request is a complete no-op.
        assert_eq!(
            state.plan(ViewportPhysicalRect::default(), false),
            ViewportSyncActions {
                set_rect: None,
                set_visible: None,
            }
        );

        // First visible frame emits both rect update and show.
        assert_eq!(
            state.plan(r1, true),
            ViewportSyncActions {
                set_rect: Some(r1),
                set_visible: Some(true),
            }
        );

        // Identical visible frame emits nothing.
        assert_eq!(
            state.plan(r1, true),
            ViewportSyncActions {
                set_rect: None,
                set_visible: None,
            }
        );

        // Resize while visible emits ONLY SetWindowPos.
        assert_eq!(
            state.plan(r2, true),
            ViewportSyncActions {
                set_rect: Some(r2),
                set_visible: None,
            }
        );

        // Hiding emits ONLY ShowWindow(SW_HIDE) and does not resize to 0x0.
        assert_eq!(
            state.plan(ViewportPhysicalRect::default(), false),
            ViewportSyncActions {
                set_rect: None,
                set_visible: Some(false),
            }
        );

        // Staying hidden is a no-op.
        assert_eq!(
            state.plan(ViewportPhysicalRect::default(), false),
            ViewportSyncActions {
                set_rect: None,
                set_visible: None,
            }
        );

        // Showing again at the exact same rect emits ONLY ShowWindow(SW_SHOWNOACTIVATE).
        assert_eq!(
            state.plan(r2, true),
            ViewportSyncActions {
                set_rect: None,
                set_visible: Some(true),
            }
        );

        // Degenerate rect while visible=true forces hide instead of showing a 0x0 window.
        assert_eq!(
            state.plan(ViewportPhysicalRect::default(), true),
            ViewportSyncActions {
                set_rect: None,
                set_visible: Some(false),
            }
        );

        // Showing again at a new rect after being hidden emits both resize and show.
        assert_eq!(
            state.plan(r1, true),
            ViewportSyncActions {
                set_rect: Some(r1),
                set_visible: Some(true),
            }
        );
    }
}
