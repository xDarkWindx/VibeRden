//! Focusless Win32 child `HWND` viewport host for zero-copy Vulkan swapchain presentation.
//!
//! On Windows, `viberden-cli` creates a `VK_KHR_win32_surface` directly on this child window so
//! GPU frames present without CPU readback or TCP pixel streaming. Mouse hits pass through via
//! `HTTRANSPARENT` and `MA_NOACTIVATE` so clicking the game never steals keyboard focus from the
//! parent `eframe` window.
//!
//! A child window always covers what its parent draws. The overlay, menus and windows of the GUI
//! show over the game because the child's window region leaves their rectangles out.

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

/// Clips `holes` to `video` and moves them to the child's own coordinates.
///
/// The order is fixed and duplicates go, so the same picture always compares equal.
#[cfg(any(windows, test))]
#[must_use]
pub(crate) fn local_holes(
    video: ViewportPhysicalRect,
    holes: &[ViewportPhysicalRect],
) -> Vec<ViewportPhysicalRect> {
    let mut out: Vec<ViewportPhysicalRect> = holes
        .iter()
        .filter_map(|hole| {
            let x0 = hole.x.saturating_sub(video.x).max(0);
            let y0 = hole.y.saturating_sub(video.y).max(0);
            let right = hole.x.saturating_add(hole.width).saturating_sub(video.x);
            let bottom = hole.y.saturating_add(hole.height).saturating_sub(video.y);
            let local = ViewportPhysicalRect {
                x: x0,
                y: y0,
                width: right.min(video.width).saturating_sub(x0),
                height: bottom.min(video.height).saturating_sub(y0),
            };
            local.is_valid().then_some(local)
        })
        .collect();
    out.sort_unstable_by_key(|r| (r.y, r.x, r.height, r.width));
    out.dedup();
    out
}

/// Region the child has now, so Windows is asked only when the picture changes.
#[cfg(any(windows, test))]
#[derive(Debug, Default, Clone, PartialEq, Eq)]
pub(crate) struct ViewportRegionState {
    size: (i32, i32),
    holes: Vec<ViewportPhysicalRect>,
}

#[cfg(any(windows, test))]
impl ViewportRegionState {
    /// Returns `true` when the child needs a new region for `holes` in `video`.
    #[must_use]
    pub(crate) fn update(
        &mut self,
        video: ViewportPhysicalRect,
        holes: &[ViewportPhysicalRect],
    ) -> bool {
        let holes = local_holes(video, holes);
        // Without holes the child has no region at all, whatever its size.
        let size = if holes.is_empty() {
            (0, 0)
        } else {
            (video.width, video.height)
        };
        let next = Self { size, holes };
        if *self == next {
            return false;
        }
        *self = next;
        true
    }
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
    /// A hidden viewport follows its rectangle too, so the game builds its first picture in the right
    /// size.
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
        let set_rect = if rect.is_valid() && self.last_rect != Some(rect) {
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

    use super::{ViewportPhysicalRect, ViewportRegionState, ViewportSyncState};

    const CS_OWNDC: u32 = 0x0020;
    const WS_CHILD: u32 = 0x4000_0000;
    const WS_CLIPSIBLINGS: u32 = 0x0400_0000;
    const WS_EX_NOPARENTNOTIFY: u32 = 0x0000_0004;
    const WS_EX_NOACTIVATE: u32 = 0x0800_0000;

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
        reason = "Win32 kernel32 imports for module handle, and error check"
    )]
    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn GetModuleHandleW(lp_module_name: *const u16) -> isize;
        fn GetLastError() -> u32;
    }

    #[expect(
        unsafe_code,
        reason = "Win32 user32 imports for focusless child HWND lifecycle and placement"
    )]
    #[link(name = "user32")]
    unsafe extern "system" {
        fn GetParent(h_wnd: isize) -> isize;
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
        fn SetWindowRgn(h_wnd: isize, h_rgn: isize, b_redraw: i32) -> i32;
    }

    const RGN_DIFF: i32 = 4;

    #[expect(
        unsafe_code,
        reason = "Win32 gdi32 imports for the region that leaves the GUI's own areas out"
    )]
    #[link(name = "gdi32")]
    unsafe extern "system" {
        fn CreateRectRgn(x1: i32, y1: i32, x2: i32, y2: i32) -> isize;
        fn CombineRgn(dst: isize, src1: isize, src2: isize, mode: i32) -> i32;
        fn DeleteObject(object: isize) -> i32;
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
        region: ViewportRegionState,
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
        /// Only the eframe root owns the client coordinates used by egui.
        /// Enumerating the thread can select a visible helper window instead.
        #[must_use]
        pub(crate) fn try_create(cc: &eframe::CreationContext<'_>) -> Option<Self> {
            use raw_window_handle::HasWindowHandle as _;
            Self::attach(cc.window_handle().ok()?)
        }

        fn attach(parent: raw_window_handle::WindowHandle<'_>) -> Option<Self> {
            let raw_window_handle::RawWindowHandle::Win32(handle) = parent.as_raw() else {
                return None;
            };
            Self::below(handle.hwnd.get())
        }

        /// Another window in the same place, hidden, that no emulator has drawn into.
        #[expect(unsafe_code, reason = "asks for the parent of the owned child HWND")]
        #[must_use]
        pub(crate) fn fresh(&self) -> Option<Self> {
            // SAFETY: `self.hwnd` is a live child HWND owned by `self` on this UI thread.
            let parent_hwnd = unsafe { GetParent(self.hwnd) };
            (parent_hwnd != 0)
                .then(|| Self::below(parent_hwnd))
                .flatten()
        }

        #[expect(
            unsafe_code,
            reason = "creates a child of the eframe root on its UI thread"
        )]
        fn below(parent_hwnd: isize) -> Option<Self> {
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
            // `parent_hwnd` is the eframe root of the current UI thread, which outlives its
            // children, and the child starts hidden (`WS_CHILD | WS_CLIPSIBLINGS` without `WS_VISIBLE`).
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
                region: ViewportRegionState::default(),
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
        pub(crate) fn sync(
            &mut self,
            rect: ViewportPhysicalRect,
            visible: bool,
            holes: &[ViewportPhysicalRect],
        ) {
            if visible && self.region.update(rect, holes) {
                self.apply_region();
            }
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

        #[expect(
            unsafe_code,
            reason = "builds the child's window region from plain rectangles"
        )]
        fn apply_region(&self) {
            if self.region.holes.is_empty() {
                // SAFETY: `self.hwnd` is a live child HWND owned by `self`; a NULL region is the
                // whole window.
                let _ = unsafe { SetWindowRgn(self.hwnd, 0, 1) };
                return;
            }
            let (width, height) = self.region.size;
            // SAFETY: Creating a region reads only these numbers. It is given away below.
            let region = unsafe { CreateRectRgn(0, 0, width, height) };
            for hole in &self.region.holes {
                let right = hole.x.saturating_add(hole.width);
                let bottom = hole.y.saturating_add(hole.height);
                // SAFETY: Creating a region reads only these numbers.
                let part = unsafe { CreateRectRgn(hole.x, hole.y, right, bottom) };
                // SAFETY: Both regions belong to this thread, and GDI refuses a NULL one.
                let _ = unsafe { CombineRgn(region, region, part, RGN_DIFF) };
                // SAFETY: `part` was created above, is selected nowhere and is deleted once.
                let _ = unsafe { DeleteObject(part) };
            }
            // SAFETY: `self.hwnd` is a live child HWND owned by `self`, and `region` is valid or NULL.
            let given = unsafe { SetWindowRgn(self.hwnd, region, 1) };
            if given == 0 {
                // SAFETY: Windows owns `region` only after success, so here it is still ours.
                let _ = unsafe { DeleteObject(region) };
            }
        }
    }

    #[test]
    #[expect(
        unsafe_code,
        reason = "exercise the real Win32 parent relationship before first show"
    )]
    fn viewport_attaches_to_supplied_root_even_when_hidden() {
        use raw_window_handle::{RawWindowHandle, Win32WindowHandle, WindowHandle};
        let class: Vec<u16> = "STATIC\0".encode_utf16().collect();
        // SAFETY: The built-in class is NUL-terminated. No title, menu or user data is passed.
        let root = unsafe {
            CreateWindowExW(
                0,
                class.as_ptr(),
                ptr::null(),
                0,
                0,
                0,
                640,
                480,
                0,
                0,
                0,
                ptr::null_mut(),
            )
        };
        let hwnd = std::num::NonZeroIsize::new(root).expect("create hidden root");
        let raw = RawWindowHandle::Win32(Win32WindowHandle::new(hwnd));
        // SAFETY: The root remains live on this thread until the child is dropped.
        let parent = unsafe { WindowHandle::borrow_raw(raw) };
        let child = Win32ChildViewport::attach(parent).expect("create native viewport");
        // SAFETY: The child belongs to this thread and is still live.
        let actual = unsafe { GetParent(child.hwnd) };
        let next = child.fresh().expect("a window for the next game");
        assert_ne!(next.hwnd_u64(), child.hwnd_u64());
        drop(child);
        // SAFETY: The second child belongs to this thread and outlives the first.
        let actual_of_next = unsafe { GetParent(next.hwnd) };
        drop(next);
        // SAFETY: The root was created by the current thread and is no longer borrowed.
        let destroyed = unsafe { DestroyWindow(root) };
        assert_ne!(destroyed, 0);
        assert_eq!((actual, actual_of_next), (root, root));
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
        pub(crate) const fn try_create(_cc: &eframe::CreationContext<'_>) -> Option<Self> {
            None
        }

        /// Returns `0` on non-Windows targets.
        #[must_use]
        #[expect(clippy::unused_self, reason = "same signature as the Windows viewport")]
        pub(crate) const fn hwnd_u64(&self) -> u64 {
            0
        }

        /// Always `None`, as for the first one.
        #[must_use]
        #[expect(clippy::unused_self, reason = "same signature as the Windows viewport")]
        pub(crate) const fn fresh(&self) -> Option<Self> {
            None
        }

        /// Updates local dedup state without issuing OS calls.
        pub(crate) fn sync(
            &mut self,
            rect: ViewportPhysicalRect,
            visible: bool,
            _holes: &[ViewportPhysicalRect],
        ) {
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

    const fn phys(x: i32, y: i32, width: i32, height: i32) -> ViewportPhysicalRect {
        ViewportPhysicalRect {
            x,
            y,
            width,
            height,
        }
    }

    #[test]
    fn holes_are_clipped_to_the_video_and_kept_in_its_coordinates() {
        let video = phys(100, 50, 800, 400);
        let holes = [
            phys(700, 300, 500, 500),
            phys(90, 40, 30, 30),
            phys(90, 40, 30, 30),
            // Outside, or only touching an edge.
            phys(0, 0, 100, 600),
            phys(900, 60, 10, 10),
            phys(200, 450, 10, 10),
        ];
        assert_eq!(
            local_holes(video, &holes),
            [phys(0, 0, 20, 20), phys(600, 250, 200, 150)]
        );
    }

    #[test]
    fn the_region_changes_only_with_the_picture() {
        let mut region = ViewportRegionState::default();
        let video = phys(0, 40, 800, 400);
        assert!(!region.update(video, &[]));
        assert!(!region.update(phys(0, 40, 900, 500), &[]));
        let menu = phys(10, 60, 100, 50);
        assert!(region.update(video, &[menu]));
        assert!(!region.update(video, &[menu]));
        // The rest of the window belongs to the region too, so a resize needs a new one.
        assert!(region.update(phys(0, 40, 900, 400), &[menu]));
        assert!(region.update(video, &[]));
        assert!(!region.update(video, &[]));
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
