//! Minimal Win32 hidden borderless `HWND` backing `VK_KHR_win32_surface` headless replay on
//! Windows physical GPU drivers (NVIDIA/AMD) that do not expose `VK_EXT_headless_surface`.
//!
//! Zero external crates: binds directly to `kernel32` and `user32` (always linked by MSVC).
//! Uses `DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2` scoped across window creation and resize so
//! requested swapchain dimensions map 1:1 to physical client-rect pixels regardless of host DPI
//! scaling. Every `unsafe` block performs a single FFI operation with an explicit `// SAFETY:`.

use std::ffi::{c_char, c_void};
use std::marker::PhantomData;
use std::ptr;
use std::sync::OnceLock;

use ash::vk;

use crate::VkBackendError as E;
use crate::context_probe::{validate_win32_window_extent, vk_err};

type Res<T> = Result<T, E>;
type Hmodule = isize;
type Hinstance = isize;
type Hwnd = isize;
type Hicon = isize;
type Hcursor = isize;
type Hbrush = isize;
type Hmenu = isize;
type DpiAwarenessContext = isize;
type FarProc = Option<unsafe extern "system" fn() -> isize>;
type WndProc = unsafe extern "system" fn(Hwnd, u32, usize, isize) -> isize;
type SetThreadDpiAwarenessContextFn =
    unsafe extern "system" fn(DpiAwarenessContext) -> DpiAwarenessContext;
type SetProcessDpiAwarenessContextFn = unsafe extern "system" fn(DpiAwarenessContext) -> i32;

const CS_OWNDC: u32 = 0x0020;
const WS_POPUP: u32 = 0x8000_0000;
const WS_EX_TOOLWINDOW: u32 = 0x0000_0080;
const WS_EX_NOACTIVATE: u32 = 0x0800_0000;
const SWP_NOMOVE: u32 = 0x0002;
const SWP_NOZORDER: u32 = 0x0004;
const SWP_NOREDRAW: u32 = 0x0008;
const SWP_NOACTIVATE: u32 = 0x0010;
const SWP_NOSENDCHANGING: u32 = 0x0400;
const ERROR_CLASS_ALREADY_EXISTS: u32 = 1410;
const DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2: DpiAwarenessContext = -4;
const INITIAL_WINDOW_DIM: u32 = 64;
const GWLP_HINSTANCE: i32 = -6;

#[repr(C)]
struct Rect {
    left: i32,
    top: i32,
    right: i32,
    bottom: i32,
}

#[repr(C)]
struct WndClassExW {
    cb_size: u32,
    style: u32,
    lpfn_wnd_proc: Option<WndProc>,
    cb_cls_extra: i32,
    cb_wnd_extra: i32,
    h_instance: Hinstance,
    h_icon: Hicon,
    h_cursor: Hcursor,
    hbr_background: Hbrush,
    lpsz_menu_name: *const u16,
    lpsz_class_name: *const u16,
    h_icon_sm: Hicon,
}

#[link(name = "kernel32")]
unsafe extern "system" {
    fn GetModuleHandleW(lp_module_name: *const u16) -> Hmodule;
    fn GetProcAddress(h_module: Hmodule, lp_proc_name: *const c_char) -> FarProc;
    fn GetLastError() -> u32;
}

#[link(name = "user32")]
unsafe extern "system" {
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
        h_wnd_parent: Hwnd,
        h_menu: Hmenu,
        h_instance: Hinstance,
        lp_param: *mut c_void,
    ) -> Hwnd;
    fn SetWindowPos(
        h_wnd: Hwnd,
        h_wnd_insert_after: Hwnd,
        x: i32,
        y: i32,
        cx: i32,
        cy: i32,
        u_flags: u32,
    ) -> i32;
    fn DestroyWindow(h_wnd: Hwnd) -> i32;
    fn DefWindowProcW(h_wnd: Hwnd, msg: u32, w_param: usize, l_param: isize) -> isize;
    fn IsWindow(h_wnd: Hwnd) -> i32;
    #[cfg(target_pointer_width = "64")]
    fn GetWindowLongPtrW(h_wnd: Hwnd, n_index: i32) -> isize;
    #[cfg(not(target_pointer_width = "64"))]
    fn GetWindowLongW(h_wnd: Hwnd, n_index: i32) -> i32;
    fn GetClientRect(h_wnd: Hwnd, lp_rect: *mut Rect) -> i32;
}

fn wide_nul(ascii: &str) -> Vec<u16> {
    ascii.encode_utf16().chain(std::iter::once(0)).collect()
}

unsafe extern "system" fn headless_wnd_proc(
    hwnd: Hwnd,
    msg: u32,
    w_param: usize,
    l_param: isize,
) -> isize {
    // SAFETY: Forwards standard window messages for our hidden headless window to Win32 default
    // handling; Win32 invokes this callback on the window-owning thread with valid parameters.
    unsafe { DefWindowProcW(hwnd, msg, w_param, l_param) }
}

fn resolve_set_thread_dpi_fn() -> Option<SetThreadDpiAwarenessContextFn> {
    static FN_PTR: OnceLock<Option<SetThreadDpiAwarenessContextFn>> = OnceLock::new();
    *FN_PTR.get_or_init(|| {
        let user32_name = wide_nul("user32.dll");
        // SAFETY: `user32_name` is NUL-terminated UTF-16 and `user32.dll` is already linked.
        let user32 = unsafe { GetModuleHandleW(user32_name.as_ptr()) };
        if user32 == 0 {
            return None;
        }
        // SAFETY: `user32` is a live module handle; the symbol name is NUL-terminated ASCII.
        let raw = unsafe { GetProcAddress(user32, c"SetThreadDpiAwarenessContext".as_ptr()) }?;
        // SAFETY: `SetThreadDpiAwarenessContext` in `user32.dll` has the exact Win32 ABI
        // `extern "system" fn(DPI_AWARENESS_CONTEXT) -> DPI_AWARENESS_CONTEXT`.
        let typed = unsafe {
            std::mem::transmute::<
                unsafe extern "system" fn() -> isize,
                SetThreadDpiAwarenessContextFn,
            >(raw)
        };
        Some(typed)
    })
}

fn ensure_process_dpi_awareness() {
    static DONE: OnceLock<()> = OnceLock::new();
    DONE.get_or_init(|| {
        let user32_name = wide_nul("user32.dll");
        // SAFETY: `user32_name` is NUL-terminated UTF-16 and `user32.dll` is already linked.
        let user32 = unsafe { GetModuleHandleW(user32_name.as_ptr()) };
        if user32 == 0 {
            return;
        }
        // SAFETY: `user32` is a live module handle; the symbol name is NUL-terminated ASCII.
        let Some(raw) =
            (unsafe { GetProcAddress(user32, c"SetProcessDpiAwarenessContext".as_ptr()) })
        else {
            return;
        };
        // SAFETY: `SetProcessDpiAwarenessContext` in `user32.dll` has the exact Win32 ABI
        // `extern "system" fn(DPI_AWARENESS_CONTEXT) -> BOOL`.
        let func = unsafe {
            std::mem::transmute::<
                unsafe extern "system" fn() -> isize,
                SetProcessDpiAwarenessContextFn,
            >(raw)
        };
        // SAFETY: `-4` is `DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2`. Returning `0` simply means
        // the host process already locked a DPI mode (e.g. manifest), which is safe to ignore while
        // `ThreadDpiScope` continues to guard the calling thread.
        let _ = unsafe { func(DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2) };
    });
}

/// Stack-lexical guard that switches the calling thread to `DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2`
/// and restores the previous context on drop so both Win32 sizing calls and Vulkan ICD `GetClientRect`
/// queries inside `vkGetPhysicalDeviceSurfaceCapabilitiesKHR`/`vkCreateSwapchainKHR` observe 1:1
/// physical pixels even when the host executable lacks a DPI-awareness manifest.
pub(crate) struct ThreadDpiScope {
    func: Option<SetThreadDpiAwarenessContextFn>,
    prev: DpiAwarenessContext,
    _not_send_or_sync: PhantomData<*const ()>,
}

impl ThreadDpiScope {
    pub(crate) fn enter_per_monitor_v2() -> Self {
        ensure_process_dpi_awareness();
        let func = resolve_set_thread_dpi_fn();
        let prev = match func {
            Some(f) => {
                // SAFETY: `f` is `user32!SetThreadDpiAwarenessContext` and `-4` is the documented
                // `DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2` pseudo-handle.
                unsafe { f(DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2) }
            }
            None => 0,
        };
        Self {
            func,
            prev,
            _not_send_or_sync: PhantomData,
        }
    }
}

impl Drop for ThreadDpiScope {
    fn drop(&mut self) {
        if let Some(f) = self.func
            && self.prev != 0
        {
            // SAFETY: `self.prev` was returned by `SetThreadDpiAwarenessContext` on this thread.
            let _ = unsafe { f(self.prev) };
        }
    }
}

fn current_hinstance() -> Res<Hinstance> {
    // SAFETY: Passing NULL to `GetModuleHandleW` returns the current executable's `HMODULE`.
    let hinstance = unsafe { GetModuleHandleW(ptr::null()) };
    if hinstance == 0 {
        return Err(vk_err(
            "GetModuleHandleW",
            vk::Result::ERROR_INITIALIZATION_FAILED,
        ));
    }
    Ok(hinstance)
}

fn ensure_window_class(hinstance: Hinstance, class_name: &[u16]) -> Res<()> {
    static CLASS_REGISTERED: OnceLock<Result<(), u32>> = OnceLock::new();
    let res = *CLASS_REGISTERED.get_or_init(|| {
        let cb_size = u32::try_from(std::mem::size_of::<WndClassExW>()).unwrap_or(0);
        let wc = WndClassExW {
            cb_size,
            style: CS_OWNDC,
            lpfn_wnd_proc: Some(headless_wnd_proc),
            cb_cls_extra: 0,
            cb_wnd_extra: 0,
            h_instance: hinstance,
            h_icon: 0,
            h_cursor: 0,
            hbr_background: 0,
            lpsz_menu_name: ptr::null(),
            lpsz_class_name: class_name.as_ptr(),
            h_icon_sm: 0,
        };
        // SAFETY: `wc` is fully initialized with `cb_size == size_of::<WndClassExW>()` and
        // `class_name` is a NUL-terminated UTF-16 slice live across `RegisterClassExW`.
        let atom = unsafe { RegisterClassExW(&raw const wc) };
        if atom != 0 {
            return Ok(());
        }
        // SAFETY: `GetLastError` reads thread-local Win32 error state without preconditions.
        let err = unsafe { GetLastError() };
        if err == ERROR_CLASS_ALREADY_EXISTS {
            Ok(())
        } else {
            Err(err)
        }
    });
    res.map_err(|_| vk_err("RegisterClassExW", vk::Result::ERROR_INITIALIZATION_FAILED))
}

/// Thread-affine (`!Send + !Sync`) hidden borderless Win32 window backing `VK_KHR_win32_surface`.
///
/// Intentionally does not implement `Drop`: `VkContextHandles::destroy_after_idle` destroys
/// `VkSurfaceKHR` strictly before calling [`Self::destroy`], while `abandon_in_flight` leaves
/// both handles untouched when GPU/WSI work may still be pending.
#[derive(Debug)]
pub(crate) struct Win32HiddenWindow {
    hinstance: Hinstance,
    hwnd: Hwnd,
    _not_send_or_sync: PhantomData<*const ()>,
}

impl Win32HiddenWindow {
    pub(crate) fn create() -> Res<Self> {
        let (init_w, init_h) =
            validate_win32_window_extent(INITIAL_WINDOW_DIM, INITIAL_WINDOW_DIM, u32::MAX)?;
        let hinstance = current_hinstance()?;
        let class_name = wide_nul("VibeRdenHeadlessSurfaceClass");
        let title = wide_nul("VibeRden Headless");
        ensure_window_class(hinstance, &class_name)?;
        // SAFETY: `class_name` and `title` are NUL-terminated UTF-16, the window class was
        // registered on `hinstance`, and `WS_POPUP` without `WS_VISIBLE` stays hidden.
        let hwnd = unsafe {
            CreateWindowExW(
                WS_EX_TOOLWINDOW | WS_EX_NOACTIVATE,
                class_name.as_ptr(),
                title.as_ptr(),
                WS_POPUP,
                0,
                0,
                init_w,
                init_h,
                0,
                0,
                hinstance,
                ptr::null_mut(),
            )
        };
        if hwnd == 0 {
            return Err(vk_err(
                "CreateWindowExW",
                vk::Result::ERROR_INITIALIZATION_FAILED,
            ));
        }
        Ok(Self {
            hinstance,
            hwnd,
            _not_send_or_sync: PhantomData,
        })
    }

    pub(crate) fn create_vk_surface(
        &self,
        entry: &ash::Entry,
        instance: &ash::Instance,
    ) -> Res<vk::SurfaceKHR> {
        let loader = ash::khr::win32_surface::Instance::new(entry, instance);
        let info = vk::Win32SurfaceCreateInfoKHR::default()
            .hinstance(self.hinstance)
            .hwnd(self.hwnd);
        // SAFETY: `VK_KHR_surface` and `VK_KHR_win32_surface` are enabled on `instance`, and
        // `self.hinstance` / `self.hwnd` are live handles destroyed strictly after `vkDestroySurfaceKHR`.
        unsafe { loader.create_win32_surface(&info, None) }
            .map_err(|e| vk_err("vkCreateWin32SurfaceKHR", e))
    }

    pub(crate) fn resize(&self, width: u32, height: u32, max_dim: u32) -> Res<()> {
        let (w, h) = validate_win32_window_extent(width, height, max_dim)?;
        let flags = SWP_NOMOVE | SWP_NOZORDER | SWP_NOREDRAW | SWP_NOACTIVATE | SWP_NOSENDCHANGING;
        // SAFETY: `self.hwnd` is a live hidden window owned by the calling thread (`!Send`).
        let ok = unsafe { SetWindowPos(self.hwnd, 0, 0, 0, w, h, flags) };
        if ok == 0 {
            return Err(vk_err("SetWindowPos", vk::Result::ERROR_SURFACE_LOST_KHR));
        }
        Ok(())
    }

    #[cfg(test)]
    pub(crate) const fn hwnd(&self) -> Hwnd {
        self.hwnd
    }

    pub(crate) fn destroy(self) {
        if self.hwnd != 0 {
            // SAFETY: Caller already destroyed `VkSurfaceKHR` on the owning thread (`!Send`).
            let _ = unsafe { DestroyWindow(self.hwnd) };
        }
    }
}

fn query_window_hinstance(hwnd: Hwnd) -> isize {
    #[cfg(target_pointer_width = "64")]
    {
        // SAFETY: `hwnd` already passed `IsWindow`; `GWLP_HINSTANCE` reads its module handle.
        unsafe { GetWindowLongPtrW(hwnd, GWLP_HINSTANCE) }
    }
    #[cfg(not(target_pointer_width = "64"))]
    {
        // SAFETY: `hwnd` already passed `IsWindow`; `GWLP_HINSTANCE` reads its module handle.
        let raw = unsafe { GetWindowLongW(hwnd, GWLP_HINSTANCE) };
        isize::try_from(raw).unwrap_or(0)
    }
}

/// Validates that an externally owned Win32 `HWND` is non-null and currently live (`IsWindow`).
pub(crate) fn validate_external_hwnd(hwnd: Hwnd) -> Res<()> {
    if hwnd == 0 {
        return Err(vk_err("IsWindow", vk::Result::ERROR_SURFACE_LOST_KHR));
    }
    // SAFETY: `IsWindow` safely validates any non-zero `HWND` value without undefined behavior.
    let valid = unsafe { IsWindow(hwnd) };
    if valid == 0 {
        return Err(vk_err("IsWindow", vk::Result::ERROR_SURFACE_LOST_KHR));
    }
    Ok(())
}

/// Creates a `VK_KHR_win32_surface` bound to an externally owned Win32 `HWND` without taking
/// ownership of the window (caller destroys `VkSurfaceKHR` without calling `DestroyWindow`).
pub(crate) fn create_vk_surface_for_external_hwnd(
    entry: &ash::Entry,
    instance: &ash::Instance,
    hwnd: Hwnd,
) -> Res<vk::SurfaceKHR> {
    validate_external_hwnd(hwnd)?;
    let _dpi = ThreadDpiScope::enter_per_monitor_v2();
    let raw_hinst = query_window_hinstance(hwnd);
    let hinstance = if raw_hinst != 0 {
        raw_hinst
    } else {
        current_hinstance()?
    };
    let loader = ash::khr::win32_surface::Instance::new(entry, instance);
    let info = vk::Win32SurfaceCreateInfoKHR::default()
        .hinstance(hinstance)
        .hwnd(hwnd);
    // SAFETY: `VK_KHR_surface` and `VK_KHR_win32_surface` are enabled on `instance`, and `hwnd`
    // passed `IsWindow` above; caller destroys `VkSurfaceKHR` before the external window closes.
    unsafe { loader.create_win32_surface(&info, None) }
        .map_err(|e| vk_err("vkCreateWin32SurfaceKHR", e))
}

/// Queries the live client-area pixel dimensions of an externally owned Win32 `HWND` under
/// `DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2`. Returns `(0, 0)` when minimized/hidden and
/// `ERROR_SURFACE_LOST_KHR` if the window handle is invalid or destroyed.
pub(crate) fn query_hwnd_client_extent(hwnd: Hwnd) -> Res<(u32, u32)> {
    let _dpi = ThreadDpiScope::enter_per_monitor_v2();
    validate_external_hwnd(hwnd)?;
    let mut rect = Rect {
        left: 0,
        top: 0,
        right: 0,
        bottom: 0,
    };
    // SAFETY: `hwnd` passed `IsWindow` above and `rect` points to initialized stack memory.
    let ok = unsafe { GetClientRect(hwnd, &raw mut rect) };
    if ok == 0 {
        return Err(vk_err("GetClientRect", vk::Result::ERROR_SURFACE_LOST_KHR));
    }
    let width = u32::try_from(rect.right.saturating_sub(rect.left).max(0)).unwrap_or(0);
    let height = u32::try_from(rect.bottom.saturating_sub(rect.top).max(0)).unwrap_or(0);
    Ok((width, height))
}
