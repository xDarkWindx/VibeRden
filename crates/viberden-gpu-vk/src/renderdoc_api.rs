//! `RenderDoc` in-application API (`unsafe-island`), bound to the library the `RenderDoc` Vulkan
//! layer already loaded into this process. Nothing is loaded or linked here: without the layer
//! (`viberden.ps1 run -Profile renderdoc`) [`RenderDocApi::find`] reports it as missing.

#[cfg(windows)]
pub(crate) use imp::RenderDocApi;

#[cfg(windows)]
mod imp {
    use std::ffi::{c_char, c_int, c_void};
    use std::ptr;

    use ash::vk::{self, Handle};

    /// `eRENDERDOC_API_Version_1_1_2`; any later 1.x keeps this layout.
    const API_VERSION_1_1_2: c_int = 10_102;

    type GetApiFn = unsafe extern "C" fn(c_int, *mut *mut c_void) -> c_int;
    type GetNumCapturesFn = unsafe extern "C" fn() -> u32;
    type GetCaptureFn = unsafe extern "C" fn(u32, *mut c_char, *mut u32, *mut u64) -> u32;
    type StartFn = unsafe extern "C" fn(*mut c_void, *mut c_void);
    type EndFn = unsafe extern "C" fn(*mut c_void, *mut c_void) -> u32;
    type FarProc = Option<unsafe extern "system" fn() -> isize>;

    /// Prefix of `RENDERDOC_API_1_1_2` (`renderdoc_app.h`): a table of function pointers. Entries not
    /// used here keep their place as opaque pointers.
    #[repr(C)]
    struct ApiTable {
        /// `GetAPIVersion` to `GetCaptureFilePathTemplate`.
        unused_head: [*const c_void; 13],
        get_num_captures: Option<GetNumCapturesFn>,
        get_capture: Option<GetCaptureFn>,
        /// `TriggerCapture`, `IsTargetControlConnected`, `LaunchReplayUI`, `SetActiveWindow`.
        unused_mid: [*const c_void; 4],
        start_frame_capture: Option<StartFn>,
        is_frame_capturing: Option<GetNumCapturesFn>,
        end_frame_capture: Option<EndFn>,
    }

    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn GetModuleHandleW(name: *const u16) -> isize;
        fn GetProcAddress(module: isize, name: *const c_char) -> FarProc;
    }

    /// Entry points of the loaded `RenderDoc`.
    #[derive(Clone, Copy)]
    pub(crate) struct RenderDocApi {
        get_num_captures: GetNumCapturesFn,
        get_capture: GetCaptureFn,
        start: StartFn,
        is_capturing: GetNumCapturesFn,
        end: EndFn,
    }

    impl RenderDocApi {
        /// Finds the API of a `RenderDoc` already present in this process.
        pub(crate) fn find() -> Result<Self, String> {
            let name: Vec<u16> = "renderdoc.dll\0".encode_utf16().collect();
            // SAFETY: `name` is NUL-terminated and outlives the call; the module is only looked up.
            let module = unsafe { GetModuleHandleW(name.as_ptr()) };
            if module == 0 {
                return Err(String::from(
                    "RenderDoc is not loaded in this session: start it with the renderdoc profile",
                ));
            }
            // SAFETY: `module` is a live module handle and the name is NUL-terminated.
            let proc = unsafe { GetProcAddress(module, c"RENDERDOC_GetAPI".as_ptr()) }
                .ok_or_else(|| String::from("renderdoc.dll has no RENDERDOC_GetAPI"))?;
            // SAFETY: `RENDERDOC_GetAPI` is documented as `int (*)(RENDERDOC_Version, void **)`, C
            // calling convention; both types are one code pointer wide.
            let get_api = unsafe {
                std::mem::transmute::<unsafe extern "system" fn() -> isize, GetApiFn>(proc)
            };
            let mut table: *mut c_void = ptr::null_mut();
            // SAFETY: `get_api` writes one pointer to `table`, which is valid for the call.
            let ok = unsafe { get_api(API_VERSION_1_1_2, &raw mut table) };
            if ok != 1 || table.is_null() {
                return Err(String::from("this RenderDoc does not offer API 1.1.2"));
            }
            // SAFETY: On success `table` points to a static `RENDERDOC_API_1_1_2` or a later 1.x
            // table, all of which start with the fields of `ApiTable`; it lives as long as the module.
            let table = unsafe { &*table.cast::<ApiTable>() };
            let missing = || String::from("the RenderDoc API table is incomplete");
            Ok(Self {
                get_num_captures: table.get_num_captures.ok_or_else(missing)?,
                get_capture: table.get_capture.ok_or_else(missing)?,
                start: table.start_frame_capture.ok_or_else(missing)?,
                is_capturing: table.is_frame_capturing.ok_or_else(missing)?,
                end: table.end_frame_capture.ok_or_else(missing)?,
            })
        }

        /// `RENDERDOC_DEVICEPOINTER_FROM_VKINSTANCE`: the loader's dispatch table of `instance`. It
        /// names the device to capture, since the 2D and compute engines have devices of their own.
        fn device_pointer(instance: &ash::Instance) -> *mut c_void {
            let handle: vk::Instance = instance.handle();
            let raw = ptr::with_exposed_provenance::<*mut c_void>(
                usize::try_from(handle.as_raw()).unwrap_or(0),
            );
            if raw.is_null() {
                return ptr::null_mut();
            }
            // SAFETY: A live `VkInstance` is a dispatchable handle: it points to an object whose first
            // field is the loader's dispatch pointer.
            unsafe { raw.read() }
        }

        /// Starts recording the device of `instance`.
        pub(crate) fn start(self, instance: &ash::Instance) -> Result<(), String> {
            // SAFETY: The device pointer belongs to a live instance; a null window matches any.
            unsafe { (self.start)(Self::device_pointer(instance), ptr::null_mut()) };
            // SAFETY: Takes no arguments.
            if unsafe { (self.is_capturing)() } == 1 {
                Ok(())
            } else {
                Err(String::from("RenderDoc did not start the capture"))
            }
        }

        /// Stops recording and returns the path of the file written.
        pub(crate) fn end(self, instance: &ash::Instance) -> Result<String, String> {
            // SAFETY: Same device and window as `start`.
            if unsafe { (self.end)(Self::device_pointer(instance), ptr::null_mut()) } != 1 {
                return Err(String::from("RenderDoc could not write the capture"));
            }
            // SAFETY: Takes no arguments.
            let count = unsafe { (self.get_num_captures)() };
            let index = count
                .checked_sub(1)
                .ok_or_else(|| String::from("RenderDoc reports no capture"))?;
            let mut len = 0_u32;
            // SAFETY: A null filename asks only for the length, written to `len`.
            let known = unsafe {
                (self.get_capture)(index, ptr::null_mut(), &raw mut len, ptr::null_mut())
            };
            let size = usize::try_from(len).unwrap_or(0);
            if known != 1 || size == 0 {
                return Err(String::from("RenderDoc reports no path for the capture"));
            }
            let mut path = vec![0_u8; size];
            // SAFETY: `path` has the `len` bytes the previous call asked for, terminator included.
            let filled = unsafe {
                (self.get_capture)(
                    index,
                    path.as_mut_ptr().cast::<c_char>(),
                    &raw mut len,
                    ptr::null_mut(),
                )
            };
            if filled != 1 {
                return Err(String::from("RenderDoc reports no path for the capture"));
            }
            path.truncate(path.iter().position(|&b| b == 0).unwrap_or(path.len()));
            Ok(String::from_utf8_lossy(&path).into_owned())
        }
    }
}

/// Outside Windows the capture is reported as unsupported.
#[cfg(not(windows))]
#[derive(Clone, Copy)]
pub(crate) struct RenderDocApi;

#[cfg(not(windows))]
impl RenderDocApi {
    pub(crate) fn find() -> Result<Self, String> {
        Err(String::from("RenderDoc capture is only wired on Windows"))
    }

    #[expect(clippy::unused_self, reason = "same signature as the Windows API")]
    pub(crate) fn start(self, _instance: &ash::Instance) -> Result<(), String> {
        Self::find().map(|_| ())
    }

    #[expect(clippy::unused_self, reason = "same signature as the Windows API")]
    pub(crate) fn end(self, _instance: &ash::Instance) -> Result<String, String> {
        Self::find().map(|_| String::new())
    }
}
