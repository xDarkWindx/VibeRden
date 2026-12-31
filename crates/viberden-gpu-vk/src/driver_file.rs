//! Opens a Vulkan driver of the player's from a file, on Android.
//!
//! The driver of a phone comes with its system, is often old, and cannot be replaced. One in a file
//! is opened as the system opens its own, through the hardware interface of Android
//! (`hardware/hwvulkan.h`). That leaves out the loader of the system and what it adds: there are
//! no layers, and no `VK_KHR_swapchain`.

use std::ffi::{CStr, CString, c_char, c_int, c_void};
use std::os::unix::ffi::OsStrExt;
use std::path::{Path, PathBuf};
use std::ptr;
use std::sync::OnceLock;

use ash::vk;

use crate::VkBackendError as E;

static FILE: OnceLock<PathBuf> = OnceLock::new();

/// Has this process use the Vulkan driver in `file`. Only the first call counts, and only before
/// the first use of the GPU.
pub fn set_driver_file(file: &Path) {
    let _ = FILE.set(file.to_path_buf());
}

/// The driver that [`set_driver_file`] named.
#[must_use]
pub fn driver_file() -> Option<&'static Path> {
    FILE.get().map(PathBuf::as_path)
}

/// Whether the driver that [`set_driver_file`] named opens. If none was named, there is nothing to
/// complain about.
pub fn check_driver_file() -> Result<(), E> {
    if driver_file().is_some() {
        let _ = crate::context::load_vulkan_entry()?;
    }
    Ok(())
}

#[repr(C)]
struct HwModule {
    tag: u32,
    module_api_version: u16,
    hal_api_version: u16,
    id: *const c_char,
    name: *const c_char,
    author: *const c_char,
    methods: *const HwModuleMethods,
    dso: *mut c_void,
    reserved: [u64; 25],
}

#[repr(C)]
struct HwModuleMethods {
    open: Option<
        unsafe extern "C" fn(*const HwModule, *const c_char, *mut *const VulkanDevice) -> c_int,
    >,
}

#[repr(C)]
struct HwDevice {
    tag: u32,
    version: u32,
    module: *const HwModule,
    reserved: [u64; 12],
    close: Option<unsafe extern "C" fn(*const VulkanDevice) -> c_int>,
}

/// `hwvulkan_device_t`.
#[repr(C)]
struct VulkanDevice {
    common: HwDevice,
    enumerate_instance_extension_properties: Option<vk::PFN_vkEnumerateInstanceExtensionProperties>,
    create_instance: Option<vk::PFN_vkCreateInstance>,
    get_instance_proc_addr: Option<vk::PFN_vkGetInstanceProcAddr>,
}

/// `HARDWARE_MODULE_TAG`, the letters `HWMT`.
const MODULE_TAG: u32 = 0x4857_4D54;

const RTLD_NOW: c_int = 2;

unsafe extern "C" {
    fn dlopen(file: *const c_char, flags: c_int) -> *mut c_void;
    fn dlsym(library: *mut c_void, symbol: *const c_char) -> *mut c_void;
    fn dlerror() -> *const c_char;
}

/// Opens the driver in `file` for the rest of the process.
pub(crate) fn load(file: &Path) -> Result<ash::Entry, E> {
    let failed = |reason: String| E::DriverFile {
        file: file.display().to_string(),
        reason,
    };
    let path = CString::new(file.as_os_str().as_bytes())
        .map_err(|_| failed(String::from("its name has a zero byte")))?;
    // SAFETY: A terminated path. The initializers that run are those of a driver that the player
    // chose, as with the one of the system. It is never closed, so its code stays.
    let library = unsafe { dlopen(path.as_ptr(), RTLD_NOW) };
    if library.is_null() {
        // SAFETY: Takes no arguments.
        let reason = unsafe { dlerror() };
        if reason.is_null() {
            return Err(failed(String::from("it does not open")));
        }
        // SAFETY: A terminated string of this thread, valid until the next `dl` call.
        let reason = unsafe { CStr::from_ptr(reason) };
        return Err(failed(reason.to_string_lossy().into_owned()));
    }
    // SAFETY: A live library and a terminated name.
    let module = unsafe { dlsym(library, c"HMI".as_ptr()) }.cast::<HwModule>();
    // SAFETY: Null, or the module that every hardware library of Android exports by this name. It
    // is in the data of the library, which stays open.
    let module = unsafe { module.as_ref() }
        .filter(|module| module.tag == MODULE_TAG && !module.methods.is_null())
        .ok_or_else(|| failed(String::from("it is no hardware module of Android")))?;
    // SAFETY: Not null, and in the data of the library as well.
    let open = unsafe { &*module.methods }
        .open
        .ok_or_else(|| failed(String::from("its module does not open")))?;
    let mut device = ptr::null();
    // SAFETY: The function of this module, with the name that a Vulkan module has for its device.
    let result = unsafe { open(module, c"vk0".as_ptr(), &raw mut device) };
    // SAFETY: Null, or the device that the module opened, which is never closed.
    let device = unsafe { device.as_ref() }
        .filter(|_| result == 0)
        .ok_or_else(|| failed(format!("its module refused to open: {result}")))?;
    let get_instance_proc_addr = device
        .get_instance_proc_addr
        .ok_or_else(|| failed(String::from("it has no vkGetInstanceProcAddr")))?;
    let functions = ash::StaticFn {
        get_instance_proc_addr,
    };
    // SAFETY: The function of a driver that stays open, which finds the global ones as any does.
    Ok(unsafe { ash::Entry::from_static_fn(functions) })
}
