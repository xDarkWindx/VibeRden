//! Vulkan 1.3+ headless instance/device context (`unsafe-island`, `docs/architecture.md` §8.2, §8.4).
//!
//! Owns `ash::Entry`, `VkInstance`, optional `VK_EXT_debug_utils` messenger, headless surface,
//! physical/logical device, graphics queue, command pool/buffer, and timeline semaphore.
//! No `ash::vk::*` types leak into `pub` items.

use std::ffi::c_char;
use std::fmt;
use std::marker::PhantomData;
use std::num::NonZeroU64;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, OnceLock, PoisonError};

use ash::vk;

use crate::cmd_ops::{WaitOutcome, classify_wait_result};
#[cfg(not(windows))]
use crate::context_probe::EXT_WIN32_SURFACE;
#[cfg(windows)]
use crate::context_probe::select_external_win32_surface_kind;
use crate::context_probe::{
    EXT_GET_SURFACE_CAPS2, EXT_LAYER_SETTINGS, EXT_SURFACE_MAINTENANCE1,
    EXT_SWAPCHAIN_MAINTENANCE1, InstanceAvail, ValidationSinkInner, append_unique_ext,
    build_device_facts, check_instance_api_version, check_validation_report, cstr_str,
    debug_messenger_info, device_name_matches_filter, has_name,
    has_surface_maintenance1_instance_exts, has_swapchain_maintenance1_device_ext,
    is_graphics_queue_family, merge_layer_extensions, normalize_device_name_filter,
    physical_device_rank, select_headless_surface_kind, select_physical_device,
    swapchain_maintenance1_feature_ready, to_cstrings, verify_instance_reqs, vk_err,
};
use crate::maxwell_3d_state::ListRestart;
#[cfg(windows)]
use crate::win32_headless::{
    ThreadDpiScope, Win32HiddenWindow, create_vk_surface_for_external_hwnd, validate_external_hwnd,
};
use crate::{
    DeviceFacts, DevicePolicy, DeviceType, QuirkLogEntry, VkBackendError as E, VkExtensionRequests,
    VulkanApiVersion,
};

pub use crate::context_probe::{HeadlessSurfaceKind, ValidationReport, VkHeadlessConfig};

type Res<T> = Result<T, E>;
type QueriedCandidate = ((vk::PhysicalDevice, u32, bool), DeviceFacts, Vec<String>);

const fn destroyed_err() -> E {
    vk_err("context_destroyed", vk::Result::ERROR_DEVICE_LOST)
}

pub(crate) fn load_vulkan_entry() -> Result<ash::Entry, E> {
    static VULKAN_ENTRY: OnceLock<ash::Entry> = OnceLock::new();
    if let Some(entry) = VULKAN_ENTRY.get() {
        return Ok(entry.clone());
    }
    #[cfg(target_os = "android")]
    if let Some(file) = crate::driver_file::driver_file() {
        let loaded = crate::driver_file::load(file)?;
        return Ok(VULKAN_ENTRY.get_or_init(|| loaded).clone());
    }
    // SAFETY: Loading the Vulkan ICD loader has no Rust aliasing preconditions; retaining the
    // library handle for the process lifetime prevents `dlclose` from unmapping loader/ICD code
    // while an abandoned `StillInFlight` Vulkan instance or device remains live.
    let loaded = unsafe { ash::Entry::load() }
        .map_err(|_| vk_err("Entry::load", vk::Result::ERROR_INITIALIZATION_FAILED))?;
    Ok(VULKAN_ENTRY.get_or_init(|| loaded).clone())
}

/// Stack-lexical DPI awareness guard held across Win32 WSI sizing, capability queries, and
/// swapchain creation (no-op when not backed by `Win32HiddenWindow`).
pub(crate) struct SurfaceDpiScope {
    #[cfg(windows)]
    _inner: Option<ThreadDpiScope>,
}

pub(crate) struct VkContextHandles {
    entry: ash::Entry,
    pub(crate) instance: ash::Instance,
    debug_utils: Option<(ash::ext::debug_utils::Instance, vk::DebugUtilsMessengerEXT)>,
    pub(crate) surface_loader: ash::khr::surface::Instance,
    pub(crate) surface: vk::SurfaceKHR,
    #[cfg(windows)]
    win32_window: Option<Win32HiddenWindow>,
    #[cfg(windows)]
    use_win32_dpi_scope: bool,
    pub(crate) physical_device: vk::PhysicalDevice,
    pub(crate) queue_family_index: u32,
    pub(crate) memory_properties: vk::PhysicalDeviceMemoryProperties,
    pub(crate) has_memory_budget: bool,
    /// What the player left of the card (`vram_limit`), and how often it was not enough.
    vram_limit: Option<NonZeroU64>,
    vram_refusals: AtomicU64,
    device: Option<Arc<ash::Device>>,
    pub(crate) depth_bias_control: Option<ash::ext::depth_bias_control::Device>,
    pub(crate) transform_feedback: Option<ash::ext::transform_feedback::Device>,
    pub(crate) mesh_shader: Option<ash::ext::mesh_shader::Device>,
    pub(crate) conditional_rendering: Option<ash::ext::conditional_rendering::Device>,
    pub(crate) buffer_marker: Option<ash::amd::buffer_marker::Device>,
    pub(crate) device_fault: Option<ash::ext::device_fault::Device>,
    pub(crate) push_descriptor: Option<ash::khr::push_descriptor::Device>,
    pub(crate) max_push_descriptors: u32,
    pub(crate) has_draw_indirect_count: bool,
    pub(crate) queue: vk::Queue,
    pub(crate) side_queue: Option<vk::Queue>,
    pub(crate) command_pool: vk::CommandPool,
    pub(crate) command_buffer: vk::CommandBuffer,
    pub(crate) timeline_semaphore: vk::Semaphore,
    pub(crate) memory_pool: Arc<Mutex<crate::resources::VkMemoryPool>>,
}

impl VkContextHandles {
    pub(crate) fn device(&self) -> Res<&Arc<ash::Device>> {
        self.device.as_ref().ok_or_else(destroyed_err)
    }

    /// Bytes of the `DEVICE_LOCAL` heaps, as many as the player left of them.
    pub(crate) fn device_local_bytes(&self) -> u64 {
        within_limit(
            sum_device_local_vram_bytes(&self.memory_properties),
            self.vram_limit,
        )
    }

    /// What this process uses of the `DEVICE_LOCAL` heaps, and what it may still take. `None`
    /// from a device that does not tell.
    pub(crate) fn vram_usage(&self) -> Option<crate::VramUsageSnapshot> {
        if !self.has_memory_budget {
            return None;
        }
        let mut budget = vk::PhysicalDeviceMemoryBudgetPropertiesEXT::default();
        let mut props2 = vk::PhysicalDeviceMemoryProperties2::default().push_next(&mut budget);
        // SAFETY: `self.instance` and `self.physical_device` are live Vulkan 1.3 handles,
        // `VK_EXT_memory_budget` is enabled on this device, and `budget` outlives the call.
        unsafe {
            self.instance
                .get_physical_device_memory_properties2(self.physical_device, &mut props2);
        }
        let props = props2.memory_properties;
        let mut usage = sum_device_local_vram_budget(&props, &budget);
        let left = within_limit(u64::MAX, self.vram_limit).saturating_sub(usage.used_bytes);
        usage.free_bytes = usage.free_bytes.min(left);
        usage.refusals = self.vram_refusals.load(Ordering::Relaxed);
        Some(usage)
    }

    /// `vkAllocateMemory`, which a card of the size that the player set would refuse as well.
    pub(crate) fn allocate_memory(
        &self,
        dev: &ash::Device,
        info: &vk::MemoryAllocateInfo<'_>,
    ) -> Result<vk::DeviceMemory, vk::Result> {
        if self.vram_limit.is_some()
            && is_device_local(&self.memory_properties, info.memory_type_index)
            && (self.vram_usage()).is_some_and(|usage| info.allocation_size > usage.free_bytes)
        {
            self.vram_refusals.fetch_add(1, Ordering::Relaxed);
            return Err(vk::Result::ERROR_OUT_OF_DEVICE_MEMORY);
        }
        // SAFETY: `dev` is the live device of `self`, and the callers fill `info` with a size above
        // zero and a memory type of `self.memory_properties`.
        unsafe { dev.allocate_memory(info, None) }
    }

    /// Enters `DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2` on Windows when backed by a hidden
    /// `Win32HiddenWindow` so Win32 sizing calls and Vulkan ICD `GetClientRect` queries observe
    /// exact 1:1 physical pixels.
    #[cfg_attr(
        not(windows),
        expect(
            clippy::unused_self,
            reason = "Windows checks self.win32_window to scope Per-Monitor-V2 DPI awareness"
        )
    )]
    pub(crate) fn enter_surface_dpi_scope(&self) -> SurfaceDpiScope {
        #[cfg(windows)]
        {
            SurfaceDpiScope {
                _inner: self
                    .use_win32_dpi_scope
                    .then(ThreadDpiScope::enter_per_monitor_v2),
            }
        }
        #[cfg(not(windows))]
        {
            SurfaceDpiScope {}
        }
    }

    /// Resizes the backing hidden Win32 `HWND` when running over `VK_KHR_win32_surface` so the
    /// subsequent `vkGetPhysicalDeviceSurfaceCapabilitiesKHR` reports exact `(width, height)`.
    #[cfg_attr(
        not(windows),
        expect(
            clippy::unused_self,
            clippy::unnecessary_wraps,
            reason = "Windows resize mutates self.win32_window and returns Win32/bounds errors"
        )
    )]
    pub(crate) fn prepare_surface_extent(&self, width: u32, height: u32, max_dim: u32) -> Res<()> {
        #[cfg(windows)]
        if let Some(win) = self.win32_window.as_ref() {
            win.resize(width, height, max_dim)?;
        }
        #[cfg(not(windows))]
        let _ = (width, height, max_dim);
        Ok(())
    }

    fn destroy_debug_messenger(&mut self) {
        if let Some((loader, messenger)) = self.debug_utils.take() {
            // SAFETY: `messenger` belongs to `self.instance`; `vkDestroyDebugUtilsMessengerEXT`
            // requires only host synchronization and unregisters the `validation_sink` callback
            // pointer before `validation_sink` can drop (on normal teardown and `StillInFlight`).
            unsafe { loader.destroy_debug_utils_messenger(messenger, None) };
        }
    }

    fn destroy_after_idle(mut self) {
        if let Some(dev) = self.device.take() {
            if self.timeline_semaphore != vk::Semaphore::null() {
                // SAFETY: Device is idle (or lost) and `timeline_semaphore` belongs to `dev`.
                unsafe { dev.destroy_semaphore(self.timeline_semaphore, None) };
            }
            if self.command_pool != vk::CommandPool::null() {
                // SAFETY: Device is idle (or lost); destroying `command_pool` frees `command_buffer`.
                unsafe { dev.destroy_command_pool(self.command_pool, None) };
            }
            self.memory_pool
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
                .destroy_all(&dev);
            // SAFETY: All child handles created on `dev` have been destroyed and device is idle (or lost).
            unsafe { dev.destroy_device(None) };
        }
        if self.surface != vk::SurfaceKHR::null() {
            // SAFETY: Device is destroyed and `surface` belongs to `self.instance`.
            unsafe { self.surface_loader.destroy_surface(self.surface, None) };
        }
        // Destroy any hidden Win32 HWND strictly after `vkDestroySurfaceKHR` (Vulkan Win32 WSI rule).
        #[cfg(windows)]
        if let Some(win) = self.win32_window.take() {
            win.destroy();
        }
        self.destroy_debug_messenger();
        // SAFETY: All child handles of `self.instance` are destroyed; debug messenger is unregistered.
        unsafe { self.instance.destroy_instance(None) };
    }

    fn abandon_in_flight(mut self) {
        // Unregister the debug messenger so Vulkan cannot call back into a dropped `validation_sink`,
        // while leaving device/surface/HWND/instance untouched because work may still be in flight.
        self.destroy_debug_messenger();
    }

    pub(crate) fn destroy_with_wait(
        self,
        wait_device: impl FnOnce(&ash::Device) -> Result<(), vk::Result>,
    ) -> Result<(), E> {
        let mut device_lost = false;
        if let Some(dev) = self.device.as_deref() {
            match classify_wait_result("vkDeviceWaitIdle", wait_device(dev)) {
                WaitOutcome::Completed => {}
                WaitOutcome::DeviceLost => device_lost = true,
                WaitOutcome::StillInFlight(err) => {
                    self.abandon_in_flight();
                    return Err(err);
                }
            }
        }
        self.destroy_after_idle();
        if device_lost {
            return Err(vk_err("vkDeviceWaitIdle", vk::Result::ERROR_DEVICE_LOST));
        }
        Ok(())
    }
}

struct InitGuard(Option<VkContextHandles>);

impl Drop for InitGuard {
    fn drop(&mut self) {
        if let Some(h) = self.0.take() {
            let _ = h.destroy_with_wait(|dev| {
                // SAFETY: Single-owner init-rollback drain before destroying handles.
                unsafe { dev.device_wait_idle() }
            });
        }
    }
}

#[derive(Clone, Copy)]
enum SurfaceTarget {
    Headless,
    #[cfg(windows)]
    ExternalWin32Hwnd(isize),
}

fn create_surface(
    h: &mut VkContextHandles,
    surface_kind: HeadlessSurfaceKind,
    target: SurfaceTarget,
) -> Res<()> {
    match target {
        #[cfg(windows)]
        SurfaceTarget::ExternalWin32Hwnd(hwnd) => {
            // Do not populate `h.win32_window` so `destroy_after_idle` destroys `VkSurfaceKHR`
            // cleanly and never calls `DestroyWindow` on the externally owned HWND.
            h.use_win32_dpi_scope = true;
            h.surface = create_vk_surface_for_external_hwnd(&h.entry, &h.instance, hwnd)?;
            Ok(())
        }
        SurfaceTarget::Headless => create_headless_surface(h, surface_kind),
    }
}

fn create_headless_surface(h: &mut VkContextHandles, surface_kind: HeadlessSurfaceKind) -> Res<()> {
    match surface_kind {
        HeadlessSurfaceKind::ExtHeadlessSurface => {
            let headless = ash::ext::headless_surface::Instance::new(&h.entry, &h.instance);
            // SAFETY: `VK_KHR_surface` and `VK_EXT_headless_surface` are enabled on `h.instance`.
            h.surface = unsafe {
                headless.create_headless_surface(&vk::HeadlessSurfaceCreateInfoEXT::default(), None)
            }
            .map_err(|e| vk_err("vkCreateHeadlessSurfaceEXT", e))?;
            Ok(())
        }
        HeadlessSurfaceKind::None => Ok(()),
        HeadlessSurfaceKind::Win32HiddenWindow => {
            #[cfg(windows)]
            {
                // Hold Per-Monitor-V2 across both `CreateWindowExW` and `vkCreateWin32SurfaceKHR`
                // so the ICD observes 1:1 physical pixels on high-DPI displays.
                let _dpi = ThreadDpiScope::enter_per_monitor_v2();
                // Store `win32_window` before surface creation so `InitGuard` destroys the HWND
                // cleanly if `vkCreateWin32SurfaceKHR` fails.
                h.use_win32_dpi_scope = true;
                let win = Win32HiddenWindow::create()?;
                let win_ref = h.win32_window.insert(win);
                h.surface = win_ref.create_vk_surface(&h.entry, &h.instance)?;
                Ok(())
            }
            #[cfg(not(windows))]
            {
                Err(E::MissingBaselineFeature(surface_kind.as_str()))
            }
        }
    }
}

fn create_instance_and_surface(
    entry: ash::Entry,
    reqs: &VkExtensionRequests,
    val: bool,
    surface_kind: HeadlessSurfaceKind,
    target: SurfaceTarget,
    sink: &Arc<Mutex<ValidationSinkInner>>,
) -> Res<InitGuard> {
    let l_cs = to_cstrings(&reqs.layers)?;
    let e_cs = to_cstrings(&reqs.instance_extensions)?;
    let l_ptrs: Vec<*const c_char> = l_cs.iter().map(|s| s.as_ptr()).collect();
    let e_ptrs: Vec<*const c_char> = e_cs.iter().map(|s| s.as_ptr()).collect();
    let app = vk::ApplicationInfo::default()
        .application_name(c"VibeRden")
        .engine_name(c"VibeRden")
        .api_version(vk::make_api_version(0, 1, 3, 0));
    let mut dbg = debug_messenger_info(sink);
    let enabled_val_features = [vk::ValidationFeatureEnableEXT::SYNCHRONIZATION_VALIDATION];
    let mut val_features =
        vk::ValidationFeaturesEXT::default().enabled_validation_features(&enabled_val_features);
    let mut info = vk::InstanceCreateInfo::default()
        .application_info(&app)
        .enabled_layer_names(&l_ptrs)
        .enabled_extension_names(&e_ptrs);
    // By default the synchronization checks leave out what shaders read and write.
    let on = vk::TRUE;
    let shader_accesses = [vk::LayerSettingEXT {
        value_count: 1,
        p_values: (&raw const on).cast(),
        ..vk::LayerSettingEXT::default()
            .layer_name(c"VK_LAYER_KHRONOS_validation")
            .setting_name(c"syncval_shader_accesses_heuristic")
            .ty(vk::LayerSettingTypeEXT::BOOL32)
    }];
    let mut layer_settings = vk::LayerSettingsCreateInfoEXT::default().settings(&shader_accesses);
    if val {
        info = info.push_next(&mut dbg).push_next(&mut val_features);
        if has_name(&reqs.instance_extensions, EXT_LAYER_SETTINGS) {
            info = info.push_next(&mut layer_settings);
        }
    }
    // SAFETY: `entry` is loaded; `app`, `l_cs`, `e_cs`, `dbg`, `enabled_val_features`,
    // `val_features`, `on`, `shader_accesses` and `layer_settings` stay alive across
    // `vkCreateInstance`.
    let instance =
        unsafe { entry.create_instance(&info, None) }.map_err(|e| vk_err("vkCreateInstance", e))?;
    let surface_loader = ash::khr::surface::Instance::new(&entry, &instance);
    let mut guard = InitGuard(Some(VkContextHandles {
        entry,
        instance,
        debug_utils: None,
        surface_loader,
        surface: vk::SurfaceKHR::null(),
        #[cfg(windows)]
        win32_window: None,
        #[cfg(windows)]
        use_win32_dpi_scope: false,
        physical_device: vk::PhysicalDevice::null(),
        queue_family_index: 0,
        memory_properties: vk::PhysicalDeviceMemoryProperties::default(),
        has_memory_budget: false,
        vram_limit: None,
        vram_refusals: AtomicU64::new(0),
        device: None,
        depth_bias_control: None,
        transform_feedback: None,
        mesh_shader: None,
        conditional_rendering: None,
        buffer_marker: None,
        device_fault: None,
        push_descriptor: None,
        max_push_descriptors: 0,
        has_draw_indirect_count: false,
        queue: vk::Queue::null(),
        side_queue: None,
        command_pool: vk::CommandPool::null(),
        command_buffer: vk::CommandBuffer::null(),
        timeline_semaphore: vk::Semaphore::null(),
        memory_pool: Arc::new(Mutex::new(crate::resources::VkMemoryPool::default())),
    }));
    let h = guard.0.as_mut().ok_or_else(destroyed_err)?;
    if val {
        let loader = ash::ext::debug_utils::Instance::new(&h.entry, &h.instance);
        // SAFETY: `VK_EXT_debug_utils` is enabled on `h.instance`; `destroy_debug_messenger` always
        // destroys the messenger before `sink` drops (both on normal teardown and `StillInFlight`).
        let msgr = unsafe { loader.create_debug_utils_messenger(&dbg, None) }
            .map_err(|e| vk_err("vkCreateDebugUtilsMessengerEXT", e))?;
        h.debug_utils = Some((loader, msgr));
    }
    create_surface(h, surface_kind, target)?;
    Ok(guard)
}

/// Retries Vulkan enumeration calls up to 4 times on `VK_INCOMPLETE` (`code: 5`), per Vulkan
/// spec when layer/extension counts race concurrently.
fn retry_vk_incomplete<T>(
    op: &'static str,
    mut f: impl FnMut() -> ash::prelude::VkResult<T>,
) -> Res<T> {
    const MAX_ATTEMPTS: usize = 4;
    let mut last_err = vk::Result::INCOMPLETE;
    for _ in 0..MAX_ATTEMPTS {
        match f() {
            Ok(v) => return Ok(v),
            Err(vk::Result::INCOMPLETE) => last_err = vk::Result::INCOMPLETE,
            Err(e) => return Err(vk_err(op, e)),
        }
    }
    Err(vk_err(op, last_err))
}

fn query_physical_device(
    h: &VkContextHandles,
    pdev: vk::PhysicalDevice,
    inst: InstanceAvail,
    inst_maint1: bool,
) -> Res<Option<QueriedCandidate>> {
    // SAFETY: `h.instance` and `pdev` are valid handles from `enumerate_physical_devices`.
    let p10 = unsafe { h.instance.get_physical_device_properties(pdev) };
    if !VulkanApiVersion::from_vk_raw(p10.api_version).meets_baseline_1_3() {
        return Ok(None);
    }
    // SAFETY: `h.instance` and `pdev` are valid handles.
    let qfs = unsafe { h.instance.get_physical_device_queue_family_properties(pdev) };
    let mut found_qfi = None;
    for (idx, qf) in qfs.iter().enumerate() {
        if let Ok(qfi) = u32::try_from(idx)
            && is_graphics_queue_family(qf)
        {
            let shows = h.surface == vk::SurfaceKHR::null() || {
                // SAFETY: `pdev`, `qfi`, and `h.surface` belong to `h.instance`.
                unsafe {
                    h.surface_loader
                        .get_physical_device_surface_support(pdev, qfi, h.surface)
                }
                .map_err(|e| vk_err("vkGetPhysicalDeviceSurfaceSupportKHR", e))?
            };
            if shows {
                found_qfi = Some(qfi);
                break;
            }
        }
    }
    let Some(qfi) = found_qfi else {
        return Ok(None);
    };
    let raw_exts = retry_vk_incomplete("vkEnumerateDeviceExtensionProperties", || {
        // SAFETY: `h.instance` and `pdev` are valid handles.
        unsafe { h.instance.enumerate_device_extension_properties(pdev) }
    })?;
    let exts: Vec<String> = raw_exts
        .iter()
        .map(|e| cstr_str(e.extension_name_as_c_str()))
        .collect();
    let mut drv = vk::PhysicalDeviceDriverProperties::default();
    let mut props2 = vk::PhysicalDeviceProperties2::default().push_next(&mut drv);
    // SAFETY: `pdev` reports Vulkan >= 1.3; chaining `PhysicalDeviceDriverProperties` is valid.
    unsafe {
        h.instance
            .get_physical_device_properties2(pdev, &mut props2);
    }
    let query_maint1 = inst_maint1 && has_swapchain_maintenance1_device_ext(&exts);
    let mut vk12 = vk::PhysicalDeviceVulkan12Features::default();
    let mut vk13 = vk::PhysicalDeviceVulkan13Features::default();
    let mut maint1_feat = vk::PhysicalDeviceSwapchainMaintenance1FeaturesEXT::default();
    let mut features2 = vk::PhysicalDeviceFeatures2::default()
        .push_next(&mut vk12)
        .push_next(&mut vk13);
    if query_maint1 {
        features2 = features2.push_next(&mut maint1_feat);
    }
    // SAFETY: `pdev` reports Vulkan >= 1.3; chained feature structs live across the call.
    unsafe {
        h.instance
            .get_physical_device_features2(pdev, &mut features2);
    }
    let maint1_ready =
        swapchain_maintenance1_feature_ready(query_maint1, maint1_feat.swapchain_maintenance1);
    let facts = build_device_facts(&p10, &drv, &vk12, &vk13, inst, &exts);
    Ok(Some(((pdev, qfi, maint1_ready), facts, exts)))
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct LogicalDeviceFeatureFlags(u64);

impl LogicalDeviceFeatureFlags {
    const INDEPENDENT_BLEND: u64 = 0x01;
    const LARGE_POINTS: u64 = 0x02;
    const DEPTH_BOUNDS: u64 = 0x04;
    const FILL_MODE_NON_SOLID: u64 = 0x08;
    const DEPTH_BIAS_CLAMP: u64 = 0x10;
    const LOGIC_OP: u64 = 0x20;
    const DEPTH_CLAMP: u64 = 0x40;
    const ROBUST_BUFFER_ACCESS2: u64 = 0x80;
    const SHADER_BUFFER_F32_ATOMIC_ADD: u64 = 0x100;
    const SHADER_BUFFER_I64_ATOMICS: u64 = 0x200;
    const FRAGMENT_STORES_AND_ATOMICS: u64 = 0x400;
    const VERTEX_PIPELINE_STORES_AND_ATOMICS: u64 = 0x800;
    const TEXTURE_COMPRESSION_BC: u64 = 0x1000;
    const SAMPLER_ANISOTROPY: u64 = 0x2000;
    const IMAGE_CUBE_ARRAY: u64 = 0x4000;
    const SHADER_IMAGE_GATHER_EXTENDED: u64 = 0x8000;
    const SAMPLER_MIRROR_CLAMP_TO_EDGE: u64 = 0x1_0000;
    const SHADER_VIEWPORT_INDEX_LAYER: u64 = 0x2_0000;
    const SHADER_STORAGE_IMAGE_READ_WITHOUT_FORMAT: u64 = 0x4_0000;
    const SHADER_STORAGE_IMAGE_WRITE_WITHOUT_FORMAT: u64 = 0x8_0000;
    const SHADER_CLIP_DISTANCE: u64 = 0x10_0000;
    const GEOMETRY_SHADER: u64 = 0x20_0000;
    const MULTI_VIEWPORT: u64 = 0x40_0000;
    const TESSELLATION_SHADER: u64 = 0x80_0000;
    const DUAL_SRC_BLEND: u64 = 0x100_0000;
    const SHADER_DEMOTE_TO_HELPER_INVOCATION: u64 = 0x200_0000;
    const SHADER_STORAGE_IMAGE_EXTENDED_FORMATS: u64 = 0x400_0000;
    const BINDLESS_TEXTURE_HEAP: u64 = 0x800_0000;
    const SHADER_FLOAT16: u64 = 0x1000_0000;
    const SHADER_DRAW_PARAMETERS: u64 = 0x2000_0000;
    const DEPTH_BIAS_FORCE_UNORM: u64 = 0x4000_0000;
    const SAMPLER_FILTER_MINMAX: u64 = 0x8000_0000;
    const TRANSFORM_FEEDBACK: u64 = 1 << 32;
    const SUBGROUP_SIZE_CONTROL: u64 = 1 << 33;
    const MESH_SHADER: u64 = 1 << 34;
    const MESH_SUBGROUP_SIZE_32: u64 = 1 << 35;
    const STORAGE_BUFFER_ARRAY_INDEXING: u64 = 1 << 36;
    const OCCLUSION_QUERY_PRECISE: u64 = 1 << 37;
    const LIST_RESTART: u64 = 1 << 38;
    const PATCH_LIST_RESTART: u64 = 1 << 39;
    const CONDITIONAL_RENDERING: u64 = 1 << 40;
    const ALL: Self = Self(u64::MAX);

    const fn contains(self, bit: u64) -> bool {
        (self.0 & bit) != 0
    }

    #[cfg(test)]
    const fn with(self, bit: u64, enabled: bool) -> Self {
        if enabled {
            Self(self.0 | bit)
        } else {
            Self(self.0 & !bit)
        }
    }
}

fn select_enabled_10_features(
    allow_features: LogicalDeviceFeatureFlags,
    supported_10: &vk::PhysicalDeviceFeatures,
) -> (LogicalDeviceFeatureFlags, vk::PhysicalDeviceFeatures) {
    let mut enabled_bits = 0u64;
    let mut en10 = vk::PhysicalDeviceFeatures::default();
    if allow_features.contains(LogicalDeviceFeatureFlags::INDEPENDENT_BLEND)
        && supported_10.independent_blend == vk::TRUE
    {
        enabled_bits |= LogicalDeviceFeatureFlags::INDEPENDENT_BLEND;
        en10 = en10.independent_blend(true);
    }
    if allow_features.contains(LogicalDeviceFeatureFlags::LARGE_POINTS)
        && supported_10.large_points == vk::TRUE
    {
        enabled_bits |= LogicalDeviceFeatureFlags::LARGE_POINTS;
        en10 = en10.large_points(true);
    }
    if allow_features.contains(LogicalDeviceFeatureFlags::DEPTH_BOUNDS)
        && supported_10.depth_bounds == vk::TRUE
    {
        enabled_bits |= LogicalDeviceFeatureFlags::DEPTH_BOUNDS;
        en10 = en10.depth_bounds(true);
    }
    if allow_features.contains(LogicalDeviceFeatureFlags::FILL_MODE_NON_SOLID)
        && supported_10.fill_mode_non_solid == vk::TRUE
    {
        enabled_bits |= LogicalDeviceFeatureFlags::FILL_MODE_NON_SOLID;
        en10 = en10.fill_mode_non_solid(true);
    }
    if allow_features.contains(LogicalDeviceFeatureFlags::DEPTH_BIAS_CLAMP)
        && supported_10.depth_bias_clamp == vk::TRUE
    {
        enabled_bits |= LogicalDeviceFeatureFlags::DEPTH_BIAS_CLAMP;
        en10 = en10.depth_bias_clamp(true);
    }
    if allow_features.contains(LogicalDeviceFeatureFlags::LOGIC_OP)
        && supported_10.logic_op == vk::TRUE
    {
        enabled_bits |= LogicalDeviceFeatureFlags::LOGIC_OP;
        en10 = en10.logic_op(true);
    }
    if allow_features.contains(LogicalDeviceFeatureFlags::DEPTH_CLAMP)
        && supported_10.depth_clamp == vk::TRUE
    {
        enabled_bits |= LogicalDeviceFeatureFlags::DEPTH_CLAMP;
        en10 = en10.depth_clamp(true);
    }
    if allow_features.contains(LogicalDeviceFeatureFlags::OCCLUSION_QUERY_PRECISE)
        && supported_10.occlusion_query_precise == vk::TRUE
    {
        enabled_bits |= LogicalDeviceFeatureFlags::OCCLUSION_QUERY_PRECISE;
        en10 = en10.occlusion_query_precise(true);
    }
    if allow_features.contains(LogicalDeviceFeatureFlags::FRAGMENT_STORES_AND_ATOMICS)
        && supported_10.fragment_stores_and_atomics == vk::TRUE
    {
        enabled_bits |= LogicalDeviceFeatureFlags::FRAGMENT_STORES_AND_ATOMICS;
        en10 = en10.fragment_stores_and_atomics(true);
    }
    if allow_features.contains(LogicalDeviceFeatureFlags::VERTEX_PIPELINE_STORES_AND_ATOMICS)
        && supported_10.vertex_pipeline_stores_and_atomics == vk::TRUE
    {
        enabled_bits |= LogicalDeviceFeatureFlags::VERTEX_PIPELINE_STORES_AND_ATOMICS;
        en10 = en10.vertex_pipeline_stores_and_atomics(true);
    }
    if allow_features.contains(LogicalDeviceFeatureFlags::TEXTURE_COMPRESSION_BC)
        && supported_10.texture_compression_bc == vk::TRUE
    {
        enabled_bits |= LogicalDeviceFeatureFlags::TEXTURE_COMPRESSION_BC;
        en10 = en10.texture_compression_bc(true);
    }
    if allow_features.contains(LogicalDeviceFeatureFlags::DUAL_SRC_BLEND)
        && supported_10.dual_src_blend == vk::TRUE
    {
        enabled_bits |= LogicalDeviceFeatureFlags::DUAL_SRC_BLEND;
        en10 = en10.dual_src_blend(true);
    }
    if allow_features.contains(LogicalDeviceFeatureFlags::SAMPLER_ANISOTROPY)
        && supported_10.sampler_anisotropy == vk::TRUE
    {
        enabled_bits |= LogicalDeviceFeatureFlags::SAMPLER_ANISOTROPY;
        en10 = en10.sampler_anisotropy(true);
    }
    if allow_features.contains(LogicalDeviceFeatureFlags::IMAGE_CUBE_ARRAY)
        && supported_10.image_cube_array == vk::TRUE
    {
        enabled_bits |= LogicalDeviceFeatureFlags::IMAGE_CUBE_ARRAY;
        en10 = en10.image_cube_array(true);
    }
    if allow_features.contains(LogicalDeviceFeatureFlags::SHADER_IMAGE_GATHER_EXTENDED)
        && supported_10.shader_image_gather_extended == vk::TRUE
    {
        enabled_bits |= LogicalDeviceFeatureFlags::SHADER_IMAGE_GATHER_EXTENDED;
        en10 = en10.shader_image_gather_extended(true);
    }
    if allow_features.contains(LogicalDeviceFeatureFlags::SHADER_STORAGE_IMAGE_READ_WITHOUT_FORMAT)
        && supported_10.shader_storage_image_read_without_format == vk::TRUE
    {
        enabled_bits |= LogicalDeviceFeatureFlags::SHADER_STORAGE_IMAGE_READ_WITHOUT_FORMAT;
        en10 = en10.shader_storage_image_read_without_format(true);
    }
    if allow_features.contains(LogicalDeviceFeatureFlags::SHADER_STORAGE_IMAGE_WRITE_WITHOUT_FORMAT)
        && supported_10.shader_storage_image_write_without_format == vk::TRUE
    {
        enabled_bits |= LogicalDeviceFeatureFlags::SHADER_STORAGE_IMAGE_WRITE_WITHOUT_FORMAT;
        en10 = en10.shader_storage_image_write_without_format(true);
    }
    if allow_features.contains(LogicalDeviceFeatureFlags::SHADER_STORAGE_IMAGE_EXTENDED_FORMATS)
        && supported_10.shader_storage_image_extended_formats == vk::TRUE
    {
        enabled_bits |= LogicalDeviceFeatureFlags::SHADER_STORAGE_IMAGE_EXTENDED_FORMATS;
        en10 = en10.shader_storage_image_extended_formats(true);
    }
    if allow_features.contains(LogicalDeviceFeatureFlags::SHADER_CLIP_DISTANCE)
        && supported_10.shader_clip_distance == vk::TRUE
    {
        enabled_bits |= LogicalDeviceFeatureFlags::SHADER_CLIP_DISTANCE;
        en10 = en10.shader_clip_distance(true);
    }
    if allow_features.contains(LogicalDeviceFeatureFlags::GEOMETRY_SHADER)
        && supported_10.geometry_shader == vk::TRUE
    {
        enabled_bits |= LogicalDeviceFeatureFlags::GEOMETRY_SHADER;
        en10 = en10.geometry_shader(true);
    }
    if allow_features.contains(LogicalDeviceFeatureFlags::TESSELLATION_SHADER)
        && supported_10.tessellation_shader == vk::TRUE
    {
        enabled_bits |= LogicalDeviceFeatureFlags::TESSELLATION_SHADER;
        en10 = en10.tessellation_shader(true);
    }
    if allow_features.contains(LogicalDeviceFeatureFlags::MULTI_VIEWPORT)
        && supported_10.multi_viewport == vk::TRUE
    {
        enabled_bits |= LogicalDeviceFeatureFlags::MULTI_VIEWPORT;
        en10 = en10.multi_viewport(true);
    }
    (LogicalDeviceFeatureFlags(enabled_bits), en10)
}

const EXT_ROBUSTNESS2: &str = "VK_EXT_robustness2";
const EXT_SHADER_ATOMIC_FLOAT: &str = "VK_EXT_shader_atomic_float";
const EXT_DEPTH_BIAS_CONTROL: &str = "VK_EXT_depth_bias_control";
const EXT_TRANSFORM_FEEDBACK: &str = "VK_EXT_transform_feedback";
const EXT_MESH_SHADER: &str = "VK_EXT_mesh_shader";
const EXT_LIST_RESTART: &str = "VK_EXT_primitive_topology_list_restart";
const EXT_MEMORY_BUDGET: &str = "VK_EXT_memory_budget";
const EXT_CONDITIONAL_RENDERING: &str = "VK_EXT_conditional_rendering";
const EXT_BUFFER_MARKER: &str = "VK_AMD_buffer_marker";
const EXT_DEVICE_FAULT: &str = "VK_EXT_device_fault";
const EXT_PUSH_DESCRIPTOR: &str = "VK_KHR_push_descriptor";

const fn select_optional_ssbo_atomic_features(
    has_robust2_ext: bool,
    robust2_feat: vk::Bool32,
    robust_10: vk::Bool32,
    has_f32_atomic_ext: bool,
    f32_atomic_feat: vk::Bool32,
    i64_atomic_feat: vk::Bool32,
    allow_features: LogicalDeviceFeatureFlags,
) -> (bool, bool, bool) {
    let en_robust2 = has_robust2_ext
        && robust2_feat == vk::TRUE
        && robust_10 == vk::TRUE
        && allow_features.contains(LogicalDeviceFeatureFlags::ROBUST_BUFFER_ACCESS2);
    let f32_add_ok = has_f32_atomic_ext
        && f32_atomic_feat == vk::TRUE
        && allow_features.contains(LogicalDeviceFeatureFlags::SHADER_BUFFER_F32_ATOMIC_ADD);
    let i64_atom_ok = i64_atomic_feat == vk::TRUE
        && allow_features.contains(LogicalDeviceFeatureFlags::SHADER_BUFFER_I64_ATOMICS);
    (en_robust2, f32_add_ok, i64_atom_ok)
}

const fn select_viewport_index_layer_feature(
    multi_viewport_10: vk::Bool32,
    output_viewport_index_12: vk::Bool32,
    output_layer_12: vk::Bool32,
    allow_features: LogicalDeviceFeatureFlags,
) -> bool {
    // VUID-VkPhysicalDeviceVulkan12Features-shaderOutputViewportIndex-03097 requires multiViewport.
    multi_viewport_10 == vk::TRUE
        && allow_features.contains(LogicalDeviceFeatureFlags::MULTI_VIEWPORT)
        && output_viewport_index_12 == vk::TRUE
        && output_layer_12 == vk::TRUE
        && allow_features.contains(LogicalDeviceFeatureFlags::SHADER_VIEWPORT_INDEX_LAYER)
}

#[expect(
    clippy::struct_excessive_bools,
    reason = "optional Vulkan 1.2/EXT device feature probe result"
)]
#[derive(Debug, Clone, Copy)]
struct ProbedOptionalFeatures {
    robust_buffer_access2: bool,
    shader_buffer_f32_atomic_add: bool,
    shader_buffer_i64_atomics: bool,
    sampler_mirror_clamp_to_edge: bool,
    sampler_filter_minmax: bool,
    shader_viewport_index_layer: bool,
    shader_demote_to_helper_invocation: bool,
    bindless_texture_heap: bool,
    shader_float16: bool,
    shader_draw_parameters: bool,
    depth_bias_force_unorm: bool,
    transform_feedback: bool,
    mesh_shader: bool,
    subgroup_size_control: bool,
    mesh_subgroup_size_32: bool,
    storage_buffer_array_indexing: bool,
    list_restart: bool,
    patch_list_restart: bool,
    conditional_rendering: bool,
    memory_budget: bool,
    buffer_marker: bool,
    device_fault: bool,
    draw_indirect_count: bool,
    global_priority: bool,
    push_descriptor_max: u32,
    max_compute_workgroup_subgroups: u32,
}

/// Whether the device can hold the bindless texture heap: non-uniform sampled image indexing,
/// update-after-bind and partially bound sampled image/sampler bindings, with update-after-bind
/// limits covering every heap descriptor in one stage (`viberden_shader::BINDLESS_HEAP_*`).
fn bindless_texture_heap_supported(
    vk12: &vk::PhysicalDeviceVulkan12Features<'_>,
    props12: &vk::PhysicalDeviceVulkan12Properties<'_>,
) -> bool {
    let images = viberden_shader::BINDLESS_HEAP_TEXTURE_COUNT
        .saturating_mul(u32::try_from(viberden_shader::BINDLESS_HEAP_TARGETS.len()).unwrap_or(0));
    let samplers = viberden_shader::BINDLESS_HEAP_SAMPLER_COUNT;
    vk12.shader_sampled_image_array_non_uniform_indexing == vk::TRUE
        && vk12.descriptor_binding_sampled_image_update_after_bind == vk::TRUE
        && vk12.descriptor_binding_partially_bound == vk::TRUE
        && props12.max_per_stage_descriptor_update_after_bind_sampled_images >= images
        && props12.max_descriptor_set_update_after_bind_sampled_images >= images
        && props12.max_per_stage_descriptor_update_after_bind_samplers >= samplers
        && props12.max_descriptor_set_update_after_bind_samplers >= samplers
        && props12.max_per_stage_update_after_bind_resources >= images.saturating_add(samplers)
}

fn probe_optional_ssbo_atomic_features(
    instance: &ash::Instance,
    pdev: vk::PhysicalDevice,
    robust_10: vk::Bool32,
    multi_viewport_10: vk::Bool32,
    allow_features: LogicalDeviceFeatureFlags,
) -> Res<ProbedOptionalFeatures> {
    let raw_exts = retry_vk_incomplete("vkEnumerateDeviceExtensionProperties", || {
        // SAFETY: `instance` and `pdev` are valid handles from physical device enumeration.
        unsafe { instance.enumerate_device_extension_properties(pdev) }
    })?;
    let has_robust2_ext = raw_exts
        .iter()
        .any(|e| cstr_str(e.extension_name_as_c_str()) == EXT_ROBUSTNESS2);
    let has_f32_atomic_ext = raw_exts
        .iter()
        .any(|e| cstr_str(e.extension_name_as_c_str()) == EXT_SHADER_ATOMIC_FLOAT);
    let has_depth_bias_control_ext = raw_exts
        .iter()
        .any(|e| cstr_str(e.extension_name_as_c_str()) == EXT_DEPTH_BIAS_CONTROL);
    let has_transform_feedback_ext = raw_exts
        .iter()
        .any(|e| cstr_str(e.extension_name_as_c_str()) == EXT_TRANSFORM_FEEDBACK);
    let has_mesh_shader_ext = raw_exts
        .iter()
        .any(|e| cstr_str(e.extension_name_as_c_str()) == EXT_MESH_SHADER);
    let has_list_restart_ext = raw_exts
        .iter()
        .any(|e| cstr_str(e.extension_name_as_c_str()) == EXT_LIST_RESTART);
    let has_memory_budget_ext = raw_exts
        .iter()
        .any(|e| cstr_str(e.extension_name_as_c_str()) == EXT_MEMORY_BUDGET);
    let has_conditional_rendering_ext = raw_exts
        .iter()
        .any(|e| cstr_str(e.extension_name_as_c_str()) == EXT_CONDITIONAL_RENDERING);
    let has_push_descriptor_ext = raw_exts
        .iter()
        .any(|e| cstr_str(e.extension_name_as_c_str()) == EXT_PUSH_DESCRIPTOR);

    let mut vk11 = vk::PhysicalDeviceVulkan11Features::default();
    let mut vk12 = vk::PhysicalDeviceVulkan12Features::default();
    let mut vk13 = vk::PhysicalDeviceVulkan13Features::default();
    let mut robust2 = vk::PhysicalDeviceRobustness2FeaturesEXT::default();
    let mut f32_atomic = vk::PhysicalDeviceShaderAtomicFloatFeaturesEXT::default();
    let mut depth_bias_ctrl = vk::PhysicalDeviceDepthBiasControlFeaturesEXT::default();
    let mut transform_fb = vk::PhysicalDeviceTransformFeedbackFeaturesEXT::default();
    let mut mesh_feat = vk::PhysicalDeviceMeshShaderFeaturesEXT::default();
    let mut restart_feat = vk::PhysicalDevicePrimitiveTopologyListRestartFeaturesEXT::default();
    let mut cond_render_feat = vk::PhysicalDeviceConditionalRenderingFeaturesEXT::default();
    let mut feats2 = vk::PhysicalDeviceFeatures2::default()
        .push_next(&mut vk11)
        .push_next(&mut vk12)
        .push_next(&mut vk13);
    if has_robust2_ext {
        feats2 = feats2.push_next(&mut robust2);
    }
    if has_f32_atomic_ext {
        feats2 = feats2.push_next(&mut f32_atomic);
    }
    if has_depth_bias_control_ext {
        feats2 = feats2.push_next(&mut depth_bias_ctrl);
    }
    if has_transform_feedback_ext {
        feats2 = feats2.push_next(&mut transform_fb);
    }
    if has_mesh_shader_ext {
        feats2 = feats2.push_next(&mut mesh_feat);
    }
    if has_list_restart_ext {
        feats2 = feats2.push_next(&mut restart_feat);
    }
    if has_conditional_rendering_ext {
        feats2 = feats2.push_next(&mut cond_render_feat);
    }
    // SAFETY: `pdev` reports Vulkan >= 1.3; chained feature structs stay alive across the call.
    unsafe { instance.get_physical_device_features2(pdev, &mut feats2) };

    let mirror_clamp_ok = vk12.sampler_mirror_clamp_to_edge == vk::TRUE
        && allow_features.contains(LogicalDeviceFeatureFlags::SAMPLER_MIRROR_CLAMP_TO_EDGE);
    let sampler_filter_minmax_ok = vk12.sampler_filter_minmax == vk::TRUE
        && allow_features.contains(LogicalDeviceFeatureFlags::SAMPLER_FILTER_MINMAX);
    let viewport_index_layer_ok = select_viewport_index_layer_feature(
        multi_viewport_10,
        vk12.shader_output_viewport_index,
        vk12.shader_output_layer,
        allow_features,
    );
    let (en_robust2, f32_add_ok, i64_atom_ok) = select_optional_ssbo_atomic_features(
        has_robust2_ext,
        robust2.robust_buffer_access2,
        robust_10,
        has_f32_atomic_ext,
        f32_atomic.shader_buffer_float32_atomic_add,
        vk12.shader_buffer_int64_atomics,
        allow_features,
    );
    let shader_demote_ok = vk13.shader_demote_to_helper_invocation == vk::TRUE
        && allow_features.contains(LogicalDeviceFeatureFlags::SHADER_DEMOTE_TO_HELPER_INVOCATION);
    let mut props12 = vk::PhysicalDeviceVulkan12Properties::default();
    let mut props_subgroup_ctrl = vk::PhysicalDeviceSubgroupSizeControlProperties::default();
    let mut props_push_desc = vk::PhysicalDevicePushDescriptorPropertiesKHR::default();
    let mut device_props = vk::PhysicalDeviceProperties2::default()
        .push_next(&mut props12)
        .push_next(&mut props_subgroup_ctrl);
    if has_push_descriptor_ext {
        device_props = device_props.push_next(&mut props_push_desc);
    }
    // SAFETY: `pdev` reports Vulkan >= 1.3; `props12`, `props_subgroup_ctrl`, and `props_push_desc` stay alive across the call.
    unsafe { instance.get_physical_device_properties2(pdev, &mut device_props) };
    let bindless_heap_ok = allow_features
        .contains(LogicalDeviceFeatureFlags::BINDLESS_TEXTURE_HEAP)
        && bindless_texture_heap_supported(&vk12, &props12);
    let shader_float16_ok = vk12.shader_float16 == vk::TRUE
        && allow_features.contains(LogicalDeviceFeatureFlags::SHADER_FLOAT16);
    let shader_draw_parameters_ok = vk11.shader_draw_parameters == vk::TRUE
        && allow_features.contains(LogicalDeviceFeatureFlags::SHADER_DRAW_PARAMETERS);
    let depth_bias_force_unorm_ok = has_depth_bias_control_ext
        && depth_bias_ctrl.depth_bias_control == vk::TRUE
        && depth_bias_ctrl.least_representable_value_force_unorm_representation == vk::TRUE
        && allow_features.contains(LogicalDeviceFeatureFlags::DEPTH_BIAS_FORCE_UNORM);
    let transform_feedback_ok = has_transform_feedback_ext
        && transform_fb.transform_feedback == vk::TRUE
        && allow_features.contains(LogicalDeviceFeatureFlags::TRANSFORM_FEEDBACK);
    // Task and mesh are used together: a game that draws with one binds the other to most draws.
    let mesh_shader_ok = has_mesh_shader_ext
        && mesh_feat.task_shader == vk::TRUE
        && mesh_feat.mesh_shader == vk::TRUE
        && allow_features.contains(LogicalDeviceFeatureFlags::MESH_SHADER);
    let storage_buffer_array_indexing_ok = vk12.shader_storage_buffer_array_non_uniform_indexing
        == vk::TRUE
        && allow_features.contains(LogicalDeviceFeatureFlags::STORAGE_BUFFER_ARRAY_INDEXING);
    let subgroup_size_32 = |stages: vk::ShaderStageFlags| {
        vk13.subgroup_size_control == vk::TRUE
            && props_subgroup_ctrl
                .required_subgroup_size_stages
                .contains(stages)
            && props_subgroup_ctrl.min_subgroup_size <= 32
            && props_subgroup_ctrl.max_subgroup_size >= 32
            && props_subgroup_ctrl.max_compute_workgroup_subgroups > 0
    };
    let subgroup_size_control_ok = subgroup_size_32(vk::ShaderStageFlags::COMPUTE)
        && allow_features.contains(LogicalDeviceFeatureFlags::SUBGROUP_SIZE_CONTROL);
    let mesh_subgroup_size_32_ok = mesh_shader_ok
        && subgroup_size_32(vk::ShaderStageFlags::TASK_EXT | vk::ShaderStageFlags::MESH_EXT)
        && allow_features.contains(LogicalDeviceFeatureFlags::MESH_SUBGROUP_SIZE_32);
    let list_restart_ok = restart_feat.primitive_topology_list_restart == vk::TRUE
        && allow_features.contains(LogicalDeviceFeatureFlags::LIST_RESTART);
    let conditional_rendering_ok = has_conditional_rendering_ext
        && cond_render_feat.conditional_rendering == vk::TRUE
        && allow_features.contains(LogicalDeviceFeatureFlags::CONDITIONAL_RENDERING);
    Ok(ProbedOptionalFeatures {
        robust_buffer_access2: en_robust2,
        shader_buffer_f32_atomic_add: f32_add_ok,
        shader_buffer_i64_atomics: i64_atom_ok,
        sampler_mirror_clamp_to_edge: mirror_clamp_ok,
        sampler_filter_minmax: sampler_filter_minmax_ok,
        shader_viewport_index_layer: viewport_index_layer_ok,
        shader_demote_to_helper_invocation: shader_demote_ok,
        bindless_texture_heap: bindless_heap_ok,
        shader_float16: shader_float16_ok,
        shader_draw_parameters: shader_draw_parameters_ok,
        depth_bias_force_unorm: depth_bias_force_unorm_ok,
        transform_feedback: transform_feedback_ok,
        mesh_shader: mesh_shader_ok,
        subgroup_size_control: subgroup_size_control_ok,
        mesh_subgroup_size_32: mesh_subgroup_size_32_ok,
        storage_buffer_array_indexing: storage_buffer_array_indexing_ok,
        list_restart: list_restart_ok,
        patch_list_restart: list_restart_ok
            && restart_feat.primitive_topology_patch_list_restart == vk::TRUE
            && allow_features.contains(LogicalDeviceFeatureFlags::TESSELLATION_SHADER)
            && allow_features.contains(LogicalDeviceFeatureFlags::PATCH_LIST_RESTART),
        conditional_rendering: conditional_rendering_ok,
        memory_budget: has_memory_budget_ext,
        buffer_marker: raw_exts
            .iter()
            .any(|e| cstr_str(e.extension_name_as_c_str()) == EXT_BUFFER_MARKER),
        draw_indirect_count: vk12.draw_indirect_count == vk::TRUE,
        // The extension does not come without its one required feature.
        device_fault: raw_exts
            .iter()
            .any(|e| cstr_str(e.extension_name_as_c_str()) == EXT_DEVICE_FAULT),
        global_priority: raw_exts.iter().any(|e| {
            cstr_str(e.extension_name_as_c_str()) == "VK_KHR_global_priority"
        }),
        push_descriptor_max: if has_push_descriptor_ext {
            props_push_desc.max_push_descriptors
        } else {
            0
        },
        max_compute_workgroup_subgroups: props_subgroup_ctrl.max_compute_workgroup_subgroups,
    })
}

#[expect(
    clippy::too_many_lines,
    reason = "one flat list of the features and extensions the device enables"
)]
fn init_logical_device(
    h: &mut VkContextHandles,
    pdev: vk::PhysicalDevice,
    qfi: u32,
    dev_exts: &[String],
    enable_maint1: bool,
    allow_features: LogicalDeviceFeatureFlags,
) -> Res<(LogicalDeviceFeatureFlags, u32)> {
    // SAFETY: `h.instance` and `pdev` are valid handles from physical device enumeration.
    let supported_10 = unsafe { h.instance.get_physical_device_features(pdev) };
    let opt = probe_optional_ssbo_atomic_features(
        &h.instance,
        pdev,
        supported_10.robust_buffer_access,
        supported_10.multi_viewport,
        allow_features,
    )?;
    let mut final_exts = dev_exts.to_vec();
    if enable_maint1 {
        append_unique_ext(&mut final_exts, EXT_SWAPCHAIN_MAINTENANCE1);
    }
    if opt.robust_buffer_access2 {
        append_unique_ext(&mut final_exts, EXT_ROBUSTNESS2);
    }
    if opt.shader_buffer_f32_atomic_add {
        append_unique_ext(&mut final_exts, EXT_SHADER_ATOMIC_FLOAT);
    }
    if opt.depth_bias_force_unorm {
        append_unique_ext(&mut final_exts, EXT_DEPTH_BIAS_CONTROL);
    }
    if opt.transform_feedback {
        append_unique_ext(&mut final_exts, EXT_TRANSFORM_FEEDBACK);
    }
    if opt.mesh_shader {
        append_unique_ext(&mut final_exts, EXT_MESH_SHADER);
    }
    if opt.list_restart {
        append_unique_ext(&mut final_exts, EXT_LIST_RESTART);
    }
    if opt.conditional_rendering {
        append_unique_ext(&mut final_exts, EXT_CONDITIONAL_RENDERING);
    }
    if opt.memory_budget {
        append_unique_ext(&mut final_exts, EXT_MEMORY_BUDGET);
    }
    if opt.buffer_marker {
        append_unique_ext(&mut final_exts, EXT_BUFFER_MARKER);
    }
    if opt.device_fault {
        append_unique_ext(&mut final_exts, EXT_DEVICE_FAULT);
    }
    if opt.push_descriptor_max > 0 {
        append_unique_ext(&mut final_exts, EXT_PUSH_DESCRIPTOR);
    }
    let use_high_global_priority = if opt.global_priority {
        // SAFETY: `h.instance` and `pdev` are valid Vulkan 1.3 handles; query queue family
        // global priorities to confirm `HIGH` is supported on `qfi`.
        let qf_count = unsafe {
            h.instance
                .get_physical_device_queue_family_properties(pdev)
                .len()
        };
        if let Ok(qfi_usize) = usize::try_from(qfi)
            && qfi_usize < qf_count
        {
            let mut gp_props = vec![vk::QueueFamilyGlobalPriorityPropertiesKHR::default(); qf_count];
            let mut qf_props2: Vec<vk::QueueFamilyProperties2<'_>> = gp_props
                .iter_mut()
                .map(|gp| vk::QueueFamilyProperties2::default().push_next(gp))
                .collect();
            // SAFETY: `qf_props2` and its chained `gp_props` outlive the query call.
            unsafe {
                h.instance
                    .get_physical_device_queue_family_properties2(pdev, &mut qf_props2);
            }
            let gp = &gp_props[qfi_usize];
            let n = usize::try_from(gp.priority_count)
                .unwrap_or(0)
                .min(gp.priorities.len());
            gp.priorities[..n].contains(&vk::QueueGlobalPriorityKHR::HIGH)
        } else {
            false
        }
    } else {
        false
    };
    if use_high_global_priority {
        append_unique_ext(&mut final_exts, "VK_KHR_global_priority");
    }
    h.has_memory_budget = opt.memory_budget;
    h.has_draw_indirect_count = opt.draw_indirect_count;
    let e_cs = to_cstrings(&final_exts)?;
    let e_ptrs: Vec<*const c_char> = e_cs.iter().map(|s| s.as_ptr()).collect();
    // SAFETY: `h.instance` and `pdev` are valid Vulkan 1.3 handles.
    let qfs = unsafe { h.instance.get_physical_device_queue_family_properties(pdev) };
    let side_queue_available = usize::try_from(qfi)
        .ok()
        .and_then(|idx| qfs.get(idx))
        .is_some_and(|qf| qf.queue_count >= 2);
    let prio_two = [1.0_f32, 1.0_f32];
    let prio_one = [1.0_f32];
    let prio: &[f32] = if side_queue_available {
        &prio_two
    } else {
        &prio_one
    };
    let mut global_prio_info = vk::DeviceQueueGlobalPriorityCreateInfoKHR::default()
        .global_priority(vk::QueueGlobalPriorityKHR::HIGH);
    let mut q_info = vk::DeviceQueueCreateInfo::default()
        .queue_family_index(qfi)
        .queue_priorities(prio);
    if use_high_global_priority {
        q_info = q_info.push_next(&mut global_prio_info);
    }
    let (mut enabled_flags, mut en10) = select_enabled_10_features(allow_features, &supported_10);
    if supported_10.robust_buffer_access == vk::TRUE {
        en10 = en10.robust_buffer_access(true);
    }
    if opt.robust_buffer_access2 {
        enabled_flags.0 |= LogicalDeviceFeatureFlags::ROBUST_BUFFER_ACCESS2;
        en10 = en10.robust_buffer_access(true);
    }
    if opt.shader_buffer_f32_atomic_add {
        enabled_flags.0 |= LogicalDeviceFeatureFlags::SHADER_BUFFER_F32_ATOMIC_ADD;
    }
    if opt.shader_buffer_i64_atomics {
        enabled_flags.0 |= LogicalDeviceFeatureFlags::SHADER_BUFFER_I64_ATOMICS;
    }
    if opt.sampler_mirror_clamp_to_edge {
        enabled_flags.0 |= LogicalDeviceFeatureFlags::SAMPLER_MIRROR_CLAMP_TO_EDGE;
    }
    if opt.sampler_filter_minmax {
        enabled_flags.0 |= LogicalDeviceFeatureFlags::SAMPLER_FILTER_MINMAX;
    }
    if opt.shader_viewport_index_layer {
        enabled_flags.0 |= LogicalDeviceFeatureFlags::SHADER_VIEWPORT_INDEX_LAYER;
        en10 = en10.multi_viewport(true);
    }
    if opt.shader_demote_to_helper_invocation {
        enabled_flags.0 |= LogicalDeviceFeatureFlags::SHADER_DEMOTE_TO_HELPER_INVOCATION;
    }
    if opt.bindless_texture_heap {
        enabled_flags.0 |= LogicalDeviceFeatureFlags::BINDLESS_TEXTURE_HEAP;
    }
    if opt.shader_float16 {
        enabled_flags.0 |= LogicalDeviceFeatureFlags::SHADER_FLOAT16;
    }
    if opt.shader_draw_parameters {
        enabled_flags.0 |= LogicalDeviceFeatureFlags::SHADER_DRAW_PARAMETERS;
    }
    if opt.depth_bias_force_unorm {
        enabled_flags.0 |= LogicalDeviceFeatureFlags::DEPTH_BIAS_FORCE_UNORM;
    }
    if opt.transform_feedback {
        enabled_flags.0 |= LogicalDeviceFeatureFlags::TRANSFORM_FEEDBACK;
    }
    if opt.subgroup_size_control {
        enabled_flags.0 |= LogicalDeviceFeatureFlags::SUBGROUP_SIZE_CONTROL;
    }
    if opt.mesh_shader {
        enabled_flags.0 |= LogicalDeviceFeatureFlags::MESH_SHADER;
    }
    if opt.mesh_subgroup_size_32 {
        enabled_flags.0 |= LogicalDeviceFeatureFlags::MESH_SUBGROUP_SIZE_32;
    }
    if opt.list_restart {
        enabled_flags.0 |= LogicalDeviceFeatureFlags::LIST_RESTART;
    }
    if opt.patch_list_restart {
        enabled_flags.0 |= LogicalDeviceFeatureFlags::PATCH_LIST_RESTART;
    }
    if opt.conditional_rendering {
        enabled_flags.0 |= LogicalDeviceFeatureFlags::CONDITIONAL_RENDERING;
    }
    if opt.storage_buffer_array_indexing {
        enabled_flags.0 |= LogicalDeviceFeatureFlags::STORAGE_BUFFER_ARRAY_INDEXING;
    }
    let mut en11 = vk::PhysicalDeviceVulkan11Features::default()
        .shader_draw_parameters(opt.shader_draw_parameters);
    let mut en12 = vk::PhysicalDeviceVulkan12Features::default()
        .timeline_semaphore(true)
        // Every Vulkan 1.2 device has it.
        .host_query_reset(true)
        .draw_indirect_count(opt.draw_indirect_count)
        .shader_float16(opt.shader_float16)
        .shader_buffer_int64_atomics(opt.shader_buffer_i64_atomics)
        .sampler_mirror_clamp_to_edge(opt.sampler_mirror_clamp_to_edge)
        .sampler_filter_minmax(opt.sampler_filter_minmax)
        .shader_output_viewport_index(opt.shader_viewport_index_layer)
        .shader_output_layer(opt.shader_viewport_index_layer)
        .shader_sampled_image_array_non_uniform_indexing(opt.bindless_texture_heap)
        .shader_storage_buffer_array_non_uniform_indexing(opt.storage_buffer_array_indexing)
        .descriptor_binding_sampled_image_update_after_bind(opt.bindless_texture_heap)
        .descriptor_binding_partially_bound(opt.bindless_texture_heap);
    let mut en13 = vk::PhysicalDeviceVulkan13Features::default()
        .dynamic_rendering(true)
        .synchronization2(true)
        .shader_demote_to_helper_invocation(opt.shader_demote_to_helper_invocation)
        .subgroup_size_control(opt.subgroup_size_control || opt.mesh_subgroup_size_32);
    let mut en_maint1 =
        vk::PhysicalDeviceSwapchainMaintenance1FeaturesEXT::default().swapchain_maintenance1(true);
    let mut en_robust2_feat =
        vk::PhysicalDeviceRobustness2FeaturesEXT::default().robust_buffer_access2(true);
    let mut en_f32_atomic_feat = vk::PhysicalDeviceShaderAtomicFloatFeaturesEXT::default()
        .shader_buffer_float32_atomic_add(true);
    let mut en_depth_bias_ctrl_feat = vk::PhysicalDeviceDepthBiasControlFeaturesEXT::default()
        .depth_bias_control(true)
        .least_representable_value_force_unorm_representation(true);
    let mut en_transform_fb_feat =
        vk::PhysicalDeviceTransformFeedbackFeaturesEXT::default().transform_feedback(true);
    let mut en_mesh_feat = vk::PhysicalDeviceMeshShaderFeaturesEXT::default()
        .task_shader(true)
        .mesh_shader(true);
    let mut en_restart_feat = vk::PhysicalDevicePrimitiveTopologyListRestartFeaturesEXT::default()
        .primitive_topology_list_restart(true)
        .primitive_topology_patch_list_restart(opt.patch_list_restart);
    let mut en_cond_render_feat =
        vk::PhysicalDeviceConditionalRenderingFeaturesEXT::default().conditional_rendering(true);
    let mut dev_info = vk::DeviceCreateInfo::default()
        .queue_create_infos(std::slice::from_ref(&q_info))
        .enabled_extension_names(&e_ptrs)
        .enabled_features(&en10)
        .push_next(&mut en11)
        .push_next(&mut en12)
        .push_next(&mut en13);
    if enable_maint1 {
        dev_info = dev_info.push_next(&mut en_maint1);
    }
    if opt.robust_buffer_access2 {
        dev_info = dev_info.push_next(&mut en_robust2_feat);
    }
    if opt.shader_buffer_f32_atomic_add {
        dev_info = dev_info.push_next(&mut en_f32_atomic_feat);
    }
    if opt.depth_bias_force_unorm {
        dev_info = dev_info.push_next(&mut en_depth_bias_ctrl_feat);
    }
    if opt.transform_feedback {
        dev_info = dev_info.push_next(&mut en_transform_fb_feat);
    }
    if opt.mesh_shader {
        dev_info = dev_info.push_next(&mut en_mesh_feat);
    }
    if opt.list_restart {
        dev_info = dev_info.push_next(&mut en_restart_feat);
    }
    if opt.conditional_rendering {
        dev_info = dev_info.push_next(&mut en_cond_render_feat);
    }
    let mut en_fault_feat = vk::PhysicalDeviceFaultFeaturesEXT::default().device_fault(true);
    if opt.device_fault {
        dev_info = dev_info.push_next(&mut en_fault_feat);
    }
    // SAFETY: `pdev` passed 1.3 policy; `e_cs`, `q_info`, `en11`, `en12`, `en13`, and optional feature structs live across the call.
    let device = match unsafe { h.instance.create_device(pdev, &dev_info, None) } {
        Ok(d) => d,
        Err(vk::Result::ERROR_NOT_PERMITTED_KHR) if use_high_global_priority => {
            // Retry cleanly at default queue priority when the host OS refuses elevated
            // global GPU queue priority (e.g. non-privileged user/sandbox).
            let q_info_default = vk::DeviceQueueCreateInfo::default()
                .queue_family_index(qfi)
                .queue_priorities(prio);
            let dev_info_retry = dev_info.queue_create_infos(std::slice::from_ref(&q_info_default));
            // SAFETY: Same lifetime guarantees as above with `q_info_default` live across call.
            unsafe { h.instance.create_device(pdev, &dev_info_retry, None) }
                .map_err(|e| vk_err("vkCreateDevice", e))?
        }
        Err(e) => return Err(vk_err("vkCreateDevice", e)),
    };
    h.depth_bias_control = opt
        .depth_bias_force_unorm
        .then(|| ash::ext::depth_bias_control::Device::new(&h.instance, &device));
    h.transform_feedback = opt
        .transform_feedback
        .then(|| ash::ext::transform_feedback::Device::new(&h.instance, &device));
    h.mesh_shader = opt
        .mesh_shader
        .then(|| ash::ext::mesh_shader::Device::new(&h.instance, &device));
    h.conditional_rendering = opt
        .conditional_rendering
        .then(|| ash::ext::conditional_rendering::Device::new(&h.instance, &device));
    h.buffer_marker = opt
        .buffer_marker
        .then(|| ash::amd::buffer_marker::Device::new(&h.instance, &device));
    h.device_fault = opt
        .device_fault
        .then(|| ash::ext::device_fault::Device::new(&h.instance, &device));
    h.push_descriptor = (opt.push_descriptor_max > 0)
        .then(|| ash::khr::push_descriptor::Device::new(&h.instance, &device));
    h.max_push_descriptors = opt.push_descriptor_max;
    h.physical_device = pdev;
    h.queue_family_index = qfi;
    // SAFETY: `h.instance` and `pdev` are valid handles.
    h.memory_properties = unsafe { h.instance.get_physical_device_memory_properties(pdev) };
    // SAFETY: Queue family `qfi` was created with 1 or 2 queues (`side_queue_available`).
    h.queue = unsafe { device.get_device_queue(qfi, 0) };
    h.side_queue = side_queue_available.then(|| unsafe { device.get_device_queue(qfi, 1) });
    let dev = h.device.insert(Arc::new(device));
    let pool_info = vk::CommandPoolCreateInfo::default()
        .flags(vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER)
        .queue_family_index(qfi);
    // SAFETY: `dev` is valid and `qfi` belongs to `dev`.
    h.command_pool = unsafe { dev.create_command_pool(&pool_info, None) }
        .map_err(|e| vk_err("vkCreateCommandPool", e))?;
    let alloc = vk::CommandBufferAllocateInfo::default()
        .command_pool(h.command_pool)
        .level(vk::CommandBufferLevel::PRIMARY)
        .command_buffer_count(1);
    // SAFETY: `dev` and `h.command_pool` are valid; allocates 1 primary command buffer.
    let bufs = unsafe { dev.allocate_command_buffers(&alloc) }
        .map_err(|e| vk_err("vkAllocateCommandBuffers", e))?;
    h.command_buffer = bufs.first().copied().ok_or_else(|| {
        vk_err(
            "vkAllocateCommandBuffers",
            vk::Result::ERROR_INITIALIZATION_FAILED,
        )
    })?;
    let mut sem_ty = vk::SemaphoreTypeCreateInfo::default()
        .semaphore_type(vk::SemaphoreType::TIMELINE)
        .initial_value(0);
    let sem_info = vk::SemaphoreCreateInfo::default().push_next(&mut sem_ty);
    // SAFETY: `timeline_semaphore` is enabled on `dev` and `sem_ty` lives across the call.
    h.timeline_semaphore = unsafe { dev.create_semaphore(&sem_info, None) }
        .map_err(|e| vk_err("vkCreateSemaphore", e))?;
    Ok((enabled_flags, opt.max_compute_workgroup_subgroups))
}

fn depth_stencil_format_features_supported(features: vk::FormatFeatureFlags) -> bool {
    features.contains(vk::FormatFeatureFlags::DEPTH_STENCIL_ATTACHMENT)
        && features.contains(vk::FormatFeatureFlags::TRANSFER_SRC)
        && features.contains(vk::FormatFeatureFlags::TRANSFER_DST)
}

fn probe_depth_stencil_format_supported(
    instance: &ash::Instance,
    pdev: vk::PhysicalDevice,
    vk_format: vk::Format,
) -> bool {
    // SAFETY: `instance` and `pdev` are live Vulkan handles from physical device enumeration.
    let props = unsafe { instance.get_physical_device_format_properties(pdev, vk_format) };
    depth_stencil_format_features_supported(props.optimal_tiling_features)
}

/// Lightweight summary of a selected Vulkan 1.3 physical device for session logs.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct VkAdapterSummary {
    pub device_name: String,
    pub vendor_id: u32,
    pub driver_id: u32,
    pub driver_version_raw: u32,
    pub driver_info: String,
    pub api_version_major: u32,
    pub api_version_minor: u32,
    pub api_version_patch: u32,
    pub vram_bytes: u64,
}

/// Sums the byte capacity of all `DEVICE_LOCAL` Vulkan memory heaps without overflowing.
#[must_use]
pub(crate) fn sum_device_local_vram_bytes(props: &vk::PhysicalDeviceMemoryProperties) -> u64 {
    let count = usize::try_from(props.memory_heap_count).unwrap_or(0);
    props
        .memory_heaps
        .iter()
        .take(count)
        .filter(|heap| heap.flags.contains(vk::MemoryHeapFlags::DEVICE_LOCAL))
        .fold(0u64, |acc, heap| acc.saturating_add(heap.size))
}

fn within_limit(bytes: u64, limit: Option<NonZeroU64>) -> u64 {
    limit.map_or(bytes, |limit| bytes.min(limit.get()))
}

/// Whether memory of the type `index` is that of the card.
fn is_device_local(props: &vk::PhysicalDeviceMemoryProperties, index: u32) -> bool {
    usize::try_from(index)
        .ok()
        .and_then(|index| props.memory_types_as_slice().get(index))
        .and_then(|memory| {
            let heap = usize::try_from(memory.heap_index).ok()?;
            props.memory_heaps_as_slice().get(heap)
        })
        .is_some_and(|heap| heap.flags.contains(vk::MemoryHeapFlags::DEVICE_LOCAL))
}

/// Sums per-process `DEVICE_LOCAL` VRAM usage and remaining OS budget from
/// `VK_EXT_memory_budget` without overflowing.
#[must_use]
pub(crate) fn sum_device_local_vram_budget(
    props: &vk::PhysicalDeviceMemoryProperties,
    budget: &vk::PhysicalDeviceMemoryBudgetPropertiesEXT<'_>,
) -> crate::VramUsageSnapshot {
    let count = usize::try_from(props.memory_heap_count)
        .unwrap_or(0)
        .min(props.memory_heaps.len());
    let mut used = 0u64;
    let mut total_budget = 0u64;
    for i in 0..count {
        let Some(heap) = props.memory_heaps.get(i) else {
            break;
        };
        if !heap.flags.contains(vk::MemoryHeapFlags::DEVICE_LOCAL) {
            continue;
        }
        let heap_used = budget.heap_usage.get(i).copied().unwrap_or(0);
        let heap_budget = budget.heap_budget.get(i).copied().unwrap_or(0);
        used = used.saturating_add(heap_used);
        total_budget = total_budget.saturating_add(heap_budget);
    }
    crate::VramUsageSnapshot {
        used_bytes: used,
        free_bytes: total_budget.saturating_sub(used),
        refusals: 0,
    }
}

/// Formats driver version metadata using `VkPhysicalDeviceDriverProperties::driver_info` when
/// non-empty, falling back to hex `driver_version_raw`.
#[must_use]
pub(crate) fn format_driver_info(driver_info_raw: &str, driver_version_raw: u32) -> String {
    let trimmed = driver_info_raw.trim();
    if trimmed.is_empty() {
        format!("0x{driver_version_raw:08x}")
    } else {
        trimmed.to_owned()
    }
}

pub(crate) fn pick_best_probe_candidate<T>(
    candidates: Vec<(T, String, DeviceType)>,
    device_name_filter: Option<&str>,
) -> Res<(T, String)> {
    let needle_lower = normalize_device_name_filter(device_name_filter)?;
    let mut available_names: Vec<String> = Vec::new();
    let mut matched_any = false;
    let mut best: Option<(u8, T, String)> = None;
    for (payload, name, dev_type) in candidates {
        if let Some(needle) = needle_lower.as_deref() {
            available_names.push(name.clone());
            if !device_name_matches_filter(&name, needle) {
                continue;
            }
            matched_any = true;
        }
        let rank = physical_device_rank(dev_type);
        if best.as_ref().is_none_or(|(r, ..)| rank > *r) {
            best = Some((rank, payload, name));
        }
    }
    if let Some((_, payload, name)) = best {
        Ok((payload, name))
    } else if let Some(raw_filter) = device_name_filter
        && !matched_any
    {
        Err(E::ReadbackError(format!(
            "no Vulkan adapter matched filter `{}`; available adapters: [{}]",
            raw_filter.trim(),
            available_names.join(", ")
        )))
    } else {
        Err(E::MissingBaselineFeature("physical_device_vulkan_1_3"))
    }
}

fn query_probe_gpu_on_instance(
    instance: &ash::Instance,
    device_name_filter: Option<&str>,
) -> Res<VkAdapterSummary> {
    let pdevs = retry_vk_incomplete("vkEnumeratePhysicalDevices", || {
        // SAFETY: `instance` is a valid live `VkInstance`.
        unsafe { instance.enumerate_physical_devices() }
    })?;
    let mut candidates = Vec::with_capacity(pdevs.len());
    for pdev in pdevs {
        // SAFETY: `instance` and `pdev` are valid handles from `enumerate_physical_devices`.
        let p10 = unsafe { instance.get_physical_device_properties(pdev) };
        if !VulkanApiVersion::from_vk_raw(p10.api_version).meets_baseline_1_3() {
            continue;
        }
        // SAFETY: `instance` and `pdev` are valid handles.
        let qfs = unsafe { instance.get_physical_device_queue_family_properties(pdev) };
        if !qfs.iter().any(is_graphics_queue_family) {
            continue;
        }
        let name = cstr_str(p10.device_name_as_c_str());
        let dev_type =
            DeviceType::from_vk_raw(u32::try_from(p10.device_type.as_raw()).unwrap_or(0));
        candidates.push(((pdev, p10), name, dev_type));
    }
    let ((pdev, p10), device_name) = pick_best_probe_candidate(candidates, device_name_filter)?;
    let mut drv = vk::PhysicalDeviceDriverProperties::default();
    let mut props2 = vk::PhysicalDeviceProperties2::default().push_next(&mut drv);
    // SAFETY: `pdev` reports Vulkan >= 1.3; chaining `PhysicalDeviceDriverProperties` is valid.
    unsafe {
        instance.get_physical_device_properties2(pdev, &mut props2);
    }
    // SAFETY: `instance` and `pdev` are valid handles.
    let mem_props = unsafe { instance.get_physical_device_memory_properties(pdev) };
    let api = VulkanApiVersion::from_vk_raw(p10.api_version);
    Ok(VkAdapterSummary {
        device_name,
        vendor_id: p10.vendor_id,
        driver_id: u32::try_from(drv.driver_id.as_raw()).unwrap_or(0),
        driver_version_raw: p10.driver_version,
        driver_info: format_driver_info(&cstr_str(drv.driver_info_as_c_str()), p10.driver_version),
        api_version_major: api.major,
        api_version_minor: api.minor,
        api_version_patch: api.patch,
        vram_bytes: sum_device_local_vram_bytes(&mem_props),
    })
}

/// Probes the highest-ranked Vulkan 1.3 graphics adapter matching `device_name_filter` using a
/// lightweight `VkInstance`-only query (no `VkDevice`, surface, or swapchain).
pub fn probe_selected_gpu_summary(device_name_filter: Option<&str>) -> Res<VkAdapterSummary> {
    let _ = normalize_device_name_filter(device_name_filter)?;
    let entry = load_vulkan_entry()?;
    // SAFETY: `entry` is a valid loaded Vulkan entry point table.
    let ver = unsafe { entry.try_enumerate_instance_version() }
        .map_err(|e| vk_err("vkEnumerateInstanceVersion", e))?;
    check_instance_api_version(ver)?;
    let app = vk::ApplicationInfo::default()
        .application_name(c"VibeRden")
        .engine_name(c"VibeRden")
        .api_version(vk::make_api_version(0, 1, 3, 0));
    let info = vk::InstanceCreateInfo::default().application_info(&app);
    // SAFETY: `entry` is loaded and `app` stays alive across `vkCreateInstance`.
    let instance =
        unsafe { entry.create_instance(&info, None) }.map_err(|e| vk_err("vkCreateInstance", e))?;
    let res = query_probe_gpu_on_instance(&instance, device_name_filter);
    // SAFETY: `instance` has no child `VkDevice` or surface handles and is destroyed once here.
    unsafe {
        instance.destroy_instance(None);
    }
    res
}

/// Single-owner Vulkan 1.3 headless context (`!Send + !Sync`, belongs to the GPU Reference Thread).
pub struct VkHeadlessContext {
    handles: Option<VkContextHandles>,
    validation_sink: Arc<Mutex<ValidationSinkInner>>,
    facts: DeviceFacts,
    policy: DevicePolicy,
    surface_kind: HeadlessSurfaceKind,
    swapchain_maintenance1: bool,
    enabled_features: LogicalDeviceFeatureFlags,
    max_compute_workgroup_subgroups: u32,
    d24_unorm_s8_supported: bool,
    d32_sfloat_s8_supported: bool,
    _not_send_or_sync: PhantomData<*const ()>,
}

impl VkHeadlessContext {
    /// Vulkan instance, until the context is torn down.
    pub(crate) fn raw_instance(&self) -> Option<&ash::Instance> {
        self.handles.as_ref().map(|h| &h.instance)
    }

    /// Queries per-process `DEVICE_LOCAL` VRAM usage and remaining OS budget via
    /// `VK_EXT_memory_budget`, returning `None` when the device does not advertise the extension
    /// or the context was torn down.
    pub(crate) fn query_vram_usage(&self) -> Option<crate::VramUsageSnapshot> {
        self.handles.as_ref()?.vram_usage()
    }

    /// Leaves the session this much of the card's memory, before anything is allocated from it.
    pub(crate) fn set_vram_limit(&mut self, limit: Option<NonZeroU64>) {
        if let Some(handles) = self.handles.as_mut() {
            handles.vram_limit = limit;
        }
    }

    /// Initializes a Vulkan 1.3 headless context (preferring `VK_EXT_headless_surface` and falling
    /// back to a hidden borderless `VK_KHR_win32_surface` window on Windows).
    pub fn new(config: &VkHeadlessConfig) -> Res<Self> {
        Self::new_internal(config, true, LogicalDeviceFeatureFlags::ALL, true)
    }

    /// Initializes a Vulkan 1.3 WSI context bound to an externally owned Win32 `HWND` over
    /// `VK_KHR_win32_surface` (never `VK_EXT_headless_surface` and never destroying the `HWND`).
    pub(crate) fn new_for_external_win32_hwnd(config: &VkHeadlessConfig, hwnd: isize) -> Res<Self> {
        #[cfg(windows)]
        {
            validate_external_hwnd(hwnd)?;
            Self::new_internal_with_target(
                config,
                true,
                LogicalDeviceFeatureFlags::ALL,
                true,
                SurfaceTarget::ExternalWin32Hwnd(hwnd),
            )
        }
        #[cfg(not(windows))]
        {
            let _ = (config, hwnd);
            Err(E::MissingBaselineFeature(EXT_WIN32_SURFACE))
        }
    }

    #[cfg(test)]
    pub(crate) fn new_with_maintenance1(
        config: &VkHeadlessConfig,
        allow_maintenance1: bool,
    ) -> Res<Self> {
        Self::new_internal(
            config,
            allow_maintenance1,
            LogicalDeviceFeatureFlags::ALL,
            true,
        )
    }

    #[cfg(test)]
    pub(crate) fn new_with_independent_blend(
        config: &VkHeadlessConfig,
        allow_independent_blend: bool,
    ) -> Res<Self> {
        Self::new_internal(
            config,
            true,
            LogicalDeviceFeatureFlags::ALL.with(
                LogicalDeviceFeatureFlags::INDEPENDENT_BLEND,
                allow_independent_blend,
            ),
            true,
        )
    }

    #[cfg(test)]
    pub(crate) fn new_with_large_points(
        config: &VkHeadlessConfig,
        allow_large_points: bool,
    ) -> Res<Self> {
        Self::new_internal(
            config,
            true,
            LogicalDeviceFeatureFlags::ALL
                .with(LogicalDeviceFeatureFlags::LARGE_POINTS, allow_large_points),
            true,
        )
    }

    #[cfg(test)]
    pub(crate) fn new_with_depth_bounds(
        config: &VkHeadlessConfig,
        allow_depth_bounds: bool,
    ) -> Res<Self> {
        Self::new_internal(
            config,
            true,
            LogicalDeviceFeatureFlags::ALL
                .with(LogicalDeviceFeatureFlags::DEPTH_BOUNDS, allow_depth_bounds),
            true,
        )
    }

    #[cfg(test)]
    pub(crate) fn new_with_d24_unorm_s8(config: &VkHeadlessConfig, allow_d24: bool) -> Res<Self> {
        Self::new_internal(config, true, LogicalDeviceFeatureFlags::ALL, allow_d24)
    }

    #[cfg(test)]
    pub(crate) fn new_with_robust_buffer_access2(
        config: &VkHeadlessConfig,
        allow_robust2: bool,
    ) -> Res<Self> {
        Self::new_internal(
            config,
            true,
            LogicalDeviceFeatureFlags::ALL.with(
                LogicalDeviceFeatureFlags::ROBUST_BUFFER_ACCESS2,
                allow_robust2,
            ),
            true,
        )
    }

    fn new_internal(
        config: &VkHeadlessConfig,
        allow_maintenance1: bool,
        allow_features: LogicalDeviceFeatureFlags,
        allow_d24_unorm_s8: bool,
    ) -> Res<Self> {
        Self::new_internal_with_target(
            config,
            allow_maintenance1,
            allow_features,
            allow_d24_unorm_s8,
            SurfaceTarget::Headless,
        )
    }

    fn new_internal_with_target(
        config: &VkHeadlessConfig,
        allow_maintenance1: bool,
        allow_features: LogicalDeviceFeatureFlags,
        allow_d24_unorm_s8: bool,
        target: SurfaceTarget,
    ) -> Res<Self> {
        let entry = load_vulkan_entry()?;
        // SAFETY: `entry` is a valid loaded Vulkan entry point table.
        let ver = unsafe { entry.try_enumerate_instance_version() }
            .map_err(|e| vk_err("vkEnumerateInstanceVersion", e))?;
        check_instance_api_version(ver)?;
        let extra_inst: Vec<&str> = config
            .extra_instance_extensions
            .iter()
            .map(String::as_str)
            .collect();
        let extra_dev: Vec<&str> = config
            .extra_device_extensions
            .iter()
            .map(String::as_str)
            .collect();
        let mut reqs = VkExtensionRequests::for_session(
            false,
            config.require_validation,
            &extra_inst,
            &extra_dev,
        )?;
        let raw_layers = retry_vk_incomplete("vkEnumerateInstanceLayerProperties", || {
            // SAFETY: `entry` is valid; returns owned layer property structs.
            unsafe { entry.enumerate_instance_layer_properties() }
        })?;
        let raw_exts = retry_vk_incomplete("vkEnumerateInstanceExtensionProperties", || {
            // SAFETY: `entry` is valid; `None` enumerates all loader/implicit instance extensions.
            unsafe { entry.enumerate_instance_extension_properties(None) }
        })?;
        let layers: Vec<String> = raw_layers
            .iter()
            .map(|l| cstr_str(l.layer_name_as_c_str()))
            .collect();
        let base_exts: Vec<String> = raw_exts
            .iter()
            .map(|e| cstr_str(e.extension_name_as_c_str()))
            .collect();
        let exts = merge_layer_extensions(&layers, base_exts, || {
            let raw_val_exts =
                retry_vk_incomplete("vkEnumerateInstanceExtensionProperties", || {
                    // SAFETY: `entry` is valid and `VK_LAYER_KHRONOS_validation` was enumerated above.
                    unsafe {
                        entry.enumerate_instance_extension_properties(Some(
                            c"VK_LAYER_KHRONOS_validation",
                        ))
                    }
                })?;
            Ok(raw_val_exts
                .iter()
                .map(|e| cstr_str(e.extension_name_as_c_str()))
                .collect())
        })?;
        let surface_kind = match target {
            // What a phone has for windows is in the loader of its system, not in the driver.
            #[cfg(target_os = "android")]
            SurfaceTarget::Headless if crate::driver_file::driver_file().is_some() => {
                HeadlessSurfaceKind::None
            }
            SurfaceTarget::Headless => select_headless_surface_kind(&exts, cfg!(windows))?,
            #[cfg(windows)]
            SurfaceTarget::ExternalWin32Hwnd(_) => select_external_win32_surface_kind(&exts)?,
        };
        if surface_kind == HeadlessSurfaceKind::None {
            reqs.leave_out_windows();
        } else {
            append_unique_ext(&mut reqs.instance_extensions, surface_kind.as_str());
        }
        let inst_avail = verify_instance_reqs(
            &layers,
            &exts,
            &reqs,
            config.require_validation,
            surface_kind,
        )?;
        if inst_avail.layer_settings {
            append_unique_ext(&mut reqs.instance_extensions, EXT_LAYER_SETTINGS);
        }
        let inst_maint1 = allow_maintenance1 && has_surface_maintenance1_instance_exts(&exts);
        if inst_maint1 {
            append_unique_ext(&mut reqs.instance_extensions, EXT_GET_SURFACE_CAPS2);
            append_unique_ext(&mut reqs.instance_extensions, EXT_SURFACE_MAINTENANCE1);
        }
        let validation_sink = Arc::new(Mutex::new(ValidationSinkInner::default()));
        let mut guard = create_instance_and_surface(
            entry,
            &reqs,
            config.require_validation,
            surface_kind,
            target,
            &validation_sink,
        )?;
        let candidates = {
            let h = guard.0.as_ref().ok_or_else(destroyed_err)?;
            // SAFETY: `h.instance` is a valid `VkInstance`.
            let pdevs = unsafe { h.instance.enumerate_physical_devices() }
                .map_err(|e| vk_err("vkEnumeratePhysicalDevices", e))?;
            let mut out = Vec::new();
            for pdev in pdevs {
                if let Some(cand) = query_physical_device(h, pdev, inst_avail, inst_maint1)? {
                    out.push(cand);
                }
            }
            out
        };
        let ((pdev, qfi, swapchain_maintenance1), facts, policy) = select_physical_device(
            candidates,
            &reqs.device_extensions,
            config.require_validation,
            config.device_name_filter.as_deref(),
        )?;
        let (features, max_compute_workgroup_subgroups) = init_logical_device(
            guard.0.as_mut().ok_or_else(destroyed_err)?,
            pdev,
            qfi,
            &reqs.device_extensions,
            swapchain_maintenance1,
            allow_features,
        )?;
        let (d24_unorm_s8_supported, d32_sfloat_s8_supported) = {
            let h = guard.0.as_ref().ok_or_else(destroyed_err)?;
            let hw_d24 = probe_depth_stencil_format_supported(
                &h.instance,
                pdev,
                vk::Format::D24_UNORM_S8_UINT,
            );
            let hw_d32 = probe_depth_stencil_format_supported(
                &h.instance,
                pdev,
                vk::Format::D32_SFLOAT_S8_UINT,
            );
            (allow_d24_unorm_s8 && hw_d24, hw_d32)
        };
        Ok(Self {
            handles: Some(guard.0.take().ok_or_else(destroyed_err)?),
            validation_sink,
            facts,
            policy,
            surface_kind,
            swapchain_maintenance1,
            enabled_features: features,
            max_compute_workgroup_subgroups,
            d24_unorm_s8_supported,
            d32_sfloat_s8_supported,
            _not_send_or_sync: PhantomData,
        })
    }

    #[must_use]
    pub const fn headless_surface_kind(&self) -> HeadlessSurfaceKind {
        self.surface_kind
    }

    #[must_use]
    pub const fn swapchain_maintenance1_enabled(&self) -> bool {
        self.swapchain_maintenance1
    }

    /// Returns whether Vulkan 1.0 `independentBlend` was enabled on the logical device.
    #[must_use]
    pub const fn independent_blend_enabled(&self) -> bool {
        self.enabled_features
            .contains(LogicalDeviceFeatureFlags::INDEPENDENT_BLEND)
    }

    /// Returns whether Vulkan 1.0 `largePoints` was enabled on the logical device.
    #[must_use]
    pub const fn large_points_enabled(&self) -> bool {
        self.enabled_features
            .contains(LogicalDeviceFeatureFlags::LARGE_POINTS)
    }

    /// Returns whether Vulkan 1.0 `depthBounds` was enabled on the logical device.
    #[must_use]
    pub const fn depth_bounds_enabled(&self) -> bool {
        self.enabled_features
            .contains(LogicalDeviceFeatureFlags::DEPTH_BOUNDS)
    }

    /// Returns whether Vulkan 1.0 `fillModeNonSolid` was enabled on the logical device.
    #[must_use]
    pub const fn fill_mode_non_solid_enabled(&self) -> bool {
        self.enabled_features
            .contains(LogicalDeviceFeatureFlags::FILL_MODE_NON_SOLID)
    }

    /// Returns whether Vulkan 1.0 `depthBiasClamp` was enabled on the logical device.
    #[must_use]
    pub const fn depth_bias_clamp_enabled(&self) -> bool {
        self.enabled_features
            .contains(LogicalDeviceFeatureFlags::DEPTH_BIAS_CLAMP)
    }

    /// Returns whether `VK_EXT_depth_bias_control` (`depthBiasControl` +
    /// `leastRepresentableValueForceUnormRepresentation`) was enabled on the logical device.
    #[must_use]
    pub const fn depth_bias_force_unorm_enabled(&self) -> bool {
        self.enabled_features
            .contains(LogicalDeviceFeatureFlags::DEPTH_BIAS_FORCE_UNORM)
    }

    /// Returns whether `VK_EXT_transform_feedback` (`transformFeedback`) was enabled on the
    /// logical device.
    #[must_use]
    pub const fn transform_feedback_enabled(&self) -> bool {
        self.enabled_features
            .contains(LogicalDeviceFeatureFlags::TRANSFORM_FEEDBACK)
    }

    /// Returns whether `VK_EXT_conditional_rendering` (`conditionalRendering`) was enabled on the
    /// logical device.
    #[must_use]
    pub const fn conditional_rendering_enabled(&self) -> bool {
        self.enabled_features
            .contains(LogicalDeviceFeatureFlags::CONDITIONAL_RENDERING)
    }

    /// Returns whether `VK_EXT_mesh_shader` (`taskShader` + `meshShader`) was enabled on the logical
    /// device.
    #[must_use]
    pub const fn mesh_shader_enabled(&self) -> bool {
        self.enabled_features
            .contains(LogicalDeviceFeatureFlags::MESH_SHADER)
    }

    /// Returns whether shaders can index an array of storage buffers by a value that differs between
    /// invocations (`shaderStorageBufferArrayNonUniformIndexing`).
    #[must_use]
    pub const fn storage_buffer_array_indexing_enabled(&self) -> bool {
        self.enabled_features
            .contains(LogicalDeviceFeatureFlags::STORAGE_BUFFER_ARRAY_INDEXING)
    }

    /// Returns the list topologies whose primitives the device can restart
    /// (`VK_EXT_primitive_topology_list_restart`).
    #[must_use]
    pub const fn list_restart(&self) -> ListRestart {
        ListRestart {
            lists: self
                .enabled_features
                .contains(LogicalDeviceFeatureFlags::LIST_RESTART),
            patches: self
                .enabled_features
                .contains(LogicalDeviceFeatureFlags::PATCH_LIST_RESTART),
        }
    }

    /// Returns whether task and mesh stages can require a subgroup size of 32.
    #[must_use]
    pub const fn mesh_required_subgroup_size_32_enabled(&self) -> bool {
        self.enabled_features
            .contains(LogicalDeviceFeatureFlags::MESH_SUBGROUP_SIZE_32)
    }

    /// Returns whether Vulkan 1.0 `logicOp` was enabled on the logical device.
    #[must_use]
    pub const fn logic_op_enabled(&self) -> bool {
        self.enabled_features
            .contains(LogicalDeviceFeatureFlags::LOGIC_OP)
    }

    /// Returns whether Vulkan 1.0 `depthClamp` was enabled on the logical device.
    #[must_use]
    pub const fn depth_clamp_enabled(&self) -> bool {
        self.enabled_features
            .contains(LogicalDeviceFeatureFlags::DEPTH_CLAMP)
    }

    /// Returns whether Vulkan 1.0 `occlusionQueryPrecise` was enabled on the logical device.
    #[must_use]
    pub const fn occlusion_query_precise_enabled(&self) -> bool {
        self.enabled_features
            .contains(LogicalDeviceFeatureFlags::OCCLUSION_QUERY_PRECISE)
    }

    /// Returns whether `VK_EXT_robustness2::robustBufferAccess2` was enabled on the logical device.
    #[must_use]
    pub const fn robust_buffer_access2_enabled(&self) -> bool {
        self.enabled_features
            .contains(LogicalDeviceFeatureFlags::ROBUST_BUFFER_ACCESS2)
    }

    /// Returns the `VK_KHR_push_descriptor` device loader when enabled on this device.
    #[inline]
    pub(crate) fn push_descriptor(&self) -> Option<&ash::khr::push_descriptor::Device> {
        self.handles
            .as_ref()
            .and_then(|h| h.push_descriptor.as_ref())
    }

    /// Returns `maxPushDescriptors` when `VK_KHR_push_descriptor` is enabled (`0` otherwise).
    #[inline]
    pub(crate) fn max_push_descriptors(&self) -> u32 {
        self.handles.as_ref().map_or(0, |h| h.max_push_descriptors)
    }

    /// Returns whether `VK_EXT_shader_atomic_float::shaderBufferFloat32AtomicAdd` was enabled.
    #[must_use]
    pub const fn shader_buffer_f32_atomic_add_enabled(&self) -> bool {
        self.enabled_features
            .contains(LogicalDeviceFeatureFlags::SHADER_BUFFER_F32_ATOMIC_ADD)
    }

    /// Returns whether Vulkan 1.2 `shaderBufferInt64Atomics` was enabled on the logical device.
    #[must_use]
    pub const fn shader_buffer_i64_atomics_enabled(&self) -> bool {
        self.enabled_features
            .contains(LogicalDeviceFeatureFlags::SHADER_BUFFER_I64_ATOMICS)
    }

    /// Returns whether Vulkan 1.0 `fragmentStoresAndAtomics` was enabled on the logical device.
    #[must_use]
    pub const fn fragment_stores_and_atomics_enabled(&self) -> bool {
        self.enabled_features
            .contains(LogicalDeviceFeatureFlags::FRAGMENT_STORES_AND_ATOMICS)
    }

    /// Returns whether Vulkan 1.0 `vertexPipelineStoresAndAtomics` was enabled on the logical device.
    #[must_use]
    pub const fn vertex_pipeline_stores_and_atomics_enabled(&self) -> bool {
        self.enabled_features
            .contains(LogicalDeviceFeatureFlags::VERTEX_PIPELINE_STORES_AND_ATOMICS)
    }

    /// Returns whether Vulkan 1.0 `textureCompressionBC` was enabled on the logical device.
    #[must_use]
    pub const fn texture_compression_bc_enabled(&self) -> bool {
        self.enabled_features
            .contains(LogicalDeviceFeatureFlags::TEXTURE_COMPRESSION_BC)
    }

    /// Returns whether Vulkan 1.0 `samplerAnisotropy` was enabled on the logical device.
    #[must_use]
    pub const fn sampler_anisotropy_enabled(&self) -> bool {
        self.enabled_features
            .contains(LogicalDeviceFeatureFlags::SAMPLER_ANISOTROPY)
    }

    /// Returns whether Vulkan 1.0 `imageCubeArray` was enabled on the logical device.
    #[must_use]
    pub const fn image_cube_array_enabled(&self) -> bool {
        self.enabled_features
            .contains(LogicalDeviceFeatureFlags::IMAGE_CUBE_ARRAY)
    }

    /// Returns whether Vulkan 1.0 `shaderImageGatherExtended` was enabled on the logical device.
    #[must_use]
    pub const fn shader_image_gather_extended_enabled(&self) -> bool {
        self.enabled_features
            .contains(LogicalDeviceFeatureFlags::SHADER_IMAGE_GATHER_EXTENDED)
    }

    /// Returns whether Vulkan 1.2 `samplerMirrorClampToEdge` was enabled on the logical device.
    #[must_use]
    pub const fn sampler_mirror_clamp_to_edge_enabled(&self) -> bool {
        self.enabled_features
            .contains(LogicalDeviceFeatureFlags::SAMPLER_MIRROR_CLAMP_TO_EDGE)
    }

    /// Returns whether Vulkan 1.2 `samplerFilterMinmax` was enabled on the logical device.
    #[must_use]
    pub const fn sampler_filter_minmax_enabled(&self) -> bool {
        self.enabled_features
            .contains(LogicalDeviceFeatureFlags::SAMPLER_FILTER_MINMAX)
    }

    /// Returns whether Vulkan 1.2 `shaderOutputViewportIndex` + `shaderOutputLayer` were enabled.
    #[must_use]
    pub const fn shader_viewport_index_layer_enabled(&self) -> bool {
        self.enabled_features
            .contains(LogicalDeviceFeatureFlags::SHADER_VIEWPORT_INDEX_LAYER)
    }

    /// Returns whether Vulkan 1.0 `shaderStorageImageReadWithoutFormat` was enabled.
    #[must_use]
    pub const fn shader_storage_image_read_without_format_enabled(&self) -> bool {
        self.enabled_features
            .contains(LogicalDeviceFeatureFlags::SHADER_STORAGE_IMAGE_READ_WITHOUT_FORMAT)
    }

    /// Returns whether Vulkan 1.0 `shaderStorageImageWriteWithoutFormat` was enabled.
    #[must_use]
    pub const fn shader_storage_image_write_without_format_enabled(&self) -> bool {
        self.enabled_features
            .contains(LogicalDeviceFeatureFlags::SHADER_STORAGE_IMAGE_WRITE_WITHOUT_FORMAT)
    }

    /// Returns whether Vulkan 1.0 `shaderStorageImageExtendedFormats` was enabled.
    #[must_use]
    pub const fn shader_storage_image_extended_formats_enabled(&self) -> bool {
        self.enabled_features
            .contains(LogicalDeviceFeatureFlags::SHADER_STORAGE_IMAGE_EXTENDED_FORMATS)
    }

    /// Returns whether Vulkan 1.0 `shaderClipDistance` was enabled.
    #[must_use]
    pub const fn shader_clip_distance_enabled(&self) -> bool {
        self.enabled_features
            .contains(LogicalDeviceFeatureFlags::SHADER_CLIP_DISTANCE)
    }

    /// Returns whether Vulkan 1.0 `geometryShader` was enabled.
    #[must_use]
    pub const fn geometry_shader_enabled(&self) -> bool {
        self.enabled_features
            .contains(LogicalDeviceFeatureFlags::GEOMETRY_SHADER)
    }

    /// Returns `true` if Vulkan 1.0 `tessellationShader` was enabled on the logical device.
    #[must_use]
    pub const fn tessellation_shader_enabled(&self) -> bool {
        self.enabled_features
            .contains(LogicalDeviceFeatureFlags::TESSELLATION_SHADER)
    }

    /// Returns whether Vulkan 1.0 `multiViewport` was enabled.
    #[must_use]
    pub const fn multi_viewport_enabled(&self) -> bool {
        self.enabled_features
            .contains(LogicalDeviceFeatureFlags::MULTI_VIEWPORT)
    }

    /// Returns whether the bindless texture heap features (Vulkan 1.2 non-uniform sampled image
    /// indexing, update-after-bind, partially bound) were enabled.
    #[must_use]
    pub const fn bindless_texture_heap_enabled(&self) -> bool {
        self.enabled_features
            .contains(LogicalDeviceFeatureFlags::BINDLESS_TEXTURE_HEAP)
    }

    /// Returns whether Vulkan 1.0 `dualSrcBlend` was enabled.
    #[must_use]
    pub const fn dual_src_blend_enabled(&self) -> bool {
        self.enabled_features
            .contains(LogicalDeviceFeatureFlags::DUAL_SRC_BLEND)
    }

    /// Returns whether Vulkan 1.2 `shaderFloat16` was enabled.
    #[must_use]
    pub const fn shader_float16_enabled(&self) -> bool {
        self.enabled_features
            .contains(LogicalDeviceFeatureFlags::SHADER_FLOAT16)
    }

    /// Returns whether Vulkan 1.3 `shaderDemoteToHelperInvocation` was enabled.
    #[must_use]
    pub const fn shader_demote_to_helper_invocation_enabled(&self) -> bool {
        self.enabled_features
            .contains(LogicalDeviceFeatureFlags::SHADER_DEMOTE_TO_HELPER_INVOCATION)
    }

    /// Returns whether Vulkan 1.3 `subgroupSizeControl` was enabled with `COMPUTE` stage support
    /// for `requiredSubgroupSize = 32`.
    #[must_use]
    pub const fn compute_required_subgroup_size_32_enabled(&self) -> bool {
        self.enabled_features
            .contains(LogicalDeviceFeatureFlags::SUBGROUP_SIZE_CONTROL)
    }

    /// Returns `VkPhysicalDeviceSubgroupSizeControlProperties::maxComputeWorkgroupSubgroups`.
    #[must_use]
    pub const fn max_compute_workgroup_subgroups(&self) -> u32 {
        self.max_compute_workgroup_subgroups
    }

    /// Returns whether `VK_FORMAT_D24_UNORM_S8_UINT` is supported with optimal depth-stencil + transfer features.
    #[must_use]
    pub(crate) const fn d24_unorm_s8_supported(&self) -> bool {
        self.d24_unorm_s8_supported
    }

    /// Returns whether `VK_FORMAT_D32_SFLOAT_S8_UINT` is supported with optimal depth-stencil + transfer features.
    #[must_use]
    pub(crate) const fn d32_sfloat_s8_supported(&self) -> bool {
        self.d32_sfloat_s8_supported
    }

    #[must_use]
    pub fn policy(&self) -> &DevicePolicy {
        &self.policy
    }

    #[must_use]
    pub fn facts(&self) -> &DeviceFacts {
        &self.facts
    }

    #[must_use]
    pub fn device_name(&self) -> &str {
        &self.facts.device_name
    }

    /// Formats evaluated startup driver quirks as canonical single-line log entries.
    #[must_use]
    pub fn quirk_logs(&self) -> Vec<String> {
        self.policy
            .quirk_logs
            .iter()
            .map(QuirkLogEntry::format_log_line)
            .collect()
    }

    fn sink_snapshot(&self) -> (ValidationReport, Option<String>) {
        self.validation_sink
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .snapshot_with_first_error()
    }

    /// Returns a snapshot of captured Vulkan validation counts and messages.
    #[must_use]
    pub fn validation_report(&self) -> ValidationReport {
        self.sink_snapshot().0
    }

    /// Fails closed if any Vulkan validation error has been recorded so far.
    pub fn assert_no_validation_errors(&self) -> Res<()> {
        let (report, first_err) = self.sink_snapshot();
        check_validation_report(&report, first_err.as_deref())
    }

    /// Destroys all Vulkan handles in reverse order and fails closed on teardown errors/leaks.
    pub fn finish(self) -> Result<ValidationReport, E> {
        self.finish_with_wait(|dev| {
            // SAFETY: Single-owner shutdown drain before destroying device and instance.
            unsafe { dev.device_wait_idle() }
        })
    }

    pub(crate) fn finish_with_wait(
        mut self,
        wait_device: impl FnOnce(&ash::Device) -> Result<(), vk::Result>,
    ) -> Result<ValidationReport, E> {
        let destroy_res = self.destroy_handles_with_wait(wait_device);
        let (report, first_err) = self.sink_snapshot();
        destroy_res?;
        check_validation_report(&report, first_err.as_deref())?;
        Ok(report)
    }

    pub(crate) fn destroy_handles_with_wait(
        &mut self,
        wait_device: impl FnOnce(&ash::Device) -> Result<(), vk::Result>,
    ) -> Result<(), E> {
        let Some(h) = self.handles.take() else {
            return Ok(());
        };
        h.destroy_with_wait(wait_device)
    }

    /// Destroys all Vulkan handles assuming the caller already confirmed `vkDeviceWaitIdle`
    /// returned `Completed` or `DeviceLost` (does not invoke `vkDeviceWaitIdle` a second time).
    pub(crate) fn destroy_handles_after_idle(&mut self) {
        if let Some(h) = self.handles.take() {
            h.destroy_after_idle();
        }
    }

    /// Abandons in-flight device/surface/instance handles without calling `vkDeviceWaitIdle` or
    /// `vkDestroyDevice`, while unregistering `VkDebugUtilsMessengerEXT` to prevent callback UAF.
    pub fn abandon_in_flight(&mut self) {
        if let Some(h) = self.handles.take() {
            h.abandon_in_flight();
        }
    }

    pub(crate) fn handles(&self) -> Res<&VkContextHandles> {
        self.handles.as_ref().ok_or_else(destroyed_err)
    }

    #[cfg(test)]
    pub(crate) fn validation_sink_handle(&self) -> Arc<Mutex<ValidationSinkInner>> {
        Arc::clone(&self.validation_sink)
    }
}

impl fmt::Debug for VkHeadlessContext {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("VkHeadlessContext")
            .field("device_name", &self.facts.device_name)
            .field("driver_id", &self.policy.driver_id)
            .field("driver_version", &self.policy.driver_version)
            .field("surface_kind", &self.surface_kind)
            .field("validation_enabled", &self.policy.validation_enabled)
            .field("active", &self.handles.is_some())
            .finish_non_exhaustive()
    }
}

impl Drop for VkHeadlessContext {
    fn drop(&mut self) {
        let _ = self.destroy_handles_with_wait(|dev| {
            // SAFETY: Single-owner shutdown drain before destroying device and instance.
            unsafe { dev.device_wait_idle() }
        });
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use ash::vk;

    use super::{
        HeadlessSurfaceKind, InitGuard, VkHeadlessConfig, VkHeadlessContext, destroyed_err,
    };
    use crate::{DeviceFeatureBits, VkBackendError};

    fn s(text: &str) -> String {
        String::from(text)
    }

    fn base_config(require_validation: bool) -> VkHeadlessConfig {
        VkHeadlessConfig {
            require_validation,
            extra_instance_extensions: Vec::new(),
            extra_device_extensions: Vec::new(),
            device_name_filter: None,
        }
    }

    fn required_headless_validation_features() -> DeviceFeatureBits {
        [
            DeviceFeatureBits::DYNAMIC_RENDERING,
            DeviceFeatureBits::EXTENDED_DYNAMIC_STATE,
            DeviceFeatureBits::TIMELINE_SEMAPHORE,
            DeviceFeatureBits::HEADLESS_SURFACE,
            DeviceFeatureBits::SWAPCHAIN,
            DeviceFeatureBits::DEBUG_UTILS,
            DeviceFeatureBits::VALIDATION_LAYER_AVAILABLE,
        ]
        .into_iter()
        .fold(DeviceFeatureBits::EMPTY, DeviceFeatureBits::union)
    }

    #[test]
    fn headless_context_opens_with_validation_on_llvmpipe_and_finishes_cleanly() {
        let ctx = VkHeadlessContext::new(&base_config(true)).unwrap();
        assert!(ctx.policy().validation_enabled);
        assert_ne!(ctx.device_name(), "");
        assert_eq!(ctx.device_name(), ctx.facts().device_name);
        if cfg!(not(windows)) {
            assert_eq!(
                ctx.headless_surface_kind(),
                HeadlessSurfaceKind::ExtHeadlessSurface
            );
        } else {
            assert!(matches!(
                ctx.headless_surface_kind(),
                HeadlessSurfaceKind::ExtHeadlessSurface | HeadlessSurfaceKind::Win32HiddenWindow
            ));
        }
        assert_ne!(ctx.quirk_logs().len(), 0);
        assert!(ctx.quirk_logs().iter().any(|l| l.starts_with("[VkQuirk] ")));
        assert!(
            ctx.facts()
                .features
                .contains(required_headless_validation_features())
        );
        assert_eq!(ctx.validation_report().error_count, 0);
        assert_eq!(ctx.assert_no_validation_errors(), Ok(()));

        let dbg = format!("{ctx:?}");
        assert!(dbg.contains("VkHeadlessContext"));
        assert!(dbg.contains(ctx.device_name()));
        assert!(dbg.contains("surface_kind:"));
        assert!(dbg.contains("validation_enabled: true"));
        assert!(dbg.contains("active: true"));

        let h = ctx.handles().unwrap();
        assert_ne!(h.instance.handle(), vk::Instance::null());
        assert_ne!(h.device().unwrap().handle(), vk::Device::null());
        assert_ne!(h.physical_device, vk::PhysicalDevice::null());
        assert_ne!(h.surface, vk::SurfaceKHR::null());
        assert_ne!(h.queue, vk::Queue::null());
        // SAFETY: `surface_loader`, `physical_device`, `queue_family_index`, and `surface` are live.
        let surf_ok = unsafe {
            h.surface_loader.get_physical_device_surface_support(
                h.physical_device,
                h.queue_family_index,
                h.surface,
            )
        }
        .unwrap();
        assert!(surf_ok);
        assert_ne!(h.command_pool, vk::CommandPool::null());
        assert_ne!(h.command_buffer, vk::CommandBuffer::null());
        assert_ne!(h.timeline_semaphore, vk::Semaphore::null());
        assert!(h.memory_properties.memory_type_count > 0);
        // SAFETY: `device` and `timeline_semaphore` are live; queries timeline counter value.
        let counter = unsafe {
            h.device()
                .unwrap()
                .get_semaphore_counter_value(h.timeline_semaphore)
        }
        .unwrap();
        assert_eq!(counter, 0);

        // Recording a warning preserves warning_count through finish() without failing.
        ctx.validation_sink.lock().unwrap().record(
            vk::DebugUtilsMessageSeverityFlagsEXT::WARNING,
            None,
            "test_warn",
        );
        assert_eq!(ctx.validation_report().warning_count, 1);
        assert_eq!(ctx.assert_no_validation_errors(), Ok(()));

        let report = ctx.finish().unwrap();
        assert_eq!(report.error_count, 0);
        assert_eq!(report.warning_count, 1);
        assert_eq!(report.messages, vec![s("test_warn")]);
    }

    #[test]
    fn assert_no_validation_errors_fails_closed_when_error_recorded() {
        let ctx = VkHeadlessContext::new(&base_config(true)).unwrap();
        ctx.validation_sink.lock().unwrap().record(
            vk::DebugUtilsMessageSeverityFlagsEXT::WARNING,
            None,
            "warn_first",
        );
        ctx.validation_sink.lock().unwrap().record(
            vk::DebugUtilsMessageSeverityFlagsEXT::ERROR,
            None,
            "err_second",
        );

        assert_eq!(ctx.validation_report().error_count, 1);
        assert_eq!(
            ctx.assert_no_validation_errors(),
            Err(VkBackendError::ValidationError(s("err_second")))
        );
        assert_eq!(
            ctx.finish(),
            Err(VkBackendError::ValidationError(s("err_second")))
        );
    }

    #[test]
    fn headless_context_without_validation_destroyed_handles_and_clean_drop() {
        let mut ctx = VkHeadlessContext::new(&base_config(false)).unwrap();
        assert!(!ctx.policy().validation_enabled);
        assert_eq!(ctx.assert_no_validation_errors(), Ok(()));

        // Verify `VkContextHandles::device()` returns `destroyed_err()` if device is absent.
        let mut live_h = ctx.handles.take().unwrap();
        let saved_dev = live_h.device.take();
        assert_eq!(live_h.device().err(), Some(destroyed_err()));
        live_h.device = saved_dev;
        ctx.handles = Some(live_h);

        ctx.destroy_handles_with_wait(|dev| {
            // SAFETY: Single-owner shutdown drain in test before verifying destroyed handle state.
            unsafe { dev.device_wait_idle() }
        })
        .unwrap();
        assert_eq!(ctx.handles().err(), Some(destroyed_err()));
        assert!(format!("{ctx:?}").contains("active: false"));

        let report = ctx.finish().unwrap();
        assert_eq!(report.error_count, 0);

        let drop_ctx = VkHeadlessContext::new(&base_config(true)).unwrap();
        let sink = Arc::clone(&drop_ctx.validation_sink);
        drop(drop_ctx);
        assert_eq!(sink.lock().unwrap().error_count, 0);
    }

    #[test]
    fn finish_drop_and_init_guard_teardown_catch_leaked_child_object() {
        let ctx_finish = VkHeadlessContext::new(&base_config(true)).unwrap();
        // SAFETY: Intentionally leaked test fence to verify `finish()` catches teardown leaks.
        let _leaked_a = unsafe {
            ctx_finish
                .handles()
                .unwrap()
                .device()
                .unwrap()
                .create_fence(&vk::FenceCreateInfo::default(), None)
        }
        .unwrap();
        let err = ctx_finish.finish().unwrap_err();
        assert!(matches!(err, VkBackendError::ValidationError(_)));

        let ctx_drop = VkHeadlessContext::new(&base_config(true)).unwrap();
        let drop_sink = Arc::clone(&ctx_drop.validation_sink);
        // SAFETY: Intentionally leaked test fence to verify `Drop` runs `destroy_handles()`.
        let _leaked_b = unsafe {
            ctx_drop
                .handles()
                .unwrap()
                .device()
                .unwrap()
                .create_fence(&vk::FenceCreateInfo::default(), None)
        }
        .unwrap();
        drop(ctx_drop);
        assert!(drop_sink.lock().unwrap().error_count > 0);

        let mut ctx_guard = VkHeadlessContext::new(&base_config(true)).unwrap();
        let guard_sink = Arc::clone(&ctx_guard.validation_sink);
        // SAFETY: Intentionally leaked test fence to verify `InitGuard::drop` runs teardown.
        let _leaked_c = unsafe {
            ctx_guard
                .handles()
                .unwrap()
                .device()
                .unwrap()
                .create_fence(&vk::FenceCreateInfo::default(), None)
        }
        .unwrap();
        let guard = InitGuard(ctx_guard.handles.take());
        drop(guard);
        assert!(guard_sink.lock().unwrap().error_count > 0);
    }

    #[test]
    fn headless_context_rejects_missing_extra_and_invalid_extension_names() {
        let bad_inst = VkHeadlessConfig {
            require_validation: true,
            extra_instance_extensions: vec![s("VK_NONEXISTENT_viberden_inst_ext")],
            extra_device_extensions: Vec::new(),
            device_name_filter: None,
        };
        assert_eq!(
            VkHeadlessContext::new(&bad_inst).unwrap_err(),
            VkBackendError::MissingBaselineFeature("extra_instance_extension")
        );

        let bad_dev = VkHeadlessConfig {
            require_validation: true,
            extra_instance_extensions: Vec::new(),
            extra_device_extensions: vec![s("VK_NONEXISTENT_viberden_dev_ext")],
            device_name_filter: None,
        };
        assert_eq!(
            VkHeadlessContext::new(&bad_dev).unwrap_err(),
            VkBackendError::MissingBaselineFeature("extra_device_extension")
        );

        let invalid_name = VkHeadlessConfig {
            require_validation: true,
            extra_instance_extensions: vec![s("VK_BAD-NAME")],
            extra_device_extensions: Vec::new(),
            device_name_filter: None,
        };
        assert_eq!(
            VkHeadlessContext::new(&invalid_name).unwrap_err(),
            VkBackendError::InvalidExtensionName(s("VK_BAD-NAME"))
        );
    }

    #[test]
    fn destroy_with_wait_skips_teardown_on_in_flight_and_tears_down_on_device_lost() {
        // 1. DeviceLost destroys all handles in reverse order cleanly and propagates ERROR_DEVICE_LOST.
        let ctx_lost = VkHeadlessContext::new(&base_config(true)).unwrap();
        let sink_lost = Arc::clone(&ctx_lost.validation_sink);
        let lost_err = ctx_lost
            .finish_with_wait(|dev| {
                // SAFETY: Real idle drain before returning synthetic `ERROR_DEVICE_LOST` in test.
                unsafe { dev.device_wait_idle() }.unwrap();
                Err(vk::Result::ERROR_DEVICE_LOST)
            })
            .unwrap_err();
        assert_eq!(
            lost_err,
            VkBackendError::VulkanApi {
                op: "vkDeviceWaitIdle",
                code: vk::Result::ERROR_DEVICE_LOST.as_raw(),
            }
        );
        assert_eq!(sink_lost.lock().unwrap().error_count, 0);

        // 2. StillInFlight skips vkDestroyDevice/vkDestroyInstance so a live child fence causes 0 VUID errors.
        let ctx_busy = VkHeadlessContext::new(&base_config(true)).unwrap();
        let sink_busy = Arc::clone(&ctx_busy.validation_sink);
        // SAFETY: Intentional live child fence; if `destroy_device` were called, validation would error.
        let _live_fence = unsafe {
            ctx_busy
                .handles()
                .unwrap()
                .device()
                .unwrap()
                .create_fence(&vk::FenceCreateInfo::default(), None)
        }
        .unwrap();
        let busy_err = ctx_busy
            .finish_with_wait(|_| Err(vk::Result::ERROR_OUT_OF_HOST_MEMORY))
            .unwrap_err();
        assert_eq!(
            busy_err,
            VkBackendError::VulkanApi {
                op: "vkDeviceWaitIdle",
                code: vk::Result::ERROR_OUT_OF_HOST_MEMORY.as_raw(),
            }
        );
        assert_eq!(sink_busy.lock().unwrap().error_count, 0);
    }

    #[test]
    fn still_in_flight_and_abandon_unregister_debug_messenger_before_sink_drop() {
        let emit_msg = |loader: &ash::ext::debug_utils::Instance,
                        sev: vk::DebugUtilsMessageSeverityFlagsEXT,
                        msg: &std::ffi::CStr| {
            let data = vk::DebugUtilsMessengerCallbackDataEXT::default().message(msg);
            // SAFETY: `loader` targets a live `VkInstance`; `data` and `msg` live across the call.
            unsafe {
                loader.submit_debug_utils_message(
                    sev,
                    vk::DebugUtilsMessageTypeFlagsEXT::GENERAL,
                    &data,
                );
            }
        };

        // 1. `finish_with_wait` returning `StillInFlight` destroys the debug messenger.
        let ctx1 = VkHeadlessContext::new(&base_config(true)).unwrap();
        let sink1 = Arc::clone(&ctx1.validation_sink);
        let loader1 = ctx1
            .handles()
            .unwrap()
            .debug_utils
            .as_ref()
            .unwrap()
            .0
            .clone();
        emit_msg(
            &loader1,
            vk::DebugUtilsMessageSeverityFlagsEXT::WARNING,
            c"pre_still_in_flight",
        );
        assert_eq!(sink1.lock().unwrap().warning_count, 1);
        let err1 = ctx1
            .finish_with_wait(|_| Err(vk::Result::ERROR_OUT_OF_HOST_MEMORY))
            .unwrap_err();
        assert_eq!(
            err1,
            VkBackendError::VulkanApi {
                op: "vkDeviceWaitIdle",
                code: vk::Result::ERROR_OUT_OF_HOST_MEMORY.as_raw(),
            }
        );
        emit_msg(
            &loader1,
            vk::DebugUtilsMessageSeverityFlagsEXT::ERROR,
            c"post_still_in_flight",
        );
        assert_eq!(sink1.lock().unwrap().error_count, 0);
        assert_eq!(sink1.lock().unwrap().warning_count, 1);

        // 2. Direct `abandon_in_flight` unregisters the debug messenger without calling wait/destroy_device.
        let mut ctx2 = VkHeadlessContext::new(&base_config(true)).unwrap();
        let sink2 = Arc::clone(&ctx2.validation_sink);
        let loader2 = ctx2
            .handles()
            .unwrap()
            .debug_utils
            .as_ref()
            .unwrap()
            .0
            .clone();
        emit_msg(
            &loader2,
            vk::DebugUtilsMessageSeverityFlagsEXT::WARNING,
            c"pre_abandon",
        );
        assert_eq!(sink2.lock().unwrap().warning_count, 1);
        ctx2.abandon_in_flight();
        assert_eq!(ctx2.handles().err(), Some(destroyed_err()));
        drop(ctx2);
        emit_msg(
            &loader2,
            vk::DebugUtilsMessageSeverityFlagsEXT::ERROR,
            c"post_abandon",
        );
        assert_eq!(sink2.lock().unwrap().error_count, 0);
        assert_eq!(sink2.lock().unwrap().warning_count, 1);

        // 3. `destroy_handles_after_idle` destroys all handles immediately without a second wait.
        let mut ctx3 = VkHeadlessContext::new(&base_config(true)).unwrap();
        // SAFETY: Real idle drain before testing `destroy_handles_after_idle`.
        unsafe { ctx3.handles().unwrap().device().unwrap().device_wait_idle() }.unwrap();
        ctx3.destroy_handles_after_idle();
        assert_eq!(ctx3.handles().err(), Some(destroyed_err()));
        assert_eq!(ctx3.finish().unwrap().error_count, 0);
    }

    #[test]
    fn sync_validation_catches_unbarriered_buffer_write_after_write_hazard() {
        use std::ops::BitOr;

        use crate::resources::VkBufferEntry;

        let ctx = VkHeadlessContext::new(&base_config(true)).unwrap();
        let host =
            vk::MemoryPropertyFlags::HOST_VISIBLE.bitor(vk::MemoryPropertyFlags::HOST_COHERENT);
        let src = VkBufferEntry::create(&ctx, 64, vk::BufferUsageFlags::TRANSFER_SRC, host, false)
            .unwrap();
        let dst = VkBufferEntry::create(&ctx, 64, vk::BufferUsageFlags::TRANSFER_DST, host, false)
            .unwrap();
        {
            let h = ctx.handles().unwrap();
            let (dev, cb) = (h.device().unwrap(), h.command_buffer);
            let begin = vk::CommandBufferBeginInfo::default()
                .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT);
            // SAFETY: `cb` is freshly allocated and idle.
            unsafe { dev.begin_command_buffer(cb, &begin) }.unwrap();
            let region = [vk::BufferCopy {
                src_offset: 0,
                dst_offset: 0,
                size: 64,
            }];
            // SAFETY: Intentionally records two overlapping copies to `dst` with no barrier to prove
            // `VK_VALIDATION_FEATURE_ENABLE_SYNCHRONIZATION_VALIDATION_EXT` is active.
            unsafe { dev.cmd_copy_buffer(cb, src.buffer, dst.buffer, &region) };
            // SAFETY: Second unbarriered write to `dst` triggers `SYNC-HAZARD-WRITE-AFTER-WRITE`.
            unsafe { dev.cmd_copy_buffer(cb, src.buffer, dst.buffer, &region) };
            // SAFETY: `cb` is recording outside a render pass.
            unsafe { dev.end_command_buffer(cb) }.unwrap();
            let cbs = [cb];
            let sub = vk::SubmitInfo::default().command_buffers(&cbs);
            // SAFETY: `h.queue` and `cb` belong to `dev`.
            unsafe { dev.queue_submit(h.queue, &[sub], vk::Fence::null()) }.unwrap();
            // SAFETY: Drain queue before destroying test buffers.
            unsafe { dev.queue_wait_idle(h.queue) }.unwrap();
        }
        src.destroy(&ctx);
        dst.destroy(&ctx);
        let report = ctx.validation_report();
        assert!(report.error_count > 0);
        let err = ctx.finish().unwrap_err();
        match err {
            VkBackendError::ValidationError(msg) => {
                assert!(
                    crate::context_probe::is_write_after_write_sync_hazard(&report, &msg),
                    "expected WAW sync hazard, got ids={:?} msg={msg}",
                    report.message_id_names
                );
            }
            other => panic!("expected ValidationError(SYNC-HAZARD), got: {other:?}"),
        }
    }

    #[test]
    fn swapchain_maintenance1_negotiation_and_opt_out_work_cleanly() {
        let cfg = base_config(true);
        let ctx_on = VkHeadlessContext::new(&cfg).unwrap();
        if ctx_on.policy().is_software_renderer {
            assert!(ctx_on.swapchain_maintenance1_enabled());
        }
        assert_eq!(ctx_on.finish().unwrap().error_count, 0);

        let ctx_off = VkHeadlessContext::new_with_maintenance1(&cfg, false).unwrap();
        assert!(!ctx_off.swapchain_maintenance1_enabled());
        assert_eq!(ctx_off.finish().unwrap().error_count, 0);
    }

    #[test]
    fn independent_blend_feature_flag_tracks_logical_device_enablement() {
        let cfg = base_config(true);
        let ctx_on = VkHeadlessContext::new(&cfg).unwrap();
        assert!(ctx_on.independent_blend_enabled());
        assert_eq!(ctx_on.finish().unwrap().error_count, 0);

        let ctx_off = VkHeadlessContext::new_with_independent_blend(&cfg, false).unwrap();
        assert!(!ctx_off.independent_blend_enabled());
        assert_eq!(ctx_off.finish().unwrap().error_count, 0);
    }

    #[test]
    fn depth_stencil_format_probe_and_d24_override_work_cleanly() {
        use std::ops::BitOr;

        use super::depth_stencil_format_features_supported;

        let ds = vk::FormatFeatureFlags::DEPTH_STENCIL_ATTACHMENT;
        let src = vk::FormatFeatureFlags::TRANSFER_SRC;
        let dst = vk::FormatFeatureFlags::TRANSFER_DST;
        assert!(depth_stencil_format_features_supported(
            ds.bitor(src).bitor(dst)
        ));
        assert!(!depth_stencil_format_features_supported(src.bitor(dst)));
        assert!(!depth_stencil_format_features_supported(ds.bitor(dst)));
        assert!(!depth_stencil_format_features_supported(ds.bitor(src)));

        let cfg = base_config(true);
        let ctx_default = VkHeadlessContext::new(&cfg).unwrap();
        assert!(ctx_default.d32_sfloat_s8_supported());
        let hw_d24 = ctx_default.d24_unorm_s8_supported();
        assert_eq!(ctx_default.finish().unwrap().error_count, 0);

        let ctx_no_d24 = VkHeadlessContext::new_with_d24_unorm_s8(&cfg, false).unwrap();
        assert!(!ctx_no_d24.d24_unorm_s8_supported());
        assert!(ctx_no_d24.d32_sfloat_s8_supported());
        assert_eq!(ctx_no_d24.finish().unwrap().error_count, 0);

        let mut ctx_allow_d24 = VkHeadlessContext::new_with_d24_unorm_s8(&cfg, true).unwrap();
        assert_eq!(ctx_allow_d24.d24_unorm_s8_supported(), hw_d24);
        // Exercise both true/false getter branches independent of host GPU native D24 support.
        ctx_allow_d24.d24_unorm_s8_supported = true;
        assert!(ctx_allow_d24.d24_unorm_s8_supported());
        ctx_allow_d24.d24_unorm_s8_supported = false;
        assert!(!ctx_allow_d24.d24_unorm_s8_supported());
        ctx_allow_d24.d32_sfloat_s8_supported = false;
        assert!(!ctx_allow_d24.d32_sfloat_s8_supported());
        ctx_allow_d24.d32_sfloat_s8_supported = true;
        assert!(ctx_allow_d24.d32_sfloat_s8_supported());
        assert_eq!(ctx_allow_d24.finish().unwrap().error_count, 0);
    }

    #[test]
    #[expect(
        clippy::too_many_lines,
        reason = "checks every feature flag against one device"
    )]
    fn w19_device_feature_flags_selection_and_context_getters() {
        use super::{LogicalDeviceFeatureFlags as F, select_enabled_10_features};
        let all_sup = vk::PhysicalDeviceFeatures::default()
            .independent_blend(true)
            .large_points(true)
            .depth_bounds(true)
            .fill_mode_non_solid(true)
            .depth_bias_clamp(true)
            .logic_op(true)
            .depth_clamp(true);
        let none_sup = vk::PhysicalDeviceFeatures::default();

        // None allowed -> none enabled even when all supported; none supported -> none enabled even when all allowed.
        assert_eq!(select_enabled_10_features(F(0), &all_sup).0, F(0));
        assert_eq!(select_enabled_10_features(F::ALL, &none_sup).0, F(0));

        // All allowed + all supported -> all 7 Vulkan 1.0 bits enabled in both bitmask and PhysicalDeviceFeatures.
        let (flags, en10) = select_enabled_10_features(F::ALL, &all_sup);
        assert_eq!(flags, F(0x7F));
        assert_eq!(en10.independent_blend, vk::TRUE);
        assert_eq!(en10.large_points, vk::TRUE);
        assert_eq!(en10.depth_bounds, vk::TRUE);
        assert_eq!(en10.fill_mode_non_solid, vk::TRUE);
        assert_eq!(en10.depth_bias_clamp, vk::TRUE);
        assert_eq!(en10.logic_op, vk::TRUE);
        assert_eq!(en10.depth_clamp, vk::TRUE);

        // Each bit independently gated by both `allow` and `supported`.
        let all_sup_10 = all_sup
            .fragment_stores_and_atomics(true)
            .vertex_pipeline_stores_and_atomics(true)
            .occlusion_query_precise(true);
        for bit in [
            F::INDEPENDENT_BLEND,
            F::LARGE_POINTS,
            F::DEPTH_BOUNDS,
            F::FILL_MODE_NON_SOLID,
            F::DEPTH_BIAS_CLAMP,
            F::LOGIC_OP,
            F::DEPTH_CLAMP,
            F::FRAGMENT_STORES_AND_ATOMICS,
            F::VERTEX_PIPELINE_STORES_AND_ATOMICS,
            F::OCCLUSION_QUERY_PRECISE,
        ] {
            let (only, _) = select_enabled_10_features(F(bit), &all_sup_10);
            assert_eq!(only, F(bit));
            assert!(only.contains(bit));
            let (without, _) = select_enabled_10_features(F::ALL.with(bit, false), &all_sup_10);
            assert!(!without.contains(bit));
        }

        // Pure helper matrix for select_optional_ssbo_atomic_features ([D2], [B7]).
        let sel_opt = super::select_optional_ssbo_atomic_features;
        assert_eq!(
            sel_opt(true, vk::TRUE, vk::TRUE, true, vk::TRUE, vk::TRUE, F::ALL),
            (true, true, true)
        );
        assert_eq!(
            sel_opt(false, vk::TRUE, vk::TRUE, true, vk::TRUE, vk::TRUE, F::ALL),
            (false, true, true)
        );
        assert_eq!(
            sel_opt(true, vk::FALSE, vk::TRUE, true, vk::TRUE, vk::TRUE, F::ALL),
            (false, true, true)
        );
        assert_eq!(
            sel_opt(true, vk::TRUE, vk::FALSE, true, vk::TRUE, vk::TRUE, F::ALL),
            (false, true, true)
        );
        assert_eq!(
            sel_opt(true, vk::TRUE, vk::TRUE, false, vk::TRUE, vk::TRUE, F::ALL),
            (true, false, true)
        );
        assert_eq!(
            sel_opt(true, vk::TRUE, vk::TRUE, true, vk::FALSE, vk::TRUE, F::ALL),
            (true, false, true)
        );
        assert_eq!(
            sel_opt(true, vk::TRUE, vk::TRUE, true, vk::TRUE, vk::FALSE, F::ALL),
            (true, true, false)
        );
        assert_eq!(
            sel_opt(
                true,
                vk::TRUE,
                vk::TRUE,
                true,
                vk::TRUE,
                vk::TRUE,
                F::ALL.with(F::ROBUST_BUFFER_ACCESS2, false)
            ),
            (false, true, true)
        );
        assert_eq!(
            sel_opt(
                true,
                vk::TRUE,
                vk::TRUE,
                true,
                vk::TRUE,
                vk::TRUE,
                F::ALL.with(F::SHADER_BUFFER_F32_ATOMIC_ADD, false)
            ),
            (true, false, true)
        );
        assert_eq!(
            sel_opt(
                true,
                vk::TRUE,
                vk::TRUE,
                true,
                vk::TRUE,
                vk::TRUE,
                F::ALL.with(F::SHADER_BUFFER_I64_ATOMICS, false)
            ),
            (true, true, false)
        );

        // Live context getters reflect both enabled (ALL) and disabled (F(0)) states.
        let cfg = base_config(true);
        let ctx_on = VkHeadlessContext::new(&cfg).unwrap();
        assert!(ctx_on.independent_blend_enabled());
        assert!(ctx_on.large_points_enabled());
        // Software drivers may lack `depthBounds`; the getter must then say so.
        let handles = ctx_on.handles().unwrap();
        // SAFETY: `handles` belongs to the live `ctx_on`, so instance and device are valid.
        let supported = unsafe {
            handles
                .instance
                .get_physical_device_features(handles.physical_device)
        };
        assert_eq!(
            ctx_on.depth_bounds_enabled(),
            supported.depth_bounds == vk::TRUE
        );
        assert!(ctx_on.fill_mode_non_solid_enabled());
        assert!(ctx_on.depth_bias_clamp_enabled());
        assert!(ctx_on.logic_op_enabled());
        assert!(ctx_on.depth_clamp_enabled());
        assert!(ctx_on.robust_buffer_access2_enabled());
        assert!(ctx_on.fragment_stores_and_atomics_enabled());
        assert!(ctx_on.vertex_pipeline_stores_and_atomics_enabled());
        assert!(ctx_on.shader_buffer_f32_atomic_add_enabled());
        assert!(ctx_on.shader_buffer_i64_atomics_enabled());
        assert!(ctx_on.texture_compression_bc_enabled());
        assert!(ctx_on.sampler_anisotropy_enabled());
        assert!(ctx_on.image_cube_array_enabled());
        assert!(ctx_on.shader_image_gather_extended_enabled());
        assert!(ctx_on.sampler_mirror_clamp_to_edge_enabled());
        assert_eq!(ctx_on.finish().unwrap().error_count, 0);

        let ctx_off = VkHeadlessContext::new_with_robust_buffer_access2(&cfg, false).unwrap();
        assert!(!ctx_off.robust_buffer_access2_enabled());
        assert_eq!(ctx_off.finish().unwrap().error_count, 0);

        let ctx_none = VkHeadlessContext::new_internal(&cfg, true, F(0), true).unwrap();
        assert!(!ctx_none.independent_blend_enabled());
        assert!(!ctx_none.large_points_enabled());
        assert!(!ctx_none.depth_bounds_enabled());
        assert!(!ctx_none.fill_mode_non_solid_enabled());
        assert!(!ctx_none.depth_bias_clamp_enabled());
        assert!(!ctx_none.logic_op_enabled());
        assert!(!ctx_none.depth_clamp_enabled());
        assert!(!ctx_none.robust_buffer_access2_enabled());
        assert!(!ctx_none.fragment_stores_and_atomics_enabled());
        assert!(!ctx_none.vertex_pipeline_stores_and_atomics_enabled());
        assert!(!ctx_none.shader_buffer_f32_atomic_add_enabled());
        assert!(!ctx_none.shader_buffer_i64_atomics_enabled());
        assert!(!ctx_none.texture_compression_bc_enabled());
        assert!(!ctx_none.sampler_anisotropy_enabled());
        assert!(!ctx_none.image_cube_array_enabled());
        assert!(!ctx_none.shader_image_gather_extended_enabled());
        assert!(!ctx_none.sampler_mirror_clamp_to_edge_enabled());
        assert_eq!(ctx_none.finish().unwrap().error_count, 0);
    }

    #[test]
    fn w24a_device_feature_flags_storage_image_clip_and_viewport_layer() {
        use super::{
            LogicalDeviceFeatureFlags as F, select_enabled_10_features,
            select_viewport_index_layer_feature,
        };
        assert!(select_viewport_index_layer_feature(
            vk::TRUE,
            vk::TRUE,
            vk::TRUE,
            F::ALL
        ));
        assert!(!select_viewport_index_layer_feature(
            vk::FALSE,
            vk::TRUE,
            vk::TRUE,
            F::ALL
        ));
        assert!(!select_viewport_index_layer_feature(
            vk::TRUE,
            vk::FALSE,
            vk::TRUE,
            F::ALL
        ));
        assert!(!select_viewport_index_layer_feature(
            vk::TRUE,
            vk::TRUE,
            vk::FALSE,
            F::ALL
        ));
        assert!(!select_viewport_index_layer_feature(
            vk::TRUE,
            vk::TRUE,
            vk::TRUE,
            F::ALL.with(F::MULTI_VIEWPORT, false)
        ));
        assert!(!select_viewport_index_layer_feature(
            vk::TRUE,
            vk::TRUE,
            vk::TRUE,
            F::ALL.with(F::SHADER_VIEWPORT_INDEX_LAYER, false)
        ));
        let sup = vk::PhysicalDeviceFeatures::default()
            .shader_storage_image_read_without_format(true)
            .shader_storage_image_write_without_format(true)
            .shader_storage_image_extended_formats(true)
            .shader_clip_distance(true)
            .geometry_shader(true)
            .tessellation_shader(true)
            .multi_viewport(true);
        for bit in [
            F::SHADER_STORAGE_IMAGE_READ_WITHOUT_FORMAT,
            F::SHADER_STORAGE_IMAGE_WRITE_WITHOUT_FORMAT,
            F::SHADER_STORAGE_IMAGE_EXTENDED_FORMATS,
            F::SHADER_CLIP_DISTANCE,
            F::GEOMETRY_SHADER,
            F::TESSELLATION_SHADER,
            F::MULTI_VIEWPORT,
        ] {
            let (only, _) = select_enabled_10_features(F(bit), &sup);
            assert_eq!(only, F(bit));
            let (without, _) = select_enabled_10_features(F::ALL.with(bit, false), &sup);
            assert!(!without.contains(bit));
        }

        let cfg = base_config(true);
        let ctx_on = VkHeadlessContext::new(&cfg).unwrap();
        assert!(ctx_on.shader_viewport_index_layer_enabled());
        assert!(ctx_on.shader_storage_image_read_without_format_enabled());
        assert!(ctx_on.shader_storage_image_write_without_format_enabled());
        assert!(ctx_on.shader_storage_image_extended_formats_enabled());
        assert!(ctx_on.shader_clip_distance_enabled());
        assert!(ctx_on.geometry_shader_enabled());
        assert!(ctx_on.tessellation_shader_enabled());
        assert!(ctx_on.multi_viewport_enabled());
        assert_eq!(ctx_on.finish().unwrap().error_count, 0);

        let ctx_off = VkHeadlessContext::new_internal(&cfg, true, F(0), true).unwrap();
        assert!(!ctx_off.shader_viewport_index_layer_enabled());
        assert!(!ctx_off.shader_storage_image_read_without_format_enabled());
        assert!(!ctx_off.shader_storage_image_write_without_format_enabled());
        assert!(!ctx_off.shader_storage_image_extended_formats_enabled());
        assert!(!ctx_off.shader_clip_distance_enabled());
        assert!(!ctx_off.geometry_shader_enabled());
        assert!(!ctx_off.tessellation_shader_enabled());
        assert!(!ctx_off.multi_viewport_enabled());
        assert_eq!(ctx_off.finish().unwrap().error_count, 0);
    }

    #[test]
    fn w26a1_retry_vk_incomplete_retries_bounded_and_fails_closed() {
        use super::retry_vk_incomplete;

        let mut calls = 0usize;
        let ok_first = retry_vk_incomplete("test_op", || {
            calls += 1;
            Ok::<u32, vk::Result>(42)
        })
        .unwrap();
        assert_eq!(ok_first, 42);
        assert_eq!(calls, 1);

        let mut calls = 0usize;
        let ok_fourth = retry_vk_incomplete("test_op", || {
            calls += 1;
            if calls < 4 {
                Err(vk::Result::INCOMPLETE)
            } else {
                Ok::<u32, vk::Result>(99)
            }
        })
        .unwrap();
        assert_eq!(ok_fourth, 99);
        assert_eq!(calls, 4);

        let mut calls = 0usize;
        let err_exhausted = retry_vk_incomplete("test_op", || {
            calls += 1;
            Err::<u32, vk::Result>(vk::Result::INCOMPLETE)
        })
        .unwrap_err();
        assert_eq!(calls, 4);
        assert!(matches!(
            err_exhausted,
            VkBackendError::VulkanApi {
                op: "test_op",
                code: 5,
            }
        ));

        let mut calls = 0usize;
        let err_fatal = retry_vk_incomplete("test_op", || {
            calls += 1;
            Err::<u32, vk::Result>(vk::Result::ERROR_OUT_OF_HOST_MEMORY)
        })
        .unwrap_err();
        assert_eq!(calls, 1);
        assert!(matches!(
            err_fatal,
            VkBackendError::VulkanApi {
                op: "test_op",
                code: -1,
            }
        ));
    }

    #[test]
    fn rtx_w27a_gpu_adapter_filter_match_and_reject() {
        // Discover the live adapter dynamically (works across AMD, NVIDIA, Intel, and lavapipe),
        // then invert ASCII case + pad with whitespace to prove case-insensitive trimmed matching.
        let probe = VkHeadlessContext::new(&base_config(true)).unwrap();
        let real_name = probe.device_name().to_owned();
        assert_eq!(probe.finish().unwrap().error_count, 0);

        let token = real_name
            .split_whitespace()
            .find(|tok| !tok.is_empty())
            .unwrap_or(real_name.as_str());
        let inverted: String = token
            .chars()
            .map(|c| {
                if c.is_ascii_uppercase() {
                    c.to_ascii_lowercase()
                } else {
                    c.to_ascii_uppercase()
                }
            })
            .collect();
        let padded_filter = format!("  {inverted}  ");

        let match_cfg = VkHeadlessConfig {
            require_validation: true,
            device_name_filter: Some(padded_filter),
            ..VkHeadlessConfig::default()
        };
        let ctx = VkHeadlessContext::new(&match_cfg).unwrap();
        assert!(
            ctx.device_name()
                .to_ascii_lowercase()
                .contains(&token.to_ascii_lowercase())
        );
        let report = ctx.finish().unwrap();
        assert_eq!(report.error_count, 0);

        // Non-existent adapter name fails closed and lists available adapters.
        let miss_cfg = VkHeadlessConfig {
            require_validation: true,
            device_name_filter: Some(s("NonExistentGpuAdapter9999")),
            ..VkHeadlessConfig::default()
        };
        let err = VkHeadlessContext::new(&miss_cfg).unwrap_err();
        assert!(matches!(
            err,
            VkBackendError::ReadbackError(ref msg)
                if msg.contains("NonExistentGpuAdapter9999") && msg.contains("available adapters")
        ));
    }

    #[test]
    fn host_info_sum_device_local_vram_bytes_and_driver_info_pure() {
        let mut props = vk::PhysicalDeviceMemoryProperties {
            memory_heap_count: 3,
            ..Default::default()
        };
        props.memory_heaps[0] = vk::MemoryHeap {
            size: 16 * 1024 * 1024 * 1024,
            flags: vk::MemoryHeapFlags::DEVICE_LOCAL,
        };
        props.memory_heaps[1] = vk::MemoryHeap {
            size: 32 * 1024 * 1024 * 1024,
            flags: vk::MemoryHeapFlags::empty(),
        };
        props.memory_heaps[2] = vk::MemoryHeap {
            size: 256 * 1024 * 1024,
            flags: vk::MemoryHeapFlags::DEVICE_LOCAL,
        };
        // Uncounted trailing heap must be ignored.
        props.memory_heaps[3] = vk::MemoryHeap {
            size: 999 * 1024 * 1024,
            flags: vk::MemoryHeapFlags::DEVICE_LOCAL,
        };
        assert_eq!(
            super::sum_device_local_vram_bytes(&props),
            (16 * 1024 * 1024 * 1024) + (256 * 1024 * 1024)
        );

        let mut sat_props = vk::PhysicalDeviceMemoryProperties {
            memory_heap_count: 2,
            ..Default::default()
        };
        sat_props.memory_heaps[0] = vk::MemoryHeap {
            size: u64::MAX - 10,
            flags: vk::MemoryHeapFlags::DEVICE_LOCAL,
        };
        sat_props.memory_heaps[1] = vk::MemoryHeap {
            size: 100,
            flags: vk::MemoryHeapFlags::DEVICE_LOCAL,
        };
        assert_eq!(super::sum_device_local_vram_bytes(&sat_props), u64::MAX);

        let mut budget = vk::PhysicalDeviceMemoryBudgetPropertiesEXT::default();
        budget.heap_usage[0] = 3 * 1024 * 1024 * 1024;
        budget.heap_budget[0] = 15 * 1024 * 1024 * 1024;
        // Host-only heap must be ignored.
        budget.heap_usage[1] = 9 * 1024 * 1024 * 1024;
        budget.heap_budget[1] = 24 * 1024 * 1024 * 1024;
        budget.heap_usage[2] = 512 * 1024 * 1024;
        budget.heap_budget[2] = 256 * 1024 * 1024;
        let snap = super::sum_device_local_vram_budget(&props, &budget);
        assert_eq!(snap.used_bytes, 3 * 1024 * 1024 * 1024 + 512 * 1024 * 1024);
        assert_eq!(snap.free_bytes, 12 * 1024 * 1024 * 1024 - 256 * 1024 * 1024);

        // Over-budget usage saturates `free_bytes` to zero.
        let mut over = vk::PhysicalDeviceMemoryBudgetPropertiesEXT::default();
        over.heap_usage[0] = 10 * 1024 * 1024 * 1024;
        over.heap_budget[0] = 8 * 1024 * 1024 * 1024;
        assert_eq!(
            super::sum_device_local_vram_budget(&sat_props, &over),
            crate::VramUsageSnapshot {
                used_bytes: 10 * 1024 * 1024 * 1024,
                free_bytes: 0,
                refusals: 0,
            }
        );

        assert_eq!(
            super::format_driver_info("  26.1.1 (AMD proprietary)  ", 0x0080_0001),
            "26.1.1 (AMD proprietary)"
        );
        assert_eq!(super::format_driver_info("   ", 0x0080_0001), "0x00800001");
        assert_eq!(super::format_driver_info("", 0x0000_0000), "0x00000000");

        // Ranking picks Discrete > Integrated > Cpu and preserves first-seen on ties.
        let picked = super::pick_best_probe_candidate(
            vec![
                (1u32, s("Integrated GPU"), crate::DeviceType::IntegratedGpu),
                (2u32, s("Discrete GPU A"), crate::DeviceType::DiscreteGpu),
                (3u32, s("Discrete GPU B"), crate::DeviceType::DiscreteGpu),
                (4u32, s("Software CPU"), crate::DeviceType::Cpu),
            ],
            None,
        )
        .unwrap();
        assert_eq!(picked, (2, s("Discrete GPU A")));

        let filtered = super::pick_best_probe_candidate(
            vec![
                (1u32, s("Integrated GPU"), crate::DeviceType::IntegratedGpu),
                (2u32, s("Discrete GPU A"), crate::DeviceType::DiscreteGpu),
            ],
            Some("integrated"),
        )
        .unwrap();
        assert_eq!(filtered, (1, s("Integrated GPU")));

        let empty_err = super::pick_best_probe_candidate::<u32>(Vec::new(), None).unwrap_err();
        assert_eq!(
            empty_err,
            VkBackendError::MissingBaselineFeature("physical_device_vulkan_1_3")
        );
    }

    #[test]
    fn rtx_host_info_probe_selected_gpu_summary_live() {
        let summary = super::probe_selected_gpu_summary(None).unwrap();
        assert_ne!(summary.device_name, "");
        assert!(summary.api_version_major >= 1);
        assert!(summary.vram_bytes > 0);
        assert_ne!(summary.driver_info, "");

        let token = summary
            .device_name
            .split_whitespace()
            .find(|tok| !tok.is_empty())
            .unwrap_or(summary.device_name.as_str());
        let matched = super::probe_selected_gpu_summary(Some(token)).unwrap();
        assert_eq!(matched.device_name, summary.device_name);

        let err = super::probe_selected_gpu_summary(Some("NonExistentGpuAdapter9999")).unwrap_err();
        assert!(matches!(
            err,
            VkBackendError::ReadbackError(ref msg)
                if msg.contains("NonExistentGpuAdapter9999") && msg.contains("available adapters")
        ));
    }
}
