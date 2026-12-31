//! Vulkan 1.3 validation sink, `VK_EXT_debug_utils` FFI callback, and physical-device probe
//! helpers (`docs/architecture.md` §8.2.1, §8.4).
//!
//! Confines `unsafe` solely to the five pointer/C-string reads inside `debug_utils_callback`
//! (1 `unsafe` op per block with `// SAFETY:`); all version, extension, ranking, and `DeviceFacts`
//! checks run purely without a Vulkan driver.

use std::borrow::Cow;
use std::ffi::{CStr, CString, FromBytesUntilNulError, c_void};
use std::ops::BitOr;
use std::sync::{Arc, Mutex, PoisonError};

use ash::vk;
use vk::DebugUtilsMessageSeverityFlagsEXT as Sev;
use vk::DebugUtilsMessageTypeFlagsEXT as MsgTy;

use crate::{
    DeviceFacts, DeviceFeatureBits as F, DevicePolicy, DeviceType, DriverId, VALIDATION_LAYER_NAME,
    VkBackendError as E, VkExtensionRequests, VulkanApiVersion, evaluate_device_policy,
};

type Res<T> = Result<T, E>;

const MAX_CAPTURED_VALIDATION_MESSAGES: usize = 64;
const MAX_VALIDATION_MESSAGE_BYTES: usize = 1024;

/// Configuration for initializing a Vulkan 1.3 headless context.
#[derive(Debug, Default, Clone, PartialEq, Eq)]
pub struct VkHeadlessConfig {
    pub require_validation: bool,
    pub extra_instance_extensions: Vec<String>,
    pub extra_device_extensions: Vec<String>,
    /// Optional ASCII case-insensitive substring filter for selecting a specific Vulkan adapter
    /// (e.g. `"Radeon"` or `"RTX"`). `None` selects the highest-ranked compatible adapter.
    pub device_name_filter: Option<String>,
}

/// Snapshot of Vulkan validation layer counts and captured messages.
#[derive(Debug, Default, Clone, PartialEq, Eq)]
pub struct ValidationReport {
    pub error_count: u64,
    pub warning_count: u64,
    pub messages: Vec<String>,
    /// Structured `VkDebugUtilsMessengerCallbackDataEXT::pMessageIdName` values captured alongside
    /// errors/warnings (e.g. `SYNC-HAZARD-WRITE-AFTER-WRITE`), independent of prose wording changes
    /// across Validation Layer versions.
    pub message_id_names: Vec<String>,
}

#[derive(Default)]
pub(crate) struct ValidationSinkInner {
    pub(crate) error_count: u64,
    pub(crate) warning_count: u64,
    pub(crate) first_error: Option<String>,
    pub(crate) messages: Vec<String>,
    pub(crate) message_id_names: Vec<String>,
}

pub(crate) fn format_validation_message(id_name: Option<&str>, raw_msg: &str) -> String {
    match id_name.filter(|s| !s.is_empty()) {
        Some(id) if !raw_msg.contains(id) => format!("[{id}] {raw_msg}"),
        _ => raw_msg.to_owned(),
    }
}

#[cfg(test)]
pub(crate) fn is_write_after_write_sync_hazard(report: &ValidationReport, err_msg: &str) -> bool {
    let id_hit = report.message_id_names.iter().any(|id| {
        id.contains("SYNC-HAZARD")
            && (id.contains("WRITE-AFTER-WRITE") || id.contains("WRITE_AFTER_WRITE"))
    });
    let msg_hit = err_msg.contains("WRITE-AFTER-WRITE") || err_msg.contains("WRITE_AFTER_WRITE");
    id_hit || msg_hit
}

/// A warning about a color that a shader writes and a pass does not have. Games do that in every
/// pass of depths alone, and Vulkan drops the color as the console does.
const COLOR_WITHOUT_TARGET: &str = "Undefined-Value-ShaderOutputNotConsumed-DynamicRendering";

impl ValidationSinkInner {
    pub(crate) fn record(&mut self, sev: Sev, id_name: Option<&str>, raw: &str) {
        let is_err = sev.contains(Sev::ERROR);
        if !is_err && id_name == Some(COLOR_WITHOUT_TARGET) {
            return;
        }
        if is_err {
            self.error_count = self.error_count.saturating_add(1);
        } else if sev.contains(Sev::WARNING) {
            self.warning_count = self.warning_count.saturating_add(1);
        } else {
            return;
        }
        let clean_id = id_name.filter(|s| !s.is_empty());
        let formatted = format_validation_message(clean_id, raw);
        let truncated = truncate_utf8(&formatted, MAX_VALIDATION_MESSAGE_BYTES);
        if is_err && self.first_error.is_none() {
            self.first_error = Some(truncated.clone());
        }
        if self.messages.len() < MAX_CAPTURED_VALIDATION_MESSAGES {
            self.messages.push(truncated);
        }
        if let Some(id) = clean_id
            && self.message_id_names.len() < MAX_CAPTURED_VALIDATION_MESSAGES
        {
            self.message_id_names
                .push(truncate_utf8(id, MAX_VALIDATION_MESSAGE_BYTES));
        }
    }

    pub(crate) fn snapshot(&self) -> ValidationReport {
        ValidationReport {
            error_count: self.error_count,
            warning_count: self.warning_count,
            messages: self.messages.clone(),
            message_id_names: self.message_id_names.clone(),
        }
    }

    pub(crate) fn snapshot_with_first_error(&self) -> (ValidationReport, Option<String>) {
        (self.snapshot(), self.first_error.clone())
    }
}

pub(crate) fn truncate_utf8(msg: &str, max_bytes: usize) -> String {
    let mut out = String::new();
    for ch in msg.chars() {
        if out.len().saturating_add(ch.len_utf8()) > max_bytes {
            break;
        }
        out.push(ch);
    }
    out
}

pub(crate) fn check_validation_report(
    report: &ValidationReport,
    first_error: Option<&str>,
) -> Res<()> {
    if report.error_count > 0 {
        let msg = first_error
            .map(str::to_owned)
            .or_else(|| report.messages.first().cloned())
            .unwrap_or_else(|| format!("{} Vulkan validation error(s)", report.error_count));
        return Err(E::ValidationError(msg));
    }
    Ok(())
}

pub(crate) unsafe extern "system" fn debug_utils_callback(
    sev: Sev,
    _ty: MsgTy,
    p_cb: *const vk::DebugUtilsMessengerCallbackDataEXT<'_>,
    p_user: *mut c_void,
) -> vk::Bool32 {
    if p_user.is_null() {
        return vk::FALSE;
    }
    // SAFETY: `p_user` is `Arc::as_ptr(&validation_sink)`; `VkDebugUtilsMessengerEXT` is always
    // destroyed before `validation_sink` drops (both on normal teardown and `StillInFlight` abandon).
    let sink = unsafe { &*p_user.cast::<Mutex<ValidationSinkInner>>() };
    let (id_name, msg) = if p_cb.is_null() {
        (None, Cow::Borrowed("<null callback data>"))
    } else {
        // SAFETY: `p_cb` is non-null and valid for the duration of this Vulkan callback invocation.
        let p_id = unsafe { (*p_cb).p_message_id_name };
        let id = if p_id.is_null() {
            None
        } else {
            // SAFETY: `p_id` is a non-null NUL-terminated C string valid for this callback.
            let cstr = unsafe { CStr::from_ptr(p_id) };
            Some(cstr.to_string_lossy())
        };
        // SAFETY: `p_cb` is non-null and valid for the duration of this Vulkan callback invocation.
        let p_msg = unsafe { (*p_cb).p_message };
        let body = if p_msg.is_null() {
            Cow::Borrowed("<null validation message>")
        } else {
            // SAFETY: `p_msg` is a non-null NUL-terminated C string valid for this callback.
            let cstr = unsafe { CStr::from_ptr(p_msg) };
            cstr.to_string_lossy()
        };
        (id, body)
    };
    sink.lock()
        .unwrap_or_else(PoisonError::into_inner)
        .record(sev, id_name.as_deref(), &msg);
    vk::FALSE
}

pub(crate) fn debug_messenger_info(
    sink: &Arc<Mutex<ValidationSinkInner>>,
) -> vk::DebugUtilsMessengerCreateInfoEXT<'static> {
    vk::DebugUtilsMessengerCreateInfoEXT::default()
        .message_severity(Sev::ERROR.bitor(Sev::WARNING))
        .message_type(
            MsgTy::GENERAL
                .bitor(MsgTy::VALIDATION)
                .bitor(MsgTy::PERFORMANCE),
        )
        .pfn_user_callback(Some(debug_utils_callback))
        // `VkContextHandles::destroy_debug_messenger` always unregisters the messenger before
        // `sink` can drop, including when `vkDeviceWaitIdle` fails with `StillInFlight`.
        .user_data(Arc::as_ptr(sink).cast_mut().cast::<c_void>())
}

pub(crate) const fn vk_err(op: &'static str, code: vk::Result) -> E {
    E::VulkanApi {
        op,
        code: code.as_raw(),
    }
}

pub(crate) fn cstr_str(res: Result<&CStr, FromBytesUntilNulError>) -> String {
    res.map_or_default(|s| s.to_string_lossy().into_owned())
}

pub(crate) fn to_cstrings(names: &[String]) -> Res<Vec<CString>> {
    names
        .iter()
        .map(|s| CString::new(s.as_str()).map_err(|_| E::InvalidExtensionName(s.clone())))
        .collect()
}

pub(crate) const EXT_HEADLESS_SURFACE: &str = "VK_EXT_headless_surface";
pub(crate) const EXT_WIN32_SURFACE: &str = "VK_KHR_win32_surface";
pub(crate) const EXT_GET_SURFACE_CAPS2: &str = "VK_KHR_get_surface_capabilities2";
pub(crate) const EXT_SURFACE_MAINTENANCE1: &str = "VK_EXT_surface_maintenance1";
pub(crate) const EXT_SWAPCHAIN_MAINTENANCE1: &str = "VK_EXT_swapchain_maintenance1";

/// Backing Vulkan WSI surface selected for [`VkHeadlessContext`](crate::VkHeadlessContext).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum HeadlessSurfaceKind {
    /// Direct `VK_EXT_headless_surface` (preferred whenever exposed by the ICD, e.g. Mesa/llvmpipe).
    ExtHeadlessSurface,
    /// Hidden borderless Per-Monitor-V2 Win32 `HWND` over `VK_KHR_win32_surface`
    /// (Windows fallback for physical GPU drivers that omit `VK_EXT_headless_surface`).
    Win32HiddenWindow,
    /// No surface: a driver without any window system, which draws and has no swapchains.
    None,
}

impl HeadlessSurfaceKind {
    /// Canonical Vulkan instance extension name required by this headless surface backend.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::ExtHeadlessSurface => EXT_HEADLESS_SURFACE,
            Self::Win32HiddenWindow => EXT_WIN32_SURFACE,
            Self::None => "none",
        }
    }
}

impl std::fmt::Display for HeadlessSurfaceKind {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.as_str())
    }
}

pub(crate) fn has_name(list: &[String], needle: &str) -> bool {
    list.iter().any(|s| s == needle)
}

/// Selects the headless Vulkan surface extension, preferring `VK_EXT_headless_surface` and
/// falling back to `VK_KHR_win32_surface` only when `allow_win32_fallback` is enabled.
pub(crate) fn select_headless_surface_kind(
    exts: &[String],
    allow_win32_fallback: bool,
) -> Res<HeadlessSurfaceKind> {
    if has_name(exts, EXT_HEADLESS_SURFACE) {
        Ok(HeadlessSurfaceKind::ExtHeadlessSurface)
    } else if allow_win32_fallback {
        if has_name(exts, EXT_WIN32_SURFACE) {
            Ok(HeadlessSurfaceKind::Win32HiddenWindow)
        } else {
            Err(E::MissingBaselineFeature(EXT_WIN32_SURFACE))
        }
    } else {
        Err(E::MissingBaselineFeature(EXT_HEADLESS_SURFACE))
    }
}

/// Selects `VK_KHR_win32_surface` explicitly for an externally owned Win32 `HWND` (never
/// `VK_EXT_headless_surface`), failing closed when `VK_KHR_win32_surface` is absent.
#[cfg(any(windows, test))]
pub(crate) fn select_external_win32_surface_kind(exts: &[String]) -> Res<HeadlessSurfaceKind> {
    if has_name(exts, EXT_WIN32_SURFACE) {
        Ok(HeadlessSurfaceKind::Win32HiddenWindow)
    } else {
        Err(E::MissingBaselineFeature(EXT_WIN32_SURFACE))
    }
}

/// Validates and narrows `(width, height)` to Win32 `i32` pixel coordinates (`1..=max_dim`).
#[cfg(any(windows, test))]
pub(crate) fn validate_win32_window_extent(
    width: u32,
    height: u32,
    max_dim: u32,
) -> Res<(i32, i32)> {
    if width == 0 || height == 0 || width > max_dim || height > max_dim {
        return Err(E::InvalidSwapchainExtent { width, height });
    }
    let Ok(w) = i32::try_from(width) else {
        return Err(E::InvalidSwapchainExtent { width, height });
    };
    let Ok(h) = i32::try_from(height) else {
        return Err(E::InvalidSwapchainExtent { width, height });
    };
    Ok((w, h))
}

pub(crate) fn has_surface_maintenance1_instance_exts(exts: &[String]) -> bool {
    has_name(exts, EXT_GET_SURFACE_CAPS2) && has_name(exts, EXT_SURFACE_MAINTENANCE1)
}

pub(crate) fn has_swapchain_maintenance1_device_ext(exts: &[String]) -> bool {
    has_name(exts, EXT_SWAPCHAIN_MAINTENANCE1)
}

pub(crate) const fn swapchain_maintenance1_feature_ready(
    query_maint1: bool,
    feature_flag: vk::Bool32,
) -> bool {
    query_maint1 && feature_flag == vk::TRUE
}

pub(crate) fn append_unique_ext(list: &mut Vec<String>, ext: &str) {
    if !has_name(list, ext) {
        list.push(ext.to_owned());
    }
}

pub(crate) fn check_instance_api_version(raw: Option<u32>) -> Res<()> {
    let ok = raw
        .map(VulkanApiVersion::from_vk_raw)
        .is_some_and(VulkanApiVersion::meets_baseline_1_3);
    if ok {
        Ok(())
    } else {
        Err(E::MissingBaselineFeature("vulkan_1_3"))
    }
}

#[derive(Clone, Copy)]
#[expect(
    clippy::struct_excessive_bools,
    reason = "each flag is one thing that the installation has or lacks"
)]
pub(crate) struct InstanceAvail {
    pub(crate) val_layer: bool,
    pub(crate) debug: bool,
    pub(crate) headless: bool,
    pub(crate) no_surface: bool,
    pub(crate) layer_settings: bool,
}

/// Lets an application set the options of the validation layer.
pub(crate) const EXT_LAYER_SETTINGS: &str = "VK_EXT_layer_settings";

/// Appends validation-layer instance extensions (such as `VK_EXT_validation_features`) only when
/// `VK_LAYER_KHRONOS_validation` is present in `layers`.
pub(crate) fn merge_layer_extensions(
    layers: &[String],
    mut base_exts: Vec<String>,
    query_val_layer_exts: impl FnOnce() -> Res<Vec<String>>,
) -> Res<Vec<String>> {
    if has_name(layers, VALIDATION_LAYER_NAME) {
        base_exts.extend(query_val_layer_exts()?);
    }
    Ok(base_exts)
}

pub(crate) fn verify_instance_reqs(
    layers: &[String],
    exts: &[String],
    reqs: &VkExtensionRequests,
    val: bool,
    surface_kind: HeadlessSurfaceKind,
) -> Res<InstanceAvail> {
    let avail = InstanceAvail {
        val_layer: has_name(layers, VALIDATION_LAYER_NAME),
        debug: has_name(exts, "VK_EXT_debug_utils"),
        headless: surface_kind == HeadlessSurfaceKind::None
            || has_name(exts, surface_kind.as_str()),
        no_surface: surface_kind == HeadlessSurfaceKind::None,
        layer_settings: val && has_name(exts, EXT_LAYER_SETTINGS),
    };
    if val && !avail.val_layer {
        return Err(E::ValidationLayerUnavailable(VALIDATION_LAYER_NAME));
    }
    if val && !avail.debug {
        return Err(E::ValidationLayerUnavailable("VK_EXT_debug_utils"));
    }
    if val && !has_name(exts, "VK_EXT_validation_features") {
        return Err(E::ValidationLayerUnavailable("VK_EXT_validation_features"));
    }
    for ext in &reqs.instance_extensions {
        if !has_name(exts, ext) {
            let tag = match ext.as_str() {
                "VK_KHR_surface" => "VK_KHR_surface",
                EXT_HEADLESS_SURFACE => EXT_HEADLESS_SURFACE,
                EXT_WIN32_SURFACE => EXT_WIN32_SURFACE,
                _ => "extra_instance_extension",
            };
            return Err(E::MissingBaselineFeature(tag));
        }
    }
    Ok(avail)
}

pub(crate) fn verify_device_exts(avail: &[String], reqs: &[String]) -> Res<()> {
    for ext in reqs {
        if !has_name(avail, ext) {
            let tag = if ext == "VK_KHR_swapchain" {
                "VK_KHR_swapchain"
            } else {
                "extra_device_extension"
            };
            return Err(E::MissingBaselineFeature(tag));
        }
    }
    Ok(())
}

/// Pure physical-device preference ranking (`DiscreteGpu > IntegratedGpu > VirtualGpu > Cpu > Other`).
#[must_use]
pub(crate) const fn physical_device_rank(device_type: DeviceType) -> u8 {
    match device_type {
        DeviceType::DiscreteGpu => 4,
        DeviceType::IntegratedGpu => 3,
        DeviceType::VirtualGpu => 2,
        DeviceType::Cpu => 1,
        DeviceType::Other => 0,
    }
}

pub(crate) fn is_graphics_queue_family(qf: &vk::QueueFamilyProperties) -> bool {
    qf.queue_count > 0 && qf.queue_flags.contains(vk::QueueFlags::GRAPHICS)
}

pub(crate) fn build_device_facts(
    p10: &vk::PhysicalDeviceProperties,
    drv: &vk::PhysicalDeviceDriverProperties<'_>,
    v12: &vk::PhysicalDeviceVulkan12Features<'_>,
    v13: &vk::PhysicalDeviceVulkan13Features<'_>,
    inst: InstanceAvail,
    exts: &[String],
) -> DeviceFacts {
    let api = VulkanApiVersion::from_vk_raw(p10.api_version);
    let flags = [
        (v13.dynamic_rendering == vk::TRUE, F::DYNAMIC_RENDERING),
        (api.meets_baseline_1_3(), F::EXTENDED_DYNAMIC_STATE),
        (v12.timeline_semaphore == vk::TRUE, F::TIMELINE_SEMAPHORE),
        (v13.synchronization2 == vk::TRUE, F::SYNCHRONIZATION2),
        (inst.headless, F::HEADLESS_SURFACE),
        (inst.no_surface, F::NO_SURFACE),
        (has_name(exts, "VK_KHR_swapchain"), F::SWAPCHAIN),
        (inst.debug, F::DEBUG_UTILS),
        (
            has_name(exts, "VK_EXT_external_memory_host"),
            F::EXTERNAL_MEMORY_HOST,
        ),
        (
            has_name(exts, "VK_EXT_graphics_pipeline_library"),
            F::GRAPHICS_PIPELINE_LIBRARY,
        ),
        (inst.val_layer, F::VALIDATION_LAYER_AVAILABLE),
        (
            v12.buffer_device_address == vk::TRUE,
            F::BUFFER_DEVICE_ADDRESS,
        ),
        (v12.descriptor_indexing == vk::TRUE, F::DESCRIPTOR_INDEXING),
    ];
    let features = flags
        .into_iter()
        .fold(F::EMPTY, |acc, (on, b)| if on { acc.union(b) } else { acc });
    DeviceFacts {
        device_name: cstr_str(p10.device_name_as_c_str()),
        vendor_id: p10.vendor_id,
        device_id: p10.device_id,
        device_type: DeviceType::from_vk_raw(u32::try_from(p10.device_type.as_raw()).unwrap_or(0)),
        api_version: api,
        driver_id: DriverId::from_vk_raw(u32::try_from(drv.driver_id.as_raw()).unwrap_or(0)),
        raw_driver_version: p10.driver_version,
        driver_name: cstr_str(drv.driver_name_as_c_str()),
        driver_info: cstr_str(drv.driver_info_as_c_str()),
        max_image_dimension_2d: p10.limits.max_image_dimension2_d,
        max_color_attachments: p10.limits.max_color_attachments,
        features,
    }
}

pub(crate) fn normalize_device_name_filter(filter: Option<&str>) -> Res<Option<String>> {
    let Some(raw) = filter else {
        return Ok(None);
    };
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Err(E::ReadbackError(String::from(
            "invalid --gpu filter: device_name_filter must not be empty or whitespace",
        )));
    }
    Ok(Some(trimmed.to_ascii_lowercase()))
}

pub(crate) fn device_name_matches_filter(device_name: &str, needle_lower: &str) -> bool {
    device_name.to_ascii_lowercase().contains(needle_lower)
}

pub(crate) fn select_physical_device<T>(
    candidates: Vec<(T, DeviceFacts, Vec<String>)>,
    req_exts: &[String],
    val: bool,
    device_name_filter: Option<&str>,
) -> Res<(T, DeviceFacts, DevicePolicy)> {
    let needle_lower = normalize_device_name_filter(device_name_filter)?;
    let mut available_names: Vec<String> = Vec::new();
    let mut matched_any = false;
    let mut best_ok: Option<(u8, T, DeviceFacts, DevicePolicy)> = None;
    let mut best_err: Option<(u8, E)> = None;
    for (payload, facts, exts) in candidates {
        if let Some(needle) = needle_lower.as_deref() {
            available_names.push(facts.device_name.clone());
            if !device_name_matches_filter(&facts.device_name, needle) {
                continue;
            }
            matched_any = true;
        }
        let rank = physical_device_rank(facts.device_type);
        let eval = verify_device_exts(&exts, req_exts)
            .and_then(|()| evaluate_device_policy(&facts, true, val));
        match eval {
            Ok(pol) if best_ok.as_ref().is_none_or(|(r, ..)| rank > *r) => {
                best_ok = Some((rank, payload, facts, pol));
            }
            Err(err) if best_err.as_ref().is_none_or(|(r, _)| rank > *r) => {
                best_err = Some((rank, err));
            }
            Ok(_) | Err(_) => {}
        }
    }
    if let Some((_, p, f, pol)) = best_ok {
        Ok((p, f, pol))
    } else if let Some(raw_filter) = device_name_filter
        && !matched_any
    {
        Err(E::ReadbackError(format!(
            "no Vulkan adapter matched filter `{}`; available adapters: [{}]",
            raw_filter.trim(),
            available_names.join(", ")
        )))
    } else {
        let fallback = E::MissingBaselineFeature("physical_device_vulkan_1_3");
        Err(best_err.map_or(fallback, |(_, err)| err))
    }
}

#[cfg(test)]
mod tests {
    use std::ffi::{CStr, c_char, c_void};
    use std::ptr;
    use std::sync::{Arc, Mutex};

    use ash::vk;
    use viberden_gpu_core::MAX_TARGET_DIMENSION;

    use super::{
        HeadlessSurfaceKind, InstanceAvail, MAX_CAPTURED_VALIDATION_MESSAGES,
        MAX_VALIDATION_MESSAGE_BYTES, ValidationReport, ValidationSinkInner, VkHeadlessConfig,
        build_device_facts, check_instance_api_version, check_validation_report, cstr_str,
        debug_messenger_info, debug_utils_callback, is_graphics_queue_family,
        merge_layer_extensions, physical_device_rank, select_external_win32_surface_kind,
        select_headless_surface_kind, select_physical_device, to_cstrings, truncate_utf8,
        validate_win32_window_extent, verify_device_exts, verify_instance_reqs, vk_err,
    };
    use crate::{
        DeviceFacts, DeviceFeatureBits, DeviceType, DriverId, VALIDATION_LAYER_NAME,
        VkBackendError, VkExtensionRequests, VulkanApiVersion,
    };

    fn s(text: &str) -> String {
        String::from(text)
    }

    fn sample_facts(device_type: DeviceType, features: DeviceFeatureBits) -> DeviceFacts {
        DeviceFacts {
            device_name: s("Test GPU"),
            vendor_id: 0x10005,
            device_id: 0,
            device_type,
            api_version: VulkanApiVersion::from_vk_raw(vk::make_api_version(0, 1, 3, 281)),
            driver_id: DriverId::MesaLlvmpipe,
            raw_driver_version: vk::make_api_version(0, 25, 2, 8),
            driver_name: s("llvmpipe"),
            driver_info: s("Mesa"),
            max_image_dimension_2d: MAX_TARGET_DIMENSION,
            max_color_attachments: 4,
            features,
        }
    }

    fn all_features() -> DeviceFeatureBits {
        [
            DeviceFeatureBits::DYNAMIC_RENDERING,
            DeviceFeatureBits::EXTENDED_DYNAMIC_STATE,
            DeviceFeatureBits::TIMELINE_SEMAPHORE,
            DeviceFeatureBits::SYNCHRONIZATION2,
            DeviceFeatureBits::HEADLESS_SURFACE,
            DeviceFeatureBits::SWAPCHAIN,
            DeviceFeatureBits::DEBUG_UTILS,
            DeviceFeatureBits::EXTERNAL_MEMORY_HOST,
            DeviceFeatureBits::GRAPHICS_PIPELINE_LIBRARY,
            DeviceFeatureBits::VALIDATION_LAYER_AVAILABLE,
            DeviceFeatureBits::BUFFER_DEVICE_ADDRESS,
            DeviceFeatureBits::DESCRIPTOR_INDEXING,
        ]
        .into_iter()
        .fold(DeviceFeatureBits::EMPTY, DeviceFeatureBits::union)
    }

    #[test]
    fn config_and_pure_helpers_validate_versions_cstrings_queues_and_rank() {
        let cfg = VkHeadlessConfig {
            require_validation: true,
            extra_instance_extensions: vec![s("VK_EXT_a")],
            extra_device_extensions: vec![s("VK_EXT_b")],
            device_name_filter: None,
        };
        assert_eq!(cfg.clone(), cfg);

        assert_eq!(
            vk_err("vkOp", vk::Result::ERROR_DEVICE_LOST),
            VkBackendError::VulkanApi {
                op: "vkOp",
                code: vk::Result::ERROR_DEVICE_LOST.as_raw(),
            }
        );

        assert_eq!(cstr_str(Ok(c"hello")), "hello");
        assert_eq!(cstr_str(CStr::from_bytes_until_nul(b"abc")), "");

        let cstrs = to_cstrings(&[s("VK_KHR_surface")]).unwrap();
        assert_eq!(cstrs.len(), 1);
        assert_eq!(cstrs[0].to_str().unwrap(), "VK_KHR_surface");
        assert_eq!(
            to_cstrings(&[s("bad\0ext")]),
            Err(VkBackendError::InvalidExtensionName(s("bad\0ext")))
        );

        assert_eq!(
            check_instance_api_version(None),
            Err(VkBackendError::MissingBaselineFeature("vulkan_1_3"))
        );
        assert_eq!(
            check_instance_api_version(Some(vk::make_api_version(0, 1, 2, 299))),
            Err(VkBackendError::MissingBaselineFeature("vulkan_1_3"))
        );
        assert_eq!(
            check_instance_api_version(Some(vk::make_api_version(0, 1, 3, 0))),
            Ok(())
        );
        assert_eq!(
            check_instance_api_version(Some(vk::make_api_version(0, 1, 4, 0))),
            Ok(())
        );

        let q_zero = vk::QueueFamilyProperties::default()
            .queue_count(0)
            .queue_flags(vk::QueueFlags::GRAPHICS);
        let q_compute = vk::QueueFamilyProperties::default()
            .queue_count(1)
            .queue_flags(vk::QueueFlags::COMPUTE);
        let q_gfx = vk::QueueFamilyProperties::default()
            .queue_count(1)
            .queue_flags(vk::QueueFlags::GRAPHICS);
        assert!(!is_graphics_queue_family(&q_zero));
        assert!(!is_graphics_queue_family(&q_compute));
        assert!(is_graphics_queue_family(&q_gfx));

        assert_eq!(physical_device_rank(DeviceType::DiscreteGpu), 4);
        assert_eq!(physical_device_rank(DeviceType::IntegratedGpu), 3);
        assert_eq!(physical_device_rank(DeviceType::VirtualGpu), 2);
        assert_eq!(physical_device_rank(DeviceType::Cpu), 1);
        assert_eq!(physical_device_rank(DeviceType::Other), 0);
    }

    #[test]
    fn headless_surface_selection_and_win32_extent_validation_fail_closed() {
        let head = s("VK_EXT_headless_surface");
        let win32 = s("VK_KHR_win32_surface");
        let surf = s("VK_KHR_surface");

        assert_eq!(
            HeadlessSurfaceKind::ExtHeadlessSurface.as_str(),
            "VK_EXT_headless_surface"
        );
        assert_eq!(
            HeadlessSurfaceKind::Win32HiddenWindow.as_str(),
            "VK_KHR_win32_surface"
        );
        assert_eq!(
            HeadlessSurfaceKind::ExtHeadlessSurface.to_string(),
            "VK_EXT_headless_surface"
        );
        assert_eq!(
            HeadlessSurfaceKind::Win32HiddenWindow.to_string(),
            "VK_KHR_win32_surface"
        );

        // Prefers VK_EXT_headless_surface whenever exposed, even when Win32 fallback is allowed.
        for allow_win32 in [false, true] {
            assert_eq!(
                select_headless_surface_kind(
                    &[surf.clone(), head.clone(), win32.clone()],
                    allow_win32,
                ),
                Ok(HeadlessSurfaceKind::ExtHeadlessSurface)
            );
        }
        // External Win32 HWND selection requires VK_KHR_win32_surface and never selects headless.
        assert_eq!(
            select_external_win32_surface_kind(&[surf.clone(), head.clone(), win32.clone()]),
            Ok(HeadlessSurfaceKind::Win32HiddenWindow)
        );
        assert_eq!(
            select_external_win32_surface_kind(&[surf.clone(), head.clone()]),
            Err(VkBackendError::MissingBaselineFeature(
                "VK_KHR_win32_surface"
            ))
        );

        // Falls back to Win32 hidden window only when allow_win32_fallback is enabled.
        assert_eq!(
            select_headless_surface_kind(&[surf.clone(), win32.clone()], true),
            Ok(HeadlessSurfaceKind::Win32HiddenWindow)
        );
        assert_eq!(
            select_headless_surface_kind(&[surf.clone(), win32], false),
            Err(VkBackendError::MissingBaselineFeature(
                "VK_EXT_headless_surface"
            ))
        );
        // Neither surface available fails closed with the platform-appropriate missing tag.
        assert_eq!(
            select_headless_surface_kind(std::slice::from_ref(&surf), true),
            Err(VkBackendError::MissingBaselineFeature(
                "VK_KHR_win32_surface"
            ))
        );
        assert_eq!(
            select_headless_surface_kind(&[surf], false),
            Err(VkBackendError::MissingBaselineFeature(
                "VK_EXT_headless_surface"
            ))
        );

        // Win32 window extent validation enforces 1..=min(max_dim, i32::MAX).
        assert_eq!(validate_win32_window_extent(1, 1, 8192), Ok((1, 1)));
        assert_eq!(
            validate_win32_window_extent(8192, 4096, 8192),
            Ok((8192, 4096))
        );
        assert_eq!(
            validate_win32_window_extent(4096, 8192, 8192),
            Ok((4096, 8192))
        );
        let max_i32 = u32::try_from(i32::MAX).unwrap();
        assert_eq!(
            validate_win32_window_extent(max_i32, 64, u32::MAX),
            Ok((i32::MAX, 64))
        );
        assert_eq!(
            validate_win32_window_extent(64, max_i32, u32::MAX),
            Ok((64, i32::MAX))
        );
        let over_i32 = max_i32.saturating_add(1);
        for (w, h, max_d) in [
            (0, 64, 8192),
            (64, 0, 8192),
            (8193, 64, 8192),
            (64, 8193, 8192),
            (over_i32, 64, u32::MAX),
            (64, over_i32, u32::MAX),
        ] {
            assert_eq!(
                validate_win32_window_extent(w, h, max_d),
                Err(VkBackendError::InvalidSwapchainExtent {
                    width: w,
                    height: h
                })
            );
        }
    }

    #[test]
    fn verify_instance_and_device_requirements_fail_closed() {
        let reqs_val =
            VkExtensionRequests::for_session(true, true, &["VK_EXT_custom"], &[]).unwrap();
        let reqs_noval = VkExtensionRequests::for_session(true, false, &[], &[]).unwrap();
        let all_layers = vec![s(VALIDATION_LAYER_NAME)];
        let (surf, head, dbg, vfeat, custom) = (
            s("VK_KHR_surface"),
            s("VK_EXT_headless_surface"),
            s("VK_EXT_debug_utils"),
            s("VK_EXT_validation_features"),
            s("VK_EXT_custom"),
        );
        let all_exts = vec![
            surf.clone(),
            head.clone(),
            dbg.clone(),
            vfeat.clone(),
            custom,
        ];
        let k_head = HeadlessSurfaceKind::ExtHeadlessSurface;

        let ok = verify_instance_reqs(&all_layers, &all_exts, &reqs_val, true, k_head).unwrap();
        assert!(ok.val_layer && ok.debug && ok.headless && !ok.layer_settings);
        let with_settings: Vec<String> = all_exts
            .iter()
            .cloned()
            .chain([s("VK_EXT_layer_settings")])
            .collect();
        for val in [true, false] {
            let ok = verify_instance_reqs(&all_layers, &with_settings, &reqs_val, val, k_head);
            assert_eq!(ok.unwrap().layer_settings, val);
        }
        assert_eq!(
            verify_instance_reqs(&[], &all_exts, &reqs_val, true, k_head).err(),
            Some(VkBackendError::ValidationLayerUnavailable(
                VALIDATION_LAYER_NAME
            ))
        );
        assert_eq!(
            verify_instance_reqs(
                &all_layers,
                &[surf.clone(), head.clone(), vfeat.clone()],
                &reqs_val,
                true,
                k_head,
            )
            .err(),
            Some(VkBackendError::ValidationLayerUnavailable(
                "VK_EXT_debug_utils"
            ))
        );
        assert_eq!(
            verify_instance_reqs(
                &all_layers,
                &[surf.clone(), head.clone(), dbg.clone()],
                &reqs_val,
                true,
                k_head,
            )
            .err(),
            Some(VkBackendError::ValidationLayerUnavailable(
                "VK_EXT_validation_features"
            ))
        );
        assert_eq!(
            verify_instance_reqs(
                &all_layers,
                &[dbg.clone(), vfeat.clone()],
                &reqs_val,
                true,
                k_head,
            )
            .err(),
            Some(VkBackendError::MissingBaselineFeature("VK_KHR_surface"))
        );
        assert_eq!(
            verify_instance_reqs(
                &all_layers,
                &[surf.clone(), dbg.clone(), vfeat.clone()],
                &reqs_val,
                true,
                k_head,
            )
            .err(),
            Some(VkBackendError::MissingBaselineFeature(
                "VK_EXT_headless_surface"
            ))
        );
        assert_eq!(
            verify_instance_reqs(
                &all_layers,
                &[surf.clone(), head.clone(), dbg, vfeat],
                &reqs_val,
                true,
                k_head,
            )
            .err(),
            Some(VkBackendError::MissingBaselineFeature(
                "extra_instance_extension"
            ))
        );

        let no_val = verify_instance_reqs(&[], &[surf, head], &reqs_noval, false, k_head).unwrap();
        assert!(!no_val.val_layer && !no_val.debug && no_val.headless);
    }

    #[test]
    fn verify_win32_instance_and_device_requirements_fail_closed() {
        let reqs_win32 =
            VkExtensionRequests::for_session(false, false, &["VK_KHR_win32_surface"], &[]).unwrap();
        let (surf, win32) = (s("VK_KHR_surface"), s("VK_KHR_win32_surface"));
        let k_win = HeadlessSurfaceKind::Win32HiddenWindow;

        let ok_win32 =
            verify_instance_reqs(&[], &[surf.clone(), win32], &reqs_win32, false, k_win).unwrap();
        assert!(!ok_win32.val_layer && !ok_win32.debug && ok_win32.headless);
        assert_eq!(
            verify_instance_reqs(&[], std::slice::from_ref(&surf), &reqs_win32, false, k_win).err(),
            Some(VkBackendError::MissingBaselineFeature(
                "VK_KHR_win32_surface"
            ))
        );

        assert_eq!(
            verify_device_exts(
                &[s("VK_KHR_swapchain"), s("VK_EXT_foo")],
                &[s("VK_KHR_swapchain"), s("VK_EXT_foo")]
            ),
            Ok(())
        );
        assert_eq!(
            verify_device_exts(&[], &[s("VK_KHR_swapchain")]),
            Err(VkBackendError::MissingBaselineFeature("VK_KHR_swapchain"))
        );
        assert_eq!(
            verify_device_exts(
                &[s("VK_KHR_swapchain")],
                &[s("VK_KHR_swapchain"), s("VK_EXT_missing")]
            ),
            Err(VkBackendError::MissingBaselineFeature(
                "extra_device_extension"
            ))
        );
    }

    #[test]
    fn merge_layer_extensions_queries_validation_layer_only_when_present() {
        let skipped = merge_layer_extensions(&[], vec![s("VK_KHR_surface")], || {
            Err(VkBackendError::ValidationLayerUnavailable("must_not_run"))
        })
        .unwrap();
        assert_eq!(skipped, vec![s("VK_KHR_surface")]);

        let layers = vec![s(VALIDATION_LAYER_NAME)];
        let merged = merge_layer_extensions(&layers, vec![s("VK_KHR_surface")], || {
            Ok(vec![s("VK_EXT_validation_features")])
        })
        .unwrap();
        assert_eq!(
            merged,
            vec![s("VK_KHR_surface"), s("VK_EXT_validation_features")]
        );
    }

    #[test]
    fn build_device_facts_populates_all_twelve_feature_bits_and_fields() {
        let mut p10 = vk::PhysicalDeviceProperties {
            api_version: vk::make_api_version(0, 1, 3, 281),
            driver_version: vk::make_api_version(0, 25, 2, 8),
            vendor_id: 0x10005,
            device_id: 0x42,
            device_type: vk::PhysicalDeviceType::CPU,
            ..Default::default()
        };
        p10.limits.max_image_dimension2_d = 16_384;
        p10.limits.max_color_attachments = 8;
        for (dst, &src) in p10.device_name.iter_mut().zip(b"MockPipe\0") {
            *dst = c_char::from(src.cast_signed());
        }

        let mut drv = vk::PhysicalDeviceDriverProperties {
            driver_id: vk::DriverId::MESA_LLVMPIPE,
            ..Default::default()
        };
        for (dst, &src) in drv.driver_name.iter_mut().zip(b"llvmpipe\0") {
            *dst = c_char::from(src.cast_signed());
        }
        for (dst, &src) in drv.driver_info.iter_mut().zip(b"Mesa 25.2.8\0") {
            *dst = c_char::from(src.cast_signed());
        }

        let mut p12_api = p10;
        p12_api.api_version = vk::make_api_version(0, 1, 2, 0);
        let empty = build_device_facts(
            &p12_api,
            &drv,
            &vk::PhysicalDeviceVulkan12Features::default(),
            &vk::PhysicalDeviceVulkan13Features::default(),
            InstanceAvail {
                val_layer: false,
                debug: false,
                headless: false,
                no_surface: false,
                layer_settings: false,
            },
            &[],
        );
        assert_eq!(empty.features, DeviceFeatureBits::EMPTY);

        let v12 = vk::PhysicalDeviceVulkan12Features::default()
            .timeline_semaphore(true)
            .buffer_device_address(true)
            .descriptor_indexing(true);
        let v13 = vk::PhysicalDeviceVulkan13Features::default()
            .dynamic_rendering(true)
            .synchronization2(true);
        let inst = InstanceAvail {
            val_layer: true,
            debug: true,
            headless: true,
            no_surface: false,
            layer_settings: false,
        };
        let exts = vec![
            s("VK_KHR_swapchain"),
            s("VK_EXT_external_memory_host"),
            s("VK_EXT_graphics_pipeline_library"),
        ];
        let full = build_device_facts(&p10, &drv, &v12, &v13, inst, &exts);
        assert_eq!(full.device_name, "MockPipe");
        assert_eq!(full.vendor_id, 0x10005);
        assert_eq!(full.device_id, 0x42);
        assert_eq!(full.device_type, DeviceType::Cpu);
        assert_eq!(full.driver_id, DriverId::MesaLlvmpipe);
        assert_eq!(full.driver_name, "llvmpipe");
        assert_eq!(full.driver_info, "Mesa 25.2.8");
        assert_eq!(full.max_image_dimension_2d, 16_384);
        assert_eq!(full.max_color_attachments, 8);
        assert_eq!(full.features, all_features());
    }

    #[test]
    fn select_physical_device_ranks_candidates_and_propagates_best_error() {
        let reqs = vec![s("VK_KHR_swapchain")];
        let exts = vec![s("VK_KHR_swapchain")];

        assert_eq!(
            select_physical_device::<u32>(Vec::new(), &reqs, true, None),
            Err(VkBackendError::MissingBaselineFeature(
                "physical_device_vulkan_1_3"
            ))
        );

        let (id, _, _) = select_physical_device(
            vec![
                (
                    10_u32,
                    sample_facts(DeviceType::Cpu, all_features()),
                    exts.clone(),
                ),
                (
                    20_u32,
                    sample_facts(DeviceType::DiscreteGpu, all_features()),
                    exts.clone(),
                ),
                (
                    30_u32,
                    sample_facts(DeviceType::DiscreteGpu, all_features()),
                    exts.clone(),
                ),
                (
                    40_u32,
                    sample_facts(DeviceType::IntegratedGpu, all_features()),
                    exts.clone(),
                ),
            ],
            &reqs,
            true,
            None,
        )
        .unwrap();
        assert_eq!(id, 20);

        let (fallback_id, _, _) = select_physical_device(
            vec![
                (
                    1_u32,
                    sample_facts(DeviceType::DiscreteGpu, DeviceFeatureBits::EMPTY),
                    exts.clone(),
                ),
                (
                    2_u32,
                    sample_facts(DeviceType::Cpu, all_features()),
                    exts.clone(),
                ),
            ],
            &reqs,
            true,
            None,
        )
        .unwrap();
        assert_eq!(fallback_id, 2);

        let err = select_physical_device(
            vec![
                (
                    1_u32,
                    sample_facts(
                        DeviceType::Cpu,
                        all_features().difference(DeviceFeatureBits::TIMELINE_SEMAPHORE),
                    ),
                    exts.clone(),
                ),
                (
                    2_u32,
                    sample_facts(DeviceType::DiscreteGpu, all_features()),
                    vec![],
                ),
                (
                    3_u32,
                    sample_facts(
                        DeviceType::DiscreteGpu,
                        all_features().difference(DeviceFeatureBits::DYNAMIC_RENDERING),
                    ),
                    exts,
                ),
            ],
            &reqs,
            true,
            None,
        )
        .unwrap_err();
        assert_eq!(
            err,
            VkBackendError::MissingBaselineFeature("VK_KHR_swapchain")
        );
    }

    #[test]
    fn w27a_device_name_filter_selects_and_fails_closed() {
        let reqs = vec![s("VK_KHR_swapchain")];
        let exts = vec![s("VK_KHR_swapchain")];

        let mut amd = sample_facts(DeviceType::DiscreteGpu, all_features());
        amd.device_name = s("AMD Radeon RX 9070 XT");
        let mut intel = sample_facts(DeviceType::IntegratedGpu, all_features());
        intel.device_name = s("Intel Arc Graphics");
        let cands = vec![
            (1_u32, amd.clone(), exts.clone()),
            (2_u32, intel.clone(), exts.clone()),
        ];

        // Case-insensitive substring match with surrounding whitespace selects matching adapter
        // even if lower rank than another adapter.
        let (picked, facts, _) =
            select_physical_device(cands.clone(), &reqs, true, Some("  intel arc  ")).unwrap();
        assert_eq!(picked, 2);
        assert_eq!(facts.device_name, "Intel Arc Graphics");

        let (picked_amd, _, _) =
            select_physical_device(cands.clone(), &reqs, true, Some("radeon")).unwrap();
        assert_eq!(picked_amd, 1);

        // Empty or whitespace-only filter fails closed.
        for empty in ["", "   \t "] {
            let err = select_physical_device(cands.clone(), &reqs, true, Some(empty)).unwrap_err();
            assert!(matches!(err, VkBackendError::ReadbackError(ref msg) if msg.contains("empty")));
        }

        // Unmatched filter fails closed and lists available adapters.
        let miss = select_physical_device(cands, &reqs, true, Some("NonExistentGpu")).unwrap_err();
        assert!(matches!(
            miss,
            VkBackendError::ReadbackError(ref msg)
                if msg.contains("NonExistentGpu")
                    && msg.contains("AMD Radeon RX 9070 XT")
                    && msg.contains("Intel Arc Graphics")
        ));

        // Matched adapter that fails policy still propagates its policy error (not "no adapter matched").
        let mut bad_amd = sample_facts(DeviceType::DiscreteGpu, DeviceFeatureBits::EMPTY);
        bad_amd.device_name = s("AMD Radeon Broken");
        let bad_err =
            select_physical_device(vec![(1_u32, bad_amd, exts)], &reqs, true, Some("Broken"))
                .unwrap_err();
        assert!(!matches!(bad_err, VkBackendError::ReadbackError(_)));
    }

    #[test]
    fn validation_sink_truncation_and_callback_guards() {
        assert_eq!(truncate_utf8("abcd", 4), "abcd");
        assert_eq!(truncate_utf8("abcde", 4), "abcd");
        assert_eq!(truncate_utf8("aé", 2), "a");
        assert_eq!(truncate_utf8("aé", 3), "aé");
        assert_eq!(truncate_utf8("x🦀", 4), "x");
        assert_eq!(truncate_utf8("x🦀", 5), "x🦀");

        let sink = Arc::new(Mutex::new(ValidationSinkInner::default()));
        let info = debug_messenger_info(&sink);
        assert_eq!(
            info.message_severity,
            vk::DebugUtilsMessageSeverityFlagsEXT::ERROR
                | vk::DebugUtilsMessageSeverityFlagsEXT::WARNING
        );
        assert_eq!(
            info.message_type,
            vk::DebugUtilsMessageTypeFlagsEXT::GENERAL
                | vk::DebugUtilsMessageTypeFlagsEXT::VALIDATION
                | vk::DebugUtilsMessageTypeFlagsEXT::PERFORMANCE
        );
        let cb_fn = info.pfn_user_callback.unwrap();
        assert!(!info.p_user_data.is_null());

        let cb_null_msg = vk::DebugUtilsMessengerCallbackDataEXT::default();
        let r_null_user =
            // SAFETY: Direct unit test of null `p_user_data` guard.
            unsafe {
                cb_fn(
                    vk::DebugUtilsMessageSeverityFlagsEXT::ERROR,
                    vk::DebugUtilsMessageTypeFlagsEXT::VALIDATION,
                    &raw const cb_null_msg,
                    ptr::null_mut(),
                )
            };
        assert_eq!(r_null_user, vk::FALSE);

        let r_null_msg =
            // SAFETY: `cb_null_msg` and `info.p_user_data` are valid; tests null `p_message`.
            unsafe {
                cb_fn(
                    vk::DebugUtilsMessageSeverityFlagsEXT::WARNING,
                    vk::DebugUtilsMessageTypeFlagsEXT::VALIDATION,
                    &raw const cb_null_msg,
                    info.p_user_data,
                )
            };
        assert_eq!(r_null_msg, vk::FALSE);
        assert_eq!(sink.lock().unwrap().first_error, None);

        let r_null_cb =
            // SAFETY: Direct unit test of null `p_callback_data` recording severity.
            unsafe {
                cb_fn(
                    vk::DebugUtilsMessageSeverityFlagsEXT::ERROR,
                    vk::DebugUtilsMessageTypeFlagsEXT::VALIDATION,
                    ptr::null(),
                    info.p_user_data,
                )
            };
        assert_eq!(r_null_cb, vk::FALSE);

        let cb_info = vk::DebugUtilsMessengerCallbackDataEXT::default().message(c"ignored info");
        let r_info =
            // SAFETY: `cb_info` and `info.p_user_data` are valid pointers.
            unsafe {
                cb_fn(
                    vk::DebugUtilsMessageSeverityFlagsEXT::INFO,
                    vk::DebugUtilsMessageTypeFlagsEXT::GENERAL,
                    &raw const cb_info,
                    info.p_user_data,
                )
            };
        assert_eq!(r_info, vk::FALSE);

        let long_msg = format!("{}\0", "E".repeat(MAX_VALIDATION_MESSAGE_BYTES + 32));
        let long_cstr = CStr::from_bytes_with_nul(long_msg.as_bytes()).unwrap();
        let cb_err = vk::DebugUtilsMessengerCallbackDataEXT::default().message(long_cstr);
        for _ in 0..(MAX_CAPTURED_VALIDATION_MESSAGES + 5) {
            // SAFETY: `cb_err` and `info.p_user_data` are valid pointers.
            let rc = unsafe {
                cb_fn(
                    vk::DebugUtilsMessageSeverityFlagsEXT::ERROR,
                    vk::DebugUtilsMessageTypeFlagsEXT::VALIDATION,
                    &raw const cb_err,
                    info.p_user_data,
                )
            };
            assert_eq!(rc, vk::FALSE);
        }

        let (report, first_err) = sink.lock().unwrap().snapshot_with_first_error();
        assert_eq!(report.warning_count, 1);
        assert_eq!(
            report.error_count,
            u64::try_from(MAX_CAPTURED_VALIDATION_MESSAGES + 6).unwrap()
        );
        assert_eq!(report.messages.len(), MAX_CAPTURED_VALIDATION_MESSAGES);
        assert_eq!(report.messages[0], "<null validation message>");
        assert_eq!(report.messages[1], "<null callback data>");
        assert_eq!(report.messages[2].len(), MAX_VALIDATION_MESSAGE_BYTES);
        assert_eq!(first_err.as_deref(), Some("<null callback data>"));
        assert_eq!(
            check_validation_report(&report, first_err.as_deref()),
            Err(VkBackendError::ValidationError(s("<null callback data>")))
        );
    }

    #[test]
    fn validation_report_and_poisoned_mutex_recovery() {
        assert_eq!(
            check_validation_report(
                &ValidationReport {
                    error_count: 0,
                    warning_count: 3,
                    messages: vec![s("warn")],
                    message_id_names: Vec::new(),
                },
                None,
            ),
            Ok(())
        );
        assert_eq!(
            check_validation_report(
                &ValidationReport {
                    error_count: 1,
                    warning_count: 1,
                    messages: vec![s("warn"), s("first_err")],
                    message_id_names: Vec::new(),
                },
                Some("first_err"),
            ),
            Err(VkBackendError::ValidationError(s("first_err")))
        );
        assert_eq!(
            check_validation_report(
                &ValidationReport {
                    error_count: 1,
                    warning_count: 0,
                    messages: vec![s("fallback_msg")],
                    message_id_names: Vec::new(),
                },
                None,
            ),
            Err(VkBackendError::ValidationError(s("fallback_msg")))
        );
        assert_eq!(
            check_validation_report(
                &ValidationReport {
                    error_count: 2,
                    warning_count: 0,
                    messages: Vec::new(),
                    message_id_names: Vec::new(),
                },
                None,
            ),
            Err(VkBackendError::ValidationError(s(
                "2 Vulkan validation error(s)"
            )))
        );

        let poisoned = Arc::new(Mutex::new(ValidationSinkInner::default()));
        let p2 = Arc::clone(&poisoned);
        let _ = std::panic::catch_unwind(move || {
            let _g = p2.lock().unwrap();
            panic!("intentional poison");
        });
        let p_data = Arc::as_ptr(&poisoned).cast_mut().cast::<c_void>();
        let cb_after = vk::DebugUtilsMessengerCallbackDataEXT::default().message(c"after poison");
        // SAFETY: `cb_after` and `p_data` are valid pointers.
        let rc = unsafe {
            debug_utils_callback(
                vk::DebugUtilsMessageSeverityFlagsEXT::ERROR,
                vk::DebugUtilsMessageTypeFlagsEXT::VALIDATION,
                &raw const cb_after,
                p_data,
            )
        };
        assert_eq!(rc, vk::FALSE);
        let (p_rep, p_first) = poisoned
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .snapshot_with_first_error();
        assert_eq!(p_rep.error_count, 1);
        assert_eq!(p_rep.messages, vec![s("after poison")]);
        assert_eq!(p_first.as_deref(), Some("after poison"));
    }

    #[test]
    fn debug_callback_captures_message_id_name_and_classifies_waw_hazards() {
        use super::{format_validation_message, is_write_after_write_sync_hazard};

        assert_eq!(format_validation_message(None, "plain"), "plain");
        assert_eq!(format_validation_message(Some(""), "plain"), "plain");
        assert_eq!(
            format_validation_message(Some("SYNC-HAZARD-WRITE-AFTER-WRITE"), "WRITE_AFTER_WRITE"),
            "[SYNC-HAZARD-WRITE-AFTER-WRITE] WRITE_AFTER_WRITE"
        );
        assert_eq!(
            format_validation_message(
                Some("SYNC-HAZARD-WRITE-AFTER-WRITE"),
                "[ SYNC-HAZARD-WRITE-AFTER-WRITE ] msg"
            ),
            "[ SYNC-HAZARD-WRITE-AFTER-WRITE ] msg"
        );

        let sink = Arc::new(Mutex::new(ValidationSinkInner::default()));
        let info = debug_messenger_info(&sink);
        let cb_fn = info.pfn_user_callback.unwrap();
        let cb_with_id = vk::DebugUtilsMessengerCallbackDataEXT::default()
            .message_id_name(c"SYNC-HAZARD-WRITE-AFTER-WRITE")
            .message(c"WRITE_AFTER_WRITE hazard detected");
        // SAFETY: `cb_with_id` and `info.p_user_data` are valid pointers.
        let rc = unsafe {
            cb_fn(
                vk::DebugUtilsMessageSeverityFlagsEXT::ERROR,
                vk::DebugUtilsMessageTypeFlagsEXT::VALIDATION,
                &raw const cb_with_id,
                info.p_user_data,
            )
        };
        assert_eq!(rc, vk::FALSE);

        let cb_empty_id = vk::DebugUtilsMessengerCallbackDataEXT::default()
            .message_id_name(c"")
            .message(c"empty id warn");
        // SAFETY: `cb_empty_id` and `info.p_user_data` are valid pointers.
        let _ = unsafe {
            cb_fn(
                vk::DebugUtilsMessageSeverityFlagsEXT::WARNING,
                vk::DebugUtilsMessageTypeFlagsEXT::VALIDATION,
                &raw const cb_empty_id,
                info.p_user_data,
            )
        };

        let (rep, first_err) = sink.lock().unwrap().snapshot_with_first_error();
        assert_eq!(
            rep.message_id_names,
            vec![s("SYNC-HAZARD-WRITE-AFTER-WRITE")]
        );
        assert_eq!(
            first_err.as_deref(),
            Some("[SYNC-HAZARD-WRITE-AFTER-WRITE] WRITE_AFTER_WRITE hazard detected")
        );
        assert_eq!(rep.messages[1], "empty id warn");

        // Cap enforcement on `message_id_names`.
        for _ in 0..(MAX_CAPTURED_VALIDATION_MESSAGES + 3) {
            sink.lock().unwrap().record(
                vk::DebugUtilsMessageSeverityFlagsEXT::ERROR,
                Some("VUID-CAP"),
                "cap",
            );
        }
        assert_eq!(
            sink.lock().unwrap().snapshot().message_id_names.len(),
            MAX_CAPTURED_VALIDATION_MESSAGES
        );

        let mk_rep = |ids: &[&str]| ValidationReport {
            error_count: 1,
            warning_count: 0,
            messages: Vec::new(),
            message_id_names: ids.iter().map(|&id| s(id)).collect(),
        };
        assert!(is_write_after_write_sync_hazard(
            &mk_rep(&["SYNC-HAZARD-WRITE-AFTER-WRITE"]),
            "generic"
        ));
        assert!(is_write_after_write_sync_hazard(
            &mk_rep(&["SYNC-HAZARD-WRITE_AFTER_WRITE"]),
            "generic"
        ));
        assert!(is_write_after_write_sync_hazard(
            &mk_rep(&[]),
            "WRITE_AFTER_WRITE hazard detected"
        ));
        assert!(is_write_after_write_sync_hazard(
            &mk_rep(&[]),
            "SYNC-HAZARD-WRITE-AFTER-WRITE"
        ));
        assert!(!is_write_after_write_sync_hazard(
            &mk_rep(&["SYNC-HAZARD-READ-AFTER-WRITE"]),
            "READ_AFTER_WRITE hazard detected"
        ));
        assert!(!is_write_after_write_sync_hazard(
            &mk_rep(&["VUID-WRITE-AFTER-WRITE"]),
            "unrelated"
        ));
    }

    #[test]
    fn swapchain_maintenance1_extension_probe_and_append_unique_work() {
        use super::{
            EXT_GET_SURFACE_CAPS2, EXT_SURFACE_MAINTENANCE1, EXT_SWAPCHAIN_MAINTENANCE1,
            append_unique_ext, has_surface_maintenance1_instance_exts,
            has_swapchain_maintenance1_device_ext, swapchain_maintenance1_feature_ready,
        };

        assert!(!has_surface_maintenance1_instance_exts(&[]));
        assert!(!has_surface_maintenance1_instance_exts(&[s(
            EXT_GET_SURFACE_CAPS2
        )]));
        assert!(!has_surface_maintenance1_instance_exts(&[s(
            EXT_SURFACE_MAINTENANCE1
        )]));
        assert!(has_surface_maintenance1_instance_exts(&[
            s(EXT_GET_SURFACE_CAPS2),
            s(EXT_SURFACE_MAINTENANCE1),
        ]));

        assert!(!has_swapchain_maintenance1_device_ext(&[s(
            "VK_KHR_swapchain"
        )]));
        assert!(has_swapchain_maintenance1_device_ext(&[
            s("VK_KHR_swapchain"),
            s(EXT_SWAPCHAIN_MAINTENANCE1),
        ]));

        assert!(!swapchain_maintenance1_feature_ready(false, vk::FALSE));
        assert!(!swapchain_maintenance1_feature_ready(false, vk::TRUE));
        assert!(!swapchain_maintenance1_feature_ready(true, vk::FALSE));
        assert!(swapchain_maintenance1_feature_ready(true, vk::TRUE));

        let mut list = vec![s("VK_KHR_swapchain")];
        append_unique_ext(&mut list, "VK_KHR_swapchain");
        append_unique_ext(&mut list, EXT_SWAPCHAIN_MAINTENANCE1);
        append_unique_ext(&mut list, EXT_SWAPCHAIN_MAINTENANCE1);
        assert_eq!(
            list,
            vec![s("VK_KHR_swapchain"), s(EXT_SWAPCHAIN_MAINTENANCE1)]
        );
    }

    #[test]
    fn a_color_that_no_target_takes_is_no_warning() {
        use super::{COLOR_WITHOUT_TARGET, Sev};
        let mut sink = ValidationSinkInner::default();
        sink.record(Sev::WARNING, Some(COLOR_WITHOUT_TARGET), "dropped");
        assert_eq!(sink.snapshot(), ValidationReport::default());
        sink.record(Sev::WARNING, Some("Undefined-Value-Other"), "kept");
        sink.record(
            Sev::ERROR,
            Some(COLOR_WITHOUT_TARGET),
            "an error all the same",
        );
        assert_eq!((sink.warning_count, sink.error_count), (1, 1));
    }
}
