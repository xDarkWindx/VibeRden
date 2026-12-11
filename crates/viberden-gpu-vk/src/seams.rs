#![forbid(unsafe_code)]

//! Pure Vulkan 1.3 extension negotiation and swapchain hook lifecycle contracts
//! (`docs/architecture.md` §8.6.2, §8.6.3, §15).
//!
//! Keeps extension lists free of Vulkan 1.2/1.3 core-promoted extensions (`dynamicRendering`,
//! `timelineSemaphore`, and `extended_dynamic_state` live in core feature structs) and enforces
//! fail-closed swapchain suspension before resize, recreate, or detach.

use viberden_gpu_core::PixelFormat;

use crate::VkBackendError;

use SwapchainHookPhase as P;
use VkBackendError as E;

/// Maximum Vulkan extension name length in bytes (`VK_MAX_EXTENSION_NAME_SIZE - 1`, excluding NUL).
pub const MAX_VK_EXTENSION_NAME_BYTES: usize = 255;
/// Canonical Khronos Vulkan validation layer name.
pub const VALIDATION_LAYER_NAME: &str = "VK_LAYER_KHRONOS_validation";
/// Baseline instance extensions required for Vulkan 1.3+ presentation.
pub const BASELINE_INSTANCE_EXTENSIONS: &[&str] = &["VK_KHR_surface"];
/// Additional instance extensions required for headless replay (`VK_EXT_headless_surface`).
pub const HEADLESS_INSTANCE_EXTENSIONS: &[&str] = &["VK_EXT_headless_surface"];
/// Additional instance extensions required when validation layers are requested.
pub const VALIDATION_INSTANCE_EXTENSIONS: &[&str] =
    &["VK_EXT_debug_utils", "VK_EXT_validation_features"];
/// Baseline device extensions (omits Vulkan 1.2/1.3 core-promoted features).
pub const BASELINE_DEVICE_EXTENSIONS: &[&str] = &["VK_KHR_swapchain"];

/// Validated, deterministically deduplicated Vulkan instance/device extension and layer requests.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct VkExtensionRequests {
    pub instance_extensions: Vec<String>,
    pub device_extensions: Vec<String>,
    pub layers: Vec<String>,
}

type Res<T> = Result<T, VkBackendError>;

fn push_unique(out: &mut Vec<String>, items: &[&str]) {
    for &name in items {
        if !out.iter().any(|existing| existing == name) {
            out.push(name.to_owned());
        }
    }
}

fn push_validated_extras(out: &mut Vec<String>, extras: &[&str]) -> Res<()> {
    for &name in extras {
        let valid = !name.is_empty()
            && name.len() <= MAX_VK_EXTENSION_NAME_BYTES
            && name.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'_');
        if !valid {
            return Err(E::InvalidExtensionName(name.to_owned()));
        }
        push_unique(out, &[name]);
    }
    Ok(())
}

impl VkExtensionRequests {
    /// Builds validated, deduplicated Vulkan instance/device extensions and layers for a session.
    ///
    /// Extra extension names must be `1..=MAX_VK_EXTENSION_NAME_BYTES` ASCII `[A-Za-z0-9_]` bytes.
    pub fn for_session(
        headless: bool,
        validation: bool,
        extra_instance: &[&str],
        extra_device: &[&str],
    ) -> Res<Self> {
        let mut instance_extensions = Vec::new();
        push_unique(&mut instance_extensions, BASELINE_INSTANCE_EXTENSIONS);
        if headless {
            push_unique(&mut instance_extensions, HEADLESS_INSTANCE_EXTENSIONS);
        }
        let mut layers = Vec::new();
        if validation {
            push_unique(&mut instance_extensions, VALIDATION_INSTANCE_EXTENSIONS);
            layers.push(VALIDATION_LAYER_NAME.to_owned());
        }
        push_validated_extras(&mut instance_extensions, extra_instance)?;

        let mut device_extensions = Vec::new();
        push_unique(&mut device_extensions, BASELINE_DEVICE_EXTENSIONS);
        push_validated_extras(&mut device_extensions, extra_device)?;

        Ok(Self {
            instance_extensions,
            device_extensions,
            layers,
        })
    }
}

/// Validates whether `format` is supported for a Vulkan swapchain surface (§8.6.3).
///
/// Accepts SDR/HDR10 formats (`Rgba8Unorm`, `Bgra8Unorm`, `Rgba8Srgb`, `A2B10G10R10Unorm`),
/// rejects `Rgb565Unorm`, and accepts `Rgba16Float` only when Frame Generation is inactive.
pub const fn validate_swapchain_format(format: PixelFormat, frame_gen_active: bool) -> Res<()> {
    use PixelFormat as F;
    match format {
        F::Rgba8Unorm | F::Bgra8Unorm | F::Rgba8Srgb | F::A2B10G10R10Unorm => Ok(()),
        F::Rgba16Float if !frame_gen_active => Ok(()),
        F::Rgb565Unorm | F::Rgba16Float => Err(E::UnsupportedSwapchainFormat(format)),
    }
}

/// Observable lifecycle phase of the Vulkan swapchain hook state machine (§8.6.2, §8.6.3).
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, Hash)]
pub enum SwapchainHookPhase {
    #[default]
    Detached,
    Active {
        format: PixelFormat,
        width: u32,
        height: u32,
    },
    Suspended,
}

/// Fail-closed Vulkan swapchain dispatch-hook state machine (`vkCreateSwapchainKHR`,
/// `vkAcquireNextImageKHR`, `vkQueuePresentKHR`).
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, Hash)]
pub struct SwapchainHookState {
    phase: SwapchainHookPhase,
    create_count: u64,
    suspend_count: u64,
    detach_count: u64,
    acquire_count: u64,
    present_count: u64,
}

impl SwapchainHookState {
    /// Creates a new detached swapchain hook tracker with zeroed counters.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    #[must_use]
    pub const fn phase(&self) -> SwapchainHookPhase {
        self.phase
    }

    #[must_use]
    pub const fn create_count(&self) -> u64 {
        self.create_count
    }

    #[must_use]
    pub const fn suspend_count(&self) -> u64 {
        self.suspend_count
    }

    #[must_use]
    pub const fn detach_count(&self) -> u64 {
        self.detach_count
    }

    #[must_use]
    pub const fn acquire_count(&self) -> u64 {
        self.acquire_count
    }

    #[must_use]
    pub const fn present_count(&self) -> u64 {
        self.present_count
    }

    fn activate(&mut self, fmt: PixelFormat, w: u32, h: u32, fg: bool) -> Res<()> {
        if w == 0 || h == 0 {
            return Err(E::InvalidSwapchainExtent {
                width: w,
                height: h,
            });
        }
        validate_swapchain_format(fmt, fg)?;
        self.phase = P::Active {
            format: fmt,
            width: w,
            height: h,
        };
        self.create_count = self.create_count.saturating_add(1);
        Ok(())
    }

    /// Creates (or recreates from `Suspended`) an active swapchain after validating extent/format.
    pub fn create(&mut self, format: PixelFormat, width: u32, height: u32, fg: bool) -> Res<()> {
        if matches!(self.phase, P::Active { .. }) {
            return Err(E::SwapchainNotSuspended);
        }
        self.activate(format, width, height, fg)
    }

    /// Transitions `Active -> Suspended` (idempotent no-op when already `Suspended` or `Detached`).
    pub const fn suspend(&mut self) {
        if matches!(self.phase, P::Active { .. }) {
            self.phase = P::Suspended;
            self.suspend_count = self.suspend_count.saturating_add(1);
        }
    }

    /// Recreates a suspended swapchain with new extent/format (rejects `Active` and `Detached`).
    pub fn begin_resize(&mut self, fmt: PixelFormat, w: u32, h: u32, fg: bool) -> Res<()> {
        match self.phase {
            P::Active { .. } => return Err(E::SwapchainNotSuspended),
            P::Detached => return Err(E::SwapchainStateViolation("begin_resize_while_detached")),
            P::Suspended => {}
        }
        self.activate(fmt, w, h, fg)
    }

    /// Detaches a suspended swapchain (`Suspended -> Detached`; idempotent in `Detached`).
    pub const fn detach(&mut self) -> Result<(), VkBackendError> {
        match self.phase {
            P::Active { .. } => return Err(E::SwapchainNotSuspended),
            P::Suspended => {
                self.phase = P::Detached;
                self.detach_count = self.detach_count.saturating_add(1);
            }
            P::Detached => {}
        }
        Ok(())
    }

    /// Records one `vkAcquireNextImageKHR` call, requiring `Active` phase.
    pub const fn record_acquire(&mut self) -> Result<(), VkBackendError> {
        if !matches!(self.phase, P::Active { .. }) {
            return Err(E::SwapchainStateViolation("acquire_while_inactive"));
        }
        self.acquire_count = self.acquire_count.saturating_add(1);
        Ok(())
    }

    /// Records one `vkQueuePresentKHR` call, requiring `Active` phase.
    pub const fn record_present(&mut self) -> Result<(), VkBackendError> {
        if !matches!(self.phase, P::Active { .. }) {
            return Err(E::SwapchainStateViolation("present_while_inactive"));
        }
        self.present_count = self.present_count.saturating_add(1);
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use viberden_gpu_core::PixelFormat;

    use super::{
        BASELINE_DEVICE_EXTENSIONS, BASELINE_INSTANCE_EXTENSIONS, HEADLESS_INSTANCE_EXTENSIONS,
        MAX_VK_EXTENSION_NAME_BYTES, SwapchainHookPhase, SwapchainHookState,
        VALIDATION_INSTANCE_EXTENSIONS, VALIDATION_LAYER_NAME, VkExtensionRequests,
        validate_swapchain_format,
    };
    use crate::VkBackendError;

    fn assert_send_sync<T: Send + Sync>() {}

    #[test]
    fn extension_constants_exclude_vulkan_1_2_and_1_3_core_promotions() {
        assert_send_sync::<VkExtensionRequests>();
        assert_send_sync::<SwapchainHookPhase>();
        assert_send_sync::<SwapchainHookState>();

        assert_eq!(MAX_VK_EXTENSION_NAME_BYTES, 255);
        assert_eq!(VALIDATION_LAYER_NAME, "VK_LAYER_KHRONOS_validation");
        assert_eq!(BASELINE_INSTANCE_EXTENSIONS, &["VK_KHR_surface"]);
        assert_eq!(HEADLESS_INSTANCE_EXTENSIONS, &["VK_EXT_headless_surface"]);
        assert_eq!(
            VALIDATION_INSTANCE_EXTENSIONS,
            &["VK_EXT_debug_utils", "VK_EXT_validation_features"]
        );
        assert_eq!(BASELINE_DEVICE_EXTENSIONS, &["VK_KHR_swapchain"]);

        for promoted in [
            "VK_KHR_dynamic_rendering",
            "VK_KHR_timeline_semaphore",
            "VK_EXT_extended_dynamic_state",
        ] {
            assert!(!BASELINE_DEVICE_EXTENSIONS.contains(&promoted));
        }
    }

    #[test]
    fn extension_requests_build_dedup_and_validate_names() {
        let minimal = VkExtensionRequests::for_session(false, false, &[], &[]).unwrap();
        assert_eq!(minimal.instance_extensions, vec!["VK_KHR_surface"]);
        assert_eq!(minimal.device_extensions, vec!["VK_KHR_swapchain"]);
        assert_eq!(minimal.layers, Vec::<String>::new());

        let headless_only = VkExtensionRequests::for_session(true, false, &[], &[]).unwrap();
        assert_eq!(
            headless_only.instance_extensions,
            vec!["VK_KHR_surface", "VK_EXT_headless_surface"]
        );
        assert_eq!(headless_only.layers, Vec::<String>::new());

        let validation_only = VkExtensionRequests::for_session(false, true, &[], &[]).unwrap();
        assert_eq!(
            validation_only.instance_extensions,
            vec![
                "VK_KHR_surface",
                "VK_EXT_debug_utils",
                "VK_EXT_validation_features",
            ]
        );
        assert_eq!(validation_only.layers, vec![VALIDATION_LAYER_NAME]);

        let max_len_name = "V".repeat(MAX_VK_EXTENSION_NAME_BYTES);
        let full = VkExtensionRequests::for_session(
            true,
            true,
            &[
                "VK_KHR_surface",
                "VK_KHR_win32_surface",
                "VK_KHR_win32_surface",
                &max_len_name,
            ],
            &[
                "VK_KHR_swapchain",
                "VK_EXT_external_memory_host",
                "VK_EXT_graphics_pipeline_library",
                "VK_EXT_external_memory_host",
            ],
        )
        .unwrap();
        assert_eq!(
            full.instance_extensions,
            vec![
                String::from("VK_KHR_surface"),
                String::from("VK_EXT_headless_surface"),
                String::from("VK_EXT_debug_utils"),
                String::from("VK_EXT_validation_features"),
                String::from("VK_KHR_win32_surface"),
                max_len_name,
            ]
        );
        assert_eq!(
            full.device_extensions,
            vec![
                "VK_KHR_swapchain",
                "VK_EXT_external_memory_host",
                "VK_EXT_graphics_pipeline_library",
            ]
        );
        assert_eq!(full.layers, vec![VALIDATION_LAYER_NAME]);

        let too_long = "X".repeat(MAX_VK_EXTENSION_NAME_BYTES + 1);
        for bad in [
            "",
            too_long.as_str(),
            "VK_EXT_bad\0name",
            "VK_EXT bad",
            "VK_EXT-dash",
            "VK_EXT_utf8_\u{00E9}",
        ] {
            assert_eq!(
                VkExtensionRequests::for_session(false, false, &[bad], &[]),
                Err(VkBackendError::InvalidExtensionName(bad.to_owned()))
            );
            assert_eq!(
                VkExtensionRequests::for_session(false, false, &[], &[bad]),
                Err(VkBackendError::InvalidExtensionName(bad.to_owned()))
            );
        }
    }

    #[test]
    fn validate_swapchain_format_handles_sdr_hdr10_rgb565_and_fp16_frame_gen() {
        for ok_fmt in [
            PixelFormat::Rgba8Unorm,
            PixelFormat::Bgra8Unorm,
            PixelFormat::Rgba8Srgb,
            PixelFormat::A2B10G10R10Unorm,
        ] {
            assert_eq!(validate_swapchain_format(ok_fmt, false), Ok(()));
            assert_eq!(validate_swapchain_format(ok_fmt, true), Ok(()));
        }

        assert_eq!(
            validate_swapchain_format(PixelFormat::Rgb565Unorm, false),
            Err(VkBackendError::UnsupportedSwapchainFormat(
                PixelFormat::Rgb565Unorm
            ))
        );
        assert_eq!(
            validate_swapchain_format(PixelFormat::Rgb565Unorm, true),
            Err(VkBackendError::UnsupportedSwapchainFormat(
                PixelFormat::Rgb565Unorm
            ))
        );

        assert_eq!(
            validate_swapchain_format(PixelFormat::Rgba16Float, false),
            Ok(())
        );
        assert_eq!(
            validate_swapchain_format(PixelFormat::Rgba16Float, true),
            Err(VkBackendError::UnsupportedSwapchainFormat(
                PixelFormat::Rgba16Float
            ))
        );
    }

    #[test]
    fn swapchain_hook_state_rejects_invalid_detached_and_active_operations() {
        let mut sc = SwapchainHookState::new();
        assert_eq!(sc.phase(), SwapchainHookPhase::Detached);
        assert_eq!(sc.create_count(), 0);
        assert_eq!(sc.suspend_count(), 0);
        assert_eq!(sc.detach_count(), 0);
        assert_eq!(sc.acquire_count(), 0);
        assert_eq!(sc.present_count(), 0);

        // Detached guards: suspend/detach are idempotent; resize/acquire/present fail closed.
        sc.suspend();
        assert_eq!(sc.phase(), SwapchainHookPhase::Detached);
        assert_eq!(sc.suspend_count(), 0);
        assert_eq!(sc.detach(), Ok(()));
        assert_eq!(sc.detach_count(), 0);
        assert_eq!(
            sc.begin_resize(PixelFormat::Rgba8Unorm, 1280, 720, false),
            Err(VkBackendError::SwapchainStateViolation(
                "begin_resize_while_detached"
            ))
        );
        assert_eq!(
            sc.record_acquire(),
            Err(VkBackendError::SwapchainStateViolation(
                "acquire_while_inactive"
            ))
        );
        assert_eq!(
            sc.record_present(),
            Err(VkBackendError::SwapchainStateViolation(
                "present_while_inactive"
            ))
        );

        // Zero extent and forbidden format rejected without mutating phase or counters.
        assert_eq!(
            sc.create(PixelFormat::Rgba8Unorm, 0, 720, false),
            Err(VkBackendError::InvalidSwapchainExtent {
                width: 0,
                height: 720
            })
        );
        assert_eq!(
            sc.create(PixelFormat::Rgba8Unorm, 1280, 0, false),
            Err(VkBackendError::InvalidSwapchainExtent {
                width: 1280,
                height: 0
            })
        );
        assert_eq!(
            sc.create(PixelFormat::Rgba16Float, 1280, 720, true),
            Err(VkBackendError::UnsupportedSwapchainFormat(
                PixelFormat::Rgba16Float
            ))
        );
        assert_eq!(sc.phase(), SwapchainHookPhase::Detached);
        assert_eq!(sc.create_count(), 0);

        // Create -> Active; Active rejects create, begin_resize, and detach without suspend().
        assert_eq!(sc.create(PixelFormat::Bgra8Unorm, 1280, 720, false), Ok(()));
        assert_eq!(
            sc.phase(),
            SwapchainHookPhase::Active {
                format: PixelFormat::Bgra8Unorm,
                width: 1280,
                height: 720,
            }
        );
        assert_eq!(sc.create_count(), 1);
        assert_eq!(
            sc.create(PixelFormat::Rgba8Unorm, 1920, 1080, false),
            Err(VkBackendError::SwapchainNotSuspended)
        );
        assert_eq!(
            sc.begin_resize(PixelFormat::Rgba8Unorm, 1920, 1080, false),
            Err(VkBackendError::SwapchainNotSuspended)
        );
        assert_eq!(sc.detach(), Err(VkBackendError::SwapchainNotSuspended));
    }

    #[test]
    fn swapchain_hook_state_enforces_suspend_resize_and_detach_lifecycle() {
        let mut sc = SwapchainHookState::new();
        assert_eq!(sc.create(PixelFormat::Bgra8Unorm, 1280, 720, false), Ok(()));

        // Acquire and present work while Active.
        assert_eq!(sc.record_acquire(), Ok(()));
        assert_eq!(sc.record_present(), Ok(()));
        assert_eq!(sc.acquire_count(), 1);
        assert_eq!(sc.present_count(), 1);

        // Suspend is idempotent after first transition.
        sc.suspend();
        sc.suspend();
        assert_eq!(sc.phase(), SwapchainHookPhase::Suspended);
        assert_eq!(sc.suspend_count(), 1);

        // Suspended rejects acquire/present and invalid resize inputs.
        assert_eq!(
            sc.record_acquire(),
            Err(VkBackendError::SwapchainStateViolation(
                "acquire_while_inactive"
            ))
        );
        assert_eq!(
            sc.record_present(),
            Err(VkBackendError::SwapchainStateViolation(
                "present_while_inactive"
            ))
        );
        assert_eq!(
            sc.begin_resize(PixelFormat::Rgba8Unorm, 0, 1080, false),
            Err(VkBackendError::InvalidSwapchainExtent {
                width: 0,
                height: 1080
            })
        );
        assert_eq!(
            sc.begin_resize(PixelFormat::Rgb565Unorm, 1920, 1080, false),
            Err(VkBackendError::UnsupportedSwapchainFormat(
                PixelFormat::Rgb565Unorm
            ))
        );
        assert_eq!(sc.phase(), SwapchainHookPhase::Suspended);

        // Resize succeeds from Suspended -> Active.
        assert_eq!(
            sc.begin_resize(PixelFormat::A2B10G10R10Unorm, 1920, 1080, true),
            Ok(())
        );
        assert_eq!(
            sc.phase(),
            SwapchainHookPhase::Active {
                format: PixelFormat::A2B10G10R10Unorm,
                width: 1920,
                height: 1080,
            }
        );
        assert_eq!(sc.create_count(), 2);

        // Suspend -> create also recreates cleanly from Suspended.
        sc.suspend();
        assert_eq!(sc.suspend_count(), 2);
        assert_eq!(sc.create(PixelFormat::Rgba16Float, 640, 360, false), Ok(()));
        assert_eq!(sc.create_count(), 3);

        // Suspend -> detach -> Detached (and second detach is idempotent).
        sc.suspend();
        assert_eq!(sc.detach(), Ok(()));
        assert_eq!(sc.phase(), SwapchainHookPhase::Detached);
        assert_eq!(sc.detach_count(), 1);
        assert_eq!(sc.detach(), Ok(()));
        assert_eq!(sc.detach_count(), 1);
    }
}
