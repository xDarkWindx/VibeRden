//! Vulkan 1.3+ GPU backend contracts and unsafe island for VibeRden (Layer 2).
//!
//! Pure contract submodules carry `#![forbid(unsafe_code)]` and run headlessly without a Vulkan
//! driver; future `unsafe` `ash` FFI submodules live alongside them inside this crate.

use std::{error::Error, fmt};

use viberden_gpu_core::PixelFormat;

/// Typed error returned by pure Vulkan contracts (`0.6c`) and the Vulkan backend (`0.6d`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum VkBackendError {
    /// Required Vulkan 1.3 baseline feature, extension, or device limit is absent.
    MissingBaselineFeature(&'static str),
    /// Validation was requested but `VK_LAYER_KHRONOS_validation` or `VK_EXT_debug_utils` is missing.
    ValidationLayerUnavailable(&'static str),
    /// One or more Vulkan validation errors were captured during execution.
    ValidationError(String),
    /// Raw Vulkan API call returned a negative `VkResult` error code.
    VulkanApi { op: &'static str, code: i32 },
    /// Extra Vulkan instance or device extension name violated ASCII or length rules.
    InvalidExtensionName(String),
    /// Swapchain pixel format is rejected (or forbidden while Frame Generation is active).
    UnsupportedSwapchainFormat(PixelFormat),
    /// Active swapchain must be suspended via `suspend()` before resize, recreate, or detach.
    SwapchainNotSuspended,
    /// Swapchain hook state machine rejected an operation in its current phase.
    SwapchainStateViolation(&'static str),
    /// Swapchain extent had zero width or height.
    InvalidSwapchainExtent { width: u32, height: u32 },
    /// Command-buffer recorder rejected a packet or lifecycle transition (VUID / bounds guard).
    RecorderStateViolation(&'static str),
    /// Packet variant or operand kind is unsupported by the current backend stage.
    UnsupportedPacket(&'static str),
    /// Monotonic `GpuFenceSeq` counter reached `u64::MAX` and cannot advance further.
    FenceExhausted,
    /// Referenced generational resource handle is unknown or retired in the backend table.
    UnknownResourceHandle(&'static str),
    /// GPU readback or staging transfer failed.
    ReadbackError(String),
}

impl fmt::Display for VkBackendError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::MissingBaselineFeature(feat) => {
                write!(f, "missing Vulkan 1.3 baseline feature: {feat}")
            }
            Self::ValidationLayerUnavailable(layer) => {
                write!(f, "Vulkan validation layer unavailable: {layer}")
            }
            Self::ValidationError(msg) => write!(f, "Vulkan validation error: {msg}"),
            Self::VulkanApi { op, code } => {
                write!(f, "Vulkan API `{op}` failed with VkResult({code})")
            }
            Self::InvalidExtensionName(name) => {
                write!(f, "invalid Vulkan extension name: `{name}`")
            }
            Self::UnsupportedSwapchainFormat(fmt_kind) => {
                write!(f, "unsupported swapchain pixel format: {fmt_kind:?}")
            }
            Self::SwapchainNotSuspended => {
                write!(f, "swapchain must be suspended before resize or detach")
            }
            Self::SwapchainStateViolation(reason) => {
                write!(f, "swapchain state violation: {reason}")
            }
            Self::InvalidSwapchainExtent { width, height } => {
                write!(f, "invalid swapchain extent: {width}x{height}")
            }
            Self::RecorderStateViolation(reason) => {
                write!(f, "recorder state violation: {reason}")
            }
            Self::UnsupportedPacket(kind) => write!(f, "unsupported render packet: {kind}"),
            Self::FenceExhausted => write!(f, "GPU fence sequence exhausted"),
            Self::UnknownResourceHandle(kind) => write!(f, "unknown resource handle: {kind}"),
            Self::ReadbackError(msg) => write!(f, "GPU readback error: {msg}"),
        }
    }
}

impl Error for VkBackendError {}

#[cfg(test)]
mod tests {
    use std::error::Error;

    use viberden_gpu_core::PixelFormat;

    use super::VkBackendError;

    fn assert_send_sync<T: Send + Sync>() {}

    #[test]
    fn vk_backend_error_display_and_traits_cover_all_variants() {
        assert_send_sync::<VkBackendError>();

        let cases: [(VkBackendError, &[&str]); 14] = [
            (
                VkBackendError::MissingBaselineFeature("dynamic_rendering"),
                &["missing Vulkan 1.3 baseline feature", "dynamic_rendering"],
            ),
            (
                VkBackendError::ValidationLayerUnavailable("VK_LAYER_KHRONOS_validation"),
                &[
                    "validation layer unavailable",
                    "VK_LAYER_KHRONOS_validation",
                ],
            ),
            (
                VkBackendError::ValidationError(String::from("VUID-04007")),
                &["Vulkan validation error", "VUID-04007"],
            ),
            (
                VkBackendError::VulkanApi {
                    op: "vkQueueSubmit",
                    code: -4,
                },
                &["vkQueueSubmit", "VkResult(-4)"],
            ),
            (
                VkBackendError::InvalidExtensionName(String::from("bad ext")),
                &["invalid Vulkan extension name", "bad ext"],
            ),
            (
                VkBackendError::UnsupportedSwapchainFormat(PixelFormat::Rgb565Unorm),
                &["unsupported swapchain pixel format", "Rgb565Unorm"],
            ),
            (
                VkBackendError::SwapchainNotSuspended,
                &["swapchain must be suspended"],
            ),
            (
                VkBackendError::SwapchainStateViolation("acquire_while_detached"),
                &["swapchain state violation", "acquire_while_detached"],
            ),
            (
                VkBackendError::InvalidSwapchainExtent {
                    width: 0,
                    height: 720,
                },
                &["invalid swapchain extent", "0x720"],
            ),
            (
                VkBackendError::RecorderStateViolation("draw_outside_pass"),
                &["recorder state violation", "draw_outside_pass"],
            ),
            (
                VkBackendError::UnsupportedPacket("TemporalUpscale"),
                &["unsupported render packet", "TemporalUpscale"],
            ),
            (
                VkBackendError::FenceExhausted,
                &["GPU fence sequence exhausted"],
            ),
            (
                VkBackendError::UnknownResourceHandle("BufferHandle"),
                &["unknown resource handle", "BufferHandle"],
            ),
            (
                VkBackendError::ReadbackError(String::from("map_failed")),
                &["GPU readback error", "map_failed"],
            ),
        ];

        for (err, expected_substrings) in cases {
            let rendered = err.to_string();
            for needle in expected_substrings {
                assert!(
                    rendered.contains(needle),
                    "expected `{needle}` in `{rendered}`"
                );
            }
            let as_dyn: &dyn Error = &err;
            assert!(as_dyn.source().is_none());
        }
    }
}
