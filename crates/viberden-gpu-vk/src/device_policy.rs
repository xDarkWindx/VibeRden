#![forbid(unsafe_code)]

//! Pure Vulkan 1.3 device-capability, driver-version, and data-driven quirk evaluation
//! (`docs/architecture.md` §8.2.1, §8.3, §12, §15).
//!
//! Runs completely free of Vulkan handles, OS checks (`cfg(target_os)`), and `unsafe` code so
//! driver policies can be exhaustively unit- and mutation-tested against synthetic devices.

use std::fmt;

use viberden_gpu_core::MAX_TARGET_DIMENSION;

use crate::VkBackendError;

use DeviceFeatureBits as F;
use VkBackendError as E;

/// PCI vendor ID for NVIDIA GPUs.
pub const VENDOR_NVIDIA: u32 = 0x10DE;
/// PCI vendor ID for AMD GPUs.
pub const VENDOR_AMD: u32 = 0x1002;
/// PCI vendor ID for Intel GPUs.
pub const VENDOR_INTEL: u32 = 0x8086;
/// PCI vendor ID for Qualcomm Adreno GPUs.
pub const VENDOR_QUALCOMM: u32 = 0x5143;
/// PCI vendor ID for Arm Mali GPUs.
pub const VENDOR_ARM: u32 = 0x13B5;
/// Khronos vendor ID for Mesa software renderers (llvmpipe / lavapipe).
pub const VENDOR_MESA: u32 = 0x0001_0005;

/// Decoded Vulkan `VK_API_VERSION_*` tuple (`variant`, `major`, `minor`, `patch`).
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct VulkanApiVersion {
    pub variant: u32,
    pub major: u32,
    pub minor: u32,
    pub patch: u32,
}

impl VulkanApiVersion {
    /// Decodes a packed Vulkan `apiVersion` (`VK_API_VERSION_VARIANT/MAJOR/MINOR/PATCH`).
    #[must_use]
    pub const fn from_vk_raw(raw: u32) -> Self {
        Self {
            variant: raw >> 29,
            major: (raw >> 22) & 0x7F,
            minor: (raw >> 12) & 0x3FF,
            patch: raw & 0xFFF,
        }
    }

    /// Returns `true` iff this is standard Vulkan (`variant == 0`) at version `>= 1.3`.
    #[must_use]
    pub const fn meets_baseline_1_3(self) -> bool {
        self.variant == 0 && (self.major > 1 || (self.major == 1 && self.minor >= 3))
    }
}

/// Typed `VkDriverId` values queried from `VkPhysicalDeviceDriverProperties`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum DriverId {
    NvidiaProprietary,
    AmdProprietary,
    AmdOpenSource,
    MesaRadv,
    MesaLlvmpipe,
    IntelProprietaryWindows,
    IntelOpenSourceMesa,
    QualcommProprietary,
    ArmProprietary,
    MesaTurnip,
    Unknown(u32),
}

impl DriverId {
    /// Maps a raw Khronos `VK_DRIVER_ID_*` integer to a typed [`DriverId`].
    #[must_use]
    pub const fn from_vk_raw(raw: u32) -> Self {
        match raw {
            1 => Self::AmdProprietary,
            2 => Self::AmdOpenSource,
            3 => Self::MesaRadv,
            4 => Self::NvidiaProprietary,
            5 => Self::IntelProprietaryWindows,
            6 => Self::IntelOpenSourceMesa,
            8 => Self::QualcommProprietary,
            9 => Self::ArmProprietary,
            13 => Self::MesaLlvmpipe,
            18 => Self::MesaTurnip,
            other => Self::Unknown(other),
        }
    }
}

impl fmt::Display for DriverId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::NvidiaProprietary => f.write_str("nvidia_proprietary"),
            Self::AmdProprietary => f.write_str("amd_proprietary"),
            Self::AmdOpenSource => f.write_str("amd_open_source"),
            Self::MesaRadv => f.write_str("mesa_radv"),
            Self::MesaLlvmpipe => f.write_str("mesa_llvmpipe"),
            Self::IntelProprietaryWindows => f.write_str("intel_proprietary_windows"),
            Self::IntelOpenSourceMesa => f.write_str("intel_open_source_mesa"),
            Self::QualcommProprietary => f.write_str("qualcomm_proprietary"),
            Self::ArmProprietary => f.write_str("arm_proprietary"),
            Self::MesaTurnip => f.write_str("mesa_turnip"),
            Self::Unknown(id) => write!(f, "unknown({id})"),
        }
    }
}

/// Typed `VkPhysicalDeviceType` reported by Vulkan physical-device properties.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, Hash)]
pub enum DeviceType {
    #[default]
    Other,
    IntegratedGpu,
    DiscreteGpu,
    VirtualGpu,
    Cpu,
}

impl DeviceType {
    /// Maps a raw Khronos `VK_PHYSICAL_DEVICE_TYPE_*` integer (`0..=4`, fallback [`Self::Other`]).
    #[must_use]
    pub const fn from_vk_raw(raw: u32) -> Self {
        match raw {
            1 => Self::IntegratedGpu,
            2 => Self::DiscreteGpu,
            3 => Self::VirtualGpu,
            4 => Self::Cpu,
            _ => Self::Other,
        }
    }
}

/// Decoded per-vendor Vulkan driver version with lexicographical ordering.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct DriverVersion {
    pub major: u32,
    pub minor: u32,
    pub patch: u32,
    pub subpatch: u32,
}

impl DriverVersion {
    /// Constructs a 4-component [`DriverVersion`].
    #[must_use]
    pub const fn new(major: u32, minor: u32, patch: u32, subpatch: u32) -> Self {
        Self {
            major,
            minor,
            patch,
            subpatch,
        }
    }
}

impl fmt::Display for DriverVersion {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let Self {
            major,
            minor,
            patch,
            subpatch,
        } = self;
        write!(f, "{major}.{minor}.{patch}.{subpatch}")
    }
}

/// Decodes raw `VkPhysicalDeviceProperties::driverVersion` using the driver's bit layout.
///
/// - NVIDIA (`DriverId::NvidiaProprietary` or `VENDOR_NVIDIA` with `Unknown`): 10/8/8/6 bits.
/// - Intel Windows (`DriverId::IntelProprietaryWindows`): 18/14 bits (`patch = subpatch = 0`).
/// - All other drivers (`VK_MAKE_VERSION` with full 10-bit `major`, preserving Qualcomm Adreno
///   `major = 512`, Mesa `25.2.8`, and AMDVLK `2.0.xxx`): 10/10/12 bits.
#[must_use]
pub const fn decode_driver_version(vendor_id: u32, driver_id: DriverId, raw: u32) -> DriverVersion {
    if matches!(driver_id, DriverId::NvidiaProprietary)
        || (vendor_id == VENDOR_NVIDIA && matches!(driver_id, DriverId::Unknown(_)))
    {
        DriverVersion::new(raw >> 22, (raw >> 14) & 0xFF, (raw >> 6) & 0xFF, raw & 0x3F)
    } else if matches!(driver_id, DriverId::IntelProprietaryWindows) {
        DriverVersion::new(raw >> 14, raw & 0x3FFF, 0, 0)
    } else {
        DriverVersion::new(raw >> 22, (raw >> 12) & 0x3FF, raw & 0xFFF, 0)
    }
}

/// Compact bitset of queried Vulkan 1.3 device and instance capabilities.
///
/// Runtime-only bits remain disjoint from [`Self::SHADER_CACHE_MASK`] so host presentation or
/// compilation features never invalidate persistent shader caches (`docs/architecture.md` §8.3).
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, Hash)]
pub struct DeviceFeatureBits(u32);

impl DeviceFeatureBits {
    pub const EMPTY: Self = Self(0);
    pub const DYNAMIC_RENDERING: Self = Self(1 << 0);
    pub const EXTENDED_DYNAMIC_STATE: Self = Self(1 << 1);
    pub const TIMELINE_SEMAPHORE: Self = Self(1 << 2);
    pub const SYNCHRONIZATION2: Self = Self(1 << 3);
    pub const HEADLESS_SURFACE: Self = Self(1 << 4);
    pub const SWAPCHAIN: Self = Self(1 << 5);
    pub const DEBUG_UTILS: Self = Self(1 << 6);
    pub const EXTERNAL_MEMORY_HOST: Self = Self(1 << 7);
    pub const GRAPHICS_PIPELINE_LIBRARY: Self = Self(1 << 8);
    pub const VALIDATION_LAYER_AVAILABLE: Self = Self(1 << 9);
    pub const BUFFER_DEVICE_ADDRESS: Self = Self(1 << 10);
    pub const DESCRIPTOR_INDEXING: Self = Self(1 << 11);

    /// Subset of capability bits that affect emitted SPIR-V and enter shader cache keys (§8.3).
    pub const SHADER_CACHE_MASK: Self =
        Self(Self::BUFFER_DEVICE_ADDRESS.0 | Self::DESCRIPTOR_INDEXING.0);

    /// Wraps raw bit flags.
    #[must_use]
    pub const fn from_bits(bits: u32) -> Self {
        Self(bits)
    }

    /// Returns the raw `u32` bitmask.
    #[must_use]
    pub const fn bits(self) -> u32 {
        self.0
    }

    /// Returns `true` iff every bit set in `other` is set in `self`.
    #[must_use]
    pub const fn contains(self, other: Self) -> bool {
        (self.0 & other.0) == other.0
    }

    /// Returns the union (`self | other`) of two capability bitsets.
    #[must_use]
    pub const fn union(self, other: Self) -> Self {
        Self(self.0 | other.0)
    }

    /// Returns the intersection (`self & other`) of two capability bitsets.
    #[must_use]
    pub const fn intersection(self, other: Self) -> Self {
        Self(self.0 & other.0)
    }

    /// Returns `self` with every bit set in `other` cleared (`self & !other`).
    #[must_use]
    pub const fn difference(self, other: Self) -> Self {
        Self(self.0 & !other.0)
    }
}

/// Pure snapshot of queried Vulkan physical-device properties, limits, and feature bits.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DeviceFacts {
    pub device_name: String,
    pub vendor_id: u32,
    pub device_id: u32,
    pub device_type: DeviceType,
    pub api_version: VulkanApiVersion,
    pub driver_id: DriverId,
    pub raw_driver_version: u32,
    pub driver_name: String,
    pub driver_info: String,
    pub max_image_dimension_2d: u32,
    pub max_color_attachments: u32,
    pub features: DeviceFeatureBits,
}

/// Canonical post-quirk capability snapshot consumed by recorder, backend, and shader caches.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct DeviceCaps {
    pub max_image_dimension_2d: u32,
    pub max_color_attachments: u32,
    pub features: DeviceFeatureBits,
}

impl DeviceCaps {
    /// Returns the deterministic shader-cache capability mask (`features & SHADER_CACHE_MASK`).
    #[must_use]
    pub fn shader_cache_caps_bits(&self) -> u64 {
        u64::from(self.features.intersection(F::SHADER_CACHE_MASK).bits())
    }
}

/// Predicate matching a [`DriverQuirkSpec`] by driver code identity or vendor/hardware identity.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum QuirkMatch {
    ByDriverId {
        driver_id: DriverId,
        max_version_exclusive: Option<DriverVersion>,
    },
    ByVendorHardware {
        vendor_id: u32,
        device_id: Option<u32>,
        max_version_exclusive: Option<DriverVersion>,
    },
}

impl QuirkMatch {
    fn matches(self, facts: &DeviceFacts, ver: DriverVersion) -> bool {
        match self {
            Self::ByDriverId {
                driver_id: id,
                max_version_exclusive: max,
            } => facts.driver_id == id && max.is_none_or(|lim| ver < lim),
            Self::ByVendorHardware {
                vendor_id: vid,
                device_id: did,
                max_version_exclusive: max,
            } => {
                facts.vendor_id == vid
                    && did.is_none_or(|exp| facts.device_id == exp)
                    && max.is_none_or(|lim| ver < lim)
            }
        }
    }
}

/// Policy mutation applied when a [`DriverQuirkSpec`] matches.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum QuirkEffect {
    MarkSoftwareRenderer,
    ForceStrictVbRebind,
    DisableGraphicsPipelineLibrary,
}

/// Declarative entry in [`DRIVER_QUIRKS`] (`docs/architecture.md` §8.2.1).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct DriverQuirkSpec {
    pub name: &'static str,
    pub matcher: QuirkMatch,
    pub effect: QuirkEffect,
    pub evidence: &'static str,
}

/// Per-quirk startup audit record emitted for every evaluated quirk entry (§8.2.1).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct QuirkLogEntry {
    pub name: &'static str,
    pub applied: bool,
    pub driver_id: DriverId,
    pub driver_version: DriverVersion,
    pub evidence: &'static str,
}

impl QuirkLogEntry {
    /// Formats the canonical single-line startup log record for this quirk evaluation.
    #[must_use]
    pub fn format_log_line(&self) -> String {
        format!(
            "[VkQuirk] name={} applied={} driver={} version={} evidence=\"{}\"",
            self.name, self.applied, self.driver_id, self.driver_version, self.evidence
        )
    }
}

/// Immutable Vulkan device policy derived from [`DeviceFacts`] and a quirk table.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DevicePolicy {
    pub driver_id: DriverId,
    pub driver_version: DriverVersion,
    pub caps: DeviceCaps,
    pub is_software_renderer: bool,
    pub force_strict_vb_rebind: bool,
    pub validation_enabled: bool,
    pub quirk_logs: Vec<QuirkLogEntry>,
}

/// Built-in declarative Vulkan driver quirk table (`docs/architecture.md` §8.2.1, §12).
///
/// Speculative proprietary GPU driver quirks remain absent until measured on real hardware traces.
pub const DRIVER_QUIRKS: &[DriverQuirkSpec] = &[
    DriverQuirkSpec {
        name: "llvmpipe_software_oracle",
        matcher: QuirkMatch::ByDriverId {
            driver_id: DriverId::MesaLlvmpipe,
            max_version_exclusive: None,
        },
        effect: QuirkEffect::MarkSoftwareRenderer,
        evidence: "architecture.md §8.2.1: Mesa llvmpipe is a CPU software oracle for headless replay",
    },
    DriverQuirkSpec {
        name: "nvidia_pre_535_disable_gpl",
        matcher: QuirkMatch::ByDriverId {
            driver_id: DriverId::NvidiaProprietary,
            max_version_exclusive: Some(DriverVersion::new(535, 0, 0, 0)),
        },
        effect: QuirkEffect::DisableGraphicsPipelineLibrary,
        evidence: "architecture.md §8.2.1: disable VK_EXT_graphics_pipeline_library before NVIDIA 535.0",
    },
];

const REQUIRED_BASELINE_FEATURES: &[(F, &str)] = &[
    (F::DYNAMIC_RENDERING, "dynamic_rendering"),
    (F::EXTENDED_DYNAMIC_STATE, "extended_dynamic_state"),
    (F::TIMELINE_SEMAPHORE, "timeline_semaphore"),
    (F::SWAPCHAIN, "VK_KHR_swapchain"),
];

/// Validates Vulkan 1.3 baseline requirements and evaluates [`DRIVER_QUIRKS`] against `facts`.
pub fn evaluate_device_policy(
    facts: &DeviceFacts,
    require_headless: bool,
    require_validation: bool,
) -> Result<DevicePolicy, VkBackendError> {
    evaluate_device_policy_with_quirks(facts, DRIVER_QUIRKS, require_headless, require_validation)
}

/// Validates Vulkan 1.3 baseline requirements and evaluates a caller-supplied quirk table.
pub fn evaluate_device_policy_with_quirks(
    facts: &DeviceFacts,
    quirks: &[DriverQuirkSpec],
    require_headless: bool,
    require_validation: bool,
) -> Result<DevicePolicy, VkBackendError> {
    let mut feats = facts.features;
    if !facts.api_version.meets_baseline_1_3() {
        return Err(E::MissingBaselineFeature("vulkan_1_3"));
    }
    for &(bit, name) in REQUIRED_BASELINE_FEATURES {
        if !feats.contains(bit) {
            return Err(E::MissingBaselineFeature(name));
        }
    }
    if facts.max_image_dimension_2d < MAX_TARGET_DIMENSION {
        return Err(E::MissingBaselineFeature("max_image_dimension_2d"));
    }
    if facts.max_color_attachments == 0 {
        return Err(E::MissingBaselineFeature("max_color_attachments"));
    }
    if require_headless && !feats.contains(F::HEADLESS_SURFACE) {
        return Err(E::MissingBaselineFeature("VK_EXT_headless_surface"));
    }
    if require_validation && !feats.contains(F::VALIDATION_LAYER_AVAILABLE) {
        return Err(E::ValidationLayerUnavailable("VK_LAYER_KHRONOS_validation"));
    }
    if require_validation && !feats.contains(F::DEBUG_UTILS) {
        return Err(E::ValidationLayerUnavailable("VK_EXT_debug_utils"));
    }

    let driver_version =
        decode_driver_version(facts.vendor_id, facts.driver_id, facts.raw_driver_version);
    let mut is_software_renderer = facts.device_type == DeviceType::Cpu;
    let mut force_strict_vb_rebind = false;
    let mut quirk_logs = Vec::with_capacity(quirks.len());

    for quirk in quirks {
        let applied = quirk.matcher.matches(facts, driver_version);
        if applied {
            match quirk.effect {
                QuirkEffect::MarkSoftwareRenderer => is_software_renderer = true,
                QuirkEffect::ForceStrictVbRebind => force_strict_vb_rebind = true,
                QuirkEffect::DisableGraphicsPipelineLibrary => {
                    feats = feats.difference(F::GRAPHICS_PIPELINE_LIBRARY);
                }
            }
        }
        quirk_logs.push(QuirkLogEntry {
            name: quirk.name,
            applied,
            driver_id: facts.driver_id,
            driver_version,
            evidence: quirk.evidence,
        });
    }

    Ok(DevicePolicy {
        driver_id: facts.driver_id,
        driver_version,
        caps: DeviceCaps {
            max_image_dimension_2d: facts.max_image_dimension_2d,
            max_color_attachments: facts.max_color_attachments,
            features: feats,
        },
        is_software_renderer,
        force_strict_vb_rebind,
        validation_enabled: require_validation,
        quirk_logs,
    })
}

#[cfg(test)]
mod tests {
    use viberden_gpu_core::MAX_TARGET_DIMENSION;

    use super::{
        DRIVER_QUIRKS, DeviceCaps, DeviceFacts, DeviceFeatureBits, DevicePolicy, DeviceType,
        DriverId, DriverQuirkSpec, DriverVersion, QuirkEffect, QuirkLogEntry, QuirkMatch,
        VENDOR_AMD, VENDOR_ARM, VENDOR_INTEL, VENDOR_MESA, VENDOR_NVIDIA, VENDOR_QUALCOMM,
        VulkanApiVersion, decode_driver_version, evaluate_device_policy,
        evaluate_device_policy_with_quirks,
    };
    use crate::VkBackendError;

    fn pack_api(variant: u32, major: u32, minor: u32, patch: u32) -> u32 {
        (variant << 29) | (major << 22) | (minor << 12) | patch
    }

    fn pack_nvidia(major: u32, minor: u32, patch: u32, subpatch: u32) -> u32 {
        (major << 22) | (minor << 14) | (patch << 6) | subpatch
    }

    fn pack_vk_make_version(major: u32, minor: u32, patch: u32) -> u32 {
        (major << 22) | (minor << 12) | patch
    }

    fn pack_intel_win(major: u32, minor: u32) -> u32 {
        (major << 14) | minor
    }

    fn baseline_features() -> DeviceFeatureBits {
        DeviceFeatureBits::DYNAMIC_RENDERING
            .union(DeviceFeatureBits::EXTENDED_DYNAMIC_STATE)
            .union(DeviceFeatureBits::TIMELINE_SEMAPHORE)
            .union(DeviceFeatureBits::SYNCHRONIZATION2)
            .union(DeviceFeatureBits::SWAPCHAIN)
            .union(DeviceFeatureBits::HEADLESS_SURFACE)
            .union(DeviceFeatureBits::DEBUG_UTILS)
            .union(DeviceFeatureBits::VALIDATION_LAYER_AVAILABLE)
            .union(DeviceFeatureBits::GRAPHICS_PIPELINE_LIBRARY)
            .union(DeviceFeatureBits::BUFFER_DEVICE_ADDRESS)
            .union(DeviceFeatureBits::DESCRIPTOR_INDEXING)
    }

    fn sample_facts(
        vendor_id: u32,
        device_id: u32,
        device_type: DeviceType,
        driver_id: DriverId,
        raw_driver_version: u32,
    ) -> DeviceFacts {
        DeviceFacts {
            device_name: String::from("Synthetic GPU"),
            vendor_id,
            device_id,
            device_type,
            api_version: VulkanApiVersion::from_vk_raw(pack_api(0, 1, 3, 290)),
            driver_id,
            raw_driver_version,
            driver_name: String::from("Synthetic Driver"),
            driver_info: String::from("v1"),
            max_image_dimension_2d: MAX_TARGET_DIMENSION,
            max_color_attachments: 1,
            features: baseline_features(),
        }
    }

    #[test]
    fn vendor_constants_match_pci_and_khronos_ids() {
        assert_eq!(VENDOR_NVIDIA, 0x10DE);
        assert_eq!(VENDOR_AMD, 0x1002);
        assert_eq!(VENDOR_INTEL, 0x8086);
        assert_eq!(VENDOR_QUALCOMM, 0x5143);
        assert_eq!(VENDOR_ARM, 0x13B5);
        assert_eq!(VENDOR_MESA, 0x10005);
    }

    #[test]
    fn vulkan_api_version_decoding_and_baseline_1_3_check() {
        let exotic = VulkanApiVersion::from_vk_raw(pack_api(5, 93, 681, 2731));
        assert_eq!(
            exotic,
            VulkanApiVersion {
                variant: 5,
                major: 93,
                minor: 681,
                patch: 2731,
            }
        );
        assert!(!exotic.meets_baseline_1_3());

        let v1_2 = VulkanApiVersion::from_vk_raw(pack_api(0, 1, 2, 999));
        let v1_3 = VulkanApiVersion::from_vk_raw(pack_api(0, 1, 3, 0));
        let v1_4 = VulkanApiVersion::from_vk_raw(pack_api(0, 1, 4, 305));
        let v2_0 = VulkanApiVersion::from_vk_raw(pack_api(0, 2, 0, 0));
        let v0_9 = VulkanApiVersion::from_vk_raw(pack_api(0, 0, 9, 0));
        let sc_1_3 = VulkanApiVersion::from_vk_raw(pack_api(1, 1, 3, 0));
        let sc_2_0 = VulkanApiVersion::from_vk_raw(pack_api(1, 2, 0, 0));

        assert!(!v0_9.meets_baseline_1_3());
        assert!(!v1_2.meets_baseline_1_3());
        assert!(v1_3.meets_baseline_1_3());
        assert!(v1_4.meets_baseline_1_3());
        assert!(v2_0.meets_baseline_1_3());
        assert!(!sc_1_3.meets_baseline_1_3());
        assert!(!sc_2_0.meets_baseline_1_3());
    }

    #[test]
    fn driver_id_and_device_type_decode_all_official_values_and_display() {
        let driver_cases = [
            (1, DriverId::AmdProprietary, "amd_proprietary"),
            (2, DriverId::AmdOpenSource, "amd_open_source"),
            (3, DriverId::MesaRadv, "mesa_radv"),
            (4, DriverId::NvidiaProprietary, "nvidia_proprietary"),
            (
                5,
                DriverId::IntelProprietaryWindows,
                "intel_proprietary_windows",
            ),
            (6, DriverId::IntelOpenSourceMesa, "intel_open_source_mesa"),
            (8, DriverId::QualcommProprietary, "qualcomm_proprietary"),
            (9, DriverId::ArmProprietary, "arm_proprietary"),
            (13, DriverId::MesaLlvmpipe, "mesa_llvmpipe"),
            (18, DriverId::MesaTurnip, "mesa_turnip"),
            (0, DriverId::Unknown(0), "unknown(0)"),
            (7, DriverId::Unknown(7), "unknown(7)"),
            (999, DriverId::Unknown(999), "unknown(999)"),
        ];
        for (raw, expected, label) in driver_cases {
            let decoded = DriverId::from_vk_raw(raw);
            assert_eq!(decoded, expected);
            assert_eq!(decoded.to_string(), label);
        }

        assert_eq!(DeviceType::from_vk_raw(0), DeviceType::Other);
        assert_eq!(DeviceType::from_vk_raw(1), DeviceType::IntegratedGpu);
        assert_eq!(DeviceType::from_vk_raw(2), DeviceType::DiscreteGpu);
        assert_eq!(DeviceType::from_vk_raw(3), DeviceType::VirtualGpu);
        assert_eq!(DeviceType::from_vk_raw(4), DeviceType::Cpu);
        assert_eq!(DeviceType::from_vk_raw(5), DeviceType::Other);
        assert_eq!(DeviceType::from_vk_raw(u32::MAX), DeviceType::Other);
    }

    #[test]
    fn decode_driver_version_covers_nvidia_intel_mesa_adreno_and_amdvlk() {
        let nv_610 = decode_driver_version(
            VENDOR_NVIDIA,
            DriverId::NvidiaProprietary,
            pack_nvidia(610, 88, 0, 0),
        );
        assert_eq!(nv_610, DriverVersion::new(610, 88, 0, 0));
        assert_eq!(nv_610.to_string(), "610.88.0.0");

        let nv_full = decode_driver_version(
            0,
            DriverId::NvidiaProprietary,
            pack_nvidia(535, 113, 21, 45),
        );
        assert_eq!(nv_full, DriverVersion::new(535, 113, 21, 45));
        assert_eq!(nv_full.to_string(), "535.113.21.45");

        let nv_unknown_fallback = decode_driver_version(
            VENDOR_NVIDIA,
            DriverId::Unknown(0),
            pack_nvidia(551, 86, 3, 19),
        );
        assert_eq!(nv_unknown_fallback, DriverVersion::new(551, 86, 3, 19));

        // Non-Unknown driver ID on NVIDIA vendor ID must NOT trigger NVIDIA fallback encoding.
        let non_unknown_on_nv = decode_driver_version(
            VENDOR_NVIDIA,
            DriverId::MesaLlvmpipe,
            pack_vk_make_version(25, 2, 8),
        );
        assert_eq!(non_unknown_on_nv, DriverVersion::new(25, 2, 8, 0));

        // Unknown driver ID on non-NVIDIA vendor uses standard VK_MAKE_VERSION.
        let unknown_on_amd = decode_driver_version(
            VENDOR_AMD,
            DriverId::Unknown(0),
            pack_vk_make_version(2, 0, 317),
        );
        assert_eq!(unknown_on_amd, DriverVersion::new(2, 0, 317, 0));

        let intel_win = decode_driver_version(
            VENDOR_INTEL,
            DriverId::IntelProprietaryWindows,
            pack_intel_win(101, 5522),
        );
        assert_eq!(intel_win, DriverVersion::new(101, 5522, 0, 0));
        assert_eq!(intel_win.to_string(), "101.5522.0.0");

        let intel_mesa = decode_driver_version(
            VENDOR_INTEL,
            DriverId::IntelOpenSourceMesa,
            pack_vk_make_version(24, 3, 1),
        );
        assert_eq!(intel_mesa, DriverVersion::new(24, 3, 1, 0));

        let mesa = decode_driver_version(
            VENDOR_AMD,
            DriverId::MesaRadv,
            pack_vk_make_version(25, 2, 8),
        );
        assert_eq!(mesa, DriverVersion::new(25, 2, 8, 0));

        // Qualcomm Adreno uses bit 9 of the 10-bit major field (512); must NOT mask with 0x7F.
        let adreno = decode_driver_version(
            VENDOR_QUALCOMM,
            DriverId::QualcommProprietary,
            pack_vk_make_version(512, 744, 12),
        );
        assert_eq!(adreno, DriverVersion::new(512, 744, 12, 0));

        let amdvlk = decode_driver_version(
            VENDOR_AMD,
            DriverId::AmdProprietary,
            pack_vk_make_version(2, 0, 317),
        );
        assert_eq!(amdvlk, DriverVersion::new(2, 0, 317, 0));
        assert_eq!(amdvlk.to_string(), "2.0.317.0");

        assert!(DriverVersion::new(534, 99, 0, 0) < DriverVersion::new(535, 0, 0, 0));
        assert!(DriverVersion::new(535, 0, 0, 0) < DriverVersion::new(535, 0, 0, 1));
    }

    #[test]
    fn feature_bits_and_shader_cache_mask_isolate_runtime_capabilities() {
        let all_individual = [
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
        ];
        let mut combined = DeviceFeatureBits::EMPTY;
        for bit in all_individual {
            assert_ne!(bit.bits(), 0);
            assert!(!combined.contains(bit));
            combined = combined.union(bit);
            assert!(combined.contains(bit));
        }
        assert_eq!(DeviceFeatureBits::from_bits(combined.bits()), combined);
        assert_eq!(
            DeviceFeatureBits::DYNAMIC_RENDERING.union(DeviceFeatureBits::DYNAMIC_RENDERING),
            DeviceFeatureBits::DYNAMIC_RENDERING
        );
        assert_eq!(
            DeviceFeatureBits::EMPTY.difference(DeviceFeatureBits::GRAPHICS_PIPELINE_LIBRARY),
            DeviceFeatureBits::EMPTY
        );
        assert!(
            !DeviceFeatureBits::BUFFER_DEVICE_ADDRESS
                .contains(DeviceFeatureBits::SHADER_CACHE_MASK)
        );
        assert!(combined.contains(DeviceFeatureBits::SHADER_CACHE_MASK));

        let cleared = combined.difference(DeviceFeatureBits::GRAPHICS_PIPELINE_LIBRARY);
        assert!(!cleared.contains(DeviceFeatureBits::GRAPHICS_PIPELINE_LIBRARY));
        assert!(cleared.contains(DeviceFeatureBits::SYNCHRONIZATION2));
        assert_eq!(
            combined.intersection(DeviceFeatureBits::SHADER_CACHE_MASK),
            DeviceFeatureBits::SHADER_CACHE_MASK
        );

        let runtime_only = DeviceFeatureBits::from_bits(0xFFFF_0000)
            .union(DeviceFeatureBits::DYNAMIC_RENDERING)
            .union(DeviceFeatureBits::EXTENDED_DYNAMIC_STATE)
            .union(DeviceFeatureBits::TIMELINE_SEMAPHORE)
            .union(DeviceFeatureBits::SYNCHRONIZATION2)
            .union(DeviceFeatureBits::HEADLESS_SURFACE)
            .union(DeviceFeatureBits::SWAPCHAIN)
            .union(DeviceFeatureBits::DEBUG_UTILS)
            .union(DeviceFeatureBits::EXTERNAL_MEMORY_HOST)
            .union(DeviceFeatureBits::GRAPHICS_PIPELINE_LIBRARY)
            .union(DeviceFeatureBits::VALIDATION_LAYER_AVAILABLE);
        let caps_runtime_only = DeviceCaps {
            max_image_dimension_2d: MAX_TARGET_DIMENSION,
            max_color_attachments: 4,
            features: runtime_only,
        };
        assert_eq!(caps_runtime_only.shader_cache_caps_bits(), 0);

        let caps_bda = DeviceCaps {
            features: runtime_only.union(DeviceFeatureBits::BUFFER_DEVICE_ADDRESS),
            ..caps_runtime_only
        };
        let caps_bda_no_gpl = DeviceCaps {
            features: caps_bda
                .features
                .difference(DeviceFeatureBits::GRAPHICS_PIPELINE_LIBRARY)
                .difference(DeviceFeatureBits::HEADLESS_SURFACE),
            ..caps_bda
        };
        assert_eq!(
            caps_bda.shader_cache_caps_bits(),
            u64::from(DeviceFeatureBits::BUFFER_DEVICE_ADDRESS.bits())
        );
        assert_eq!(
            caps_bda.shader_cache_caps_bits(),
            caps_bda_no_gpl.shader_cache_caps_bits()
        );

        let caps_di = DeviceCaps {
            features: DeviceFeatureBits::DESCRIPTOR_INDEXING,
            ..caps_runtime_only
        };
        assert_eq!(
            caps_di.shader_cache_caps_bits(),
            u64::from(DeviceFeatureBits::DESCRIPTOR_INDEXING.bits())
        );
        assert_ne!(
            caps_bda.shader_cache_caps_bits(),
            caps_di.shader_cache_caps_bits()
        );

        let caps_both = DeviceCaps {
            features: runtime_only.union(DeviceFeatureBits::SHADER_CACHE_MASK),
            ..caps_runtime_only
        };
        assert_eq!(
            caps_both.shader_cache_caps_bits(),
            u64::from(DeviceFeatureBits::SHADER_CACHE_MASK.bits())
        );
    }

    #[test]
    fn evaluate_device_policy_rejects_every_missing_baseline_and_optional_requirement() {
        let base = sample_facts(
            VENDOR_NVIDIA,
            0x2684,
            DeviceType::DiscreteGpu,
            DriverId::NvidiaProprietary,
            pack_nvidia(610, 88, 0, 0),
        );

        let mut old_api = base.clone();
        old_api.api_version = VulkanApiVersion::from_vk_raw(pack_api(0, 1, 2, 290));
        assert_eq!(
            evaluate_device_policy(&old_api, false, false),
            Err(VkBackendError::MissingBaselineFeature("vulkan_1_3"))
        );

        let mut sc_api = base.clone();
        sc_api.api_version = VulkanApiVersion::from_vk_raw(pack_api(1, 1, 3, 0));
        assert_eq!(
            evaluate_device_policy(&sc_api, false, false),
            Err(VkBackendError::MissingBaselineFeature("vulkan_1_3"))
        );

        let required_bits = [
            (DeviceFeatureBits::DYNAMIC_RENDERING, "dynamic_rendering"),
            (
                DeviceFeatureBits::EXTENDED_DYNAMIC_STATE,
                "extended_dynamic_state",
            ),
            (DeviceFeatureBits::TIMELINE_SEMAPHORE, "timeline_semaphore"),
            (DeviceFeatureBits::SWAPCHAIN, "VK_KHR_swapchain"),
        ];
        for (bit, expected_name) in required_bits {
            let mut missing = base.clone();
            missing.features = missing.features.difference(bit);
            assert_eq!(
                evaluate_device_policy(&missing, false, false),
                Err(VkBackendError::MissingBaselineFeature(expected_name))
            );
        }

        let mut small_dim = base.clone();
        small_dim.max_image_dimension_2d = MAX_TARGET_DIMENSION - 1;
        assert_eq!(
            evaluate_device_policy(&small_dim, false, false),
            Err(VkBackendError::MissingBaselineFeature(
                "max_image_dimension_2d"
            ))
        );

        let mut zero_attachments = base.clone();
        zero_attachments.max_color_attachments = 0;
        assert_eq!(
            evaluate_device_policy(&zero_attachments, false, false),
            Err(VkBackendError::MissingBaselineFeature(
                "max_color_attachments"
            ))
        );

        let mut no_headless = base.clone();
        no_headless.features = no_headless
            .features
            .difference(DeviceFeatureBits::HEADLESS_SURFACE);
        assert!(evaluate_device_policy(&no_headless, false, false).is_ok());
        assert_eq!(
            evaluate_device_policy(&no_headless, true, false),
            Err(VkBackendError::MissingBaselineFeature(
                "VK_EXT_headless_surface"
            ))
        );

        let mut no_val_layer = base.clone();
        no_val_layer.features = no_val_layer
            .features
            .difference(DeviceFeatureBits::VALIDATION_LAYER_AVAILABLE);
        let ok_without_val = evaluate_device_policy(&no_val_layer, true, false).unwrap();
        assert!(!ok_without_val.validation_enabled);
        assert_eq!(
            evaluate_device_policy(&no_val_layer, true, true),
            Err(VkBackendError::ValidationLayerUnavailable(
                "VK_LAYER_KHRONOS_validation"
            ))
        );

        let mut no_debug_utils = base.clone();
        no_debug_utils.features = no_debug_utils
            .features
            .difference(DeviceFeatureBits::DEBUG_UTILS);
        assert!(evaluate_device_policy(&no_debug_utils, true, false).is_ok());
        assert_eq!(
            evaluate_device_policy(&no_debug_utils, true, true),
            Err(VkBackendError::ValidationLayerUnavailable(
                "VK_EXT_debug_utils"
            ))
        );

        let mut big_limits = base.clone();
        big_limits.max_image_dimension_2d = MAX_TARGET_DIMENSION + 1024;
        big_limits.max_color_attachments = 8;
        let ok_full = evaluate_device_policy(&big_limits, true, true).unwrap();
        assert!(ok_full.validation_enabled);
        assert_eq!(
            ok_full.caps.max_image_dimension_2d,
            MAX_TARGET_DIMENSION + 1024
        );
        assert_eq!(ok_full.caps.max_color_attachments, 8);
    }

    #[test]
    fn built_in_quirks_handle_nvidia_gpl_boundary_llvmpipe_and_cpu_devices() {
        let nv_pre = sample_facts(
            VENDOR_NVIDIA,
            0x2684,
            DeviceType::DiscreteGpu,
            DriverId::NvidiaProprietary,
            pack_nvidia(534, 99, 0, 0),
        );
        let pol_pre: DevicePolicy = evaluate_device_policy(&nv_pre, true, true).unwrap();
        assert_eq!(pol_pre.driver_id, DriverId::NvidiaProprietary);
        assert_eq!(pol_pre.driver_version, DriverVersion::new(534, 99, 0, 0));
        assert!(!pol_pre.is_software_renderer);
        assert!(!pol_pre.force_strict_vb_rebind);
        assert!(
            !pol_pre
                .caps
                .features
                .contains(DeviceFeatureBits::GRAPHICS_PIPELINE_LIBRARY)
        );
        assert_eq!(pol_pre.quirk_logs.len(), DRIVER_QUIRKS.len());
        assert!(!pol_pre.quirk_logs[0].applied);
        assert!(pol_pre.quirk_logs[1].applied);
        assert_eq!(
            pol_pre.quirk_logs[1].format_log_line(),
            format!(
                "[VkQuirk] name=nvidia_pre_535_disable_gpl applied=true driver=nvidia_proprietary version=534.99.0.0 evidence=\"{}\"",
                DRIVER_QUIRKS[1].evidence
            )
        );

        // Exact boundary 535.0.0.0 must NOT disable GPL (max_version_exclusive).
        let nv_exact_535 = sample_facts(
            VENDOR_NVIDIA,
            0x2684,
            DeviceType::DiscreteGpu,
            DriverId::NvidiaProprietary,
            pack_nvidia(535, 0, 0, 0),
        );
        let pol_535 = evaluate_device_policy(&nv_exact_535, true, false).unwrap();
        assert!(
            pol_535
                .caps
                .features
                .contains(DeviceFeatureBits::GRAPHICS_PIPELINE_LIBRARY)
        );
        assert!(!pol_535.quirk_logs[1].applied);
        assert_eq!(
            pol_535.caps.shader_cache_caps_bits(),
            pol_pre.caps.shader_cache_caps_bits()
        );

        let nv_post = sample_facts(
            VENDOR_NVIDIA,
            0x2684,
            DeviceType::DiscreteGpu,
            DriverId::NvidiaProprietary,
            pack_nvidia(610, 88, 0, 0),
        );
        let pol_post = evaluate_device_policy(&nv_post, true, true).unwrap();
        assert!(
            pol_post
                .caps
                .features
                .contains(DeviceFeatureBits::GRAPHICS_PIPELINE_LIBRARY)
        );
        assert!(!pol_post.quirk_logs[0].applied);
        assert!(!pol_post.quirk_logs[1].applied);

        // llvmpipe marks software renderer via quirk even if device_type were reported as Other.
        let llvmpipe_other = sample_facts(
            VENDOR_MESA,
            0,
            DeviceType::Other,
            DriverId::MesaLlvmpipe,
            pack_vk_make_version(25, 2, 8),
        );
        let pol_llvm = evaluate_device_policy(&llvmpipe_other, true, true).unwrap();
        assert!(pol_llvm.is_software_renderer);
        assert!(pol_llvm.quirk_logs[0].applied);
        assert!(!pol_llvm.quirk_logs[1].applied);
        assert!(
            pol_llvm.quirk_logs[0]
                .format_log_line()
                .contains("[VkQuirk] name=llvmpipe_software_oracle applied=true driver=mesa_llvmpipe version=25.2.8.0")
        );

        // Generic CPU device (e.g., SwiftShader) marks software renderer without matching llvmpipe quirk.
        let swiftshader = sample_facts(
            0x1AE0,
            0xC0DE,
            DeviceType::Cpu,
            DriverId::Unknown(10),
            pack_vk_make_version(5, 0, 0),
        );
        let pol_cpu = evaluate_device_policy(&swiftshader, true, false).unwrap();
        assert!(pol_cpu.is_software_renderer);
        assert!(!pol_cpu.quirk_logs[0].applied);
        assert!(!pol_cpu.quirk_logs[1].applied);
    }

    const TEST_QUIRKS: &[DriverQuirkSpec] = &[
        DriverQuirkSpec {
            name: "amdvlk_pre_2_0_320_strict_vb",
            matcher: QuirkMatch::ByDriverId {
                driver_id: DriverId::AmdProprietary,
                max_version_exclusive: Some(DriverVersion::new(2, 0, 320, 0)),
            },
            effect: QuirkEffect::ForceStrictVbRebind,
            evidence: "synthetic test quirk for AMDVLK 2.0.xxx",
        },
        DriverQuirkSpec {
            name: "amd_rdna3_hw_disable_gpl",
            matcher: QuirkMatch::ByVendorHardware {
                vendor_id: VENDOR_AMD,
                device_id: Some(0x744C),
                max_version_exclusive: Some(DriverVersion::new(2, 0, 320, 0)),
            },
            effect: QuirkEffect::DisableGraphicsPipelineLibrary,
            evidence: "synthetic hardware device_id quirk",
        },
        DriverQuirkSpec {
            name: "arm_any_device_software_flag",
            matcher: QuirkMatch::ByVendorHardware {
                vendor_id: VENDOR_ARM,
                device_id: None,
                max_version_exclusive: None,
            },
            effect: QuirkEffect::MarkSoftwareRenderer,
            evidence: "synthetic vendor-only hardware quirk",
        },
    ];

    #[test]
    fn evaluate_device_policy_with_quirks_handles_amdvlk_version_boundary() {
        let amd_old_match = sample_facts(
            VENDOR_AMD,
            0x744C,
            DeviceType::DiscreteGpu,
            DriverId::AmdProprietary,
            pack_vk_make_version(2, 0, 317),
        );
        let pol_old =
            evaluate_device_policy_with_quirks(&amd_old_match, TEST_QUIRKS, false, false).unwrap();
        assert!(pol_old.force_strict_vb_rebind);
        assert!(
            !pol_old
                .caps
                .features
                .contains(DeviceFeatureBits::GRAPHICS_PIPELINE_LIBRARY)
        );
        assert!(!pol_old.is_software_renderer);
        assert_eq!(pol_old.quirk_logs.len(), 3);
        assert!(pol_old.quirk_logs[0].applied);
        assert!(pol_old.quirk_logs[1].applied);
        assert!(!pol_old.quirk_logs[2].applied);

        // Exact version boundary (2.0.320) must NOT trigger either version-bounded quirk.
        let amd_boundary = sample_facts(
            VENDOR_AMD,
            0x744C,
            DeviceType::DiscreteGpu,
            DriverId::AmdProprietary,
            pack_vk_make_version(2, 0, 320),
        );
        let pol_boundary =
            evaluate_device_policy_with_quirks(&amd_boundary, TEST_QUIRKS, false, false).unwrap();
        assert!(!pol_boundary.force_strict_vb_rebind);
        assert!(
            pol_boundary
                .caps
                .features
                .contains(DeviceFeatureBits::GRAPHICS_PIPELINE_LIBRARY)
        );
        assert!(!pol_boundary.quirk_logs[0].applied);
        assert!(!pol_boundary.quirk_logs[1].applied);

        // Strictly greater version (2.0.321) must also stay unapplied.
        let amd_newer = sample_facts(
            VENDOR_AMD,
            0x744C,
            DeviceType::DiscreteGpu,
            DriverId::AmdProprietary,
            pack_vk_make_version(2, 0, 321),
        );
        let pol_newer =
            evaluate_device_policy_with_quirks(&amd_newer, TEST_QUIRKS, false, false).unwrap();
        assert!(!pol_newer.quirk_logs[0].applied);
        assert!(!pol_newer.quirk_logs[1].applied);
    }

    #[test]
    fn evaluate_device_policy_with_quirks_handles_vendor_hardware_matchers_and_log_line() {
        // Different device_id on VENDOR_AMD skips ByVendorHardware { device_id: Some(0x744C) }.
        let amd_other_gpu = sample_facts(
            VENDOR_AMD,
            0x73BF,
            DeviceType::DiscreteGpu,
            DriverId::AmdProprietary,
            pack_vk_make_version(2, 0, 317),
        );
        let pol_other_gpu =
            evaluate_device_policy_with_quirks(&amd_other_gpu, TEST_QUIRKS, false, false).unwrap();
        assert!(pol_other_gpu.force_strict_vb_rebind);
        assert!(
            pol_other_gpu
                .caps
                .features
                .contains(DeviceFeatureBits::GRAPHICS_PIPELINE_LIBRARY)
        );
        assert!(pol_other_gpu.quirk_logs[0].applied);
        assert!(!pol_other_gpu.quirk_logs[1].applied);

        // Same device_id on wrong vendor_id must NOT match ByVendorHardware.
        let wrong_vendor_same_dev = sample_facts(
            VENDOR_INTEL,
            0x744C,
            DeviceType::IntegratedGpu,
            DriverId::IntelOpenSourceMesa,
            pack_vk_make_version(2, 0, 317),
        );
        let pol_wrong_vendor =
            evaluate_device_policy_with_quirks(&wrong_vendor_same_dev, TEST_QUIRKS, false, false)
                .unwrap();
        assert!(!pol_wrong_vendor.quirk_logs[1].applied);

        // Vendor-wide hardware quirk (device_id: None, max_version_exclusive: None).
        let arm_gpu = sample_facts(
            VENDOR_ARM,
            0x1234,
            DeviceType::IntegratedGpu,
            DriverId::ArmProprietary,
            pack_vk_make_version(44, 0, 0),
        );
        let pol_arm =
            evaluate_device_policy_with_quirks(&arm_gpu, TEST_QUIRKS, false, false).unwrap();
        assert!(pol_arm.is_software_renderer);
        assert!(pol_arm.quirk_logs[2].applied);

        let entry = QuirkLogEntry {
            name: "sample",
            applied: false,
            driver_id: DriverId::MesaTurnip,
            driver_version: DriverVersion::new(25, 1, 0, 0),
            evidence: "unit",
        };
        assert_eq!(
            entry.format_log_line(),
            "[VkQuirk] name=sample applied=false driver=mesa_turnip version=25.1.0.0 evidence=\"unit\""
        );
    }
}
