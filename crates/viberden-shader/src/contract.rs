//! Core shader translation contracts, cache keys, capabilities, and error types (`docs/architecture.md` §8.3).

use core::fmt;
use std::sync::Arc;

use viberden_policy::{PolicyId, PolicySet};

use crate::ir::{AttrId, ResourceInfo, WatchdogReport};

/// Monotonic shader translator revision included in every [`ShaderCacheKey`] and golden corpus.
///
/// Bump whenever emitted SPIR-V changes for any input; the golden corpus test enforces this.
pub const TRANSLATOR_REVISION: u32 = 53;

/// Revision of what fragment shaders become on a host without subgroup operations there. Apart from
/// [`TRANSLATOR_REVISION`], so that a change to it leaves the saved shaders of all other hosts.
const LONE_PIXEL_REVISION: u64 = 2;

/// `DescriptorSet` 0 binding stride separating each [`ShaderStage`] so Vertex, Fragment, Compute,
/// etc. never collide on `Binding` indices within a shared graphics/compute pipeline (§8.3.1).
pub const STAGE_BINDING_STRIDE: u32 = 256;

/// Relative base binding offset within a stage for `VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER` (`0..32`).
pub const UBO_BINDING_BASE: u32 = 0;
/// Hard per-stage cap for constant buffers (`0..32`: Maxwell `0..18`, Ampere `0..32` incl. root tables `24..31`).
pub const MAX_UBOS_PER_STAGE: u32 = 32;
/// Hard per-stage constant buffer cap for Maxwell `SM_53` shaders (`0..18`).
pub const MAX_MAXWELL_UBOS_PER_STAGE: u32 = 18;
/// Relative base binding offset within a stage for `VK_DESCRIPTOR_TYPE_STORAGE_BUFFER` (`32..96`).
pub const SSBO_BINDING_BASE: u32 = 32;
/// Hard per-stage cap for resolved SSBO slots (`0..64`).
pub const MAX_SSBOS_PER_STAGE: u32 = 64;
/// Relative base binding offset within a stage for `VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER` (`96..224`).
pub const COMBINED_IMAGE_SAMPLER_BINDING_BASE: u32 = 96;
/// Hard per-stage cap for combined image samplers (`0..128`).
pub const MAX_TEXTURES_PER_STAGE: u32 = 128;
/// Relative base binding offset within a stage for `VK_DESCRIPTOR_TYPE_STORAGE_IMAGE` (`224..256`).
pub const STORAGE_IMAGE_BINDING_BASE: u32 = 224;
/// Hard per-stage cap for storage images (`0..32`).
pub const MAX_STORAGE_IMAGES_PER_STAGE: u32 = 32;

/// Guaranteed Vulkan 1.3 minimum push constant block size ceiling in bytes (§8.3.1).
pub const MAX_PUSH_CONSTANT_BYTES: u32 = 128;

/// Versioned Push Constant ABI revision included in [`ShaderCacheKey`] (§8.3.1).
pub const PUSH_CONSTANT_ABI_VERSION: u32 = 2;

/// `u32` instance ID of the draw's first instance (`Subsequent` draws continue the previous count).
/// Present only in pipelines whose vertex stage reads [`SysVal::InstanceIndex`](crate::ir::SysVal).
pub const DRAW_INSTANCE_OFFSET_PUSH_CONSTANT: PushConstantField = PushConstantField {
    offset: 0,
    size: 4,
    align: 4,
    stage_mask: 1 << ShaderStage::Vertex.as_u8(),
};

/// Every field of the graphics push constant block (§8.3.1).
pub const GRAPHICS_PUSH_CONSTANTS: [PushConstantField; 1] = [DRAW_INSTANCE_OFFSET_PUSH_CONSTANT];

/// Versioned `DescriptorSet 0` binding plan revision included in [`ShaderCacheKey`] and
/// graphics/compute `PipelineKey` (§8.3.1, `#239 [B1]`).
pub const BINDING_PLAN_VERSION: u32 = 1;

/// Hard upper bound on a single bound SSBO range in bytes (16 MiB, §8.3.1 `#241`).
pub const MAX_SSBO_BIND_RANGE: u64 = 16 * 1024 * 1024;

/// Resource descriptor class in `DescriptorSet 0` (§8.3.1).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum BindingClass {
    Ubo,
    Ssbo,
    CombinedImageSampler,
    StorageImage,
}

impl BindingClass {
    /// Relative binding base within a stage (`STAGE_BINDING_STRIDE = 256`).
    #[must_use]
    pub const fn base_offset(self) -> u32 {
        match self {
            Self::Ubo => UBO_BINDING_BASE,
            Self::Ssbo => SSBO_BINDING_BASE,
            Self::CombinedImageSampler => COMBINED_IMAGE_SAMPLER_BINDING_BASE,
            Self::StorageImage => STORAGE_IMAGE_BINDING_BASE,
        }
    }

    /// Hard per-stage slot cap for this descriptor class.
    #[must_use]
    pub const fn max_per_stage(self) -> u32 {
        match self {
            Self::Ubo => MAX_UBOS_PER_STAGE,
            Self::Ssbo => MAX_SSBOS_PER_STAGE,
            Self::CombinedImageSampler => MAX_TEXTURES_PER_STAGE,
            Self::StorageImage => MAX_STORAGE_IMAGES_PER_STAGE,
        }
    }

    /// Raw Vulkan `VkDescriptorType` enum discriminant.
    #[must_use]
    pub const fn vk_descriptor_type_raw(self) -> i32 {
        match self {
            Self::Ubo => 6,                  // VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER
            Self::Ssbo => 7,                 // VK_DESCRIPTOR_TYPE_STORAGE_BUFFER
            Self::CombinedImageSampler => 1, // VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER
            Self::StorageImage => 3,         // VK_DESCRIPTOR_TYPE_STORAGE_IMAGE
        }
    }
}

/// Memory access mode for a bound resource entry (§8.3.1).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum ResourceAccess {
    ReadOnly,
    ReadWrite,
}

/// Single deterministic resource binding entry in `DescriptorSet 0` (§8.3.1).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct BindingPlanEntry {
    pub binding: u32,
    pub class: BindingClass,
    pub stage: ShaderStage,
    pub logical_index: u32,
    pub range_bytes: u32,
    pub access: ResourceAccess,
}

/// Validated, deterministically ordered `DescriptorSet 0` binding plan (§8.3.1).
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct BindingPlan {
    pub entries: Vec<BindingPlanEntry>,
}

/// Resolves a deterministic `DescriptorSet 0` binding for `(stage, class, logical_index)`,
/// failing closed on per-stage cap overflow.
pub fn resolve_descriptor_binding(
    stage: ShaderStage,
    class: BindingClass,
    logical_index: u32,
) -> Result<u32, ShaderError> {
    if logical_index >= class.max_per_stage() {
        return Err(ShaderError::ResourceBindingError {
            reason: "logical descriptor index exceeds per-stage class cap",
        });
    }
    Ok(stage_binding_base(stage)
        .saturating_add(class.base_offset())
        .saturating_add(logical_index))
}

/// Validates and deterministically sorts `entries` into a collision-free [`BindingPlan`].
pub fn build_binding_plan(mut entries: Vec<BindingPlanEntry>) -> Result<BindingPlan, ShaderError> {
    for entry in &entries {
        let expected = resolve_descriptor_binding(entry.stage, entry.class, entry.logical_index)?;
        if entry.binding != expected {
            return Err(ShaderError::ResourceBindingError {
                reason: "binding plan entry disagrees with deterministic binding formula",
            });
        }
    }
    entries.sort_by_key(|e| e.binding);
    for pair in entries.windows(2) {
        if let [a, b] = pair
            && a.binding == b.binding
        {
            return Err(ShaderError::ResourceBindingError {
                reason: "duplicate descriptor binding collision in binding plan",
            });
        }
    }
    Ok(BindingPlan { entries })
}

/// Base Vulkan `Binding` index in `DescriptorSet 0` for `stage`.
#[must_use]
pub const fn stage_binding_base(stage: ShaderStage) -> u32 {
    (stage.as_u8() as u32).saturating_mul(STAGE_BINDING_STRIDE)
}

/// Vulkan `Binding` index in `DescriptorSet 0` for guest constant buffer `cbuf_index` in `stage`.
#[must_use]
pub const fn cbuf_descriptor_binding(stage: ShaderStage, cbuf_index: u32) -> u32 {
    stage_binding_base(stage)
        .saturating_add(UBO_BINDING_BASE)
        .saturating_add(cbuf_index)
}

/// Vulkan `Binding` index in `DescriptorSet 0` for resolved SSBO `slot` in `stage`.
#[must_use]
pub const fn ssbo_descriptor_binding(stage: ShaderStage, slot: u32) -> u32 {
    stage_binding_base(stage)
        .saturating_add(SSBO_BINDING_BASE)
        .saturating_add(slot)
}

/// Bits of a resource binding that hold the Vulkan `Binding`; the rest are the array element.
const ARRAY_ELEMENT_SHIFT: u32 = 16;

/// Resource binding of `element` in the array of descriptors at the Vulkan `Binding` `binding`.
///
/// Like any other it is unique in the program, so it can be a key. Only what creates a set layout or
/// writes a descriptor needs the two parts ([`split_array_binding`]).
#[must_use]
pub const fn array_element_binding(binding: u32, element: u32) -> u32 {
    binding | element << ARRAY_ELEMENT_SHIFT
}

/// Vulkan `Binding` and array element of a resource binding.
#[must_use]
pub const fn split_array_binding(binding: u32) -> (u32, u32) {
    (
        binding & ((1 << ARRAY_ELEMENT_SHIFT) - 1),
        binding >> ARRAY_ELEMENT_SHIFT,
    )
}

/// Vulkan `Binding` index in `DescriptorSet 0` for 2D combined image sampler `rank` in `stage`.
#[must_use]
pub const fn texture_2d_descriptor_binding(stage: ShaderStage, rank: u32) -> u32 {
    stage_binding_base(stage)
        .saturating_add(COMBINED_IMAGE_SAMPLER_BINDING_BASE)
        .saturating_add(rank)
}

/// Vulkan `Binding` index in `DescriptorSet 0` for storage image `slot` in `stage`.
#[must_use]
pub const fn storage_image_descriptor_binding(stage: ShaderStage, slot: u32) -> u32 {
    stage_binding_base(stage)
        .saturating_add(STORAGE_IMAGE_BINDING_BASE)
        .saturating_add(slot)
}

/// Descriptor for one field in the versioned Push Constant ABI block (§8.3.1).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct PushConstantField {
    pub offset: u32,
    pub size: u32,
    pub align: u32,
    /// Bitmask of consuming [`ShaderStage`] discriminants (`1 << stage.as_u8()`).
    pub stage_mask: u8,
}

/// Validates a Push Constant block layout against the Vulkan 1.3 128 B ceiling, natural alignment,
/// 4-byte granularity, and non-overlap rules (§8.3.1). Returns total byte size.
pub fn validate_push_constant_layout(fields: &[PushConstantField]) -> Result<u32, ShaderError> {
    let mut ranges: Vec<(u32, u32)> = Vec::with_capacity(fields.len());
    let mut max_end = 0u32;
    for f in fields {
        if f.size == 0 || !f.size.is_multiple_of(4) {
            return Err(ShaderError::ResourceBindingError {
                reason: "push constant field size must be a non-zero multiple of 4 bytes",
            });
        }
        if f.align == 0 || !f.align.is_power_of_two() || !f.offset.is_multiple_of(f.align) {
            return Err(ShaderError::ResourceBindingError {
                reason: "push constant field violates natural alignment",
            });
        }
        if f.stage_mask == 0 {
            return Err(ShaderError::ResourceBindingError {
                reason: "push constant field must declare at least one consuming stage",
            });
        }
        let end = f
            .offset
            .checked_add(f.size)
            .ok_or(ShaderError::ResourceBindingError {
                reason: "push constant field range overflow",
            })?;
        if end > MAX_PUSH_CONSTANT_BYTES {
            return Err(ShaderError::ResourceBindingError {
                reason: "push constant layout exceeds 128-byte Vulkan 1.3 ceiling",
            });
        }
        ranges.push((f.offset, end));
        max_end = max_end.max(end);
    }
    ranges.sort_unstable_by_key(|&(start, _)| start);
    for pair in ranges.windows(2) {
        if let [a, b] = pair
            && a.1 > b.0
        {
            return Err(ShaderError::ResourceBindingError {
                reason: "overlapping push constant fields",
            });
        }
    }
    Ok(max_end)
}

/// Guest GPU shader instruction set architecture selected for translation.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ShaderIsa {
    /// Switch 1 / Tegra X1 Maxwell `SM_53` (64-bit SASS instructions in 32-byte bundles).
    #[default]
    Maxwell,
    /// Switch 2 / T239 Ampere `SM_86`/`SM_87` (128-bit SASS instructions with embedded sched bits).
    Ampere,
}

impl ShaderIsa {
    /// Stable numeric discriminant for deterministic [`ShaderCacheKey`] hashing.
    #[must_use]
    pub const fn as_u8(self) -> u8 {
        match self {
            Self::Maxwell => 0,
            Self::Ampere => 1,
        }
    }
}

/// Logical shader pipeline stage (Ampere/Switch 2 superset including `Task` and `Mesh`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ShaderStage {
    Vertex,
    TessControl,
    TessEval,
    Geometry,
    Fragment,
    Compute,
    Task,
    Mesh,
}

impl ShaderStage {
    /// Stable numeric discriminant for deterministic cache-key hashing.
    #[must_use]
    pub const fn as_u8(self) -> u8 {
        match self {
            Self::Vertex => 0,
            Self::TessControl => 1,
            Self::TessEval => 2,
            Self::Geometry => 3,
            Self::Fragment => 4,
            Self::Compute => 5,
            Self::Task => 6,
            Self::Mesh => 7,
        }
    }
}

/// Host Vulkan device capabilities that affect emitted SPIR-V and therefore enter [`ShaderCacheKey`].
#[expect(
    clippy::struct_excessive_bools,
    reason = "device capability flags map 1:1 to Vulkan feature booleans entering ShaderCacheKey"
)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct DeviceCaps {
    pub supports_float16: bool,
    pub supports_int8: bool,
    pub supports_buffer_device_address: bool,
    /// `VkPhysicalDeviceVulkan12Features::shaderStorageBufferArrayNonUniformIndexing` (gates global
    /// memory through an array of pointers).
    pub supports_descriptor_indexing: bool,
    pub supports_mesh_shader: bool,
    /// `VK_EXT_shader_atomic_float::shaderBufferFloat32AtomicAdd` (gates `RED.ADD.F32`/`ATOM.F32`, §8.3.1).
    pub supports_buffer_f32_atomic_add: bool,
    /// `VK_KHR_shader_atomic_int64::shaderBufferInt64Atomics` (gates 64-bit global atomics, §8.3.1).
    pub supports_buffer_i64_atomics: bool,
    /// `VK_EXT_robustness2::robustBufferAccess2` (required for fail-closed SSBO OOB protection, `#241`).
    pub supports_robust_buffer_access2: bool,
    /// `VkPhysicalDeviceFeatures::imageCubeArray` (gates `CubeArray` / `SampledCubeArray`).
    pub supports_image_cube_array: bool,
    /// `VkPhysicalDeviceFeatures::shaderImageGatherExtended` (gates dynamic `TLD4` `Offset`).
    pub supports_image_gather_extended: bool,
    /// `VK_EXT_shader_viewport_index_layer` (gates Vertex shader `Layer` / `ViewportIndex` outputs).
    pub supports_shader_viewport_index_layer: bool,
    /// `VkPhysicalDeviceFeatures::shaderStorageImageReadWithoutFormat` (gates `SULD.P` `Unknown`).
    pub supports_storage_image_read_without_format: bool,
    /// `VkPhysicalDeviceFeatures::shaderStorageImageWriteWithoutFormat` (gates `SUST.P` `Unknown`).
    pub supports_storage_image_write_without_format: bool,
    /// `VkPhysicalDeviceFeatures::shaderClipDistance` (gates `OpCapability ClipDistance` for VS/FS `ClipDistance`).
    pub supports_shader_clip_distance: bool,
    /// `VkPhysicalDeviceFeatures::geometryShader` (gates `OpCapability Geometry` for FS `Layer`).
    pub supports_geometry_shader: bool,
    /// `VkPhysicalDeviceFeatures::multiViewport` (gates `OpCapability MultiViewport` for FS `ViewportIndex`).
    pub supports_multi_viewport: bool,
    /// `VkPhysicalDeviceFeatures::tessellationShader` (gates `OpCapability Tessellation` for `TCS`/`TES`).
    pub supports_tessellation_shader: bool,
    /// `VK_EXT_shader_demote_to_helper_invocation` (gates `OpDemoteToHelperInvocation` / `OpIsHelperInvocationEXT`).
    pub supports_demote_to_helper_invocation: bool,
    /// `VkPhysicalDeviceFeatures::dualSrcBlend` (gates dual-source blend `Index` decorations).
    pub supports_dual_src_blend: bool,
    /// The host binds the global bindless texture heap (`DescriptorSet 1`): non-uniform sampled
    /// image/sampler array indexing with update-after-bind and partially bound bindings. Gates
    /// texture handles that are not one constant buffer word.
    pub supports_bindless_texture_heap: bool,
    /// `VkPhysicalDeviceVulkan12Properties::shaderDenormFlushToZeroFloat32`: enables SPIR-V
    /// `OpCapability DenormFlushToZero` + `OpExecutionMode %main DenormFlushToZero 32` for
    /// pure-FTZ FP32 shaders instead of per-instruction software subnormal flush sequences.
    pub supports_fp32_denorm_flush: bool,
    /// `VK_EXT_transform_feedback::transformFeedback`: gates `OpCapability TransformFeedback`
    /// and `OpExecutionMode %main Xfb` output capture decorations.
    pub supports_transform_feedback: bool,
    /// `VkPhysicalDeviceSubgroupProperties` has shuffles for the fragment stage. Without them, reads
    /// inside a quad go through derivatives.
    pub supports_fragment_subgroups: bool,
    /// Host `VkPhysicalDeviceLimits::minStorageBufferOffsetAlignment` (power of two in `16..=256` B).
    /// Enters [`ShaderCacheKey`] because Model `(a)` SSBO accesses compute
    /// `sub_offset = low_u32(cbuf_addr) & (align - 1)` directly in the shader (`#239 [B1]`).
    pub min_storage_buffer_offset_align: u32,
    pub subgroup_size: u32,
}

impl Default for DeviceCaps {
    fn default() -> Self {
        Self {
            supports_float16: false,
            supports_int8: false,
            supports_buffer_device_address: false,
            supports_descriptor_indexing: false,
            supports_mesh_shader: false,
            supports_buffer_f32_atomic_add: false,
            supports_buffer_i64_atomics: false,
            supports_robust_buffer_access2: false,
            supports_image_cube_array: false,
            supports_image_gather_extended: false,
            supports_shader_viewport_index_layer: false,
            supports_storage_image_read_without_format: false,
            supports_storage_image_write_without_format: false,
            supports_shader_clip_distance: false,
            supports_geometry_shader: false,
            supports_multi_viewport: false,
            supports_tessellation_shader: false,
            supports_demote_to_helper_invocation: false,
            supports_dual_src_blend: false,
            supports_bindless_texture_heap: false,
            supports_fp32_denorm_flush: false,
            supports_transform_feedback: false,
            supports_fragment_subgroups: true,
            min_storage_buffer_offset_align: 16,
            subgroup_size: 32,
        }
    }
}

impl DeviceCaps {
    /// Effective power-of-two SSBO offset alignment in `16..=256` bytes (`#239 [B1]`).
    #[must_use]
    pub const fn effective_ssbo_offset_align(&self) -> u32 {
        let clamped = match self.min_storage_buffer_offset_align {
            ..=16 => 16,
            256.. => 256,
            v => v,
        };
        clamped.next_power_of_two()
    }

    /// Packs all capability fields into a deterministic 64-bit word for cache-key hashing.
    #[must_use]
    pub const fn caps_bits(&self) -> u64 {
        let align_bits = (self.effective_ssbo_offset_align() as u64) << 16;
        let mut bits = ((self.subgroup_size as u64) << 32).wrapping_add(align_bits);
        if self.supports_float16 {
            bits = bits.wrapping_add(1);
        }
        if self.supports_int8 {
            bits = bits.wrapping_add(1 << 1);
        }
        if self.supports_buffer_device_address {
            bits = bits.wrapping_add(1 << 2);
        }
        if self.supports_descriptor_indexing {
            bits = bits.wrapping_add(1 << 3);
        }
        if self.supports_mesh_shader {
            bits = bits.wrapping_add(1 << 4);
        }
        if self.supports_buffer_f32_atomic_add {
            bits = bits.wrapping_add(1 << 5);
        }
        if self.supports_buffer_i64_atomics {
            bits = bits.wrapping_add(1 << 6);
        }
        if self.supports_robust_buffer_access2 {
            bits = bits.wrapping_add(1 << 7);
        }
        if self.supports_image_cube_array {
            bits = bits.wrapping_add(1 << 8);
        }
        if self.supports_image_gather_extended {
            bits = bits.wrapping_add(1 << 9);
        }
        if self.supports_shader_viewport_index_layer {
            bits = bits.wrapping_add(1 << 10);
        }
        if self.supports_storage_image_read_without_format {
            bits = bits.wrapping_add(1 << 11);
        }
        if self.supports_storage_image_write_without_format {
            bits = bits.wrapping_add(1 << 12);
        }
        if self.supports_shader_clip_distance {
            bits = bits.wrapping_add(1 << 13);
        }
        if self.supports_geometry_shader {
            bits = bits.wrapping_add(1 << 14);
        }
        if self.supports_multi_viewport {
            bits = bits.wrapping_add(1 << 15);
        }
        // Bits 16..=24 hold `align_bits` (`16..=256 << 16`); pack tessellation at bit 25.
        if self.supports_tessellation_shader {
            bits = bits.wrapping_add(1 << 25);
        }
        if self.supports_demote_to_helper_invocation {
            bits = bits.wrapping_add(1 << 26);
        }
        if self.supports_dual_src_blend {
            bits = bits.wrapping_add(1 << 27);
        }
        if self.supports_bindless_texture_heap {
            bits = bits.wrapping_add(1 << 28);
        }
        if self.supports_fp32_denorm_flush {
            bits = bits.wrapping_add(1 << 29);
        }
        if self.supports_transform_feedback {
            bits = bits.wrapping_add(1 << 30);
        }
        if !self.supports_fragment_subgroups {
            // Far above the size of any subgroup, which begins at bit 32.
            bits = bits.wrapping_add(LONE_PIXEL_REVISION << 48);
        }
        bits
    }
}

/// Resolved policy for unknown guest shader opcodes (`PolicyId::ShaderUnknownOpcode`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ShaderUnknownOpcodePolicy {
    /// Fail closed with [`ShaderError::UnknownOpcode`] (default / exact mode).
    Exact,
    /// Declared mitigation: emit NOP and increment the mitigation counter.
    ZeroNop,
}

impl ShaderUnknownOpcodePolicy {
    /// Resolves the active unknown-opcode policy from an immutable [`PolicySet`] snapshot.
    #[must_use]
    pub fn from_policy_set(policies: &PolicySet) -> Self {
        if policies.mode_name(PolicyId::ShaderUnknownOpcode) == "zero_nop" {
            Self::ZeroNop
        } else {
            Self::Exact
        }
    }
}

/// Maximum number of Fragment shader color output targets (`location = 0..8`).
pub const MAX_COLOR_OUTPUT_TARGETS: usize = 8;

/// Host render-target component numeric class for Fragment shader color outputs (`location = 0..8`).
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ColorOutputType {
    /// Floating-point, normalized (`UNORM`/`SNORM`), or `SRGB` attachment (`vec4<f32>`).
    #[default]
    Float,
    /// Unsigned integer attachment (`*_UINT`, `vec4<u32>`).
    Uint,
    /// Signed integer attachment (`*_SINT`, `vec4<i32>`).
    Sint,
}

impl ColorOutputType {
    /// Stable 2-bit numeric discriminant for deterministic cache-key packing.
    #[must_use]
    pub const fn as_u8(self) -> u8 {
        match self {
            Self::Float => 0,
            Self::Uint => 1,
            Self::Sint => 2,
        }
    }
}

/// Packs 8 [`ColorOutputType`] slots into 16 low bits (2 bits per slot `0..8`), yielding `0` when
/// all targets are [`ColorOutputType::Float`].
#[must_use]
pub const fn pack_color_output_types(types: &[ColorOutputType; MAX_COLOR_OUTPUT_TARGETS]) -> u64 {
    let [t0, t1, t2, t3, t4, t5, t6, t7] = *types;
    (t0.as_u8() as u64)
        .wrapping_add((t1.as_u8() as u64) << 2)
        .wrapping_add((t2.as_u8() as u64) << 4)
        .wrapping_add((t3.as_u8() as u64) << 6)
        .wrapping_add((t4.as_u8() as u64) << 8)
        .wrapping_add((t5.as_u8() as u64) << 10)
        .wrapping_add((t6.as_u8() as u64) << 12)
        .wrapping_add((t7.as_u8() as u64) << 14)
}

/// Fixed-function Fragment alpha-test comparison operator (`ALPHA_TEST_FUNC`).
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, Hash)]
pub enum AlphaTestFunc {
    Never,
    Less,
    Equal,
    LessOrEqual,
    Greater,
    NotEqual,
    GreaterOrEqual,
    #[default]
    Always,
}

impl AlphaTestFunc {
    /// Stable 3-bit discriminant for deterministic cache-key hashing.
    #[must_use]
    pub const fn as_u8(self) -> u8 {
        match self {
            Self::Never => 0,
            Self::Less => 1,
            Self::Equal => 2,
            Self::LessOrEqual => 3,
            Self::Greater => 4,
            Self::NotEqual => 5,
            Self::GreaterOrEqual => 6,
            Self::Always => 7,
        }
    }
}

/// Fixed-function Fragment alpha-test configuration (`ALPHA_TEST_ENABLED`/`FUNC`/`REF`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct AlphaTestConfig {
    pub func: AlphaTestFunc,
    pub ref_bits: u32,
}

/// Maxwell `VIEWPORT_TRANSFORM.swizzle` 4-lane clip-space swizzle (`0..=7`: `+X,-X,+Y,-Y,+Z,-Z,+W,-W`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct ViewportSwizzle {
    lanes: [u8; 4],
}

impl ViewportSwizzle {
    /// Identity clip-space swizzle (`+X, +Y, +Z, +W`).
    pub const IDENTITY: Self = Self {
        lanes: [0, 2, 4, 6],
    };

    /// Constructs a [`ViewportSwizzle`] from 4 raw lane codes, returning `None` if any lane is `>= 8`.
    #[must_use]
    pub const fn try_from_lanes(lanes: [u8; 4]) -> Option<Self> {
        if lanes[0] < 8 && lanes[1] < 8 && lanes[2] < 8 && lanes[3] < 8 {
            Some(Self { lanes })
        } else {
            None
        }
    }

    /// Returns the 4 validated clip-space lane codes (`0..=7`).
    #[must_use]
    pub const fn lanes(self) -> [u8; 4] {
        self.lanes
    }

    /// Decodes a raw Maxwell `VIEWPORT_TRANSFORM.swizzle` register word (`x=[2:0], y=[6:4], z=[10:8], w=[14:12]`).
    #[must_use]
    pub const fn from_maxwell_raw(raw: u32) -> Self {
        Self {
            lanes: [
                (raw & 7) as u8,
                ((raw >> 4) & 7) as u8,
                ((raw >> 8) & 7) as u8,
                ((raw >> 12) & 7) as u8,
            ],
        }
    }

    /// Returns `true` when all 4 lanes are identity (`+X, +Y, +Z, +W`).
    #[must_use]
    pub const fn is_identity(self) -> bool {
        self.lanes[0] == 0 && self.lanes[1] == 2 && self.lanes[2] == 4 && self.lanes[3] == 6
    }

    /// Packs the 4 lane codes into a `u64` for deterministic cache-key hashing.
    #[must_use]
    pub const fn packed(self) -> u64 {
        u32::from_le_bytes(self.lanes) as u64
    }
}

impl Default for ViewportSwizzle {
    fn default() -> Self {
        Self::IDENTITY
    }
}

/// Geometry shader input primitive topology (supplied by Maxwell 3D draw topology).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum GeometryInputTopology {
    Points,
    Lines,
    LinesAdjacency,
    #[default]
    Triangles,
    TrianglesAdjacency,
}

impl GeometryInputTopology {
    /// Number of input vertices per primitive (`1, 2, 4, 3, 6`).
    #[must_use]
    pub const fn vertex_count(self) -> u32 {
        match self {
            Self::Points => 1,
            Self::Lines => 2,
            Self::LinesAdjacency => 4,
            Self::Triangles => 3,
            Self::TrianglesAdjacency => 6,
        }
    }

    /// Stable numeric discriminant for deterministic [`ShaderCacheKey`] hashing.
    #[must_use]
    pub const fn as_u8(self) -> u8 {
        match self {
            Self::Points => 0,
            Self::Lines => 1,
            Self::LinesAdjacency => 2,
            Self::Triangles => 3,
            Self::TrianglesAdjacency => 4,
        }
    }
}

/// Geometry shader output primitive topology (decoded from Maxwell SPH `common3[27:24]`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum GeometryOutputTopology {
    Points,
    LineStrip,
    TriangleStrip,
}

impl GeometryOutputTopology {
    /// Decodes Maxwell SPH `common3[27:24]` (`1=PointList, 6=LineStrip, 7=TriangleStrip`).
    #[must_use]
    pub const fn from_sph_raw(raw: u8) -> Option<Self> {
        match raw {
            1 => Some(Self::Points),
            6 => Some(Self::LineStrip),
            7 => Some(Self::TriangleStrip),
            _ => None,
        }
    }

    /// Encodes as Maxwell SPH `common3[27:24]` raw value.
    #[must_use]
    pub const fn to_sph_raw(self) -> u8 {
        match self {
            Self::Points => 1,
            Self::LineStrip => 6,
            Self::TriangleStrip => 7,
        }
    }
}

/// Words of the vertex attribute space. Bit `n` is the word at byte `4 * n`, the layout of
/// `POST_VTG_SHADER_ATTRIBUTE_SKIP_MASK`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub struct AttributeWords(pub [u32; 8]);

impl AttributeWords {
    /// The words of `attrs`, without those of a tessellation patch or of a pixel.
    #[must_use]
    pub fn of(attrs: &[AttrId]) -> Self {
        let mut words = Self::default();
        for attr in attrs {
            let word = match *attr {
                AttrId::Layer => 25,
                AttrId::ViewportIndex => 26,
                AttrId::PointSize => 27,
                AttrId::Position(c) => usize::from(c & 3).saturating_add(28),
                AttrId::Generic(slot, c) => {
                    usize::from(((slot & 31) << 2) | (c & 3)).saturating_add(32)
                }
                AttrId::ClipDistance(plane) => usize::from(plane & 7).saturating_add(176),
                _ => continue,
            };
            if let Some(bits) = words.0.get_mut(word / 32) {
                *bits |= 1 << (word % 32);
            }
        }
        words
    }

    /// The words that are not in `other`.
    #[must_use]
    pub fn without(mut self, other: Self) -> Self {
        for (bits, other) in self.0.iter_mut().zip(other.0) {
            *bits &= !other;
        }
        self
    }

    /// Byte offsets of the words, in order.
    pub fn byte_offsets(self) -> impl Iterator<Item = u32> {
        (0u32..).step_by(128).zip(self.0).flat_map(|(base, bits)| {
            (0..32u32)
                .filter(move |bit| (bits >> bit) & 1 != 0)
                .map(move |bit| base.saturating_add(bit.saturating_mul(4)))
        })
    }
}

/// Tessellation evaluation domain (`OpExecutionMode Triangles`/`Quads`/`Isolines`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum TessellationDomain {
    #[default]
    Triangles,
    Quads,
    Isolines,
}

impl TessellationDomain {
    #[must_use]
    pub const fn as_u8(self) -> u8 {
        match self {
            Self::Triangles => 0,
            Self::Quads => 1,
            Self::Isolines => 2,
        }
    }
}

/// Tessellation evaluation spacing (`SpacingEqual`/`SpacingFractionalEven`/`SpacingFractionalOdd`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum TessellationSpacing {
    #[default]
    Equal,
    FractionalEven,
    FractionalOdd,
}

impl TessellationSpacing {
    #[must_use]
    pub const fn as_u8(self) -> u8 {
        match self {
            Self::Equal => 0,
            Self::FractionalEven => 1,
            Self::FractionalOdd => 2,
        }
    }
}

/// Tessellation evaluation primitive winding (`VertexOrderCw`/`VertexOrderCcw`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum TessellationWinding {
    Cw,
    #[default]
    Ccw,
}

impl TessellationWinding {
    #[must_use]
    pub const fn as_u8(self) -> u8 {
        match self {
            Self::Cw => 0,
            Self::Ccw => 1,
        }
    }
}

/// Tessellation shader pipeline configuration entering [`ShaderCacheKey`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct TessellationConfig {
    pub domain: TessellationDomain,
    pub spacing: TessellationSpacing,
    pub winding: TessellationWinding,
    pub point_mode: bool,
    /// Fallback TCS `OutputVertices` (`1..=32`) when SPH `common2[31:24] == 0`.
    pub output_vertices: u32,
}

impl Default for TessellationConfig {
    fn default() -> Self {
        Self {
            domain: TessellationDomain::Triangles,
            spacing: TessellationSpacing::Equal,
            winding: TessellationWinding::Ccw,
            point_mode: false,
            output_vertices: 3,
        }
    }
}

impl TessellationConfig {
    #[must_use]
    pub const fn packed(self) -> u64 {
        (self.domain.as_u8() as u64)
            .wrapping_add((self.spacing.as_u8() as u64) << 4)
            .wrapping_add((self.winding.as_u8() as u64) << 8)
            .wrapping_add((self.point_mode as u64) << 12)
            .wrapping_add((self.output_vertices as u64) << 16)
    }
}

/// Host Vulkan vertex attribute component type for `Vertex` stage `Generic` inputs.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum VertexInputType {
    #[default]
    Float,
    Uint,
    Sint,
    /// No vertex stream feeds the slot: the shader reads `(0, 0, 0, 1)`.
    Constant,
}

impl VertexInputType {
    #[must_use]
    pub const fn as_u8(self) -> u8 {
        match self {
            Self::Float => 0,
            Self::Uint => 1,
            Self::Sint => 2,
            Self::Constant => 3,
        }
    }
}

/// Single coalesced SPIR-V Transform Feedback (`Xfb`) output capture binding.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct XfbVarying {
    /// Target transform feedback buffer binding (`0..4`, `OpDecorate XfbBuffer`).
    pub buffer: u8,
    /// Output stream index (`0..4`; non-zero requires `GeometryStreams`).
    pub stream: u8,
    /// Number of consecutive 32-bit components captured (`1..=4`).
    pub components: u8,
    /// Byte offset within the captured output vertex (`OpDecorate Offset`).
    pub offset: u16,
    /// Captured output vertex stride in bytes (`OpDecorate XfbStride`).
    pub stride: u16,
}

/// Transform feedback (stream-out) capture specification entering [`TranslateConfig`] and
/// [`ShaderCacheKey`].
///
/// Entries are keyed by Maxwell attribute byte index (`byte_offset / 4`):
/// - `25` = `Layer`, `26` = `ViewportIndex`, `27` = `PointSize`
/// - `28` = `Position` (`components == 4`)
/// - `32..=159` = `Generic(loc = (idx - 32) / 4, comp = (idx - 32) % 4)`
#[derive(Debug, Default, Clone, PartialEq, Eq, Hash)]
pub struct XfbConfig {
    /// Sorted `(maxwell_attr_index, varying)` entries.
    pub varyings: Vec<(u8, XfbVarying)>,
}

impl XfbConfig {
    /// Returns the capture specification starting at Maxwell attribute index `attr`, if any.
    #[must_use]
    pub fn varying_at(&self, attr: u8) -> Option<XfbVarying> {
        self.varyings
            .iter()
            .find(|&&(a, _)| a == attr)
            .map(|&(_, v)| v)
    }

    /// Returns `true` iff any component of `Generic(loc, 0..4)` is captured by transform feedback.
    #[must_use]
    pub fn has_generic(&self, loc: u8) -> bool {
        let base = 32_u16.wrapping_add(u16::from(loc).wrapping_mul(4));
        let end = base.wrapping_add(4);
        self.varyings.iter().any(|&(attr, _)| {
            let a = u16::from(attr);
            a >= base && a < end
        })
    }
}

/// Immutable per-translation configuration snapshot (`docs/architecture.md` §4.4, §8.3).
#[expect(
    clippy::struct_excessive_bools,
    reason = "translation options mirror independent Maxwell fixed-function stage flags entering ShaderCacheKey"
)]
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TranslateConfig {
    pub unknown_opcode_policy: ShaderUnknownOpcodePolicy,
    pub translate_policy_bits: u64,
    pub device_caps: DeviceCaps,
    pub ir_visit_budget: u32,
    pub watchdog_threshold_ms: u64,
    pub color_output_types: [ColorOutputType; MAX_COLOR_OUTPUT_TARGETS],
    /// Optional fixed-function Vertex `BuiltIn PointSize` override (IEEE-754 `f32` bits).
    /// When `Some(bits)` on a Vertex shader, `gl_PointSize` is emitted with this constant value
    /// and any shader `AST 0x06C` store is ignored (matching Maxwell `POINT_SIZE_ATTRIBUTE == 0`).
    pub fixed_state_point_size: Option<u32>,
    /// When `true` on a Fragment shader, `AttrId::PointCoord(1)` emits `1.0 - gl_PointCoord.y`
    /// (matching Maxwell `POINT_SPRITE.origin == Bottom`). Default `false` uses Vulkan `Top` origin.
    pub invert_point_coord_y: bool,
    /// When `true` on a Fragment shader, emits `OpExecutionMode %main DepthReplacing` and
    /// quantizes `gl_FragCoord.z` into `BuiltIn FragDepth` with exact 24-bit UNORM spacing
    /// (for host devices emulating `D24_UNORM_S8_UINT` via `D32_SFLOAT_S8_UINT`). Default `false`.
    pub quantize_frag_depth_unorm24: bool,
    /// Optional fixed-function Fragment alpha-test (`ALPHA_TEST_ENABLED`/`FUNC`/`REF`).
    pub alpha_test: Option<AlphaTestConfig>,
    /// Optional `WINDOW_ORIGIN::LowerLeft` `FragCoord.y` inversion height (IEEE-754 `f32` bits).
    /// When `Some(height_bits)` on a Fragment shader, `AttrId::Position(1)` emits
    /// `height - gl_FragCoord.y` (converting Vulkan `OriginUpperLeft` to Maxwell `OriginLowerLeft`).
    pub lower_left_frag_coord_height_bits: Option<u32>,
    /// Samples of a pixel across and down when a multisampled target is drawn as its grid of
    /// samples. A Fragment shader then runs once per sample, and `Position(0)` and `Position(1)`
    /// are divided by it, so the shader still sees pixels. Default `[1, 1]`.
    pub sample_grid: [u8; 2],
    /// `ANTI_ALIAS_ALPHA_CONTROL.alpha_to_coverage`: of the samples of a pixel, keep the part that
    /// the alpha of color 0 says. Only with a `sample_grid`.
    pub alpha_to_coverage: bool,
    /// Clip-space `gl_Position` swizzle applied in the Vertex epilogue (`VIEWPORT_TRANSFORM.swizzle`).
    pub viewport_swizzle: ViewportSwizzle,
    /// When `true` on a Vertex shader, remaps OpenGL `[-w, w]` clip Z to Vulkan `[0, w]` via `(z + w) * 0.5`.
    pub convert_depth_mode_minus_one_to_one: bool,
    /// When `true` on a Fragment shader, emits `OpExecutionMode %main EarlyFragmentTests`
    /// (Maxwell 3D `MANDATED_EARLY_Z` `0x0210` / SPH `early_fragment_tests`). Fails closed if
    /// `FragDepth` / `DepthReplacing` is active (cannot preserve early-Z equivalence).
    pub mandated_early_z: bool,
    /// Bitmask of texture binding ranks (`0..128`) whose bound Maxwell TIC has
    /// `normalized_coords == false`. For each set bit, the shader divides float spatial
    /// coordinates by `vecN(OpImageQuerySizeLod(img, 0))` instead of using Vulkan
    /// `unnormalizedCoordinates` samplers.
    pub unnormalized_tex_mask: u128,
    /// Geometry shader input primitive topology (`InputPoints`/`InputLines`/`Triangles`/adjacency).
    pub geometry_input_topology: GeometryInputTopology,
    /// What a pass-through Geometry shader copies from each vertex: what the stage before it
    /// writes, without the words that the guest skips.
    pub geometry_passthrough: AttributeWords,
    /// Bitmask of enabled user clip planes (`0..8`, Maxwell `USER_CLIP_ENABLE`, `#295 [D1]`).
    /// When `0` (default), Vertex writes to `ClipDistance[0..8]` are discarded without emitting
    /// `OpCapability ClipDistance`. When non-zero, requires `DeviceCaps::supports_shader_clip_distance`,
    /// sizes `BuiltIn ClipDistance` to `8 - user_clip_enable.leading_zeros()`, and initializes
    /// unwritten slots to `+1.0_f32`.
    pub user_clip_enable: u8,
    /// Tessellation control/evaluation pipeline state (domain, spacing, winding, point mode, output vertices).
    pub tessellation: TessellationConfig,
    /// Compute workgroup local size `[X, Y, Z]` emitted via `OpExecutionMode %main LocalSize`.
    /// Default `[1, 1, 1]`.
    pub compute_local_size: [u32; 3],
    /// Compute shared memory size in bytes declared by the launch (QMD `SHARED_MEMORY_SIZE`).
    /// Register-indexed `LDS`/`STS`/`ATOMS` offsets are invisible to the static scan, so this is
    /// the only bound that covers them; `0` (default) sizes the array from static offsets alone.
    pub compute_shared_memory_bytes: u32,
    /// When `true` on a Fragment shader, `Inst::Discard` emits `OpDemoteToHelperInvocation`
    /// (`SPV_EXT_demote_to_helper_invocation`) without terminating the block, and
    /// `SysVal::HelperInvocation` emits `OpIsHelperInvocationEXT`. Default `false`.
    pub demote_to_helper_invocation: bool,
    /// When `true` on a Fragment shader, `ColorTarget(0, _)` and `ColorTarget(1, _)` both emit
    /// `Location 0` with `Index 0` and `Index 1` respectively for dual-source blending. Default `false`.
    pub dual_source_blend: bool,
    /// Per-location (`0..32`) Vertex stage generic input type (`Float`/`Uint`/`Sint`).
    /// Default `[VertexInputType::Float; 32]`.
    pub vertex_input_types: [VertexInputType; 32],
    /// Bitmask of texture binding ranks (`0..128`) whose sampled type is unsigned 32-bit integer (`u32`).
    pub uint_tex_mask: u128,
    /// Bitmask of texture binding ranks (`0..128`) whose sampled type is signed 32-bit integer (`i32`).
    pub sint_tex_mask: u128,
    /// Bitmask of texture binding ranks (`0..128`) that are sampled buffer textures (`Dim = Buffer`).
    pub sampled_buffer_tex_mask: u128,
    /// Samples of a pixel across and down in the multisampled textures the shader fetches from.
    /// They are bound as the grid of their samples (see `sample_grid`). Default `[1, 1]`. Powers of
    /// two, across at least as many as down, like the modes of the hardware.
    pub tex_sample_grid: [u8; 2],
    /// When `true`, `S2R SR_Y_DIRECTION (18)` returns `-1.0_f32` instead of `+1.0_f32`.
    /// Default `false`.
    pub y_negate: bool,
    /// Guest shader ISA (`ShaderIsa::Maxwell` default; `ShaderIsa::Ampere` for 128-bit SM86/SM87).
    pub isa: ShaderIsa,
    /// Samplers share the texture header index (`linked_tsc`): a heap access takes its sampler from
    /// the TIC index instead of `handle >> 20`. Default `false`.
    pub linked_tsc: bool,
    /// Optional transform feedback (`OpExecutionMode Xfb`) output capture layout for the last
    /// pre-rasterization stage (`Vertex`, `TessEval`, or `Geometry`). Default `None`.
    pub xfb: Option<Arc<XfbConfig>>,
    /// Generics (bit per location) a Fragment shader receives once per primitive from a mesh
    /// program. Default `0`.
    pub per_primitive_generics: u32,
    /// Bitmask of guest cbuf slots (`0..32`) emitted in `StorageClass::StorageBuffer` with
    /// `NonWritable` decoration so pipelines exceeding `maxDescriptorSetUniformBuffersDynamic`
    /// remain dynamic via `VK_DESCRIPTOR_TYPE_STORAGE_BUFFER_DYNAMIC`.
    pub cbuf_as_ssbo_mask: u32,
}

impl Default for TranslateConfig {
    fn default() -> Self {
        Self {
            unknown_opcode_policy: ShaderUnknownOpcodePolicy::Exact,
            translate_policy_bits: 0,
            device_caps: DeviceCaps::default(),
            ir_visit_budget: 262_144,
            watchdog_threshold_ms: 200,
            color_output_types: [ColorOutputType::Float; MAX_COLOR_OUTPUT_TARGETS],
            fixed_state_point_size: None,
            invert_point_coord_y: false,
            quantize_frag_depth_unorm24: false,
            alpha_test: None,
            lower_left_frag_coord_height_bits: None,
            sample_grid: [1, 1],
            alpha_to_coverage: false,
            viewport_swizzle: ViewportSwizzle::IDENTITY,
            convert_depth_mode_minus_one_to_one: false,
            mandated_early_z: false,
            unnormalized_tex_mask: 0,
            geometry_input_topology: GeometryInputTopology::Triangles,
            geometry_passthrough: AttributeWords::default(),
            user_clip_enable: 0,
            tessellation: TessellationConfig::default(),
            compute_local_size: [1, 1, 1],
            compute_shared_memory_bytes: 0,
            demote_to_helper_invocation: false,
            dual_source_blend: false,
            vertex_input_types: [VertexInputType::Float; 32],
            uint_tex_mask: 0,
            sint_tex_mask: 0,
            sampled_buffer_tex_mask: 0,
            tex_sample_grid: [1, 1],
            y_negate: false,
            isa: ShaderIsa::Maxwell,
            linked_tsc: false,
            xfb: None,
            per_primitive_generics: 0,
            cbuf_as_ssbo_mask: 0,
        }
    }
}

impl TranslateConfig {
    /// Builds a translation config from an immutable [`PolicySet`] snapshot and [`DeviceCaps`].
    #[must_use]
    pub fn from_policy_set(policies: &PolicySet, device_caps: DeviceCaps) -> Self {
        Self {
            unknown_opcode_policy: ShaderUnknownOpcodePolicy::from_policy_set(policies),
            translate_policy_bits: policies.shader_cache_policy_bits(),
            device_caps,
            ..Self::default()
        }
    }
}

/// Deterministic 256-bit content-addressed cache key for translated shaders.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct ShaderCacheKey(pub [u8; 32]);

const FNV_OFFSET_LANES: [u64; 4] = [
    0xcbf2_9ce4_8422_2325,
    0x8422_2325_cbf2_9ce4,
    0x1000_0000_01b3_c6ef,
    0x9e37_79b9_7f4a_7c15,
];
const FNV_PRIME_LANES: [u64; 4] = [
    0x0000_0100_0000_01b3,
    0x0000_0100_0000_01d5,
    0x0000_0100_0000_021d,
    0x0000_0100_0000_0247,
];

struct Hasher256 {
    lanes: [u64; 4],
}

impl Hasher256 {
    const fn new() -> Self {
        Self {
            lanes: FNV_OFFSET_LANES,
        }
    }

    fn write_bytes(&mut self, bytes: &[u8]) {
        for &byte in bytes {
            let b = u64::from(byte);
            for (lane, prime) in self.lanes.iter_mut().zip(FNV_PRIME_LANES.iter()) {
                *lane = (*lane ^ b).wrapping_mul(*prime);
            }
        }
        // Length-delimit each field to prevent concatenation collisions.
        let len_u64 = u64::try_from(bytes.len()).unwrap_or(u64::MAX);
        self.write_u64(len_u64);
    }

    fn write_u64(&mut self, value: u64) {
        for (idx, (lane, prime)) in self
            .lanes
            .iter_mut()
            .zip(FNV_PRIME_LANES.iter())
            .enumerate()
        {
            let rot = u32::try_from(idx).unwrap_or(0).saturating_mul(13);
            *lane = (*lane ^ value.rotate_left(rot)).wrapping_mul(*prime);
        }
    }

    fn finish(self) -> [u8; 32] {
        let mut out = [0u8; 32];
        for (chunk, lane) in out.as_chunks_mut::<8>().0.iter_mut().zip(self.lanes.iter()) {
            chunk.copy_from_slice(&lane.to_le_bytes());
        }
        out
    }
}

/// Precomputed hash prefix over a shader's `(bytecode, stage, header_bytes)` so repeated draws
/// using the same cached bytecode derive [`ShaderCacheKey`] in O(1) without re-hashing the SASS
/// stream. Bit-for-bit identical to [`ShaderCacheKey::compute_for_config`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct ShaderBytecodeDigest {
    lanes: [u64; 4],
    pub stage: ShaderStage,
}

impl ShaderBytecodeDigest {
    /// Precomputes the prefix hash state for `(bytecode, stage, header_bytes)`.
    #[must_use]
    pub fn compute(bytecode: &[u8], stage: ShaderStage, header_bytes: &[u8]) -> Self {
        let mut hasher = Hasher256::new();
        hasher.write_bytes(bytecode);
        hasher.write_u64(u64::from(stage.as_u8()));
        hasher.write_bytes(header_bytes);
        Self {
            lanes: hasher.lanes,
            stage,
        }
    }
}

/// What the last stage before the rasterizer does to its position and clip distances.
fn hash_clip_position(hasher: &mut Hasher256, config: &TranslateConfig) {
    if !config.viewport_swizzle.is_identity() || config.convert_depth_mode_minus_one_to_one {
        hasher.write_u64(config.viewport_swizzle.packed());
        hasher.write_u64(u64::from(config.convert_depth_mode_minus_one_to_one));
    }
    if config.user_clip_enable != 0 {
        hasher.write_u64(u64::from(config.user_clip_enable));
    }
}

impl ShaderCacheKey {
    fn hash_base_from_digest(
        digest: ShaderBytecodeDigest,
        translate_policy_bits: u64,
        unknown_opcode_policy: ShaderUnknownOpcodePolicy,
        translator_revision: u32,
        device_caps: &DeviceCaps,
    ) -> Hasher256 {
        let mut hasher = Hasher256 {
            lanes: digest.lanes,
        };
        hasher.write_u64(translate_policy_bits);
        let op_pol: u64 = match unknown_opcode_policy {
            ShaderUnknownOpcodePolicy::Exact => 0,
            ShaderUnknownOpcodePolicy::ZeroNop => 1,
        };
        hasher.write_u64(op_pol);
        hasher.write_u64(u64::from(translator_revision));
        hasher.write_u64(u64::from(PUSH_CONSTANT_ABI_VERSION));
        hasher.write_u64(u64::from(BINDING_PLAN_VERSION));
        hasher.write_u64(device_caps.caps_bits());
        hasher
    }

    fn hash_base(
        bytecode: &[u8],
        stage: ShaderStage,
        header_bytes: &[u8],
        translate_policy_bits: u64,
        unknown_opcode_policy: ShaderUnknownOpcodePolicy,
        translator_revision: u32,
        device_caps: &DeviceCaps,
    ) -> Hasher256 {
        Self::hash_base_from_digest(
            ShaderBytecodeDigest::compute(bytecode, stage, header_bytes),
            translate_policy_bits,
            unknown_opcode_policy,
            translator_revision,
            device_caps,
        )
    }

    /// Computes the content-addressed cache key over all translation-affecting inputs.
    #[must_use]
    pub fn compute(
        bytecode: &[u8],
        stage: ShaderStage,
        header_bytes: &[u8],
        translate_policy_bits: u64,
        unknown_opcode_policy: ShaderUnknownOpcodePolicy,
        translator_revision: u32,
        device_caps: &DeviceCaps,
    ) -> Self {
        Self(
            Self::hash_base(
                bytecode,
                stage,
                header_bytes,
                translate_policy_bits,
                unknown_opcode_policy,
                translator_revision,
                device_caps,
            )
            .finish(),
        )
    }

    /// Computes the content-addressed cache key for `config`, incorporating packed Fragment
    /// `color_output_types` for [`ShaderStage::Fragment`] (`0` for non-Fragment stages).
    #[must_use]
    pub fn compute_for_config(
        bytecode: &[u8],
        stage: ShaderStage,
        header_bytes: &[u8],
        config: &TranslateConfig,
    ) -> Self {
        Self::compute_from_digest(
            ShaderBytecodeDigest::compute(bytecode, stage, header_bytes),
            config,
        )
    }

    /// Computes the exact same [`ShaderCacheKey`] as [`Self::compute_for_config`] from a
    /// precomputed [`ShaderBytecodeDigest`] in O(1) time.
    #[must_use]
    #[expect(
        clippy::too_many_lines,
        reason = "hashes every field of the configuration in one place"
    )]
    pub fn compute_from_digest(digest: ShaderBytecodeDigest, config: &TranslateConfig) -> Self {
        let stage = digest.stage;
        let mut hasher = Self::hash_base_from_digest(
            digest,
            config.translate_policy_bits,
            config.unknown_opcode_policy,
            TRANSLATOR_REVISION,
            &config.device_caps,
        );
        match stage {
            ShaderStage::Fragment => {
                hasher.write_u64(pack_color_output_types(&config.color_output_types));
                let effective_alpha_test = config
                    .alpha_test
                    .filter(|a| a.func != AlphaTestFunc::Always);
                let frag_flags = u64::from(config.invert_point_coord_y)
                    .wrapping_add(u64::from(config.quantize_frag_depth_unorm24) << 1)
                    .wrapping_add(u64::from(effective_alpha_test.is_some()) << 2)
                    .wrapping_add(
                        u64::from(config.lower_left_frag_coord_height_bits.is_some()) << 3,
                    )
                    .wrapping_add(u64::from(config.mandated_early_z) << 4)
                    .wrapping_add(u64::from(config.demote_to_helper_invocation) << 5)
                    .wrapping_add(u64::from(config.dual_source_blend) << 6)
                    .wrapping_add(u64::from(config.sample_grid != [1, 1]) << 7);
                if frag_flags != 0 {
                    hasher.write_u64(frag_flags);
                }
                if let Some(at) = effective_alpha_test {
                    hasher.write_u64(u64::from(at.func.as_u8()).wrapping_add(1));
                    if at.func != AlphaTestFunc::Never {
                        hasher.write_u64(u64::from(at.ref_bits));
                    }
                }
                if let Some(height_bits) = config.lower_left_frag_coord_height_bits {
                    hasher.write_u64(u64::from(height_bits));
                }
                if config.sample_grid != [1, 1] {
                    let [across, down] = config.sample_grid;
                    let covered = u8::from(config.alpha_to_coverage);
                    hasher.write_u64(u64::from(u32::from_le_bytes([across, down, covered, 0])));
                }
            }
            ShaderStage::Vertex => {
                match config.fixed_state_point_size {
                    Some(bits) => {
                        hasher.write_u64(1);
                        hasher.write_u64(u64::from(bits));
                    }
                    None => hasher.write_u64(0),
                }
                hash_clip_position(&mut hasher, config);
                if config
                    .vertex_input_types
                    .iter()
                    .any(|&t| t != VertexInputType::Float)
                {
                    let mut packed_vi = 0u64;
                    for (i, &ty) in config.vertex_input_types.iter().enumerate() {
                        packed_vi |= u64::from(ty.as_u8()) << (i & 31).wrapping_mul(2);
                    }
                    hasher.write_u64(packed_vi);
                }
            }
            ShaderStage::TessControl | ShaderStage::TessEval => {
                hasher.write_u64(config.tessellation.packed().wrapping_add(1));
                hash_clip_position(&mut hasher, config);
            }
            ShaderStage::Geometry => {
                hasher.write_u64(u64::from(config.geometry_input_topology.as_u8()).wrapping_add(1));
                hash_clip_position(&mut hasher, config);
                if config.geometry_passthrough != AttributeWords::default() {
                    const PASSTHROUGH_TAG: u64 = 0x5644_5054_4753_0001;
                    hasher.write_u64(PASSTHROUGH_TAG);
                    for bits in config.geometry_passthrough.0 {
                        hasher.write_u64(u64::from(bits));
                    }
                }
            }
            ShaderStage::Compute => {
                if config.compute_local_size == [1, 1, 1] {
                    hasher.write_u64(0);
                } else {
                    hasher.write_u64(u64::from(config.compute_local_size[0]));
                    hasher.write_u64(u64::from(config.compute_local_size[1]));
                    hasher.write_u64(u64::from(config.compute_local_size[2]));
                }
                // Hashed only when declared so keys of launches without shared memory stay stable.
                if config.compute_shared_memory_bytes != 0 {
                    const SHARED_TAG: u64 = 0x5644_5348_4D45_4D01;
                    hasher.write_u64(SHARED_TAG);
                    hasher.write_u64(u64::from(config.compute_shared_memory_bytes));
                }
            }
            // The mesh registers are part of the bytecode (`mesh::attach_mesh_state`).
            ShaderStage::Task | ShaderStage::Mesh => {
                hasher.write_u64(config.viewport_swizzle.packed());
                hasher.write_u64(u64::from(config.convert_depth_mode_minus_one_to_one));
                hasher.write_u64(
                    config
                        .fixed_state_point_size
                        .map_or(0, |bits| u64::from(bits) | (1 << 32)),
                );
            }
        }
        if config.unnormalized_tex_mask != 0 {
            let lo =
                u64::try_from(config.unnormalized_tex_mask & u128::from(u64::MAX)).unwrap_or(0);
            let hi = u64::try_from(config.unnormalized_tex_mask >> 64).unwrap_or(0);
            hasher.write_u64(lo);
            hasher.write_u64(hi);
        }
        if config.uint_tex_mask != 0
            || config.sint_tex_mask != 0
            || config.sampled_buffer_tex_mask != 0
            || config.y_negate
        {
            const EXT_TAG: u64 = 0x5644_4558_5431_0001;
            let uint_lo = u64::try_from(config.uint_tex_mask & u128::from(u64::MAX)).unwrap_or(0);
            let uint_hi = u64::try_from(config.uint_tex_mask >> 64).unwrap_or(0);
            let sint_lo = u64::try_from(config.sint_tex_mask & u128::from(u64::MAX)).unwrap_or(0);
            let sint_hi = u64::try_from(config.sint_tex_mask >> 64).unwrap_or(0);
            let buf_lo =
                u64::try_from(config.sampled_buffer_tex_mask & u128::from(u64::MAX)).unwrap_or(0);
            let buf_hi = u64::try_from(config.sampled_buffer_tex_mask >> 64).unwrap_or(0);
            for w in [
                EXT_TAG,
                uint_lo,
                uint_hi,
                sint_lo,
                sint_hi,
                buf_lo,
                buf_hi,
                u64::from(config.y_negate),
            ] {
                hasher.write_u64(w);
            }
        }
        if stage == ShaderStage::Fragment && config.per_primitive_generics != 0 {
            const PER_PRIMITIVE_TAG: u64 = 0x5644_5050_5249_0001;
            hasher.write_u64(PER_PRIMITIVE_TAG);
            hasher.write_u64(u64::from(config.per_primitive_generics));
        }
        if config.tex_sample_grid != [1, 1] {
            const TEX_SAMPLES_TAG: u64 = 0x5644_544D_5331_0001;
            let [across, down] = config.tex_sample_grid;
            hasher.write_u64(TEX_SAMPLES_TAG);
            hasher.write_u64(u64::from(u16::from_le_bytes([across, down])));
        }
        if config.linked_tsc {
            const LINKED_TSC_TAG: u64 = 0x5644_4C54_5343_0001;
            hasher.write_u64(LINKED_TSC_TAG);
        }
        if config.isa != ShaderIsa::Maxwell {
            const ISA_TAG: u64 = 0x5644_4953_4131_0001;
            hasher.write_u64(ISA_TAG);
            hasher.write_u64(u64::from(config.isa.as_u8()));
        }
        if matches!(
            stage,
            ShaderStage::Vertex | ShaderStage::TessEval | ShaderStage::Geometry
        ) && let Some(xfb) = config.xfb.as_deref()
            && !xfb.varyings.is_empty()
        {
            const XFB_TAG: u64 = 0x5644_5846_4231_0001;
            hasher.write_u64(XFB_TAG);
            hasher.write_u64(u64::try_from(xfb.varyings.len()).unwrap_or(0));
            for &(attr, v) in &xfb.varyings {
                let packed = u64::from(attr)
                    | (u64::from(v.buffer) << 8)
                    | (u64::from(v.stream) << 16)
                    | (u64::from(v.components) << 24)
                    | (u64::from(v.offset) << 32)
                    | (u64::from(v.stride) << 48);
                hasher.write_u64(packed);
            }
        }
        if config.cbuf_as_ssbo_mask != 0 {
            const CBUF_SSBO_TAG: u64 = 0x5644_4342_5342_0001;
            hasher.write_u64(CBUF_SSBO_TAG);
            hasher.write_u64(u64::from(config.cbuf_as_ssbo_mask));
        }
        Self(hasher.finish())
    }
}

/// Computes a deterministic 256-bit digest over emitted SPIR-V words and `translator_revision`.
///
/// Used by the golden corpus test (`docs/architecture.md` §8.3) to pin emitted SPIR-V output.
#[must_use]
pub fn hash_spirv_words(words: &[u32], translator_revision: u32) -> [u8; 32] {
    let mut hasher = Hasher256::new();
    hasher.write_u64(u64::from(translator_revision));
    for &word in words {
        hasher.write_u64(u64::from(word));
    }
    hasher.finish()
}

/// Typed error returned by shader parsing, IR passes, and SPIR-V emission/validation.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ShaderError {
    TruncatedStream {
        expected_min: usize,
        actual: usize,
    },
    InvalidHeader {
        reason: &'static str,
    },
    UnknownOpcode {
        offset: u32,
        word: u64,
    },
    UnsupportedStage(ShaderStage),
    UnsupportedFeature {
        offset: u32,
        detail: &'static str,
    },
    PassBudgetExceeded {
        pass: &'static str,
        visited: u32,
        limit: u32,
    },
    InvalidSpirv {
        word_offset: usize,
        reason: &'static str,
    },
    ResourceBindingError {
        reason: &'static str,
    },
}

impl fmt::Display for ShaderError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::TruncatedStream {
                expected_min,
                actual,
            } => write!(
                f,
                "truncated shader stream: expected at least {expected_min} bytes, got {actual}"
            ),
            Self::InvalidHeader { reason } => write!(f, "invalid Maxwell shader header: {reason}"),
            Self::UnknownOpcode { offset, word } => {
                let op12 = word & 0x0FFF;
                write!(
                    f,
                    "unknown Maxwell opcode at offset 0x{offset:04x}: 0x{word:016x} (op12=0x{op12:03x})"
                )
            }
            Self::UnsupportedStage(stage) => write!(f, "unsupported shader stage: {stage:?}"),
            Self::UnsupportedFeature { offset, detail } => {
                write!(
                    f,
                    "unsupported shader feature at offset 0x{offset:04x}: {detail}"
                )
            }
            Self::PassBudgetExceeded {
                pass,
                visited,
                limit,
            } => write!(
                f,
                "IR pass `{pass}` exceeded node visit budget ({visited}/{limit})"
            ),
            Self::InvalidSpirv {
                word_offset,
                reason,
            } => write!(f, "invalid SPIR-V at word {word_offset}: {reason}"),
            Self::ResourceBindingError { reason } => {
                write!(f, "resource binding plan error: {reason}")
            }
        }
    }
}

impl std::error::Error for ShaderError {}

/// Counters and watchdog diagnostics emitted for every shader translation.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct TranslateStats {
    pub instructions_decoded: u32,
    pub ir_nodes: u32,
    pub unknown_opcodes_mitigated: u32,
    pub watchdog_alerts: Vec<WatchdogReport>,
}

/// Complete output of translating a guest shader to SPIR-V 1.3.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TranslateResult {
    pub cache_key: ShaderCacheKey,
    pub stage: ShaderStage,
    pub resources: ResourceInfo,
    pub spirv: Vec<u32>,
    pub stats: TranslateStats,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn attribute_words_follow_the_byte_layout_of_the_guest() {
        let words = AttributeWords::of(&[
            AttrId::Layer,
            AttrId::ViewportIndex,
            AttrId::PointSize,
            AttrId::Position(0),
            AttrId::Position(3),
            AttrId::Generic(0, 0),
            AttrId::Generic(31, 3),
            AttrId::ClipDistance(7),
            AttrId::ColorTarget(0, 0),
        ]);
        assert_eq!(
            words.byte_offsets().collect::<Vec<_>>(),
            [0x64, 0x68, 0x6C, 0x70, 0x7C, 0x80, 0x27C, 0x2DC]
        );
        assert_eq!(
            words
                .without(AttributeWords::of(&[
                    AttrId::Layer,
                    AttrId::Generic(31, 3),
                    AttrId::Position(1)
                ]))
                .byte_offsets()
                .collect::<Vec<_>>(),
            [0x68, 0x6C, 0x70, 0x7C, 0x80, 0x2DC]
        );
    }

    #[test]
    fn cache_key_changes_when_any_input_changes() {
        let code = [0x10u8; 32];
        let hdr = [0x20u8; 80];
        let caps = DeviceCaps::default();
        let mk = |c: &[u8],
                  st: ShaderStage,
                  h: &[u8],
                  pol: u64,
                  op_pol: ShaderUnknownOpcodePolicy,
                  rev: u32,
                  dc: &DeviceCaps| {
            ShaderCacheKey::compute(c, st, h, pol, op_pol, rev, dc)
        };
        let exact = ShaderUnknownOpcodePolicy::Exact;
        let base = mk(
            &code,
            ShaderStage::Vertex,
            &hdr,
            0x1111,
            exact,
            TRANSLATOR_REVISION,
            &caps,
        );

        let mut code2 = code;
        code2[0] ^= 1;
        let mut hdr2 = hdr;
        hdr2[79] ^= 1;
        let variants = [
            mk(
                &code2,
                ShaderStage::Vertex,
                &hdr,
                0x1111,
                exact,
                TRANSLATOR_REVISION,
                &caps,
            ),
            mk(
                &code,
                ShaderStage::Fragment,
                &hdr,
                0x1111,
                exact,
                TRANSLATOR_REVISION,
                &caps,
            ),
            mk(
                &code,
                ShaderStage::Vertex,
                &hdr2,
                0x1111,
                exact,
                TRANSLATOR_REVISION,
                &caps,
            ),
            mk(
                &code,
                ShaderStage::Vertex,
                &hdr,
                0x2222,
                exact,
                TRANSLATOR_REVISION,
                &caps,
            ),
            mk(
                &code,
                ShaderStage::Vertex,
                &hdr,
                0x1111,
                ShaderUnknownOpcodePolicy::ZeroNop,
                TRANSLATOR_REVISION,
                &caps,
            ),
            mk(
                &code,
                ShaderStage::Vertex,
                &hdr,
                0x1111,
                exact,
                TRANSLATOR_REVISION.saturating_add(1),
                &caps,
            ),
        ];
        for key in variants {
            assert_ne!(base, key);
        }
    }

    #[test]
    fn cache_key_changes_when_device_caps_change() {
        let code = [0x10u8; 32];
        let hdr = [0x20u8; 80];
        let caps = DeviceCaps::default();
        let exact = ShaderUnknownOpcodePolicy::Exact;
        let base = ShaderCacheKey::compute(
            &code,
            ShaderStage::Vertex,
            &hdr,
            0x1111,
            exact,
            TRANSLATOR_REVISION,
            &caps,
        );

        let caps_variants = [
            DeviceCaps {
                supports_float16: true,
                ..caps
            },
            DeviceCaps {
                supports_int8: true,
                ..caps
            },
            DeviceCaps {
                supports_buffer_device_address: true,
                ..caps
            },
            DeviceCaps {
                supports_descriptor_indexing: true,
                ..caps
            },
            DeviceCaps {
                supports_mesh_shader: true,
                ..caps
            },
            DeviceCaps {
                supports_demote_to_helper_invocation: true,
                ..caps
            },
            DeviceCaps {
                supports_dual_src_blend: true,
                ..caps
            },
            DeviceCaps {
                subgroup_size: 64,
                ..caps
            },
        ];
        for mutated_caps in caps_variants {
            let k = ShaderCacheKey::compute(
                &code,
                ShaderStage::Vertex,
                &hdr,
                0x1111,
                exact,
                TRANSLATOR_REVISION,
                &mutated_caps,
            );
            assert_ne!(base, k);
        }
        // mandated_early_z must change Fragment cache key (kills << 4 -> >> 4).
        let cfg_ez_off = TranslateConfig::default();
        let cfg_ez_on = TranslateConfig {
            mandated_early_z: true,
            ..TranslateConfig::default()
        };
        assert_ne!(
            ShaderCacheKey::compute_for_config(&code, ShaderStage::Fragment, &hdr, &cfg_ez_off),
            ShaderCacheKey::compute_for_config(&code, ShaderStage::Fragment, &hdr, &cfg_ez_on)
        );
    }

    #[test]
    fn stage_discriminants_are_unique() {
        let stages = [
            ShaderStage::Vertex,
            ShaderStage::TessControl,
            ShaderStage::TessEval,
            ShaderStage::Geometry,
            ShaderStage::Fragment,
            ShaderStage::Compute,
            ShaderStage::Task,
            ShaderStage::Mesh,
        ];
        for (i, stage) in stages.iter().enumerate() {
            assert_eq!(usize::from(stage.as_u8()), i);
        }
    }

    #[test]
    fn translate_config_tracks_policy_set() {
        let exact = PolicySet::resolve(&[], None).effective;
        let custom_caps = DeviceCaps {
            supports_float16: true,
            supports_int8: true,
            supports_buffer_device_address: true,
            supports_descriptor_indexing: true,
            supports_mesh_shader: true,
            supports_buffer_f32_atomic_add: true,
            supports_buffer_i64_atomics: true,
            supports_robust_buffer_access2: true,
            supports_image_cube_array: true,
            supports_image_gather_extended: true,
            supports_shader_viewport_index_layer: true,
            supports_storage_image_read_without_format: true,
            supports_storage_image_write_without_format: true,
            supports_shader_clip_distance: true,
            supports_geometry_shader: true,
            supports_multi_viewport: true,
            supports_tessellation_shader: true,
            supports_demote_to_helper_invocation: true,
            supports_dual_src_blend: true,
            supports_bindless_texture_heap: false,
            supports_fp32_denorm_flush: false,
            supports_transform_feedback: false,
            supports_fragment_subgroups: true,
            min_storage_buffer_offset_align: 64,
            subgroup_size: 64,
        };
        assert_eq!(
            custom_caps.caps_bits(),
            (64u64 << 32) | (1u64 << 27) | (1u64 << 26) | (1u64 << 25) | (64u64 << 16) | 0xFFFF
        );
        assert_eq!(MAX_SSBO_BIND_RANGE, 16_777_216);
        for (raw_align, expected) in [
            (0, 16),
            (15, 16),
            (16, 16),
            (17, 32),
            (64, 64),
            (256, 256),
            (257, 256),
            (512, 256),
        ] {
            let dc = DeviceCaps {
                min_storage_buffer_offset_align: raw_align,
                ..DeviceCaps::default()
            };
            assert_eq!(dc.effective_ssbo_offset_align(), expected);
        }
        let exact_128 = [PushConstantField {
            offset: 0,
            size: MAX_PUSH_CONSTANT_BYTES,
            align: 4,
            stage_mask: 0x1F,
        }];
        assert_eq!(validate_push_constant_layout(&exact_128), Ok(128));
        let exact_tail = [
            PushConstantField {
                offset: 0,
                size: 64,
                align: 4,
                stage_mask: 0x1F,
            },
            PushConstantField {
                offset: 64,
                size: 64,
                align: 4,
                stage_mask: 0x1F,
            },
        ];
        assert_eq!(validate_push_constant_layout(&exact_tail), Ok(128));
        let cfg_exact = TranslateConfig::from_policy_set(&exact, custom_caps);
        assert_eq!(
            cfg_exact.unknown_opcode_policy,
            ShaderUnknownOpcodePolicy::Exact
        );
        assert_eq!(cfg_exact.device_caps, custom_caps);

        let relaxed = PolicySet::resolve(&[], Some("shader_unknown_opcode=zero_nop")).effective;
        let cfg_relaxed = TranslateConfig::from_policy_set(&relaxed, DeviceCaps::default());
        assert_eq!(
            cfg_relaxed.unknown_opcode_policy,
            ShaderUnknownOpcodePolicy::ZeroNop
        );
        assert_ne!(
            cfg_exact.translate_policy_bits,
            cfg_relaxed.translate_policy_bits
        );
    }

    #[test]
    fn error_display_formats_variants() {
        let cases = [
            ShaderError::TruncatedStream {
                expected_min: 80,
                actual: 4,
            },
            ShaderError::InvalidHeader { reason: "bad sph" },
            ShaderError::UnknownOpcode {
                offset: 0x08,
                word: 0x1234,
            },
            ShaderError::UnsupportedStage(ShaderStage::Geometry),
            ShaderError::UnsupportedFeature {
                offset: 0x10,
                detail: "cc flag",
            },
            ShaderError::PassBudgetExceeded {
                pass: "walk",
                visited: 5,
                limit: 4,
            },
            ShaderError::InvalidSpirv {
                word_offset: 0,
                reason: "bad magic",
            },
        ];
        for err in cases {
            assert_ne!(err.to_string(), "");
        }
    }

    #[test]
    fn hash_spirv_words_changes_on_word_or_revision_change() {
        let words = [0x0723_0203u32, 0x0001_0300, 0, 10, 0];
        let h1 = hash_spirv_words(&words, 1);
        let h2 = hash_spirv_words(&words, 2);
        let mut words2 = words;
        words2[3] = 11;
        let h3 = hash_spirv_words(&words2, 1);
        assert_ne!(h1, h2);
        assert_ne!(h1, h3);

        // Distinguish byte-level XOR vs OR mixing when high bits are set.
        let k_a = ShaderCacheKey::compute(
            &[0x25],
            ShaderStage::Vertex,
            &[],
            0,
            ShaderUnknownOpcodePolicy::Exact,
            1,
            &DeviceCaps::default(),
        );
        let k_b = ShaderCacheKey::compute(
            &[0x00],
            ShaderStage::Vertex,
            &[],
            0,
            ShaderUnknownOpcodePolicy::Exact,
            1,
            &DeviceCaps::default(),
        );
        // Low byte of FNV_OFFSET_LANES[0] is 0x25: (0x25 ^ 0x25) != (0x25 | 0x25 == 0x25 | 0x00).
        assert_ne!(k_a.0[..8], k_b.0[..8]);
    }

    #[test]
    fn stage_descriptor_bindings_are_disjoint_across_all_stages() {
        assert_eq!(STAGE_BINDING_STRIDE, 256);
        assert_eq!(stage_binding_base(ShaderStage::Vertex), 0);
        assert_eq!(stage_binding_base(ShaderStage::TessControl), 256);
        assert_eq!(stage_binding_base(ShaderStage::TessEval), 512);
        assert_eq!(stage_binding_base(ShaderStage::Geometry), 768);
        assert_eq!(stage_binding_base(ShaderStage::Fragment), 1024);
        assert_eq!(stage_binding_base(ShaderStage::Compute), 1280);
        assert_eq!(stage_binding_base(ShaderStage::Task), 1536);
        assert_eq!(stage_binding_base(ShaderStage::Mesh), 1792);

        assert_eq!(cbuf_descriptor_binding(ShaderStage::Vertex, 0), 0);
        assert_eq!(cbuf_descriptor_binding(ShaderStage::Vertex, 17), 17);
        assert_eq!(cbuf_descriptor_binding(ShaderStage::Fragment, 0), 1024);
        assert_eq!(cbuf_descriptor_binding(ShaderStage::Fragment, 3), 1027);
        assert_eq!(cbuf_descriptor_binding(ShaderStage::Compute, 1), 1281);

        assert_eq!(ssbo_descriptor_binding(ShaderStage::Vertex, 0), 32);
        assert_eq!(ssbo_descriptor_binding(ShaderStage::Fragment, 0), 1056);
        assert_eq!(ssbo_descriptor_binding(ShaderStage::Compute, 63), 1375);

        assert_eq!(texture_2d_descriptor_binding(ShaderStage::Vertex, 0), 96);
        assert_eq!(
            texture_2d_descriptor_binding(ShaderStage::Fragment, 0),
            1120
        );
        assert_eq!(
            texture_2d_descriptor_binding(ShaderStage::Fragment, 2),
            1122
        );
        assert_eq!(texture_2d_descriptor_binding(ShaderStage::Compute, 1), 1377);

        assert_eq!(
            storage_image_descriptor_binding(ShaderStage::Vertex, 0),
            224
        );
        assert_eq!(
            storage_image_descriptor_binding(ShaderStage::Fragment, 31),
            1279
        );

        assert_eq!(BindingClass::Ubo.vk_descriptor_type_raw(), 6);
        assert_eq!(BindingClass::Ssbo.vk_descriptor_type_raw(), 7);
        assert_eq!(
            BindingClass::CombinedImageSampler.vk_descriptor_type_raw(),
            1
        );
        assert_eq!(BindingClass::StorageImage.vk_descriptor_type_raw(), 3);

        // Fail-closed per-stage cap enforcement (`0..32` UBOs for Maxwell + Ampere root tables).
        assert_eq!(
            resolve_descriptor_binding(ShaderStage::Fragment, BindingClass::Ubo, 17),
            Ok(1041)
        );
        assert_eq!(
            resolve_descriptor_binding(ShaderStage::Fragment, BindingClass::Ubo, 24),
            Ok(1048)
        );
        assert_eq!(
            resolve_descriptor_binding(ShaderStage::Fragment, BindingClass::Ubo, 31),
            Ok(1055)
        );
        assert!(matches!(
            resolve_descriptor_binding(ShaderStage::Fragment, BindingClass::Ubo, 32),
            Err(ShaderError::ResourceBindingError { .. })
        ));
        assert!(matches!(
            resolve_descriptor_binding(ShaderStage::Fragment, BindingClass::Ssbo, 64),
            Err(ShaderError::ResourceBindingError { .. })
        ));
        assert!(matches!(
            resolve_descriptor_binding(
                ShaderStage::Fragment,
                BindingClass::CombinedImageSampler,
                128
            ),
            Err(ShaderError::ResourceBindingError { .. })
        ));
        assert!(matches!(
            resolve_descriptor_binding(ShaderStage::Fragment, BindingClass::StorageImage, 32),
            Err(ShaderError::ResourceBindingError { .. })
        ));

        // Deterministic binding plan sorting + mismatch/collision fail-closed.
        let e_tex = BindingPlanEntry {
            binding: 1120,
            class: BindingClass::CombinedImageSampler,
            stage: ShaderStage::Fragment,
            logical_index: 0,
            range_bytes: 0,
            access: ResourceAccess::ReadOnly,
        };
        let e_ubo = BindingPlanEntry {
            binding: 1024,
            class: BindingClass::Ubo,
            stage: ShaderStage::Fragment,
            logical_index: 0,
            range_bytes: 64,
            access: ResourceAccess::ReadOnly,
        };
        let plan = build_binding_plan(vec![e_tex, e_ubo]).unwrap();
        assert_eq!(plan.entries, vec![e_ubo, e_tex]);
        assert!(matches!(
            build_binding_plan(vec![e_ubo, e_ubo]),
            Err(ShaderError::ResourceBindingError { .. })
        ));
        let mut bad_binding = e_ubo;
        bad_binding.binding = 1025;
        assert!(matches!(
            build_binding_plan(vec![bad_binding]),
            Err(ShaderError::ResourceBindingError { .. })
        ));
    }

    #[test]
    fn push_constant_layout_validation_enforces_128_byte_abi() {
        assert_eq!(
            validate_push_constant_layout(&GRAPHICS_PUSH_CONSTANTS),
            Ok(4)
        );
        // Push constant 128 B ABI validation.
        assert_eq!(
            validate_push_constant_layout(&[
                PushConstantField {
                    offset: 0,
                    size: 4,
                    align: 4,
                    stage_mask: 1 << ShaderStage::Fragment.as_u8(),
                },
                PushConstantField {
                    offset: 16,
                    size: 16,
                    align: 16,
                    stage_mask: 1 << ShaderStage::Vertex.as_u8(),
                },
                PushConstantField {
                    offset: 112,
                    size: 16,
                    align: 16,
                    stage_mask: 1 << ShaderStage::Fragment.as_u8(),
                },
            ]),
            Ok(128)
        );
        // Reject > 128 B, unaligned, non-power-of-two align, size=0, non-multiple-of-4, overlap, empty stage_mask.
        for bad in [
            vec![PushConstantField {
                offset: 124,
                size: 8,
                align: 4,
                stage_mask: 1,
            }],
            vec![PushConstantField {
                offset: 4,
                size: 8,
                align: 8,
                stage_mask: 1,
            }],
            vec![PushConstantField {
                offset: 0,
                size: 4,
                align: 3,
                stage_mask: 1,
            }],
            vec![PushConstantField {
                offset: 0,
                size: 0,
                align: 4,
                stage_mask: 1,
            }],
            vec![PushConstantField {
                offset: 0,
                size: 6,
                align: 4,
                stage_mask: 1,
            }],
            vec![PushConstantField {
                offset: 0,
                size: 4,
                align: 4,
                stage_mask: 0,
            }],
            vec![
                PushConstantField {
                    offset: 0,
                    size: 8,
                    align: 4,
                    stage_mask: 1,
                },
                PushConstantField {
                    offset: 4,
                    size: 4,
                    align: 4,
                    stage_mask: 1,
                },
            ],
        ] {
            assert!(matches!(
                validate_push_constant_layout(&bad),
                Err(ShaderError::ResourceBindingError { .. })
            ));
        }
    }

    #[test]
    fn color_output_type_packing_and_cache_key_for_config() {
        assert_eq!(ColorOutputType::default(), ColorOutputType::Float);
        assert_eq!(ColorOutputType::Float.as_u8(), 0);
        assert_eq!(ColorOutputType::Uint.as_u8(), 1);
        assert_eq!(ColorOutputType::Sint.as_u8(), 2);

        let all_float = [ColorOutputType::Float; MAX_COLOR_OUTPUT_TARGETS];
        assert_eq!(pack_color_output_types(&all_float), 0);

        for slot in 0..MAX_COLOR_OUTPUT_TARGETS {
            let mut u = all_float;
            u[slot] = ColorOutputType::Uint;
            let shift = u32::try_from(slot).unwrap() * 2;
            assert_eq!(pack_color_output_types(&u), 1u64 << shift);

            let mut s = all_float;
            s[slot] = ColorOutputType::Sint;
            assert_eq!(pack_color_output_types(&s), 2u64 << shift);
        }

        let mixed = [
            ColorOutputType::Uint,
            ColorOutputType::Sint,
            ColorOutputType::Float,
            ColorOutputType::Uint,
            ColorOutputType::Sint,
            ColorOutputType::Uint,
            ColorOutputType::Float,
            ColorOutputType::Sint,
        ];
        assert_eq!(
            pack_color_output_types(&mixed),
            1 | (2 << 2) | (1 << 6) | (2 << 8) | (1 << 10) | (2 << 14)
        );

        let code = [0x42u8; 32];
        let hdr = [0x11u8; 80];
        let cfg_float = TranslateConfig::default();
        let mut cfg_unsigned = cfg_float.clone();
        cfg_unsigned.color_output_types[0] = ColorOutputType::Uint;
        let mut cfg_signed = cfg_float.clone();
        cfg_signed.color_output_types[0] = ColorOutputType::Sint;

        // Fragment stage keys MUST differ across Float / Uint / Sint.
        let frag_float =
            ShaderCacheKey::compute_for_config(&code, ShaderStage::Fragment, &hdr, &cfg_float);
        let frag_unsigned =
            ShaderCacheKey::compute_for_config(&code, ShaderStage::Fragment, &hdr, &cfg_unsigned);
        let frag_signed =
            ShaderCacheKey::compute_for_config(&code, ShaderStage::Fragment, &hdr, &cfg_signed);
        assert_ne!(frag_float, frag_unsigned);
        assert_ne!(frag_float, frag_signed);
        assert_ne!(frag_unsigned, frag_signed);

        // Non-Fragment stage keys MUST be invariant to color_output_types.
        let vert_float =
            ShaderCacheKey::compute_for_config(&code, ShaderStage::Vertex, &hdr, &cfg_float);
        let vert_unsigned =
            ShaderCacheKey::compute_for_config(&code, ShaderStage::Vertex, &hdr, &cfg_unsigned);
        let vert_signed =
            ShaderCacheKey::compute_for_config(&code, ShaderStage::Vertex, &hdr, &cfg_signed);
        assert_eq!(vert_float, vert_unsigned);
        assert_eq!(vert_float, vert_signed);

        // Vertex stage keys MUST differ across fixed_state_point_size values; Fragment invariant.
        let mut cfg_ps0 = cfg_float.clone();
        cfg_ps0.fixed_state_point_size = Some(0);
        let mut cfg_ps1 = cfg_float.clone();
        cfg_ps1.fixed_state_point_size = Some(1.0_f32.to_bits());
        let mut cfg_ps8 = cfg_float.clone();
        cfg_ps8.fixed_state_point_size = Some(8.0_f32.to_bits());
        let vert_ps0 =
            ShaderCacheKey::compute_for_config(&code, ShaderStage::Vertex, &hdr, &cfg_ps0);
        let vert_ps1 =
            ShaderCacheKey::compute_for_config(&code, ShaderStage::Vertex, &hdr, &cfg_ps1);
        let vert_ps8 =
            ShaderCacheKey::compute_for_config(&code, ShaderStage::Vertex, &hdr, &cfg_ps8);
        assert_ne!(vert_float, vert_ps0);
        assert_ne!(vert_float, vert_ps1);
        assert_ne!(vert_float, vert_ps8);
        assert_ne!(vert_ps1, vert_ps8);
        let frag_ps8 =
            ShaderCacheKey::compute_for_config(&code, ShaderStage::Fragment, &hdr, &cfg_ps8);
        assert_eq!(frag_float, frag_ps8);

        // Fragment stage keys MUST preserve the baseline hash when both flags are false,
        // distinguish all 4 (invert_point_coord_y, quantize_frag_depth_unorm24) pairs,
        // and leave non-Fragment stages (Vertex, Compute) completely invariant.
        assert!(!cfg_float.invert_point_coord_y);
        assert!(!cfg_float.quantize_frag_depth_unorm24);
        let mut expected_default_frag = ShaderCacheKey::hash_base(
            &code,
            ShaderStage::Fragment,
            &hdr,
            cfg_float.translate_policy_bits,
            cfg_float.unknown_opcode_policy,
            TRANSLATOR_REVISION,
            &cfg_float.device_caps,
        );
        expected_default_frag.write_u64(0);
        assert_eq!(frag_float, ShaderCacheKey(expected_default_frag.finish()));

        let mut cfg_inv = cfg_float.clone();
        cfg_inv.invert_point_coord_y = true;
        let mut cfg_q24 = cfg_float.clone();
        cfg_q24.quantize_frag_depth_unorm24 = true;
        let mut cfg_both = cfg_float.clone();
        cfg_both.invert_point_coord_y = true;
        cfg_both.quantize_frag_depth_unorm24 = true;

        let frag_keys = [
            frag_float,
            ShaderCacheKey::compute_for_config(&code, ShaderStage::Fragment, &hdr, &cfg_inv),
            ShaderCacheKey::compute_for_config(&code, ShaderStage::Fragment, &hdr, &cfg_q24),
            ShaderCacheKey::compute_for_config(&code, ShaderStage::Fragment, &hdr, &cfg_both),
        ];
        for i in 0..frag_keys.len() {
            for j in (i + 1)..frag_keys.len() {
                assert_ne!(frag_keys[i], frag_keys[j], "collision at pair ({i}, {j})");
            }
        }
        let comp_default =
            ShaderCacheKey::compute_for_config(&code, ShaderStage::Compute, &hdr, &cfg_float);
        for cfg in [cfg_inv, cfg_q24, cfg_both] {
            assert_eq!(
                vert_float,
                ShaderCacheKey::compute_for_config(&code, ShaderStage::Vertex, &hdr, &cfg)
            );
            assert_eq!(
                comp_default,
                ShaderCacheKey::compute_for_config(&code, ShaderStage::Compute, &hdr, &cfg)
            );
        }
    }

    #[test]
    fn fragment_flags_and_alpha_test_cache_key_collision_free() {
        let code = [0xAAu8; 32];
        let hdr = [0x11u8; 80];
        let cfg_float = TranslateConfig::default();
        let frag_float =
            ShaderCacheKey::compute_for_config(&code, ShaderStage::Fragment, &hdr, &cfg_float);
        let vert_float =
            ShaderCacheKey::compute_for_config(&code, ShaderStage::Vertex, &hdr, &cfg_float);
        let comp_default =
            ShaderCacheKey::compute_for_config(&code, ShaderStage::Compute, &hdr, &cfg_float);

        // Fragment stage keys MUST differ across alpha_test funcs & refs (Always == None); Vertex invariant.
        let mut cfg_at_always = cfg_float.clone();
        cfg_at_always.alpha_test = Some(AlphaTestConfig {
            func: AlphaTestFunc::Always,
            ref_bits: 0.5_f32.to_bits(),
        });
        assert_eq!(
            ShaderCacheKey::compute_for_config(&code, ShaderStage::Fragment, &hdr, &cfg_at_always),
            frag_float
        );
        // Exhaustive collision check across all combinations of
        // (invert_point_coord_y, quantize_frag_depth_unorm24, alpha_test_func).
        let alpha_variants: [Option<AlphaTestConfig>; 8] = [
            None,
            Some(AlphaTestConfig {
                func: AlphaTestFunc::Never,
                ref_bits: 0.5_f32.to_bits(),
            }),
            Some(AlphaTestConfig {
                func: AlphaTestFunc::Less,
                ref_bits: 0.5_f32.to_bits(),
            }),
            Some(AlphaTestConfig {
                func: AlphaTestFunc::Equal,
                ref_bits: 0.5_f32.to_bits(),
            }),
            Some(AlphaTestConfig {
                func: AlphaTestFunc::LessOrEqual,
                ref_bits: 0.5_f32.to_bits(),
            }),
            Some(AlphaTestConfig {
                func: AlphaTestFunc::Greater,
                ref_bits: 0.5_f32.to_bits(),
            }),
            Some(AlphaTestConfig {
                func: AlphaTestFunc::NotEqual,
                ref_bits: 0.5_f32.to_bits(),
            }),
            Some(AlphaTestConfig {
                func: AlphaTestFunc::GreaterOrEqual,
                ref_bits: 0.5_f32.to_bits(),
            }),
        ];
        let mut all_frag_keys = Vec::new();
        for inv in [false, true] {
            for q24 in [false, true] {
                for at in alpha_variants {
                    let cfg = TranslateConfig {
                        invert_point_coord_y: inv,
                        quantize_frag_depth_unorm24: q24,
                        alpha_test: at,
                        ..cfg_float.clone()
                    };
                    let k = ShaderCacheKey::compute_for_config(
                        &code,
                        ShaderStage::Fragment,
                        &hdr,
                        &cfg,
                    );
                    assert!(
                        !all_frag_keys.contains(&k),
                        "collision for inv={inv} q24={q24} at={at:?}"
                    );
                    all_frag_keys.push(k);
                    assert_eq!(
                        ShaderCacheKey::compute_for_config(&code, ShaderStage::Vertex, &hdr, &cfg),
                        vert_float
                    );
                    assert_eq!(
                        ShaderCacheKey::compute_for_config(&code, ShaderStage::Compute, &hdr, &cfg),
                        comp_default
                    );
                }
            }
        }
        // AlphaTestFunc::Never ignores ref_bits to avoid redundant cache splits.
        let cfg_never_a = TranslateConfig {
            alpha_test: Some(AlphaTestConfig {
                func: AlphaTestFunc::Never,
                ref_bits: 0.25_f32.to_bits(),
            }),
            ..cfg_float.clone()
        };
        let cfg_never_b = TranslateConfig {
            alpha_test: Some(AlphaTestConfig {
                func: AlphaTestFunc::Never,
                ref_bits: 0.75_f32.to_bits(),
            }),
            ..cfg_float.clone()
        };
        assert_eq!(
            ShaderCacheKey::compute_for_config(&code, ShaderStage::Fragment, &hdr, &cfg_never_a),
            ShaderCacheKey::compute_for_config(&code, ShaderStage::Fragment, &hdr, &cfg_never_b)
        );
        // Non-Never ops MUST distinguish different ref_bits.
        let mut cfg_at_ref2 = cfg_float.clone();
        cfg_at_ref2.alpha_test = Some(AlphaTestConfig {
            func: AlphaTestFunc::Less,
            ref_bits: 0.75_f32.to_bits(),
        });
        assert!(!all_frag_keys.contains(&ShaderCacheKey::compute_for_config(
            &code,
            ShaderStage::Fragment,
            &hdr,
            &cfg_at_ref2
        )));
        // LowerLeft FragCoord.y height override distinguishes Fragment keys (and heights) while
        // keeping Vertex and Compute stages invariant.
        let cfg_ll_a = TranslateConfig {
            lower_left_frag_coord_height_bits: Some(480.0_f32.to_bits()),
            ..cfg_float.clone()
        };
        let cfg_ll_b = TranslateConfig {
            lower_left_frag_coord_height_bits: Some(720.0_f32.to_bits()),
            ..cfg_float.clone()
        };
        let k_ll_a =
            ShaderCacheKey::compute_for_config(&code, ShaderStage::Fragment, &hdr, &cfg_ll_a);
        let k_ll_b =
            ShaderCacheKey::compute_for_config(&code, ShaderStage::Fragment, &hdr, &cfg_ll_b);
        assert_ne!(k_ll_a, frag_float);
        assert_ne!(k_ll_b, frag_float);
        assert_ne!(k_ll_a, k_ll_b);
        assert!(!all_frag_keys.contains(&k_ll_a));
        // LowerLeft height=Some(1) MUST NOT collide with invert_point_coord_y-only (frag_flags=1).
        let cfg_ll_one = TranslateConfig {
            lower_left_frag_coord_height_bits: Some(1),
            ..cfg_float.clone()
        };
        let k_ll_one =
            ShaderCacheKey::compute_for_config(&code, ShaderStage::Fragment, &hdr, &cfg_ll_one);
        assert!(!all_frag_keys.contains(&k_ll_one));
        assert_eq!(
            ShaderCacheKey::compute_for_config(&code, ShaderStage::Vertex, &hdr, &cfg_ll_a),
            vert_float
        );
        assert_eq!(
            ShaderCacheKey::compute_for_config(&code, ShaderStage::Compute, &hdr, &cfg_ll_a),
            comp_default
        );
    }

    #[test]
    fn viewport_swizzle_and_depth_mode_cache_key_for_config() {
        let code = [0xAAu8; 32];
        let hdr = [0x11u8; 80];
        let cfg_float = TranslateConfig::default();
        let frag_float =
            ShaderCacheKey::compute_for_config(&code, ShaderStage::Fragment, &hdr, &cfg_float);
        let vert_float =
            ShaderCacheKey::compute_for_config(&code, ShaderStage::Vertex, &hdr, &cfg_float);

        // Vertex stage keys MUST differ for non-identity viewport_swizzle and depth_mode; Fragment invariant.
        assert!(ViewportSwizzle::IDENTITY.is_identity());
        assert_eq!(
            ViewportSwizzle::from_maxwell_raw(0x6420),
            ViewportSwizzle::IDENTITY
        );
        let swiz_negy = ViewportSwizzle::from_maxwell_raw(0x6430);
        assert!(!swiz_negy.is_identity());
        assert_eq!(swiz_negy.lanes(), [0, 3, 4, 6]);
        assert_eq!(
            ViewportSwizzle::try_from_lanes([0, 2, 4, 6]),
            Some(ViewportSwizzle::IDENTITY)
        );
        assert_eq!(ViewportSwizzle::try_from_lanes([8, 2, 4, 6]), None);
        assert_eq!(ViewportSwizzle::try_from_lanes([0, 8, 4, 6]), None);
        assert_eq!(ViewportSwizzle::try_from_lanes([0, 2, 8, 6]), None);
        assert_eq!(ViewportSwizzle::try_from_lanes([0, 2, 4, 8]), None);
        assert_eq!(
            swiz_negy.packed(),
            u64::from(u32::from_le_bytes([0, 3, 4, 6]))
        );
        let mut cfg_swiz = cfg_float.clone();
        cfg_swiz.viewport_swizzle = swiz_negy;
        let vert_swiz =
            ShaderCacheKey::compute_for_config(&code, ShaderStage::Vertex, &hdr, &cfg_swiz);
        let mut cfg_swap = cfg_float.clone();
        cfg_swap.viewport_swizzle = ViewportSwizzle::from_maxwell_raw(0x6402);
        let vert_swap =
            ShaderCacheKey::compute_for_config(&code, ShaderStage::Vertex, &hdr, &cfg_swap);
        assert_ne!(vert_float, vert_swiz);
        assert_ne!(vert_swiz, vert_swap);
        assert_eq!(
            ShaderCacheKey::compute_for_config(&code, ShaderStage::Fragment, &hdr, &cfg_swiz),
            frag_float
        );
        let mut cfg_depth = cfg_float.clone();
        cfg_depth.convert_depth_mode_minus_one_to_one = true;
        let vert_depth =
            ShaderCacheKey::compute_for_config(&code, ShaderStage::Vertex, &hdr, &cfg_depth);
        assert_ne!(vert_float, vert_depth);
        assert_ne!(vert_swiz, vert_depth);
        let mut cfg_both = cfg_swiz;
        cfg_both.convert_depth_mode_minus_one_to_one = true;
        let vert_both =
            ShaderCacheKey::compute_for_config(&code, ShaderStage::Vertex, &hdr, &cfg_both);
        assert_ne!(vert_swiz, vert_both);
        assert_ne!(vert_depth, vert_both);

        // unnormalized_tex_mask low and high 64-bit halves both perturb the cache key.
        let mut cfg_unnorm_lo = cfg_float.clone();
        cfg_unnorm_lo.unnormalized_tex_mask = 1u128 << 5;
        let k_lo =
            ShaderCacheKey::compute_for_config(&code, ShaderStage::Fragment, &hdr, &cfg_unnorm_lo);
        let mut cfg_unnorm_hi = cfg_float.clone();
        cfg_unnorm_hi.unnormalized_tex_mask = 1u128 << 70;
        let k_hi =
            ShaderCacheKey::compute_for_config(&code, ShaderStage::Fragment, &hdr, &cfg_unnorm_hi);
        let mut cfg_unnorm_both = cfg_float;
        cfg_unnorm_both.unnormalized_tex_mask = (1u128 << 5) | (1u128 << 70);
        let k_both = ShaderCacheKey::compute_for_config(
            &code,
            ShaderStage::Fragment,
            &hdr,
            &cfg_unnorm_both,
        );
        assert_ne!(k_lo, frag_float);
        assert_ne!(k_hi, frag_float);
        assert_ne!(k_lo, k_hi);
        assert_ne!(k_both, k_lo);
        assert_ne!(k_both, k_hi);
    }

    #[test]
    fn device_caps_clip_geometry_multi_viewport_affect_shader_cache_key() {
        let code = [0u8; 8];
        let hdr = [0u8; 80];
        let base_cfg = TranslateConfig::default();
        let base_key =
            ShaderCacheKey::compute_for_config(&code, ShaderStage::Fragment, &hdr, &base_cfg);

        let mut clip_cfg = base_cfg.clone();
        clip_cfg.device_caps.supports_shader_clip_distance = true;
        let clip_key =
            ShaderCacheKey::compute_for_config(&code, ShaderStage::Fragment, &hdr, &clip_cfg);

        let mut geom_cfg = base_cfg.clone();
        geom_cfg.device_caps.supports_geometry_shader = true;
        let geom_key =
            ShaderCacheKey::compute_for_config(&code, ShaderStage::Fragment, &hdr, &geom_cfg);

        let mut mvp_cfg = base_cfg.clone();
        mvp_cfg.device_caps.supports_multi_viewport = true;
        let mvp_key =
            ShaderCacheKey::compute_for_config(&code, ShaderStage::Fragment, &hdr, &mvp_cfg);

        assert_ne!(base_key, clip_key);
        assert_ne!(base_key, geom_key);
        assert_ne!(base_key, mvp_key);
        assert_ne!(clip_key, geom_key);
        assert_ne!(clip_key, mvp_key);
        assert_ne!(geom_key, mvp_key);
        assert_eq!(
            clip_cfg.device_caps.caps_bits() ^ base_cfg.device_caps.caps_bits(),
            1 << 13
        );
        assert_eq!(
            geom_cfg.device_caps.caps_bits() ^ base_cfg.device_caps.caps_bits(),
            1 << 14
        );
        assert_eq!(
            mvp_cfg.device_caps.caps_bits() ^ base_cfg.device_caps.caps_bits(),
            1 << 15
        );

        let mut quad_cfg = base_cfg.clone();
        quad_cfg.device_caps.supports_fragment_subgroups = false;
        assert_eq!(
            quad_cfg.device_caps.caps_bits() ^ base_cfg.device_caps.caps_bits(),
            LONE_PIXEL_REVISION << 48
        );
        assert_ne!(
            base_key,
            ShaderCacheKey::compute_for_config(&code, ShaderStage::Fragment, &hdr, &quad_cfg)
        );
    }

    #[test]
    fn tessellation_config_packing_and_user_clip_cache_keys() {
        assert_eq!(TessellationSpacing::Equal.as_u8(), 0);
        assert_eq!(TessellationSpacing::FractionalEven.as_u8(), 1);
        assert_eq!(TessellationSpacing::FractionalOdd.as_u8(), 2);
        assert_eq!(TessellationWinding::Cw.as_u8(), 0);
        assert_eq!(TessellationWinding::Ccw.as_u8(), 1);

        let cfg = TessellationConfig {
            domain: TessellationDomain::Isolines,
            spacing: TessellationSpacing::FractionalOdd,
            winding: TessellationWinding::Ccw,
            point_mode: true,
            output_vertices: 7,
        };
        assert_eq!(
            cfg.packed(),
            2u64 | (2u64 << 4) | (1u64 << 8) | (1u64 << 12) | (7u64 << 16)
        );

        let code = [0u8; 8];
        let hdr = [0u8; 80];
        let cfg1 = TranslateConfig {
            user_clip_enable: 0x01,
            ..TranslateConfig::default()
        };
        let cfg5 = TranslateConfig {
            user_clip_enable: 0x05,
            ..TranslateConfig::default()
        };
        let k1 = ShaderCacheKey::compute_for_config(&code, ShaderStage::Vertex, &hdr, &cfg1);
        let k5 = ShaderCacheKey::compute_for_config(&code, ShaderStage::Vertex, &hdr, &cfg5);
        assert_ne!(k1, k5);
    }
}
