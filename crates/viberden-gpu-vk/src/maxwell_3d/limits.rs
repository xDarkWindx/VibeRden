//! Device limits the session checks before recording.

use ash::vk;
use viberden_shader::DeviceCaps as ShaderDeviceCaps;

use super::Res;
use super::descriptors::UBO_UPLOAD_ALIGN;
use crate::maxwell_3d_state::{ListRestart, Maxwell3dSampleCount};
use crate::resources::dev_handles;
use crate::{VkBackendError as E, VkHeadlessContext};

/// Largest constant buffer a guest can bind.
const MAX_GUEST_CBUF_BYTES: u32 = 0x1_0000;

/// Physical-device Vulkan limits enforced fail-closed before calling into Vulkan.
#[expect(
    clippy::struct_excessive_bools,
    reason = "device limits snapshot mirrors independent Vulkan feature and depth format capability booleans"
)]
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Maxwell3dDeviceLimits {
    pub max_vertex_input_attributes: u32,
    pub max_vertex_input_bindings: u32,
    pub max_vertex_input_attribute_offset: u32,
    pub max_vertex_input_binding_stride: u32,
    pub max_uniform_buffer_range: u32,
    /// Host `VkPhysicalDeviceLimits::maxDescriptorSetUniformBuffersDynamic`.
    pub max_descriptor_set_uniform_buffers_dynamic: u32,
    /// Host `VkPhysicalDeviceLimits::maxDescriptorSetStorageBuffersDynamic`.
    pub max_descriptor_set_storage_buffers_dynamic: u32,
    /// Host `VkPhysicalDeviceLimits::maxPerStageDescriptorStorageBuffers`.
    pub max_per_stage_descriptor_storage_buffers: u32,
    /// Host `VkPhysicalDeviceLimits::minUniformBufferOffsetAlignment` (normalized to `<= 256` B).
    pub min_uniform_buffer_offset_alignment: u32,
    pub max_framebuffer_width: u32,
    pub max_framebuffer_height: u32,
    pub max_image_dimension_1d: u32,
    pub max_image_dimension_2d: u32,
    pub max_image_dimension_3d: u32,
    pub max_image_dimension_cube: u32,
    pub max_image_array_layers: u32,
    pub max_per_stage_descriptor_samplers: u32,
    pub max_per_stage_descriptor_sampled_images: u32,
    pub max_viewport_dimensions: [u32; 2],
    pub viewport_bounds_range: [f32; 2],
    pub max_color_attachments: u32,
    pub independent_blend: bool,
    pub large_points: bool,
    pub depth_bounds: bool,
    pub d24_unorm_s8_supported: bool,
    pub d32_sfloat_s8_supported: bool,
    /// Host `VkPhysicalDeviceLimits::minStorageBufferOffsetAlignment` (normalized to `>= 16` B).
    pub min_storage_buffer_offset_alignment: u32,
    /// `VK_EXT_robustness2::robustBufferAccess2` (required for SSBO OOB protection, `#241`).
    pub robust_buffer_access2: bool,
    /// `VK_EXT_shader_atomic_float::shaderBufferFloat32AtomicAdd`.
    pub shader_buffer_f32_atomic_add: bool,
    /// Vulkan 1.2 `shaderBufferInt64Atomics`.
    pub shader_buffer_i64_atomics: bool,
    /// Vulkan 1.0 `fragmentStoresAndAtomics` (required for writable FS SSBOs, `[B4]`).
    pub fragment_stores_and_atomics: bool,
    /// Vulkan 1.0 `vertexPipelineStoresAndAtomics` (required for writable VS SSBOs, `[B4]`).
    pub vertex_pipeline_stores_and_atomics: bool,
    /// Host `VkPhysicalDeviceLimits::maxSamplerAnisotropy`.
    pub max_sampler_anisotropy: f32,
    /// Host `VkPhysicalDeviceLimits::maxSamplerLodBias`.
    pub max_sampler_lod_bias: f32,
    /// Whether Vulkan 1.2 `samplerMirrorClampToEdge` is enabled on the logical device.
    pub sampler_mirror_clamp_to_edge: bool,
    /// Whether Vulkan 1.2 `samplerFilterMinmax` is enabled on the logical device.
    pub sampler_filter_minmax: bool,
    /// Whether Vulkan 1.2 `shaderOutputViewportIndex` + `shaderOutputLayer` are enabled.
    pub shader_viewport_index_layer: bool,
    /// Whether Vulkan 1.0 `shaderStorageImageReadWithoutFormat` is enabled.
    pub storage_image_read_without_format: bool,
    /// Whether Vulkan 1.0 `shaderStorageImageWriteWithoutFormat` is enabled.
    pub storage_image_write_without_format: bool,
    /// Whether Vulkan 1.0 `shaderStorageImageExtendedFormats` is enabled.
    pub storage_image_extended_formats: bool,
    /// Whether Vulkan 1.0 `shaderClipDistance` is enabled.
    pub shader_clip_distance: bool,
    /// Whether Vulkan 1.0 `geometryShader` is enabled.
    pub geometry_shader: bool,
    /// Whether Vulkan 1.0 `tessellationShader` is enabled.
    pub tessellation_shader: bool,
    /// Whether Vulkan 1.0 `multiViewport` is enabled.
    pub multi_viewport: bool,
    /// Whether Vulkan 1.0 `dualSrcBlend` is enabled.
    pub dual_src_blend: bool,
    /// Host `VkPhysicalDeviceLimits::maxFragmentDualSrcAttachments`.
    pub max_fragment_dual_src_attachments: u32,
    /// Whether Vulkan 1.3 `shaderDemoteToHelperInvocation` is enabled.
    pub shader_demote_to_helper_invocation: bool,
    /// Whether the bindless texture heap descriptor-indexing features are enabled.
    pub bindless_texture_heap: bool,
    /// Whether shaders can index an array of storage buffers with a non-uniform value.
    pub storage_buffer_array_indexing: bool,
    /// Whether Vulkan 1.2 `shaderFloat16` is enabled.
    pub shader_float16: bool,
    /// Whether Vulkan 1.2 `shaderDenormFlushToZeroFloat32` is supported.
    pub shader_fp32_denorm_flush: bool,
    /// Whether `VK_EXT_depth_bias_control` (`leastRepresentableValueForceUnormRepresentation`) is
    /// enabled, allowing UNORM24-compatible depth bias on emulated D24-via-D32 attachments.
    pub depth_bias_force_unorm: bool,
    /// Whether `VK_EXT_transform_feedback` (`transformFeedback`) is enabled.
    pub transform_feedback: bool,
    /// Whether `VK_EXT_mesh_shader` (`taskShader` + `meshShader`) is enabled.
    pub mesh_shader: bool,
    /// Whether task and mesh stages can require a subgroup size of 32, the size of a guest warp.
    pub mesh_subgroup_size_32: bool,
    /// List topologies the device can restart (`VK_EXT_primitive_topology_list_restart`).
    pub list_restart: ListRestart,
    /// Whether `VK_EXT_conditional_rendering` (`conditionalRendering`) is enabled.
    pub conditional_rendering: bool,
    /// Most workgroups one draw can start along X, for both task and mesh pipelines.
    pub max_mesh_draw_groups: u32,
    /// `VkPhysicalDeviceMeshShaderPropertiesEXT::maxTaskPayloadSize`.
    pub max_task_payload_bytes: u32,
    /// `VkPhysicalDeviceMeshShaderPropertiesEXT::maxMeshOutputVertices`.
    pub max_mesh_output_vertices: u32,
    /// `VkPhysicalDeviceMeshShaderPropertiesEXT::maxMeshOutputPrimitives`.
    pub max_mesh_output_primitives: u32,
    /// Host `VkPhysicalDeviceLimits::minTexelGatherOffset` (signed).
    pub min_texel_gather_offset: i32,
    /// Host `VkPhysicalDeviceLimits::maxTexelGatherOffset`.
    pub max_texel_gather_offset: u32,
    /// Raw `VkPhysicalDeviceLimits::framebufferColorSampleCounts` bitmask.
    pub framebuffer_color_sample_counts: u32,
    /// Raw `VkPhysicalDeviceLimits::framebufferDepthSampleCounts` bitmask.
    pub framebuffer_depth_sample_counts: u32,
    /// Raw `VkPhysicalDeviceLimits::framebufferStencilSampleCounts` bitmask.
    pub framebuffer_stencil_sample_counts: u32,
    /// Bitmask of additional Vulkan 1.0 device features (`bit 0 = fillModeNonSolid`, `bit 1 = depthBiasClamp`, `bit 2 = logicOp`, `bit 3 = depthClamp`, `bit 4 = textureCompressionBC`, `bit 5 = samplerAnisotropy`, `bit 6 = imageCubeArray`, `bit 7 = shaderImageGatherExtended`).
    pub extra_features: u8,
    /// Physical-device `VkPhysicalDeviceSubgroupSizeControlProperties::minSubgroupSize`
    /// (falling back to `VkPhysicalDeviceSubgroupProperties::subgroupSize` when zero).
    pub min_subgroup_size: u32,
    /// Physical-device effective max subgroup size (`max(subgroupSize, maxSubgroupSize)`).
    pub subgroup_size: u32,
    /// Physical-device `VkPhysicalDeviceSubgroupProperties::supportedOperations`.
    pub subgroup_supported_operations: vk::SubgroupFeatureFlags,
    /// Physical-device `VkPhysicalDeviceSubgroupProperties::supportedStages`.
    pub subgroup_supported_stages: vk::ShaderStageFlags,
}

#[derive(Debug, Clone, Copy)]
pub(crate) struct DepthFormatSupport {
    pub(crate) d24_unorm_s8: bool,
    pub(crate) d32_sfloat_s8: bool,
}

impl Maxwell3dDeviceLimits {
    pub const FEAT_FILL_MODE_NON_SOLID: u8 = 0x01;
    pub const FEAT_DEPTH_BIAS_CLAMP: u8 = 0x02;
    pub const FEAT_LOGIC_OP: u8 = 0x04;
    pub const FEAT_DEPTH_CLAMP: u8 = 0x08;
    pub const FEAT_TEXTURE_COMPRESSION_BC: u8 = 0x10;
    pub const FEAT_SAMPLER_ANISOTROPY: u8 = 0x20;
    pub const FEAT_IMAGE_CUBE_ARRAY: u8 = 0x40;
    pub const FEAT_SHADER_IMAGE_GATHER_EXTENDED: u8 = 0x80;
    pub const FEAT_ALL_EXTRA: u8 = 0xFF;

    /// Fails on a device that cannot bind a whole guest constant buffer, whose size the guest picks
    /// up to 64 KiB. Vulkan 1.3 promises 16 KiB only, but no desktop driver offers less than 64.
    pub(crate) const fn require_guest_cbufs(&self) -> Res<()> {
        if self.max_uniform_buffer_range < MAX_GUEST_CBUF_BYTES {
            return Err(E::UnsupportedDeviceFeature(
                "max_uniform_buffer_range_below_64_kib",
            ));
        }
        Ok(())
    }

    /// Returns `true` when the device supports `sample_count` for color attachments (and both
    /// depth and stencil attachments when `with_depth_stencil` is `true`).
    #[must_use]
    pub const fn supports_sample_count(
        &self,
        sample_count: Maxwell3dSampleCount,
        with_depth_stencil: bool,
    ) -> bool {
        let bit = sample_count.to_vk().as_raw();
        let color_ok = (self.framebuffer_color_sample_counts & bit) != 0;
        if with_depth_stencil {
            color_ok
                && (self.framebuffer_depth_sample_counts & bit) != 0
                && (self.framebuffer_stencil_sample_counts & bit) != 0
        } else {
            color_ok
        }
    }

    #[must_use]
    pub const fn fill_mode_non_solid(&self) -> bool {
        (self.extra_features & Self::FEAT_FILL_MODE_NON_SOLID) != 0
    }

    #[must_use]
    pub const fn depth_bias_clamp(&self) -> bool {
        (self.extra_features & Self::FEAT_DEPTH_BIAS_CLAMP) != 0
    }

    #[must_use]
    pub const fn logic_op(&self) -> bool {
        (self.extra_features & Self::FEAT_LOGIC_OP) != 0
    }

    #[must_use]
    pub const fn depth_clamp(&self) -> bool {
        (self.extra_features & Self::FEAT_DEPTH_CLAMP) != 0
    }

    #[must_use]
    pub const fn texture_compression_bc(&self) -> bool {
        (self.extra_features & Self::FEAT_TEXTURE_COMPRESSION_BC) != 0
    }

    #[must_use]
    pub const fn sampler_anisotropy(&self) -> bool {
        (self.extra_features & Self::FEAT_SAMPLER_ANISOTROPY) != 0
    }

    #[must_use]
    pub const fn image_cube_array(&self) -> bool {
        (self.extra_features & Self::FEAT_IMAGE_CUBE_ARRAY) != 0
    }

    /// Fails when the device has no view of `kind`.
    pub(super) fn check_view(&self, kind: vk::ImageViewType) -> Res<()> {
        if kind == vk::ImageViewType::CUBE_ARRAY && !self.image_cube_array() {
            return Err(E::UnsupportedDeviceFeature("image_cube_array"));
        }
        Ok(())
    }

    #[must_use]
    pub const fn shader_image_gather_extended(&self) -> bool {
        (self.extra_features & Self::FEAT_SHADER_IMAGE_GATHER_EXTENDED) != 0
    }

    #[expect(
        clippy::cast_possible_truncation,
        reason = "min_storage_buffer_offset_alignment is clamped to <= 256 before cast"
    )]
    pub(crate) const fn from_vk_limits(
        limits: &vk::PhysicalDeviceLimits,
        independent_blend: bool,
        large_points: bool,
        depth_bounds: bool,
        depth_formats: DepthFormatSupport,
        extra_features: u8,
    ) -> Self {
        let ssbo_align = if limits.min_storage_buffer_offset_alignment > 256 {
            256
        } else {
            limits.min_storage_buffer_offset_alignment as u32
        };
        let ubo_align = if limits.min_uniform_buffer_offset_alignment > 256 {
            256
        } else {
            limits.min_uniform_buffer_offset_alignment as u32
        };
        Self {
            max_vertex_input_attributes: limits.max_vertex_input_attributes,
            max_vertex_input_bindings: limits.max_vertex_input_bindings,
            max_vertex_input_attribute_offset: limits.max_vertex_input_attribute_offset,
            max_vertex_input_binding_stride: limits.max_vertex_input_binding_stride,
            max_uniform_buffer_range: limits.max_uniform_buffer_range,
            max_descriptor_set_uniform_buffers_dynamic: limits
                .max_descriptor_set_uniform_buffers_dynamic,
            max_descriptor_set_storage_buffers_dynamic: limits
                .max_descriptor_set_storage_buffers_dynamic,
            max_per_stage_descriptor_storage_buffers: limits
                .max_per_stage_descriptor_storage_buffers,
            min_uniform_buffer_offset_alignment: ubo_align,
            max_framebuffer_width: limits.max_framebuffer_width,
            max_framebuffer_height: limits.max_framebuffer_height,
            max_image_dimension_1d: limits.max_image_dimension1_d,
            max_image_dimension_2d: limits.max_image_dimension2_d,
            max_image_dimension_3d: limits.max_image_dimension3_d,
            max_image_dimension_cube: limits.max_image_dimension_cube,
            max_image_array_layers: limits.max_image_array_layers,
            max_per_stage_descriptor_samplers: limits.max_per_stage_descriptor_samplers,
            max_per_stage_descriptor_sampled_images: limits.max_per_stage_descriptor_sampled_images,
            max_viewport_dimensions: limits.max_viewport_dimensions,
            viewport_bounds_range: limits.viewport_bounds_range,
            max_color_attachments: limits.max_color_attachments,
            independent_blend,
            large_points,
            depth_bounds,
            d24_unorm_s8_supported: depth_formats.d24_unorm_s8,
            d32_sfloat_s8_supported: depth_formats.d32_sfloat_s8,
            min_storage_buffer_offset_alignment: ssbo_align,
            robust_buffer_access2: true,
            shader_buffer_f32_atomic_add: false,
            shader_buffer_i64_atomics: false,
            fragment_stores_and_atomics: true,
            vertex_pipeline_stores_and_atomics: true,
            max_sampler_anisotropy: limits.max_sampler_anisotropy,
            max_sampler_lod_bias: limits.max_sampler_lod_bias,
            sampler_mirror_clamp_to_edge: false,
            sampler_filter_minmax: false,
            shader_viewport_index_layer: false,
            storage_image_read_without_format: false,
            storage_image_write_without_format: false,
            storage_image_extended_formats: false,
            shader_clip_distance: false,
            geometry_shader: false,
            tessellation_shader: false,
            multi_viewport: false,
            dual_src_blend: false,
            max_fragment_dual_src_attachments: limits.max_fragment_dual_src_attachments,
            shader_demote_to_helper_invocation: false,
            bindless_texture_heap: false,
            storage_buffer_array_indexing: false,
            shader_float16: false,
            shader_fp32_denorm_flush: false,
            depth_bias_force_unorm: false,
            transform_feedback: false,
            mesh_shader: false,
            mesh_subgroup_size_32: false,
            list_restart: ListRestart::from_bits(0),
            conditional_rendering: false,
            max_mesh_draw_groups: 0,
            max_task_payload_bytes: 0,
            max_mesh_output_vertices: 0,
            max_mesh_output_primitives: 0,
            min_texel_gather_offset: limits.min_texel_gather_offset,
            max_texel_gather_offset: limits.max_texel_gather_offset,
            framebuffer_color_sample_counts: limits.framebuffer_color_sample_counts.as_raw(),
            framebuffer_depth_sample_counts: limits.framebuffer_depth_sample_counts.as_raw(),
            framebuffer_stencil_sample_counts: limits.framebuffer_stencil_sample_counts.as_raw(),
            extra_features,
            min_subgroup_size: 32,
            subgroup_size: 32,
            subgroup_supported_operations: vk::SubgroupFeatureFlags::empty(),
            subgroup_supported_stages: vk::ShaderStageFlags::empty(),
        }
    }

    /// Effective power-of-two SSBO offset alignment (`>= 16` B, `#241`).
    #[must_use]
    pub const fn effective_ssbo_offset_align(&self) -> u32 {
        let clamped = if self.min_storage_buffer_offset_alignment < 16 {
            16
        } else if self.min_storage_buffer_offset_alignment > 256 {
            256
        } else {
            self.min_storage_buffer_offset_alignment
        };
        clamped.next_power_of_two()
    }

    /// Effective power-of-two UBO dynamic-offset alignment (`>= 256` B).
    #[must_use]
    pub const fn effective_ubo_offset_align(&self) -> u64 {
        let min_align = self.min_uniform_buffer_offset_alignment as u64;
        if min_align > UBO_UPLOAD_ALIGN {
            min_align.next_power_of_two()
        } else {
            UBO_UPLOAD_ALIGN
        }
    }

    /// Converts physical-device SSBO/atomic capabilities into [`ShaderDeviceCaps`] for translation.
    #[must_use]
    pub const fn to_shader_device_caps(&self) -> ShaderDeviceCaps {
        ShaderDeviceCaps {
            supports_float16: self.shader_float16,
            supports_int8: false,
            supports_buffer_device_address: false,
            supports_descriptor_indexing: self.storage_buffer_array_indexing,
            supports_mesh_shader: self.mesh_shader,
            supports_buffer_f32_atomic_add: self.shader_buffer_f32_atomic_add,
            supports_buffer_i64_atomics: self.shader_buffer_i64_atomics,
            supports_robust_buffer_access2: self.robust_buffer_access2,
            supports_image_cube_array: self.image_cube_array(),
            supports_image_gather_extended: self.shader_image_gather_extended(),
            supports_shader_viewport_index_layer: self.shader_viewport_index_layer,
            supports_storage_image_read_without_format: self.storage_image_read_without_format,
            supports_storage_image_write_without_format: self.storage_image_write_without_format,
            supports_shader_clip_distance: self.shader_clip_distance,
            supports_geometry_shader: self.geometry_shader,
            supports_tessellation_shader: self.tessellation_shader,
            supports_multi_viewport: self.multi_viewport,
            supports_demote_to_helper_invocation: self.shader_demote_to_helper_invocation,
            supports_dual_src_blend: self.dual_src_blend,
            supports_bindless_texture_heap: self.bindless_texture_heap,
            supports_fp32_denorm_flush: self.shader_fp32_denorm_flush,
            supports_transform_feedback: self.transform_feedback,
            supports_fragment_subgroups: self.subgroup_supported_stages.as_raw()
                & vk::ShaderStageFlags::FRAGMENT.as_raw()
                != 0
                && self.subgroup_supported_operations.as_raw()
                    & vk::SubgroupFeatureFlags::SHUFFLE.as_raw()
                    != 0,
            min_storage_buffer_offset_align: self.effective_ssbo_offset_align(),
            subgroup_size: self.subgroup_size,
        }
    }

    /// Computes the effective worst-case subgroup size from Vulkan 1.1 `subgroup_size` and
    /// Vulkan 1.3 `max_subgroup_size` so Wave64-capable GPUs always use 32-lane warp partitioning.
    #[must_use]
    pub(crate) fn effective_device_subgroup_size(
        subgroup_size: u32,
        max_subgroup_size: u32,
    ) -> u32 {
        subgroup_size.max(max_subgroup_size)
    }

    /// Computes the guaranteed minimum subgroup size from Vulkan 1.1 `subgroup_size` and
    /// Vulkan 1.3 `min_subgroup_size` (falling back to `subgroup_size` when `min_subgroup_size == 0`).
    #[must_use]
    pub(crate) fn effective_min_subgroup_size(subgroup_size: u32, min_subgroup_size: u32) -> u32 {
        if min_subgroup_size != 0 {
            min_subgroup_size.min(subgroup_size)
        } else {
            subgroup_size
        }
    }

    pub(crate) fn from_context(context: &VkHeadlessContext) -> Res<Self> {
        let (h, _) = dev_handles(context)?;
        let mut subgroup_props = vk::PhysicalDeviceSubgroupProperties::default();
        let mut subgroup_size_ctrl = vk::PhysicalDeviceSubgroupSizeControlProperties::default();
        let mut vk12_props = vk::PhysicalDeviceVulkan12Properties::default();
        let mut mesh_props = vk::PhysicalDeviceMeshShaderPropertiesEXT::default();
        let mut props2 = vk::PhysicalDeviceProperties2::default()
            .push_next(&mut subgroup_props)
            .push_next(&mut subgroup_size_ctrl)
            .push_next(&mut vk12_props);
        if context.mesh_shader_enabled() {
            props2 = props2.push_next(&mut mesh_props);
        }
        // SAFETY: `h.instance` and `h.physical_device` are live Vulkan 1.3 handles and `props2`
        // points to valid stack-allocated subgroup property structs for the duration of the call.
        unsafe {
            h.instance
                .get_physical_device_properties2(h.physical_device, &mut props2);
        }
        let props = props2.properties;
        let mut extra = 0u8;
        if context.fill_mode_non_solid_enabled() {
            extra |= Self::FEAT_FILL_MODE_NON_SOLID;
        }
        if context.depth_bias_clamp_enabled() {
            extra |= Self::FEAT_DEPTH_BIAS_CLAMP;
        }
        if context.logic_op_enabled() {
            extra |= Self::FEAT_LOGIC_OP;
        }
        if context.depth_clamp_enabled() {
            extra |= Self::FEAT_DEPTH_CLAMP;
        }
        if context.texture_compression_bc_enabled() {
            extra |= Self::FEAT_TEXTURE_COMPRESSION_BC;
        }
        if context.sampler_anisotropy_enabled() {
            extra |= Self::FEAT_SAMPLER_ANISOTROPY;
        }
        if context.image_cube_array_enabled() {
            extra |= Self::FEAT_IMAGE_CUBE_ARRAY;
        }
        if context.shader_image_gather_extended_enabled() {
            extra |= Self::FEAT_SHADER_IMAGE_GATHER_EXTENDED;
        }
        let mut out = Self::from_vk_limits(
            &props.limits,
            context.independent_blend_enabled(),
            context.large_points_enabled(),
            context.depth_bounds_enabled(),
            DepthFormatSupport {
                d24_unorm_s8: context.d24_unorm_s8_supported(),
                d32_sfloat_s8: context.d32_sfloat_s8_supported(),
            },
            extra,
        );
        out.robust_buffer_access2 = context.robust_buffer_access2_enabled();
        out.shader_buffer_f32_atomic_add = context.shader_buffer_f32_atomic_add_enabled();
        out.shader_buffer_i64_atomics = context.shader_buffer_i64_atomics_enabled();
        out.fragment_stores_and_atomics = context.fragment_stores_and_atomics_enabled();
        out.vertex_pipeline_stores_and_atomics =
            context.vertex_pipeline_stores_and_atomics_enabled();
        out.sampler_mirror_clamp_to_edge = context.sampler_mirror_clamp_to_edge_enabled();
        out.sampler_filter_minmax = context.sampler_filter_minmax_enabled();
        out.shader_viewport_index_layer = context.shader_viewport_index_layer_enabled();
        out.storage_image_read_without_format =
            context.shader_storage_image_read_without_format_enabled();
        out.storage_image_write_without_format =
            context.shader_storage_image_write_without_format_enabled();
        out.storage_image_extended_formats =
            context.shader_storage_image_extended_formats_enabled();
        out.shader_clip_distance = context.shader_clip_distance_enabled();
        out.geometry_shader = context.geometry_shader_enabled();
        out.tessellation_shader = context.tessellation_shader_enabled();
        out.multi_viewport = context.multi_viewport_enabled();
        out.dual_src_blend = context.dual_src_blend_enabled();
        out.shader_demote_to_helper_invocation =
            context.shader_demote_to_helper_invocation_enabled();
        out.bindless_texture_heap = context.bindless_texture_heap_enabled();
        out.storage_buffer_array_indexing = context.storage_buffer_array_indexing_enabled();
        out.shader_float16 = context.shader_float16_enabled();
        out.shader_fp32_denorm_flush = vk12_props.shader_denorm_flush_to_zero_float32 == vk::TRUE;
        out.depth_bias_force_unorm = context.depth_bias_force_unorm_enabled();
        out.transform_feedback = context.transform_feedback_enabled();
        out.mesh_shader = context.mesh_shader_enabled();
        out.mesh_subgroup_size_32 = context.mesh_required_subgroup_size_32_enabled();
        out.list_restart = context.list_restart();
        out.conditional_rendering = context.conditional_rendering_enabled();
        let [task_groups, ..] = mesh_props.max_task_work_group_count;
        let [mesh_groups, ..] = mesh_props.max_mesh_work_group_count;
        out.max_mesh_draw_groups = task_groups
            .min(mesh_props.max_task_work_group_total_count)
            .min(mesh_groups)
            .min(mesh_props.max_mesh_work_group_total_count);
        out.max_task_payload_bytes = mesh_props.max_task_payload_size;
        out.max_mesh_output_vertices = mesh_props.max_mesh_output_vertices;
        out.max_mesh_output_primitives = mesh_props.max_mesh_output_primitives;
        out.min_subgroup_size = Self::effective_min_subgroup_size(
            subgroup_props.subgroup_size,
            subgroup_size_ctrl.min_subgroup_size,
        );
        out.subgroup_size = Self::effective_device_subgroup_size(
            subgroup_props.subgroup_size,
            subgroup_size_ctrl.max_subgroup_size,
        );
        out.subgroup_supported_operations = subgroup_props.supported_operations;
        out.subgroup_supported_stages = subgroup_props.supported_stages;
        Ok(out)
    }

    /// Effective per-stage limit for `COMBINED_IMAGE_SAMPLER` descriptors.
    #[must_use]
    pub fn max_per_stage_combined_image_samplers(&self) -> u32 {
        self.max_per_stage_descriptor_samplers
            .min(self.max_per_stage_descriptor_sampled_images)
    }

    /// Validates offscreen color target dimensions against framebuffer and 2D image limits.
    pub fn validate_target_dimensions(&self, width: u32, height: u32) -> Res<()> {
        let max_w = self.max_framebuffer_width.min(self.max_image_dimension_2d);
        let max_h = self.max_framebuffer_height.min(self.max_image_dimension_2d);
        if width == 0 || height == 0 || width > max_w || height > max_h {
            return Err(E::InvalidSwapchainExtent { width, height });
        }
        Ok(())
    }
}
