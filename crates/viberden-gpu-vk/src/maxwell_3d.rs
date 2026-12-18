//! Real Maxwell 3D Vulkan 1.3+ graphics pipeline, `viberden-shader` SPIR-V consumer,
//! descriptor set 0 std140 cbuf binding, and offscreen clear/draw/readback session
//! (`unsafe-island`, `docs/architecture.md` §8.3, §8.4, §8.6.1).
//!
//! All `ash::vk::*` handles remain private or `pub(crate)`; every `unsafe` block holds at most
//! one Vulkan operation with an explicit `// SAFETY:` invariant.

use crate::cache_budget::{CacheBudget, collect_lru};
use std::collections::{BTreeMap, HashMap, HashSet};
use std::fmt;
use std::marker::PhantomData;
use std::ops::BitOr;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Instant;

use ash::vk::{
    self, AccessFlags as Acc, BufferUsageFlags as BufUse, ImageLayout as Lay,
    MemoryPropertyFlags as Mpf, PipelineStageFlags as Stg,
};
use viberden_gpu_core::PixelFormat;
use viberden_hw_spec::maxwell::{
    ComponentType, MaxwellRtFormat, MaxwellZetaFormat, RenderTargetNumericClass, TextureFormat,
};
use viberden_policy::{DepthD24EarlyZMode, GpuResidencyMode, PolicyId, PolicySet};
use viberden_session::{DisplayConfig, Extent2D, ResolutionScale};
use viberden_shader::{
    AttrId, BINDING_PLAN_VERSION, BindingClass, BindingPlanEntry, CbufBinding, ColorOutputType,
    DeviceCaps as ShaderDeviceCaps, GeometryInputTopology, MAX_SSBO_BIND_RANGE,
    MAXWELL_HEADER_BYTES, MaxwellHeader, ResourceAccess, ShaderCacheKey, ShaderError, ShaderIsa,
    ShaderStage, SsboBinding, TranslateConfig, TranslateResult, build_binding_plan,
    resolve_descriptor_binding, translate_to_spirv, validate_spirv_structure,
};
use viberden_types::{ContentEpoch, GpuFenceSeq, PageIndex};

use crate::bindless_heap::{BindlessHeap, HEAP_BIND_STAGE, HeapImageSlot};
use crate::cmd_ops::{
    WaitOutcome, classify_wait_result, cmd_image_barrier, normalize_present_readback_rgba8,
    wait_timeline_semaphore_raw,
};
use crate::context_probe::vk_err;
use crate::kepler_compute_sink::{
    storage_image_linear_vk_format, validate_storage_image_format_compat_with_caps,
};
use crate::maxwell_3d_pool::{
    DEFAULT_MAX_COMPILED_PIPELINES, MAX_PREFETCH_QUEUE_DEPTH, PipelineCompilePool,
};
use crate::maxwell_3d_state::{
    BlendFactor, BlendOp, BlendState, BoundTextureSlot, DEPTH_LAYERS, DepthBiasMode,
    DepthBiasParams, DepthState, MAX_TEXTURE_2D_SLOTS, Maxwell3dAddressMode,
    Maxwell3dMipCopyRegion, Maxwell3dSampleCount, Maxwell3dSamplerConfig, Maxwell3dTexture2dUpload,
    Maxwell3dTextureUpload, MaxwellDepthFormat, MaxwellDepthTarget, PolygonMode,
    PrimitiveRestartMode, RasterizerState, ResidentImageViewKey, ResidentTextureImage,
    ResidentTextureKey, STENCIL_LAYERS, StencilState, Tex2dBindingSpec, cmd_depth_barrier,
    cmd_depth_barrier_to_attachment, cmd_image_barrier_range, cmd_tex_to_shader_read_range,
    cmd_tex2d_barrier_transfer_to_shader_read, depth_attachment_ops, f32_to_z24,
    merge_tex2d_bindings_stages, resolve_host_depth_vk_format, tex_target_to_vk_types,
    validate_clear_depth, validate_texture_2d_upload, verify_msaa_image_format_sample_count,
    z24_to_f32,
};
use crate::resident_surfaces::{
    IDENTITY_SWIZZLE, ResidentSurfaceEntry, ResidentSurfaceKey, ResidentSurfacePackingMeta,
    ResidentSurfaceTable, ranges_overlap,
};
use crate::resources::{
    VkBufferEntry, VkTransferImage, VkUploadStreamRing, compatible_formats_for,
    create_2d_image_and_mem, create_2d_image_and_mem_with_samples,
    create_2d_image_mutable_with_formats, dev_handles,
};
use crate::shaders::validate_spirv_words;
use crate::swapchain::WindowSwapchainParams;
use crate::window_presenter::{PresentedScreenshot, SwapchainPresentStats, WindowSwapchainCore};
use crate::{ValidationReport, VkBackendError as E, VkHeadlessContext};

type Res<T> = Result<T, E>;

/// `(ssbo_readbacks, storage_image_readbacks)` returned by graphics draws with writable resources.
pub type Maxwell3dResourceReadbacks = (Vec<(u32, Vec<u8>)>, Vec<(u32, Vec<u8>)>);

/// Maximum simultaneous color attachments supported in Maxwell 3D MRT (`RT0..RT7`).
pub const MAX_COLOR_ATTACHMENTS: usize = 8;

const COLOR_RANGE: vk::ImageSubresourceRange = vk::ImageSubresourceRange {
    aspect_mask: vk::ImageAspectFlags::COLOR,
    base_mip_level: 0,
    level_count: 1,
    base_array_layer: 0,
    layer_count: 1,
};

const COLOR_LAYERS: vk::ImageSubresourceLayers = vk::ImageSubresourceLayers {
    aspect_mask: vk::ImageAspectFlags::COLOR,
    mip_level: 0,
    base_array_layer: 0,
    layer_count: 1,
};

/// Resolved background pipeline compilation policy (`PolicyId::AsyncPipelineCompile`).
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, Hash)]
pub enum AsyncPipelineCompileMode {
    /// Synchronous compilation on the calling thread (`async_pipeline_compile=off`).
    #[default]
    Off,
    /// Background prewarm on bounded worker threads with per-key condvar wait (`async_pipeline_compile=graphics`).
    Graphics,
}

impl AsyncPipelineCompileMode {
    /// Resolves [`AsyncPipelineCompileMode`] from an immutable [`PolicySet`] snapshot.
    #[must_use]
    pub fn from_policy_set(policies: &PolicySet) -> Self {
        if policies.mode_name(PolicyId::AsyncPipelineCompile) == "graphics" {
            Self::Graphics
        } else {
            Self::Off
        }
    }
}

/// Supported primitive topologies for Maxwell 3D draws.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Maxwell3dTopology {
    PointList,
    LineList,
    LineStrip,
    TriangleList,
    TriangleStrip,
    Patches,
}

impl Maxwell3dTopology {
    /// Decodes a Maxwell 3D `Begin.PrimitiveTopology` raw nibble (`NV9097_BEGIN_OP_*`).
    pub const fn from_maxwell_raw(raw: u32) -> Res<Self> {
        match raw {
            0x1 => Ok(Self::PointList),
            0x2 => Ok(Self::LineList),
            0x3 => Ok(Self::LineStrip),
            0x4 => Ok(Self::TriangleList),
            0x5 => Ok(Self::TriangleStrip),
            0xE => Ok(Self::Patches),
            _ => Err(E::UnsupportedPacket("unsupported_maxwell_topology")),
        }
    }

    pub(crate) const fn to_vk(self) -> vk::PrimitiveTopology {
        match self {
            Self::PointList => vk::PrimitiveTopology::POINT_LIST,
            Self::LineList => vk::PrimitiveTopology::LINE_LIST,
            Self::LineStrip => vk::PrimitiveTopology::LINE_STRIP,
            Self::TriangleList => vk::PrimitiveTopology::TRIANGLE_LIST,
            Self::TriangleStrip => vk::PrimitiveTopology::TRIANGLE_STRIP,
            Self::Patches => vk::PrimitiveTopology::PATCH_LIST,
        }
    }

    /// Maps the draw primitive topology to the SPIR-V / Vulkan Geometry Shader input topology.
    #[must_use]
    pub const fn to_geometry_input_topology(self) -> GeometryInputTopology {
        match self {
            Self::PointList => GeometryInputTopology::Points,
            Self::LineList | Self::LineStrip => GeometryInputTopology::Lines,
            Self::TriangleList | Self::TriangleStrip | Self::Patches => {
                GeometryInputTopology::Triangles
            }
        }
    }
}

/// Float-compatible vertex attribute formats supported by Maxwell 3D `ALD` generic inputs.
///
/// Integer vertex formats (`R*_UINT`/`R*_SINT`) remain unrepresentable until `viberden-shader`
/// supports typed (`vec4<u32>`/`vec4<i32>`) vertex inputs, preventing Vulkan
/// `VUID-VkGraphicsPipelineCreateInfo-pVertexInputState-08929`/`08930` mismatches against
/// `vec4<f32>` SPIR-V inputs.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Maxwell3dVertexFormat {
    // Float (type = 7)
    Float1,
    Float2,
    Float3,
    Float4,
    Half2,
    Half4,
    // UNorm (type = 2)
    Unorm8x1,
    Unorm8x2,
    Unorm8x4,
    Bgra8Unorm,
    Unorm16x1,
    Unorm16x2,
    Unorm16x4,
    // SNorm (type = 1)
    Snorm8x4,
    Snorm16x2,
    Snorm16x4,
    // UInt (type = 4)
    Uint8x1,
    Uint8x2,
    Uint8x4,
    Uint16x1,
    Uint16x2,
    Uint16x4,
    Uint32x1,
    Uint32x2,
    Uint32x3,
    Uint32x4,
    // SInt (type = 3)
    Sint8x1,
    Sint8x2,
    Sint8x4,
    Sint16x1,
    Sint16x2,
    Sint16x4,
    Sint32x1,
    Sint32x2,
    Sint32x3,
    Sint32x4,
    // Remaining formats of `Vibeden` `maxwell_to_vk.cpp` (`VertexFormat`)
    Unorm8x3,
    Unorm16x3,
    Unorm1010102,
    Snorm8x1,
    Snorm8x2,
    Snorm8x3,
    Snorm16x1,
    Snorm16x3,
    Snorm1010102,
    Uint8x3,
    Uint16x3,
    Uint1010102,
    Sint8x3,
    Sint16x3,
    Sint1010102,
    Uscaled8x1,
    Uscaled8x2,
    Uscaled8x3,
    Uscaled8x4,
    Uscaled16x1,
    Uscaled16x2,
    Uscaled16x3,
    Uscaled16x4,
    Uscaled1010102,
    Sscaled8x1,
    Sscaled8x2,
    Sscaled8x3,
    Sscaled8x4,
    Sscaled16x1,
    Sscaled16x2,
    Sscaled16x3,
    Sscaled16x4,
    Sscaled1010102,
    Half1,
    Half3,
    Float111110,
}

impl Maxwell3dVertexFormat {
    /// Byte size of one vertex attribute element.
    #[must_use]
    pub const fn byte_size(self) -> u32 {
        match self {
            Self::Unorm8x1
            | Self::Uint8x1
            | Self::Sint8x1
            | Self::Snorm8x1
            | Self::Uscaled8x1
            | Self::Sscaled8x1 => 1,
            Self::Unorm8x2
            | Self::Unorm16x1
            | Self::Uint8x2
            | Self::Uint16x1
            | Self::Sint8x2
            | Self::Sint16x1
            | Self::Snorm8x2
            | Self::Snorm16x1
            | Self::Uscaled8x2
            | Self::Uscaled16x1
            | Self::Sscaled8x2
            | Self::Sscaled16x1
            | Self::Half1 => 2,
            Self::Float1
            | Self::Half2
            | Self::Unorm8x4
            | Self::Bgra8Unorm
            | Self::Unorm16x2
            | Self::Snorm8x4
            | Self::Snorm16x2
            | Self::Uint8x4
            | Self::Uint16x2
            | Self::Uint32x1
            | Self::Sint8x4
            | Self::Sint16x2
            | Self::Sint32x1
            | Self::Unorm1010102
            | Self::Snorm1010102
            | Self::Uint1010102
            | Self::Sint1010102
            | Self::Uscaled8x4
            | Self::Uscaled16x2
            | Self::Uscaled1010102
            | Self::Sscaled8x4
            | Self::Sscaled16x2
            | Self::Sscaled1010102
            | Self::Float111110 => 4,
            Self::Float2
            | Self::Half4
            | Self::Unorm16x4
            | Self::Snorm16x4
            | Self::Uint16x4
            | Self::Uint32x2
            | Self::Sint16x4
            | Self::Sint32x2
            | Self::Uscaled16x4
            | Self::Sscaled16x4 => 8,
            Self::Unorm8x3
            | Self::Snorm8x3
            | Self::Uint8x3
            | Self::Sint8x3
            | Self::Uscaled8x3
            | Self::Sscaled8x3 => 3,
            Self::Unorm16x3
            | Self::Snorm16x3
            | Self::Uint16x3
            | Self::Sint16x3
            | Self::Uscaled16x3
            | Self::Sscaled16x3
            | Self::Half3 => 6,
            Self::Float3 | Self::Uint32x3 | Self::Sint32x3 => 12,
            Self::Float4 | Self::Uint32x4 | Self::Sint32x4 => 16,
        }
    }

    /// Returns the shader `VertexInputType` matching this vertex attribute format.
    #[must_use]
    pub const fn to_shader_input_type(self) -> viberden_shader::VertexInputType {
        match self {
            Self::Uint8x1
            | Self::Uint8x2
            | Self::Uint8x4
            | Self::Uint16x1
            | Self::Uint16x2
            | Self::Uint16x4
            | Self::Uint32x1
            | Self::Uint32x2
            | Self::Uint32x3
            | Self::Uint8x3
            | Self::Uint16x3
            | Self::Uint1010102
            | Self::Uint32x4 => viberden_shader::VertexInputType::Uint,
            Self::Sint8x1
            | Self::Sint8x2
            | Self::Sint8x4
            | Self::Sint16x1
            | Self::Sint16x2
            | Self::Sint16x4
            | Self::Sint32x1
            | Self::Sint32x2
            | Self::Sint32x3
            | Self::Sint8x3
            | Self::Sint16x3
            | Self::Sint1010102
            | Self::Sint32x4 => viberden_shader::VertexInputType::Sint,
            _ => viberden_shader::VertexInputType::Float,
        }
    }

    pub(crate) const fn to_vk(self) -> vk::Format {
        match self {
            Self::Float1 => vk::Format::R32_SFLOAT,
            Self::Float2 => vk::Format::R32G32_SFLOAT,
            Self::Float3 => vk::Format::R32G32B32_SFLOAT,
            Self::Float4 => vk::Format::R32G32B32A32_SFLOAT,
            Self::Half2 => vk::Format::R16G16_SFLOAT,
            Self::Half4 => vk::Format::R16G16B16A16_SFLOAT,
            Self::Unorm8x1 => vk::Format::R8_UNORM,
            Self::Unorm8x2 => vk::Format::R8G8_UNORM,
            Self::Unorm8x4 => vk::Format::R8G8B8A8_UNORM,
            Self::Bgra8Unorm => vk::Format::B8G8R8A8_UNORM,
            Self::Unorm16x1 => vk::Format::R16_UNORM,
            Self::Unorm16x2 => vk::Format::R16G16_UNORM,
            Self::Unorm16x4 => vk::Format::R16G16B16A16_UNORM,
            Self::Snorm8x4 => vk::Format::R8G8B8A8_SNORM,
            Self::Snorm16x2 => vk::Format::R16G16_SNORM,
            Self::Snorm16x4 => vk::Format::R16G16B16A16_SNORM,
            Self::Uint8x1 => vk::Format::R8_UINT,
            Self::Uint8x2 => vk::Format::R8G8_UINT,
            Self::Uint8x4 => vk::Format::R8G8B8A8_UINT,
            Self::Uint16x1 => vk::Format::R16_UINT,
            Self::Uint16x2 => vk::Format::R16G16_UINT,
            Self::Uint16x4 => vk::Format::R16G16B16A16_UINT,
            Self::Uint32x1 => vk::Format::R32_UINT,
            Self::Uint32x2 => vk::Format::R32G32_UINT,
            Self::Uint32x3 => vk::Format::R32G32B32_UINT,
            Self::Uint32x4 => vk::Format::R32G32B32A32_UINT,
            Self::Sint8x1 => vk::Format::R8_SINT,
            Self::Sint8x2 => vk::Format::R8G8_SINT,
            Self::Sint8x4 => vk::Format::R8G8B8A8_SINT,
            Self::Sint16x1 => vk::Format::R16_SINT,
            Self::Sint16x2 => vk::Format::R16G16_SINT,
            Self::Sint16x4 => vk::Format::R16G16B16A16_SINT,
            Self::Sint32x1 => vk::Format::R32_SINT,
            Self::Sint32x2 => vk::Format::R32G32_SINT,
            Self::Sint32x3 => vk::Format::R32G32B32_SINT,
            Self::Sint32x4 => vk::Format::R32G32B32A32_SINT,
            Self::Unorm8x3 => vk::Format::R8G8B8_UNORM,
            Self::Unorm16x3 => vk::Format::R16G16B16_UNORM,
            Self::Unorm1010102 => vk::Format::A2B10G10R10_UNORM_PACK32,
            Self::Snorm8x1 => vk::Format::R8_SNORM,
            Self::Snorm8x2 => vk::Format::R8G8_SNORM,
            Self::Snorm8x3 => vk::Format::R8G8B8_SNORM,
            Self::Snorm16x1 => vk::Format::R16_SNORM,
            Self::Snorm16x3 => vk::Format::R16G16B16_SNORM,
            Self::Snorm1010102 => vk::Format::A2B10G10R10_SNORM_PACK32,
            Self::Uint8x3 => vk::Format::R8G8B8_UINT,
            Self::Uint16x3 => vk::Format::R16G16B16_UINT,
            Self::Uint1010102 => vk::Format::A2B10G10R10_UINT_PACK32,
            Self::Sint8x3 => vk::Format::R8G8B8_SINT,
            Self::Sint16x3 => vk::Format::R16G16B16_SINT,
            Self::Sint1010102 => vk::Format::A2B10G10R10_SINT_PACK32,
            Self::Uscaled8x1 => vk::Format::R8_USCALED,
            Self::Uscaled8x2 => vk::Format::R8G8_USCALED,
            Self::Uscaled8x3 => vk::Format::R8G8B8_USCALED,
            Self::Uscaled8x4 => vk::Format::R8G8B8A8_USCALED,
            Self::Uscaled16x1 => vk::Format::R16_USCALED,
            Self::Uscaled16x2 => vk::Format::R16G16_USCALED,
            Self::Uscaled16x3 => vk::Format::R16G16B16_USCALED,
            Self::Uscaled16x4 => vk::Format::R16G16B16A16_USCALED,
            Self::Uscaled1010102 => vk::Format::A2B10G10R10_USCALED_PACK32,
            Self::Sscaled8x1 => vk::Format::R8_SSCALED,
            Self::Sscaled8x2 => vk::Format::R8G8_SSCALED,
            Self::Sscaled8x3 => vk::Format::R8G8B8_SSCALED,
            Self::Sscaled8x4 => vk::Format::R8G8B8A8_SSCALED,
            Self::Sscaled16x1 => vk::Format::R16_SSCALED,
            Self::Sscaled16x2 => vk::Format::R16G16_SSCALED,
            Self::Sscaled16x3 => vk::Format::R16G16B16_SSCALED,
            Self::Sscaled16x4 => vk::Format::R16G16B16A16_SSCALED,
            Self::Sscaled1010102 => vk::Format::A2B10G10R10_SSCALED_PACK32,
            Self::Half1 => vk::Format::R16_SFLOAT,
            Self::Half3 => vk::Format::R16G16B16_SFLOAT,
            Self::Float111110 => vk::Format::B10G11R11_UFLOAT_PACK32,
        }
    }
}

/// Vertex buffer step rate (`VK_VERTEX_INPUT_RATE_VERTEX` vs `VK_VERTEX_INPUT_RATE_INSTANCE`).
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Maxwell3dVertexInputRate {
    #[default]
    Vertex,
    Instance,
}

impl Maxwell3dVertexInputRate {
    const fn to_vk(self) -> vk::VertexInputRate {
        match self {
            Self::Vertex => vk::VertexInputRate::VERTEX,
            Self::Instance => vk::VertexInputRate::INSTANCE,
        }
    }
}

/// Single vertex buffer binding descriptor (`binding`, `stride`, `input_rate`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct Maxwell3dVertexStreamLayout {
    pub binding: u32,
    pub stride: u32,
    pub input_rate: Maxwell3dVertexInputRate,
}

impl Maxwell3dVertexStreamLayout {
    /// Per-vertex stream (`divisor == 0`).
    #[must_use]
    pub const fn vertex(binding: u32, stride: u32) -> Self {
        Self {
            binding,
            stride,
            input_rate: Maxwell3dVertexInputRate::Vertex,
        }
    }

    /// Per-instance stream (`divisor == 1`).
    #[must_use]
    pub const fn instance(binding: u32, stride: u32) -> Self {
        Self {
            binding,
            stride,
            input_rate: Maxwell3dVertexInputRate::Instance,
        }
    }
}

/// Single vertex attribute mapping to `viberden-shader` `ALD` `Generic(location)`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct Maxwell3dVertexAttribute {
    pub location: u32,
    pub binding: u32,
    pub format: Maxwell3dVertexFormat,
    pub offset: u32,
}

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
        Self {
            max_vertex_input_attributes: limits.max_vertex_input_attributes,
            max_vertex_input_bindings: limits.max_vertex_input_bindings,
            max_vertex_input_attribute_offset: limits.max_vertex_input_attribute_offset,
            max_vertex_input_binding_stride: limits.max_vertex_input_binding_stride,
            max_uniform_buffer_range: limits.max_uniform_buffer_range,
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

    /// Converts physical-device SSBO/atomic capabilities into [`ShaderDeviceCaps`] for translation.
    #[must_use]
    pub const fn to_shader_device_caps(&self) -> ShaderDeviceCaps {
        ShaderDeviceCaps {
            supports_float16: false,
            supports_int8: false,
            supports_buffer_device_address: false,
            supports_descriptor_indexing: false,
            supports_mesh_shader: false,
            supports_buffer_f32_atomic_add: self.shader_buffer_f32_atomic_add,
            supports_buffer_i64_atomics: self.shader_buffer_i64_atomics,
            supports_robust_buffer_access2: self.robust_buffer_access2,
            supports_image_cube_array: self.image_cube_array(),
            supports_image_gather_extended: self.shader_image_gather_extended(),
            // Fail-closed per #298 [B1] until multi-viewport / layered rendering is wired in 3D pipelines.
            supports_shader_viewport_index_layer: false,
            supports_storage_image_read_without_format: self.storage_image_read_without_format,
            supports_storage_image_write_without_format: self.storage_image_write_without_format,
            supports_shader_clip_distance: self.shader_clip_distance,
            supports_geometry_shader: self.geometry_shader,
            supports_tessellation_shader: self.tessellation_shader,
            supports_multi_viewport: self.multi_viewport,
            supports_demote_to_helper_invocation: self.shader_demote_to_helper_invocation,
            supports_dual_src_blend: self.dual_src_blend,
            supports_bindless_texture_heap: self.bindless_texture_heap,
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
        let mut props2 = vk::PhysicalDeviceProperties2::default()
            .push_next(&mut subgroup_props)
            .push_next(&mut subgroup_size_ctrl);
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

/// Multi-stream vertex buffer layout (enters [`Maxwell3dPipelineKey`]).
#[derive(Debug, Default, Clone, PartialEq, Eq, Hash)]
pub struct Maxwell3dVertexLayout {
    pub streams: Vec<Maxwell3dVertexStreamLayout>,
    pub attributes: Vec<Maxwell3dVertexAttribute>,
}

impl Maxwell3dVertexLayout {
    /// Convenience constructor for a single-stream (binding 0) vertex layout.
    #[must_use]
    pub fn single_stream(stride: u32, attributes: Vec<Maxwell3dVertexAttribute>) -> Self {
        let streams = if stride == 0 && attributes.is_empty() {
            Vec::new()
        } else {
            vec![Maxwell3dVertexStreamLayout::vertex(0, stride)]
        };
        Self {
            streams,
            attributes,
        }
    }

    /// Validates streams, strides, attribute bounds, and unique binding/location indices.
    pub fn validate(&self) -> Res<()> {
        let mut seen_bindings = HashSet::with_capacity(self.streams.len());
        for stream in &self.streams {
            if !seen_bindings.insert(stream.binding) {
                return Err(E::RecorderStateViolation("duplicate_vertex_stream_binding"));
            }
        }
        let mut seen_locs = HashSet::with_capacity(self.attributes.len());
        for attr in &self.attributes {
            if !seen_locs.insert(attr.location) {
                return Err(E::RecorderStateViolation("duplicate_vertex_attr_location"));
            }
            let stream = self
                .streams
                .iter()
                .find(|s| s.binding == attr.binding)
                .ok_or(E::RecorderStateViolation("vertex_attr_missing_stream"))?;
            if stream.stride == 0 {
                return Err(E::RecorderStateViolation("vertex_layout_zero_stride"));
            }
            let end = attr
                .offset
                .checked_add(attr.format.byte_size())
                .ok_or(E::RecorderStateViolation("vertex_attr_offset_overflow"))?;
            if end > stream.stride {
                return Err(E::RecorderStateViolation("vertex_attr_exceeds_stride"));
            }
        }
        Ok(())
    }

    /// Validates structural invariants and physical-device vertex-input limits before Vulkan calls.
    pub fn validate_against(&self, limits: &Maxwell3dDeviceLimits) -> Res<()> {
        self.validate()?;
        let max_attrs = usize::try_from(limits.max_vertex_input_attributes).unwrap_or(usize::MAX);
        if self.attributes.len() > max_attrs {
            return Err(E::RecorderStateViolation("vertex_attr_count_exceeds_limit"));
        }
        let max_bindings = usize::try_from(limits.max_vertex_input_bindings).unwrap_or(usize::MAX);
        if self.streams.len() > max_bindings {
            return Err(E::RecorderStateViolation(
                "vertex_binding_count_exceeds_limit",
            ));
        }
        for stream in &self.streams {
            if stream.binding >= limits.max_vertex_input_bindings {
                return Err(E::RecorderStateViolation(
                    "vertex_binding_count_exceeds_limit",
                ));
            }
            if stream.stride > limits.max_vertex_input_binding_stride {
                return Err(E::RecorderStateViolation("vertex_stride_exceeds_limit"));
            }
        }
        for attr in &self.attributes {
            if attr.location >= limits.max_vertex_input_attributes {
                return Err(E::RecorderStateViolation(
                    "vertex_attr_location_exceeds_limit",
                ));
            }
            if attr.offset > limits.max_vertex_input_attribute_offset {
                return Err(E::RecorderStateViolation(
                    "vertex_attr_offset_exceeds_limit",
                ));
            }
        }
        Ok(())
    }
}

/// Index buffer element width for [`Maxwell3dVkSession::draw_indexed`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Maxwell3dIndexType {
    U16,
    U32,
}

impl Maxwell3dIndexType {
    #[must_use]
    pub const fn byte_size(self) -> u64 {
        match self {
            Self::U16 => 2,
            Self::U32 => 4,
        }
    }

    const fn to_vk(self) -> vk::IndexType {
        match self {
            Self::U16 => vk::IndexType::UINT16,
            Self::U32 => vk::IndexType::UINT32,
        }
    }
}

/// Viewport state for a Maxwell 3D draw.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Maxwell3dViewport {
    pub x: f32,
    pub y: f32,
    pub width: f32,
    pub height: f32,
    pub min_depth: f32,
    pub max_depth: f32,
}

impl Maxwell3dViewport {
    /// Full-target viewport covering `0..width`, `0..height`, depth `0.0..1.0`.
    pub fn full_target(width: u32, height: u32) -> Res<Self> {
        let to_f = |v: u32| {
            u16::try_from(v)
                .map(f32::from)
                .map_err(|_| E::RecorderStateViolation("viewport_exceeds_u16_max"))
        };
        Ok(Self {
            x: 0.0,
            y: 0.0,
            width: to_f(width)?,
            height: to_f(height)?,
            min_depth: 0.0,
            max_depth: 1.0,
        })
    }

    pub(crate) fn to_vk_against(self, limits: &Maxwell3dDeviceLimits) -> Res<vk::Viewport> {
        let min_b = f64::from(limits.viewport_bounds_range[0]);
        let max_b = f64::from(limits.viewport_bounds_range[1]);
        let x = f64::from(self.x);
        let y = f64::from(self.y);
        let raw_w = f64::from(self.width);
        let raw_h = f64::from(self.height);
        if !(self.min_depth >= 0.0
            && self.min_depth <= 1.0
            && self.max_depth >= 0.0
            && self.max_depth <= 1.0
            && x.is_finite()
            && y.is_finite()
            && raw_w > 0.0
            && raw_h != 0.0
            && raw_w.is_finite()
            && raw_h.is_finite())
        {
            return Err(E::RecorderStateViolation("invalid_viewport"));
        }
        let max_w = f64::from(limits.max_viewport_dimensions[0]);
        let max_h = f64::from(limits.max_viewport_dimensions[1]);
        let w = raw_w.min(max_w);
        let h = if raw_h < 0.0 {
            raw_h.max(-max_h)
        } else {
            raw_h.min(max_h)
        };
        let x_end = x + w;
        let y_end = y + h;
        if !(x >= min_b
            && x_end <= max_b
            && y >= min_b
            && y <= max_b
            && y_end >= min_b
            && y_end <= max_b)
        {
            return Err(E::RecorderStateViolation("invalid_viewport"));
        }
        #[expect(
            clippy::cast_possible_truncation,
            reason = "clamped viewport dimensions are within max_viewport_dimensions (u32) <= f32 range"
        )]
        Ok(vk::Viewport {
            x: self.x,
            y: self.y,
            width: w as f32,
            height: h as f32,
            min_depth: self.min_depth,
            max_depth: self.max_depth,
        })
    }
}

/// Quantizes `VkViewport` depth clamp bounds to exact 24-bit UNORM spacing when emulating
/// `D24_UNORM_S8_UINT` via `D32_SFLOAT_S8_UINT` (`D-Δ14-1`) with `depthClampEnable = true`,
/// keeping post-FS depth clamp (§28.7) bit-exact with quantized depth buffer values.
pub(crate) fn effective_vk_viewport_for_depth_clamp(
    vk_vp: vk::Viewport,
    emulated_d24_via_d32: bool,
    depth_clamp_enable: bool,
) -> vk::Viewport {
    if emulated_d24_via_d32 && depth_clamp_enable {
        vk::Viewport {
            min_depth: z24_to_f32(f32_to_z24(vk_vp.min_depth)),
            max_depth: z24_to_f32(f32_to_z24(vk_vp.max_depth)),
            ..vk_vp
        }
    } else {
        vk_vp
    }
}

/// Scissor rectangle for a Maxwell 3D draw.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct Maxwell3dScissor {
    pub x: i32,
    pub y: i32,
    pub width: u32,
    pub height: u32,
}

impl Maxwell3dScissor {
    /// Full-target scissor covering `(0, 0, width, height)`.
    #[must_use]
    pub const fn full_target(width: u32, height: u32) -> Self {
        Self {
            x: 0,
            y: 0,
            width,
            height,
        }
    }

    fn to_vk(self) -> Res<vk::Rect2D> {
        if self.x < 0 || self.y < 0 {
            return Err(E::RecorderStateViolation("invalid_scissor"));
        }
        let max_i32 = i64::from(i32::MAX);
        let x_end = i64::from(self.x)
            .checked_add(i64::from(self.width))
            .ok_or(E::RecorderStateViolation("invalid_scissor"))?;
        let y_end = i64::from(self.y)
            .checked_add(i64::from(self.height))
            .ok_or(E::RecorderStateViolation("invalid_scissor"))?;
        if x_end > max_i32 || y_end > max_i32 {
            return Err(E::RecorderStateViolation("invalid_scissor"));
        }
        Ok(vk::Rect2D {
            offset: vk::Offset2D {
                x: self.x,
                y: self.y,
            },
            extent: vk::Extent2D {
                width: self.width,
                height: self.height,
            },
        })
    }
}

/// Typed clear color matching the numeric class of a [`MaxwellRtFormat`] target.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Maxwell3dClearColor {
    /// Floating-point, UNORM, SNORM, or sRGB clear color.
    Float([f32; 4]),
    /// Unsigned integer clear color (`*_UINT`).
    Uint([u32; 4]),
    /// Signed integer clear color (`*_SINT`).
    Sint([i32; 4]),
}

/// Maps all 54 [`MaxwellRtFormat`] hardware variants to their exact Vulkan 1.3 [`vk::Format`].
#[must_use]
pub const fn map_rt_format_to_vk(format: MaxwellRtFormat) -> vk::Format {
    match format {
        MaxwellRtFormat::R32G32B32A32Float | MaxwellRtFormat::R32G32B32X32Float => {
            vk::Format::R32G32B32A32_SFLOAT
        }
        MaxwellRtFormat::R32G32B32A32Sint | MaxwellRtFormat::R32G32B32X32Sint => {
            vk::Format::R32G32B32A32_SINT
        }
        MaxwellRtFormat::R32G32B32A32Uint | MaxwellRtFormat::R32G32B32X32Uint => {
            vk::Format::R32G32B32A32_UINT
        }
        MaxwellRtFormat::R16G16B16A16Unorm => vk::Format::R16G16B16A16_UNORM,
        MaxwellRtFormat::R16G16B16A16Snorm => vk::Format::R16G16B16A16_SNORM,
        MaxwellRtFormat::R16G16B16A16Sint => vk::Format::R16G16B16A16_SINT,
        MaxwellRtFormat::R16G16B16A16Uint => vk::Format::R16G16B16A16_UINT,
        MaxwellRtFormat::R16G16B16A16Float | MaxwellRtFormat::R16G16B16X16Float => {
            vk::Format::R16G16B16A16_SFLOAT
        }
        MaxwellRtFormat::R32G32Float => vk::Format::R32G32_SFLOAT,
        MaxwellRtFormat::R32G32Sint => vk::Format::R32G32_SINT,
        MaxwellRtFormat::R32G32Uint => vk::Format::R32G32_UINT,
        MaxwellRtFormat::A8R8G8B8Unorm | MaxwellRtFormat::X8R8G8B8Unorm => {
            vk::Format::B8G8R8A8_UNORM
        }
        MaxwellRtFormat::A8R8G8B8Srgb | MaxwellRtFormat::X8R8G8B8Srgb => vk::Format::B8G8R8A8_SRGB,
        MaxwellRtFormat::A8B8G8R8Unorm | MaxwellRtFormat::X8B8G8R8Unorm => {
            vk::Format::R8G8B8A8_UNORM
        }
        MaxwellRtFormat::A8B8G8R8Srgb | MaxwellRtFormat::X8B8G8R8Srgb => vk::Format::R8G8B8A8_SRGB,
        MaxwellRtFormat::A8B8G8R8Snorm => vk::Format::R8G8B8A8_SNORM,
        MaxwellRtFormat::A8B8G8R8Sint => vk::Format::R8G8B8A8_SINT,
        MaxwellRtFormat::A8B8G8R8Uint => vk::Format::R8G8B8A8_UINT,
        MaxwellRtFormat::A2B10G10R10Unorm => vk::Format::A2B10G10R10_UNORM_PACK32,
        MaxwellRtFormat::A2B10G10R10Uint => vk::Format::A2B10G10R10_UINT_PACK32,
        MaxwellRtFormat::A2R10G10B10Unorm => vk::Format::A2R10G10B10_UNORM_PACK32,
        MaxwellRtFormat::B10G11R11Float => vk::Format::B10G11R11_UFLOAT_PACK32,
        MaxwellRtFormat::R16G16Unorm => vk::Format::R16G16_UNORM,
        MaxwellRtFormat::R16G16Snorm => vk::Format::R16G16_SNORM,
        MaxwellRtFormat::R16G16Sint => vk::Format::R16G16_SINT,
        MaxwellRtFormat::R16G16Uint => vk::Format::R16G16_UINT,
        MaxwellRtFormat::R16G16Float => vk::Format::R16G16_SFLOAT,
        MaxwellRtFormat::R32Sint => vk::Format::R32_SINT,
        MaxwellRtFormat::R32Uint => vk::Format::R32_UINT,
        MaxwellRtFormat::R32Float => vk::Format::R32_SFLOAT,
        MaxwellRtFormat::R5G6B5Unorm => vk::Format::R5G6B5_UNORM_PACK16,
        MaxwellRtFormat::A1R5G5B5Unorm | MaxwellRtFormat::X1R5G5B5Unorm => {
            vk::Format::A1R5G5B5_UNORM_PACK16
        }
        MaxwellRtFormat::R8G8Unorm => vk::Format::R8G8_UNORM,
        MaxwellRtFormat::R8G8Snorm => vk::Format::R8G8_SNORM,
        MaxwellRtFormat::R8G8Sint => vk::Format::R8G8_SINT,
        MaxwellRtFormat::R8G8Uint => vk::Format::R8G8_UINT,
        MaxwellRtFormat::R16Unorm => vk::Format::R16_UNORM,
        MaxwellRtFormat::R16Snorm => vk::Format::R16_SNORM,
        MaxwellRtFormat::R16Sint => vk::Format::R16_SINT,
        MaxwellRtFormat::R16Uint => vk::Format::R16_UINT,
        MaxwellRtFormat::R16Float => vk::Format::R16_SFLOAT,
        MaxwellRtFormat::R8Unorm => vk::Format::R8_UNORM,
        MaxwellRtFormat::R8Snorm => vk::Format::R8_SNORM,
        MaxwellRtFormat::R8Sint => vk::Format::R8_SINT,
        MaxwellRtFormat::R8Uint => vk::Format::R8_UINT,
    }
}

/// Explicit reason why a guest Maxwell format from `viberden-hw-spec` has no host Vulkan mapping yet.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum UnsupportedHostFormatReason {
    /// Guest Zeta format (`Z16Unorm`, `X8Z24Unorm`, `V8Z24Unorm`) lacks host pack/unpack support.
    ZetaFormatNotImplemented,
    /// Guest TIC texture format, component type, or sRGB mode is not yet supported by the 2D uploader.
    TicFormatNotImplemented,
}

/// Maps a guest [`MaxwellZetaFormat`] from `viberden-hw-spec` to its host [`MaxwellDepthFormat`],
/// or returns an explicit [`UnsupportedHostFormatReason`].
pub const fn map_zeta_format_to_host_depth(
    format: MaxwellZetaFormat,
) -> Result<MaxwellDepthFormat, UnsupportedHostFormatReason> {
    match format {
        MaxwellZetaFormat::Z24UnormS8Uint
        | MaxwellZetaFormat::S8Z24Unorm
        | MaxwellZetaFormat::X8Z24Unorm
        | MaxwellZetaFormat::V8Z24Unorm => Ok(MaxwellDepthFormat::D24UnormS8Uint),
        // `f32` holds every 16-bit depth value, so one host format serves both.
        MaxwellZetaFormat::Z32Float
        | MaxwellZetaFormat::Z16Unorm
        | MaxwellZetaFormat::S8Uint
        | MaxwellZetaFormat::Z32FloatX24S8Uint => Ok(MaxwellDepthFormat::D32SfloatS8Uint),
    }
}

/// Maps a guest Maxwell TIC [`TextureFormat`] + component types + sRGB flag to its host
/// [`vk::Format`], or returns an explicit [`UnsupportedHostFormatReason`].
#[expect(
    clippy::too_many_lines,
    reason = "single exhaustive const format lookup table covering Tegra Maxwell/Ampere TIC formats"
)]
pub const fn map_tic_format_to_vk(
    format: TextureFormat,
    component_types: [ComponentType; 4],
    srgb: bool,
) -> Result<vk::Format, UnsupportedHostFormatReason> {
    let [c0, c1, c2, c3] = component_types;
    let uniform_ct = matches!(
        (c0, c1, c2, c3),
        (
            ComponentType::Unorm,
            ComponentType::Unorm,
            ComponentType::Unorm,
            ComponentType::Unorm,
        ) | (
            ComponentType::Snorm,
            ComponentType::Snorm,
            ComponentType::Snorm,
            ComponentType::Snorm,
        ) | (
            ComponentType::Uint,
            ComponentType::Uint,
            ComponentType::Uint,
            ComponentType::Uint,
        ) | (
            ComponentType::Sint,
            ComponentType::Sint,
            ComponentType::Sint,
            ComponentType::Sint,
        ) | (
            ComponentType::Float,
            ComponentType::Float,
            ComponentType::Float,
            ComponentType::Float,
        )
    );
    // Standard Tegra Maxwell/Ampere TIC formats mapped to Vulkan 1.3 baseline-guaranteed formats.
    // Integer TIC formats (`UINT`/`SINT`) propagate via `uint_tex_mask`/`sint_tex_mask` so SPIR-V
    // `OpTypeImage` matches the host image view type. Packed depth-stencil formats convert their
    // depth channel to `D32_SFLOAT` on CPU upload for NVIDIA+AMD parity.
    match format.raw() {
        0x07 | 0x08 if uniform_ct => match (c0, srgb) {
            // X8B8G8R8 / A8B8G8R8
            (ComponentType::Unorm, true) => Ok(vk::Format::R8G8B8A8_SRGB),
            (ComponentType::Unorm, false) => Ok(vk::Format::R8G8B8A8_UNORM),
            (ComponentType::Snorm, false) => Ok(vk::Format::R8G8B8A8_SNORM),
            (ComponentType::Uint, false) => Ok(vk::Format::R8G8B8A8_UINT),
            (ComponentType::Sint, false) => Ok(vk::Format::R8G8B8A8_SINT),
            _ => Err(UnsupportedHostFormatReason::TicFormatNotImplemented),
        },
        0x1D if uniform_ct && !srgb => match c0 {
            // R8
            ComponentType::Unorm => Ok(vk::Format::R8_UNORM),
            ComponentType::Snorm => Ok(vk::Format::R8_SNORM),
            ComponentType::Uint => Ok(vk::Format::R8_UINT),
            ComponentType::Sint => Ok(vk::Format::R8_SINT),
            _ => Err(UnsupportedHostFormatReason::TicFormatNotImplemented),
        },
        0x18 if uniform_ct && !srgb => match c0 {
            // G8R8
            ComponentType::Unorm => Ok(vk::Format::R8G8_UNORM),
            ComponentType::Snorm => Ok(vk::Format::R8G8_SNORM),
            ComponentType::Uint => Ok(vk::Format::R8G8_UINT),
            ComponentType::Sint => Ok(vk::Format::R8G8_SINT),
            _ => Err(UnsupportedHostFormatReason::TicFormatNotImplemented),
        },
        // B5G6R5 (Maxwell LSB=R[4:0], G[10:5], MSB=B[15:11] == VK_FORMAT_B5G6R5_UNORM_PACK16).
        0x15 if uniform_ct && matches!(c0, ComponentType::Unorm) && !srgb => {
            Ok(vk::Format::B5G6R5_UNORM_PACK16)
        }
        0x1B if uniform_ct && !srgb => match c0 {
            // R16
            ComponentType::Unorm => Ok(vk::Format::R16_UNORM),
            ComponentType::Snorm => Ok(vk::Format::R16_SNORM),
            ComponentType::Uint => Ok(vk::Format::R16_UINT),
            ComponentType::Sint => Ok(vk::Format::R16_SINT),
            ComponentType::Float => Ok(vk::Format::R16_SFLOAT),
            _ => Err(UnsupportedHostFormatReason::TicFormatNotImplemented),
        },
        0x0C if uniform_ct && !srgb => match c0 {
            // R16G16
            ComponentType::Unorm => Ok(vk::Format::R16G16_UNORM),
            ComponentType::Snorm => Ok(vk::Format::R16G16_SNORM),
            ComponentType::Uint => Ok(vk::Format::R16G16_UINT),
            ComponentType::Sint => Ok(vk::Format::R16G16_SINT),
            ComponentType::Float => Ok(vk::Format::R16G16_SFLOAT),
            _ => Err(UnsupportedHostFormatReason::TicFormatNotImplemented),
        },
        0x03 if uniform_ct && !srgb => match c0 {
            // R16G16B16A16
            ComponentType::Unorm => Ok(vk::Format::R16G16B16A16_UNORM),
            ComponentType::Snorm => Ok(vk::Format::R16G16B16A16_SNORM),
            ComponentType::Uint => Ok(vk::Format::R16G16B16A16_UINT),
            ComponentType::Sint => Ok(vk::Format::R16G16B16A16_SINT),
            ComponentType::Float => Ok(vk::Format::R16G16B16A16_SFLOAT),
            _ => Err(UnsupportedHostFormatReason::TicFormatNotImplemented),
        },
        0x0F if uniform_ct && !srgb => match c0 {
            // R32
            ComponentType::Float => Ok(vk::Format::R32_SFLOAT),
            ComponentType::Uint => Ok(vk::Format::R32_UINT),
            ComponentType::Sint => Ok(vk::Format::R32_SINT),
            _ => Err(UnsupportedHostFormatReason::TicFormatNotImplemented),
        },
        0x04 if uniform_ct && !srgb => match c0 {
            // R32G32
            ComponentType::Float => Ok(vk::Format::R32G32_SFLOAT),
            ComponentType::Uint => Ok(vk::Format::R32G32_UINT),
            ComponentType::Sint => Ok(vk::Format::R32G32_SINT),
            _ => Err(UnsupportedHostFormatReason::TicFormatNotImplemented),
        },
        0x01 if uniform_ct && !srgb => match c0 {
            // R32G32B32A32
            ComponentType::Float => Ok(vk::Format::R32G32B32A32_SFLOAT),
            ComponentType::Uint => Ok(vk::Format::R32G32B32A32_UINT),
            ComponentType::Sint => Ok(vk::Format::R32G32B32A32_SINT),
            _ => Err(UnsupportedHostFormatReason::TicFormatNotImplemented),
        },
        0x09 if uniform_ct && !srgb => match c0 {
            // A2B10G10R10
            ComponentType::Unorm => Ok(vk::Format::A2B10G10R10_UNORM_PACK32),
            ComponentType::Uint => Ok(vk::Format::A2B10G10R10_UINT_PACK32),
            _ => Err(UnsupportedHostFormatReason::TicFormatNotImplemented),
        },
        0x21 if uniform_ct && matches!(c0, ComponentType::Float) && !srgb => {
            Ok(vk::Format::B10G11R11_UFLOAT_PACK32)
        }
        0x20 if uniform_ct && matches!(c0, ComponentType::Float) && !srgb => {
            Ok(vk::Format::E5B9G9R9_UFLOAT_PACK32)
        }
        // Native depth formats (Vibeden format_lookup_table.cpp:154-182):
        0x2F if !srgb
            && matches!(
                (c0, c1, c2, c3),
                (
                    ComponentType::Float,
                    ComponentType::Float,
                    ComponentType::Float,
                    ComponentType::Float,
                ) | (
                    ComponentType::Float,
                    ComponentType::Uint,
                    ComponentType::Uint,
                    ComponentType::Uint,
                )
            ) =>
        {
            Ok(vk::Format::D32_SFLOAT)
        }
        // Depth with stencil (`Z24S8` 0x29 / `G24R8` 0x0E): depth in bits [31:8], converted to f32.
        0x0E | 0x29
            if !srgb
                && matches!(
                    (c0, c1),
                    (
                        ComponentType::Uint | ComponentType::Unorm,
                        ComponentType::Unorm
                    )
                ) =>
        {
            Ok(vk::Format::D32_SFLOAT)
        }
        // Switch 2 shadow depth X8Z24 (TIC format 42 / 0x2A, Vibeden commit 040a1788):
        // bits [23:0] hold UNORM24 depth (same bit layout as S8Z24), converted to D32_SFLOAT on
        // CPU upload so both NVIDIA and AMD remain valid without native D24 support.
        0x2A if !srgb
            && matches!(
                (c0, c1, c2, c3),
                (
                    ComponentType::Unorm,
                    ComponentType::Unorm | ComponentType::Uint,
                    ComponentType::Unorm,
                    ComponentType::Unorm,
                ) | (
                    ComponentType::Unorm,
                    ComponentType::Uint,
                    ComponentType::Uint,
                    ComponentType::Uint,
                )
            ) =>
        {
            Ok(vk::Format::D32_SFLOAT)
        }
        // Depth with stencil (`S8Z24` 0x2B / `G8R24` 0x0D): depth in bits [23:0], converted to f32.
        0x0D | 0x2B
            if !srgb
                && matches!(
                    (c0, c1),
                    (
                        ComponentType::Unorm,
                        ComponentType::Uint | ComponentType::Unorm
                    )
                ) =>
        {
            Ok(vk::Format::D32_SFLOAT)
        }
        // 64-bit depth+stencil (`Z32_X24S8` 0x30 / `R32B24G8` 0x05): f32 depth in bytes [0..4].
        0x05 | 0x30
            if !srgb
                && matches!(
                    (c0, c1),
                    (
                        ComponentType::Float,
                        ComponentType::Uint | ComponentType::Unorm | ComponentType::Float,
                    )
                ) =>
        {
            Ok(vk::Format::D32_SFLOAT)
        }
        0x3A if !srgb
            && matches!(
                (c0, c1, c2, c3),
                (
                    ComponentType::Unorm,
                    ComponentType::Unorm,
                    ComponentType::Unorm,
                    ComponentType::Unorm,
                ) | (
                    ComponentType::Unorm,
                    ComponentType::Uint,
                    ComponentType::Uint,
                    ComponentType::Uint,
                )
            ) =>
        {
            Ok(vk::Format::D16_UNORM)
        }
        // BC1-BC7 block-compressed and ASTC 2D LDR formats.
        0x10 | 0x11 | 0x17 | 0x24..=0x28 | 0x40..=0x42 | 0x44..=0x46 | 0x50..=0x57 => {
            map_tic_compressed_format_to_vk(format.raw(), c0, uniform_ct, srgb)
        }
        _ => Err(UnsupportedHostFormatReason::TicFormatNotImplemented),
    }
}

const fn map_tic_compressed_format_to_vk(
    raw: u8,
    c0: ComponentType,
    uniform_ct: bool,
    srgb: bool,
) -> Result<vk::Format, UnsupportedHostFormatReason> {
    if !uniform_ct {
        return Err(UnsupportedHostFormatReason::TicFormatNotImplemented);
    }
    match raw {
        0x24 if matches!(c0, ComponentType::Unorm) => Ok(if srgb {
            vk::Format::BC1_RGBA_SRGB_BLOCK
        } else {
            vk::Format::BC1_RGBA_UNORM_BLOCK
        }),
        0x25 if matches!(c0, ComponentType::Unorm) => Ok(if srgb {
            vk::Format::BC2_SRGB_BLOCK
        } else {
            vk::Format::BC2_UNORM_BLOCK
        }),
        0x26 if matches!(c0, ComponentType::Unorm) => Ok(if srgb {
            vk::Format::BC3_SRGB_BLOCK
        } else {
            vk::Format::BC3_UNORM_BLOCK
        }),
        0x27 if !srgb => match c0 {
            ComponentType::Unorm => Ok(vk::Format::BC4_UNORM_BLOCK),
            ComponentType::Snorm => Ok(vk::Format::BC4_SNORM_BLOCK),
            _ => Err(UnsupportedHostFormatReason::TicFormatNotImplemented),
        },
        0x28 if !srgb => match c0 {
            ComponentType::Unorm => Ok(vk::Format::BC5_UNORM_BLOCK),
            ComponentType::Snorm => Ok(vk::Format::BC5_SNORM_BLOCK),
            _ => Err(UnsupportedHostFormatReason::TicFormatNotImplemented),
        },
        0x10 if matches!(c0, ComponentType::Float) && !srgb => Ok(vk::Format::BC6H_SFLOAT_BLOCK),
        0x11 if matches!(c0, ComponentType::Float) && !srgb => Ok(vk::Format::BC6H_UFLOAT_BLOCK),
        0x17 if matches!(c0, ComponentType::Unorm) => Ok(if srgb {
            vk::Format::BC7_SRGB_BLOCK
        } else {
            vk::Format::BC7_UNORM_BLOCK
        }),
        0x40..=0x42 | 0x44..=0x46 | 0x50..=0x57 if matches!(c0, ComponentType::Unorm) => {
            Ok(if srgb {
                vk::Format::R8G8B8A8_SRGB
            } else {
                vk::Format::R8G8B8A8_UNORM
            })
        }
        _ => Err(UnsupportedHostFormatReason::TicFormatNotImplemented),
    }
}

/// Returns `true` for the 14 standard Maxwell ASTC 2D TIC formats (`0x40..0x46`, `0x50..0x57`).
#[must_use]
pub const fn is_astc_2d_tic_format(format: TextureFormat) -> bool {
    matches!(format.raw(), 0x40..=0x42 | 0x44..=0x46 | 0x50..=0x57)
}

/// Returns `true` for BC1–BC7 block-compressed [`vk::Format`]s (gated by `textureCompressionBC`).
#[must_use]
pub const fn is_bc_vk_format(format: vk::Format) -> bool {
    matches!(
        format,
        vk::Format::BC1_RGBA_UNORM_BLOCK
            | vk::Format::BC1_RGBA_SRGB_BLOCK
            | vk::Format::BC2_UNORM_BLOCK
            | vk::Format::BC2_SRGB_BLOCK
            | vk::Format::BC3_UNORM_BLOCK
            | vk::Format::BC3_SRGB_BLOCK
            | vk::Format::BC4_UNORM_BLOCK
            | vk::Format::BC4_SNORM_BLOCK
            | vk::Format::BC5_UNORM_BLOCK
            | vk::Format::BC5_SNORM_BLOCK
            | vk::Format::BC6H_UFLOAT_BLOCK
            | vk::Format::BC6H_SFLOAT_BLOCK
            | vk::Format::BC7_UNORM_BLOCK
            | vk::Format::BC7_SRGB_BLOCK
    )
}

/// Returns the Vulkan image aspect mask for sampling a Maxwell TIC [`TextureFormat`].
#[must_use]
pub const fn tic_format_aspect(format: TextureFormat) -> vk::ImageAspectFlags {
    match format.raw() {
        0x05 | 0x0D | 0x0E | 0x29 | 0x2A | 0x2B | 0x2F | 0x30 | 0x3A => vk::ImageAspectFlags::DEPTH,
        _ => vk::ImageAspectFlags::COLOR,
    }
}

/// Returns the SPIR-V fragment color output type matching `format`.
#[must_use]
pub const fn color_output_type_for_rt(format: MaxwellRtFormat) -> ColorOutputType {
    match format.numeric() {
        RenderTargetNumericClass::Uint => ColorOutputType::Uint,
        RenderTargetNumericClass::Sint => ColorOutputType::Sint,
        RenderTargetNumericClass::Float
        | RenderTargetNumericClass::Unorm
        | RenderTargetNumericClass::Snorm
        | RenderTargetNumericClass::Srgb => ColorOutputType::Float,
    }
}

/// Converts a legacy [`PixelFormat`] (`Rgba8Unorm`/`Bgra8Unorm`) into [`MaxwellRtFormat`].
pub const fn pixel_format_to_maxwell_rt(format: PixelFormat) -> Res<MaxwellRtFormat> {
    match format {
        PixelFormat::Rgba8Unorm => Ok(MaxwellRtFormat::A8B8G8R8Unorm),
        PixelFormat::Bgra8Unorm => Ok(MaxwellRtFormat::A8R8G8B8Unorm),
        _ => Err(E::UnsupportedSwapchainFormat(format)),
    }
}

/// Borrowed Tessellation Control (TCS) + Tessellation Evaluation (TES) shader bytecodes.
#[derive(Debug, Clone, Copy)]
pub struct Maxwell3dTessellationStages<'a> {
    pub tcs_bytecode: &'a [u8],
    pub tes_bytecode: &'a [u8],
}

/// Content-addressed pipeline cache key.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct Maxwell3dPipelineKey {
    pub binding_plan_version: u32,
    pub isa: ShaderIsa,
    pub vs_cache_key: ShaderCacheKey,
    pub tcs_cache_key: Option<ShaderCacheKey>,
    pub tes_cache_key: Option<ShaderCacheKey>,
    pub gs_cache_key: Option<ShaderCacheKey>,
    pub fs_cache_key: ShaderCacheKey,
    pub target_formats: Vec<MaxwellRtFormat>,
    pub depth_format: MaxwellDepthFormat,
    /// `true` when `depth_format == D24UnormS8Uint` is emulated on `VK_FORMAT_D32_SFLOAT_S8_UINT`.
    pub depth_emulated_via_d32: bool,
    pub topology: Maxwell3dTopology,
    pub vertex_layout: Maxwell3dVertexLayout,
    pub depth_state: DepthState,
    pub stencil_state: StencilState,
    pub blend_states: Vec<BlendState>,
    pub rasterizer_state: RasterizerState,
    pub sample_count: Maxwell3dSampleCount,
}

/// Owned compilation request suitable for synchronous or background pipeline compilation.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PipelineCompileRequest {
    pub vs_bytecode: Vec<u8>,
    pub gs_bytecode: Option<Vec<u8>>,
    pub fs_bytecode: Vec<u8>,
    pub target_format: MaxwellRtFormat,
    pub depth_format: MaxwellDepthFormat,
    pub topology: Maxwell3dTopology,
    pub vertex_layout: Maxwell3dVertexLayout,
    pub depth_state: DepthState,
    pub stencil_state: StencilState,
    pub blend_state: BlendState,
    pub rasterizer_state: RasterizerState,
}

/// Shared-backing SSBO group coalescing overlapping intra-class GPU VA bindings into a single
/// `vk::Buffer` so coherent reads/writes/atomics share identical device memory (`#286(a)`).
#[derive(Debug, Clone, Copy)]
pub struct Maxwell3dSharedSsboGroup<'a> {
    /// Representative descriptor binding used as the key in returned `ssbo_readbacks`.
    pub readback_binding: u32,
    /// Whether any member binding in this coalesced group is writable.
    pub writable: bool,
    /// Initial coalesced byte contents of the shared `vk::Buffer`.
    pub bytes: &'a [u8],
    /// Member bindings `(stage, descriptor_binding, byte_offset, byte_range)` mapped into `bytes`.
    pub members: &'a [(ShaderStage, u32, u64, u64)],
}

/// Physical-device identity header embedded in persisted disk `VkPipelineCache` blobs.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PipelineCacheIdentity {
    pub vendor_id: u32,
    pub device_id: u32,
    pub pipeline_cache_uuid: [u8; 16],
}

impl PipelineCacheIdentity {
    /// Queries the physical-device identity (`vendor_id`, `device_id`, `pipeline_cache_uuid`)
    /// from an active [`VkHeadlessContext`] for validating persisted disk `VkPipelineCache` blobs.
    pub fn from_context(ctx: &VkHeadlessContext) -> Res<Self> {
        let (h, _) = dev_handles(ctx)?;
        // SAFETY: `h.instance` and `h.physical_device` are live Vulkan handles.
        let props = unsafe { h.instance.get_physical_device_properties(h.physical_device) };
        Ok(Self {
            vendor_id: props.vendor_id,
            device_id: props.device_id,
            pipeline_cache_uuid: props.pipeline_cache_uuid,
        })
    }
}

const PIPELINE_CACHE_DISK_MAGIC: [u8; 8] = *b"VBPCA001";
const PIPELINE_CACHE_DISK_HEADER_LEN: usize = 48;
/// Maximum persisted `VkPipelineCache` driver payload size accepted from disk (`64 MiB`, `#322 [B2]`).
pub const MAX_PIPELINE_CACHE_BYTES: usize = 64 * 1024 * 1024;

/// Deterministic 64-bit FNV-1a content hash used for disk cache checksums and GPU decode caches.
#[must_use]
pub(crate) fn fnv1a_64(bytes: &[u8]) -> u64 {
    let mut hash: u64 = 0xcbf2_9ce4_8422_2325;
    for &b in bytes {
        hash ^= u64::from(b);
        hash = hash.wrapping_mul(0x0000_0100_0000_01b3);
    }
    hash
}

/// Single-pass 128-bit (dual independent 64-bit) FNV-1a content hash for texture cache validation.
#[must_use]
pub(crate) fn fnv1a_128_fast(bytes: &[u8]) -> (u64, u64) {
    let mut h1: u64 = 0xcbf2_9ce4_8422_2325;
    let mut h2: u64 = 0x517c_c1b7_2722_0a95;
    let (chunks, rem) = bytes.as_chunks::<8>();
    for &chunk in chunks {
        let word = u64::from_le_bytes(chunk);
        h1 ^= word;
        h1 = h1.wrapping_mul(0x0000_0100_0000_01b3);
        h2 ^= word.rotate_left(17);
        h2 = h2.wrapping_mul(0x2545_f491_4f6c_dd1d);
    }
    for &b in rem {
        let byte = u64::from(b);
        h1 ^= byte;
        h1 = h1.wrapping_mul(0x0000_0100_0000_01b3);
        h2 ^= byte;
        h2 = h2.wrapping_mul(0x2545_f491_4f6c_dd1d);
    }
    (h1, h2)
}

/// Serializes a driver `VkPipelineCache` blob with magic, device identity, length, and 64-bit
/// integrity checksum for safe on-disk persistence.
#[must_use]
pub fn encode_pipeline_cache_blob(identity: &PipelineCacheIdentity, driver_blob: &[u8]) -> Vec<u8> {
    let payload_len = u64::try_from(driver_blob.len()).unwrap_or(u64::MAX);
    let checksum = fnv1a_64(driver_blob);
    let mut out =
        Vec::with_capacity(PIPELINE_CACHE_DISK_HEADER_LEN.saturating_add(driver_blob.len()));
    out.extend_from_slice(&PIPELINE_CACHE_DISK_MAGIC);
    out.extend_from_slice(&identity.vendor_id.to_le_bytes());
    out.extend_from_slice(&identity.device_id.to_le_bytes());
    out.extend_from_slice(&identity.pipeline_cache_uuid);
    out.extend_from_slice(&payload_len.to_le_bytes());
    out.extend_from_slice(&checksum.to_le_bytes());
    out.extend_from_slice(driver_blob);
    out
}

/// Validates a persisted disk `VkPipelineCache` blob against `expected` device identity and
/// integrity checksum, failing closed on any truncation, magic/UUID mismatch, or corruption.
pub fn decode_pipeline_cache_blob<'a>(
    expected: &PipelineCacheIdentity,
    file_bytes: &'a [u8],
) -> Result<&'a [u8], &'static str> {
    let header = file_bytes
        .get(0..PIPELINE_CACHE_DISK_HEADER_LEN)
        .ok_or("pipeline_cache_truncated_header")?;
    if header.get(0..8) != Some(&PIPELINE_CACHE_DISK_MAGIC[..]) {
        return Err("pipeline_cache_bad_magic");
    }
    let read_u32 = |off: usize| -> Result<u32, &'static str> {
        let bytes: [u8; 4] = header
            .get(off..off.saturating_add(4))
            .and_then(|s| s.try_into().ok())
            .ok_or("pipeline_cache_truncated_header")?;
        Ok(u32::from_le_bytes(bytes))
    };
    let read_u64 = |off: usize| -> Result<u64, &'static str> {
        let bytes: [u8; 8] = header
            .get(off..off.saturating_add(8))
            .and_then(|s| s.try_into().ok())
            .ok_or("pipeline_cache_truncated_header")?;
        Ok(u64::from_le_bytes(bytes))
    };
    let vendor_id = read_u32(8)?;
    let device_id = read_u32(12)?;
    let uuid: [u8; 16] = header
        .get(16..32)
        .and_then(|s| s.try_into().ok())
        .ok_or("pipeline_cache_truncated_header")?;
    if vendor_id != expected.vendor_id
        || device_id != expected.device_id
        || uuid != expected.pipeline_cache_uuid
    {
        return Err("pipeline_cache_device_identity_mismatch");
    }
    let payload_len = read_u64(32)?;
    if payload_len > u64::try_from(MAX_PIPELINE_CACHE_BYTES).unwrap_or(u64::MAX) {
        return Err("pipeline_cache_exceeds_max_size");
    }
    let expected_hash = read_u64(40)?;
    let payload = file_bytes
        .get(PIPELINE_CACHE_DISK_HEADER_LEN..)
        .ok_or("pipeline_cache_truncated_header")?;
    if u64::try_from(payload.len()).ok() != Some(payload_len) {
        return Err("pipeline_cache_length_mismatch");
    }
    if fnv1a_64(payload) != expected_hash {
        return Err("pipeline_cache_checksum_mismatch");
    }
    Ok(payload)
}

fn is_symlink_or_reparse_point(path: &std::path::Path) -> Result<bool, std::io::Error> {
    let meta = std::fs::symlink_metadata(path)?;
    if meta.file_type().is_symlink() {
        return Ok(true);
    }
    #[cfg(windows)]
    {
        use std::os::windows::fs::MetadataExt as _;
        const FILE_ATTRIBUTE_REPARSE_POINT: u32 = 0x0400;
        if (meta.file_attributes() & FILE_ATTRIBUTE_REPARSE_POINT) != 0 {
            return Ok(true);
        }
    }
    Ok(false)
}

fn reject_reparse_or_symlink_entry(path: &std::path::Path) -> Result<(), String> {
    match is_symlink_or_reparse_point(path) {
        Ok(true) => Err(String::from("pipeline_cache_reparse_or_symlink_rejected")),
        Ok(false) => Ok(()),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(()),
        Err(e) => Err(format!("pipeline_cache_metadata_error: {e}")),
    }
}

fn reject_reparse_or_symlink_path_and_parent(path: &std::path::Path) -> Result<(), String> {
    reject_reparse_or_symlink_entry(path)?;
    if let Some(parent) = path.parent()
        && !parent.as_os_str().is_empty()
    {
        reject_reparse_or_symlink_entry(parent)?;
    }
    Ok(())
}

/// Atomically writes a validated `VkPipelineCache` blob to `path` (via unique sibling `.tmp` + rename).
pub fn save_pipeline_cache_to_disk(
    path: &std::path::Path,
    identity: &PipelineCacheIdentity,
    driver_blob: &[u8],
) -> Res<()> {
    save_pipeline_cache_to_disk_with_limit(path, identity, driver_blob, MAX_PIPELINE_CACHE_BYTES)
}

fn save_pipeline_cache_to_disk_with_limit(
    path: &std::path::Path,
    identity: &PipelineCacheIdentity,
    driver_blob: &[u8],
    max_payload_bytes: usize,
) -> Res<()> {
    static TMP_NONCE: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    if driver_blob.len() > max_payload_bytes {
        return Err(E::ReadbackError(String::from(
            "pipeline_cache_exceeds_max_size",
        )));
    }
    reject_reparse_or_symlink_path_and_parent(path).map_err(E::ReadbackError)?;
    if let Some(parent) = path.parent()
        && !parent.as_os_str().is_empty()
    {
        std::fs::create_dir_all(parent)
            .map_err(|e| E::ReadbackError(format!("pipeline cache mkdir failed: {e}")))?;
    }
    let encoded = encode_pipeline_cache_blob(identity, driver_blob);
    let nonce = TMP_NONCE.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    let tmp_name = format!(
        "{}.{}.{nonce}.vbpca.tmp",
        path.file_name()
            .and_then(|s| s.to_str())
            .unwrap_or("pcache"),
        std::process::id()
    );
    let tmp_path = path.with_file_name(tmp_name);
    std::fs::write(&tmp_path, &encoded)
        .map_err(|e| E::ReadbackError(format!("pipeline cache write failed: {e}")))?;
    std::fs::rename(&tmp_path, path).map_err(|e| {
        let _ = std::fs::remove_file(&tmp_path);
        E::ReadbackError(format!("pipeline cache rename failed: {e}"))
    })
}

/// Loads and validates a persisted `VkPipelineCache` blob from `path` with a bounded read cap
/// (`MAX_PIPELINE_CACHE_BYTES + PIPELINE_CACHE_DISK_HEADER_LEN`, `#322 [B2]`).
/// Returns `(Some(driver_blob), None)` on valid hit, `(None, None)` when absent, or
/// `(None, Some(diagnostic))` on oversize/corruption/device mismatch so callers rebuild cleanly.
#[must_use]
pub fn load_pipeline_cache_from_disk(
    path: &std::path::Path,
    expected: &PipelineCacheIdentity,
) -> (Option<Vec<u8>>, Option<String>) {
    load_pipeline_cache_from_disk_with_limit(path, expected, MAX_PIPELINE_CACHE_BYTES)
}

fn load_pipeline_cache_from_disk_with_limit(
    path: &std::path::Path,
    expected: &PipelineCacheIdentity,
    max_payload_bytes: usize,
) -> (Option<Vec<u8>>, Option<String>) {
    use std::io::Read as _;

    if let Err(reason) = reject_reparse_or_symlink_path_and_parent(path) {
        return (
            None,
            Some(format!(
                "[VkPipelineCache] rebuild clean: rejected {} ({reason})",
                path.display()
            )),
        );
    }
    let file = match std::fs::File::open(path) {
        Ok(f) => f,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return (None, None),
        Err(e) => {
            return (
                None,
                Some(format!(
                    "[VkPipelineCache] rebuild clean: read error at {}: {e}",
                    path.display()
                )),
            );
        }
    };
    let max_file_bytes = max_payload_bytes.saturating_add(PIPELINE_CACHE_DISK_HEADER_LEN);
    let read_cap = u64::try_from(max_file_bytes.saturating_add(1)).unwrap_or(u64::MAX);
    let mut raw = Vec::new();
    if let Err(e) = file.take(read_cap).read_to_end(&mut raw) {
        return (
            None,
            Some(format!(
                "[VkPipelineCache] rebuild clean: read error at {}: {e}",
                path.display()
            )),
        );
    }
    if raw.len() > max_file_bytes {
        return (
            None,
            Some(format!(
                "[VkPipelineCache] rebuild clean: rejected {} (pipeline_cache_exceeds_max_size)",
                path.display()
            )),
        );
    }
    match decode_pipeline_cache_blob(expected, &raw) {
        Ok(payload) => (Some(payload.to_vec()), None),
        Err(reason) => (
            None,
            Some(format!(
                "[VkPipelineCache] rebuild clean: rejected {} ({reason})",
                path.display()
            )),
        ),
    }
}

/// Borrowed draw descriptor for `draw_arrays` and `draw_indexed`.
#[derive(Debug, Clone, Copy)]
pub struct Maxwell3dDrawDesc<'a> {
    pub vs_bytecode: &'a [u8],
    pub gs_bytecode: Option<&'a [u8]>,
    pub fs_bytecode: &'a [u8],
    pub topology: Maxwell3dTopology,
    pub vertex_layout: &'a Maxwell3dVertexLayout,
    pub vertex_buffers: &'a [(u32, &'a [u8])],
    pub cbufs: &'a [(ShaderStage, u32, &'a [u8])],
    pub viewport: Maxwell3dViewport,
    pub scissor: Maxwell3dScissor,
    pub depth_state: DepthState,
    pub stencil_state: StencilState,
    pub blend_state: BlendState,
    pub rasterizer_state: RasterizerState,
}

/// Configuration for creating a [`Maxwell3dVkSession`].
#[derive(Debug, Clone)]
pub struct Maxwell3dSessionConfig {
    pub width: u32,
    pub height: u32,
    pub format: PixelFormat,
    pub rt_format: Option<MaxwellRtFormat>,
    pub depth_format: MaxwellDepthFormat,
    pub depth_d24_early_z: DepthD24EarlyZMode,
    pub sample_count: Maxwell3dSampleCount,
    /// Internal rendering resolution scale (`0.5x`..`4x`; default [`ResolutionScale::Native`]).
    pub resolution_scale: ResolutionScale,
    pub translate_config: TranslateConfig,
    pub async_compile: AsyncPipelineCompileMode,
    pub worker_threads: usize,
    pub max_prefetch_queue_depth: usize,
    pub max_compiled_pipelines: usize,
    pub initial_pipeline_cache: Option<Vec<u8>>,
    pub residency_mode: GpuResidencyMode,
}

impl Maxwell3dSessionConfig {
    /// Builds a session config from an immutable [`PolicySet`] snapshot.
    #[must_use]
    pub fn from_policy_set(
        width: u32,
        height: u32,
        format: PixelFormat,
        policies: &PolicySet,
    ) -> Self {
        Self {
            width,
            height,
            format,
            rt_format: None,
            depth_format: MaxwellDepthFormat::D32SfloatS8Uint,
            depth_d24_early_z: policies.depth_d24_early_z_mode(),
            sample_count: Maxwell3dSampleCount::S1,
            resolution_scale: ResolutionScale::Native,
            translate_config: TranslateConfig::from_policy_set(
                policies,
                ShaderDeviceCaps::default(),
            ),
            async_compile: AsyncPipelineCompileMode::from_policy_set(policies),
            worker_threads: 2,
            max_prefetch_queue_depth: MAX_PREFETCH_QUEUE_DEPTH,
            max_compiled_pipelines: DEFAULT_MAX_COMPILED_PIPELINES,
            initial_pipeline_cache: None,
            residency_mode: GpuResidencyMode::Exact,
        }
    }

    /// Builds a session config targeting an explicit [`MaxwellRtFormat`].
    #[must_use]
    pub fn from_policy_set_rt(
        width: u32,
        height: u32,
        rt_format: MaxwellRtFormat,
        policies: &PolicySet,
    ) -> Self {
        let mut cfg = Self::from_policy_set(width, height, PixelFormat::Rgba8Unorm, policies);
        cfg.rt_format = Some(rt_format);
        cfg
    }

    /// Overrides the MSAA sample count for all session color and depth/stencil attachments.
    #[must_use]
    pub const fn with_sample_count(mut self, sample_count: Maxwell3dSampleCount) -> Self {
        self.sample_count = sample_count;
        self
    }

    /// Overrides the internal 3D rendering resolution scale (`0.5x`..`4x`).
    #[must_use]
    pub const fn with_resolution_scale(mut self, resolution_scale: ResolutionScale) -> Self {
        self.resolution_scale = resolution_scale;
        self
    }
}

/// Validates that `vk_format` is supported by `readback_rgba` before recording any GPU transfer (`[B2]`).
fn validate_readback_rgba_vk_format(vk_format: vk::Format) -> Res<()> {
    match vk_format {
        vk::Format::R8G8B8A8_UNORM | vk::Format::B8G8R8A8_UNORM => Ok(()),
        _ => Err(E::ReadbackError(String::from(
            "unsupported_readback_vk_format",
        ))),
    }
}

/// Validates physical-device optimal-tiling format features required for `vkCmdBlitImage` (`LINEAR`)
/// during scaled readback (`[B2]`).
fn validate_scaled_readback_blit_features(
    optimal_tiling_features: vk::FormatFeatureFlags,
) -> Res<()> {
    let required = vk::FormatFeatureFlags::BLIT_SRC
        .bitor(vk::FormatFeatureFlags::BLIT_DST)
        .bitor(vk::FormatFeatureFlags::SAMPLED_IMAGE_FILTER_LINEAR);
    if !optimal_tiling_features.contains(required) {
        return Err(E::ReadbackError(String::from(
            "unsupported_scaled_readback_blit_format",
        )));
    }
    Ok(())
}

/// Validates native viewport/scissor BEFORE scaling, then scales and re-validates against limits (`[B5]`).
fn resolve_draw_viewport_and_scissor(
    viewport: Maxwell3dViewport,
    scissor: Maxwell3dScissor,
    scale: ResolutionScale,
    limits: &Maxwell3dDeviceLimits,
) -> Res<(vk::Viewport, vk::Rect2D)> {
    let native_vp = viewport.to_vk_against(limits)?;
    let native_sc = scissor.to_vk()?;
    if scale == ResolutionScale::Native {
        return Ok((native_vp, native_sc));
    }
    let scaled_vp = scale_viewport_for_resolution(viewport, scale).to_vk_against(limits)?;
    let scaled_sc = scale_scissor_for_resolution(scissor, scale).to_vk()?;
    Ok((scaled_vp, scaled_sc))
}

/// Validates a native-space `clear_color_rect` against `native_extent`, scales its endpoints
/// accurately under `scale` (preserving odd edges without exceeding `render_extent`), and returns
/// the Vulkan `vk::Rect2D` in render-target space (`[B6]`, `[D4]`).
fn resolve_scaled_clear_rect(
    rect: Maxwell3dScissor,
    native_extent: (u32, u32),
    render_extent: (u32, u32),
    scale: ResolutionScale,
) -> Res<Option<vk::Rect2D>> {
    let x0_i = i64::from(rect.x).max(0);
    let y0_i = i64::from(rect.y).max(0);
    let x1_i = i64::from(rect.x)
        .saturating_add(i64::from(rect.width))
        .min(i64::from(native_extent.0));
    let y1_i = i64::from(rect.y)
        .saturating_add(i64::from(rect.height))
        .min(i64::from(native_extent.1));
    if x1_i <= x0_i || y1_i <= y0_i {
        return Ok(None);
    }
    let x_u32 = u32::try_from(x0_i).map_err(|_| E::RecorderStateViolation("invalid_clear_rect"))?;
    let y_u32 = u32::try_from(y0_i).map_err(|_| E::RecorderStateViolation("invalid_clear_rect"))?;
    let x_end = u64::try_from(x1_i).map_err(|_| E::RecorderStateViolation("invalid_clear_rect"))?;
    let y_end = u64::try_from(y1_i).map_err(|_| E::RecorderStateViolation("invalid_clear_rect"))?;
    if scale == ResolutionScale::Native {
        let clamped = Maxwell3dScissor {
            x: i32::try_from(x_u32).map_err(|_| E::RecorderStateViolation("invalid_clear_rect"))?,
            y: i32::try_from(y_u32).map_err(|_| E::RecorderStateViolation("invalid_clear_rect"))?,
            width: u32::try_from(x_end.saturating_sub(u64::from(x_u32)))
                .map_err(|_| E::RecorderStateViolation("invalid_clear_rect"))?,
            height: u32::try_from(y_end.saturating_sub(u64::from(y_u32)))
                .map_err(|_| E::RecorderStateViolation("invalid_clear_rect"))?,
        };
        return clamped.to_vk().map(Some);
    }
    let spec = scale.spec();
    let num = u64::from(spec.numerator);
    let den = u64::from(spec.denominator);
    let sx0 = u64::from(x_u32)
        .checked_mul(num)
        .and_then(|v| v.checked_div(den))
        .ok_or(E::RecorderStateViolation("invalid_clear_rect"))?;
    let sy0 = u64::from(y_u32)
        .checked_mul(num)
        .and_then(|v| v.checked_div(den))
        .ok_or(E::RecorderStateViolation("invalid_clear_rect"))?;
    let sx1 = x_end
        .checked_mul(num)
        .map(|v| v.div_ceil(den).min(u64::from(render_extent.0)))
        .ok_or(E::RecorderStateViolation("invalid_clear_rect"))?;
    let sy1 = y_end
        .checked_mul(num)
        .map(|v| v.div_ceil(den).min(u64::from(render_extent.1)))
        .ok_or(E::RecorderStateViolation("invalid_clear_rect"))?;
    if sx1 <= sx0 || sy1 <= sy0 {
        return Ok(None);
    }
    let scaled = Maxwell3dScissor {
        x: i32::try_from(sx0).map_err(|_| E::RecorderStateViolation("invalid_clear_rect"))?,
        y: i32::try_from(sy0).map_err(|_| E::RecorderStateViolation("invalid_clear_rect"))?,
        width: u32::try_from(sx1.saturating_sub(sx0))
            .map_err(|_| E::RecorderStateViolation("invalid_clear_rect"))?,
        height: u32::try_from(sy1.saturating_sub(sy0))
            .map_err(|_| E::RecorderStateViolation("invalid_clear_rect"))?,
    };
    scaled.to_vk().map(Some)
}

/// Returns `(color_changed, depth_changed)` for `reconfigure_targets`.
const fn target_reconfigure_flags(
    cur_w: u32,
    cur_h: u32,
    render_w: u32,
    render_h: u32,
    formats_match: bool,
    cur_depth_fmt: MaxwellDepthFormat,
    desired_depth_fmt: MaxwellDepthFormat,
) -> (bool, bool) {
    let dims_changed = cur_w != render_w || cur_h != render_h;
    (
        dims_changed || !formats_match,
        dims_changed || cur_depth_fmt as u8 != desired_depth_fmt as u8,
    )
}

/// Returns `true` when scaled render target dimensions differ from native guest dimensions.
const fn needs_scaled_readback(render_w: u32, render_h: u32, native_w: u32, native_h: u32) -> bool {
    render_w != native_w || render_h != native_h
}

fn make_readback_host_barrier(buffer: vk::Buffer, size: u64) -> vk::BufferMemoryBarrier<'static> {
    vk::BufferMemoryBarrier {
        src_access_mask: Acc::TRANSFER_WRITE,
        dst_access_mask: Acc::HOST_READ,
        src_queue_family_index: vk::QUEUE_FAMILY_IGNORED,
        dst_queue_family_index: vk::QUEUE_FAMILY_IGNORED,
        buffer,
        size,
        ..Default::default()
    }
}

/// Computes internal render target dimensions `(render_w, render_h)` for a native guest extent
/// under `scale`, failing closed if either native or scaled dimensions violate device limits.
pub(crate) fn scale_session_extent(
    native_w: u32,
    native_h: u32,
    scale: ResolutionScale,
    limits: &Maxwell3dDeviceLimits,
) -> Res<(u32, u32)> {
    limits.validate_target_dimensions(native_w, native_h)?;
    let max_dim = limits
        .max_image_dimension_2d
        .min(limits.max_framebuffer_width)
        .min(limits.max_framebuffer_height);
    let scaled = scale
        .scale_extent(Extent2D::new(native_w, native_h), max_dim)
        .map_err(|_| E::InvalidSwapchainExtent {
            width: native_w,
            height: native_h,
        })?;
    limits.validate_target_dimensions(scaled.width, scaled.height)?;
    Ok((scaled.width, scaled.height))
}

/// Scales a guest viewport proportionally for `scale`, returning the input unchanged for `Native`.
#[must_use]
pub(crate) fn scale_viewport_for_resolution(
    vp: Maxwell3dViewport,
    scale: ResolutionScale,
) -> Maxwell3dViewport {
    if scale == ResolutionScale::Native {
        return vp;
    }
    let spec = scale.spec();
    let factor = f64::from(spec.numerator) / f64::from(spec.denominator);
    let scale_f32 = |v: f32| -> f32 {
        #[expect(
            clippy::cast_possible_truncation,
            reason = "f64->f32 viewport scaling preserves full IEEE-754 single precision"
        )]
        {
            (f64::from(v) * factor) as f32
        }
    };
    Maxwell3dViewport {
        x: scale_f32(vp.x),
        y: scale_f32(vp.y),
        width: scale_f32(vp.width),
        height: scale_f32(vp.height),
        min_depth: vp.min_depth,
        max_depth: vp.max_depth,
    }
}

/// Scales a guest scissor rectangle proportionally for `scale`, returning the input unchanged for `Native`.
#[must_use]
pub(crate) fn scale_scissor_for_resolution(
    sc: Maxwell3dScissor,
    scale: ResolutionScale,
) -> Maxwell3dScissor {
    if scale == ResolutionScale::Native {
        return sc;
    }
    let spec = scale.spec();
    let num = i128::from(spec.numerator);
    let den = i128::from(spec.denominator);
    let sx = i128::from(sc.x)
        .checked_mul(num)
        .and_then(|v| v.checked_div(den))
        .and_then(|v| i32::try_from(v.clamp(i128::from(i32::MIN), i128::from(i32::MAX))).ok())
        .unwrap_or(sc.x);
    let sy = i128::from(sc.y)
        .checked_mul(num)
        .and_then(|v| v.checked_div(den))
        .and_then(|v| i32::try_from(v.clamp(i128::from(i32::MIN), i128::from(i32::MAX))).ok())
        .unwrap_or(sc.y);
    let sw = u32::try_from(
        u64::from(sc.width)
            .saturating_mul(u64::from(spec.numerator))
            .div_ceil(u64::from(spec.denominator)),
    )
    .unwrap_or(u32::MAX);
    let sh = u32::try_from(
        u64::from(sc.height)
            .saturating_mul(u64::from(spec.numerator))
            .div_ceil(u64::from(spec.denominator)),
    )
    .unwrap_or(u32::MAX);
    Maxwell3dScissor {
        x: sx,
        y: sy,
        width: sw,
        height: sh,
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct CbufBindingSpec {
    pub(crate) stage: ShaderStage,
    pub(crate) slot: u32,
    pub(crate) descriptor_binding: u32,
    pub(crate) stage_flags: vk::ShaderStageFlags,
    pub(crate) min_bytes: u64,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct SsboBindingSpec {
    pub(crate) stage: ShaderStage,
    pub(crate) slot: u32,
    pub(crate) descriptor_binding: u32,
    pub(crate) writable: bool,
    pub(crate) min_bytes: u64,
}

/// Borrowed 2D storage image input for graphics draws (`SULD`/`SUST`/`SUATOM` in set 0).
#[derive(Debug, Clone, Copy)]
pub struct Maxwell3dStorageImageInput<'a> {
    pub stage: ShaderStage,
    pub descriptor_binding: u32,
    pub target: viberden_shader::TexTarget,
    pub vk_format: vk::Format,
    pub width: u32,
    pub height: u32,
    pub depth: u32,
    pub array_layers: u32,
    pub writable: bool,
    pub pixels: &'a [u8],
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct StorageImageBindingSpec {
    pub(crate) stage: ShaderStage,
    pub(crate) slot: u32,
    pub(crate) descriptor_binding: u32,
    pub(crate) format: viberden_shader::ir::StorageImageFormat,
    pub(crate) readable: bool,
    pub(crate) writable: bool,
}

/// Compiled Vulkan graphics pipeline + layouts + merged descriptor set 0 resource specs.
pub struct Maxwell3dVkPipeline {
    pub(crate) pipeline: vk::Pipeline,
    pub(crate) pipeline_layout: vk::PipelineLayout,
    pub(crate) descriptor_set_layout: vk::DescriptorSetLayout,
    /// Set 1 layout when a stage reads the bindless texture heap, else null.
    pub(crate) heap_set_layout: vk::DescriptorSetLayout,
    pub(crate) cbuf_bindings: Vec<CbufBindingSpec>,
    pub(crate) ssbo_bindings: Vec<SsboBindingSpec>,
    pub(crate) tex2d_bindings: Vec<Tex2dBindingSpec>,
    pub(crate) storage_image_bindings: Vec<StorageImageBindingSpec>,
}

impl fmt::Debug for Maxwell3dVkPipeline {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Maxwell3dVkPipeline")
            .field("cbuf_count", &self.cbuf_bindings.len())
            .field("tex2d_count", &self.tex2d_bindings.len())
            .finish_non_exhaustive()
    }
}

impl Maxwell3dVkPipeline {
    pub(crate) fn destroy(&self, dev: &ash::Device) {
        if self.pipeline != vk::Pipeline::null() {
            // SAFETY: Caller ensures GPU work referencing `self.pipeline` has completed.
            unsafe { dev.destroy_pipeline(self.pipeline, None) };
        }
        if self.pipeline_layout != vk::PipelineLayout::null() {
            // SAFETY: `self.pipeline` is destroyed and `self.pipeline_layout` belongs to `dev`.
            unsafe { dev.destroy_pipeline_layout(self.pipeline_layout, None) };
        }
        if self.descriptor_set_layout != vk::DescriptorSetLayout::null() {
            // SAFETY: `self.pipeline_layout` is destroyed and `self.descriptor_set_layout` belongs to `dev`.
            unsafe { dev.destroy_descriptor_set_layout(self.descriptor_set_layout, None) };
        }
        if self.heap_set_layout != vk::DescriptorSetLayout::null() {
            // SAFETY: `self.pipeline_layout` is destroyed and `self.heap_set_layout` belongs to `dev`.
            unsafe { dev.destroy_descriptor_set_layout(self.heap_set_layout, None) };
        }
    }

    /// Whether a stage of this pipeline reads the bindless texture heap (set 1).
    pub(crate) fn uses_bindless_heap(&self) -> bool {
        self.heap_set_layout != vk::DescriptorSetLayout::null()
    }
}

struct MaxwellColorTarget {
    image: vk::Image,
    memory: vk::DeviceMemory,
    view: vk::ImageView,
    resolve_image: Option<(vk::Image, vk::DeviceMemory)>,
    width: u32,
    height: u32,
    rt_format: MaxwellRtFormat,
    vk_format: vk::Format,
    supports_blend: bool,
    layout: Lay,
    initialized: bool,
}

fn verify_color_target_format_supported(
    ctx: &VkHeadlessContext,
    vk_format: vk::Format,
) -> Res<bool> {
    let (h, _) = dev_handles(ctx)?;
    // SAFETY: `h.instance` and `h.physical_device` are live Vulkan handles.
    let props = unsafe {
        h.instance
            .get_physical_device_format_properties(h.physical_device, vk_format)
    };
    let required = vk::FormatFeatureFlags::COLOR_ATTACHMENT
        .bitor(vk::FormatFeatureFlags::TRANSFER_SRC)
        .bitor(vk::FormatFeatureFlags::TRANSFER_DST);
    if !props.optimal_tiling_features.contains(required) {
        return Err(E::UnsupportedPacket("unsupported_maxwell_rt_vk_format"));
    }
    Ok(props
        .optimal_tiling_features
        .contains(vk::FormatFeatureFlags::COLOR_ATTACHMENT_BLEND))
}

const fn validate_rt_blend_support(
    blend_enable: bool,
    format: MaxwellRtFormat,
    supports_blend: bool,
) -> Res<()> {
    if blend_enable && !format.numeric().is_integer() && !supports_blend {
        return Err(E::UnsupportedPacket(
            "unsupported_maxwell_rt_vk_blend_format",
        ));
    }
    Ok(())
}

const fn is_dst_alpha_factor(factor: BlendFactor) -> bool {
    matches!(
        factor,
        BlendFactor::DstAlpha | BlendFactor::OneMinusDstAlpha | BlendFactor::SrcAlphaSaturate
    )
}

/// Per Vulkan 1.3 §17.13 Blending, `DstColor` / `OneMinusDstColor` in the alpha blend equation
/// evaluate to `Ad` / `1 - Ad`, so they also read destination alpha.
const fn is_alpha_factor_reading_dst_alpha(factor: BlendFactor) -> bool {
    matches!(
        factor,
        BlendFactor::DstAlpha
            | BlendFactor::OneMinusDstAlpha
            | BlendFactor::DstColor
            | BlendFactor::OneMinusDstColor
    )
}

const fn blend_reads_dst_alpha(blend_state: BlendState) -> bool {
    is_dst_alpha_factor(blend_state.src_color)
        || is_dst_alpha_factor(blend_state.dst_color)
        || is_alpha_factor_reading_dst_alpha(blend_state.src_alpha)
        || is_alpha_factor_reading_dst_alpha(blend_state.dst_alpha)
}

impl MaxwellColorTarget {
    fn create(
        ctx: &VkHeadlessContext,
        width: u32,
        height: u32,
        rt_format: MaxwellRtFormat,
        sample_count: Maxwell3dSampleCount,
    ) -> Res<Self> {
        if sample_count.is_multisampled() && rt_format.numeric().is_integer() {
            return Err(E::UnsupportedPacket("unsupported_maxwell_msaa_integer_rt"));
        }
        let vk_format = map_rt_format_to_vk(rt_format);
        let supports_blend = verify_color_target_format_supported(ctx, vk_format)?;
        let usage = vk::ImageUsageFlags::COLOR_ATTACHMENT
            .bitor(vk::ImageUsageFlags::TRANSFER_SRC)
            .bitor(vk::ImageUsageFlags::TRANSFER_DST);
        verify_msaa_image_format_sample_count(ctx, vk_format, usage, sample_count)?;
        let (image, memory) = create_2d_image_and_mem_with_samples(
            ctx,
            width,
            height,
            vk_format,
            usage,
            sample_count.to_vk(),
        )?;
        let (_, dev) = dev_handles(ctx)?;
        let view_info = vk::ImageViewCreateInfo::default()
            .image(image)
            .view_type(vk::ImageViewType::TYPE_2D)
            .format(vk_format)
            .subresource_range(COLOR_RANGE);
        // SAFETY: `image` is bound to valid device memory on `dev`.
        let view = match unsafe { dev.create_image_view(&view_info, None) } {
            Ok(v) => v,
            Err(e) => {
                // SAFETY: View creation failed; `image` is unreferenced.
                unsafe { dev.destroy_image(image, None) };
                // SAFETY: `image` is destroyed; `memory` belongs to `dev`.
                unsafe { dev.free_memory(memory, None) };
                return Err(vk_err("vkCreateImageView", e));
            }
        };
        let resolve_image = if sample_count.is_multisampled() {
            let resolve_usage =
                vk::ImageUsageFlags::TRANSFER_SRC.bitor(vk::ImageUsageFlags::TRANSFER_DST);
            match create_2d_image_and_mem(ctx, width, height, vk_format, resolve_usage) {
                Ok(pair) => Some(pair),
                Err(e) => {
                    // SAFETY: Resolve target creation failed; roll back `view`, `image`, `memory`.
                    unsafe { dev.destroy_image_view(view, None) };
                    // SAFETY: `view` is destroyed; `image` is unreferenced.
                    unsafe { dev.destroy_image(image, None) };
                    // SAFETY: `image` is destroyed; `memory` belongs to `dev`.
                    unsafe { dev.free_memory(memory, None) };
                    return Err(e);
                }
            }
        } else {
            None
        };
        Ok(Self {
            image,
            memory,
            view,
            resolve_image,
            width,
            height,
            rt_format,
            vk_format,
            supports_blend,
            layout: Lay::UNDEFINED,
            initialized: false,
        })
    }

    fn destroy(self, dev: &ash::Device) {
        if let Some((res_img, res_mem)) = self.resolve_image {
            // SAFETY: Caller ensures GPU work referencing `res_img` has completed.
            unsafe { dev.destroy_image(res_img, None) };
            // SAFETY: `res_img` is destroyed and `res_mem` belongs to `dev`.
            unsafe { dev.free_memory(res_mem, None) };
        }
        // SAFETY: Caller ensures GPU work referencing `self.view` has completed.
        unsafe { dev.destroy_image_view(self.view, None) };
        // SAFETY: `self.view` is destroyed and no GPU work references `self.image`.
        unsafe { dev.destroy_image(self.image, None) };
        // SAFETY: `self.image` is destroyed and `self.memory` belongs to `dev`.
        unsafe { dev.free_memory(self.memory, None) };
    }
}

struct TransientGraphicsStorageImage {
    binding: u32,
    writable: bool,
    width: u32,
    height: u32,
    depth: u32,
    array_layers: u32,
    byte_len: usize,
    image: vk::Image,
    memory: vk::DeviceMemory,
    view: vk::ImageView,
    staging: VkBufferEntry,
}

impl TransientGraphicsStorageImage {
    fn destroy(self, ctx: &VkHeadlessContext) {
        if let Ok((_, dev)) = dev_handles(ctx) {
            // SAFETY: Caller ensures GPU work referencing `self.view` has completed.
            unsafe { dev.destroy_image_view(self.view, None) };
            // SAFETY: `self.view` is destroyed; `self.image` belongs to `dev`.
            unsafe { dev.destroy_image(self.image, None) };
            // SAFETY: `self.image` is destroyed; `self.memory` belongs to `dev`.
            unsafe { dev.free_memory(self.memory, None) };
        }
        self.staging.destroy(ctx);
    }
}

struct DrawTransient {
    vbs: Vec<(u32, vk::Buffer, u64, u64)>,
    ib: Option<(vk::Buffer, u64)>,
    owned_buffers: Vec<VkBufferEntry>,
    ssbos: Vec<(u32, bool, usize, VkBufferEntry)>,
    storage_images: Vec<TransientGraphicsStorageImage>,
    tex_stagings: Vec<VkBufferEntry>,
    retired_textures: Vec<ResidentTextureImage>,
    pending_textures: Vec<(ResidentTextureKey, ResidentTextureImage)>,
    transient_textures: Vec<ResidentTextureImage>,
    feedback_images: Vec<(vk::Image, vk::DeviceMemory, vk::ImageView)>,
    retained_pipelines: Vec<Arc<Maxwell3dVkPipeline>>,
    retired_samplers: Vec<vk::Sampler>,
    desc_pool: vk::DescriptorPool,
}

impl DrawTransient {
    const fn empty() -> Self {
        Self {
            vbs: Vec::new(),
            ib: None,
            owned_buffers: Vec::new(),
            ssbos: Vec::new(),
            storage_images: Vec::new(),
            tex_stagings: Vec::new(),
            retired_textures: Vec::new(),
            pending_textures: Vec::new(),
            transient_textures: Vec::new(),
            feedback_images: Vec::new(),
            retained_pipelines: Vec::new(),
            retired_samplers: Vec::new(),
            desc_pool: vk::DescriptorPool::null(),
        }
    }

    fn merge_from(&mut self, mut other: Self) {
        self.vbs.append(&mut other.vbs);
        self.owned_buffers.append(&mut other.owned_buffers);
        self.ssbos.append(&mut other.ssbos);
        self.storage_images.append(&mut other.storage_images);
        self.tex_stagings.append(&mut other.tex_stagings);
        self.retired_textures.append(&mut other.retired_textures);
        self.pending_textures.append(&mut other.pending_textures);
        self.transient_textures
            .append(&mut other.transient_textures);
        self.feedback_images.append(&mut other.feedback_images);
        self.retained_pipelines
            .append(&mut other.retained_pipelines);
        self.retired_samplers.append(&mut other.retired_samplers);
    }

    fn destroy(self, ctx: &VkHeadlessContext) {
        if let Ok((_, dev)) = dev_handles(ctx) {
            if self.desc_pool != vk::DescriptorPool::null() {
                // SAFETY: Caller ensures GPU work referencing descriptor sets in `self.desc_pool` has completed.
                unsafe { dev.destroy_descriptor_pool(self.desc_pool, None) };
            }
            for sampler in self.retired_samplers {
                if sampler != vk::Sampler::null() {
                    // SAFETY: Caller ensures GPU work referencing `sampler` has completed.
                    unsafe { dev.destroy_sampler(sampler, None) };
                }
            }
            for tex in self.retired_textures {
                tex.destroy(dev);
            }
            for (_, tex) in self.pending_textures {
                tex.destroy(dev);
            }
            for tex in self.transient_textures {
                tex.destroy(dev);
            }
            for (img, mem, view) in self.feedback_images {
                if view != vk::ImageView::null() {
                    // SAFETY: GPU work referencing `view` has completed.
                    unsafe { dev.destroy_image_view(view, None) };
                }
                if img != vk::Image::null() {
                    // SAFETY: GPU work referencing `img` has completed.
                    unsafe { dev.destroy_image(img, None) };
                }
                if mem != vk::DeviceMemory::null() {
                    // SAFETY: `mem` is no longer bound to any live image.
                    unsafe { dev.free_memory(mem, None) };
                }
            }
        }
        for staging in self.tex_stagings {
            staging.destroy(ctx);
        }
        for si in self.storage_images {
            si.destroy(ctx);
        }
        for (_, _, _, ssbo) in self.ssbos {
            ssbo.destroy(ctx);
        }
        for buf in self.owned_buffers {
            buf.destroy(ctx);
        }
    }
}

pub(crate) const fn map_target_format(format: PixelFormat) -> Res<vk::Format> {
    match format {
        PixelFormat::Rgba8Unorm => Ok(vk::Format::R8G8B8A8_UNORM),
        PixelFormat::Bgra8Unorm => Ok(vk::Format::B8G8R8A8_UNORM),
        _ => Err(E::UnsupportedSwapchainFormat(format)),
    }
}

fn cbuf_min_bytes(max_byte_offset: u32) -> u64 {
    let vec4_count = u64::from(max_byte_offset / 16).saturating_add(1);
    vec4_count.saturating_mul(16)
}

#[cfg(test)]
pub(crate) fn merge_cbuf_bindings(
    vs_cbufs: &[CbufBinding],
    fs_cbufs: &[CbufBinding],
) -> Res<Vec<CbufBindingSpec>> {
    merge_cbuf_bindings_stages(&[
        (ShaderStage::Vertex, vk::ShaderStageFlags::VERTEX, vs_cbufs),
        (
            ShaderStage::Fragment,
            vk::ShaderStageFlags::FRAGMENT,
            fs_cbufs,
        ),
    ])
}

fn merge_cbuf_bindings_stages(
    stage_lists: &[(ShaderStage, vk::ShaderStageFlags, &[CbufBinding])],
) -> Res<Vec<CbufBindingSpec>> {
    let mut merged: BTreeMap<u32, CbufBindingSpec> = BTreeMap::new();
    for &(stage, stage_flags, cbufs) in stage_lists {
        for c in cbufs {
            let expected_binding = resolve_descriptor_binding(stage, BindingClass::Ubo, c.binding)
                .map_err(E::Shader)?;
            let spec = CbufBindingSpec {
                stage,
                slot: c.binding,
                descriptor_binding: c.descriptor_binding,
                stage_flags,
                min_bytes: cbuf_min_bytes(c.max_byte_offset),
            };
            if merged.insert(c.descriptor_binding, spec).is_some() {
                return Err(E::RecorderStateViolation(
                    "cbuf_descriptor_binding_collision",
                ));
            }
            if c.descriptor_binding != expected_binding {
                return Err(E::RecorderStateViolation(
                    "cbuf_descriptor_binding_mismatch",
                ));
            }
        }
    }
    Ok(merged.into_values().collect())
}

fn validate_vs_inputs_against_layout(
    input_attrs: &[AttrId],
    vertex_layout: &Maxwell3dVertexLayout,
) -> Res<()> {
    for attr in input_attrs {
        if let AttrId::Generic(slot, _) = *attr {
            let loc = u32::from(slot);
            if !vertex_layout.attributes.iter().any(|a| a.location == loc) {
                return Err(E::RecorderStateViolation(
                    "vs_input_missing_from_vertex_layout",
                ));
            }
        }
    }
    Ok(())
}

fn clear_color_to_vk(
    clear_color: Maxwell3dClearColor,
    format: MaxwellRtFormat,
) -> Res<vk::ClearColorValue> {
    match (clear_color, format.numeric()) {
        (Maxwell3dClearColor::Uint(uint32), RenderTargetNumericClass::Uint) => {
            Ok(vk::ClearColorValue { uint32 })
        }
        (Maxwell3dClearColor::Sint(int32), RenderTargetNumericClass::Sint) => {
            Ok(vk::ClearColorValue { int32 })
        }
        (
            Maxwell3dClearColor::Float(float32),
            RenderTargetNumericClass::Float
            | RenderTargetNumericClass::Unorm
            | RenderTargetNumericClass::Snorm
            | RenderTargetNumericClass::Srgb,
        ) => Ok(vk::ClearColorValue { float32 }),
        _ => Err(E::RecorderStateViolation("clear_color_type_mismatch")),
    }
}

pub(crate) fn translate_config_for_rts(
    base: &TranslateConfig,
    target_formats: &[MaxwellRtFormat],
) -> TranslateConfig {
    let mut cfg = *base;
    for (idx, &fmt) in target_formats.iter().enumerate() {
        if let Some(slot) = cfg.color_output_types.get_mut(idx) {
            *slot = color_output_type_for_rt(fmt);
        }
    }
    cfg
}

pub(crate) fn compute_shader_cache_key(
    header_and_code: &[u8],
    expected_stage: ShaderStage,
    config: &TranslateConfig,
) -> Res<ShaderCacheKey> {
    let header = MaxwellHeader::parse(header_and_code).map_err(E::Shader)?;
    if header.stage != expected_stage {
        return Err(E::Shader(ShaderError::UnsupportedStage(header.stage)));
    }
    let code = header_and_code
        .get(MAXWELL_HEADER_BYTES..)
        .ok_or(E::Shader(ShaderError::TruncatedStream {
            expected_min: MAXWELL_HEADER_BYTES,
            actual: header_and_code.len(),
        }))?;
    Ok(ShaderCacheKey::compute_for_config(
        code,
        header.stage,
        &header.raw,
        config,
    ))
}

const fn canonical_blend_state(b: BlendState) -> BlendState {
    let mask = b.color_write_mask & 0x0F;
    if b.enable {
        BlendState {
            color_write_mask: mask,
            ..b
        }
    } else {
        BlendState {
            enable: false,
            src_color: BlendFactor::One,
            dst_color: BlendFactor::Zero,
            color_op: BlendOp::Add,
            src_alpha: BlendFactor::One,
            dst_alpha: BlendFactor::Zero,
            alpha_op: BlendOp::Add,
            color_write_mask: mask,
        }
    }
}

fn validate_mrt_blend_attachments(
    target_formats: &[MaxwellRtFormat],
    blend_states: &[BlendState],
    device_limits: &Maxwell3dDeviceLimits,
) -> Res<()> {
    if target_formats.is_empty()
        || target_formats.len() > MAX_COLOR_ATTACHMENTS
        || target_formats.len() != blend_states.len()
    {
        return Err(E::RecorderStateViolation("invalid_color_attachment_count"));
    }
    if blend_states
        .iter()
        .copied()
        .any(blend_state_uses_dual_source)
    {
        if !device_limits.dual_src_blend {
            return Err(E::UnsupportedDeviceFeature(
                "maxwell3d_dual_src_blend_unsupported",
            ));
        }
        let max_dual_src =
            usize::try_from(device_limits.max_fragment_dual_src_attachments).unwrap_or(0);
        if target_formats.len() > max_dual_src {
            return Err(E::UnsupportedDeviceFeature(
                "maxwell3d_dual_src_attachments_exceeded",
            ));
        }
    }
    if !device_limits.independent_blend
        && let Some((&first, rest)) = blend_states.split_first()
    {
        let first_norm = canonical_blend_state(first);
        if rest.iter().any(|&b| canonical_blend_state(b) != first_norm) {
            return Err(E::UnsupportedDeviceFeature(
                "maxwell3d_independent_blend_unsupported",
            ));
        }
    }
    for (&fmt, &blend) in target_formats.iter().zip(blend_states) {
        if blend.enable && fmt.numeric().is_integer() {
            return Err(E::UnsupportedPacket("blend_on_integer_rt"));
        }
        if blend.enable && fmt.has_ignored_alpha() && blend_reads_dst_alpha(blend) {
            return Err(E::UnsupportedPacket("blend_dst_alpha_on_ignored_alpha_rt"));
        }
    }
    Ok(())
}

fn validate_fixed_point_size(
    fixed_point_size_bits: Option<u32>,
    limits: &Maxwell3dDeviceLimits,
) -> Res<()> {
    if let Some(bits) = fixed_point_size_bits {
        let ps = f32::from_bits(bits);
        if !ps.is_finite() || ps <= 0.0 {
            return Err(E::RecorderStateViolation("invalid_point_size"));
        }
        if bits != 1.0_f32.to_bits() && !limits.large_points {
            return Err(E::UnsupportedDeviceFeature(
                "maxwell3d_large_points_unsupported",
            ));
        }
    }
    Ok(())
}

fn validate_programmable_point_size(
    topology: Maxwell3dTopology,
    fixed_point_size_bits: Option<u32>,
    vs_output_attrs: &[viberden_shader::AttrId],
    limits: &Maxwell3dDeviceLimits,
) -> Res<()> {
    if topology == Maxwell3dTopology::PointList
        && fixed_point_size_bits.is_none()
        && vs_output_attrs.contains(&viberden_shader::AttrId::PointSize)
        && !limits.large_points
    {
        return Err(E::UnsupportedDeviceFeature(
            "maxwell3d_large_points_unsupported",
        ));
    }
    Ok(())
}

fn validate_depth_bounds(depth_state: DepthState, limits: &Maxwell3dDeviceLimits) -> Res<()> {
    if !depth_state.bounds_test_enable {
        return Ok(());
    }
    if !limits.depth_bounds {
        return Err(E::UnsupportedDeviceFeature(
            "maxwell3d_depth_bounds_unsupported",
        ));
    }
    let min_d = f32::from_bits(depth_state.min_depth_bounds_bits);
    let max_d = f32::from_bits(depth_state.max_depth_bounds_bits);
    if !(0.0..=1.0).contains(&min_d) || !(0.0..=1.0).contains(&max_d) {
        return Err(E::RecorderStateViolation("invalid_depth_bounds"));
    }
    Ok(())
}

/// Single source of truth resolving the physical depth-stencil `VkFormat`, whether `D24UnormS8Uint`
/// is emulated via `D32_SFLOAT_S8_UINT`, and whether the Fragment shader must emit UNORM24
/// `FragDepth` quantization. Shared across key computation, synchronous compile, and async pool.
///
/// Honors `PolicyId::DepthD24EarlyZ` (`D-W22P1-3`):
/// - [`DepthD24EarlyZMode::EarlyZPreserved`]: preserves `EarlyFragmentTests` on emulated D24-via-D32
///   and omits only the synthetic host UNORM24 `FragDepth` quantization (with `[VkDepthFallback]`
///   logging).
/// - [`DepthD24EarlyZMode::FailOnConflict`]: fails closed with
///   `UnsupportedDeviceFeature("maxwell3d_mandated_early_z_conflict_on_emulated_d24")` whenever
///   emulated D24-via-D32 collides with `mandated_early_z` on an active depth attachment.
pub(crate) fn resolve_pipeline_depth_contract(
    depth_format: MaxwellDepthFormat,
    limits: &Maxwell3dDeviceLimits,
    depth_state: DepthState,
    rasterizer_state: RasterizerState,
    depth_d24_early_z: DepthD24EarlyZMode,
) -> Res<(vk::Format, bool, bool)> {
    let (depth_vk_format, depth_emulated_via_d32) = resolve_host_depth_vk_format(
        depth_format,
        limits.d24_unorm_s8_supported,
        limits.d32_sfloat_s8_supported,
    )?;
    if depth_emulated_via_d32 && rasterizer_state.depth_bias_mode == DepthBiasMode::Enabled {
        return Err(E::UnsupportedDeviceFeature(
            "maxwell3d_depth_bias_unsupported_on_emulated_d24",
        ));
    }
    let active_emulated_d24 = depth_emulated_via_d32
        && (depth_state.test_enable || depth_state.write_enable)
        && !rasterizer_state.rasterizer_discard_enable;
    if active_emulated_d24
        && rasterizer_state.mandated_early_z
        && depth_d24_early_z == DepthD24EarlyZMode::FailOnConflict
    {
        return Err(E::UnsupportedDeviceFeature(
            "maxwell3d_mandated_early_z_conflict_on_emulated_d24",
        ));
    }
    let quantize_frag_depth_unorm24 = active_emulated_d24 && !rasterizer_state.mandated_early_z;
    Ok((
        depth_vk_format,
        depth_emulated_via_d32,
        quantize_frag_depth_unorm24,
    ))
}

const fn effective_polygon_mode(topology: Maxwell3dTopology, mode: PolygonMode) -> PolygonMode {
    match topology {
        Maxwell3dTopology::PointList
        | Maxwell3dTopology::LineList
        | Maxwell3dTopology::LineStrip => PolygonMode::Fill,
        Maxwell3dTopology::TriangleList
        | Maxwell3dTopology::TriangleStrip
        | Maxwell3dTopology::Patches => mode,
    }
}

fn validate_rasterizer_extras(
    topology: Maxwell3dTopology,
    rasterizer_state: RasterizerState,
    limits: &Maxwell3dDeviceLimits,
) -> Res<()> {
    if effective_polygon_mode(topology, rasterizer_state.polygon_mode) != PolygonMode::Fill
        && !limits.fill_mode_non_solid()
    {
        return Err(E::UnsupportedDeviceFeature(
            "maxwell3d_fill_mode_non_solid_unsupported",
        ));
    }
    if rasterizer_state.logic_op.is_some() && !limits.logic_op() {
        return Err(E::UnsupportedDeviceFeature(
            "maxwell3d_logic_op_unsupported",
        ));
    }
    if rasterizer_state.depth_clamp_enable && !limits.depth_clamp() {
        return Err(E::UnsupportedDeviceFeature(
            "maxwell3d_depth_clamp_unsupported",
        ));
    }
    if rasterizer_state.primitive_restart_mode == PrimitiveRestartMode::Enabled
        && !matches!(
            topology,
            Maxwell3dTopology::LineStrip | Maxwell3dTopology::TriangleStrip
        )
    {
        return Err(E::RecorderStateViolation(
            "primitive_restart_non_strip_topology",
        ));
    }
    Ok(())
}

fn validate_depth_bias_params(
    mode: DepthBiasMode,
    params: DepthBiasParams,
    limits: &Maxwell3dDeviceLimits,
) -> Res<(f32, f32, f32)> {
    if mode == DepthBiasMode::Disabled {
        return Ok((0.0, 0.0, 0.0));
    }
    let constant = f32::from_bits(params.constant_factor_bits);
    let clamp = f32::from_bits(params.clamp_bits);
    let slope = f32::from_bits(params.slope_factor_bits);
    if !constant.is_finite() || !clamp.is_finite() || !slope.is_finite() {
        return Err(E::RecorderStateViolation("invalid_depth_bias"));
    }
    if clamp != 0.0 && !limits.depth_bias_clamp() {
        return Err(E::UnsupportedDeviceFeature(
            "maxwell3d_depth_bias_clamp_unsupported",
        ));
    }
    Ok((constant, clamp, slope))
}

#[cfg(test)]
#[expect(
    clippy::too_many_arguments,
    reason = "internal pipeline key builder groups all content-addressed state fields"
)]
pub(crate) fn compute_pipeline_key(
    vs_bytecode: &[u8],
    fs_bytecode: &[u8],
    target_formats: &[MaxwellRtFormat],
    depth_format: MaxwellDepthFormat,
    topology: Maxwell3dTopology,
    vertex_layout: &Maxwell3dVertexLayout,
    depth_state: DepthState,
    stencil_state: StencilState,
    blend_states: &[BlendState],
    rasterizer_state: RasterizerState,
    device_limits: &Maxwell3dDeviceLimits,
    translate_config: &TranslateConfig,
) -> Res<Maxwell3dPipelineKey> {
    compute_pipeline_key_with_depth_policy(
        vs_bytecode,
        None,
        None,
        None,
        fs_bytecode,
        target_formats,
        depth_format,
        topology,
        vertex_layout,
        depth_state,
        stencil_state,
        blend_states,
        rasterizer_state,
        device_limits,
        translate_config,
        DepthD24EarlyZMode::EarlyZPreserved,
        Maxwell3dSampleCount::S1,
    )
}

/// Resolves the last pre-rasterization geometry stage (`GS` if active, else `TES` if active,
/// else `VS`) so clip-space adjustments (`convert_depth_mode_minus_one_to_one`, `viewport_swizzle`,
/// `fixed_state_point_size`, `user_clip_enable`) apply ONLY to the final geometry stage (`#304 [D2]`).
pub(crate) const fn resolve_last_geometry_stage(has_tes: bool, has_gs: bool) -> ShaderStage {
    if has_gs {
        ShaderStage::Geometry
    } else if has_tes {
        ShaderStage::TessEval
    } else {
        ShaderStage::Vertex
    }
}

pub(crate) fn blend_state_uses_dual_source(b: BlendState) -> bool {
    if !b.enable {
        return false;
    }
    let is_src1 = |f: BlendFactor| {
        matches!(
            f,
            BlendFactor::Src1Color
                | BlendFactor::OneMinusSrc1Color
                | BlendFactor::Src1Alpha
                | BlendFactor::OneMinusSrc1Alpha
        )
    };
    is_src1(b.src_color) || is_src1(b.dst_color) || is_src1(b.src_alpha) || is_src1(b.dst_alpha)
}

pub(crate) fn build_vertex_input_types_from_layout(
    layout: &Maxwell3dVertexLayout,
) -> [viberden_shader::VertexInputType; 32] {
    let mut out = [viberden_shader::VertexInputType::Constant; 32];
    for attr in &layout.attributes {
        if let Ok(loc) = usize::try_from(attr.location)
            && let Some(slot) = out.get_mut(loc)
        {
            *slot = attr.format.to_shader_input_type();
        }
    }
    out
}

pub(crate) const fn canonical_alpha_test(
    alpha_test: Option<viberden_shader::AlphaTestConfig>,
) -> Option<viberden_shader::AlphaTestConfig> {
    match alpha_test {
        None
        | Some(viberden_shader::AlphaTestConfig {
            func: viberden_shader::AlphaTestFunc::Always,
            ..
        }) => None,
        Some(viberden_shader::AlphaTestConfig {
            func: viberden_shader::AlphaTestFunc::Never,
            ..
        }) => Some(viberden_shader::AlphaTestConfig {
            func: viberden_shader::AlphaTestFunc::Never,
            ref_bits: 0,
        }),
        Some(cfg) => Some(cfg),
    }
}

/// Builds a per-stage [`TranslateConfig`] for Vertex, `TessControl`, `TessEval`, or Geometry stages,
/// applying last-geometry-stage clip/depth/swizzle/point-size adjustments ONLY when
/// `stage == last_geo_stage` (`#304 [D2]`).
pub(crate) fn stage_translate_config(
    base: &TranslateConfig,
    stage: ShaderStage,
    last_geo_stage: ShaderStage,
    rast: RasterizerState,
    topology: Maxwell3dTopology,
) -> TranslateConfig {
    let mut cfg = *base;
    cfg.isa = rast.shader_isa;
    cfg.y_negate = rast.y_negate;
    cfg.unnormalized_tex_mask = match stage {
        ShaderStage::Vertex => rast.vs_unnormalized_tex_mask,
        ShaderStage::TessControl => rast.tcs_unnormalized_tex_mask,
        ShaderStage::TessEval => rast.tes_unnormalized_tex_mask,
        ShaderStage::Geometry => rast.gs_unnormalized_tex_mask,
        _ => 0,
    };
    if stage == ShaderStage::Vertex {
        cfg.uint_tex_mask = rast.vs_uint_tex_mask;
        cfg.sint_tex_mask = rast.vs_sint_tex_mask;
    }
    if stage == ShaderStage::Geometry {
        cfg.geometry_input_topology = topology.to_geometry_input_topology();
    }
    if stage == last_geo_stage {
        cfg.fixed_state_point_size = rast.fixed_point_size_bits;
        cfg.viewport_swizzle = rast.viewport_swizzle;
        cfg.convert_depth_mode_minus_one_to_one = rast.convert_depth_mode_minus_one_to_one;
        cfg.user_clip_enable = rast.user_clip_enable;
    } else {
        cfg.fixed_state_point_size = None;
        cfg.viewport_swizzle = viberden_shader::ViewportSwizzle::IDENTITY;
        cfg.convert_depth_mode_minus_one_to_one = false;
        cfg.user_clip_enable = 0;
    }
    cfg
}

fn validate_tessellation_pair(
    ctrl_bytecode: Option<&[u8]>,
    eval_bytecode: Option<&[u8]>,
    topology: Maxwell3dTopology,
    patch_control_points: u32,
    device_limits: &Maxwell3dDeviceLimits,
) -> Res<()> {
    if ctrl_bytecode.is_none() && eval_bytecode.is_none() {
        if topology == Maxwell3dTopology::Patches {
            return Err(E::RecorderStateViolation("patches_without_tessellation"));
        }
        return Ok(());
    }
    if ctrl_bytecode.is_none() || eval_bytecode.is_none() {
        return Err(E::RecorderStateViolation(
            "tessellation_requires_both_tcs_and_tes",
        ));
    }
    if !device_limits.tessellation_shader {
        return Err(E::MissingBaselineFeature(
            "Vulkan 1.0 tessellationShader required for TCS/TES stages",
        ));
    }
    if topology != Maxwell3dTopology::Patches {
        return Err(E::RecorderStateViolation(
            "tessellation_requires_patch_list_topology",
        ));
    }
    if patch_control_points == 0 || patch_control_points > 32 {
        return Err(E::RecorderStateViolation("invalid_patch_control_points"));
    }
    Ok(())
}

#[expect(
    clippy::too_many_arguments,
    reason = "computes content-addressed pipeline key from all active stages and graphics state"
)]
pub(crate) fn compute_pipeline_key_with_depth_policy(
    vs_bytecode: &[u8],
    ctrl_bytecode: Option<&[u8]>,
    eval_bytecode: Option<&[u8]>,
    gs_bytecode: Option<&[u8]>,
    fs_bytecode: &[u8],
    target_formats: &[MaxwellRtFormat],
    depth_format: MaxwellDepthFormat,
    topology: Maxwell3dTopology,
    vertex_layout: &Maxwell3dVertexLayout,
    depth_state: DepthState,
    stencil_state: StencilState,
    blend_states: &[BlendState],
    rasterizer_state: RasterizerState,
    device_limits: &Maxwell3dDeviceLimits,
    translate_config: &TranslateConfig,
    depth_d24_early_z: DepthD24EarlyZMode,
    sample_count: Maxwell3dSampleCount,
) -> Res<Maxwell3dPipelineKey> {
    validate_mrt_blend_attachments(target_formats, blend_states, device_limits)?;
    validate_fixed_point_size(rasterizer_state.fixed_point_size_bits, device_limits)?;
    validate_depth_bounds(depth_state, device_limits)?;
    validate_tessellation_pair(
        ctrl_bytecode,
        eval_bytecode,
        topology,
        rasterizer_state.patch_control_points,
        device_limits,
    )?;
    let (_depth_vk_format, depth_emulated_via_d32, quantize_frag_depth_unorm24) =
        resolve_pipeline_depth_contract(
            depth_format,
            device_limits,
            depth_state,
            rasterizer_state,
            depth_d24_early_z,
        )?;
    validate_rasterizer_extras(topology, rasterizer_state, device_limits)?;
    vertex_layout.validate_against(device_limits)?;
    let last_geo = resolve_last_geometry_stage(eval_bytecode.is_some(), gs_bytecode.is_some());
    let mut vs_cfg = stage_translate_config(
        translate_config,
        ShaderStage::Vertex,
        last_geo,
        rasterizer_state,
        topology,
    );
    vs_cfg.vertex_input_types = build_vertex_input_types_from_layout(vertex_layout);
    let vs_cache_key = compute_shader_cache_key(vs_bytecode, ShaderStage::Vertex, &vs_cfg)?;
    let ctrl_cache_key = match ctrl_bytecode {
        Some(ctrl_bytes) => {
            let ctrl_cfg = stage_translate_config(
                translate_config,
                ShaderStage::TessControl,
                last_geo,
                rasterizer_state,
                topology,
            );
            Some(compute_shader_cache_key(
                ctrl_bytes,
                ShaderStage::TessControl,
                &ctrl_cfg,
            )?)
        }
        None => None,
    };
    let eval_cache_key = match eval_bytecode {
        Some(eval_bytes) => {
            let eval_cfg = stage_translate_config(
                translate_config,
                ShaderStage::TessEval,
                last_geo,
                rasterizer_state,
                topology,
            );
            Some(compute_shader_cache_key(
                eval_bytes,
                ShaderStage::TessEval,
                &eval_cfg,
            )?)
        }
        None => None,
    };
    let gs_cache_key = match gs_bytecode {
        Some(gs_bytes) => {
            if !device_limits.geometry_shader {
                return Err(E::MissingBaselineFeature(
                    "Vulkan 1.0 geometryShader required for Geometry stage",
                ));
            }
            let gs_cfg = stage_translate_config(
                translate_config,
                ShaderStage::Geometry,
                last_geo,
                rasterizer_state,
                topology,
            );
            Some(compute_shader_cache_key(
                gs_bytes,
                ShaderStage::Geometry,
                &gs_cfg,
            )?)
        }
        None => None,
    };
    let canonical_at = canonical_alpha_test(rasterizer_state.alpha_test);
    let mut fs_cfg = translate_config_for_rts(translate_config, target_formats);
    fs_cfg.isa = rasterizer_state.shader_isa;
    fs_cfg.invert_point_coord_y = rasterizer_state.invert_point_coord_y;
    fs_cfg.quantize_frag_depth_unorm24 = quantize_frag_depth_unorm24;
    fs_cfg.alpha_test = canonical_at;
    fs_cfg.lower_left_frag_coord_height_bits = rasterizer_state.lower_left_frag_coord_height_bits;
    fs_cfg.y_negate = rasterizer_state.y_negate;
    fs_cfg.mandated_early_z = rasterizer_state.mandated_early_z;
    fs_cfg.unnormalized_tex_mask = rasterizer_state.fs_unnormalized_tex_mask;
    fs_cfg.uint_tex_mask = rasterizer_state.fs_uint_tex_mask;
    fs_cfg.sint_tex_mask = rasterizer_state.fs_sint_tex_mask;
    fs_cfg.user_clip_enable = rasterizer_state.user_clip_enable;
    fs_cfg.dual_source_blend = device_limits.dual_src_blend
        && blend_states
            .iter()
            .copied()
            .any(blend_state_uses_dual_source);
    fs_cfg.demote_to_helper_invocation = device_limits.shader_demote_to_helper_invocation;
    let fs_cache_key = compute_shader_cache_key(fs_bytecode, ShaderStage::Fragment, &fs_cfg)?;
    Ok(Maxwell3dPipelineKey {
        binding_plan_version: BINDING_PLAN_VERSION,
        isa: rasterizer_state.shader_isa,
        vs_cache_key,
        tcs_cache_key: ctrl_cache_key,
        tes_cache_key: eval_cache_key,
        gs_cache_key,
        fs_cache_key,
        target_formats: target_formats.to_vec(),
        depth_format,
        depth_emulated_via_d32,
        topology,
        vertex_layout: vertex_layout.clone(),
        depth_state: depth_state.normalized_for_key(),
        stencil_state: stencil_state.normalized_for_key(),
        blend_states: blend_states
            .iter()
            .map(|b| b.normalized_for_key())
            .collect(),
        rasterizer_state: RasterizerState {
            polygon_mode: effective_polygon_mode(topology, rasterizer_state.polygon_mode),
            alpha_test: canonical_at,
            ..rasterizer_state
        },
        sample_count,
    })
}

fn create_shader_module(dev: &ash::Device, words: &[u32]) -> Res<vk::ShaderModule> {
    validate_spirv_words(words)?;
    let info = vk::ShaderModuleCreateInfo::default().code(words);
    // SAFETY: `dev` is live and `words` is a validated aligned SPIR-V 1.3 slice.
    unsafe { dev.create_shader_module(&info, None) }.map_err(|e| vk_err("vkCreateShaderModule", e))
}

pub(crate) struct CompilePipelineInputs<'a> {
    pub(crate) vs_bytecode: &'a [u8],
    pub(crate) tcs_bytecode: Option<&'a [u8]>,
    pub(crate) tes_bytecode: Option<&'a [u8]>,
    pub(crate) gs_bytecode: Option<&'a [u8]>,
    pub(crate) fs_bytecode: &'a [u8],
    pub(crate) target_formats: &'a [MaxwellRtFormat],
    pub(crate) depth_format: MaxwellDepthFormat,
    pub(crate) topology: Maxwell3dTopology,
    pub(crate) vertex_layout: &'a Maxwell3dVertexLayout,
    pub(crate) depth_state: DepthState,
    pub(crate) stencil_state: StencilState,
    pub(crate) blend_states: &'a [BlendState],
    pub(crate) rasterizer_state: RasterizerState,
    pub(crate) device_limits: &'a Maxwell3dDeviceLimits,
    pub(crate) translate_config: &'a TranslateConfig,
    pub(crate) depth_d24_early_z: DepthD24EarlyZMode,
    pub(crate) sample_count: Maxwell3dSampleCount,
    pub(crate) isa: ShaderIsa,
}

fn stage_to_vk_flags(stage: ShaderStage) -> vk::ShaderStageFlags {
    match stage {
        ShaderStage::Vertex => vk::ShaderStageFlags::VERTEX,
        ShaderStage::TessControl => vk::ShaderStageFlags::TESSELLATION_CONTROL,
        ShaderStage::TessEval => vk::ShaderStageFlags::TESSELLATION_EVALUATION,
        ShaderStage::Geometry => vk::ShaderStageFlags::GEOMETRY,
        ShaderStage::Fragment => vk::ShaderStageFlags::FRAGMENT,
        ShaderStage::Compute => vk::ShaderStageFlags::COMPUTE,
        ShaderStage::Task => vk::ShaderStageFlags::TASK_EXT,
        ShaderStage::Mesh => vk::ShaderStageFlags::MESH_EXT,
    }
}

fn merge_ssbo_bindings(stage_lists: &[(ShaderStage, &[SsboBinding])]) -> Res<Vec<SsboBindingSpec>> {
    let mut out = Vec::new();
    for &(stage, list) in stage_lists {
        for (idx, ssbo) in list.iter().enumerate() {
            let slot =
                u32::try_from(idx).map_err(|_| E::RecorderStateViolation("ssbo_slot_overflow"))?;
            let expected =
                resolve_descriptor_binding(stage, BindingClass::Ssbo, slot).map_err(E::Shader)?;
            if ssbo.binding != expected {
                return Err(E::Shader(ShaderError::ResourceBindingError {
                    reason: "SSBO binding does not match deterministic binding plan",
                }));
            }
            out.push(SsboBindingSpec {
                stage,
                slot,
                descriptor_binding: ssbo.binding,
                writable: ssbo.writable,
                min_bytes: u64::from(ssbo.min_byte_range).max(4),
            });
        }
    }
    Ok(out)
}

fn merge_storage_image_bindings(
    stage_lists: &[(ShaderStage, &[viberden_shader::ir::StorageImageBinding])],
) -> Res<Vec<StorageImageBindingSpec>> {
    let mut out = Vec::new();
    for &(stage, list) in stage_lists {
        for (idx, img) in list.iter().enumerate() {
            if img.dim == viberden_shader::ir::StorageImageDim::Buffer1D {
                return Err(E::Shader(ShaderError::UnsupportedFeature {
                    offset: 0,
                    detail: "graphics storage image Buffer1D dimension is unsupported",
                }));
            }
            let slot = u32::try_from(idx)
                .map_err(|_| E::RecorderStateViolation("storage_image_slot_overflow"))?;
            let expected = resolve_descriptor_binding(stage, BindingClass::StorageImage, slot)
                .map_err(E::Shader)?;
            if img.binding != expected {
                return Err(E::Shader(ShaderError::ResourceBindingError {
                    reason: "storage image binding does not match deterministic binding plan",
                }));
            }
            out.push(StorageImageBindingSpec {
                stage,
                slot,
                descriptor_binding: img.binding,
                format: img.format,
                readable: img.readable,
                writable: img.writable,
            });
        }
    }
    Ok(out)
}

fn create_set0_descriptor_layout(
    dev: &ash::Device,
    cbuf_bindings: &[CbufBindingSpec],
    ssbo_bindings: &[SsboBindingSpec],
    tex2d_bindings: &[Tex2dBindingSpec],
    storage_image_bindings: &[StorageImageBindingSpec],
) -> Res<vk::DescriptorSetLayout> {
    if cbuf_bindings.is_empty()
        && ssbo_bindings.is_empty()
        && tex2d_bindings.is_empty()
        && storage_image_bindings.is_empty()
    {
        return Ok(vk::DescriptorSetLayout::null());
    }
    let mut plan_entries = Vec::with_capacity(
        cbuf_bindings
            .len()
            .saturating_add(ssbo_bindings.len())
            .saturating_add(tex2d_bindings.len())
            .saturating_add(storage_image_bindings.len()),
    );
    for spec in cbuf_bindings {
        plan_entries.push(BindingPlanEntry {
            binding: spec.descriptor_binding,
            class: BindingClass::Ubo,
            stage: spec.stage,
            logical_index: spec.slot,
            range_bytes: u32::try_from(spec.min_bytes).unwrap_or(u32::MAX),
            access: ResourceAccess::ReadOnly,
        });
    }
    for spec in ssbo_bindings {
        plan_entries.push(BindingPlanEntry {
            binding: spec.descriptor_binding,
            class: BindingClass::Ssbo,
            stage: spec.stage,
            logical_index: spec.slot,
            range_bytes: u32::try_from(spec.min_bytes).unwrap_or(u32::MAX),
            access: if spec.writable {
                ResourceAccess::ReadWrite
            } else {
                ResourceAccess::ReadOnly
            },
        });
    }
    for spec in tex2d_bindings {
        plan_entries.push(BindingPlanEntry {
            binding: spec.descriptor_binding,
            class: BindingClass::CombinedImageSampler,
            stage: spec.stage,
            logical_index: spec.slot,
            range_bytes: 0,
            access: ResourceAccess::ReadOnly,
        });
    }
    for spec in storage_image_bindings {
        plan_entries.push(BindingPlanEntry {
            binding: spec.descriptor_binding,
            class: BindingClass::StorageImage,
            stage: spec.stage,
            logical_index: spec.slot,
            range_bytes: 0,
            access: if spec.writable {
                ResourceAccess::ReadWrite
            } else {
                ResourceAccess::ReadOnly
            },
        });
    }
    let plan = build_binding_plan(plan_entries).map_err(E::Shader)?;
    let vk_bindings: Vec<vk::DescriptorSetLayoutBinding<'_>> = plan
        .entries
        .iter()
        .map(|entry| {
            vk::DescriptorSetLayoutBinding::default()
                .binding(entry.binding)
                .descriptor_type(vk::DescriptorType::from_raw(
                    entry.class.vk_descriptor_type_raw(),
                ))
                .descriptor_count(1)
                .stage_flags(stage_to_vk_flags(entry.stage))
        })
        .collect();
    let dsl_info = vk::DescriptorSetLayoutCreateInfo::default().bindings(&vk_bindings);
    // SAFETY: `dev` is live and `vk_bindings` lives across `vkCreateDescriptorSetLayout`.
    unsafe { dev.create_descriptor_set_layout(&dsl_info, None) }
        .map_err(|e| vk_err("vkCreateDescriptorSetLayout", e))
}

/// Set 0 layout (resource bindings) and, when a stage reads the bindless heap, the set 1 heap
/// layout. Set 1 needs a set 0 entry in the pipeline layout, so set 0 is then created even empty.
fn create_graphics_set_layouts(
    dev: &ash::Device,
    merged: &MergedStageBindings,
    uses_heap: bool,
) -> Res<(vk::DescriptorSetLayout, vk::DescriptorSetLayout)> {
    let mut set0 = create_set0_descriptor_layout(
        dev,
        &merged.cbuf,
        &merged.ssbo,
        &merged.tex2d,
        &merged.storage_img,
    )?;
    if !uses_heap {
        return Ok((set0, vk::DescriptorSetLayout::null()));
    }
    if set0 == vk::DescriptorSetLayout::null() {
        let info = vk::DescriptorSetLayoutCreateInfo::default();
        // SAFETY: `dev` is live; an empty layout has no external references.
        set0 = unsafe { dev.create_descriptor_set_layout(&info, None) }
            .map_err(|e| vk_err("vkCreateDescriptorSetLayout", e))?;
    }
    match crate::bindless_heap::create_heap_set_layout(dev) {
        Ok(heap) => Ok((set0, heap)),
        Err(e) => {
            // SAFETY: `set0` was just created and is unreferenced.
            unsafe { dev.destroy_descriptor_set_layout(set0, None) };
            Err(e)
        }
    }
}

struct StageSpirvSet<'a> {
    vs: &'a [u32],
    tcs: Option<&'a [u32]>,
    tes: Option<&'a [u32]>,
    gs: Option<&'a [u32]>,
    fs: &'a [u32],
}

fn destroy_shader_modules(dev: &ash::Device, mods: &[vk::ShaderModule]) {
    for &m in mods {
        // SAFETY: Shader module is owned by this builder and unreferenced by any live pipeline.
        unsafe { dev.destroy_shader_module(m, None) };
    }
}

type GraphicsStageModules = (
    vk::ShaderModule,
    Option<vk::ShaderModule>,
    Option<vk::ShaderModule>,
    Option<vk::ShaderModule>,
    vk::ShaderModule,
);

#[expect(
    clippy::too_many_arguments,
    reason = "internal shader-module + pipeline creation helper with deterministic rollback"
)]
fn create_modules_and_build_pipeline(
    dev: &ash::Device,
    vk_pipeline_cache: vk::PipelineCache,
    pipeline_layout: vk::PipelineLayout,
    desc_set_layout: vk::DescriptorSetLayout,
    spirv: &StageSpirvSet<'_>,
    vk_formats: &[vk::Format],
    depth_vk_format: vk::Format,
    inputs: &CompilePipelineInputs<'_>,
) -> Res<vk::Pipeline> {
    let mut created = Vec::with_capacity(5);
    let mut create_stage = |words: &[u32]| -> Res<vk::ShaderModule> {
        let m = create_shader_module(dev, words)?;
        created.push(m);
        Ok(m)
    };
    let build_mods = (|| -> Res<GraphicsStageModules> {
        let vert_mod = create_stage(spirv.vs)?;
        let ctrl_mod = match spirv.tcs {
            Some(w) => Some(create_stage(w)?),
            None => None,
        };
        let eval_mod = match spirv.tes {
            Some(w) => Some(create_stage(w)?),
            None => None,
        };
        let geom_mod = match spirv.gs {
            Some(w) => Some(create_stage(w)?),
            None => None,
        };
        let frag_mod = create_stage(spirv.fs)?;
        Ok((vert_mod, ctrl_mod, eval_mod, geom_mod, frag_mod))
    })();
    let (vert_mod, ctrl_mod, eval_mod, geom_mod, frag_mod) = match build_mods {
        Ok(m) => m,
        Err(e) => {
            destroy_shader_modules(dev, &created);
            destroy_layouts(dev, pipeline_layout, desc_set_layout);
            return Err(e);
        }
    };

    let pipe_res = build_graphics_pipeline(
        dev,
        vk_pipeline_cache,
        pipeline_layout,
        (vert_mod, ctrl_mod, eval_mod, geom_mod, frag_mod),
        vk_formats,
        depth_vk_format,
        inputs.topology,
        inputs.vertex_layout,
        inputs.depth_state,
        inputs.stencil_state,
        inputs.blend_states,
        inputs.rasterizer_state,
        inputs.sample_count,
    );
    destroy_shader_modules(dev, &created);

    match pipe_res {
        Ok(p) => Ok(p),
        Err(e) => {
            destroy_layouts(dev, pipeline_layout, desc_set_layout);
            Err(e)
        }
    }
}

fn translate_optional_stage(
    bytecode: Option<&[u8]>,
    expected_stage: ShaderStage,
    cfg: &TranslateConfig,
) -> Res<Option<viberden_shader::TranslateResult>> {
    let Some(bytes) = bytecode else {
        return Ok(None);
    };
    let res = translate_to_spirv(bytes, cfg).map_err(E::Shader)?;
    if res.stage != expected_stage {
        return Err(E::Shader(ShaderError::UnsupportedStage(res.stage)));
    }
    validate_spirv_structure(&res.spirv).map_err(E::Shader)?;
    Ok(Some(res))
}

struct MergedStageBindings {
    cbuf: Vec<CbufBindingSpec>,
    ssbo: Vec<SsboBindingSpec>,
    storage_img: Vec<StorageImageBindingSpec>,
    tex2d: Vec<Tex2dBindingSpec>,
}

fn merge_all_graphics_stage_bindings(
    vs_r: &viberden_shader::ResourceInfo,
    ctrl_r: Option<&viberden_shader::ResourceInfo>,
    eval_r: Option<&viberden_shader::ResourceInfo>,
    gs_r: Option<&viberden_shader::ResourceInfo>,
    fs_r: &viberden_shader::ResourceInfo,
    limits: &Maxwell3dDeviceLimits,
) -> Res<MergedStageBindings> {
    let cbuf = merge_cbuf_bindings_stages(&[
        (
            ShaderStage::Vertex,
            vk::ShaderStageFlags::VERTEX,
            &vs_r.cbufs,
        ),
        (
            ShaderStage::TessControl,
            vk::ShaderStageFlags::TESSELLATION_CONTROL,
            ctrl_r.map_or(&[][..], |r| &r.cbufs),
        ),
        (
            ShaderStage::TessEval,
            vk::ShaderStageFlags::TESSELLATION_EVALUATION,
            eval_r.map_or(&[][..], |r| &r.cbufs),
        ),
        (
            ShaderStage::Geometry,
            vk::ShaderStageFlags::GEOMETRY,
            gs_r.map_or(&[][..], |r| &r.cbufs),
        ),
        (
            ShaderStage::Fragment,
            vk::ShaderStageFlags::FRAGMENT,
            &fs_r.cbufs,
        ),
    ])?;
    let ssbo = merge_ssbo_bindings(&[
        (ShaderStage::Vertex, &vs_r.ssbos),
        (
            ShaderStage::TessControl,
            ctrl_r.map_or(&[][..], |r| &r.ssbos),
        ),
        (ShaderStage::TessEval, eval_r.map_or(&[][..], |r| &r.ssbos)),
        (ShaderStage::Geometry, gs_r.map_or(&[][..], |r| &r.ssbos)),
        (ShaderStage::Fragment, &fs_r.ssbos),
    ])?;
    validate_ssbo_feature_gates(&ssbo, limits)?;
    let storage_img = merge_storage_image_bindings(&[
        (ShaderStage::Vertex, &vs_r.storage_images),
        (
            ShaderStage::TessControl,
            ctrl_r.map_or(&[][..], |r| &r.storage_images),
        ),
        (
            ShaderStage::TessEval,
            eval_r.map_or(&[][..], |r| &r.storage_images),
        ),
        (
            ShaderStage::Geometry,
            gs_r.map_or(&[][..], |r| &r.storage_images),
        ),
        (ShaderStage::Fragment, &fs_r.storage_images),
    ])?;
    validate_storage_image_feature_gates(&storage_img, limits)?;
    let tex2d = merge_tex2d_bindings_stages(
        &[
            (
                ShaderStage::Vertex,
                vk::ShaderStageFlags::VERTEX,
                &vs_r.textures_2d,
            ),
            (
                ShaderStage::TessControl,
                vk::ShaderStageFlags::TESSELLATION_CONTROL,
                ctrl_r.map_or(&[][..], |r| &r.textures_2d),
            ),
            (
                ShaderStage::TessEval,
                vk::ShaderStageFlags::TESSELLATION_EVALUATION,
                eval_r.map_or(&[][..], |r| &r.textures_2d),
            ),
            (
                ShaderStage::Geometry,
                vk::ShaderStageFlags::GEOMETRY,
                gs_r.map_or(&[][..], |r| &r.textures_2d),
            ),
            (
                ShaderStage::Fragment,
                vk::ShaderStageFlags::FRAGMENT,
                &fs_r.textures_2d,
            ),
        ],
        limits.max_per_stage_combined_image_samplers(),
    )?;
    Ok(MergedStageBindings {
        cbuf,
        ssbo,
        storage_img,
        tex2d,
    })
}

struct TranslatedPreFragStages {
    vs: viberden_shader::TranslateResult,
    ctrl: Option<viberden_shader::TranslateResult>,
    eval: Option<viberden_shader::TranslateResult>,
    gs: Option<viberden_shader::TranslateResult>,
}

/// Selects the `output_attrs` slice of the last active pre-rasterization geometry stage
/// (`GS > TES > VS`) for programmable `PointSize` validation (`[B3]`).
fn select_last_geo_output_attrs<'a, T>(
    last_geo: ShaderStage,
    vs_outputs: &'a [T],
    eval_outputs: Option<&'a [T]>,
    gs_outputs: Option<&'a [T]>,
) -> &'a [T] {
    match last_geo {
        ShaderStage::Geometry => gs_outputs.unwrap_or(vs_outputs),
        ShaderStage::TessEval => eval_outputs.unwrap_or(vs_outputs),
        _ => vs_outputs,
    }
}

type PretranslatedStage = Option<(ShaderCacheKey, Arc<TranslateResult>)>;
type PretranslatedStagePair = Option<(PretranslatedStage, PretranslatedStage)>;

std::thread_local! {
    static PRETRANSLATED_DRAW_STAGES: std::cell::RefCell<PretranslatedStagePair> =
        const { std::cell::RefCell::new(None) };
}

pub(crate) fn with_pretranslated_draw_stages<R>(
    vs: Option<(ShaderCacheKey, Arc<TranslateResult>)>,
    fs: Option<(ShaderCacheKey, Arc<TranslateResult>)>,
    f: impl FnOnce() -> R,
) -> R {
    struct ResetGuard;
    impl Drop for ResetGuard {
        fn drop(&mut self) {
            PRETRANSLATED_DRAW_STAGES.with(|cell| {
                *cell.borrow_mut() = None;
            });
        }
    }
    PRETRANSLATED_DRAW_STAGES.with(|cell| {
        *cell.borrow_mut() = Some((vs, fs));
    });
    let _guard = ResetGuard;
    f()
}

fn lookup_pretranslated_stage(
    bytecode: &[u8],
    stage: ShaderStage,
    config: &TranslateConfig,
) -> Option<TranslateResult> {
    let key = compute_shader_cache_key(bytecode, stage, config).ok()?;
    PRETRANSLATED_DRAW_STAGES.with(|cell| {
        let borrow = cell.borrow();
        let (vs_opt, fs_opt) = borrow.as_ref()?;
        let hit = match stage {
            ShaderStage::Vertex => vs_opt.as_ref().filter(|(k, _)| *k == key),
            ShaderStage::Fragment => fs_opt.as_ref().filter(|(k, _)| *k == key),
            _ => None,
        };
        hit.map(|(_, tr)| (**tr).clone())
    })
}

fn translate_pre_frag_stages(
    inputs: &CompilePipelineInputs<'_>,
    last_geo: ShaderStage,
) -> Res<TranslatedPreFragStages> {
    let mut vs_cfg = stage_translate_config(
        inputs.translate_config,
        ShaderStage::Vertex,
        last_geo,
        inputs.rasterizer_state,
        inputs.topology,
    );
    vs_cfg.isa = inputs.isa;
    vs_cfg.vertex_input_types = build_vertex_input_types_from_layout(inputs.vertex_layout);
    let vs = match lookup_pretranslated_stage(inputs.vs_bytecode, ShaderStage::Vertex, &vs_cfg) {
        Some(tr) => tr,
        None => translate_to_spirv(inputs.vs_bytecode, &vs_cfg).map_err(E::Shader)?,
    };
    if vs.stage != ShaderStage::Vertex {
        return Err(E::Shader(ShaderError::UnsupportedStage(vs.stage)));
    }
    validate_spirv_structure(&vs.spirv).map_err(E::Shader)?;
    let mut ctrl_cfg = stage_translate_config(
        inputs.translate_config,
        ShaderStage::TessControl,
        last_geo,
        inputs.rasterizer_state,
        inputs.topology,
    );
    ctrl_cfg.isa = inputs.isa;
    let ctrl = translate_optional_stage(inputs.tcs_bytecode, ShaderStage::TessControl, &ctrl_cfg)?;
    let mut eval_cfg = stage_translate_config(
        inputs.translate_config,
        ShaderStage::TessEval,
        last_geo,
        inputs.rasterizer_state,
        inputs.topology,
    );
    eval_cfg.isa = inputs.isa;
    let eval = translate_optional_stage(inputs.tes_bytecode, ShaderStage::TessEval, &eval_cfg)?;
    let mut gs_cfg = stage_translate_config(
        inputs.translate_config,
        ShaderStage::Geometry,
        last_geo,
        inputs.rasterizer_state,
        inputs.topology,
    );
    gs_cfg.isa = inputs.isa;
    let gs = translate_optional_stage(inputs.gs_bytecode, ShaderStage::Geometry, &gs_cfg)?;
    // Validate programmable PointSize on the last active geometry stage (`GS > TES > VS`, [B3]).
    let last_geo_outputs = select_last_geo_output_attrs(
        last_geo,
        &vs.resources.output_attrs,
        eval.as_ref().map(|s| s.resources.output_attrs.as_slice()),
        gs.as_ref().map(|s| s.resources.output_attrs.as_slice()),
    );
    validate_programmable_point_size(
        inputs.topology,
        inputs.rasterizer_state.fixed_point_size_bits,
        last_geo_outputs,
        inputs.device_limits,
    )?;
    Ok(TranslatedPreFragStages { vs, ctrl, eval, gs })
}

/// Compiles Maxwell VS (+ optional TCS/TES/GS) + FS bytecode to SPIR-V 1.3 and builds a Vulkan
/// graphics pipeline completely outside any cache lock (`docs/architecture.md` §8.3, §8.6.1).
fn validate_fs_clip_distance_inputs(
    input_attrs: &[viberden_shader::ir::AttrId],
    user_clip_enable: u8,
) -> Res<()> {
    for &attr in input_attrs {
        if let viberden_shader::ir::AttrId::ClipDistance(idx) = attr
            && (idx >= 8 || (user_clip_enable & (1_u8 << idx)) == 0)
        {
            return Err(E::Shader(ShaderError::UnsupportedFeature {
                offset: 0,
                detail: "fragment shader reads disabled ClipDistance plane",
            }));
        }
    }
    Ok(())
}

pub(crate) fn compile_maxwell_pipeline_unlocked(
    dev: &ash::Device,
    vk_pipeline_cache: vk::PipelineCache,
    inputs: &CompilePipelineInputs<'_>,
) -> Res<Maxwell3dVkPipeline> {
    validate_mrt_blend_attachments(
        inputs.target_formats,
        inputs.blend_states,
        inputs.device_limits,
    )?;
    validate_fixed_point_size(
        inputs.rasterizer_state.fixed_point_size_bits,
        inputs.device_limits,
    )?;
    validate_depth_bounds(inputs.depth_state, inputs.device_limits)?;
    validate_tessellation_pair(
        inputs.tcs_bytecode,
        inputs.tes_bytecode,
        inputs.topology,
        inputs.rasterizer_state.patch_control_points,
        inputs.device_limits,
    )?;
    if inputs.gs_bytecode.is_some() && !inputs.device_limits.geometry_shader {
        return Err(E::MissingBaselineFeature(
            "Vulkan 1.0 geometryShader required for Geometry stage",
        ));
    }
    let (depth_vk_format, _depth_emulated_via_d32, quantize_frag_depth_unorm24) =
        resolve_pipeline_depth_contract(
            inputs.depth_format,
            inputs.device_limits,
            inputs.depth_state,
            inputs.rasterizer_state,
            inputs.depth_d24_early_z,
        )?;
    validate_rasterizer_extras(
        inputs.topology,
        inputs.rasterizer_state,
        inputs.device_limits,
    )?;
    let vk_formats: Vec<vk::Format> = inputs
        .target_formats
        .iter()
        .map(|&f| map_rt_format_to_vk(f))
        .collect();
    inputs
        .vertex_layout
        .validate_against(inputs.device_limits)?;

    let last_geo =
        resolve_last_geometry_stage(inputs.tes_bytecode.is_some(), inputs.gs_bytecode.is_some());
    let pre = translate_pre_frag_stages(inputs, last_geo)?;

    let mut fs_cfg = translate_config_for_rts(inputs.translate_config, inputs.target_formats);
    fs_cfg.isa = inputs.isa;
    fs_cfg.unnormalized_tex_mask = inputs.rasterizer_state.fs_unnormalized_tex_mask;
    fs_cfg.uint_tex_mask = inputs.rasterizer_state.fs_uint_tex_mask;
    fs_cfg.sint_tex_mask = inputs.rasterizer_state.fs_sint_tex_mask;
    fs_cfg.invert_point_coord_y = inputs.rasterizer_state.invert_point_coord_y;
    fs_cfg.quantize_frag_depth_unorm24 = quantize_frag_depth_unorm24;
    fs_cfg.alpha_test = canonical_alpha_test(inputs.rasterizer_state.alpha_test);
    fs_cfg.lower_left_frag_coord_height_bits =
        inputs.rasterizer_state.lower_left_frag_coord_height_bits;
    fs_cfg.y_negate = inputs.rasterizer_state.y_negate;
    fs_cfg.mandated_early_z = inputs.rasterizer_state.mandated_early_z;
    fs_cfg.user_clip_enable = inputs.rasterizer_state.user_clip_enable;
    fs_cfg.dual_source_blend = inputs.device_limits.dual_src_blend
        && inputs
            .blend_states
            .iter()
            .copied()
            .any(blend_state_uses_dual_source);
    fs_cfg.demote_to_helper_invocation = inputs.device_limits.shader_demote_to_helper_invocation;
    let fs_res =
        match lookup_pretranslated_stage(inputs.fs_bytecode, ShaderStage::Fragment, &fs_cfg) {
            Some(tr) => tr,
            None => translate_to_spirv(inputs.fs_bytecode, &fs_cfg).map_err(E::Shader)?,
        };
    if fs_res.stage != ShaderStage::Fragment {
        return Err(E::Shader(ShaderError::UnsupportedStage(fs_res.stage)));
    }
    validate_spirv_structure(&fs_res.spirv).map_err(E::Shader)?;
    validate_fs_clip_distance_inputs(
        &fs_res.resources.input_attrs,
        inputs.rasterizer_state.user_clip_enable,
    )?;
    let spirv_set = StageSpirvSet {
        vs: &pre.vs.spirv,
        tcs: pre.ctrl.as_ref().map(|r| r.spirv.as_slice()),
        tes: pre.eval.as_ref().map(|r| r.spirv.as_slice()),
        gs: pre.gs.as_ref().map(|r| r.spirv.as_slice()),
        fs: &fs_res.spirv,
    };
    validate_graphics_subgroup_caps(&spirv_set, inputs.device_limits)?;
    validate_vs_inputs_against_layout(&pre.vs.resources.input_attrs, inputs.vertex_layout)?;

    let merged = merge_all_graphics_stage_bindings(
        &pre.vs.resources,
        pre.ctrl.as_ref().map(|r| &r.resources),
        pre.eval.as_ref().map(|r| &r.resources),
        pre.gs.as_ref().map(|r| &r.resources),
        &fs_res.resources,
        inputs.device_limits,
    )?;
    let uses_heap = [
        Some(&pre.vs.resources),
        pre.ctrl.as_ref().map(|r| &r.resources),
        pre.eval.as_ref().map(|r| &r.resources),
        pre.gs.as_ref().map(|r| &r.resources),
        Some(&fs_res.resources),
    ]
    .into_iter()
    .flatten()
    .any(|r| r.bindless_heap_bindings != 0);
    let (desc_set_layout, heap_set_layout) = create_graphics_set_layouts(dev, &merged, uses_heap)?;
    let set_layouts: Vec<vk::DescriptorSetLayout> = [desc_set_layout, heap_set_layout]
        .into_iter()
        .filter(|l| *l != vk::DescriptorSetLayout::null())
        .collect();
    let pl_info = vk::PipelineLayoutCreateInfo::default().set_layouts(&set_layouts);
    // SAFETY: `dev` is live and `set_layouts` contains only valid layouts created on `dev`.
    let pipeline_layout = match unsafe { dev.create_pipeline_layout(&pl_info, None) } {
        Ok(pl) => pl,
        Err(e) => {
            for layout in set_layouts {
                // SAFETY: Pipeline layout creation failed; `layout` is unreferenced.
                unsafe { dev.destroy_descriptor_set_layout(layout, None) };
            }
            return Err(vk_err("vkCreatePipelineLayout", e));
        }
    };

    let pipeline = create_modules_and_build_pipeline(
        dev,
        vk_pipeline_cache,
        pipeline_layout,
        desc_set_layout,
        &spirv_set,
        &vk_formats,
        depth_vk_format,
        inputs,
    )?;

    Ok(Maxwell3dVkPipeline {
        pipeline,
        pipeline_layout,
        descriptor_set_layout: desc_set_layout,
        heap_set_layout,
        cbuf_bindings: merged.cbuf,
        ssbo_bindings: merged.ssbo,
        tex2d_bindings: merged.tex2d,
        storage_image_bindings: merged.storage_img,
    })
}

fn destroy_layouts(
    dev: &ash::Device,
    pipeline_layout: vk::PipelineLayout,
    desc_set_layout: vk::DescriptorSetLayout,
) {
    if pipeline_layout != vk::PipelineLayout::null() {
        // SAFETY: No pipeline references `pipeline_layout`.
        unsafe { dev.destroy_pipeline_layout(pipeline_layout, None) };
    }
    if desc_set_layout != vk::DescriptorSetLayout::null() {
        // SAFETY: `pipeline_layout` is destroyed; `desc_set_layout` is unreferenced.
        unsafe { dev.destroy_descriptor_set_layout(desc_set_layout, None) };
    }
}

#[expect(
    clippy::too_many_arguments,
    reason = "internal helper groups validated Vulkan graphics pipeline creation inputs"
)]
fn build_graphics_pipeline(
    dev: &ash::Device,
    vk_pipeline_cache: vk::PipelineCache,
    layout: vk::PipelineLayout,
    mods: (
        vk::ShaderModule,
        Option<vk::ShaderModule>,
        Option<vk::ShaderModule>,
        Option<vk::ShaderModule>,
        vk::ShaderModule,
    ),
    color_vk_formats: &[vk::Format],
    depth_vk_format: vk::Format,
    topology: Maxwell3dTopology,
    vertex_layout: &Maxwell3dVertexLayout,
    depth_state: DepthState,
    stencil_state: StencilState,
    blend_states: &[BlendState],
    rasterizer_state: RasterizerState,
    sample_count: Maxwell3dSampleCount,
) -> Res<vk::Pipeline> {
    let (vert_mod, ctrl_mod, eval_mod, geom_mod, frag_mod) = mods;
    let mut stages = Vec::with_capacity(5);
    stages.push(
        vk::PipelineShaderStageCreateInfo::default()
            .stage(vk::ShaderStageFlags::VERTEX)
            .module(vert_mod)
            .name(c"main"),
    );
    if let Some(tc) = ctrl_mod {
        stages.push(
            vk::PipelineShaderStageCreateInfo::default()
                .stage(vk::ShaderStageFlags::TESSELLATION_CONTROL)
                .module(tc)
                .name(c"main"),
        );
    }
    if let Some(te) = eval_mod {
        stages.push(
            vk::PipelineShaderStageCreateInfo::default()
                .stage(vk::ShaderStageFlags::TESSELLATION_EVALUATION)
                .module(te)
                .name(c"main"),
        );
    }
    if let Some(gm) = geom_mod {
        stages.push(
            vk::PipelineShaderStageCreateInfo::default()
                .stage(vk::ShaderStageFlags::GEOMETRY)
                .module(gm)
                .name(c"main"),
        );
    }
    // VUID-VkGraphicsPipelineCreateInfo-pStages-06894: omit FRAGMENT stage when rasterizerDiscardEnable is true.
    if !rasterizer_state.rasterizer_discard_enable {
        stages.push(
            vk::PipelineShaderStageCreateInfo::default()
                .stage(vk::ShaderStageFlags::FRAGMENT)
                .module(frag_mod)
                .name(c"main"),
        );
    }
    let bindings: Vec<vk::VertexInputBindingDescription> = if vertex_layout.attributes.is_empty() {
        Vec::new()
    } else {
        vertex_layout
            .streams
            .iter()
            .map(|s| {
                vk::VertexInputBindingDescription::default()
                    .binding(s.binding)
                    .stride(s.stride)
                    .input_rate(s.input_rate.to_vk())
            })
            .collect()
    };
    let attrs: Vec<vk::VertexInputAttributeDescription> = vertex_layout
        .attributes
        .iter()
        .map(|a| {
            vk::VertexInputAttributeDescription::default()
                .location(a.location)
                .binding(a.binding)
                .format(a.format.to_vk())
                .offset(a.offset)
        })
        .collect();
    let vi = vk::PipelineVertexInputStateCreateInfo::default()
        .vertex_binding_descriptions(&bindings)
        .vertex_attribute_descriptions(&attrs);
    let ia = vk::PipelineInputAssemblyStateCreateInfo::default()
        .topology(topology.to_vk())
        .primitive_restart_enable(
            rasterizer_state.primitive_restart_mode == PrimitiveRestartMode::Enabled,
        );
    let vp = vk::PipelineViewportStateCreateInfo::default()
        .viewport_count(1)
        .scissor_count(1);
    let rs = vk::PipelineRasterizationStateCreateInfo::default()
        .depth_clamp_enable(rasterizer_state.depth_clamp_enable)
        .rasterizer_discard_enable(rasterizer_state.rasterizer_discard_enable)
        .polygon_mode(effective_polygon_mode(topology, rasterizer_state.polygon_mode).to_vk())
        .cull_mode(rasterizer_state.cull_mode.to_vk())
        .front_face(rasterizer_state.front_face.to_vk())
        .depth_bias_enable(rasterizer_state.depth_bias_mode == DepthBiasMode::Enabled)
        .line_width(1.0);
    let ms = vk::PipelineMultisampleStateCreateInfo::default()
        .rasterization_samples(sample_count.to_vk());
    let depth_state = depth_state.normalized_for_key();
    let depth_stencil = vk::PipelineDepthStencilStateCreateInfo::default()
        .depth_test_enable(depth_state.test_enable)
        .depth_write_enable(depth_state.write_enable)
        .depth_compare_op(depth_state.compare_op.to_vk())
        .depth_bounds_test_enable(depth_state.bounds_test_enable)
        .min_depth_bounds(f32::from_bits(depth_state.min_depth_bounds_bits))
        .max_depth_bounds(f32::from_bits(depth_state.max_depth_bounds_bits))
        .stencil_test_enable(stencil_state.enable)
        .front(stencil_state.front.to_vk())
        .back(stencil_state.back.to_vk());
    let blend_atts: Vec<vk::PipelineColorBlendAttachmentState> = blend_states
        .iter()
        .map(|&b| canonical_blend_state(b).to_vk_attachment())
        .collect();
    let cb = vk::PipelineColorBlendStateCreateInfo::default()
        .logic_op_enable(rasterizer_state.logic_op.is_some())
        .logic_op(rasterizer_state.logic_op.unwrap_or_default().to_vk())
        .attachments(&blend_atts);
    let dyn_states = [
        vk::DynamicState::VIEWPORT,
        vk::DynamicState::SCISSOR,
        vk::DynamicState::BLEND_CONSTANTS,
        vk::DynamicState::DEPTH_BIAS,
    ];
    let ds = vk::PipelineDynamicStateCreateInfo::default().dynamic_states(&dyn_states);
    let mut rendering = vk::PipelineRenderingCreateInfo::default()
        .color_attachment_formats(color_vk_formats)
        .depth_attachment_format(depth_vk_format)
        .stencil_attachment_format(depth_vk_format);
    let tess_state = vk::PipelineTessellationStateCreateInfo::default()
        .patch_control_points(rasterizer_state.patch_control_points);
    let mut gp = vk::GraphicsPipelineCreateInfo::default()
        .stages(&stages)
        .vertex_input_state(&vi)
        .input_assembly_state(&ia)
        .viewport_state(&vp)
        .rasterization_state(&rs)
        .multisample_state(&ms)
        .depth_stencil_state(&depth_stencil)
        .color_blend_state(&cb)
        .dynamic_state(&ds)
        .layout(layout)
        .push_next(&mut rendering);
    if eval_mod.is_some() {
        gp = gp.tessellation_state(&tess_state);
    }
    // SAFETY: `dev` has `dynamicRendering` enabled, `vk_pipeline_cache` is internally synchronized
    // per Vulkan 1.3 spec, and all referenced slices/structs live across `vkCreateGraphicsPipelines`.
    let pipes = unsafe {
        dev.create_graphics_pipelines(vk_pipeline_cache, std::slice::from_ref(&gp), None)
    }
    .map_err(|(_, e)| vk_err("vkCreateGraphicsPipelines", e))?;
    pipes.first().copied().ok_or_else(|| {
        vk_err(
            "vkCreateGraphicsPipelines",
            vk::Result::ERROR_INITIALIZATION_FAILED,
        )
    })
}

fn create_vk_pipeline_cache(
    dev: &ash::Device,
    initial_data: Option<&[u8]>,
) -> Res<vk::PipelineCache> {
    let mut info = vk::PipelineCacheCreateInfo::default();
    if let Some(bytes) = initial_data
        && !bytes.is_empty()
    {
        info = info.initial_data(bytes);
    }
    // SAFETY: `dev` is live and `initial_data` (if present) stays alive across `vkCreatePipelineCache`.
    unsafe { dev.create_pipeline_cache(&info, None) }
        .map_err(|e| vk_err("vkCreatePipelineCache", e))
}

fn find_vertex_buffer_bytes<'a>(
    vertex_buffers: &'a [(u32, &'a [u8])],
    binding: u32,
) -> Option<&'a [u8]> {
    vertex_buffers
        .iter()
        .find(|(b, _)| *b == binding)
        .map(|(_, bytes)| *bytes)
}

const DUMMY_ZERO_VERTEX_INDEX_BYTES: [u8; 16] = [0u8; 16];

pub(crate) fn stream_max_attr_end(
    vertex_layout: &Maxwell3dVertexLayout,
    binding: u32,
) -> Option<u64> {
    let mut max_end = 0_u64;
    for attr in &vertex_layout.attributes {
        if attr.binding == binding {
            let attr_end =
                u64::from(attr.offset).checked_add(u64::from(attr.format.byte_size()))?;
            max_end = max_end.max(attr_end);
        }
    }
    Some(max_end)
}

/// Returns `Ok(true)` if all vertex stream accesses are within bounds, `Ok(false)` if OOB
/// (hardware `robustBufferAccess` returns 0), or `Err` on integer/host-limit overflow.
fn validate_vertex_bounds(
    vertex_layout: &Maxwell3dVertexLayout,
    vertex_buffers: &[(u32, &[u8])],
    first_vertex: u32,
    vertex_count: u32,
    first_instance: u32,
    instance_count: u32,
) -> Res<bool> {
    if vertex_count == 0 || vertex_layout.attributes.is_empty() {
        return Ok(true);
    }
    let oob = || E::RecorderStateViolation("draw_vertex_buffer_oob");
    let last_v = u64::from(first_vertex)
        .checked_add(u64::from(vertex_count))
        .and_then(|end| end.checked_sub(1))
        .ok_or_else(oob)?;
    let last_i_opt = u64::from(first_instance)
        .checked_add(u64::from(instance_count))
        .ok_or_else(oob)?
        .checked_sub(1);
    for stream in &vertex_layout.streams {
        let Some(bytes) = find_vertex_buffer_bytes(vertex_buffers, stream.binding) else {
            return Ok(false);
        };
        let max_attr_end = stream_max_attr_end(vertex_layout, stream.binding).ok_or_else(oob)?;
        if max_attr_end == 0 {
            continue;
        }
        let last_elem_opt = match stream.input_rate {
            Maxwell3dVertexInputRate::Vertex => Some(last_v),
            Maxwell3dVertexInputRate::Instance => last_i_opt,
        };
        let Some(last_elem) = last_elem_opt else {
            continue;
        };
        let required = last_elem
            .checked_mul(u64::from(stream.stride))
            .and_then(|base| base.checked_add(max_attr_end))
            .ok_or_else(oob)?;
        let actual = u64::try_from(bytes.len()).map_err(|_| oob())?;
        if required > actual {
            return Ok(false);
        }
    }
    Ok(true)
}

/// Slices the index buffer range `[first_index .. first_index + index_count]` for an indexed draw.
/// Returns `(Cow::Borrowed(slice), true)` when in bounds (no allocation or prefix bytes), or
/// `(Cow::Owned(zero_padded), false)` when OOB within `DEFAULT_MAX_SURFACE_BYTES` (matching
/// hardware `robustBufferAccess` zero-fill semantics).
fn slice_indexed_draw_buffer(
    indices: &[u8],
    index_type: Maxwell3dIndexType,
    first_index: u32,
    index_count: u32,
) -> Res<(std::borrow::Cow<'_, [u8]>, bool)> {
    if index_count == 0 {
        return Ok((
            std::borrow::Cow::Borrowed(&DUMMY_ZERO_VERTEX_INDEX_BYTES[..]),
            true,
        ));
    }
    let oob = || E::RecorderStateViolation("draw_index_buffer_oob");
    let elem_size = index_type.byte_size();
    let start_byte = u64::from(first_index)
        .checked_mul(elem_size)
        .ok_or_else(oob)?;
    let draw_bytes = u64::from(index_count)
        .checked_mul(elem_size)
        .ok_or_else(oob)?;
    let end_byte = start_byte.checked_add(draw_bytes).ok_or_else(oob)?;
    let actual = u64::try_from(indices.len()).map_err(|_| oob())?;
    if end_byte <= actual {
        let start_usize = usize::try_from(start_byte).map_err(|_| oob())?;
        let end_usize = usize::try_from(end_byte).map_err(|_| oob())?;
        let slice = indices.get(start_usize..end_usize).ok_or_else(oob)?;
        if slice.is_empty() {
            return Ok((
                std::borrow::Cow::Borrowed(&DUMMY_ZERO_VERTEX_INDEX_BYTES[..]),
                true,
            ));
        }
        return Ok((std::borrow::Cow::Borrowed(slice), true));
    }
    let draw_usize = usize::try_from(draw_bytes).map_err(|_| oob())?;
    if draw_usize > viberden_gpu_core::maxwell::DEFAULT_MAX_SURFACE_BYTES {
        return Err(oob());
    }
    let mut buf = vec![0_u8; draw_usize];
    let overlap_start = usize::try_from(start_byte.min(actual)).map_err(|_| oob())?;
    let overlap_end = usize::try_from(end_byte.min(actual)).map_err(|_| oob())?;
    if let Some(src) = indices.get(overlap_start..overlap_end)
        && let Some(dst) = buf.get_mut(..src.len())
    {
        dst.copy_from_slice(src);
    }
    if buf.is_empty() {
        return Ok((
            std::borrow::Cow::Borrowed(&DUMMY_ZERO_VERTEX_INDEX_BYTES[..]),
            false,
        ));
    }
    Ok((std::borrow::Cow::Owned(buf), false))
}

#[cfg(test)]
#[expect(
    clippy::too_many_arguments,
    reason = "indexed vertex bounds check validates both per-vertex and per-instance stream ranges"
)]
fn validate_indexed_vertex_bounds(
    vertex_layout: &Maxwell3dVertexLayout,
    vertex_buffers: &[(u32, &[u8])],
    indices: &[u8],
    index_type: Maxwell3dIndexType,
    first_index: u32,
    index_count: u32,
    vertex_offset: i32,
    first_instance: u32,
    instance_count: u32,
) -> Res<bool> {
    validate_indexed_vertex_bounds_with_restart(
        vertex_layout,
        vertex_buffers,
        indices,
        index_type,
        first_index,
        index_count,
        vertex_offset,
        first_instance,
        instance_count,
        PrimitiveRestartMode::Disabled,
    )
}

#[expect(
    clippy::too_many_arguments,
    reason = "bounds-check helper accepts all draw index, stream, and restart parameters"
)]
fn validate_indexed_vertex_bounds_with_restart(
    vertex_layout: &Maxwell3dVertexLayout,
    vertex_buffers: &[(u32, &[u8])],
    indices: &[u8],
    index_type: Maxwell3dIndexType,
    first_index: u32,
    index_count: u32,
    vertex_offset: i32,
    first_instance: u32,
    instance_count: u32,
    primitive_restart: PrimitiveRestartMode,
) -> Res<bool> {
    if index_count == 0 || vertex_layout.attributes.is_empty() {
        return Ok(true);
    }
    let oob = || E::RecorderStateViolation("draw_vertex_buffer_oob");
    let last_i_opt = u64::from(first_instance)
        .checked_add(u64::from(instance_count))
        .ok_or_else(oob)?
        .checked_sub(1);
    let mut vertex_stream_bounds: Vec<(u64, u64, u64)> =
        Vec::with_capacity(vertex_layout.streams.len());
    for stream in &vertex_layout.streams {
        let Some(bytes) = find_vertex_buffer_bytes(vertex_buffers, stream.binding) else {
            return Ok(false);
        };
        let max_attr_end = stream_max_attr_end(vertex_layout, stream.binding).ok_or_else(oob)?;
        if max_attr_end == 0 {
            continue;
        }
        let stride_u64 = u64::from(stream.stride);
        let vb_len_u64 = u64::try_from(bytes.len()).map_err(|_| oob())?;
        match stream.input_rate {
            Maxwell3dVertexInputRate::Vertex => {
                if vb_len_u64 < max_attr_end {
                    return Ok(false);
                }
                vertex_stream_bounds.push((stride_u64, max_attr_end, vb_len_u64));
            }
            Maxwell3dVertexInputRate::Instance => {
                if let Some(last_i) = last_i_opt {
                    let required = last_i
                        .checked_mul(stride_u64)
                        .and_then(|base| base.checked_add(max_attr_end))
                        .ok_or_else(oob)?;
                    if required > vb_len_u64 {
                        return Ok(false);
                    }
                }
            }
        }
    }
    if vertex_stream_bounds.is_empty() {
        return Ok(true);
    }
    let elem_sz = index_type.byte_size();
    let start_u64 = u64::from(first_index)
        .checked_mul(elem_sz)
        .ok_or_else(oob)?;
    let span_u64 = u64::from(index_count)
        .checked_mul(elem_sz)
        .ok_or_else(oob)?;
    let end_u64 = start_u64.checked_add(span_u64).ok_or_else(oob)?;
    let start = usize::try_from(start_u64).map_err(|_| oob())?;
    let end = usize::try_from(end_u64).map_err(|_| oob())?;
    let Some(slice) = indices.get(start..end) else {
        return Ok(false);
    };

    let check_idx = |raw_idx: u32| -> Res<bool> {
        let Some(effective) = i64::from(raw_idx).checked_add(i64::from(vertex_offset)) else {
            return Ok(false);
        };
        let Ok(eff_u64) = u64::try_from(effective) else {
            return Ok(false);
        };
        for &(stride_u64, max_attr_end, vb_len_u64) in &vertex_stream_bounds {
            let Some(required) = eff_u64
                .checked_mul(stride_u64)
                .and_then(|base| base.checked_add(max_attr_end))
            else {
                return Ok(false);
            };
            if required > vb_len_u64 {
                return Ok(false);
            }
        }
        Ok(true)
    };

    match index_type {
        Maxwell3dIndexType::U16 => {
            for &chunk in slice.as_chunks::<2>().0 {
                let raw = u16::from_le_bytes(chunk);
                if primitive_restart == PrimitiveRestartMode::Enabled && raw == u16::MAX {
                    continue;
                }
                if !check_idx(u32::from(raw))? {
                    return Ok(false);
                }
            }
        }
        Maxwell3dIndexType::U32 => {
            for &chunk in slice.as_chunks::<4>().0 {
                let raw = u32::from_le_bytes(chunk);
                if primitive_restart == PrimitiveRestartMode::Enabled && raw == u32::MAX {
                    continue;
                }
                if !check_idx(raw)? {
                    return Ok(false);
                }
            }
        }
    }
    Ok(true)
}

fn validate_cbuf_upload_range(
    data_len: usize,
    min_bytes: u64,
    max_uniform_buffer_range: u32,
) -> Res<(u64, usize)> {
    if min_bytes > u64::from(max_uniform_buffer_range) {
        return Err(E::RecorderStateViolation(
            "cbuf_exceeds_max_uniform_buffer_range",
        ));
    }
    let data_len_u64 =
        u64::try_from(data_len).map_err(|_| E::RecorderStateViolation("cbuf_size_overflow"))?;
    if data_len_u64 < min_bytes {
        return Err(E::RecorderStateViolation("cbuf_buffer_too_small"));
    }
    let min_usize =
        usize::try_from(min_bytes).map_err(|_| E::RecorderStateViolation("cbuf_size_overflow"))?;
    Ok((min_bytes, min_usize))
}

fn validate_and_index_cbufs<'a>(
    cbufs: &[(ShaderStage, u32, &'a [u8])],
) -> Res<BTreeMap<(u8, u32), &'a [u8]>> {
    let mut provided = BTreeMap::new();
    for &(stage, slot, bytes) in cbufs {
        if !matches!(
            stage,
            ShaderStage::Vertex
                | ShaderStage::TessControl
                | ShaderStage::TessEval
                | ShaderStage::Geometry
                | ShaderStage::Fragment
        ) {
            return Err(E::RecorderStateViolation("unsupported_cbuf_stage"));
        }
        if provided.insert((stage.as_u8(), slot), bytes).is_some() {
            return Err(E::RecorderStateViolation("duplicate_cbuf_binding"));
        }
    }
    Ok(provided)
}

fn record_draw_invocation(
    dev: &ash::Device,
    cb: vk::CommandBuffer,
    kind: DrawKind<'_>,
    transient: &DrawTransient,
) -> Res<()> {
    match kind {
        DrawKind::Arrays {
            vertex_count,
            instance_count,
            first_vertex,
            first_instance,
        } => {
            // SAFETY: Pipeline, viewport, scissor, descriptors, and VB are bound inside rendering.
            unsafe {
                dev.cmd_draw(
                    cb,
                    vertex_count,
                    instance_count,
                    first_vertex,
                    first_instance,
                );
            }
        }
        DrawKind::Indexed {
            index_type,
            index_count,
            instance_count,
            vertex_offset,
            first_instance,
            ..
        } => {
            let (ib_buf, ib_offset) = transient
                .ib
                .ok_or(E::RecorderStateViolation("missing_index_buffer"))?;
            // SAFETY: `ib_buf` belongs to `dev` and covers the validated index range starting at `ib_offset`.
            unsafe { dev.cmd_bind_index_buffer(cb, ib_buf, ib_offset, index_type.to_vk()) };
            // SAFETY: Pipeline, viewport, scissor, descriptors, VB, and IB are bound inside rendering.
            unsafe {
                dev.cmd_draw_indexed(
                    cb,
                    index_count,
                    instance_count,
                    0,
                    vertex_offset,
                    first_instance,
                );
            }
        }
    }
    Ok(())
}

fn create_graphics_storage_image_and_mem(
    ctx: &VkHeadlessContext,
    input: &Maxwell3dStorageImageInput<'_>,
    vk_format: vk::Format,
    usage: vk::ImageUsageFlags,
) -> Res<(vk::Image, vk::DeviceMemory, vk::ImageViewType)> {
    let (image_type, view_type, flags) = tex_target_to_vk_types(input.target);
    let (h, dev) = dev_handles(ctx)?;
    let img_info = vk::ImageCreateInfo::default()
        .flags(flags)
        .image_type(image_type)
        .format(vk_format)
        .extent(vk::Extent3D {
            width: input.width,
            height: input.height,
            depth: input.depth,
        })
        .mip_levels(1)
        .array_layers(input.array_layers)
        .samples(vk::SampleCountFlags::TYPE_1)
        .tiling(vk::ImageTiling::OPTIMAL)
        .usage(usage)
        .sharing_mode(vk::SharingMode::EXCLUSIVE)
        .initial_layout(Lay::UNDEFINED);
    // SAFETY: `dev` is live and `img_info` uses validated dimensions/format.
    let image =
        unsafe { dev.create_image(&img_info, None) }.map_err(|e| vk_err("vkCreateImage", e))?;
    // SAFETY: `image` belongs to `dev`.
    let reqs = unsafe { dev.get_image_memory_requirements(image) };
    let mem_idx = match crate::resources::find_memory_type(
        &h.memory_properties,
        reqs.memory_type_bits,
        Mpf::DEVICE_LOCAL,
        true,
    ) {
        Ok(i) => i,
        Err(e) => {
            // SAFETY: Memory selection failed; `image` is unreferenced.
            unsafe { dev.destroy_image(image, None) };
            return Err(e);
        }
    };
    let alloc_info = vk::MemoryAllocateInfo::default()
        .allocation_size(reqs.size)
        .memory_type_index(mem_idx);
    // SAFETY: `mem_idx` is valid for `reqs` on `dev`.
    let memory = match unsafe { dev.allocate_memory(&alloc_info, None) } {
        Ok(m) => m,
        Err(e) => {
            // SAFETY: Allocation failed; `image` is unreferenced.
            unsafe { dev.destroy_image(image, None) };
            return Err(vk_err("vkAllocateMemory", e));
        }
    };
    // SAFETY: `image` and `memory` belong to `dev` with matching requirements.
    if let Err(e) = unsafe { dev.bind_image_memory(image, memory, 0) } {
        // SAFETY: Bind failed; destroy `image` before freeing `memory`.
        unsafe { dev.destroy_image(image, None) };
        // SAFETY: `image` was just destroyed.
        unsafe { dev.free_memory(memory, None) };
        return Err(vk_err("vkBindImageMemory", e));
    }
    Ok((image, memory, view_type))
}

fn prepare_graphics_storage_images(
    ctx: &VkHeadlessContext,
    dev: &ash::Device,
    specs: &[StorageImageBindingSpec],
    inputs: &[Maxwell3dStorageImageInput<'_>],
    host_flags: Mpf,
    transient: &mut DrawTransient,
) -> Res<Vec<(u32, vk::DescriptorImageInfo)>> {
    // TRANSFER_SRC (0x1) | TRANSFER_DST (0x2) | STORAGE (0x8) = 0xB
    const IMG_USAGE: vk::ImageUsageFlags = vk::ImageUsageFlags::from_raw(0x0000_000B);
    // TRANSFER_SRC (0x1) | TRANSFER_DST (0x2) = 0x3
    const STAGING_USAGE: BufUse = BufUse::from_raw(0x0000_0003);
    let mut seen_inputs = std::collections::BTreeSet::new();
    for input in inputs {
        if !seen_inputs.insert((input.stage.as_u8(), input.descriptor_binding)) {
            return Err(E::RecorderStateViolation("duplicate_storage_image_binding"));
        }
    }
    let ext_fmts = ctx.shader_storage_image_extended_formats_enabled();
    let mut out = Vec::with_capacity(specs.len());
    for spec in specs {
        let input = inputs
            .iter()
            .find(|i| i.stage == spec.stage && i.descriptor_binding == spec.descriptor_binding)
            .ok_or(E::RecorderStateViolation("missing_storage_image_binding"))?;
        if input.width == 0 || input.height == 0 || input.depth == 0 || input.array_layers == 0 {
            return Err(E::RecorderStateViolation("storage_image_zero_extent"));
        }
        let linear_fmt = storage_image_linear_vk_format(input.vk_format);
        let bpp = validate_storage_image_format_compat_with_caps(spec.format, linear_fmt, ext_fmts)
            .map_err(|_| E::UnsupportedPacket("unsupported_graphics_storage_image_format"))?;
        let expected_bytes = usize::try_from(input.width)
            .ok()
            .and_then(|w| w.checked_mul(usize::try_from(input.height).ok()?))
            .and_then(|px| px.checked_mul(usize::try_from(input.depth).ok()?))
            .and_then(|px| px.checked_mul(usize::try_from(input.array_layers).ok()?))
            .and_then(|px| px.checked_mul(usize::try_from(bpp).ok()?))
            .ok_or(E::RecorderStateViolation("storage_image_size_overflow"))?;
        if input.pixels.len() != expected_bytes {
            return Err(E::RecorderStateViolation("storage_image_size_mismatch"));
        }
        let (image, memory, view_type) =
            create_graphics_storage_image_and_mem(ctx, input, linear_fmt, IMG_USAGE)?;
        let view_range = vk::ImageSubresourceRange {
            aspect_mask: vk::ImageAspectFlags::COLOR,
            base_mip_level: 0,
            level_count: 1,
            base_array_layer: 0,
            layer_count: input.array_layers,
        };
        let view_info = vk::ImageViewCreateInfo::default()
            .image(image)
            .view_type(view_type)
            .format(linear_fmt)
            .subresource_range(view_range);
        // SAFETY: `image` is bound to valid device memory on `dev`.
        let view = match unsafe { dev.create_image_view(&view_info, None) } {
            Ok(v) => v,
            Err(e) => {
                // SAFETY: View creation failed; `image` is unreferenced.
                unsafe { dev.destroy_image(image, None) };
                // SAFETY: `image` is destroyed; `memory` belongs to `dev`.
                unsafe { dev.free_memory(memory, None) };
                return Err(vk_err("vkCreateImageView", e));
            }
        };
        let writable = spec.writable && input.writable;
        let staging_len = u64::try_from(expected_bytes.max(4)).unwrap_or(4);
        let staging = match if writable {
            VkBufferEntry::create_readback(ctx, staging_len, STAGING_USAGE)
        } else {
            VkBufferEntry::create(ctx, staging_len, STAGING_USAGE, host_flags, true)
        } {
            Ok(s) => s,
            Err(e) => {
                // SAFETY: Staging creation failed; roll back `view`, `image`, `memory`.
                unsafe { dev.destroy_image_view(view, None) };
                // SAFETY: `view` is destroyed; `image` is unreferenced.
                unsafe { dev.destroy_image(image, None) };
                // SAFETY: `image` is destroyed; `memory` belongs to `dev`.
                unsafe { dev.free_memory(memory, None) };
                return Err(e);
            }
        };
        let idx = transient.storage_images.len();
        transient
            .storage_images
            .push(TransientGraphicsStorageImage {
                binding: spec.descriptor_binding,
                writable: spec.writable && input.writable,
                width: input.width,
                height: input.height,
                depth: input.depth,
                array_layers: input.array_layers,
                byte_len: expected_bytes,
                image,
                memory,
                view,
                staging,
            });
        if let Some(entry) = transient.storage_images.get(idx) {
            entry.staging.write_host(ctx, input.pixels)?;
            let info = vk::DescriptorImageInfo::default()
                .image_view(entry.view)
                .image_layout(Lay::GENERAL);
            out.push((spec.descriptor_binding, info));
        }
    }
    Ok(out)
}

fn record_storage_images_upload(
    dev: &ash::Device,
    cb: vk::CommandBuffer,
    storage_images: &[TransientGraphicsStorageImage],
) {
    // SHADER_READ (0x20) | SHADER_WRITE (0x40) = 0x60
    const SHADER_RW: Acc = Acc::from_raw(0x0000_0060);
    for si in storage_images {
        let layers = si.array_layers.max(1);
        let range = vk::ImageSubresourceRange {
            aspect_mask: vk::ImageAspectFlags::COLOR,
            base_mip_level: 0,
            level_count: 1,
            base_array_layer: 0,
            layer_count: layers,
        };
        let to_dst = [vk::ImageMemoryBarrier::default()
            .src_access_mask(Acc::empty())
            .dst_access_mask(Acc::TRANSFER_WRITE)
            .old_layout(Lay::UNDEFINED)
            .new_layout(Lay::TRANSFER_DST_OPTIMAL)
            .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
            .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
            .image(si.image)
            .subresource_range(range)];
        // SAFETY: `cb` is outside a render pass; transitions storage image layers to `TRANSFER_DST_OPTIMAL`.
        unsafe {
            dev.cmd_pipeline_barrier(
                cb,
                Stg::TOP_OF_PIPE,
                Stg::TRANSFER,
                vk::DependencyFlags::empty(),
                &[],
                &[],
                &to_dst,
            );
        }
        let copy = [vk::BufferImageCopy::default()
            .image_subresource(vk::ImageSubresourceLayers {
                aspect_mask: vk::ImageAspectFlags::COLOR,
                mip_level: 0,
                base_array_layer: 0,
                layer_count: layers,
            })
            .image_extent(vk::Extent3D {
                width: si.width,
                height: si.height,
                depth: si.depth.max(1),
            })];
        // SAFETY: `si.image` is in `TRANSFER_DST_OPTIMAL` and `si.staging` holds `si.byte_len`.
        unsafe {
            dev.cmd_copy_buffer_to_image(
                cb,
                si.staging.buffer,
                si.image,
                Lay::TRANSFER_DST_OPTIMAL,
                &copy,
            );
        }
        let bar = [vk::ImageMemoryBarrier::default()
            .src_access_mask(Acc::TRANSFER_WRITE)
            .dst_access_mask(SHADER_RW)
            .old_layout(Lay::TRANSFER_DST_OPTIMAL)
            .new_layout(Lay::GENERAL)
            .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
            .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
            .image(si.image)
            .subresource_range(range)];
        // SAFETY: `cb` is outside a render pass; transitions storage image to `GENERAL`.
        unsafe {
            dev.cmd_pipeline_barrier(
                cb,
                Stg::TRANSFER,
                Stg::ALL_GRAPHICS,
                vk::DependencyFlags::empty(),
                &[],
                &[],
                &bar,
            );
        }
    }
}

fn record_storage_images_readback(
    dev: &ash::Device,
    cb: vk::CommandBuffer,
    storage_images: &[TransientGraphicsStorageImage],
) {
    for si in storage_images {
        if !si.writable {
            continue;
        }
        let layers = si.array_layers.max(1);
        let range = vk::ImageSubresourceRange {
            aspect_mask: vk::ImageAspectFlags::COLOR,
            base_mip_level: 0,
            level_count: 1,
            base_array_layer: 0,
            layer_count: layers,
        };
        let to_src = [vk::ImageMemoryBarrier::default()
            .src_access_mask(Acc::SHADER_WRITE)
            .dst_access_mask(Acc::TRANSFER_READ)
            .old_layout(Lay::GENERAL)
            .new_layout(Lay::TRANSFER_SRC_OPTIMAL)
            .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
            .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
            .image(si.image)
            .subresource_range(range)];
        // SAFETY: `cb` is outside a render pass; makes graphics shader image writes visible to transfer.
        unsafe {
            dev.cmd_pipeline_barrier(
                cb,
                Stg::ALL_GRAPHICS,
                Stg::TRANSFER,
                vk::DependencyFlags::empty(),
                &[],
                &[],
                &to_src,
            );
        }
        let copy = [vk::BufferImageCopy::default()
            .image_subresource(vk::ImageSubresourceLayers {
                aspect_mask: vk::ImageAspectFlags::COLOR,
                mip_level: 0,
                base_array_layer: 0,
                layer_count: layers,
            })
            .image_extent(vk::Extent3D {
                width: si.width,
                height: si.height,
                depth: si.depth.max(1),
            })];
        // SAFETY: `si.image` is in `TRANSFER_SRC_OPTIMAL` and `si.staging` covers `si.byte_len`.
        unsafe {
            dev.cmd_copy_image_to_buffer(
                cb,
                si.image,
                Lay::TRANSFER_SRC_OPTIMAL,
                si.staging.buffer,
                &copy,
            );
        }
        let post_bar = [host_readback_buffer_barrier(
            si.staging.buffer,
            u64::try_from(si.byte_len).unwrap_or(u64::MAX),
        )];
        // SAFETY: `cb` is outside a render pass; makes transfer write visible to host read.
        unsafe {
            dev.cmd_pipeline_barrier(
                cb,
                Stg::TRANSFER,
                Stg::HOST,
                vk::DependencyFlags::empty(),
                &[],
                &post_bar,
                &[],
            );
        }
    }
}

pub(crate) fn validate_shared_ssbo_group_bounds(
    group_len: u64,
    members: &[(ShaderStage, u32, u64, u64)],
    min_ssbo_offset_align: u64,
) -> Res<()> {
    if group_len == 0 {
        return Err(E::RecorderStateViolation("shared_ssbo_group_empty"));
    }
    if members.is_empty() {
        return Err(E::RecorderStateViolation("shared_ssbo_group_no_members"));
    }
    if group_len > MAX_SSBO_BIND_RANGE {
        return Err(E::RecorderStateViolation("ssbo_range_overflow"));
    }
    let align = min_ssbo_offset_align.max(1);
    for &(_, _, offset, range) in members {
        if !offset.is_multiple_of(align) {
            return Err(E::RecorderStateViolation("shared_ssbo_offset_unaligned"));
        }
        let end = offset
            .checked_add(range)
            .ok_or(E::RecorderStateViolation("ssbo_range_overflow"))?;
        if range == 0 || end > group_len {
            return Err(E::RecorderStateViolation("shared_ssbo_member_oob"));
        }
    }
    Ok(())
}

fn prepare_ssbo_descriptors(
    ctx: &VkHeadlessContext,
    specs: &[SsboBindingSpec],
    ssbos: &[(ShaderStage, u32, &[u8])],
    shared_ssbos: &[Maxwell3dSharedSsboGroup<'_>],
    min_ssbo_offset_align: u64,
    host_flags: Mpf,
    transient: &mut DrawTransient,
    resident_ssbos: &mut ResidentSsboBuffers,
) -> Res<Vec<(u32, vk::DescriptorBufferInfo)>> {
    let mut shared_member_map: BTreeMap<(u8, u32), vk::DescriptorBufferInfo> = BTreeMap::new();
    for group in shared_ssbos {
        let group_len = u64::try_from(group.bytes.len())
            .map_err(|_| E::RecorderStateViolation("ssbo_range_overflow"))?;
        validate_shared_ssbo_group_bounds(group_len, group.members, min_ssbo_offset_align)?;
        let sb = if group.writable {
            VkBufferEntry::create_readback(ctx, group_len, BufUse::STORAGE_BUFFER)?
        } else {
            VkBufferEntry::create(ctx, group_len, BufUse::STORAGE_BUFFER, host_flags, false)?
        };
        if let Err(e) = sb.write_host(ctx, group.bytes) {
            sb.destroy(ctx);
            return Err(e);
        }
        let vk_buf = sb.buffer;
        transient.ssbos.push((
            group.readback_binding,
            group.writable,
            group.bytes.len(),
            sb,
        ));
        for &(stage, binding, offset, range) in group.members {
            let info = vk::DescriptorBufferInfo::default()
                .buffer(vk_buf)
                .offset(offset)
                .range(range);
            if shared_member_map
                .insert((stage.as_u8(), binding), info)
                .is_some()
            {
                return Err(E::RecorderStateViolation("duplicate_shared_ssbo_member"));
            }
        }
    }

    let mut ssbo_infos = Vec::with_capacity(specs.len());
    for spec in specs {
        if let Some(&info) = shared_member_map.get(&(spec.stage.as_u8(), spec.descriptor_binding)) {
            ssbo_infos.push((spec.descriptor_binding, info));
            continue;
        }
        let (data, len_u64) =
            validate_ssbo_upload_slice(ssbos, spec.stage, spec.descriptor_binding)?;
        if !spec.writable
            && let Some(buffer) = resident_ssbos.buffer_for(ctx, data, host_flags, transient)?
        {
            let info = vk::DescriptorBufferInfo::default()
                .buffer(buffer)
                .offset(0)
                .range(len_u64);
            ssbo_infos.push((spec.descriptor_binding, info));
            continue;
        }
        let sb = if spec.writable {
            VkBufferEntry::create_readback(ctx, len_u64, BufUse::STORAGE_BUFFER)?
        } else {
            VkBufferEntry::create(ctx, len_u64, BufUse::STORAGE_BUFFER, host_flags, false)?
        };
        if let Err(e) = sb.write_host(ctx, data) {
            sb.destroy(ctx);
            return Err(e);
        }
        let info = vk::DescriptorBufferInfo::default()
            .buffer(sb.buffer)
            .offset(0)
            .range(len_u64);
        transient
            .ssbos
            .push((spec.descriptor_binding, spec.writable, data.len(), sb));
        ssbo_infos.push((spec.descriptor_binding, info));
    }
    // The addresses name this draw's request only; a later allocation may reuse them.
    resident_ssbos.draw_contents.clear();
    Ok(ssbo_infos)
}

const UPLOAD_RING_BYTES: u64 = 16 * 1024 * 1024;
const UBO_RING_ALIGN: u64 = 256;
const VERTEX_INDEX_RING_ALIGN: u64 = 16;

fn ensure_upload_ring<'a>(
    ring_slot: &'a mut Option<VkUploadStreamRing>,
    ctx: &VkHeadlessContext,
) -> Res<&'a mut VkUploadStreamRing> {
    if ring_slot.is_none() {
        *ring_slot = Some(VkUploadStreamRing::new(ctx, UPLOAD_RING_BYTES)?);
    }
    ring_slot
        .as_mut()
        .ok_or(E::RecorderStateViolation("upload_ring_missing"))
}

fn alloc_transient_buffer(
    ctx: &VkHeadlessContext,
    ring: &mut VkUploadStreamRing,
    bytes: &[u8],
    align: u64,
    fallback_usage: BufUse,
    host_flags: Mpf,
    transient: &mut DrawTransient,
) -> Res<(vk::Buffer, u64)> {
    if let Some((buf, offset)) = ring.try_alloc(bytes, align, 1, 0) {
        return Ok((buf, offset));
    }
    let len_u64 = u64::try_from(bytes.len())
        .map_err(|_| E::RecorderStateViolation("transient_buffer_size_overflow"))?;
    let entry = VkBufferEntry::create(ctx, len_u64, fallback_usage, host_flags, false)?;
    if let Err(e) = entry.write_host(ctx, bytes) {
        entry.destroy(ctx);
        return Err(e);
    }
    let buf = entry.buffer;
    transient.owned_buffers.push(entry);
    Ok((buf, 0))
}

fn create_reusable_descriptor_pool(dev: &ash::Device) -> Res<vk::DescriptorPool> {
    let pool_sizes = [
        vk::DescriptorPoolSize::default()
            .ty(vk::DescriptorType::UNIFORM_BUFFER)
            .descriptor_count(512),
        vk::DescriptorPoolSize::default()
            .ty(vk::DescriptorType::STORAGE_BUFFER)
            .descriptor_count(256),
        vk::DescriptorPoolSize::default()
            .ty(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
            .descriptor_count(512),
        vk::DescriptorPoolSize::default()
            .ty(vk::DescriptorType::STORAGE_IMAGE)
            .descriptor_count(128),
    ];
    let pool_info = vk::DescriptorPoolCreateInfo::default()
        .max_sets(64)
        .pool_sizes(&pool_sizes);
    // SAFETY: `dev` is live and `pool_sizes` lives across `vkCreateDescriptorPool`.
    unsafe { dev.create_descriptor_pool(&pool_info, None) }
        .map_err(|e| vk_err("vkCreateDescriptorPool", e))
}

#[expect(
    clippy::too_many_arguments,
    reason = "internal descriptor-set preparation helper receives UBO, SSBO, shared-SSBO, texture, and storage image inputs"
)]
fn prepare_descriptors(
    ctx: &VkHeadlessContext,
    dev: &ash::Device,
    pipe: &Maxwell3dVkPipeline,
    cbufs: &[(ShaderStage, u32, &[u8])],
    ssbos: &[(ShaderStage, u32, &[u8])],
    shared_ssbos: &[Maxwell3dSharedSsboGroup<'_>],
    storage_images: &[Maxwell3dStorageImageInput<'_>],
    bound_textures: &BTreeMap<(u8, u32), BoundTextureSlot>,
    max_uniform_buffer_range: u32,
    min_ssbo_offset_align: u64,
    ring: &mut VkUploadStreamRing,
    reusable_pool: vk::DescriptorPool,
    transient: &mut DrawTransient,
    resident_ssbos: &mut ResidentSsboBuffers,
) -> Res<Option<vk::DescriptorSet>> {
    let provided = validate_and_index_cbufs(cbufs)?;
    if pipe.cbuf_bindings.is_empty()
        && pipe.ssbo_bindings.is_empty()
        && pipe.tex2d_bindings.is_empty()
        && pipe.storage_image_bindings.is_empty()
    {
        return Ok(None);
    }
    let host_flags = Mpf::HOST_VISIBLE.bitor(Mpf::HOST_COHERENT);

    let mut buffer_infos = Vec::with_capacity(pipe.cbuf_bindings.len());
    for spec in &pipe.cbuf_bindings {
        let data = provided
            .get(&(spec.stage.as_u8(), spec.slot))
            .copied()
            .ok_or(E::RecorderStateViolation("missing_cbuf_binding"))?;
        let (upload_u64, upload_usize) =
            validate_cbuf_upload_range(data.len(), spec.min_bytes, max_uniform_buffer_range)?;
        let upload_slice = data
            .get(..upload_usize)
            .ok_or(E::RecorderStateViolation("cbuf_buffer_too_small"))?;
        let (buf, offset) = alloc_transient_buffer(
            ctx,
            ring,
            upload_slice,
            UBO_RING_ALIGN,
            BufUse::UNIFORM_BUFFER,
            host_flags,
            transient,
        )?;
        let info = vk::DescriptorBufferInfo::default()
            .buffer(buf)
            .offset(offset)
            .range(upload_u64);
        buffer_infos.push((spec.descriptor_binding, info));
    }

    let ssbo_infos = prepare_ssbo_descriptors(
        ctx,
        &pipe.ssbo_bindings,
        ssbos,
        shared_ssbos,
        min_ssbo_offset_align,
        host_flags,
        transient,
        resident_ssbos,
    )?;

    let mut image_infos = Vec::with_capacity(pipe.tex2d_bindings.len());
    for spec in &pipe.tex2d_bindings {
        let tex = bound_textures
            .get(&(spec.stage.as_u8(), spec.slot))
            .ok_or(E::RecorderStateViolation("missing_texture_2d_binding"))?;
        let info = vk::DescriptorImageInfo::default()
            .sampler(tex.sampler)
            .image_view(tex.view)
            .image_layout(tex.layout);
        image_infos.push((spec.descriptor_binding, info));
    }
    let storage_img_infos = prepare_graphics_storage_images(
        ctx,
        dev,
        &pipe.storage_image_bindings,
        storage_images,
        host_flags,
        transient,
    )?;
    allocate_and_write_set0_descriptor_set(
        dev,
        pipe,
        &buffer_infos,
        &ssbo_infos,
        &image_infos,
        &storage_img_infos,
        reusable_pool,
        transient,
    )
    .map(Some)
}

#[expect(
    clippy::too_many_arguments,
    reason = "internal descriptor-set helper accepts reusable pool alongside per-draw fallback pool"
)]
fn allocate_and_write_set0_descriptor_set(
    dev: &ash::Device,
    pipe: &Maxwell3dVkPipeline,
    buffer_infos: &[(u32, vk::DescriptorBufferInfo)],
    ssbo_infos: &[(u32, vk::DescriptorBufferInfo)],
    image_infos: &[(u32, vk::DescriptorImageInfo)],
    storage_img_infos: &[(u32, vk::DescriptorImageInfo)],
    reusable_pool: vk::DescriptorPool,
    transient: &mut DrawTransient,
) -> Res<vk::DescriptorSet> {
    let set_layouts = [pipe.descriptor_set_layout];
    let reusable_set = if reusable_pool == vk::DescriptorPool::null() {
        None
    } else {
        let alloc_info = vk::DescriptorSetAllocateInfo::default()
            .descriptor_pool(reusable_pool)
            .set_layouts(&set_layouts);
        // SAFETY: `dev`, `reusable_pool`, and `pipe.descriptor_set_layout` are valid handles.
        unsafe { dev.allocate_descriptor_sets(&alloc_info) }
            .ok()
            .and_then(|sets| sets.first().copied())
    };

    let desc_set = if let Some(set) = reusable_set {
        set
    } else {
        let mut pool_sizes = Vec::with_capacity(4);
        for (count, ty, err_tag) in [
            (
                pipe.cbuf_bindings.len(),
                vk::DescriptorType::UNIFORM_BUFFER,
                "cbuf_count_overflow",
            ),
            (
                pipe.ssbo_bindings.len(),
                vk::DescriptorType::STORAGE_BUFFER,
                "ssbo_count_overflow",
            ),
            (
                pipe.tex2d_bindings.len(),
                vk::DescriptorType::COMBINED_IMAGE_SAMPLER,
                "texture_2d_count_overflow",
            ),
            (
                pipe.storage_image_bindings.len(),
                vk::DescriptorType::STORAGE_IMAGE,
                "storage_image_count_overflow",
            ),
        ] {
            if count > 0 {
                let n = u32::try_from(count).map_err(|_| E::RecorderStateViolation(err_tag))?;
                pool_sizes.push(vk::DescriptorPoolSize::default().ty(ty).descriptor_count(n));
            }
        }
        let pool_info = vk::DescriptorPoolCreateInfo::default()
            .max_sets(1)
            .pool_sizes(&pool_sizes);
        // SAFETY: `dev` is live and `pool_sizes` lives across `vkCreateDescriptorPool`.
        let pool = unsafe { dev.create_descriptor_pool(&pool_info, None) }
            .map_err(|e| vk_err("vkCreateDescriptorPool", e))?;
        transient.desc_pool = pool;

        let alloc_info = vk::DescriptorSetAllocateInfo::default()
            .descriptor_pool(pool)
            .set_layouts(&set_layouts);
        // SAFETY: `dev`, `pool`, and `pipe.descriptor_set_layout` are valid handles.
        let sets = unsafe { dev.allocate_descriptor_sets(&alloc_info) }
            .map_err(|e| vk_err("vkAllocateDescriptorSets", e))?;
        sets.first().copied().ok_or_else(|| {
            vk_err(
                "vkAllocateDescriptorSets",
                vk::Result::ERROR_INITIALIZATION_FAILED,
            )
        })?
    };

    let mut writes: Vec<vk::WriteDescriptorSet<'_>> = Vec::with_capacity(
        buffer_infos
            .len()
            .saturating_add(ssbo_infos.len())
            .saturating_add(image_infos.len())
            .saturating_add(storage_img_infos.len()),
    );
    for (binding, buf_info) in buffer_infos {
        writes.push(
            vk::WriteDescriptorSet::default()
                .dst_set(desc_set)
                .dst_binding(*binding)
                .descriptor_type(vk::DescriptorType::UNIFORM_BUFFER)
                .buffer_info(std::slice::from_ref(buf_info)),
        );
    }
    for (binding, sb_info) in ssbo_infos {
        writes.push(
            vk::WriteDescriptorSet::default()
                .dst_set(desc_set)
                .dst_binding(*binding)
                .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                .buffer_info(std::slice::from_ref(sb_info)),
        );
    }
    for (binding, img_info) in image_infos {
        writes.push(
            vk::WriteDescriptorSet::default()
                .dst_set(desc_set)
                .dst_binding(*binding)
                .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
                .image_info(std::slice::from_ref(img_info)),
        );
    }
    for (binding, si_info) in storage_img_infos {
        writes.push(
            vk::WriteDescriptorSet::default()
                .dst_set(desc_set)
                .dst_binding(*binding)
                .descriptor_type(vk::DescriptorType::STORAGE_IMAGE)
                .image_info(std::slice::from_ref(si_info)),
        );
    }
    // SAFETY: `desc_set`, buffers, and image views/samplers are valid and idle.
    unsafe { dev.update_descriptor_sets(&writes, &[]) };
    Ok(desc_set)
}

/// Binds the bindless heap at set 1 when `pipe` reads it.
fn bind_bindless_heap(
    dev: &ash::Device,
    cb: vk::CommandBuffer,
    pipe: &Maxwell3dVkPipeline,
    heap: Option<&BindlessHeap>,
) {
    if let Some(heap) = heap
        && pipe.uses_bindless_heap()
    {
        // SAFETY: `cb` is recording; `heap.set` was allocated from a layout identically defined
        // to `pipe`'s set 1 layout, and the heap was synced before this draw was recorded.
        unsafe {
            dev.cmd_bind_descriptor_sets(
                cb,
                vk::PipelineBindPoint::GRAPHICS,
                pipe.pipeline_layout,
                viberden_shader::BINDLESS_HEAP_SET,
                &[heap.set],
                &[],
            );
        }
    }
}

fn upload_transient_vertex_buffers(
    ctx: &VkHeadlessContext,
    layout: &Maxwell3dVertexLayout,
    vertex_buffers: &[(u32, &[u8])],
    host_flags: Mpf,
    ring: &mut VkUploadStreamRing,
    transient: &mut DrawTransient,
) -> Res<()> {
    if layout.attributes.is_empty() {
        return Ok(());
    }
    for stream in &layout.streams {
        let bytes = find_vertex_buffer_bytes(vertex_buffers, stream.binding)
            .filter(|b| !b.is_empty())
            .unwrap_or(&DUMMY_ZERO_VERTEX_INDEX_BYTES);
        let (buf, offset) = alloc_transient_buffer(
            ctx,
            ring,
            bytes,
            VERTEX_INDEX_RING_ALIGN,
            BufUse::VERTEX_BUFFER,
            host_flags,
            transient,
        )?;
        let size_bytes = u64::try_from(bytes.len())
            .map_err(|_| E::RecorderStateViolation("invalid_maxwell_vertex_buffer_size"))?;
        transient
            .vbs
            .push((stream.binding, buf, offset, size_bytes));
    }
    Ok(())
}

fn host_readback_buffer_barrier(buffer: vk::Buffer, size: u64) -> vk::BufferMemoryBarrier<'static> {
    vk::BufferMemoryBarrier::default()
        .src_access_mask(Acc::TRANSFER_WRITE)
        .dst_access_mask(Acc::HOST_READ)
        .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
        .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
        .buffer(buffer)
        .size(size)
}

/// Validates that every SPIR-V `GroupNonUniform*` subgroup capability declared in `spirv` is
/// supported by the physical device's `VkPhysicalDeviceSubgroupProperties` for `stage`.
pub(crate) fn validate_spirv_subgroup_caps(
    spirv: &[u32],
    stage: ShaderStage,
    min_subgroup_size: u32,
    subgroup_size: u32,
    supported_ops: vk::SubgroupFeatureFlags,
    supported_stages: vk::ShaderStageFlags,
) -> Res<()> {
    const OP_CAPABILITY: u32 = 17;
    const CAP_GROUP_NON_UNIFORM: u32 = 61;
    const CAP_GROUP_NON_UNIFORM_VOTE: u32 = 62;
    const CAP_GROUP_NON_UNIFORM_ARITHMETIC: u32 = 63;
    const CAP_GROUP_NON_UNIFORM_BALLOT: u32 = 64;
    const CAP_GROUP_NON_UNIFORM_SHUFFLE: u32 = 65;
    const CAP_GROUP_NON_UNIFORM_SHUFFLE_RELATIVE: u32 = 66;
    const CAP_GROUP_NON_UNIFORM_CLUSTERED: u32 = 67;
    const CAP_GROUP_NON_UNIFORM_QUAD: u32 = 68;

    let mut required_ops = vk::SubgroupFeatureFlags::empty();
    let mut pos = 5usize;
    while let Some(&header) = spirv.get(pos) {
        let wc = usize::try_from(header >> 16).unwrap_or(0);
        if wc == 0 {
            break;
        }
        if (header & 0xFFFF) == OP_CAPABILITY
            && wc >= 2
            && let Some(&cap) = spirv.get(pos.saturating_add(1))
        {
            match cap {
                CAP_GROUP_NON_UNIFORM => required_ops |= vk::SubgroupFeatureFlags::BASIC,
                CAP_GROUP_NON_UNIFORM_VOTE => required_ops |= vk::SubgroupFeatureFlags::VOTE,
                CAP_GROUP_NON_UNIFORM_ARITHMETIC => {
                    required_ops |= vk::SubgroupFeatureFlags::ARITHMETIC;
                }
                CAP_GROUP_NON_UNIFORM_BALLOT => required_ops |= vk::SubgroupFeatureFlags::BALLOT,
                CAP_GROUP_NON_UNIFORM_SHUFFLE => required_ops |= vk::SubgroupFeatureFlags::SHUFFLE,
                CAP_GROUP_NON_UNIFORM_SHUFFLE_RELATIVE => {
                    required_ops |= vk::SubgroupFeatureFlags::SHUFFLE_RELATIVE;
                }
                CAP_GROUP_NON_UNIFORM_CLUSTERED => {
                    required_ops |= vk::SubgroupFeatureFlags::CLUSTERED;
                }
                CAP_GROUP_NON_UNIFORM_QUAD => required_ops |= vk::SubgroupFeatureFlags::QUAD,
                _ => {}
            }
        }
        pos = pos.saturating_add(wc);
    }
    if required_ops.is_empty() {
        return Ok(());
    }
    if min_subgroup_size < 32
        || !min_subgroup_size.is_power_of_two()
        || subgroup_size < min_subgroup_size
        || !subgroup_size.is_power_of_two()
    {
        return Err(E::MissingBaselineFeature(
            "VkPhysicalDeviceSubgroupSizeControlProperties::minSubgroupSize and subgroupSize must be powers of two >= 32",
        ));
    }
    let stage_flag = match stage {
        ShaderStage::Vertex => vk::ShaderStageFlags::VERTEX,
        ShaderStage::TessControl => vk::ShaderStageFlags::TESSELLATION_CONTROL,
        ShaderStage::TessEval => vk::ShaderStageFlags::TESSELLATION_EVALUATION,
        ShaderStage::Geometry => vk::ShaderStageFlags::GEOMETRY,
        ShaderStage::Fragment => vk::ShaderStageFlags::FRAGMENT,
        ShaderStage::Compute => vk::ShaderStageFlags::COMPUTE,
        _ => vk::ShaderStageFlags::empty(),
    };
    if stage_flag.is_empty() || !supported_stages.contains(stage_flag) {
        return Err(E::MissingBaselineFeature(
            "VkPhysicalDeviceSubgroupProperties::supportedStages lacks active shader stage",
        ));
    }
    if !supported_ops.contains(required_ops) {
        return Err(E::MissingBaselineFeature(
            "VkPhysicalDeviceSubgroupProperties::supportedOperations lacks required subgroup ops",
        ));
    }
    Ok(())
}

fn validate_graphics_subgroup_caps(
    spirv: &StageSpirvSet<'_>,
    limits: &Maxwell3dDeviceLimits,
) -> Res<()> {
    for (stage, words_opt) in [
        (ShaderStage::Vertex, Some(spirv.vs)),
        (ShaderStage::TessControl, spirv.tcs),
        (ShaderStage::TessEval, spirv.tes),
        (ShaderStage::Geometry, spirv.gs),
        (ShaderStage::Fragment, Some(spirv.fs)),
    ] {
        if let Some(words) = words_opt {
            validate_spirv_subgroup_caps(
                words,
                stage,
                limits.min_subgroup_size,
                limits.subgroup_size,
                limits.subgroup_supported_operations,
                limits.subgroup_supported_stages,
            )?;
        }
    }
    Ok(())
}

fn validate_storage_image_feature_gates(
    bindings: &[StorageImageBindingSpec],
    limits: &Maxwell3dDeviceLimits,
) -> Res<()> {
    if bindings.is_empty() {
        return Ok(());
    }
    if bindings
        .iter()
        .any(|s| s.writable && s.stage == ShaderStage::Fragment)
        && !limits.fragment_stores_and_atomics
    {
        return Err(E::MissingBaselineFeature(
            "Vulkan 1.0 fragmentStoresAndAtomics required for writable FS storage image",
        ));
    }
    if bindings.iter().any(|s| {
        s.writable
            && matches!(
                s.stage,
                ShaderStage::Vertex
                    | ShaderStage::TessControl
                    | ShaderStage::TessEval
                    | ShaderStage::Geometry
            )
    }) && !limits.vertex_pipeline_stores_and_atomics
    {
        return Err(E::MissingBaselineFeature(
            "Vulkan 1.0 vertexPipelineStoresAndAtomics required for writable pre-fragment storage image",
        ));
    }
    if bindings
        .iter()
        .any(|s| s.readable && s.format == viberden_shader::ir::StorageImageFormat::Unknown)
        && !limits.storage_image_read_without_format
    {
        return Err(E::MissingBaselineFeature(
            "Vulkan 1.0 shaderStorageImageReadWithoutFormat required for formatless storage image read",
        ));
    }
    if bindings
        .iter()
        .any(|s| s.writable && s.format == viberden_shader::ir::StorageImageFormat::Unknown)
        && !limits.storage_image_write_without_format
    {
        return Err(E::MissingBaselineFeature(
            "Vulkan 1.0 shaderStorageImageWriteWithoutFormat required for formatless storage image write",
        ));
    }
    if bindings.iter().any(|s| s.format.needs_extended_formats())
        && !limits.storage_image_extended_formats
    {
        return Err(E::MissingBaselineFeature(
            "Vulkan 1.0 shaderStorageImageExtendedFormats required for extended storage image format",
        ));
    }
    Ok(())
}

fn validate_ssbo_feature_gates(
    ssbo_bindings: &[SsboBindingSpec],
    limits: &Maxwell3dDeviceLimits,
) -> Res<()> {
    if ssbo_bindings.is_empty() {
        return Ok(());
    }
    if !limits.robust_buffer_access2 {
        return Err(E::MissingBaselineFeature(
            "VK_EXT_robustness2::robustBufferAccess2 required for SSBO bindings",
        ));
    }
    if ssbo_bindings
        .iter()
        .any(|s| s.writable && s.stage == ShaderStage::Fragment)
        && !limits.fragment_stores_and_atomics
    {
        return Err(E::MissingBaselineFeature(
            "Vulkan 1.0 fragmentStoresAndAtomics required for writable FS SSBO",
        ));
    }
    if ssbo_bindings.iter().any(|s| {
        s.writable
            && matches!(
                s.stage,
                ShaderStage::Vertex
                    | ShaderStage::TessControl
                    | ShaderStage::TessEval
                    | ShaderStage::Geometry
            )
    }) && !limits.vertex_pipeline_stores_and_atomics
    {
        return Err(E::MissingBaselineFeature(
            "Vulkan 1.0 vertexPipelineStoresAndAtomics required for writable pre-fragment SSBO",
        ));
    }
    Ok(())
}

fn validate_ssbo_upload_slice<'a>(
    ssbos: &'a [(ShaderStage, u32, &'a [u8])],
    stage: ShaderStage,
    descriptor_binding: u32,
) -> Res<(&'a [u8], u64)> {
    let data = ssbos
        .iter()
        .find(|(st, bnd, _)| *st == stage && *bnd == descriptor_binding)
        .map(|(_, _, bytes)| *bytes)
        .ok_or(E::RecorderStateViolation("missing_ssbo_binding"))?;
    let len_u64 = u64::try_from(data.len())
        .map_err(|_| E::RecorderStateViolation("ssbo_buffer_size_overflow"))?;
    if len_u64 == 0 || len_u64 > MAX_SSBO_BIND_RANGE {
        return Err(E::RecorderStateViolation("ssbo_buffer_range_invalid"));
    }
    Ok((data, len_u64))
}

fn ssbo_write_memory_barrier() -> vk::MemoryBarrier2<'static> {
    vk::MemoryBarrier2::default()
        .src_stage_mask(vk::PipelineStageFlags2::ALL_GRAPHICS)
        .src_access_mask(vk::AccessFlags2::SHADER_STORAGE_WRITE)
        .dst_stage_mask(vk::PipelineStageFlags2::ALL_GRAPHICS | vk::PipelineStageFlags2::HOST)
        .dst_access_mask(
            vk::AccessFlags2::SHADER_STORAGE_READ
                | vk::AccessFlags2::SHADER_STORAGE_WRITE
                | vk::AccessFlags2::HOST_READ,
        )
}

fn cmd_ssbo_write_barrier_if_needed(
    dev: &ash::Device,
    cb: vk::CommandBuffer,
    ssbos: &[(u32, bool, usize, VkBufferEntry)],
) {
    if !ssbos.iter().any(|(_, writable, _, _)| *writable) {
        return;
    }
    let mem_barrier = [ssbo_write_memory_barrier()];
    let dep_info = vk::DependencyInfo::default().memory_barriers(&mem_barrier);
    // SAFETY: `dev` enables Vulkan 1.3 `synchronization2` and `cb` is outside dynamic rendering.
    unsafe { dev.cmd_pipeline_barrier2(cb, &dep_info) };
}

fn resident_layout_sync(layout: Lay) -> (vk::PipelineStageFlags2, vk::AccessFlags2) {
    match layout {
        Lay::UNDEFINED => (vk::PipelineStageFlags2::TOP_OF_PIPE, vk::AccessFlags2::NONE),
        Lay::COLOR_ATTACHMENT_OPTIMAL => (
            vk::PipelineStageFlags2::COLOR_ATTACHMENT_OUTPUT,
            vk::AccessFlags2::COLOR_ATTACHMENT_READ | vk::AccessFlags2::COLOR_ATTACHMENT_WRITE,
        ),
        Lay::DEPTH_STENCIL_ATTACHMENT_OPTIMAL => (
            vk::PipelineStageFlags2::EARLY_FRAGMENT_TESTS
                | vk::PipelineStageFlags2::LATE_FRAGMENT_TESTS,
            vk::AccessFlags2::DEPTH_STENCIL_ATTACHMENT_READ
                | vk::AccessFlags2::DEPTH_STENCIL_ATTACHMENT_WRITE,
        ),
        Lay::SHADER_READ_ONLY_OPTIMAL | Lay::DEPTH_STENCIL_READ_ONLY_OPTIMAL => (
            vk::PipelineStageFlags2::VERTEX_SHADER | vk::PipelineStageFlags2::FRAGMENT_SHADER,
            vk::AccessFlags2::SHADER_SAMPLED_READ,
        ),
        Lay::TRANSFER_SRC_OPTIMAL => (
            vk::PipelineStageFlags2::TRANSFER,
            vk::AccessFlags2::TRANSFER_READ,
        ),
        Lay::TRANSFER_DST_OPTIMAL => (
            vk::PipelineStageFlags2::TRANSFER,
            vk::AccessFlags2::TRANSFER_WRITE,
        ),
        _ => (
            vk::PipelineStageFlags2::ALL_COMMANDS,
            vk::AccessFlags2::MEMORY_READ | vk::AccessFlags2::MEMORY_WRITE,
        ),
    }
}

fn cmd_resident_surface_barrier(
    dev: &ash::Device,
    cb: vk::CommandBuffer,
    image: vk::Image,
    aspect_mask: vk::ImageAspectFlags,
    old_layout: Lay,
    new_layout: Lay,
) {
    let (src_stage, src_access) = resident_layout_sync(old_layout);
    let (dst_stage, dst_access) = resident_layout_sync(new_layout);
    let img_barrier = [vk::ImageMemoryBarrier2::default()
        .src_stage_mask(src_stage)
        .src_access_mask(src_access)
        .dst_stage_mask(dst_stage)
        .dst_access_mask(dst_access)
        .old_layout(old_layout)
        .new_layout(new_layout)
        .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
        .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
        .image(image)
        .subresource_range(vk::ImageSubresourceRange {
            aspect_mask,
            base_mip_level: 0,
            level_count: 1,
            base_array_layer: 0,
            layer_count: 1,
        })];
    let dep_info = vk::DependencyInfo::default().image_memory_barriers(&img_barrier);
    // SAFETY: `dev` enables Vulkan 1.3 `synchronization2` and `cb` is outside dynamic rendering.
    unsafe { dev.cmd_pipeline_barrier2(cb, &dep_info) };
}

#[derive(Clone, Copy)]
pub(crate) enum DrawKind<'a> {
    Arrays {
        vertex_count: u32,
        instance_count: u32,
        first_vertex: u32,
        first_instance: u32,
    },
    Indexed {
        indices: &'a [u8],
        index_type: Maxwell3dIndexType,
        index_count: u32,
        instance_count: u32,
        first_index: u32,
        vertex_offset: i32,
        first_instance: u32,
    },
}

pub(crate) struct FusedDrawRequest<'a> {
    pub initial_rt_pixels: &'a [Vec<u8>],
    pub depth_format: MaxwellDepthFormat,
    pub initial_depth: Option<&'a [u8]>,
    pub(crate) depth_u24_high_byte_zeroed: bool,
    pub initial_stencil: Option<&'a [u8]>,
    pub textures: &'a [(ShaderStage, u32, Maxwell3dTextureUpload<'a>, u64)],
    /// Bindless heap content when a stage reads the heap.
    pub(crate) heap: Option<HeapDrawInput<'a>>,
    pub desc: &'a Maxwell3dDrawDesc<'a>,
    pub tessellation: Option<Maxwell3dTessellationStages<'a>>,
    pub extra_blend_states: &'a [BlendState],
    pub ssbos: &'a [(ShaderStage, u32, &'a [u8])],
    pub shared_ssbos: &'a [Maxwell3dSharedSsboGroup<'a>],
    pub storage_images: &'a [Maxwell3dStorageImageInput<'a>],
    pub kind: DrawKind<'a>,
    pub readback_color_count: usize,
    pub readback_depth: bool,
    pub readback_stencil: bool,
    pub readback_rt_bufs: Vec<Vec<u8>>,
    pub readback_depth_buf: Option<Vec<u8>>,
    pub readback_stencil_buf: Option<Vec<u8>>,
}

pub(crate) struct FusedDrawOutput {
    pub color_raw: Vec<Vec<u8>>,
    pub depth: Option<Vec<u8>>,
    pub stencil: Option<Vec<u8>>,
    pub ssbo_readbacks: Vec<(u32, Vec<u8>)>,
    pub storage_image_readbacks: Vec<(u32, Vec<u8>)>,
}

/// Source for a resident RT/ZETA sampled as a 2D texture in a draw (`Lote 3C-1`).
#[derive(Debug, Clone)]
pub(crate) enum ResidentTexSource {
    /// Sample directly from the resident `VkImage` (not an active write target of this draw).
    Direct {
        surface_key: ResidentSurfaceKey,
        vk_format: vk::Format,
        aspect: vk::ImageAspectFlags,
        swizzle: [vk::ComponentSwizzle; 4],
    },
    /// Bound as an active write target of this draw: copy GPU-to-GPU via `vkCmdCopyImage` first.
    FeedbackCopy {
        surface_key: ResidentSurfaceKey,
        vk_format: vk::Format,
        aspect: vk::ImageAspectFlags,
        swizzle: [vk::ComponentSwizzle; 4],
    },
}

/// Resident RT/ZETA bound as a texture slot in a draw (`Lote 3C-1`).
#[derive(Debug, Clone)]
pub(crate) struct ResidentTexBinding {
    pub(crate) stage: ShaderStage,
    pub(crate) slot: u32,
    pub(crate) sampler: Maxwell3dSamplerConfig,
    pub(crate) source: ResidentTexSource,
    /// `TYPE_2D`, or `TYPE_2D_ARRAY` when the shader samples the surface as an array.
    pub(crate) view_type: vk::ImageViewType,
}

const MAX_BATCHED_RESIDENT_OPS: u32 = 64;
const MIN_BATCH_RING_HEADROOM_BYTES: u64 = 2 * 1024 * 1024;

type PendingCoherenceCommit = (
    ResidentSurfaceKey,
    Option<u64>,
    Arc<[(PageIndex, ContentEpoch)]>,
);

/// Lightweight snapshot of a resident surface entry for sink-side RT-as-texture & hit checks.
#[derive(Debug, Clone)]
pub(crate) struct ResidentSurfaceSnapshot {
    pub(crate) key: ResidentSurfaceKey,
    pub(crate) base_format: vk::Format,
    pub(crate) dirty_on_gpu: bool,
    pub(crate) region_write_epoch: Option<u64>,
    pub(crate) page_stamps: Arc<[(PageIndex, ContentEpoch)]>,
    pub(crate) footprint_bytes: usize,
    pub(crate) last_used_seq: u64,
}

/// Color RT clear parameters for [`Maxwell3dVkSession::resident_clear_surface`].
pub(crate) struct ResidentClearColorReq<'a> {
    pub(crate) key: ResidentSurfaceKey,
    pub(crate) vk_format: vk::Format,
    pub(crate) rt_format: MaxwellRtFormat,
    pub(crate) clear_color: Maxwell3dClearColor,
    pub(crate) initial_pixels: Option<&'a [u8]>,
    pub(crate) clear_rect: Option<Maxwell3dScissor>,
    pub(crate) packing_meta: ResidentSurfacePackingMeta,
    pub(crate) region_write_epoch: Option<u64>,
    pub(crate) page_stamps: Arc<[(PageIndex, ContentEpoch)]>,
}

/// Depth/stencil ZETA clear parameters for [`Maxwell3dVkSession::resident_clear_surface`].
pub(crate) struct ResidentClearZetaReq<'a> {
    pub(crate) key: ResidentSurfaceKey,
    pub(crate) depth_format: MaxwellDepthFormat,
    pub(crate) clear_depth: Option<f32>,
    pub(crate) clear_stencil: Option<u8>,
    pub(crate) initial_depth: Option<&'a [u8]>,
    pub(crate) initial_stencil: Option<&'a [u8]>,
    pub(crate) clear_rect: Option<Maxwell3dScissor>,
    pub(crate) packing_meta: ResidentSurfacePackingMeta,
    pub(crate) region_write_epoch: Option<u64>,
    pub(crate) page_stamps: Arc<[(PageIndex, ContentEpoch)]>,
}

/// `(color_id_gen_newly_dirty, zeta_id_gen_newly_dirty, dirty_surface_count)` returned by resident clear.
pub(crate) type ResidentClearResult = (Option<(u64, u64, bool)>, Option<(u64, u64, bool)>, u64);

/// `(primary_color_or_depth_bytes, optional_stencil_bytes)` returned by resident surface readback.
pub(crate) type ResidentSurfaceReadbackBytes = (Vec<u8>, Option<Vec<u8>>);

/// Parameters for [`Maxwell3dVkSession::resident_blit_2d`].
pub(crate) struct ResidentBlit2dReq<'a> {
    pub(crate) src_key: ResidentSurfaceKey,
    pub(crate) src_vk_format: vk::Format,
    pub(crate) initial_src: Option<&'a [u8]>,
    pub(crate) src_packing_meta: ResidentSurfacePackingMeta,
    pub(crate) src_region_write_epoch: Option<u64>,
    pub(crate) src_page_stamps: Arc<[(PageIndex, ContentEpoch)]>,
    pub(crate) dst_key: ResidentSurfaceKey,
    pub(crate) dst_vk_format: vk::Format,
    pub(crate) initial_dst: Option<&'a [u8]>,
    pub(crate) dst_packing_meta: ResidentSurfacePackingMeta,
    pub(crate) dst_region_write_epoch: Option<u64>,
    pub(crate) dst_page_stamps: Arc<[(PageIndex, ContentEpoch)]>,
    pub(crate) src_offsets: [vk::Offset3D; 2],
    pub(crate) dst_offsets: [vk::Offset3D; 2],
    pub(crate) filter: vk::Filter,
}

/// Outcome of [`Maxwell3dVkSession::mark_resident_surface_clean`] after landing a dirty surface.
pub(crate) enum MarkCleanOutcome {
    Cleaned,
    StillDirtyMismatch,
    NotFound,
}

/// `(dst_image_id, dst_producer_gen, newly_dirty, dirty_surface_count)` returned by resident 2D blit.
pub(crate) type ResidentBlit2dResult = (u64, u64, bool, u64);

type ZetaUploadBufs = (
    ResidentSurfaceKey,
    Option<vk::Buffer>,
    Option<vk::Buffer>,
    u32,
    u32,
);

/// Per-RT attachment descriptor for [`Maxwell3dVkSession::execute_resident_draw`].
pub(crate) struct ResidentRtAttachmentReq {
    pub(crate) key: ResidentSurfaceKey,
    pub(crate) rt_format: MaxwellRtFormat,
    pub(crate) vk_format: vk::Format,
    pub(crate) initial_pixels: Option<Vec<u8>>,
    pub(crate) packing_meta: ResidentSurfacePackingMeta,
    pub(crate) region_write_epoch: Option<u64>,
    pub(crate) page_stamps: Arc<[(PageIndex, ContentEpoch)]>,
}

/// Depth/stencil ZETA attachment descriptor for [`Maxwell3dVkSession::execute_resident_draw`].
pub(crate) struct ResidentZetaAttachmentReq {
    pub(crate) key: ResidentSurfaceKey,
    pub(crate) depth_format: MaxwellDepthFormat,
    pub(crate) initial_depth: Option<Vec<u8>>,
    pub(crate) initial_stencil: Option<Vec<u8>>,
    pub(crate) packing_meta: ResidentSurfacePackingMeta,
    pub(crate) region_write_epoch: Option<u64>,
    pub(crate) page_stamps: Arc<[(PageIndex, ContentEpoch)]>,
}

/// Bindless heap content of one draw, built by the sink from the TIC/TSC pools.
pub(crate) struct HeapDrawInput<'a> {
    /// Decoded heap textures by TIC index.
    pub(crate) textures: &'a [(u32, Maxwell3dTextureUpload<'a>, u64)],
    /// Resident render targets sampled through the heap (`slot` is the TIC index).
    pub(crate) resident_bindings: Vec<ResidentTexBinding>,
    /// Samplers by TSC index.
    pub(crate) samplers: &'a [(u32, Maxwell3dSamplerConfig)],
}

impl HeapDrawInput<'_> {
    /// `(tic, heap binding)` of every populated slot, sorted by TIC index.
    fn bindings(&self) -> Vec<(u32, u32)> {
        let mut out: Vec<(u32, u32)> = self
            .textures
            .iter()
            .filter_map(|(tic, upload, _)| upload.target.heap_binding().map(|b| (*tic, b)))
            .chain(self.resident_bindings.iter().filter_map(|r| {
                crate::bindless_heap::heap_binding_for_view_type(r.view_type).map(|b| (r.slot, b))
            }))
            .collect();
        out.sort_unstable_by_key(|&(tic, _)| tic);
        out.dedup_by_key(|&mut (tic, _)| tic);
        out
    }

    /// Populated TIC indices, sorted.
    fn tics(&self) -> Vec<u32> {
        self.bindings().into_iter().map(|(tic, _)| tic).collect()
    }
}

/// Draw request for [`Maxwell3dVkSession::execute_resident_draw`].
pub(crate) struct ResidentDrawRequest<'a> {
    pub(crate) rts: Vec<ResidentRtAttachmentReq>,
    pub(crate) zeta: Option<ResidentZetaAttachmentReq>,
    /// Render area `(width, height)` used when both `rts` and `zeta` are absent (targetless draws).
    pub(crate) fallback_render_extent: (u32, u32),
    pub(crate) resident_textures: Vec<ResidentTexBinding>,
    pub(crate) normal_textures: &'a [(ShaderStage, u32, Maxwell3dTextureUpload<'a>, u64)],
    /// Bindless heap content when a stage reads the heap.
    pub(crate) heap: Option<HeapDrawInput<'a>>,
    pub(crate) desc: &'a Maxwell3dDrawDesc<'a>,
    pub(crate) tessellation: Option<Maxwell3dTessellationStages<'a>>,
    pub(crate) extra_blend_states: &'a [BlendState],
    pub(crate) ssbos: &'a [(ShaderStage, u32, &'a [u8])],
    pub(crate) shared_ssbos: &'a [Maxwell3dSharedSsboGroup<'a>],
    pub(crate) storage_images: &'a [Maxwell3dStorageImageInput<'a>],
    pub(crate) kind: DrawKind<'a>,
}

/// Result of [`Maxwell3dVkSession::execute_resident_draw`].
pub(crate) struct ResidentDrawOutput {
    pub(crate) rt_ids: Vec<(u64, u64, bool)>,
    pub(crate) zeta_id: Option<(u64, u64, bool)>,
    pub(crate) ssbo_readbacks: Vec<(u32, Vec<u8>)>,
    pub(crate) storage_image_readbacks: Vec<(u32, Vec<u8>)>,
}

/// Readback payload for a dirty resident surface being landed to guest RAM.
pub(crate) struct DirtySurfaceReadback {
    pub(crate) key: ResidentSurfaceKey,
    pub(crate) image_id: u64,
    pub(crate) producer_gen: u64,
    pub(crate) packing_meta: ResidentSurfacePackingMeta,
    pub(crate) color_or_depth_bytes: Vec<u8>,
    pub(crate) stencil_bytes: Option<Vec<u8>>,
}

/// Read-only guest storage buffers kept on the device by content, so a range the guest did not
/// write is uploaded once instead of once per draw (`SsboBytes::content_id`).
#[derive(Default)]
pub(crate) struct ResidentSsboBuffers {
    /// This draw's slices that name cached content, by `(data address, len)`. The request owning
    /// those bytes outlives the draw; the map is set before the draw and cleared once its
    /// descriptors are prepared.
    draw_contents: HashMap<(usize, usize), u64>,
    buffers: HashMap<(u64, usize), ResidentSsboBuffer>,
    total_bytes: u64,
    seq: u64,
}

struct ResidentSsboBuffer {
    entry: VkBufferEntry,
    last_used: u64,
}

impl ResidentSsboBuffers {
    pub(crate) fn note_draw_contents(&mut self, contents: impl IntoIterator<Item = (usize, usize, u64)>) {
        self.seq = self.seq.saturating_add(1);
        self.draw_contents.clear();
        self.draw_contents
            .extend(contents.into_iter().map(|(addr, len, id)| ((addr, len), id)));
    }

    /// The device buffer holding `data` when it names cached content, uploading it on first use.
    /// Buffers collected to make room are destroyed with this draw's transient resources, after
    /// the GPU work that may still read them.
    fn buffer_for(
        &mut self,
        ctx: &VkHeadlessContext,
        data: &[u8],
        host_flags: Mpf,
        transient: &mut DrawTransient,
    ) -> Res<Option<vk::Buffer>> {
        let Some(&content_id) = self.draw_contents.get(&(data.as_ptr() as usize, data.len())) else {
            return Ok(None);
        };
        let key = (content_id, data.len());
        let seq = self.seq;
        if let Some(buf) = self.buffers.get_mut(&key) {
            buf.last_used = seq;
            return Ok(Some(buf.entry.buffer));
        }
        let len = u64::try_from(data.len())
            .map_err(|_| E::RecorderStateViolation("ssbo_range_overflow"))?;
        let budget = CacheBudget::buffers_from_device_local(
            ctx.handles()
                .map_or(0, |h| crate::context::sum_device_local_vram_bytes(&h.memory_properties)),
        );
        for victim in collect_lru(
            budget,
            self.total_bytes,
            len,
            self.buffers
                .iter()
                .filter(|(_, b)| b.last_used != seq)
                .map(|(k, b)| (*k, b.last_used, b.entry.size_bytes)),
        ) {
            if let Some(removed) = self.buffers.remove(&victim) {
                self.total_bytes = self.total_bytes.saturating_sub(removed.entry.size_bytes);
                transient.owned_buffers.push(removed.entry);
            }
        }
        let entry = VkBufferEntry::create(ctx, len, BufUse::STORAGE_BUFFER, host_flags, false)?;
        if let Err(e) = entry.write_host(ctx, data) {
            entry.destroy(ctx);
            return Err(e);
        }
        let buffer = entry.buffer;
        self.total_bytes = self.total_bytes.saturating_add(len);
        self.buffers.insert(
            key,
            ResidentSsboBuffer {
                entry,
                last_used: seq,
            },
        );
        Ok(Some(buffer))
    }

    fn destroy(&mut self, ctx: &VkHeadlessContext) {
        for (_, buf) in self.buffers.drain() {
            buf.entry.destroy(ctx);
        }
        self.draw_contents.clear();
        self.total_bytes = 0;
    }
}

struct ResidentTextureEntry {
    image: ResidentTextureImage,
    last_used: u64,
}

struct FusedRtUpload {
    attachment_index: usize,
    image: vk::Image,
    old_layout: Lay,
    width: u32,
    height: u32,
}

struct FusedDsUpload {
    depth_uploaded: bool,
    stencil_uploaded: bool,
    image: vk::Image,
    old_layout: Lay,
    width: u32,
    height: u32,
}

struct FusedTexUpload {
    image: vk::Image,
    staging_idx: Option<usize>,
    aspect: vk::ImageAspectFlags,
    mip_levels: u32,
    array_layers: u32,
    mip_regions: Vec<Maxwell3dMipCopyRegion>,
}

struct FusedReadbackPlan {
    color_targets: Vec<(usize, u64, usize)>,
    depth_rb: Option<(u64, usize)>,
    stencil_rb: Option<(u64, usize)>,
}

fn ensure_staging_buffer<'a>(
    slot: &'a mut Option<VkBufferEntry>,
    ctx: &VkHeadlessContext,
    min_size: u64,
    usage: BufUse,
    readback: bool,
) -> Res<&'a VkBufferEntry> {
    let alloc_size = min_size.max(1);
    let needs_new = match slot.as_ref() {
        Some(buf) => buf.size_bytes < alloc_size,
        None => true,
    };
    if needs_new {
        if let Some(old) = slot.take() {
            old.destroy(ctx);
        }
        let buf = if readback {
            VkBufferEntry::create_readback(ctx, alloc_size, usage)?
        } else {
            let host_flags = Mpf::HOST_VISIBLE.bitor(Mpf::HOST_COHERENT);
            VkBufferEntry::create(ctx, alloc_size, usage, host_flags, false)?
        };
        *slot = Some(buf);
    }
    slot.as_ref().ok_or_else(finished_err)
}

pub(crate) const DEPTH_FALLBACK_D24_VIA_D32_LOG: &str = "[VkDepthFallback] logical=D24UnormS8Uint physical=D32_SFLOAT_S8_UINT reason=d24_unorm_s8_unsupported";
pub(crate) const DEPTH_FALLBACK_D24_EARLY_Z_UNQUANTIZED_LOG: &str = "[VkDepthFallback] logical=D24UnormS8Uint physical=D32_SFLOAT_S8_UINT reason=mandated_early_z_omits_frag_depth_quantization";

fn record_depth_fallback_if_emulated(
    emulated_d24_via_d32: bool,
    count: &mut u64,
    logs: &mut Vec<String>,
) {
    if emulated_d24_via_d32 {
        *count = count.saturating_add(1);
        if logs.is_empty() {
            logs.push(String::from(DEPTH_FALLBACK_D24_VIA_D32_LOG));
        }
    }
}

fn record_d24_early_z_unquantized_fallback(
    emulated_d24_via_d32: bool,
    depth_state: DepthState,
    rasterizer_state: RasterizerState,
    count: &mut u64,
    logs: &mut Vec<String>,
) {
    if emulated_d24_via_d32
        && (depth_state.test_enable || depth_state.write_enable)
        && !rasterizer_state.rasterizer_discard_enable
        && rasterizer_state.mandated_early_z
    {
        *count = count.saturating_add(1);
        if !logs
            .iter()
            .any(|l| l == DEPTH_FALLBACK_D24_EARLY_Z_UNQUANTIZED_LOG)
        {
            logs.push(String::from(DEPTH_FALLBACK_D24_EARLY_Z_UNQUANTIZED_LOG));
        }
    }
}

fn validate_depth_upload_bytes(
    d: &MaxwellDepthTarget,
    expected_format: MaxwellDepthFormat,
    bytes_len: usize,
) -> Res<u64> {
    if d.format != expected_format {
        return Err(E::RecorderStateViolation("depth_format_mismatch"));
    }
    let expected_u64 = u64::from(d.width)
        .checked_mul(u64::from(d.height))
        .and_then(|px| px.checked_mul(4))
        .ok_or(E::RecorderStateViolation("depth_upload_size_mismatch"))?;
    let actual_u64 = u64::try_from(bytes_len)
        .map_err(|_| E::RecorderStateViolation("depth_upload_size_mismatch"))?;
    if actual_u64 != expected_u64 {
        return Err(E::RecorderStateViolation("depth_upload_size_mismatch"));
    }
    Ok(expected_u64)
}

fn encode_u24_le_to_f32_le(z24_words_le: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(z24_words_le.len());
    for chunk in z24_words_le.as_chunks::<4>().0 {
        let f = z24_to_f32(u32::from_le_bytes(*chunk));
        out.extend_from_slice(&f.to_le_bytes());
    }
    out
}

fn decode_f32_le_to_u24_le(bytes: &mut [u8]) {
    for chunk in bytes.as_chunks_mut::<4>().0 {
        let z = f32_to_z24(f32::from_le_bytes(*chunk));
        *chunk = z.to_le_bytes();
    }
}

const fn finished_err() -> E {
    vk_err("maxwell_session_finished", vk::Result::ERROR_DEVICE_LOST)
}

const MAX_RESIDENT_SAMPLERS: usize = 512;

struct SamplerCacheEntry {
    sampler: vk::Sampler,
    last_used: u64,
}

#[derive(Debug, Clone)]
enum LastPresentedSource {
    None,
    Resident {
        key: ResidentSurfaceKey,
        flip_v: bool,
    },
    CpuFallback {
        flip_v: bool,
    },
}

/// Single-owner Vulkan 1.3 Maxwell 3D offscreen rendering session consuming `viberden-shader` SPIR-V.
/// Zero-allocation atomic performance counters shared across `VkMaxwell3dSink` and its worker.
#[derive(Debug, Default)]
pub(crate) struct Vk3dPerfAtomics {
    pub(crate) draw_ns: AtomicU64,
    pub(crate) clear_ns: AtomicU64,
    pub(crate) rblit_ns: AtomicU64,
    pub(crate) shader_tr_ns: AtomicU64,
    pub(crate) shader_tr_hits: AtomicU64,
    pub(crate) shader_tr_misses: AtomicU64,
    pub(crate) shader_tr_evicts: AtomicU64,
    pub(crate) tex_fetch_ns: AtomicU64,
    pub(crate) bindless_heap_ns: AtomicU64,
    pub(crate) ssbo_fetch_ns: AtomicU64,
    pub(crate) phys_range_ns: AtomicU64,
    pub(crate) phys_range_hits: AtomicU64,
    pub(crate) phys_range_misses: AtomicU64,
    pub(crate) phys_range_clears: AtomicU64,
    pub(crate) res_query_ns: AtomicU64,
    pub(crate) res_query_roundtrips: AtomicU64,
    pub(crate) pre_land_ns: AtomicU64,
    pub(crate) pre_land_evicts: AtomicU64,
    pub(crate) worker_wait_ns: AtomicU64,
    pub(crate) vk_submit_wait_ns: AtomicU64,
    pub(crate) vk_submits: AtomicU64,
    pub(crate) vk_batch_flushes: AtomicU64,
    pub(crate) vk_defer_reject_cap: AtomicU64,
    pub(crate) vk_defer_reject_ring: AtomicU64,
    pub(crate) vk_defer_reject_pool: AtomicU64,
    pub(crate) vk_defer_reject_writable: AtomicU64,
    pub(crate) vk_defer_reject_force: AtomicU64,
    pub(crate) vk_bindless_ns: AtomicU64,
    pub(crate) vk_bindless_flushes: AtomicU64,
    pub(crate) vk_land_ns: AtomicU64,
    pub(crate) vk_land_calls: AtomicU64,
}

impl Vk3dPerfAtomics {
    pub(crate) fn add_ns(counter: &AtomicU64, started: Instant) {
        let ns = u64::try_from(started.elapsed().as_nanos()).unwrap_or(u64::MAX);
        counter.fetch_add(ns, Ordering::Relaxed);
    }

    pub(crate) fn snapshot(&self) -> Vk3dPerfSnapshot {
        Vk3dPerfSnapshot {
            draw_ns: self.draw_ns.load(Ordering::Relaxed),
            clear_ns: self.clear_ns.load(Ordering::Relaxed),
            rblit_ns: self.rblit_ns.load(Ordering::Relaxed),
            shader_tr_ns: self.shader_tr_ns.load(Ordering::Relaxed),
            shader_tr_hits: self.shader_tr_hits.load(Ordering::Relaxed),
            shader_tr_misses: self.shader_tr_misses.load(Ordering::Relaxed),
            shader_tr_evicts: self.shader_tr_evicts.load(Ordering::Relaxed),
            tex_fetch_ns: self.tex_fetch_ns.load(Ordering::Relaxed),
            bindless_heap_ns: self.bindless_heap_ns.load(Ordering::Relaxed),
            ssbo_fetch_ns: self.ssbo_fetch_ns.load(Ordering::Relaxed),
            phys_range_ns: self.phys_range_ns.load(Ordering::Relaxed),
            phys_range_hits: self.phys_range_hits.load(Ordering::Relaxed),
            phys_range_misses: self.phys_range_misses.load(Ordering::Relaxed),
            phys_range_clears: self.phys_range_clears.load(Ordering::Relaxed),
            res_query_ns: self.res_query_ns.load(Ordering::Relaxed),
            res_query_roundtrips: self.res_query_roundtrips.load(Ordering::Relaxed),
            pre_land_ns: self.pre_land_ns.load(Ordering::Relaxed),
            pre_land_evicts: self.pre_land_evicts.load(Ordering::Relaxed),
            worker_wait_ns: self.worker_wait_ns.load(Ordering::Relaxed),
            vk_submit_wait_ns: self.vk_submit_wait_ns.load(Ordering::Relaxed),
            vk_submits: self.vk_submits.load(Ordering::Relaxed),
            vk_batch_flushes: self.vk_batch_flushes.load(Ordering::Relaxed),
            vk_defer_reject_cap: self.vk_defer_reject_cap.load(Ordering::Relaxed),
            vk_defer_reject_ring: self.vk_defer_reject_ring.load(Ordering::Relaxed),
            vk_defer_reject_pool: self.vk_defer_reject_pool.load(Ordering::Relaxed),
            vk_defer_reject_writable: self.vk_defer_reject_writable.load(Ordering::Relaxed),
            vk_defer_reject_force: self.vk_defer_reject_force.load(Ordering::Relaxed),
            vk_bindless_ns: self.vk_bindless_ns.load(Ordering::Relaxed),
            vk_bindless_flushes: self.vk_bindless_flushes.load(Ordering::Relaxed),
            vk_land_ns: self.vk_land_ns.load(Ordering::Relaxed),
            vk_land_calls: self.vk_land_calls.load(Ordering::Relaxed),
        }
    }
}

/// Cumulative timing and cache breakdown snapshot for `VkMaxwell3dSink`.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct Vk3dPerfSnapshot {
    pub draw_ns: u64,
    pub clear_ns: u64,
    pub rblit_ns: u64,
    pub shader_tr_ns: u64,
    pub shader_tr_hits: u64,
    pub shader_tr_misses: u64,
    pub shader_tr_evicts: u64,
    pub tex_fetch_ns: u64,
    pub bindless_heap_ns: u64,
    pub ssbo_fetch_ns: u64,
    pub phys_range_ns: u64,
    pub phys_range_hits: u64,
    pub phys_range_misses: u64,
    pub phys_range_clears: u64,
    pub res_query_ns: u64,
    pub res_query_roundtrips: u64,
    pub pre_land_ns: u64,
    pub pre_land_evicts: u64,
    pub worker_wait_ns: u64,
    pub vk_submit_wait_ns: u64,
    pub vk_submits: u64,
    pub vk_batch_flushes: u64,
    pub vk_defer_reject_cap: u64,
    pub vk_defer_reject_ring: u64,
    pub vk_defer_reject_pool: u64,
    pub vk_defer_reject_writable: u64,
    pub vk_defer_reject_force: u64,
    pub vk_bindless_ns: u64,
    pub vk_bindless_flushes: u64,
    pub vk_land_ns: u64,
    pub vk_land_calls: u64,
}

pub struct Maxwell3dVkSession {
    context: Option<VkHeadlessContext>,
    swapchain: Option<WindowSwapchainCore>,
    last_presented: LastPresentedSource,
    targets: Vec<MaxwellColorTarget>,
    depth_target: Option<MaxwellDepthTarget>,
    native_width: u32,
    native_height: u32,
    resolution_scale: ResolutionScale,
    sample_count: Maxwell3dSampleCount,
    #[expect(dead_code, reason = "retained for sink session inspection parity")]
    residency_mode: GpuResidencyMode,
    vk_pipeline_cache: vk::PipelineCache,
    device_limits: Maxwell3dDeviceLimits,
    bound_textures: BTreeMap<(u8, u32), BoundTextureSlot>,
    /// Bindless texture heap (set 1), created on the first draw whose pipeline reads it.
    bindless_heap: Option<BindlessHeap>,
    /// Zero 1x1 textures behind the heap's empty slots (one per heap target) and its sampler.
    heap_null_textures: Vec<ResidentTextureImage>,
    heap_null_sampler: vk::Sampler,
    /// Samplers the heap holds or is about to hold; sampler-cache eviction spares them.
    heap_sampler_pins: HashSet<vk::Sampler>,
    /// Heap descriptor writes and the batch flushes they forced (diagnostic counters).
    bindless_heap_writes: u64,
    bindless_heap_flushes: u64,
    resident_textures: HashMap<ResidentTextureKey, ResidentTextureEntry>,
    pub(crate) resident_ssbos: ResidentSsboBuffers,
    resident_texture_bytes: usize,
    resident_texture_seq: u64,
    resident_surfaces: ResidentSurfaceTable,
    format_blend_cache: HashMap<vk::Format, bool>,
    unkeyed_texture_seq: u64,
    sampler_cache: HashMap<Maxwell3dSamplerConfig, SamplerCacheEntry>,
    sampler_seq: u64,
    rt_upload_staging: Vec<Option<VkBufferEntry>>,
    rt_readback_staging: Vec<Option<VkBufferEntry>>,
    depth_upload_staging: Option<VkBufferEntry>,
    depth_readback_staging: Option<VkBufferEntry>,
    stencil_upload_staging: Option<VkBufferEntry>,
    stencil_readback_staging: Option<VkBufferEntry>,
    upload_ring: Option<VkUploadStreamRing>,
    reusable_desc_pool: vk::DescriptorPool,
    pending_cb: Option<vk::CommandBuffer>,
    pending_transient: DrawTransient,
    pending_ops: u32,
    resident_batch_flushes: u64,
    pending_coherence_commits: Vec<PendingCoherenceCommit>,
    pool: PipelineCompilePool,
    fence_seq: GpuFenceSeq,
    depth_reconfigure_count: u64,
    d24_emulated_via_d32_count: u64,
    d24_early_z_unquantized_fallback_count: u64,
    oob_vertex_index_draws: u64,
    ssbo_conservative_dirty_bytes: u64,
    depth_fallback_logs: Vec<String>,
    blend_constants: [f32; 4],
    depth_bias: DepthBiasParams,
    perf: Arc<Vk3dPerfAtomics>,
    _not_send_or_sync: PhantomData<*const ()>,
}

/// Validates texture view geometry invariants (positive extents, square cubemap with 6N layers,
/// `VUID-VkImageCreateInfo-mipLevels-00958`, per-target extent invariants, and optional device limits).
#[expect(
    clippy::too_many_arguments,
    reason = "pure shared validator for TIC/Vulkan texture view geometry, BC 1D guard, and device image limits"
)]
pub(crate) fn validate_texture_view_geometry(
    target: viberden_shader::TexTarget,
    is_bc: bool,
    width: u32,
    height: u32,
    depth: u32,
    array_layers: u32,
    mip_levels: u32,
    limits: Option<&Maxwell3dDeviceLimits>,
) -> Result<(), &'static str> {
    if width == 0 || height == 0 || depth == 0 || array_layers == 0 || mip_levels == 0 {
        return Err("maxwell3d_tex_zero_extent");
    }
    let max_dim = width.max(height).max(depth);
    let max_mips = 32u32.saturating_sub(max_dim.leading_zeros());
    if mip_levels > max_mips {
        return Err("maxwell3d_tex_mip_levels_exceed_extent");
    }
    match target {
        viberden_shader::TexTarget::Color1D => {
            if is_bc {
                return Err("maxwell3d_tex_bc_on_1d_unsupported");
            }
            if height != 1 || depth != 1 || array_layers != 1 {
                return Err("maxwell3d_tex_1d_invalid_extent");
            }
        }
        viberden_shader::TexTarget::ColorArray1D => {
            if is_bc {
                return Err("maxwell3d_tex_bc_on_1d_unsupported");
            }
            if height != 1 || depth != 1 {
                return Err("maxwell3d_tex_1d_invalid_extent");
            }
        }
        viberden_shader::TexTarget::Color2D | viberden_shader::TexTarget::Color2DMs => {
            if depth != 1 || array_layers != 1 {
                return Err("maxwell3d_tex_2d_invalid_depth");
            }
        }
        viberden_shader::TexTarget::ColorArray2D | viberden_shader::TexTarget::ColorArray2DMs => {
            if depth != 1 {
                return Err("maxwell3d_tex_2d_invalid_depth");
            }
        }
        viberden_shader::TexTarget::ColorCube => {
            if width != height || depth != 1 || array_layers != 6 {
                return Err("maxwell3d_tex_cube_invalid_geometry");
            }
        }
        viberden_shader::TexTarget::ColorArrayCube => {
            if width != height || depth != 1 || !array_layers.is_multiple_of(6) {
                return Err("maxwell3d_tex_cube_invalid_geometry");
            }
        }
        viberden_shader::TexTarget::Color3D => {
            if array_layers != 1 {
                return Err("maxwell3d_tex_3d_invalid_layers");
            }
        }
    }
    if let Some(lim) = limits {
        if array_layers > lim.max_image_array_layers {
            return Err("maxwell3d_tex_layers_exceed_limit");
        }
        let dim_ok = match target {
            viberden_shader::TexTarget::Color1D | viberden_shader::TexTarget::ColorArray1D => {
                width <= lim.max_image_dimension_1d
            }
            viberden_shader::TexTarget::Color2D
            | viberden_shader::TexTarget::ColorArray2D
            | viberden_shader::TexTarget::Color2DMs
            | viberden_shader::TexTarget::ColorArray2DMs => {
                width <= lim.max_image_dimension_2d && height <= lim.max_image_dimension_2d
            }
            viberden_shader::TexTarget::ColorCube | viberden_shader::TexTarget::ColorArrayCube => {
                width <= lim.max_image_dimension_cube
            }
            viberden_shader::TexTarget::Color3D => {
                width <= lim.max_image_dimension_3d
                    && height <= lim.max_image_dimension_3d
                    && depth <= lim.max_image_dimension_3d
            }
        };
        if !dim_ok {
            return Err("maxwell3d_tex_extent_exceeds_limit");
        }
    }
    Ok(())
}

impl Maxwell3dVkSession {
    /// Creates a new Maxwell 3D Vulkan session owning `context` and offscreen color + D32 depth targets.
    pub fn new(context: VkHeadlessContext, config: &Maxwell3dSessionConfig) -> Res<Self> {
        if config.max_compiled_pipelines == 0 {
            return Err(E::RecorderStateViolation("zero_max_compiled_pipelines"));
        }
        let device_limits = Maxwell3dDeviceLimits::from_context(&context)?;
        let (render_w, render_h) = scale_session_extent(
            config.width,
            config.height,
            config.resolution_scale,
            &device_limits,
        )?;
        if !device_limits.supports_sample_count(config.sample_count, true) {
            return Err(E::UnsupportedPacket(
                "unsupported_maxwell_msaa_sample_count",
            ));
        }
        let rt_format = match config.rt_format {
            Some(rt) => rt,
            None => pixel_format_to_maxwell_rt(config.format)?,
        };
        let target = MaxwellColorTarget::create(
            &context,
            render_w,
            render_h,
            rt_format,
            config.sample_count,
        )?;
        let (_, dev) = dev_handles(&context)?;
        let depth_target = match MaxwellDepthTarget::create(
            &context,
            render_w,
            render_h,
            config.depth_format,
            config.sample_count,
        ) {
            Ok(d) => d,
            Err(e) => {
                target.destroy(dev);
                return Err(e);
            }
        };
        let vk_pipeline_cache =
            match create_vk_pipeline_cache(dev, config.initial_pipeline_cache.as_deref()) {
                Ok(c) => c,
                Err(e) => {
                    depth_target.destroy(dev);
                    target.destroy(dev);
                    return Err(e);
                }
            };
        let mut translate_config = config.translate_config;
        translate_config.device_caps = device_limits.to_shader_device_caps();
        let pool = match PipelineCompilePool::new(
            dev.clone(),
            vk_pipeline_cache,
            device_limits,
            translate_config,
            config.depth_d24_early_z,
            config.sample_count,
            config.async_compile,
            config.worker_threads,
            config.max_prefetch_queue_depth,
            config.max_compiled_pipelines,
        ) {
            Ok(p) => p,
            Err(e) => {
                // SAFETY: Pool initialization failed; no pipelines or workers reference `vk_pipeline_cache`.
                unsafe { dev.destroy_pipeline_cache(vk_pipeline_cache, None) };
                depth_target.destroy(dev);
                target.destroy(dev);
                return Err(e);
            }
        };
        let reusable_desc_pool = match create_reusable_descriptor_pool(dev) {
            Ok(p) => p,
            Err(e) => {
                let mut pool = pool;
                pool.shutdown_workers();
                pool.destroy_cached_pipelines(dev);
                // SAFETY: Descriptor pool initialization failed; no pipelines or workers remain.
                unsafe { dev.destroy_pipeline_cache(vk_pipeline_cache, None) };
                depth_target.destroy(dev);
                target.destroy(dev);
                return Err(e);
            }
        };
        let mut d24_emulated_via_d32_count = 0u64;
        let mut depth_fallback_logs = Vec::new();
        record_depth_fallback_if_emulated(
            depth_target.emulated_d24_via_d32,
            &mut d24_emulated_via_d32_count,
            &mut depth_fallback_logs,
        );
        let mut format_blend_cache = HashMap::new();
        format_blend_cache.insert(target.vk_format, target.supports_blend);
        Ok(Self {
            context: Some(context),
            swapchain: None,
            last_presented: LastPresentedSource::None,
            targets: vec![target],
            depth_target: Some(depth_target),
            native_width: config.width,
            native_height: config.height,
            resolution_scale: config.resolution_scale,
            sample_count: config.sample_count,
            residency_mode: config.residency_mode,
            vk_pipeline_cache,
            device_limits,
            bound_textures: BTreeMap::new(),
            bindless_heap: None,
            heap_null_textures: Vec::new(),
            heap_null_sampler: vk::Sampler::null(),
            heap_sampler_pins: HashSet::new(),
            bindless_heap_writes: 0,
            bindless_heap_flushes: 0,
            resident_textures: HashMap::new(),
            resident_ssbos: ResidentSsboBuffers::default(),
            resident_texture_bytes: 0,
            resident_texture_seq: 0,
            resident_surfaces: ResidentSurfaceTable::default(),
            format_blend_cache,
            unkeyed_texture_seq: 0,
            sampler_cache: HashMap::new(),
            sampler_seq: 0,
            rt_upload_staging: Vec::new(),
            rt_readback_staging: Vec::new(),
            depth_upload_staging: None,
            depth_readback_staging: None,
            stencil_upload_staging: None,
            stencil_readback_staging: None,
            upload_ring: None,
            reusable_desc_pool,
            pending_cb: None,
            pending_transient: DrawTransient::empty(),
            pending_ops: 0,
            resident_batch_flushes: 0,
            pending_coherence_commits: Vec::new(),
            pool,
            fence_seq: GpuFenceSeq::ZERO,
            depth_reconfigure_count: 0,
            d24_emulated_via_d32_count,
            d24_early_z_unquantized_fallback_count: 0,
            oob_vertex_index_draws: 0,
            ssbo_conservative_dirty_bytes: 0,
            depth_fallback_logs,
            blend_constants: [0.0; 4],
            depth_bias: DepthBiasParams::default(),
            perf: Arc::new(Vk3dPerfAtomics::default()),
            _not_send_or_sync: PhantomData,
        })
    }

    pub(crate) fn set_perf_atomics(&mut self, perf: Arc<Vk3dPerfAtomics>) {
        self.perf = perf;
    }

    #[must_use]
    pub const fn sample_count(&self) -> Maxwell3dSampleCount {
        self.sample_count
    }

    /// Cumulative resident command-buffer batch flushes submitted by this session.
    #[must_use]
    pub(crate) const fn resident_batch_flushes(&self) -> u64 {
        self.resident_batch_flushes
    }

    /// Native guest target dimensions `(width, height)` configured on this session.
    #[must_use]
    pub const fn native_extent(&self) -> (u32, u32) {
        (self.native_width, self.native_height)
    }

    /// Internal scaled render target dimensions `(width, height)` allocated in Vulkan.
    #[must_use]
    pub fn render_extent(&self) -> (u32, u32) {
        self.targets
            .first()
            .map_or((self.native_width, self.native_height), |t| {
                (t.width, t.height)
            })
    }

    /// Active internal rendering [`ResolutionScale`].
    #[must_use]
    pub const fn resolution_scale(&self) -> ResolutionScale {
        self.resolution_scale
    }

    #[must_use]
    pub const fn async_compile_mode(&self) -> AsyncPipelineCompileMode {
        self.pool.mode()
    }

    #[must_use]
    pub fn pipeline_cache_hits(&self) -> u64 {
        self.pool.cache_hits()
    }

    #[must_use]
    pub fn pipelines_evicted(&self) -> u64 {
        self.pool.pipelines_evicted()
    }

    /// Number of times the offscreen depth-stencil attachment was recreated via reconfiguration.
    #[must_use]
    pub const fn depth_reconfigure_count(&self) -> u64 {
        self.depth_reconfigure_count
    }

    /// Returns `true` when the active offscreen depth target emulates `D24UnormS8Uint` via
    /// `VK_FORMAT_D32_SFLOAT_S8_UINT`.
    #[must_use]
    pub fn is_d24_emulated_via_d32(&self) -> bool {
        self.depth_target
            .as_ref()
            .is_some_and(|d| d.emulated_d24_via_d32)
    }

    /// Number of times this session created an offscreen `D24UnormS8Uint` target emulated via
    /// `VK_FORMAT_D32_SFLOAT_S8_UINT` (initial creation plus reconfigurations).
    #[must_use]
    pub const fn d24_emulated_via_d32_count(&self) -> u64 {
        self.d24_emulated_via_d32_count
    }

    /// Number of times `mandated_early_z` omitted synthetic UNORM24 `FragDepth` quantization
    /// on an emulated `D24UnormS8Uint` -> `D32_SFLOAT_S8_UINT` target.
    #[must_use]
    pub const fn d24_early_z_unquantized_fallback_count(&self) -> u64 {
        self.d24_early_z_unquantized_fallback_count
    }

    /// Cumulative bytes conservatively marked dirty by `ReadWrite` SSBO draw readbacks (`#241`).
    #[must_use]
    pub const fn ssbo_conservative_dirty_bytes(&self) -> u64 {
        self.ssbo_conservative_dirty_bytes
    }

    /// Cumulative draws with OOB vertex or index buffers tolerated via zero-padding / `robustBufferAccess`.
    #[must_use]
    pub const fn oob_vertex_index_draws(&self) -> u64 {
        self.oob_vertex_index_draws
    }
    /// Bytes of the device's DEVICE_LOCAL heaps (`0` before the context exists).
    pub(crate) fn device_local_bytes(&self) -> u64 {
        self.context
            .as_ref()
            .and_then(|ctx| ctx.handles().ok())
            .map_or(0, |h| crate::context::sum_device_local_vram_bytes(&h.memory_properties))
    }


    /// Returns the physical-device limits snapshot captured at session creation.
    #[must_use]
    pub const fn device_limits(&self) -> Maxwell3dDeviceLimits {
        self.device_limits
    }

    /// Canonical single-line diagnostic logs recorded when depth format emulation activated
    /// (deduplicated to bound session memory).
    #[must_use]
    pub fn depth_fallback_logs(&self) -> &[String] {
        &self.depth_fallback_logs
    }

    /// Sets the dynamic Vulkan blend constant color (`vkCmdSetBlendConstants`) for subsequent draws.
    pub const fn set_blend_constants(&mut self, rgba: [f32; 4]) {
        self.blend_constants = rgba;
    }

    /// Sets the dynamic Vulkan depth bias parameters (`vkCmdSetDepthBias`) for subsequent draws.
    pub const fn set_depth_bias(&mut self, bias: DepthBiasParams) {
        self.depth_bias = bias;
    }

    #[must_use]
    pub fn pipeline_cache_misses(&self) -> u64 {
        self.pool.cache_misses()
    }

    #[must_use]
    pub fn async_prefetches_completed(&self) -> u64 {
        self.pool.async_prefetches_completed()
    }

    #[must_use]
    pub fn async_waits_on_inflight(&self) -> u64 {
        self.pool.async_waits_on_inflight()
    }

    #[must_use]
    pub fn prefetch_queue_full_drops(&self) -> u64 {
        self.pool.prefetch_queue_full_drops()
    }

    #[must_use]
    pub fn pipeline_cache_len(&self) -> usize {
        self.pool.ready_pipeline_count()
    }

    /// Enqueues a non-blocking background pipeline compilation when `async_pipeline_compile=graphics`.
    pub fn prefetch_pipeline(&self, req: PipelineCompileRequest) -> Res<()> {
        let ctx = self.context.as_ref().ok_or_else(finished_err)?;
        let supports_blend =
            verify_color_target_format_supported(ctx, map_rt_format_to_vk(req.target_format))?;
        validate_rt_blend_support(req.blend_state.enable, req.target_format, supports_blend)?;
        self.pool.prefetch(req)
    }

    /// Returns the physical-device identity (`vendor_id`, `device_id`, `pipeline_cache_uuid`)
    /// used to validate persisted disk `VkPipelineCache` blobs.
    pub fn pipeline_cache_identity(&self) -> Res<PipelineCacheIdentity> {
        let ctx = self.context.as_ref().ok_or_else(finished_err)?;
        PipelineCacheIdentity::from_context(ctx)
    }

    /// Exports the driver `VkPipelineCache` binary blob for future disk-cache persistence.
    pub fn export_pipeline_cache_bytes(&self) -> Res<Vec<u8>> {
        let ctx = self.context.as_ref().ok_or_else(finished_err)?;
        let (_, dev) = dev_handles(ctx)?;
        // SAFETY: `dev` and `self.vk_pipeline_cache` are live handles.
        unsafe { dev.get_pipeline_cache_data(self.vk_pipeline_cache) }
            .map_err(|e| vk_err("vkGetPipelineCacheData", e))
    }

    /// Returns a snapshot of Vulkan Validation Layer counts and messages.
    pub fn validation_report(&self) -> Res<ValidationReport> {
        let ctx = self.context.as_ref().ok_or_else(finished_err)?;
        Ok(ctx.validation_report())
    }

    /// Reconfigures the offscreen color target (and depth target if dimensions changed) in-place
    /// while preserving the live [`VkHeadlessContext`], `VkPipelineCache`, textures, and compiled
    /// pipeline pool (`#130 D-Δ10-1`).
    pub fn reconfigure_target(
        &mut self,
        width: u32,
        height: u32,
        format: MaxwellRtFormat,
    ) -> Res<()> {
        self.reconfigure_targets(width, height, &[format], None)
    }

    /// Reconfigures the offscreen color and depth-stencil targets in-place while preserving the
    /// live [`VkHeadlessContext`], `VkPipelineCache`, textures, and compiled pipeline pool.
    pub fn reconfigure_target_with_depth(
        &mut self,
        width: u32,
        height: u32,
        format: MaxwellRtFormat,
        depth_format: MaxwellDepthFormat,
    ) -> Res<()> {
        self.reconfigure_targets(width, height, &[format], Some(depth_format))
    }

    /// Reconfigures 1..=8 offscreen color attachments (and optionally depth-stencil format) in-place
    /// while preserving the live [`VkHeadlessContext`], `VkPipelineCache`, textures, and compiled
    /// pipeline pool. When `depth_format` is `None`, preserves the current depth-stencil format.
    pub fn reconfigure_targets(
        &mut self,
        width: u32,
        height: u32,
        formats: &[MaxwellRtFormat],
        depth_format: Option<MaxwellDepthFormat>,
    ) -> Res<()> {
        if formats.is_empty() || formats.len() > MAX_COLOR_ATTACHMENTS {
            return Err(E::RecorderStateViolation("invalid_mrt_count"));
        }
        let max_att = usize::try_from(self.device_limits.max_color_attachments)
            .unwrap_or(MAX_COLOR_ATTACHMENTS)
            .min(MAX_COLOR_ATTACHMENTS);
        if formats.len() > max_att {
            return Err(E::UnsupportedDeviceFeature(
                "maxwell3d_max_color_attachments_exceeded",
            ));
        }
        let (cur_w, cur_h) = {
            let t0 = self.targets.first().ok_or_else(finished_err)?;
            (t0.width, t0.height)
        };
        let (cur_depth_w, cur_depth_h, cur_depth_fmt) = {
            let d = self.depth_target.as_ref().ok_or_else(finished_err)?;
            (d.width, d.height, d.format)
        };
        let desired_depth_fmt = depth_format.unwrap_or(cur_depth_fmt);
        let (render_w, render_h) =
            scale_session_extent(width, height, self.resolution_scale, &self.device_limits)?;
        let formats_match = self.targets.len() == formats.len()
            && self
                .targets
                .iter()
                .zip(formats.iter())
                .all(|(t, &f)| t.rt_format == f && t.width == render_w && t.height == render_h);
        let (color_changed, mut depth_changed) = target_reconfigure_flags(
            cur_w,
            cur_h,
            render_w,
            render_h,
            formats_match,
            cur_depth_fmt,
            desired_depth_fmt,
        );
        if cur_depth_w != render_w || cur_depth_h != render_h {
            depth_changed = true;
        }
        if !color_changed && !depth_changed {
            self.native_width = width;
            self.native_height = height;
            return Ok(());
        }
        self.flush_pending_batch()?;
        let ctx = self.context.as_ref().ok_or_else(finished_err)?;
        let (_, dev) = dev_handles(ctx)?;
        let mut new_targets: Option<Vec<MaxwellColorTarget>> = None;
        if color_changed {
            let mut created = Vec::with_capacity(formats.len());
            for &fmt in formats {
                match MaxwellColorTarget::create(ctx, render_w, render_h, fmt, self.sample_count) {
                    Ok(t) => created.push(t),
                    Err(e) => {
                        for t in created {
                            t.destroy(dev);
                        }
                        return Err(e);
                    }
                }
            }
            new_targets = Some(created);
        }
        let new_depth = if depth_changed {
            match MaxwellDepthTarget::create(
                ctx,
                render_w,
                render_h,
                desired_depth_fmt,
                self.sample_count,
            ) {
                Ok(d) => Some(d),
                Err(e) => {
                    if let Some(targets) = new_targets {
                        for t in targets {
                            t.destroy(dev);
                        }
                    }
                    return Err(e);
                }
            }
        } else {
            None
        };
        // Commit new native dimensions atomically with the allocated targets (`[B4]`).
        self.native_width = width;
        self.native_height = height;
        if let Some(created) = new_targets {
            let old_targets = std::mem::replace(&mut self.targets, created);
            for old in old_targets {
                old.destroy(dev);
            }
        }
        if let Some(d) = new_depth {
            let emulated = d.emulated_d24_via_d32;
            if let Some(old_depth) = self.depth_target.replace(d) {
                old_depth.destroy(dev);
                self.depth_reconfigure_count = self.depth_reconfigure_count.saturating_add(1);
            }
            record_depth_fallback_if_emulated(
                emulated,
                &mut self.d24_emulated_via_d32_count,
                &mut self.depth_fallback_logs,
            );
        }
        Ok(())
    }

    fn cached_rt_format_supports_blend(&mut self, rt_format: MaxwellRtFormat) -> Res<bool> {
        let vk_format = map_rt_format_to_vk(rt_format);
        if let Some(&supports_blend) = self.format_blend_cache.get(&vk_format) {
            return Ok(supports_blend);
        }
        let ctx = self.context.as_ref().ok_or_else(finished_err)?;
        let supports_blend = verify_color_target_format_supported(ctx, vk_format)?;
        self.format_blend_cache.insert(vk_format, supports_blend);
        Ok(supports_blend)
    }

    /// Monotonically grows `self.targets[0]` so a depth-only resident draw has a dummy color
    /// attachment at least `(needed_w, needed_h)` without flushing when already large enough.
    fn ensure_dummy_color_at_least(&mut self, needed_w: u32, needed_h: u32) -> Res<()> {
        let (cur_w, cur_h, rt_format) = {
            let t0 = self.targets.first().ok_or_else(finished_err)?;
            (t0.width, t0.height, t0.rt_format)
        };
        if cur_w >= needed_w && cur_h >= needed_h {
            return Ok(());
        }
        let new_w = cur_w.max(needed_w);
        let new_h = cur_h.max(needed_h);
        let max_dim = self.device_limits.max_image_dimension_2d;
        if new_w == 0 || new_h == 0 || new_w > max_dim || new_h > max_dim {
            return Err(E::RecorderStateViolation("invalid_maxwell_target_extent"));
        }
        self.flush_pending_batch()?;
        let ctx = self.context.as_ref().ok_or_else(finished_err)?;
        let (_, dev) = dev_handles(ctx)?;
        let new_target =
            MaxwellColorTarget::create(ctx, new_w, new_h, rt_format, self.sample_count)?;
        if let Some(old) = self.targets.first_mut() {
            let prev = std::mem::replace(old, new_target);
            prev.destroy(dev);
        } else {
            new_target.destroy(dev);
            return Err(finished_err());
        }
        Ok(())
    }

    /// Monotonically grows `self.depth_target` so a resident draw with no ZETA has a dummy
    /// depth-stencil attachment at least `(needed_w, needed_h)` without flushing when already large enough.
    fn ensure_dummy_depth_at_least(&mut self, needed_w: u32, needed_h: u32) -> Res<()> {
        let (cur_w, cur_h, depth_format) = {
            let d = self.depth_target.as_ref().ok_or_else(finished_err)?;
            (d.width, d.height, d.format)
        };
        if cur_w >= needed_w && cur_h >= needed_h {
            return Ok(());
        }
        let new_w = cur_w.max(needed_w);
        let new_h = cur_h.max(needed_h);
        let max_dim = self.device_limits.max_image_dimension_2d;
        if new_w == 0 || new_h == 0 || new_w > max_dim || new_h > max_dim {
            return Err(E::RecorderStateViolation("invalid_maxwell_target_extent"));
        }
        self.flush_pending_batch()?;
        let ctx = self.context.as_ref().ok_or_else(finished_err)?;
        let (_, dev) = dev_handles(ctx)?;
        let new_depth =
            MaxwellDepthTarget::create(ctx, new_w, new_h, depth_format, self.sample_count)?;
        if let Some(old_depth) = self.depth_target.replace(new_depth) {
            old_depth.destroy(dev);
        }
        Ok(())
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "internal pipeline lookup takes explicit attachment formats, shader stages, and rasterizer state"
    )]
    fn get_or_compile_pipeline_for_formats(
        &mut self,
        target_formats: &[(MaxwellRtFormat, bool)],
        depth_format: MaxwellDepthFormat,
        emulated_d24: bool,
        vs_bytecode: &[u8],
        tessellation: Option<Maxwell3dTessellationStages<'_>>,
        gs_bytecode: Option<&[u8]>,
        fs_bytecode: &[u8],
        topology: Maxwell3dTopology,
        vertex_layout: &Maxwell3dVertexLayout,
        depth_state: DepthState,
        stencil_state: StencilState,
        blend_states: &[BlendState],
        rasterizer_state: RasterizerState,
    ) -> Res<Arc<Maxwell3dVkPipeline>> {
        let _ = self.context.as_ref().ok_or_else(finished_err)?;
        if target_formats.is_empty() {
            return Err(finished_err());
        }
        let max_att = usize::try_from(self.device_limits.max_color_attachments)
            .unwrap_or(MAX_COLOR_ATTACHMENTS)
            .min(MAX_COLOR_ATTACHMENTS);
        if target_formats.len() > max_att {
            return Err(E::UnsupportedDeviceFeature(
                "maxwell3d_max_color_attachments_exceeded",
            ));
        }
        if blend_states.len() != target_formats.len() {
            return Err(E::RecorderStateViolation("mrt_blend_state_count_mismatch"));
        }
        let mut formats_only = Vec::with_capacity(target_formats.len());
        for (&(rt_format, supports_blend), &blend) in target_formats.iter().zip(blend_states.iter())
        {
            validate_rt_blend_support(blend.enable, rt_format, supports_blend)?;
            formats_only.push(rt_format);
        }
        let pipe = self.pool.get_or_compile(
            vs_bytecode,
            tessellation.map(|t| t.tcs_bytecode),
            tessellation.map(|t| t.tes_bytecode),
            gs_bytecode,
            fs_bytecode,
            &formats_only,
            depth_format,
            topology,
            vertex_layout,
            depth_state,
            stencil_state,
            blend_states,
            rasterizer_state,
        )?;
        record_d24_early_z_unquantized_fallback(
            emulated_d24,
            depth_state,
            rasterizer_state,
            &mut self.d24_early_z_unquantized_fallback_count,
            &mut self.depth_fallback_logs,
        );
        Ok(pipe)
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "internal pipeline lookup takes all optional shader stages and rasterizer state"
    )]
    fn get_or_compile_pipeline(
        &mut self,
        vs_bytecode: &[u8],
        tessellation: Option<Maxwell3dTessellationStages<'_>>,
        gs_bytecode: Option<&[u8]>,
        fs_bytecode: &[u8],
        topology: Maxwell3dTopology,
        vertex_layout: &Maxwell3dVertexLayout,
        depth_state: DepthState,
        stencil_state: StencilState,
        blend_states: &[BlendState],
        rasterizer_state: RasterizerState,
    ) -> Res<Arc<Maxwell3dVkPipeline>> {
        if self.targets.is_empty() {
            return Err(finished_err());
        }
        let target_formats: Vec<(MaxwellRtFormat, bool)> = self
            .targets
            .iter()
            .map(|t| (t.rt_format, t.supports_blend))
            .collect();
        let (depth_format, emulated_d24) = {
            let depth_ref = self.depth_target.as_ref().ok_or_else(finished_err)?;
            (depth_ref.format, depth_ref.emulated_d24_via_d32)
        };
        self.get_or_compile_pipeline_for_formats(
            &target_formats,
            depth_format,
            emulated_d24,
            vs_bytecode,
            tessellation,
            gs_bytecode,
            fs_bytecode,
            topology,
            vertex_layout,
            depth_state,
            stencil_state,
            blend_states,
            rasterizer_state,
        )
    }

    /// Uploads a generalized Maxwell texture (1D/2D/3D/Array/Cube, mipmaps, BC1–BC7, swizzle,
    /// full TSC sampler) via staging buffer into descriptor set 0 `(stage, slot)`.
    pub(crate) fn validate_texture_upload(
        stage: ShaderStage,
        slot: u32,
        upload: &Maxwell3dTextureUpload<'_>,
        limits: &Maxwell3dDeviceLimits,
    ) -> Res<()> {
        if !matches!(
            stage,
            ShaderStage::Vertex
                | ShaderStage::TessControl
                | ShaderStage::TessEval
                | ShaderStage::Geometry
                | ShaderStage::Fragment
        ) || slot >= MAX_TEXTURE_2D_SLOTS
            || (upload.data.is_empty() != upload.mip_regions.is_empty())
        {
            return Err(E::RecorderStateViolation("invalid_maxwell_texture_upload"));
        }
        validate_texture_view_geometry(
            upload.target,
            upload.is_bc,
            upload.width,
            upload.height,
            upload.depth,
            upload.array_layers,
            upload.mip_levels,
            Some(limits),
        )
        .map_err(E::RecorderStateViolation)?;
        if upload.target.is_ms() {
            return Err(E::UnsupportedDeviceFeature("multisample_texture_upload"));
        }
        if upload.is_bc && !limits.texture_compression_bc() {
            return Err(E::UnsupportedDeviceFeature("texture_compression_bc"));
        }
        if upload.target == viberden_shader::TexTarget::ColorArrayCube && !limits.image_cube_array()
        {
            return Err(E::UnsupportedDeviceFeature("image_cube_array"));
        }
        let uses_mirror_clamp = matches!(
            upload.sampler.address_u,
            Maxwell3dAddressMode::MirrorClampToEdge
        ) || matches!(
            upload.sampler.address_v,
            Maxwell3dAddressMode::MirrorClampToEdge
        ) || matches!(
            upload.sampler.address_w,
            Maxwell3dAddressMode::MirrorClampToEdge
        );
        if uses_mirror_clamp && !limits.sampler_mirror_clamp_to_edge {
            return Err(E::UnsupportedDeviceFeature("sampler_mirror_clamp_to_edge"));
        }
        Ok(())
    }

    pub fn upload_texture(
        &mut self,
        stage: ShaderStage,
        slot: u32,
        upload: &Maxwell3dTextureUpload<'_>,
    ) -> Res<()> {
        self.upload_texture_with_content_id(stage, slot, upload, 0)
    }

    fn next_unkeyed_content_id(&mut self) -> u64 {
        self.unkeyed_texture_seq = self.unkeyed_texture_seq.wrapping_add(1).max(1);
        (1_u64 << 63) | self.unkeyed_texture_seq
    }

    fn get_or_create_sampler(&mut self, cfg: Maxwell3dSamplerConfig) -> Res<vk::Sampler> {
        self.sampler_seq = self.sampler_seq.saturating_add(1);
        let seq = self.sampler_seq;
        if let Some(entry) = self.sampler_cache.get_mut(&cfg) {
            entry.last_used = seq;
            return Ok(entry.sampler);
        }
        let ctx = self.context.as_ref().ok_or_else(finished_err)?;
        let (_, dev) = dev_handles(ctx)?;
        while self.sampler_cache.len() >= MAX_RESIDENT_SAMPLERS
            && let Some(evict_key) = self
                .sampler_cache
                .iter()
                .filter(|(_, e)| {
                    !self.heap_sampler_pins.contains(&e.sampler)
                        && self.bound_textures.values().all(|b| b.sampler != e.sampler)
                })
                .min_by_key(|(_, e)| e.last_used)
                .map(|(k, _)| *k)
        {
            if let Some(removed) = self.sampler_cache.remove(&evict_key) {
                if self.pending_cb.is_some() {
                    self.pending_transient
                        .retired_samplers
                        .push(removed.sampler);
                } else {
                    // SAFETY: `removed.sampler` is not referenced by any pending command buffer and
                    // all prior draws have completed via `submit_and_wait`.
                    unsafe { dev.destroy_sampler(removed.sampler, None) };
                }
            }
        }
        let sampler_info = cfg.to_vk_create_info(
            self.device_limits.sampler_anisotropy(),
            self.device_limits.max_sampler_anisotropy,
            self.device_limits.max_sampler_lod_bias,
        );
        // SAFETY: `dev` is live and `sampler_info` is valid.
        let sampler = unsafe { dev.create_sampler(&sampler_info, None) }
            .map_err(|e| vk_err("vkCreateSampler", e))?;
        self.sampler_cache.insert(
            cfg,
            SamplerCacheEntry {
                sampler,
                last_used: seq,
            },
        );
        Ok(sampler)
    }

    fn evict_resident_textures_for(
        &mut self,
        incoming_bytes: usize,
        retired: &mut Vec<ResidentTextureImage>,
    ) {
        // The budget follows the device's DEVICE_LOCAL heaps (Vibeden texture cache thresholds):
        // a bindless heap keeps thousands of textures alive, and a fixed cap below that set makes
        // every frame re-upload all of them.
        let budget = CacheBudget::from_device_local(self.device_local_bytes());
        let total = u64::try_from(self.resident_texture_bytes).unwrap_or(u64::MAX);
        let incoming = u64::try_from(incoming_bytes).unwrap_or(u64::MAX);
        if !budget.needs_collection(total, incoming) {
            return;
        }
        // Bound images (draw slots and bindless heap slots) are never evicted.
        let bound: HashSet<vk::Image> = self.bound_textures.values().map(|b| b.image).collect();
        let victims = collect_lru(
            budget,
            total,
            incoming,
            self.resident_textures
                .iter()
                .filter(|(_, e)| !bound.contains(&e.image.image))
                .map(|(k, e)| {
                    (
                        *k,
                        e.last_used,
                        u64::try_from(e.image.byte_size).unwrap_or(u64::MAX),
                    )
                }),
        );
        for evict_key in victims {
            if let Some(removed) = self.resident_textures.remove(&evict_key) {
                self.resident_texture_bytes = self
                    .resident_texture_bytes
                    .saturating_sub(removed.image.byte_size);
                retired.push(removed.image);
            }
        }
    }

    fn insert_resident_texture(
        &mut self,
        key: ResidentTextureKey,
        image: ResidentTextureImage,
        retired: &mut Vec<ResidentTextureImage>,
    ) {
        if let Some(prev) = self.resident_textures.remove(&key) {
            self.resident_texture_bytes = self
                .resident_texture_bytes
                .saturating_sub(prev.image.byte_size);
            retired.push(prev.image);
        }
        self.evict_resident_textures_for(image.byte_size, retired);
        self.resident_texture_seq = self.resident_texture_seq.saturating_add(1);
        let seq = self.resident_texture_seq;
        self.resident_texture_bytes = self.resident_texture_bytes.saturating_add(image.byte_size);
        self.resident_textures.insert(
            key,
            ResidentTextureEntry {
                image,
                last_used: seq,
            },
        );
    }

    pub(crate) fn upload_texture_with_content_id(
        &mut self,
        stage: ShaderStage,
        slot: u32,
        upload: &Maxwell3dTextureUpload<'_>,
        content_id: u64,
    ) -> Res<()> {
        Self::validate_texture_upload(stage, slot, upload, &self.device_limits)?;
        let map_key = (stage.as_u8(), slot);
        let effective_content_id = if content_id != 0 {
            content_id
        } else {
            self.next_unkeyed_content_id()
        };
        let res_key = ResidentTextureKey::from_upload(0, 1, effective_content_id, upload);
        let (_, view_type, _) = tex_target_to_vk_types(upload.target);
        let view_key = ResidentImageViewKey {
            view_type,
            vk_format: upload.vk_format,
            aspect: upload.aspect,
            mip_levels: upload.mip_levels,
            array_layers: upload.array_layers,
            swizzle: upload.swizzle,
        };
        let sampler =
            self.get_or_create_sampler(upload.sampler.for_view_format(upload.vk_format))?;
        if content_id != 0 && self.resident_textures.contains_key(&res_key) {
            self.resident_texture_seq = self.resident_texture_seq.saturating_add(1);
            let seq = self.resident_texture_seq;
            let ctx = self.context.as_ref().ok_or_else(finished_err)?;
            let (_, dev) = dev_handles(ctx)?;
            if let Some(entry) = self.resident_textures.get_mut(&res_key) {
                entry.last_used = seq;
                let view = entry.image.get_or_create_view(dev, view_key)?;
                let image = entry.image.image;
                self.bound_textures.insert(
                    map_key,
                    crate::maxwell_3d_state::BoundTextureSlot {
                        image,
                        view,
                        sampler,
                        layout: Lay::SHADER_READ_ONLY_OPTIMAL,
                    },
                );
                return Ok(());
            }
        }

        let metadata_only = upload.data.is_empty() && upload.mip_regions.is_empty();
        let data_len = u64::try_from(upload.data.len())
            .map_err(|_| E::RecorderStateViolation("invalid_maxwell_texture_upload"))?;
        let host_flags = Mpf::HOST_VISIBLE.bitor(Mpf::HOST_COHERENT);
        let (tex, view, staging) = {
            let ctx = self.context.as_ref().ok_or_else(finished_err)?;
            let mut tex = ResidentTextureImage::create_general(ctx, upload)?;
            let (_, dev) = dev_handles(ctx)?;
            let view = match tex.get_or_create_view(dev, view_key) {
                Ok(v) => v,
                Err(e) => {
                    tex.destroy(dev);
                    return Err(e);
                }
            };
            let staging = if metadata_only {
                None
            } else {
                let buf = match VkBufferEntry::create(
                    ctx,
                    data_len,
                    BufUse::TRANSFER_SRC,
                    host_flags,
                    false,
                ) {
                    Ok(buf) => buf,
                    Err(e) => {
                        tex.destroy(dev);
                        return Err(e);
                    }
                };
                if let Err(e) = buf.write_host(ctx, upload.data) {
                    buf.destroy(ctx);
                    tex.destroy(dev);
                    return Err(e);
                }
                Some(buf)
            };
            (tex, view, staging)
        };
        let copy_res = self.record_and_submit_tex_upload(
            tex.image,
            staging.as_ref(),
            upload.aspect,
            upload.mip_levels,
            upload.array_layers,
            &upload.mip_regions,
        );
        if let (Some(ctx), Some(staging)) = (self.context.as_ref(), staging) {
            staging.destroy(ctx);
        }
        if let Err(e) = copy_res {
            if let Some(ctx) = self.context.as_ref()
                && let Ok((_, dev)) = dev_handles(ctx)
            {
                tex.destroy(dev);
            }
            return Err(e);
        }
        let image = tex.image;
        let mut retired = Vec::new();
        self.insert_resident_texture(res_key, tex, &mut retired);
        self.bound_textures.insert(
            map_key,
            crate::maxwell_3d_state::BoundTextureSlot {
                image,
                view,
                sampler,
                layout: Lay::SHADER_READ_ONLY_OPTIMAL,
            },
        );
        if !retired.is_empty()
            && let Some(ctx) = self.context.as_ref()
            && let Ok((_, dev)) = dev_handles(ctx)
        {
            for old in retired {
                old.destroy(dev);
            }
        }
        Ok(())
    }

    /// Creates the bindless heap on first use: one zero 1x1 texture per heap target (what the
    /// hardware reads from an empty or mismatched slot) and a default sampler fill every slot.
    fn ensure_bindless_heap(&mut self) -> Res<()> {
        if self.bindless_heap.is_some() {
            return Ok(());
        }
        if !self.device_limits.bindless_texture_heap {
            return Err(E::UnsupportedDeviceFeature("bindless_texture_heap"));
        }
        let host_flags = Mpf::HOST_VISIBLE.bitor(Mpf::HOST_COHERENT);
        let mut null_views = [vk::ImageView::null(); viberden_shader::BINDLESS_HEAP_TARGETS.len()];
        for (view_slot, target) in null_views
            .iter_mut()
            .zip(viberden_shader::BINDLESS_HEAP_TARGETS)
        {
            let array_layers = match target {
                viberden_shader::TexTarget::ColorCube
                | viberden_shader::TexTarget::ColorArrayCube => 6,
                _ => 1,
            };
            let data = vec![0u8; 4 * array_layers as usize];
            let upload = Maxwell3dTextureUpload {
                vk_format: vk::Format::R8G8B8A8_UNORM,
                is_bc: false,
                aspect: vk::ImageAspectFlags::COLOR,
                target,
                width: 1,
                height: 1,
                depth: 1,
                array_layers,
                mip_levels: 1,
                swizzle: [vk::ComponentSwizzle::IDENTITY; 4],
                mip_regions: vec![Maxwell3dMipCopyRegion {
                    mip_level: 0,
                    width: 1,
                    height: 1,
                    depth: 1,
                    buffer_offset: 0,
                    buffer_row_length: 0,
                    buffer_image_height: 0,
                }],
                data: &data,
                sampler: Maxwell3dSamplerConfig::default(),
            };
            let (_, view_type, _) = tex_target_to_vk_types(target);
            let ctx = self.context.as_ref().ok_or_else(finished_err)?;
            let (_, dev) = dev_handles(ctx)?;
            let mut tex = ResidentTextureImage::create_general(ctx, &upload)?;
            let view = tex.get_or_create_view(
                dev,
                ResidentImageViewKey {
                    view_type,
                    vk_format: upload.vk_format,
                    aspect: upload.aspect,
                    mip_levels: 1,
                    array_layers,
                    swizzle: upload.swizzle,
                },
            );
            let image = tex.image;
            // Owned from here on, so an error below still frees it at shutdown.
            self.heap_null_textures.push(tex);
            *view_slot = view?;
            let len = u64::try_from(data.len())
                .map_err(|_| E::RecorderStateViolation("invalid_maxwell_texture_upload"))?;
            let staging = VkBufferEntry::create(ctx, len, BufUse::TRANSFER_SRC, host_flags, false)?;
            let res = staging.write_host(ctx, &data).and_then(|()| {
                self.record_and_submit_tex_upload(
                    image,
                    Some(&staging),
                    upload.aspect,
                    1,
                    array_layers,
                    &upload.mip_regions,
                )
            });
            if let Some(ctx) = self.context.as_ref() {
                staging.destroy(ctx);
            }
            res?;
        }
        let ctx = self.context.as_ref().ok_or_else(finished_err)?;
        let (_, dev) = dev_handles(ctx)?;
        if self.heap_null_sampler == vk::Sampler::null() {
            let info = Maxwell3dSamplerConfig::default().to_vk_create_info(
                self.device_limits.sampler_anisotropy(),
                self.device_limits.max_sampler_anisotropy,
                self.device_limits.max_sampler_lod_bias,
            );
            // SAFETY: `dev` is live and `info` is a valid default sampler.
            self.heap_null_sampler = unsafe { dev.create_sampler(&info, None) }
                .map_err(|e| vk_err("vkCreateSampler", e))?;
        }
        self.bindless_heap = Some(BindlessHeap::create(
            dev,
            null_views,
            self.heap_null_sampler,
        )?);
        Ok(())
    }

    /// Binds this draw's heap textures into `bound_textures` under `(HEAP_BIND_STAGE, tic)` and
    /// drops heap slots the draw no longer has, so they stop pinning their images.
    fn retain_heap_bound_textures(&mut self, input: &HeapDrawInput<'_>) {
        let keep = input.tics();
        self.bound_textures.retain(|&(stage, tic), _| {
            stage != HEAP_BIND_STAGE || keep.binary_search(&tic).is_ok()
        });
    }

    /// Brings the heap to `input` (or keeps its content when `None`) and returns the set to bind
    /// at set 1. A changed slot first flushes the pending batch if recorded work bound the heap,
    /// because descriptor contents are read at submission.
    fn sync_bindless_heap(&mut self, input: Option<&HeapDrawInput<'_>>) -> Res<vk::DescriptorSet> {
        let t0 = Instant::now();
        self.ensure_bindless_heap()?;
        if let Some(input) = input {
            let mut images = Vec::with_capacity(
                input
                    .textures
                    .len()
                    .saturating_add(input.resident_bindings.len()),
            );
            for &(tic, binding) in &input.bindings() {
                if let Some(b) = self.bound_textures.get(&(HEAP_BIND_STAGE, tic)) {
                    images.push(HeapImageSlot {
                        tic,
                        binding,
                        view: b.view,
                        layout: b.layout,
                    });
                }
            }
            let mut samplers = Vec::with_capacity(input.samplers.len());
            for &(tsc, cfg) in input.samplers {
                let sampler = self.get_or_create_sampler(cfg)?;
                self.heap_sampler_pins.insert(sampler);
                samplers.push((tsc, sampler));
            }
            let heap = self.bindless_heap.as_ref().ok_or_else(finished_err)?;
            let diff = heap.diff(&images, &samplers);
            if !diff.is_empty() && heap.used_in_pending {
                self.flush_pending_batch()?;
                self.bindless_heap_flushes = self.bindless_heap_flushes.saturating_add(1);
                self.perf
                    .vk_bindless_flushes
                    .fetch_add(1, Ordering::Relaxed);
            }
            self.bindless_heap_writes = self
                .bindless_heap_writes
                .saturating_add(u64::try_from(diff.len()).unwrap_or(u64::MAX));
            let ctx = self.context.as_ref().ok_or_else(finished_err)?;
            let (_, dev) = dev_handles(ctx)?;
            let heap = self.bindless_heap.as_mut().ok_or_else(finished_err)?;
            heap.apply(dev, &diff, &images, &samplers);
            self.heap_sampler_pins = samplers.iter().map(|&(_, s)| s).collect();
        }
        let heap = self.bindless_heap.as_mut().ok_or_else(finished_err)?;
        heap.used_in_pending = true;
        Vk3dPerfAtomics::add_ns(&self.perf.vk_bindless_ns, t0);
        Ok(heap.set)
    }

    fn record_and_submit_tex_upload(
        &mut self,
        image: vk::Image,
        staging: Option<&VkBufferEntry>,
        aspect: vk::ImageAspectFlags,
        mip_levels: u32,
        array_layers: u32,
        regions: &[Maxwell3dMipCopyRegion],
    ) -> Res<()> {
        let cb = self.begin_command_buffer()?;
        {
            let ctx = self.context.as_ref().ok_or_else(finished_err)?;
            let (_, dev) = dev_handles(ctx)?;
            let full_range = vk::ImageSubresourceRange {
                aspect_mask: aspect,
                base_mip_level: 0,
                level_count: mip_levels,
                base_array_layer: 0,
                layer_count: array_layers,
            };
            if let Some(staging) = staging {
                cmd_image_barrier_range(
                    dev,
                    cb,
                    image,
                    full_range,
                    Lay::UNDEFINED,
                    Lay::TRANSFER_DST_OPTIMAL,
                );
                let copies: Vec<vk::BufferImageCopy> = regions
                    .iter()
                    .map(|r| {
                        vk::BufferImageCopy::default()
                            .buffer_offset(r.buffer_offset)
                            .buffer_row_length(r.buffer_row_length)
                            .buffer_image_height(r.buffer_image_height)
                            .image_subresource(vk::ImageSubresourceLayers {
                                aspect_mask: aspect,
                                mip_level: r.mip_level,
                                base_array_layer: 0,
                                layer_count: array_layers,
                            })
                            .image_extent(vk::Extent3D {
                                width: r.width,
                                height: r.height,
                                depth: r.depth,
                            })
                    })
                    .collect();
                // SAFETY: `staging.buffer` holds all mip regions and `image` is in `TRANSFER_DST_OPTIMAL`.
                unsafe {
                    dev.cmd_copy_buffer_to_image(
                        cb,
                        staging.buffer,
                        image,
                        Lay::TRANSFER_DST_OPTIMAL,
                        &copies,
                    );
                }
                cmd_tex_to_shader_read_range(dev, cb, image, full_range);
            } else {
                // Metadata-only (`TXQ` query-only) image: transition directly without staging copy.
                cmd_image_barrier_range(
                    dev,
                    cb,
                    image,
                    full_range,
                    Lay::UNDEFINED,
                    Lay::SHADER_READ_ONLY_OPTIMAL,
                );
            }
        }
        self.submit_and_wait(cb)
    }

    /// Uploads a 2D RGBA/BGRA texture via staging buffer into descriptor set 0 `(stage, slot)`
    /// (binding `texture_2d_descriptor_binding(stage, slot)`), replacing any previous texture in that slot.
    pub fn upload_texture_2d(
        &mut self,
        stage: ShaderStage,
        slot: u32,
        upload: &Maxwell3dTexture2dUpload<'_>,
    ) -> Res<()> {
        let (vk_format, expected_bytes) = validate_texture_2d_upload(
            stage,
            slot,
            upload,
            self.device_limits.max_image_dimension_2d,
        )?;
        let host_flags = Mpf::HOST_VISIBLE.bitor(Mpf::HOST_COHERENT);
        let view_key = ResidentImageViewKey {
            view_type: vk::ImageViewType::TYPE_2D,
            vk_format,
            aspect: vk::ImageAspectFlags::COLOR,
            mip_levels: 1,
            array_layers: 1,
            swizzle: [vk::ComponentSwizzle::IDENTITY; 4],
        };
        let sampler = self.get_or_create_sampler(upload.sampler.for_view_format(vk_format))?;
        let (tex, view, staging) = {
            let ctx = self.context.as_ref().ok_or_else(finished_err)?;
            let mut tex = ResidentTextureImage::create_2d(
                ctx,
                upload.width,
                upload.height,
                vk_format,
                upload.pixels.len(),
            )?;
            let (_, dev) = dev_handles(ctx)?;
            let view = match tex.get_or_create_view(dev, view_key) {
                Ok(v) => v,
                Err(e) => {
                    tex.destroy(dev);
                    return Err(e);
                }
            };
            let staging = match VkBufferEntry::create(
                ctx,
                expected_bytes,
                BufUse::TRANSFER_SRC,
                host_flags,
                false,
            ) {
                Ok(buf) => buf,
                Err(e) => {
                    tex.destroy(dev);
                    return Err(e);
                }
            };
            if let Err(e) = staging.write_host(ctx, upload.pixels) {
                staging.destroy(ctx);
                tex.destroy(dev);
                return Err(e);
            }
            (tex, view, staging)
        };

        let copy_res =
            self.record_and_submit_tex2d_upload(tex.image, &staging, upload.width, upload.height);
        if let Some(ctx) = self.context.as_ref() {
            staging.destroy(ctx);
        }
        if let Err(e) = copy_res {
            if let Some(ctx) = self.context.as_ref()
                && let Ok((_, dev)) = dev_handles(ctx)
            {
                tex.destroy(dev);
            }
            return Err(e);
        }

        let content_id = self.next_unkeyed_content_id();
        let res_key = ResidentTextureKey {
            address: 0,
            width: upload.width,
            height: upload.height,
            depth: 1,
            mip_levels: 1,
            array_layers: 1,
            sample_count: 1,
            format: u32::from_ne_bytes(vk_format.as_raw().to_ne_bytes()),
            layout: crate::maxwell_3d_state::tex_target_to_layout_tag(
                viberden_shader::TexTarget::Color2D,
            ),
            content_id,
        };
        let image = tex.image;
        let mut retired = Vec::new();
        self.insert_resident_texture(res_key, tex, &mut retired);
        self.bound_textures.insert(
            (stage.as_u8(), slot),
            crate::maxwell_3d_state::BoundTextureSlot {
                image,
                view,
                sampler,
                layout: Lay::SHADER_READ_ONLY_OPTIMAL,
            },
        );
        if !retired.is_empty()
            && let Some(ctx) = self.context.as_ref()
            && let Ok((_, dev)) = dev_handles(ctx)
        {
            for old in retired {
                old.destroy(dev);
            }
        }
        Ok(())
    }

    fn record_and_submit_tex2d_upload(
        &mut self,
        image: vk::Image,
        staging: &VkBufferEntry,
        width: u32,
        height: u32,
    ) -> Res<()> {
        let cb = self.begin_command_buffer()?;
        {
            let ctx = self.context.as_ref().ok_or_else(finished_err)?;
            let (_, dev) = dev_handles(ctx)?;
            cmd_image_barrier(dev, cb, image, Lay::UNDEFINED, Lay::TRANSFER_DST_OPTIMAL)?;
            let copy = [vk::BufferImageCopy::default()
                .image_subresource(COLOR_LAYERS)
                .image_extent(vk::Extent3D {
                    width,
                    height,
                    depth: 1,
                })];
            // SAFETY: `staging.buffer` holds `width * height * 4` bytes and `image` is in `TRANSFER_DST_OPTIMAL`.
            unsafe {
                dev.cmd_copy_buffer_to_image(
                    cb,
                    staging.buffer,
                    image,
                    Lay::TRANSFER_DST_OPTIMAL,
                    &copy,
                );
            }
            cmd_tex2d_barrier_transfer_to_shader_read(dev, cb, image);
        }
        self.submit_and_wait(cb)
    }

    fn begin_command_buffer_raw(&self) -> Res<vk::CommandBuffer> {
        let ctx = self.context.as_ref().ok_or_else(finished_err)?;
        let (h, dev) = dev_handles(ctx)?;
        let cb = h.command_buffer;
        // SAFETY: Previous command buffer submission completed on `self.fence_seq`.
        unsafe { dev.reset_command_buffer(cb, vk::CommandBufferResetFlags::empty()) }
            .map_err(|e| vk_err("vkResetCommandBuffer", e))?;
        let begin_info = vk::CommandBufferBeginInfo::default()
            .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT);
        // SAFETY: `cb` was reset above and belongs to `dev`.
        unsafe { dev.begin_command_buffer(cb, &begin_info) }
            .map_err(|e| vk_err("vkBeginCommandBuffer", e))?;
        Ok(cb)
    }

    fn begin_command_buffer(&mut self) -> Res<vk::CommandBuffer> {
        self.flush_pending_batch()?;
        self.begin_command_buffer_raw()
    }

    fn acquire_batched_command_buffer(&mut self) -> Res<vk::CommandBuffer> {
        if let Some(cb) = self.pending_cb {
            Ok(cb)
        } else {
            let cb = self.begin_command_buffer_raw()?;
            self.pending_cb = Some(cb);
            Ok(cb)
        }
    }

    fn apply_coherence_with_rollback(
        &mut self,
        key: &ResidentSurfaceKey,
        epoch: Option<u64>,
        stamps: &Arc<[(PageIndex, ContentEpoch)]>,
    ) {
        if epoch.is_none() && stamps.is_empty() {
            return;
        }
        let mut changed = false;
        if let Some(entry) = self.resident_surfaces.get_mut(key) {
            let epoch_changed = epoch.is_some() && entry.region_write_epoch != epoch;
            let stamps_changed =
                !stamps.is_empty() && entry.page_stamps.as_ref() != stamps.as_ref();
            if epoch_changed || stamps_changed {
                self.pending_coherence_commits.push((
                    key.clone(),
                    entry.region_write_epoch,
                    Arc::clone(&entry.page_stamps),
                ));
                if epoch_changed {
                    entry.region_write_epoch = epoch;
                }
                if stamps_changed {
                    entry.page_stamps = Arc::clone(stamps);
                }
                changed = true;
            }
        }
        if changed {
            self.resident_surfaces.mark_snapshot_changed();
        }
    }

    fn rollback_pending_coherence(&mut self) {
        let mut changed = false;
        for (key, prev_epoch, prev_stamps) in self.pending_coherence_commits.drain(..).rev() {
            if let Some(entry) = self.resident_surfaces.get_mut(&key)
                && (entry.region_write_epoch != prev_epoch
                    || entry.page_stamps.as_ref() != prev_stamps.as_ref())
            {
                entry.region_write_epoch = prev_epoch;
                entry.page_stamps = prev_stamps;
                changed = true;
            }
        }
        if changed {
            self.resident_surfaces.mark_snapshot_changed();
        }
    }

    pub(crate) fn flush_pending_batch(&mut self) -> Res<()> {
        let Some(cb) = self.pending_cb.take() else {
            return Ok(());
        };
        self.resident_batch_flushes = self.resident_batch_flushes.saturating_add(1);
        self.perf.vk_batch_flushes.fetch_add(1, Ordering::Relaxed);
        if let Some(heap) = self.bindless_heap.as_mut() {
            heap.used_in_pending = false;
        }
        let submit_res = self.submit_and_wait(cb);
        if submit_res.is_ok() {
            self.pending_coherence_commits.clear();
        } else {
            self.rollback_pending_coherence();
        }
        let transient = std::mem::replace(&mut self.pending_transient, DrawTransient::empty());
        if let Some(ctx) = self.context.as_ref() {
            transient.destroy(ctx);
        }
        self.reset_transient_draw_pools();
        self.pending_ops = 0;
        submit_res
    }

    fn can_defer_current_op(
        &self,
        force_flush: bool,
        has_writable_resources: bool,
        desc_pool: vk::DescriptorPool,
    ) -> bool {
        if force_flush {
            self.perf
                .vk_defer_reject_force
                .fetch_add(1, Ordering::Relaxed);
            return false;
        }
        if has_writable_resources {
            self.perf
                .vk_defer_reject_writable
                .fetch_add(1, Ordering::Relaxed);
            return false;
        }
        if desc_pool != vk::DescriptorPool::null() {
            self.perf
                .vk_defer_reject_pool
                .fetch_add(1, Ordering::Relaxed);
            return false;
        }
        if self.pending_ops >= MAX_BATCHED_RESIDENT_OPS {
            self.perf
                .vk_defer_reject_cap
                .fetch_add(1, Ordering::Relaxed);
            return false;
        }
        if !self
            .upload_ring
            .as_ref()
            .is_none_or(|r| r.remaining_before_wrap() >= MIN_BATCH_RING_HEADROOM_BYTES)
        {
            self.perf
                .vk_defer_reject_ring
                .fetch_add(1, Ordering::Relaxed);
            return false;
        }
        true
    }

    fn submit_and_wait(&mut self, cb: vk::CommandBuffer) -> Res<()> {
        let t0 = Instant::now();
        let ctx = self.context.as_ref().ok_or_else(finished_err)?;
        let (h, dev) = dev_handles(ctx)?;
        // SAFETY: `cb` is recording outside any render pass.
        unsafe { dev.end_command_buffer(cb) }.map_err(|e| vk_err("vkEndCommandBuffer", e))?;
        let next_val = self
            .fence_seq
            .get()
            .checked_add(1)
            .ok_or(E::FenceExhausted)?;
        let next_fence = GpuFenceSeq::new(next_val);
        let vals = [next_fence.get()];
        let sems = [h.timeline_semaphore];
        let cbs = [cb];
        let mut tl = vk::TimelineSemaphoreSubmitInfo::default().signal_semaphore_values(&vals);
        let sub = vk::SubmitInfo::default()
            .command_buffers(&cbs)
            .signal_semaphores(&sems)
            .push_next(&mut tl);
        // SAFETY: `cb` is executable and `h.timeline_semaphore` belongs to `dev`.
        unsafe { dev.queue_submit(h.queue, &[sub], vk::Fence::null()) }
            .map_err(|e| vk_err("vkQueueSubmit", e))?;
        self.fence_seq = next_fence;
        let res = wait_timeline_semaphore_raw(dev, h.timeline_semaphore, next_fence)
            .map_err(|e| vk_err("vkWaitSemaphores", e));
        self.perf.vk_submits.fetch_add(1, Ordering::Relaxed);
        Vk3dPerfAtomics::add_ns(&self.perf.vk_submit_wait_ns, t0);
        res
    }

    /// Uploads raw tightly-packed target-format pixels (`width * height * bpp` bytes in native
    /// target byte order) into offscreen color target `0`.
    pub fn upload_color_target_raw(&mut self, pixels: &[u8]) -> Res<()> {
        self.upload_color_target_raw_at(0, pixels)
    }

    /// Uploads raw tightly-packed target-format pixels (`width * height * bpp` bytes in native
    /// target byte order) into offscreen color target `attachment_index` so guest CPU/I2M/DMA
    /// writes remain the source of truth before draws.
    pub fn upload_color_target_raw_at(
        &mut self,
        attachment_index: usize,
        pixels: &[u8],
    ) -> Res<()> {
        if self.sample_count.is_multisampled() {
            return Err(E::UnsupportedPacket("msaa_direct_transfer_unsupported"));
        }
        let (old_layout, image, width, height, bpp) = {
            let t = self
                .targets
                .get(attachment_index)
                .ok_or_else(finished_err)?;
            (
                t.layout,
                t.image,
                t.width,
                t.height,
                t.rt_format.bytes_per_pixel(),
            )
        };
        let expected_u64 = u64::from(width)
            .checked_mul(u64::from(height))
            .and_then(|px| px.checked_mul(u64::from(bpp)))
            .ok_or(E::RecorderStateViolation("color_upload_size_mismatch"))?;
        let actual_u64 = u64::try_from(pixels.len())
            .map_err(|_| E::RecorderStateViolation("color_upload_size_mismatch"))?;
        if actual_u64 != expected_u64 {
            return Err(E::RecorderStateViolation("color_upload_size_mismatch"));
        }
        let host_flags = Mpf::HOST_VISIBLE.bitor(Mpf::HOST_COHERENT);
        let staging = {
            let ctx = self.context.as_ref().ok_or_else(finished_err)?;
            let buf =
                VkBufferEntry::create(ctx, expected_u64, BufUse::TRANSFER_SRC, host_flags, false)?;
            if let Err(e) = buf.write_host(ctx, pixels) {
                buf.destroy(ctx);
                return Err(e);
            }
            buf
        };
        let copy_res =
            self.record_and_submit_color_upload(image, old_layout, &staging, width, height);
        if let Some(ctx) = self.context.as_ref() {
            staging.destroy(ctx);
        }
        copy_res?;
        if let Some(t) = self.targets.get_mut(attachment_index) {
            t.layout = Lay::COLOR_ATTACHMENT_OPTIMAL;
            t.initialized = true;
        }
        Ok(())
    }

    fn record_and_submit_color_upload(
        &mut self,
        image: vk::Image,
        old_layout: Lay,
        staging: &VkBufferEntry,
        width: u32,
        height: u32,
    ) -> Res<()> {
        let cb = self.begin_command_buffer()?;
        {
            let ctx = self.context.as_ref().ok_or_else(finished_err)?;
            let (_, dev) = dev_handles(ctx)?;
            cmd_image_barrier(dev, cb, image, old_layout, Lay::TRANSFER_DST_OPTIMAL)?;
            let copy = [vk::BufferImageCopy::default()
                .image_subresource(COLOR_LAYERS)
                .image_extent(vk::Extent3D {
                    width,
                    height,
                    depth: 1,
                })];
            // SAFETY: `staging.buffer` holds `width * height * 4` bytes and `image` is in `TRANSFER_DST_OPTIMAL`.
            unsafe {
                dev.cmd_copy_buffer_to_image(
                    cb,
                    staging.buffer,
                    image,
                    Lay::TRANSFER_DST_OPTIMAL,
                    &copy,
                );
            }
            cmd_image_barrier(
                dev,
                cb,
                image,
                Lay::TRANSFER_DST_OPTIMAL,
                Lay::COLOR_ATTACHMENT_OPTIMAL,
            )?;
        }
        self.submit_and_wait(cb)
    }

    /// Uploads raw tightly-packed `D32_SFLOAT` depth bytes (`width * height * 4` bytes) into the
    /// offscreen `D32_SFLOAT_S8_UINT` depth target so guest RAM remains the source of truth for `ZETA`.
    pub fn upload_depth_target_f32(&mut self, bytes: &[u8]) -> Res<()> {
        self.upload_depth_aspect_4b(MaxwellDepthFormat::D32SfloatS8Uint, bytes)
    }

    /// Uploads raw tightly-packed `X8_D24_UNORM_PACK32` depth words (`width * height * 4` bytes,
    /// little-endian, low 24 bits) into the offscreen `D24_UNORM_S8_UINT` depth target (converting
    /// `u24 -> f32` when emulated via `D32_SFLOAT_S8_UINT`).
    pub fn upload_depth_target_u24(&mut self, z24_words_le: &[u8]) -> Res<()> {
        let emulated = {
            let d = self.depth_target.as_ref().ok_or_else(finished_err)?;
            let _ = validate_depth_upload_bytes(
                d,
                MaxwellDepthFormat::D24UnormS8Uint,
                z24_words_le.len(),
            )?;
            d.emulated_d24_via_d32
        };
        let staging_bytes = if emulated {
            encode_u24_le_to_f32_le(z24_words_le)
        } else {
            let mut masked = z24_words_le.to_vec();
            for chunk in masked.as_chunks_mut::<4>().0 {
                chunk[3] = 0;
            }
            masked
        };
        self.upload_depth_aspect_4b(MaxwellDepthFormat::D24UnormS8Uint, &staging_bytes)
    }

    fn upload_depth_aspect_4b(
        &mut self,
        expected_format: MaxwellDepthFormat,
        bytes: &[u8],
    ) -> Res<()> {
        if self.sample_count.is_multisampled() {
            return Err(E::UnsupportedPacket("msaa_direct_transfer_unsupported"));
        }
        let (old_layout, image, width, height, expected_u64) = {
            let d = self.depth_target.as_ref().ok_or_else(finished_err)?;
            let expected_u64 = validate_depth_upload_bytes(d, expected_format, bytes.len())?;
            (d.layout, d.image, d.width, d.height, expected_u64)
        };
        let host_flags = Mpf::HOST_VISIBLE.bitor(Mpf::HOST_COHERENT);
        let staging = {
            let ctx = self.context.as_ref().ok_or_else(finished_err)?;
            let buf =
                VkBufferEntry::create(ctx, expected_u64, BufUse::TRANSFER_SRC, host_flags, false)?;
            if let Err(e) = buf.write_host(ctx, bytes) {
                buf.destroy(ctx);
                return Err(e);
            }
            buf
        };
        let copy_res = self.record_and_submit_depth_stencil_upload(
            image,
            old_layout,
            &staging,
            width,
            height,
            DEPTH_LAYERS,
        );
        if let Some(ctx) = self.context.as_ref() {
            staging.destroy(ctx);
        }
        copy_res?;
        if let Some(d) = self.depth_target.as_mut() {
            d.layout = Lay::DEPTH_STENCIL_ATTACHMENT_OPTIMAL;
            d.initialized = true;
        }
        Ok(())
    }

    /// Uploads raw tightly-packed `S8_UINT` stencil bytes (`width * height` bytes) into the
    /// offscreen depth/stencil target so guest RAM remains the source of truth for stencil.
    pub fn upload_stencil_target_u8(&mut self, bytes: &[u8]) -> Res<()> {
        if self.sample_count.is_multisampled() {
            return Err(E::UnsupportedPacket("msaa_direct_transfer_unsupported"));
        }
        let (old_layout, image, width, height) = {
            let d = self.depth_target.as_ref().ok_or_else(finished_err)?;
            (d.layout, d.image, d.width, d.height)
        };
        let expected_u64 = u64::from(width)
            .checked_mul(u64::from(height))
            .ok_or(E::RecorderStateViolation("stencil_upload_size_mismatch"))?;
        let actual_u64 = u64::try_from(bytes.len())
            .map_err(|_| E::RecorderStateViolation("stencil_upload_size_mismatch"))?;
        if actual_u64 != expected_u64 {
            return Err(E::RecorderStateViolation("stencil_upload_size_mismatch"));
        }
        let host_flags = Mpf::HOST_VISIBLE.bitor(Mpf::HOST_COHERENT);
        let staging = {
            let ctx = self.context.as_ref().ok_or_else(finished_err)?;
            let buf =
                VkBufferEntry::create(ctx, expected_u64, BufUse::TRANSFER_SRC, host_flags, false)?;
            if let Err(e) = buf.write_host(ctx, bytes) {
                buf.destroy(ctx);
                return Err(e);
            }
            buf
        };
        let copy_res = self.record_and_submit_depth_stencil_upload(
            image,
            old_layout,
            &staging,
            width,
            height,
            STENCIL_LAYERS,
        );
        if let Some(ctx) = self.context.as_ref() {
            staging.destroy(ctx);
        }
        copy_res?;
        if let Some(d) = self.depth_target.as_mut() {
            d.layout = Lay::DEPTH_STENCIL_ATTACHMENT_OPTIMAL;
            d.stencil_initialized = true;
        }
        Ok(())
    }

    fn record_and_submit_depth_stencil_upload(
        &mut self,
        image: vk::Image,
        old_layout: Lay,
        staging: &VkBufferEntry,
        width: u32,
        height: u32,
        layers: vk::ImageSubresourceLayers,
    ) -> Res<()> {
        let cb = self.begin_command_buffer()?;
        {
            let ctx = self.context.as_ref().ok_or_else(finished_err)?;
            let (_, dev) = dev_handles(ctx)?;
            cmd_depth_barrier(dev, cb, image, old_layout, Lay::TRANSFER_DST_OPTIMAL)?;
            let copy = [vk::BufferImageCopy::default()
                .image_subresource(layers)
                .image_extent(vk::Extent3D {
                    width,
                    height,
                    depth: 1,
                })];
            // SAFETY: `staging.buffer` holds the exact aspect byte size and `image` is in `TRANSFER_DST_OPTIMAL`.
            unsafe {
                dev.cmd_copy_buffer_to_image(
                    cb,
                    staging.buffer,
                    image,
                    Lay::TRANSFER_DST_OPTIMAL,
                    &copy,
                );
            }
            cmd_depth_barrier(
                dev,
                cb,
                image,
                Lay::TRANSFER_DST_OPTIMAL,
                Lay::DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
            )?;
        }
        self.submit_and_wait(cb)
    }

    /// Reads back the offscreen `D32_SFLOAT` depth aspect as tightly packed little-endian `f32`
    /// bytes (`width * height * 4`).
    pub fn readback_depth_f32(&mut self) -> Res<Vec<u8>> {
        self.readback_depth_aspect_4b(MaxwellDepthFormat::D32SfloatS8Uint)
    }

    /// Reads back the offscreen `D24_UNORM_S8_UINT` depth aspect as tightly packed little-endian
    /// `X8_D24_UNORM_PACK32` words (`width * height * 4`, top byte masked to `0`, converting
    /// `f32 -> u24` when emulated via `D32_SFLOAT_S8_UINT`).
    pub fn readback_depth_u24(&mut self) -> Res<Vec<u8>> {
        let emulated = self
            .depth_target
            .as_ref()
            .ok_or_else(finished_err)?
            .emulated_d24_via_d32;
        let mut out = self.readback_depth_aspect_4b(MaxwellDepthFormat::D24UnormS8Uint)?;
        if emulated {
            decode_f32_le_to_u24_le(&mut out);
        } else {
            for chunk in out.as_chunks_mut::<4>().0 {
                chunk[3] = 0;
            }
        }
        Ok(out)
    }

    fn readback_depth_aspect_4b(&mut self, expected_format: MaxwellDepthFormat) -> Res<Vec<u8>> {
        if self.sample_count.is_multisampled() {
            return Err(E::UnsupportedPacket("msaa_direct_transfer_unsupported"));
        }
        let (old_layout, initialized, image, width, height, format) = {
            let d = self.depth_target.as_ref().ok_or_else(finished_err)?;
            (
                d.layout,
                d.initialized,
                d.image,
                d.width,
                d.height,
                d.format,
            )
        };
        if format != expected_format {
            return Err(E::RecorderStateViolation("depth_format_mismatch"));
        }
        if !initialized {
            return Err(E::RecorderStateViolation("readback_uninitialized_depth"));
        }
        let rb_err = || E::ReadbackError(String::from("depth_readback_size_overflow"));
        let rb_u64 = u64::from(width)
            .checked_mul(u64::from(height))
            .and_then(|px| px.checked_mul(4))
            .ok_or_else(rb_err)?;
        let rb_usize = usize::try_from(rb_u64).map_err(|_| rb_err())?;

        let staging = {
            let ctx = self.context.as_ref().ok_or_else(finished_err)?;
            VkBufferEntry::create_readback(ctx, rb_u64, BufUse::TRANSFER_DST)?
        };
        let copy_res = self.record_and_submit_depth_stencil_readback(
            image,
            old_layout,
            width,
            height,
            &staging,
            rb_u64,
            DEPTH_LAYERS,
        );
        let read_res = match copy_res {
            Ok(()) => {
                if let Some(d) = self.depth_target.as_mut() {
                    d.layout = Lay::TRANSFER_SRC_OPTIMAL;
                }
                let ctx = self.context.as_ref().ok_or_else(finished_err)?;
                staging.read_host(ctx, rb_usize)
            }
            Err(e) => Err(e),
        };
        if let Some(ctx) = self.context.as_ref() {
            staging.destroy(ctx);
        }
        read_res
    }

    /// Reads back the offscreen `S8_UINT` stencil aspect as tightly packed `u8` bytes
    /// (`width * height`).
    pub fn readback_stencil_u8(&mut self) -> Res<Vec<u8>> {
        if self.sample_count.is_multisampled() {
            return Err(E::UnsupportedPacket("msaa_direct_transfer_unsupported"));
        }
        let (old_layout, initialized, image, width, height) = {
            let d = self.depth_target.as_ref().ok_or_else(finished_err)?;
            (d.layout, d.stencil_initialized, d.image, d.width, d.height)
        };
        if !initialized {
            return Err(E::RecorderStateViolation("readback_uninitialized_stencil"));
        }
        let rb_err = || E::ReadbackError(String::from("stencil_readback_size_overflow"));
        let rb_u64 = u64::from(width)
            .checked_mul(u64::from(height))
            .ok_or_else(rb_err)?;
        let rb_usize = usize::try_from(rb_u64).map_err(|_| rb_err())?;

        let staging = {
            let ctx = self.context.as_ref().ok_or_else(finished_err)?;
            VkBufferEntry::create_readback(ctx, rb_u64, BufUse::TRANSFER_DST)?
        };
        let copy_res = self.record_and_submit_depth_stencil_readback(
            image,
            old_layout,
            width,
            height,
            &staging,
            rb_u64,
            STENCIL_LAYERS,
        );
        let read_res = match copy_res {
            Ok(()) => {
                if let Some(d) = self.depth_target.as_mut() {
                    d.layout = Lay::TRANSFER_SRC_OPTIMAL;
                }
                let ctx = self.context.as_ref().ok_or_else(finished_err)?;
                staging.read_host(ctx, rb_usize)
            }
            Err(e) => Err(e),
        };
        if let Some(ctx) = self.context.as_ref() {
            staging.destroy(ctx);
        }
        read_res
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "internal helper groups validated Vulkan image-to-buffer copy parameters"
    )]
    fn record_and_submit_depth_stencil_readback(
        &mut self,
        image: vk::Image,
        old_layout: Lay,
        width: u32,
        height: u32,
        staging: &VkBufferEntry,
        rb_u64: u64,
        layers: vk::ImageSubresourceLayers,
    ) -> Res<()> {
        let cb = self.begin_command_buffer()?;
        {
            let ctx = self.context.as_ref().ok_or_else(finished_err)?;
            let (_, dev) = dev_handles(ctx)?;
            cmd_depth_barrier(dev, cb, image, old_layout, Lay::TRANSFER_SRC_OPTIMAL)?;
            let copy = [vk::BufferImageCopy {
                image_subresource: layers,
                image_extent: vk::Extent3D {
                    width,
                    height,
                    depth: 1,
                },
                ..Default::default()
            }];
            // SAFETY: `image` is in `TRANSFER_SRC_OPTIMAL` and `staging.size_bytes == rb_u64`.
            unsafe {
                dev.cmd_copy_image_to_buffer(
                    cb,
                    image,
                    Lay::TRANSFER_SRC_OPTIMAL,
                    staging.buffer,
                    &copy,
                );
            }
            let post_bar = [host_readback_buffer_barrier(staging.buffer, rb_u64)];
            // SAFETY: `cb` is outside a render pass; makes depth/stencil transfer write visible to host read.
            unsafe {
                dev.cmd_pipeline_barrier(
                    cb,
                    Stg::TRANSFER,
                    Stg::HOST,
                    vk::DependencyFlags::empty(),
                    &[],
                    &post_bar,
                    &[],
                );
            }
        }
        self.submit_and_wait(cb)
    }

    /// Vulkan instance of this session, while its context is alive.
    pub(crate) fn vk_instance(&self) -> Option<&ash::Instance> {
        self.context
            .as_ref()
            .and_then(crate::VkHeadlessContext::raw_instance)
    }

    /// Invalidates the offscreen depth/stencil attachment so a reused session bound to a different
    /// guest `ZETA` VA cannot read stale depth or stencil contents.
    pub fn invalidate_depth_target(&mut self) {
        if let Some(d) = self.depth_target.as_mut() {
            d.initialized = false;
            d.stencil_initialized = false;
            d.layout = Lay::UNDEFINED;
        }
    }

    /// Explicitly clears the offscreen color and/or D32 depth attachments before draws using a
    /// typed [`Maxwell3dClearColor`] matching the active target format's numeric class.
    pub fn clear_target_typed(
        &mut self,
        clear_color: Option<Maxwell3dClearColor>,
        clear_depth: Option<f32>,
    ) -> Res<()> {
        let validated_depth = match clear_depth {
            Some(d) => Some(validate_clear_depth(d)?),
            None => None,
        };
        if clear_color.is_none() && validated_depth.is_none() {
            let _ = self.context.as_ref().ok_or_else(finished_err)?;
            return Ok(());
        }
        let (old_color_layout, color_image, color_view, width, height, rt_format) = {
            let t = self.targets.first().ok_or_else(finished_err)?;
            (t.layout, t.image, t.view, t.width, t.height, t.rt_format)
        };
        let vk_clear_color = match clear_color {
            Some(cc) => Some(clear_color_to_vk(cc, rt_format)?),
            None => None,
        };
        let cb = self.begin_command_buffer()?;
        let (old_depth_layout, depth_image, depth_view, depth_emulated_d24) = {
            let d = self.depth_target.as_ref().ok_or_else(finished_err)?;
            (d.layout, d.image, d.view, d.emulated_d24_via_d32)
        };
        {
            let ctx = self.context.as_ref().ok_or_else(finished_err)?;
            let (_, dev) = dev_handles(ctx)?;
            let color_att = vk_clear_color.map(|color| {
                vk::RenderingAttachmentInfo::default()
                    .image_view(color_view)
                    .image_layout(Lay::COLOR_ATTACHMENT_OPTIMAL)
                    .load_op(vk::AttachmentLoadOp::CLEAR)
                    .store_op(vk::AttachmentStoreOp::STORE)
                    .clear_value(vk::ClearValue { color })
            });
            if color_att.is_some() {
                cmd_image_barrier(
                    dev,
                    cb,
                    color_image,
                    old_color_layout,
                    Lay::COLOR_ATTACHMENT_OPTIMAL,
                )?;
            }
            let depth_att = validated_depth.map(|d| {
                cmd_depth_barrier_to_attachment(dev, cb, depth_image, old_depth_layout);
                let effective_depth = if depth_emulated_d24 {
                    z24_to_f32(f32_to_z24(d))
                } else {
                    d
                };
                vk::RenderingAttachmentInfo::default()
                    .image_view(depth_view)
                    .image_layout(Lay::DEPTH_STENCIL_ATTACHMENT_OPTIMAL)
                    .load_op(vk::AttachmentLoadOp::CLEAR)
                    .store_op(vk::AttachmentStoreOp::STORE)
                    .clear_value(vk::ClearValue {
                        depth_stencil: vk::ClearDepthStencilValue {
                            depth: effective_depth,
                            stencil: 0,
                        },
                    })
            });
            let area = vk::Rect2D::default().extent(vk::Extent2D { width, height });
            let color_slice = color_att.as_slice();
            let mut info = vk::RenderingInfo::default()
                .render_area(area)
                .layer_count(1)
                .color_attachments(color_slice);
            if let Some(ref d_att) = depth_att {
                info = info.depth_attachment(d_att);
            }
            // SAFETY: `dev` has `dynamicRendering` enabled and all attached views are in attachment-optimal layout.
            unsafe { dev.cmd_begin_rendering(cb, &info) };
            // SAFETY: Dynamic rendering pass was opened immediately above.
            unsafe { dev.cmd_end_rendering(cb) };
        }
        self.submit_and_wait(cb)?;
        if clear_color.is_some()
            && let Some(t) = self.targets.first_mut()
        {
            t.layout = Lay::COLOR_ATTACHMENT_OPTIMAL;
            t.initialized = true;
        }
        if validated_depth.is_some()
            && let Some(d) = self.depth_target.as_mut()
        {
            d.layout = Lay::DEPTH_STENCIL_ATTACHMENT_OPTIMAL;
            d.initialized = true;
        }
        Ok(())
    }

    /// Explicitly clears the offscreen color and/or D32 depth attachments before draws.
    pub fn clear_target(
        &mut self,
        clear_color: Option<[f32; 4]>,
        clear_depth: Option<f32>,
    ) -> Res<()> {
        self.clear_target_typed(clear_color.map(Maxwell3dClearColor::Float), clear_depth)
    }

    /// Clears the offscreen color target to `rgba` (`[r, g, b, a]` in `0.0..=1.0`).
    pub fn clear_color(&mut self, rgba: [f32; 4]) -> Res<()> {
        self.clear_target(Some(rgba), None)
    }

    /// Clears a subrectangle `rect` of an already-initialized offscreen color target to a typed
    /// [`Maxwell3dClearColor`], preserving pixels outside `rect`.
    pub fn clear_color_rect_typed(
        &mut self,
        clear_color: Maxwell3dClearColor,
        rect: Maxwell3dScissor,
    ) -> Res<()> {
        let (old_layout, initialized, color_image, color_view, width, height, rt_format) = {
            let t = self.targets.first().ok_or_else(finished_err)?;
            (
                t.layout,
                t.initialized,
                t.image,
                t.view,
                t.width,
                t.height,
                t.rt_format,
            )
        };
        if !initialized {
            return Err(E::RecorderStateViolation("clear_rect_uninitialized_target"));
        }
        let vk_color = clear_color_to_vk(clear_color, rt_format)?;
        let Some(vk_rect) = resolve_scaled_clear_rect(
            rect,
            (self.native_width, self.native_height),
            (width, height),
            self.resolution_scale,
        )?
        else {
            return Ok(());
        };

        let cb = self.begin_command_buffer()?;
        {
            let ctx = self.context.as_ref().ok_or_else(finished_err)?;
            let (_, dev) = dev_handles(ctx)?;
            cmd_image_barrier(
                dev,
                cb,
                color_image,
                old_layout,
                Lay::COLOR_ATTACHMENT_OPTIMAL,
            )?;
            let color_att = [vk::RenderingAttachmentInfo::default()
                .image_view(color_view)
                .image_layout(Lay::COLOR_ATTACHMENT_OPTIMAL)
                .load_op(vk::AttachmentLoadOp::LOAD)
                .store_op(vk::AttachmentStoreOp::STORE)];
            let area = vk::Rect2D::default().extent(vk::Extent2D { width, height });
            let info = vk::RenderingInfo::default()
                .render_area(area)
                .layer_count(1)
                .color_attachments(&color_att);
            // SAFETY: `dev` has `dynamicRendering` enabled and `color_view` is in `COLOR_ATTACHMENT_OPTIMAL`.
            unsafe { dev.cmd_begin_rendering(cb, &info) };
            let clear_att = [vk::ClearAttachment {
                aspect_mask: vk::ImageAspectFlags::COLOR,
                color_attachment: 0,
                clear_value: vk::ClearValue { color: vk_color },
            }];
            let clear_rect = [vk::ClearRect {
                rect: vk_rect,
                base_array_layer: 0,
                layer_count: 1,
            }];
            // SAFETY: `cb` is inside dynamic rendering with color attachment 0 and `vk_rect` is within `render_area`.
            unsafe { dev.cmd_clear_attachments(cb, &clear_att, &clear_rect) };
            // SAFETY: Dynamic rendering pass was opened immediately above.
            unsafe { dev.cmd_end_rendering(cb) };
        }
        self.submit_and_wait(cb)?;
        if let Some(t) = self.targets.first_mut() {
            t.layout = Lay::COLOR_ATTACHMENT_OPTIMAL;
        }
        Ok(())
    }

    /// Clears a subrectangle `rect` of an already-initialized offscreen color target to `rgba`,
    /// preserving pixels outside `rect`.
    pub fn clear_color_rect(&mut self, rgba: [f32; 4], rect: Maxwell3dScissor) -> Res<()> {
        self.clear_color_rect_typed(Maxwell3dClearColor::Float(rgba), rect)
    }

    /// Executes a non-indexed Maxwell 3D draw (`vkCmdDraw`) into the offscreen color target.
    pub fn draw_arrays(
        &mut self,
        desc: &Maxwell3dDrawDesc<'_>,
        vertex_count: u32,
        first_vertex: u32,
    ) -> Res<()> {
        self.draw_arrays_instanced(desc, vertex_count, 1, first_vertex, 0)
    }

    /// Executes an instanced non-indexed Maxwell 3D draw (`vkCmdDraw`) into the offscreen color target.
    pub fn draw_arrays_instanced(
        &mut self,
        desc: &Maxwell3dDrawDesc<'_>,
        vertex_count: u32,
        instance_count: u32,
        first_vertex: u32,
        first_instance: u32,
    ) -> Res<()> {
        self.draw_arrays_instanced_mrt(
            desc,
            &[],
            vertex_count,
            instance_count,
            first_vertex,
            first_instance,
        )
    }

    /// Executes an instanced non-indexed Maxwell 3D draw (`vkCmdDraw`) into 1..=8 active offscreen
    /// color attachments, where `desc.blend_state` applies to RT0 and `extra_blend_states` applies
    /// to RT1..RTn.
    pub fn draw_arrays_instanced_mrt(
        &mut self,
        desc: &Maxwell3dDrawDesc<'_>,
        extra_blend_states: &[BlendState],
        vertex_count: u32,
        instance_count: u32,
        first_vertex: u32,
        first_instance: u32,
    ) -> Res<()> {
        self.draw_arrays_instanced_mrt_with_ssbos(
            desc,
            extra_blend_states,
            &[],
            vertex_count,
            instance_count,
            first_vertex,
            first_instance,
        )
        .map(|_| ())
    }

    /// Executes an instanced non-indexed Maxwell 3D draw with bound SSBOs, returning
    /// `(descriptor_binding, readback_bytes)` for every `ReadWrite` SSBO.
    #[expect(
        clippy::too_many_arguments,
        reason = "mirrors Vulkan vkCmdDraw parameters plus MRT blend states and SSBO slices"
    )]
    pub fn draw_arrays_instanced_mrt_with_ssbos(
        &mut self,
        desc: &Maxwell3dDrawDesc<'_>,
        extra_blend_states: &[BlendState],
        ssbos: &[(ShaderStage, u32, &[u8])],
        vertex_count: u32,
        instance_count: u32,
        first_vertex: u32,
        first_instance: u32,
    ) -> Res<Vec<(u32, Vec<u8>)>> {
        self.draw_arrays_instanced_mrt_with_resources(
            desc,
            extra_blend_states,
            ssbos,
            &[],
            vertex_count,
            instance_count,
            first_vertex,
            first_instance,
        )
        .map(|(ssbo_rb, _)| ssbo_rb)
    }

    /// Executes an instanced non-indexed Maxwell 3D draw with bound SSBOs and 2D storage images,
    /// returning `(ssbo_readbacks, storage_image_readbacks)` for every writable binding.
    #[expect(
        clippy::too_many_arguments,
        reason = "mirrors Vulkan vkCmdDraw parameters plus MRT blend states, SSBOs, and storage images"
    )]
    pub fn draw_arrays_instanced_mrt_with_resources(
        &mut self,
        desc: &Maxwell3dDrawDesc<'_>,
        extra_blend_states: &[BlendState],
        ssbos: &[(ShaderStage, u32, &[u8])],
        storage_images: &[Maxwell3dStorageImageInput<'_>],
        vertex_count: u32,
        instance_count: u32,
        first_vertex: u32,
        first_instance: u32,
    ) -> Res<Maxwell3dResourceReadbacks> {
        self.draw_arrays_instanced_mrt_with_shared_resources(
            desc,
            extra_blend_states,
            ssbos,
            &[],
            storage_images,
            vertex_count,
            instance_count,
            first_vertex,
            first_instance,
        )
    }

    /// Executes an instanced non-indexed Maxwell 3D draw with individual SSBOs, shared-backing
    /// coalesced SSBO groups (`#286(a)`), and 2D storage images.
    #[expect(
        clippy::too_many_arguments,
        reason = "mirrors Vulkan vkCmdDraw parameters plus MRT blend states, SSBOs, shared SSBOs, and storage images"
    )]
    pub fn draw_arrays_instanced_mrt_with_shared_resources(
        &mut self,
        desc: &Maxwell3dDrawDesc<'_>,
        extra_blend_states: &[BlendState],
        ssbos: &[(ShaderStage, u32, &[u8])],
        shared_ssbos: &[Maxwell3dSharedSsboGroup<'_>],
        storage_images: &[Maxwell3dStorageImageInput<'_>],
        vertex_count: u32,
        instance_count: u32,
        first_vertex: u32,
        first_instance: u32,
    ) -> Res<Maxwell3dResourceReadbacks> {
        self.draw_arrays_instanced_mrt_with_shared_and_tess(
            desc,
            None,
            extra_blend_states,
            ssbos,
            shared_ssbos,
            storage_images,
            vertex_count,
            instance_count,
            first_vertex,
            first_instance,
        )
    }

    /// Executes an instanced non-indexed Maxwell 3D draw with optional TCS/TES tessellation,
    /// individual/shared SSBOs, and 2D storage images.
    #[expect(
        clippy::too_many_arguments,
        reason = "mirrors Vulkan vkCmdDraw parameters plus tessellation, MRT blends, SSBOs, and storage images"
    )]
    pub fn draw_arrays_instanced_mrt_with_shared_and_tess(
        &mut self,
        desc: &Maxwell3dDrawDesc<'_>,
        tessellation: Option<Maxwell3dTessellationStages<'_>>,
        extra_blend_states: &[BlendState],
        ssbos: &[(ShaderStage, u32, &[u8])],
        shared_ssbos: &[Maxwell3dSharedSsboGroup<'_>],
        storage_images: &[Maxwell3dStorageImageInput<'_>],
        vertex_count: u32,
        instance_count: u32,
        first_vertex: u32,
        first_instance: u32,
    ) -> Res<Maxwell3dResourceReadbacks> {
        self.draw_common(
            desc,
            tessellation,
            extra_blend_states,
            ssbos,
            shared_ssbos,
            storage_images,
            DrawKind::Arrays {
                vertex_count,
                instance_count,
                first_vertex,
                first_instance,
            },
        )
    }

    /// Executes an indexed Maxwell 3D draw (`vkCmdDrawIndexed`) into the offscreen color target.
    pub fn draw_indexed(
        &mut self,
        desc: &Maxwell3dDrawDesc<'_>,
        indices: &[u8],
        index_type: Maxwell3dIndexType,
        index_count: u32,
        first_index: u32,
        vertex_offset: i32,
    ) -> Res<()> {
        self.draw_indexed_instanced(
            desc,
            indices,
            index_type,
            index_count,
            1,
            first_index,
            vertex_offset,
            0,
        )
    }

    /// Executes an instanced indexed Maxwell 3D draw (`vkCmdDrawIndexed`) into the offscreen color target.
    #[expect(
        clippy::too_many_arguments,
        reason = "mirrors Vulkan vkCmdDrawIndexed parameters directly"
    )]
    pub fn draw_indexed_instanced(
        &mut self,
        desc: &Maxwell3dDrawDesc<'_>,
        indices: &[u8],
        index_type: Maxwell3dIndexType,
        index_count: u32,
        instance_count: u32,
        first_index: u32,
        vertex_offset: i32,
        first_instance: u32,
    ) -> Res<()> {
        self.draw_indexed_instanced_mrt(
            desc,
            &[],
            indices,
            index_type,
            index_count,
            instance_count,
            first_index,
            vertex_offset,
            first_instance,
        )
    }

    /// Executes an instanced indexed Maxwell 3D draw (`vkCmdDrawIndexed`) into 1..=8 active
    /// offscreen color attachments, where `desc.blend_state` applies to RT0 and `extra_blend_states`
    /// applies to RT1..RTn.
    #[expect(
        clippy::too_many_arguments,
        reason = "mirrors Vulkan vkCmdDrawIndexed parameters plus per-RT blend states"
    )]
    pub fn draw_indexed_instanced_mrt(
        &mut self,
        desc: &Maxwell3dDrawDesc<'_>,
        extra_blend_states: &[BlendState],
        indices: &[u8],
        index_type: Maxwell3dIndexType,
        index_count: u32,
        instance_count: u32,
        first_index: u32,
        vertex_offset: i32,
        first_instance: u32,
    ) -> Res<()> {
        self.draw_indexed_instanced_mrt_with_ssbos(
            desc,
            extra_blend_states,
            &[],
            indices,
            index_type,
            index_count,
            instance_count,
            first_index,
            vertex_offset,
            first_instance,
        )
        .map(|_| ())
    }

    /// Executes an instanced indexed Maxwell 3D draw with bound SSBOs, returning
    /// `(descriptor_binding, readback_bytes)` for every `ReadWrite` SSBO.
    #[expect(
        clippy::too_many_arguments,
        reason = "mirrors Vulkan vkCmdDrawIndexed parameters plus MRT blend states and SSBO slices"
    )]
    pub fn draw_indexed_instanced_mrt_with_ssbos(
        &mut self,
        desc: &Maxwell3dDrawDesc<'_>,
        extra_blend_states: &[BlendState],
        ssbos: &[(ShaderStage, u32, &[u8])],
        indices: &[u8],
        index_type: Maxwell3dIndexType,
        index_count: u32,
        instance_count: u32,
        first_index: u32,
        vertex_offset: i32,
        first_instance: u32,
    ) -> Res<Vec<(u32, Vec<u8>)>> {
        self.draw_indexed_instanced_mrt_with_resources(
            desc,
            extra_blend_states,
            ssbos,
            &[],
            indices,
            index_type,
            index_count,
            instance_count,
            first_index,
            vertex_offset,
            first_instance,
        )
        .map(|(ssbo_rb, _)| ssbo_rb)
    }

    /// Executes an instanced indexed Maxwell 3D draw with bound SSBOs and 2D storage images,
    /// returning `(ssbo_readbacks, storage_image_readbacks)` for every writable binding.
    #[expect(
        clippy::too_many_arguments,
        reason = "mirrors Vulkan vkCmdDrawIndexed parameters plus MRT blend states, SSBOs, and storage images"
    )]
    pub fn draw_indexed_instanced_mrt_with_resources(
        &mut self,
        desc: &Maxwell3dDrawDesc<'_>,
        extra_blend_states: &[BlendState],
        ssbos: &[(ShaderStage, u32, &[u8])],
        storage_images: &[Maxwell3dStorageImageInput<'_>],
        indices: &[u8],
        index_type: Maxwell3dIndexType,
        index_count: u32,
        instance_count: u32,
        first_index: u32,
        vertex_offset: i32,
        first_instance: u32,
    ) -> Res<Maxwell3dResourceReadbacks> {
        self.draw_indexed_instanced_mrt_with_shared_resources(
            desc,
            extra_blend_states,
            ssbos,
            &[],
            storage_images,
            indices,
            index_type,
            index_count,
            instance_count,
            first_index,
            vertex_offset,
            first_instance,
        )
    }

    /// Executes an instanced indexed Maxwell 3D draw with individual SSBOs, shared-backing
    /// coalesced SSBO groups (`#286(a)`), and 2D storage images.
    #[expect(
        clippy::too_many_arguments,
        reason = "mirrors Vulkan vkCmdDrawIndexed parameters plus MRT blend states, SSBOs, shared SSBOs, and storage images"
    )]
    pub fn draw_indexed_instanced_mrt_with_shared_resources(
        &mut self,
        desc: &Maxwell3dDrawDesc<'_>,
        extra_blend_states: &[BlendState],
        ssbos: &[(ShaderStage, u32, &[u8])],
        shared_ssbos: &[Maxwell3dSharedSsboGroup<'_>],
        storage_images: &[Maxwell3dStorageImageInput<'_>],
        indices: &[u8],
        index_type: Maxwell3dIndexType,
        index_count: u32,
        instance_count: u32,
        first_index: u32,
        vertex_offset: i32,
        first_instance: u32,
    ) -> Res<Maxwell3dResourceReadbacks> {
        self.draw_indexed_instanced_mrt_with_shared_and_tess(
            desc,
            None,
            extra_blend_states,
            ssbos,
            shared_ssbos,
            storage_images,
            indices,
            index_type,
            index_count,
            instance_count,
            first_index,
            vertex_offset,
            first_instance,
        )
    }

    /// Executes an instanced indexed Maxwell 3D draw with optional TCS/TES tessellation,
    /// individual/shared SSBOs, and 2D storage images.
    #[expect(
        clippy::too_many_arguments,
        reason = "mirrors Vulkan vkCmdDrawIndexed parameters plus tessellation, MRT blends, SSBOs, and storage images"
    )]
    pub fn draw_indexed_instanced_mrt_with_shared_and_tess(
        &mut self,
        desc: &Maxwell3dDrawDesc<'_>,
        tessellation: Option<Maxwell3dTessellationStages<'_>>,
        extra_blend_states: &[BlendState],
        ssbos: &[(ShaderStage, u32, &[u8])],
        shared_ssbos: &[Maxwell3dSharedSsboGroup<'_>],
        storage_images: &[Maxwell3dStorageImageInput<'_>],
        indices: &[u8],
        index_type: Maxwell3dIndexType,
        index_count: u32,
        instance_count: u32,
        first_index: u32,
        vertex_offset: i32,
        first_instance: u32,
    ) -> Res<Maxwell3dResourceReadbacks> {
        self.draw_common(
            desc,
            tessellation,
            extra_blend_states,
            ssbos,
            shared_ssbos,
            storage_images,
            DrawKind::Indexed {
                indices,
                index_type,
                index_count,
                instance_count,
                first_index,
                vertex_offset,
                first_instance,
            },
        )
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "internal draw dispatch receives tessellation, MRT blends, SSBOs, and storage images"
    )]
    fn draw_common(
        &mut self,
        desc: &Maxwell3dDrawDesc<'_>,
        tessellation: Option<Maxwell3dTessellationStages<'_>>,
        extra_blend_states: &[BlendState],
        ssbos: &[(ShaderStage, u32, &[u8])],
        shared_ssbos: &[Maxwell3dSharedSsboGroup<'_>],
        storage_images: &[Maxwell3dStorageImageInput<'_>],
        kind: DrawKind<'_>,
    ) -> Res<Maxwell3dResourceReadbacks> {
        let (vk_vp, vk_sc) = resolve_draw_viewport_and_scissor(
            desc.viewport,
            desc.scissor,
            self.resolution_scale,
            &self.device_limits,
        )?;
        let (bias_const, bias_clamp, bias_slope) = validate_depth_bias_params(
            desc.rasterizer_state.depth_bias_mode,
            self.depth_bias,
            &self.device_limits,
        )?;
        desc.vertex_layout.validate_against(&self.device_limits)?;
        let prepared_ib = match kind {
            DrawKind::Arrays {
                vertex_count,
                instance_count,
                first_vertex,
                first_instance,
            } => {
                if vertex_count == 0 || instance_count == 0 {
                    return Ok(Maxwell3dResourceReadbacks::default());
                }
                if !validate_vertex_bounds(
                    desc.vertex_layout,
                    desc.vertex_buffers,
                    first_vertex,
                    vertex_count,
                    first_instance,
                    instance_count,
                )? {
                    self.oob_vertex_index_draws = self.oob_vertex_index_draws.saturating_add(1);
                }
                None
            }
            DrawKind::Indexed {
                indices,
                index_type,
                index_count,
                instance_count,
                first_index,
                vertex_offset,
                first_instance,
            } => {
                if index_count == 0 || instance_count == 0 {
                    return Ok(Maxwell3dResourceReadbacks::default());
                }
                let (ib_slice, ib_ok) =
                    slice_indexed_draw_buffer(indices, index_type, first_index, index_count)?;
                let vb_ok = validate_indexed_vertex_bounds_with_restart(
                    desc.vertex_layout,
                    desc.vertex_buffers,
                    indices,
                    index_type,
                    first_index,
                    index_count,
                    vertex_offset,
                    first_instance,
                    instance_count,
                    desc.rasterizer_state.primitive_restart_mode,
                )?;
                if !ib_ok || !vb_ok {
                    self.oob_vertex_index_draws = self.oob_vertex_index_draws.saturating_add(1);
                }
                Some(ib_slice)
            }
        };

        let mut blend_states = Vec::with_capacity(extra_blend_states.len().saturating_add(1));
        blend_states.push(desc.blend_state);
        blend_states.extend_from_slice(extra_blend_states);
        let pipe = self.get_or_compile_pipeline(
            desc.vs_bytecode,
            tessellation,
            desc.gs_bytecode,
            desc.fs_bytecode,
            desc.topology,
            desc.vertex_layout,
            desc.depth_state,
            desc.stencil_state,
            &blend_states,
            desc.rasterizer_state,
        )?;
        let emulated_d24 = self
            .depth_target
            .as_ref()
            .is_some_and(|d| d.emulated_d24_via_d32);
        let vk_vp = effective_vk_viewport_for_depth_clamp(
            vk_vp,
            emulated_d24,
            desc.rasterizer_state.depth_clamp_enable,
        );
        if pipe.uses_bindless_heap() {
            // The legacy path carries no heap content: the shader reads the heap as it stands.
            self.sync_bindless_heap(None)?;
        }
        let mut transient = DrawTransient::empty();
        let draw_res = self.execute_draw_with_transient(
            desc,
            ssbos,
            shared_ssbos,
            storage_images,
            kind,
            prepared_ib.as_deref(),
            &pipe,
            vk_vp,
            vk_sc,
            (bias_const, bias_clamp, bias_slope),
            &mut transient,
        );
        if let Some(ctx) = self.context.as_ref() {
            transient.destroy(ctx);
        }
        draw_res
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "internal draw submission helper takes validated dynamic state alongside transient resources"
    )]
    fn execute_draw_with_transient(
        &mut self,
        desc: &Maxwell3dDrawDesc<'_>,
        ssbos: &[(ShaderStage, u32, &[u8])],
        shared_ssbos: &[Maxwell3dSharedSsboGroup<'_>],
        storage_images: &[Maxwell3dStorageImageInput<'_>],
        kind: DrawKind<'_>,
        prepared_ib: Option<&[u8]>,
        pipe: &Maxwell3dVkPipeline,
        vk_vp: vk::Viewport,
        vk_sc: vk::Rect2D,
        depth_bias: (f32, f32, f32),
        transient: &mut DrawTransient,
    ) -> Res<Maxwell3dResourceReadbacks> {
        let (width, height, color_targets): (u32, u32, Vec<(Lay, vk::Image, vk::ImageView)>) = {
            let t0 = self.targets.first().ok_or_else(finished_err)?;
            let mut list = Vec::with_capacity(self.targets.len());
            for t in &self.targets {
                if !t.initialized {
                    return Err(E::RecorderStateViolation("draw_uninitialized_target"));
                }
                list.push((t.layout, t.image, t.view));
            }
            (t0.width, t0.height, list)
        };
        let (depth_old_layout, depth_initialized, stencil_initialized, depth_image, depth_view) = {
            let d = self.depth_target.as_ref().ok_or_else(finished_err)?;
            (
                d.layout,
                d.initialized,
                d.stencil_initialized,
                d.image,
                d.view,
            )
        };
        if (desc.depth_state.test_enable || desc.depth_state.bounds_test_enable)
            && !depth_initialized
        {
            return Err(E::RecorderStateViolation("draw_uninitialized_depth"));
        }
        if desc.stencil_state.enable && !stencil_initialized {
            return Err(E::RecorderStateViolation("draw_uninitialized_stencil"));
        }
        let desc_set = self.prepare_transient_draw_bindings(
            desc,
            ssbos,
            shared_ssbos,
            storage_images,
            prepared_ib,
            pipe,
            transient,
        )?;

        let cb = self.begin_command_buffer()?;
        {
            let ctx = self.context.as_ref().ok_or_else(finished_err)?;
            let (_, dev) = dev_handles(ctx)?;
            let mut color_atts = Vec::with_capacity(color_targets.len());
            for &(old_layout, image, view) in &color_targets {
                cmd_image_barrier(dev, cb, image, old_layout, Lay::COLOR_ATTACHMENT_OPTIMAL)?;
                color_atts.push(
                    vk::RenderingAttachmentInfo::default()
                        .image_view(view)
                        .image_layout(Lay::COLOR_ATTACHMENT_OPTIMAL)
                        .load_op(vk::AttachmentLoadOp::LOAD)
                        .store_op(vk::AttachmentStoreOp::STORE),
                );
            }
            cmd_depth_barrier_to_attachment(dev, cb, depth_image, depth_old_layout);
            record_storage_images_upload(dev, cb, &transient.storage_images);
            let (depth_load_op, depth_store_op) = depth_attachment_ops(depth_initialized);
            let depth_att = vk::RenderingAttachmentInfo::default()
                .image_view(depth_view)
                .image_layout(Lay::DEPTH_STENCIL_ATTACHMENT_OPTIMAL)
                .load_op(depth_load_op)
                .store_op(depth_store_op);
            let (stencil_load_op, stencil_store_op) = depth_attachment_ops(stencil_initialized);
            let stencil_att = vk::RenderingAttachmentInfo::default()
                .image_view(depth_view)
                .image_layout(Lay::DEPTH_STENCIL_ATTACHMENT_OPTIMAL)
                .load_op(stencil_load_op)
                .store_op(stencil_store_op);
            let area = vk::Rect2D::default().extent(vk::Extent2D { width, height });
            let info = if desc.rasterizer_state.rasterizer_discard_enable {
                // VUID-vkCmdDraw-colorAttachmentCount-06179: rasterizerDiscardEnable pipelines have
                // no fragment output interface, so begin dynamic rendering with 0 attachments.
                vk::RenderingInfo::default()
                    .render_area(area)
                    .layer_count(1)
            } else {
                vk::RenderingInfo::default()
                    .render_area(area)
                    .layer_count(1)
                    .color_attachments(&color_atts)
                    .depth_attachment(&depth_att)
                    .stencil_attachment(&stencil_att)
            };
            // SAFETY: `dev` has `dynamicRendering` enabled and all attachment views are in `COLOR_ATTACHMENT_OPTIMAL`.
            unsafe { dev.cmd_begin_rendering(cb, &info) };
            // SAFETY: `cb` is inside dynamic rendering and `pipe.pipeline` belongs to `dev`.
            unsafe { dev.cmd_bind_pipeline(cb, vk::PipelineBindPoint::GRAPHICS, pipe.pipeline) };
            // SAFETY: `cb` is recording and pipeline enables `DynamicState::VIEWPORT`.
            unsafe { dev.cmd_set_viewport(cb, 0, &[vk_vp]) };
            // SAFETY: `cb` is recording and pipeline enables `DynamicState::SCISSOR`.
            unsafe { dev.cmd_set_scissor(cb, 0, &[vk_sc]) };
            // SAFETY: `cb` is recording and pipeline enables `DynamicState::BLEND_CONSTANTS`.
            unsafe { dev.cmd_set_blend_constants(cb, &self.blend_constants) };
            // SAFETY: `cb` is recording and pipeline enables `DynamicState::DEPTH_BIAS`.
            unsafe { dev.cmd_set_depth_bias(cb, depth_bias.0, depth_bias.1, depth_bias.2) };
            if let Some(set) = desc_set {
                // SAFETY: `set` was allocated from `transient.desc_pool` matching `pipe.pipeline_layout`.
                unsafe {
                    dev.cmd_bind_descriptor_sets(
                        cb,
                        vk::PipelineBindPoint::GRAPHICS,
                        pipe.pipeline_layout,
                        0,
                        &[set],
                        &[],
                    );
                }
            }
            bind_bindless_heap(dev, cb, pipe, self.bindless_heap.as_ref());
            for &(binding, buf, offset, size_bytes) in &transient.vbs {
                // SAFETY: `buf` belongs to `dev` and covers `size_bytes` at `offset` for `binding`.
                unsafe {
                    dev.cmd_bind_vertex_buffers2(
                        cb,
                        binding,
                        &[buf],
                        &[offset],
                        Some(&[size_bytes]),
                        None,
                    );
                }
            }
            record_draw_invocation(dev, cb, kind, transient)?;
            // SAFETY: Dynamic rendering pass was opened in this function.
            unsafe { dev.cmd_end_rendering(cb) };
            cmd_ssbo_write_barrier_if_needed(dev, cb, &transient.ssbos);
            record_storage_images_readback(dev, cb, &transient.storage_images);
        }
        self.submit_and_wait(cb)?;
        self.reset_transient_draw_pools();
        let ssbo_readbacks = self.readback_writable_ssbos(&transient.ssbos)?;
        let storage_image_readbacks =
            self.readback_writable_storage_images(&transient.storage_images)?;
        for t in &mut self.targets {
            t.layout = Lay::COLOR_ATTACHMENT_OPTIMAL;
        }
        if let Some(d) = self.depth_target.as_mut() {
            d.layout = Lay::DEPTH_STENCIL_ATTACHMENT_OPTIMAL;
        }
        Ok((ssbo_readbacks, storage_image_readbacks))
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "internal helper prepares transient VB, IB, and set 0 descriptors"
    )]
    fn prepare_transient_draw_bindings(
        &mut self,
        desc: &Maxwell3dDrawDesc<'_>,
        ssbos: &[(ShaderStage, u32, &[u8])],
        shared_ssbos: &[Maxwell3dSharedSsboGroup<'_>],
        storage_images: &[Maxwell3dStorageImageInput<'_>],
        prepared_ib: Option<&[u8]>,
        pipe: &Maxwell3dVkPipeline,
        transient: &mut DrawTransient,
    ) -> Res<Option<vk::DescriptorSet>> {
        let host_flags = Mpf::HOST_VISIBLE.bitor(Mpf::HOST_COHERENT);
        let max_ubo_range = self.device_limits.max_uniform_buffer_range;
        let min_ssbo_align = u64::from(self.device_limits.effective_ssbo_offset_align());
        let reusable_pool = self.reusable_desc_pool;
        let ctx = self.context.as_ref().ok_or_else(finished_err)?;
        let (_, dev) = dev_handles(ctx)?;
        let ring = ensure_upload_ring(&mut self.upload_ring, ctx)?;
        upload_transient_vertex_buffers(
            ctx,
            desc.vertex_layout,
            desc.vertex_buffers,
            host_flags,
            ring,
            transient,
        )?;
        if let Some(ib_bytes) = prepared_ib {
            let (buf, offset) = alloc_transient_buffer(
                ctx,
                ring,
                ib_bytes,
                VERTEX_INDEX_RING_ALIGN,
                BufUse::INDEX_BUFFER,
                host_flags,
                transient,
            )?;
            transient.ib = Some((buf, offset));
        }
        prepare_descriptors(
            ctx,
            dev,
            pipe,
            desc.cbufs,
            ssbos,
            shared_ssbos,
            storage_images,
            &self.bound_textures,
            max_ubo_range,
            min_ssbo_align,
            ring,
            reusable_pool,
            transient,
            &mut self.resident_ssbos,
        )
    }

    pub(crate) fn execute_draw_fused(
        &mut self,
        mut req: FusedDrawRequest<'_>,
    ) -> Res<FusedDrawOutput> {
        self.invalidate_depth_target();
        let (vk_vp, vk_sc) = resolve_draw_viewport_and_scissor(
            req.desc.viewport,
            req.desc.scissor,
            self.resolution_scale,
            &self.device_limits,
        )?;
        let depth_bias = validate_depth_bias_params(
            req.desc.rasterizer_state.depth_bias_mode,
            self.depth_bias,
            &self.device_limits,
        )?;
        req.desc
            .vertex_layout
            .validate_against(&self.device_limits)?;
        let (prepared_ib, zero_draw) = self.validate_fused_draw_kind(req.desc, req.kind)?;

        let rt_uploads = self.prepare_fused_rt_uploads(req.initial_rt_pixels)?;
        let ds_upload = self.prepare_fused_depth_stencil_uploads(
            req.depth_format,
            req.initial_depth,
            req.depth_u24_high_byte_zeroed,
            req.initial_stencil,
        )?;
        let mut transient = DrawTransient::empty();
        let res = self.execute_draw_fused_inner(
            &mut req,
            &rt_uploads,
            &ds_upload,
            prepared_ib.as_deref(),
            zero_draw,
            vk_vp,
            vk_sc,
            depth_bias,
            &mut transient,
        );
        let had_transient_textures = !transient.transient_textures.is_empty();
        if let Some(ctx) = self.context.as_ref() {
            transient.destroy(ctx);
        }
        if res.is_err() || had_transient_textures {
            let live: HashSet<vk::Image> = self
                .resident_textures
                .values()
                .map(|r| r.image.image)
                .collect();
            self.bound_textures.retain(|_, b| live.contains(&b.image));
        }
        res
    }

    fn validate_fused_draw_kind<'a>(
        &mut self,
        desc: &Maxwell3dDrawDesc<'_>,
        kind: DrawKind<'a>,
    ) -> Res<(Option<std::borrow::Cow<'a, [u8]>>, bool)> {
        match kind {
            DrawKind::Arrays {
                vertex_count,
                instance_count,
                first_vertex,
                first_instance,
            } => {
                if vertex_count == 0 || instance_count == 0 {
                    return Ok((None, true));
                }
                if !validate_vertex_bounds(
                    desc.vertex_layout,
                    desc.vertex_buffers,
                    first_vertex,
                    vertex_count,
                    first_instance,
                    instance_count,
                )? {
                    self.oob_vertex_index_draws = self.oob_vertex_index_draws.saturating_add(1);
                }
                Ok((None, false))
            }
            DrawKind::Indexed {
                indices,
                index_type,
                index_count,
                instance_count,
                first_index,
                vertex_offset,
                first_instance,
            } => {
                if index_count == 0 || instance_count == 0 {
                    return Ok((None, true));
                }
                let (ib_slice, ib_ok) =
                    slice_indexed_draw_buffer(indices, index_type, first_index, index_count)?;
                let vb_ok = validate_indexed_vertex_bounds_with_restart(
                    desc.vertex_layout,
                    desc.vertex_buffers,
                    indices,
                    index_type,
                    first_index,
                    index_count,
                    vertex_offset,
                    first_instance,
                    instance_count,
                    desc.rasterizer_state.primitive_restart_mode,
                )?;
                if !ib_ok || !vb_ok {
                    self.oob_vertex_index_draws = self.oob_vertex_index_draws.saturating_add(1);
                }
                Ok((Some(ib_slice), false))
            }
        }
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "internal fused draw orchestrator consumes prevalidated uploads and dynamic state"
    )]
    fn execute_draw_fused_inner(
        &mut self,
        req: &mut FusedDrawRequest<'_>,
        rt_uploads: &[FusedRtUpload],
        ds_upload: &FusedDsUpload,
        prepared_ib: Option<&[u8]>,
        zero_draw: bool,
        vk_vp: vk::Viewport,
        vk_sc: vk::Rect2D,
        depth_bias: (f32, f32, f32),
        transient: &mut DrawTransient,
    ) -> Res<FusedDrawOutput> {
        let tex_uploads =
            self.prepare_fused_texture_uploads(req.textures, req.heap.as_ref(), transient)?;
        let depth_initialized = ds_upload.depth_uploaded;
        let stencil_initialized = ds_upload.stencil_uploaded;
        if !zero_draw {
            for (idx, t) in self.targets.iter().enumerate() {
                if !t.initialized && idx >= req.initial_rt_pixels.len() {
                    return Err(E::RecorderStateViolation("draw_uninitialized_target"));
                }
            }
            if (req.desc.depth_state.test_enable || req.desc.depth_state.bounds_test_enable)
                && !depth_initialized
            {
                return Err(E::RecorderStateViolation("draw_uninitialized_depth"));
            }
            if req.desc.stencil_state.enable && !stencil_initialized {
                return Err(E::RecorderStateViolation("draw_uninitialized_stencil"));
            }
        }
        let native_1x = self.resolution_scale == ResolutionScale::Native;
        let readback_plan = self.prepare_fused_readback_plan(
            req,
            native_1x,
            depth_initialized,
            stencil_initialized,
        )?;
        let pipe = if zero_draw {
            None
        } else {
            let mut blend_states =
                Vec::with_capacity(req.extra_blend_states.len().saturating_add(1));
            blend_states.push(req.desc.blend_state);
            blend_states.extend_from_slice(req.extra_blend_states);
            Some(self.get_or_compile_pipeline(
                req.desc.vs_bytecode,
                req.tessellation,
                req.desc.gs_bytecode,
                req.desc.fs_bytecode,
                req.desc.topology,
                req.desc.vertex_layout,
                req.desc.depth_state,
                req.desc.stencil_state,
                &blend_states,
                req.desc.rasterizer_state,
            )?)
        };
        let emulated_d24 = self
            .depth_target
            .as_ref()
            .is_some_and(|d| d.emulated_d24_via_d32);
        let eff_vp = effective_vk_viewport_for_depth_clamp(
            vk_vp,
            emulated_d24,
            req.desc.rasterizer_state.depth_clamp_enable,
        );
        if let Some(p) = pipe.as_deref()
            && p.uses_bindless_heap()
        {
            self.sync_bindless_heap(req.heap.as_ref())?;
        }
        let desc_set =
            self.prepare_fused_descriptors(req, pipe.as_deref(), prepared_ib, transient)?;

        let cb = self.begin_command_buffer()?;
        let final_depth_layout = {
            let ctx = self.context.as_ref().ok_or_else(finished_err)?;
            let (_, dev) = dev_handles(ctx)?;
            let mut cur_depth_layout =
                self.record_fused_rt_and_ds_uploads(dev, cb, rt_uploads, ds_upload)?;
            Self::record_fused_tex_uploads(dev, cb, &tex_uploads, transient)?;
            if let Some(ref p) = pipe {
                self.record_fused_rendering_pass(
                    dev,
                    cb,
                    req,
                    p,
                    desc_set,
                    transient,
                    eff_vp,
                    vk_sc,
                    depth_bias,
                    cur_depth_layout,
                    depth_initialized,
                    stencil_initialized,
                )?;
                cur_depth_layout = Lay::DEPTH_STENCIL_ATTACHMENT_OPTIMAL;
            }
            if native_1x {
                self.record_fused_readbacks_in_cb(
                    dev,
                    cb,
                    &readback_plan,
                    cur_depth_layout,
                    !zero_draw,
                    req.initial_rt_pixels.len(),
                )?;
                if readback_plan.depth_rb.is_some() || readback_plan.stencil_rb.is_some() {
                    cur_depth_layout = Lay::TRANSFER_SRC_OPTIMAL;
                }
            }
            cur_depth_layout
        };
        self.submit_and_wait(cb)?;
        let pending_textures = std::mem::take(&mut transient.pending_textures);
        for (key, img) in pending_textures {
            self.insert_resident_texture(key, img, &mut transient.retired_textures);
        }
        self.reset_transient_draw_pools();
        self.update_fused_target_layouts(
            req.initial_rt_pixels.len(),
            !zero_draw,
            native_1x,
            req.readback_color_count,
            depth_initialized,
            stencil_initialized,
            final_depth_layout,
        );
        self.collect_fused_readbacks(req, transient, &readback_plan, native_1x, zero_draw)
    }

    fn reset_transient_draw_pools(&mut self) {
        if let Some(ring) = self.upload_ring.as_mut() {
            ring.reset_idle();
        }
        if self.reusable_desc_pool != vk::DescriptorPool::null()
            && let Some(ctx) = self.context.as_ref()
            && let Ok((_, dev)) = dev_handles(ctx)
        {
            // SAFETY: `submit_and_wait` completed, so no GPU work references sets in `reusable_desc_pool`.
            let _ = unsafe {
                dev.reset_descriptor_pool(
                    self.reusable_desc_pool,
                    vk::DescriptorPoolResetFlags::empty(),
                )
            };
        }
    }

    fn prepare_fused_rt_uploads(
        &mut self,
        initial_rt_pixels: &[Vec<u8>],
    ) -> Res<Vec<FusedRtUpload>> {
        if !initial_rt_pixels.is_empty() && self.sample_count.is_multisampled() {
            return Err(E::UnsupportedPacket("msaa_direct_transfer_unsupported"));
        }
        if self.rt_upload_staging.len() < initial_rt_pixels.len() {
            self.rt_upload_staging
                .resize_with(initial_rt_pixels.len(), || None);
        }
        let ctx = self.context.as_ref().ok_or_else(finished_err)?;
        let mut uploads = Vec::with_capacity(initial_rt_pixels.len());
        for (idx, pixels) in initial_rt_pixels.iter().enumerate() {
            let t = self.targets.get(idx).ok_or_else(finished_err)?;
            let expected_u64 = u64::from(t.width)
                .checked_mul(u64::from(t.height))
                .and_then(|px| px.checked_mul(u64::from(t.rt_format.bytes_per_pixel())))
                .ok_or(E::RecorderStateViolation("color_upload_size_mismatch"))?;
            let actual_u64 = u64::try_from(pixels.len())
                .map_err(|_| E::RecorderStateViolation("color_upload_size_mismatch"))?;
            if actual_u64 != expected_u64 {
                return Err(E::RecorderStateViolation("color_upload_size_mismatch"));
            }
            let slot = self
                .rt_upload_staging
                .get_mut(idx)
                .ok_or_else(finished_err)?;
            let buf = ensure_staging_buffer(slot, ctx, expected_u64, BufUse::TRANSFER_SRC, false)?;
            buf.write_host(ctx, pixels)?;
            uploads.push(FusedRtUpload {
                attachment_index: idx,
                image: t.image,
                old_layout: t.layout,
                width: t.width,
                height: t.height,
            });
        }
        Ok(uploads)
    }

    fn prepare_fused_depth_stencil_uploads(
        &mut self,
        depth_format: MaxwellDepthFormat,
        initial_depth: Option<&[u8]>,
        depth_u24_high_byte_zeroed: bool,
        initial_stencil: Option<&[u8]>,
    ) -> Res<FusedDsUpload> {
        if (initial_depth.is_some() || initial_stencil.is_some())
            && self.sample_count.is_multisampled()
        {
            return Err(E::UnsupportedPacket("msaa_direct_transfer_unsupported"));
        }
        let (old_layout, image, width, height, emulated_d24) = {
            let d = self.depth_target.as_ref().ok_or_else(finished_err)?;
            (d.layout, d.image, d.width, d.height, d.emulated_d24_via_d32)
        };
        let mut depth_uploaded = false;
        let mut stencil_uploaded = false;
        if let Some(depth_bytes) = initial_depth {
            let d = self.depth_target.as_ref().ok_or_else(finished_err)?;
            let expected_u64 = validate_depth_upload_bytes(d, depth_format, depth_bytes.len())?;
            let host_bytes: std::borrow::Cow<'_, [u8]> = match depth_format {
                MaxwellDepthFormat::D32SfloatS8Uint => std::borrow::Cow::Borrowed(depth_bytes),
                MaxwellDepthFormat::D24UnormS8Uint => {
                    if emulated_d24 {
                        std::borrow::Cow::Owned(encode_u24_le_to_f32_le(depth_bytes))
                    } else if depth_u24_high_byte_zeroed {
                        std::borrow::Cow::Borrowed(depth_bytes)
                    } else {
                        let mut masked = depth_bytes.to_vec();
                        for chunk in masked.as_chunks_mut::<4>().0 {
                            chunk[3] = 0;
                        }
                        std::borrow::Cow::Owned(masked)
                    }
                }
            };
            let ctx = self.context.as_ref().ok_or_else(finished_err)?;
            let buf = ensure_staging_buffer(
                &mut self.depth_upload_staging,
                ctx,
                expected_u64,
                BufUse::TRANSFER_SRC,
                false,
            )?;
            buf.write_host(ctx, &host_bytes)?;
            depth_uploaded = true;
        }
        if let Some(stencil_bytes) = initial_stencil {
            let expected_u64 = u64::from(width)
                .checked_mul(u64::from(height))
                .ok_or(E::RecorderStateViolation("stencil_upload_size_mismatch"))?;
            let actual_u64 = u64::try_from(stencil_bytes.len())
                .map_err(|_| E::RecorderStateViolation("stencil_upload_size_mismatch"))?;
            if actual_u64 != expected_u64 {
                return Err(E::RecorderStateViolation("stencil_upload_size_mismatch"));
            }
            let ctx = self.context.as_ref().ok_or_else(finished_err)?;
            let buf = ensure_staging_buffer(
                &mut self.stencil_upload_staging,
                ctx,
                expected_u64,
                BufUse::TRANSFER_SRC,
                false,
            )?;
            buf.write_host(ctx, stencil_bytes)?;
            stencil_uploaded = true;
        }
        Ok(FusedDsUpload {
            depth_uploaded,
            stencil_uploaded,
            image,
            old_layout,
            width,
            height,
        })
    }

    fn prepare_fused_texture_uploads(
        &mut self,
        textures: &[(ShaderStage, u32, Maxwell3dTextureUpload<'_>, u64)],
        heap: Option<&HeapDrawInput<'_>>,
        transient: &mut DrawTransient,
    ) -> Res<Vec<FusedTexUpload>> {
        let host_flags = Mpf::HOST_VISIBLE.bitor(Mpf::HOST_COHERENT);
        let mut uploads = Vec::new();
        if let Some(heap) = heap {
            self.retain_heap_bound_textures(heap);
        }
        // Heap textures validate like a fragment slot and bind under `(HEAP_BIND_STAGE, tic)`.
        let heap_textures = heap.map_or(&[][..], |h| h.textures);
        let items = textures
            .iter()
            .map(|(stage, slot, upload, content_id)| {
                (*stage, *slot, (stage.as_u8(), *slot), upload, *content_id)
            })
            .chain(heap_textures.iter().map(|(tic, upload, content_id)| {
                (
                    ShaderStage::Fragment,
                    0,
                    (HEAP_BIND_STAGE, *tic),
                    upload,
                    *content_id,
                )
            }));
        for (stage, slot, map_key, upload, content_id) in items {
            Self::validate_texture_upload(stage, slot, upload, &self.device_limits)?;
            let res_key = ResidentTextureKey::from_upload(0, 1, content_id, upload);
            let (_, view_type, _) = tex_target_to_vk_types(upload.target);
            let view_key = ResidentImageViewKey {
                view_type,
                vk_format: upload.vk_format,
                aspect: upload.aspect,
                mip_levels: upload.mip_levels,
                array_layers: upload.array_layers,
                swizzle: upload.swizzle,
            };
            let sampler = self.get_or_create_sampler(upload.sampler)?;
            if content_id != 0 && self.resident_textures.contains_key(&res_key) {
                self.resident_texture_seq = self.resident_texture_seq.saturating_add(1);
                let seq = self.resident_texture_seq;
                let ctx = self.context.as_ref().ok_or_else(finished_err)?;
                let (_, dev) = dev_handles(ctx)?;
                if let Some(entry) = self.resident_textures.get_mut(&res_key) {
                    entry.last_used = seq;
                    let view = entry.image.get_or_create_view(dev, view_key)?;
                    let image = entry.image.image;
                    self.bound_textures.insert(
                        map_key,
                        crate::maxwell_3d_state::BoundTextureSlot {
                            image,
                            view,
                            sampler,
                            layout: Lay::SHADER_READ_ONLY_OPTIMAL,
                        },
                    );
                    continue;
                }
            }
            if content_id != 0
                && let Some((_, pending_tex)) = transient
                    .pending_textures
                    .iter_mut()
                    .find(|(k, _)| *k == res_key)
            {
                let ctx = self.context.as_ref().ok_or_else(finished_err)?;
                let (_, dev) = dev_handles(ctx)?;
                let view = pending_tex.get_or_create_view(dev, view_key)?;
                let image = pending_tex.image;
                self.bound_textures.insert(
                    map_key,
                    crate::maxwell_3d_state::BoundTextureSlot {
                        image,
                        view,
                        sampler,
                        layout: Lay::SHADER_READ_ONLY_OPTIMAL,
                    },
                );
                continue;
            }
            let metadata_only = upload.data.is_empty() && upload.mip_regions.is_empty();
            let data_len = u64::try_from(upload.data.len())
                .map_err(|_| E::RecorderStateViolation("invalid_maxwell_texture_upload"))?;
            let (tex, view, staging) = {
                let ctx = self.context.as_ref().ok_or_else(finished_err)?;
                let mut tex = ResidentTextureImage::create_general(ctx, upload)?;
                let (_, dev) = dev_handles(ctx)?;
                let view = match tex.get_or_create_view(dev, view_key) {
                    Ok(v) => v,
                    Err(e) => {
                        tex.destroy(dev);
                        return Err(e);
                    }
                };
                let staging = if metadata_only {
                    None
                } else {
                    let buf = match VkBufferEntry::create(
                        ctx,
                        data_len,
                        BufUse::TRANSFER_SRC,
                        host_flags,
                        false,
                    ) {
                        Ok(buf) => buf,
                        Err(e) => {
                            tex.destroy(dev);
                            return Err(e);
                        }
                    };
                    if let Err(e) = buf.write_host(ctx, upload.data) {
                        buf.destroy(ctx);
                        tex.destroy(dev);
                        return Err(e);
                    }
                    Some(buf)
                };
                (tex, view, staging)
            };
            let image = tex.image;
            let staging_idx = staging.map(|buf| {
                let idx = transient.tex_stagings.len();
                transient.tex_stagings.push(buf);
                idx
            });
            if content_id != 0 {
                transient.pending_textures.push((res_key, tex));
            } else {
                transient.transient_textures.push(tex);
            }
            self.bound_textures.insert(
                map_key,
                crate::maxwell_3d_state::BoundTextureSlot {
                    image,
                    view,
                    sampler,
                    layout: Lay::SHADER_READ_ONLY_OPTIMAL,
                },
            );
            uploads.push(FusedTexUpload {
                image,
                staging_idx,
                aspect: upload.aspect,
                mip_levels: upload.mip_levels,
                array_layers: upload.array_layers,
                mip_regions: upload.mip_regions.clone(),
            });
        }
        Ok(uploads)
    }

    fn prepare_fused_readback_plan(
        &mut self,
        req: &FusedDrawRequest<'_>,
        native_1x: bool,
        depth_initialized: bool,
        stencil_initialized: bool,
    ) -> Res<FusedReadbackPlan> {
        if !native_1x {
            return Ok(FusedReadbackPlan {
                color_targets: Vec::new(),
                depth_rb: None,
                stencil_rb: None,
            });
        }
        if (req.readback_color_count > 0 || req.readback_depth || req.readback_stencil)
            && self.sample_count.is_multisampled()
        {
            return Err(E::UnsupportedPacket("msaa_direct_transfer_unsupported"));
        }
        if self.rt_readback_staging.len() < req.readback_color_count {
            self.rt_readback_staging
                .resize_with(req.readback_color_count, || None);
        }
        let ctx = self.context.as_ref().ok_or_else(finished_err)?;
        let mut color_targets = Vec::with_capacity(req.readback_color_count);
        for idx in 0..req.readback_color_count {
            let t = self.targets.get(idx).ok_or_else(finished_err)?;
            let rb_err = || E::ReadbackError(String::from("readback_size_overflow"));
            let rb_u64 = u64::from(t.width)
                .checked_mul(u64::from(t.height))
                .and_then(|px| px.checked_mul(u64::from(t.rt_format.bytes_per_pixel())))
                .ok_or_else(rb_err)?;
            let rb_usize = usize::try_from(rb_u64).map_err(|_| rb_err())?;
            let slot = self
                .rt_readback_staging
                .get_mut(idx)
                .ok_or_else(finished_err)?;
            let _ = ensure_staging_buffer(slot, ctx, rb_u64, BufUse::TRANSFER_DST, true)?;
            color_targets.push((idx, rb_u64, rb_usize));
        }
        let depth_rb = if req.readback_depth {
            let d = self.depth_target.as_ref().ok_or_else(finished_err)?;
            if d.format != req.depth_format {
                return Err(E::RecorderStateViolation("depth_format_mismatch"));
            }
            if !depth_initialized {
                return Err(E::RecorderStateViolation("readback_uninitialized_depth"));
            }
            let rb_err = || E::ReadbackError(String::from("depth_readback_size_overflow"));
            let rb_u64 = u64::from(d.width)
                .checked_mul(u64::from(d.height))
                .and_then(|px| px.checked_mul(4))
                .ok_or_else(rb_err)?;
            let rb_usize = usize::try_from(rb_u64).map_err(|_| rb_err())?;
            let _ = ensure_staging_buffer(
                &mut self.depth_readback_staging,
                ctx,
                rb_u64,
                BufUse::TRANSFER_DST,
                true,
            )?;
            Some((rb_u64, rb_usize))
        } else {
            None
        };
        let stencil_rb = if req.readback_stencil {
            let d = self.depth_target.as_ref().ok_or_else(finished_err)?;
            if !stencil_initialized {
                return Err(E::RecorderStateViolation("readback_uninitialized_stencil"));
            }
            let rb_err = || E::ReadbackError(String::from("stencil_readback_size_overflow"));
            let rb_u64 = u64::from(d.width)
                .checked_mul(u64::from(d.height))
                .ok_or_else(rb_err)?;
            let rb_usize = usize::try_from(rb_u64).map_err(|_| rb_err())?;
            let _ = ensure_staging_buffer(
                &mut self.stencil_readback_staging,
                ctx,
                rb_u64,
                BufUse::TRANSFER_DST,
                true,
            )?;
            Some((rb_u64, rb_usize))
        } else {
            None
        };
        Ok(FusedReadbackPlan {
            color_targets,
            depth_rb,
            stencil_rb,
        })
    }

    fn prepare_fused_descriptors(
        &mut self,
        req: &FusedDrawRequest<'_>,
        pipe: Option<&Maxwell3dVkPipeline>,
        prepared_ib: Option<&[u8]>,
        transient: &mut DrawTransient,
    ) -> Res<Option<vk::DescriptorSet>> {
        let Some(p) = pipe else {
            return Ok(None);
        };
        let host_flags = Mpf::HOST_VISIBLE.bitor(Mpf::HOST_COHERENT);
        let max_ubo_range = self.device_limits.max_uniform_buffer_range;
        let min_ssbo_align = u64::from(self.device_limits.effective_ssbo_offset_align());
        let reusable_pool = self.reusable_desc_pool;
        let ctx = self.context.as_ref().ok_or_else(finished_err)?;
        let (_, dev) = dev_handles(ctx)?;
        let ring = ensure_upload_ring(&mut self.upload_ring, ctx)?;
        upload_transient_vertex_buffers(
            ctx,
            req.desc.vertex_layout,
            req.desc.vertex_buffers,
            host_flags,
            ring,
            transient,
        )?;
        if let Some(ib_bytes) = prepared_ib {
            let (buf, offset) = alloc_transient_buffer(
                ctx,
                ring,
                ib_bytes,
                VERTEX_INDEX_RING_ALIGN,
                BufUse::INDEX_BUFFER,
                host_flags,
                transient,
            )?;
            transient.ib = Some((buf, offset));
        }
        prepare_descriptors(
            ctx,
            dev,
            p,
            req.desc.cbufs,
            req.ssbos,
            req.shared_ssbos,
            req.storage_images,
            &self.bound_textures,
            max_ubo_range,
            min_ssbo_align,
            ring,
            reusable_pool,
            transient,
            &mut self.resident_ssbos,
        )
    }

    fn record_fused_rt_and_ds_uploads(
        &self,
        dev: &ash::Device,
        cb: vk::CommandBuffer,
        rt_uploads: &[FusedRtUpload],
        ds_upload: &FusedDsUpload,
    ) -> Res<Lay> {
        for up in rt_uploads {
            let staging = self
                .rt_upload_staging
                .get(up.attachment_index)
                .and_then(|s| s.as_ref())
                .ok_or_else(finished_err)?;
            cmd_image_barrier(dev, cb, up.image, up.old_layout, Lay::TRANSFER_DST_OPTIMAL)?;
            let copy = [vk::BufferImageCopy::default()
                .image_subresource(COLOR_LAYERS)
                .image_extent(vk::Extent3D {
                    width: up.width,
                    height: up.height,
                    depth: 1,
                })];
            // SAFETY: `staging.buffer` holds the exact color target byte size and `up.image` is in `TRANSFER_DST_OPTIMAL`.
            unsafe {
                dev.cmd_copy_buffer_to_image(
                    cb,
                    staging.buffer,
                    up.image,
                    Lay::TRANSFER_DST_OPTIMAL,
                    &copy,
                );
            }
            cmd_image_barrier(
                dev,
                cb,
                up.image,
                Lay::TRANSFER_DST_OPTIMAL,
                Lay::COLOR_ATTACHMENT_OPTIMAL,
            )?;
        }
        let mut cur_depth_layout = ds_upload.old_layout;
        if ds_upload.depth_uploaded {
            let staging = self
                .depth_upload_staging
                .as_ref()
                .ok_or_else(finished_err)?;
            cmd_depth_barrier(
                dev,
                cb,
                ds_upload.image,
                cur_depth_layout,
                Lay::TRANSFER_DST_OPTIMAL,
            )?;
            cur_depth_layout = Lay::TRANSFER_DST_OPTIMAL;
            let copy = [vk::BufferImageCopy::default()
                .image_subresource(DEPTH_LAYERS)
                .image_extent(vk::Extent3D {
                    width: ds_upload.width,
                    height: ds_upload.height,
                    depth: 1,
                })];
            // SAFETY: `staging.buffer` holds the exact depth aspect byte size and `ds_upload.image` is in `TRANSFER_DST_OPTIMAL`.
            unsafe {
                dev.cmd_copy_buffer_to_image(
                    cb,
                    staging.buffer,
                    ds_upload.image,
                    Lay::TRANSFER_DST_OPTIMAL,
                    &copy,
                );
            }
        }
        if ds_upload.stencil_uploaded {
            let staging = self
                .stencil_upload_staging
                .as_ref()
                .ok_or_else(finished_err)?;
            if cur_depth_layout != Lay::TRANSFER_DST_OPTIMAL {
                cmd_depth_barrier(
                    dev,
                    cb,
                    ds_upload.image,
                    cur_depth_layout,
                    Lay::TRANSFER_DST_OPTIMAL,
                )?;
                cur_depth_layout = Lay::TRANSFER_DST_OPTIMAL;
            }
            let copy = [vk::BufferImageCopy::default()
                .image_subresource(STENCIL_LAYERS)
                .image_extent(vk::Extent3D {
                    width: ds_upload.width,
                    height: ds_upload.height,
                    depth: 1,
                })];
            // SAFETY: `staging.buffer` holds the exact stencil aspect byte size and `ds_upload.image` is in `TRANSFER_DST_OPTIMAL`.
            unsafe {
                dev.cmd_copy_buffer_to_image(
                    cb,
                    staging.buffer,
                    ds_upload.image,
                    Lay::TRANSFER_DST_OPTIMAL,
                    &copy,
                );
            }
        }
        if cur_depth_layout == Lay::TRANSFER_DST_OPTIMAL {
            cmd_depth_barrier(
                dev,
                cb,
                ds_upload.image,
                Lay::TRANSFER_DST_OPTIMAL,
                Lay::DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
            )?;
            cur_depth_layout = Lay::DEPTH_STENCIL_ATTACHMENT_OPTIMAL;
        }
        Ok(cur_depth_layout)
    }

    fn record_fused_tex_uploads(
        dev: &ash::Device,
        cb: vk::CommandBuffer,
        tex_uploads: &[FusedTexUpload],
        transient: &DrawTransient,
    ) -> Res<()> {
        for up in tex_uploads {
            let full_range = vk::ImageSubresourceRange {
                aspect_mask: up.aspect,
                base_mip_level: 0,
                level_count: up.mip_levels,
                base_array_layer: 0,
                layer_count: up.array_layers,
            };
            let Some(staging_idx) = up.staging_idx else {
                // Metadata-only (`TXQ` query-only) image: transition directly without staging copy.
                cmd_image_barrier_range(
                    dev,
                    cb,
                    up.image,
                    full_range,
                    Lay::UNDEFINED,
                    Lay::SHADER_READ_ONLY_OPTIMAL,
                );
                continue;
            };
            let staging = transient
                .tex_stagings
                .get(staging_idx)
                .ok_or_else(finished_err)?;
            cmd_image_barrier_range(
                dev,
                cb,
                up.image,
                full_range,
                Lay::UNDEFINED,
                Lay::TRANSFER_DST_OPTIMAL,
            );
            let copies: Vec<vk::BufferImageCopy> = up
                .mip_regions
                .iter()
                .map(|r| {
                    vk::BufferImageCopy::default()
                        .buffer_offset(r.buffer_offset)
                        .buffer_row_length(r.buffer_row_length)
                        .buffer_image_height(r.buffer_image_height)
                        .image_subresource(vk::ImageSubresourceLayers {
                            aspect_mask: up.aspect,
                            mip_level: r.mip_level,
                            base_array_layer: 0,
                            layer_count: up.array_layers,
                        })
                        .image_extent(vk::Extent3D {
                            width: r.width,
                            height: r.height,
                            depth: r.depth,
                        })
                })
                .collect();
            // SAFETY: `staging.buffer` holds all mip regions and `up.image` is in `TRANSFER_DST_OPTIMAL`.
            unsafe {
                dev.cmd_copy_buffer_to_image(
                    cb,
                    staging.buffer,
                    up.image,
                    Lay::TRANSFER_DST_OPTIMAL,
                    &copies,
                );
            }
            cmd_tex_to_shader_read_range(dev, cb, up.image, full_range);
        }
        Ok(())
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "records dynamic rendering pass and draw commands in the fused command buffer"
    )]
    fn record_fused_rendering_pass(
        &self,
        dev: &ash::Device,
        cb: vk::CommandBuffer,
        req: &FusedDrawRequest<'_>,
        pipe: &Maxwell3dVkPipeline,
        desc_set: Option<vk::DescriptorSet>,
        transient: &DrawTransient,
        vk_vp: vk::Viewport,
        vk_sc: vk::Rect2D,
        depth_bias: (f32, f32, f32),
        depth_layout: Lay,
        depth_initialized: bool,
        stencil_initialized: bool,
    ) -> Res<()> {
        let t0 = self.targets.first().ok_or_else(finished_err)?;
        let (width, height) = (t0.width, t0.height);
        let mut color_atts = Vec::with_capacity(self.targets.len());
        for (idx, t) in self.targets.iter().enumerate() {
            if idx >= req.initial_rt_pixels.len() {
                cmd_image_barrier(dev, cb, t.image, t.layout, Lay::COLOR_ATTACHMENT_OPTIMAL)?;
            }
            color_atts.push(
                vk::RenderingAttachmentInfo::default()
                    .image_view(t.view)
                    .image_layout(Lay::COLOR_ATTACHMENT_OPTIMAL)
                    .load_op(vk::AttachmentLoadOp::LOAD)
                    .store_op(vk::AttachmentStoreOp::STORE),
            );
        }
        let d = self.depth_target.as_ref().ok_or_else(finished_err)?;
        if depth_layout != Lay::DEPTH_STENCIL_ATTACHMENT_OPTIMAL {
            cmd_depth_barrier_to_attachment(dev, cb, d.image, depth_layout);
        }
        record_storage_images_upload(dev, cb, &transient.storage_images);
        let (depth_load_op, depth_store_op) = depth_attachment_ops(depth_initialized);
        let depth_att = vk::RenderingAttachmentInfo::default()
            .image_view(d.view)
            .image_layout(Lay::DEPTH_STENCIL_ATTACHMENT_OPTIMAL)
            .load_op(depth_load_op)
            .store_op(depth_store_op);
        let (stencil_load_op, stencil_store_op) = depth_attachment_ops(stencil_initialized);
        let stencil_att = vk::RenderingAttachmentInfo::default()
            .image_view(d.view)
            .image_layout(Lay::DEPTH_STENCIL_ATTACHMENT_OPTIMAL)
            .load_op(stencil_load_op)
            .store_op(stencil_store_op);
        let area = vk::Rect2D::default().extent(vk::Extent2D { width, height });
        let info = if req.desc.rasterizer_state.rasterizer_discard_enable {
            vk::RenderingInfo::default()
                .render_area(area)
                .layer_count(1)
        } else {
            vk::RenderingInfo::default()
                .render_area(area)
                .layer_count(1)
                .color_attachments(&color_atts)
                .depth_attachment(&depth_att)
                .stencil_attachment(&stencil_att)
        };
        // SAFETY: `dev` has `dynamicRendering` enabled and all attachment views are in `COLOR_ATTACHMENT_OPTIMAL`.
        unsafe { dev.cmd_begin_rendering(cb, &info) };
        // SAFETY: `cb` is inside dynamic rendering and `pipe.pipeline` belongs to `dev`.
        unsafe { dev.cmd_bind_pipeline(cb, vk::PipelineBindPoint::GRAPHICS, pipe.pipeline) };
        // SAFETY: `cb` is recording and pipeline enables `DynamicState::VIEWPORT`.
        unsafe { dev.cmd_set_viewport(cb, 0, &[vk_vp]) };
        // SAFETY: `cb` is recording and pipeline enables `DynamicState::SCISSOR`.
        unsafe { dev.cmd_set_scissor(cb, 0, &[vk_sc]) };
        // SAFETY: `cb` is recording and pipeline enables `DynamicState::BLEND_CONSTANTS`.
        unsafe { dev.cmd_set_blend_constants(cb, &self.blend_constants) };
        // SAFETY: `cb` is recording and pipeline enables `DynamicState::DEPTH_BIAS`.
        unsafe { dev.cmd_set_depth_bias(cb, depth_bias.0, depth_bias.1, depth_bias.2) };
        if let Some(set) = desc_set {
            // SAFETY: `set` was allocated from `transient.desc_pool` matching `pipe.pipeline_layout`.
            unsafe {
                dev.cmd_bind_descriptor_sets(
                    cb,
                    vk::PipelineBindPoint::GRAPHICS,
                    pipe.pipeline_layout,
                    0,
                    &[set],
                    &[],
                );
            }
        }
        bind_bindless_heap(dev, cb, pipe, self.bindless_heap.as_ref());
        for &(binding, buf, offset, size_bytes) in &transient.vbs {
            // SAFETY: `buf` belongs to `dev` and covers `size_bytes` at `offset` for `binding`.
            unsafe {
                dev.cmd_bind_vertex_buffers2(
                    cb,
                    binding,
                    &[buf],
                    &[offset],
                    Some(&[size_bytes]),
                    None,
                );
            }
        }
        record_draw_invocation(dev, cb, req.kind, transient)?;
        // SAFETY: Dynamic rendering pass was opened in this function.
        unsafe { dev.cmd_end_rendering(cb) };
        cmd_ssbo_write_barrier_if_needed(dev, cb, &transient.ssbos);
        record_storage_images_readback(dev, cb, &transient.storage_images);
        Ok(())
    }

    fn record_fused_readbacks_in_cb(
        &self,
        dev: &ash::Device,
        cb: vk::CommandBuffer,
        plan: &FusedReadbackPlan,
        depth_layout: Lay,
        drew: bool,
        uploaded_rt_count: usize,
    ) -> Res<()> {
        for &(idx, rb_u64, _) in &plan.color_targets {
            let t = self.targets.get(idx).ok_or_else(finished_err)?;
            let staging = self
                .rt_readback_staging
                .get(idx)
                .and_then(|s| s.as_ref())
                .ok_or_else(finished_err)?;
            let cur_layout = if drew || idx < uploaded_rt_count {
                Lay::COLOR_ATTACHMENT_OPTIMAL
            } else {
                t.layout
            };
            cmd_image_barrier(dev, cb, t.image, cur_layout, Lay::TRANSFER_SRC_OPTIMAL)?;
            let copy = [vk::BufferImageCopy::default()
                .image_subresource(COLOR_LAYERS)
                .image_extent(vk::Extent3D {
                    width: t.width,
                    height: t.height,
                    depth: 1,
                })];
            // SAFETY: `t.image` is single-sample in `TRANSFER_SRC_OPTIMAL` and `staging.size_bytes >= rb_u64`.
            unsafe {
                dev.cmd_copy_image_to_buffer(
                    cb,
                    t.image,
                    Lay::TRANSFER_SRC_OPTIMAL,
                    staging.buffer,
                    &copy,
                );
            }
            let post_bar = [make_readback_host_barrier(staging.buffer, rb_u64)];
            // SAFETY: `cb` is outside a render pass; makes transfer write visible to host read.
            unsafe {
                dev.cmd_pipeline_barrier(
                    cb,
                    Stg::TRANSFER,
                    Stg::HOST,
                    vk::DependencyFlags::empty(),
                    &[],
                    &post_bar,
                    &[],
                );
            }
        }
        if plan.depth_rb.is_some() || plan.stencil_rb.is_some() {
            let d = self.depth_target.as_ref().ok_or_else(finished_err)?;
            cmd_depth_barrier(dev, cb, d.image, depth_layout, Lay::TRANSFER_SRC_OPTIMAL)?;
            if let Some((rb_u64, _)) = plan.depth_rb {
                let staging = self
                    .depth_readback_staging
                    .as_ref()
                    .ok_or_else(finished_err)?;
                let copy = [vk::BufferImageCopy::default()
                    .image_subresource(DEPTH_LAYERS)
                    .image_extent(vk::Extent3D {
                        width: d.width,
                        height: d.height,
                        depth: 1,
                    })];
                // SAFETY: `d.image` is single-sample in `TRANSFER_SRC_OPTIMAL` and `staging.size_bytes >= rb_u64`.
                unsafe {
                    dev.cmd_copy_image_to_buffer(
                        cb,
                        d.image,
                        Lay::TRANSFER_SRC_OPTIMAL,
                        staging.buffer,
                        &copy,
                    );
                }
                let post_bar = [make_readback_host_barrier(staging.buffer, rb_u64)];
                // SAFETY: `cb` is outside a render pass; makes transfer write visible to host read.
                unsafe {
                    dev.cmd_pipeline_barrier(
                        cb,
                        Stg::TRANSFER,
                        Stg::HOST,
                        vk::DependencyFlags::empty(),
                        &[],
                        &post_bar,
                        &[],
                    );
                }
            }
            if let Some((rb_u64, _)) = plan.stencil_rb {
                let staging = self
                    .stencil_readback_staging
                    .as_ref()
                    .ok_or_else(finished_err)?;
                let copy = [vk::BufferImageCopy::default()
                    .image_subresource(STENCIL_LAYERS)
                    .image_extent(vk::Extent3D {
                        width: d.width,
                        height: d.height,
                        depth: 1,
                    })];
                // SAFETY: `d.image` is single-sample in `TRANSFER_SRC_OPTIMAL` and `staging.size_bytes >= rb_u64`.
                unsafe {
                    dev.cmd_copy_image_to_buffer(
                        cb,
                        d.image,
                        Lay::TRANSFER_SRC_OPTIMAL,
                        staging.buffer,
                        &copy,
                    );
                }
                let post_bar = [make_readback_host_barrier(staging.buffer, rb_u64)];
                // SAFETY: `cb` is outside a render pass; makes transfer write visible to host read.
                unsafe {
                    dev.cmd_pipeline_barrier(
                        cb,
                        Stg::TRANSFER,
                        Stg::HOST,
                        vk::DependencyFlags::empty(),
                        &[],
                        &post_bar,
                        &[],
                    );
                }
            }
        }
        Ok(())
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "updates tracked target/depth layouts and initialization flags after fused submit"
    )]
    #[expect(
        clippy::fn_params_excessive_bools,
        reason = "post-submit target and depth/stencil layout state flags"
    )]
    fn update_fused_target_layouts(
        &mut self,
        uploaded_rt_count: usize,
        drew: bool,
        native_1x: bool,
        readback_color_count: usize,
        depth_initialized: bool,
        stencil_initialized: bool,
        final_depth_layout: Lay,
    ) {
        for (idx, t) in self.targets.iter_mut().enumerate() {
            if idx < uploaded_rt_count {
                t.initialized = true;
            }
            if native_1x && idx < readback_color_count {
                t.layout = Lay::TRANSFER_SRC_OPTIMAL;
            } else if drew || idx < uploaded_rt_count {
                t.layout = Lay::COLOR_ATTACHMENT_OPTIMAL;
            }
        }
        if let Some(d) = self.depth_target.as_mut() {
            d.initialized = depth_initialized;
            d.stencil_initialized = stencil_initialized;
            d.layout = final_depth_layout;
        }
    }

    fn collect_fused_readbacks(
        &mut self,
        req: &mut FusedDrawRequest<'_>,
        transient: &DrawTransient,
        plan: &FusedReadbackPlan,
        native_1x: bool,
        zero_draw: bool,
    ) -> Res<FusedDrawOutput> {
        let (ssbo_readbacks, storage_image_readbacks) = if zero_draw {
            (Vec::new(), Vec::new())
        } else {
            (
                self.readback_writable_ssbos(&transient.ssbos)?,
                self.readback_writable_storage_images(&transient.storage_images)?,
            )
        };
        if !native_1x {
            let mut color_raw = Vec::with_capacity(req.readback_color_count);
            for idx in 0..req.readback_color_count {
                color_raw.push(self.readback_color_raw_at(idx)?);
            }
            let depth = if req.readback_depth {
                Some(match req.depth_format {
                    MaxwellDepthFormat::D32SfloatS8Uint => self.readback_depth_f32()?,
                    MaxwellDepthFormat::D24UnormS8Uint => self.readback_depth_u24()?,
                })
            } else {
                None
            };
            let stencil = if req.readback_stencil {
                Some(self.readback_stencil_u8()?)
            } else {
                None
            };
            return Ok(FusedDrawOutput {
                color_raw,
                depth,
                stencil,
                ssbo_readbacks,
                storage_image_readbacks,
            });
        }
        let _ctx = self.context.as_ref().ok_or_else(finished_err)?;
        let mut rt_bufs_iter = std::mem::take(&mut req.readback_rt_bufs).into_iter();
        let mut color_raw = Vec::with_capacity(plan.color_targets.len());
        for &(idx, _, rb_usize) in &plan.color_targets {
            let staging = self
                .rt_readback_staging
                .get(idx)
                .and_then(|s| s.as_ref())
                .ok_or_else(finished_err)?;
            let mut buf = rt_bufs_iter.next().unwrap_or_default();
            staging.read_host_into(rb_usize, &mut buf)?;
            color_raw.push(buf);
        }
        let depth = if let Some((_, rb_usize)) = plan.depth_rb {
            let staging = self
                .depth_readback_staging
                .as_ref()
                .ok_or_else(finished_err)?;
            let mut bytes = req.readback_depth_buf.take().unwrap_or_default();
            staging.read_host_into(rb_usize, &mut bytes)?;
            if req.depth_format == MaxwellDepthFormat::D24UnormS8Uint {
                let emulated = self
                    .depth_target
                    .as_ref()
                    .ok_or_else(finished_err)?
                    .emulated_d24_via_d32;
                if emulated {
                    decode_f32_le_to_u24_le(&mut bytes);
                } else {
                    for chunk in bytes.as_chunks_mut::<4>().0 {
                        chunk[3] = 0;
                    }
                }
            }
            Some(bytes)
        } else {
            None
        };
        let stencil = if let Some((_, rb_usize)) = plan.stencil_rb {
            let staging = self
                .stencil_readback_staging
                .as_ref()
                .ok_or_else(finished_err)?;
            let mut bytes = req.readback_stencil_buf.take().unwrap_or_default();
            staging.read_host_into(rb_usize, &mut bytes)?;
            Some(bytes)
        } else {
            None
        };
        Ok(FusedDrawOutput {
            color_raw,
            depth,
            stencil,
            ssbo_readbacks,
            storage_image_readbacks,
        })
    }

    fn readback_writable_storage_images(
        &self,
        storage_images: &[TransientGraphicsStorageImage],
    ) -> Res<Vec<(u32, Vec<u8>)>> {
        let mut out = Vec::new();
        if let Some(ctx) = self.context.as_ref() {
            for si in storage_images {
                if si.writable {
                    let bytes = si.staging.read_host(ctx, si.byte_len)?;
                    out.push((si.binding, bytes));
                }
            }
        }
        Ok(out)
    }

    fn readback_writable_ssbos(
        &mut self,
        ssbos: &[(u32, bool, usize, VkBufferEntry)],
    ) -> Res<Vec<(u32, Vec<u8>)>> {
        let mut out = Vec::new();
        if let Some(ctx) = self.context.as_ref() {
            for (binding, writable, len, buf) in ssbos {
                if *writable {
                    let bytes = buf.read_host(ctx, *len)?;
                    self.ssbo_conservative_dirty_bytes = self
                        .ssbo_conservative_dirty_bytes
                        .saturating_add(u64::try_from(bytes.len()).unwrap_or(u64::MAX));
                    out.push((*binding, bytes));
                }
            }
        }
        Ok(out)
    }

    /// Reads back offscreen color target `0` in its native Vulkan format byte order
    /// (`width * height * bpp` bytes, no channel swizzling).
    pub fn readback_color_raw(&mut self) -> Res<Vec<u8>> {
        self.readback_color_raw_at(0)
    }

    /// Reads back offscreen color target `attachment_index` in its native Vulkan format byte order
    /// (`width * height * bpp` bytes, no channel swizzling).
    pub fn readback_color_raw_at(&mut self, attachment_index: usize) -> Res<Vec<u8>> {
        let (old_layout, initialized, image, resolve_image, width, height, bpp) = {
            let t = self
                .targets
                .get(attachment_index)
                .ok_or_else(finished_err)?;
            (
                t.layout,
                t.initialized,
                t.image,
                t.resolve_image.map(|(img, _)| img),
                t.width,
                t.height,
                t.rt_format.bytes_per_pixel(),
            )
        };
        if !initialized {
            return Err(E::RecorderStateViolation("readback_uninitialized_target"));
        }
        let rb_err = || E::ReadbackError(String::from("readback_size_overflow"));
        let rb_u64 = u64::from(width)
            .checked_mul(u64::from(height))
            .and_then(|px| px.checked_mul(u64::from(bpp)))
            .ok_or_else(rb_err)?;
        let rb_usize = usize::try_from(rb_u64).map_err(|_| rb_err())?;

        let staging = {
            let ctx = self.context.as_ref().ok_or_else(finished_err)?;
            VkBufferEntry::create_readback(ctx, rb_u64, BufUse::TRANSFER_DST)?
        };
        let copy_res = self.record_and_submit_readback(
            image,
            resolve_image,
            old_layout,
            width,
            height,
            &staging,
            rb_u64,
        );
        let read_res = match copy_res {
            Ok(()) => {
                if let Some(t) = self.targets.get_mut(attachment_index) {
                    t.layout = Lay::TRANSFER_SRC_OPTIMAL;
                }
                let ctx = self.context.as_ref().ok_or_else(finished_err)?;
                staging.read_host(ctx, rb_usize)
            }
            Err(e) => Err(e),
        };
        if let Some(ctx) = self.context.as_ref() {
            staging.destroy(ctx);
        }
        read_res
    }

    /// Reads back the offscreen color target as tightly packed RGBA8 pixels (`native_width * native_height * 4`).
    /// When [`ResolutionScale`] differs from `Native`, downsamples/upsamples via `vkCmdBlitImage` (`LINEAR`)
    /// to native guest dimensions before host copy.
    pub fn readback_rgba(&mut self) -> Res<Vec<u8>> {
        let (vk_format, render_w, render_h) = {
            let t = self.targets.first().ok_or_else(finished_err)?;
            (t.vk_format, t.width, t.height)
        };
        validate_readback_rgba_vk_format(vk_format)?;
        let mut bytes =
            if needs_scaled_readback(render_w, render_h, self.native_width, self.native_height) {
                self.readback_color_scaled_to_native(0)?
            } else {
                self.readback_color_raw()?
            };
        normalize_present_readback_rgba8(&mut bytes, vk_format)?;
        Ok(bytes)
    }

    fn readback_color_scaled_to_native(&mut self, attachment_index: usize) -> Res<Vec<u8>> {
        let (old_layout, initialized, image, resolve_image, render_w, render_h, vk_format, bpp) = {
            let t = self
                .targets
                .get(attachment_index)
                .ok_or_else(finished_err)?;
            (
                t.layout,
                t.initialized,
                t.image,
                t.resolve_image.map(|(img, _)| img),
                t.width,
                t.height,
                t.vk_format,
                t.rt_format.bytes_per_pixel(),
            )
        };
        if !initialized {
            return Err(E::RecorderStateViolation("readback_uninitialized_target"));
        }
        {
            let ctx = self.context.as_ref().ok_or_else(finished_err)?;
            let h = ctx.handles()?;
            // SAFETY: `h.instance` and `h.physical_device` are live Vulkan handles.
            let props = unsafe {
                h.instance
                    .get_physical_device_format_properties(h.physical_device, vk_format)
            };
            validate_scaled_readback_blit_features(props.optimal_tiling_features)?;
        }
        let (dst_w, dst_h) = (self.native_width, self.native_height);
        let rb_err = || E::ReadbackError(String::from("readback_size_overflow"));
        let rb_u64 = u64::from(dst_w)
            .checked_mul(u64::from(dst_h))
            .and_then(|px| px.checked_mul(u64::from(bpp)))
            .ok_or_else(rb_err)?;
        let rb_usize = usize::try_from(rb_u64).map_err(|_| rb_err())?;

        let (staging, native_img) = {
            let ctx = self.context.as_ref().ok_or_else(finished_err)?;
            let staging = VkBufferEntry::create_readback(ctx, rb_u64, BufUse::TRANSFER_DST)?;
            let native_img = match VkTransferImage::create(ctx, dst_w, dst_h, vk_format) {
                Ok(img) => img,
                Err(e) => {
                    staging.destroy(ctx);
                    return Err(e);
                }
            };
            (staging, native_img)
        };
        let copy_res = self.record_and_submit_scaled_readback(
            image,
            resolve_image,
            old_layout,
            (render_w, render_h),
            native_img.image,
            (dst_w, dst_h),
            &staging,
            rb_u64,
        );
        let read_res = match copy_res {
            Ok(()) => {
                if let Some(t) = self.targets.get_mut(attachment_index) {
                    t.layout = Lay::TRANSFER_SRC_OPTIMAL;
                }
                let ctx = self.context.as_ref().ok_or_else(finished_err)?;
                staging.read_host(ctx, rb_usize)
            }
            Err(e) => Err(e),
        };
        if let Some(ctx) = self.context.as_ref() {
            native_img.destroy(ctx);
            staging.destroy(ctx);
        }
        read_res
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "internal scaled readback helper groups source, optional MSAA resolve, native blit dst, and staging buffer"
    )]
    fn record_and_submit_scaled_readback(
        &mut self,
        image: vk::Image,
        resolve_image: Option<vk::Image>,
        old_layout: Lay,
        src_extent: (u32, u32),
        dst_image: vk::Image,
        dst_extent: (u32, u32),
        staging: &VkBufferEntry,
        rb_u64: u64,
    ) -> Res<()> {
        let (src_w, src_h) = src_extent;
        let (dst_w, dst_h) = dst_extent;
        let src_width_i32 =
            i32::try_from(src_w).map_err(|_| E::RecorderStateViolation("blit_extent_overflow"))?;
        let src_height_i32 =
            i32::try_from(src_h).map_err(|_| E::RecorderStateViolation("blit_extent_overflow"))?;
        let dst_width_i32 =
            i32::try_from(dst_w).map_err(|_| E::RecorderStateViolation("blit_extent_overflow"))?;
        let dst_height_i32 =
            i32::try_from(dst_h).map_err(|_| E::RecorderStateViolation("blit_extent_overflow"))?;
        let cb = self.begin_command_buffer()?;
        {
            let ctx = self.context.as_ref().ok_or_else(finished_err)?;
            let (_, dev) = dev_handles(ctx)?;
            cmd_image_barrier(dev, cb, image, old_layout, Lay::TRANSFER_SRC_OPTIMAL)?;
            let blit_src = if let Some(res_img) = resolve_image {
                cmd_image_barrier(dev, cb, res_img, Lay::UNDEFINED, Lay::TRANSFER_DST_OPTIMAL)?;
                let region = [vk::ImageResolve {
                    src_subresource: COLOR_LAYERS,
                    src_offset: vk::Offset3D::default(),
                    dst_subresource: COLOR_LAYERS,
                    dst_offset: vk::Offset3D::default(),
                    extent: vk::Extent3D {
                        width: src_w,
                        height: src_h,
                        depth: 1,
                    },
                }];
                // SAFETY: `image` is multisampled in `TRANSFER_SRC_OPTIMAL` and `res_img` is
                // single-sample with matching format and extent in `TRANSFER_DST_OPTIMAL`.
                unsafe {
                    dev.cmd_resolve_image(
                        cb,
                        image,
                        Lay::TRANSFER_SRC_OPTIMAL,
                        res_img,
                        Lay::TRANSFER_DST_OPTIMAL,
                        &region,
                    );
                }
                cmd_image_barrier(
                    dev,
                    cb,
                    res_img,
                    Lay::TRANSFER_DST_OPTIMAL,
                    Lay::TRANSFER_SRC_OPTIMAL,
                )?;
                res_img
            } else {
                image
            };
            cmd_image_barrier(
                dev,
                cb,
                dst_image,
                Lay::UNDEFINED,
                Lay::TRANSFER_DST_OPTIMAL,
            )?;
            let blit = [vk::ImageBlit {
                src_subresource: COLOR_LAYERS,
                src_offsets: [
                    vk::Offset3D { x: 0, y: 0, z: 0 },
                    vk::Offset3D {
                        x: src_width_i32,
                        y: src_height_i32,
                        z: 1,
                    },
                ],
                dst_subresource: COLOR_LAYERS,
                dst_offsets: [
                    vk::Offset3D { x: 0, y: 0, z: 0 },
                    vk::Offset3D {
                        x: dst_width_i32,
                        y: dst_height_i32,
                        z: 1,
                    },
                ],
            }];
            // SAFETY: Both images are single-sample in transfer layouts with validated in-bounds extents.
            unsafe {
                dev.cmd_blit_image(
                    cb,
                    blit_src,
                    Lay::TRANSFER_SRC_OPTIMAL,
                    dst_image,
                    Lay::TRANSFER_DST_OPTIMAL,
                    &blit,
                    vk::Filter::LINEAR,
                );
            }
            cmd_image_barrier(
                dev,
                cb,
                dst_image,
                Lay::TRANSFER_DST_OPTIMAL,
                Lay::TRANSFER_SRC_OPTIMAL,
            )?;
            let copy = [vk::BufferImageCopy::default()
                .image_subresource(COLOR_LAYERS)
                .image_extent(vk::Extent3D {
                    width: dst_w,
                    height: dst_h,
                    depth: 1,
                })];
            // SAFETY: `dst_image` is in `TRANSFER_SRC_OPTIMAL` and `staging.size_bytes == rb_u64`.
            unsafe {
                dev.cmd_copy_image_to_buffer(
                    cb,
                    dst_image,
                    Lay::TRANSFER_SRC_OPTIMAL,
                    staging.buffer,
                    &copy,
                );
            }
            let post_bar = [make_readback_host_barrier(staging.buffer, rb_u64)];
            // SAFETY: `cb` is outside a render pass; makes transfer write visible to host read.
            unsafe {
                dev.cmd_pipeline_barrier(
                    cb,
                    Stg::TRANSFER,
                    Stg::HOST,
                    vk::DependencyFlags::empty(),
                    &[],
                    &post_bar,
                    &[],
                );
            }
        }
        self.submit_and_wait(cb)
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "internal readback helper groups source, optional MSAA resolve image, dimensions, and staging buffer"
    )]
    fn record_and_submit_readback(
        &mut self,
        image: vk::Image,
        resolve_image: Option<vk::Image>,
        old_layout: Lay,
        width: u32,
        height: u32,
        staging: &VkBufferEntry,
        rb_u64: u64,
    ) -> Res<()> {
        let cb = self.begin_command_buffer()?;
        {
            let ctx = self.context.as_ref().ok_or_else(finished_err)?;
            let (_, dev) = dev_handles(ctx)?;
            cmd_image_barrier(dev, cb, image, old_layout, Lay::TRANSFER_SRC_OPTIMAL)?;
            let copy_src = if let Some(res_img) = resolve_image {
                cmd_image_barrier(dev, cb, res_img, Lay::UNDEFINED, Lay::TRANSFER_DST_OPTIMAL)?;
                let region = [vk::ImageResolve {
                    src_subresource: COLOR_LAYERS,
                    src_offset: vk::Offset3D::default(),
                    dst_subresource: COLOR_LAYERS,
                    dst_offset: vk::Offset3D::default(),
                    extent: vk::Extent3D {
                        width,
                        height,
                        depth: 1,
                    },
                }];
                // SAFETY: `image` is multisampled in `TRANSFER_SRC_OPTIMAL` and `res_img` is
                // single-sample with identical format and extent in `TRANSFER_DST_OPTIMAL`.
                unsafe {
                    dev.cmd_resolve_image(
                        cb,
                        image,
                        Lay::TRANSFER_SRC_OPTIMAL,
                        res_img,
                        Lay::TRANSFER_DST_OPTIMAL,
                        &region,
                    );
                }
                cmd_image_barrier(
                    dev,
                    cb,
                    res_img,
                    Lay::TRANSFER_DST_OPTIMAL,
                    Lay::TRANSFER_SRC_OPTIMAL,
                )?;
                res_img
            } else {
                image
            };
            let copy = [vk::BufferImageCopy::default()
                .image_subresource(COLOR_LAYERS)
                .image_extent(vk::Extent3D {
                    width,
                    height,
                    depth: 1,
                })];
            // SAFETY: `copy_src` is single-sample in `TRANSFER_SRC_OPTIMAL` and `staging.size_bytes == rb_u64`.
            unsafe {
                dev.cmd_copy_image_to_buffer(
                    cb,
                    copy_src,
                    Lay::TRANSFER_SRC_OPTIMAL,
                    staging.buffer,
                    &copy,
                );
            }
            let post_bar = [make_readback_host_barrier(staging.buffer, rb_u64)];
            // SAFETY: `cb` is outside a render pass; makes transfer write visible to host read.
            unsafe {
                dev.cmd_pipeline_barrier(
                    cb,
                    Stg::TRANSFER,
                    Stg::HOST,
                    vk::DependencyFlags::empty(),
                    &[],
                    &post_bar,
                    &[],
                );
            }
        }
        self.submit_and_wait(cb)
    }

    pub(crate) fn resident_surface_snapshots(&self) -> Arc<[ResidentSurfaceSnapshot]> {
        self.resident_surfaces
            .values()
            .map(|e| ResidentSurfaceSnapshot {
                key: e.key.clone(),
                base_format: e.base_format,
                dirty_on_gpu: e.dirty_on_gpu,
                region_write_epoch: e.region_write_epoch,
                page_stamps: e.page_stamps.clone(),
                footprint_bytes: e.footprint_bytes,
                last_used_seq: e.last_used_seq,
            })
            .collect::<Vec<_>>()
            .into()
    }

    pub(crate) const fn resident_surfaces(&self) -> &ResidentSurfaceTable {
        &self.resident_surfaces
    }

    pub(crate) fn resident_dirty_surface_count(&self) -> u64 {
        self.resident_surfaces.dirty_count()
    }

    pub(crate) fn resident_producer_gen(&self, image_id: u64) -> Option<u64> {
        self.resident_surfaces
            .find_by_image_id(image_id)
            .map(|e| e.producer_gen)
    }

    pub(crate) fn mark_resident_surface_clean(
        &mut self,
        image_id: u64,
        expected_producer_gen: u64,
        fresh_page_stamps: Arc<[(PageIndex, ContentEpoch)]>,
        fresh_region_write_epoch: Option<u64>,
    ) -> MarkCleanOutcome {
        let mut changed = false;
        let mut outcome = MarkCleanOutcome::NotFound;
        if let Some(entry) = self.resident_surfaces.find_by_image_id_mut(image_id) {
            if entry.producer_gen == expected_producer_gen {
                if entry.dirty_on_gpu {
                    entry.dirty_on_gpu = false;
                    changed = true;
                }
                if !fresh_page_stamps.is_empty() {
                    if entry.page_stamps.as_ref() != fresh_page_stamps.as_ref()
                        || entry.region_write_epoch != fresh_region_write_epoch
                    {
                        changed = true;
                    }
                    entry.page_stamps = fresh_page_stamps;
                    entry.region_write_epoch = fresh_region_write_epoch;
                }
                outcome = MarkCleanOutcome::Cleaned;
            } else if entry.dirty_on_gpu {
                outcome = MarkCleanOutcome::StillDirtyMismatch;
            }
        }
        if changed {
            self.resident_surfaces.mark_snapshot_changed();
        }
        outcome
    }

    fn wait_swapchain_idle(&mut self) -> Res<()> {
        if let (Some(ctx), Some(sc)) = (self.context.as_ref(), self.swapchain.as_mut()) {
            sc.wait_previous_submit(ctx)?;
        }
        Ok(())
    }

    /// Attaches a direct WSI swapchain presenter sharing this session's single `VkHeadlessContext`.
    pub(crate) fn attach_window_swapchain(
        &mut self,
        hwnd: isize,
        display: DisplayConfig,
    ) -> Res<()> {
        if self.swapchain.is_some() {
            return Ok(());
        }
        let ctx = self.context.as_ref().ok_or_else(finished_err)?;
        let core = WindowSwapchainCore::new(ctx, hwnd, display)?;
        self.swapchain = Some(core);
        Ok(())
    }

    /// Returns a snapshot of the attached swapchain's presentation telemetry, if present.
    #[must_use]
    pub(crate) fn swapchain_stats(&self) -> Option<SwapchainPresentStats> {
        self.swapchain.as_ref().map(WindowSwapchainCore::stats)
    }

    fn present_resident_by_key(
        &mut self,
        key: &ResidentSurfaceKey,
        flip_v: bool,
        params_override: Option<WindowSwapchainParams>,
        screenshot_out: Option<&mut Option<PresentedScreenshot>>,
    ) -> Res<bool> {
        self.flush_pending_batch()?;
        let ctx = self.context.as_ref().ok_or_else(finished_err)?;
        let (_, dev) = dev_handles(ctx)?;
        let (image, view, mut layout, w, h) = {
            let Some(entry) = self.resident_surfaces.get_mut(key) else {
                return Ok(false);
            };
            let view = entry.get_or_create_view(
                dev,
                (
                    key.canonical_format,
                    vk::ImageAspectFlags::COLOR,
                    IDENTITY_SWIZZLE,
                    vk::ImageViewType::TYPE_2D,
                ),
            )?;
            (
                entry.image,
                view,
                entry.current_layout,
                key.width,
                key.height,
            )
        };
        self.resident_surfaces.touch(key);
        let sc = self
            .swapchain
            .as_mut()
            .ok_or(E::SwapchainStateViolation("window_swapchain_not_attached"))?;
        let present_res = if let Some(params) = params_override {
            sc.present_external_image_view_with_params(
                ctx,
                params,
                image,
                view,
                &mut layout,
                w,
                h,
                flip_v,
                screenshot_out,
            )
        } else {
            sc.present_external_image_view(
                ctx,
                image,
                view,
                &mut layout,
                w,
                h,
                flip_v,
                screenshot_out,
            )
            .map(|()| true)
        };
        if let Some(entry) = self.resident_surfaces.get_mut(key) {
            entry.current_layout = layout;
        }
        present_res
    }

    /// Presents a live resident Color RT directly from VRAM onto the attached swapchain without
    /// CPU readback or swizzle. Returns `Ok(true)` if matched and presented, or `Ok(false)` to
    /// fall back to CPU upload.
    pub(crate) fn try_present_resident(
        &mut self,
        phys_ranges: &[(u64, u64)],
        width: u32,
        height: u32,
        flip_v: bool,
    ) -> Res<bool> {
        if self.swapchain.is_none() {
            return Err(E::SwapchainStateViolation("window_swapchain_not_attached"));
        }
        self.flush_pending_batch()?;
        let Some(key) =
            self.resident_surfaces
                .find_presentable_color_key(phys_ranges, width, height)
        else {
            return Ok(false);
        };
        let presented = self.present_resident_by_key(&key, flip_v, None, None)?;
        if presented {
            self.last_presented = LastPresentedSource::Resident { key, flip_v };
        }
        Ok(presented)
    }

    /// Presents CPU RGBA8 pixels onto the attached swapchain (fallback when not resident in VRAM).
    pub(crate) fn present_rgba8_fallback(
        &mut self,
        src_rgba: &[u8],
        src_w: u32,
        src_h: u32,
        flip_v: bool,
    ) -> Res<()> {
        let ctx = self.context.as_ref().ok_or_else(finished_err)?;
        let sc = self
            .swapchain
            .as_mut()
            .ok_or(E::SwapchainStateViolation("window_swapchain_not_attached"))?;
        sc.present_rgba8_with_flip(ctx, src_rgba, src_w, src_h, flip_v, None)?;
        self.last_presented = LastPresentedSource::CpuFallback { flip_v };
        Ok(())
    }

    /// Polls for idle/paused window resize or out-of-date repaint on the attached swapchain.
    pub(crate) fn poll_window_repaint(&mut self) -> Res<bool> {
        if self.swapchain.is_none() {
            return Ok(false);
        }
        match self.last_presented.clone() {
            LastPresentedSource::None => Ok(false),
            LastPresentedSource::Resident { key, flip_v } => {
                if self.resident_surfaces.get(&key).is_some() {
                    let params = {
                        let ctx = self.context.as_ref().ok_or_else(finished_err)?;
                        let sc = self
                            .swapchain
                            .as_mut()
                            .ok_or(E::SwapchainStateViolation("window_swapchain_not_attached"))?;
                        sc.needs_repaint(ctx, false, false)?
                    };
                    let Some(params) = params else {
                        return Ok(false);
                    };
                    return self.present_resident_by_key(&key, flip_v, Some(params), None);
                }
                let ctx = self.context.as_ref().ok_or_else(finished_err)?;
                let sc = self
                    .swapchain
                    .as_mut()
                    .ok_or(E::SwapchainStateViolation("window_swapchain_not_attached"))?;
                sc.repaint_if_resized_or_requested_with_flip(ctx, false, false, None)
            }
            LastPresentedSource::CpuFallback { flip_v } => {
                let ctx = self.context.as_ref().ok_or_else(finished_err)?;
                let sc = self
                    .swapchain
                    .as_mut()
                    .ok_or(E::SwapchainStateViolation("window_swapchain_not_attached"))?;
                sc.repaint_if_resized_or_requested_with_flip(ctx, false, flip_v, None)
            }
        }
    }

    /// Captures a canonical RGBA8 screenshot of the most recently presented swapchain frame.
    pub(crate) fn capture_window_screenshot(&mut self) -> Res<PresentedScreenshot> {
        if self.swapchain.is_none() {
            return Err(E::SwapchainStateViolation("window_swapchain_not_attached"));
        }
        let mut shot: Option<PresentedScreenshot> = None;
        match self.last_presented.clone() {
            LastPresentedSource::None => {
                return Err(E::SwapchainStateViolation(
                    "no_presented_frame_for_screenshot",
                ));
            }
            LastPresentedSource::Resident { key, flip_v } => {
                if self.resident_surfaces.get(&key).is_some() {
                    let params = {
                        let ctx = self.context.as_ref().ok_or_else(finished_err)?;
                        let sc = self
                            .swapchain
                            .as_mut()
                            .ok_or(E::SwapchainStateViolation("window_swapchain_not_attached"))?;
                        sc.needs_repaint(ctx, true, true)?
                    };
                    if let Some(params) = params {
                        let _ = self.present_resident_by_key(
                            &key,
                            flip_v,
                            Some(params),
                            Some(&mut shot),
                        )?;
                    }
                } else {
                    let ctx = self.context.as_ref().ok_or_else(finished_err)?;
                    let sc = self
                        .swapchain
                        .as_mut()
                        .ok_or(E::SwapchainStateViolation("window_swapchain_not_attached"))?;
                    let _ = sc.repaint_if_resized_or_requested_with_flip(
                        ctx,
                        true,
                        false,
                        Some(&mut shot),
                    )?;
                }
            }
            LastPresentedSource::CpuFallback { flip_v } => {
                let ctx = self.context.as_ref().ok_or_else(finished_err)?;
                let sc = self
                    .swapchain
                    .as_mut()
                    .ok_or(E::SwapchainStateViolation("window_swapchain_not_attached"))?;
                let _ = sc.repaint_if_resized_or_requested_with_flip(
                    ctx,
                    true,
                    flip_v,
                    Some(&mut shot),
                )?;
            }
        }
        shot.ok_or(E::SwapchainStateViolation("screenshot_unavailable"))
    }

    pub(crate) fn evict_resident_surfaces(&mut self, keys: &[ResidentSurfaceKey]) -> u64 {
        let retired = self.resident_surfaces.evict_by_keys(keys);
        if !retired.is_empty() {
            let _ = self.flush_pending_batch();
            let _ = self.wait_swapchain_idle();
            if let Some(ctx) = self.context.as_ref()
                && let Ok((_, dev)) = dev_handles(ctx)
            {
                for r in retired {
                    r.destroy(dev);
                }
            }
        }
        self.resident_surfaces.dirty_count()
    }

    fn ensure_resident_color_entry(
        &mut self,
        key: &ResidentSurfaceKey,
        vk_format: vk::Format,
        packing_meta: ResidentSurfacePackingMeta,
        clear_coherence: bool,
        protected_keys: &[ResidentSurfaceKey],
    ) -> Res<()> {
        if let Some(entry) = self.resident_surfaces.get_mut(key) {
            entry.packing_meta = packing_meta;
            let mut cleared = false;
            if clear_coherence
                && (entry.region_write_epoch.is_some() || !entry.page_stamps.is_empty())
            {
                entry.region_write_epoch = None;
                entry.page_stamps = Arc::from([]);
                cleared = true;
            }
            self.resident_surfaces.touch(key);
            if cleared {
                self.resident_surfaces.mark_snapshot_changed();
            }
            return Ok(());
        }
        let overlap_retired = self.resident_surfaces.remove_clean_overlapping(key);
        if !overlap_retired.is_empty() {
            self.flush_pending_batch()?;
            self.wait_swapchain_idle()?;
            if let Some(ctx) = self.context.as_ref()
                && let Ok((_, dev)) = dev_handles(ctx)
            {
                for r in overlap_retired {
                    r.destroy(dev);
                }
            }
        }
        let footprint_bytes = usize::try_from(
            u64::from(key.width)
                .saturating_mul(u64::from(key.height))
                .saturating_mul(u64::from(key.bpp_bytes)),
        )
        .unwrap_or(usize::MAX);
        let usage = vk::ImageUsageFlags::COLOR_ATTACHMENT
            .bitor(vk::ImageUsageFlags::TRANSFER_SRC)
            .bitor(vk::ImageUsageFlags::TRANSFER_DST)
            .bitor(vk::ImageUsageFlags::SAMPLED);
        let compat = compatible_formats_for(vk_format);
        let (image, memory) = {
            let ctx = self.context.as_ref().ok_or_else(finished_err)?;
            create_2d_image_mutable_with_formats(
                ctx,
                key.width,
                key.height,
                vk_format,
                compat,
                key.sample_count.to_vk(),
                usage,
            )?
        };
        let image_id = self.resident_surfaces.allocate_image_id();
        let entry = ResidentSurfaceEntry {
            key: key.clone(),
            image,
            memory,
            base_format: vk_format,
            current_layout: Lay::UNDEFINED,
            views: HashMap::new(),
            dirty_on_gpu: false,
            producer_gen: 0,
            image_id,
            region_write_epoch: None,
            page_stamps: Arc::from([]),
            packing_meta,
            footprint_bytes,
            last_used_seq: 0,
        };
        let retired = self
            .resident_surfaces
            .insert_or_replace(entry, protected_keys);
        if !retired.is_empty() {
            self.flush_pending_batch()?;
            self.wait_swapchain_idle()?;
            if let Some(ctx) = self.context.as_ref()
                && let Ok((_, dev)) = dev_handles(ctx)
            {
                for r in retired {
                    r.destroy(dev);
                }
            }
        }
        Ok(())
    }

    fn ensure_resident_zeta_entry(
        &mut self,
        key: &ResidentSurfaceKey,
        depth_format: MaxwellDepthFormat,
        packing_meta: ResidentSurfacePackingMeta,
        clear_coherence: bool,
        protected_keys: &[ResidentSurfaceKey],
    ) -> Res<()> {
        if let Some(entry) = self.resident_surfaces.get_mut(key) {
            entry.packing_meta = packing_meta;
            let mut cleared = false;
            if clear_coherence
                && (entry.region_write_epoch.is_some() || !entry.page_stamps.is_empty())
            {
                entry.region_write_epoch = None;
                entry.page_stamps = Arc::from([]);
                cleared = true;
            }
            self.resident_surfaces.touch(key);
            if cleared {
                self.resident_surfaces.mark_snapshot_changed();
            }
            return Ok(());
        }
        let overlap_retired = self.resident_surfaces.remove_clean_overlapping(key);
        if !overlap_retired.is_empty() {
            self.flush_pending_batch()?;
            self.wait_swapchain_idle()?;
            if let Some(ctx) = self.context.as_ref()
                && let Ok((_, dev)) = dev_handles(ctx)
            {
                for r in overlap_retired {
                    r.destroy(dev);
                }
            }
        }
        let (vk_format, emulated_d24) = resolve_host_depth_vk_format(
            depth_format,
            self.device_limits.d24_unorm_s8_supported,
            self.device_limits.d32_sfloat_s8_supported,
        )?;
        record_depth_fallback_if_emulated(
            emulated_d24,
            &mut self.d24_emulated_via_d32_count,
            &mut self.depth_fallback_logs,
        );
        let footprint_bytes = usize::try_from(
            u64::from(key.width)
                .saturating_mul(u64::from(key.height))
                .saturating_mul(u64::from(key.bpp_bytes)),
        )
        .unwrap_or(usize::MAX);
        let usage = vk::ImageUsageFlags::DEPTH_STENCIL_ATTACHMENT
            .bitor(vk::ImageUsageFlags::TRANSFER_SRC)
            .bitor(vk::ImageUsageFlags::TRANSFER_DST)
            .bitor(vk::ImageUsageFlags::SAMPLED);
        let (image, memory) = {
            let ctx = self.context.as_ref().ok_or_else(finished_err)?;
            create_2d_image_mutable_with_formats(
                ctx,
                key.width,
                key.height,
                vk_format,
                &[],
                key.sample_count.to_vk(),
                usage,
            )?
        };
        let image_id = self.resident_surfaces.allocate_image_id();
        let entry = ResidentSurfaceEntry {
            key: key.clone(),
            image,
            memory,
            base_format: vk_format,
            current_layout: Lay::UNDEFINED,
            views: HashMap::new(),
            dirty_on_gpu: false,
            producer_gen: 0,
            image_id,
            region_write_epoch: None,
            page_stamps: Arc::from([]),
            packing_meta,
            footprint_bytes,
            last_used_seq: 0,
        };
        let retired = self
            .resident_surfaces
            .insert_or_replace(entry, protected_keys);
        if !retired.is_empty() {
            self.flush_pending_batch()?;
            self.wait_swapchain_idle()?;
            if let Some(ctx) = self.context.as_ref()
                && let Ok((_, dev)) = dev_handles(ctx)
            {
                for r in retired {
                    r.destroy(dev);
                }
            }
        }
        Ok(())
    }

    #[expect(
        clippy::too_many_lines,
        reason = "records single-CB resident color and/or ZETA clear with optional initial upload"
    )]
    pub(crate) fn resident_clear_surface(
        &mut self,
        color_req: Option<&ResidentClearColorReq<'_>>,
        zeta_req: Option<&ResidentClearZetaReq<'_>>,
        force_flush: bool,
    ) -> Res<ResidentClearResult> {
        let host_flags = Mpf::HOST_VISIBLE.bitor(Mpf::HOST_COHERENT);
        let mut transient = DrawTransient::empty();

        let mut protected_keys = Vec::new();
        if let Some(c) = color_req {
            protected_keys.push(c.key.clone());
        }
        if let Some(z) = zeta_req {
            protected_keys.push(z.key.clone());
        }
        let color_info = if let Some(c) = color_req {
            self.ensure_resident_color_entry(
                &c.key,
                c.vk_format,
                c.packing_meta.clone(),
                c.initial_pixels.is_some(),
                &protected_keys,
            )?;
            let vk_cc = clear_color_to_vk(c.clear_color, c.rt_format)?;
            let staging_buf = if let Some(pixels) = c.initial_pixels {
                let ctx = self.context.as_ref().ok_or_else(finished_err)?;
                let len = u64::try_from(pixels.len())
                    .map_err(|_| E::RecorderStateViolation("color_upload_size_mismatch"))?;
                let buf = VkBufferEntry::create(ctx, len, BufUse::TRANSFER_SRC, host_flags, false)?;
                buf.write_host(ctx, pixels)?;
                let vk_buf = buf.buffer;
                transient.owned_buffers.push(buf);
                Some(vk_buf)
            } else {
                None
            };
            Some((c.key.clone(), c.vk_format, vk_cc, staging_buf, c.clear_rect))
        } else {
            None
        };

        let zeta_info = if let Some(z) = zeta_req {
            if let Some(d) = z.clear_depth {
                let _ = validate_clear_depth(d)?;
            }
            self.ensure_resident_zeta_entry(
                &z.key,
                z.depth_format,
                z.packing_meta.clone(),
                z.initial_depth.is_some() || z.initial_stencil.is_some(),
                &protected_keys,
            )?;
            let d_buf = if let Some(bytes) = z.initial_depth {
                let emulated_d24 = z.depth_format == MaxwellDepthFormat::D24UnormS8Uint
                    && !self.device_limits.d24_unorm_s8_supported;
                let host_bytes: std::borrow::Cow<'_, [u8]> = if emulated_d24 {
                    std::borrow::Cow::Owned(encode_u24_le_to_f32_le(bytes))
                } else {
                    std::borrow::Cow::Borrowed(bytes)
                };
                let ctx = self.context.as_ref().ok_or_else(finished_err)?;
                let len = u64::try_from(host_bytes.len())
                    .map_err(|_| E::RecorderStateViolation("depth_upload_size_mismatch"))?;
                let buf = VkBufferEntry::create(ctx, len, BufUse::TRANSFER_SRC, host_flags, false)?;
                buf.write_host(ctx, &host_bytes)?;
                let vk_buf = buf.buffer;
                transient.owned_buffers.push(buf);
                Some(vk_buf)
            } else {
                None
            };
            let s_buf = if let Some(bytes) = z.initial_stencil {
                let ctx = self.context.as_ref().ok_or_else(finished_err)?;
                let len = u64::try_from(bytes.len())
                    .map_err(|_| E::RecorderStateViolation("stencil_upload_size_mismatch"))?;
                let buf = VkBufferEntry::create(ctx, len, BufUse::TRANSFER_SRC, host_flags, false)?;
                buf.write_host(ctx, bytes)?;
                let vk_buf = buf.buffer;
                transient.owned_buffers.push(buf);
                Some(vk_buf)
            } else {
                None
            };
            Some((
                z.key.clone(),
                z.clear_depth,
                z.clear_stencil,
                d_buf,
                s_buf,
                z.clear_rect,
            ))
        } else {
            None
        };

        let cb = self.acquire_batched_command_buffer()?;
        let rec_res = (|| -> Res<()> {
            let ctx = self.context.as_ref().ok_or_else(finished_err)?;
            let (_, dev) = dev_handles(ctx)?;

            let mut render_w = 0u32;
            let mut render_h = 0u32;
            let mut color_att_storage = None;
            let mut color_partial_clear = None;

            if let Some((ref key, vk_fmt, vk_cc, staging_buf, rect)) = color_info {
                render_w = key.width;
                render_h = key.height;
                let entry = self
                    .resident_surfaces
                    .get_mut(key)
                    .ok_or_else(finished_err)?;
                let view = entry.get_or_create_view(
                    dev,
                    (
                        vk_fmt,
                        vk::ImageAspectFlags::COLOR,
                        IDENTITY_SWIZZLE,
                        vk::ImageViewType::TYPE_2D,
                    ),
                )?;
                if let Some(buf) = staging_buf {
                    cmd_resident_surface_barrier(
                        dev,
                        cb,
                        entry.image,
                        vk::ImageAspectFlags::COLOR,
                        entry.current_layout,
                        Lay::TRANSFER_DST_OPTIMAL,
                    );
                    let copy = [vk::BufferImageCopy::default()
                        .image_subresource(COLOR_LAYERS)
                        .image_extent(vk::Extent3D {
                            width: key.width,
                            height: key.height,
                            depth: 1,
                        })];
                    // SAFETY: `buf` holds full image bytes and `entry.image` is `TRANSFER_DST_OPTIMAL`.
                    unsafe {
                        dev.cmd_copy_buffer_to_image(
                            cb,
                            buf,
                            entry.image,
                            Lay::TRANSFER_DST_OPTIMAL,
                            &copy,
                        );
                    }
                    entry.current_layout = Lay::TRANSFER_DST_OPTIMAL;
                }
                cmd_resident_surface_barrier(
                    dev,
                    cb,
                    entry.image,
                    vk::ImageAspectFlags::COLOR,
                    entry.current_layout,
                    Lay::COLOR_ATTACHMENT_OPTIMAL,
                );
                entry.current_layout = Lay::COLOR_ATTACHMENT_OPTIMAL;
                if let Some(sc) = rect {
                    let vk_rect = vk::Rect2D {
                        offset: vk::Offset2D { x: sc.x, y: sc.y },
                        extent: vk::Extent2D {
                            width: sc.width,
                            height: sc.height,
                        },
                    };
                    color_att_storage = Some(
                        vk::RenderingAttachmentInfo::default()
                            .image_view(view)
                            .image_layout(Lay::COLOR_ATTACHMENT_OPTIMAL)
                            .load_op(vk::AttachmentLoadOp::LOAD)
                            .store_op(vk::AttachmentStoreOp::STORE),
                    );
                    color_partial_clear = Some((vk_cc, vk_rect));
                } else {
                    color_att_storage = Some(
                        vk::RenderingAttachmentInfo::default()
                            .image_view(view)
                            .image_layout(Lay::COLOR_ATTACHMENT_OPTIMAL)
                            .load_op(vk::AttachmentLoadOp::CLEAR)
                            .store_op(vk::AttachmentStoreOp::STORE)
                            .clear_value(vk::ClearValue { color: vk_cc }),
                    );
                }
            }

            let mut depth_att_storage = None;
            let mut stencil_att_storage = None;
            let mut ds_partial_clear = None;

            if let Some((ref key, clear_d, clear_s, d_buf, s_buf, rect)) = zeta_info {
                if render_w == 0 {
                    render_w = key.width;
                    render_h = key.height;
                }
                let entry = self
                    .resident_surfaces
                    .get_mut(key)
                    .ok_or_else(finished_err)?;
                let aspect = if entry.base_format == vk::Format::D32_SFLOAT {
                    vk::ImageAspectFlags::DEPTH
                } else {
                    vk::ImageAspectFlags::DEPTH.bitor(vk::ImageAspectFlags::STENCIL)
                };
                let view = entry.get_or_create_view(
                    dev,
                    (
                        entry.base_format,
                        aspect,
                        IDENTITY_SWIZZLE,
                        vk::ImageViewType::TYPE_2D,
                    ),
                )?;
                if d_buf.is_some() || s_buf.is_some() {
                    cmd_resident_surface_barrier(
                        dev,
                        cb,
                        entry.image,
                        aspect,
                        entry.current_layout,
                        Lay::TRANSFER_DST_OPTIMAL,
                    );
                    if let Some(buf) = d_buf {
                        let copy = [vk::BufferImageCopy::default()
                            .image_subresource(DEPTH_LAYERS)
                            .image_extent(vk::Extent3D {
                                width: key.width,
                                height: key.height,
                                depth: 1,
                            })];
                        // SAFETY: `buf` holds depth bytes and `entry.image` is `TRANSFER_DST_OPTIMAL`.
                        unsafe {
                            dev.cmd_copy_buffer_to_image(
                                cb,
                                buf,
                                entry.image,
                                Lay::TRANSFER_DST_OPTIMAL,
                                &copy,
                            );
                        }
                    }
                    if let Some(buf) = s_buf
                        && aspect.contains(vk::ImageAspectFlags::STENCIL)
                    {
                        let copy = [vk::BufferImageCopy::default()
                            .image_subresource(STENCIL_LAYERS)
                            .image_extent(vk::Extent3D {
                                width: key.width,
                                height: key.height,
                                depth: 1,
                            })];
                        // SAFETY: `buf` holds stencil bytes and `entry.image` is `TRANSFER_DST_OPTIMAL`.
                        unsafe {
                            dev.cmd_copy_buffer_to_image(
                                cb,
                                buf,
                                entry.image,
                                Lay::TRANSFER_DST_OPTIMAL,
                                &copy,
                            );
                        }
                    }
                    entry.current_layout = Lay::TRANSFER_DST_OPTIMAL;
                }
                cmd_resident_surface_barrier(
                    dev,
                    cb,
                    entry.image,
                    aspect,
                    entry.current_layout,
                    Lay::DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
                );
                entry.current_layout = Lay::DEPTH_STENCIL_ATTACHMENT_OPTIMAL;

                let d_val = clear_d.unwrap_or(1.0);
                let s_val = u32::from(clear_s.unwrap_or(0));
                let clear_val = vk::ClearValue {
                    depth_stencil: vk::ClearDepthStencilValue {
                        depth: d_val,
                        stencil: s_val,
                    },
                };
                if let Some(sc) = rect {
                    let vk_rect = vk::Rect2D {
                        offset: vk::Offset2D { x: sc.x, y: sc.y },
                        extent: vk::Extent2D {
                            width: sc.width,
                            height: sc.height,
                        },
                    };
                    if clear_d.is_some() {
                        depth_att_storage = Some(
                            vk::RenderingAttachmentInfo::default()
                                .image_view(view)
                                .image_layout(Lay::DEPTH_STENCIL_ATTACHMENT_OPTIMAL)
                                .load_op(vk::AttachmentLoadOp::LOAD)
                                .store_op(vk::AttachmentStoreOp::STORE),
                        );
                    }
                    if clear_s.is_some() && aspect.contains(vk::ImageAspectFlags::STENCIL) {
                        stencil_att_storage = Some(
                            vk::RenderingAttachmentInfo::default()
                                .image_view(view)
                                .image_layout(Lay::DEPTH_STENCIL_ATTACHMENT_OPTIMAL)
                                .load_op(vk::AttachmentLoadOp::LOAD)
                                .store_op(vk::AttachmentStoreOp::STORE),
                        );
                    }
                    ds_partial_clear = Some((clear_d, clear_s, vk_rect));
                } else {
                    if clear_d.is_some() {
                        depth_att_storage = Some(
                            vk::RenderingAttachmentInfo::default()
                                .image_view(view)
                                .image_layout(Lay::DEPTH_STENCIL_ATTACHMENT_OPTIMAL)
                                .load_op(vk::AttachmentLoadOp::CLEAR)
                                .store_op(vk::AttachmentStoreOp::STORE)
                                .clear_value(clear_val),
                        );
                    }
                    if clear_s.is_some() && aspect.contains(vk::ImageAspectFlags::STENCIL) {
                        stencil_att_storage = Some(
                            vk::RenderingAttachmentInfo::default()
                                .image_view(view)
                                .image_layout(Lay::DEPTH_STENCIL_ATTACHMENT_OPTIMAL)
                                .load_op(vk::AttachmentLoadOp::CLEAR)
                                .store_op(vk::AttachmentStoreOp::STORE)
                                .clear_value(clear_val),
                        );
                    }
                }
            }

            let area = vk::Rect2D::default().extent(vk::Extent2D {
                width: render_w,
                height: render_h,
            });
            let color_slice = color_att_storage.as_slice();
            let mut info = vk::RenderingInfo::default()
                .render_area(area)
                .layer_count(1)
                .color_attachments(color_slice);
            if let Some(ref d_att) = depth_att_storage {
                info = info.depth_attachment(d_att);
            }
            if let Some(ref s_att) = stencil_att_storage {
                info = info.stencil_attachment(s_att);
            }
            // SAFETY: `dev` has `dynamicRendering` enabled and all attached views are in attachment-optimal layout.
            unsafe { dev.cmd_begin_rendering(cb, &info) };
            if let Some((vk_cc, vk_rect)) = color_partial_clear {
                let att = [vk::ClearAttachment {
                    aspect_mask: vk::ImageAspectFlags::COLOR,
                    color_attachment: 0,
                    clear_value: vk::ClearValue { color: vk_cc },
                }];
                let crect = [vk::ClearRect {
                    rect: vk_rect,
                    base_array_layer: 0,
                    layer_count: 1,
                }];
                // SAFETY: Dynamic rendering pass is active and attachment 0 is bound.
                unsafe { dev.cmd_clear_attachments(cb, &att, &crect) };
            }
            if let Some((cd, cs, vk_rect)) = ds_partial_clear {
                let mut ds_aspect = vk::ImageAspectFlags::empty();
                if cd.is_some() {
                    ds_aspect = ds_aspect.bitor(vk::ImageAspectFlags::DEPTH);
                }
                if cs.is_some() {
                    ds_aspect = ds_aspect.bitor(vk::ImageAspectFlags::STENCIL);
                }
                if !ds_aspect.is_empty() {
                    let att = [vk::ClearAttachment {
                        aspect_mask: ds_aspect,
                        color_attachment: 0,
                        clear_value: vk::ClearValue {
                            depth_stencil: vk::ClearDepthStencilValue {
                                depth: cd.unwrap_or(1.0),
                                stencil: u32::from(cs.unwrap_or(0)),
                            },
                        },
                    }];
                    let crect = [vk::ClearRect {
                        rect: vk_rect,
                        base_array_layer: 0,
                        layer_count: 1,
                    }];
                    // SAFETY: Dynamic rendering pass is active with depth/stencil attachment.
                    unsafe { dev.cmd_clear_attachments(cb, &att, &crect) };
                }
            }
            // SAFETY: Dynamic rendering pass was opened immediately above.
            unsafe { dev.cmd_end_rendering(cb) };
            Ok(())
        })();

        if let Err(e) = rec_res {
            let _ = self.flush_pending_batch();
            if let Some(ctx) = self.context.as_ref() {
                transient.destroy(ctx);
            }
            return Err(e);
        }

        if let Some(c) = color_req {
            self.apply_coherence_with_rollback(&c.key, c.region_write_epoch, &c.page_stamps);
        }
        if let Some(z) = zeta_req {
            self.apply_coherence_with_rollback(&z.key, z.region_write_epoch, &z.page_stamps);
        }

        let can_defer = self.can_defer_current_op(force_flush, false, vk::DescriptorPool::null());
        self.pending_transient.merge_from(transient);
        self.pending_ops = self.pending_ops.saturating_add(1);
        if !can_defer {
            self.flush_pending_batch()?;
        }

        let mut any_newly_dirty = false;
        let color_id = if let Some((ref key, _, _, _, _)) = color_info {
            let entry = self
                .resident_surfaces
                .get_mut(key)
                .ok_or_else(finished_err)?;
            let newly_dirty = !entry.dirty_on_gpu;
            entry.dirty_on_gpu = true;
            entry.producer_gen = entry.producer_gen.saturating_add(1);
            any_newly_dirty |= newly_dirty;
            Some((entry.image_id, entry.producer_gen, newly_dirty))
        } else {
            None
        };
        let zeta_id = if let Some((ref key, _, _, _, _, _)) = zeta_info {
            let entry = self
                .resident_surfaces
                .get_mut(key)
                .ok_or_else(finished_err)?;
            let newly_dirty = !entry.dirty_on_gpu;
            entry.dirty_on_gpu = true;
            entry.producer_gen = entry.producer_gen.saturating_add(1);
            any_newly_dirty |= newly_dirty;
            Some((entry.image_id, entry.producer_gen, newly_dirty))
        } else {
            None
        };
        if any_newly_dirty {
            self.resident_surfaces.mark_snapshot_changed();
        }
        let dirty_count = self.resident_surfaces.dirty_count();
        Ok((color_id, zeta_id, dirty_count))
    }

    pub(crate) fn execute_resident_draw(
        &mut self,
        req: &ResidentDrawRequest<'_>,
        force_flush: bool,
    ) -> Res<ResidentDrawOutput> {
        let (vk_vp, vk_sc) = resolve_draw_viewport_and_scissor(
            req.desc.viewport,
            req.desc.scissor,
            self.resolution_scale,
            &self.device_limits,
        )?;
        let depth_bias = validate_depth_bias_params(
            req.desc.rasterizer_state.depth_bias_mode,
            self.depth_bias,
            &self.device_limits,
        )?;
        req.desc
            .vertex_layout
            .validate_against(&self.device_limits)?;
        let (prepared_ib, zero_draw) = self.validate_fused_draw_kind(req.desc, req.kind)?;

        let mut transient = DrawTransient::empty();
        let res = self.execute_resident_draw_inner(
            req,
            prepared_ib.as_deref(),
            zero_draw,
            vk_vp,
            vk_sc,
            depth_bias,
            force_flush,
            &mut transient,
        );
        let had_feedback = !transient.feedback_images.is_empty()
            || !self.pending_transient.feedback_images.is_empty();
        let had_transient_textures = !transient.transient_textures.is_empty()
            || !self.pending_transient.transient_textures.is_empty();
        if res.is_err() {
            let _ = self.flush_pending_batch();
            if let Some(ctx) = self.context.as_ref() {
                transient.destroy(ctx);
            }
        }
        if res.is_err() || had_transient_textures || had_feedback {
            let live: HashSet<vk::Image> = self
                .resident_textures
                .values()
                .map(|r| r.image.image)
                .chain(self.resident_surfaces.values().map(|s| s.image))
                .collect();
            self.bound_textures.retain(|_, b| live.contains(&b.image));
        }
        res
    }

    #[expect(
        clippy::too_many_arguments,
        clippy::too_many_lines,
        reason = "orchestrates resident RT/ZETA draw with RT-as-texture and feedback copy"
    )]
    fn execute_resident_draw_inner(
        &mut self,
        req: &ResidentDrawRequest<'_>,
        prepared_ib: Option<&[u8]>,
        zero_draw: bool,
        vk_vp: vk::Viewport,
        vk_sc: vk::Rect2D,
        depth_bias: (f32, f32, f32),
        force_flush: bool,
        transient: &mut DrawTransient,
    ) -> Res<ResidentDrawOutput> {
        let host_flags = Mpf::HOST_VISIBLE.bitor(Mpf::HOST_COHERENT);
        let tex_uploads =
            self.prepare_fused_texture_uploads(req.normal_textures, req.heap.as_ref(), transient)?;

        // Protect all RTs, ZETA, and bound resident textures from LRU eviction during this draw (`[D3]`).
        let mut protected_keys = Vec::with_capacity(
            req.rts
                .len()
                .saturating_add(usize::from(req.zeta.is_some()))
                .saturating_add(req.resident_textures.len()),
        );
        for rt in &req.rts {
            protected_keys.push(rt.key.clone());
        }
        if let Some(ref z) = req.zeta {
            protected_keys.push(z.key.clone());
        }
        for rtex in &req.resident_textures {
            match &rtex.source {
                ResidentTexSource::Direct { surface_key, .. }
                | ResidentTexSource::FeedbackCopy { surface_key, .. } => {
                    protected_keys.push(surface_key.clone());
                }
            }
        }

        // Ensure all RT and ZETA resident entries exist and upload initial data for misses.
        let mut rt_upload_bufs: Vec<Option<(ResidentSurfaceKey, vk::Buffer, u32, u32)>> =
            Vec::with_capacity(req.rts.len());
        for rt in &req.rts {
            self.ensure_resident_color_entry(
                &rt.key,
                rt.vk_format,
                rt.packing_meta.clone(),
                rt.initial_pixels.is_some(),
                &protected_keys,
            )?;
            if let Some(ref pixels) = rt.initial_pixels {
                let ctx = self.context.as_ref().ok_or_else(finished_err)?;
                let len = u64::try_from(pixels.len())
                    .map_err(|_| E::RecorderStateViolation("color_upload_size_mismatch"))?;
                let buf = VkBufferEntry::create(ctx, len, BufUse::TRANSFER_SRC, host_flags, false)?;
                buf.write_host(ctx, pixels)?;
                let vk_buf = buf.buffer;
                transient.owned_buffers.push(buf);
                rt_upload_bufs.push(Some((rt.key.clone(), vk_buf, rt.key.width, rt.key.height)));
            } else {
                rt_upload_bufs.push(None);
            }
        }

        let mut zeta_upload_bufs: Option<ZetaUploadBufs> = None;
        if let Some(ref z) = req.zeta {
            self.ensure_resident_zeta_entry(
                &z.key,
                z.depth_format,
                z.packing_meta.clone(),
                z.initial_depth.is_some() || z.initial_stencil.is_some(),
                &protected_keys,
            )?;
            let d_buf = if let Some(ref bytes) = z.initial_depth {
                let emulated_d24 = z.depth_format == MaxwellDepthFormat::D24UnormS8Uint
                    && !self.device_limits.d24_unorm_s8_supported;
                let host_bytes: std::borrow::Cow<'_, [u8]> = if emulated_d24 {
                    std::borrow::Cow::Owned(encode_u24_le_to_f32_le(bytes))
                } else {
                    std::borrow::Cow::Borrowed(bytes.as_slice())
                };
                let ctx = self.context.as_ref().ok_or_else(finished_err)?;
                let len = u64::try_from(host_bytes.len())
                    .map_err(|_| E::RecorderStateViolation("depth_upload_size_mismatch"))?;
                let buf = VkBufferEntry::create(ctx, len, BufUse::TRANSFER_SRC, host_flags, false)?;
                buf.write_host(ctx, &host_bytes)?;
                let vk_buf = buf.buffer;
                transient.owned_buffers.push(buf);
                Some(vk_buf)
            } else {
                None
            };
            let s_buf = if let Some(ref bytes) = z.initial_stencil {
                let ctx = self.context.as_ref().ok_or_else(finished_err)?;
                let len = u64::try_from(bytes.len())
                    .map_err(|_| E::RecorderStateViolation("stencil_upload_size_mismatch"))?;
                let buf = VkBufferEntry::create(ctx, len, BufUse::TRANSFER_SRC, host_flags, false)?;
                buf.write_host(ctx, bytes)?;
                let vk_buf = buf.buffer;
                transient.owned_buffers.push(buf);
                Some(vk_buf)
            } else {
                None
            };
            if d_buf.is_some() || s_buf.is_some() {
                zeta_upload_bufs = Some((z.key.clone(), d_buf, s_buf, z.key.width, z.key.height));
            }
        }

        // Prepare resident RT-as-texture and feedback-copy bindings before descriptor creation.
        let mut feedback_copies: Vec<(
            ResidentSurfaceKey,
            vk::Image,
            vk::ImageAspectFlags,
            u32,
            u32,
            vk::ImageLayout,
        )> = Vec::new();
        let mut direct_tex_transitions: Vec<(ResidentSurfaceKey, vk::ImageAspectFlags)> =
            Vec::new();

        let heap_resident = req
            .heap
            .as_ref()
            .map_or(&[][..], |h| &h.resident_bindings[..]);
        let resident_items = req
            .resident_textures
            .iter()
            .map(|r| ((r.stage.as_u8(), r.slot), r))
            .chain(heap_resident.iter().map(|r| ((HEAP_BIND_STAGE, r.slot), r)));
        for (map_key, rtex) in resident_items {
            let sampler = self.get_or_create_sampler(rtex.sampler)?;
            match &rtex.source {
                ResidentTexSource::Direct {
                    surface_key,
                    vk_format,
                    aspect,
                    swizzle,
                } => {
                    let ctx = self.context.as_ref().ok_or_else(finished_err)?;
                    let (_, dev) = dev_handles(ctx)?;
                    let entry = self
                        .resident_surfaces
                        .get_mut(surface_key)
                        .ok_or_else(finished_err)?;
                    let view = entry
                        .get_or_create_view(dev, (*vk_format, *aspect, *swizzle, rtex.view_type))?;
                    let image = entry.image;
                    let tex_layout = if entry.key.is_depth_stencil {
                        Lay::DEPTH_STENCIL_READ_ONLY_OPTIMAL
                    } else {
                        Lay::SHADER_READ_ONLY_OPTIMAL
                    };
                    self.bound_textures.insert(
                        map_key,
                        BoundTextureSlot {
                            image,
                            view,
                            sampler,
                            layout: tex_layout,
                        },
                    );
                    let aspect_all = if entry.key.is_depth_stencil {
                        if entry.base_format == vk::Format::D32_SFLOAT {
                            vk::ImageAspectFlags::DEPTH
                        } else {
                            vk::ImageAspectFlags::DEPTH.bitor(vk::ImageAspectFlags::STENCIL)
                        }
                    } else {
                        vk::ImageAspectFlags::COLOR
                    };
                    direct_tex_transitions.push((surface_key.clone(), aspect_all));
                }
                ResidentTexSource::FeedbackCopy {
                    surface_key,
                    vk_format,
                    aspect,
                    swizzle,
                } => {
                    let (src_w, src_h, base_format, sample_count, aspect_all) = {
                        let entry = self
                            .resident_surfaces
                            .get(surface_key)
                            .ok_or_else(finished_err)?;
                        let a = if entry.key.is_depth_stencil {
                            if entry.base_format == vk::Format::D32_SFLOAT {
                                vk::ImageAspectFlags::DEPTH
                            } else {
                                vk::ImageAspectFlags::DEPTH.bitor(vk::ImageAspectFlags::STENCIL)
                            }
                        } else {
                            vk::ImageAspectFlags::COLOR
                        };
                        (
                            entry.key.width,
                            entry.key.height,
                            entry.base_format,
                            entry.key.sample_count.to_vk(),
                            a,
                        )
                    };
                    let ctx = self.context.as_ref().ok_or_else(finished_err)?;
                    let compat = compatible_formats_for(base_format);
                    let (fb_img, fb_mem) = create_2d_image_mutable_with_formats(
                        ctx,
                        src_w,
                        src_h,
                        base_format,
                        compat,
                        sample_count,
                        vk::ImageUsageFlags::TRANSFER_DST.bitor(vk::ImageUsageFlags::SAMPLED),
                    )?;
                    let (_, dev) = dev_handles(ctx)?;
                    let view_info = vk::ImageViewCreateInfo::default()
                        .image(fb_img)
                        .view_type(rtex.view_type)
                        .format(*vk_format)
                        .components(vk::ComponentMapping {
                            r: swizzle[0],
                            g: swizzle[1],
                            b: swizzle[2],
                            a: swizzle[3],
                        })
                        .subresource_range(vk::ImageSubresourceRange {
                            aspect_mask: *aspect,
                            base_mip_level: 0,
                            level_count: 1,
                            base_array_layer: 0,
                            layer_count: 1,
                        });
                    // SAFETY: `dev` and `fb_img` are live; `vk_format` is in `compat`.
                    let fb_view = unsafe { dev.create_image_view(&view_info, None) }
                        .map_err(|e| vk_err("vkCreateImageView", e))?;
                    transient.feedback_images.push((fb_img, fb_mem, fb_view));
                    // `fb_img` is created with `TRANSFER_DST | SAMPLED` only, so it transitions to
                    // `SHADER_READ_ONLY_OPTIMAL` (even for depth/stencil copies).
                    let tex_layout = Lay::SHADER_READ_ONLY_OPTIMAL;
                    self.bound_textures.insert(
                        map_key,
                        BoundTextureSlot {
                            image: fb_img,
                            view: fb_view,
                            sampler,
                            layout: tex_layout,
                        },
                    );
                    feedback_copies.push((
                        surface_key.clone(),
                        fb_img,
                        aspect_all,
                        src_w,
                        src_h,
                        tex_layout,
                    ));
                }
            }
        }

        let (pipe, eff_vp) = if zero_draw {
            (None, vk_vp)
        } else {
            let mut render_w = u32::MAX;
            let mut render_h = u32::MAX;
            for rt in &req.rts {
                render_w = render_w.min(rt.key.width);
                render_h = render_h.min(rt.key.height);
            }
            if let Some(ref z) = req.zeta {
                render_w = render_w.min(z.key.width);
                render_h = render_h.min(z.key.height);
            }
            if render_w == u32::MAX || render_h == u32::MAX {
                let (fw, fh) = req.fallback_render_extent;
                render_w = fw.max(1);
                render_h = fh.max(1);
            }
            if req.rts.is_empty() {
                self.ensure_dummy_color_at_least(render_w, render_h)?;
            }
            if req.zeta.is_none() {
                self.ensure_dummy_depth_at_least(render_w, render_h)?;
            }
            let target_formats = if req.rts.is_empty() {
                let t0 = self.targets.first().ok_or_else(finished_err)?;
                vec![(t0.rt_format, t0.supports_blend)]
            } else {
                let mut fmts = Vec::with_capacity(req.rts.len());
                for rt in &req.rts {
                    let supports_blend = self.cached_rt_format_supports_blend(rt.rt_format)?;
                    fmts.push((rt.rt_format, supports_blend));
                }
                fmts
            };
            let (depth_format, emulated_d24) = if let Some(ref z) = req.zeta {
                let (_, emu) = resolve_host_depth_vk_format(
                    z.depth_format,
                    self.device_limits.d24_unorm_s8_supported,
                    self.device_limits.d32_sfloat_s8_supported,
                )?;
                (z.depth_format, emu)
            } else {
                let d = self.depth_target.as_ref().ok_or_else(finished_err)?;
                (d.format, d.emulated_d24_via_d32)
            };
            let mut blend_states =
                Vec::with_capacity(req.extra_blend_states.len().saturating_add(1));
            blend_states.push(req.desc.blend_state);
            blend_states.extend_from_slice(req.extra_blend_states);
            let p = self.get_or_compile_pipeline_for_formats(
                &target_formats,
                depth_format,
                emulated_d24,
                req.desc.vs_bytecode,
                req.tessellation,
                req.desc.gs_bytecode,
                req.desc.fs_bytecode,
                req.desc.topology,
                req.desc.vertex_layout,
                req.desc.depth_state,
                req.desc.stencil_state,
                &blend_states,
                req.desc.rasterizer_state,
            )?;
            let eff_vp = effective_vk_viewport_for_depth_clamp(
                vk_vp,
                emulated_d24,
                req.desc.rasterizer_state.depth_clamp_enable,
            );
            (Some(p), eff_vp)
        };

        if let Some(ref p) = pipe
            && p.uses_bindless_heap()
        {
            self.sync_bindless_heap(req.heap.as_ref())?;
        }
        let desc_set = if let Some(ref p) = pipe {
            let max_ubo_range = self.device_limits.max_uniform_buffer_range;
            let min_ssbo_align = u64::from(self.device_limits.effective_ssbo_offset_align());
            let reusable_pool = self.reusable_desc_pool;
            let ctx = self.context.as_ref().ok_or_else(finished_err)?;
            let (_, dev) = dev_handles(ctx)?;
            let ring = ensure_upload_ring(&mut self.upload_ring, ctx)?;
            upload_transient_vertex_buffers(
                ctx,
                req.desc.vertex_layout,
                req.desc.vertex_buffers,
                host_flags,
                ring,
                transient,
            )?;
            if let Some(ib_bytes) = prepared_ib {
                let (buf, offset) = alloc_transient_buffer(
                    ctx,
                    ring,
                    ib_bytes,
                    VERTEX_INDEX_RING_ALIGN,
                    BufUse::INDEX_BUFFER,
                    host_flags,
                    transient,
                )?;
                transient.ib = Some((buf, offset));
            }
            prepare_descriptors(
                ctx,
                dev,
                p,
                req.desc.cbufs,
                req.ssbos,
                req.shared_ssbos,
                req.storage_images,
                &self.bound_textures,
                max_ubo_range,
                min_ssbo_align,
                ring,
                reusable_pool,
                transient,
                &mut self.resident_ssbos,
            )?
        } else {
            None
        };

        let cb = self.acquire_batched_command_buffer()?;
        {
            let ctx = self.context.as_ref().ok_or_else(finished_err)?;
            let (_, dev) = dev_handles(ctx)?;

            // 1. Upload initial RT & ZETA pixels for misses.
            for (key, buf, w, h) in rt_upload_bufs.iter().flatten() {
                let entry = self
                    .resident_surfaces
                    .get_mut(key)
                    .ok_or_else(finished_err)?;
                cmd_resident_surface_barrier(
                    dev,
                    cb,
                    entry.image,
                    vk::ImageAspectFlags::COLOR,
                    entry.current_layout,
                    Lay::TRANSFER_DST_OPTIMAL,
                );
                let copy = [vk::BufferImageCopy::default()
                    .image_subresource(COLOR_LAYERS)
                    .image_extent(vk::Extent3D {
                        width: *w,
                        height: *h,
                        depth: 1,
                    })];
                // SAFETY: `buf` holds full image bytes and `entry.image` is `TRANSFER_DST_OPTIMAL`.
                unsafe {
                    dev.cmd_copy_buffer_to_image(
                        cb,
                        *buf,
                        entry.image,
                        Lay::TRANSFER_DST_OPTIMAL,
                        &copy,
                    );
                }
                entry.current_layout = Lay::TRANSFER_DST_OPTIMAL;
            }
            if let Some((ref key, d_buf, s_buf, w, h)) = zeta_upload_bufs {
                let entry = self
                    .resident_surfaces
                    .get_mut(key)
                    .ok_or_else(finished_err)?;
                let aspect = if entry.base_format == vk::Format::D32_SFLOAT {
                    vk::ImageAspectFlags::DEPTH
                } else {
                    vk::ImageAspectFlags::DEPTH.bitor(vk::ImageAspectFlags::STENCIL)
                };
                cmd_resident_surface_barrier(
                    dev,
                    cb,
                    entry.image,
                    aspect,
                    entry.current_layout,
                    Lay::TRANSFER_DST_OPTIMAL,
                );
                if let Some(buf) = d_buf {
                    let copy = [vk::BufferImageCopy::default()
                        .image_subresource(DEPTH_LAYERS)
                        .image_extent(vk::Extent3D {
                            width: w,
                            height: h,
                            depth: 1,
                        })];
                    // SAFETY: `buf` holds depth bytes and `entry.image` is `TRANSFER_DST_OPTIMAL`.
                    unsafe {
                        dev.cmd_copy_buffer_to_image(
                            cb,
                            buf,
                            entry.image,
                            Lay::TRANSFER_DST_OPTIMAL,
                            &copy,
                        );
                    }
                }
                if let Some(buf) = s_buf
                    && aspect.contains(vk::ImageAspectFlags::STENCIL)
                {
                    let copy = [vk::BufferImageCopy::default()
                        .image_subresource(STENCIL_LAYERS)
                        .image_extent(vk::Extent3D {
                            width: w,
                            height: h,
                            depth: 1,
                        })];
                    // SAFETY: `buf` holds stencil bytes and `entry.image` is `TRANSFER_DST_OPTIMAL`.
                    unsafe {
                        dev.cmd_copy_buffer_to_image(
                            cb,
                            buf,
                            entry.image,
                            Lay::TRANSFER_DST_OPTIMAL,
                            &copy,
                        );
                    }
                }
                entry.current_layout = Lay::TRANSFER_DST_OPTIMAL;
            }

            // 2. Upload normal textures.
            Self::record_fused_tex_uploads(dev, cb, &tex_uploads, transient)?;

            // 3. Feedback copies (GPU-to-GPU vkCmdCopyImage) and direct RT-as-texture transitions.
            for (key, fb_img, aspect_all, w, h, target_layout) in &feedback_copies {
                let entry = self
                    .resident_surfaces
                    .get_mut(key)
                    .ok_or_else(finished_err)?;
                cmd_resident_surface_barrier(
                    dev,
                    cb,
                    entry.image,
                    *aspect_all,
                    entry.current_layout,
                    Lay::TRANSFER_SRC_OPTIMAL,
                );
                entry.current_layout = Lay::TRANSFER_SRC_OPTIMAL;
                cmd_resident_surface_barrier(
                    dev,
                    cb,
                    *fb_img,
                    *aspect_all,
                    Lay::UNDEFINED,
                    Lay::TRANSFER_DST_OPTIMAL,
                );
                let sub = vk::ImageSubresourceLayers {
                    aspect_mask: *aspect_all,
                    mip_level: 0,
                    base_array_layer: 0,
                    layer_count: 1,
                };
                let region = [vk::ImageCopy::default()
                    .src_subresource(sub)
                    .dst_subresource(sub)
                    .extent(vk::Extent3D {
                        width: *w,
                        height: *h,
                        depth: 1,
                    })];
                // SAFETY: `entry.image` is `TRANSFER_SRC_OPTIMAL`, `fb_img` is `TRANSFER_DST_OPTIMAL`, matching format/extent.
                unsafe {
                    dev.cmd_copy_image(
                        cb,
                        entry.image,
                        Lay::TRANSFER_SRC_OPTIMAL,
                        *fb_img,
                        Lay::TRANSFER_DST_OPTIMAL,
                        &region,
                    );
                }
                cmd_resident_surface_barrier(
                    dev,
                    cb,
                    *fb_img,
                    *aspect_all,
                    Lay::TRANSFER_DST_OPTIMAL,
                    *target_layout,
                );
            }
            for (key, aspect_all) in &direct_tex_transitions {
                let entry = self
                    .resident_surfaces
                    .get_mut(key)
                    .ok_or_else(finished_err)?;
                let target_layout = if entry.key.is_depth_stencil {
                    Lay::DEPTH_STENCIL_READ_ONLY_OPTIMAL
                } else {
                    Lay::SHADER_READ_ONLY_OPTIMAL
                };
                cmd_resident_surface_barrier(
                    dev,
                    cb,
                    entry.image,
                    *aspect_all,
                    entry.current_layout,
                    target_layout,
                );
                entry.current_layout = target_layout;
            }

            // 4. Transition active RT & ZETA attachments and execute draw pass.
            if let Some(ref p) = pipe {
                let mut color_atts = Vec::with_capacity(req.rts.len());
                let mut render_w = u32::MAX;
                let mut render_h = u32::MAX;
                for rt in &req.rts {
                    render_w = render_w.min(rt.key.width);
                    render_h = render_h.min(rt.key.height);
                    let entry = self
                        .resident_surfaces
                        .get_mut(&rt.key)
                        .ok_or_else(finished_err)?;
                    let view = entry.get_or_create_view(
                        dev,
                        (
                            rt.vk_format,
                            vk::ImageAspectFlags::COLOR,
                            IDENTITY_SWIZZLE,
                            vk::ImageViewType::TYPE_2D,
                        ),
                    )?;
                    cmd_resident_surface_barrier(
                        dev,
                        cb,
                        entry.image,
                        vk::ImageAspectFlags::COLOR,
                        entry.current_layout,
                        Lay::COLOR_ATTACHMENT_OPTIMAL,
                    );
                    entry.current_layout = Lay::COLOR_ATTACHMENT_OPTIMAL;
                    color_atts.push(
                        vk::RenderingAttachmentInfo::default()
                            .image_view(view)
                            .image_layout(Lay::COLOR_ATTACHMENT_OPTIMAL)
                            .load_op(vk::AttachmentLoadOp::LOAD)
                            .store_op(vk::AttachmentStoreOp::STORE),
                    );
                }

                if req.rts.is_empty() {
                    // A depth-only draw: the pipeline still declares one color target, so bind the
                    // session's own, which the draw masks out.
                    let t = self.targets.first_mut().ok_or_else(finished_err)?;
                    cmd_image_barrier(dev, cb, t.image, t.layout, Lay::COLOR_ATTACHMENT_OPTIMAL)?;
                    t.layout = Lay::COLOR_ATTACHMENT_OPTIMAL;
                    color_atts.push(
                        vk::RenderingAttachmentInfo::default()
                            .image_view(t.view)
                            .image_layout(Lay::COLOR_ATTACHMENT_OPTIMAL)
                            .load_op(vk::AttachmentLoadOp::DONT_CARE)
                            .store_op(vk::AttachmentStoreOp::DONT_CARE),
                    );
                }

                let (depth_att_storage, stencil_att_storage) = if let Some(ref z) = req.zeta {
                    render_w = render_w.min(z.key.width);
                    render_h = render_h.min(z.key.height);
                    let entry = self
                        .resident_surfaces
                        .get_mut(&z.key)
                        .ok_or_else(finished_err)?;
                    let aspect = if entry.base_format == vk::Format::D32_SFLOAT {
                        vk::ImageAspectFlags::DEPTH
                    } else {
                        vk::ImageAspectFlags::DEPTH.bitor(vk::ImageAspectFlags::STENCIL)
                    };
                    let view = entry.get_or_create_view(
                        dev,
                        (
                            entry.base_format,
                            aspect,
                            IDENTITY_SWIZZLE,
                            vk::ImageViewType::TYPE_2D,
                        ),
                    )?;
                    cmd_resident_surface_barrier(
                        dev,
                        cb,
                        entry.image,
                        aspect,
                        entry.current_layout,
                        Lay::DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
                    );
                    entry.current_layout = Lay::DEPTH_STENCIL_ATTACHMENT_OPTIMAL;
                    let d_att = Some(
                        vk::RenderingAttachmentInfo::default()
                            .image_view(view)
                            .image_layout(Lay::DEPTH_STENCIL_ATTACHMENT_OPTIMAL)
                            .load_op(vk::AttachmentLoadOp::LOAD)
                            .store_op(vk::AttachmentStoreOp::STORE),
                    );
                    let s_att = if aspect.contains(vk::ImageAspectFlags::STENCIL) {
                        Some(
                            vk::RenderingAttachmentInfo::default()
                                .image_view(view)
                                .image_layout(Lay::DEPTH_STENCIL_ATTACHMENT_OPTIMAL)
                                .load_op(vk::AttachmentLoadOp::LOAD)
                                .store_op(vk::AttachmentStoreOp::STORE),
                        )
                    } else {
                        None
                    };
                    (d_att, s_att)
                } else {
                    let d = self.depth_target.as_mut().ok_or_else(finished_err)?;
                    if d.layout != Lay::DEPTH_STENCIL_ATTACHMENT_OPTIMAL {
                        cmd_depth_barrier_to_attachment(dev, cb, d.image, d.layout);
                        d.layout = Lay::DEPTH_STENCIL_ATTACHMENT_OPTIMAL;
                    }
                    let d_att = Some(
                        vk::RenderingAttachmentInfo::default()
                            .image_view(d.view)
                            .image_layout(Lay::DEPTH_STENCIL_ATTACHMENT_OPTIMAL)
                            .load_op(vk::AttachmentLoadOp::DONT_CARE)
                            .store_op(vk::AttachmentStoreOp::DONT_CARE),
                    );
                    let s_att = Some(
                        vk::RenderingAttachmentInfo::default()
                            .image_view(d.view)
                            .image_layout(Lay::DEPTH_STENCIL_ATTACHMENT_OPTIMAL)
                            .load_op(vk::AttachmentLoadOp::DONT_CARE)
                            .store_op(vk::AttachmentStoreOp::DONT_CARE),
                    );
                    (d_att, s_att)
                };

                if render_w == u32::MAX || render_h == u32::MAX {
                    let (fw, fh) = req.fallback_render_extent;
                    render_w = fw.max(1);
                    render_h = fh.max(1);
                }
                record_storage_images_upload(dev, cb, &transient.storage_images);
                let area = vk::Rect2D::default().extent(vk::Extent2D {
                    width: render_w,
                    height: render_h,
                });
                let mut info = if req.desc.rasterizer_state.rasterizer_discard_enable {
                    vk::RenderingInfo::default()
                        .render_area(area)
                        .layer_count(1)
                } else {
                    let mut ri = vk::RenderingInfo::default()
                        .render_area(area)
                        .layer_count(1)
                        .color_attachments(&color_atts);
                    if let Some(ref d_att) = depth_att_storage {
                        ri = ri.depth_attachment(d_att);
                    }
                    if let Some(ref s_att) = stencil_att_storage {
                        ri = ri.stencil_attachment(s_att);
                    }
                    ri
                };
                let _ = &mut info;
                // SAFETY: `dev` has `dynamicRendering` enabled and all attachment views are in attachment-optimal layout.
                unsafe { dev.cmd_begin_rendering(cb, &info) };
                // SAFETY: `cb` is inside dynamic rendering and `p.pipeline` belongs to `dev`.
                unsafe { dev.cmd_bind_pipeline(cb, vk::PipelineBindPoint::GRAPHICS, p.pipeline) };
                transient.retained_pipelines.push(Arc::clone(p));
                // SAFETY: `cb` is recording and pipeline enables `DynamicState::VIEWPORT`.
                unsafe { dev.cmd_set_viewport(cb, 0, &[eff_vp]) };
                // SAFETY: `cb` is recording and pipeline enables `DynamicState::SCISSOR`.
                unsafe { dev.cmd_set_scissor(cb, 0, &[vk_sc]) };
                // SAFETY: `cb` is recording and pipeline enables `DynamicState::BLEND_CONSTANTS`.
                unsafe { dev.cmd_set_blend_constants(cb, &self.blend_constants) };
                // SAFETY: `cb` is recording and pipeline enables `DynamicState::DEPTH_BIAS`.
                unsafe { dev.cmd_set_depth_bias(cb, depth_bias.0, depth_bias.1, depth_bias.2) };
                if let Some(set) = desc_set {
                    // SAFETY: `set` was allocated from `transient.desc_pool` matching `p.pipeline_layout`.
                    unsafe {
                        dev.cmd_bind_descriptor_sets(
                            cb,
                            vk::PipelineBindPoint::GRAPHICS,
                            p.pipeline_layout,
                            0,
                            &[set],
                            &[],
                        );
                    }
                }
                bind_bindless_heap(dev, cb, p, self.bindless_heap.as_ref());
                for &(binding, buf, offset, size_bytes) in &transient.vbs {
                    // SAFETY: `buf` belongs to `dev` and covers `size_bytes` at `offset` for `binding`.
                    unsafe {
                        dev.cmd_bind_vertex_buffers2(
                            cb,
                            binding,
                            &[buf],
                            &[offset],
                            Some(&[size_bytes]),
                            None,
                        );
                    }
                }
                record_draw_invocation(dev, cb, req.kind, transient)?;
                // SAFETY: Dynamic rendering pass was opened immediately above.
                unsafe { dev.cmd_end_rendering(cb) };
                cmd_ssbo_write_barrier_if_needed(dev, cb, &transient.ssbos);
                record_storage_images_readback(dev, cb, &transient.storage_images);
            }
        }
        let pending_textures = std::mem::take(&mut transient.pending_textures);
        for (key, img) in pending_textures {
            self.insert_resident_texture(key, img, &mut transient.retired_textures);
        }
        for rt in &req.rts {
            self.apply_coherence_with_rollback(&rt.key, rt.region_write_epoch, &rt.page_stamps);
        }
        if let Some(ref z) = req.zeta {
            self.apply_coherence_with_rollback(&z.key, z.region_write_epoch, &z.page_stamps);
        }

        let has_writable_resources = transient.ssbos.iter().any(|(_, w, ..)| *w)
            || transient.storage_images.iter().any(|s| s.writable);
        let can_defer =
            self.can_defer_current_op(force_flush, has_writable_resources, transient.desc_pool);
        if !can_defer {
            self.flush_pending_batch()?;
        }
        let taken = std::mem::replace(transient, DrawTransient::empty());
        let (ssbo_readbacks, storage_image_readbacks) = if can_defer {
            self.pending_transient.merge_from(taken);
            self.pending_ops = self.pending_ops.saturating_add(1);
            (Vec::new(), Vec::new())
        } else {
            let submit_res = if let Some(cb) = self.pending_cb.take() {
                self.resident_batch_flushes = self.resident_batch_flushes.saturating_add(1);
                self.submit_and_wait(cb)
            } else {
                Ok(())
            };
            if submit_res.is_ok() {
                self.pending_coherence_commits.clear();
            } else {
                self.rollback_pending_coherence();
            }
            let readbacks = submit_res.and_then(|()| {
                if zero_draw {
                    Ok((Vec::new(), Vec::new()))
                } else {
                    self.readback_writable_ssbos(&taken.ssbos)
                        .and_then(|ssbos| {
                            self.readback_writable_storage_images(&taken.storage_images)
                                .map(|imgs| (ssbos, imgs))
                        })
                }
            });
            let prev = std::mem::replace(&mut self.pending_transient, DrawTransient::empty());
            if let Some(ctx) = self.context.as_ref() {
                prev.destroy(ctx);
                taken.destroy(ctx);
            }
            self.reset_transient_draw_pools();
            self.pending_ops = 0;
            readbacks?
        };
        let mut any_newly_dirty = false;
        let mut rt_ids = Vec::with_capacity(req.rts.len());
        if !zero_draw && !req.desc.rasterizer_state.rasterizer_discard_enable {
            for rt in &req.rts {
                let entry = self
                    .resident_surfaces
                    .get_mut(&rt.key)
                    .ok_or_else(finished_err)?;
                let newly_dirty = !entry.dirty_on_gpu;
                entry.dirty_on_gpu = true;
                entry.producer_gen = entry.producer_gen.saturating_add(1);
                any_newly_dirty |= newly_dirty;
                rt_ids.push((entry.image_id, entry.producer_gen, newly_dirty));
            }
        }

        let zeta_id = if let Some(ref z) = req.zeta
            && !zero_draw
            && !req.desc.rasterizer_state.rasterizer_discard_enable
            && (req.desc.depth_state.write_enable || req.desc.stencil_state.enable)
        {
            let entry = self
                .resident_surfaces
                .get_mut(&z.key)
                .ok_or_else(finished_err)?;
            let newly_dirty = !entry.dirty_on_gpu;
            entry.dirty_on_gpu = true;
            entry.producer_gen = entry.producer_gen.saturating_add(1);
            any_newly_dirty |= newly_dirty;
            Some((entry.image_id, entry.producer_gen, newly_dirty))
        } else {
            None
        };
        if any_newly_dirty {
            self.resident_surfaces.mark_snapshot_changed();
        }

        Ok(ResidentDrawOutput {
            rt_ids,
            zeta_id,
            ssbo_readbacks,
            storage_image_readbacks,
        })
    }

    #[expect(
        clippy::too_many_lines,
        reason = "records GPU-to-GPU vkCmdBlitImage over resident Color RT surfaces with self-overlap guard"
    )]
    pub(crate) fn resident_blit_2d(
        &mut self,
        req: &ResidentBlit2dReq<'_>,
        force_flush: bool,
    ) -> Res<Option<ResidentBlit2dResult>> {
        if req.src_key != req.dst_key
            && crate::resident_surfaces::ranges_overlap(
                &req.src_key.phys_ranges,
                &req.dst_key.phys_ranges,
            )
        {
            return Ok(None);
        }
        let src_resident = self
            .resident_surfaces
            .get(&req.src_key)
            .map(|e| e.base_format);
        let dst_resident = self
            .resident_surfaces
            .get(&req.dst_key)
            .map(|e| e.base_format);
        let mismatch = src_resident.is_some_and(|f| f != req.src_vk_format)
            || dst_resident.is_some_and(|f| f != req.dst_vk_format);
        let raw_copy = mismatch
            && resident_blit_is_raw_alias_copy(
                &req.src_offsets,
                &req.dst_offsets,
                [
                    (req.src_vk_format, src_resident),
                    (req.dst_vk_format, dst_resident),
                ],
            );
        let self_overlap = ranges_overlap(&req.src_key.phys_ranges, &req.dst_key.phys_ranges);
        if mismatch && (!raw_copy || self_overlap) {
            return Ok(None);
        }
        // A raw copy keeps each resident image in the format it was created with.
        let src_format = src_resident.unwrap_or(req.src_vk_format);
        let dst_format = dst_resident.unwrap_or(req.dst_vk_format);
        let host_flags = Mpf::HOST_VISIBLE.bitor(Mpf::HOST_COHERENT);
        let mut transient = DrawTransient::empty();
        let protected_keys = [req.src_key.clone(), req.dst_key.clone()];

        self.ensure_resident_color_entry(
            &req.src_key,
            src_format,
            req.src_packing_meta.clone(),
            req.initial_src.is_some(),
            &protected_keys,
        )?;
        self.ensure_resident_color_entry(
            &req.dst_key,
            dst_format,
            req.dst_packing_meta.clone(),
            req.initial_dst.is_some(),
            &protected_keys,
        )?;

        let src_upload_buf = if let Some(pixels) = req.initial_src {
            let ctx = self.context.as_ref().ok_or_else(finished_err)?;
            let len = u64::try_from(pixels.len())
                .map_err(|_| E::RecorderStateViolation("fermi2d_upload_size_mismatch"))?;
            let buf = VkBufferEntry::create(ctx, len, BufUse::TRANSFER_SRC, host_flags, false)?;
            buf.write_host(ctx, pixels)?;
            let vk_buf = buf.buffer;
            transient.owned_buffers.push(buf);
            Some(vk_buf)
        } else {
            None
        };

        let dst_upload_buf = if let Some(pixels) = req.initial_dst {
            let ctx = self.context.as_ref().ok_or_else(finished_err)?;
            let len = u64::try_from(pixels.len())
                .map_err(|_| E::RecorderStateViolation("fermi2d_upload_size_mismatch"))?;
            let buf = VkBufferEntry::create(ctx, len, BufUse::TRANSFER_SRC, host_flags, false)?;
            buf.write_host(ctx, pixels)?;
            let vk_buf = buf.buffer;
            transient.owned_buffers.push(buf);
            Some(vk_buf)
        } else {
            None
        };

        let overlap_copy_img = if self_overlap {
            let ctx = self.context.as_ref().ok_or_else(finished_err)?;
            let compat = compatible_formats_for(req.src_vk_format);
            let (img, mem) = create_2d_image_mutable_with_formats(
                ctx,
                req.src_key.width,
                req.src_key.height,
                req.src_vk_format,
                compat,
                vk::SampleCountFlags::TYPE_1,
                vk::ImageUsageFlags::TRANSFER_DST.bitor(vk::ImageUsageFlags::TRANSFER_SRC),
            )?;
            transient
                .feedback_images
                .push((img, mem, vk::ImageView::null()));
            Some(img)
        } else {
            None
        };

        let cb = self.acquire_batched_command_buffer()?;
        let rec_res = (|| -> Res<()> {
            let ctx = self.context.as_ref().ok_or_else(finished_err)?;
            let (_, dev) = dev_handles(ctx)?;

            if let Some(buf) = src_upload_buf {
                let entry = self
                    .resident_surfaces
                    .get_mut(&req.src_key)
                    .ok_or_else(finished_err)?;
                cmd_resident_surface_barrier(
                    dev,
                    cb,
                    entry.image,
                    vk::ImageAspectFlags::COLOR,
                    entry.current_layout,
                    Lay::TRANSFER_DST_OPTIMAL,
                );
                let copy = [vk::BufferImageCopy::default()
                    .image_subresource(COLOR_LAYERS)
                    .image_extent(vk::Extent3D {
                        width: req.src_key.width,
                        height: req.src_key.height,
                        depth: 1,
                    })];
                // SAFETY: `buf` holds source bytes and `entry.image` is `TRANSFER_DST_OPTIMAL`.
                unsafe {
                    dev.cmd_copy_buffer_to_image(
                        cb,
                        buf,
                        entry.image,
                        Lay::TRANSFER_DST_OPTIMAL,
                        &copy,
                    );
                }
                entry.current_layout = Lay::TRANSFER_DST_OPTIMAL;
            }
            if let Some(buf) = dst_upload_buf {
                let entry = self
                    .resident_surfaces
                    .get_mut(&req.dst_key)
                    .ok_or_else(finished_err)?;
                cmd_resident_surface_barrier(
                    dev,
                    cb,
                    entry.image,
                    vk::ImageAspectFlags::COLOR,
                    entry.current_layout,
                    Lay::TRANSFER_DST_OPTIMAL,
                );
                let copy = [vk::BufferImageCopy::default()
                    .image_subresource(COLOR_LAYERS)
                    .image_extent(vk::Extent3D {
                        width: req.dst_key.width,
                        height: req.dst_key.height,
                        depth: 1,
                    })];
                // SAFETY: `buf` holds destination bytes and `entry.image` is `TRANSFER_DST_OPTIMAL`.
                unsafe {
                    dev.cmd_copy_buffer_to_image(
                        cb,
                        buf,
                        entry.image,
                        Lay::TRANSFER_DST_OPTIMAL,
                        &copy,
                    );
                }
                entry.current_layout = Lay::TRANSFER_DST_OPTIMAL;
            }

            let blit_src = if let Some(copy_img) = overlap_copy_img {
                let src_entry = self
                    .resident_surfaces
                    .get_mut(&req.src_key)
                    .ok_or_else(finished_err)?;
                cmd_resident_surface_barrier(
                    dev,
                    cb,
                    src_entry.image,
                    vk::ImageAspectFlags::COLOR,
                    src_entry.current_layout,
                    Lay::TRANSFER_SRC_OPTIMAL,
                );
                src_entry.current_layout = Lay::TRANSFER_SRC_OPTIMAL;
                cmd_resident_surface_barrier(
                    dev,
                    cb,
                    copy_img,
                    vk::ImageAspectFlags::COLOR,
                    Lay::UNDEFINED,
                    Lay::TRANSFER_DST_OPTIMAL,
                );
                let region = [vk::ImageCopy::default()
                    .src_subresource(COLOR_LAYERS)
                    .dst_subresource(COLOR_LAYERS)
                    .extent(vk::Extent3D {
                        width: req.src_key.width,
                        height: req.src_key.height,
                        depth: 1,
                    })];
                // SAFETY: `src_entry.image` is `TRANSFER_SRC_OPTIMAL` and `copy_img` is `TRANSFER_DST_OPTIMAL`.
                unsafe {
                    dev.cmd_copy_image(
                        cb,
                        src_entry.image,
                        Lay::TRANSFER_SRC_OPTIMAL,
                        copy_img,
                        Lay::TRANSFER_DST_OPTIMAL,
                        &region,
                    );
                }
                cmd_resident_surface_barrier(
                    dev,
                    cb,
                    copy_img,
                    vk::ImageAspectFlags::COLOR,
                    Lay::TRANSFER_DST_OPTIMAL,
                    Lay::TRANSFER_SRC_OPTIMAL,
                );
                copy_img
            } else {
                let src_entry = self
                    .resident_surfaces
                    .get_mut(&req.src_key)
                    .ok_or_else(finished_err)?;
                cmd_resident_surface_barrier(
                    dev,
                    cb,
                    src_entry.image,
                    vk::ImageAspectFlags::COLOR,
                    src_entry.current_layout,
                    Lay::TRANSFER_SRC_OPTIMAL,
                );
                src_entry.current_layout = Lay::TRANSFER_SRC_OPTIMAL;
                src_entry.image
            };

            let dst_entry = self
                .resident_surfaces
                .get_mut(&req.dst_key)
                .ok_or_else(finished_err)?;
            cmd_resident_surface_barrier(
                dev,
                cb,
                dst_entry.image,
                vk::ImageAspectFlags::COLOR,
                dst_entry.current_layout,
                Lay::TRANSFER_DST_OPTIMAL,
            );
            dst_entry.current_layout = Lay::TRANSFER_DST_OPTIMAL;

            if raw_copy {
                let [s0, s1] = req.src_offsets;
                let region = [vk::ImageCopy::default()
                    .src_subresource(COLOR_LAYERS)
                    .src_offset(s0)
                    .dst_subresource(COLOR_LAYERS)
                    .dst_offset(req.dst_offsets[0])
                    .extent(vk::Extent3D {
                        width: s1.x.abs_diff(s0.x),
                        height: s1.y.abs_diff(s0.y),
                        depth: 1,
                    })];
                // SAFETY: `blit_src` is `TRANSFER_SRC_OPTIMAL`, `dst_entry.image` is
                // `TRANSFER_DST_OPTIMAL`, both formats share one texel size (sRGB/UNORM aliases)
                // and the region lies inside both images (same extent as the checked blit).
                unsafe {
                    dev.cmd_copy_image(
                        cb,
                        blit_src,
                        Lay::TRANSFER_SRC_OPTIMAL,
                        dst_entry.image,
                        Lay::TRANSFER_DST_OPTIMAL,
                        &region,
                    );
                }
                return Ok(());
            }
            let blit_region = [vk::ImageBlit::default()
                .src_subresource(COLOR_LAYERS)
                .src_offsets(req.src_offsets)
                .dst_subresource(COLOR_LAYERS)
                .dst_offsets(req.dst_offsets)];
            // SAFETY: `blit_src` is `TRANSFER_SRC_OPTIMAL` and `dst_entry.image` is `TRANSFER_DST_OPTIMAL`.
            unsafe {
                dev.cmd_blit_image(
                    cb,
                    blit_src,
                    Lay::TRANSFER_SRC_OPTIMAL,
                    dst_entry.image,
                    Lay::TRANSFER_DST_OPTIMAL,
                    &blit_region,
                    req.filter,
                );
            }
            Ok(())
        })();

        if let Err(e) = rec_res {
            let _ = self.flush_pending_batch();
            if let Some(ctx) = self.context.as_ref() {
                transient.destroy(ctx);
            }
            return Err(e);
        }

        self.apply_coherence_with_rollback(
            &req.src_key,
            req.src_region_write_epoch,
            &req.src_page_stamps,
        );
        self.apply_coherence_with_rollback(
            &req.dst_key,
            req.dst_region_write_epoch,
            &req.dst_page_stamps,
        );

        let can_defer = self.can_defer_current_op(force_flush, false, vk::DescriptorPool::null());
        self.pending_transient.merge_from(transient);
        self.pending_ops = self.pending_ops.saturating_add(1);
        if !can_defer {
            self.flush_pending_batch()?;
        }

        let dst_entry = self
            .resident_surfaces
            .get_mut(&req.dst_key)
            .ok_or_else(finished_err)?;
        let newly_dirty = !dst_entry.dirty_on_gpu;
        dst_entry.dirty_on_gpu = true;
        dst_entry.producer_gen = dst_entry.producer_gen.saturating_add(1);
        let (image_id, producer_gen) = (dst_entry.image_id, dst_entry.producer_gen);
        if newly_dirty {
            self.resident_surfaces.mark_snapshot_changed();
        }
        let dirty_count = self.resident_surfaces.dirty_count();
        Ok(Some((image_id, producer_gen, newly_dirty, dirty_count)))
    }

    #[expect(
        clippy::too_many_lines,
        reason = "reads back color or depth+stencil resident surface via HOST_CACHED staging"
    )]
    pub(crate) fn readback_resident_surface_by_key(
        &mut self,
        key: &ResidentSurfaceKey,
    ) -> Res<Option<ResidentSurfaceReadbackBytes>> {
        let Some((image, old_layout, base_format, packing_meta, width, height, bpp)) =
            self.resident_surfaces.get(key).map(|e| {
                (
                    e.image,
                    e.current_layout,
                    e.base_format,
                    e.packing_meta.clone(),
                    e.key.width,
                    e.key.height,
                    e.key.bpp_bytes,
                )
            })
        else {
            return Ok(None);
        };

        let (primary, stencil) = if key.is_depth_stencil {
            let has_stencil = base_format != vk::Format::D32_SFLOAT;
            let aspect = if has_stencil {
                vk::ImageAspectFlags::DEPTH.bitor(vk::ImageAspectFlags::STENCIL)
            } else {
                vk::ImageAspectFlags::DEPTH
            };
            let d_u64 = u64::from(width)
                .checked_mul(u64::from(height))
                .and_then(|px| px.checked_mul(4))
                .ok_or_else(|| E::ReadbackError(String::from("depth_readback_size_overflow")))?;
            let d_usize = usize::try_from(d_u64)
                .map_err(|_| E::ReadbackError(String::from("depth_readback_size_overflow")))?;
            let d_staging = {
                let ctx = self.context.as_ref().ok_or_else(finished_err)?;
                VkBufferEntry::create_readback(ctx, d_u64, BufUse::TRANSFER_DST)?
            };
            let s_u64 = u64::from(width).saturating_mul(u64::from(height));
            let s_usize = usize::try_from(s_u64).unwrap_or(0);
            let s_staging = if has_stencil {
                let ctx = self.context.as_ref().ok_or_else(finished_err)?;
                Some(VkBufferEntry::create_readback(
                    ctx,
                    s_u64,
                    BufUse::TRANSFER_DST,
                )?)
            } else {
                None
            };
            let cb = self.begin_command_buffer()?;
            let copy_res = (|| -> Res<()> {
                let ctx = self.context.as_ref().ok_or_else(finished_err)?;
                let (_, dev) = dev_handles(ctx)?;
                cmd_resident_surface_barrier(
                    dev,
                    cb,
                    image,
                    aspect,
                    old_layout,
                    Lay::TRANSFER_SRC_OPTIMAL,
                );
                let d_copy = [vk::BufferImageCopy::default()
                    .image_subresource(DEPTH_LAYERS)
                    .image_extent(vk::Extent3D {
                        width,
                        height,
                        depth: 1,
                    })];
                // SAFETY: `image` is in `TRANSFER_SRC_OPTIMAL` and `d_staging` fits `d_u64`.
                unsafe {
                    dev.cmd_copy_image_to_buffer(
                        cb,
                        image,
                        Lay::TRANSFER_SRC_OPTIMAL,
                        d_staging.buffer,
                        &d_copy,
                    );
                }
                let mut post_bars = vec![make_readback_host_barrier(d_staging.buffer, d_u64)];
                if let Some(ref ss) = s_staging {
                    let s_copy = [vk::BufferImageCopy::default()
                        .image_subresource(STENCIL_LAYERS)
                        .image_extent(vk::Extent3D {
                            width,
                            height,
                            depth: 1,
                        })];
                    // SAFETY: `image` is in `TRANSFER_SRC_OPTIMAL` and `ss` fits `s_u64`.
                    unsafe {
                        dev.cmd_copy_image_to_buffer(
                            cb,
                            image,
                            Lay::TRANSFER_SRC_OPTIMAL,
                            ss.buffer,
                            &s_copy,
                        );
                    }
                    post_bars.push(make_readback_host_barrier(ss.buffer, s_u64));
                }
                // SAFETY: Makes transfer writes visible to host read.
                unsafe {
                    dev.cmd_pipeline_barrier(
                        cb,
                        Stg::TRANSFER,
                        Stg::HOST,
                        vk::DependencyFlags::empty(),
                        &[],
                        &post_bars,
                        &[],
                    );
                }
                Ok(())
            })();
            let read_res = match copy_res.and_then(|()| self.submit_and_wait(cb)) {
                Ok(()) => {
                    if let Some(entry) = self.resident_surfaces.get_mut(key) {
                        entry.current_layout = Lay::TRANSFER_SRC_OPTIMAL;
                    }
                    let ctx = self.context.as_ref().ok_or_else(finished_err)?;
                    let mut depth_bytes = d_staging.read_host(ctx, d_usize)?;
                    if let ResidentSurfacePackingMeta::DepthStencil { zeta } = packing_meta
                        && let Some(zfmt) = MaxwellZetaFormat::from_raw(zeta.format)
                        && matches!(
                            zfmt,
                            MaxwellZetaFormat::Z24UnormS8Uint
                                | MaxwellZetaFormat::S8Z24Unorm
                                | MaxwellZetaFormat::X8Z24Unorm
                                | MaxwellZetaFormat::V8Z24Unorm
                        )
                    {
                        if base_format == vk::Format::D32_SFLOAT_S8_UINT {
                            decode_f32_le_to_u24_le(&mut depth_bytes);
                        } else {
                            for chunk in depth_bytes.as_chunks_mut::<4>().0 {
                                if let Some(alpha) = chunk.get_mut(3) {
                                    *alpha = 0;
                                }
                            }
                        }
                    }
                    let stencil_bytes = match s_staging {
                        Some(ref ss) => Some(ss.read_host(ctx, s_usize)?),
                        None => None,
                    };
                    Ok((depth_bytes, stencil_bytes))
                }
                Err(e) => Err(e),
            };
            if let Some(ctx) = self.context.as_ref() {
                d_staging.destroy(ctx);
                if let Some(ss) = s_staging {
                    ss.destroy(ctx);
                }
            }
            read_res?
        } else {
            let rb_u64 = u64::from(width)
                .checked_mul(u64::from(height))
                .and_then(|px| px.checked_mul(u64::from(bpp)))
                .ok_or_else(|| E::ReadbackError(String::from("readback_size_overflow")))?;
            let rb_usize = usize::try_from(rb_u64)
                .map_err(|_| E::ReadbackError(String::from("readback_size_overflow")))?;
            let staging = {
                let ctx = self.context.as_ref().ok_or_else(finished_err)?;
                VkBufferEntry::create_readback(ctx, rb_u64, BufUse::TRANSFER_DST)?
            };
            let cb = self.begin_command_buffer()?;
            let copy_res = (|| -> Res<()> {
                let ctx = self.context.as_ref().ok_or_else(finished_err)?;
                let (_, dev) = dev_handles(ctx)?;
                cmd_resident_surface_barrier(
                    dev,
                    cb,
                    image,
                    vk::ImageAspectFlags::COLOR,
                    old_layout,
                    Lay::TRANSFER_SRC_OPTIMAL,
                );
                let copy = [vk::BufferImageCopy::default()
                    .image_subresource(COLOR_LAYERS)
                    .image_extent(vk::Extent3D {
                        width,
                        height,
                        depth: 1,
                    })];
                // SAFETY: `image` is in `TRANSFER_SRC_OPTIMAL` and `staging` fits `rb_u64`.
                unsafe {
                    dev.cmd_copy_image_to_buffer(
                        cb,
                        image,
                        Lay::TRANSFER_SRC_OPTIMAL,
                        staging.buffer,
                        &copy,
                    );
                }
                let post_bar = [make_readback_host_barrier(staging.buffer, rb_u64)];
                // SAFETY: Makes transfer write visible to host read.
                unsafe {
                    dev.cmd_pipeline_barrier(
                        cb,
                        Stg::TRANSFER,
                        Stg::HOST,
                        vk::DependencyFlags::empty(),
                        &[],
                        &post_bar,
                        &[],
                    );
                }
                Ok(())
            })();
            let read_res = match copy_res.and_then(|()| self.submit_and_wait(cb)) {
                Ok(()) => {
                    if let Some(entry) = self.resident_surfaces.get_mut(key) {
                        entry.current_layout = Lay::TRANSFER_SRC_OPTIMAL;
                    }
                    let ctx = self.context.as_ref().ok_or_else(finished_err)?;
                    staging.read_host(ctx, rb_usize)
                }
                Err(e) => Err(e),
            };
            if let Some(ctx) = self.context.as_ref() {
                staging.destroy(ctx);
            }
            (read_res?, None)
        };
        Ok(Some((primary, stencil)))
    }

    pub(crate) fn readback_dirty_resident_surfaces(
        &mut self,
        phys_ranges: Option<&[(u64, u64)]>,
    ) -> Res<Vec<DirtySurfaceReadback>> {
        let keys = self.resident_surfaces.find_dirty_keys(phys_ranges);
        let mut out = Vec::with_capacity(keys.len());
        for key in keys {
            let Some((image_id, producer_gen, packing_meta)) = self
                .resident_surfaces
                .get(&key)
                .map(|e| (e.image_id, e.producer_gen, e.packing_meta.clone()))
            else {
                continue;
            };
            if let Some((color_or_depth_bytes, stencil_bytes)) =
                self.readback_resident_surface_by_key(&key)?
            {
                out.push(DirtySurfaceReadback {
                    key,
                    image_id,
                    producer_gen,
                    packing_meta,
                    color_or_depth_bytes,
                    stencil_bytes,
                });
            }
        }
        Ok(out)
    }

    fn destroy_child_handles(&mut self) -> WaitOutcome {
        let _ = self.flush_pending_batch();
        // Strictly join all background compile workers BEFORE touching any Vulkan handles.
        self.pool.shutdown_workers();
        let Some(ctx) = self.context.as_ref() else {
            return WaitOutcome::Completed;
        };
        let leftover_transient =
            std::mem::replace(&mut self.pending_transient, DrawTransient::empty());
        leftover_transient.destroy(ctx);
        let Ok((_, dev)) = dev_handles(ctx) else {
            return WaitOutcome::Completed;
        };
        // SAFETY: Single-owner shutdown drain before destroying cached pipelines, cache, and target.
        let outcome = classify_wait_result("vkDeviceWaitIdle", unsafe { dev.device_wait_idle() });
        if matches!(outcome, WaitOutcome::StillInFlight(_)) {
            return outcome;
        }
        if let Some(mut sc) = self.swapchain.take()
            && let Err(err) = sc.teardown_handles_after_device_idle(ctx)
        {
            return WaitOutcome::StillInFlight(err);
        }
        self.pool.destroy_cached_pipelines(dev);
        if self.reusable_desc_pool != vk::DescriptorPool::null() {
            let desc_pool =
                std::mem::replace(&mut self.reusable_desc_pool, vk::DescriptorPool::null());
            // SAFETY: Device is idle and all command buffers referencing `desc_pool` have completed.
            unsafe { dev.destroy_descriptor_pool(desc_pool, None) };
        }
        if let Some(ring) = self.upload_ring.take() {
            ring.destroy(ctx);
        }
        if self.vk_pipeline_cache != vk::PipelineCache::null() {
            let cache = std::mem::replace(&mut self.vk_pipeline_cache, vk::PipelineCache::null());
            // SAFETY: Device is idle, all workers are joined, and all pipelines are destroyed.
            unsafe { dev.destroy_pipeline_cache(cache, None) };
        }
        self.bound_textures.clear();
        if let Some(heap) = self.bindless_heap.take() {
            heap.destroy(dev);
        }
        for tex in std::mem::take(&mut self.heap_null_textures) {
            tex.destroy(dev);
        }
        if self.heap_null_sampler != vk::Sampler::null() {
            // SAFETY: Device is idle and the heap that referenced the sampler is destroyed.
            unsafe { dev.destroy_sampler(self.heap_null_sampler, None) };
            self.heap_null_sampler = vk::Sampler::null();
        }
        self.heap_sampler_pins.clear();
        for (_, entry) in std::mem::take(&mut self.resident_textures) {
            entry.image.destroy(dev);
        }
        self.resident_ssbos.destroy(ctx);
        self.resident_texture_bytes = 0;
        self.resident_surfaces.destroy(dev);
        for (_, entry) in std::mem::take(&mut self.sampler_cache) {
            // SAFETY: Device is idle and all command buffers referencing `sampler` have completed.
            unsafe { dev.destroy_sampler(entry.sampler, None) };
        }
        for slot in self
            .rt_upload_staging
            .drain(..)
            .chain(self.rt_readback_staging.drain(..))
            .flatten()
        {
            slot.destroy(ctx);
        }
        if let Some(buf) = self.depth_upload_staging.take() {
            buf.destroy(ctx);
        }
        if let Some(buf) = self.depth_readback_staging.take() {
            buf.destroy(ctx);
        }
        if let Some(buf) = self.stencil_upload_staging.take() {
            buf.destroy(ctx);
        }
        if let Some(buf) = self.stencil_readback_staging.take() {
            buf.destroy(ctx);
        }
        if let Some(depth) = self.depth_target.take() {
            depth.destroy(dev);
        }
        for target in std::mem::take(&mut self.targets) {
            target.destroy(dev);
        }
        outcome
    }

    /// Destroys all Maxwell 3D handles, closes `VkHeadlessContext`, and fails closed on validation errors/leaks.
    pub fn finish(mut self) -> Res<ValidationReport> {
        let outcome = self.destroy_child_handles();
        let mut ctx = self.context.take().ok_or_else(finished_err)?;
        match outcome {
            WaitOutcome::Completed => {
                ctx.destroy_handles_after_idle();
                ctx.finish()
            }
            WaitOutcome::DeviceLost => {
                ctx.destroy_handles_after_idle();
                Err(vk_err("vkDeviceWaitIdle", vk::Result::ERROR_DEVICE_LOST))
            }
            WaitOutcome::StillInFlight(err) => {
                ctx.abandon_in_flight();
                Err(err)
            }
        }
    }
}

impl fmt::Debug for Maxwell3dVkSession {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Maxwell3dVkSession")
            .field("active", &self.context.is_some())
            .field("cache_hits", &self.pipeline_cache_hits())
            .field("cache_misses", &self.pipeline_cache_misses())
            .field("cache_len", &self.pipeline_cache_len())
            .field(
                "depth_vk_format",
                &self.depth_target.as_ref().map(|d| d.vk_format),
            )
            .field("d24_emulated_via_d32", &self.is_d24_emulated_via_d32())
            .finish_non_exhaustive()
    }
}

impl Drop for Maxwell3dVkSession {
    fn drop(&mut self) {
        let outcome = self.destroy_child_handles();
        if let Some(ctx) = self.context.as_mut() {
            match outcome {
                WaitOutcome::Completed | WaitOutcome::DeviceLost => {
                    ctx.destroy_handles_after_idle();
                }
                WaitOutcome::StillInFlight(_) => ctx.abandon_in_flight(),
            }
        }
    }
}

/// Whether a resident 2D blit whose resident images hold other formats of the same bit layout
/// (sRGB/UNORM aliases) can run as a raw image copy. The 2D engine moves the bytes of a 1:1,
/// unmirrored copy unchanged; a Vulkan blit would decode and re-encode sRGB instead.
pub(crate) fn resident_blit_is_raw_alias_copy(
    src_offsets: &[vk::Offset3D; 2],
    dst_offsets: &[vk::Offset3D; 2],
    formats: [(vk::Format, Option<vk::Format>); 2],
) -> bool {
    let [s0, s1] = src_offsets;
    let [d0, d1] = dst_offsets;
    let forward = s1.x > s0.x && s1.y > s0.y && d1.x > d0.x && d1.y > d0.y;
    let same_extent =
        s1.x.abs_diff(s0.x) == d1.x.abs_diff(d0.x) && s1.y.abs_diff(s0.y) == d1.y.abs_diff(d0.y);
    let aliases = formats.iter().all(|&(requested, resident)| {
        resident.is_none_or(|r| r == requested || compatible_formats_for(r).contains(&requested))
    });
    let (src_fmt, dst_fmt) = (
        formats[0].1.unwrap_or(formats[0].0),
        formats[1].1.unwrap_or(formats[1].0),
    );
    let one_texel_size = src_fmt == dst_fmt || compatible_formats_for(src_fmt).contains(&dst_fmt);
    forward && same_extent && aliases && one_texel_size
}

#[cfg(test)]
mod tests {
    use std::thread;
    use std::time::{Duration, Instant};

    use ash::vk;
    use viberden_gpu_core::PixelFormat;
    use viberden_hw_spec::maxwell::MaxwellRtFormat;
    use viberden_policy::PolicySet;
    use viberden_shader::frontend::maxwell::pack_bundles;
    use viberden_shader::{
        AttrId, CbufBinding, MaxwellHeader, PixelImap, ShaderError, ShaderStage,
    };

    use super::{
        AsyncPipelineCompileMode, BlendState, DepthState, Maxwell3dClearColor,
        Maxwell3dDeviceLimits, Maxwell3dDrawDesc, Maxwell3dIndexType, Maxwell3dMipCopyRegion,
        Maxwell3dScissor, Maxwell3dSessionConfig, Maxwell3dTextureUpload, Maxwell3dTopology,
        Maxwell3dVertexAttribute, Maxwell3dVertexFormat, Maxwell3dVertexLayout,
        Maxwell3dVertexStreamLayout, Maxwell3dViewport, Maxwell3dVkSession, MaxwellDepthFormat,
        PipelineCompileRequest, blend_reads_dst_alpha, compute_pipeline_key, is_bc_vk_format,
        merge_cbuf_bindings, tic_format_aspect, validate_and_index_cbufs,
        validate_cbuf_upload_range, validate_indexed_vertex_bounds, validate_rt_blend_support,
        validate_vs_inputs_against_layout, verify_color_target_format_supported,
    };
    use crate::maxwell_3d_state::{
        BlendFactor, BlendOp, CompareOp, CullMode, FrontFace, MAX_TEXTURE_2D_SLOTS,
        Maxwell3dAddressMode, Maxwell3dFilter, Maxwell3dSamplerConfig, Maxwell3dTexture2dUpload,
        RasterizerState, StencilFaceState, StencilState,
    };
    use crate::{VkBackendError, VkHeadlessConfig, VkHeadlessContext};

    const PRED_PT: u64 = 7 << 16;

    fn with_pred(word: u64, pred_idx: u8, negated: bool) -> u64 {
        let field = u64::from(pred_idx & 7) | (u64::from(negated) << 3);
        (word & !(0x0Fu64 << 16)) | (field << 16)
    }

    fn enc_exit() -> u64 {
        (0xE300u64 << 48) | PRED_PT | 0x0F
    }

    fn enc_kil(pred_idx: u8, negated: bool) -> u64 {
        with_pred((0xE330u64 << 48) | 0x0F, pred_idx, negated)
    }

    fn enc_mov32i(dest: u8, imm: u32) -> u64 {
        (0x0100u64 << 48) | (u64::from(imm) << 20) | PRED_PT | (0x0Fu64 << 12) | u64::from(dest)
    }

    fn enc_ldc_b32(dest: u8, binding: u8, byte_off: u16) -> u64 {
        (0xEF90u64 << 48)
            | (4u64 << 48)
            | (u64::from(binding & 0x1F) << 36)
            | (u64::from(byte_off) << 20)
            | PRED_PT
            | (255u64 << 8)
            | u64::from(dest)
    }

    fn enc_ald(dest: u8, byte_off: u16, size_code: u8) -> u64 {
        (0xEFD8u64 << 48)
            | (u64::from(size_code & 3) << 47)
            | (u64::from(byte_off & 0x3FF) << 20)
            | PRED_PT
            | (255u64 << 8)
            | u64::from(dest)
    }

    fn enc_ast(src: u8, byte_off: u16, size_code: u8) -> u64 {
        (0xEFF0u64 << 48)
            | (u64::from(size_code & 3) << 47)
            | (u64::from(byte_off & 0x3FF) << 20)
            | PRED_PT
            | (255u64 << 8)
            | u64::from(src)
    }

    fn enc_ipa(dest: u8, attr_word: u8) -> u64 {
        (0xE000u64 << 48) | (u64::from(attr_word) << 30) | PRED_PT | (255u64 << 8) | u64::from(dest)
    }

    fn enc_ffma_cr(dest: u8, src_a: u8, binding: u8, word_off: u16, src_c: u8) -> u64 {
        (0x4980u64 << 48)
            | (u64::from(src_c) << 39)
            | (u64::from(binding & 0x1F) << 34)
            | (u64::from(word_off & 0x3FFF) << 20)
            | PRED_PT
            | (u64::from(src_a) << 8)
            | u64::from(dest)
    }

    fn enc_fadd_cbuf(dest: u8, src_a: u8, binding: u8, word_off: u16) -> u64 {
        (0x4C58u64 << 48)
            | (u64::from(binding & 0x1F) << 34)
            | (u64::from(word_off & 0x3FFF) << 20)
            | PRED_PT
            | (u64::from(src_a) << 8)
            | u64::from(dest)
    }

    fn enc_fsetp_imm(pred_true: u8, pred_false: u8, src_a: u8, cmp_op: u8, val: f32) -> u64 {
        let bits = val.to_bits();
        let sign = u64::from((bits >> 31) & 1);
        let low19 = u64::from((bits >> 12) & 0x7_FFFF);
        (0x36B0u64 << 48)
            | (sign << 56)
            | (u64::from(cmp_op & 0x0F) << 48)
            | (7u64 << 39)
            | (low19 << 20)
            | PRED_PT
            | (u64::from(src_a) << 8)
            | (u64::from(pred_true & 7) << 3)
            | u64::from(pred_false & 7)
    }

    fn build_stream(header: [u8; 80], insns: &[u64]) -> Vec<u8> {
        let mut out = Vec::from(header);
        out.extend_from_slice(&pack_bundles(insns));
        out
    }

    fn val_ctx() -> VkHeadlessContext {
        VkHeadlessContext::new(&VkHeadlessConfig {
            require_validation: true,
            extra_instance_extensions: Vec::new(),
            extra_device_extensions: Vec::new(),
            device_name_filter: None,
        })
        .unwrap()
    }

    fn new_session(width: u32, height: u32, format: PixelFormat) -> Maxwell3dVkSession {
        let policies = PolicySet::resolve(&[], None).effective;
        let cfg = Maxwell3dSessionConfig::from_policy_set(width, height, format, &policies);
        Maxwell3dVkSession::new(val_ctx(), &cfg).unwrap()
    }

    fn encode_f32s(vals: &[f32]) -> Vec<u8> {
        let mut out = Vec::with_capacity(vals.len().saturating_mul(4));
        for &v in vals {
            out.extend_from_slice(&v.to_le_bytes());
        }
        out
    }

    fn pixel_at(rgba: &[u8], width: u32, x: u32, y: u32) -> [u8; 4] {
        let idx =
            usize::try_from(y.saturating_mul(width).saturating_add(x).saturating_mul(4)).unwrap();
        rgba[idx..idx.saturating_add(4)].try_into().unwrap()
    }

    fn vs_passthrough_pos() -> Vec<u8> {
        let hdr = MaxwellHeader::synthetic_vertex(&[(0, 0xF)], 0xF, &[]);
        build_stream(
            hdr,
            &[
                enc_ald(0, 0x80, 3), // R0..R3 = Generic0.xyzw
                enc_ast(0, 0x70, 3), // Position.xyzw = R0..R3
                enc_exit(),
            ],
        )
    }

    fn fs_solid_color(r: f32, g: f32, b: f32, a: f32) -> Vec<u8> {
        let hdr = MaxwellHeader::synthetic_fragment(&[], 0x0000_000F, false);
        build_stream(
            hdr,
            &[
                enc_mov32i(0, r.to_bits()),
                enc_mov32i(1, g.to_bits()),
                enc_mov32i(2, b.to_bits()),
                enc_mov32i(3, a.to_bits()),
                enc_exit(),
            ],
        )
    }

    /// Vertex shader reading Generic0 (position) and Generic1 (color), scaling+offsetting X via
    /// cbuf[0][0x00] (offset) and cbuf[0][0x04] (scale), offsetting Y via cbuf[0][0x08], and
    /// forwarding Generic1 -> output Generic0 for fragment IPA interpolation.
    fn vs_cbuf_transform_and_color() -> Vec<u8> {
        let hdr = MaxwellHeader::synthetic_vertex(&[(0, 0xF), (1, 0xF)], 0xF, &[(0, 0xF)]);
        build_stream(
            hdr,
            &[
                enc_ald(0, 0x80, 3),        // R0..R3 = Generic0 (pos)
                enc_ald(8, 0x90, 3),        // R8..R11 = Generic1 (color)
                enc_ldc_b32(4, 0, 0x00),    // R4 = c[0][0x00] (offset_x)
                enc_ffma_cr(0, 0, 0, 1, 4), // R0 = R0 * c[0][0x04] + R4
                enc_fadd_cbuf(1, 1, 0, 2),  // R1 = R1 + c[0][0x08] (offset_y)
                enc_ast(0, 0x70, 3),        // Position = R0..R3
                enc_ast(8, 0x80, 3),        // Generic0 = R8..R11 (interpolated color)
                enc_exit(),
            ],
        )
    }

    fn fs_interpolated_color() -> Vec<u8> {
        let hdr = MaxwellHeader::synthetic_fragment(
            &[(0, [PixelImap::Perspective; 4])],
            0x0000_000F,
            false,
        );
        build_stream(
            hdr,
            &[
                enc_ipa(0, 32), // Generic0.x
                enc_ipa(1, 33), // Generic0.y
                enc_ipa(2, 34), // Generic0.z
                enc_ipa(3, 35), // Generic0.w
                enc_exit(),
            ],
        )
    }

    fn fs_interpolated_kil_alpha() -> Vec<u8> {
        let hdr = MaxwellHeader::synthetic_fragment(
            &[(0, [PixelImap::Perspective; 4])],
            0x0000_000F,
            true,
        );
        build_stream(
            hdr,
            &[
                enc_ipa(0, 32),                 // R0 = Generic0.x (R)
                enc_ipa(1, 33),                 // R1 = Generic0.y (G)
                enc_ipa(2, 34),                 // R2 = Generic0.z (B)
                enc_ipa(3, 35),                 // R3 = Generic0.w (A)
                enc_fsetp_imm(0, 7, 3, 1, 0.5), // P0 = (R3 < 0.5)
                enc_kil(0, false),              // @P0 KIL
                enc_exit(),
            ],
        )
    }

    fn pos_only_layout() -> Maxwell3dVertexLayout {
        Maxwell3dVertexLayout::single_stream(
            16,
            vec![Maxwell3dVertexAttribute {
                location: 0,
                binding: 0,
                format: Maxwell3dVertexFormat::Float4,
                offset: 0,
            }],
        )
    }

    fn pos_color_layout() -> Maxwell3dVertexLayout {
        Maxwell3dVertexLayout::single_stream(
            32,
            vec![
                Maxwell3dVertexAttribute {
                    location: 0,
                    binding: 0,
                    format: Maxwell3dVertexFormat::Float4,
                    offset: 0,
                },
                Maxwell3dVertexAttribute {
                    location: 1,
                    binding: 0,
                    format: Maxwell3dVertexFormat::Float4,
                    offset: 16,
                },
            ],
        )
    }

    #[test]
    fn rtx_passthrough_vs_solid_fs_fullscreen_triangle_and_bgra_readback() {
        for format in [PixelFormat::Rgba8Unorm, PixelFormat::Bgra8Unorm] {
            let mut session = new_session(16, 16, format);
            session.clear_color([0.0, 0.0, 0.0, 1.0]).unwrap();

            let vs = vs_passthrough_pos();
            let fs = fs_solid_color(1.0, 0.0, 0.5, 1.0);
            let layout = pos_only_layout();
            // Fullscreen triangle covering [-1, 1]^2
            let verts = encode_f32s(&[
                -1.0, -1.0, 0.0, 1.0, //
                3.0, -1.0, 0.0, 1.0, //
                -1.0, 3.0, 0.0, 1.0, //
            ]);
            let desc = Maxwell3dDrawDesc {
                vs_bytecode: &vs,
                gs_bytecode: None,
                fs_bytecode: &fs,
                topology: Maxwell3dTopology::TriangleList,
                vertex_layout: &layout,
                vertex_buffers: &[(0, &verts)],
                cbufs: &[],
                viewport: Maxwell3dViewport::full_target(16, 16).unwrap(),
                scissor: Maxwell3dScissor::full_target(16, 16),
                depth_state: DepthState::default(),
                stencil_state: StencilState::default(),
                blend_state: BlendState::default(),
                rasterizer_state: RasterizerState::default(),
            };
            session.draw_arrays(&desc, 3, 0).unwrap();

            let rgba = session.readback_rgba().unwrap();
            assert_eq!(rgba.len(), 16 * 16 * 4);
            let center = pixel_at(&rgba, 16, 8, 8);
            assert_eq!(center[0], 255);
            assert_eq!(center[1], 0);
            assert!((127..=128).contains(&center[2]), "got B={}", center[2]);
            assert_eq!(center[3], 255);
            assert_eq!(session.pipeline_cache_misses(), 1);
            assert_eq!(session.pipeline_cache_hits(), 0);

            let report = session.finish().unwrap();
            assert_eq!(report.error_count, 0);
        }
    }

    #[test]
    fn rtx_cbuf_transform_vs_interpolated_fs_and_pipeline_cache_hit() {
        let mut session = new_session(32, 32, PixelFormat::Rgba8Unorm);
        session.clear_color([0.0, 0.0, 0.0, 1.0]).unwrap();

        let vs = vs_cbuf_transform_and_color();
        let fs = fs_interpolated_color();
        let layout = pos_color_layout();

        // Fullscreen quad as 2 triangles: left side red (1,0,0,1), right side green (0,1,0,1)
        // Base x in [-1, 1]; cbuf will scale X by 0.5 and offset X by +0.5 -> right half [0, 1]!
        let verts = encode_f32s(&[
            -1.0, -1.0, 0.0, 1.0, 1.0, 0.0, 0.0, 1.0, //
            1.0, -1.0, 0.0, 1.0, 0.0, 1.0, 0.0, 1.0, //
            1.0, 1.0, 0.0, 1.0, 0.0, 1.0, 0.0, 1.0, //
            -1.0, -1.0, 0.0, 1.0, 1.0, 0.0, 0.0, 1.0, //
            1.0, 1.0, 0.0, 1.0, 0.0, 1.0, 0.0, 1.0, //
            -1.0, 1.0, 0.0, 1.0, 1.0, 0.0, 0.0, 1.0, //
        ]);

        // Draw 1: offset_x = +0.5, scale_x = 0.5, offset_y = 0.0 -> covers x in [0, 1] (right half)
        let cbuf_right = encode_f32s(&[0.5, 0.5, 0.0, 0.0]);
        let desc_right = Maxwell3dDrawDesc {
            vs_bytecode: &vs,
            gs_bytecode: None,
            fs_bytecode: &fs,
            topology: Maxwell3dTopology::TriangleList,
            vertex_layout: &layout,
            vertex_buffers: &[(0, &verts)],
            cbufs: &[(ShaderStage::Vertex, 0, &cbuf_right)],
            viewport: Maxwell3dViewport::full_target(32, 32).unwrap(),
            scissor: Maxwell3dScissor::full_target(32, 32),
            depth_state: DepthState::default(),
            stencil_state: StencilState::default(),
            blend_state: BlendState::default(),
            rasterizer_state: RasterizerState::default(),
        };
        session.draw_arrays(&desc_right, 6, 0).unwrap();
        assert_eq!(session.pipeline_cache_misses(), 1);
        assert_eq!(session.pipeline_cache_hits(), 0);

        let rgba1 = session.readback_rgba().unwrap();
        // Left half (x=4) must still be cleared black!
        assert_eq!(pixel_at(&rgba1, 32, 4, 16), [0, 0, 0, 255]);
        // Right half midpoint (x=24) must be interpolated ~50% red + ~50% green!
        let mid_right = pixel_at(&rgba1, 32, 24, 16);
        assert!(
            (110..=145).contains(&mid_right[0]) && (110..=145).contains(&mid_right[1]),
            "expected interpolated yellow-ish pixel, got {mid_right:?}"
        );
        assert_eq!(mid_right[2], 0);
        assert_eq!(mid_right[3], 255);

        // Draw 2: same shaders/layout/topology with offset_x = -0.5 -> covers left half [-1, 0], hits cache!
        let cbuf_left = encode_f32s(&[-0.5, 0.5, 0.0, 0.0]);
        let desc_left = Maxwell3dDrawDesc {
            cbufs: &[(ShaderStage::Vertex, 0, &cbuf_left)],
            ..desc_right
        };
        session.draw_arrays(&desc_left, 6, 0).unwrap();
        assert_eq!(session.pipeline_cache_misses(), 1);
        assert_eq!(session.pipeline_cache_hits(), 1);

        let rgba2 = session.readback_rgba().unwrap();
        let mid_left = pixel_at(&rgba2, 32, 8, 16);
        assert!(
            (110..=145).contains(&mid_left[0]) && (110..=145).contains(&mid_left[1]),
            "expected interpolated pixel on left half, got {mid_left:?}"
        );

        let report = session.finish().unwrap();
        assert_eq!(report.error_count, 0);
    }

    #[test]
    fn rtx_predicated_kil_discard_preserves_clear_color() {
        let mut session = new_session(32, 32, PixelFormat::Rgba8Unorm);
        // Clear to pure blue (0, 0, 255, 255)
        session.clear_color([0.0, 0.0, 1.0, 1.0]).unwrap();

        let vs = vs_cbuf_transform_and_color();
        let fs = fs_interpolated_kil_alpha();
        let layout = pos_color_layout();

        // Fullscreen quad: left edge alpha = 0.0 (< 0.5 -> KIL!), right edge alpha = 1.0 (>= 0.5 -> keep green!)
        let verts = encode_f32s(&[
            -1.0, -1.0, 0.0, 1.0, 0.0, 1.0, 0.0, 0.0, //
            1.0, -1.0, 0.0, 1.0, 0.0, 1.0, 0.0, 1.0, //
            1.0, 1.0, 0.0, 1.0, 0.0, 1.0, 0.0, 1.0, //
            -1.0, -1.0, 0.0, 1.0, 0.0, 1.0, 0.0, 0.0, //
            1.0, 1.0, 0.0, 1.0, 0.0, 1.0, 0.0, 1.0, //
            -1.0, 1.0, 0.0, 1.0, 0.0, 1.0, 0.0, 0.0, //
        ]);
        // Identity transform: offset_x = 0.0, scale_x = 1.0, offset_y = 0.0
        let cbuf = encode_f32s(&[0.0, 1.0, 0.0, 0.0]);
        let desc = Maxwell3dDrawDesc {
            vs_bytecode: &vs,
            gs_bytecode: None,
            fs_bytecode: &fs,
            topology: Maxwell3dTopology::TriangleList,
            vertex_layout: &layout,
            vertex_buffers: &[(0, &verts)],
            cbufs: &[(ShaderStage::Vertex, 0, &cbuf)],
            viewport: Maxwell3dViewport::full_target(32, 32).unwrap(),
            scissor: Maxwell3dScissor::full_target(32, 32),
            depth_state: DepthState::default(),
            stencil_state: StencilState::default(),
            blend_state: BlendState::default(),
            rasterizer_state: RasterizerState::default(),
        };
        session.draw_arrays(&desc, 6, 0).unwrap();

        let rgba = session.readback_rgba().unwrap();
        // Left side (x=4, alpha ~= 0.14 < 0.5) was discarded -> preserved blue clear color!
        assert_eq!(pixel_at(&rgba, 32, 4, 16), [0, 0, 255, 255]);
        // Right side (x=28, alpha ~= 0.89 >= 0.5) survived -> green fragment color!
        let kept = pixel_at(&rgba, 32, 28, 16);
        assert_eq!(kept[0], 0);
        assert_eq!(kept[1], 255);
        assert_eq!(kept[2], 0);
        assert!(kept[3] >= 200, "expected high alpha, got {}", kept[3]);

        let report = session.finish().unwrap();
        assert_eq!(report.error_count, 0);
    }

    #[test]
    fn rtx_indexed_draw_renders_exact_geometry() {
        let mut session = new_session(16, 16, PixelFormat::Rgba8Unorm);
        session.clear_color([0.0, 0.0, 0.0, 1.0]).unwrap();

        let vs = vs_passthrough_pos();
        let fs = fs_solid_color(0.0, 1.0, 0.0, 1.0);
        let layout = pos_only_layout();
        // 4 corners of a quad covering the right half x in [0, 1], y in [-1, 1]
        let verts = encode_f32s(&[
            0.0, -1.0, 0.0, 1.0, // 0
            1.0, -1.0, 0.0, 1.0, // 1
            1.0, 1.0, 0.0, 1.0, // 2
            0.0, 1.0, 0.0, 1.0, // 3
        ]);
        let idx_u16: [u16; 6] = [0, 1, 2, 0, 2, 3];
        let mut idx_bytes = Vec::with_capacity(12);
        for i in idx_u16 {
            idx_bytes.extend_from_slice(&i.to_le_bytes());
        }
        let desc = Maxwell3dDrawDesc {
            vs_bytecode: &vs,
            gs_bytecode: None,
            fs_bytecode: &fs,
            topology: Maxwell3dTopology::TriangleList,
            vertex_layout: &layout,
            vertex_buffers: &[(0, &verts)],
            cbufs: &[],
            viewport: Maxwell3dViewport::full_target(16, 16).unwrap(),
            scissor: Maxwell3dScissor::full_target(16, 16),
            depth_state: DepthState::default(),
            stencil_state: StencilState::default(),
            blend_state: BlendState::default(),
            rasterizer_state: RasterizerState::default(),
        };
        session
            .draw_indexed(&desc, &idx_bytes, Maxwell3dIndexType::U16, 6, 0, 0)
            .unwrap();

        let rgba = session.readback_rgba().unwrap();
        assert_eq!(pixel_at(&rgba, 16, 3, 8), [0, 0, 0, 255]);
        assert_eq!(pixel_at(&rgba, 16, 12, 8), [0, 255, 0, 255]);

        let report = session.finish().unwrap();
        assert_eq!(report.error_count, 0);
    }

    #[test]
    fn rtx_fail_closed_unknown_opcode_does_not_leak_or_poison_session() {
        let mut session = new_session(16, 16, PixelFormat::Rgba8Unorm);
        session.clear_color([0.0, 0.0, 0.0, 1.0]).unwrap();

        let vs = vs_passthrough_pos();
        let bad_hdr = MaxwellHeader::synthetic_fragment(&[], 0x0000_000F, false);
        let bad_insn = 0xFFFF_0000_0007_0000u64;
        let bad_fs = build_stream(bad_hdr, &[bad_insn, enc_exit()]);
        let layout = pos_only_layout();
        let verts = encode_f32s(&[
            -1.0, -1.0, 0.0, 1.0, //
            3.0, -1.0, 0.0, 1.0, //
            -1.0, 3.0, 0.0, 1.0, //
        ]);
        let bad_desc = Maxwell3dDrawDesc {
            vs_bytecode: &vs,
            gs_bytecode: None,
            fs_bytecode: &bad_fs,
            topology: Maxwell3dTopology::TriangleList,
            vertex_layout: &layout,
            vertex_buffers: &[(0, &verts)],
            cbufs: &[],
            viewport: Maxwell3dViewport::full_target(16, 16).unwrap(),
            scissor: Maxwell3dScissor::full_target(16, 16),
            depth_state: DepthState::default(),
            stencil_state: StencilState::default(),
            blend_state: BlendState::default(),
            rasterizer_state: RasterizerState::default(),
        };
        let err = session.draw_arrays(&bad_desc, 3, 0).unwrap_err();
        assert_eq!(
            err,
            VkBackendError::Shader(ShaderError::UnknownOpcode {
                offset: 8,
                word: bad_insn,
            })
        );
        assert_eq!(session.pipeline_cache_len(), 0);
        assert_eq!(session.pipeline_cache_misses(), 0);

        // Session remains healthy and can draw a valid shader afterwards!
        let good_fs = fs_solid_color(1.0, 1.0, 0.0, 1.0);
        let good_desc = Maxwell3dDrawDesc {
            fs_bytecode: &good_fs,
            ..bad_desc
        };
        session.draw_arrays(&good_desc, 3, 0).unwrap();
        let rgba = session.readback_rgba().unwrap();
        assert_eq!(pixel_at(&rgba, 16, 8, 8), [255, 255, 0, 255]);

        let report = session.finish().unwrap();
        assert_eq!(report.error_count, 0);
    }

    #[test]
    fn rtx_pipeline_cache_bytes_export_and_round_trip() {
        let mut session1 = new_session(16, 16, PixelFormat::Rgba8Unorm);
        session1.clear_color([0.0, 0.0, 0.0, 1.0]).unwrap();
        let vs = vs_passthrough_pos();
        let fs = fs_solid_color(0.0, 0.5, 1.0, 1.0);
        let layout = pos_only_layout();
        let verts = encode_f32s(&[
            -1.0, -1.0, 0.0, 1.0, //
            3.0, -1.0, 0.0, 1.0, //
            -1.0, 3.0, 0.0, 1.0, //
        ]);
        let desc = Maxwell3dDrawDesc {
            vs_bytecode: &vs,
            gs_bytecode: None,
            fs_bytecode: &fs,
            topology: Maxwell3dTopology::TriangleList,
            vertex_layout: &layout,
            vertex_buffers: &[(0, &verts)],
            cbufs: &[],
            viewport: Maxwell3dViewport::full_target(16, 16).unwrap(),
            scissor: Maxwell3dScissor::full_target(16, 16),
            depth_state: DepthState::default(),
            stencil_state: StencilState::default(),
            blend_state: BlendState::default(),
            rasterizer_state: RasterizerState::default(),
        };
        session1.draw_arrays(&desc, 3, 0).unwrap();
        let cache_bytes = session1.export_pipeline_cache_bytes().unwrap();
        assert!(
            !cache_bytes.is_empty(),
            "driver VkPipelineCache export should return non-empty bytes"
        );
        assert_eq!(session1.finish().unwrap().error_count, 0);

        // Seed a brand-new session with the exported driver pipeline cache blob!
        let policies = PolicySet::resolve(&[], None).effective;
        let mut cfg =
            Maxwell3dSessionConfig::from_policy_set(16, 16, PixelFormat::Rgba8Unorm, &policies);
        cfg.initial_pipeline_cache = Some(cache_bytes);
        let mut session2 = Maxwell3dVkSession::new(val_ctx(), &cfg).unwrap();
        session2.clear_color([0.0, 0.0, 0.0, 1.0]).unwrap();
        session2.draw_arrays(&desc, 3, 0).unwrap();
        let rgba = session2.readback_rgba().unwrap();
        let center = pixel_at(&rgba, 16, 8, 8);
        assert_eq!(center[0], 0);
        assert!((127..=128).contains(&center[1]));
        assert_eq!(center[2], 255);
        assert_eq!(center[3], 255);
        assert_eq!(session2.finish().unwrap().error_count, 0);
    }

    #[test]
    fn pure_validators_reject_invalid_format_topology_layout_and_policy_resolution() {
        assert_eq!(
            Maxwell3dTopology::from_maxwell_raw(0x4),
            Ok(Maxwell3dTopology::TriangleList)
        );
        assert_eq!(
            Maxwell3dTopology::from_maxwell_raw(0x99),
            Err(VkBackendError::UnsupportedPacket(
                "unsupported_maxwell_topology"
            ))
        );

        let bad_layout = Maxwell3dVertexLayout::single_stream(
            8,
            vec![Maxwell3dVertexAttribute {
                location: 0,
                binding: 0,
                format: Maxwell3dVertexFormat::Float4,
                offset: 0,
            }],
        );
        assert_eq!(
            bad_layout.validate(),
            Err(VkBackendError::RecorderStateViolation(
                "vertex_attr_exceeds_stride"
            ))
        );

        let exact = PolicySet::resolve(&[], None).effective;
        assert_eq!(
            AsyncPipelineCompileMode::from_policy_set(&exact),
            AsyncPipelineCompileMode::Off
        );
        let async_gfx = PolicySet::resolve(&[], Some("async_pipeline_compile=graphics")).effective;
        assert_eq!(
            AsyncPipelineCompileMode::from_policy_set(&async_gfx),
            AsyncPipelineCompileMode::Graphics
        );
    }

    fn new_async_session(width: u32, height: u32) -> Maxwell3dVkSession {
        let policies = PolicySet::resolve(&[], Some("async_pipeline_compile=graphics")).effective;
        let cfg = Maxwell3dSessionConfig::from_policy_set(
            width,
            height,
            PixelFormat::Rgba8Unorm,
            &policies,
        );
        Maxwell3dVkSession::new(val_ctx(), &cfg).unwrap()
    }

    #[test]
    fn rtx_async_prefetch_pipeline_hits_cache_and_renders_exact_pixels() {
        let mut session = new_async_session(16, 16);
        assert_eq!(
            session.async_compile_mode(),
            AsyncPipelineCompileMode::Graphics
        );
        session.clear_color([0.0, 0.0, 0.0, 1.0]).unwrap();

        let vs = vs_passthrough_pos();
        let fs = fs_solid_color(0.0, 1.0, 1.0, 1.0);
        let layout = pos_only_layout();
        session
            .prefetch_pipeline(PipelineCompileRequest {
                vs_bytecode: vs.clone(),
                gs_bytecode: None,
                fs_bytecode: fs.clone(),
                target_format: MaxwellRtFormat::A8B8G8R8Unorm,
                depth_format: MaxwellDepthFormat::D32SfloatS8Uint,
                topology: Maxwell3dTopology::TriangleList,
                vertex_layout: layout.clone(),
                depth_state: DepthState::default(),
                stencil_state: StencilState::default(),
                blend_state: BlendState::default(),
                rasterizer_state: RasterizerState::default(),
            })
            .unwrap();

        let deadline = Instant::now() + Duration::from_secs(5);
        while session.async_prefetches_completed() < 1 && Instant::now() < deadline {
            thread::sleep(Duration::from_millis(2));
        }
        assert!(
            session.async_prefetches_completed() >= 1,
            "background worker must complete prefetched Maxwell pipeline"
        );

        let verts = encode_f32s(&[
            -1.0, -1.0, 0.0, 1.0, //
            3.0, -1.0, 0.0, 1.0, //
            -1.0, 3.0, 0.0, 1.0, //
        ]);
        let desc = Maxwell3dDrawDesc {
            vs_bytecode: &vs,
            gs_bytecode: None,
            fs_bytecode: &fs,
            topology: Maxwell3dTopology::TriangleList,
            vertex_layout: &layout,
            vertex_buffers: &[(0, &verts)],
            cbufs: &[],
            viewport: Maxwell3dViewport::full_target(16, 16).unwrap(),
            scissor: Maxwell3dScissor::full_target(16, 16),
            depth_state: DepthState::default(),
            stencil_state: StencilState::default(),
            blend_state: BlendState::default(),
            rasterizer_state: RasterizerState::default(),
        };
        session.draw_arrays(&desc, 3, 0).unwrap();
        assert!(session.pipeline_cache_hits() >= 1);
        assert_eq!(session.pipeline_cache_misses(), 0);

        let rgba = session.readback_rgba().unwrap();
        assert_eq!(pixel_at(&rgba, 16, 8, 8), [0, 255, 255, 255]);
        assert_eq!(session.finish().unwrap().error_count, 0);
    }

    #[test]
    fn rtx_async_prefetch_deduplicates_inflight_and_never_drops_draw() {
        let mut session = new_async_session(16, 16);
        session.clear_color([0.0, 0.0, 0.0, 1.0]).unwrap();

        let vs = vs_passthrough_pos();
        let fs = fs_solid_color(1.0, 0.0, 1.0, 1.0);
        let layout = pos_only_layout();
        let req = PipelineCompileRequest {
            vs_bytecode: vs.clone(),
            gs_bytecode: None,
            fs_bytecode: fs.clone(),
            target_format: MaxwellRtFormat::A8B8G8R8Unorm,
            depth_format: MaxwellDepthFormat::D32SfloatS8Uint,
            topology: Maxwell3dTopology::TriangleList,
            vertex_layout: layout.clone(),
            depth_state: DepthState::default(),
            stencil_state: StencilState::default(),
            blend_state: BlendState::default(),
            rasterizer_state: RasterizerState::default(),
        };
        // Duplicate prefetches + immediate draw on the same key must compile once and never drop.
        session.prefetch_pipeline(req.clone()).unwrap();
        session.prefetch_pipeline(req).unwrap();

        let verts = encode_f32s(&[
            -1.0, -1.0, 0.0, 1.0, //
            3.0, -1.0, 0.0, 1.0, //
            -1.0, 3.0, 0.0, 1.0, //
        ]);
        let desc = Maxwell3dDrawDesc {
            vs_bytecode: &vs,
            gs_bytecode: None,
            fs_bytecode: &fs,
            topology: Maxwell3dTopology::TriangleList,
            vertex_layout: &layout,
            vertex_buffers: &[(0, &verts)],
            cbufs: &[],
            viewport: Maxwell3dViewport::full_target(16, 16).unwrap(),
            scissor: Maxwell3dScissor::full_target(16, 16),
            depth_state: DepthState::default(),
            stencil_state: StencilState::default(),
            blend_state: BlendState::default(),
            rasterizer_state: RasterizerState::default(),
        };
        session.draw_arrays(&desc, 3, 0).unwrap();
        assert_eq!(session.pipeline_cache_len(), 1);
        assert!(session.async_prefetches_completed() <= 1);
        assert!(
            session.pipeline_cache_hits() + session.async_waits_on_inflight() >= 1,
            "draw must either hit prefetched pipeline or wait on its in-flight condvar"
        );

        let rgba = session.readback_rgba().unwrap();
        assert_eq!(pixel_at(&rgba, 16, 8, 8), [255, 0, 255, 255]);
        assert_eq!(session.finish().unwrap().error_count, 0);
    }

    #[test]
    fn rtx_async_clean_drop_and_finish_while_prefetches_in_flight_zero_leaks() {
        let vs = vs_passthrough_pos();
        let layout = pos_only_layout();

        // 1. Implicit Drop while 6 distinct prefetches are in flight.
        {
            let session = new_async_session(16, 16);
            for i in 0..6u8 {
                let r = f32::from(i) / 6.0;
                session
                    .prefetch_pipeline(PipelineCompileRequest {
                        vs_bytecode: vs.clone(),
                        gs_bytecode: None,
                        fs_bytecode: fs_solid_color(r, 0.25, 0.75, 1.0),
                        target_format: MaxwellRtFormat::A8B8G8R8Unorm,
                        depth_format: MaxwellDepthFormat::D32SfloatS8Uint,
                        topology: Maxwell3dTopology::TriangleList,
                        vertex_layout: layout.clone(),
                        depth_state: DepthState::default(),
                        stencil_state: StencilState::default(),
                        blend_state: BlendState::default(),
                        rasterizer_state: RasterizerState::default(),
                    })
                    .unwrap();
            }
        }

        // 2. Explicit finish() while 6 distinct prefetches are in flight -> 0 validation errors/leaks.
        let session = new_async_session(16, 16);
        for i in 0..6u8 {
            let g = f32::from(i) / 6.0;
            session
                .prefetch_pipeline(PipelineCompileRequest {
                    vs_bytecode: vs.clone(),
                    gs_bytecode: None,
                    fs_bytecode: fs_solid_color(0.5, g, 0.25, 1.0),
                    target_format: MaxwellRtFormat::A8B8G8R8Unorm,
                    depth_format: MaxwellDepthFormat::D32SfloatS8Uint,
                    topology: Maxwell3dTopology::TriangleList,
                    vertex_layout: layout.clone(),
                    depth_state: DepthState::default(),
                    stencil_state: StencilState::default(),
                    blend_state: BlendState::default(),
                    rasterizer_state: RasterizerState::default(),
                })
                .unwrap();
        }
        let report = session.finish().unwrap();
        assert_eq!(report.error_count, 0);
    }

    #[test]
    fn b1_b2_b3_guest_vuid_bounds_validators() {
        // [B1] Indexed vertex bounds: negative effective index, OOB index, and vb < stride.
        let layout = pos_only_layout(); // stride = 16
        let u16_bytes =
            |vals: &[u16]| -> Vec<u8> { vals.iter().flat_map(|v| v.to_le_bytes()).collect() };
        let u32_bytes =
            |vals: &[u32]| -> Vec<u8> { vals.iter().flat_map(|v| v.to_le_bytes()).collect() };
        // Valid U16 with negative vertex_offset keeping effective indices in [0..=2].
        let vb48 = vec![0u8; 48];
        let short_vb = vec![0u8; 8];
        let chk = |vb: &[u8], idx: &[u8], ty, cnt, off| {
            validate_indexed_vertex_bounds(&layout, &[(0, vb)], idx, ty, 0, cnt, off, 0, 1)
        };
        assert_eq!(
            chk(
                &vb48,
                &u16_bytes(&[1, 2, 3]),
                Maxwell3dIndexType::U16,
                3,
                -1
            ),
            Ok(true)
        );
        // index + vertex_offset < 0 (U16 and U32).
        for (idx, ty, off) in [
            (u16_bytes(&[0, 1, 2]), Maxwell3dIndexType::U16, -1),
            (u32_bytes(&[1, 2, 3]), Maxwell3dIndexType::U32, -2),
            (u16_bytes(&[0, 1, 3]), Maxwell3dIndexType::U16, 0),
            (u32_bytes(&[0, 1, 3]), Maxwell3dIndexType::U32, 0),
        ] {
            assert_eq!(chk(&vb48, &idx, ty, 3, off), Ok(false));
        }
        // vertex_data.len() < stride (8 < 16) -> Ok(false) (OOB tolerated via robustBufferAccess).
        assert_eq!(
            chk(&short_vb, &u16_bytes(&[0]), Maxwell3dIndexType::U16, 1, 0),
            Ok(false)
        );

        // [B2] Viewport depth bounds (VUID 01234/01235) and scissor i32::MAX sum bounds (VUID 00596/00597).
        let limits = test_device_limits();
        for (min_d, max_d) in [(-0.1, 1.0), (1.1, 1.0), (0.0, -0.1), (0.0, 1.1)] {
            let vp = Maxwell3dViewport {
                x: 0.0,
                y: 0.0,
                width: 16.0,
                height: 16.0,
                min_depth: min_d,
                max_depth: max_d,
            };
            assert_eq!(
                vp.to_vk_against(&limits).err(),
                Some(VkBackendError::RecorderStateViolation("invalid_viewport"))
            );
        }
        assert!(
            Maxwell3dScissor {
                x: i32::MAX - 10,
                y: 0,
                width: 10,
                height: 16,
            }
            .to_vk()
            .is_ok()
        );
        assert_eq!(
            Maxwell3dScissor {
                x: i32::MAX - 10,
                y: 0,
                width: 11,
                height: 16,
            }
            .to_vk(),
            Err(VkBackendError::RecorderStateViolation("invalid_scissor"))
        );
        assert_eq!(
            Maxwell3dScissor {
                x: 0,
                y: i32::MAX - 10,
                width: 16,
                height: 11,
            }
            .to_vk(),
            Err(VkBackendError::RecorderStateViolation("invalid_scissor"))
        );

        // [B3] cbuf upload range: oversized guest slice clamps to min_bytes; min_bytes > max_uniform_buffer_range fails closed.
        assert_eq!(
            validate_cbuf_upload_range(131_072, 16, 65_536),
            Ok((16, 16))
        );
        assert_eq!(
            validate_cbuf_upload_range(131_072, 65_552, 65_536),
            Err(VkBackendError::RecorderStateViolation(
                "cbuf_exceeds_max_uniform_buffer_range"
            ))
        );
        assert_eq!(
            validate_cbuf_upload_range(8, 16, 65_536),
            Err(VkBackendError::RecorderStateViolation(
                "cbuf_buffer_too_small"
            ))
        );
    }

    #[test]
    fn rtx_oversized_guest_cbuf_slice_clamps_to_min_bytes_without_vuid_error() {
        let mut session = new_session(16, 16, PixelFormat::Rgba8Unorm);
        session.clear_color([0.0, 0.0, 0.0, 1.0]).unwrap();

        let vs = vs_cbuf_transform_and_color();
        let fs = fs_interpolated_color();
        let layout = pos_color_layout();
        let verts = encode_f32s(&[
            -1.0, -1.0, 0.0, 1.0, 0.0, 1.0, 0.0, 1.0, //
            3.0, -1.0, 0.0, 1.0, 0.0, 1.0, 0.0, 1.0, //
            -1.0, 3.0, 0.0, 1.0, 0.0, 1.0, 0.0, 1.0, //
        ]);
        // Guest provides 128 KiB (> 65536 B maxUniformBufferRange) while shader only uses 16 B.
        let mut oversized_cbuf = vec![0u8; 131_072];
        let header = encode_f32s(&[0.0, 1.0, 0.0, 0.0]);
        oversized_cbuf[..header.len()].copy_from_slice(&header);

        let desc = Maxwell3dDrawDesc {
            vs_bytecode: &vs,
            gs_bytecode: None,
            fs_bytecode: &fs,
            topology: Maxwell3dTopology::TriangleList,
            vertex_layout: &layout,
            vertex_buffers: &[(0, &verts)],
            cbufs: &[(ShaderStage::Vertex, 0, &oversized_cbuf)],
            viewport: Maxwell3dViewport::full_target(16, 16).unwrap(),
            scissor: Maxwell3dScissor::full_target(16, 16),
            depth_state: DepthState::default(),
            stencil_state: StencilState::default(),
            blend_state: BlendState::default(),
            rasterizer_state: RasterizerState::default(),
        };
        session.draw_arrays(&desc, 3, 0).unwrap();

        let rgba = session.readback_rgba().unwrap();
        assert_eq!(pixel_at(&rgba, 16, 8, 8), [0, 255, 0, 255]);
        assert_eq!(session.finish().unwrap().error_count, 0);
    }

    fn test_device_limits() -> Maxwell3dDeviceLimits {
        Maxwell3dDeviceLimits {
            max_vertex_input_attributes: 16,
            max_vertex_input_bindings: 16,
            max_vertex_input_attribute_offset: 2047,
            max_vertex_input_binding_stride: 2048,
            max_uniform_buffer_range: 65_536,
            max_framebuffer_width: 4096,
            max_framebuffer_height: 4096,
            max_image_dimension_1d: 4096,
            max_image_dimension_2d: 4096,
            max_image_dimension_3d: 256,
            max_image_dimension_cube: 4096,
            max_image_array_layers: 256,
            max_per_stage_descriptor_samplers: 16,
            max_per_stage_descriptor_sampled_images: 16,
            max_color_attachments: 8,
            independent_blend: true,
            large_points: true,
            depth_bounds: true,
            d24_unorm_s8_supported: true,
            d32_sfloat_s8_supported: true,
            min_storage_buffer_offset_alignment: 16,
            robust_buffer_access2: true,
            shader_buffer_f32_atomic_add: false,
            shader_buffer_i64_atomics: false,
            fragment_stores_and_atomics: true,
            vertex_pipeline_stores_and_atomics: true,
            max_sampler_anisotropy: 16.0,
            max_sampler_lod_bias: 15.0,
            min_texel_gather_offset: -32,
            max_texel_gather_offset: 31,
            framebuffer_color_sample_counts: 0x0F,
            framebuffer_depth_sample_counts: 0x0F,
            framebuffer_stencil_sample_counts: 0x0F,
            sampler_mirror_clamp_to_edge: true,
            shader_viewport_index_layer: true,
            storage_image_read_without_format: true,
            storage_image_write_without_format: true,
            storage_image_extended_formats: true,
            shader_clip_distance: true,
            geometry_shader: true,
            tessellation_shader: true,
            multi_viewport: true,
            dual_src_blend: true,
            max_fragment_dual_src_attachments: 1,
            shader_demote_to_helper_invocation: true,
            bindless_texture_heap: false,
            extra_features: Maxwell3dDeviceLimits::FEAT_ALL_EXTRA,
            max_viewport_dimensions: [4096, 4096],
            viewport_bounds_range: [-8192.0, 8191.0],
            min_subgroup_size: 32,
            subgroup_size: 32,
            subgroup_supported_operations: vk::SubgroupFeatureFlags::BASIC
                | vk::SubgroupFeatureFlags::VOTE
                | vk::SubgroupFeatureFlags::BALLOT
                | vk::SubgroupFeatureFlags::SHUFFLE
                | vk::SubgroupFeatureFlags::SHUFFLE_RELATIVE,
            subgroup_supported_stages: vk::ShaderStageFlags::VERTEX
                | vk::ShaderStageFlags::FRAGMENT
                | vk::ShaderStageFlags::COMPUTE,
        }
    }

    fn enc_shr_u32_imm(dest: u8, src_a: u8, shift: u32) -> u64 {
        (0x3828u64 << 48)
            | (u64::from(shift & 0x7_FFFF) << 20)
            | PRED_PT
            | (u64::from(src_a) << 8)
            | u64::from(dest)
    }

    fn enc_lop_and_reg(dest: u8, src_a: u8, src_b: u8) -> u64 {
        (0x5C40u64 << 48)
            | (7u64 << 48)
            | (u64::from(src_b) << 20)
            | PRED_PT
            | (u64::from(src_a) << 8)
            | u64::from(dest)
    }

    fn enc_i2f_u32(dest: u8, src: u8) -> u64 {
        (0x5CB8u64 << 48)
            | (2u64 << 10)
            | (2u64 << 8)
            | PRED_PT
            | (u64::from(src) << 20)
            | u64::from(dest)
    }

    fn enc_fmul_reg(dest: u8, src_a: u8, src_b: u8) -> u64 {
        (0x5C68u64 << 48)
            | (u64::from(src_b) << 20)
            | PRED_PT
            | (u64::from(src_a) << 8)
            | u64::from(dest)
    }

    fn enc_f2i_reg(dest: u8, src: u8, signed: bool) -> u64 {
        (0x5CB0u64 << 48)
            | (u64::from(signed) << 12)
            | (2u64 << 10)
            | (2u64 << 8)
            | PRED_PT
            | (u64::from(src) << 20)
            | u64::from(dest)
    }

    fn enc_bfe_reg(dest: u8, base: u8, pack: u8, signed: bool) -> u64 {
        (0x5C00u64 << 48)
            | (u64::from(signed) << 48)
            | PRED_PT
            | (u64::from(base) << 8)
            | (u64::from(pack) << 20)
            | u64::from(dest)
    }

    fn enc_bfi_reg(dest: u8, insert: u8, pack: u8, base: u8) -> u64 {
        (0x5BF0u64 << 48)
            | PRED_PT
            | (u64::from(insert) << 8)
            | (u64::from(pack) << 20)
            | (u64::from(base) << 39)
            | u64::from(dest)
    }

    /// Emits a fragment shader that runs `body` (leaving a 32-bit result in `R4`) and packs `R4`
    /// little-endian into RGBA8 (`R0..R3 = byte_i / 255.0`) for exact bit-for-bit GPU readback.
    fn fs_pack_r4_to_rgba8(body: &[u64]) -> Vec<u8> {
        let hdr = MaxwellHeader::synthetic_fragment(&[], 0x0000_000F, false);
        let mut insns = Vec::from(body);
        insns.push(enc_mov32i(10, 0xFF));
        insns.push(enc_mov32i(11, (1.0f32 / 255.0f32).to_bits()));
        for ch in 0u8..4 {
            let shift = u32::from(ch) * 8;
            insns.push(enc_shr_u32_imm(12, 4, shift));
            insns.push(enc_lop_and_reg(12, 12, 10));
            insns.push(enc_i2f_u32(ch, 12));
            insns.push(enc_fmul_reg(ch, ch, 11));
        }
        insns.push(enc_exit());
        build_stream(hdr, &insns)
    }

    fn encode_u32s(vals: &[u32]) -> Vec<u8> {
        let mut out = Vec::with_capacity(vals.len().saturating_mul(4));
        for &v in vals {
            out.extend_from_slice(&v.to_le_bytes());
        }
        out
    }

    fn fullscreen_triangle_verts() -> Vec<u8> {
        encode_f32s(&[
            -1.0, -1.0, 0.0, 1.0, //
            3.0, -1.0, 0.0, 1.0, //
            -1.0, 3.0, 0.0, 1.0, //
        ])
    }

    #[test]
    fn rtx_b1_textures_fail_closed_when_unbound_and_sample_when_bound() {
        let vs_plain = vs_passthrough_pos();
        let fs_plain = fs_solid_color(1.0, 0.0, 0.0, 1.0);
        let fs_hdr = MaxwellHeader::synthetic_fragment(&[], 0x0000_000F, false);
        let vs_hdr = MaxwellHeader::synthetic_vertex(&[(0, 0xF)], 0xF, &[]);

        // TEX.2D R0..R3, R4..R5, cbuf_offset=12, mask=0xF, sparse=PT(7)
        let tex_insn = (0xC000u64 << 48)
            | (7u64 << 51)
            | (12u64 << 36)
            | (0xFu64 << 31)
            | (2u64 << 28)
            | PRED_PT
            | (4u64 << 8);
        // TEXS.2D.F32.RGBA R0..R1, R2..R3, R4, R5, cbuf_offset=8
        let sampled_texs = (0xD000u64 << 48)
            | (1u64 << 59)
            | (1u64 << 53)
            | (4u64 << 50)
            | (8u64 << 36)
            | (2u64 << 28)
            | (5u64 << 20)
            | PRED_PT
            | (4u64 << 8);
        // TLD.2D R0..R3, R4..R5, cbuf_offset=16, mask=0xF, sparse=PT(7)
        let tld_insn = (0xDC00u64 << 48)
            | (7u64 << 51)
            | (16u64 << 36)
            | (0xFu64 << 31)
            | (2u64 << 28)
            | PRED_PT
            | (4u64 << 8);

        let fs_tex = build_stream(fs_hdr, &[tex_insn, enc_exit()]);
        let fs_texs = build_stream(fs_hdr, &[sampled_texs, enc_exit()]);
        let fs_tld = build_stream(fs_hdr, &[tld_insn, enc_exit()]);
        let vs_tld = build_stream(
            vs_hdr,
            &[
                enc_ald(0, 0x80, 3),
                tld_insn,
                enc_ast(0, 0x70, 3),
                enc_exit(),
            ],
        );

        let layout = pos_only_layout();
        let verts = fullscreen_triangle_verts();
        let pairs: [(&[u8], &[u8]); 4] = [
            (&vs_plain, &fs_tex),
            (&vs_plain, &fs_texs),
            (&vs_plain, &fs_tld),
            (&vs_tld, &fs_plain),
        ];

        // 1. Drawing with any TEX/TEXS/TLD pair when (stage, slot 0) is unbound fails closed cleanly.
        let mut sync_session = new_session(16, 16, PixelFormat::Rgba8Unorm);
        sync_session.clear_color([0.0, 0.0, 0.0, 1.0]).unwrap();
        for (vs, fs) in pairs {
            let desc = Maxwell3dDrawDesc {
                vs_bytecode: vs,
                gs_bytecode: None,
                fs_bytecode: fs,
                topology: Maxwell3dTopology::TriangleList,
                vertex_layout: &layout,
                vertex_buffers: &[(0, &verts)],
                cbufs: &[],
                viewport: Maxwell3dViewport::full_target(16, 16).unwrap(),
                scissor: Maxwell3dScissor::full_target(16, 16),
                depth_state: DepthState::default(),
                stencil_state: StencilState::default(),
                blend_state: BlendState::default(),
                rasterizer_state: RasterizerState::default(),
            };
            assert_eq!(
                sync_session.draw_arrays(&desc, 3, 0),
                Err(VkBackendError::RecorderStateViolation(
                    "missing_texture_2d_binding"
                ))
            );
        }

        // 2. Uploading (Fragment, 0) satisfies FS TEXS and TLD while leaving (Vertex, 0) unbound!
        let tex_px: [u8; 4] = [64, 192, 128, 255];
        sync_session
            .upload_texture_2d(
                ShaderStage::Fragment,
                0,
                &Maxwell3dTexture2dUpload {
                    width: 1,
                    height: 1,
                    format: PixelFormat::Rgba8Unorm,
                    pixels: &tex_px,
                    sampler: Maxwell3dSamplerConfig::default(),
                },
            )
            .unwrap();
        let texs_desc = Maxwell3dDrawDesc {
            vs_bytecode: &vs_plain,
            gs_bytecode: None,
            fs_bytecode: &fs_texs,
            topology: Maxwell3dTopology::TriangleList,
            vertex_layout: &layout,
            vertex_buffers: &[(0, &verts)],
            cbufs: &[],
            viewport: Maxwell3dViewport::full_target(16, 16).unwrap(),
            scissor: Maxwell3dScissor::full_target(16, 16),
            depth_state: DepthState::default(),
            stencil_state: StencilState::default(),
            blend_state: BlendState::default(),
            rasterizer_state: RasterizerState::default(),
        };
        sync_session.draw_arrays(&texs_desc, 3, 0).unwrap();
        let rgba_texs = sync_session.readback_rgba().unwrap();
        assert_eq!(pixel_at(&rgba_texs, 16, 8, 8), [64, 192, 128, 255]);

        let tld_desc = Maxwell3dDrawDesc {
            fs_bytecode: &fs_tld,
            ..texs_desc
        };
        sync_session.clear_color([0.0, 0.0, 0.0, 1.0]).unwrap();
        sync_session.draw_arrays(&tld_desc, 3, 0).unwrap();
        let rgba_tld = sync_session.readback_rgba().unwrap();
        assert_eq!(pixel_at(&rgba_tld, 16, 8, 8), [64, 192, 128, 255]);

        // Vertex slot 0 is still unbound even though Fragment slot 0 is bound (per-stage isolation!).
        let vs_tld_desc = Maxwell3dDrawDesc {
            vs_bytecode: &vs_tld,
            gs_bytecode: None,
            fs_bytecode: &fs_plain,
            ..texs_desc
        };
        assert_eq!(
            sync_session.draw_arrays(&vs_tld_desc, 3, 0),
            Err(VkBackendError::RecorderStateViolation(
                "missing_texture_2d_binding"
            ))
        );
        assert_eq!(sync_session.finish().unwrap().error_count, 0);
    }

    #[test]
    fn b2_per_stage_cbuf_merge_and_validation() {
        let vs_cbufs = [CbufBinding {
            binding: 0,
            descriptor_binding: 0,
            max_byte_offset: 12,
        }];
        let fs_cbufs = [CbufBinding {
            binding: 0,
            descriptor_binding: 1024,
            max_byte_offset: 28,
        }];
        let merged = merge_cbuf_bindings(&vs_cbufs, &fs_cbufs).unwrap();
        assert_eq!(merged.len(), 2);
        assert_eq!(merged[0].stage, ShaderStage::Vertex);
        assert_eq!(merged[0].slot, 0);
        assert_eq!(merged[0].descriptor_binding, 0);
        assert_eq!(merged[0].stage_flags, ash::vk::ShaderStageFlags::VERTEX);
        assert_eq!(merged[0].min_bytes, 16);
        assert_eq!(merged[1].stage, ShaderStage::Fragment);
        assert_eq!(merged[1].slot, 0);
        assert_eq!(merged[1].descriptor_binding, 1024);
        assert_eq!(merged[1].stage_flags, ash::vk::ShaderStageFlags::FRAGMENT);
        assert_eq!(merged[1].min_bytes, 32);

        // Collision on descriptor_binding fails closed.
        let colliding_fs = [CbufBinding {
            binding: 0,
            descriptor_binding: 0,
            max_byte_offset: 12,
        }];
        assert_eq!(
            merge_cbuf_bindings(&vs_cbufs, &colliding_fs),
            Err(VkBackendError::RecorderStateViolation(
                "cbuf_descriptor_binding_collision"
            ))
        );

        let a = [1u8; 16];
        let b = [2u8; 16];
        let indexed = validate_and_index_cbufs(&[
            (ShaderStage::Vertex, 0, &a),
            (ShaderStage::Fragment, 0, &b),
        ])
        .unwrap();
        assert_eq!(indexed.len(), 2);
        assert_eq!(indexed[&(ShaderStage::Vertex.as_u8(), 0)], &a[..]);
        assert_eq!(indexed[&(ShaderStage::Fragment.as_u8(), 0)], &b[..]);

        assert_eq!(
            validate_and_index_cbufs(&[(ShaderStage::Compute, 0, &a)]),
            Err(VkBackendError::RecorderStateViolation(
                "unsupported_cbuf_stage"
            ))
        );
        assert_eq!(
            validate_and_index_cbufs(
                &[(ShaderStage::Vertex, 0, &a), (ShaderStage::Vertex, 0, &b),]
            ),
            Err(VkBackendError::RecorderStateViolation(
                "duplicate_cbuf_binding"
            ))
        );
    }

    #[test]
    fn rtx_b2_distinct_vs_and_fs_cbuf_slot_zero_in_same_draw() {
        let mut session = new_session(32, 32, PixelFormat::Rgba8Unorm);
        session.clear_color([0.0, 0.0, 0.0, 1.0]).unwrap();

        let vs = vs_cbuf_transform_and_color();
        // FS reads its own distinct c[0][0x00..0x0C] RGBA color!
        let fs_hdr = MaxwellHeader::synthetic_fragment(&[], 0x0000_000F, false);
        let fs = build_stream(
            fs_hdr,
            &[
                enc_ldc_b32(0, 0, 0x00),
                enc_ldc_b32(1, 0, 0x04),
                enc_ldc_b32(2, 0, 0x08),
                enc_ldc_b32(3, 0, 0x0C),
                enc_exit(),
            ],
        );
        let layout = pos_color_layout();
        let verts = encode_f32s(&[
            -1.0, -1.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, //
            1.0, -1.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, //
            1.0, 1.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, //
            -1.0, -1.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, //
            1.0, 1.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, //
            -1.0, 1.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, //
        ]);
        // VS cbuf 0 shifts/scales quad into right half x in [0, 1].
        let vs_cbuf = encode_f32s(&[0.5, 0.5, 0.0, 0.0]);
        // FS cbuf 0 supplies completely different RGBA color [51/255, 153/255, 204/255, 1.0].
        let fs_cbuf = encode_f32s(&[51.0 / 255.0, 153.0 / 255.0, 204.0 / 255.0, 1.0]);

        let desc = Maxwell3dDrawDesc {
            vs_bytecode: &vs,
            gs_bytecode: None,
            fs_bytecode: &fs,
            topology: Maxwell3dTopology::TriangleList,
            vertex_layout: &layout,
            vertex_buffers: &[(0, &verts)],
            cbufs: &[
                (ShaderStage::Vertex, 0, &vs_cbuf),
                (ShaderStage::Fragment, 0, &fs_cbuf),
            ],
            viewport: Maxwell3dViewport::full_target(32, 32).unwrap(),
            scissor: Maxwell3dScissor::full_target(32, 32),
            depth_state: DepthState::default(),
            stencil_state: StencilState::default(),
            blend_state: BlendState::default(),
            rasterizer_state: RasterizerState::default(),
        };
        session.draw_arrays(&desc, 6, 0).unwrap();

        let rgba = session.readback_rgba().unwrap();
        assert_eq!(pixel_at(&rgba, 32, 4, 16), [0, 0, 0, 255]);
        assert_eq!(pixel_at(&rgba, 32, 24, 16), [51, 153, 204, 255]);

        // Duplicate stage/slot and unsupported stage fail closed even on an active session.
        let dup_desc = Maxwell3dDrawDesc {
            cbufs: &[
                (ShaderStage::Vertex, 0, &vs_cbuf),
                (ShaderStage::Vertex, 0, &fs_cbuf),
            ],
            ..desc
        };
        assert_eq!(
            session.draw_arrays(&dup_desc, 6, 0),
            Err(VkBackendError::RecorderStateViolation(
                "duplicate_cbuf_binding"
            ))
        );
        assert_eq!(session.finish().unwrap().error_count, 0);
    }

    #[test]
    fn b5_injected_device_limits_and_vs_input_compatibility() {
        let mut lim = test_device_limits();
        lim.max_vertex_input_attributes = 2;
        lim.max_vertex_input_bindings = 1;
        lim.max_vertex_input_attribute_offset = 16;
        lim.max_vertex_input_binding_stride = 32;
        lim.max_framebuffer_width = 100;
        lim.max_framebuffer_height = 80;
        lim.max_image_dimension_2d = 90;
        lim.max_viewport_dimensions = [64, 48];
        lim.viewport_bounds_range = [-128.0, 127.0];

        // Vertex layout at exact max limits -> Ok.
        let ok_layout = pos_color_layout(); // 2 attrs, locations 0 & 1 (<2), offsets 0 & 16 (<=16), stride 32 (<=32)
        assert_eq!(ok_layout.validate_against(&lim), Ok(()));

        // Attr count = max + 1 (3 > 2) -> Err.
        let mut too_many_attrs = lim;
        too_many_attrs.max_vertex_input_attributes = 1;
        assert_eq!(
            ok_layout.validate_against(&too_many_attrs),
            Err(VkBackendError::RecorderStateViolation(
                "vertex_attr_count_exceeds_limit"
            ))
        );

        // Location == max (location 2 >= 2) -> Err.
        let bad_loc = Maxwell3dVertexLayout::single_stream(
            16,
            vec![Maxwell3dVertexAttribute {
                location: 2,
                binding: 0,
                format: Maxwell3dVertexFormat::Float4,
                offset: 0,
            }],
        );
        assert_eq!(
            bad_loc.validate_against(&lim),
            Err(VkBackendError::RecorderStateViolation(
                "vertex_attr_location_exceeds_limit"
            ))
        );

        // Offset == max + 1 (17 > 16) -> Err.
        let mut lim_big_stride = lim;
        lim_big_stride.max_vertex_input_binding_stride = 64;
        let bad_off = Maxwell3dVertexLayout::single_stream(
            40,
            vec![Maxwell3dVertexAttribute {
                location: 0,
                binding: 0,
                format: Maxwell3dVertexFormat::Float4,
                offset: 17,
            }],
        );
        assert_eq!(
            bad_off.validate_against(&lim_big_stride),
            Err(VkBackendError::RecorderStateViolation(
                "vertex_attr_offset_exceeds_limit"
            ))
        );

        // Stride == max + 1 (33 > 32) -> Err.
        let bad_stride = Maxwell3dVertexLayout::single_stream(
            33,
            vec![Maxwell3dVertexAttribute {
                location: 0,
                binding: 0,
                format: Maxwell3dVertexFormat::Float4,
                offset: 0,
            }],
        );
        assert_eq!(
            bad_stride.validate_against(&lim),
            Err(VkBackendError::RecorderStateViolation(
                "vertex_stride_exceeds_limit"
            ))
        );

        // max_vertex_input_bindings == 0: empty attrs ok, non-empty attrs err.
        let mut zero_bind = lim;
        zero_bind.max_vertex_input_bindings = 0;
        let empty_layout = Maxwell3dVertexLayout::default();
        assert_eq!(empty_layout.validate_against(&zero_bind), Ok(()));
        assert_eq!(
            pos_only_layout().validate_against(&zero_bind),
            Err(VkBackendError::RecorderStateViolation(
                "vertex_binding_count_exceeds_limit"
            ))
        );

        // VS input compatibility.
        assert_eq!(
            validate_vs_inputs_against_layout(
                &[AttrId::Position(0), AttrId::Generic(0, 0)],
                &pos_only_layout()
            ),
            Ok(())
        );
        assert_eq!(
            validate_vs_inputs_against_layout(&[AttrId::Generic(1, 0)], &pos_only_layout()),
            Err(VkBackendError::RecorderStateViolation(
                "vs_input_missing_from_vertex_layout"
            ))
        );
    }

    #[test]
    fn b5_injected_target_and_viewport_limits() {
        let mut lim = test_device_limits();
        lim.max_framebuffer_width = 100;
        lim.max_framebuffer_height = 80;
        lim.max_image_dimension_2d = 90;
        lim.max_viewport_dimensions = [64, 48];
        lim.viewport_bounds_range = [-128.0, 127.0];

        // Target dimensions: min(fb_w=100, img2d=90)=90, min(fb_h=80, img2d=90)=80.
        assert_eq!(lim.validate_target_dimensions(90, 80), Ok(()));
        assert_eq!(
            lim.validate_target_dimensions(0, 80),
            Err(VkBackendError::InvalidSwapchainExtent {
                width: 0,
                height: 80
            })
        );
        assert_eq!(
            lim.validate_target_dimensions(90, 0),
            Err(VkBackendError::InvalidSwapchainExtent {
                width: 90,
                height: 0
            })
        );
        assert_eq!(
            lim.validate_target_dimensions(91, 80),
            Err(VkBackendError::InvalidSwapchainExtent {
                width: 91,
                height: 80
            })
        );
        assert_eq!(
            lim.validate_target_dimensions(90, 81),
            Err(VkBackendError::InvalidSwapchainExtent {
                width: 90,
                height: 81
            })
        );

        // Viewport dims and bounds: exact boundaries accepted, +1 / -1 / f32::MAX / NaN rejected.
        let vp_ok = Maxwell3dViewport {
            x: -128.0,
            y: -128.0,
            width: 64.0,
            height: 48.0,
            min_depth: 0.0,
            max_depth: 1.0,
        };
        assert!(vp_ok.to_vk_against(&lim).is_ok());
        let vp_right_edge = Maxwell3dViewport {
            x: 63.0,
            y: 79.0,
            width: 64.0,
            height: 48.0,
            min_depth: 0.0,
            max_depth: 1.0,
        };
        assert!(vp_right_edge.to_vk_against(&lim).is_ok());
        // Negative-height Y-flipped viewports at exact bounds: y = max_b, y + h = min_b.
        let vp_neg_top = Maxwell3dViewport {
            x: -128.0,
            y: 127.0,
            width: 64.0,
            height: -48.0,
            min_depth: 0.0,
            max_depth: 1.0,
        };
        assert!(vp_neg_top.to_vk_against(&lim).is_ok());
        let vp_neg_bottom = Maxwell3dViewport {
            x: -128.0,
            y: -80.0,
            width: 64.0,
            height: -48.0,
            min_depth: 0.0,
            max_depth: 1.0,
        };
        assert!(vp_neg_bottom.to_vk_against(&lim).is_ok());
        // Oversized width/height clamp to max_viewport_dimensions ([D3]).
        let clamped_w = Maxwell3dViewport {
            width: 65.0,
            ..vp_ok
        }
        .to_vk_against(&lim)
        .unwrap();
        assert_eq!(clamped_w.width, 64.0);
        let clamped_h = Maxwell3dViewport {
            height: 49.0,
            ..vp_ok
        }
        .to_vk_against(&lim)
        .unwrap();
        assert_eq!(clamped_h.height, 48.0);
        let clamped_neg_h = Maxwell3dViewport {
            height: -49.0,
            ..vp_neg_top
        }
        .to_vk_against(&lim)
        .unwrap();
        assert_eq!(clamped_neg_h.height, -48.0);

        for bad_vp in [
            Maxwell3dViewport {
                width: 0.0,
                ..vp_ok
            },
            Maxwell3dViewport {
                height: 0.0,
                ..vp_ok
            },
            Maxwell3dViewport {
                height: f32::NAN,
                ..vp_ok
            },
            Maxwell3dViewport { x: -129.0, ..vp_ok },
            Maxwell3dViewport { y: -129.0, ..vp_ok },
            Maxwell3dViewport {
                y: 128.0,
                ..vp_neg_top
            },
            Maxwell3dViewport {
                y: -81.0,
                ..vp_neg_bottom
            },
            Maxwell3dViewport {
                x: 64.0,
                ..vp_right_edge
            },
            Maxwell3dViewport {
                y: 80.0,
                ..vp_right_edge
            },
            Maxwell3dViewport {
                x: f32::MAX,
                ..vp_ok
            },
            Maxwell3dViewport {
                x: f32::NAN,
                ..vp_ok
            },
        ] {
            assert_eq!(
                bad_vp.to_vk_against(&lim).err(),
                Some(VkBackendError::RecorderStateViolation("invalid_viewport"))
            );
        }
    }

    #[test]
    fn rtx_b5_rejects_missing_vs_input_and_oversized_target_before_vulkan() {
        let policies = PolicySet::resolve(&[], None).effective;
        let bad_cfg = Maxwell3dSessionConfig::from_policy_set(
            u32::MAX,
            16,
            PixelFormat::Rgba8Unorm,
            &policies,
        );
        assert_eq!(
            Maxwell3dVkSession::new(val_ctx(), &bad_cfg).unwrap_err(),
            VkBackendError::InvalidSwapchainExtent {
                width: u32::MAX,
                height: 16
            }
        );

        let mut session = new_session(16, 16, PixelFormat::Rgba8Unorm);
        session.clear_color([0.0, 0.0, 0.0, 1.0]).unwrap();
        // VS reads Generic0 AND Generic1, but vertex_layout only supplies location 0.
        let vs = vs_cbuf_transform_and_color();
        let fs = fs_interpolated_color();
        let layout = pos_only_layout();
        let verts = fullscreen_triangle_verts();
        let desc = Maxwell3dDrawDesc {
            vs_bytecode: &vs,
            gs_bytecode: None,
            fs_bytecode: &fs,
            topology: Maxwell3dTopology::TriangleList,
            vertex_layout: &layout,
            vertex_buffers: &[(0, &verts)],
            cbufs: &[],
            viewport: Maxwell3dViewport::full_target(16, 16).unwrap(),
            scissor: Maxwell3dScissor::full_target(16, 16),
            depth_state: DepthState::default(),
            stencil_state: StencilState::default(),
            blend_state: BlendState::default(),
            rasterizer_state: RasterizerState::default(),
        };
        // Missing VS input attribute defaults to (0, 0, 0, 1) rather than failing vertex layout;
        // empty cbufs still fail closed before Vulkan draw.
        assert_eq!(
            session.draw_arrays(&desc, 3, 0),
            Err(VkBackendError::RecorderStateViolation(
                "missing_cbuf_binding"
            ))
        );
        assert_eq!(session.pipeline_cache_len(), 1);
        assert_eq!(session.finish().unwrap().error_count, 0);
    }

    #[test]
    fn rtx_b3_f2i_dynamic_cbuf_saturation_exact_readback() {
        let mut session = new_session(4, 4, PixelFormat::Rgba8Unorm);
        session.clear_color([0.0, 0.0, 0.0, 1.0]).unwrap();

        let vs = vs_passthrough_pos();
        let layout = pos_only_layout();
        let verts = fullscreen_triangle_verts();
        let fs_signed = fs_pack_r4_to_rgba8(&[enc_ldc_b32(5, 0, 0x00), enc_f2i_reg(4, 5, true)]);
        let fs_unsigned = fs_pack_r4_to_rgba8(&[enc_ldc_b32(5, 0, 0x00), enc_f2i_reg(4, 5, false)]);

        let s32_cases: [(u32, u32); 6] = [
            (0x4F00_0000, 0x7FFF_FFFF),                 // 2^31
            (0x4EFF_FFFF, 0x7FFF_FF80),                 // 2^31 - 128
            (0xCF00_0000, 0x8000_0000),                 // -2^31
            (f32::INFINITY.to_bits(), 0x7FFF_FFFF),     // +Inf
            (f32::NEG_INFINITY.to_bits(), 0x8000_0000), // -Inf
            (f32::NAN.to_bits(), 0x0000_0000),          // NaN
        ];
        for (in_bits, expected) in s32_cases {
            let cbuf = encode_u32s(&[in_bits, 0, 0, 0]);
            let desc = Maxwell3dDrawDesc {
                vs_bytecode: &vs,
                gs_bytecode: None,
                fs_bytecode: &fs_signed,
                topology: Maxwell3dTopology::TriangleList,
                vertex_layout: &layout,
                vertex_buffers: &[(0, &verts)],
                cbufs: &[(ShaderStage::Fragment, 0, &cbuf)],
                viewport: Maxwell3dViewport::full_target(4, 4).unwrap(),
                scissor: Maxwell3dScissor::full_target(4, 4),
                depth_state: DepthState::default(),
                stencil_state: StencilState::default(),
                blend_state: BlendState::default(),
                rasterizer_state: RasterizerState::default(),
            };
            session.draw_arrays(&desc, 3, 0).unwrap();
            let rgba = session.readback_rgba().unwrap();
            let got = u32::from_le_bytes(pixel_at(&rgba, 4, 2, 2));
            assert_eq!(
                got, expected,
                "F2I.S32(0x{in_bits:08X}) got 0x{got:08X}, expected 0x{expected:08X}"
            );
        }

        let u32_cases: [(u32, u32); 6] = [
            (0x4F80_0000, 0xFFFF_FFFF),                 // 2^32
            (0x4F7F_FFFF, 0xFFFF_FF00),                 // 2^32 - 256
            ((-1.0f32).to_bits(), 0x0000_0000),         // -1.0
            (f32::NEG_INFINITY.to_bits(), 0x0000_0000), // -Inf
            (f32::NAN.to_bits(), 0x0000_0000),          // NaN
            (f32::INFINITY.to_bits(), 0xFFFF_FFFF),     // +Inf
        ];
        for (in_bits, expected) in u32_cases {
            let cbuf = encode_u32s(&[in_bits, 0, 0, 0]);
            let desc = Maxwell3dDrawDesc {
                vs_bytecode: &vs,
                gs_bytecode: None,
                fs_bytecode: &fs_unsigned,
                topology: Maxwell3dTopology::TriangleList,
                vertex_layout: &layout,
                vertex_buffers: &[(0, &verts)],
                cbufs: &[(ShaderStage::Fragment, 0, &cbuf)],
                viewport: Maxwell3dViewport::full_target(4, 4).unwrap(),
                scissor: Maxwell3dScissor::full_target(4, 4),
                depth_state: DepthState::default(),
                stencil_state: StencilState::default(),
                blend_state: BlendState::default(),
                rasterizer_state: RasterizerState::default(),
            };
            session.draw_arrays(&desc, 3, 0).unwrap();
            let rgba = session.readback_rgba().unwrap();
            let got = u32::from_le_bytes(pixel_at(&rgba, 4, 2, 2));
            assert_eq!(
                got, expected,
                "F2I.U32(0x{in_bits:08X}) got 0x{got:08X}, expected 0x{expected:08X}"
            );
        }
        assert_eq!(session.finish().unwrap().error_count, 0);
    }

    #[test]
    fn rtx_b4_bfe_bfi_dynamic_cbuf_edge_cases_exact_readback() {
        let mut session = new_session(4, 4, PixelFormat::Rgba8Unorm);
        session.clear_color([0.0, 0.0, 0.0, 1.0]).unwrap();

        let vs = vs_passthrough_pos();
        let layout = pos_only_layout();
        let verts = fullscreen_triangle_verts();
        let fs_bfe_s = fs_pack_r4_to_rgba8(&[
            enc_ldc_b32(5, 0, 0x00),
            enc_ldc_b32(6, 0, 0x04),
            enc_bfe_reg(4, 5, 6, true),
        ]);
        let fs_bfe_u = fs_pack_r4_to_rgba8(&[
            enc_ldc_b32(5, 0, 0x00),
            enc_ldc_b32(6, 0, 0x04),
            enc_bfe_reg(4, 5, 6, false),
        ]);
        let fs_bfi = fs_pack_r4_to_rgba8(&[
            enc_ldc_b32(5, 0, 0x00), // base
            enc_ldc_b32(6, 0, 0x04), // insert
            enc_ldc_b32(7, 0, 0x08), // pack = (count << 8) | offset
            enc_bfi_reg(4, 6, 7, 5),
        ]);

        let bfe_cases: [(u32, u32, u32, u32); 4] = [
            (32, 8, 0xFFFF_FFFF, 0x0000_0000),
            (31, 8, 0xFFFF_FFFF, 0x0000_0001),
            (32, 0, 0x0000_0000, 0x0000_0000),
            (24, 16, 0xFFFF_FF80, 0x0000_0080),
        ];
        for (offset, count, exp_s, exp_u) in bfe_cases {
            let pack = (count << 8) | offset;
            let cbuf = encode_u32s(&[0x8000_0000, pack, 0, 0]);
            for (fs, expected, label) in
                [(&fs_bfe_s, exp_s, "BFE.S32"), (&fs_bfe_u, exp_u, "BFE.U32")]
            {
                let desc = Maxwell3dDrawDesc {
                    vs_bytecode: &vs,
                    gs_bytecode: None,
                    fs_bytecode: fs,
                    topology: Maxwell3dTopology::TriangleList,
                    vertex_layout: &layout,
                    vertex_buffers: &[(0, &verts)],
                    cbufs: &[(ShaderStage::Fragment, 0, &cbuf)],
                    viewport: Maxwell3dViewport::full_target(4, 4).unwrap(),
                    scissor: Maxwell3dScissor::full_target(4, 4),
                    depth_state: DepthState::default(),
                    stencil_state: StencilState::default(),
                    blend_state: BlendState::default(),
                    rasterizer_state: RasterizerState::default(),
                };
                session.draw_arrays(&desc, 3, 0).unwrap();
                let rgba = session.readback_rgba().unwrap();
                let got = u32::from_le_bytes(pixel_at(&rgba, 4, 2, 2));
                assert_eq!(
                    got, expected,
                    "{label}(off={offset}, cnt={count}) got 0x{got:08X}, expected 0x{expected:08X}"
                );
            }
        }

        let insert_cases: [(u32, u32, u32); 4] = [
            (33, 8, 0x1234_5678),
            (32, 8, 0x1234_5678),
            (31, 8, 0x9234_5678),
            (0, 32, 0xABCD_EF01),
        ];
        for (offset, count, expected) in insert_cases {
            let pack = (count << 8) | offset;
            let cbuf = encode_u32s(&[0x1234_5678, 0xABCD_EF01, pack, 0]);
            let desc = Maxwell3dDrawDesc {
                vs_bytecode: &vs,
                gs_bytecode: None,
                fs_bytecode: &fs_bfi,
                topology: Maxwell3dTopology::TriangleList,
                vertex_layout: &layout,
                vertex_buffers: &[(0, &verts)],
                cbufs: &[(ShaderStage::Fragment, 0, &cbuf)],
                viewport: Maxwell3dViewport::full_target(4, 4).unwrap(),
                scissor: Maxwell3dScissor::full_target(4, 4),
                depth_state: DepthState::default(),
                stencil_state: StencilState::default(),
                blend_state: BlendState::default(),
                rasterizer_state: RasterizerState::default(),
            };
            session.draw_arrays(&desc, 3, 0).unwrap();
            let rgba = session.readback_rgba().unwrap();
            let got = u32::from_le_bytes(pixel_at(&rgba, 4, 2, 2));
            assert_eq!(
                got, expected,
                "BFI(off={offset}, cnt={count}) got 0x{got:08X}, expected 0x{expected:08X}"
            );
        }
        assert_eq!(session.finish().unwrap().error_count, 0);
    }

    #[test]
    fn rtx_d_w8b_3_bounded_prefetch_queue_drops_cleanly_without_poison() {
        let policies = PolicySet::resolve(&[], Some("async_pipeline_compile=graphics")).effective;
        let mut cfg =
            Maxwell3dSessionConfig::from_policy_set(16, 16, PixelFormat::Rgba8Unorm, &policies);
        cfg.max_prefetch_queue_depth = 0;
        let mut session = Maxwell3dVkSession::new(val_ctx(), &cfg).unwrap();
        session.clear_color([0.0, 0.0, 0.0, 1.0]).unwrap();

        let vs = vs_passthrough_pos();
        let fs = fs_solid_color(0.0, 1.0, 0.0, 1.0);
        let layout = pos_only_layout();
        assert_eq!(session.prefetch_queue_full_drops(), 0);
        session
            .prefetch_pipeline(PipelineCompileRequest {
                vs_bytecode: vs.clone(),
                gs_bytecode: None,
                fs_bytecode: fs.clone(),
                target_format: MaxwellRtFormat::A8B8G8R8Unorm,
                depth_format: MaxwellDepthFormat::D32SfloatS8Uint,
                topology: Maxwell3dTopology::TriangleList,
                vertex_layout: layout.clone(),
                depth_state: DepthState::default(),
                stencil_state: StencilState::default(),
                blend_state: BlendState::default(),
                rasterizer_state: RasterizerState::default(),
            })
            .unwrap();
        assert_eq!(session.prefetch_queue_full_drops(), 1);
        session
            .prefetch_pipeline(PipelineCompileRequest {
                vs_bytecode: vs.clone(),
                gs_bytecode: None,
                fs_bytecode: fs.clone(),
                target_format: MaxwellRtFormat::A8B8G8R8Unorm,
                depth_format: MaxwellDepthFormat::D32SfloatS8Uint,
                topology: Maxwell3dTopology::TriangleList,
                vertex_layout: layout.clone(),
                depth_state: DepthState::default(),
                stencil_state: StencilState::default(),
                blend_state: BlendState::default(),
                rasterizer_state: RasterizerState::default(),
            })
            .unwrap();
        assert_eq!(session.prefetch_queue_full_drops(), 2);
        assert_eq!(session.pipeline_cache_len(), 0);

        // Dropping the prefetch did not poison the cache: subsequent draw compiles and renders cleanly.
        let verts = fullscreen_triangle_verts();
        let desc = Maxwell3dDrawDesc {
            vs_bytecode: &vs,
            gs_bytecode: None,
            fs_bytecode: &fs,
            topology: Maxwell3dTopology::TriangleList,
            vertex_layout: &layout,
            vertex_buffers: &[(0, &verts)],
            cbufs: &[],
            viewport: Maxwell3dViewport::full_target(16, 16).unwrap(),
            scissor: Maxwell3dScissor::full_target(16, 16),
            depth_state: DepthState::default(),
            stencil_state: StencilState::default(),
            blend_state: BlendState::default(),
            rasterizer_state: RasterizerState::default(),
        };
        session.draw_arrays(&desc, 3, 0).unwrap();
        let rgba = session.readback_rgba().unwrap();
        assert_eq!(pixel_at(&rgba, 16, 8, 8), [0, 255, 0, 255]);
        assert_eq!(session.finish().unwrap().error_count, 0);
    }

    fn enc_texs_rgba_2d(dest_a: u8, dest_b: u8, reg_u: u8, reg_v: u8, cbuf_word_off: u16) -> u64 {
        (0xD000u64 << 48)
            | (1u64 << 59)
            | (1u64 << 53)
            | (4u64 << 50)
            | (u64::from(cbuf_word_off & 0x1FFF) << 36)
            | (u64::from(dest_b) << 28)
            | (u64::from(reg_v) << 20)
            | PRED_PT
            | (u64::from(reg_u) << 8)
            | u64::from(dest_a)
    }

    fn vs_pos_uv() -> Vec<u8> {
        let hdr = MaxwellHeader::synthetic_vertex(&[(0, 0xF), (1, 0x3)], 0xF, &[(0, 0x3)]);
        build_stream(
            hdr,
            &[
                enc_ald(0, 0x80, 3), // R0..R3 = Generic0 (pos)
                enc_ald(4, 0x90, 1), // R4..R5 = Generic1.xy (uv)
                enc_ast(0, 0x70, 3), // Position = R0..R3
                enc_ast(4, 0x80, 1), // Generic0.xy = R4..R5
                enc_exit(),
            ],
        )
    }

    fn fs_sample_texs_slot0() -> Vec<u8> {
        let hdr = MaxwellHeader::synthetic_fragment(
            &[(0, [PixelImap::Perspective; 4])],
            0x0000_000F,
            false,
        );
        build_stream(
            hdr,
            &[
                enc_ipa(4, 32),                  // R4 = Generic0.x (u)
                enc_ipa(5, 33),                  // R5 = Generic0.y (v)
                enc_texs_rgba_2d(0, 2, 4, 5, 0), // R0..R3 = TEXS.2D(R4, R5, slot 0)
                enc_exit(),
            ],
        )
    }

    fn pos_uv_layout() -> Maxwell3dVertexLayout {
        Maxwell3dVertexLayout::single_stream(
            24,
            vec![
                Maxwell3dVertexAttribute {
                    location: 0,
                    binding: 0,
                    format: Maxwell3dVertexFormat::Float4,
                    offset: 0,
                },
                Maxwell3dVertexAttribute {
                    location: 1,
                    binding: 0,
                    format: Maxwell3dVertexFormat::Float2,
                    offset: 16,
                },
            ],
        )
    }

    #[test]
    fn rtx_stage2_texs_2d_checkerboard_sampling_and_slot_replacement() {
        let mut session = new_session(16, 16, PixelFormat::Rgba8Unorm);
        session
            .clear_target(Some([0.0, 0.0, 0.0, 1.0]), Some(1.0))
            .unwrap();

        // 2x2 RGBA8 checkerboard: TL=Red, TR=Green, BL=Blue, BR=Yellow.
        let checker: [u8; 16] = [
            255, 0, 0, 255, 0, 255, 0, 255, // row 0 (v in [0, 0.5))
            0, 0, 255, 255, 255, 255, 0, 255, // row 1 (v in [0.5, 1])
        ];
        session
            .upload_texture_2d(
                ShaderStage::Fragment,
                0,
                &Maxwell3dTexture2dUpload {
                    width: 2,
                    height: 2,
                    format: PixelFormat::Rgba8Unorm,
                    pixels: &checker,
                    sampler: Maxwell3dSamplerConfig {
                        min_filter: Maxwell3dFilter::Nearest,
                        mag_filter: Maxwell3dFilter::Nearest,
                        address_u: Maxwell3dAddressMode::ClampToEdge,
                        address_v: Maxwell3dAddressMode::ClampToEdge,
                        ..Maxwell3dSamplerConfig::default()
                    },
                },
            )
            .unwrap();

        let vs = vs_pos_uv();
        let fs = fs_sample_texs_slot0();
        let layout = pos_uv_layout();
        let verts = encode_f32s(&[
            -1.0, -1.0, 0.0, 1.0, 0.0, 0.0, //
            1.0, -1.0, 0.0, 1.0, 1.0, 0.0, //
            1.0, 1.0, 0.0, 1.0, 1.0, 1.0, //
            -1.0, -1.0, 0.0, 1.0, 0.0, 0.0, //
            1.0, 1.0, 0.0, 1.0, 1.0, 1.0, //
            -1.0, 1.0, 0.0, 1.0, 0.0, 1.0, //
        ]);
        let desc = Maxwell3dDrawDesc {
            vs_bytecode: &vs,
            gs_bytecode: None,
            fs_bytecode: &fs,
            topology: Maxwell3dTopology::TriangleList,
            vertex_layout: &layout,
            vertex_buffers: &[(0, &verts)],
            cbufs: &[],
            viewport: Maxwell3dViewport::full_target(16, 16).unwrap(),
            scissor: Maxwell3dScissor::full_target(16, 16),
            depth_state: DepthState::default(),
            stencil_state: StencilState::default(),
            blend_state: BlendState::default(),
            rasterizer_state: RasterizerState::default(),
        };
        session.draw_arrays(&desc, 6, 0).unwrap();

        let rgba = session.readback_rgba().unwrap();
        assert_eq!(pixel_at(&rgba, 16, 4, 4), [255, 0, 0, 255]);
        assert_eq!(pixel_at(&rgba, 16, 12, 4), [0, 255, 0, 255]);
        assert_eq!(pixel_at(&rgba, 16, 4, 12), [0, 0, 255, 255]);
        assert_eq!(pixel_at(&rgba, 16, 12, 12), [255, 255, 0, 255]);

        // Replace Fragment slot 0 with a 1x1 BGRA8 cyan texture -> RGBA [0, 255, 255, 255].
        let bgra_cyan: [u8; 4] = [255, 255, 0, 255];
        session
            .upload_texture_2d(
                ShaderStage::Fragment,
                0,
                &Maxwell3dTexture2dUpload {
                    width: 1,
                    height: 1,
                    format: PixelFormat::Bgra8Unorm,
                    pixels: &bgra_cyan,
                    sampler: Maxwell3dSamplerConfig {
                        min_filter: Maxwell3dFilter::Linear,
                        mag_filter: Maxwell3dFilter::Linear,
                        address_u: Maxwell3dAddressMode::Repeat,
                        address_v: Maxwell3dAddressMode::MirroredRepeat,
                        ..Maxwell3dSamplerConfig::default()
                    },
                },
            )
            .unwrap();
        session.draw_arrays(&desc, 6, 0).unwrap();
        assert_eq!(session.pipeline_cache_hits(), 1);
        let rgba2 = session.readback_rgba().unwrap();
        assert_eq!(pixel_at(&rgba2, 16, 8, 8), [0, 255, 255, 255]);

        let pipe = session
            .get_or_compile_pipeline(
                &vs,
                None,
                None,
                &fs,
                Maxwell3dTopology::TriangleList,
                &layout,
                DepthState::default(),
                StencilState::default(),
                &[BlendState::default()],
                RasterizerState::default(),
            )
            .unwrap();
        let dbg = format!("{pipe:?}");
        assert!(
            dbg.contains("Maxwell3dVkPipeline")
                && dbg.contains("cbuf_count")
                && dbg.contains("tex2d_count: 1"),
            "unexpected pipeline debug format: {dbg}"
        );

        let report = session.finish().unwrap();
        assert_eq!(report.error_count, 0);
    }

    #[test]
    fn rtx_clear_target_depth_occlusion_and_alpha_blending() {
        let mut session = new_session(32, 32, PixelFormat::Rgba8Unorm);
        session.clear_target(None, None).unwrap();
        session
            .clear_target(Some([0.0, 0.0, 0.0, 1.0]), Some(1.0))
            .unwrap();

        let vs = vs_passthrough_pos();
        let fs_red = fs_solid_color(1.0, 0.0, 0.0, 1.0);
        let fs_blue = fs_solid_color(0.0, 0.0, 1.0, 1.0);
        let fs_green_half = fs_solid_color(0.0, 1.0, 0.0, 0.5);
        let layout = pos_only_layout();

        let depth_less_write = DepthState {
            test_enable: true,
            write_enable: true,
            compare_op: CompareOp::Less,
            ..DepthState::default()
        };
        let depth_less_readonly = DepthState {
            test_enable: true,
            write_enable: false,
            compare_op: CompareOp::Less,
            ..DepthState::default()
        };

        // Draw 1: near red quad at z = 0.25 covering left 75% (x in [-1.0, 0.5]).
        let near_verts = encode_f32s(&[
            -1.0, -1.0, 0.25, 1.0, //
            0.5, -1.0, 0.25, 1.0, //
            0.5, 1.0, 0.25, 1.0, //
            -1.0, -1.0, 0.25, 1.0, //
            0.5, 1.0, 0.25, 1.0, //
            -1.0, 1.0, 0.25, 1.0, //
        ]);
        let desc_near = Maxwell3dDrawDesc {
            vs_bytecode: &vs,
            gs_bytecode: None,
            fs_bytecode: &fs_red,
            topology: Maxwell3dTopology::TriangleList,
            vertex_layout: &layout,
            vertex_buffers: &[(0, &near_verts)],
            cbufs: &[],
            viewport: Maxwell3dViewport::full_target(32, 32).unwrap(),
            scissor: Maxwell3dScissor::full_target(32, 32),
            depth_state: depth_less_write,
            stencil_state: StencilState::default(),
            blend_state: BlendState::default(),
            rasterizer_state: RasterizerState::default(),
        };
        session.draw_arrays(&desc_near, 6, 0).unwrap();

        // Draw 2: far blue fullscreen triangle at z = 0.75 (occluded on left by z=0.25, visible on right).
        let far_verts = encode_f32s(&[
            -1.0, -1.0, 0.75, 1.0, //
            3.0, -1.0, 0.75, 1.0, //
            -1.0, 3.0, 0.75, 1.0, //
        ]);
        let desc_far = Maxwell3dDrawDesc {
            fs_bytecode: &fs_blue,
            vertex_buffers: &[(0, &far_verts)],
            ..desc_near
        };
        session.draw_arrays(&desc_far, 3, 0).unwrap();

        let rgba_depth = session.readback_rgba().unwrap();
        assert_eq!(pixel_at(&rgba_depth, 32, 8, 16), [255, 0, 0, 255]);
        assert_eq!(pixel_at(&rgba_depth, 32, 28, 16), [0, 0, 255, 255]);

        // Draw 3: semi-transparent green overlay at z = 0.10 (passes Less over both 0.25 and 0.75).
        let blend_verts = encode_f32s(&[
            -1.0, -1.0, 0.10, 1.0, //
            3.0, -1.0, 0.10, 1.0, //
            -1.0, 3.0, 0.10, 1.0, //
        ]);
        let blend_state = BlendState {
            enable: true,
            src_color: BlendFactor::SrcAlpha,
            dst_color: BlendFactor::OneMinusSrcAlpha,
            color_op: BlendOp::Add,
            src_alpha: BlendFactor::One,
            dst_alpha: BlendFactor::OneMinusSrcAlpha,
            alpha_op: BlendOp::Add,
            color_write_mask: 0x0F,
        };
        let desc_blend = Maxwell3dDrawDesc {
            fs_bytecode: &fs_green_half,
            vertex_buffers: &[(0, &blend_verts)],
            depth_state: depth_less_readonly,
            blend_state,
            ..desc_near
        };
        session.draw_arrays(&desc_blend, 3, 0).unwrap();

        let rgba_blended = session.readback_rgba().unwrap();
        let left = pixel_at(&rgba_blended, 32, 8, 16);
        assert!(
            (126..=129).contains(&left[0])
                && (126..=129).contains(&left[1])
                && left[2] == 0
                && left[3] == 255,
            "expected 50% green over red, got {left:?}"
        );
        let right = pixel_at(&rgba_blended, 32, 28, 16);
        assert!(
            right[0] == 0
                && (126..=129).contains(&right[1])
                && (126..=129).contains(&right[2])
                && right[3] == 255,
            "expected 50% green over blue, got {right:?}"
        );

        let report = session.finish().unwrap();
        assert_eq!(report.error_count, 0);
    }

    #[test]
    fn rtx_negative_vuid_guards_for_textures_depth_and_clear() {
        let mut session = new_session(16, 16, PixelFormat::Rgba8Unorm);

        let px16 = vec![0u8; 16];
        let base_upload = Maxwell3dTexture2dUpload {
            width: 2,
            height: 2,
            format: PixelFormat::Rgba8Unorm,
            pixels: &px16,
            sampler: Maxwell3dSamplerConfig::default(),
        };
        let bad_uploads = [
            (
                ShaderStage::Compute,
                0,
                base_upload,
                VkBackendError::RecorderStateViolation("unsupported_texture_2d_stage"),
            ),
            (
                ShaderStage::Fragment,
                0,
                Maxwell3dTexture2dUpload {
                    width: 0,
                    ..base_upload
                },
                VkBackendError::RecorderStateViolation("texture_2d_invalid_dimensions"),
            ),
            (
                ShaderStage::Fragment,
                0,
                Maxwell3dTexture2dUpload {
                    width: u32::MAX,
                    height: 1,
                    ..base_upload
                },
                VkBackendError::RecorderStateViolation("texture_2d_invalid_dimensions"),
            ),
            (
                ShaderStage::Fragment,
                0,
                Maxwell3dTexture2dUpload {
                    pixels: &px16[..12],
                    ..base_upload
                },
                VkBackendError::RecorderStateViolation("texture_2d_pixel_size_mismatch"),
            ),
            (
                ShaderStage::Fragment,
                MAX_TEXTURE_2D_SLOTS,
                base_upload,
                VkBackendError::RecorderStateViolation("texture_2d_slot_out_of_range"),
            ),
            (
                ShaderStage::Fragment,
                0,
                Maxwell3dTexture2dUpload {
                    format: PixelFormat::Rgb565Unorm,
                    ..base_upload
                },
                VkBackendError::UnsupportedSwapchainFormat(PixelFormat::Rgb565Unorm),
            ),
        ];
        for (stage, slot, upload, expected) in bad_uploads {
            assert_eq!(
                session.upload_texture_2d(stage, slot, &upload),
                Err(expected)
            );
        }

        for bad_depth in [-0.1, 1.5, f32::NAN] {
            assert_eq!(
                session.clear_target(None, Some(bad_depth)),
                Err(VkBackendError::RecorderStateViolation(
                    "invalid_clear_depth"
                ))
            );
        }

        session.clear_color([0.0, 0.0, 0.0, 1.0]).unwrap();
        let vs = vs_passthrough_pos();
        let fs = fs_solid_color(1.0, 1.0, 1.0, 1.0);
        let layout = pos_only_layout();
        let verts = encode_f32s(&[
            -1.0, -1.0, 0.5, 1.0, //
            3.0, -1.0, 0.5, 1.0, //
            -1.0, 3.0, 0.5, 1.0, //
        ]);
        let depth_desc = Maxwell3dDrawDesc {
            vs_bytecode: &vs,
            gs_bytecode: None,
            fs_bytecode: &fs,
            topology: Maxwell3dTopology::TriangleList,
            vertex_layout: &layout,
            vertex_buffers: &[(0, &verts)],
            cbufs: &[],
            viewport: Maxwell3dViewport::full_target(16, 16).unwrap(),
            scissor: Maxwell3dScissor::full_target(16, 16),
            depth_state: DepthState {
                test_enable: true,
                write_enable: true,
                compare_op: CompareOp::Less,
                ..DepthState::default()
            },
            stencil_state: StencilState::default(),
            blend_state: BlendState::default(),
            rasterizer_state: RasterizerState::default(),
        };
        assert_eq!(
            session.draw_arrays(&depth_desc, 3, 0),
            Err(VkBackendError::RecorderStateViolation(
                "draw_uninitialized_depth"
            ))
        );

        let vs_uv = vs_pos_uv();
        let fs_tex = fs_sample_texs_slot0();
        let uv_layout = pos_uv_layout();
        let uv_verts = encode_f32s(&[
            -1.0, -1.0, 0.0, 1.0, 0.0, 0.0, //
            3.0, -1.0, 0.0, 1.0, 2.0, 0.0, //
            -1.0, 3.0, 0.0, 1.0, 0.0, 2.0, //
        ]);
        let tex_desc = Maxwell3dDrawDesc {
            vs_bytecode: &vs_uv,
            gs_bytecode: None,
            fs_bytecode: &fs_tex,
            topology: Maxwell3dTopology::TriangleList,
            vertex_layout: &uv_layout,
            vertex_buffers: &[(0, &uv_verts)],
            cbufs: &[],
            viewport: Maxwell3dViewport::full_target(16, 16).unwrap(),
            scissor: Maxwell3dScissor::full_target(16, 16),
            depth_state: DepthState::default(),
            stencil_state: StencilState::default(),
            blend_state: BlendState::default(),
            rasterizer_state: RasterizerState::default(),
        };
        assert_eq!(
            session.draw_arrays(&tex_desc, 3, 0),
            Err(VkBackendError::RecorderStateViolation(
                "missing_texture_2d_binding"
            ))
        );

        let report = session.finish().unwrap();
        assert_eq!(report.error_count, 0);
    }

    #[test]
    fn d1_d2_pipeline_key_normalizes_color_mask_and_device_limits_cap_textures() {
        let vs = vs_passthrough_pos();
        let fs = fs_solid_color(1.0, 0.0, 0.0, 1.0);
        let layout = pos_only_layout();
        let limits = test_device_limits();
        let cfg = viberden_shader::TranslateConfig::default();

        let key_rgba = compute_pipeline_key(
            &vs,
            &fs,
            &[MaxwellRtFormat::A8B8G8R8Unorm],
            MaxwellDepthFormat::D32SfloatS8Uint,
            Maxwell3dTopology::TriangleList,
            &layout,
            DepthState::default(),
            StencilState::default(),
            &[BlendState {
                color_write_mask: 0x0F,
                ..BlendState::default()
            }],
            RasterizerState::default(),
            &limits,
            &cfg,
        )
        .unwrap();
        let key_all_bits = compute_pipeline_key(
            &vs,
            &fs,
            &[MaxwellRtFormat::A8B8G8R8Unorm],
            MaxwellDepthFormat::D32SfloatS8Uint,
            Maxwell3dTopology::TriangleList,
            &layout,
            DepthState::default(),
            StencilState::default(),
            &[BlendState {
                color_write_mask: 0xFF,
                ..BlendState::default()
            }],
            RasterizerState::default(),
            &limits,
            &cfg,
        )
        .unwrap();
        let key_rgb_only = compute_pipeline_key(
            &vs,
            &fs,
            &[MaxwellRtFormat::A8B8G8R8Unorm],
            MaxwellDepthFormat::D32SfloatS8Uint,
            Maxwell3dTopology::TriangleList,
            &layout,
            DepthState::default(),
            StencilState::default(),
            &[BlendState {
                color_write_mask: 0x07,
                ..BlendState::default()
            }],
            RasterizerState::default(),
            &limits,
            &cfg,
        )
        .unwrap();
        assert_eq!(key_rgba, key_all_bits);
        assert_eq!(key_all_bits.blend_states[0].color_write_mask, 0x0F);
        assert_ne!(key_rgba, key_rgb_only);

        let mut lim_a = test_device_limits();
        lim_a.max_per_stage_descriptor_samplers = 4;
        lim_a.max_per_stage_descriptor_sampled_images = 12;
        assert_eq!(lim_a.max_per_stage_combined_image_samplers(), 4);

        let mut lim_b = test_device_limits();
        lim_b.max_per_stage_descriptor_samplers = 12;
        lim_b.max_per_stage_descriptor_sampled_images = 6;
        assert_eq!(lim_b.max_per_stage_combined_image_samplers(), 6);
    }

    #[test]
    fn rtx_b1_depth_write_without_clear_does_not_initialize_depth() {
        let mut session = new_session(16, 16, PixelFormat::Rgba8Unorm);
        session.clear_color([0.0, 0.0, 0.0, 1.0]).unwrap();

        let vs = vs_passthrough_pos();
        let fs = fs_solid_color(0.0, 1.0, 0.0, 1.0);
        let layout = pos_only_layout();
        let verts = fullscreen_triangle_verts();
        let write_no_test = Maxwell3dDrawDesc {
            vs_bytecode: &vs,
            gs_bytecode: None,
            fs_bytecode: &fs,
            topology: Maxwell3dTopology::TriangleList,
            vertex_layout: &layout,
            vertex_buffers: &[(0, &verts)],
            cbufs: &[],
            viewport: Maxwell3dViewport::full_target(16, 16).unwrap(),
            scissor: Maxwell3dScissor::full_target(16, 16),
            depth_state: DepthState {
                test_enable: false,
                write_enable: true,
                compare_op: CompareOp::Less,
                ..DepthState::default()
            },
            stencil_state: StencilState::default(),
            blend_state: BlendState::default(),
            rasterizer_state: RasterizerState::default(),
        };
        session.draw_arrays(&write_no_test, 3, 0).unwrap();

        let test_after = Maxwell3dDrawDesc {
            depth_state: DepthState {
                test_enable: true,
                write_enable: false,
                compare_op: CompareOp::Less,
                ..DepthState::default()
            },
            ..write_no_test
        };
        assert_eq!(
            session.draw_arrays(&test_after, 3, 0),
            Err(VkBackendError::RecorderStateViolation(
                "draw_uninitialized_depth"
            ))
        );
        assert_eq!(session.finish().unwrap().error_count, 0);
    }

    #[test]
    fn rtx_upload_color_target_raw_and_invalidate_depth_target() {
        let mut session = new_session(4, 4, PixelFormat::Rgba8Unorm);
        assert_eq!(
            session.upload_color_target_raw(&[0u8; 60]),
            Err(VkBackendError::RecorderStateViolation(
                "color_upload_size_mismatch"
            ))
        );
        let mut pixels = vec![0u8; 4 * 4 * 4];
        pixels[0..4].copy_from_slice(&[11, 22, 33, 255]);
        // Upload from UNDEFINED layout, then again from COLOR_ATTACHMENT_OPTIMAL layout.
        session.upload_color_target_raw(&pixels).unwrap();
        pixels[4..8].copy_from_slice(&[44, 55, 66, 255]);
        session.upload_color_target_raw(&pixels).unwrap();
        let rb = session.readback_rgba().unwrap();
        assert_eq!(&rb[0..8], &[11, 22, 33, 255, 44, 55, 66, 255]);

        // Clear depth, then invalidate_depth_target -> depth test must fail closed.
        session.clear_target(None, Some(1.0)).unwrap();
        session.invalidate_depth_target();
        let vs = vs_passthrough_pos();
        let fs = fs_solid_color(1.0, 0.0, 0.0, 1.0);
        let layout = pos_only_layout();
        let verts = encode_f32s(&[
            -1.0, -1.0, 0.0, 1.0, 3.0, -1.0, 0.0, 1.0, -1.0, 3.0, 0.0, 1.0,
        ]);
        let desc = Maxwell3dDrawDesc {
            vs_bytecode: &vs,
            gs_bytecode: None,
            fs_bytecode: &fs,
            topology: Maxwell3dTopology::TriangleList,
            vertex_layout: &layout,
            vertex_buffers: &[(0, &verts)],
            cbufs: &[],
            viewport: Maxwell3dViewport::full_target(4, 4).unwrap(),
            scissor: Maxwell3dScissor::full_target(4, 4),
            depth_state: DepthState {
                test_enable: true,
                write_enable: false,
                compare_op: CompareOp::Less,
                ..DepthState::default()
            },
            stencil_state: StencilState::default(),
            blend_state: BlendState::default(),
            rasterizer_state: RasterizerState::default(),
        };
        assert_eq!(
            session.draw_arrays(&desc, 3, 0),
            Err(VkBackendError::RecorderStateViolation(
                "draw_uninitialized_depth"
            ))
        );
        assert_eq!(session.finish().unwrap().error_count, 0);
    }

    #[test]
    fn rtx_upload_and_readback_depth_target_f32_round_trip_and_guards() {
        let mut session = new_session(4, 4, PixelFormat::Rgba8Unorm);
        assert_eq!(
            session.readback_depth_f32(),
            Err(VkBackendError::RecorderStateViolation(
                "readback_uninitialized_depth"
            ))
        );
        assert_eq!(
            session.upload_depth_target_f32(&[0u8; 60]),
            Err(VkBackendError::RecorderStateViolation(
                "depth_upload_size_mismatch"
            ))
        );
        let depths: Vec<f32> = (0u16..16u16).map(|i| f32::from(i) / 15.0).collect();
        let depth_bytes = encode_f32s(&depths);
        session.upload_depth_target_f32(&depth_bytes).unwrap();
        let rb = session.readback_depth_f32().unwrap();
        assert_eq!(rb, depth_bytes);

        // Transition out of TRANSFER_SRC_OPTIMAL back into attachment for clear + readback.
        let bar = super::host_readback_buffer_barrier(ash::vk::Buffer::null(), 64);
        assert_eq!(bar.src_access_mask, ash::vk::AccessFlags::TRANSFER_WRITE);
        assert_eq!(bar.dst_access_mask, ash::vk::AccessFlags::HOST_READ);
        assert_eq!(bar.offset, 0);
        assert_eq!(bar.size, 64);

        session.clear_target(None, Some(0.25)).unwrap();
        let cleared = session.readback_depth_f32().unwrap();
        assert_eq!(&cleared[0..4], &0.25f32.to_le_bytes());
        assert_eq!(session.finish().unwrap().error_count, 0);
    }

    #[test]
    fn rtx_clear_color_rect_clears_subrect_and_fails_closed() {
        let mut session = new_session(4, 4, PixelFormat::Rgba8Unorm);
        assert_eq!(
            session.clear_color_rect(
                [0.0, 1.0, 0.0, 1.0],
                Maxwell3dScissor {
                    x: 0,
                    y: 0,
                    width: 2,
                    height: 2,
                }
            ),
            Err(VkBackendError::RecorderStateViolation(
                "clear_rect_uninitialized_target"
            ))
        );
        session.clear_color([1.0, 0.0, 0.0, 1.0]).unwrap();
        // Disjoint clear rects are no-ops rather than invalid_clear_rect aborts.
        assert_eq!(
            session.clear_color_rect(
                [0.0, 1.0, 0.0, 1.0],
                Maxwell3dScissor {
                    x: 4,
                    y: 0,
                    width: 4,
                    height: 2,
                }
            ),
            Ok(())
        );
        assert_eq!(
            session.clear_color_rect(
                [0.0, 1.0, 0.0, 1.0],
                Maxwell3dScissor {
                    x: 0,
                    y: 4,
                    width: 2,
                    height: 4,
                }
            ),
            Ok(())
        );
        // Exact boundary subrect (2..4, 2..4) succeeds and preserves pixels outside.
        session
            .clear_color_rect(
                [0.0, 1.0, 0.0, 1.0],
                Maxwell3dScissor {
                    x: 2,
                    y: 2,
                    width: 2,
                    height: 2,
                },
            )
            .unwrap();
        let rb = session.readback_rgba().unwrap();
        assert_eq!(pixel_at(&rb, 4, 0, 0), [255, 0, 0, 255]);
        assert_eq!(pixel_at(&rb, 4, 1, 2), [255, 0, 0, 255]);
        assert_eq!(pixel_at(&rb, 4, 2, 2), [0, 255, 0, 255]);
        assert_eq!(pixel_at(&rb, 4, 3, 3), [0, 255, 0, 255]);
        assert_eq!(session.finish().unwrap().error_count, 0);
    }

    #[test]
    fn rtx_negative_height_viewport_flips_y_to_top_half() {
        let mut session = new_session(16, 16, PixelFormat::Rgba8Unorm);
        session.clear_color([0.0, 0.0, 0.0, 1.0]).unwrap();
        let vs = vs_passthrough_pos();
        let fs = fs_solid_color(0.0, 1.0, 0.0, 1.0);
        let layout = pos_only_layout();
        // Quad covering x in [-1, 1], y_ndc in [0, 1].
        // With negative-height viewport (y = 16.0, height = -16.0), y_ndc in [0, 1] maps to
        // framebuffer y in [0, 8] (top half) rather than [8, 16] (bottom half).
        let verts = encode_f32s(&[
            -1.0, 0.0, 0.0, 1.0, //
            1.0, 0.0, 0.0, 1.0, //
            1.0, 1.0, 0.0, 1.0, //
            -1.0, 0.0, 0.0, 1.0, //
            1.0, 1.0, 0.0, 1.0, //
            -1.0, 1.0, 0.0, 1.0, //
        ]);
        let desc = Maxwell3dDrawDesc {
            vs_bytecode: &vs,
            gs_bytecode: None,
            fs_bytecode: &fs,
            topology: Maxwell3dTopology::TriangleList,
            vertex_layout: &layout,
            vertex_buffers: &[(0, &verts)],
            cbufs: &[],
            viewport: Maxwell3dViewport {
                x: 0.0,
                y: 16.0,
                width: 16.0,
                height: -16.0,
                min_depth: 0.0,
                max_depth: 1.0,
            },
            scissor: Maxwell3dScissor::full_target(16, 16),
            depth_state: DepthState::default(),
            stencil_state: StencilState::default(),
            blend_state: BlendState::default(),
            rasterizer_state: RasterizerState::default(),
        };
        session.draw_arrays(&desc, 6, 0).unwrap();
        let rb = session.readback_rgba().unwrap();
        assert_eq!(pixel_at(&rb, 16, 8, 2), [0, 255, 0, 255]);
        assert_eq!(pixel_at(&rb, 16, 8, 13), [0, 0, 0, 255]);
        assert_eq!(session.finish().unwrap().error_count, 0);
    }

    #[test]
    fn rt_format_vk_mapping_color_output_type_and_pixel_format_conversions() {
        use viberden_hw_spec::maxwell::{ALL_MAXWELL_RT_FORMATS, RenderTargetNumericClass};
        use viberden_shader::ColorOutputType;

        use super::{color_output_type_for_rt, map_rt_format_to_vk, pixel_format_to_maxwell_rt};

        for fmt in ALL_MAXWELL_RT_FORMATS {
            let vk_fmt = map_rt_format_to_vk(fmt);
            assert_ne!(vk_fmt, vk::Format::UNDEFINED, "unmapped {fmt:?}");
            let expected_out = match fmt.numeric() {
                RenderTargetNumericClass::Uint => ColorOutputType::Uint,
                RenderTargetNumericClass::Sint => ColorOutputType::Sint,
                _ => ColorOutputType::Float,
            };
            assert_eq!(color_output_type_for_rt(fmt), expected_out);
        }
        // Exact spot checks across all 54 variants / numeric & bit-width classes.
        assert_eq!(
            map_rt_format_to_vk(MaxwellRtFormat::R32G32B32A32Float),
            vk::Format::R32G32B32A32_SFLOAT
        );
        assert_eq!(
            map_rt_format_to_vk(MaxwellRtFormat::R32G32B32X32Uint),
            vk::Format::R32G32B32A32_UINT
        );
        assert_eq!(
            map_rt_format_to_vk(MaxwellRtFormat::R32G32B32X32Sint),
            vk::Format::R32G32B32A32_SINT
        );
        assert_eq!(
            map_rt_format_to_vk(MaxwellRtFormat::R16G16B16A16Float),
            vk::Format::R16G16B16A16_SFLOAT
        );
        assert_eq!(
            map_rt_format_to_vk(MaxwellRtFormat::A8R8G8B8Srgb),
            vk::Format::B8G8R8A8_SRGB
        );
        assert_eq!(
            map_rt_format_to_vk(MaxwellRtFormat::A8B8G8R8Uint),
            vk::Format::R8G8B8A8_UINT
        );
        assert_eq!(
            map_rt_format_to_vk(MaxwellRtFormat::B10G11R11Float),
            vk::Format::B10G11R11_UFLOAT_PACK32
        );
        assert_eq!(
            map_rt_format_to_vk(MaxwellRtFormat::R32Uint),
            vk::Format::R32_UINT
        );
        assert_eq!(
            map_rt_format_to_vk(MaxwellRtFormat::R32Sint),
            vk::Format::R32_SINT
        );
        assert_eq!(
            map_rt_format_to_vk(MaxwellRtFormat::R5G6B5Unorm),
            vk::Format::R5G6B5_UNORM_PACK16
        );
        assert_eq!(
            map_rt_format_to_vk(MaxwellRtFormat::R8Unorm),
            vk::Format::R8_UNORM
        );

        assert_eq!(
            pixel_format_to_maxwell_rt(PixelFormat::Rgba8Unorm),
            Ok(MaxwellRtFormat::A8B8G8R8Unorm)
        );
        assert_eq!(
            pixel_format_to_maxwell_rt(PixelFormat::Bgra8Unorm),
            Ok(MaxwellRtFormat::A8R8G8B8Unorm)
        );
        assert_eq!(
            pixel_format_to_maxwell_rt(PixelFormat::Rgb565Unorm),
            Err(VkBackendError::UnsupportedSwapchainFormat(
                PixelFormat::Rgb565Unorm
            ))
        );

        // Pipeline key distinguishes Float/Uint/Sint FS output types and rejects blend on integer RT.
        let vs = vs_passthrough_pos();
        let fs = fs_solid_color(1.0, 0.0, 0.0, 1.0);
        let layout = pos_only_layout();
        let limits = test_device_limits();
        let cfg = viberden_shader::TranslateConfig::default();
        let k_f = compute_pipeline_key(
            &vs,
            &fs,
            &[MaxwellRtFormat::A8B8G8R8Unorm],
            MaxwellDepthFormat::D32SfloatS8Uint,
            Maxwell3dTopology::TriangleList,
            &layout,
            DepthState::default(),
            StencilState::default(),
            &[BlendState::default()],
            RasterizerState::default(),
            &limits,
            &cfg,
        )
        .unwrap();
        let k_u = compute_pipeline_key(
            &vs,
            &fs,
            &[MaxwellRtFormat::R32Uint],
            MaxwellDepthFormat::D32SfloatS8Uint,
            Maxwell3dTopology::TriangleList,
            &layout,
            DepthState::default(),
            StencilState::default(),
            &[BlendState::default()],
            RasterizerState::default(),
            &limits,
            &cfg,
        )
        .unwrap();
        let k_s = compute_pipeline_key(
            &vs,
            &fs,
            &[MaxwellRtFormat::R32Sint],
            MaxwellDepthFormat::D32SfloatS8Uint,
            Maxwell3dTopology::TriangleList,
            &layout,
            DepthState::default(),
            StencilState::default(),
            &[BlendState::default()],
            RasterizerState::default(),
            &limits,
            &cfg,
        )
        .unwrap();
        assert_ne!(k_f.fs_cache_key, k_u.fs_cache_key);
        assert_ne!(k_u.fs_cache_key, k_s.fs_cache_key);
        assert_eq!(
            compute_pipeline_key(
                &vs,
                &fs,
                &[MaxwellRtFormat::R32Uint],
                MaxwellDepthFormat::D32SfloatS8Uint,
                Maxwell3dTopology::TriangleList,
                &layout,
                DepthState::default(),
                StencilState::default(),
                &[BlendState::alpha_blend()],
                RasterizerState::default(),
                &limits,
                &cfg,
            ),
            Err(VkBackendError::UnsupportedPacket("blend_on_integer_rt"))
        );
    }

    #[test]
    fn compute_pipeline_key_rejects_dst_alpha_on_ignored_alpha_rt() {
        let vs = vs_passthrough_pos();
        let fs = fs_solid_color(1.0, 0.0, 0.0, 1.0);
        let layout = pos_only_layout();
        let limits = test_device_limits();
        let cfg = viberden_shader::TranslateConfig::default();
        for bad_blend in [
            BlendState {
                enable: true,
                src_color: BlendFactor::DstAlpha,
                ..BlendState::default()
            },
            BlendState {
                enable: true,
                src_color: BlendFactor::SrcAlphaSaturate,
                ..BlendState::default()
            },
            BlendState {
                enable: true,
                src_alpha: BlendFactor::DstColor,
                ..BlendState::default()
            },
            BlendState {
                enable: true,
                dst_alpha: BlendFactor::OneMinusDstColor,
                ..BlendState::default()
            },
        ] {
            assert_eq!(
                compute_pipeline_key(
                    &vs,
                    &fs,
                    &[MaxwellRtFormat::X8B8G8R8Unorm],
                    MaxwellDepthFormat::D32SfloatS8Uint,
                    Maxwell3dTopology::TriangleList,
                    &layout,
                    DepthState::default(),
                    StencilState::default(),
                    &[bad_blend],
                    RasterizerState::default(),
                    &limits,
                    &cfg,
                ),
                Err(VkBackendError::UnsupportedPacket(
                    "blend_dst_alpha_on_ignored_alpha_rt"
                ))
            );
        }
        // Color-equation DstColor/OneMinusDstColor reads RGB (not X alpha) and is allowed.
        assert!(
            compute_pipeline_key(
                &vs,
                &fs,
                &[MaxwellRtFormat::X8B8G8R8Unorm],
                MaxwellDepthFormat::D32SfloatS8Uint,
                Maxwell3dTopology::TriangleList,
                &layout,
                DepthState::default(),
                StencilState::default(),
                &[BlendState {
                    enable: true,
                    src_color: BlendFactor::DstColor,
                    dst_color: BlendFactor::OneMinusDstColor,
                    ..BlendState::default()
                }],
                RasterizerState::default(),
                &limits,
                &cfg,
            )
            .is_ok()
        );
    }

    fn fs_const_u32_r0(val: u32) -> Vec<u8> {
        let mut out = Vec::from(MaxwellHeader::synthetic_fragment(&[], 0xF, false));
        out.extend_from_slice(&pack_bundles(&[
            enc_mov32i(0, val),
            enc_mov32i(1, 0),
            enc_mov32i(2, 0),
            enc_mov32i(3, 0),
            enc_exit(),
        ]));
        out
    }

    #[test]
    fn rtx_typed_integer_rt_clear_draw_and_reconfigure_target() {
        use super::Maxwell3dClearColor;

        let ctx = VkHeadlessContext::new(&VkHeadlessConfig {
            require_validation: true,
            extra_instance_extensions: Vec::new(),
            extra_device_extensions: Vec::new(),
            device_name_filter: None,
        })
        .unwrap();
        let policies = PolicySet::resolve(&[], None).effective;
        let cfg =
            Maxwell3dSessionConfig::from_policy_set_rt(8, 8, MaxwellRtFormat::R32Uint, &policies);
        let mut session = Maxwell3dVkSession::new(ctx, &cfg).unwrap();

        // 1) R32Uint: mismatched clear color types fail closed; Uint clear & FS draw produce exact bits.
        assert_eq!(
            session.clear_target_typed(Some(Maxwell3dClearColor::Float([1.0; 4])), None),
            Err(VkBackendError::RecorderStateViolation(
                "clear_color_type_mismatch"
            ))
        );
        assert_eq!(
            session.clear_target_typed(Some(Maxwell3dClearColor::Sint([-1; 4])), None),
            Err(VkBackendError::RecorderStateViolation(
                "clear_color_type_mismatch"
            ))
        );
        session
            .clear_target_typed(
                Some(Maxwell3dClearColor::Uint([0xDEAD_BEEF, 0, 0, 0])),
                None,
            )
            .unwrap();
        let u32_cleared = session.readback_color_raw().unwrap();
        assert_eq!(u32_cleared.len(), 8 * 8 * 4);
        assert_eq!(&u32_cleared[0..4], &0xDEAD_BEEFu32.to_le_bytes());

        let vs = vs_passthrough_pos();
        let fs_u = fs_const_u32_r0(0x1234_5678);
        let layout = pos_only_layout();
        let verts = fullscreen_triangle_verts();
        let desc_u = Maxwell3dDrawDesc {
            vs_bytecode: &vs,
            gs_bytecode: None,
            fs_bytecode: &fs_u,
            topology: Maxwell3dTopology::TriangleList,
            vertex_layout: &layout,
            vertex_buffers: &[(0, &verts)],
            cbufs: &[],
            viewport: Maxwell3dViewport::full_target(8, 8).unwrap(),
            scissor: Maxwell3dScissor::full_target(8, 8),
            depth_state: DepthState::default(),
            stencil_state: StencilState::default(),
            blend_state: BlendState::default(),
            rasterizer_state: RasterizerState::default(),
        };
        // Blending on integer RT fails closed.
        let mut bad_blend = desc_u;
        bad_blend.blend_state = BlendState::alpha_blend();
        assert_eq!(
            session.draw_arrays(&bad_blend, 3, 0),
            Err(VkBackendError::UnsupportedPacket("blend_on_integer_rt"))
        );
        session.draw_arrays(&desc_u, 3, 0).unwrap();
        let u32_drawn = session.readback_color_raw().unwrap();
        assert_eq!(&u32_drawn[0..4], &0x1234_5678u32.to_le_bytes());
        assert_eq!(session.pipeline_cache_len(), 1);

        // 2) Reconfigure same dims+format is no-op (preserves initialized color target);
        //    format-only reconfigure preserves depth target & pipeline cache;
        //    width-only and height-only resizes recreate depth target cleanly.
        session
            .reconfigure_target(8, 8, MaxwellRtFormat::R32Uint)
            .unwrap();
        assert_eq!(
            &session.readback_color_raw().unwrap()[0..4],
            &0x1234_5678u32.to_le_bytes()
        );
        session.clear_target_typed(None, Some(0.5)).unwrap();
        session
            .reconfigure_target(8, 8, MaxwellRtFormat::R32Sint)
            .unwrap();
        assert_eq!(
            &session.readback_depth_f32().unwrap()[0..4],
            &0.5f32.to_le_bytes()
        );
        assert_eq!(
            session.clear_target_typed(Some(Maxwell3dClearColor::Uint([1; 4])), None),
            Err(VkBackendError::RecorderStateViolation(
                "clear_color_type_mismatch"
            ))
        );
        session
            .clear_target_typed(Some(Maxwell3dClearColor::Sint([-42, 0, 0, 0])), None)
            .unwrap();
        let i32_cleared = session.readback_color_raw().unwrap();
        assert_eq!(&i32_cleared[0..4], &(-42i32).to_le_bytes());
        let fs_s = fs_const_u32_r0((-123_456i32).cast_unsigned());
        let desc_s = Maxwell3dDrawDesc {
            fs_bytecode: &fs_s,
            ..desc_u
        };
        session.draw_arrays(&desc_s, 3, 0).unwrap();
        let i32_drawn = session.readback_color_raw().unwrap();
        assert_eq!(&i32_drawn[0..4], &(-123_456i32).to_le_bytes());
        assert_eq!(session.pipeline_cache_len(), 2);

        // Width-only resize (8x8 -> 4x8) and height-only resize (4x8 -> 4x4) resize depth target.
        session
            .reconfigure_target(4, 8, MaxwellRtFormat::R32Sint)
            .unwrap();
        session.clear_target_typed(None, Some(0.25)).unwrap();
        assert_eq!(session.readback_depth_f32().unwrap().len(), 4 * 8 * 4);
        session
            .reconfigure_target(4, 4, MaxwellRtFormat::R32Sint)
            .unwrap();
        session.clear_target_typed(None, Some(0.75)).unwrap();
        assert_eq!(session.readback_depth_f32().unwrap().len(), 4 * 4 * 4);

        // 3) Reconfigure across 1B/2B/8B/16B formats + resize + upload/readback round-trip.
        for (fmt, expected_len) in [
            (MaxwellRtFormat::R8Unorm, 4 * 4),
            (MaxwellRtFormat::R5G6B5Unorm, 4 * 4 * 2),
            (MaxwellRtFormat::R16G16B16A16Float, 4 * 4 * 8),
            (MaxwellRtFormat::R32G32B32A32Float, 4 * 4 * 16),
        ] {
            session.reconfigure_target(4, 4, fmt).unwrap();
            session
                .clear_target_typed(Some(Maxwell3dClearColor::Float([1.0, 0.0, 0.0, 1.0])), None)
                .unwrap();
            let raw = session.readback_color_raw().unwrap();
            assert_eq!(raw.len(), expected_len);
            session.upload_color_target_raw(&raw).unwrap();
            assert_eq!(session.readback_color_raw().unwrap(), raw);
        }
        // Invalid resize fails closed and leaves live target intact.
        assert!(
            session
                .reconfigure_target(0, 4, MaxwellRtFormat::R8Unorm)
                .is_err()
        );
        assert_eq!(session.readback_color_raw().unwrap().len(), 4 * 4 * 16);
        assert_eq!(session.pipeline_cache_len(), 2);
        assert_eq!(session.finish().unwrap().error_count, 0);
    }

    #[test]
    fn validate_rt_blend_support_and_dst_alpha_helpers() {
        assert_eq!(
            validate_rt_blend_support(false, MaxwellRtFormat::A8B8G8R8Unorm, false),
            Ok(())
        );
        assert_eq!(
            validate_rt_blend_support(true, MaxwellRtFormat::A8B8G8R8Unorm, true),
            Ok(())
        );
        assert_eq!(
            validate_rt_blend_support(true, MaxwellRtFormat::R32Uint, false),
            Ok(())
        );
        assert_eq!(
            validate_rt_blend_support(true, MaxwellRtFormat::A8B8G8R8Unorm, false),
            Err(VkBackendError::UnsupportedPacket(
                "unsupported_maxwell_rt_vk_blend_format"
            ))
        );

        let base = BlendState {
            enable: true,
            ..BlendState::default()
        };
        assert!(!blend_reads_dst_alpha(base));
        for factor in [BlendFactor::DstAlpha, BlendFactor::OneMinusDstAlpha] {
            assert!(blend_reads_dst_alpha(BlendState {
                src_color: factor,
                ..base
            }));
            assert!(blend_reads_dst_alpha(BlendState {
                dst_color: factor,
                ..base
            }));
            assert!(blend_reads_dst_alpha(BlendState {
                src_alpha: factor,
                ..base
            }));
            assert!(blend_reads_dst_alpha(BlendState {
                dst_alpha: factor,
                ..base
            }));
        }
        // Vulkan 1.3 §17.13: DstColor/OneMinusDstColor read Ad only in the alpha equation.
        for factor in [BlendFactor::DstColor, BlendFactor::OneMinusDstColor] {
            assert!(!blend_reads_dst_alpha(BlendState {
                src_color: factor,
                ..base
            }));
            assert!(!blend_reads_dst_alpha(BlendState {
                dst_color: factor,
                ..base
            }));
            assert!(blend_reads_dst_alpha(BlendState {
                src_alpha: factor,
                ..base
            }));
            assert!(blend_reads_dst_alpha(BlendState {
                dst_alpha: factor,
                ..base
            }));
        }
    }

    #[test]
    fn rtx_blend_dst_alpha_ignored_alpha_and_format_blend_support() {
        let ctx = VkHeadlessContext::new(&VkHeadlessConfig {
            require_validation: true,
            extra_instance_extensions: Vec::new(),
            extra_device_extensions: Vec::new(),
            device_name_filter: None,
        })
        .unwrap();
        let policies = PolicySet::resolve(&[], None).effective;
        let cfg = Maxwell3dSessionConfig::from_policy_set_rt(
            4,
            4,
            MaxwellRtFormat::X8B8G8R8Unorm,
            &policies,
        );
        let mut session = Maxwell3dVkSession::new(ctx, &cfg).unwrap();
        let ctx = session.context.as_ref().unwrap();
        assert_eq!(
            verify_color_target_format_supported(ctx, vk::Format::R8G8B8A8_UNORM),
            Ok(true)
        );
        assert_eq!(
            verify_color_target_format_supported(ctx, vk::Format::R32_UINT),
            Ok(false)
        );
        assert_eq!(
            verify_color_target_format_supported(ctx, vk::Format::UNDEFINED),
            Err(VkBackendError::UnsupportedPacket(
                "unsupported_maxwell_rt_vk_format"
            ))
        );

        let vs = vs_passthrough_pos();
        let fs = fs_const_u32_r0(1.0f32.to_bits());
        let layout = pos_only_layout();
        let verts = fullscreen_triangle_verts();
        let vp = Maxwell3dViewport::full_target(4, 4).unwrap();
        let sc = Maxwell3dScissor::full_target(4, 4);
        session
            .clear_target_typed(Some(Maxwell3dClearColor::Float([0.0, 0.0, 1.0, 1.0])), None)
            .unwrap();

        // DstAlpha / OneMinusDstAlpha in any factor slot fails closed on X* RT.
        for bad_blend in [
            BlendState {
                enable: true,
                src_color: BlendFactor::DstAlpha,
                ..BlendState::default()
            },
            BlendState {
                enable: true,
                dst_color: BlendFactor::OneMinusDstAlpha,
                ..BlendState::default()
            },
            BlendState {
                enable: true,
                src_alpha: BlendFactor::DstAlpha,
                ..BlendState::default()
            },
            BlendState {
                enable: true,
                dst_alpha: BlendFactor::OneMinusDstAlpha,
                ..BlendState::default()
            },
        ] {
            let desc = Maxwell3dDrawDesc {
                vs_bytecode: &vs,
                gs_bytecode: None,
                fs_bytecode: &fs,
                topology: Maxwell3dTopology::TriangleList,
                vertex_layout: &layout,
                vertex_buffers: &[(0, &verts)],
                cbufs: &[],
                viewport: vp,
                scissor: sc,
                depth_state: DepthState::default(),
                stencil_state: StencilState::default(),
                blend_state: bad_blend,
                rasterizer_state: RasterizerState::default(),
            };
            assert_eq!(
                session.draw_arrays(&desc, 3, 0),
                Err(VkBackendError::UnsupportedPacket(
                    "blend_dst_alpha_on_ignored_alpha_rt"
                ))
            );
        }

        // Non-DstAlpha blend succeeds on X8B8G8R8Unorm, and disabled blend with DstAlpha succeeds.
        for ok_blend in [
            BlendState::alpha_blend(),
            BlendState {
                enable: false,
                src_color: BlendFactor::DstAlpha,
                ..BlendState::default()
            },
        ] {
            let desc = Maxwell3dDrawDesc {
                vs_bytecode: &vs,
                gs_bytecode: None,
                fs_bytecode: &fs,
                topology: Maxwell3dTopology::TriangleList,
                vertex_layout: &layout,
                vertex_buffers: &[(0, &verts)],
                cbufs: &[],
                viewport: vp,
                scissor: sc,
                depth_state: DepthState::default(),
                stencil_state: StencilState::default(),
                blend_state: ok_blend,
                rasterizer_state: RasterizerState::default(),
            };
            session.draw_arrays(&desc, 3, 0).unwrap();
        }

        // Simulated non-blendable target rejects enabled blend and allows disabled blend.
        session.targets[0].supports_blend = false;
        let blend_on_desc = Maxwell3dDrawDesc {
            vs_bytecode: &vs,
            gs_bytecode: None,
            fs_bytecode: &fs,
            topology: Maxwell3dTopology::TriangleList,
            vertex_layout: &layout,
            vertex_buffers: &[(0, &verts)],
            cbufs: &[],
            viewport: vp,
            scissor: sc,
            depth_state: DepthState::default(),
            stencil_state: StencilState::default(),
            blend_state: BlendState::alpha_blend(),
            rasterizer_state: RasterizerState::default(),
        };
        assert_eq!(
            session.draw_arrays(&blend_on_desc, 3, 0),
            Err(VkBackendError::UnsupportedPacket(
                "unsupported_maxwell_rt_vk_blend_format"
            ))
        );
        let blend_off_desc = Maxwell3dDrawDesc {
            blend_state: BlendState::default(),
            rasterizer_state: RasterizerState::default(),
            ..blend_on_desc
        };
        session.draw_arrays(&blend_off_desc, 3, 0).unwrap();
        let report = session.finish().unwrap();
        assert_eq!(report.error_count, 0);
        assert_eq!(report.warning_count, 0);
    }

    #[test]
    fn rtx_zero_instances_and_prefetch_dst_alpha_fail_closed() {
        let ctx = VkHeadlessContext::new(&VkHeadlessConfig {
            require_validation: true,
            extra_instance_extensions: Vec::new(),
            extra_device_extensions: Vec::new(),
            device_name_filter: None,
        })
        .unwrap();
        let policies = PolicySet::resolve(&[], None).effective;
        let cfg = Maxwell3dSessionConfig::from_policy_set_rt(
            4,
            4,
            MaxwellRtFormat::X8B8G8R8Unorm,
            &policies,
        );
        let mut session = Maxwell3dVkSession::new(ctx, &cfg).unwrap();
        let vs = vs_passthrough_pos();
        let fs = fs_const_u32_r0(1.0f32.to_bits());
        let layout = pos_only_layout();
        let verts = fullscreen_triangle_verts();
        let desc = Maxwell3dDrawDesc {
            vs_bytecode: &vs,
            gs_bytecode: None,
            fs_bytecode: &fs,
            topology: Maxwell3dTopology::TriangleList,
            vertex_layout: &layout,
            vertex_buffers: &[(0, &verts)],
            cbufs: &[],
            viewport: Maxwell3dViewport::full_target(4, 4).unwrap(),
            scissor: Maxwell3dScissor::full_target(4, 4),
            depth_state: DepthState::default(),
            stencil_state: StencilState::default(),
            blend_state: BlendState::default(),
            rasterizer_state: RasterizerState::default(),
        };
        // [D4] instance_count == 0 is a no-op (matches Vibeden/Vulkan).
        assert_eq!(session.draw_arrays_instanced(&desc, 3, 0, 0, 0), Ok(()));
        assert_eq!(
            session.draw_indexed_instanced(
                &desc,
                &[0, 0, 1, 0, 2, 0],
                Maxwell3dIndexType::U16,
                3,
                0,
                0,
                0,
                0
            ),
            Ok(())
        );
        assert_eq!(
            session.prefetch_pipeline(PipelineCompileRequest {
                vs_bytecode: vs,
                gs_bytecode: None,
                fs_bytecode: fs,
                target_format: MaxwellRtFormat::X8B8G8R8Unorm,
                depth_format: MaxwellDepthFormat::D32SfloatS8Uint,
                topology: Maxwell3dTopology::TriangleList,
                vertex_layout: layout,
                depth_state: DepthState::default(),
                stencil_state: StencilState::default(),
                blend_state: BlendState {
                    enable: true,
                    src_color: BlendFactor::DstAlpha,
                    ..BlendState::default()
                },
                rasterizer_state: RasterizerState {
                    cull_mode: CullMode::Back,
                    front_face: FrontFace::Clockwise,
                    ..RasterizerState::default()
                },
            }),
            Err(VkBackendError::UnsupportedPacket(
                "blend_dst_alpha_on_ignored_alpha_rt"
            ))
        );
        let report = session.finish().unwrap();
        assert_eq!(report.error_count, 0);
        assert_eq!(report.warning_count, 0);
    }

    #[test]
    fn vertex_format_table_and_multi_stream_layout_validation() {
        use Maxwell3dVertexFormat as V;
        let expected: [(V, u32, vk::Format); 16] = [
            (V::Float1, 4, vk::Format::R32_SFLOAT),
            (V::Float2, 8, vk::Format::R32G32_SFLOAT),
            (V::Float3, 12, vk::Format::R32G32B32_SFLOAT),
            (V::Float4, 16, vk::Format::R32G32B32A32_SFLOAT),
            (V::Half2, 4, vk::Format::R16G16_SFLOAT),
            (V::Half4, 8, vk::Format::R16G16B16A16_SFLOAT),
            (V::Unorm8x1, 1, vk::Format::R8_UNORM),
            (V::Unorm8x2, 2, vk::Format::R8G8_UNORM),
            (V::Unorm8x4, 4, vk::Format::R8G8B8A8_UNORM),
            (V::Bgra8Unorm, 4, vk::Format::B8G8R8A8_UNORM),
            (V::Unorm16x1, 2, vk::Format::R16_UNORM),
            (V::Unorm16x2, 4, vk::Format::R16G16_UNORM),
            (V::Unorm16x4, 8, vk::Format::R16G16B16A16_UNORM),
            (V::Snorm8x4, 4, vk::Format::R8G8B8A8_SNORM),
            (V::Snorm16x2, 4, vk::Format::R16G16_SNORM),
            (V::Snorm16x4, 8, vk::Format::R16G16B16A16_SNORM),
        ];
        for (fmt, sz, vk_fmt) in expected {
            assert_eq!(fmt.byte_size(), sz, "{fmt:?}");
            assert_eq!(fmt.to_vk(), vk_fmt, "{fmt:?}");
        }

        // single_stream(0, []) produces empty streams; single_stream(16, []) keeps binding 0.
        assert_eq!(
            Maxwell3dVertexLayout::single_stream(0, Vec::new()),
            Maxwell3dVertexLayout::default()
        );
        assert_eq!(
            Maxwell3dVertexLayout::single_stream(16, Vec::new()).streams,
            vec![Maxwell3dVertexStreamLayout::vertex(0, 16)]
        );

        // Duplicate stream binding fails closed.
        let dup_stream = Maxwell3dVertexLayout {
            streams: vec![
                Maxwell3dVertexStreamLayout::vertex(0, 8),
                Maxwell3dVertexStreamLayout::vertex(0, 8),
            ],
            attributes: Vec::new(),
        };
        assert_eq!(
            dup_stream.validate(),
            Err(VkBackendError::RecorderStateViolation(
                "duplicate_vertex_stream_binding"
            ))
        );

        // Attribute referencing missing stream fails closed.
        let missing_stream = Maxwell3dVertexLayout {
            streams: vec![Maxwell3dVertexStreamLayout::vertex(0, 8)],
            attributes: vec![Maxwell3dVertexAttribute {
                location: 0,
                binding: 1,
                format: V::Half2,
                offset: 0,
            }],
        };
        assert_eq!(
            missing_stream.validate(),
            Err(VkBackendError::RecorderStateViolation(
                "vertex_attr_missing_stream"
            ))
        );

        // Zero-stride stream referenced by attribute fails closed.
        let zero_stride = Maxwell3dVertexLayout::single_stream(
            0,
            vec![Maxwell3dVertexAttribute {
                location: 0,
                binding: 0,
                format: V::Half2,
                offset: 0,
            }],
        );
        assert_eq!(
            zero_stride.validate(),
            Err(VkBackendError::RecorderStateViolation(
                "vertex_layout_zero_stride"
            ))
        );

        // Binding index >= max_vertex_input_bindings fails closed.
        let mut lim = test_device_limits();
        lim.max_vertex_input_bindings = 2;
        let oob_binding = Maxwell3dVertexLayout {
            streams: vec![Maxwell3dVertexStreamLayout::vertex(2, 4)],
            attributes: vec![Maxwell3dVertexAttribute {
                location: 0,
                binding: 2,
                format: V::Half2,
                offset: 0,
            }],
        };
        assert_eq!(
            oob_binding.validate_against(&lim),
            Err(VkBackendError::RecorderStateViolation(
                "vertex_binding_count_exceeds_limit"
            ))
        );

        // Exact 1-vertex VB (vb_len == stride == 16) is valid for index 0.
        let pos_layout = pos_only_layout();
        assert_eq!(
            validate_indexed_vertex_bounds(
                &pos_layout,
                &[(0, &[0u8; 16])],
                &0u16.to_le_bytes(),
                Maxwell3dIndexType::U16,
                0,
                1,
                0,
                0,
                1,
            ),
            Ok(true)
        );
    }

    #[test]
    fn rtx_w14_upload_readback_stencil_u8_and_guards() {
        let mut session = new_session(4, 4, PixelFormat::Rgba8Unorm);
        assert_eq!(
            session.readback_stencil_u8(),
            Err(VkBackendError::RecorderStateViolation(
                "readback_uninitialized_stencil"
            ))
        );
        assert_eq!(
            session.upload_stencil_target_u8(&[0u8; 15]),
            Err(VkBackendError::RecorderStateViolation(
                "stencil_upload_size_mismatch"
            ))
        );

        session.clear_color([0.0, 0.0, 0.0, 1.0]).unwrap();
        let vs = vs_passthrough_pos();
        let fs = fs_solid_color(1.0, 0.0, 0.0, 1.0);
        let layout = pos_only_layout();
        let verts = fullscreen_triangle_verts();
        let stencil_desc = Maxwell3dDrawDesc {
            vs_bytecode: &vs,
            gs_bytecode: None,
            fs_bytecode: &fs,
            topology: Maxwell3dTopology::TriangleList,
            vertex_layout: &layout,
            vertex_buffers: &[(0, &verts)],
            cbufs: &[],
            viewport: Maxwell3dViewport::full_target(4, 4).unwrap(),
            scissor: Maxwell3dScissor::full_target(4, 4),
            depth_state: DepthState::default(),
            stencil_state: StencilState {
                enable: true,
                front: StencilFaceState {
                    compare_op: CompareOp::Equal,
                    reference: 0x2A,
                    ..StencilFaceState::default()
                },
                back: StencilFaceState::default(),
            },
            blend_state: BlendState::default(),
            rasterizer_state: RasterizerState::default(),
        };
        assert_eq!(
            session.draw_arrays(&stencil_desc, 3, 0),
            Err(VkBackendError::RecorderStateViolation(
                "draw_uninitialized_stencil"
            ))
        );

        let stencil_in: Vec<u8> = (0u8..16).map(|i| i.wrapping_mul(11)).collect();
        session.upload_stencil_target_u8(&stencil_in).unwrap();
        assert_eq!(session.readback_stencil_u8().unwrap(), stencil_in);

        session.invalidate_depth_target();
        assert_eq!(
            session.readback_stencil_u8(),
            Err(VkBackendError::RecorderStateViolation(
                "readback_uninitialized_stencil"
            ))
        );

        let report = session.finish().unwrap();
        assert_eq!(report.error_count, 0);
        assert_eq!(report.warning_count, 0);
    }

    #[test]
    fn unit_w14_vertex_input_rate_and_instance_stream_bounds() {
        use super::{Maxwell3dVertexInputRate, validate_vertex_bounds};
        assert_eq!(
            Maxwell3dVertexInputRate::Vertex.to_vk(),
            vk::VertexInputRate::VERTEX
        );
        assert_eq!(
            Maxwell3dVertexInputRate::Instance.to_vk(),
            vk::VertexInputRate::INSTANCE
        );

        let mixed_layout = Maxwell3dVertexLayout {
            streams: vec![
                Maxwell3dVertexStreamLayout::vertex(0, 16),
                Maxwell3dVertexStreamLayout::instance(1, 4),
            ],
            attributes: vec![
                Maxwell3dVertexAttribute {
                    location: 0,
                    binding: 0,
                    format: Maxwell3dVertexFormat::Float4,
                    offset: 0,
                },
                Maxwell3dVertexAttribute {
                    location: 1,
                    binding: 1,
                    format: Maxwell3dVertexFormat::Unorm8x4,
                    offset: 0,
                },
            ],
        };
        let vb_3verts = [0u8; 48];
        let vb_2insts = [0u8; 8];
        // 3 vertices + 2 instances (first_instance=0, instance_count=2) fits exactly.
        assert_eq!(
            validate_vertex_bounds(
                &mixed_layout,
                &[(0, &vb_3verts), (1, &vb_2insts)],
                0,
                3,
                0,
                2,
            ),
            Ok(true)
        );
        // first_instance=1, instance_count=2 requires 3 instances (12B > 8B) -> OOB (Ok(false)).
        assert_eq!(
            validate_vertex_bounds(
                &mixed_layout,
                &[(0, &vb_3verts), (1, &vb_2insts)],
                0,
                3,
                1,
                2,
            ),
            Ok(false)
        );
        // Indexed draw with 3 indices [0,1,2] and 2 instances fits (instance stream checked against end_i, not indices).
        let idx: Vec<u8> = [0u16, 1, 2].iter().flat_map(|v| v.to_le_bytes()).collect();
        assert_eq!(
            validate_indexed_vertex_bounds(
                &mixed_layout,
                &[(0, &vb_3verts), (1, &vb_2insts)],
                &idx,
                Maxwell3dIndexType::U16,
                0,
                3,
                0,
                0,
                2,
            ),
            Ok(true)
        );
        assert_eq!(
            validate_indexed_vertex_bounds(
                &mixed_layout,
                &[(0, &vb_3verts), (1, &vb_2insts)],
                &idx,
                Maxwell3dIndexType::U16,
                0,
                3,
                0,
                1,
                2,
            ),
            Ok(false)
        );
        // Instance-only layout in indexed draw succeeds when instance range fits.
        let inst_only = Maxwell3dVertexLayout {
            streams: vec![Maxwell3dVertexStreamLayout::instance(0, 4)],
            attributes: vec![Maxwell3dVertexAttribute {
                location: 0,
                binding: 0,
                format: Maxwell3dVertexFormat::Unorm8x4,
                offset: 0,
            }],
        };
        assert_eq!(
            validate_indexed_vertex_bounds(
                &inst_only,
                &[(0, &vb_2insts)],
                &idx,
                Maxwell3dIndexType::U16,
                0,
                3,
                0,
                0,
                2,
            ),
            Ok(true)
        );
    }

    #[test]
    fn rtx_w14_bounded_pipeline_pool_eviction_and_recompile() {
        let policies = PolicySet::resolve(&[], None).effective;
        let ctx_zero = VkHeadlessContext::new(&VkHeadlessConfig {
            require_validation: true,
            extra_instance_extensions: Vec::new(),
            extra_device_extensions: Vec::new(),
            device_name_filter: None,
        })
        .unwrap();
        let mut bad_cfg =
            Maxwell3dSessionConfig::from_policy_set(4, 4, PixelFormat::Rgba8Unorm, &policies);
        bad_cfg.max_compiled_pipelines = 0;
        assert!(matches!(
            Maxwell3dVkSession::new(ctx_zero, &bad_cfg),
            Err(VkBackendError::RecorderStateViolation(
                "zero_max_compiled_pipelines"
            ))
        ));

        let ctx = VkHeadlessContext::new(&VkHeadlessConfig {
            require_validation: true,
            extra_instance_extensions: Vec::new(),
            extra_device_extensions: Vec::new(),
            device_name_filter: None,
        })
        .unwrap();
        let mut cfg =
            Maxwell3dSessionConfig::from_policy_set(4, 4, PixelFormat::Rgba8Unorm, &policies);
        cfg.max_compiled_pipelines = 2;
        let mut session = Maxwell3dVkSession::new(ctx, &cfg).unwrap();
        session.clear_color([0.0, 0.0, 0.0, 1.0]).unwrap();

        let vs = vs_passthrough_pos();
        let fs_red = fs_solid_color(1.0, 0.0, 0.0, 1.0);
        let fs_green = fs_solid_color(0.0, 1.0, 0.0, 1.0);
        let fs_blue = fs_solid_color(0.0, 0.0, 1.0, 1.0);
        let layout = pos_only_layout();
        let verts = fullscreen_triangle_verts();
        let vbs = [(0, verts.as_slice())];
        let base_desc = Maxwell3dDrawDesc {
            vs_bytecode: &vs,
            gs_bytecode: None,
            fs_bytecode: &fs_red,
            topology: Maxwell3dTopology::TriangleList,
            vertex_layout: &layout,
            vertex_buffers: &vbs,
            cbufs: &[],
            viewport: Maxwell3dViewport::full_target(4, 4).unwrap(),
            scissor: Maxwell3dScissor::full_target(4, 4),
            depth_state: DepthState::default(),
            stencil_state: StencilState::default(),
            blend_state: BlendState::default(),
            rasterizer_state: RasterizerState::default(),
        };
        let desc_green = Maxwell3dDrawDesc {
            fs_bytecode: &fs_green,
            ..base_desc
        };
        let desc_blue = Maxwell3dDrawDesc {
            fs_bytecode: &fs_blue,
            ..base_desc
        };

        // 1) Compile red & green (cap = 2 -> no eviction yet).
        session.draw_arrays(&base_desc, 3, 0).unwrap();
        assert_eq!(session.pool.ready_pipeline_count(), 1);
        assert_eq!(session.pipelines_evicted(), 0);
        session.draw_arrays(&desc_green, 3, 0).unwrap();
        assert_eq!(session.pool.ready_pipeline_count(), 2);
        assert_eq!(session.pipelines_evicted(), 0);

        // 2) Touch red (LRU hit -> green is now oldest).
        session.draw_arrays(&base_desc, 3, 0).unwrap();
        assert_eq!(session.pipeline_cache_hits(), 1);
        assert_eq!(session.pipelines_evicted(), 0);

        // 3) Compile blue -> evicts green, retains red + blue.
        session.draw_arrays(&desc_blue, 3, 0).unwrap();
        assert_eq!(session.pool.ready_pipeline_count(), 2);
        assert_eq!(session.pipelines_evicted(), 1);

        // 4) Red is still cached (hit); green must recompile and evict blue.
        session.draw_arrays(&base_desc, 3, 0).unwrap();
        assert_eq!(session.pipeline_cache_hits(), 2);
        assert_eq!(session.pipelines_evicted(), 1);

        session.draw_arrays(&desc_green, 3, 0).unwrap();
        assert_eq!(session.pool.ready_pipeline_count(), 2);
        assert_eq!(session.pipelines_evicted(), 2);
        let rgba = session.readback_rgba().unwrap();
        assert_eq!(pixel_at(&rgba, 4, 2, 2), [0, 255, 0, 255]);

        let report = session.finish().unwrap();
        assert_eq!(report.error_count, 0);
        assert_eq!(report.warning_count, 0);
    }

    #[test]
    fn rtx_w14_delta_depth_format_pipeline_key_and_upload_readback_guards() {
        let vs = vs_passthrough_pos();
        let fs = fs_solid_color(1.0, 0.0, 0.0, 1.0);
        let layout = pos_only_layout();
        let limits = test_device_limits();
        let tcfg = viberden_shader::TranslateConfig::default();
        let k32 = compute_pipeline_key(
            &vs,
            &fs,
            &[MaxwellRtFormat::A8B8G8R8Unorm],
            MaxwellDepthFormat::D32SfloatS8Uint,
            Maxwell3dTopology::TriangleList,
            &layout,
            DepthState::default(),
            StencilState::default(),
            &[BlendState::default()],
            RasterizerState::default(),
            &limits,
            &tcfg,
        )
        .unwrap();
        let k24 = compute_pipeline_key(
            &vs,
            &fs,
            &[MaxwellRtFormat::A8B8G8R8Unorm],
            MaxwellDepthFormat::D24UnormS8Uint,
            Maxwell3dTopology::TriangleList,
            &layout,
            DepthState::default(),
            StencilState::default(),
            &[BlendState::default()],
            RasterizerState::default(),
            &limits,
            &tcfg,
        )
        .unwrap();
        assert_ne!(k32, k24);

        // On D32 session, u24 upload/readback fail closed with depth_format_mismatch.
        let mut session = new_session(2, 2, PixelFormat::Rgba8Unorm);
        assert_eq!(
            session.upload_depth_target_u24(&[0u8; 16]),
            Err(VkBackendError::RecorderStateViolation(
                "depth_format_mismatch"
            ))
        );
        assert_eq!(
            session.readback_depth_u24(),
            Err(VkBackendError::RecorderStateViolation(
                "depth_format_mismatch"
            ))
        );

        // Reconfigure in-place to D24UnormS8Uint: f32 upload/readback fail closed, u24 masks top byte.
        session
            .reconfigure_target_with_depth(
                2,
                2,
                MaxwellRtFormat::A8B8G8R8Unorm,
                MaxwellDepthFormat::D24UnormS8Uint,
            )
            .unwrap();
        assert_eq!(session.depth_reconfigure_count(), 1);
        assert_eq!(
            session.upload_depth_target_f32(&[0u8; 16]),
            Err(VkBackendError::RecorderStateViolation(
                "depth_format_mismatch"
            ))
        );
        assert_eq!(
            session.readback_depth_f32(),
            Err(VkBackendError::RecorderStateViolation(
                "depth_format_mismatch"
            ))
        );
        let dirty_u24: Vec<u8> = [0xFF00_0000u32, 0xAB00_0001, 0xCD80_0000, 0xEEFF_FFFF]
            .iter()
            .flat_map(|w| w.to_le_bytes())
            .collect();
        session.upload_depth_target_u24(&dirty_u24).unwrap();
        let rb = session.readback_depth_u24().unwrap();
        let words: Vec<u32> = rb
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| u32::from_le_bytes(*c))
            .collect();
        assert_eq!(
            words,
            vec![0x0000_0000, 0x0000_0001, 0x0080_0000, 0x00FF_FFFF]
        );

        let report = session.finish().unwrap();
        assert_eq!(report.error_count, 0);
        assert_eq!(report.warning_count, 0);
    }

    #[test]
    fn rtx_w15_mrt_reconfigure_and_pipeline_key_bounds() {
        let vs = vs_passthrough_pos();
        let fs = fs_solid_color(1.0, 0.0, 0.0, 1.0);
        let layout = pos_only_layout();
        let limits = test_device_limits();
        let cfg = viberden_shader::TranslateConfig::default();

        assert_eq!(
            compute_pipeline_key(
                &vs,
                &fs,
                &[],
                MaxwellDepthFormat::D32SfloatS8Uint,
                Maxwell3dTopology::TriangleList,
                &layout,
                DepthState::default(),
                StencilState::default(),
                &[],
                RasterizerState::default(),
                &limits,
                &cfg,
            ),
            Err(VkBackendError::RecorderStateViolation(
                "invalid_color_attachment_count"
            ))
        );
        assert_eq!(
            compute_pipeline_key(
                &vs,
                &fs,
                &[MaxwellRtFormat::A8B8G8R8Unorm; 9],
                MaxwellDepthFormat::D32SfloatS8Uint,
                Maxwell3dTopology::TriangleList,
                &layout,
                DepthState::default(),
                StencilState::default(),
                &[BlendState::default(); 9],
                RasterizerState::default(),
                &limits,
                &cfg,
            ),
            Err(VkBackendError::RecorderStateViolation(
                "invalid_color_attachment_count"
            ))
        );
        assert_eq!(
            compute_pipeline_key(
                &vs,
                &fs,
                &[MaxwellRtFormat::A8B8G8R8Unorm; 2],
                MaxwellDepthFormat::D32SfloatS8Uint,
                Maxwell3dTopology::TriangleList,
                &layout,
                DepthState::default(),
                StencilState::default(),
                &[BlendState::default(); 1],
                RasterizerState::default(),
                &limits,
                &cfg,
            ),
            Err(VkBackendError::RecorderStateViolation(
                "invalid_color_attachment_count"
            ))
        );
        assert!(
            compute_pipeline_key(
                &vs,
                &fs,
                &[MaxwellRtFormat::A8B8G8R8Unorm; 8],
                MaxwellDepthFormat::D32SfloatS8Uint,
                Maxwell3dTopology::TriangleList,
                &layout,
                DepthState::default(),
                StencilState::default(),
                &[BlendState::default(); 8],
                RasterizerState::default(),
                &limits,
                &cfg,
            )
            .is_ok()
        );

        let mut session = new_session(2, 2, PixelFormat::Rgba8Unorm);
        assert_eq!(
            session.reconfigure_targets(2, 2, &[], None),
            Err(VkBackendError::RecorderStateViolation("invalid_mrt_count"))
        );
        assert_eq!(
            session.reconfigure_targets(2, 2, &[MaxwellRtFormat::A8B8G8R8Unorm; 9], None),
            Err(VkBackendError::RecorderStateViolation("invalid_mrt_count"))
        );
        assert!(
            session
                .reconfigure_targets(2, 2, &[MaxwellRtFormat::A8B8G8R8Unorm; 8], None)
                .is_ok()
        );
        session.device_limits.max_color_attachments = 2;
        assert!(
            session
                .reconfigure_targets(2, 2, &[MaxwellRtFormat::A8B8G8R8Unorm; 2], None)
                .is_ok()
        );
        assert_eq!(
            session.reconfigure_targets(2, 2, &[MaxwellRtFormat::A8B8G8R8Unorm; 3], None),
            Err(VkBackendError::UnsupportedDeviceFeature(
                "maxwell3d_max_color_attachments_exceeded"
            ))
        );
        let report = session.finish().unwrap();
        assert_eq!(report.error_count, 0);
        assert_eq!(report.warning_count, 0);
    }

    #[test]
    fn independent_blend_gating_enforces_identical_mrt_blends_when_disabled() {
        let vs = vs_passthrough_pos();
        let fs = fs_solid_color(1.0, 0.0, 0.0, 1.0);
        let layout = pos_only_layout();
        let cfg = viberden_shader::TranslateConfig::default();
        let mut limits_no_indep = test_device_limits();
        limits_no_indep.independent_blend = false;
        let limits_indep = test_device_limits();

        let fmts = [
            MaxwellRtFormat::A8B8G8R8Unorm,
            MaxwellRtFormat::A8B8G8R8Unorm,
        ];
        // 1) independent_blend = false ACCEPTS identical normalized blends, including disabled blends
        //    whose disabled-only fields differ (canonicalized identically).
        let disabled_a = BlendState {
            enable: false,
            src_color: BlendFactor::SrcAlpha,
            dst_color: BlendFactor::OneMinusSrcAlpha,
            color_op: BlendOp::Subtract,
            src_alpha: BlendFactor::DstAlpha,
            dst_alpha: BlendFactor::Zero,
            alpha_op: BlendOp::Max,
            color_write_mask: 0xFF, // upper bits masked to 0x0F
        };
        let disabled_b = BlendState {
            enable: false,
            src_color: BlendFactor::One,
            dst_color: BlendFactor::Zero,
            color_op: BlendOp::Add,
            src_alpha: BlendFactor::One,
            dst_alpha: BlendFactor::Zero,
            alpha_op: BlendOp::Add,
            color_write_mask: 0x0F,
        };
        assert!(
            compute_pipeline_key(
                &vs,
                &fs,
                &fmts,
                MaxwellDepthFormat::D32SfloatS8Uint,
                Maxwell3dTopology::TriangleList,
                &layout,
                DepthState::default(),
                StencilState::default(),
                &[disabled_a, disabled_b],
                RasterizerState::default(),
                &limits_no_indep,
                &cfg,
            )
            .is_ok()
        );
        let alpha_a = BlendState::alpha_blend();
        let alpha_a_upper_bits = BlendState {
            color_write_mask: 0xFF,
            ..alpha_a
        };
        assert!(
            compute_pipeline_key(
                &vs,
                &fs,
                &fmts,
                MaxwellDepthFormat::D32SfloatS8Uint,
                Maxwell3dTopology::TriangleList,
                &layout,
                DepthState::default(),
                StencilState::default(),
                &[alpha_a, alpha_a_upper_bits],
                RasterizerState::default(),
                &limits_no_indep,
                &cfg,
            )
            .is_ok()
        );

        // 2) independent_blend = false REJECTS distinct color_write_mask or distinct enabled blend ops/factors.
        let mask_b = BlendState {
            color_write_mask: 0x07,
            ..BlendState::default()
        };
        let alpha_diff_op = BlendState {
            color_op: BlendOp::Subtract,
            ..BlendState::alpha_blend()
        };
        for pair in [[BlendState::default(), mask_b], [alpha_a, alpha_diff_op]] {
            assert_eq!(
                compute_pipeline_key(
                    &vs,
                    &fs,
                    &fmts,
                    MaxwellDepthFormat::D32SfloatS8Uint,
                    Maxwell3dTopology::TriangleList,
                    &layout,
                    DepthState::default(),
                    StencilState::default(),
                    &pair,
                    RasterizerState::default(),
                    &limits_no_indep,
                    &cfg,
                ),
                Err(VkBackendError::UnsupportedDeviceFeature(
                    "maxwell3d_independent_blend_unsupported"
                ))
            );
            // 3) independent_blend = true ACCEPTS both identical and distinct per-RT blend states.
            assert!(
                compute_pipeline_key(
                    &vs,
                    &fs,
                    &fmts,
                    MaxwellDepthFormat::D32SfloatS8Uint,
                    Maxwell3dTopology::TriangleList,
                    &layout,
                    DepthState::default(),
                    StencilState::default(),
                    &pair,
                    RasterizerState::default(),
                    &limits_indep,
                    &cfg,
                )
                .is_ok()
            );
        }
    }

    #[test]
    fn rtx_w15_b2_no_independent_blend_canonicalizes_disabled_and_rejects_distinct() {
        let ctx = VkHeadlessContext::new_with_independent_blend(
            &VkHeadlessConfig {
                require_validation: true,
                extra_instance_extensions: Vec::new(),
                extra_device_extensions: Vec::new(),
                device_name_filter: None,
            },
            false,
        )
        .unwrap();
        assert!(!ctx.independent_blend_enabled());
        let cfg = Maxwell3dSessionConfig::from_policy_set(
            4,
            4,
            PixelFormat::Rgba8Unorm,
            &PolicySet::resolve(&[], None).effective,
        );
        let mut session = Maxwell3dVkSession::new(ctx, &cfg).unwrap();
        assert!(!session.device_limits.independent_blend);
        session
            .reconfigure_targets(
                4,
                4,
                &[
                    MaxwellRtFormat::A8B8G8R8Unorm,
                    MaxwellRtFormat::A8B8G8R8Unorm,
                ],
                None,
            )
            .unwrap();
        session.upload_color_target_raw_at(0, &[0u8; 64]).unwrap();
        session.upload_color_target_raw_at(1, &[0u8; 64]).unwrap();

        let vs = vs_passthrough_pos();
        let fs = fs_solid_color(1.0, 0.0, 0.0, 1.0);
        let layout = pos_only_layout();
        let verts = fullscreen_triangle_verts();
        let disabled_other = BlendState {
            enable: false,
            src_color: BlendFactor::SrcAlpha,
            dst_color: BlendFactor::OneMinusSrcAlpha,
            color_op: BlendOp::Subtract,
            ..BlendState::default()
        };
        let desc = Maxwell3dDrawDesc {
            vs_bytecode: &vs,
            gs_bytecode: None,
            fs_bytecode: &fs,
            topology: Maxwell3dTopology::TriangleList,
            vertex_layout: &layout,
            vertex_buffers: &[(0, &verts)],
            cbufs: &[],
            viewport: Maxwell3dViewport::full_target(4, 4).unwrap(),
            scissor: Maxwell3dScissor::full_target(4, 4),
            depth_state: DepthState::default(),
            stencil_state: StencilState::default(),
            blend_state: BlendState::default(),
            rasterizer_state: RasterizerState::default(),
        };
        // Canonicalized disabled blend states pass Vulkan validation (VUID-00605) even without independentBlend.
        session
            .draw_arrays_instanced_mrt(&desc, &[disabled_other], 3, 1, 0, 0)
            .unwrap();
        // Distinct color_write_mask fails closed before Vulkan pipeline creation.
        let distinct_mask = BlendState {
            color_write_mask: 0x07,
            ..BlendState::default()
        };
        assert_eq!(
            session.draw_arrays_instanced_mrt(&desc, &[distinct_mask], 3, 1, 0, 0),
            Err(VkBackendError::UnsupportedDeviceFeature(
                "maxwell3d_independent_blend_unsupported"
            ))
        );
        let report = session.finish().unwrap();
        assert_eq!(report.error_count, 0);
        assert_eq!(report.warning_count, 0);
    }

    #[test]
    fn validate_fixed_point_size_checks_range_and_large_points_feature() {
        let mut limits = test_device_limits();
        limits.large_points = true;
        assert!(super::validate_fixed_point_size(None, &limits).is_ok());
        assert!(super::validate_fixed_point_size(Some(1.0_f32.to_bits()), &limits).is_ok());
        assert!(super::validate_fixed_point_size(Some(8.0_f32.to_bits()), &limits).is_ok());
        for bad in [0.0_f32, -1.0, f32::NAN, f32::INFINITY] {
            assert_eq!(
                super::validate_fixed_point_size(Some(bad.to_bits()), &limits),
                Err(VkBackendError::RecorderStateViolation("invalid_point_size"))
            );
        }
        limits.large_points = false;
        assert!(super::validate_fixed_point_size(Some(1.0_f32.to_bits()), &limits).is_ok());
        for non_unit in [0.5_f32, 3.0_f32] {
            assert_eq!(
                super::validate_fixed_point_size(Some(non_unit.to_bits()), &limits),
                Err(VkBackendError::UnsupportedDeviceFeature(
                    "maxwell3d_large_points_unsupported"
                ))
            );
        }
        // compute_pipeline_key must propagate fixed_point_size_bits into vs_cache_key.
        limits.large_points = true;
        let vs = vs_passthrough_pos();
        let fs = fs_solid_color(1.0, 0.0, 0.0, 1.0);
        let layout = pos_only_layout();
        let cfg = viberden_shader::TranslateConfig::default();
        let k_none = compute_pipeline_key(
            &vs,
            &fs,
            &[MaxwellRtFormat::A8B8G8R8Unorm],
            MaxwellDepthFormat::D32SfloatS8Uint,
            Maxwell3dTopology::PointList,
            &layout,
            DepthState::default(),
            StencilState::default(),
            &[BlendState::default()],
            RasterizerState::default(),
            &limits,
            &cfg,
        )
        .unwrap();
        let k_ps3 = compute_pipeline_key(
            &vs,
            &fs,
            &[MaxwellRtFormat::A8B8G8R8Unorm],
            MaxwellDepthFormat::D32SfloatS8Uint,
            Maxwell3dTopology::PointList,
            &layout,
            DepthState::default(),
            StencilState::default(),
            &[BlendState::default()],
            RasterizerState {
                fixed_point_size_bits: Some(3.0_f32.to_bits()),
                ..RasterizerState::default()
            },
            &limits,
            &cfg,
        )
        .unwrap();
        assert_ne!(k_none.vs_cache_key, k_ps3.vs_cache_key);
        let k_at = compute_pipeline_key(
            &vs,
            &fs,
            &[MaxwellRtFormat::A8B8G8R8Unorm],
            MaxwellDepthFormat::D32SfloatS8Uint,
            Maxwell3dTopology::PointList,
            &layout,
            DepthState::default(),
            StencilState::default(),
            &[BlendState::default()],
            RasterizerState {
                alpha_test: Some(viberden_shader::AlphaTestConfig {
                    func: viberden_shader::AlphaTestFunc::Greater,
                    ref_bits: 0.5_f32.to_bits(),
                }),
                ..RasterizerState::default()
            },
            &limits,
            &cfg,
        )
        .unwrap();
        assert_ne!(k_none.fs_cache_key, k_at.fs_cache_key);

        // VkHeadlessContext with large_points disabled reports large_points_enabled() == false.
        let ctx_no_lp = VkHeadlessContext::new_with_large_points(
            &VkHeadlessConfig {
                require_validation: true,
                extra_instance_extensions: Vec::new(),
                extra_device_extensions: Vec::new(),
                device_name_filter: None,
            },
            false,
        )
        .unwrap();
        assert!(!ctx_no_lp.large_points_enabled());
        let report = ctx_no_lp.finish().unwrap();
        assert_eq!(report.error_count, 0);
        assert_eq!(report.warning_count, 0);

        // validate_depth_bounds + VkHeadlessContext::new_with_depth_bounds
        let mut db_limits = test_device_limits();
        assert!(super::validate_depth_bounds(DepthState::default(), &db_limits).is_ok());
        let valid_db = DepthState {
            bounds_test_enable: true,
            min_depth_bounds_bits: 0.25_f32.to_bits(),
            max_depth_bounds_bits: 0.75_f32.to_bits(),
            ..DepthState::default()
        };
        assert!(super::validate_depth_bounds(valid_db, &db_limits).is_ok());
        for (lo, hi) in [
            (-0.1_f32, 0.5),
            (0.0, 1.1),
            (f32::NAN, 0.5),
            (0.5, f32::INFINITY),
        ] {
            let bad = DepthState {
                bounds_test_enable: true,
                min_depth_bounds_bits: lo.to_bits(),
                max_depth_bounds_bits: hi.to_bits(),
                ..DepthState::default()
            };
            assert_eq!(
                super::validate_depth_bounds(bad, &db_limits),
                Err(VkBackendError::RecorderStateViolation(
                    "invalid_depth_bounds"
                ))
            );
        }
        db_limits.depth_bounds = false;
        assert_eq!(
            super::validate_depth_bounds(valid_db, &db_limits),
            Err(VkBackendError::UnsupportedDeviceFeature(
                "maxwell3d_depth_bounds_unsupported"
            ))
        );
        let ctx_no_db = VkHeadlessContext::new_with_depth_bounds(
            &VkHeadlessConfig {
                require_validation: true,
                extra_instance_extensions: Vec::new(),
                extra_device_extensions: Vec::new(),
                device_name_filter: None,
            },
            false,
        )
        .unwrap();
        assert!(!ctx_no_db.depth_bounds_enabled());
        let db_report = ctx_no_db.finish().unwrap();
        assert_eq!(db_report.error_count, 0);
        assert_eq!(db_report.warning_count, 0);
    }

    #[test]
    fn rtx_w18_delta_large_points_disabled_rejects_fixed_half_and_programmable_vs() {
        let mut limits = test_device_limits();
        limits.large_points = false;
        let ps_attr = [viberden_shader::AttrId::PointSize];
        assert_eq!(
            super::validate_programmable_point_size(
                Maxwell3dTopology::PointList,
                None,
                &ps_attr,
                &limits
            ),
            Err(VkBackendError::UnsupportedDeviceFeature(
                "maxwell3d_large_points_unsupported"
            ))
        );
        assert!(
            super::validate_programmable_point_size(
                Maxwell3dTopology::TriangleList,
                None,
                &ps_attr,
                &limits
            )
            .is_ok()
        );
        assert!(
            super::validate_programmable_point_size(
                Maxwell3dTopology::PointList,
                Some(1.0_f32.to_bits()),
                &ps_attr,
                &limits
            )
            .is_ok()
        );
        assert!(
            super::validate_programmable_point_size(
                Maxwell3dTopology::PointList,
                None,
                &[],
                &limits
            )
            .is_ok()
        );

        let ctx = VkHeadlessContext::new_with_large_points(
            &VkHeadlessConfig {
                require_validation: true,
                extra_instance_extensions: Vec::new(),
                extra_device_extensions: Vec::new(),
                device_name_filter: None,
            },
            false,
        )
        .unwrap();
        assert!(!ctx.large_points_enabled());
        let cfg = Maxwell3dSessionConfig::from_policy_set_rt(
            8,
            8,
            MaxwellRtFormat::A8B8G8R8Unorm,
            &PolicySet::default(),
        );
        let mut session = Maxwell3dVkSession::new(ctx, &cfg).unwrap();
        let sentinel = [0x11_u8, 0x22, 0x33, 0xFF];
        let initial_rt: Vec<u8> = sentinel.repeat(64);
        session.upload_color_target_raw(&initial_rt).unwrap();

        // VS writing gl_Position from attr0 + programmable gl_PointSize = 4.0 (AST 0x6C).
        let vs_hdr = viberden_shader::MaxwellHeader::synthetic_vertex(&[(0, 0xF)], 0xF, &[]);
        let pred_pt: u64 = 7 << 16;
        let ald_pos_v4 =
            (0xEFD8_u64 << 48) | (3_u64 << 47) | (0x80_u64 << 20) | pred_pt | (255_u64 << 8);
        let mov_ps4 = (0x0100_u64 << 48)
            | (u64::from(4.0_f32.to_bits()) << 20)
            | pred_pt
            | (0x0F_u64 << 12)
            | 4;
        let ast_pos_v4 =
            (0xEFF0_u64 << 48) | (3_u64 << 47) | (0x70_u64 << 20) | pred_pt | (255_u64 << 8);
        let ast_ps = (0xEFF0_u64 << 48) | (0x6C_u64 << 20) | pred_pt | (255_u64 << 8) | 4;
        let exit = (0xE300_u64 << 48) | pred_pt | 0x0F;
        let mut vs_prog_ps = vs_hdr.to_vec();
        vs_prog_ps.extend_from_slice(&viberden_shader::frontend::maxwell::pack_bundles(&[
            ald_pos_v4, mov_ps4, ast_pos_v4, ast_ps, exit,
        ]));
        let fs = fs_solid_color(1.0, 0.0, 0.0, 1.0);
        let layout = pos_only_layout();
        let mut verts = Vec::with_capacity(16);
        for v in [0.0_f32, 0.0, 0.0, 1.0] {
            verts.extend_from_slice(&v.to_le_bytes());
        }

        // 1. Programmable VS AST 0x6C=4.0 on PointList with large_points=false -> rejected, RT untouched.
        let desc_prog = Maxwell3dDrawDesc {
            vs_bytecode: &vs_prog_ps,
            gs_bytecode: None,
            fs_bytecode: &fs,
            topology: Maxwell3dTopology::PointList,
            vertex_layout: &layout,
            vertex_buffers: &[(0, &verts)],
            cbufs: &[],
            viewport: Maxwell3dViewport::full_target(8, 8).unwrap(),
            scissor: Maxwell3dScissor::full_target(8, 8),
            depth_state: DepthState::default(),
            stencil_state: StencilState::default(),
            blend_state: BlendState::default(),
            rasterizer_state: RasterizerState::default(),
        };
        assert_eq!(
            session.draw_arrays(&desc_prog, 1, 0),
            Err(VkBackendError::UnsupportedDeviceFeature(
                "maxwell3d_large_points_unsupported"
            ))
        );
        assert_eq!(session.readback_rgba().unwrap(), initial_rt);

        // 2. Fixed POINT_SIZE = 0.5 on PointList with large_points=false -> rejected, RT untouched.
        let desc_half = Maxwell3dDrawDesc {
            rasterizer_state: RasterizerState {
                fixed_point_size_bits: Some(0.5_f32.to_bits()),
                ..RasterizerState::default()
            },
            ..desc_prog
        };
        assert_eq!(
            session.draw_arrays(&desc_half, 1, 0),
            Err(VkBackendError::UnsupportedDeviceFeature(
                "maxwell3d_large_points_unsupported"
            ))
        );
        assert_eq!(session.readback_rgba().unwrap(), initial_rt);

        // 3. Fixed POINT_SIZE = 1.0 on PointList with large_points=false -> succeeds.
        let desc_one = Maxwell3dDrawDesc {
            rasterizer_state: RasterizerState {
                fixed_point_size_bits: Some(1.0_f32.to_bits()),
                ..RasterizerState::default()
            },
            ..desc_prog
        };
        session.draw_arrays(&desc_one, 1, 0).unwrap();
        let after_one = session.readback_rgba().unwrap();
        assert_ne!(after_one, initial_rt);

        let report = session.finish().unwrap();
        assert_eq!(report.error_count, 0);
        assert_eq!(report.warning_count, 0);
    }

    #[test]
    fn resolve_pipeline_depth_contract_covers_emulation_and_discard() {
        let limits_native = test_device_limits();
        let limits_emulated = Maxwell3dDeviceLimits {
            d24_unorm_s8_supported: false,
            d32_sfloat_s8_supported: true,
            ..limits_native
        };
        let limits_none = Maxwell3dDeviceLimits {
            d24_unorm_s8_supported: false,
            d32_sfloat_s8_supported: false,
            ..limits_native
        };

        let ds_off = DepthState::default();
        let ds_test = DepthState {
            test_enable: true,
            ..ds_off
        };
        let ds_write = DepthState {
            write_enable: true,
            ..ds_off
        };
        let rs_default = RasterizerState::default();
        let rs_discard = RasterizerState {
            rasterizer_discard_enable: true,
            ..rs_default
        };
        let rs_early_z = RasterizerState {
            mandated_early_z: true,
            ..rs_default
        };

        let preserved = viberden_policy::DepthD24EarlyZMode::EarlyZPreserved;
        assert_eq!(
            super::resolve_pipeline_depth_contract(
                MaxwellDepthFormat::D32SfloatS8Uint,
                &limits_native,
                ds_test,
                rs_default,
                preserved,
            ),
            Ok((vk::Format::D32_SFLOAT_S8_UINT, false, false))
        );
        assert_eq!(
            super::resolve_pipeline_depth_contract(
                MaxwellDepthFormat::D24UnormS8Uint,
                &limits_native,
                ds_test,
                rs_default,
                preserved,
            ),
            Ok((vk::Format::D24_UNORM_S8_UINT, false, false))
        );
        assert_eq!(
            super::resolve_pipeline_depth_contract(
                MaxwellDepthFormat::D24UnormS8Uint,
                &limits_emulated,
                ds_off,
                rs_default,
                preserved,
            ),
            Ok((vk::Format::D32_SFLOAT_S8_UINT, true, false))
        );
        assert_eq!(
            super::resolve_pipeline_depth_contract(
                MaxwellDepthFormat::D24UnormS8Uint,
                &limits_emulated,
                ds_test,
                rs_default,
                preserved,
            ),
            Ok((vk::Format::D32_SFLOAT_S8_UINT, true, true))
        );
        assert_eq!(
            super::resolve_pipeline_depth_contract(
                MaxwellDepthFormat::D24UnormS8Uint,
                &limits_emulated,
                ds_write,
                rs_default,
                preserved,
            ),
            Ok((vk::Format::D32_SFLOAT_S8_UINT, true, true))
        );
        assert_eq!(
            super::resolve_pipeline_depth_contract(
                MaxwellDepthFormat::D24UnormS8Uint,
                &limits_emulated,
                ds_test,
                rs_discard,
                preserved,
            ),
            Ok((vk::Format::D32_SFLOAT_S8_UINT, true, false))
        );
        assert_eq!(
            super::resolve_pipeline_depth_contract(
                MaxwellDepthFormat::D24UnormS8Uint,
                &limits_emulated,
                ds_test,
                rs_early_z,
                preserved,
            ),
            Ok((vk::Format::D32_SFLOAT_S8_UINT, true, false))
        );
        assert_eq!(
            super::resolve_pipeline_depth_contract(
                MaxwellDepthFormat::D24UnormS8Uint,
                &limits_emulated,
                ds_write,
                rs_early_z,
                preserved,
            ),
            Ok((vk::Format::D32_SFLOAT_S8_UINT, true, false))
        );
        assert_eq!(
            super::resolve_pipeline_depth_contract(
                MaxwellDepthFormat::D24UnormS8Uint,
                &limits_none,
                ds_test,
                rs_default,
                preserved,
            ),
            Err(VkBackendError::UnsupportedDeviceFeature(
                "maxwell3d_depth_d24_format_unsupported"
            ))
        );
    }

    #[test]
    fn resolve_pipeline_depth_contract_honors_depth_d24_early_z_policy() {
        use viberden_policy::DepthD24EarlyZMode;

        let limits_native = test_device_limits();
        let limits_emulated = Maxwell3dDeviceLimits {
            d24_unorm_s8_supported: false,
            d32_sfloat_s8_supported: true,
            ..limits_native
        };
        let ds_off = DepthState::default();
        let ds_test = DepthState {
            test_enable: true,
            ..ds_off
        };
        let ds_write = DepthState {
            write_enable: true,
            ..ds_off
        };
        let rs_default = RasterizerState::default();
        let rs_discard = RasterizerState {
            rasterizer_discard_enable: true,
            mandated_early_z: true,
            ..rs_default
        };
        let rs_early_z = RasterizerState {
            mandated_early_z: true,
            ..rs_default
        };
        let fail_conflict = DepthD24EarlyZMode::FailOnConflict;

        // Native D24, depth off, rasterizer discard, or non-early-Z never conflict.
        assert_eq!(
            super::resolve_pipeline_depth_contract(
                MaxwellDepthFormat::D24UnormS8Uint,
                &limits_native,
                ds_test,
                rs_early_z,
                fail_conflict,
            ),
            Ok((vk::Format::D24_UNORM_S8_UINT, false, false))
        );
        assert_eq!(
            super::resolve_pipeline_depth_contract(
                MaxwellDepthFormat::D24UnormS8Uint,
                &limits_emulated,
                ds_off,
                rs_early_z,
                fail_conflict,
            ),
            Ok((vk::Format::D32_SFLOAT_S8_UINT, true, false))
        );
        assert_eq!(
            super::resolve_pipeline_depth_contract(
                MaxwellDepthFormat::D24UnormS8Uint,
                &limits_emulated,
                ds_test,
                rs_default,
                fail_conflict,
            ),
            Ok((vk::Format::D32_SFLOAT_S8_UINT, true, true))
        );
        assert_eq!(
            super::resolve_pipeline_depth_contract(
                MaxwellDepthFormat::D24UnormS8Uint,
                &limits_emulated,
                ds_test,
                rs_discard,
                fail_conflict,
            ),
            Ok((vk::Format::D32_SFLOAT_S8_UINT, true, false))
        );
        // Active emulated D24 + mandated_early_z fails closed under FailOnConflict.
        for ds in [ds_test, ds_write] {
            assert_eq!(
                super::resolve_pipeline_depth_contract(
                    MaxwellDepthFormat::D24UnormS8Uint,
                    &limits_emulated,
                    ds,
                    rs_early_z,
                    fail_conflict,
                ),
                Err(VkBackendError::UnsupportedDeviceFeature(
                    "maxwell3d_mandated_early_z_conflict_on_emulated_d24"
                ))
            );
        }

        // Policy coherence: PolicySet::format_effective_log() matches Maxwell3dSessionConfig.
        let p_def = PolicySet::resolve(&[], None).effective;
        let cfg_def =
            Maxwell3dSessionConfig::from_policy_set(4, 4, PixelFormat::Rgba8Unorm, &p_def);
        assert_eq!(
            cfg_def.depth_d24_early_z,
            DepthD24EarlyZMode::EarlyZPreserved
        );
        assert!(
            p_def
                .format_effective_log()
                .contains("depth_d24_early_z=early_z_preserved")
        );
        let p_fail = PolicySet::resolve(&[], Some("depth_d24_early_z=fail_on_conflict")).effective;
        let cfg_fail =
            Maxwell3dSessionConfig::from_policy_set(4, 4, PixelFormat::Rgba8Unorm, &p_fail);
        assert_eq!(
            cfg_fail.depth_d24_early_z,
            DepthD24EarlyZMode::FailOnConflict
        );
        assert!(
            p_fail
                .format_effective_log()
                .contains("depth_d24_early_z=fail_on_conflict")
        );
    }

    #[test]
    fn compute_pipeline_key_distinguishes_emulated_d24_and_fallback_log_dedups() {
        let vs = vs_passthrough_pos();
        let fs = fs_solid_color(1.0, 0.0, 0.0, 1.0);
        let layout = pos_only_layout();
        let tcfg = viberden_shader::TranslateConfig::default();

        let limits_native = test_device_limits();
        let limits_emulated = Maxwell3dDeviceLimits {
            d24_unorm_s8_supported: false,
            d32_sfloat_s8_supported: true,
            ..limits_native
        };
        let ds_off = DepthState::default();
        let ds_test = DepthState {
            test_enable: true,
            ..ds_off
        };
        let rs_default = RasterizerState::default();
        let rs_discard = RasterizerState {
            rasterizer_discard_enable: true,
            ..rs_default
        };

        // Stencil-only (test_enable=false, write_enable=false) STILL separates D32, D24-native,
        // and D24-emulated via `depth_emulated_via_d32`.
        let key_for = |fmt: MaxwellDepthFormat,
                       lim: &Maxwell3dDeviceLimits,
                       ds: DepthState,
                       rs: RasterizerState| {
            compute_pipeline_key(
                &vs,
                &fs,
                &[MaxwellRtFormat::A8B8G8R8Unorm],
                fmt,
                Maxwell3dTopology::TriangleList,
                &layout,
                ds,
                StencilState::default(),
                &[BlendState::default()],
                rs,
                lim,
                &tcfg,
            )
            .unwrap()
        };
        let k32 = key_for(
            MaxwellDepthFormat::D32SfloatS8Uint,
            &limits_native,
            ds_off,
            rs_default,
        );
        let k24_native = key_for(
            MaxwellDepthFormat::D24UnormS8Uint,
            &limits_native,
            ds_off,
            rs_default,
        );
        let k24_emulated = key_for(
            MaxwellDepthFormat::D24UnormS8Uint,
            &limits_emulated,
            ds_off,
            rs_default,
        );
        assert!(!k32.depth_emulated_via_d32);
        assert!(!k24_native.depth_emulated_via_d32);
        assert!(k24_emulated.depth_emulated_via_d32);
        assert_ne!(k32, k24_native);
        assert_ne!(k32, k24_emulated);
        assert_ne!(k24_native, k24_emulated);
        // Stencil-only emulated does not quantize FragDepth, whereas active depth test/write does;
        // rasterizer discard suppresses quantization again.
        let k24_emul_depth = key_for(
            MaxwellDepthFormat::D24UnormS8Uint,
            &limits_emulated,
            ds_test,
            rs_default,
        );
        let k24_emul_discard = key_for(
            MaxwellDepthFormat::D24UnormS8Uint,
            &limits_emulated,
            ds_test,
            rs_discard,
        );
        assert_eq!(k24_emulated.fs_cache_key, k24_native.fs_cache_key);
        assert_ne!(k24_emul_depth.fs_cache_key, k24_native.fs_cache_key);
        assert_eq!(k24_emul_discard.fs_cache_key, k24_native.fs_cache_key);

        // Fallback log helper counts every emulated target creation while deduplicating log entries.
        let mut count = 0u64;
        let mut logs = Vec::new();
        super::record_depth_fallback_if_emulated(false, &mut count, &mut logs);
        assert_eq!(count, 0);
        assert_eq!(logs, Vec::<String>::new());
        super::record_depth_fallback_if_emulated(true, &mut count, &mut logs);
        super::record_depth_fallback_if_emulated(true, &mut count, &mut logs);
        assert_eq!(count, 2);
        assert_eq!(
            logs,
            vec![String::from(super::DEPTH_FALLBACK_D24_VIA_D32_LOG)]
        );
    }

    fn assert_emulated_d24_depth_sample(
        session: &mut Maxwell3dVkSession,
        vs: &[u8],
        fs: &[u8],
        layout: &Maxwell3dVertexLayout,
        depth_val: f32,
    ) {
        let expected_z24 = super::f32_to_z24(depth_val);
        let verts: Vec<u8> = [
            -1.0_f32, -1.0, depth_val, 1.0, //
            3.0, -1.0, depth_val, 1.0, //
            -1.0, 3.0, depth_val, 1.0, //
        ]
        .iter()
        .flat_map(|v| v.to_le_bytes())
        .collect();
        let vbs = [(0, verts.as_slice())];
        let make_desc = |ds: DepthState| Maxwell3dDrawDesc {
            vs_bytecode: vs,
            gs_bytecode: None,
            fs_bytecode: fs,
            topology: Maxwell3dTopology::TriangleList,
            vertex_layout: layout,
            vertex_buffers: &vbs,
            cbufs: &[],
            viewport: Maxwell3dViewport::full_target(4, 4).unwrap(),
            scissor: Maxwell3dScissor::full_target(4, 4),
            depth_state: ds,
            stencil_state: StencilState::default(),
            blend_state: BlendState::default(),
            rasterizer_state: RasterizerState::default(),
        };
        let ds_equal = DepthState {
            test_enable: true,
            write_enable: false,
            compare_op: CompareOp::Equal,
            ..DepthState::default()
        };
        let ds_less = DepthState {
            test_enable: true,
            write_enable: false,
            compare_op: CompareOp::Less,
            ..DepthState::default()
        };
        let ds_write = DepthState {
            test_enable: true,
            write_enable: true,
            compare_op: CompareOp::Always,
            ..DepthState::default()
        };

        // Clear to depth_val (quantized in clear_target_typed) -> EQUAL must pass all 16 px.
        session
            .clear_target_typed(
                Some(Maxwell3dClearColor::Float([0.0, 0.0, 0.0, 1.0])),
                Some(depth_val),
            )
            .unwrap();
        session.draw_arrays(&make_desc(ds_equal), 3, 0).unwrap();
        let eq_rgba = session.readback_rgba().unwrap();
        assert!(
            eq_rgba
                .as_chunks::<4>()
                .0
                .iter()
                .all(|px| *px == [255, 0, 0, 255]),
            "EQUAL failed at depth={depth_val}"
        );

        // Clear to depth_val -> LESS must reject all 16 px.
        session
            .clear_target_typed(
                Some(Maxwell3dClearColor::Float([0.0, 0.0, 0.0, 1.0])),
                Some(depth_val),
            )
            .unwrap();
        session.draw_arrays(&make_desc(ds_less), 3, 0).unwrap();
        let lt_rgba = session.readback_rgba().unwrap();
        assert!(
            lt_rgba
                .as_chunks::<4>()
                .0
                .iter()
                .all(|px| *px == [0, 0, 0, 255]),
            "LESS unexpectedly passed at depth={depth_val}"
        );

        // Write via fragment shader FragDepth quantization -> readback_depth_u24 bit-exact.
        session
            .clear_target_typed(
                Some(Maxwell3dClearColor::Float([0.0, 0.0, 0.0, 1.0])),
                Some(0.0),
            )
            .unwrap();
        session.draw_arrays(&make_desc(ds_write), 3, 0).unwrap();
        let rb = session.readback_depth_u24().unwrap();
        for (idx, chunk) in rb.as_chunks::<4>().0.iter().enumerate() {
            assert_eq!(
                u32::from_le_bytes(*chunk),
                expected_z24,
                "readback_depth_u24 mismatch at depth={depth_val} px={idx}"
            );
        }
    }

    #[test]
    fn rtx_d14_1_emulated_d24_prefetch_clear_quantization_and_upload_guards() {
        let ctx = VkHeadlessContext::new_with_d24_unorm_s8(
            &VkHeadlessConfig {
                require_validation: true,
                extra_instance_extensions: Vec::new(),
                extra_device_extensions: Vec::new(),
                device_name_filter: None,
            },
            false,
        )
        .unwrap();
        assert!(!ctx.d24_unorm_s8_supported());
        assert!(ctx.d32_sfloat_s8_supported());

        let policies = PolicySet::resolve(&[], Some("async_pipeline_compile=graphics")).effective;
        let cfg = Maxwell3dSessionConfig::from_policy_set_rt(
            4,
            4,
            MaxwellRtFormat::A8B8G8R8Unorm,
            &policies,
        );
        let mut session = Maxwell3dVkSession::new(ctx, &cfg).unwrap();
        assert!(!session.is_d24_emulated_via_d32());
        assert_eq!(session.d24_emulated_via_d32_count(), 0);
        assert_eq!(session.depth_fallback_logs(), &[] as &[String]);

        let vs = vs_passthrough_pos();
        let fs = fs_solid_color(1.0, 0.0, 0.0, 1.0);
        let layout = pos_only_layout();
        let ds_equal = DepthState {
            test_enable: true,
            write_enable: false,
            compare_op: CompareOp::Equal,
            ..DepthState::default()
        };

        // 1) Prefetch a D24 pipeline BEFORE depth_target is reconfigured to D24 (exercises
        //    PipelineCompilePool::prefetch + worker_loop resolving emulated D24 contract).
        session
            .prefetch_pipeline(PipelineCompileRequest {
                vs_bytecode: vs.clone(),
                gs_bytecode: None,
                fs_bytecode: fs.clone(),
                target_format: MaxwellRtFormat::A8B8G8R8Unorm,
                depth_format: MaxwellDepthFormat::D24UnormS8Uint,
                topology: Maxwell3dTopology::TriangleList,
                vertex_layout: layout.clone(),
                depth_state: ds_equal,
                stencil_state: StencilState::default(),
                blend_state: BlendState::default(),
                rasterizer_state: RasterizerState::default(),
            })
            .unwrap();
        let deadline = Instant::now() + Duration::from_secs(5);
        while session.async_prefetches_completed() == 0 && Instant::now() < deadline {
            thread::sleep(Duration::from_millis(5));
        }
        assert_eq!(session.async_prefetches_completed(), 1);

        // 2) Reconfigure to D24UnormS8Uint -> emulated via D32_SFLOAT_S8_UINT + observability.
        session
            .reconfigure_target_with_depth(
                4,
                4,
                MaxwellRtFormat::A8B8G8R8Unorm,
                MaxwellDepthFormat::D24UnormS8Uint,
            )
            .unwrap();
        assert!(session.is_d24_emulated_via_d32());
        assert_eq!(session.d24_emulated_via_d32_count(), 1);
        assert_eq!(
            session.depth_fallback_logs(),
            &[String::from(super::DEPTH_FALLBACK_D24_VIA_D32_LOG)]
        );
        assert_eq!(
            session.depth_target.as_ref().unwrap().vk_format,
            vk::Format::D32_SFLOAT_S8_UINT
        );
        let session_dbg = format!("{session:?}");
        assert!(session_dbg.contains("d24_emulated_via_d32: true"));
        assert!(session_dbg.contains("D32_SFLOAT_S8_UINT"));

        // 3) Upload guard: expected + 1 and expected - 1 bytes MUST fail closed with
        //    depth_upload_size_mismatch (no silent trailing-byte truncation).
        assert_eq!(
            session.upload_depth_target_u24(&[0u8; 4 * 4 * 4 + 1]),
            Err(VkBackendError::RecorderStateViolation(
                "depth_upload_size_mismatch"
            ))
        );
        assert_eq!(
            session.upload_depth_target_u24(&[0u8; 4 * 4 * 4 - 1]),
            Err(VkBackendError::RecorderStateViolation(
                "depth_upload_size_mismatch"
            ))
        );

        // 4) Non-power-of-2 depths (0.3, 1/3, 1.0, 0.5): clear_target_typed + EQUAL (hits
        //    prefetched pipeline on first sample) + LESS + readback_depth_u24 exact round-trip.
        for depth_val in [0.3_f32, 1.0_f32 / 3.0_f32, 1.0_f32, 0.5_f32] {
            assert_emulated_d24_depth_sample(&mut session, &vs, &fs, &layout, depth_val);
        }
        assert!(session.pipeline_cache_hits() >= 4);

        // 5) Resize in D24 increments count while keeping fallback log deduplicated at 1 entry;
        //    switching back to D32 flips is_d24_emulated_via_d32 to false while retaining count/log.
        session
            .reconfigure_target_with_depth(
                2,
                2,
                MaxwellRtFormat::A8B8G8R8Unorm,
                MaxwellDepthFormat::D24UnormS8Uint,
            )
            .unwrap();
        assert!(session.is_d24_emulated_via_d32());
        assert_eq!(session.d24_emulated_via_d32_count(), 2);
        assert_eq!(session.depth_fallback_logs().len(), 1);

        session
            .reconfigure_target_with_depth(
                2,
                2,
                MaxwellRtFormat::A8B8G8R8Unorm,
                MaxwellDepthFormat::D32SfloatS8Uint,
            )
            .unwrap();
        assert!(!session.is_d24_emulated_via_d32());
        assert_eq!(session.d24_emulated_via_d32_count(), 2);
        assert_eq!(session.depth_fallback_logs().len(), 1);

        let report = session.finish().unwrap();
        assert_eq!(report.error_count, 0);
        assert_eq!(report.warning_count, 0);
    }

    #[test]
    fn w19_rasterizer_extras_and_depth_bias_validators_gate_features() {
        use crate::maxwell_3d_state::{
            DepthBiasMode, DepthBiasParams, LogicOp, PolygonMode, PrimitiveRestartMode,
        };
        let mut limits = test_device_limits();
        let line_rs = RasterizerState {
            polygon_mode: PolygonMode::Line,
            ..RasterizerState::default()
        };
        assert!(
            super::validate_rasterizer_extras(Maxwell3dTopology::TriangleList, line_rs, &limits)
                .is_ok()
        );
        let logic_rs = RasterizerState {
            logic_op: Some(LogicOp::Xor),
            ..RasterizerState::default()
        };
        assert!(
            super::validate_rasterizer_extras(Maxwell3dTopology::TriangleList, logic_rs, &limits)
                .is_ok()
        );
        let restart_rs = RasterizerState {
            primitive_restart_mode: PrimitiveRestartMode::Enabled,
            ..RasterizerState::default()
        };
        assert!(
            super::validate_rasterizer_extras(
                Maxwell3dTopology::TriangleStrip,
                restart_rs,
                &limits
            )
            .is_ok()
        );
        assert_eq!(
            super::validate_rasterizer_extras(Maxwell3dTopology::TriangleList, restart_rs, &limits),
            Err(VkBackendError::RecorderStateViolation(
                "primitive_restart_non_strip_topology"
            ))
        );
        limits.extra_features = 0;
        assert_eq!(
            super::validate_rasterizer_extras(Maxwell3dTopology::TriangleList, line_rs, &limits),
            Err(VkBackendError::UnsupportedDeviceFeature(
                "maxwell3d_fill_mode_non_solid_unsupported"
            ))
        );
        // Non-polygon topologies canonicalize polygon_mode to Fill, so they never require fillModeNonSolid.
        for non_poly in [
            Maxwell3dTopology::PointList,
            Maxwell3dTopology::LineList,
            Maxwell3dTopology::LineStrip,
        ] {
            assert!(
                super::validate_rasterizer_extras(non_poly, line_rs, &limits).is_ok(),
                "non-polygon topology {non_poly:?} must ignore PolygonMode::Line"
            );
        }
        assert_eq!(
            super::validate_rasterizer_extras(Maxwell3dTopology::TriangleList, logic_rs, &limits),
            Err(VkBackendError::UnsupportedDeviceFeature(
                "maxwell3d_logic_op_unsupported"
            ))
        );
        let bias = DepthBiasParams {
            constant_factor_bits: 2.0_f32.to_bits(),
            clamp_bits: 0.1_f32.to_bits(),
            slope_factor_bits: 1.0_f32.to_bits(),
        };
        assert_eq!(
            super::validate_depth_bias_params(DepthBiasMode::Enabled, bias, &limits),
            Err(VkBackendError::UnsupportedDeviceFeature(
                "maxwell3d_depth_bias_clamp_unsupported"
            ))
        );
        for nan_bias in [
            DepthBiasParams {
                constant_factor_bits: f32::NAN.to_bits(),
                clamp_bits: 0,
                slope_factor_bits: 0,
            },
            DepthBiasParams {
                constant_factor_bits: 0,
                clamp_bits: f32::NAN.to_bits(),
                slope_factor_bits: 0,
            },
            DepthBiasParams {
                constant_factor_bits: 0,
                clamp_bits: 0,
                slope_factor_bits: f32::NAN.to_bits(),
            },
        ] {
            assert_eq!(
                super::validate_depth_bias_params(DepthBiasMode::Enabled, nan_bias, &limits),
                Err(VkBackendError::RecorderStateViolation("invalid_depth_bias"))
            );
        }
        limits.extra_features = Maxwell3dDeviceLimits::FEAT_ALL_EXTRA;
        assert_eq!(
            super::validate_depth_bias_params(DepthBiasMode::Enabled, bias, &limits),
            Ok((2.0, 0.1, 1.0))
        );
        assert_eq!(
            super::validate_depth_bias_params(DepthBiasMode::Disabled, bias, &limits),
            Ok((0.0, 0.0, 0.0))
        );
        // D-Δ14-1 [D3]: depth bias fails closed on emulated D24, allowed on native D24 and D32.
        let bias_rs = RasterizerState {
            depth_bias_mode: DepthBiasMode::Enabled,
            ..RasterizerState::default()
        };
        let mut emu_limits = test_device_limits();
        emu_limits.d24_unorm_s8_supported = false;
        let d24_mode = viberden_policy::DepthD24EarlyZMode::EarlyZPreserved;
        let chk_bias = |fmt, lim| {
            super::resolve_pipeline_depth_contract(
                fmt,
                lim,
                DepthState::default(),
                bias_rs,
                d24_mode,
            )
        };
        assert_eq!(
            chk_bias(MaxwellDepthFormat::D24UnormS8Uint, &emu_limits),
            Err(VkBackendError::UnsupportedDeviceFeature(
                "maxwell3d_depth_bias_unsupported_on_emulated_d24"
            ))
        );
        assert!(chk_bias(MaxwellDepthFormat::D32SfloatS8Uint, &emu_limits).is_ok());
        assert!(chk_bias(MaxwellDepthFormat::D24UnormS8Uint, &test_device_limits()).is_ok());

        // Live Maxwell3dDeviceLimits::from_context enables all 3 extra features on RTX.
        let ctx = VkHeadlessContext::new(&VkHeadlessConfig {
            require_validation: true,
            extra_instance_extensions: Vec::new(),
            extra_device_extensions: Vec::new(),
            device_name_filter: None,
        })
        .unwrap();
        let live_limits = Maxwell3dDeviceLimits::from_context(&ctx).unwrap();
        assert!(live_limits.fill_mode_non_solid());
        assert!(live_limits.depth_bias_clamp());
        assert!(live_limits.logic_op());
        assert_eq!(ctx.finish().unwrap().error_count, 0);
    }

    #[test]
    fn w19_restart_bounds_and_swizzle_pipeline_key() {
        use crate::maxwell_3d_state::PrimitiveRestartMode;
        let limits = test_device_limits();
        // validate_indexed_vertex_bounds_with_restart handles U16 (0xFFFF) and U32 (u32::MAX) sentinels.
        let layout = Maxwell3dVertexLayout::single_stream(
            16,
            vec![Maxwell3dVertexAttribute {
                location: 0,
                binding: 0,
                format: Maxwell3dVertexFormat::Float4,
                offset: 0,
            }],
        );
        let vb = vec![0u8; 48]; // 3 vertices
        let u16_idx: Vec<u8> = [0u16, 1, 2, u16::MAX]
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect();
        assert_eq!(
            super::validate_indexed_vertex_bounds_with_restart(
                &layout,
                &[(0, &vb)],
                &u16_idx,
                Maxwell3dIndexType::U16,
                0,
                4,
                0,
                0,
                1,
                PrimitiveRestartMode::Enabled,
            ),
            Ok(true)
        );
        assert_eq!(
            super::validate_indexed_vertex_bounds_with_restart(
                &layout,
                &[(0, &vb)],
                &u16_idx,
                Maxwell3dIndexType::U16,
                0,
                4,
                0,
                0,
                1,
                PrimitiveRestartMode::Disabled,
            ),
            Ok(false)
        );
        let u32_idx: Vec<u8> = [0u32, 1, 2, u32::MAX]
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect();
        assert_eq!(
            super::validate_indexed_vertex_bounds_with_restart(
                &layout,
                &[(0, &vb)],
                &u32_idx,
                Maxwell3dIndexType::U32,
                0,
                4,
                0,
                0,
                1,
                PrimitiveRestartMode::Enabled,
            ),
            Ok(true)
        );
        assert_eq!(
            super::validate_indexed_vertex_bounds_with_restart(
                &layout,
                &[(0, &vb)],
                &u32_idx,
                Maxwell3dIndexType::U32,
                0,
                4,
                0,
                0,
                1,
                PrimitiveRestartMode::Disabled,
            ),
            Ok(false)
        );

        // compute_pipeline_key distinguishes viewport_swizzle and convert_depth_mode_minus_one_to_one.
        let vs = build_stream(
            MaxwellHeader::synthetic_vertex(&[(0, 0xF)], 0xF, &[]),
            &[enc_exit()],
        );
        let fs = build_stream(
            MaxwellHeader::synthetic_fragment(&[], 0xF, false),
            &[enc_exit()],
        );
        let tcfg = viberden_shader::TranslateConfig::default();
        let k_base = super::compute_pipeline_key(
            &vs,
            &fs,
            &[MaxwellRtFormat::A8B8G8R8Unorm],
            MaxwellDepthFormat::D32SfloatS8Uint,
            Maxwell3dTopology::TriangleList,
            &layout,
            DepthState::default(),
            StencilState::default(),
            &[BlendState::default()],
            RasterizerState::default(),
            &limits,
            &tcfg,
        )
        .unwrap();
        let k_swiz = super::compute_pipeline_key(
            &vs,
            &fs,
            &[MaxwellRtFormat::A8B8G8R8Unorm],
            MaxwellDepthFormat::D32SfloatS8Uint,
            Maxwell3dTopology::TriangleList,
            &layout,
            DepthState::default(),
            StencilState::default(),
            &[BlendState::default()],
            RasterizerState {
                viewport_swizzle: viberden_shader::ViewportSwizzle::from_maxwell_raw(0x6430),
                ..RasterizerState::default()
            },
            &limits,
            &tcfg,
        )
        .unwrap();
        let k_depth = super::compute_pipeline_key(
            &vs,
            &fs,
            &[MaxwellRtFormat::A8B8G8R8Unorm],
            MaxwellDepthFormat::D32SfloatS8Uint,
            Maxwell3dTopology::TriangleList,
            &layout,
            DepthState::default(),
            StencilState::default(),
            &[BlendState::default()],
            RasterizerState {
                convert_depth_mode_minus_one_to_one: true,
                ..RasterizerState::default()
            },
            &limits,
            &tcfg,
        )
        .unwrap();
        assert_ne!(k_base.vs_cache_key, k_swiz.vs_cache_key);
        assert_ne!(k_base.vs_cache_key, k_depth.vs_cache_key);
        assert_ne!(k_swiz.vs_cache_key, k_depth.vs_cache_key);
    }

    #[test]
    fn w19_non_polygon_topology_canonicalizes_polygon_mode_in_pipeline_key() {
        let vs = build_stream(
            MaxwellHeader::synthetic_vertex(&[(0, 0xF)], 0xF, &[]),
            &[enc_exit()],
        );
        let fs = build_stream(
            MaxwellHeader::synthetic_fragment(&[], 0xF, false),
            &[enc_exit()],
        );
        let layout = Maxwell3dVertexLayout::default();
        let limits = test_device_limits();
        let tcfg = viberden_shader::TranslateConfig::default();
        // Non-polygon topologies canonicalize polygon_mode to Fill in Maxwell3dPipelineKey.
        let k_pt_fill = super::compute_pipeline_key(
            &vs,
            &fs,
            &[MaxwellRtFormat::A8B8G8R8Unorm],
            MaxwellDepthFormat::D32SfloatS8Uint,
            Maxwell3dTopology::PointList,
            &layout,
            DepthState::default(),
            StencilState::default(),
            &[BlendState::default()],
            RasterizerState::default(),
            &limits,
            &tcfg,
        )
        .unwrap();
        let k_pt_line = super::compute_pipeline_key(
            &vs,
            &fs,
            &[MaxwellRtFormat::A8B8G8R8Unorm],
            MaxwellDepthFormat::D32SfloatS8Uint,
            Maxwell3dTopology::PointList,
            &layout,
            DepthState::default(),
            StencilState::default(),
            &[BlendState::default()],
            RasterizerState {
                polygon_mode: crate::maxwell_3d_state::PolygonMode::Line,
                ..RasterizerState::default()
            },
            &limits,
            &tcfg,
        )
        .unwrap();
        assert_eq!(k_pt_fill, k_pt_line);
    }

    #[test]
    fn w20a_depth_clamp_feature_gate_lower_left_key_and_depth_bounds_normalization() {
        let vs = build_stream(
            MaxwellHeader::synthetic_vertex(&[(0, 0xF)], 0xF, &[]),
            &[enc_exit()],
        );
        let fs = build_stream(
            MaxwellHeader::synthetic_fragment(&[], 0xF, false),
            &[enc_exit()],
        );
        let layout = Maxwell3dVertexLayout::default();
        let limits = test_device_limits();
        let mut limits_no_clamp = limits;
        limits_no_clamp.extra_features &= !Maxwell3dDeviceLimits::FEAT_DEPTH_CLAMP;
        assert!(limits.depth_clamp());
        assert!(!limits_no_clamp.depth_clamp());
        let tcfg = viberden_shader::TranslateConfig::default();

        // 1) depth_clamp_enable fails closed when device lacks features.depthClamp.
        let rs_clamp = RasterizerState {
            depth_clamp_enable: true,
            ..RasterizerState::default()
        };
        assert_eq!(
            super::compute_pipeline_key(
                &vs,
                &fs,
                &[MaxwellRtFormat::A8B8G8R8Unorm],
                MaxwellDepthFormat::D32SfloatS8Uint,
                Maxwell3dTopology::TriangleList,
                &layout,
                DepthState::default(),
                StencilState::default(),
                &[BlendState::default()],
                rs_clamp,
                &limits_no_clamp,
                &tcfg,
            ),
            Err(VkBackendError::UnsupportedDeviceFeature(
                "maxwell3d_depth_clamp_unsupported"
            ))
        );

        let k_base = super::compute_pipeline_key(
            &vs,
            &fs,
            &[MaxwellRtFormat::A8B8G8R8Unorm],
            MaxwellDepthFormat::D32SfloatS8Uint,
            Maxwell3dTopology::TriangleList,
            &layout,
            DepthState::default(),
            StencilState::default(),
            &[BlendState::default()],
            RasterizerState::default(),
            &limits,
            &tcfg,
        )
        .unwrap();
        let k_clamp = super::compute_pipeline_key(
            &vs,
            &fs,
            &[MaxwellRtFormat::A8B8G8R8Unorm],
            MaxwellDepthFormat::D32SfloatS8Uint,
            Maxwell3dTopology::TriangleList,
            &layout,
            DepthState::default(),
            StencilState::default(),
            &[BlendState::default()],
            rs_clamp,
            &limits,
            &tcfg,
        )
        .unwrap();
        assert_ne!(k_base, k_clamp);

        // 2) lower_left_frag_coord_height_bits enters fs_cache_key.
        let k_ll = super::compute_pipeline_key(
            &vs,
            &fs,
            &[MaxwellRtFormat::A8B8G8R8Unorm],
            MaxwellDepthFormat::D32SfloatS8Uint,
            Maxwell3dTopology::TriangleList,
            &layout,
            DepthState::default(),
            StencilState::default(),
            &[BlendState::default()],
            RasterizerState {
                lower_left_frag_coord_height_bits: Some(480.0_f32.to_bits()),
                ..RasterizerState::default()
            },
            &limits,
            &tcfg,
        )
        .unwrap();
        assert_ne!(k_base.fs_cache_key, k_ll.fs_cache_key);

        // 3) D-W18-3: DepthState with !bounds_test_enable normalizes min/max bounds bits in key.
        let ds_stale = DepthState {
            bounds_test_enable: false,
            min_depth_bounds_bits: f32::NAN.to_bits(),
            max_depth_bounds_bits: 0.75_f32.to_bits(),
            ..DepthState::default()
        };
        let k_stale = super::compute_pipeline_key(
            &vs,
            &fs,
            &[MaxwellRtFormat::A8B8G8R8Unorm],
            MaxwellDepthFormat::D32SfloatS8Uint,
            Maxwell3dTopology::TriangleList,
            &layout,
            ds_stale,
            StencilState::default(),
            &[BlendState::default()],
            RasterizerState::default(),
            &limits,
            &tcfg,
        )
        .unwrap();
        assert_eq!(k_base, k_stale);

        // 4) [B1] D-Δ14-1 emulated D24 + depthClampEnable quantizes vk_vp.min_depth/max_depth.
        let raw_vp = vk::Viewport {
            x: 1.0,
            y: 2.0,
            width: 4.0,
            height: 8.0,
            min_depth: 0.3125_f32, // 0x3EA0_0000 -> quantizes to 0x3EA0_0001
            max_depth: 0.4375_f32, // 0x3EE0_0000 -> quantizes to 0x3EE0_0001
        };
        let q_vp = super::effective_vk_viewport_for_depth_clamp(raw_vp, true, true);
        assert_eq!(q_vp.x, 1.0);
        assert_eq!(q_vp.y, 2.0);
        assert_eq!(q_vp.width, 4.0);
        assert_eq!(q_vp.height, 8.0);
        assert_eq!(q_vp.min_depth.to_bits(), 0x3EA0_0001);
        assert_eq!(q_vp.max_depth.to_bits(), 0x3EE0_0001);
        for (emu, clamp) in [(false, true), (true, false), (false, false)] {
            let unq = super::effective_vk_viewport_for_depth_clamp(raw_vp, emu, clamp);
            assert_eq!(unq.min_depth.to_bits(), 0.3125_f32.to_bits());
            assert_eq!(unq.max_depth.to_bits(), 0.4375_f32.to_bits());
        }
    }

    #[test]
    fn w22_all_hw_spec_formats_map_deterministically_to_vk_or_unsupported() {
        use viberden_hw_spec::maxwell::{
            ALL_KNOWN_TEXTURE_FORMATS, ALL_MAXWELL_RT_FORMATS, ALL_MAXWELL_ZETA_FORMATS,
            ComponentType, MaxwellFormatAspect, MaxwellZetaFormat, TextureFormat,
        };

        use super::{
            UnsupportedHostFormatReason, map_rt_format_to_vk, map_tic_format_to_vk,
            map_zeta_format_to_host_depth,
        };
        use crate::maxwell_3d_state::resolve_host_depth_vk_format;

        // 1) Every Maxwell RT format in viberden-hw-spec maps to a concrete non-UNDEFINED VkFormat.
        for fmt in ALL_MAXWELL_RT_FORMATS {
            let vk_fmt = map_rt_format_to_vk(fmt);
            assert_ne!(vk_fmt, vk::Format::UNDEFINED, "unmapped RT {fmt:?}");
            let info = fmt.format_info();
            assert_eq!(info.aspect, MaxwellFormatAspect::Color);
            assert_eq!(info.bytes_per_block, fmt.bytes_per_pixel());
            assert!(!info.is_compressed);
        }

        // 2) Every Maxwell Zeta format in viberden-hw-spec maps to either a concrete VkFormat
        //    (via MaxwellDepthFormat) or an explicit UnsupportedHostFormatReason.
        let mut supported_zeta = 0usize;
        let mut unsupported_zeta = 0usize;
        for fmt in ALL_MAXWELL_ZETA_FORMATS {
            let info = fmt.format_info();
            assert_eq!(info.bytes_per_block, fmt.bytes_per_pixel());
            match map_zeta_format_to_host_depth(fmt) {
                Ok(host_depth) => {
                    let (vk_fmt, emulated) =
                        resolve_host_depth_vk_format(host_depth, true, true).unwrap();
                    assert_ne!(vk_fmt, vk::Format::UNDEFINED, "unmapped Zeta {fmt:?}");
                    assert!(!emulated);
                    supported_zeta += 1;
                }
                Err(UnsupportedHostFormatReason::ZetaFormatNotImplemented) => {
                    assert!(matches!(
                        fmt,
                        MaxwellZetaFormat::Z16Unorm
                            | MaxwellZetaFormat::X8Z24Unorm
                            | MaxwellZetaFormat::V8Z24Unorm
                    ));
                    unsupported_zeta += 1;
                }
                Err(other) => panic!("unexpected reason for Zeta {fmt:?}: {other:?}"),
            }
        }
        assert_eq!(supported_zeta, 8);
        assert_eq!(unsupported_zeta, 0);

        // 3) Every catalogued TIC TextureFormat in viberden-hw-spec carries format_info and maps
        //    deterministically to either a concrete VkFormat or TicFormatNotImplemented.
        let mut supported_tic = 0usize;
        let mut unsupported_tic = 0usize;
        for fmt in ALL_KNOWN_TEXTURE_FORMATS {
            assert!(
                fmt.format_info().is_some(),
                "missing format_info for {fmt:?}"
            );
            match map_tic_format_to_vk(fmt, [ComponentType::Unorm; 4], false) {
                Ok(vk_fmt) => {
                    assert_ne!(vk_fmt, vk::Format::UNDEFINED);
                    supported_tic += 1;
                }
                Err(UnsupportedHostFormatReason::TicFormatNotImplemented) => {
                    assert_ne!(fmt, TextureFormat::A8B8G8R8);
                    unsupported_tic += 1;
                }
                Err(other) => panic!("unexpected reason for TIC {fmt:?}: {other:?}"),
            }
            // Invalid format/component combos fail closed deterministically.
            assert_eq!(
                map_tic_format_to_vk(fmt, [ComponentType::Unorm; 4], true),
                match fmt {
                    TextureFormat::A8B8G8R8 => Ok(vk::Format::R8G8B8A8_SRGB),
                    f if super::is_astc_2d_tic_format(f) => Ok(vk::Format::R8G8B8A8_SRGB),
                    TextureFormat::DXT1 => Ok(vk::Format::BC1_RGBA_SRGB_BLOCK),
                    TextureFormat::DXT23 => Ok(vk::Format::BC2_SRGB_BLOCK),
                    TextureFormat::DXT45 => Ok(vk::Format::BC3_SRGB_BLOCK),
                    TextureFormat::BC7U => Ok(vk::Format::BC7_SRGB_BLOCK),
                    _ => Err(UnsupportedHostFormatReason::TicFormatNotImplemented),
                }
            );
        }
        assert!(
            supported_tic >= 14,
            "expected >=14 UNORM/BC/depth TIC formats"
        );
        assert!(unsupported_tic > 0);
        // Spot-check BC1-BC7, SNORM/FLOAT, depth, and fail-closed integer/packed formats.
        assert_eq!(
            map_tic_format_to_vk(TextureFormat::DXT1, [ComponentType::Unorm; 4], false),
            Ok(vk::Format::BC1_RGBA_UNORM_BLOCK)
        );
        assert_eq!(
            map_tic_format_to_vk(TextureFormat::DXT23, [ComponentType::Unorm; 4], false),
            Ok(vk::Format::BC2_UNORM_BLOCK)
        );
        assert_eq!(
            map_tic_format_to_vk(TextureFormat::DXT45, [ComponentType::Unorm; 4], false),
            Ok(vk::Format::BC3_UNORM_BLOCK)
        );
        assert_eq!(
            map_tic_format_to_vk(TextureFormat::DXN1, [ComponentType::Snorm; 4], false),
            Ok(vk::Format::BC4_SNORM_BLOCK)
        );
        assert_eq!(
            map_tic_format_to_vk(TextureFormat::DXN2, [ComponentType::Snorm; 4], false),
            Ok(vk::Format::BC5_SNORM_BLOCK)
        );
        assert_eq!(
            map_tic_format_to_vk(TextureFormat::BC6H_SF16, [ComponentType::Float; 4], false),
            Ok(vk::Format::BC6H_SFLOAT_BLOCK)
        );
        assert_eq!(
            map_tic_format_to_vk(TextureFormat::BC6H_UF16, [ComponentType::Float; 4], false),
            Ok(vk::Format::BC6H_UFLOAT_BLOCK)
        );
        assert_eq!(
            map_tic_format_to_vk(TextureFormat::BC7U, [ComponentType::Unorm; 4], false),
            Ok(vk::Format::BC7_UNORM_BLOCK)
        );
        assert_eq!(
            map_tic_format_to_vk(
                TextureFormat::R32G32B32A32,
                [ComponentType::Float; 4],
                false
            ),
            Ok(vk::Format::R32G32B32A32_SFLOAT)
        );
        assert_eq!(
            map_tic_format_to_vk(TextureFormat::B10G11R11, [ComponentType::Float; 4], false),
            Ok(vk::Format::B10G11R11_UFLOAT_PACK32)
        );
        assert_eq!(
            map_tic_format_to_vk(TextureFormat::E5B9G9R9, [ComponentType::Float; 4], false),
            Ok(vk::Format::E5B9G9R9_UFLOAT_PACK32)
        );
        assert_eq!(
            map_tic_format_to_vk(TextureFormat::A8B8G8R8, [ComponentType::Float; 4], false),
            Err(UnsupportedHostFormatReason::TicFormatNotImplemented)
        );
        assert!(is_bc_vk_format(vk::Format::BC1_RGBA_UNORM_BLOCK));
        assert!(is_bc_vk_format(vk::Format::BC7_SRGB_BLOCK));
        assert!(!is_bc_vk_format(vk::Format::R8G8B8A8_UNORM));
        assert_eq!(
            tic_format_aspect(TextureFormat::R32),
            vk::ImageAspectFlags::COLOR
        );
        assert_eq!(
            tic_format_aspect(TextureFormat::Z32),
            vk::ImageAspectFlags::DEPTH
        );
        assert_eq!(
            tic_format_aspect(TextureFormat::Z16),
            vk::ImageAspectFlags::DEPTH
        );
    }

    #[test]
    fn w22c_device_limits_texture_caps() {
        let vk_lim = vk::PhysicalDeviceLimits {
            max_sampler_anisotropy: 16.0,
            max_sampler_lod_bias: 15.0,
            min_texel_gather_offset: -32,
            max_texel_gather_offset: 31,
            ..vk::PhysicalDeviceLimits::default()
        };
        let mut lim = Maxwell3dDeviceLimits::from_vk_limits(
            &vk_lim,
            true,
            true,
            true,
            super::DepthFormatSupport {
                d24_unorm_s8: true,
                d32_sfloat_s8: true,
            },
            0,
        );
        assert!(!lim.texture_compression_bc());
        assert!(!lim.sampler_anisotropy());
        assert!(!lim.image_cube_array());
        assert!(!lim.shader_image_gather_extended());
        assert!(!lim.sampler_mirror_clamp_to_edge);
        assert_eq!(lim.max_sampler_anisotropy.to_bits(), 16.0_f32.to_bits());
        assert_eq!(lim.max_sampler_lod_bias.to_bits(), 15.0_f32.to_bits());
        assert_eq!(lim.min_texel_gather_offset, -32);
        assert_eq!(lim.max_texel_gather_offset, 31);

        lim.extra_features |= Maxwell3dDeviceLimits::FEAT_TEXTURE_COMPRESSION_BC
            | Maxwell3dDeviceLimits::FEAT_SAMPLER_ANISOTROPY
            | Maxwell3dDeviceLimits::FEAT_IMAGE_CUBE_ARRAY
            | Maxwell3dDeviceLimits::FEAT_SHADER_IMAGE_GATHER_EXTENDED;
        assert!(lim.texture_compression_bc());
        assert!(lim.sampler_anisotropy());
        assert!(lim.image_cube_array());
        assert!(lim.shader_image_gather_extended());
        let caps = lim.to_shader_device_caps();
        assert!(caps.supports_image_cube_array);
        assert!(caps.supports_image_gather_extended);
        assert_eq!(caps.supports_shader_clip_distance, lim.shader_clip_distance);
        assert!(!caps.supports_shader_clip_distance);
        assert!(!caps.supports_geometry_shader);
        assert!(!caps.supports_multi_viewport);
        lim.shader_clip_distance = true;
        assert!(lim.to_shader_device_caps().supports_shader_clip_distance);
    }

    #[test]
    fn w22c_map_tic_format_exhaustive_and_validate_upload() {
        use super::map_tic_format_to_vk;
        use viberden_hw_spec::maxwell::{ComponentType, TextureFormat};

        let u = ComponentType::Unorm;
        let s = ComponentType::Snorm;
        let f = ComponentType::Float;
        let ui = ComponentType::Uint;
        let si = ComponentType::Sint;
        // Exhaustive table-driven check of supported map_tic_format_to_vk arms
        // (UNORM/SNORM/UINT/SINT/FLOAT/sRGB/depth/BC).
        let tic_cases: [(u8, [ComponentType; 4], bool, vk::Format); 48] = [
            (0x08, [s, s, s, s], false, vk::Format::R8G8B8A8_SNORM),
            (0x08, [ui, ui, ui, ui], false, vk::Format::R8G8B8A8_UINT),
            (0x08, [si, si, si, si], false, vk::Format::R8G8B8A8_SINT),
            (0x07, [u, u, u, u], false, vk::Format::R8G8B8A8_UNORM),
            (0x07, [u, u, u, u], true, vk::Format::R8G8B8A8_SRGB),
            (0x07, [s, s, s, s], false, vk::Format::R8G8B8A8_SNORM),
            (0x07, [ui, ui, ui, ui], false, vk::Format::R8G8B8A8_UINT),
            (0x07, [si, si, si, si], false, vk::Format::R8G8B8A8_SINT),
            (0x1D, [u, u, u, u], false, vk::Format::R8_UNORM),
            (0x1D, [s, s, s, s], false, vk::Format::R8_SNORM),
            (0x1D, [ui, ui, ui, ui], false, vk::Format::R8_UINT),
            (0x1D, [si, si, si, si], false, vk::Format::R8_SINT),
            (0x18, [u, u, u, u], false, vk::Format::R8G8_UNORM),
            (0x18, [s, s, s, s], false, vk::Format::R8G8_SNORM),
            (0x18, [ui, ui, ui, ui], false, vk::Format::R8G8_UINT),
            (0x18, [si, si, si, si], false, vk::Format::R8G8_SINT),
            (0x15, [u, u, u, u], false, vk::Format::B5G6R5_UNORM_PACK16),
            (0x1B, [u, u, u, u], false, vk::Format::R16_UNORM),
            (0x1B, [s, s, s, s], false, vk::Format::R16_SNORM),
            (0x1B, [ui, ui, ui, ui], false, vk::Format::R16_UINT),
            (0x1B, [si, si, si, si], false, vk::Format::R16_SINT),
            (0x1B, [f, f, f, f], false, vk::Format::R16_SFLOAT),
            (0x0C, [u, u, u, u], false, vk::Format::R16G16_UNORM),
            (0x0C, [s, s, s, s], false, vk::Format::R16G16_SNORM),
            (0x0C, [ui, ui, ui, ui], false, vk::Format::R16G16_UINT),
            (0x0C, [si, si, si, si], false, vk::Format::R16G16_SINT),
            (0x0C, [f, f, f, f], false, vk::Format::R16G16_SFLOAT),
            (0x03, [u, u, u, u], false, vk::Format::R16G16B16A16_UNORM),
            (0x03, [s, s, s, s], false, vk::Format::R16G16B16A16_SNORM),
            (0x03, [ui, ui, ui, ui], false, vk::Format::R16G16B16A16_UINT),
            (0x03, [si, si, si, si], false, vk::Format::R16G16B16A16_SINT),
            (0x03, [f, f, f, f], false, vk::Format::R16G16B16A16_SFLOAT),
            (0x0F, [f, f, f, f], false, vk::Format::R32_SFLOAT),
            (0x0F, [ui, ui, ui, ui], false, vk::Format::R32_UINT),
            (0x0F, [si, si, si, si], false, vk::Format::R32_SINT),
            (0x04, [f, f, f, f], false, vk::Format::R32G32_SFLOAT),
            (0x04, [ui, ui, ui, ui], false, vk::Format::R32G32_UINT),
            (0x04, [si, si, si, si], false, vk::Format::R32G32_SINT),
            (0x01, [ui, ui, ui, ui], false, vk::Format::R32G32B32A32_UINT),
            (0x01, [si, si, si, si], false, vk::Format::R32G32B32A32_SINT),
            (
                0x09,
                [u, u, u, u],
                false,
                vk::Format::A2B10G10R10_UNORM_PACK32,
            ),
            (
                0x09,
                [ui, ui, ui, ui],
                false,
                vk::Format::A2B10G10R10_UINT_PACK32,
            ),
            (0x2F, [f, f, f, f], false, vk::Format::D32_SFLOAT),
            (0x2F, [f, ui, ui, ui], false, vk::Format::D32_SFLOAT),
            (0x05, [f, ui, u, u], false, vk::Format::D32_SFLOAT),
            (0x30, [f, ui, u, u], false, vk::Format::D32_SFLOAT),
            (0x0D, [u, ui, u, u], false, vk::Format::D32_SFLOAT),
            (0x0E, [ui, u, u, u], false, vk::Format::D32_SFLOAT),
        ];
        for (raw, ct, srgb, exp) in tic_cases {
            let tf = TextureFormat::from_raw(u32::from(raw)).unwrap();
            assert_eq!(map_tic_format_to_vk(tf, ct, srgb), Ok(exp));
            if !(srgb || raw == 0x07 && matches!(ct[0], ComponentType::Unorm)) {
                assert!(map_tic_format_to_vk(tf, ct, true).is_err());
            }
        }
        assert_eq!(
            map_tic_format_to_vk(TextureFormat::Z16, [u, u, u, u], false),
            Ok(vk::Format::D16_UNORM)
        );
        assert_eq!(
            map_tic_format_to_vk(TextureFormat::Z16, [u, ui, ui, ui], false),
            Ok(vk::Format::D16_UNORM)
        );
        // Fail closed on mixed component_types, unverified 16-bit packed formats (0x14, 0x12),
        // and invalid component type pairings.
        for (tf, ct) in [
            (TextureFormat::A8B8G8R8, [u, s, u, u]),
            (TextureFormat::G8R8, [u, s, u, u]),
            (TextureFormat::R16G16, [f, u, f, f]),
            (TextureFormat::R16G16B16A16, [u, u, u, s]),
            (TextureFormat::R32, [u, u, u, u]),
            (TextureFormat::R32G32, [s, s, s, s]),
            (TextureFormat::A2B10G10R10, [si, si, si, si]),
            (TextureFormat::B5G6R5, [u, u, s, u]),
            (TextureFormat::A1B5G5R5, [u, u, u, u]),
            (TextureFormat::A4B4G4R4, [u, u, u, u]),
            (TextureFormat::DXT1, [u, u, u, s]),
            (TextureFormat::DXT23, [u, s, u, u]),
            (TextureFormat::DXT23, [s, s, s, s]),
            (TextureFormat::DXT45, [u, s, u, u]),
            (TextureFormat::DXT45, [s, s, s, s]),
            (TextureFormat::DXN1, [u, s, u, u]),
            (TextureFormat::DXN2, [u, s, u, u]),
            (TextureFormat::BC6H_SF16, [f, f, u, f]),
            (TextureFormat::BC6H_UF16, [f, u, f, f]),
            (TextureFormat::BC7U, [u, s, u, u]),
            (TextureFormat::Z24S8, [u, ui, ui, ui]),
            (TextureFormat::S8Z24, [ui, u, ui, ui]),
            (TextureFormat::ZF32_X24S8, [ui, ui, ui, ui]),
            (TextureFormat::Z32, [f, s, ui, ui]),
            (TextureFormat::Z16, [u, s, ui, ui]),
            (TextureFormat::B10G11R11, [f, f, u, f]),
            (TextureFormat::E5B9G9R9, [f, f, u, f]),
        ] {
            assert!(
                map_tic_format_to_vk(tf, ct, false).is_err(),
                "{tf:?} {ct:?} must fail closed"
            );
        }
        assert!(map_tic_format_to_vk(TextureFormat::B10G11R11, [f; 4], true).is_err());
        assert!(map_tic_format_to_vk(TextureFormat::E5B9G9R9, [f; 4], true).is_err());
        assert_eq!(
            map_tic_format_to_vk(TextureFormat::DXN1, [u; 4], false),
            Ok(vk::Format::BC4_UNORM_BLOCK)
        );
        assert_eq!(
            map_tic_format_to_vk(TextureFormat::DXN2, [u; 4], false),
            Ok(vk::Format::BC5_UNORM_BLOCK)
        );
    }

    #[test]
    fn w22c_validate_texture_upload_preconditions_and_caps() {
        let mut lim = Maxwell3dDeviceLimits::from_vk_limits(
            &vk::PhysicalDeviceLimits {
                max_image_dimension1_d: 4096,
                max_image_dimension2_d: 4096,
                max_image_dimension3_d: 256,
                max_image_dimension_cube: 4096,
                max_image_array_layers: 256,
                ..vk::PhysicalDeviceLimits::default()
            },
            true,
            true,
            true,
            super::DepthFormatSupport {
                d24_unorm_s8: true,
                d32_sfloat_s8: true,
            },
            Maxwell3dDeviceLimits::FEAT_TEXTURE_COMPRESSION_BC
                | Maxwell3dDeviceLimits::FEAT_SAMPLER_ANISOTROPY
                | Maxwell3dDeviceLimits::FEAT_IMAGE_CUBE_ARRAY
                | Maxwell3dDeviceLimits::FEAT_SHADER_IMAGE_GATHER_EXTENDED,
        );
        lim.sampler_mirror_clamp_to_edge = true;
        // validate_texture_upload checks every precondition and BC / CubeArray / MirrorClampToEdge / 2DMs gates.
        let px = [0u8; 4];
        let reg = vec![Maxwell3dMipCopyRegion {
            mip_level: 0,
            width: 1,
            height: 1,
            depth: 1,
            buffer_offset: 0,
            buffer_row_length: 0,
            buffer_image_height: 0,
        }];
        let base_up = Maxwell3dTextureUpload {
            vk_format: vk::Format::R8G8B8A8_UNORM,
            is_bc: false,
            aspect: vk::ImageAspectFlags::COLOR,
            target: viberden_shader::TexTarget::Color2D,
            width: 1,
            height: 1,
            depth: 1,
            array_layers: 1,
            mip_levels: 1,
            swizzle: [vk::ComponentSwizzle::IDENTITY; 4],
            mip_regions: reg,
            sampler: Maxwell3dSamplerConfig::default(),
            data: &px,
        };
        let val = Maxwell3dVkSession::validate_texture_upload;
        assert!(val(ShaderStage::Fragment, 0, &base_up, &lim).is_ok());
        assert!(val(ShaderStage::Compute, 0, &base_up, &lim).is_err());
        assert!(val(ShaderStage::Fragment, MAX_TEXTURE_2D_SLOTS, &base_up, &lim).is_err());
        let bad_muts: [fn(&mut Maxwell3dTextureUpload<'_>); 7] = [
            |u| u.width = 0,
            |u| u.height = 0,
            |u| u.depth = 0,
            |u| u.array_layers = 0,
            |u| u.mip_levels = 0,
            |u| u.data = &[],
            |u| u.mip_regions.clear(),
        ];
        for mutate in bad_muts {
            let mut u = Maxwell3dTextureUpload {
                mip_regions: base_up.mip_regions.clone(),
                ..base_up
            };
            mutate(&mut u);
            assert!(val(ShaderStage::Fragment, 0, &u, &lim).is_err());
        }
        // [B6] Color2DMs / ColorArray2DMs must fail closed until MSAA image upload is supported.
        for ms_target in [
            viberden_shader::TexTarget::Color2DMs,
            viberden_shader::TexTarget::ColorArray2DMs,
        ] {
            let ms_up = Maxwell3dTextureUpload {
                target: ms_target,
                mip_regions: base_up.mip_regions.clone(),
                ..base_up
            };
            assert!(val(ShaderStage::Fragment, 0, &ms_up, &lim).is_err());
        }

        let mut no_caps = lim;
        no_caps.extra_features = 0;
        no_caps.sampler_mirror_clamp_to_edge = false;
        let bc_up = Maxwell3dTextureUpload {
            is_bc: true,
            mip_regions: base_up.mip_regions.clone(),
            ..base_up
        };
        assert!(val(ShaderStage::Fragment, 0, &bc_up, &no_caps).is_err());
        assert!(val(ShaderStage::Fragment, 0, &bc_up, &lim).is_ok());
        let cube_arr = Maxwell3dTextureUpload {
            target: viberden_shader::TexTarget::ColorArrayCube,
            array_layers: 6,
            mip_regions: base_up.mip_regions.clone(),
            ..base_up
        };
        assert!(val(ShaderStage::Fragment, 0, &cube_arr, &no_caps).is_err());
        assert!(val(ShaderStage::Fragment, 0, &cube_arr, &lim).is_ok());

        // [B4] MirrorClampToEdge on U, V, or W must fail closed when feature is unavailable.
        for (u, v, w) in [
            (
                Maxwell3dAddressMode::MirrorClampToEdge,
                Maxwell3dAddressMode::Repeat,
                Maxwell3dAddressMode::Repeat,
            ),
            (
                Maxwell3dAddressMode::Repeat,
                Maxwell3dAddressMode::MirrorClampToEdge,
                Maxwell3dAddressMode::Repeat,
            ),
            (
                Maxwell3dAddressMode::Repeat,
                Maxwell3dAddressMode::Repeat,
                Maxwell3dAddressMode::MirrorClampToEdge,
            ),
        ] {
            let mirror_up = Maxwell3dTextureUpload {
                sampler: Maxwell3dSamplerConfig {
                    address_u: u,
                    address_v: v,
                    address_w: w,
                    ..Maxwell3dSamplerConfig::default()
                },
                mip_regions: base_up.mip_regions.clone(),
                ..base_up
            };
            assert!(val(ShaderStage::Fragment, 0, &mirror_up, &no_caps).is_err());
            assert!(val(ShaderStage::Fragment, 0, &mirror_up, &lim).is_ok());
        }
    }

    #[test]
    fn w22c_b7_pipeline_key_unnormalized_masks() {
        // [B7] compute_pipeline_key must distinguish vs_unnormalized_tex_mask and fs_unnormalized_tex_mask.
        let layout = pos_only_layout();
        let vs = vs_passthrough_pos();
        let fs = build_stream(
            MaxwellHeader::synthetic_fragment(&[], 0xF, false),
            &[enc_exit()],
        );
        let tcfg = viberden_shader::TranslateConfig::default();
        let key_lim = test_device_limits();
        let base_key = super::compute_pipeline_key(
            &vs,
            &fs,
            &[MaxwellRtFormat::A8B8G8R8Unorm],
            MaxwellDepthFormat::default(),
            Maxwell3dTopology::TriangleList,
            &layout,
            DepthState::default(),
            StencilState::default(),
            &[BlendState::default()],
            RasterizerState::default(),
            &key_lim,
            &tcfg,
        )
        .unwrap();
        let vs_unnorm_key = super::compute_pipeline_key(
            &vs,
            &fs,
            &[MaxwellRtFormat::A8B8G8R8Unorm],
            MaxwellDepthFormat::default(),
            Maxwell3dTopology::TriangleList,
            &layout,
            DepthState::default(),
            StencilState::default(),
            &[BlendState::default()],
            RasterizerState {
                vs_unnormalized_tex_mask: 1,
                ..RasterizerState::default()
            },
            &key_lim,
            &tcfg,
        )
        .unwrap();
        let fs_unnorm_key = super::compute_pipeline_key(
            &vs,
            &fs,
            &[MaxwellRtFormat::A8B8G8R8Unorm],
            MaxwellDepthFormat::default(),
            Maxwell3dTopology::TriangleList,
            &layout,
            DepthState::default(),
            StencilState::default(),
            &[BlendState::default()],
            RasterizerState {
                fs_unnormalized_tex_mask: 1,
                ..RasterizerState::default()
            },
            &key_lim,
            &tcfg,
        )
        .unwrap();
        assert_ne!(base_key, vs_unnorm_key);
        assert_ne!(base_key, fs_unnorm_key);
        assert_ne!(vs_unnorm_key, fs_unnorm_key);
        assert_ne!(base_key.vs_cache_key, vs_unnorm_key.vs_cache_key);
        assert_eq!(base_key.fs_cache_key, vs_unnorm_key.fs_cache_key);
        assert_ne!(base_key.fs_cache_key, fs_unnorm_key.fs_cache_key);
        assert_eq!(base_key.vs_cache_key, fs_unnorm_key.vs_cache_key);
    }

    #[test]
    fn w22c_delta1_b2_validate_texture_view_geometry_positive_and_limits() {
        use viberden_shader::TexTarget as T;

        let vk_lim = vk::PhysicalDeviceLimits {
            max_image_dimension1_d: 4096,
            max_image_dimension2_d: 4096,
            max_image_dimension3_d: 256,
            max_image_dimension_cube: 4096,
            max_image_array_layers: 256,
            ..vk::PhysicalDeviceLimits::default()
        };
        let lim = Maxwell3dDeviceLimits::from_vk_limits(
            &vk_lim,
            true,
            true,
            true,
            super::DepthFormatSupport {
                d24_unorm_s8: true,
                d32_sfloat_s8: true,
            },
            Maxwell3dDeviceLimits::FEAT_ALL_EXTRA,
        );
        assert_eq!(
            (
                lim.max_image_dimension_1d,
                lim.max_image_dimension_2d,
                lim.max_image_dimension_3d,
                lim.max_image_dimension_cube,
                lim.max_image_array_layers
            ),
            (4096, 4096, 256, 4096, 256)
        );
        let ok = |t, bc, dims: [u32; 5]| {
            super::validate_texture_view_geometry(
                t,
                bc,
                dims[0],
                dims[1],
                dims[2],
                dims[3],
                dims[4],
                Some(&lim),
            )
        };
        assert_eq!(ok(T::Color1D, false, [4096, 1, 1, 1, 13]), Ok(()));
        assert_eq!(ok(T::ColorArray1D, false, [1, 1, 1, 256, 1]), Ok(()));
        assert_eq!(ok(T::Color2D, true, [1, 1, 1, 1, 1]), Ok(()));
        assert_eq!(ok(T::Color2D, false, [2, 2, 1, 1, 2]), Ok(()));
        assert_eq!(ok(T::ColorArray2D, false, [4096, 4096, 1, 256, 13]), Ok(()));
        assert_eq!(
            ok(T::ColorArray2DMs, false, [4096, 4096, 1, 256, 1]),
            Ok(())
        );
        assert_eq!(ok(T::ColorCube, true, [4, 4, 1, 6, 3]), Ok(()));
        assert_eq!(
            ok(T::ColorArrayCube, false, [4096, 4096, 1, 12, 13]),
            Ok(())
        );
        assert_eq!(ok(T::Color3D, false, [4, 4, 4, 1, 3]), Ok(()));
        assert_eq!(ok(T::Color3D, false, [256, 256, 256, 1, 9]), Ok(()));
        let lim_err = Err("maxwell3d_tex_extent_exceeds_limit");
        assert_eq!(ok(T::Color1D, false, [4097, 1, 1, 1, 1]), lim_err);
        assert_eq!(ok(T::Color2D, false, [4097, 1, 1, 1, 1]), lim_err);
        assert_eq!(ok(T::Color2D, false, [1, 4097, 1, 1, 1]), lim_err);
        assert_eq!(ok(T::ColorCube, false, [4097, 4097, 1, 6, 1]), lim_err);
        assert_eq!(ok(T::Color3D, false, [257, 1, 1, 1, 1]), lim_err);
        assert_eq!(ok(T::Color3D, false, [1, 257, 1, 1, 1]), lim_err);
        assert_eq!(ok(T::Color3D, false, [1, 1, 257, 1, 1]), lim_err);
        assert_eq!(
            ok(T::ColorArray2D, false, [4, 4, 1, 257, 1]),
            Err("maxwell3d_tex_layers_exceed_limit")
        );
    }

    #[test]
    fn w22c_delta1_b2_validate_texture_view_geometry_invariants() {
        use viberden_shader::TexTarget as T;

        let chk = |t, bc, dims: [u32; 5]| {
            super::validate_texture_view_geometry(
                t, bc, dims[0], dims[1], dims[2], dims[3], dims[4], None,
            )
        };
        let bc1d = Err("maxwell3d_tex_bc_on_1d_unsupported");
        assert_eq!(chk(T::Color1D, true, [4, 1, 1, 1, 1]), bc1d);
        assert_eq!(chk(T::ColorArray1D, true, [4, 1, 1, 2, 1]), bc1d);
        let zero = Err("maxwell3d_tex_zero_extent");
        assert_eq!(chk(T::Color2D, false, [0, 1, 1, 1, 1]), zero);
        assert_eq!(chk(T::Color2D, false, [1, 0, 1, 1, 1]), zero);
        assert_eq!(chk(T::Color2D, false, [1, 1, 0, 1, 1]), zero);
        assert_eq!(chk(T::Color2D, false, [1, 1, 1, 0, 1]), zero);
        assert_eq!(chk(T::Color2D, false, [1, 1, 1, 1, 0]), zero);
        let mips = Err("maxwell3d_tex_mip_levels_exceed_extent");
        assert_eq!(chk(T::Color2D, false, [1, 1, 1, 1, 2]), mips);
        assert_eq!(chk(T::Color3D, false, [4, 4, 4, 1, 4]), mips);
        let d1 = Err("maxwell3d_tex_1d_invalid_extent");
        assert_eq!(chk(T::Color1D, false, [4, 2, 1, 1, 1]), d1);
        assert_eq!(chk(T::Color1D, false, [4, 1, 2, 1, 1]), d1);
        assert_eq!(chk(T::Color1D, false, [4, 1, 1, 2, 1]), d1);
        assert_eq!(chk(T::ColorArray1D, false, [4, 2, 1, 2, 1]), d1);
        assert_eq!(chk(T::ColorArray1D, false, [4, 1, 2, 2, 1]), d1);
        let d2 = Err("maxwell3d_tex_2d_invalid_depth");
        assert_eq!(chk(T::Color2D, false, [4, 4, 2, 1, 1]), d2);
        assert_eq!(chk(T::Color2D, false, [4, 4, 1, 2, 1]), d2);
        assert_eq!(chk(T::ColorArray2D, false, [4, 4, 2, 2, 1]), d2);
        assert_eq!(chk(T::ColorArray2DMs, false, [4, 4, 2, 2, 1]), d2);
        let cube = Err("maxwell3d_tex_cube_invalid_geometry");
        assert_eq!(chk(T::ColorCube, false, [4, 2, 1, 6, 1]), cube);
        assert_eq!(chk(T::ColorCube, false, [4, 4, 2, 6, 1]), cube);
        assert_eq!(chk(T::ColorCube, false, [4, 4, 1, 5, 1]), cube);
        assert_eq!(chk(T::ColorCube, false, [4, 4, 1, 12, 1]), cube);
        assert_eq!(chk(T::ColorArrayCube, false, [4, 2, 1, 12, 1]), cube);
        assert_eq!(chk(T::ColorArrayCube, false, [4, 4, 2, 12, 1]), cube);
        assert_eq!(chk(T::ColorArrayCube, false, [4, 4, 1, 7, 1]), cube);
        assert_eq!(
            chk(T::Color3D, false, [4, 4, 4, 2, 1]),
            Err("maxwell3d_tex_3d_invalid_layers")
        );
    }

    #[test]
    fn w22b_device_limits_ssbo_caps_merge_and_pipeline_key() {
        use super::{DepthFormatSupport, merge_ssbo_bindings};
        use viberden_shader::SsboBinding;

        let mut vk_lim = vk::PhysicalDeviceLimits::default();
        for (raw, expected) in [(4u64, 16u32), (16, 16), (64, 64), (256, 256), (512, 256)] {
            vk_lim.min_storage_buffer_offset_alignment = raw;
            let mut lim = Maxwell3dDeviceLimits::from_vk_limits(
                &vk_lim,
                true,
                true,
                true,
                DepthFormatSupport {
                    d24_unorm_s8: true,
                    d32_sfloat_s8: true,
                },
                Maxwell3dDeviceLimits::FEAT_ALL_EXTRA,
            );
            lim.shader_buffer_f32_atomic_add = true;
            lim.shader_buffer_i64_atomics = true;
            assert_eq!(lim.effective_ssbo_offset_align(), expected);
            let caps = lim.to_shader_device_caps();
            assert_eq!(caps.min_storage_buffer_offset_align, expected);
            assert!(caps.supports_robust_buffer_access2);
            assert!(caps.supports_buffer_f32_atomic_add);
            assert!(caps.supports_buffer_i64_atomics);
        }

        // merge_ssbo_bindings validates deterministic binding plan for VS and FS.
        let vs_s = SsboBinding {
            binding: viberden_shader::ssbo_descriptor_binding(ShaderStage::Vertex, 0),
            cbuf_binding: 0,
            cbuf_byte_offset: 0,
            writable: false,
            min_byte_range: 16,
        };
        let fs_s = SsboBinding {
            binding: viberden_shader::ssbo_descriptor_binding(ShaderStage::Fragment, 0),
            cbuf_binding: 0,
            cbuf_byte_offset: 16,
            writable: true,
            min_byte_range: 8,
        };
        let merged = merge_ssbo_bindings(&[
            (ShaderStage::Vertex, &[vs_s]),
            (ShaderStage::Fragment, &[fs_s]),
        ])
        .unwrap();
        assert_eq!(merged.len(), 2);
        assert_eq!(merged[0].stage, ShaderStage::Vertex);
        assert!(!merged[0].writable);
        assert_eq!(merged[1].stage, ShaderStage::Fragment);
        assert!(merged[1].writable);
        let bad_s = SsboBinding {
            binding: fs_s.binding + 1,
            ..fs_s
        };
        assert!(merge_ssbo_bindings(&[(ShaderStage::Fragment, &[bad_s])]).is_err());
    }

    fn w22b_fullscreen_tri_at_z(z: f32) -> Vec<u8> {
        let verts: [[f32; 4]; 3] = [
            [-1.0, -1.0, z, 1.0],
            [3.0, -1.0, z, 1.0],
            [-1.0, 3.0, z, 1.0],
        ];
        let mut out = Vec::with_capacity(verts.len().saturating_mul(16));
        for v in verts {
            for f in v {
                out.extend_from_slice(&f.to_le_bytes());
            }
        }
        out
    }

    #[test]
    fn rtx_w22b_robust_buffer_access2_absent_fails_closed() {
        let ctx = VkHeadlessContext::new_with_robust_buffer_access2(
            &VkHeadlessConfig {
                require_validation: true,
                extra_instance_extensions: Vec::new(),
                extra_device_extensions: Vec::new(),
                device_name_filter: None,
            },
            false,
        )
        .unwrap();
        assert!(!ctx.robust_buffer_access2_enabled());
        let policies = PolicySet::resolve(&[], None).effective;
        let cfg = Maxwell3dSessionConfig::from_policy_set(4, 4, PixelFormat::Rgba8Unorm, &policies);
        let mut session = Maxwell3dVkSession::new(ctx, &cfg).unwrap();
        assert!(!session.device_limits().robust_buffer_access2);
        session.clear_target(Some([0.0; 4]), None).unwrap();

        let ldc64_r0 = (0xEF90u64 << 48) | (5u64 << 48) | PRED_PT | (0x10u64 << 20) | (255u64 << 8);
        let fs_red = build_stream(
            MaxwellHeader::synthetic_fragment(&[], 0xF, false),
            &[
                ldc64_r0,
                enc_mov32i(2, 1),
                0xEBF9_0000_0007_0002u64, // @PT RED.E.ADD.U32 [R0], R2
                enc_mov32i(0, 1.0_f32.to_bits()),
                enc_mov32i(1, 0.0_f32.to_bits()),
                enc_mov32i(2, 0.0_f32.to_bits()),
                enc_mov32i(3, 1.0_f32.to_bits()),
                enc_exit(),
            ],
        );
        let vs = vs_passthrough_pos();
        let layout = pos_only_layout();
        let verts = fullscreen_triangle_verts();
        let mut cbuf0 = vec![0u8; 32];
        cbuf0[16..24].copy_from_slice(&0x10000u64.to_le_bytes());
        let desc = Maxwell3dDrawDesc {
            vs_bytecode: &vs,
            gs_bytecode: None,
            fs_bytecode: &fs_red,
            topology: Maxwell3dTopology::TriangleList,
            vertex_layout: &layout,
            vertex_buffers: &[(0, &verts)],
            cbufs: &[(ShaderStage::Fragment, 0, &cbuf0)],
            viewport: Maxwell3dViewport::full_target(4, 4).unwrap(),
            scissor: Maxwell3dScissor::full_target(4, 4),
            depth_state: DepthState::default(),
            stencil_state: StencilState::default(),
            blend_state: BlendState::default(),
            rasterizer_state: RasterizerState::default(),
        };
        let ssbo_binding = viberden_shader::ssbo_descriptor_binding(ShaderStage::Fragment, 0);
        let ssbo_buf = [0u8; 64];
        let err = session
            .draw_arrays_instanced_mrt_with_ssbos(
                &desc,
                &[],
                &[(ShaderStage::Fragment, ssbo_binding, &ssbo_buf)],
                3,
                1,
                0,
                0,
            )
            .unwrap_err();
        assert_eq!(
            err,
            VkBackendError::MissingBaselineFeature(
                "VK_EXT_robustness2::robustBufferAccess2 required for SSBO bindings"
            )
        );
        session.finish().unwrap();
    }

    #[test]
    fn rtx_w22b_d_w21_3_imad_hi_neg_ab_gpu_numerical() {
        use super::Maxwell3dClearColor;

        let ctx = VkHeadlessContext::new(&VkHeadlessConfig {
            require_validation: true,
            extra_instance_extensions: Vec::new(),
            extra_device_extensions: Vec::new(),
            device_name_filter: None,
        })
        .unwrap();
        let policies = PolicySet::resolve(&[], None).effective;
        let cfg = Maxwell3dSessionConfig::from_policy_set_rt(
            4,
            4,
            MaxwellRtFormat::R32G32B32A32Uint,
            &policies,
        );
        let mut session = Maxwell3dVkSession::new(ctx, &cfg).unwrap();
        session
            .clear_target_typed(Some(Maxwell3dClearColor::Uint([0, 0, 0, 0])), None)
            .unwrap();

        let enc_imad_hi_neg_ab = |dst: u64, src_a: u64, src_b: u64| -> u64 {
            (0x5A00u64 << 48)
                | (1u64 << 54) // hi
                | (1u64 << 52) // neg_ab
                | PRED_PT
                | (255u64 << 39) // src_c = RZ
                | (src_b << 20)
                | (src_a << 8)
                | dst
        };
        let fs = build_stream(
            MaxwellHeader::synthetic_fragment(&[], 0xF, false),
            &[
                enc_mov32i(4, 1),
                enc_mov32i(5, 0x0001_0000),
                enc_mov32i(6, 0x0001_0001),
                enc_mov32i(7, 0),
                enc_imad_hi_neg_ab(0, 4, 4), // -(1 * 1) >> 32 = 0xFFFF_FFFF (borrow=1)
                enc_imad_hi_neg_ab(1, 5, 5), // -(0x10000 * 0x10000) >> 32 = 0xFFFF_FFFF (lo==0, borrow=0)
                enc_imad_hi_neg_ab(2, 5, 6), // -(0x10000 * 0x10001) >> 32 = 0xFFFF_FFFE (borrow=1)
                enc_imad_hi_neg_ab(3, 7, 7), // -(0 * 0) >> 32 = 0x0000_0000 (lo==0, borrow=0)
                enc_exit(),
            ],
        );
        let vs = vs_passthrough_pos();
        let layout = pos_only_layout();
        let verts = fullscreen_triangle_verts();
        let desc = Maxwell3dDrawDesc {
            vs_bytecode: &vs,
            gs_bytecode: None,
            fs_bytecode: &fs,
            topology: Maxwell3dTopology::TriangleList,
            vertex_layout: &layout,
            vertex_buffers: &[(0, &verts)],
            cbufs: &[],
            viewport: Maxwell3dViewport::full_target(4, 4).unwrap(),
            scissor: Maxwell3dScissor::full_target(4, 4),
            depth_state: DepthState::default(),
            stencil_state: StencilState::default(),
            blend_state: BlendState::default(),
            rasterizer_state: RasterizerState::default(),
        };
        session.draw_arrays(&desc, 3, 0).unwrap();
        let raw = session.readback_color_raw().unwrap();
        let r0 = u32::from_le_bytes(raw[0..4].try_into().unwrap());
        let r1 = u32::from_le_bytes(raw[4..8].try_into().unwrap());
        let r2 = u32::from_le_bytes(raw[8..12].try_into().unwrap());
        let r3 = u32::from_le_bytes(raw[12..16].try_into().unwrap());
        assert_eq!(r0, 0xFFFF_FFFF, "IMAD.HI neg_ab (1*1) must borrow");
        assert_eq!(
            r1, 0xFFFF_FFFF,
            "IMAD.HI neg_ab (0x10000^2, lo==0) must not borrow"
        );
        assert_eq!(
            r2, 0xFFFF_FFFE,
            "IMAD.HI neg_ab (0x10000*0x10001) must borrow"
        );
        assert_eq!(r3, 0x0000_0000, "IMAD.HI neg_ab (0*0) must be 0");
        session.finish().unwrap();
    }

    #[test]
    fn rtx_w22b_ssbo_stg_ldg_atom_red_coherence_and_oob_robustness2() {
        use super::Maxwell3dClearColor;

        let ctx = VkHeadlessContext::new(&VkHeadlessConfig {
            require_validation: true,
            extra_instance_extensions: Vec::new(),
            extra_device_extensions: Vec::new(),
            device_name_filter: None,
        })
        .unwrap();
        assert!(ctx.robust_buffer_access2_enabled());
        let policies = PolicySet::resolve(&[], None).effective;
        let cfg = Maxwell3dSessionConfig::from_policy_set_rt(
            4,
            4,
            MaxwellRtFormat::R32G32B32A32Uint,
            &policies,
        );
        let mut session = Maxwell3dVkSession::new(ctx, &cfg).unwrap();
        session
            .clear_target_typed(Some(Maxwell3dClearColor::Uint([0; 4])), None)
            .unwrap();

        let ldc64_r0 = (0xEF90u64 << 48) | (5u64 << 48) | PRED_PT | (0x10u64 << 20) | (255u64 << 8);
        let stg_off8_r4 =
            (0xEED8u64 << 48) | (4u64 << 48) | (1u64 << 45) | PRED_PT | (8u64 << 20) | 4;
        // Predicated RED under @!PT (pred = 15 = !PT -> always false) at offset 0xC.
        let pred_false_red =
            (0xEBF9_0000_0007_0002u64 & !(0xFu64 << 16)) | (0xFu64 << 16) | (0xCu64 << 28);
        let fs_write = build_stream(
            MaxwellHeader::synthetic_fragment(&[], 0xF, false),
            &[
                ldc64_r0,
                enc_mov32i(2, 1),
                enc_mov32i(4, 0xCAFE_BABE),
                0xEBF9_0000_0007_0002u64, // @PT RED.E.ADD.U32 [R0], R2
                0xEBF9_0000_4007_0002u64, // @PT RED.E.ADD.U32 [R0 + 0x4], R2
                stg_off8_r4,              // @PT STG.E.U32 [R0 + 0x8], R4
                pred_false_red,           // @!PT RED.E.ADD.U32 [R0 + 0xC], R2 (must NOT execute)
                enc_mov32i(0, 1),
                enc_mov32i(1, 0),
                enc_mov32i(2, 0),
                enc_mov32i(3, 1),
                enc_exit(),
            ],
        );

        let vs = vs_passthrough_pos();
        let layout = pos_only_layout();
        let verts = fullscreen_triangle_verts();
        // Guest VA = 0x10004 -> sub_offset = 4 inside 16B-aligned SSBO!
        let mut cbuf0 = vec![0u8; 32];
        cbuf0[16..24].copy_from_slice(&0x10004u64.to_le_bytes());
        let ssbo_binding = viberden_shader::ssbo_descriptor_binding(ShaderStage::Fragment, 0);
        let mut ssbo_init = vec![0u8; 64];
        ssbo_init[0..4].copy_from_slice(&0x1111_2222u32.to_le_bytes());

        let desc_write = Maxwell3dDrawDesc {
            vs_bytecode: &vs,
            gs_bytecode: None,
            fs_bytecode: &fs_write,
            topology: Maxwell3dTopology::TriangleList,
            vertex_layout: &layout,
            vertex_buffers: &[(0, &verts)],
            cbufs: &[(ShaderStage::Fragment, 0, &cbuf0)],
            viewport: Maxwell3dViewport::full_target(4, 4).unwrap(),
            scissor: Maxwell3dScissor::full_target(4, 4),
            depth_state: DepthState::default(),
            stencil_state: StencilState::default(),
            blend_state: BlendState::default(),
            rasterizer_state: RasterizerState::default(),
        };
        let readbacks = session
            .draw_arrays_instanced_mrt_with_ssbos(
                &desc_write,
                &[],
                &[(ShaderStage::Fragment, ssbo_binding, &ssbo_init)],
                3,
                1,
                0,
                0,
            )
            .unwrap();
        assert_eq!(readbacks.len(), 1);
        assert_eq!(readbacks[0].0, ssbo_binding);
        assert_eq!(session.ssbo_conservative_dirty_bytes(), 64);
        let after_write = &readbacks[0].1;
        let w = |i: usize| u32::from_le_bytes(after_write[i * 4..(i + 1) * 4].try_into().unwrap());
        assert_eq!(w(0), 0x1111_2222, "prefix before sub_offset=4 untouched");
        assert_eq!(w(1), 16, "RED [R0] incremented once per 4x4 fragment");
        assert_eq!(w(2), 16, "RED [R0+4] incremented once per 4x4 fragment");
        assert_eq!(w(3), 0xCAFE_BABE, "STG [R0+8] wrote exact u32");
        assert_eq!(w(4), 0, "false-predicated RED [R0+12] must not modify SSBO");

        // Draw 2: GPU LDG coherence + OOB robustness2 (offset 0x200 > 64B -> reads 0, OOB STG dropped).
        let ldc64_r6 =
            (0xEF90u64 << 48) | (5u64 << 48) | PRED_PT | (0x10u64 << 20) | (255u64 << 8) | 6;
        let ldg_r0_r6_8 =
            (0xEED0u64 << 48) | (4u64 << 48) | (1u64 << 45) | PRED_PT | (8u64 << 20) | (6u64 << 8);
        let ldg_r1_r6_oob = (0xEED0u64 << 48)
            | (4u64 << 48)
            | (1u64 << 45)
            | PRED_PT
            | (0x200u64 << 20)
            | (6u64 << 8)
            | 1;
        let stg_r6_oob_r0 = (0xEED8u64 << 48)
            | (4u64 << 48)
            | (1u64 << 45)
            | PRED_PT
            | (0x200u64 << 20)
            | (6u64 << 8);
        let fs_read = build_stream(
            MaxwellHeader::synthetic_fragment(&[], 0xF, false),
            &[
                ldc64_r6,
                ldg_r0_r6_8,
                ldg_r1_r6_oob,
                stg_r6_oob_r0,
                enc_mov32i(2, 0),
                enc_mov32i(3, 0),
                enc_exit(),
            ],
        );
        let desc_read = Maxwell3dDrawDesc {
            fs_bytecode: &fs_read,
            ..desc_write
        };
        let readbacks2 = session
            .draw_arrays_instanced_mrt_with_ssbos(
                &desc_read,
                &[],
                &[(ShaderStage::Fragment, ssbo_binding, after_write)],
                3,
                1,
                0,
                0,
            )
            .unwrap();
        assert_eq!(
            readbacks2[0].1, *after_write,
            "OOB STG must not corrupt SSBO"
        );
        let rt_raw = session.readback_color_raw().unwrap();
        let out_r0 = u32::from_le_bytes(rt_raw[0..4].try_into().unwrap());
        let out_r1 = u32::from_le_bytes(rt_raw[4..8].try_into().unwrap());
        assert_eq!(out_r0, 0xCAFE_BABE, "GPU LDG must observe Draw 1 STG");
        assert_eq!(out_r1, 0, "OOB LDG with robustBufferAccess2 must read 0");
        session.finish().unwrap();
    }

    #[test]
    fn rtx_w22b_mandated_early_z_red_depth_pass_vs_fail() {
        let ctx = VkHeadlessContext::new(&VkHeadlessConfig {
            require_validation: true,
            extra_instance_extensions: Vec::new(),
            extra_device_extensions: Vec::new(),
            device_name_filter: None,
        })
        .unwrap();
        let policies = PolicySet::resolve(&[], None).effective;
        let cfg = Maxwell3dSessionConfig::from_policy_set(4, 4, PixelFormat::Rgba8Unorm, &policies);
        let mut session = Maxwell3dVkSession::new(ctx, &cfg).unwrap();
        session.clear_target(Some([0.0; 4]), Some(0.5)).unwrap();

        let ldc64_r0 = (0xEF90u64 << 48) | (5u64 << 48) | PRED_PT | (0x10u64 << 20) | (255u64 << 8);
        let fs_red = build_stream(
            MaxwellHeader::synthetic_fragment(&[], 0xF, false),
            &[
                ldc64_r0,
                enc_mov32i(2, 1),
                0xEBF9_0000_0007_0002u64, // @PT RED.E.ADD.U32 [R0], R2
                enc_mov32i(0, 1.0_f32.to_bits()),
                enc_mov32i(1, 0.0_f32.to_bits()),
                enc_mov32i(2, 0.0_f32.to_bits()),
                enc_mov32i(3, 1.0_f32.to_bits()),
                enc_exit(),
            ],
        );
        let vs = vs_passthrough_pos();
        let layout = pos_only_layout();
        let mut cbuf0 = vec![0u8; 32];
        cbuf0[16..24].copy_from_slice(&0x10000u64.to_le_bytes());
        let ssbo_binding = viberden_shader::ssbo_descriptor_binding(ShaderStage::Fragment, 0);
        let ssbo_zero = vec![0u8; 64];

        let depth_less = DepthState {
            test_enable: true,
            write_enable: false,
            compare_op: CompareOp::Less,
            ..DepthState::default()
        };
        let early_z_rast = RasterizerState {
            mandated_early_z: true,
            ..RasterizerState::default()
        };

        // Draw 1: z = 0.75 > 0.5 (depth test fails) -> early-Z MUST suppress RED (counter == 0).
        let verts_fail = w22b_fullscreen_tri_at_z(0.75);
        let desc_fail = Maxwell3dDrawDesc {
            vs_bytecode: &vs,
            gs_bytecode: None,
            fs_bytecode: &fs_red,
            topology: Maxwell3dTopology::TriangleList,
            vertex_layout: &layout,
            vertex_buffers: &[(0, &verts_fail)],
            cbufs: &[(ShaderStage::Fragment, 0, &cbuf0)],
            viewport: Maxwell3dViewport::full_target(4, 4).unwrap(),
            scissor: Maxwell3dScissor::full_target(4, 4),
            depth_state: depth_less,
            stencil_state: StencilState::default(),
            blend_state: BlendState::default(),
            rasterizer_state: early_z_rast,
        };
        let rb_fail = session
            .draw_arrays_instanced_mrt_with_ssbos(
                &desc_fail,
                &[],
                &[(ShaderStage::Fragment, ssbo_binding, &ssbo_zero)],
                3,
                1,
                0,
                0,
            )
            .unwrap();
        let count_fail = u32::from_le_bytes(rb_fail[0].1[0..4].try_into().unwrap());
        assert_eq!(count_fail, 0, "early-Z depth fail must suppress RED");

        // Draw 2: z = 0.25 < 0.5 (depth test passes) -> RED MUST execute for all 16 fragments.
        let verts_pass = w22b_fullscreen_tri_at_z(0.25);
        let desc_pass = Maxwell3dDrawDesc {
            vertex_buffers: &[(0, &verts_pass)],
            ..desc_fail
        };
        let rb_pass = session
            .draw_arrays_instanced_mrt_with_ssbos(
                &desc_pass,
                &[],
                &[(ShaderStage::Fragment, ssbo_binding, &rb_fail[0].1)],
                3,
                1,
                0,
                0,
            )
            .unwrap();
        let count_pass = u32::from_le_bytes(rb_pass[0].1[0..4].try_into().unwrap());
        assert_eq!(
            count_pass, 16,
            "early-Z depth pass must execute RED for all 16 fragments"
        );
        session.finish().unwrap();
    }

    #[test]
    fn w22b_ssbo_feature_gates_upload_validation_and_barrier_masks() {
        use super::{
            DepthFormatSupport, E, SsboBindingSpec, ssbo_write_memory_barrier,
            validate_ssbo_feature_gates, validate_ssbo_upload_slice,
        };
        use viberden_shader::MAX_SSBO_BIND_RANGE;
        let base_limits = Maxwell3dDeviceLimits::from_vk_limits(
            &vk::PhysicalDeviceLimits::default(),
            true,
            true,
            true,
            DepthFormatSupport {
                d24_unorm_s8: true,
                d32_sfloat_s8: true,
            },
            Maxwell3dDeviceLimits::FEAT_ALL_EXTRA,
        );
        let frag_rw = SsboBindingSpec {
            stage: ShaderStage::Fragment,
            slot: 0,
            descriptor_binding: viberden_shader::ssbo_descriptor_binding(ShaderStage::Fragment, 0),
            writable: true,
            min_bytes: 16,
        };
        let vert_rw = SsboBindingSpec {
            stage: ShaderStage::Vertex,
            slot: 0,
            descriptor_binding: viberden_shader::ssbo_descriptor_binding(ShaderStage::Vertex, 0),
            writable: true,
            min_bytes: 16,
        };
        let frag_readonly = SsboBindingSpec {
            writable: false,
            ..frag_rw
        };
        assert!(validate_ssbo_feature_gates(&[], &base_limits).is_ok());
        assert!(validate_ssbo_feature_gates(&[frag_rw, vert_rw], &base_limits).is_ok());

        let mut no_r2 = base_limits;
        no_r2.robust_buffer_access2 = false;
        assert!(matches!(
            validate_ssbo_feature_gates(&[frag_readonly], &no_r2),
            Err(E::MissingBaselineFeature(msg)) if msg.contains("robustBufferAccess2")
        ));

        let mut no_frag_atom = base_limits;
        no_frag_atom.fragment_stores_and_atomics = false;
        assert!(validate_ssbo_feature_gates(&[frag_readonly], &no_frag_atom).is_ok());
        assert!(matches!(
            validate_ssbo_feature_gates(&[frag_rw], &no_frag_atom),
            Err(E::MissingBaselineFeature(msg)) if msg.contains("fragmentStoresAndAtomics")
        ));

        let mut no_vert_atom = base_limits;
        no_vert_atom.vertex_pipeline_stores_and_atomics = false;
        assert!(validate_ssbo_feature_gates(&[frag_rw], &no_vert_atom).is_ok());
        assert!(matches!(
            validate_ssbo_feature_gates(&[vert_rw], &no_vert_atom),
            Err(E::MissingBaselineFeature(msg)) if msg.contains("vertexPipelineStoresAndAtomics")
        ));

        // validate_ssbo_upload_slice error and happy paths.
        let valid_bytes = [0xAAu8; 16];
        let empty_bytes: [u8; 0] = [];
        assert!(matches!(
            validate_ssbo_upload_slice(&[], ShaderStage::Fragment, frag_rw.descriptor_binding),
            Err(E::RecorderStateViolation("missing_ssbo_binding"))
        ));
        assert!(matches!(
            validate_ssbo_upload_slice(
                &[(
                    ShaderStage::Vertex,
                    frag_rw.descriptor_binding,
                    &valid_bytes
                )],
                ShaderStage::Fragment,
                frag_rw.descriptor_binding
            ),
            Err(E::RecorderStateViolation("missing_ssbo_binding"))
        ));
        assert!(matches!(
            validate_ssbo_upload_slice(
                &[(
                    ShaderStage::Fragment,
                    frag_rw.descriptor_binding,
                    &empty_bytes
                )],
                ShaderStage::Fragment,
                frag_rw.descriptor_binding
            ),
            Err(E::RecorderStateViolation("ssbo_buffer_range_invalid"))
        ));
        let max_bytes = vec![0u8; usize::try_from(MAX_SSBO_BIND_RANGE).unwrap()];
        assert_eq!(
            validate_ssbo_upload_slice(
                &[(
                    ShaderStage::Fragment,
                    frag_rw.descriptor_binding,
                    &max_bytes
                )],
                ShaderStage::Fragment,
                frag_rw.descriptor_binding
            )
            .unwrap()
            .1,
            MAX_SSBO_BIND_RANGE
        );
        let over_max = vec![0u8; usize::try_from(MAX_SSBO_BIND_RANGE).unwrap() + 1];
        assert!(matches!(
            validate_ssbo_upload_slice(
                &[(ShaderStage::Fragment, frag_rw.descriptor_binding, &over_max)],
                ShaderStage::Fragment,
                frag_rw.descriptor_binding
            ),
            Err(E::RecorderStateViolation("ssbo_buffer_range_invalid"))
        ));
        assert_eq!(
            validate_ssbo_upload_slice(
                &[(
                    ShaderStage::Fragment,
                    frag_rw.descriptor_binding,
                    &valid_bytes
                )],
                ShaderStage::Fragment,
                frag_rw.descriptor_binding
            )
            .unwrap(),
            (&valid_bytes[..], 16)
        );

        // Verify exact VkMemoryBarrier2 stage and access masks.
        let bar = ssbo_write_memory_barrier();
        assert_eq!(bar.src_stage_mask, vk::PipelineStageFlags2::ALL_GRAPHICS);
        assert_eq!(bar.src_access_mask, vk::AccessFlags2::SHADER_STORAGE_WRITE);
        assert_eq!(
            bar.dst_stage_mask,
            vk::PipelineStageFlags2::ALL_GRAPHICS | vk::PipelineStageFlags2::HOST
        );
        assert_eq!(
            bar.dst_access_mask,
            vk::AccessFlags2::SHADER_STORAGE_READ
                | vk::AccessFlags2::SHADER_STORAGE_WRITE
                | vk::AccessFlags2::HOST_READ
        );
    }

    #[test]
    fn rtx_w22b_subword_ldg_unaligned_guest_va() {
        use super::Maxwell3dClearColor;

        let ctx = VkHeadlessContext::new(&VkHeadlessConfig {
            require_validation: true,
            extra_instance_extensions: Vec::new(),
            extra_device_extensions: Vec::new(),
            device_name_filter: None,
        })
        .unwrap();
        let policies = PolicySet::resolve(&[], None).effective;
        let cfg = Maxwell3dSessionConfig::from_policy_set_rt(
            4,
            4,
            MaxwellRtFormat::R32G32B32A32Uint,
            &policies,
        );
        let mut session = Maxwell3dVkSession::new(ctx, &cfg).unwrap();
        session
            .clear_target_typed(Some(Maxwell3dClearColor::Uint([0; 4])), None)
            .unwrap();

        let ldc64_r6 =
            (0xEF90u64 << 48) | (5u64 << 48) | PRED_PT | (0x10u64 << 20) | (255u64 << 8) | 6;
        // LDG.E.U16 R0, [R6 + 0] (guest_va = 0x10002 -> bytes [2..4] = 0xBEEF)
        let ldg_u16_0 = (0xEED0u64 << 48) | (2u64 << 48) | (1u64 << 45) | PRED_PT | (6u64 << 8);
        // LDG.E.U8 R1, [R6 + 1] (guest_va = 0x10003 -> byte [3] = 0xBE)
        let ldg_u8_1 = (0xEED0u64 << 48) | (1u64 << 45) | PRED_PT | (1u64 << 20) | (6u64 << 8) | 1;
        // LDG.E.U8 R2, [R6 + 2] (guest_va = 0x10004 -> byte [4] = 0x5A)
        let ldg_u8_2 = (0xEED0u64 << 48) | (1u64 << 45) | PRED_PT | (2u64 << 20) | (6u64 << 8) | 2;
        let fs = build_stream(
            MaxwellHeader::synthetic_fragment(&[], 0xF, false),
            &[
                ldc64_r6,
                ldg_u16_0,
                ldg_u8_1,
                ldg_u8_2,
                enc_mov32i(3, 0),
                enc_exit(),
            ],
        );
        let vs = vs_passthrough_pos();
        let layout = pos_only_layout();
        let verts = fullscreen_triangle_verts();
        let mut cbuf0 = vec![0u8; 32];
        cbuf0[16..24].copy_from_slice(&0x10002u64.to_le_bytes());
        let ssbo_binding = viberden_shader::ssbo_descriptor_binding(ShaderStage::Fragment, 0);
        let mut ssbo_bytes = vec![0u8; 32];
        ssbo_bytes[0..4].copy_from_slice(&0xBEEF_CAFEu32.to_le_bytes());
        ssbo_bytes[4..8].copy_from_slice(&0x1234_565Au32.to_le_bytes());

        let desc = Maxwell3dDrawDesc {
            vs_bytecode: &vs,
            gs_bytecode: None,
            fs_bytecode: &fs,
            topology: Maxwell3dTopology::TriangleList,
            vertex_layout: &layout,
            vertex_buffers: &[(0, &verts)],
            cbufs: &[(ShaderStage::Fragment, 0, &cbuf0)],
            viewport: Maxwell3dViewport::full_target(4, 4).unwrap(),
            scissor: Maxwell3dScissor::full_target(4, 4),
            depth_state: DepthState::default(),
            stencil_state: StencilState::default(),
            blend_state: BlendState::default(),
            rasterizer_state: RasterizerState::default(),
        };
        let _ = session
            .draw_arrays_instanced_mrt_with_ssbos(
                &desc,
                &[],
                &[(ShaderStage::Fragment, ssbo_binding, &ssbo_bytes)],
                3,
                1,
                0,
                0,
            )
            .unwrap();
        let raw = session.readback_color_raw().unwrap();
        assert_eq!(u32::from_le_bytes(raw[0..4].try_into().unwrap()), 0xBEEF);
        assert_eq!(u32::from_le_bytes(raw[4..8].try_into().unwrap()), 0xBE);
        assert_eq!(u32::from_le_bytes(raw[8..12].try_into().unwrap()), 0x5A);
        session.finish().unwrap();
    }

    #[test]
    fn record_d24_early_z_unquantized_fallback_counts_and_dedups_log() {
        use super::{
            DEPTH_FALLBACK_D24_EARLY_Z_UNQUANTIZED_LOG, DEPTH_FALLBACK_D24_VIA_D32_LOG,
            record_d24_early_z_unquantized_fallback,
        };
        let ds_off = DepthState::default();
        let ds_test = DepthState {
            test_enable: true,
            ..ds_off
        };
        let ds_write = DepthState {
            write_enable: true,
            ..ds_off
        };
        let rs_default = RasterizerState::default();
        let rs_early_z = RasterizerState {
            mandated_early_z: true,
            ..rs_default
        };
        let rs_early_z_discard = RasterizerState {
            rasterizer_discard_enable: true,
            mandated_early_z: true,
            ..rs_default
        };

        let mut count = 0u64;
        let mut logs = vec![String::from(DEPTH_FALLBACK_D24_VIA_D32_LOG)];

        // Negative cases must not increment count or append log.
        record_d24_early_z_unquantized_fallback(false, ds_test, rs_early_z, &mut count, &mut logs);
        record_d24_early_z_unquantized_fallback(true, ds_off, rs_early_z, &mut count, &mut logs);
        record_d24_early_z_unquantized_fallback(
            true,
            ds_test,
            rs_early_z_discard,
            &mut count,
            &mut logs,
        );
        record_d24_early_z_unquantized_fallback(true, ds_test, rs_default, &mut count, &mut logs);
        assert_eq!(count, 0);
        assert_eq!(logs.len(), 1);

        // Positive cases increment count and append canonical log exactly once (deduplicated).
        record_d24_early_z_unquantized_fallback(true, ds_test, rs_early_z, &mut count, &mut logs);
        assert_eq!(count, 1);
        assert_eq!(logs.len(), 2);
        assert_eq!(logs[1], DEPTH_FALLBACK_D24_EARLY_Z_UNQUANTIZED_LOG);

        record_d24_early_z_unquantized_fallback(true, ds_write, rs_early_z, &mut count, &mut logs);
        assert_eq!(count, 2);
        assert_eq!(logs.len(), 2);

        // Exercise Maxwell3dVkSession::d24_early_z_unquantized_fallback_count getter (0 -> 2).
        let vk_cfg = VkHeadlessConfig {
            require_validation: true,
            extra_instance_extensions: Vec::new(),
            extra_device_extensions: Vec::new(),
            device_name_filter: None,
        };
        let ctx = VkHeadlessContext::new_with_d24_unorm_s8(&vk_cfg, false).unwrap();
        let policies = PolicySet::resolve(&[], None).effective;
        let mut scfg =
            Maxwell3dSessionConfig::from_policy_set(1, 1, PixelFormat::Rgba8Unorm, &policies);
        scfg.depth_format = MaxwellDepthFormat::D24UnormS8Uint;
        let mut session = Maxwell3dVkSession::new(ctx, &scfg).unwrap();
        assert_eq!(session.d24_early_z_unquantized_fallback_count(), 0);
        let vs = vs_passthrough_pos();
        let fs = fs_solid_color(1.0, 0.0, 0.0, 1.0);
        let layout = pos_only_layout();
        let _ = session
            .get_or_compile_pipeline(
                &vs,
                None,
                None,
                &fs,
                Maxwell3dTopology::TriangleList,
                &layout,
                ds_test,
                StencilState::default(),
                &[BlendState::default()],
                rs_early_z,
            )
            .unwrap();
        let _ = session
            .get_or_compile_pipeline(
                &vs,
                None,
                None,
                &fs,
                Maxwell3dTopology::TriangleList,
                &layout,
                ds_write,
                StencilState::default(),
                &[BlendState::default()],
                rs_early_z,
            )
            .unwrap();
        assert_eq!(session.d24_early_z_unquantized_fallback_count(), 2);
        assert!(
            session
                .depth_fallback_logs()
                .iter()
                .any(|l| l == DEPTH_FALLBACK_D24_EARLY_Z_UNQUANTIZED_LOG)
        );
        assert_eq!(session.finish().unwrap().error_count, 0);
    }

    #[test]
    fn rtx_w22b_mandated_early_z_red_on_emulated_d24_via_d32() {
        let vk_cfg = VkHeadlessConfig {
            require_validation: true,
            extra_instance_extensions: Vec::new(),
            extra_device_extensions: Vec::new(),
            device_name_filter: None,
        };
        let ctx = VkHeadlessContext::new_with_d24_unorm_s8(&vk_cfg, false).unwrap();
        let policies = PolicySet::resolve(&[], None).effective;
        let mut cfg =
            Maxwell3dSessionConfig::from_policy_set(1, 1, PixelFormat::Rgba8Unorm, &policies);
        cfg.depth_format = MaxwellDepthFormat::D24UnormS8Uint;
        let mut session = Maxwell3dVkSession::new(ctx, &cfg).unwrap();
        assert!(session.is_d24_emulated_via_d32());
        assert_eq!(session.d24_early_z_unquantized_fallback_count(), 0);
        session.clear_target(Some([0.0; 4]), Some(0.5)).unwrap();

        let ldc64_r0 = (0xEF90u64 << 48) | (5u64 << 48) | PRED_PT | (0x10u64 << 20) | (255u64 << 8);
        let fs_red = build_stream(
            MaxwellHeader::synthetic_fragment(&[], 0xF, false),
            &[
                ldc64_r0,
                enc_mov32i(2, 1),
                0xEBF9_0000_0007_0002u64, // @PT RED.E.ADD.U32 [R0], R2
                enc_mov32i(0, 1.0_f32.to_bits()),
                enc_mov32i(1, 0.0_f32.to_bits()),
                enc_mov32i(2, 0.0_f32.to_bits()),
                enc_mov32i(3, 1.0_f32.to_bits()),
                enc_exit(),
            ],
        );
        let vs = vs_passthrough_pos();
        let layout = pos_only_layout();
        let mut cbuf0 = vec![0u8; 32];
        cbuf0[16..24].copy_from_slice(&0x10000u64.to_le_bytes());
        let ssbo_binding = viberden_shader::ssbo_descriptor_binding(ShaderStage::Fragment, 0);
        let ssbo_zero = vec![0u8; 64];

        let depth_less = DepthState {
            test_enable: true,
            write_enable: false,
            compare_op: CompareOp::Less,
            ..DepthState::default()
        };
        let early_z_rast = RasterizerState {
            mandated_early_z: true,
            ..RasterizerState::default()
        };

        // Draw 1: z = 0.75 > 0.5 (depth test fails) -> early-Z MUST suppress RED (counter == 0).
        let verts_fail = w22b_fullscreen_tri_at_z(0.75);
        let desc_fail = Maxwell3dDrawDesc {
            vs_bytecode: &vs,
            gs_bytecode: None,
            fs_bytecode: &fs_red,
            topology: Maxwell3dTopology::TriangleList,
            vertex_layout: &layout,
            vertex_buffers: &[(0, &verts_fail)],
            cbufs: &[(ShaderStage::Fragment, 0, &cbuf0)],
            viewport: Maxwell3dViewport::full_target(1, 1).unwrap(),
            scissor: Maxwell3dScissor::full_target(1, 1),
            depth_state: depth_less,
            stencil_state: StencilState::default(),
            blend_state: BlendState::default(),
            rasterizer_state: early_z_rast,
        };
        let rb_fail = session
            .draw_arrays_instanced_mrt_with_ssbos(
                &desc_fail,
                &[],
                &[(ShaderStage::Fragment, ssbo_binding, &ssbo_zero)],
                3,
                1,
                0,
                0,
            )
            .unwrap();
        assert_eq!(
            u32::from_le_bytes(rb_fail[0].1[0..4].try_into().unwrap()),
            0,
            "early-Z depth fail on emulated D24 must suppress RED"
        );

        // Draw 2: z = 0.25 < 0.5 (depth test passes) -> RED MUST execute once on 1x1 target (counter == 1).
        let verts_pass = w22b_fullscreen_tri_at_z(0.25);
        let desc_pass = Maxwell3dDrawDesc {
            vertex_buffers: &[(0, &verts_pass)],
            ..desc_fail
        };
        let rb_pass = session
            .draw_arrays_instanced_mrt_with_ssbos(
                &desc_pass,
                &[],
                &[(ShaderStage::Fragment, ssbo_binding, &rb_fail[0].1)],
                3,
                1,
                0,
                0,
            )
            .unwrap();
        assert_eq!(
            u32::from_le_bytes(rb_pass[0].1[0..4].try_into().unwrap()),
            1,
            "early-Z depth pass on emulated D24 must execute RED"
        );
        assert!(session.d24_early_z_unquantized_fallback_count() >= 1);
        assert!(
            session
                .depth_fallback_logs()
                .iter()
                .any(|l| l == super::DEPTH_FALLBACK_D24_EARLY_Z_UNQUANTIZED_LOG)
        );
        assert_eq!(session.finish().unwrap().error_count, 0);
    }

    #[test]
    fn rtx_w22b_ssbo_logical_bounds_and_prefix_sentinels() {
        use super::Maxwell3dClearColor;

        let ctx = VkHeadlessContext::new(&VkHeadlessConfig {
            require_validation: true,
            extra_instance_extensions: Vec::new(),
            extra_device_extensions: Vec::new(),
            device_name_filter: None,
        })
        .unwrap();
        let policies = PolicySet::resolve(&[], None).effective;
        let cfg = Maxwell3dSessionConfig::from_policy_set_rt(
            1,
            1,
            MaxwellRtFormat::R32G32B32A32Uint,
            &policies,
        );
        let mut session = Maxwell3dVkSession::new(ctx, &cfg).unwrap();
        session
            .clear_target_typed(Some(Maxwell3dClearColor::Uint([0; 4])), None)
            .unwrap();

        // Exact #249 [B1] + #253 scenario:
        // guest_va = 0x1000C, logical_size = 8, align = 16 -> aligned_base = 0x10000, sub_offset = 12,
        // physical_range = 20 bytes:
        //   [0..4]   = 0xDEAD_0000 (prefix sentinel)
        //   [4..8]   = 0xDEAD_0004 (prefix sentinel)
        //   [8..12]  = 0xDEAD_0008 (prefix sentinel at relative -4!)
        //   [12..16] = 0x0000_0100 (logical +0)
        //   [16..20] = 0x0000_0200 (logical +4, last valid u32)
        let ldc64_r6 =
            (0xEF90u64 << 48) | (5u64 << 48) | PRED_PT | (0x10u64 << 20) | (255u64 << 8) | 6;
        let mov_reg =
            |dst: u64, src: u64| (0x5C98u64 << 48) | PRED_PT | (0xFu64 << 39) | (src << 20) | dst;
        let neg4_24 = 0xFF_FFFCu64;
        let neg4_20 = 0xF_FFFCu64;
        let ldg_sz = |sz: u64, dst: u64, addr: u64, off: u64| {
            (0xEED0u64 << 48)
                | (sz << 48)
                | (1u64 << 45)
                | PRED_PT
                | (off << 20)
                | (addr << 8)
                | dst
        };
        let stg_sz = |sz: u64, data: u64, addr: u64, off: u64| {
            (0xEED8u64 << 48)
                | (sz << 48)
                | (1u64 << 45)
                | PRED_PT
                | (off << 20)
                | (addr << 8)
                | data
        };
        let red_add = |addr: u64, off20: u64, val: u64| {
            (0xEBF8u64 << 48) | (1u64 << 48) | (off20 << 28) | PRED_PT | (addr << 8) | val
        };
        let atom_add = |dst: u64, addr: u64, off20: u64, val: u64| {
            (0xED00u64 << 48)
                | (1u64 << 48)
                | (off20 << 28)
                | (val << 20)
                | PRED_PT
                | (addr << 8)
                | dst
        };
        // Dynamic base R8:R9 = R6:R7 + (-4) via IADD R8, R6, R10; MOV R9, R7.
        let iadd_r8_r6_r10 = (0x5C10u64 << 48) | PRED_PT | (10u64 << 20) | (6u64 << 8) | 8;

        let fs = build_stream(
            MaxwellHeader::synthetic_fragment(&[], 0xF, false),
            &[
                ldc64_r6,
                enc_mov32i(10, (-4i32).cast_unsigned()),
                enc_mov32i(12, 0xBAD0_1111),
                enc_mov32i(13, 0xBAD0_2222),
                enc_mov32i(14, 1),
                iadd_r8_r6_r10,
                mov_reg(9, 7),
                // Static & dynamic prefix (-4 -> physical +8): must ALL be dropped / return 0!
                stg_sz(4, 12, 6, neg4_24),    // static STG.32 [R6 - 4]
                stg_sz(4, 12, 8, 0),          // dynamic STG.32 [R8 + 0]
                stg_sz(5, 12, 6, neg4_24), // static STG.64 [R6 - 4] (must NOT wrap lane 1 to +0!)
                red_add(6, neg4_20, 14),   // static RED [R6 - 4]
                red_add(8, 0, 14),         // dynamic RED [R8 + 0]
                atom_add(15, 6, neg4_20, 14), // static ATOM [R6 - 4] -> R15 must be 0
                // Upper-bound straddle (#253): STG.64 at +4 (bytes 16..24 > 20) must leave +4 intact!
                stg_sz(5, 12, 6, 4),
                // Upper OOB (+8 -> physical +20): must be dropped!
                stg_sz(4, 12, 6, 8),
                red_add(6, 8, 14),
                // Valid +0: RED adds 1 (0x100 -> 0x101).
                red_add(6, 0, 14),
                // Outputs:
                // R0 = LDG.32 [R6 - 4] | R15 (ATOM [R6 - 4] return; both must be 0, [D2])
                // R1 = LDG.32 [R6 + 8] (must be 0)
                // R2:R3 = LDG.64 [R6 + 4] (upper-bound straddle -> BOTH lanes must be 0!)
                ldg_sz(4, 0, 6, neg4_24),
                (0x5C47u64 << 48) | (1u64 << 41) | PRED_PT | (15u64 << 20), // LOP.OR PT, R0, R0, R15
                ldg_sz(4, 1, 6, 8),
                ldg_sz(5, 2, 6, 4),
                enc_exit(),
            ],
        );
        let vs = vs_passthrough_pos();
        let layout = pos_only_layout();
        let verts = fullscreen_triangle_verts();
        let mut cbuf0 = vec![0u8; 32];
        cbuf0[16..24].copy_from_slice(&0x1000Cu64.to_le_bytes());
        let ssbo_binding = viberden_shader::ssbo_descriptor_binding(ShaderStage::Fragment, 0);
        let ssbo_init: Vec<u8> = [0xDEAD_0000u32, 0xDEAD_0004, 0xDEAD_0008, 0x100, 0x200]
            .into_iter()
            .flat_map(u32::to_le_bytes)
            .collect();

        let desc = Maxwell3dDrawDesc {
            vs_bytecode: &vs,
            gs_bytecode: None,
            fs_bytecode: &fs,
            topology: Maxwell3dTopology::TriangleList,
            vertex_layout: &layout,
            vertex_buffers: &[(0, &verts)],
            cbufs: &[(ShaderStage::Fragment, 0, &cbuf0)],
            viewport: Maxwell3dViewport::full_target(1, 1).unwrap(),
            scissor: Maxwell3dScissor::full_target(1, 1),
            depth_state: DepthState::default(),
            stencil_state: StencilState::default(),
            blend_state: BlendState::default(),
            rasterizer_state: RasterizerState::default(),
        };
        let rb = session
            .draw_arrays_instanced_mrt_with_ssbos(
                &desc,
                &[],
                &[(ShaderStage::Fragment, ssbo_binding, &ssbo_init)],
                3,
                1,
                0,
                0,
            )
            .unwrap();
        let out_words: Vec<u32> = rb[0]
            .1
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| u32::from_le_bytes(*c))
            .collect();
        assert_eq!(
            out_words,
            vec![
                0xDEAD_0000,
                0xDEAD_0004,
                0xDEAD_0008,
                0x0000_0101,
                0x0000_0200
            ],
            "prefix sentinels + straddling STG.64 +4 untouched; only valid RED +0 applied"
        );
        let rt_raw = session.readback_color_raw().unwrap();
        let rt_words: Vec<u32> = rt_raw
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| u32::from_le_bytes(*c))
            .collect();
        assert_eq!(
            rt_words,
            vec![0, 0, 0, 0],
            "LDG -4, ATOM -4, LDG +8, LDG.64 +4 all 0"
        );
        assert_eq!(session.finish().unwrap().error_count, 0);
    }

    #[test]
    fn rtx_w22b_b1_ssbo_subword_ldg_u8_u16_tail_and_oob() {
        use super::Maxwell3dClearColor;

        let ctx = VkHeadlessContext::new(&VkHeadlessConfig {
            require_validation: true,
            extra_instance_extensions: Vec::new(),
            extra_device_extensions: Vec::new(),
            device_name_filter: None,
        })
        .unwrap();
        let policies = PolicySet::resolve(&[], None).effective;
        let cfg = Maxwell3dSessionConfig::from_policy_set_rt(
            1,
            1,
            MaxwellRtFormat::R32G32B32A32Uint,
            &policies,
        );
        let mut session = Maxwell3dVkSession::new(ctx, &cfg).unwrap();
        session
            .clear_target_typed(Some(Maxwell3dClearColor::Uint([0; 4])), None)
            .unwrap();
        let ldc64_r6 = (0xEF90u64 << 48) | (5u64 << 48) | PRED_PT | (255u64 << 8) | 6;
        let ldg_sz = |sz: u64, dst: u64, addr: u64, off: u64| {
            (0xEED0u64 << 48)
                | (sz << 48)
                | (1u64 << 45)
                | PRED_PT
                | (off << 20)
                | (addr << 8)
                | dst
        };
        let neg1_24 = 0xFF_FFFFu64;
        // Tight 8-byte SSBO (sub_off = 0, phys_bytes = 8):
        // R0 = LDG.E.U8  [R6 + 7] -> 0x88 (last byte, must NOT be dropped!)
        // R1 = LDG.E.U16 [R6 + 6] -> 0x8877 (last halfword, must NOT be dropped!)
        // R2 = LDG.E.U16 [R6 + 7] -> 0 (straddling halfword at phys_bytes - 1 -> 0!)
        // R3 = LDG.E.U8  [R6 + 8] | LDG.E.U8 [R6 - 1] -> 0 (both OOB!)
        let fs = build_stream(
            MaxwellHeader::synthetic_fragment(&[], 0xF, false),
            &[
                ldc64_r6,
                ldg_sz(0, 0, 6, 7),
                ldg_sz(2, 1, 6, 6),
                ldg_sz(2, 2, 6, 7),
                ldg_sz(0, 3, 6, 8),
                ldg_sz(0, 4, 6, neg1_24),
                (0x5C47u64 << 48) | (1u64 << 41) | PRED_PT | (4u64 << 20) | (3u64 << 8) | 3, // LOP.OR PT, R3, R3, R4
                enc_exit(),
            ],
        );
        let vs = vs_passthrough_pos();
        let layout = pos_only_layout();
        let verts = fullscreen_triangle_verts();
        let mut cbuf0 = vec![0u8; 16];
        cbuf0[0..8].copy_from_slice(&0x10000u64.to_le_bytes());
        let ssbo_binding = viberden_shader::ssbo_descriptor_binding(ShaderStage::Fragment, 0);
        let ssbo_init = [0x11u8, 0x22, 0x33, 0x44, 0x55, 0x66, 0x77, 0x88];
        let desc = Maxwell3dDrawDesc {
            vs_bytecode: &vs,
            gs_bytecode: None,
            fs_bytecode: &fs,
            topology: Maxwell3dTopology::TriangleList,
            vertex_layout: &layout,
            vertex_buffers: &[(0, &verts)],
            cbufs: &[(ShaderStage::Fragment, 0, &cbuf0)],
            viewport: Maxwell3dViewport::full_target(1, 1).unwrap(),
            scissor: Maxwell3dScissor::full_target(1, 1),
            depth_state: DepthState::default(),
            stencil_state: StencilState::default(),
            blend_state: BlendState::default(),
            rasterizer_state: RasterizerState::default(),
        };
        session
            .draw_arrays_instanced_mrt_with_ssbos(
                &desc,
                &[],
                &[(ShaderStage::Fragment, ssbo_binding, &ssbo_init)],
                3,
                1,
                0,
                0,
            )
            .unwrap();
        let rt_raw = session.readback_color_raw().unwrap();
        let rt_words: Vec<u32> = rt_raw
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| u32::from_le_bytes(*c))
            .collect();
        assert_eq!(rt_words, vec![0x88, 0x8877, 0, 0]);
        assert_eq!(session.finish().unwrap().error_count, 0);
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "test helper for 2D texture uploads"
    )]
    fn w22c_make_2d_upload(
        vk_format: vk::Format,
        is_bc: bool,
        aspect: vk::ImageAspectFlags,
        width: u32,
        height: u32,
        mip_levels: u32,
        swizzle: [vk::ComponentSwizzle; 4],
        sampler: Maxwell3dSamplerConfig,
        mip_regions: Vec<Maxwell3dMipCopyRegion>,
        data: &[u8],
    ) -> Maxwell3dTextureUpload<'_> {
        Maxwell3dTextureUpload {
            vk_format,
            is_bc,
            aspect,
            target: viberden_shader::TexTarget::Color2D,
            width,
            height,
            depth: 1,
            array_layers: 1,
            mip_levels,
            swizzle,
            mip_regions,
            sampler,
            data,
        }
    }

    fn w22c_open_2x2_rgba_session() -> Maxwell3dVkSession {
        let ctx = VkHeadlessContext::new(&VkHeadlessConfig {
            require_validation: true,
            extra_instance_extensions: Vec::new(),
            extra_device_extensions: Vec::new(),
            device_name_filter: None,
        })
        .unwrap();
        let policies = PolicySet::resolve(&[], None).effective;
        let cfg = Maxwell3dSessionConfig::from_policy_set_rt(
            2,
            2,
            MaxwellRtFormat::A8B8G8R8Unorm,
            &policies,
        );
        Maxwell3dVkSession::new(ctx, &cfg).unwrap()
    }

    fn w22c_draw_fs_2x2(
        sess: &mut Maxwell3dVkSession,
        fs_bc: &[u8],
        cb_val: f32,
        unnorm_mask: u128,
    ) -> [u8; 4] {
        sess.clear_target(Some([0.0; 4]), None).unwrap();
        let mut cb = [0u8; 16];
        cb[4..8].copy_from_slice(&cb_val.to_bits().to_le_bytes());
        let vs = vs_passthrough_pos();
        let layout = pos_only_layout();
        let verts = fullscreen_triangle_verts();
        let desc = Maxwell3dDrawDesc {
            vs_bytecode: &vs,
            gs_bytecode: None,
            fs_bytecode: fs_bc,
            topology: Maxwell3dTopology::TriangleList,
            vertex_layout: &layout,
            vertex_buffers: &[(0, &verts)],
            cbufs: &[(ShaderStage::Fragment, 0, &cb)],
            viewport: Maxwell3dViewport::full_target(2, 2).unwrap(),
            scissor: Maxwell3dScissor::full_target(2, 2),
            depth_state: DepthState::default(),
            stencil_state: StencilState::default(),
            blend_state: BlendState::default(),
            rasterizer_state: RasterizerState {
                fs_unnormalized_tex_mask: unnorm_mask,
                ..RasterizerState::default()
            },
        };
        sess.draw_arrays(&desc, 3, 0).unwrap();
        let px = sess.readback_rgba().unwrap();
        [px[0], px[1], px[2], px[3]]
    }

    #[test]
    fn rtx_w22c_mipmap_lod_bias_clamp_and_bc1_swizzle() {
        let mut session = w22c_open_2x2_rgba_session();
        let id_swiz = [
            vk::ComponentSwizzle::R,
            vk::ComponentSwizzle::G,
            vk::ComponentSwizzle::B,
            vk::ComponentSwizzle::A,
        ];

        // 1. Mipmapped 2D texture (4x4 mip0 = red, 2x2 mip1 = green):
        let mut mip_bytes = Vec::new();
        for _ in 0..16 {
            mip_bytes.extend_from_slice(&[255u8, 0, 0, 255]);
        }
        let mip1_off = u64::try_from(mip_bytes.len()).unwrap();
        for _ in 0..4 {
            mip_bytes.extend_from_slice(&[0u8, 255, 0, 255]);
        }
        let mip_regions = vec![
            Maxwell3dMipCopyRegion {
                mip_level: 0,
                width: 4,
                height: 4,
                depth: 1,
                buffer_offset: 0,
                buffer_row_length: 0,
                buffer_image_height: 0,
            },
            Maxwell3dMipCopyRegion {
                mip_level: 1,
                width: 2,
                height: 2,
                depth: 1,
                buffer_offset: mip1_off,
                buffer_row_length: 0,
                buffer_image_height: 0,
            },
        ];
        let mut sampler = Maxwell3dSamplerConfig {
            mipmap_mode: crate::maxwell_3d_state::Maxwell3dMipmapMode::Nearest,
            min_lod_bits: 0.0_f32.to_bits(),
            max_lod_bits: 10.0_f32.to_bits(),
            ..Maxwell3dSamplerConfig::default()
        };
        let upload_mip = w22c_make_2d_upload(
            vk::Format::R8G8B8A8_UNORM,
            false,
            vk::ImageAspectFlags::COLOR,
            4,
            4,
            2,
            id_swiz,
            sampler,
            mip_regions.clone(),
            &mip_bytes,
        );
        session
            .upload_texture(ShaderStage::Fragment, 0, &upload_mip)
            .unwrap();

        let ldc_r6_off4 =
            (0xEF90u64 << 48) | (4u64 << 48) | (4u64 << 20) | PRED_PT | (255u64 << 8) | 6;
        let texs_2d_ll = (0xD000u64 << 48)
            | (1u64 << 59)
            | (3u64 << 53)
            | (4u64 << 50)
            | (2u64 << 28)
            | (6u64 << 20)
            | PRED_PT
            | (4u64 << 8);
        let fs_ll = build_stream(
            MaxwellHeader::synthetic_fragment(&[], 0xF, false),
            &[
                enc_mov32i(4, 0.5_f32.to_bits()),
                enc_mov32i(5, 0.5_f32.to_bits()),
                ldc_r6_off4,
                texs_2d_ll,
                enc_exit(),
            ],
        );
        assert_eq!(
            w22c_draw_fs_2x2(&mut session, &fs_ll, 0.0, 0),
            [255, 0, 0, 255]
        );
        assert_eq!(
            w22c_draw_fs_2x2(&mut session, &fs_ll, 1.0, 0),
            [0, 255, 0, 255]
        );

        // Clamp min_lod = 1.0, max_lod = 1.0 -> lod = 0.0 must clamp to mip1 (green)!
        sampler.min_lod_bits = 1.0_f32.to_bits();
        sampler.max_lod_bits = 1.0_f32.to_bits();
        let upload_clamped = Maxwell3dTextureUpload {
            mip_regions,
            sampler,
            ..upload_mip
        };
        session
            .upload_texture(ShaderStage::Fragment, 0, &upload_clamped)
            .unwrap();
        assert_eq!(
            w22c_draw_fs_2x2(&mut session, &fs_ll, 0.0, 0),
            [0, 255, 0, 255]
        );

        // 2. BC1 (DXT1) 4x4 pure-blue block + swizzle [B, G, R, A] -> pure red (255, 0, 0, 255)!
        let bc1_blue_block: [u8; 8] = [0x1F, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00];
        let bc1_regions = vec![Maxwell3dMipCopyRegion {
            mip_level: 0,
            width: 4,
            height: 4,
            depth: 1,
            buffer_offset: 0,
            buffer_row_length: 0,
            buffer_image_height: 0,
        }];
        let upload_bc1 = w22c_make_2d_upload(
            vk::Format::BC1_RGBA_UNORM_BLOCK,
            true,
            vk::ImageAspectFlags::COLOR,
            4,
            4,
            1,
            [
                vk::ComponentSwizzle::B,
                vk::ComponentSwizzle::G,
                vk::ComponentSwizzle::R,
                vk::ComponentSwizzle::A,
            ],
            Maxwell3dSamplerConfig::default(),
            bc1_regions,
            &bc1_blue_block,
        );
        session
            .upload_texture(ShaderStage::Fragment, 0, &upload_bc1)
            .unwrap();
        assert_eq!(
            w22c_draw_fs_2x2(&mut session, &fs_ll, 0.0, 0),
            [255, 0, 0, 255]
        );
        assert_eq!(session.finish().unwrap().error_count, 0);
    }

    #[test]
    fn rtx_w22c_shadow_dref_gather_and_unnormalized_coords() {
        let mut session = w22c_open_2x2_rgba_session();
        let id_swiz = [
            vk::ComponentSwizzle::R,
            vk::ComponentSwizzle::G,
            vk::ComponentSwizzle::B,
            vk::ComponentSwizzle::A,
        ];
        let reg_2x2 = vec![Maxwell3dMipCopyRegion {
            mip_level: 0,
            width: 2,
            height: 2,
            depth: 1,
            buffer_offset: 0,
            buffer_row_length: 0,
            buffer_image_height: 0,
        }];

        // 1. Shadow TEXS.2D.LZ.DC on 2x2 D32_SFLOAT depth texture (all 0.5) with compare_op = Less:
        let mut depth_px = Vec::new();
        for _ in 0..4 {
            depth_px.extend_from_slice(&0.5_f32.to_le_bytes());
        }
        let upload_shadow = w22c_make_2d_upload(
            vk::Format::D32_SFLOAT,
            false,
            vk::ImageAspectFlags::DEPTH,
            2,
            2,
            1,
            id_swiz,
            Maxwell3dSamplerConfig {
                compare_op: Some(CompareOp::Less),
                ..Maxwell3dSamplerConfig::default()
            },
            reg_2x2.clone(),
            &depth_px,
        );
        session
            .upload_texture(ShaderStage::Fragment, 0, &upload_shadow)
            .unwrap();
        let ldc_r6_off4 =
            (0xEF90u64 << 48) | (4u64 << 48) | (4u64 << 20) | PRED_PT | (255u64 << 8) | 6;
        let texs_dc = (0xD000u64 << 48)
            | (1u64 << 59)
            | (6u64 << 53)
            | (4u64 << 50)
            | (2u64 << 28)
            | (6u64 << 20)
            | PRED_PT
            | (4u64 << 8);
        let fs_dc = build_stream(
            MaxwellHeader::synthetic_fragment(&[], 0xF, false),
            &[
                enc_mov32i(4, 0.5_f32.to_bits()),
                enc_mov32i(5, 0.5_f32.to_bits()),
                ldc_r6_off4,
                texs_dc,
                enc_exit(),
            ],
        );
        assert_eq!(
            w22c_draw_fs_2x2(&mut session, &fs_dc, 0.25, 0),
            [255, 255, 255, 255]
        );
        assert_eq!(
            w22c_draw_fs_2x2(&mut session, &fs_dc, 0.75, 0),
            [0, 0, 0, 255]
        );

        // 2. TLD4S gather + unnormalized TEXS.2D.LZ on 2x2 RGBA8 texture:
        let tex_2x2: [u8; 16] = [
            64, 0, 0, 255, // (0,0)
            128, 10, 20, 255, // (1,0)
            192, 0, 0, 255, // (0,1)
            255, 0, 0, 255, // (1,1)
        ];
        let upload_rgba = w22c_make_2d_upload(
            vk::Format::R8G8B8A8_UNORM,
            false,
            vk::ImageAspectFlags::COLOR,
            2,
            2,
            1,
            id_swiz,
            Maxwell3dSamplerConfig::default(),
            reg_2x2,
            &tex_2x2,
        );
        session
            .upload_texture(ShaderStage::Fragment, 0, &upload_rgba)
            .unwrap();
        let tld4s_r = (0xDF00u64 << 48) | (2u64 << 28) | (5u64 << 20) | PRED_PT | (4u64 << 8);
        let fs_gather = build_stream(
            MaxwellHeader::synthetic_fragment(&[], 0xF, false),
            &[
                enc_mov32i(4, 0.5_f32.to_bits()),
                enc_mov32i(5, 0.5_f32.to_bits()),
                tld4s_r,
                enc_exit(),
            ],
        );
        assert_eq!(
            w22c_draw_fs_2x2(&mut session, &fs_gather, 0.0, 0),
            [192, 255, 128, 64]
        );

        let texs_2d_lz = (0xD000u64 << 48)
            | (1u64 << 59)
            | (2u64 << 53)
            | (4u64 << 50)
            | (2u64 << 28)
            | (5u64 << 20)
            | PRED_PT
            | (4u64 << 8);
        let fs_unnorm = build_stream(
            MaxwellHeader::synthetic_fragment(&[], 0xF, false),
            &[
                enc_mov32i(4, 1.5_f32.to_bits()),
                enc_mov32i(5, 0.5_f32.to_bits()),
                texs_2d_lz,
                enc_exit(),
            ],
        );
        assert_eq!(
            w22c_draw_fs_2x2(&mut session, &fs_unnorm, 0.0, 1),
            [128, 10, 20, 255]
        );
        assert_eq!(session.finish().unwrap().error_count, 0);
    }

    #[test]
    fn rtx_w22c_b4_mirror_clamp_mipmap_none_and_vs_unnorm() {
        let mut session = w22c_open_2x2_rgba_session();
        let id_swiz = [
            vk::ComponentSwizzle::R,
            vk::ComponentSwizzle::G,
            vk::ComponentSwizzle::B,
            vk::ComponentSwizzle::A,
        ];
        // 2x2 RGBA8 texture: (0,0)=red, (1,0)=green, (0,1)=blue, (1,1)=white.
        let tex_2x2: [u8; 16] = [
            255, 0, 0, 255, // (0,0)
            0, 255, 0, 255, // (1,0)
            0, 0, 255, 255, // (0,1)
            255, 255, 255, 255, // (1,1)
        ];
        let reg_2x2 = vec![Maxwell3dMipCopyRegion {
            mip_level: 0,
            width: 2,
            height: 2,
            depth: 1,
            buffer_offset: 0,
            buffer_row_length: 0,
            buffer_image_height: 0,
        }];
        // [B4] Live RX 9070 XT check: MirrorClampToEdge + MipmapFilter::None ([0.0, 0.25]) +
        // excessive mip_lod_bias (clamped to maxSamplerLodBias) -> 0 Validation Layer errors!
        let sampler = Maxwell3dSamplerConfig {
            address_u: Maxwell3dAddressMode::MirrorClampToEdge,
            address_v: Maxwell3dAddressMode::MirrorClampToEdge,
            address_w: Maxwell3dAddressMode::MirrorClampToEdge,
            min_lod_bits: 0.0_f32.to_bits(),
            max_lod_bits: 0.25_f32.to_bits(),
            mip_lod_bias_bits: 999.0_f32.to_bits(),
            ..Maxwell3dSamplerConfig::default()
        };
        let upload = w22c_make_2d_upload(
            vk::Format::R8G8B8A8_UNORM,
            false,
            vk::ImageAspectFlags::COLOR,
            2,
            2,
            1,
            id_swiz,
            sampler,
            reg_2x2,
            &tex_2x2,
        );
        session
            .upload_texture(ShaderStage::Fragment, 0, &upload)
            .unwrap();
        // Sample at (-0.75, 0.25): MirrorClampToEdge mirrors -0.75 -> +0.75 (texel x=1, y=0 = green!).
        let texs_2d_lz = (0xD000u64 << 48)
            | (1u64 << 59)
            | (2u64 << 53)
            | (4u64 << 50)
            | (2u64 << 28)
            | (5u64 << 20)
            | PRED_PT
            | (4u64 << 8);
        let fs_mc = build_stream(
            MaxwellHeader::synthetic_fragment(&[], 0xF, false),
            &[
                enc_mov32i(4, (-0.75_f32).to_bits()),
                enc_mov32i(5, 0.25_f32.to_bits()),
                texs_2d_lz,
                enc_exit(),
            ],
        );
        assert_eq!(
            w22c_draw_fs_2x2(&mut session, &fs_mc, 0.0, 0),
            [0, 255, 0, 255]
        );

        // [B7] Exercise compile/draw with vs_unnormalized_tex_mask != 0 (distinct pipeline key).
        let vs = vs_passthrough_pos();
        let layout = pos_only_layout();
        let verts = fullscreen_triangle_verts();
        let desc_vs_unnorm = Maxwell3dDrawDesc {
            vs_bytecode: &vs,
            gs_bytecode: None,
            fs_bytecode: &fs_mc,
            topology: Maxwell3dTopology::TriangleList,
            vertex_layout: &layout,
            vertex_buffers: &[(0, &verts)],
            cbufs: &[],
            viewport: Maxwell3dViewport::full_target(2, 2).unwrap(),
            scissor: Maxwell3dScissor::full_target(2, 2),
            depth_state: DepthState::default(),
            stencil_state: StencilState::default(),
            blend_state: BlendState::default(),
            rasterizer_state: RasterizerState {
                vs_unnormalized_tex_mask: 1,
                ..RasterizerState::default()
            },
        };
        session.clear_target(Some([0.0; 4]), None).unwrap();
        session.draw_arrays(&desc_vs_unnorm, 3, 0).unwrap();
        let px_vs = session.readback_rgba().unwrap();
        assert_eq!([px_vs[0], px_vs[1], px_vs[2], px_vs[3]], [0, 255, 0, 255]);
        assert_eq!(session.finish().unwrap().error_count, 0);
    }

    #[test]
    fn rtx_w23a_astc_4x4_and_8x8_sample() {
        use crate::astc::decode_astc_2d_surface;

        let mut session = w22c_open_2x2_rgba_session();
        let id_swiz = [
            vk::ComponentSwizzle::R,
            vk::ComponentSwizzle::G,
            vk::ComponentSwizzle::B,
            vk::ComponentSwizzle::A,
        ];
        // Build ASTC 2D LDR void-extent constant color blocks:
        // 1) 4x4 pure-green block: bits[11:0] = 0xDFC, coords all-ones (0x1FFF x4), RGBA16 = (0, 0xFFFF, 0, 0xFFFF).
        let make_void_extent = |r: u16, g: u16, b: u16, a: u16| -> [u8; 16] {
            let lo: u64 = 0xFFFF_FFFF_FFFF_FDFCu64;
            let hi: u64 =
                u64::from(r) | (u64::from(g) << 16) | (u64::from(b) << 32) | (u64::from(a) << 48);
            let mut out = [0u8; 16];
            out[0..8].copy_from_slice(&lo.to_le_bytes());
            out[8..16].copy_from_slice(&hi.to_le_bytes());
            out
        };
        let astc_4x4_green = make_void_extent(0, 0xFFFF, 0, 0xFFFF);
        let rgba_4x4 = decode_astc_2d_surface(&astc_4x4_green, 4, 4, 4, 4, false).unwrap();
        let reg_4x4 = vec![Maxwell3dMipCopyRegion {
            mip_level: 0,
            width: 4,
            height: 4,
            depth: 1,
            buffer_offset: 0,
            buffer_row_length: 0,
            buffer_image_height: 0,
        }];
        let up_4x4 = w22c_make_2d_upload(
            vk::Format::R8G8B8A8_UNORM,
            false,
            vk::ImageAspectFlags::COLOR,
            4,
            4,
            1,
            id_swiz,
            Maxwell3dSamplerConfig::default(),
            reg_4x4,
            &rgba_4x4,
        );
        session
            .upload_texture(ShaderStage::Fragment, 0, &up_4x4)
            .unwrap();
        let texs_2d_lz = (0xD000u64 << 48)
            | (1u64 << 59)
            | (2u64 << 53)
            | (4u64 << 50)
            | (2u64 << 28)
            | (5u64 << 20)
            | PRED_PT
            | (4u64 << 8);
        let fs_sample = build_stream(
            MaxwellHeader::synthetic_fragment(&[], 0xF, false),
            &[
                enc_mov32i(4, 0.5_f32.to_bits()),
                enc_mov32i(5, 0.5_f32.to_bits()),
                texs_2d_lz,
                enc_exit(),
            ],
        );
        assert_eq!(
            w22c_draw_fs_2x2(&mut session, &fs_sample, 0.0, 0),
            [0, 255, 0, 255]
        );

        // 2) 8x8 pure-blue block sampled live on RX 9070 XT.
        let astc_8x8_blue = make_void_extent(0, 0, 0xFFFF, 0xFFFF);
        let rgba_8x8 = decode_astc_2d_surface(&astc_8x8_blue, 8, 8, 8, 8, false).unwrap();
        let reg_8x8 = vec![Maxwell3dMipCopyRegion {
            mip_level: 0,
            width: 8,
            height: 8,
            depth: 1,
            buffer_offset: 0,
            buffer_row_length: 0,
            buffer_image_height: 0,
        }];
        let up_8x8 = w22c_make_2d_upload(
            vk::Format::R8G8B8A8_UNORM,
            false,
            vk::ImageAspectFlags::COLOR,
            8,
            8,
            1,
            id_swiz,
            Maxwell3dSamplerConfig::default(),
            reg_8x8,
            &rgba_8x8,
        );
        session
            .upload_texture(ShaderStage::Fragment, 0, &up_8x8)
            .unwrap();
        assert_eq!(
            w22c_draw_fs_2x2(&mut session, &fs_sample, 0.0, 0),
            [0, 0, 255, 255]
        );
        assert_eq!(session.finish().unwrap().error_count, 0);
    }

    #[test]
    fn rtx_w22c_d6_vs_texs_unnormalized_tex_mask() {
        // Wave 22C [D6]: Live RX 9070 XT draw with TEXS in Vertex Shader directly exercising
        // `vs_cfg.unnormalized_tex_mask` (1 = divide by textureSize, 0 = normalized coords).
        let mut session = w22c_open_2x2_rgba_session();
        let id_swiz = [
            vk::ComponentSwizzle::R,
            vk::ComponentSwizzle::G,
            vk::ComponentSwizzle::B,
            vk::ComponentSwizzle::A,
        ];
        // 2x2 RGBA8 texture: (0,0)=red, (1,0)=green, (0,1)=blue, (1,1)=white.
        let tex_2x2: [u8; 16] = [
            255, 0, 0, 255, // (0,0)
            0, 255, 0, 255, // (1,0)
            0, 0, 255, 255, // (0,1)
            255, 255, 255, 255, // (1,1)
        ];
        let reg_2x2 = vec![Maxwell3dMipCopyRegion {
            mip_level: 0,
            width: 2,
            height: 2,
            depth: 1,
            buffer_offset: 0,
            buffer_row_length: 0,
            buffer_image_height: 0,
        }];
        let sampler = Maxwell3dSamplerConfig {
            address_u: Maxwell3dAddressMode::ClampToEdge,
            address_v: Maxwell3dAddressMode::ClampToEdge,
            address_w: Maxwell3dAddressMode::ClampToEdge,
            ..Maxwell3dSamplerConfig::default()
        };
        let upload = w22c_make_2d_upload(
            vk::Format::R8G8B8A8_UNORM,
            false,
            vk::ImageAspectFlags::COLOR,
            2,
            2,
            1,
            id_swiz,
            sampler,
            reg_2x2,
            &tex_2x2,
        );
        session
            .upload_texture(ShaderStage::Vertex, 0, &upload)
            .unwrap();

        // VS: read position, sample VS texture slot 0 at (0.75, 1.5), pass sampled RGBA in Generic0.
        // - Unnormalized (mask = 1): (0.75, 1.5) / (2.0, 2.0) = (0.375, 0.75) -> texel (0,1) = blue.
        // - Normalized (mask = 0): ClampToEdge((0.75, 1.5)) = (0.75, 1.0) -> texel (1,1) = white.
        let texs_2d_lz = (0xD000u64 << 48)
            | (1u64 << 59)
            | (2u64 << 53)
            | (4u64 << 50)
            | (2u64 << 28)
            | (5u64 << 20)
            | PRED_PT
            | (4u64 << 8);
        let vs_texs = build_stream(
            MaxwellHeader::synthetic_vertex(&[(0, 0xF)], 0xF, &[(0, 0xF)]),
            &[
                enc_ald(0, 0x80, 3),
                enc_ast(0, 0x70, 3),
                enc_mov32i(4, 0.75_f32.to_bits()),
                enc_mov32i(5, 1.5_f32.to_bits()),
                texs_2d_lz,
                enc_ast(0, 0x80, 3),
                enc_exit(),
            ],
        );
        let fs_pass_color = build_stream(
            MaxwellHeader::synthetic_fragment(
                &[(0, [viberden_shader::PixelImap::Perspective; 4])],
                0xF,
                false,
            ),
            &[
                enc_ipa(0, 0x20),
                enc_ipa(1, 0x21),
                enc_ipa(2, 0x22),
                enc_ipa(3, 0x23),
                enc_exit(),
            ],
        );
        let layout = pos_only_layout();
        let verts = fullscreen_triangle_verts();
        let draw_with_vs_mask = |session: &mut Maxwell3dVkSession, mask: u128| -> [u8; 4] {
            let desc = Maxwell3dDrawDesc {
                vs_bytecode: &vs_texs,
                gs_bytecode: None,
                fs_bytecode: &fs_pass_color,
                topology: Maxwell3dTopology::TriangleList,
                vertex_layout: &layout,
                vertex_buffers: &[(0, &verts)],
                cbufs: &[],
                viewport: Maxwell3dViewport::full_target(2, 2).unwrap(),
                scissor: Maxwell3dScissor::full_target(2, 2),
                depth_state: DepthState::default(),
                stencil_state: StencilState::default(),
                blend_state: BlendState::default(),
                rasterizer_state: RasterizerState {
                    vs_unnormalized_tex_mask: mask,
                    ..RasterizerState::default()
                },
            };
            session.clear_target(Some([0.0; 4]), None).unwrap();
            session.draw_arrays(&desc, 3, 0).unwrap();
            let px = session.readback_rgba().unwrap();
            [px[0], px[1], px[2], px[3]]
        };

        assert_eq!(draw_with_vs_mask(&mut session, 1), [0, 0, 255, 255]);
        assert_eq!(draw_with_vs_mask(&mut session, 0), [255, 255, 255, 255]);
        assert_eq!(session.finish().unwrap().error_count, 0);
    }

    #[test]
    fn w23a_compressed_format_component_and_srgb_guards() {
        use super::{UnsupportedHostFormatReason, map_tic_format_to_vk};
        use viberden_hw_spec::maxwell::descriptors::{ComponentType, TextureFormat};
        for bad_fmt in [
            TextureFormat::DXT1,
            TextureFormat::BC7U,
            TextureFormat::ASTC_2D_4X4,
        ] {
            assert_eq!(
                map_tic_format_to_vk(bad_fmt, [ComponentType::Snorm; 4], false),
                Err(UnsupportedHostFormatReason::TicFormatNotImplemented)
            );
        }
        for bc6h in [TextureFormat::BC6H_SF16, TextureFormat::BC6H_UF16] {
            assert_eq!(
                map_tic_format_to_vk(bc6h, [ComponentType::Float; 4], true),
                Err(UnsupportedHostFormatReason::TicFormatNotImplemented)
            );
            assert_eq!(
                map_tic_format_to_vk(bc6h, [ComponentType::Unorm; 4], false),
                Err(UnsupportedHostFormatReason::TicFormatNotImplemented)
            );
        }
    }

    #[test]
    fn w25a_graphics_storage_image_binding_and_feature_gates() {
        use super::{
            SsboBindingSpec, merge_storage_image_bindings, validate_ssbo_feature_gates,
            validate_storage_image_feature_gates,
        };
        use viberden_shader::ir::{
            StorageImageBinding, StorageImageDim, StorageImageFormat, StorageImageHandle,
        };
        use viberden_shader::{ssbo_descriptor_binding, storage_image_descriptor_binding};

        let fs_b = StorageImageBinding {
            binding: storage_image_descriptor_binding(ShaderStage::Fragment, 0),
            handle: StorageImageHandle {
                cbuf_binding: None,
                cbuf_byte_offset: 0,
            },
            dim: StorageImageDim::Dim2D,
            format: StorageImageFormat::R32ui,
            writable: true,
            readable: false,
        };
        let specs = merge_storage_image_bindings(&[(ShaderStage::Fragment, &[fs_b])]).unwrap();
        assert_eq!(specs.len(), 1);
        assert_eq!(specs[0].descriptor_binding, fs_b.binding);

        // Unsupported Buffer1D dim, extended format without feature gate, and binding mismatch all fail closed.
        let mut bad_dim = fs_b;
        bad_dim.dim = StorageImageDim::Buffer1D;
        assert!(merge_storage_image_bindings(&[(ShaderStage::Fragment, &[bad_dim])]).is_err());

        let mut ext_fmt = fs_b;
        ext_fmt.format = StorageImageFormat::R8ui;
        let ext_specs =
            merge_storage_image_bindings(&[(ShaderStage::Fragment, &[ext_fmt])]).unwrap();
        let mut lim_no_ext = test_device_limits();
        lim_no_ext.storage_image_extended_formats = false;
        assert!(validate_storage_image_feature_gates(&ext_specs, &lim_no_ext).is_err());

        let mut bad_bind = fs_b;
        bad_bind.binding = 999;
        assert!(merge_storage_image_bindings(&[(ShaderStage::Fragment, &[bad_bind])]).is_err());

        // Feature gates with positive + non-matching control cases (kills && -> || mutants).
        let mut lim = test_device_limits();
        assert!(validate_storage_image_feature_gates(&[], &lim).is_ok());
        assert!(validate_storage_image_feature_gates(&specs, &lim).is_ok());
        // Read-only FS typed R32ui passes even when all 4 feature flags are false.
        let fs_ro_typed = StorageImageBinding {
            writable: false,
            readable: true,
            ..fs_b
        };
        let fs_ro_specs =
            merge_storage_image_bindings(&[(ShaderStage::Fragment, &[fs_ro_typed])]).unwrap();
        let lim_all_off = Maxwell3dDeviceLimits {
            fragment_stores_and_atomics: false,
            vertex_pipeline_stores_and_atomics: false,
            storage_image_read_without_format: false,
            storage_image_write_without_format: false,
            storage_image_extended_formats: false,
            ..test_device_limits()
        };
        assert!(validate_storage_image_feature_gates(&fs_ro_specs, &lim_all_off).is_ok());
        // Writable FS typed R32ui fails ONLY on fragment_stores_and_atomics == false.
        lim.fragment_stores_and_atomics = false;
        assert!(validate_storage_image_feature_gates(&specs, &lim).is_err());
        lim = test_device_limits();
        lim.vertex_pipeline_stores_and_atomics = false;
        lim.storage_image_read_without_format = false;
        lim.storage_image_write_without_format = false;
        assert!(validate_storage_image_feature_gates(&specs, &lim).is_ok());

        // Formatless Unknown VS image: read-only vs write-only isolates each gate independently.
        let vs_readonly_unk = StorageImageBinding {
            binding: storage_image_descriptor_binding(ShaderStage::Vertex, 0),
            format: StorageImageFormat::Unknown,
            readable: true,
            writable: false,
            ..fs_b
        };
        let vs_writeonly_unk = StorageImageBinding {
            readable: false,
            writable: true,
            ..vs_readonly_unk
        };
        let vs_readonly_specs =
            merge_storage_image_bindings(&[(ShaderStage::Vertex, &[vs_readonly_unk])]).unwrap();
        let vs_writeonly_specs =
            merge_storage_image_bindings(&[(ShaderStage::Vertex, &[vs_writeonly_unk])]).unwrap();
        lim = test_device_limits();
        lim.vertex_pipeline_stores_and_atomics = false;
        assert!(validate_storage_image_feature_gates(&vs_readonly_specs, &lim).is_ok());
        assert!(validate_storage_image_feature_gates(&vs_writeonly_specs, &lim).is_err());
        lim = test_device_limits();
        lim.storage_image_read_without_format = false;
        assert!(validate_storage_image_feature_gates(&vs_readonly_specs, &lim).is_err());
        assert!(validate_storage_image_feature_gates(&vs_writeonly_specs, &lim).is_ok());
        lim = test_device_limits();
        lim.storage_image_write_without_format = false;
        assert!(validate_storage_image_feature_gates(&vs_readonly_specs, &lim).is_ok());
        assert!(validate_storage_image_feature_gates(&vs_writeonly_specs, &lim).is_err());

        // SSBO vertex/geometry feature gate: RO passes without vertex_pipeline_stores_and_atomics,
        // RW GS SSBO fails without it.
        let gs_readonly_ssbo = SsboBindingSpec {
            stage: ShaderStage::Geometry,
            slot: 0,
            descriptor_binding: ssbo_descriptor_binding(ShaderStage::Geometry, 0),
            writable: false,
            min_bytes: 16,
        };
        let gs_writable_ssbo = SsboBindingSpec {
            writable: true,
            ..gs_readonly_ssbo
        };
        lim = test_device_limits();
        lim.vertex_pipeline_stores_and_atomics = false;
        assert!(validate_ssbo_feature_gates(&[gs_readonly_ssbo], &lim).is_ok());
        assert!(validate_ssbo_feature_gates(&[gs_writable_ssbo], &lim).is_err());
    }

    #[test]
    fn rtx_w25a_graphics_storage_image_sust_d() {
        // Live RX 9070 XT draw: fragment shader executes typed bound SUST.D.2D (R32ui) writing
        // 0xDEAD_BEEF to pixel (0, 0) of a 2x2 storage image in descriptor set 0, verifying
        // exact readback bytes and missing-binding fail-closed with 0 VL errors.
        use crate::Maxwell3dStorageImageInput;
        use viberden_shader::storage_image_descriptor_binding;

        let mut session = w22c_open_2x2_rgba_session();
        let vs = vs_passthrough_pos();
        // R0 = 0xDEAD_BEEF, R4 = 0 (x), R5 = 0 (y), SUST.D.2D [R4, R5], R0 (R32ui, bound off 0).
        let sust_d = (0xEB20u64 << 48)
            | (1u64 << 52)
            | (1u64 << 51)
            | (3u64 << 33)
            | (4u64 << 20)
            | PRED_PT
            | (4u64 << 8);
        let fs_sust = build_stream(
            MaxwellHeader::synthetic_fragment(&[], 0xF, false),
            &[
                enc_mov32i(0, 0xDEAD_BEEF),
                enc_mov32i(4, 0),
                enc_mov32i(5, 0),
                sust_d,
                enc_mov32i(0, 0.0_f32.to_bits()),
                enc_mov32i(1, 1.0_f32.to_bits()),
                enc_mov32i(2, 0.0_f32.to_bits()),
                enc_mov32i(3, 1.0_f32.to_bits()),
                enc_exit(),
            ],
        );
        let layout = pos_only_layout();
        let verts = fullscreen_triangle_verts();
        let desc = Maxwell3dDrawDesc {
            vs_bytecode: &vs,
            gs_bytecode: None,
            fs_bytecode: &fs_sust,
            topology: Maxwell3dTopology::TriangleList,
            vertex_layout: &layout,
            vertex_buffers: &[(0, &verts)],
            cbufs: &[],
            viewport: Maxwell3dViewport::full_target(2, 2).unwrap(),
            scissor: Maxwell3dScissor::full_target(2, 2),
            depth_state: DepthState::default(),
            stencil_state: StencilState::default(),
            blend_state: BlendState::default(),
            rasterizer_state: RasterizerState::default(),
        };
        session.clear_target(Some([0.0; 4]), None).unwrap();

        // Missing storage image binding fails closed before submission with 0 VL errors.
        assert_eq!(
            session.draw_arrays(&desc, 3, 0).unwrap_err(),
            VkBackendError::RecorderStateViolation("missing_storage_image_binding")
        );

        let initial_img = [0u8; 2 * 2 * 4];
        let binding = storage_image_descriptor_binding(ShaderStage::Fragment, 0);
        let si_input = Maxwell3dStorageImageInput {
            stage: ShaderStage::Fragment,
            descriptor_binding: binding,
            target: viberden_shader::TexTarget::Color2D,
            vk_format: vk::Format::R32_UINT,
            width: 2,
            height: 2,
            depth: 1,
            array_layers: 1,
            writable: true,
            pixels: &initial_img,
        };
        // Stage mismatch, zero width, and zero height fail closed before submission.
        let wrong_stage = Maxwell3dStorageImageInput {
            stage: ShaderStage::Vertex,
            ..si_input
        };
        assert_eq!(
            session
                .draw_arrays_instanced_mrt_with_resources(
                    &desc,
                    &[],
                    &[],
                    &[wrong_stage],
                    3,
                    1,
                    0,
                    0
                )
                .unwrap_err(),
            VkBackendError::RecorderStateViolation("missing_storage_image_binding")
        );
        let zero_w = Maxwell3dStorageImageInput {
            width: 0,
            ..si_input
        };
        assert_eq!(
            session
                .draw_arrays_instanced_mrt_with_resources(&desc, &[], &[], &[zero_w], 3, 1, 0, 0)
                .unwrap_err(),
            VkBackendError::RecorderStateViolation("storage_image_zero_extent")
        );
        let zero_h = Maxwell3dStorageImageInput {
            height: 0,
            ..si_input
        };
        assert_eq!(
            session
                .draw_arrays_instanced_mrt_with_resources(&desc, &[], &[], &[zero_h], 3, 1, 0, 0)
                .unwrap_err(),
            VkBackendError::RecorderStateViolation("storage_image_zero_extent")
        );
        // Non-writable input suppresses readback (kills `spec.writable && input.writable` -> `||`).
        let ro_input = Maxwell3dStorageImageInput {
            writable: false,
            ..si_input
        };
        let (_, ro_rb) = session
            .draw_arrays_instanced_mrt_with_resources(&desc, &[], &[], &[ro_input], 3, 1, 0, 0)
            .unwrap();
        assert_eq!(ro_rb.len(), 0);

        // Duplicate (stage, descriptor_binding) fails closed ([D2]).
        assert_eq!(
            session
                .draw_arrays_instanced_mrt_with_resources(
                    &desc,
                    &[],
                    &[],
                    &[si_input, si_input],
                    3,
                    1,
                    0,
                    0,
                )
                .unwrap_err(),
            VkBackendError::RecorderStateViolation("duplicate_storage_image_binding")
        );

        let (ssbo_rb, img_rb) = session
            .draw_arrays_instanced_mrt_with_resources(&desc, &[], &[], &[si_input], 3, 1, 0, 0)
            .unwrap();
        assert_eq!(ssbo_rb.len(), 0);
        assert_eq!(img_rb.len(), 1);
        assert_eq!(img_rb[0].0, binding);
        assert_eq!(&img_rb[0].1[0..4], &0xDEAD_BEEFu32.to_le_bytes());
        assert_eq!(&img_rb[0].1[4..16], &[0u8; 12]);
        assert_eq!(session.finish().unwrap().error_count, 0);
    }

    #[test]
    fn w24a_device_caps_feature_propagation() {
        let mut lim = test_device_limits();
        lim.shader_viewport_index_layer = true;
        lim.storage_image_read_without_format = true;
        lim.storage_image_write_without_format = true;
        lim.shader_clip_distance = true;
        lim.geometry_shader = true;
        lim.tessellation_shader = true;
        lim.multi_viewport = true;
        lim.shader_clip_distance = true;
        let caps = lim.to_shader_device_caps();
        // Layer/ViewportIndex stays fail-closed per #298 [B1]; ClipDistance & Tessellation
        // propagate from enabled Vulkan device features (Wave 25 Delta-1 + Wave 26A1).
        assert!(!caps.supports_shader_viewport_index_layer);
        assert!(caps.supports_storage_image_read_without_format);
        assert!(caps.supports_storage_image_write_without_format);
        assert!(caps.supports_geometry_shader);
        assert!(caps.supports_tessellation_shader);
        assert!(caps.supports_multi_viewport);
        assert!(caps.supports_shader_clip_distance);

        lim.shader_viewport_index_layer = false;
        lim.storage_image_read_without_format = false;
        lim.storage_image_write_without_format = false;
        lim.shader_clip_distance = false;
        lim.geometry_shader = false;
        lim.tessellation_shader = false;
        lim.multi_viewport = false;
        lim.shader_clip_distance = false;
        let caps_off = lim.to_shader_device_caps();
        assert!(!caps_off.supports_shader_viewport_index_layer);
        assert!(!caps_off.supports_storage_image_read_without_format);
        assert!(!caps_off.supports_storage_image_write_without_format);
        assert!(!caps_off.supports_geometry_shader);
        assert!(!caps_off.supports_tessellation_shader);
        assert!(!caps_off.supports_multi_viewport);
        assert!(!caps_off.supports_shader_clip_distance);
    }

    #[test]
    fn rtx_w24a_vs_layer_viewport_index_and_clip_distance() {
        // Live RX 9070 XT draw verifying real device feature queries while VS Layer (0x064),
        // ViewportIndex (0x068), and ClipDistance0 (0x2C0) all fail closed (#298 [B1], #292 [B3])
        // with 0 VL errors.
        let mut session = w22c_open_2x2_rgba_session();
        let limits = session.device_limits();
        let caps = limits.to_shader_device_caps();
        assert!(
            limits.shader_viewport_index_layer,
            "RX 9070 XT supports Vulkan 1.2 shaderOutputViewportIndex + shaderOutputLayer"
        );
        assert!(
            !caps.supports_shader_viewport_index_layer,
            "supports_shader_viewport_index_layer stays fail-closed until multi-viewport/layered 3D is wired"
        );
        assert!(
            caps.supports_storage_image_read_without_format
                && caps.supports_storage_image_write_without_format,
            "RX 9070 XT supports storage image read/write without format"
        );
        assert!(limits.shader_clip_distance);
        assert!(limits.geometry_shader);
        assert!(limits.tessellation_shader);
        assert!(limits.multi_viewport);
        assert_eq!(
            caps.supports_shader_clip_distance,
            limits.shader_clip_distance
        );
        assert!(caps.supports_shader_clip_distance);
        assert!(caps.supports_tessellation_shader);

        let vs_layer = build_stream(
            MaxwellHeader::synthetic_vertex(&[(0, 0xF)], 0xF, &[]),
            &[
                enc_ald(0, 0x80, 3),
                enc_ast(0, 0x70, 3),
                enc_mov32i(4, 1),
                enc_ast(4, 0x64, 0), // Layer = 1 -> rejected fail-closed (#298 [B1])
                enc_exit(),
            ],
        );
        let vs_viewport = build_stream(
            MaxwellHeader::synthetic_vertex(&[(0, 0xF)], 0xF, &[]),
            &[
                enc_ald(0, 0x80, 3),
                enc_ast(0, 0x70, 3),
                enc_mov32i(4, 1),
                enc_ast(4, 0x68, 0), // ViewportIndex = 1 -> rejected fail-closed (#298 [B1])
                enc_exit(),
            ],
        );
        let vs_clip = build_stream(
            MaxwellHeader::synthetic_vertex(&[(0, 0xF)], 0xF, &[]),
            &[
                enc_ald(0, 0x80, 3),
                enc_ast(0, 0x70, 3),
                enc_mov32i(5, (-1.0_f32).to_bits()),
                enc_ast(5, 0x2C0, 0), // ClipDistance[0] -> rejected fail-closed (#292 [B3])
                enc_exit(),
            ],
        );
        let fs_green = fs_solid_color(0.0, 1.0, 0.0, 1.0);
        let layout = pos_only_layout();
        let verts = fullscreen_triangle_verts();
        let base_desc = Maxwell3dDrawDesc {
            vs_bytecode: &vs_layer,
            gs_bytecode: None,
            fs_bytecode: &fs_green,
            topology: Maxwell3dTopology::TriangleList,
            vertex_layout: &layout,
            vertex_buffers: &[(0, &verts)],
            cbufs: &[],
            viewport: Maxwell3dViewport::full_target(2, 2).unwrap(),
            scissor: Maxwell3dScissor::full_target(2, 2),
            depth_state: DepthState::default(),
            stencil_state: StencilState::default(),
            blend_state: BlendState::default(),
            rasterizer_state: RasterizerState::default(),
        };
        session.clear_target(Some([0.0; 4]), None).unwrap();
        for (label, vs) in [("Layer", &vs_layer), ("ViewportIndex", &vs_viewport)] {
            let desc = Maxwell3dDrawDesc {
                vs_bytecode: vs,
                ..base_desc
            };
            let err = session.draw_arrays(&desc, 3, 0).unwrap_err();
            assert!(
                matches!(
                    err,
                    VkBackendError::Shader(viberden_shader::ShaderError::UnsupportedFeature { .. })
                ),
                "expected UnsupportedFeature fail-closed for VS {label}, got {err:?}"
            );
        }
        // Wave 25 Delta-1 (#303 [B1]):
        // 1. user_clip_enable == 0: VS writes to ClipDistance[0] (-1.0) are discarded -> draws green.
        let clip_desc = Maxwell3dDrawDesc {
            vs_bytecode: &vs_clip,
            ..base_desc
        };
        session.draw_arrays(&clip_desc, 3, 0).unwrap();
        let rgba = session.readback_rgba().unwrap();
        for px in rgba.as_chunks::<4>().0 {
            assert_eq!(px, &[0, 255, 0, 255]);
        }
        // 2. user_clip_enable == 0x01 on real RX 9070 XT: hardware clips the triangle -> clear color.
        session.clear_target(Some([0.0; 4]), None).unwrap();
        let clip_on_desc = Maxwell3dDrawDesc {
            vs_bytecode: &vs_clip,
            rasterizer_state: RasterizerState {
                user_clip_enable: 0x01,
                ..RasterizerState::default()
            },
            ..base_desc
        };
        session.draw_arrays(&clip_on_desc, 3, 0).unwrap();
        let rgba_clipped = session.readback_rgba().unwrap();
        for px in rgba_clipped.as_chunks::<4>().0 {
            assert_eq!(px, &[0, 0, 0, 0]);
        }
        // 3. When supports_shader_clip_distance is true -> Ok; when false -> fail closed.
        let clip_enabled_cfg = viberden_shader::TranslateConfig {
            device_caps: caps,
            user_clip_enable: 0x01,
            ..viberden_shader::TranslateConfig::default()
        };
        assert!(viberden_shader::translate_maxwell_to_spirv(&vs_clip, &clip_enabled_cfg).is_ok());
        let mut caps_no_clip = caps;
        caps_no_clip.supports_shader_clip_distance = false;
        let clip_disabled_caps_cfg = viberden_shader::TranslateConfig {
            device_caps: caps_no_clip,
            user_clip_enable: 0x01,
            ..viberden_shader::TranslateConfig::default()
        };
        assert!(matches!(
            viberden_shader::translate_maxwell_to_spirv(&vs_clip, &clip_disabled_caps_cfg),
            Err(viberden_shader::ShaderError::UnsupportedFeature { .. })
        ));
        assert_eq!(session.finish().unwrap().error_count, 0);
    }

    #[test]
    fn w25_delta1_pipeline_key_vs_cache_key_tracks_user_clip_enable() {
        let mut lim = test_device_limits();
        lim.shader_clip_distance = true;
        let tcfg = viberden_shader::TranslateConfig {
            device_caps: lim.to_shader_device_caps(),
            ..viberden_shader::TranslateConfig::default()
        };
        let vs = build_stream(
            MaxwellHeader::synthetic_vertex(&[(0, 0xF)], 0xF, &[]),
            &[enc_ald(0, 0x80, 3), enc_ast(0, 0x70, 3), enc_exit()],
        );
        let fs = fs_solid_color(0.0, 1.0, 0.0, 1.0);
        let layout = pos_only_layout();
        let make_key = |mask: u8| {
            super::compute_pipeline_key(
                &vs,
                &fs,
                &[MaxwellRtFormat::A8B8G8R8Unorm],
                MaxwellDepthFormat::D32SfloatS8Uint,
                Maxwell3dTopology::TriangleList,
                &layout,
                DepthState::default(),
                StencilState::default(),
                &[BlendState::default()],
                RasterizerState {
                    user_clip_enable: mask,
                    ..RasterizerState::default()
                },
                &lim,
                &tcfg,
            )
            .unwrap()
        };
        let k0 = make_key(0x00);
        let k1 = make_key(0x01);
        let k5 = make_key(0x05);
        assert_ne!(k0.vs_cache_key, k1.vs_cache_key);
        assert_ne!(k1.vs_cache_key, k5.vs_cache_key);
    }

    #[test]
    fn w24_delta1_b1_subgroup_caps_propagation_and_validation() {
        use super::validate_spirv_subgroup_caps;

        // 1. Real subgroup_size propagates into ShaderDeviceCaps (Wave64 vs Wave32), and
        //    effective_device_subgroup_size takes max(subgroup_size, max_subgroup_size) (#298 [B2]).
        assert_eq!(
            Maxwell3dDeviceLimits::effective_device_subgroup_size(32, 64),
            64
        );
        assert_eq!(
            Maxwell3dDeviceLimits::effective_device_subgroup_size(64, 32),
            64
        );
        assert_eq!(
            Maxwell3dDeviceLimits::effective_device_subgroup_size(32, 0),
            32
        );
        assert_eq!(
            Maxwell3dDeviceLimits::effective_device_subgroup_size(32, 32),
            32
        );
        let mut lim = test_device_limits();
        assert_eq!(lim.to_shader_device_caps().subgroup_size, 32);
        let raw_lim = Maxwell3dDeviceLimits::from_vk_limits(
            &vk::PhysicalDeviceLimits::default(),
            false,
            false,
            false,
            super::DepthFormatSupport {
                d24_unorm_s8: false,
                d32_sfloat_s8: true,
            },
            0,
        );
        assert!(raw_lim.subgroup_supported_operations.is_empty());
        assert!(raw_lim.subgroup_supported_stages.is_empty());
        lim.subgroup_size = 64;
        assert_eq!(lim.to_shader_device_caps().subgroup_size, 64);

        let all_ops = vk::SubgroupFeatureFlags::BASIC
            | vk::SubgroupFeatureFlags::VOTE
            | vk::SubgroupFeatureFlags::ARITHMETIC
            | vk::SubgroupFeatureFlags::BALLOT
            | vk::SubgroupFeatureFlags::SHUFFLE
            | vk::SubgroupFeatureFlags::SHUFFLE_RELATIVE
            | vk::SubgroupFeatureFlags::CLUSTERED
            | vk::SubgroupFeatureFlags::QUAD;
        let all_stages = vk::ShaderStageFlags::VERTEX
            | vk::ShaderStageFlags::FRAGMENT
            | vk::ShaderStageFlags::COMPUTE;
        let make_cap_spv = |caps: &[u32]| -> Vec<u32> {
            // Include leading `OpCapability Shader` so instruction word-count stepping (`>> 16`)
            // is exercised before reaching the subgroup capability word(s).
            let mut words = vec![0x0723_0203, 0x0001_0300, 0, 1, 0, (2 << 16) | 0x0011, 1];
            for &cap in caps {
                words.push((2u32 << 16) | 0x0011_u32);
                words.push(cap);
            }
            words
        };

        // 2. Shader without subgroup capabilities passes even with empty ops/stages/size 16.
        let no_sg = make_cap_spv(&[1]); // Shader capability only
        assert!(
            validate_spirv_subgroup_caps(
                &no_sg,
                ShaderStage::Compute,
                16,
                16,
                vk::SubgroupFeatureFlags::empty(),
                vk::ShaderStageFlags::empty(),
            )
            .is_ok()
        );

        // 3. Invalid subgroup_size (< 32 or non-power-of-two) fails closed.
        let sg_basic = make_cap_spv(&[61]);
        assert!(
            validate_spirv_subgroup_caps(
                &sg_basic,
                ShaderStage::Compute,
                16,
                16,
                all_ops,
                all_stages
            )
            .is_err()
        );
        assert!(
            validate_spirv_subgroup_caps(
                &sg_basic,
                ShaderStage::Compute,
                32,
                48,
                all_ops,
                all_stages
            )
            .is_err()
        );
        assert!(
            validate_spirv_subgroup_caps(
                &sg_basic,
                ShaderStage::Compute,
                32,
                64,
                all_ops,
                all_stages
            )
            .is_ok()
        );

        // 4. Missing stage flag fails closed for Vertex, Fragment, Compute, and unsupported stage.
        for (stage, flag) in [
            (ShaderStage::Vertex, vk::ShaderStageFlags::VERTEX),
            (ShaderStage::Fragment, vk::ShaderStageFlags::FRAGMENT),
            (ShaderStage::Compute, vk::ShaderStageFlags::COMPUTE),
        ] {
            assert!(
                validate_spirv_subgroup_caps(&sg_basic, stage, 32, 32, all_ops, all_stages & !flag)
                    .is_err()
            );
            assert!(validate_spirv_subgroup_caps(&sg_basic, stage, 32, 32, all_ops, flag).is_ok());
        }
        assert!(
            validate_spirv_subgroup_caps(&sg_basic, ShaderStage::Mesh, 32, 32, all_ops, all_stages)
                .is_err()
        );

        // 5. Missing any required subgroup operation flag fails closed individually.
        for (cap, flag) in [
            (61u32, vk::SubgroupFeatureFlags::BASIC),
            (62, vk::SubgroupFeatureFlags::VOTE),
            (63, vk::SubgroupFeatureFlags::ARITHMETIC),
            (64, vk::SubgroupFeatureFlags::BALLOT),
            (65, vk::SubgroupFeatureFlags::SHUFFLE),
            (66, vk::SubgroupFeatureFlags::SHUFFLE_RELATIVE),
            (67, vk::SubgroupFeatureFlags::CLUSTERED),
            (68, vk::SubgroupFeatureFlags::QUAD),
        ] {
            let spv = make_cap_spv(&[cap]);
            assert!(
                validate_spirv_subgroup_caps(
                    &spv,
                    ShaderStage::Compute,
                    32,
                    64,
                    all_ops & !flag,
                    all_stages,
                )
                .is_err(),
                "cap {cap} must fail without {flag:?}"
            );
            assert!(
                validate_spirv_subgroup_caps(&spv, ShaderStage::Compute, 32, 64, flag, all_stages)
                    .is_ok(),
                "cap {cap} must pass with {flag:?}"
            );
        }
    }

    #[test]
    fn w26a1_min_subgroup_size_validation_enforces_ge_32() {
        use super::validate_spirv_subgroup_caps;

        assert_eq!(
            Maxwell3dDeviceLimits::effective_min_subgroup_size(32, 16),
            16
        );
        assert_eq!(
            Maxwell3dDeviceLimits::effective_min_subgroup_size(32, 0),
            32
        );
        assert_eq!(
            Maxwell3dDeviceLimits::effective_min_subgroup_size(64, 32),
            32
        );

        let all_ops = vk::SubgroupFeatureFlags::BASIC;
        let all_stages = vk::ShaderStageFlags::COMPUTE;
        let sg_basic = vec![
            0x0723_0203,
            0x0001_0300,
            0,
            1,
            0,
            (2 << 16) | 0x0011,
            1,
            (2 << 16) | 0x0011,
            61,
        ];
        // min=16, max=32 must fail closed even though max >= 32 (#300 [D], #301 [D1]).
        assert!(
            validate_spirv_subgroup_caps(
                &sg_basic,
                ShaderStage::Compute,
                16,
                32,
                all_ops,
                all_stages
            )
            .is_err()
        );
        // Non-power-of-two min or min > max fails closed.
        assert!(
            validate_spirv_subgroup_caps(
                &sg_basic,
                ShaderStage::Compute,
                48,
                64,
                all_ops,
                all_stages
            )
            .is_err()
        );
        assert!(
            validate_spirv_subgroup_caps(
                &sg_basic,
                ShaderStage::Compute,
                64,
                32,
                all_ops,
                all_stages
            )
            .is_err()
        );
        assert!(
            validate_spirv_subgroup_caps(
                &sg_basic,
                ShaderStage::Compute,
                32,
                64,
                all_ops,
                all_stages
            )
            .is_ok()
        );
    }

    #[test]
    fn w25a_msaa_sample_count_limits_and_zeta_scale_guards() {
        use crate::Maxwell3dSampleCount;
        use crate::maxwell_3d_sink::classify_zeta_msaa_scale;

        assert_eq!(
            Maxwell3dSampleCount::S1.to_vk(),
            vk::SampleCountFlags::TYPE_1
        );
        assert_eq!(
            Maxwell3dSampleCount::S2.to_vk(),
            vk::SampleCountFlags::TYPE_2
        );
        assert_eq!(
            Maxwell3dSampleCount::S4.to_vk(),
            vk::SampleCountFlags::TYPE_4
        );
        assert_eq!(
            Maxwell3dSampleCount::S8.to_vk(),
            vk::SampleCountFlags::TYPE_8
        );
        assert_eq!(Maxwell3dSampleCount::S1.count(), 1);
        assert_eq!(Maxwell3dSampleCount::S2.count(), 2);
        assert_eq!(Maxwell3dSampleCount::S4.count(), 4);
        assert_eq!(Maxwell3dSampleCount::S8.count(), 8);
        assert!(!Maxwell3dSampleCount::S1.is_multisampled());
        assert!(Maxwell3dSampleCount::S2.is_multisampled());
        assert!(Maxwell3dSampleCount::S4.is_multisampled());
        assert!(Maxwell3dSampleCount::S8.is_multisampled());
        assert_eq!(Maxwell3dSampleCount::S1.scale_factors(), (1, 1));
        assert_eq!(Maxwell3dSampleCount::S2.scale_factors(), (2, 1));
        assert_eq!(Maxwell3dSampleCount::S4.scale_factors(), (2, 2));
        assert_eq!(Maxwell3dSampleCount::S8.scale_factors(), (4, 2));

        let lim = Maxwell3dDeviceLimits {
            framebuffer_color_sample_counts: 0x05,   // 1x | 4x
            framebuffer_depth_sample_counts: 0x05,   // 1x | 4x
            framebuffer_stencil_sample_counts: 0x01, // 1x only
            ..test_device_limits()
        };
        assert!(lim.supports_sample_count(Maxwell3dSampleCount::S1, true));
        assert!(lim.supports_sample_count(Maxwell3dSampleCount::S4, false));
        assert!(!lim.supports_sample_count(Maxwell3dSampleCount::S4, true));
        assert!(!lim.supports_sample_count(Maxwell3dSampleCount::S2, false));
        let lim_no_depth = Maxwell3dDeviceLimits {
            framebuffer_depth_sample_counts: 0x01,
            framebuffer_stencil_sample_counts: 0x05,
            ..lim
        };
        assert!(!lim_no_depth.supports_sample_count(Maxwell3dSampleCount::S4, true));

        assert_eq!(
            classify_zeta_msaa_scale(16, 16, 16, 16),
            Some(Maxwell3dSampleCount::S1)
        );
        assert_eq!(
            classify_zeta_msaa_scale(32, 16, 16, 16),
            Some(Maxwell3dSampleCount::S2)
        );
        assert_eq!(
            classify_zeta_msaa_scale(32, 32, 16, 16),
            Some(Maxwell3dSampleCount::S4)
        );
        assert_eq!(
            classify_zeta_msaa_scale(64, 32, 16, 16),
            Some(Maxwell3dSampleCount::S8)
        );
        assert_eq!(classify_zeta_msaa_scale(24, 16, 16, 16), None);
        assert_eq!(classify_zeta_msaa_scale(16, 32, 16, 16), None);
    }

    #[test]
    fn rtx_w25a_msaa_4x_draw_and_resolve() {
        use crate::Maxwell3dSampleCount;

        let ctx = VkHeadlessContext::new(&VkHeadlessConfig {
            require_validation: true,
            extra_instance_extensions: Vec::new(),
            extra_device_extensions: Vec::new(),
            device_name_filter: None,
        })
        .unwrap();
        // Per-format MSAA check skips 1x and rejects unsupported format for 4x ([B3]).
        assert!(
            crate::maxwell_3d_state::verify_msaa_image_format_sample_count(
                &ctx,
                vk::Format::UNDEFINED,
                vk::ImageUsageFlags::COLOR_ATTACHMENT,
                Maxwell3dSampleCount::S1,
            )
            .is_ok()
        );
        assert!(
            crate::maxwell_3d_state::verify_msaa_image_format_sample_count(
                &ctx,
                vk::Format::UNDEFINED,
                vk::ImageUsageFlags::COLOR_ATTACHMENT,
                Maxwell3dSampleCount::S4,
            )
            .is_err()
        );
        let policies = PolicySet::resolve(&[], None).effective;
        let cfg = Maxwell3dSessionConfig::from_policy_set(8, 8, PixelFormat::Rgba8Unorm, &policies)
            .with_sample_count(Maxwell3dSampleCount::S4);
        let mut session = Maxwell3dVkSession::new(ctx, &cfg).unwrap();
        assert_eq!(session.sample_count(), Maxwell3dSampleCount::S4);

        // Direct buffer-to-MSAA transfers fail closed per Vulkan VUID.
        assert_eq!(
            session.upload_color_target_raw(&[0u8; 8 * 8 * 4]),
            Err(VkBackendError::UnsupportedPacket(
                "msaa_direct_transfer_unsupported"
            ))
        );
        assert_eq!(
            session.upload_depth_target_f32(&[0u8; 8 * 8 * 4]),
            Err(VkBackendError::UnsupportedPacket(
                "msaa_direct_transfer_unsupported"
            ))
        );
        assert_eq!(
            session.upload_stencil_target_u8(&[0u8; 8 * 8]),
            Err(VkBackendError::UnsupportedPacket(
                "msaa_direct_transfer_unsupported"
            ))
        );
        assert_eq!(
            session.readback_depth_f32(),
            Err(VkBackendError::UnsupportedPacket(
                "msaa_direct_transfer_unsupported"
            ))
        );
        assert_eq!(
            session.readback_stencil_u8(),
            Err(VkBackendError::UnsupportedPacket(
                "msaa_direct_transfer_unsupported"
            ))
        );

        // Draw a diagonal half-screen white triangle onto a black 8x8 4x MSAA target:
        // (-1, -1) -> (1, 1) diagonal bisects every diagonal pixel (x == y) with partial coverage.
        let vs = vs_passthrough_pos();
        let fs = fs_solid_color(1.0, 1.0, 1.0, 1.0);
        let layout = pos_only_layout();
        let verts: Vec<u8> = [
            -1.0_f32, -1.0, 0.0, 1.0, // top-left
            1.0, 1.0, 0.0, 1.0, // bottom-right
            -1.0, 1.0, 0.0, 1.0, // bottom-left
        ]
        .iter()
        .flat_map(|f| f.to_le_bytes())
        .collect();
        let desc = Maxwell3dDrawDesc {
            vs_bytecode: &vs,
            gs_bytecode: None,
            fs_bytecode: &fs,
            topology: Maxwell3dTopology::TriangleList,
            vertex_layout: &layout,
            vertex_buffers: &[(0, &verts)],
            cbufs: &[],
            viewport: Maxwell3dViewport::full_target(8, 8).unwrap(),
            scissor: Maxwell3dScissor::full_target(8, 8),
            depth_state: DepthState::default(),
            stencil_state: StencilState::default(),
            blend_state: BlendState::default(),
            rasterizer_state: RasterizerState::default(),
        };
        session
            .clear_target(Some([0.0, 0.0, 0.0, 1.0]), None)
            .unwrap();
        session.draw_arrays(&desc, 3, 0).unwrap();

        let rgba = session.readback_rgba().unwrap();
        // Fully covered interior pixel (1, 6) = pure white; uncovered pixel (6, 1) = pure black.
        assert_eq!(pixel_at(&rgba, 8, 1, 6), [255, 255, 255, 255]);
        assert_eq!(pixel_at(&rgba, 8, 6, 1), [0, 0, 0, 255]);
        // Diagonal edge pixel (4, 4) has partial 4x MSAA coverage -> intermediate resolved value!
        let diag = pixel_at(&rgba, 8, 4, 4);
        assert!(
            diag[0] > 0 && diag[0] < 255,
            "expected anti-aliased intermediate MSAA value on diagonal (4, 4), got {diag:?}"
        );
        assert_eq!(diag[0], diag[1]);
        assert_eq!(diag[1], diag[2]);
        assert_eq!(session.finish().unwrap().error_count, 0);
    }

    #[test]
    fn w25a_geometry_shader_topology_key_and_feature_gate() {
        use super::compute_pipeline_key_with_depth_policy;
        use crate::Maxwell3dSampleCount;
        use viberden_policy::DepthD24EarlyZMode;
        use viberden_shader::{GeometryInputTopology, GeometryOutputTopology, TranslateConfig};

        assert_eq!(
            Maxwell3dTopology::PointList.to_geometry_input_topology(),
            GeometryInputTopology::Points
        );
        assert_eq!(
            Maxwell3dTopology::LineList.to_geometry_input_topology(),
            GeometryInputTopology::Lines
        );
        assert_eq!(
            Maxwell3dTopology::LineStrip.to_geometry_input_topology(),
            GeometryInputTopology::Lines
        );
        assert_eq!(
            Maxwell3dTopology::TriangleList.to_geometry_input_topology(),
            GeometryInputTopology::Triangles
        );
        assert_eq!(
            Maxwell3dTopology::TriangleStrip.to_geometry_input_topology(),
            GeometryInputTopology::Triangles
        );

        let vs = vs_passthrough_pos();
        let fs = fs_solid_color(0.0, 1.0, 1.0, 1.0);
        let gs = build_stream(
            MaxwellHeader::synthetic_geometry(GeometryOutputTopology::TriangleStrip, 3, 1, 0xF),
            &[enc_exit()],
        );
        let layout = pos_only_layout();
        let cfg = TranslateConfig::default();

        // Fail closed when device_limits.geometry_shader == false.
        let lim_no_gs = Maxwell3dDeviceLimits {
            geometry_shader: false,
            ..test_device_limits()
        };
        assert!(matches!(
            compute_pipeline_key_with_depth_policy(
                &vs,
                None,
                None,
                Some(&gs),
                &fs,
                &[MaxwellRtFormat::A8B8G8R8Unorm],
                MaxwellDepthFormat::D32SfloatS8Uint,
                Maxwell3dTopology::PointList,
                &layout,
                DepthState::default(),
                StencilState::default(),
                &[BlendState::default()],
                RasterizerState::default(),
                &lim_no_gs,
                &cfg,
                DepthD24EarlyZMode::EarlyZPreserved,
                Maxwell3dSampleCount::S1,
            ),
            Err(VkBackendError::MissingBaselineFeature(_))
        ));

        // Pipeline key distinguishes None vs Some(gs) and PointList vs TriangleList input topology.
        let lim_gs = test_device_limits();
        let k_none = compute_pipeline_key_with_depth_policy(
            &vs,
            None,
            None,
            None,
            &fs,
            &[MaxwellRtFormat::A8B8G8R8Unorm],
            MaxwellDepthFormat::D32SfloatS8Uint,
            Maxwell3dTopology::PointList,
            &layout,
            DepthState::default(),
            StencilState::default(),
            &[BlendState::default()],
            RasterizerState::default(),
            &lim_gs,
            &cfg,
            DepthD24EarlyZMode::EarlyZPreserved,
            Maxwell3dSampleCount::S1,
        )
        .unwrap();
        let k_pts = compute_pipeline_key_with_depth_policy(
            &vs,
            None,
            None,
            Some(&gs),
            &fs,
            &[MaxwellRtFormat::A8B8G8R8Unorm],
            MaxwellDepthFormat::D32SfloatS8Uint,
            Maxwell3dTopology::PointList,
            &layout,
            DepthState::default(),
            StencilState::default(),
            &[BlendState::default()],
            RasterizerState::default(),
            &lim_gs,
            &cfg,
            DepthD24EarlyZMode::EarlyZPreserved,
            Maxwell3dSampleCount::S1,
        )
        .unwrap();
        let k_tris = compute_pipeline_key_with_depth_policy(
            &vs,
            None,
            None,
            Some(&gs),
            &fs,
            &[MaxwellRtFormat::A8B8G8R8Unorm],
            MaxwellDepthFormat::D32SfloatS8Uint,
            Maxwell3dTopology::TriangleList,
            &layout,
            DepthState::default(),
            StencilState::default(),
            &[BlendState::default()],
            RasterizerState::default(),
            &lim_gs,
            &cfg,
            DepthD24EarlyZMode::EarlyZPreserved,
            Maxwell3dSampleCount::S1,
        )
        .unwrap();
        assert!(k_none.gs_cache_key.is_none());
        assert!(k_pts.gs_cache_key.is_some());
        assert_ne!(k_pts.gs_cache_key, k_tris.gs_cache_key);
    }

    #[test]
    fn w25a_b1_geometry_stage_cbuf_texture_and_barrier() {
        let lim_gs = test_device_limits();
        assert!(super::validate_and_index_cbufs(&[(ShaderStage::Geometry, 0, &[0u8; 16])]).is_ok());
        let tex2d = Maxwell3dTexture2dUpload {
            width: 1,
            height: 1,
            format: PixelFormat::Rgba8Unorm,
            pixels: &[0u8; 4],
            sampler: Maxwell3dSamplerConfig::default(),
        };
        assert!(
            crate::maxwell_3d_state::validate_texture_2d_upload(
                ShaderStage::Geometry,
                0,
                &tex2d,
                4096,
            )
            .is_ok()
        );
        let tex_up = Maxwell3dTextureUpload {
            vk_format: vk::Format::R8G8B8A8_UNORM,
            is_bc: false,
            aspect: vk::ImageAspectFlags::COLOR,
            target: viberden_shader::TexTarget::Color2D,
            width: 1,
            height: 1,
            depth: 1,
            array_layers: 1,
            mip_levels: 1,
            swizzle: [vk::ComponentSwizzle::IDENTITY; 4],
            mip_regions: vec![crate::maxwell_3d_state::Maxwell3dMipCopyRegion {
                mip_level: 0,
                width: 1,
                height: 1,
                depth: 1,
                buffer_offset: 0,
                buffer_row_length: 0,
                buffer_image_height: 0,
            }],
            data: &[0u8; 4],
            sampler: Maxwell3dSamplerConfig::default(),
        };
        assert!(
            Maxwell3dVkSession::validate_texture_upload(
                ShaderStage::Geometry,
                0,
                &tex_up,
                &lim_gs,
            )
            .is_ok()
        );
        assert!(
            Maxwell3dVkSession::validate_texture_upload(ShaderStage::Compute, 0, &tex_up, &lim_gs,)
                .is_err()
        );
        assert_eq!(
            crate::maxwell_3d_state::image_barrier_range_sync(
                vk::ImageLayout::UNDEFINED,
                vk::ImageLayout::TRANSFER_DST_OPTIMAL,
            )
            .2,
            vk::PipelineStageFlags::TRANSFER
        );
        assert_eq!(
            crate::maxwell_3d_state::image_barrier_range_sync(
                vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
            )
            .2,
            vk::PipelineStageFlags::ALL_GRAPHICS
        );
    }

    #[test]
    fn rtx_w25a_geometry_shader_triangle_strip() {
        // Live RX 9070 XT draw: VS passes a single point vertex; GS expands it via 3x OUT.EMIT +
        // OUT.CUT into a fullscreen TriangleStrip; FS outputs cyan [0, 255, 255, 255] with 0 VL errors.
        use viberden_shader::GeometryOutputTopology;

        let mut session = w22c_open_2x2_rgba_session();
        let vs = vs_passthrough_pos();
        let fs = fs_solid_color(0.0, 1.0, 1.0, 1.0);
        let enc_out = |emit: bool, cut: bool| -> u64 {
            (0xF6E0u64 << 48)
                | (u64::from(cut) << 40)
                | (u64::from(emit) << 39)
                | PRED_PT
                | (255u64 << 8)
                | 255
        };
        let gs = build_stream(
            MaxwellHeader::synthetic_geometry(GeometryOutputTopology::TriangleStrip, 3, 1, 0xF),
            &[
                // Vertex 0: (-1.0, -1.0, 0.0, 1.0)
                enc_mov32i(0, (-1.0_f32).to_bits()),
                enc_mov32i(1, (-1.0_f32).to_bits()),
                enc_mov32i(2, 0.0_f32.to_bits()),
                enc_mov32i(3, 1.0_f32.to_bits()),
                enc_ast(0, 0x70, 3),
                enc_out(true, false),
                // Vertex 1: (3.0, -1.0, 0.0, 1.0)
                enc_mov32i(0, 3.0_f32.to_bits()),
                enc_mov32i(1, (-1.0_f32).to_bits()),
                enc_ast(0, 0x70, 3),
                enc_out(true, false),
                // Vertex 2: (-1.0, 3.0, 0.0, 1.0) + EMIT + CUT
                enc_mov32i(0, (-1.0_f32).to_bits()),
                enc_mov32i(1, 3.0_f32.to_bits()),
                enc_ast(0, 0x70, 3),
                enc_out(true, true),
                enc_exit(),
            ],
        );
        let layout = pos_only_layout();
        // Single point vertex at origin; GS expands it into a fullscreen triangle.
        let one_pt: Vec<u8> = [0.0_f32, 0.0, 0.0, 1.0]
            .iter()
            .flat_map(|f| f.to_le_bytes())
            .collect();
        let desc = Maxwell3dDrawDesc {
            vs_bytecode: &vs,
            gs_bytecode: Some(&gs),
            fs_bytecode: &fs,
            topology: Maxwell3dTopology::PointList,
            vertex_layout: &layout,
            vertex_buffers: &[(0, &one_pt)],
            cbufs: &[],
            viewport: Maxwell3dViewport::full_target(2, 2).unwrap(),
            scissor: Maxwell3dScissor::full_target(2, 2),
            depth_state: DepthState::default(),
            stencil_state: StencilState::default(),
            blend_state: BlendState::default(),
            rasterizer_state: RasterizerState::default(),
        };
        session.clear_target(Some([0.0; 4]), None).unwrap();
        session.draw_arrays(&desc, 1, 0).unwrap();

        let rgba = session.readback_rgba().unwrap();
        for y in 0..2 {
            for x in 0..2 {
                assert_eq!(pixel_at(&rgba, 2, x, y), [0, 255, 255, 255]);
            }
        }
        assert_eq!(session.finish().unwrap().error_count, 0);

        // Also exercise PipelineCompilePool async worker_loop with gs_bytecode = Some(...).
        let ctx_async = VkHeadlessContext::new(&VkHeadlessConfig {
            require_validation: true,
            extra_instance_extensions: Vec::new(),
            extra_device_extensions: Vec::new(),
            device_name_filter: None,
        })
        .unwrap();
        let policies = PolicySet::resolve(&[], None).effective;
        let mut cfg_async =
            Maxwell3dSessionConfig::from_policy_set(2, 2, PixelFormat::Rgba8Unorm, &policies);
        cfg_async.async_compile = AsyncPipelineCompileMode::Graphics;
        let mut async_session = Maxwell3dVkSession::new(ctx_async, &cfg_async).unwrap();
        async_session
            .prefetch_pipeline(PipelineCompileRequest {
                vs_bytecode: vs.clone(),
                gs_bytecode: Some(gs.clone()),
                fs_bytecode: fs.clone(),
                target_format: MaxwellRtFormat::A8B8G8R8Unorm,
                depth_format: MaxwellDepthFormat::D32SfloatS8Uint,
                topology: Maxwell3dTopology::PointList,
                vertex_layout: layout.clone(),
                depth_state: DepthState::default(),
                stencil_state: StencilState::default(),
                blend_state: BlendState::default(),
                rasterizer_state: RasterizerState::default(),
            })
            .unwrap();
        async_session.clear_target(Some([0.0; 4]), None).unwrap();
        async_session.draw_arrays(&desc, 1, 0).unwrap();
        assert_eq!(async_session.finish().unwrap().error_count, 0);
    }

    #[test]
    fn w26a1_pipeline_cache_disk_roundtrip_and_corruption_fail_closed() {
        use super::{
            PipelineCacheIdentity, decode_pipeline_cache_blob, encode_pipeline_cache_blob,
            load_pipeline_cache_from_disk, save_pipeline_cache_to_disk,
        };

        let id = PipelineCacheIdentity {
            vendor_id: 0x1002,
            device_id: 0x7550,
            pipeline_cache_uuid: [0xA5; 16],
        };
        let payload = b"vk-driver-cache-blob-v1";
        let encoded = encode_pipeline_cache_blob(&id, payload);
        assert_eq!(decode_pipeline_cache_blob(&id, &encoded), Ok(&payload[..]));

        // Truncated header, bad magic, wrong vendor/device/UUID, length mismatch, checksum mismatch.
        assert_eq!(
            decode_pipeline_cache_blob(&id, &encoded[..16]),
            Err("pipeline_cache_truncated_header")
        );
        let mut bad_magic = encoded.clone();
        bad_magic[0] ^= 0xFF;
        assert_eq!(
            decode_pipeline_cache_blob(&id, &bad_magic),
            Err("pipeline_cache_bad_magic")
        );
        let other_vendor = PipelineCacheIdentity {
            vendor_id: 0x10DE,
            ..id
        };
        assert_eq!(
            decode_pipeline_cache_blob(&other_vendor, &encoded),
            Err("pipeline_cache_device_identity_mismatch")
        );
        let mut bad_len = encoded.clone();
        bad_len.push(0x99);
        assert_eq!(
            decode_pipeline_cache_blob(&id, &bad_len),
            Err("pipeline_cache_length_mismatch")
        );
        let mut bad_crc = encoded.clone();
        *bad_crc.last_mut().unwrap() ^= 0x01;
        assert_eq!(
            decode_pipeline_cache_blob(&id, &bad_crc),
            Err("pipeline_cache_checksum_mismatch")
        );

        // Disk save/load roundtrip (including nested dir creation) + absent file + dir read error
        // + corrupted file + per-field device identity mismatches fail-closed with diagnostic.
        let mut bad_vendor = id;
        bad_vendor.vendor_id ^= 1;
        assert_eq!(
            decode_pipeline_cache_blob(&bad_vendor, &encoded),
            Err("pipeline_cache_device_identity_mismatch")
        );
        let mut bad_dev = id;
        bad_dev.device_id ^= 1;
        assert_eq!(
            decode_pipeline_cache_blob(&bad_dev, &encoded),
            Err("pipeline_cache_device_identity_mismatch")
        );
        let mut bad_uuid = id;
        bad_uuid.pipeline_cache_uuid[0] ^= 0xFF;
        assert_eq!(
            decode_pipeline_cache_blob(&bad_uuid, &encoded),
            Err("pipeline_cache_device_identity_mismatch")
        );

        let dir =
            std::env::temp_dir().join(format!("viberden-w26a1-pcache-dir-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let path = dir.join("nested").join("cache.vbpca");
        assert_eq!(load_pipeline_cache_from_disk(&path, &id), (None, None));

        save_pipeline_cache_to_disk(&path, &id, payload).unwrap();
        let (loaded, diag) = load_pipeline_cache_from_disk(&path, &id);
        assert_eq!(loaded.as_deref(), Some(&payload[..]));
        assert!(diag.is_none());

        // Non-NotFound IO error (reading a directory) returns diagnostic, NOT silent (None, None).
        let (loaded_dir, diag_dir) = load_pipeline_cache_from_disk(&dir, &id);
        assert!(loaded_dir.is_none());
        assert!(
            diag_dir
                .as_deref()
                .is_some_and(|s| s.contains("read error"))
        );

        std::fs::write(&path, &bad_crc).unwrap();
        let (loaded_bad, diag_bad) = load_pipeline_cache_from_disk(&path, &id);
        assert!(loaded_bad.is_none());
        assert!(
            diag_bad
                .as_deref()
                .is_some_and(|s| s.contains("pipeline_cache_checksum_mismatch"))
        );

        // Bounded read cap (#322 [B2]): exact limit passes; limit + 1 fails closed before full alloc.
        let exact_payload = vec![0x5Au8; 64];
        save_pipeline_cache_to_disk(&path, &id, &exact_payload).unwrap();
        let (ok_lim, ok_diag) = super::load_pipeline_cache_from_disk_with_limit(&path, &id, 64);
        assert_eq!(ok_lim.as_deref(), Some(exact_payload.as_slice()));
        assert!(ok_diag.is_none());
        let over_payload = vec![0x5Au8; 65];
        // save_pipeline_cache_to_disk_with_limit rejects oversize blobs before writing (#322 [D1]).
        assert!(
            super::save_pipeline_cache_to_disk_with_limit(&path, &id, &exact_payload, 64).is_ok()
        );
        assert!(
            super::save_pipeline_cache_to_disk_with_limit(&path, &id, &over_payload, 64).is_err()
        );
        save_pipeline_cache_to_disk(&path, &id, &over_payload).unwrap();
        let (over_lim, over_diag) = super::load_pipeline_cache_from_disk_with_limit(&path, &id, 64);
        assert!(over_lim.is_none());
        assert!(
            over_diag
                .as_deref()
                .is_some_and(|s| s.contains("pipeline_cache_exceeds_max_size"))
        );
        // Header payload_len > MAX_PIPELINE_CACHE_BYTES is rejected; exact cap reaches length check.
        assert_eq!(super::MAX_PIPELINE_CACHE_BYTES, 64 * 1024 * 1024);
        let mut exact_cap_hdr = encode_pipeline_cache_blob(&id, &[]);
        let cap_len = u64::try_from(super::MAX_PIPELINE_CACHE_BYTES).unwrap();
        exact_cap_hdr[32..40].copy_from_slice(&cap_len.to_le_bytes());
        assert_eq!(
            decode_pipeline_cache_blob(&id, &exact_cap_hdr),
            Err("pipeline_cache_length_mismatch")
        );
        let mut huge_hdr = encode_pipeline_cache_blob(&id, &[]);
        let huge_len = cap_len + 1;
        huge_hdr[32..40].copy_from_slice(&huge_len.to_le_bytes());
        assert_eq!(
            decode_pipeline_cache_blob(&id, &huge_hdr),
            Err("pipeline_cache_exceeds_max_size")
        );

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn w27_d2_pipeline_cache_rejects_reparse_point_or_symlink() {
        use super::{
            PipelineCacheIdentity, is_symlink_or_reparse_point, load_pipeline_cache_from_disk,
            save_pipeline_cache_to_disk,
        };

        let id = PipelineCacheIdentity {
            vendor_id: 0x1002,
            device_id: 0x7550,
            pipeline_cache_uuid: [0x5A; 16],
        };
        let root = std::env::temp_dir().join(format!(
            "viberden-w27-d2-reparse-guard-{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&root);
        let real_dir = root.join("real_target");
        let missing_dir = root.join("missing_target");
        let parent_link = root.join("parent_link");
        let dangling_parent = root.join("dangling_parent");
        let target_link = root.join("target_link");
        std::fs::create_dir_all(&real_dir).unwrap();

        let make_link = |link: &std::path::Path, target: &std::path::Path| -> bool {
            #[cfg(windows)]
            {
                std::process::Command::new("cmd")
                    .args([
                        "/C",
                        "mklink",
                        "/J",
                        &link.to_string_lossy(),
                        &target.to_string_lossy(),
                    ])
                    .status()
                    .is_ok_and(|s| s.success())
            }
            #[cfg(not(windows))]
            {
                std::os::unix::fs::symlink(target, link).is_ok()
            }
        };
        assert!(make_link(&parent_link, &real_dir));
        assert!(make_link(&dangling_parent, &missing_dir));
        assert!(make_link(&target_link, &real_dir));

        assert!(!is_symlink_or_reparse_point(&real_dir).unwrap());
        assert!(is_symlink_or_reparse_point(&parent_link).unwrap());
        assert!(is_symlink_or_reparse_point(&dangling_parent).unwrap());
        assert!(is_symlink_or_reparse_point(&target_link).unwrap());

        // Save/load through a junction/symlink parent MUST fail closed before touching target_dir.
        let via_parent = parent_link.join("maxwell3d.vkcache");
        let err_save_parent = save_pipeline_cache_to_disk(&via_parent, &id, b"blob").unwrap_err();
        assert!(
            format!("{err_save_parent:?}").contains("pipeline_cache_reparse_or_symlink_rejected")
        );
        assert!(!real_dir.join("maxwell3d.vkcache").exists());
        let (loaded_p, diag_p) = load_pipeline_cache_from_disk(&via_parent, &id);
        assert!(loaded_p.is_none());
        assert!(
            diag_p
                .as_deref()
                .is_some_and(|s| s.contains("pipeline_cache_reparse_or_symlink_rejected"))
        );

        // Save/load through a dangling junction/symlink parent MUST fail closed.
        let via_dangling = dangling_parent.join("maxwell3d.vkcache");
        let err_save_dangling =
            save_pipeline_cache_to_disk(&via_dangling, &id, b"blob").unwrap_err();
        assert!(
            format!("{err_save_dangling:?}").contains("pipeline_cache_reparse_or_symlink_rejected")
        );
        let (loaded_d, diag_d) = load_pipeline_cache_from_disk(&via_dangling, &id);
        assert!(loaded_d.is_none());
        assert!(
            diag_d
                .as_deref()
                .is_some_and(|s| s.contains("pipeline_cache_reparse_or_symlink_rejected"))
        );

        // Save/load when the target path itself is a junction/symlink MUST fail closed.
        let err_save_target = save_pipeline_cache_to_disk(&target_link, &id, b"blob").unwrap_err();
        assert!(
            format!("{err_save_target:?}").contains("pipeline_cache_reparse_or_symlink_rejected")
        );
        let (loaded_t, diag_t) = load_pipeline_cache_from_disk(&target_link, &id);
        assert!(loaded_t.is_none());
        assert!(
            diag_t
                .as_deref()
                .is_some_and(|s| s.contains("pipeline_cache_reparse_or_symlink_rejected"))
        );

        // Legitimate path inside real_dir continues to round-trip cleanly.
        let legit = real_dir.join("maxwell3d.vkcache");
        save_pipeline_cache_to_disk(&legit, &id, b"legit-blob").unwrap();
        let (loaded_ok, diag_ok) = load_pipeline_cache_from_disk(&legit, &id);
        assert_eq!(loaded_ok.as_deref(), Some(&b"legit-blob"[..]));
        assert!(diag_ok.is_none());

        // Non-NotFound metadata error (e.g., NUL byte -> InvalidInput) MUST fail closed.
        let bad_nul = std::path::Path::new("invalid\0cache_path");
        assert!(
            super::reject_reparse_or_symlink_entry(bad_nul)
                .unwrap_err()
                .contains("pipeline_cache_metadata_error")
        );

        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn rtx_w26a1_shared_backing_ssbo_aliasing() {
        use super::{
            Maxwell3dSharedSsboGroup, load_pipeline_cache_from_disk, save_pipeline_cache_to_disk,
        };

        let ctx = VkHeadlessContext::new(&VkHeadlessConfig {
            require_validation: true,
            extra_instance_extensions: Vec::new(),
            extra_device_extensions: Vec::new(),
            device_name_filter: None,
        })
        .unwrap();
        let policies = PolicySet::resolve(&[], None).effective;
        let cfg = Maxwell3dSessionConfig::from_policy_set(1, 1, PixelFormat::Rgba8Unorm, &policies);
        let mut session = Maxwell3dVkSession::new(ctx, &cfg).unwrap();

        // FS with TWO RW SSBO bindings (c[0][0..8] and c[0][8..16]) pointing to the SAME shared
        // VkBuffer: writes 0x1234_5678 through SSBO 0, reads it back through SSBO 1, ORs 0x0000_0001
        // (via LOP32I/IADD32I -> 0x1234_5679), and stores back through SSBO 1.
        let enc_ldc64 = |dest: u8, cb: u8, off: u16| -> u64 {
            (0xEF90_u64 << 48)
                | (5u64 << 48)
                | (u64::from(cb & 0x1F) << 36)
                | (u64::from(off) << 20)
                | PRED_PT
                | (0xFFu64 << 8)
                | u64::from(dest)
        };
        let ldg_u32 = |dest: u8, addr: u8, off: u32| -> u64 {
            (0xEED4_u64 << 48)
                | (1u64 << 45)
                | (u64::from(off & 0x00FF_FFFF) << 20)
                | PRED_PT
                | (u64::from(addr) << 8)
                | u64::from(dest)
        };
        let stg_u32 = |addr: u8, val: u8, off: u32| -> u64 {
            (0xEEDC_u64 << 48)
                | (1u64 << 45)
                | (u64::from(off & 0x00FF_FFFF) << 20)
                | PRED_PT
                | (u64::from(addr) << 8)
                | u64::from(val)
        };
        let iadd32i = |dest: u8, src: u8, imm: u32| -> u64 {
            (0x1C00_u64 << 48)
                | (u64::from(imm) << 20)
                | PRED_PT
                | (u64::from(src) << 8)
                | u64::from(dest)
        };

        let vs = vs_passthrough_pos();
        let fs = build_stream(
            MaxwellHeader::synthetic_fragment(&[], 0xF, false),
            &[
                enc_ldc64(2, 0, 0),         // R2..R3 = SSBO 0 ptr
                enc_ldc64(4, 0, 8),         // R4..R5 = SSBO 1 ptr (same shared VkBuffer!)
                enc_mov32i(6, 0x1234_5678), // R6 = 0x1234_5678
                stg_u32(2, 6, 0),           // SSBO0[0] = 0x1234_5678
                ldg_u32(7, 4, 0),           // R7 = SSBO1[0] (reads 0x1234_5678 coherently!)
                iadd32i(7, 7, 1),           // R7 = 0x1234_5679
                stg_u32(4, 7, 4),           // SSBO1[1] = 0x1234_5679
                enc_mov32i(0, 1.0_f32.to_bits()),
                enc_mov32i(1, 0.0_f32.to_bits()),
                enc_mov32i(2, 0.0_f32.to_bits()),
                enc_mov32i(3, 1.0_f32.to_bits()),
                enc_exit(),
            ],
        );

        let layout = Maxwell3dVertexLayout {
            streams: vec![Maxwell3dVertexStreamLayout {
                binding: 0,
                stride: 8,
                input_rate: super::Maxwell3dVertexInputRate::Vertex,
            }],
            attributes: vec![Maxwell3dVertexAttribute {
                location: 0,
                binding: 0,
                format: Maxwell3dVertexFormat::Float2,
                offset: 0,
            }],
        };
        let tri: Vec<u8> = [-1.0_f32, -1.0, 3.0, -1.0, -1.0, 3.0]
            .iter()
            .flat_map(|f| f.to_le_bytes())
            .collect();
        let cb0 = vec![0u8; 32];
        let desc = Maxwell3dDrawDesc {
            vs_bytecode: &vs,
            gs_bytecode: None,
            fs_bytecode: &fs,
            topology: Maxwell3dTopology::TriangleList,
            vertex_layout: &layout,
            vertex_buffers: &[(0, &tri)],
            cbufs: &[(ShaderStage::Fragment, 0, &cb0)],
            viewport: Maxwell3dViewport::full_target(1, 1).unwrap(),
            scissor: Maxwell3dScissor::full_target(1, 1),
            depth_state: DepthState::default(),
            stencil_state: StencilState::default(),
            blend_state: BlendState::default(),
            rasterizer_state: RasterizerState::default(),
        };
        let b0 = viberden_shader::ssbo_descriptor_binding(ShaderStage::Fragment, 0);
        let b1 = viberden_shader::ssbo_descriptor_binding(ShaderStage::Fragment, 1);
        let shared_bytes = vec![0u8; 64];
        let members = [
            (ShaderStage::Fragment, b0, 0u64, 64u64),
            (ShaderStage::Fragment, b1, 0u64, 64u64),
        ];
        let shared_groups = [Maxwell3dSharedSsboGroup {
            readback_binding: b0,
            writable: true,
            bytes: &shared_bytes,
            members: &members,
        }];
        session.clear_target(Some([0.0; 4]), None).unwrap();
        let (ssbo_rb, _) = session
            .draw_arrays_instanced_mrt_with_shared_resources(
                &desc,
                &[],
                &[],
                &shared_groups,
                &[],
                3,
                1,
                0,
                0,
            )
            .unwrap();
        assert_eq!(ssbo_rb.len(), 1);
        assert_eq!(ssbo_rb[0].0, b0);
        let w0 = u32::from_le_bytes(ssbo_rb[0].1[0..4].try_into().unwrap());
        let w1 = u32::from_le_bytes(ssbo_rb[0].1[4..8].try_into().unwrap());
        assert_eq!(w0, 0x1234_5678);
        assert_eq!(w1, 0x1234_5679);

        // Also verify pipeline_cache_identity + export + disk round-trip on live RX 9070 XT.
        let ident = session.pipeline_cache_identity().unwrap();
        let driver_blob = session.export_pipeline_cache_bytes().unwrap();
        let cache_path = std::env::temp_dir().join(format!(
            "viberden-w26a1-live-pcache-{}.vbpca",
            std::process::id()
        ));
        save_pipeline_cache_to_disk(&cache_path, &ident, &driver_blob).unwrap();
        let (reloaded, diag) = load_pipeline_cache_from_disk(&cache_path, &ident);
        assert_eq!(reloaded.as_deref(), Some(driver_blob.as_slice()));
        assert!(diag.is_none());
        let _ = std::fs::remove_file(&cache_path);

        assert_eq!(session.finish().unwrap().error_count, 0);
    }

    #[test]
    fn w26a1_d2_last_geo_stage_and_tess_validation() {
        use super::{resolve_last_geometry_stage, stage_translate_config};
        use viberden_shader::{GeometryInputTopology, TranslateConfig};

        // 1) Last active pre-rasterization geometry stage selection (#304 [D2]).
        assert_eq!(
            resolve_last_geometry_stage(false, false),
            ShaderStage::Vertex
        );
        assert_eq!(
            resolve_last_geometry_stage(true, false),
            ShaderStage::TessEval
        );
        assert_eq!(
            resolve_last_geometry_stage(false, true),
            ShaderStage::Geometry
        );
        assert_eq!(
            resolve_last_geometry_stage(true, true),
            ShaderStage::Geometry
        );

        // 2) Clip-space adjustments + user_clip_enable route ONLY to last_geo_stage, while
        //    per-stage unnormalized_tex_mask stays isolated per stage.
        let base = TranslateConfig::default();
        let rast = RasterizerState {
            fixed_point_size_bits: Some(4.0_f32.to_bits()),
            convert_depth_mode_minus_one_to_one: true,
            user_clip_enable: 0x05,
            vs_unnormalized_tex_mask: 0x01,
            tcs_unnormalized_tex_mask: 0x02,
            tes_unnormalized_tex_mask: 0x04,
            gs_unnormalized_tex_mask: 0x08,
            ..RasterizerState::default()
        };
        let vs_with_gs = stage_translate_config(
            &base,
            ShaderStage::Vertex,
            ShaderStage::Geometry,
            rast,
            Maxwell3dTopology::PointList,
        );
        assert_eq!(vs_with_gs.unnormalized_tex_mask, 0x01);
        assert_eq!(vs_with_gs.fixed_state_point_size, None);
        assert!(!vs_with_gs.convert_depth_mode_minus_one_to_one);
        assert_eq!(vs_with_gs.user_clip_enable, 0);

        let gs_last = stage_translate_config(
            &base,
            ShaderStage::Geometry,
            ShaderStage::Geometry,
            rast,
            Maxwell3dTopology::PointList,
        );
        assert_eq!(gs_last.unnormalized_tex_mask, 0x08);
        assert_eq!(gs_last.fixed_state_point_size, Some(4.0_f32.to_bits()));
        assert!(gs_last.convert_depth_mode_minus_one_to_one);
        assert_eq!(gs_last.user_clip_enable, 0x05);
        assert_eq!(
            gs_last.geometry_input_topology,
            GeometryInputTopology::Points
        );

        let tes_last = stage_translate_config(
            &base,
            ShaderStage::TessEval,
            ShaderStage::TessEval,
            rast,
            Maxwell3dTopology::Patches,
        );
        assert_eq!(tes_last.unnormalized_tex_mask, 0x04);
        assert_eq!(tes_last.user_clip_enable, 0x05);
        assert!(tes_last.convert_depth_mode_minus_one_to_one);

        let tcs_mid = stage_translate_config(
            &base,
            ShaderStage::TessControl,
            ShaderStage::TessEval,
            rast,
            Maxwell3dTopology::Patches,
        );
        assert_eq!(tcs_mid.unnormalized_tex_mask, 0x02);
        assert_eq!(tcs_mid.user_clip_enable, 0);
        assert!(!tcs_mid.convert_depth_mode_minus_one_to_one);
    }

    #[test]
    fn w26a1_d2_tess_and_subgroup_stage_validation() {
        use super::validate_tessellation_pair;

        // 3) Tessellation pair + topology + control points + device feature fail-closed gates.
        assert_eq!(
            Maxwell3dTopology::from_maxwell_raw(0xE),
            Ok(Maxwell3dTopology::Patches)
        );
        let mut lim = test_device_limits();
        let dummy = &[0u8; 80];
        assert!(
            validate_tessellation_pair(None, None, Maxwell3dTopology::TriangleList, 0, &lim)
                .is_ok()
        );
        assert!(
            validate_tessellation_pair(None, None, Maxwell3dTopology::Patches, 3, &lim).is_err()
        );
        assert!(
            validate_tessellation_pair(Some(dummy), None, Maxwell3dTopology::Patches, 3, &lim)
                .is_err()
        );
        assert!(
            validate_tessellation_pair(Some(dummy), None, Maxwell3dTopology::TriangleList, 3, &lim)
                .is_err()
        );
        assert!(
            validate_tessellation_pair(None, Some(dummy), Maxwell3dTopology::Patches, 3, &lim)
                .is_err()
        );
        assert!(
            validate_tessellation_pair(
                Some(dummy),
                Some(dummy),
                Maxwell3dTopology::TriangleList,
                3,
                &lim
            )
            .is_err()
        );
        assert!(
            validate_tessellation_pair(
                Some(dummy),
                Some(dummy),
                Maxwell3dTopology::Patches,
                0,
                &lim
            )
            .is_err()
        );
        assert!(
            validate_tessellation_pair(
                Some(dummy),
                Some(dummy),
                Maxwell3dTopology::Patches,
                32,
                &lim
            )
            .is_ok()
        );
        assert!(
            validate_tessellation_pair(
                Some(dummy),
                Some(dummy),
                Maxwell3dTopology::Patches,
                33,
                &lim
            )
            .is_err()
        );
        assert!(
            validate_tessellation_pair(
                Some(dummy),
                Some(dummy),
                Maxwell3dTopology::Patches,
                3,
                &lim
            )
            .is_ok()
        );
        lim.tessellation_shader = false;
        assert!(
            validate_tessellation_pair(
                Some(dummy),
                Some(dummy),
                Maxwell3dTopology::Patches,
                3,
                &lim
            )
            .is_err()
        );

        // 4) TCS/TES/GS subgroup stage validation (#304 [D2]).
        let sg_basic = [0x0723_0203u32, 0x0001_0300, 0, 1, 0, (2 << 16) | 0x0011, 61];
        for (stage, flag) in [
            (
                ShaderStage::TessControl,
                vk::ShaderStageFlags::TESSELLATION_CONTROL,
            ),
            (
                ShaderStage::TessEval,
                vk::ShaderStageFlags::TESSELLATION_EVALUATION,
            ),
            (ShaderStage::Geometry, vk::ShaderStageFlags::GEOMETRY),
        ] {
            assert!(
                super::validate_spirv_subgroup_caps(
                    &sg_basic,
                    stage,
                    32,
                    32,
                    vk::SubgroupFeatureFlags::BASIC,
                    vk::ShaderStageFlags::VERTEX,
                )
                .is_err()
            );
            assert!(
                super::validate_spirv_subgroup_caps(
                    &sg_basic,
                    stage,
                    32,
                    32,
                    vk::SubgroupFeatureFlags::BASIC,
                    flag,
                )
                .is_ok()
            );
        }
    }

    #[test]
    fn w26a1_b3_b4_shared_ssbo_alignment_and_tess_vpsa_gates() {
        // [B4] Shared SSBO group bounds + VUID-VkDescriptorBufferInfo-offset-00340 + non-empty members.
        assert_eq!(
            super::validate_shared_ssbo_group_bounds(0, &[], 16),
            Err(VkBackendError::RecorderStateViolation(
                "shared_ssbo_group_empty"
            ))
        );
        assert_eq!(
            super::validate_shared_ssbo_group_bounds(64, &[], 16),
            Err(VkBackendError::RecorderStateViolation(
                "shared_ssbo_group_no_members"
            ))
        );
        assert_eq!(
            super::validate_shared_ssbo_group_bounds(64, &[(ShaderStage::Fragment, 0, 4, 16)], 16),
            Err(VkBackendError::RecorderStateViolation(
                "shared_ssbo_offset_unaligned"
            ))
        );
        assert!(
            super::validate_shared_ssbo_group_bounds(
                super::MAX_SSBO_BIND_RANGE,
                &[(ShaderStage::Fragment, 0, 0, super::MAX_SSBO_BIND_RANGE)],
                16,
            )
            .is_ok()
        );
        assert!(
            super::validate_shared_ssbo_group_bounds(
                super::MAX_SSBO_BIND_RANGE + 1,
                &[(ShaderStage::Fragment, 0, 0, 16)],
                16,
            )
            .is_err()
        );
        assert!(
            super::validate_shared_ssbo_group_bounds(64, &[(ShaderStage::Fragment, 0, 0, 0)], 16)
                .is_err()
        );
        assert!(
            super::validate_shared_ssbo_group_bounds(
                64,
                &[(ShaderStage::Fragment, 0, 32, 33)],
                16,
            )
            .is_err()
        );
        assert!(
            super::validate_shared_ssbo_group_bounds(
                64,
                &[(ShaderStage::Fragment, 0, 32, 32)],
                16,
            )
            .is_ok()
        );

        // [B3] TCS & TES writable SSBOs and storage images require vertexPipelineStoresAndAtomics.
        let mut no_vpsa = test_device_limits();
        no_vpsa.vertex_pipeline_stores_and_atomics = false;
        for stage in [ShaderStage::TessControl, ShaderStage::TessEval] {
            let ssbo = [super::SsboBindingSpec {
                stage,
                slot: 0,
                descriptor_binding: 64,
                writable: true,
                min_bytes: 4,
            }];
            assert!(matches!(
                super::validate_ssbo_feature_gates(&ssbo, &no_vpsa),
                Err(VkBackendError::MissingBaselineFeature(_))
            ));
            let si = [super::StorageImageBindingSpec {
                stage,
                slot: 0,
                descriptor_binding: 224,
                readable: false,
                writable: true,
                format: viberden_shader::ir::StorageImageFormat::Rgba8,
            }];
            assert!(matches!(
                super::validate_storage_image_feature_gates(&si, &no_vpsa),
                Err(VkBackendError::MissingBaselineFeature(_))
            ));
        }

        // [B3] PointSize output attribute selection routes to last_geo stage (GS > TES > VS).
        let vs_o = [0x06Cu32];
        let tes_o = [0x070u32];
        let gs_o = [0x080u32];
        assert_eq!(
            super::select_last_geo_output_attrs(
                ShaderStage::Vertex,
                &vs_o,
                Some(&tes_o),
                Some(&gs_o)
            ),
            &vs_o
        );
        assert_eq!(
            super::select_last_geo_output_attrs(
                ShaderStage::TessEval,
                &vs_o,
                Some(&tes_o),
                Some(&gs_o)
            ),
            &tes_o
        );
        assert_eq!(
            super::select_last_geo_output_attrs(
                ShaderStage::Geometry,
                &vs_o,
                Some(&tes_o),
                Some(&gs_o)
            ),
            &gs_o
        );
    }

    #[test]
    fn rtx_w26a1_tessellation_tcs_tes_and_clip_distance() {
        use super::Maxwell3dTessellationStages;

        let ctx = VkHeadlessContext::new(&VkHeadlessConfig {
            require_validation: true,
            extra_instance_extensions: Vec::new(),
            extra_device_extensions: Vec::new(),
            device_name_filter: None,
        })
        .unwrap();
        let policies = PolicySet::resolve(&[], None).effective;
        let cfg = Maxwell3dSessionConfig::from_policy_set(4, 2, PixelFormat::Rgba8Unorm, &policies);
        let mut session = Maxwell3dVkSession::new(ctx, &cfg).unwrap();

        // Part A: Live ClipDistance[0] = pos.x with user_clip_enable = 0x01 clips left half (x < 0)
        // and renders right half (x > 0) green with 0 VL errors.
        let vs_clip = build_stream(
            MaxwellHeader::synthetic_vertex(&[(0, 0xF)], 0xF, &[]),
            &[
                enc_ald(0, 0x80, 3),  // R0..R3 = attr0 (x, y, z, w)
                enc_ast(0, 0x70, 3),  // Position = R0..R3
                enc_ast(0, 0x2C0, 0), // ClipDistance[0] = R0 (pos.x)
                enc_exit(),
            ],
        );
        let fs_green = fs_solid_color(0.0, 1.0, 0.0, 1.0);
        let layout = pos_only_layout();
        let verts = fullscreen_triangle_verts();
        let clip_desc = Maxwell3dDrawDesc {
            vs_bytecode: &vs_clip,
            gs_bytecode: None,
            fs_bytecode: &fs_green,
            topology: Maxwell3dTopology::TriangleList,
            vertex_layout: &layout,
            vertex_buffers: &[(0, &verts)],
            cbufs: &[],
            viewport: Maxwell3dViewport::full_target(4, 2).unwrap(),
            scissor: Maxwell3dScissor::full_target(4, 2),
            depth_state: DepthState::default(),
            stencil_state: StencilState::default(),
            blend_state: BlendState::default(),
            rasterizer_state: RasterizerState {
                user_clip_enable: 0x01,
                ..RasterizerState::default()
            },
        };
        session.clear_target(Some([0.0; 4]), None).unwrap();
        session.draw_arrays(&clip_desc, 3, 0).unwrap();
        let rgba_clip = session.readback_rgba().unwrap();
        // Left half (x=0,1) clipped -> black [0,0,0,0]; right half (x=2,3) -> green [0,255,0,255].
        assert_eq!(pixel_at(&rgba_clip, 4, 0, 0), [0, 0, 0, 0]);
        assert_eq!(pixel_at(&rgba_clip, 4, 1, 0), [0, 0, 0, 0]);
        assert_eq!(pixel_at(&rgba_clip, 4, 2, 0), [0, 255, 0, 255]);
        assert_eq!(pixel_at(&rgba_clip, 4, 3, 0), [0, 255, 0, 255]);

        // Part B: Live VS + TCS + TES + FS tessellation draw on Patches (patch_control_points = 3).
        // TCS sets Outer[0..3] = 1.0 and Inner[0] = 1.0 (patch offsets 0x000..0x010).
        // TES evaluates fullscreen triangle directly from TessCoord (u = 0x2F0, v = 0x2F4):
        // x = -1.0 + 4.0 * u, y = -1.0 + 4.0 * v, z = 0.0, w = 1.0.
        let enc_ast_patch = |reg: u8, off: u16| -> u64 { enc_ast(reg, off, 0) | (1u64 << 31) };
        let tcs = build_stream(
            MaxwellHeader::synthetic_tess_control(3),
            &[
                enc_mov32i(0, 1.0_f32.to_bits()),
                enc_ast_patch(0, 0x000), // TessLevelOuter[0]
                enc_ast_patch(0, 0x004), // TessLevelOuter[1]
                enc_ast_patch(0, 0x008), // TessLevelOuter[2]
                enc_ast_patch(0, 0x010), // TessLevelInner[0]
                enc_exit(),
            ],
        );
        let enc_ffma32i_or_fadd = |dest: u8, src: u8, scale: f32, bias: f32| -> [u64; 3] {
            let fm = (0x5C68u64 << 48)
                | PRED_PT
                | (u64::from(src) << 8)
                | (u64::from(10u8) << 20)
                | u64::from(dest);
            let fa = (0x5C58u64 << 48)
                | PRED_PT
                | (u64::from(dest) << 8)
                | (u64::from(11u8) << 20)
                | u64::from(dest);
            let _ = (scale, bias);
            [enc_mov32i(10, scale.to_bits()), fm, fa]
        };
        let [m_scale, mul_x, add_x] = enc_ffma32i_or_fadd(0, 0, 4.0, -1.0);
        let [_, mul_y, add_y] = enc_ffma32i_or_fadd(1, 1, 4.0, -1.0);
        let tes = build_stream(
            MaxwellHeader::synthetic_tess_eval(0xF),
            &[
                enc_ald(0, 0x2F0, 1),                 // R0 = TessCoord.x, R1 = TessCoord.y
                m_scale,                              // R10 = 4.0
                enc_mov32i(11, (-1.0_f32).to_bits()), // R11 = -1.0
                mul_x,                                // R0 = R0 * 4.0
                add_x,                                // R0 = R0 - 1.0
                mul_y,                                // R1 = R1 * 4.0
                add_y,                                // R1 = R1 - 1.0
                enc_mov32i(2, 0.0_f32.to_bits()),
                enc_mov32i(3, 1.0_f32.to_bits()),
                enc_ast(0, 0x70, 3), // Position = (R0, R1, 0, 1)
                enc_exit(),
            ],
        );
        let fs_blue = fs_solid_color(0.0, 0.0, 1.0, 1.0);
        let vs_pass = vs_passthrough_pos();
        let tess_desc = Maxwell3dDrawDesc {
            vs_bytecode: &vs_pass,
            gs_bytecode: None,
            fs_bytecode: &fs_blue,
            topology: Maxwell3dTopology::Patches,
            vertex_layout: &layout,
            vertex_buffers: &[(0, &verts)],
            cbufs: &[],
            viewport: Maxwell3dViewport::full_target(4, 2).unwrap(),
            scissor: Maxwell3dScissor::full_target(4, 2),
            depth_state: DepthState::default(),
            stencil_state: StencilState::default(),
            blend_state: BlendState::default(),
            rasterizer_state: RasterizerState {
                patch_control_points: 3,
                ..RasterizerState::default()
            },
        };
        session.clear_target(Some([0.0; 4]), None).unwrap();
        let _ = session
            .draw_arrays_instanced_mrt_with_shared_and_tess(
                &tess_desc,
                Some(Maxwell3dTessellationStages {
                    tcs_bytecode: &tcs,
                    tes_bytecode: &tes,
                }),
                &[],
                &[],
                &[],
                &[],
                3,
                1,
                0,
                0,
            )
            .unwrap();
        let rgba_tess = session.readback_rgba().unwrap();
        for y in 0..2 {
            for x in 0..4 {
                assert_eq!(pixel_at(&rgba_tess, 4, x, y), [0, 0, 255, 255]);
            }
        }
        assert_eq!(session.finish().unwrap().error_count, 0);
    }

    #[test]
    fn w26e_d1_fs_clip_distance_disabled_plane_fails_closed() {
        use viberden_shader::ir::AttrId;

        // Pure helper checks: enabled plane passes, disabled or out-of-range plane fails closed.
        assert!(super::validate_fs_clip_distance_inputs(&[AttrId::ClipDistance(0)], 0x01).is_ok());
        assert!(super::validate_fs_clip_distance_inputs(&[AttrId::ClipDistance(7)], 0x80).is_ok());
        assert!(super::validate_fs_clip_distance_inputs(&[AttrId::Generic(0, 0)], 0x00).is_ok());
        for (idx, mask) in [
            (0_u8, 0x00_u8),
            (0_u8, 0x02_u8),
            (2_u8, 0x01_u8),
            (8_u8, 0xFF),
        ] {
            assert!(matches!(
                super::validate_fs_clip_distance_inputs(&[AttrId::ClipDistance(idx)], mask),
                Err(VkBackendError::Shader(
                    viberden_shader::ShaderError::UnsupportedFeature {
                        detail: "fragment shader reads disabled ClipDistance plane",
                        ..
                    }
                ))
            ));
        }

        // End-to-end compile_maxwell_pipeline_unlocked guard via live RX 9070 XT session:
        // FS reads ClipDistance[0] (0x2C0) -> rejected when user_clip_enable == 0x02 (plane 0 off),
        // accepted when user_clip_enable == 0x01 (plane 0 on).
        let vs_clip = build_stream(
            MaxwellHeader::synthetic_vertex(&[(0, 0xF)], 0xF, &[]),
            &[
                enc_ald(0, 0x80, 3),
                enc_ast(0, 0x70, 3),
                enc_mov32i(5, 1.0_f32.to_bits()),
                enc_ast(5, 0x2C0, 0),
                enc_exit(),
            ],
        );
        let fs_read_clip0 = build_stream(
            MaxwellHeader::synthetic_fragment(&[], 0xF, false),
            &[
                enc_ald(0, 0x2C0, 0),
                enc_mov32i(1, 1.0_f32.to_bits()),
                enc_mov32i(2, 0),
                enc_mov32i(3, 1.0_f32.to_bits()),
                enc_exit(),
            ],
        );
        let mut session = w22c_open_2x2_rgba_session();
        let layout = pos_only_layout();
        let verts = fullscreen_triangle_verts();
        let base_desc = Maxwell3dDrawDesc {
            vs_bytecode: &vs_clip,
            gs_bytecode: None,
            fs_bytecode: &fs_read_clip0,
            topology: Maxwell3dTopology::TriangleList,
            vertex_layout: &layout,
            vertex_buffers: &[(0, &verts)],
            cbufs: &[],
            viewport: Maxwell3dViewport::full_target(2, 2).unwrap(),
            scissor: Maxwell3dScissor::full_target(2, 2),
            depth_state: DepthState::default(),
            stencil_state: StencilState::default(),
            blend_state: BlendState::default(),
            rasterizer_state: RasterizerState {
                user_clip_enable: 0x02,
                ..RasterizerState::default()
            },
        };
        session.clear_target(Some([0.0; 4]), None).unwrap();
        let err = session.draw_arrays(&base_desc, 3, 0).unwrap_err();
        assert!(
            matches!(
                err,
                VkBackendError::Shader(viberden_shader::ShaderError::UnsupportedFeature {
                    detail: "fragment shader reads disabled ClipDistance plane",
                    ..
                })
            ),
            "expected disabled ClipDistance guard error, got {err:?}"
        );
        let ok_desc = Maxwell3dDrawDesc {
            rasterizer_state: RasterizerState {
                user_clip_enable: 0x01,
                ..RasterizerState::default()
            },
            ..base_desc
        };
        session.draw_arrays(&ok_desc, 3, 0).unwrap();
        assert_eq!(session.finish().unwrap().error_count, 0);
    }

    #[test]
    fn w27a_resolution_scale_helpers_and_limit_guards() {
        use super::{
            scale_scissor_for_resolution, scale_session_extent, scale_viewport_for_resolution,
        };
        use viberden_session::ResolutionScale;

        let mut lim = test_device_limits();
        lim.max_image_dimension_2d = 2048;
        lim.max_framebuffer_width = 2048;
        lim.max_framebuffer_height = 2048;

        assert_eq!(
            scale_session_extent(1280, 720, ResolutionScale::Native, &lim),
            Ok((1280, 720))
        );
        assert_eq!(
            scale_session_extent(1280, 720, ResolutionScale::Half, &lim),
            Ok((640, 360))
        );
        assert_eq!(
            scale_session_extent(1024, 512, ResolutionScale::Double, &lim),
            Ok((2048, 1024))
        );
        // Exceeding device limit fails closed.
        assert_eq!(
            scale_session_extent(1280, 720, ResolutionScale::Double, &lim),
            Err(VkBackendError::InvalidSwapchainExtent {
                width: 1280,
                height: 720
            })
        );

        let vp = Maxwell3dViewport {
            x: 10.0,
            y: 20.0,
            width: 100.0,
            height: 50.0,
            min_depth: 0.0,
            max_depth: 1.0,
        };
        assert_eq!(
            scale_viewport_for_resolution(vp, ResolutionScale::Native),
            vp
        );
        let vp2x = scale_viewport_for_resolution(vp, ResolutionScale::Double);
        assert_eq!(
            (vp2x.x, vp2x.y, vp2x.width, vp2x.height),
            (20.0, 40.0, 200.0, 100.0)
        );
        let vp_half = scale_viewport_for_resolution(vp, ResolutionScale::Half);
        assert_eq!(
            (vp_half.x, vp_half.y, vp_half.width, vp_half.height),
            (5.0, 10.0, 50.0, 25.0)
        );

        let sc = Maxwell3dScissor {
            x: 4,
            y: 6,
            width: 10,
            height: 12,
        };
        assert_eq!(
            scale_scissor_for_resolution(sc, ResolutionScale::Native),
            sc
        );
        assert_eq!(
            scale_scissor_for_resolution(sc, ResolutionScale::Double),
            Maxwell3dScissor {
                x: 8,
                y: 12,
                width: 20,
                height: 24,
            }
        );
        assert_eq!(
            scale_scissor_for_resolution(sc, ResolutionScale::Half),
            Maxwell3dScissor {
                x: 2,
                y: 3,
                width: 5,
                height: 6,
            }
        );

        // target_reconfigure_flags, needs_scaled_readback, and make_readback_host_barrier guards.
        assert_eq!(
            super::target_reconfigure_flags(
                8,
                8,
                8,
                8,
                true,
                MaxwellDepthFormat::D24UnormS8Uint,
                MaxwellDepthFormat::D24UnormS8Uint
            ),
            (false, false)
        );
        assert_eq!(
            super::target_reconfigure_flags(
                8,
                8,
                16,
                8,
                true,
                MaxwellDepthFormat::D24UnormS8Uint,
                MaxwellDepthFormat::D24UnormS8Uint
            ),
            (true, true)
        );
        assert_eq!(
            super::target_reconfigure_flags(
                8,
                8,
                8,
                16,
                true,
                MaxwellDepthFormat::D24UnormS8Uint,
                MaxwellDepthFormat::D24UnormS8Uint
            ),
            (true, true)
        );
        assert_eq!(
            super::target_reconfigure_flags(
                8,
                8,
                8,
                8,
                false,
                MaxwellDepthFormat::D24UnormS8Uint,
                MaxwellDepthFormat::D24UnormS8Uint
            ),
            (true, false)
        );
        assert_eq!(
            super::target_reconfigure_flags(
                8,
                8,
                8,
                8,
                true,
                MaxwellDepthFormat::D24UnormS8Uint,
                MaxwellDepthFormat::D32SfloatS8Uint
            ),
            (false, true)
        );
        assert!(!super::needs_scaled_readback(4, 4, 4, 4));
        assert!(super::needs_scaled_readback(8, 4, 4, 4));
        assert!(super::needs_scaled_readback(4, 8, 4, 4));
        let bar = super::make_readback_host_barrier(vk::Buffer::null(), 64);
        assert_eq!(bar.src_access_mask, vk::AccessFlags::TRANSFER_WRITE);
        assert_eq!(bar.dst_access_mask, vk::AccessFlags::HOST_READ);
        assert_eq!(bar.size, 64);
    }

    #[test]
    fn rtx_w27a_resolution_scale_2x_and_half_x() {
        use viberden_session::ResolutionScale;

        let policies = PolicySet::resolve(&[], None).effective;
        let vs = vs_passthrough_pos();
        let layout = pos_only_layout();
        let verts = fullscreen_triangle_verts();

        // 1) 2x scale: native 4x4 -> internal 8x8 -> readback_rgba() downsamples to 4x4 RGBA8.
        let ctx_2x = VkHeadlessContext::new(&VkHeadlessConfig {
            require_validation: true,
            ..VkHeadlessConfig::default()
        })
        .unwrap();
        let cfg_2x =
            Maxwell3dSessionConfig::from_policy_set(4, 4, PixelFormat::Rgba8Unorm, &policies)
                .with_resolution_scale(ResolutionScale::Double);
        let mut s2x = Maxwell3dVkSession::new(ctx_2x, &cfg_2x).unwrap();
        assert_eq!(s2x.native_extent(), (4, 4));
        assert_eq!(s2x.render_extent(), (8, 8));
        assert_eq!(s2x.resolution_scale(), ResolutionScale::Double);

        let fs_green = fs_solid_color(0.0, 1.0, 0.0, 1.0);
        let desc_2x = Maxwell3dDrawDesc {
            vs_bytecode: &vs,
            gs_bytecode: None,
            fs_bytecode: &fs_green,
            topology: Maxwell3dTopology::TriangleList,
            vertex_layout: &layout,
            vertex_buffers: &[(0, &verts)],
            cbufs: &[],
            viewport: Maxwell3dViewport::full_target(4, 4).unwrap(),
            scissor: Maxwell3dScissor::full_target(4, 4),
            depth_state: DepthState::default(),
            stencil_state: StencilState::default(),
            blend_state: BlendState::default(),
            rasterizer_state: RasterizerState::default(),
        };
        s2x.clear_target(Some([0.0; 4]), None).unwrap();
        // Calling reconfigure_targets with identical native extent and format is a clean no-op
        // (preserves initialized 8x8 target; kills `t.rt_format == f` mutant).
        s2x.reconfigure_targets(4, 4, &[MaxwellRtFormat::A8B8G8R8Unorm], None)
            .unwrap();
        assert_eq!(s2x.render_extent(), (8, 8));
        s2x.draw_arrays(&desc_2x, 3, 0).unwrap();
        let rgba_2x = s2x.readback_rgba().unwrap();
        assert_eq!(rgba_2x.len(), 4 * 4 * 4);
        for y in 0..4 {
            for x in 0..4 {
                assert_eq!(pixel_at(&rgba_2x, 4, x, y), [0, 255, 0, 255]);
            }
        }
        assert_eq!(s2x.finish().unwrap().error_count, 0);

        // 2) 0.5x scale: native 4x4 -> internal 2x2 -> readback_rgba() upsamples to 4x4 RGBA8.
        let ctx_half = VkHeadlessContext::new(&VkHeadlessConfig {
            require_validation: true,
            ..VkHeadlessConfig::default()
        })
        .unwrap();
        let cfg_half =
            Maxwell3dSessionConfig::from_policy_set(4, 4, PixelFormat::Rgba8Unorm, &policies)
                .with_resolution_scale(ResolutionScale::Half);
        let mut s_half = Maxwell3dVkSession::new(ctx_half, &cfg_half).unwrap();
        assert_eq!(s_half.native_extent(), (4, 4));
        assert_eq!(s_half.render_extent(), (2, 2));
        assert_eq!(s_half.resolution_scale(), ResolutionScale::Half);

        let fs_blue = fs_solid_color(0.0, 0.0, 1.0, 1.0);
        let desc_half = Maxwell3dDrawDesc {
            fs_bytecode: &fs_blue,
            ..desc_2x
        };
        s_half.clear_target(Some([0.0; 4]), None).unwrap();
        s_half.draw_arrays(&desc_half, 3, 0).unwrap();
        let rgba_half = s_half.readback_rgba().unwrap();
        assert_eq!(rgba_half.len(), 4 * 4 * 4);
        for y in 0..4 {
            for x in 0..4 {
                assert_eq!(pixel_at(&rgba_half, 4, x, y), [0, 0, 255, 255]);
            }
        }
        assert_eq!(s_half.finish().unwrap().error_count, 0);
    }

    #[test]
    fn w27a_b2_b5_b6_readback_format_native_scissor_and_clear_rect_guards() {
        use super::{
            resolve_draw_viewport_and_scissor, resolve_scaled_clear_rect,
            validate_readback_rgba_vk_format, validate_scaled_readback_blit_features,
        };
        use viberden_session::ResolutionScale;

        // [B2] readback_rgba format & linear blit feature validators.
        assert!(validate_readback_rgba_vk_format(vk::Format::R8G8B8A8_UNORM).is_ok());
        assert!(validate_readback_rgba_vk_format(vk::Format::B8G8R8A8_UNORM).is_ok());
        assert_eq!(
            validate_readback_rgba_vk_format(vk::Format::R8G8B8A8_UINT),
            Err(VkBackendError::ReadbackError(String::from(
                "unsupported_readback_vk_format"
            )))
        );
        let full_blit = vk::FormatFeatureFlags::BLIT_SRC
            | vk::FormatFeatureFlags::BLIT_DST
            | vk::FormatFeatureFlags::SAMPLED_IMAGE_FILTER_LINEAR;
        assert!(validate_scaled_readback_blit_features(full_blit).is_ok());
        for missing in [
            vk::FormatFeatureFlags::BLIT_SRC,
            vk::FormatFeatureFlags::BLIT_DST,
            vk::FormatFeatureFlags::SAMPLED_IMAGE_FILTER_LINEAR,
        ] {
            let partial = full_blit & !missing;
            assert!(matches!(
                validate_scaled_readback_blit_features(partial),
                Err(VkBackendError::ReadbackError(_))
            ));
        }

        // [B5] Native viewport/scissor validation runs BEFORE scaling (catches -1 and overflow
        // under Half and ThreeQuarter!).
        let lim = test_device_limits();
        let ok_vp = Maxwell3dViewport::full_target(64, 64).unwrap();
        for scale in [ResolutionScale::Half, ResolutionScale::ThreeQuarter] {
            let neg_x = Maxwell3dScissor {
                x: -1,
                y: 0,
                width: 4,
                height: 4,
            };
            assert!(resolve_draw_viewport_and_scissor(ok_vp, neg_x, scale, &lim).is_err());
            let neg_y = Maxwell3dScissor {
                x: 0,
                y: -1,
                width: 4,
                height: 4,
            };
            assert!(resolve_draw_viewport_and_scissor(ok_vp, neg_y, scale, &lim).is_err());
            let oob_x = Maxwell3dScissor {
                x: i32::MAX,
                y: 0,
                width: 4,
                height: 4,
            };
            assert!(resolve_draw_viewport_and_scissor(ok_vp, oob_x, scale, &lim).is_err());
        }

        // [B6]/[D4] resolve_scaled_clear_rect clamps to native bounds and returns None on empty intersection.
        let clamped_x = resolve_scaled_clear_rect(
            Maxwell3dScissor {
                x: 0,
                y: 0,
                width: 5,
                height: 4,
            },
            (4, 4),
            (8, 8),
            ResolutionScale::Double,
        )
        .unwrap()
        .unwrap();
        assert_eq!(clamped_x.extent.width, 8);
        assert_eq!(clamped_x.extent.height, 8);
        assert_eq!(
            resolve_scaled_clear_rect(
                Maxwell3dScissor {
                    x: 4,
                    y: 0,
                    width: 2,
                    height: 4,
                },
                (4, 4),
                (8, 8),
                ResolutionScale::Double,
            )
            .unwrap(),
            None
        );
        // Odd edge under 0.5x: native [1..3] of 3x3 (render 2x2) scales to [0..2] (full right edge!).
        let odd = resolve_scaled_clear_rect(
            Maxwell3dScissor {
                x: 1,
                y: 1,
                width: 2,
                height: 2,
            },
            (3, 3),
            (2, 2),
            ResolutionScale::Half,
        )
        .unwrap()
        .unwrap();
        assert_eq!(odd.offset.x, 0);
        assert_eq!(odd.offset.y, 0);
        assert_eq!(odd.extent.width, 2);
        assert_eq!(odd.extent.height, 2);
    }

    #[test]
    fn rtx_w27a_b2_b4_b6_uint_readback_reconfigure_rollback_and_clear_rect_scaled() {
        use viberden_session::ResolutionScale;

        let policies = PolicySet::resolve(&[], None).effective;

        // 1) [B2] 2x session with A8B8G8R8Uint rejects readback_rgba() cleanly with 0 VL errors.
        let ctx_u = VkHeadlessContext::new(&VkHeadlessConfig {
            require_validation: true,
            ..VkHeadlessConfig::default()
        })
        .unwrap();
        let cfg_u = Maxwell3dSessionConfig::from_policy_set_rt(
            4,
            4,
            MaxwellRtFormat::A8B8G8R8Uint,
            &policies,
        )
        .with_resolution_scale(ResolutionScale::Double);
        let mut s_u = Maxwell3dVkSession::new(ctx_u, &cfg_u).unwrap();
        s_u.clear_target_typed(Some(Maxwell3dClearColor::Uint([1, 2, 3, 4])), None)
            .unwrap();
        assert_eq!(
            s_u.readback_rgba(),
            Err(VkBackendError::ReadbackError(String::from(
                "unsupported_readback_vk_format"
            )))
        );
        assert_eq!(s_u.finish().unwrap().error_count, 0);

        // 2) [B4] Failing reconfigure_targets INSIDE MaxwellColorTarget::create (S4 + Uint RT
        // after scale_session_extent(8, 8) succeeds!) preserves native_extent() and render_extent().
        let ctx_r = VkHeadlessContext::new(&VkHeadlessConfig {
            require_validation: true,
            ..VkHeadlessConfig::default()
        })
        .unwrap();
        let cfg_r =
            Maxwell3dSessionConfig::from_policy_set(4, 4, PixelFormat::Rgba8Unorm, &policies)
                .with_sample_count(crate::Maxwell3dSampleCount::S4)
                .with_resolution_scale(ResolutionScale::Double);
        let mut s_r = Maxwell3dVkSession::new(ctx_r, &cfg_r).unwrap();
        assert!(
            s_r.reconfigure_targets(8, 8, &[MaxwellRtFormat::A8B8G8R8Uint], None)
                .is_err()
        );
        assert_eq!(s_r.native_extent(), (4, 4));
        assert_eq!(s_r.render_extent(), (8, 8));
        // Depth-only reconfigure (color_changed=false, depth_changed=true) updates depth only.
        s_r.reconfigure_targets(
            4,
            4,
            &[MaxwellRtFormat::A8B8G8R8Unorm],
            Some(MaxwellDepthFormat::D24UnormS8Uint),
        )
        .unwrap();
        assert_eq!(s_r.depth_reconfigure_count(), 1);
        // Color-only reconfigure (color_changed=true, depth_changed=false) recreates color target
        // (resetting initialized=false) without touching depth_reconfigure_count.
        s_r.clear_target(Some([1.0, 0.0, 0.0, 1.0]), None).unwrap();
        s_r.reconfigure_targets(
            4,
            4,
            &[MaxwellRtFormat::A8R8G8B8Unorm],
            Some(MaxwellDepthFormat::D24UnormS8Uint),
        )
        .unwrap();
        assert_eq!(s_r.depth_reconfigure_count(), 1);
        assert_eq!(
            s_r.readback_rgba(),
            Err(VkBackendError::RecorderStateViolation(
                "readback_uninitialized_target"
            ))
        );
        assert_eq!(s_r.finish().unwrap().error_count, 0);

        // 3) [B6] clear_color_rect under 2x and 0.5x clears only the scaled subrectangle.
        for scale in [ResolutionScale::Double, ResolutionScale::Half] {
            let ctx = VkHeadlessContext::new(&VkHeadlessConfig {
                require_validation: true,
                ..VkHeadlessConfig::default()
            })
            .unwrap();
            let cfg =
                Maxwell3dSessionConfig::from_policy_set(4, 4, PixelFormat::Rgba8Unorm, &policies)
                    .with_resolution_scale(scale);
            let mut s = Maxwell3dVkSession::new(ctx, &cfg).unwrap();
            s.clear_target(Some([1.0, 0.0, 0.0, 1.0]), None).unwrap();
            s.clear_color_rect(
                [0.0, 1.0, 0.0, 1.0],
                Maxwell3dScissor {
                    x: 2,
                    y: 0,
                    width: 2,
                    height: 4,
                },
            )
            .unwrap();
            let rgba = s.readback_rgba().unwrap();
            // Leftmost column (x=0) stays red; rightmost column (x=3) is green.
            assert_eq!(pixel_at(&rgba, 4, 0, 1), [255, 0, 0, 255]);
            assert_eq!(pixel_at(&rgba, 4, 3, 1), [0, 255, 0, 255]);
            assert_eq!(s.finish().unwrap().error_count, 0);
        }
    }

    #[test]
    fn slice_indexed_draw_buffer_handles_offset_oob_and_oversized() {
        use std::borrow::Cow;

        // Four u32 indices: [10, 20, 30, 40].
        let indices: Vec<u8> = [10_u32, 20, 30, 40]
            .into_iter()
            .flat_map(u32::to_le_bytes)
            .collect();

        // 1) In-bounds offset slice (`first_index > 0`): borrows exact range without prefix bytes.
        let (sliced, ok) =
            super::slice_indexed_draw_buffer(&indices, Maxwell3dIndexType::U32, 1, 2).unwrap();
        assert!(ok);
        assert!(matches!(sliced, Cow::Borrowed(_)));
        assert_eq!(sliced.as_ref(), &indices[4..12]);

        // 2) Partial OOB tail zero-pad: `first_index = 2, index_count = 4` -> [30, 40, 0, 0].
        let (padded, ok) =
            super::slice_indexed_draw_buffer(&indices, Maxwell3dIndexType::U32, 2, 4).unwrap();
        assert!(!ok);
        assert!(matches!(padded, Cow::Owned(_)));
        let expected_partial: Vec<u8> = [30_u32, 40, 0, 0]
            .into_iter()
            .flat_map(u32::to_le_bytes)
            .collect();
        assert_eq!(padded.as_ref(), expected_partial.as_slice());

        // 3) Completely OOB zero-pad: `first_index = 6, index_count = 2` -> [0, 0].
        let (zeros, ok) =
            super::slice_indexed_draw_buffer(&indices, Maxwell3dIndexType::U32, 6, 2).unwrap();
        assert!(!ok);
        assert!(matches!(zeros, Cow::Owned(_)));
        assert_eq!(zeros.as_ref(), &[0_u8; 8]);

        // 4) Oversized `index_count` exceeding DEFAULT_MAX_SURFACE_BYTES is rejected.
        let err = super::slice_indexed_draw_buffer(&indices, Maxwell3dIndexType::U32, 0, u32::MAX);
        assert_eq!(
            err,
            Err(VkBackendError::RecorderStateViolation(
                "draw_index_buffer_oob"
            ))
        );
    }

    #[test]
    fn fnv1a_128_fast_detects_single_byte_changes_head_mid_tail() {
        let mut data = [0u8; 37];
        for (i, b) in data.iter_mut().enumerate() {
            *b = u8::try_from(i.wrapping_mul(13).wrapping_add(7) & 0xFF).unwrap();
        }
        let base = super::fnv1a_128_fast(&data);
        for idx in [0usize, 19, 31, 36] {
            let mut mutated = data;
            mutated[idx] ^= 0x01;
            let got = super::fnv1a_128_fast(&mutated);
            assert_ne!(
                got.0, base.0,
                "single-byte flip at offset {idx} must change h1"
            );
            assert_ne!(
                got.1, base.1,
                "single-byte flip at offset {idx} must change h2"
            );
        }
    }

    #[test]
    fn gpu_texture_content_id_hit_skips_reupload_and_miss_reuploads() {
        let mut session = new_session(4, 4, PixelFormat::Rgba8Unorm);
        let pixels = [0xFFu8; 16];
        let mut upload = Maxwell3dTextureUpload {
            vk_format: vk::Format::R8G8B8A8_UNORM,
            is_bc: false,
            aspect: vk::ImageAspectFlags::COLOR,
            target: viberden_shader::TexTarget::Color2D,
            width: 2,
            height: 2,
            depth: 1,
            array_layers: 1,
            mip_levels: 1,
            swizzle: [vk::ComponentSwizzle::IDENTITY; 4],
            mip_regions: vec![Maxwell3dMipCopyRegion {
                mip_level: 0,
                width: 2,
                height: 2,
                depth: 1,
                buffer_offset: 0,
                buffer_row_length: 0,
                buffer_image_height: 0,
            }],
            data: &pixels,
            sampler: Maxwell3dSamplerConfig::default(),
        };

        session
            .upload_texture_with_content_id(ShaderStage::Fragment, 0, &upload, 42)
            .unwrap();
        let bound0 = *session
            .bound_textures
            .get(&(ShaderStage::Fragment.as_u8(), 0))
            .unwrap();

        // Identical content_id + metadata + sampler: must reuse VkImage, VkImageView, and VkSampler.
        session
            .upload_texture_with_content_id(ShaderStage::Fragment, 0, &upload, 42)
            .unwrap();
        let bound_hit = *session
            .bound_textures
            .get(&(ShaderStage::Fragment.as_u8(), 0))
            .unwrap();
        assert_eq!(
            bound_hit.image, bound0.image,
            "content_id cache hit must reuse VkImage"
        );
        assert_eq!(
            bound_hit.view, bound0.view,
            "identical swizzle must reuse VkImageView"
        );
        assert_eq!(
            bound_hit.sampler, bound0.sampler,
            "identical sampler must reuse VkSampler"
        );

        // Sampler change with same content_id: must reuse VkImage & VkImageView, only changing VkSampler.
        upload.sampler.min_filter = Maxwell3dFilter::Linear;
        session
            .upload_texture_with_content_id(ShaderStage::Fragment, 0, &upload, 42)
            .unwrap();
        let bound_sampler_change = *session
            .bound_textures
            .get(&(ShaderStage::Fragment.as_u8(), 0))
            .unwrap();
        assert_eq!(
            bound_sampler_change.image, bound0.image,
            "sampler change must reuse underlying VkImage"
        );
        assert_ne!(
            bound_sampler_change.sampler, bound0.sampler,
            "sampler change must select a different VkSampler"
        );

        // Cross-slot/stage + swizzle change with same content_id: must still reuse underlying VkImage!
        upload.swizzle[0] = vk::ComponentSwizzle::B;
        session
            .upload_texture_with_content_id(ShaderStage::Vertex, 1, &upload, 42)
            .unwrap();
        let bound_cross_slot = *session
            .bound_textures
            .get(&(ShaderStage::Vertex.as_u8(), 1))
            .unwrap();
        assert_eq!(
            bound_cross_slot.image, bound0.image,
            "cross-stage/slot/swizzle bind must reuse underlying VkImage"
        );
        assert_ne!(
            bound_cross_slot.view, bound0.view,
            "swizzle change must create a distinct VkImageView"
        );

        // New content_id: must create a new VkImage.
        session
            .upload_texture_with_content_id(ShaderStage::Fragment, 0, &upload, 43)
            .unwrap();
        let bound_id_miss = *session
            .bound_textures
            .get(&(ShaderStage::Fragment.as_u8(), 0))
            .unwrap();
        assert_ne!(
            bound_id_miss.image, bound0.image,
            "new content_id must trigger re-upload"
        );
        session.finish().unwrap();
    }

    #[test]
    fn execute_draw_fused_produces_exact_color_depth_stencil_readback() {
        let mut session = new_session(4, 4, PixelFormat::Rgba8Unorm);
        let vs = vs_passthrough_pos();
        let fs = fs_solid_color(0.0, 1.0, 0.0, 1.0);
        let verts = encode_f32s(&[
            -1.0, -1.0, 0.25, 1.0, //
            3.0, -1.0, 0.25, 1.0, //
            -1.0, 3.0, 0.25, 1.0,
        ]);
        let layout = Maxwell3dVertexLayout {
            streams: vec![Maxwell3dVertexStreamLayout::vertex(0, 16)],
            attributes: vec![Maxwell3dVertexAttribute {
                location: 0,
                binding: 0,
                offset: 0,
                format: Maxwell3dVertexFormat::Float4,
            }],
        };
        let depth_state = DepthState {
            test_enable: true,
            write_enable: true,
            compare_op: CompareOp::Less,
            ..DepthState::default()
        };
        let stencil_face = StencilFaceState {
            fail_op: crate::maxwell_3d_state::StencilOp::Keep,
            pass_op: crate::maxwell_3d_state::StencilOp::Replace,
            depth_fail_op: crate::maxwell_3d_state::StencilOp::Keep,
            compare_op: CompareOp::Always,
            compare_mask: 0xFF,
            write_mask: 0xFF,
            reference: 0x5A,
        };
        let stencil_state = StencilState {
            enable: true,
            front: stencil_face,
            back: stencil_face,
        };
        let desc = Maxwell3dDrawDesc {
            vs_bytecode: &vs,
            gs_bytecode: None,
            fs_bytecode: &fs,
            topology: Maxwell3dTopology::TriangleList,
            vertex_layout: &layout,
            vertex_buffers: &[(0, &verts)],
            cbufs: &[],
            viewport: Maxwell3dViewport {
                x: 0.0,
                y: 0.0,
                width: 4.0,
                height: 4.0,
                min_depth: 0.0,
                max_depth: 1.0,
            },
            scissor: Maxwell3dScissor {
                x: 0,
                y: 0,
                width: 4,
                height: 4,
            },
            depth_state,
            stencil_state,
            blend_state: BlendState::default(),
            rasterizer_state: RasterizerState::default(),
        };
        let init_color = vec![0u8; 4 * 4 * 4];
        let init_depth = encode_f32s(&[1.0f32; 16]);
        let init_stencil = vec![0x11u8; 16];
        let out = session
            .execute_draw_fused(super::FusedDrawRequest {
                initial_rt_pixels: &[init_color],
                depth_format: MaxwellDepthFormat::D32SfloatS8Uint,
                initial_depth: Some(&init_depth),
                depth_u24_high_byte_zeroed: false,
                initial_stencil: Some(&init_stencil),
                textures: &[],
                heap: None,
                desc: &desc,
                tessellation: None,
                extra_blend_states: &[],
                ssbos: &[],
                shared_ssbos: &[],
                storage_images: &[],
                kind: super::DrawKind::Arrays {
                    vertex_count: 3,
                    instance_count: 1,
                    first_vertex: 0,
                    first_instance: 0,
                },
                readback_color_count: 1,
                readback_depth: true,
                readback_stencil: true,
                readback_rt_bufs: Vec::new(),
                readback_depth_buf: None,
                readback_stencil_buf: None,
            })
            .unwrap();

        assert_eq!(out.color_raw.len(), 1);
        assert_eq!(pixel_at(&out.color_raw[0], 4, 1, 1), [0, 255, 0, 255]);
        let depth_bytes = out.depth.unwrap();
        let d0 = f32::from_le_bytes(depth_bytes[0..4].try_into().unwrap());
        assert!((d0 - 0.25).abs() < 1e-4, "expected depth 0.25, got {d0}");
        let stencil_bytes = out.stencil.unwrap();
        assert_eq!(stencil_bytes, vec![0x5Au8; 16]);
        session.finish().unwrap();
    }

    #[test]
    fn fused_draw_failure_does_not_mark_unsubmitted_texture_as_cached() {
        let mut session = new_session(2, 2, PixelFormat::Rgba8Unorm);
        let vs = vs_pos_uv();
        let fs = fs_sample_texs_slot0();
        let verts = encode_f32s(&[
            -1.0, -1.0, 0.0, 1.0, 0.5, 0.5, //
            3.0, -1.0, 0.0, 1.0, 0.5, 0.5, //
            -1.0, 3.0, 0.0, 1.0, 0.5, 0.5,
        ]);
        let layout = pos_uv_layout();
        let tex_pixels = [64u8, 192, 128, 255].repeat(4);
        let tex_upload = Maxwell3dTextureUpload {
            vk_format: vk::Format::R8G8B8A8_UNORM,
            is_bc: false,
            aspect: vk::ImageAspectFlags::COLOR,
            target: viberden_shader::TexTarget::Color2D,
            width: 2,
            height: 2,
            depth: 1,
            array_layers: 1,
            mip_levels: 1,
            swizzle: [vk::ComponentSwizzle::IDENTITY; 4],
            mip_regions: vec![Maxwell3dMipCopyRegion {
                mip_level: 0,
                width: 2,
                height: 2,
                depth: 1,
                buffer_offset: 0,
                buffer_row_length: 0,
                buffer_image_height: 0,
            }],
            data: &tex_pixels,
            sampler: Maxwell3dSamplerConfig::default(),
        };
        let desc = Maxwell3dDrawDesc {
            vs_bytecode: &vs,
            gs_bytecode: None,
            fs_bytecode: &fs,
            topology: Maxwell3dTopology::TriangleList,
            vertex_layout: &layout,
            vertex_buffers: &[(0, &verts)],
            cbufs: &[],
            viewport: Maxwell3dViewport {
                x: 0.0,
                y: 0.0,
                width: 2.0,
                height: 2.0,
                min_depth: 0.0,
                max_depth: 1.0,
            },
            scissor: Maxwell3dScissor {
                x: 0,
                y: 0,
                width: 2,
                height: 2,
            },
            depth_state: DepthState::default(),
            stencil_state: StencilState::default(),
            blend_state: BlendState::default(),
            rasterizer_state: RasterizerState::default(),
        };

        // Draw 1: `initial_rt_pixels` empty on uninitialized RT -> fails AFTER `prepare_fused_texture_uploads`
        // and BEFORE `submit_and_wait`. Texture with `content_id = 42` must NOT be marked cached.
        let err = session.execute_draw_fused(super::FusedDrawRequest {
            initial_rt_pixels: &[],
            depth_format: MaxwellDepthFormat::D32SfloatS8Uint,
            initial_depth: None,
            depth_u24_high_byte_zeroed: false,
            initial_stencil: None,
            textures: &[(ShaderStage::Fragment, 0, tex_upload.clone(), 42)],
            heap: None,
            desc: &desc,
            tessellation: None,
            extra_blend_states: &[],
            ssbos: &[],
            shared_ssbos: &[],
            storage_images: &[],
            kind: super::DrawKind::Arrays {
                vertex_count: 3,
                instance_count: 1,
                first_vertex: 0,
                first_instance: 0,
            },
            readback_color_count: 0,
            readback_depth: false,
            readback_stencil: false,
            readback_rt_bufs: Vec::new(),
            readback_depth_buf: None,
            readback_stencil_buf: None,
        });
        assert!(err.is_err());

        // Draw 2: valid draw with same `content_id = 42` must upload and sample `[64, 192, 128, 255]`.
        let init_color = vec![0u8; 2 * 2 * 4];
        let out = session
            .execute_draw_fused(super::FusedDrawRequest {
                initial_rt_pixels: &[init_color],
                depth_format: MaxwellDepthFormat::D32SfloatS8Uint,
                initial_depth: None,
                depth_u24_high_byte_zeroed: false,
                initial_stencil: None,
                textures: &[(ShaderStage::Fragment, 0, tex_upload, 42)],
                heap: None,
                desc: &desc,
                tessellation: None,
                extra_blend_states: &[],
                ssbos: &[],
                shared_ssbos: &[],
                storage_images: &[],
                kind: super::DrawKind::Arrays {
                    vertex_count: 3,
                    instance_count: 1,
                    first_vertex: 0,
                    first_instance: 0,
                },
                readback_color_count: 1,
                readback_depth: false,
                readback_stencil: false,
                readback_rt_bufs: Vec::new(),
                readback_depth_buf: None,
                readback_stencil_buf: None,
            })
            .unwrap();
        assert_eq!(pixel_at(&out.color_raw[0], 2, 0, 0), [64, 192, 128, 255]);
        session.finish().unwrap();
    }

    #[test]
    fn vertex_buffer_size_clamp_prevents_stale_upload_ring_reads() {
        let policies = PolicySet::resolve(&[], None).effective;
        let ctx = VkHeadlessContext::new(&VkHeadlessConfig {
            require_validation: true,
            extra_instance_extensions: Vec::new(),
            extra_device_extensions: Vec::new(),
            device_name_filter: None,
        })
        .unwrap();
        let robust2 = ctx.robust_buffer_access2_enabled();
        let cfg = Maxwell3dSessionConfig::from_policy_set(4, 4, PixelFormat::Rgba8Unorm, &policies);
        let mut session = Maxwell3dVkSession::new(ctx, &cfg).unwrap();

        let vs = vs_cbuf_transform_and_color();
        let fs = fs_interpolated_color();
        let layout = Maxwell3dVertexLayout {
            streams: vec![
                Maxwell3dVertexStreamLayout::vertex(0, 16),
                Maxwell3dVertexStreamLayout::vertex(1, 4),
            ],
            attributes: vec![
                Maxwell3dVertexAttribute {
                    location: 0,
                    binding: 0,
                    format: Maxwell3dVertexFormat::Float4,
                    offset: 0,
                },
                Maxwell3dVertexAttribute {
                    location: 1,
                    binding: 1,
                    format: Maxwell3dVertexFormat::Unorm8x4,
                    offset: 0,
                },
            ],
        };
        let positions = encode_f32s(&[
            -1.0, -1.0, 0.0, 1.0, // v0: bottom-left
            3.0, -1.0, 0.0, 1.0, // v1: far right
            -1.0, 3.0, 0.0, 1.0, // v2: far top
        ]);
        let colors_3 = [
            0u8, 255, 0, 255, //
            0, 255, 0, 255, //
            0, 255, 0, 255, //
        ];
        let vs_cbuf_bytes = encode_f32s(&[0.0, 1.0, 0.0, 0.0]);
        let cbufs = [(ShaderStage::Vertex, 0u32, vs_cbuf_bytes.as_slice())];
        let vbs_draw1 = [(0, positions.as_slice()), (1, colors_3.as_slice())];
        let desc1 = Maxwell3dDrawDesc {
            vs_bytecode: &vs,
            gs_bytecode: None,
            fs_bytecode: &fs,
            topology: Maxwell3dTopology::TriangleList,
            vertex_layout: &layout,
            vertex_buffers: &vbs_draw1,
            cbufs: &cbufs,
            viewport: Maxwell3dViewport::full_target(4, 4).unwrap(),
            scissor: Maxwell3dScissor::full_target(4, 4),
            depth_state: DepthState::default(),
            stencil_state: StencilState::default(),
            blend_state: BlendState::default(),
            rasterizer_state: RasterizerState::default(),
        };

        // Draw 1: populates the upload ring with 3 green vertices on binding 1.
        session.clear_color([0.0, 0.0, 0.0, 1.0]).unwrap();
        session.draw_arrays(&desc1, 3, 0).unwrap();
        let px1 = session.readback_color_raw().unwrap();
        assert_eq!(pixel_at(&px1, 4, 0, 0), [0, 255, 0, 255]);
        assert_eq!(pixel_at(&px1, 4, 3, 0), [0, 255, 0, 255]);

        // Draw 2: reuses the reset upload ring with only 1 vertex on binding 1, but draws 3 vertices.
        // `cmd_bind_vertex_buffers2` size clamping must prevent vertices 1 & 2 from reading draw 1 bytes.
        let colors_1 = [0u8, 255, 0, 255];
        let vbs_draw2 = [(0, positions.as_slice()), (1, colors_1.as_slice())];
        let desc2 = Maxwell3dDrawDesc {
            vertex_buffers: &vbs_draw2,
            ..desc1
        };
        session
            .clear_color([10.0 / 255.0, 20.0 / 255.0, 30.0 / 255.0, 40.0 / 255.0])
            .unwrap();
        session.draw_arrays(&desc2, 3, 0).unwrap();
        let px2 = session.readback_color_raw().unwrap();
        let corner_right = pixel_at(&px2, 4, 3, 0);
        assert_ne!(
            corner_right,
            [0, 255, 0, 255],
            "OOB vertices must not read stale green bytes from draw 1 in upload ring"
        );
        assert!(
            corner_right[1] < 180,
            "expected interpolated OOB vertex green < 180, got {corner_right:?}"
        );
        let _ = robust2;
        session.finish().unwrap();
    }

    #[test]
    fn fused_draw_deduplicates_pending_textures_on_two_slots() {
        let mut session = new_session(2, 2, PixelFormat::Rgba8Unorm);
        let vs = vs_passthrough_pos();
        let fs = fs_solid_color(1.0, 1.0, 1.0, 1.0);
        let layout = pos_only_layout();
        let verts = fullscreen_triangle_verts();
        let desc = Maxwell3dDrawDesc {
            vs_bytecode: &vs,
            gs_bytecode: None,
            fs_bytecode: &fs,
            topology: Maxwell3dTopology::TriangleList,
            vertex_layout: &layout,
            vertex_buffers: &[(0, &verts)],
            cbufs: &[],
            viewport: Maxwell3dViewport::full_target(2, 2).unwrap(),
            scissor: Maxwell3dScissor::full_target(2, 2),
            depth_state: DepthState::default(),
            stencil_state: StencilState::default(),
            blend_state: BlendState::default(),
            rasterizer_state: RasterizerState::default(),
        };
        let tex_pixels = [11u8, 22, 33, 255].repeat(4);
        let tex_upload = Maxwell3dTextureUpload {
            width: 2,
            height: 2,
            depth: 1,
            array_layers: 1,
            mip_levels: 1,
            target: viberden_shader::TexTarget::Color2D,
            is_bc: false,
            vk_format: vk::Format::R8G8B8A8_UNORM,
            aspect: vk::ImageAspectFlags::COLOR,
            swizzle: [
                vk::ComponentSwizzle::R,
                vk::ComponentSwizzle::G,
                vk::ComponentSwizzle::B,
                vk::ComponentSwizzle::A,
            ],
            mip_regions: vec![Maxwell3dMipCopyRegion {
                mip_level: 0,
                width: 2,
                height: 2,
                depth: 1,
                buffer_offset: 0,
                buffer_row_length: 0,
                buffer_image_height: 0,
            }],
            data: &tex_pixels,
            sampler: Maxwell3dSamplerConfig::default(),
        };
        let init_color = vec![0u8; 2 * 2 * 4];
        session
            .execute_draw_fused(super::FusedDrawRequest {
                initial_rt_pixels: &[init_color],
                depth_format: MaxwellDepthFormat::D32SfloatS8Uint,
                initial_depth: None,
                depth_u24_high_byte_zeroed: false,
                initial_stencil: None,
                textures: &[
                    (ShaderStage::Fragment, 0, tex_upload.clone(), 0xD2D2_0001),
                    (ShaderStage::Fragment, 1, tex_upload, 0xD2D2_0001),
                ],
                heap: None,
                desc: &desc,
                tessellation: None,
                extra_blend_states: &[],
                ssbos: &[],
                shared_ssbos: &[],
                storage_images: &[],
                kind: super::DrawKind::Arrays {
                    vertex_count: 3,
                    instance_count: 1,
                    first_vertex: 0,
                    first_instance: 0,
                },
                readback_color_count: 1,
                readback_depth: false,
                readback_stencil: false,
                readback_rt_bufs: Vec::new(),
                readback_depth_buf: None,
                readback_stencil_buf: None,
            })
            .unwrap();

        assert_eq!(session.resident_textures.len(), 1);
        let b0 = session
            .bound_textures
            .get(&(ShaderStage::Fragment.as_u8(), 0))
            .unwrap();
        let b1 = session
            .bound_textures
            .get(&(ShaderStage::Fragment.as_u8(), 1))
            .unwrap();
        assert_eq!(b0.image, b1.image);
        assert!(
            session
                .resident_textures
                .values()
                .any(|r| r.image.image == b0.image)
        );
        session.finish().unwrap();
    }

    #[test]
    fn fused_draw_content_id_zero_uses_transient_without_evicting_lru() {
        let mut session = new_session(2, 2, PixelFormat::Rgba8Unorm);
        let vs = vs_passthrough_pos();
        let fs = fs_solid_color(1.0, 1.0, 1.0, 1.0);
        let layout = pos_only_layout();
        let verts = fullscreen_triangle_verts();
        let desc = Maxwell3dDrawDesc {
            vs_bytecode: &vs,
            gs_bytecode: None,
            fs_bytecode: &fs,
            topology: Maxwell3dTopology::TriangleList,
            vertex_layout: &layout,
            vertex_buffers: &[(0, &verts)],
            cbufs: &[],
            viewport: Maxwell3dViewport::full_target(2, 2).unwrap(),
            scissor: Maxwell3dScissor::full_target(2, 2),
            depth_state: DepthState::default(),
            stencil_state: StencilState::default(),
            blend_state: BlendState::default(),
            rasterizer_state: RasterizerState::default(),
        };
        let tex_pixels = [44u8, 55, 66, 255].repeat(4);
        let tex_upload = Maxwell3dTextureUpload {
            width: 2,
            height: 2,
            depth: 1,
            array_layers: 1,
            mip_levels: 1,
            target: viberden_shader::TexTarget::Color2D,
            is_bc: false,
            vk_format: vk::Format::R8G8B8A8_UNORM,
            aspect: vk::ImageAspectFlags::COLOR,
            swizzle: [
                vk::ComponentSwizzle::R,
                vk::ComponentSwizzle::G,
                vk::ComponentSwizzle::B,
                vk::ComponentSwizzle::A,
            ],
            mip_regions: vec![Maxwell3dMipCopyRegion {
                mip_level: 0,
                width: 2,
                height: 2,
                depth: 1,
                buffer_offset: 0,
                buffer_row_length: 0,
                buffer_image_height: 0,
            }],
            data: &tex_pixels,
            sampler: Maxwell3dSamplerConfig::default(),
        };

        // Seed resident LRU with one keyed texture.
        session
            .upload_texture_with_content_id(ShaderStage::Fragment, 0, &tex_upload, 0xD4D4_0001)
            .unwrap();
        assert_eq!(session.resident_textures.len(), 1);
        let keyed_res_key = super::ResidentTextureKey::from_upload(0, 1, 0xD4D4_0001, &tex_upload);

        // Draw with `content_id == 0`: must go into `transient_textures`, never `resident_textures`.
        let init_color = vec![0u8; 2 * 2 * 4];
        session
            .execute_draw_fused(super::FusedDrawRequest {
                initial_rt_pixels: &[init_color],
                depth_format: MaxwellDepthFormat::D32SfloatS8Uint,
                initial_depth: None,
                depth_u24_high_byte_zeroed: false,
                initial_stencil: None,
                textures: &[(ShaderStage::Fragment, 0, tex_upload, 0)],
                heap: None,
                desc: &desc,
                tessellation: None,
                extra_blend_states: &[],
                ssbos: &[],
                shared_ssbos: &[],
                storage_images: &[],
                kind: super::DrawKind::Arrays {
                    vertex_count: 3,
                    instance_count: 1,
                    first_vertex: 0,
                    first_instance: 0,
                },
                readback_color_count: 1,
                readback_depth: false,
                readback_stencil: false,
                readback_rt_bufs: Vec::new(),
                readback_depth_buf: None,
                readback_stencil_buf: None,
            })
            .unwrap();

        assert_eq!(session.resident_textures.len(), 1);
        assert!(session.resident_textures.contains_key(&keyed_res_key));
        assert!(session.bound_textures.is_empty());
        session.finish().unwrap();
    }

    #[test]
    fn sampler_cache_evicts_lru_beyond_max_resident_samplers() {
        let mut session = new_session(2, 2, PixelFormat::Rgba8Unorm);
        let bound_cfg = Maxwell3dSamplerConfig {
            mip_lod_bias_bits: 0.0_f32.to_bits(),
            ..Default::default()
        };
        let bound_sampler = session.get_or_create_sampler(bound_cfg).unwrap();
        session.bound_textures.insert(
            (ShaderStage::Fragment.as_u8(), 0),
            crate::maxwell_3d_state::BoundTextureSlot {
                image: vk::Image::null(),
                view: vk::ImageView::null(),
                sampler: bound_sampler,
                layout: vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
            },
        );

        for i in 1..=super::MAX_RESIDENT_SAMPLERS {
            let cfg = Maxwell3dSamplerConfig {
                mip_lod_bias_bits: (f32::from(u16::try_from(i).unwrap()) * 0.001).to_bits(),
                ..Default::default()
            };
            let _ = session.get_or_create_sampler(cfg).unwrap();
        }

        assert_eq!(session.sampler_cache.len(), super::MAX_RESIDENT_SAMPLERS);
        assert!(
            session.sampler_cache.contains_key(&bound_cfg),
            "currently bound sampler must not be evicted"
        );
        session.finish().unwrap();
    }

    #[test]
    fn switch2_pipeline_key_distinguishes_shader_isa_and_normalizes_alpha_test_ref() {
        use viberden_shader::{AlphaTestConfig, AlphaTestFunc, ShaderIsa};

        let vs = vs_passthrough_pos();
        let fs = fs_solid_color(1.0, 0.0, 0.0, 1.0);
        let lim = test_device_limits();
        let tc = viberden_shader::TranslateConfig::default();
        let vl = pos_only_layout();
        let fmts = [MaxwellRtFormat::A8B8G8R8Unorm];
        let blends = [BlendState::default()];

        // 1. ShaderIsa::Maxwell vs ShaderIsa::Ampere must never collide in Maxwell3dPipelineKey.
        let k_maxwell = compute_pipeline_key(
            &vs,
            &fs,
            &fmts,
            MaxwellDepthFormat::D32SfloatS8Uint,
            Maxwell3dTopology::TriangleList,
            &vl,
            DepthState::default(),
            StencilState::default(),
            &blends,
            RasterizerState {
                shader_isa: ShaderIsa::Maxwell,
                ..RasterizerState::default()
            },
            &lim,
            &tc,
        )
        .unwrap();
        let k_ampere = compute_pipeline_key(
            &vs,
            &fs,
            &fmts,
            MaxwellDepthFormat::D32SfloatS8Uint,
            Maxwell3dTopology::TriangleList,
            &vl,
            DepthState::default(),
            StencilState::default(),
            &blends,
            RasterizerState {
                shader_isa: ShaderIsa::Ampere,
                ..RasterizerState::default()
            },
            &lim,
            &tc,
        )
        .unwrap();
        assert_eq!(k_maxwell.isa, ShaderIsa::Maxwell);
        assert_eq!(k_ampere.isa, ShaderIsa::Ampere);
        assert_ne!(k_maxwell, k_ampere);
        assert_ne!(k_maxwell.vs_cache_key, k_ampere.vs_cache_key);
        assert_ne!(k_maxwell.fs_cache_key, k_ampere.fs_cache_key);

        // 2. alpha_test_ref must be normalized/zeroed when alpha test is disabled (Always/Never)
        //    to prevent shader rebuild storms on Switch 2 (Vibeden commit 0b1ba0db).
        let k_at_always_a = compute_pipeline_key(
            &vs,
            &fs,
            &fmts,
            MaxwellDepthFormat::D32SfloatS8Uint,
            Maxwell3dTopology::TriangleList,
            &vl,
            DepthState::default(),
            StencilState::default(),
            &blends,
            RasterizerState {
                alpha_test: Some(AlphaTestConfig {
                    func: AlphaTestFunc::Always,
                    ref_bits: 0.25_f32.to_bits(),
                }),
                ..RasterizerState::default()
            },
            &lim,
            &tc,
        )
        .unwrap();
        let k_at_always_b = compute_pipeline_key(
            &vs,
            &fs,
            &fmts,
            MaxwellDepthFormat::D32SfloatS8Uint,
            Maxwell3dTopology::TriangleList,
            &vl,
            DepthState::default(),
            StencilState::default(),
            &blends,
            RasterizerState {
                alpha_test: Some(AlphaTestConfig {
                    func: AlphaTestFunc::Always,
                    ref_bits: 0.75_f32.to_bits(),
                }),
                ..RasterizerState::default()
            },
            &lim,
            &tc,
        )
        .unwrap();
        assert_eq!(k_at_always_a, k_maxwell);
        assert_eq!(k_at_always_b, k_maxwell);
        assert_eq!(k_at_always_a.rasterizer_state.alpha_test, None);

        let k_at_never_a = compute_pipeline_key(
            &vs,
            &fs,
            &fmts,
            MaxwellDepthFormat::D32SfloatS8Uint,
            Maxwell3dTopology::TriangleList,
            &vl,
            DepthState::default(),
            StencilState::default(),
            &blends,
            RasterizerState {
                alpha_test: Some(AlphaTestConfig {
                    func: AlphaTestFunc::Never,
                    ref_bits: 0.25_f32.to_bits(),
                }),
                ..RasterizerState::default()
            },
            &lim,
            &tc,
        )
        .unwrap();
        let k_at_never_b = compute_pipeline_key(
            &vs,
            &fs,
            &fmts,
            MaxwellDepthFormat::D32SfloatS8Uint,
            Maxwell3dTopology::TriangleList,
            &vl,
            DepthState::default(),
            StencilState::default(),
            &blends,
            RasterizerState {
                alpha_test: Some(AlphaTestConfig {
                    func: AlphaTestFunc::Never,
                    ref_bits: 0.75_f32.to_bits(),
                }),
                ..RasterizerState::default()
            },
            &lim,
            &tc,
        )
        .unwrap();
        assert_eq!(k_at_never_a, k_at_never_b);
        assert_eq!(
            k_at_never_a.rasterizer_state.alpha_test,
            Some(AlphaTestConfig {
                func: AlphaTestFunc::Never,
                ref_bits: 0,
            })
        );
    }

    #[test]
    fn switch2_tic_format_42_x8z24_maps_to_depth() {
        use super::{map_tic_format_to_vk, tic_format_aspect};
        use viberden_hw_spec::maxwell::{ComponentType, TextureFormat};

        let u = ComponentType::Unorm;
        let ui = ComponentType::Uint;
        let tf = TextureFormat::from_raw(42).unwrap();
        assert_eq!(tf.raw(), 0x2A);
        assert_eq!(tic_format_aspect(tf), vk::ImageAspectFlags::DEPTH);
        for ct in [[u, u, u, u], [u, ui, ui, ui], [u, ui, u, u]] {
            assert_eq!(
                map_tic_format_to_vk(tf, ct, false),
                Ok(vk::Format::D32_SFLOAT)
            );
            assert!(map_tic_format_to_vk(tf, ct, true).is_err());
        }
        assert!(map_tic_format_to_vk(tf, [ui, ui, ui, ui], false).is_err());
    }
}
