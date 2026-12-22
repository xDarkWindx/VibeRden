//! Real Maxwell 3D Vulkan 1.3+ graphics pipeline, `viberden-shader` SPIR-V consumer,
//! descriptor set 0 std140 cbuf binding, and offscreen clear/draw/readback session
//! (`unsafe-island`, `docs/architecture.md` §8.3, §8.4, §8.6.1).
//!
//! All `ash::vk::*` handles remain private or `pub(crate)`; every `unsafe` block holds at most
//! one Vulkan operation with an explicit `// SAFETY:` invariant.

use std::collections::{BTreeMap, HashSet};
use std::fmt;
use std::marker::PhantomData;
use std::ops::BitOr;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::time::Instant;

use ash::vk;
use ash::vk::{
    AccessFlags as Acc, BufferUsageFlags as BufUse, ImageLayout as Lay, MemoryPropertyFlags as Mpf,
    PipelineStageFlags as Stg,
};
use viberden_gpu_core::PixelFormat;
use viberden_hw_spec::maxwell::{
    ComponentType, MaxwellRtFormat, MaxwellZetaFormat, RenderTargetNumericClass, TextureFormat,
};
use viberden_policy::{
    DepthD24EarlyZMode, GpuProfileConfig, GpuResidencyMode, PolicyId, PolicySet,
};
use viberden_session::{DisplayConfig, Extent2D, ResolutionScale};
use viberden_shader::{
    AttrId, BINDING_PLAN_VERSION, BindingClass, BindingPlanEntry, CbufBinding, ColorOutputType,
    DRAW_INSTANCE_OFFSET_PUSH_CONSTANT, DeviceCaps as ShaderDeviceCaps, GeometryInputTopology,
    MAX_SSBO_BIND_RANGE, MAXWELL_HEADER_BYTES, MaxwellHeader, ResourceAccess, ShaderBytecodeDigest,
    ShaderCacheKey, ShaderError, ShaderIsa, ShaderStage, SsboBinding, TranslateConfig,
    TranslateResult, XfbConfig, build_binding_plan, resolve_descriptor_binding, translate_to_spirv,
    validate_spirv_structure,
};
use viberden_types::{ContentEpoch, GpuFenceSeq, ImageHandle, PageIndex};

use crate::bindless_heap::{BindlessHeap, HEAP_BIND_STAGE, HeapImageSlot};
use crate::cache_budget::{CacheBudget, collect_lru};
use crate::cmd_ops::{
    WaitOutcome, classify_wait_result, cmd_image_barrier, normalize_present_readback_rgba8,
    wait_timeline_semaphore_raw,
};
use crate::context_probe::vk_err;
use crate::gpu_profiler::GpuProfiler;
use crate::kepler_compute_sink::{
    storage_image_linear_vk_format, validate_storage_image_format_compat_with_caps,
};
use crate::maxwell_3d_pool::{
    DEFAULT_MAX_COMPILED_PIPELINES, MAX_PREFETCH_QUEUE_DEPTH, PipelineCompilePool,
    ShaderBuildCounters,
};
use crate::maxwell_3d_state::{
    BlendFactor, BlendOp, BlendState, BoundTexFastHit, BoundTextureSlot, DEPTH_LAYERS,
    DepthBiasMode, DepthBiasParams, DepthState, MAX_TEXTURE_2D_SLOTS, Maxwell3dAddressMode,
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
    FxHashMap, FxHashSet, IDENTITY_SWIZZLE, ResidentSurfaceEntry, ResidentSurfaceKey,
    ResidentSurfacePackingMeta, ResidentSurfaceTable, ResidentSurfaceViewKey, ranges_overlap,
};
use crate::resources::{
    VkBufferEntry, VkTransferImage, VkUploadStreamRing, compatible_formats_for,
    create_2d_array_image_mutable_with_formats, create_2d_image_and_mem,
    create_2d_image_and_mem_with_samples, create_2d_image_mutable_with_formats,
    create_2d_mip_array_image_mutable_with_flags, dev_handles,
};
use crate::shaders::validate_spirv_words;
use crate::swapchain::WindowSwapchainParams;
use crate::window_presenter::{PresentedScreenshot, SwapchainPresentStats, WindowSwapchainCore};
use crate::{ValidationReport, VkBackendError as E, VkHeadlessContext};

/// Resident depth surface, its depth and stencil upload buffers, and its extent.
type ZetaUpload = (
    ImageHandle,
    Option<vk::Buffer>,
    Option<vk::Buffer>,
    u32,
    u32,
);

/// An eager SSBO readback once its staging buffer exists.
type StagedEagerReadback = (u64, Vec<(usize, usize, u64)>, u64, u64, u64, VkBufferEntry);

/// Content id, source buffer, `(start, end, staging offset)` copies and sizes of an eager SSBO readback.
type EagerReadbackJob = (u64, vk::Buffer, Vec<(usize, usize, u64)>, u64, u64, u64);

/// Source surface, destination image, aspect, level, layer, extent, and the layouts of one mip chain copy.
type MipChainCopy = (
    ResidentSurfaceKey,
    vk::Image,
    vk::ImageAspectFlags,
    u32,
    u32,
    u32,
    u32,
    vk::ImageLayout,
    vk::ImageLayout,
);

/// Content id of an SSBO and the `(offset, bytes)` spans the GPU changed.
pub(crate) type SsboReadback = (u64, Vec<(usize, Vec<u8>)>);

/// Content id, source buffer, dirty `start..end` and staging offset of one SSBO copy.
type DirtyCopyJob = (u64, vk::Buffer, usize, usize, u64);

/// A surface that just became dirty on the GPU and the physical `(start, len)` ranges behind it.
pub(crate) type DirtySurfaceRanges = (u64, Arc<[(u64, u64)]>);

/// A resident surface that backs one mip level, then its level, layer, width and height.
pub(crate) type MipChainSlice = (ResidentSurfaceKey, u32, u32, u32, u32);

/// Highest non-restart index of a draw: outer `None` is not scanned, inner `None` is no such index.
pub(crate) type MaxIndexScan = Option<Option<u32>>;

/// Uploaded constant buffers by content id and size.
type UniformKeepCache = FxHashMap<(u64, u64), (vk::Buffer, u64)>;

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
    TriangleFan,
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
            0x6 => Ok(Self::TriangleFan),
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
            Self::TriangleFan => vk::PrimitiveTopology::TRIANGLE_FAN,
            Self::Patches => vk::PrimitiveTopology::PATCH_LIST,
        }
    }

    /// Maps the draw primitive topology to the SPIR-V / Vulkan Geometry Shader input topology.
    #[must_use]
    pub const fn to_geometry_input_topology(self) -> GeometryInputTopology {
        match self {
            Self::PointList => GeometryInputTopology::Points,
            Self::LineList | Self::LineStrip => GeometryInputTopology::Lines,
            Self::TriangleList | Self::TriangleStrip | Self::TriangleFan | Self::Patches => {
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
    /// Host `VkPhysicalDeviceLimits::maxDescriptorSetUniformBuffersDynamic`.
    pub max_descriptor_set_uniform_buffers_dynamic: u32,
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
    /// Whether Vulkan 1.2 `shaderFloat16` is enabled.
    pub shader_float16: bool,
    /// Whether Vulkan 1.2 `shaderDenormFlushToZeroFloat32` is supported.
    pub shader_fp32_denorm_flush: bool,
    /// Whether `VK_EXT_depth_bias_control` (`leastRepresentableValueForceUnormRepresentation`) is
    /// enabled, allowing UNORM24-compatible depth bias on emulated D24-via-D32 attachments.
    pub depth_bias_force_unorm: bool,
    /// Whether `VK_EXT_transform_feedback` (`transformFeedback`) is enabled.
    pub transform_feedback: bool,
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
            shader_float16: false,
            shader_fp32_denorm_flush: false,
            depth_bias_force_unorm: false,
            transform_feedback: false,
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
        if min_align > UBO_RING_ALIGN {
            min_align.next_power_of_two()
        } else {
            UBO_RING_ALIGN
        }
    }

    /// Converts physical-device SSBO/atomic capabilities into [`ShaderDeviceCaps`] for translation.
    #[must_use]
    pub const fn to_shader_device_caps(&self) -> ShaderDeviceCaps {
        ShaderDeviceCaps {
            supports_float16: self.shader_float16,
            supports_int8: false,
            supports_buffer_device_address: false,
            supports_descriptor_indexing: false,
            supports_mesh_shader: false,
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
        let mut props2 = vk::PhysicalDeviceProperties2::default()
            .push_next(&mut subgroup_props)
            .push_next(&mut subgroup_size_ctrl)
            .push_next(&mut vk12_props);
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
        out.shader_float16 = context.shader_float16_enabled();
        out.shader_fp32_denorm_flush = vk12_props.shader_denorm_flush_to_zero_float32 == vk::TRUE;
        out.depth_bias_force_unorm = context.depth_bias_force_unorm_enabled();
        out.transform_feedback = context.transform_feedback_enabled();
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
        let mut seen_bindings_mask = 0u64;
        let mut seen_bindings_overflow: Option<FxHashSet<u32>> = None;
        for stream in &self.streams {
            if stream.binding < 64 {
                let bit = 1u64 << stream.binding;
                if (seen_bindings_mask & bit) != 0 {
                    return Err(E::RecorderStateViolation("duplicate_vertex_stream_binding"));
                }
                seen_bindings_mask |= bit;
            } else if !seen_bindings_overflow
                .get_or_insert_with(FxHashSet::default)
                .insert(stream.binding)
            {
                return Err(E::RecorderStateViolation("duplicate_vertex_stream_binding"));
            }
        }
        let mut seen_locs_mask = 0u64;
        let mut seen_locs_overflow: Option<FxHashSet<u32>> = None;
        for attr in &self.attributes {
            if attr.location < 64 {
                let bit = 1u64 << attr.location;
                if (seen_locs_mask & bit) != 0 {
                    return Err(E::RecorderStateViolation("duplicate_vertex_attr_location"));
                }
                seen_locs_mask |= bit;
            } else if !seen_locs_overflow
                .get_or_insert_with(FxHashSet::default)
                .insert(attr.location)
            {
                return Err(E::RecorderStateViolation("duplicate_vertex_attr_location"));
            }
            let stream = self
                .streams
                .iter()
                .find(|s| s.binding == attr.binding)
                .ok_or(E::RecorderStateViolation("vertex_attr_missing_stream"))?;
            let end = attr
                .offset
                .checked_add(attr.format.byte_size())
                .ok_or(E::RecorderStateViolation("vertex_attr_offset_overflow"))?;
            // Vulkan 1.3 and Tegra Maxwell explicitly allow `stride == 0` for constant/repeating
            // vertex streams; bounds checks still enforce `vb.len() >= attr.offset + size`.
            if stream.stride != 0 && end > stream.stride {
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
pub const MAX_PIPELINE_CACHE_BYTES: usize = 256 * 1024 * 1024;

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
    #[cfg(windows)]
    let reparse_point = {
        use std::os::windows::fs::MetadataExt as _;
        const FILE_ATTRIBUTE_REPARSE_POINT: u32 = 0x0400;
        (meta.file_attributes() & FILE_ATTRIBUTE_REPARSE_POINT) != 0
    };
    #[cfg(not(windows))]
    let reparse_point = false;
    Ok(meta.file_type().is_symlink() || reparse_point)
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
    /// Counts graphics and compute pipeline builds for the frontend's status bar.
    pub shader_builds: Arc<ShaderBuildCounters>,
    pub initial_pipeline_cache: Option<Vec<u8>>,
    pub residency_mode: GpuResidencyMode,
    /// Keep all resident GPU surfaces in `VK_IMAGE_LAYOUT_GENERAL` and emit post-pass / guest
    /// barriers (`feedback_barrier=general`), eliminating bindless `FeedbackCopy` thrashing.
    pub use_general_resident_layout: bool,
    /// GPU timestamp profiling request.
    pub gpu_profile: GpuProfileConfig,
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
            shader_builds: Arc::default(),
            initial_pipeline_cache: None,
            residency_mode: GpuResidencyMode::Exact,
            use_general_resident_layout: false,
            gpu_profile: GpuProfileConfig::default(),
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
    /// True when set 0 UBO bindings use `VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC`.
    pub(crate) use_dynamic_ubos: bool,
    pub(crate) ssbo_bindings: Vec<SsboBindingSpec>,
    pub(crate) tex2d_bindings: Vec<Tex2dBindingSpec>,
    pub(crate) storage_image_bindings: Vec<StorageImageBindingSpec>,
    /// The vertex stage reads the instance ID, so each draw pushes its
    /// [`DRAW_INSTANCE_OFFSET_PUSH_CONSTANT`].
    pub(crate) reads_instance_id: bool,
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

struct PooledFeedbackImage {
    width: u32,
    height: u32,
    mip_levels: u32,
    array_layers: u32,
    cube_compatible: bool,
    base_format: vk::Format,
    sample_count: vk::SampleCountFlags,
    image: vk::Image,
    memory: vk::DeviceMemory,
    views: FxHashMap<ResidentSurfaceViewKey, vk::ImageView>,
}

/// Persistent cached `FeedbackCopy` / crop-copy image keyed by `(surface_key, copy_w, copy_h)`.
/// Reused with zero image allocation and zero `vkCmdCopyImage` across draws while the source
/// surface's `(image_id, producer_gen)` has not changed.
struct CachedFeedbackImage {
    fb: PooledFeedbackImage,
    source_image_id: u64,
    source_producer_gen: u64,
    current_layout: vk::ImageLayout,
    last_used: u64,
}

/// Persistent cached multi-mip image assembled GPU-to-GPU from per-mip resident surfaces.
/// Only mips whose `(source_image_id, source_producer_gen)` changed are copied per draw.
struct CachedMipChainImage {
    fb: PooledFeedbackImage,
    mip_sources: Vec<(u64, u64)>,
    mip_layouts: Vec<vk::ImageLayout>,
    last_used: u64,
}

impl PooledFeedbackImage {
    fn get_or_create_view(
        &mut self,
        dev: &ash::Device,
        view_key: ResidentSurfaceViewKey,
    ) -> Res<vk::ImageView> {
        if let Some(&view) = self.views.get(&view_key) {
            return Ok(view);
        }
        let (vk_format, aspect, swizzle, view_type) = view_key;
        let view_info = vk::ImageViewCreateInfo::default()
            .image(self.image)
            .view_type(view_type)
            .format(vk_format)
            .components(vk::ComponentMapping {
                r: swizzle[0],
                g: swizzle[1],
                b: swizzle[2],
                a: swizzle[3],
            })
            .subresource_range(vk::ImageSubresourceRange {
                aspect_mask: aspect,
                base_mip_level: 0,
                level_count: self.mip_levels.max(1),
                base_array_layer: 0,
                layer_count: self.array_layers.max(1),
            });
        // SAFETY: `dev` and `self.image` are live; `vk_format` is compatible with `self.base_format`.
        let view = unsafe { dev.create_image_view(&view_info, None) }
            .map_err(|e| vk_err("vkCreateImageView", e))?;
        self.views.insert(view_key, view);
        Ok(view)
    }

    fn destroy(mut self, dev: &ash::Device) {
        for (_, view) in self.views.drain() {
            if view != vk::ImageView::null() {
                // SAFETY: GPU work referencing `view` has completed.
                unsafe { dev.destroy_image_view(view, None) };
            }
        }
        if self.image != vk::Image::null() {
            // SAFETY: GPU work referencing `self.image` has completed.
            unsafe { dev.destroy_image(self.image, None) };
        }
        if self.memory != vk::DeviceMemory::null() {
            // SAFETY: `self.memory` is no longer bound to any live image.
            unsafe { dev.free_memory(self.memory, None) };
        }
    }
}

fn reclaim_transient_pools(
    feedback_image_pool: &mut Vec<PooledFeedbackImage>,
    depth_to_r32_pool: &mut Vec<VkBufferEntry>,
    compute_state: &mut ResidentComputeState,
    transient: &mut DrawTransient,
) {
    const MAX_POOLED_FEEDBACK_IMAGES: usize = 64;
    const MAX_POOLED_DEPTH_R32_BUFS: usize = 8;
    const MAX_COMPUTE_BUF_POOL: usize = 512;
    const MAX_COMPUTE_IMG_POOL: usize = 256;
    while let Some(fb) = transient.pooled_feedback_images.pop() {
        if feedback_image_pool.len() < MAX_POOLED_FEEDBACK_IMAGES {
            feedback_image_pool.push(fb);
        } else {
            transient.pooled_feedback_images.push(fb);
            break;
        }
    }
    while let Some(buf) = transient.pooled_depth_to_r32_bufs.pop() {
        if depth_to_r32_pool.len() < MAX_POOLED_DEPTH_R32_BUFS {
            depth_to_r32_pool.push(buf);
        } else {
            transient.pooled_depth_to_r32_bufs.push(buf);
            break;
        }
    }
    while let Some(buf) = transient.compute_ubo_bufs.pop() {
        if compute_state.ubo_pool.len() < MAX_COMPUTE_BUF_POOL {
            compute_state.ubo_pool.push(buf);
        } else {
            transient.compute_ubo_bufs.push(buf);
            break;
        }
    }
    while let Some(buf) = transient.compute_ssbo_bufs.pop() {
        if compute_state.ssbo_upload_pool.len() < MAX_COMPUTE_BUF_POOL {
            compute_state.ssbo_upload_pool.push(buf);
        } else {
            transient.compute_ssbo_bufs.push(buf);
            break;
        }
    }
    let mut keep_imgs = Vec::new();
    for mut img in transient.compute_transient_images.drain(..) {
        if let Some(staging) = img.staging.take() {
            let sp = if img.writable {
                &mut compute_state.img_readback_staging_pool
            } else {
                &mut compute_state.img_upload_staging_pool
            };
            if sp.len() < MAX_COMPUTE_BUF_POOL {
                sp.push(staging);
            } else {
                img.staging = Some(staging);
            }
        }
        if let Some(key) = img.pool_key.take()
            && compute_state.image_pool.len() < MAX_COMPUTE_IMG_POOL
        {
            compute_state.image_pool.push((
                key,
                crate::kepler_compute_sink::PooledComputeImage {
                    image: img.image,
                    memory: img.memory,
                    view: img.view,
                    sampler: img.sampler,
                },
            ));
            if let Some(staging) = img.staging.take() {
                transient.owned_buffers.push(staging);
            }
        } else {
            keep_imgs.push(img);
        }
    }
    transient.compute_transient_images = keep_imgs;
}

/// Per-slot transform feedback capture target sizing (`slot: 0..4`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct XfbBufferTarget {
    pub(crate) slot: u8,
    pub(crate) size_bytes: u32,
}

struct TransientXfbCapture {
    buffers: [Option<(u32, VkBufferEntry)>; 4],
    counter_buf: VkBufferEntry,
}

impl TransientXfbCapture {
    fn destroy(self, ctx: &VkHeadlessContext) {
        for (_, buf) in self.buffers.into_iter().flatten() {
            buf.destroy(ctx);
        }
        self.counter_buf.destroy(ctx);
    }
}

fn allocate_transient_xfb(
    ctx: &VkHeadlessContext,
    targets: &[XfbBufferTarget],
) -> Res<Option<TransientXfbCapture>> {
    if targets.is_empty() {
        return Ok(None);
    }
    let counter_buf = VkBufferEntry::create_readback(
        ctx,
        16,
        BufUse::TRANSFORM_FEEDBACK_COUNTER_BUFFER_EXT.bitor(BufUse::TRANSFER_DST),
    )?;
    if let Err(err) = counter_buf.write_host_at(0, &[0u8; 16]) {
        counter_buf.destroy(ctx);
        return Err(err);
    }
    let mut buffers: [Option<(u32, VkBufferEntry)>; 4] = [None, None, None, None];
    for t in targets {
        let slot_idx = usize::from(t.slot);
        if slot_idx >= 4 || t.size_bytes == 0 {
            for (_, buf) in buffers.into_iter().flatten() {
                buf.destroy(ctx);
            }
            counter_buf.destroy(ctx);
            return Err(E::RecorderStateViolation("invalid_xfb_buffer_target"));
        }
        let alloc_bytes = u64::from(t.size_bytes).max(4);
        let entry = match VkBufferEntry::create_readback(
            ctx,
            alloc_bytes,
            BufUse::TRANSFORM_FEEDBACK_BUFFER_EXT.bitor(BufUse::TRANSFER_SRC),
        ) {
            Ok(b) => b,
            Err(err) => {
                for (_, buf) in buffers.into_iter().flatten() {
                    buf.destroy(ctx);
                }
                counter_buf.destroy(ctx);
                return Err(err);
            }
        };
        if let Some(slot) = buffers.get_mut(slot_idx) {
            if let Some((_, old)) = slot.replace((t.size_bytes, entry)) {
                old.destroy(ctx);
            }
        } else {
            entry.destroy(ctx);
        }
    }
    Ok(Some(TransientXfbCapture {
        buffers,
        counter_buf,
    }))
}

fn cmd_begin_xfb(
    tfb_dev: &ash::ext::transform_feedback::Device,
    cb: vk::CommandBuffer,
    xfb: &TransientXfbCapture,
) {
    for (slot, opt) in xfb.buffers.iter().enumerate() {
        if let Some((sz, entry)) = opt {
            let binding = u32::try_from(slot).unwrap_or(0);
            let buf = entry.buffer;
            let off = 0u64;
            let size = u64::from(*sz);
            // SAFETY: `cb` is recording and transform feedback is inactive; `buf` has
            // `TRANSFORM_FEEDBACK_BUFFER_EXT` usage and covers at least `size` bytes, and
            // `VK_EXT_transform_feedback` was enabled on this logical device.
            unsafe {
                (tfb_dev.fp().cmd_bind_transform_feedback_buffers_ext)(
                    cb,
                    binding,
                    1,
                    &raw const buf,
                    &raw const off,
                    &raw const size,
                );
            }
        }
    }
    // SAFETY: `cb` is inside dynamic rendering with bound XFB buffers; zero counter buffers reset
    // stream-out write offsets to 0 per `VK_EXT_transform_feedback`.
    unsafe {
        (tfb_dev.fp().cmd_begin_transform_feedback_ext)(
            cb,
            0,
            0,
            std::ptr::null(),
            std::ptr::null(),
        );
    }
}

fn cmd_end_xfb(
    tfb_dev: &ash::ext::transform_feedback::Device,
    cb: vk::CommandBuffer,
    xfb: &TransientXfbCapture,
) {
    let mut active_end = 0usize;
    let mut counter_bufs = [vk::Buffer::null(); 4];
    let mut counter_offs = [0u64; 4];
    for (slot, opt) in xfb.buffers.iter().enumerate() {
        if opt.is_some() {
            if let Some(b) = counter_bufs.get_mut(slot) {
                *b = xfb.counter_buf.buffer;
            }
            if let Some(o) = counter_offs.get_mut(slot) {
                *o = u64::try_from(slot).unwrap_or(0).saturating_mul(4);
            }
            active_end = slot.saturating_add(1);
        }
    }
    let count = u32::try_from(active_end).unwrap_or(0);
    let (bufs_ptr, offs_ptr) = if count > 0 {
        (counter_bufs.as_ptr(), counter_offs.as_ptr())
    } else {
        (std::ptr::null(), std::ptr::null())
    };
    // SAFETY: `cb` is inside dynamic rendering with active transform feedback; `counter_buf` has
    // `TRANSFORM_FEEDBACK_COUNTER_BUFFER_EXT` usage and 4-byte-aligned 16-byte capacity covering
    // `count` entries.
    unsafe {
        (tfb_dev.fp().cmd_end_transform_feedback_ext)(cb, 0, count, bufs_ptr, offs_ptr);
    }
}

fn cmd_xfb_host_barrier(dev: &ash::Device, cb: vk::CommandBuffer, xfb: &TransientXfbCapture) {
    let mut bars = Vec::with_capacity(5);
    for (sz, entry) in xfb.buffers.iter().flatten() {
        bars.push(
            vk::BufferMemoryBarrier::default()
                .src_access_mask(Acc::TRANSFORM_FEEDBACK_WRITE_EXT)
                .dst_access_mask(Acc::HOST_READ)
                .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                .buffer(entry.buffer)
                .offset(0)
                .size(u64::from(*sz)),
        );
    }
    bars.push(
        vk::BufferMemoryBarrier::default()
            .src_access_mask(Acc::TRANSFORM_FEEDBACK_COUNTER_WRITE_EXT)
            .dst_access_mask(Acc::HOST_READ)
            .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
            .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
            .buffer(xfb.counter_buf.buffer)
            .offset(0)
            .size(16),
    );
    // SAFETY: `cb` is outside any render pass; publishes XFB vertex & counter writes to host reads.
    unsafe {
        dev.cmd_pipeline_barrier(
            cb,
            Stg::TRANSFORM_FEEDBACK_EXT,
            Stg::HOST,
            vk::DependencyFlags::empty(),
            &[],
            &bars,
            &[],
        );
    }
}

struct DrawTransient {
    vbs: Vec<(u32, vk::Buffer, u64, u64)>,
    ib: Option<(vk::Buffer, u64)>,
    xfb: Option<TransientXfbCapture>,
    owned_buffers: Vec<VkBufferEntry>,
    pooled_depth_to_r32_bufs: Vec<VkBufferEntry>,
    compute_ubo_bufs: Vec<VkBufferEntry>,
    compute_ssbo_bufs: Vec<VkBufferEntry>,
    compute_transient_images: Vec<crate::kepler_compute_sink::TransientImage>,
    compute_texel_buffers: Vec<crate::kepler_compute_sink::TransientTexelBuffer>,
    ssbos: Vec<(u32, bool, usize, VkBufferEntry)>,
    storage_images: Vec<TransientGraphicsStorageImage>,
    tex_stagings: Vec<VkBufferEntry>,
    retired_textures: Vec<ResidentTextureImage>,
    pending_textures: Vec<(ResidentTextureKey, ResidentTextureImage)>,
    transient_textures: Vec<ResidentTextureImage>,
    feedback_images: Vec<(vk::Image, vk::DeviceMemory, vk::ImageView)>,
    pooled_feedback_images: Vec<PooledFeedbackImage>,
    retired_surfaces: Vec<ResidentSurfaceEntry>,
    retained_pipelines: Vec<Arc<Maxwell3dVkPipeline>>,
    retired_samplers: Vec<vk::Sampler>,
    desc_pool: vk::DescriptorPool,
    extra_desc_pools: Vec<vk::DescriptorPool>,
}

impl DrawTransient {
    const fn empty() -> Self {
        Self {
            vbs: Vec::new(),
            ib: None,
            xfb: None,
            owned_buffers: Vec::new(),
            pooled_depth_to_r32_bufs: Vec::new(),
            compute_ubo_bufs: Vec::new(),
            compute_ssbo_bufs: Vec::new(),
            compute_transient_images: Vec::new(),
            compute_texel_buffers: Vec::new(),
            ssbos: Vec::new(),
            storage_images: Vec::new(),
            tex_stagings: Vec::new(),
            retired_textures: Vec::new(),
            pending_textures: Vec::new(),
            transient_textures: Vec::new(),
            feedback_images: Vec::new(),
            pooled_feedback_images: Vec::new(),
            retired_surfaces: Vec::new(),
            retained_pipelines: Vec::new(),
            retired_samplers: Vec::new(),
            desc_pool: vk::DescriptorPool::null(),
            extra_desc_pools: Vec::new(),
        }
    }

    fn merge_from(&mut self, mut other: Self) {
        self.vbs.append(&mut other.vbs);
        self.owned_buffers.append(&mut other.owned_buffers);
        self.pooled_depth_to_r32_bufs
            .append(&mut other.pooled_depth_to_r32_bufs);
        self.compute_ubo_bufs.append(&mut other.compute_ubo_bufs);
        self.compute_ssbo_bufs.append(&mut other.compute_ssbo_bufs);
        self.compute_transient_images
            .append(&mut other.compute_transient_images);
        self.compute_texel_buffers
            .append(&mut other.compute_texel_buffers);
        self.ssbos.append(&mut other.ssbos);
        self.storage_images.append(&mut other.storage_images);
        self.tex_stagings.append(&mut other.tex_stagings);
        self.retired_textures.append(&mut other.retired_textures);
        self.pending_textures.append(&mut other.pending_textures);
        self.transient_textures
            .append(&mut other.transient_textures);
        self.feedback_images.append(&mut other.feedback_images);
        self.pooled_feedback_images
            .append(&mut other.pooled_feedback_images);
        self.retired_surfaces.append(&mut other.retired_surfaces);
        self.retained_pipelines
            .append(&mut other.retained_pipelines);
        self.retired_samplers.append(&mut other.retired_samplers);
        self.extra_desc_pools.append(&mut other.extra_desc_pools);
        if other.xfb.is_some() {
            self.xfb = other.xfb.take();
        }
    }

    fn destroy(self, ctx: &VkHeadlessContext) {
        if let Ok((_, dev)) = dev_handles(ctx) {
            if self.desc_pool != vk::DescriptorPool::null() {
                // SAFETY: Caller ensures GPU work referencing descriptor sets in `self.desc_pool` has completed.
                unsafe { dev.destroy_descriptor_pool(self.desc_pool, None) };
            }
            for pool in self.extra_desc_pools {
                if pool != vk::DescriptorPool::null() {
                    // SAFETY: Caller ensures GPU work referencing descriptor sets in `pool` has completed.
                    unsafe { dev.destroy_descriptor_pool(pool, None) };
                }
            }
            for sampler in self.retired_samplers {
                if sampler != vk::Sampler::null() {
                    // SAFETY: Caller ensures GPU work referencing `sampler` has completed.
                    unsafe { dev.destroy_sampler(sampler, None) };
                }
            }
            for tex in self.retired_textures {
                tex.destroy(ctx);
            }
            for (_, tex) in self.pending_textures {
                tex.destroy(ctx);
            }
            for tex in self.transient_textures {
                tex.destroy(ctx);
            }
            for fb in self.pooled_feedback_images {
                fb.destroy(dev);
            }
            for surf in self.retired_surfaces {
                surf.destroy(dev);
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
        for img in self.compute_transient_images {
            img.destroy(ctx);
        }
        for tb in self.compute_texel_buffers {
            tb.destroy(ctx);
        }
        for buf in self.compute_ssbo_bufs {
            buf.destroy(ctx);
        }
        for buf in self.compute_ubo_bufs {
            buf.destroy(ctx);
        }
        for buf in self.pooled_depth_to_r32_bufs {
            buf.destroy(ctx);
        }
        if let Some(xfb) = self.xfb {
            xfb.destroy(ctx);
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
    let mut cfg = base.clone();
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
    rasterizer_state: &RasterizerState,
    depth_d24_early_z: DepthD24EarlyZMode,
) -> Res<(vk::Format, bool, bool)> {
    let (depth_vk_format, depth_emulated_via_d32) = resolve_host_depth_vk_format(
        depth_format,
        limits.d24_unorm_s8_supported,
        limits.d32_sfloat_s8_supported,
    )?;
    if depth_emulated_via_d32
        && rasterizer_state.depth_bias_mode == DepthBiasMode::Enabled
        && !limits.depth_bias_force_unorm
        && depth_d24_early_z == DepthD24EarlyZMode::FailOnConflict
    {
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
        | Maxwell3dTopology::TriangleFan
        | Maxwell3dTopology::Patches => mode,
    }
}

fn validate_rasterizer_extras(
    topology: Maxwell3dTopology,
    rasterizer_state: &RasterizerState,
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
            Maxwell3dTopology::LineStrip
                | Maxwell3dTopology::TriangleStrip
                | Maxwell3dTopology::TriangleFan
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

fn cmd_set_depth_bias_with_repr(
    depth_bias_ctrl: Option<&ash::ext::depth_bias_control::Device>,
    dev: &ash::Device,
    cb: vk::CommandBuffer,
    depth_bias: (f32, f32, f32),
    force_unorm: bool,
) {
    if force_unorm && let Some(ext) = depth_bias_ctrl {
        let mut repr = vk::DepthBiasRepresentationInfoEXT::default()
            .depth_bias_representation(
                vk::DepthBiasRepresentationEXT::LEAST_REPRESENTABLE_VALUE_FORCE_UNORM,
            )
            .depth_bias_exact(false);
        let info = vk::DepthBiasInfoEXT::default()
            .depth_bias_constant_factor(depth_bias.0)
            .depth_bias_clamp(depth_bias.1)
            .depth_bias_slope_factor(depth_bias.2)
            .push_next(&mut repr);
        // SAFETY: `cb` is recording, pipeline enables `DynamicState::DEPTH_BIAS`, and
        // `VK_EXT_depth_bias_control` (`depthBiasControl` +
        // `leastRepresentableValueForceUnormRepresentation`) is enabled on the device.
        unsafe { (ext.fp().cmd_set_depth_bias2_ext)(cb, &raw const info) };
    } else {
        // SAFETY: `cb` is recording and pipeline enables `DynamicState::DEPTH_BIAS`.
        unsafe { dev.cmd_set_depth_bias(cb, depth_bias.0, depth_bias.1, depth_bias.2) };
    }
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
    rasterizer_state: &RasterizerState,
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
#[cfg(test)]
pub(crate) fn stage_translate_config(
    base: &TranslateConfig,
    stage: ShaderStage,
    last_geo_stage: ShaderStage,
    rast: &RasterizerState,
    topology: Maxwell3dTopology,
) -> TranslateConfig {
    stage_translate_config_with_xfb(base, stage, last_geo_stage, rast, topology, None)
}

pub(crate) fn stage_translate_config_with_xfb(
    base: &TranslateConfig,
    stage: ShaderStage,
    last_geo_stage: ShaderStage,
    rast: &RasterizerState,
    topology: Maxwell3dTopology,
    xfb: Option<&Arc<XfbConfig>>,
) -> TranslateConfig {
    let mut cfg = base.clone();
    cfg.isa = rast.shader_isa;
    cfg.y_negate = rast.y_negate;
    cfg.unnormalized_tex_mask = match stage {
        ShaderStage::Vertex => rast.vs_unnormalized_tex_mask,
        ShaderStage::TessControl => rast.tcs_unnormalized_tex_mask,
        ShaderStage::TessEval => rast.tes_unnormalized_tex_mask,
        ShaderStage::Geometry => rast.gs_unnormalized_tex_mask,
        _ => 0,
    };
    cfg.sampled_buffer_tex_mask = match stage {
        ShaderStage::Vertex => rast.vs_sampled_buffer_tex_mask,
        ShaderStage::TessControl => rast.tcs_sampled_buffer_tex_mask,
        ShaderStage::TessEval => rast.tes_sampled_buffer_tex_mask,
        ShaderStage::Geometry => rast.gs_sampled_buffer_tex_mask,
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
        cfg.xfb = xfb.cloned();
    } else {
        cfg.fixed_state_point_size = None;
        cfg.viewport_swizzle = viberden_shader::ViewportSwizzle::IDENTITY;
        cfg.convert_depth_mode_minus_one_to_one = false;
        cfg.user_clip_enable = 0;
        cfg.xfb = None;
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
    rasterizer_state: &RasterizerState,
    device_limits: &Maxwell3dDeviceLimits,
    translate_config: &TranslateConfig,
    depth_d24_early_z: DepthD24EarlyZMode,
    sample_count: Maxwell3dSampleCount,
) -> Res<Maxwell3dPipelineKey> {
    compute_pipeline_key_with_depth_policy_and_digests(
        vs_bytecode,
        None,
        ctrl_bytecode,
        eval_bytecode,
        gs_bytecode,
        fs_bytecode,
        None,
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
        depth_d24_early_z,
        sample_count,
        None,
    )
}

#[expect(
    clippy::too_many_arguments,
    reason = "computes content-addressed pipeline key using optional precomputed bytecode digests"
)]
pub(crate) fn compute_pipeline_key_with_depth_policy_and_digests(
    vs_bytecode: &[u8],
    vs_digest: Option<ShaderBytecodeDigest>,
    ctrl_bytecode: Option<&[u8]>,
    eval_bytecode: Option<&[u8]>,
    gs_bytecode: Option<&[u8]>,
    fs_bytecode: &[u8],
    fs_digest: Option<ShaderBytecodeDigest>,
    target_formats: &[MaxwellRtFormat],
    depth_format: MaxwellDepthFormat,
    topology: Maxwell3dTopology,
    vertex_layout: &Maxwell3dVertexLayout,
    depth_state: DepthState,
    stencil_state: StencilState,
    blend_states: &[BlendState],
    rasterizer_state: &RasterizerState,
    device_limits: &Maxwell3dDeviceLimits,
    translate_config: &TranslateConfig,
    depth_d24_early_z: DepthD24EarlyZMode,
    sample_count: Maxwell3dSampleCount,
    xfb: Option<&Arc<XfbConfig>>,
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
    let mut vs_cfg = stage_translate_config_with_xfb(
        translate_config,
        ShaderStage::Vertex,
        last_geo,
        rasterizer_state,
        topology,
        xfb,
    );
    vs_cfg.vertex_input_types = build_vertex_input_types_from_layout(vertex_layout);
    let vs_cache_key = match vs_digest {
        Some(d) if d.stage == ShaderStage::Vertex => {
            ShaderCacheKey::compute_from_digest(d, &vs_cfg)
        }
        _ => compute_shader_cache_key(vs_bytecode, ShaderStage::Vertex, &vs_cfg)?,
    };
    let ctrl_cache_key = match ctrl_bytecode {
        Some(ctrl_bytes) => {
            let ctrl_cfg = stage_translate_config_with_xfb(
                translate_config,
                ShaderStage::TessControl,
                last_geo,
                rasterizer_state,
                topology,
                xfb,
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
            let eval_cfg = stage_translate_config_with_xfb(
                translate_config,
                ShaderStage::TessEval,
                last_geo,
                rasterizer_state,
                topology,
                xfb,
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
            let gs_cfg = stage_translate_config_with_xfb(
                translate_config,
                ShaderStage::Geometry,
                last_geo,
                rasterizer_state,
                topology,
                xfb,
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
    fs_cfg.sampled_buffer_tex_mask = rasterizer_state.fs_sampled_buffer_tex_mask;
    fs_cfg.user_clip_enable = rasterizer_state.user_clip_enable;
    fs_cfg.dual_source_blend = device_limits.dual_src_blend
        && blend_states
            .iter()
            .copied()
            .any(blend_state_uses_dual_source);
    fs_cfg.demote_to_helper_invocation = device_limits.shader_demote_to_helper_invocation;
    let fs_cache_key = match fs_digest {
        Some(d) if d.stage == ShaderStage::Fragment => {
            ShaderCacheKey::compute_from_digest(d, &fs_cfg)
        }
        _ => compute_shader_cache_key(fs_bytecode, ShaderStage::Fragment, &fs_cfg)?,
    };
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
            ..*rasterizer_state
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
    pub(crate) xfb: Option<&'a Arc<XfbConfig>>,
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
    use_dynamic_ubos: bool,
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
            let desc_ty = if use_dynamic_ubos && entry.class == BindingClass::Ubo {
                vk::DescriptorType::UNIFORM_BUFFER_DYNAMIC
            } else if entry.class == BindingClass::CombinedImageSampler
                && tex2d_bindings
                    .iter()
                    .any(|s| s.descriptor_binding == entry.binding && s.is_texel_buffer)
            {
                vk::DescriptorType::UNIFORM_TEXEL_BUFFER
            } else {
                vk::DescriptorType::from_raw(entry.class.vk_descriptor_type_raw())
            };
            vk::DescriptorSetLayoutBinding::default()
                .binding(entry.binding)
                .descriptor_type(desc_ty)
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
    use_dynamic_ubos: bool,
    uses_heap: bool,
) -> Res<(vk::DescriptorSetLayout, vk::DescriptorSetLayout)> {
    let mut set0 = create_set0_descriptor_layout(
        dev,
        &merged.cbuf,
        use_dynamic_ubos,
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
        &inputs.rasterizer_state,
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
    rast: &RasterizerState,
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
                rast.vs_sampled_buffer_tex_mask,
            ),
            (
                ShaderStage::TessControl,
                vk::ShaderStageFlags::TESSELLATION_CONTROL,
                ctrl_r.map_or(&[][..], |r| &r.textures_2d),
                rast.tcs_sampled_buffer_tex_mask,
            ),
            (
                ShaderStage::TessEval,
                vk::ShaderStageFlags::TESSELLATION_EVALUATION,
                eval_r.map_or(&[][..], |r| &r.textures_2d),
                rast.tes_sampled_buffer_tex_mask,
            ),
            (
                ShaderStage::Geometry,
                vk::ShaderStageFlags::GEOMETRY,
                gs_r.map_or(&[][..], |r| &r.textures_2d),
                rast.gs_sampled_buffer_tex_mask,
            ),
            (
                ShaderStage::Fragment,
                vk::ShaderStageFlags::FRAGMENT,
                &fs_r.textures_2d,
                rast.fs_sampled_buffer_tex_mask,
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
    let mut vs_cfg = stage_translate_config_with_xfb(
        inputs.translate_config,
        ShaderStage::Vertex,
        last_geo,
        &inputs.rasterizer_state,
        inputs.topology,
        inputs.xfb,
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
    let mut ctrl_cfg = stage_translate_config_with_xfb(
        inputs.translate_config,
        ShaderStage::TessControl,
        last_geo,
        &inputs.rasterizer_state,
        inputs.topology,
        inputs.xfb,
    );
    ctrl_cfg.isa = inputs.isa;
    let ctrl = translate_optional_stage(inputs.tcs_bytecode, ShaderStage::TessControl, &ctrl_cfg)?;
    let mut eval_cfg = stage_translate_config_with_xfb(
        inputs.translate_config,
        ShaderStage::TessEval,
        last_geo,
        &inputs.rasterizer_state,
        inputs.topology,
        inputs.xfb,
    );
    eval_cfg.isa = inputs.isa;
    let eval = translate_optional_stage(inputs.tes_bytecode, ShaderStage::TessEval, &eval_cfg)?;
    let mut gs_cfg = stage_translate_config_with_xfb(
        inputs.translate_config,
        ShaderStage::Geometry,
        last_geo,
        &inputs.rasterizer_state,
        inputs.topology,
        inputs.xfb,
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

#[expect(
    clippy::too_many_lines,
    reason = "fills the chain of Vulkan pipeline state structs in one place"
)]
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
            &inputs.rasterizer_state,
            inputs.depth_d24_early_z,
        )?;
    validate_rasterizer_extras(
        inputs.topology,
        &inputs.rasterizer_state,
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
    fs_cfg.sampled_buffer_tex_mask = inputs.rasterizer_state.fs_sampled_buffer_tex_mask;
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
        &inputs.rasterizer_state,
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
    let use_dynamic_ubos = !merged.cbuf.is_empty()
        && merged.cbuf.len() <= MAX_DYNAMIC_UBOS
        && u32::try_from(merged.cbuf.len()).unwrap_or(u32::MAX)
            <= inputs
                .device_limits
                .max_descriptor_set_uniform_buffers_dynamic;
    let (desc_set_layout, heap_set_layout) =
        create_graphics_set_layouts(dev, &merged, use_dynamic_ubos, uses_heap)?;
    let set_layouts: Vec<vk::DescriptorSetLayout> = [desc_set_layout, heap_set_layout]
        .into_iter()
        .filter(|l| *l != vk::DescriptorSetLayout::null())
        .collect();
    let reads_instance_id = pre
        .vs
        .resources
        .sys_vals
        .contains(&viberden_shader::SysVal::InstanceIndex);
    let push_ranges = [vk::PushConstantRange {
        stage_flags: vk::ShaderStageFlags::VERTEX,
        offset: DRAW_INSTANCE_OFFSET_PUSH_CONSTANT.offset,
        size: DRAW_INSTANCE_OFFSET_PUSH_CONSTANT.size,
    }];
    let mut pl_info = vk::PipelineLayoutCreateInfo::default().set_layouts(&set_layouts);
    if reads_instance_id {
        pl_info = pl_info.push_constant_ranges(&push_ranges);
    }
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
        use_dynamic_ubos,
        ssbo_bindings: merged.ssbo,
        tex2d_bindings: merged.tex2d,
        storage_image_bindings: merged.storage_img,
        reads_instance_id,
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
    rasterizer_state: &RasterizerState,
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

fn validate_cbufs_small(cbufs: &[(ShaderStage, u32, &[u8])]) -> Res<()> {
    for (i, &(stage, slot, _)) in cbufs.iter().enumerate() {
        if matches!(stage, ShaderStage::Compute) {
            return Err(E::RecorderStateViolation("unsupported_cbuf_stage"));
        }
        let _ = usize::try_from(slot)
            .map_err(|_| E::RecorderStateViolation("unsupported_cbuf_slot"))?;
        if let Some(prev) = cbufs.get(..i) {
            for &(s2, sl2, _) in prev {
                if s2 == stage && sl2 == slot {
                    return Err(E::RecorderStateViolation("duplicate_cbuf_binding"));
                }
            }
        }
    }
    Ok(())
}

#[inline]
fn lookup_cbuf_small<'a>(
    cbufs: &[(ShaderStage, u32, &'a [u8])],
    cbuf_ids: &[u64],
    stage: ShaderStage,
    slot: u32,
) -> Option<(&'a [u8], u64)> {
    if matches!(stage, ShaderStage::Compute) {
        return None;
    }
    for (idx, &(s, sl, bytes)) in cbufs.iter().enumerate() {
        if s == stage && sl == slot {
            return Some((bytes, cbuf_ids.get(idx).copied().unwrap_or(0)));
        }
    }
    None
}

/// Constant buffer bytes and content ids by stage and slot, for the slots a game normally uses.
type CbufTable<'a> = [[Option<(&'a [u8], u64)>; 18]; 7];

fn validate_cbufs_into_stack<'a>(
    cbufs: &[(ShaderStage, u32, &'a [u8])],
    cbuf_ids: &[u64],
) -> Res<CbufTable<'a>> {
    let mut table = [[None; 18]; 7];
    for (idx, &(stage, slot, bytes)) in cbufs.iter().enumerate() {
        let cbuf_id = cbuf_ids.get(idx).copied().unwrap_or(0);
        let stage_idx = match stage {
            ShaderStage::Vertex => 0,
            ShaderStage::TessControl => 1,
            ShaderStage::TessEval => 2,
            ShaderStage::Geometry => 3,
            ShaderStage::Fragment => 4,
            ShaderStage::Task => 5,
            ShaderStage::Mesh => 6,
            ShaderStage::Compute => {
                return Err(E::RecorderStateViolation("unsupported_cbuf_stage"));
            }
        };
        let slot_idx = usize::try_from(slot)
            .map_err(|_| E::RecorderStateViolation("unsupported_cbuf_slot"))?;
        if let Some(entry) = table
            .get_mut(stage_idx)
            .and_then(|slots| slots.get_mut(slot_idx))
        {
            if entry.replace((bytes, cbuf_id)).is_some() {
                return Err(E::RecorderStateViolation("duplicate_cbuf_binding"));
            }
        } else {
            // Rare slot >= 18 fallback: verify uniqueness linearly over `cbufs`.
            let same_binding = cbufs
                .iter()
                .filter(|&&(s2, sl2, _)| s2 == stage && sl2 == slot);
            if same_binding.count() > 1 {
                return Err(E::RecorderStateViolation("duplicate_cbuf_binding"));
            }
        }
    }
    Ok(table)
}

#[inline]
fn lookup_validated_cbuf<'a>(
    table: &CbufTable<'a>,
    cbufs: &[(ShaderStage, u32, &'a [u8])],
    cbuf_ids: &[u64],
    stage: ShaderStage,
    slot: u32,
) -> Option<(&'a [u8], u64)> {
    let stage_idx = match stage {
        ShaderStage::Vertex => 0,
        ShaderStage::TessControl => 1,
        ShaderStage::TessEval => 2,
        ShaderStage::Geometry => 3,
        ShaderStage::Fragment => 4,
        ShaderStage::Task => 5,
        ShaderStage::Mesh => 6,
        ShaderStage::Compute => return None,
    };
    if let Some(entry) = usize::try_from(slot)
        .ok()
        .and_then(|slot_idx| table.get(stage_idx)?.get(slot_idx))
    {
        return *entry;
    }
    cbufs
        .iter()
        .enumerate()
        .find(|&(_, &(s, sl, _))| s == stage && sl == slot)
        .map(|(i, &(_, _, bytes))| (bytes, cbuf_ids.get(i).copied().unwrap_or(0)))
}

#[cfg(test)]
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
    pipe: &Maxwell3dVkPipeline,
    kind: DrawKind<'_>,
    transient: &DrawTransient,
) -> Res<()> {
    record_draw_invocation_cached(dev, cb, pipe, kind, transient, None)
}

fn record_draw_invocation_cached(
    dev: &ash::Device,
    cb: vk::CommandBuffer,
    pipe: &Maxwell3dVkPipeline,
    kind: DrawKind<'_>,
    transient: &DrawTransient,
    bound_ib: Option<&mut Option<(vk::Buffer, u64, vk::IndexType)>>,
) -> Res<()> {
    if pipe.reads_instance_id {
        let (DrawKind::Arrays {
            instance_id_offset, ..
        }
        | DrawKind::Indexed {
            instance_id_offset, ..
        }) = kind;
        // SAFETY: `cb` is recording and `pipe.pipeline_layout` declares this vertex-stage range.
        unsafe {
            dev.cmd_push_constants(
                cb,
                pipe.pipeline_layout,
                vk::ShaderStageFlags::VERTEX,
                DRAW_INSTANCE_OFFSET_PUSH_CONSTANT.offset,
                &instance_id_offset.to_ne_bytes(),
            );
        }
    }
    match kind {
        DrawKind::Arrays {
            vertex_count,
            instance_count,
            first_vertex,
            first_instance,
            ..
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
            let vk_idx_ty = index_type.to_vk();
            let want_ib = (ib_buf, ib_offset, vk_idx_ty);
            let need_bind = match bound_ib {
                Some(slot) => {
                    if *slot == Some(want_ib) {
                        false
                    } else {
                        *slot = Some(want_ib);
                        true
                    }
                }
                None => true,
            };
            if need_bind {
                // SAFETY: `ib_buf` belongs to `dev` and covers the validated index range starting at `ib_offset`.
                unsafe { dev.cmd_bind_index_buffer(cb, ib_buf, ib_offset, vk_idx_ty) };
            }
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
    let (memory, _) = match crate::resources::alloc_mem_preferred(
        h,
        dev,
        reqs,
        Mpf::DEVICE_LOCAL,
        Mpf::DEVICE_LOCAL,
        true,
    ) {
        Ok(pair) => pair,
        Err(e) => {
            // SAFETY: Allocation failed; `image` is unreferenced.
            unsafe { dev.destroy_image(image, None) };
            return Err(e);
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
    resident_views: &[(ShaderStage, u32, vk::ImageView)],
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
        if let Some(&(_, _, res_view)) = resident_views
            .iter()
            .find(|&&(st, bind, _)| st == spec.stage && bind == spec.descriptor_binding)
        {
            let info = vk::DescriptorImageInfo::default()
                .image_view(res_view)
                .image_layout(Lay::GENERAL);
            out.push((spec.descriptor_binding, info));
            continue;
        }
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

#[expect(
    clippy::too_many_arguments,
    reason = "each argument is a separate pool or cache of the session"
)]
fn prepare_ssbo_descriptors(
    ctx: &VkHeadlessContext,
    specs: &[SsboBindingSpec],
    ssbos: &[(ShaderStage, u32, &[u8])],
    shared_ssbos: &[Maxwell3dSharedSsboGroup<'_>],
    min_ssbo_offset_align: u64,
    host_flags: Mpf,
    ring: &mut VkUploadStreamRing,
    transient: &mut DrawTransient,
    resident_ssbos: &mut ResidentSsboBuffers,
) -> Res<Vec<(u32, vk::DescriptorBufferInfo)>> {
    let mut shared_member_map: BTreeMap<(u8, u32), vk::DescriptorBufferInfo> = BTreeMap::new();
    for group in shared_ssbos {
        let group_len = u64::try_from(group.bytes.len())
            .map_err(|_| E::RecorderStateViolation("ssbo_range_overflow"))?;
        validate_shared_ssbo_group_bounds(group_len, group.members, min_ssbo_offset_align)?;
        let (vk_buf, base_offset) = if group.writable {
            let sb = VkBufferEntry::create_readback(ctx, group_len, BufUse::STORAGE_BUFFER)?;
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
            (vk_buf, 0)
        } else {
            alloc_transient_buffer(
                ctx,
                ring,
                group.bytes,
                min_ssbo_offset_align,
                BufUse::STORAGE_BUFFER,
                host_flags,
                transient,
            )?
        };
        for &(stage, binding, offset, range) in group.members {
            let info = vk::DescriptorBufferInfo::default()
                .buffer(vk_buf)
                .offset(base_offset.saturating_add(offset))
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
        if !spec.writable
            && let Some((buffer, offset_u64, len_u64)) = resident_ssbos.resident_for_binding(
                ctx,
                spec.stage,
                spec.descriptor_binding,
                host_flags,
            )?
        {
            let info = vk::DescriptorBufferInfo::default()
                .buffer(buffer)
                .offset(offset_u64)
                .range(len_u64);
            ssbo_infos.push((spec.descriptor_binding, info));
            continue;
        }
        let (data, len_u64) =
            validate_ssbo_upload_slice(ssbos, spec.stage, spec.descriptor_binding)?;
        if !spec.writable {
            if let Some(buffer) = resident_ssbos.buffer_for(ctx, data, host_flags, transient)? {
                let info = vk::DescriptorBufferInfo::default()
                    .buffer(buffer)
                    .offset(0)
                    .range(len_u64);
                ssbo_infos.push((spec.descriptor_binding, info));
                continue;
            }
            let (buf, offset) = alloc_transient_buffer(
                ctx,
                ring,
                data,
                min_ssbo_offset_align,
                BufUse::STORAGE_BUFFER,
                host_flags,
                transient,
            )?;
            let info = vk::DescriptorBufferInfo::default()
                .buffer(buf)
                .offset(offset)
                .range(len_u64);
            ssbo_infos.push((spec.descriptor_binding, info));
            continue;
        }
        let sb = VkBufferEntry::create_readback(ctx, len_u64, BufUse::STORAGE_BUFFER)?;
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
    resident_ssbos.draw_resident_bindings.clear();
    Ok(ssbo_infos)
}

const UPLOAD_RING_BYTES: u64 = 128 * 1024 * 1024;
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
            .descriptor_count(32_768),
        vk::DescriptorPoolSize::default()
            .ty(vk::DescriptorType::UNIFORM_BUFFER_DYNAMIC)
            .descriptor_count(32_768),
        vk::DescriptorPoolSize::default()
            .ty(vk::DescriptorType::STORAGE_BUFFER)
            .descriptor_count(16_384),
        vk::DescriptorPoolSize::default()
            .ty(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
            .descriptor_count(32_768),
        vk::DescriptorPoolSize::default()
            .ty(vk::DescriptorType::STORAGE_IMAGE)
            .descriptor_count(4096),
        vk::DescriptorPoolSize::default()
            .ty(vk::DescriptorType::STORAGE_TEXEL_BUFFER)
            .descriptor_count(4096),
        vk::DescriptorPoolSize::default()
            .ty(vk::DescriptorType::UNIFORM_TEXEL_BUFFER)
            .descriptor_count(4096),
    ];
    let pool_info = vk::DescriptorPoolCreateInfo::default()
        .max_sets(8192)
        .pool_sizes(&pool_sizes);
    // SAFETY: `dev` is live and `pool_sizes` lives across `vkCreateDescriptorPool`.
    unsafe { dev.create_descriptor_pool(&pool_info, None) }
        .map_err(|e| vk_err("vkCreateDescriptorPool", e))
}

const MAX_DYNAMIC_UBOS: usize = 16;
/// Marks content ids handed out to textures without a guest key.
const UNKEYED_ID_BIT: u64 = 1_u64 << 63;
const MAX_POOLED_BUFFERS: usize = 8;
const MAX_POOLED_IMAGES: usize = 16;

#[derive(Clone, Copy, Eq)]
struct PreparedSet0 {
    set: vk::DescriptorSet,
    dyn_offset_count: u8,
    dyn_offsets: [u32; MAX_DYNAMIC_UBOS],
}

impl PartialEq for PreparedSet0 {
    #[inline]
    fn eq(&self, other: &Self) -> bool {
        let n = usize::from(self.dyn_offset_count);
        self.set == other.set
            && self.dyn_offset_count == other.dyn_offset_count
            && self.dyn_offsets.get(..n) == other.dyn_offsets.get(..n)
    }
}

impl PreparedSet0 {
    #[inline]
    fn dynamic_offsets(&self) -> &[u32] {
        let n = usize::from(self.dyn_offset_count);
        self.dyn_offsets.get(..n).unwrap_or(&self.dyn_offsets)
    }
}

fn push_dynamic_offset(
    offsets: &mut [u32; MAX_DYNAMIC_UBOS],
    count: &mut u8,
    offset: u64,
) -> Res<()> {
    let slot = offsets
        .get_mut(usize::from(*count))
        .ok_or(E::RecorderStateViolation("dynamic_ubo_count_overflow"))?;
    *slot = u32::try_from(offset)
        .map_err(|_| E::RecorderStateViolation("dynamic_ubo_offset_overflow"))?;
    *count = count.saturating_add(1);
    Ok(())
}

type BufferKey = (u32, u64, u64, u64);
type ImageKey = (u32, u64, u64, i32);

fn buffer_key(&(binding, info): &(u32, vk::DescriptorBufferInfo)) -> BufferKey {
    (
        binding,
        vk::Handle::as_raw(info.buffer),
        info.offset,
        info.range,
    )
}

fn image_key(&(binding, info): &(u32, vk::DescriptorImageInfo)) -> ImageKey {
    (
        binding,
        vk::Handle::as_raw(info.image_view),
        vk::Handle::as_raw(info.sampler),
        info.image_layout.as_raw(),
    )
}

#[derive(Clone, Copy, Eq)]
struct DescSetCacheKey {
    pipe_layout_raw: u64,
    buf_len: u8,
    img_len: u8,
    buf_slots: [BufferKey; 16],
    img_slots: [ImageKey; 16],
}

impl PartialEq for DescSetCacheKey {
    #[inline]
    fn eq(&self, other: &Self) -> bool {
        self.pipe_layout_raw == other.pipe_layout_raw
            && self.bufs() == other.bufs()
            && self.imgs() == other.imgs()
    }
}

impl std::hash::Hash for DescSetCacheKey {
    #[inline]
    fn hash<H: std::hash::Hasher>(&self, state: &mut H) {
        self.pipe_layout_raw.hash(state);
        self.bufs().hash(state);
        self.imgs().hash(state);
    }
}

impl DescSetCacheKey {
    #[inline]
    fn bufs(&self) -> &[BufferKey] {
        let len = usize::from(self.buf_len);
        self.buf_slots.get(..len).unwrap_or(&self.buf_slots)
    }

    #[inline]
    fn imgs(&self) -> &[ImageKey] {
        let len = usize::from(self.img_len);
        self.img_slots.get(..len).unwrap_or(&self.img_slots)
    }

    #[inline]
    fn matches_infos(
        &self,
        pipe_layout: vk::PipelineLayout,
        buffer_infos: &[(u32, vk::DescriptorBufferInfo)],
        ssbo_infos: &[(u32, vk::DescriptorBufferInfo)],
        image_infos: &[(u32, vk::DescriptorImageInfo)],
        storage_img_infos: &[(u32, vk::DescriptorImageInfo)],
    ) -> bool {
        self.pipe_layout_raw == vk::Handle::as_raw(pipe_layout)
            && self
                .bufs()
                .iter()
                .copied()
                .eq(buffer_infos.iter().chain(ssbo_infos).map(buffer_key))
            && self
                .imgs()
                .iter()
                .copied()
                .eq(image_infos.iter().chain(storage_img_infos).map(image_key))
    }

    fn from_infos(
        pipe_layout: vk::PipelineLayout,
        buffer_infos: &[(u32, vk::DescriptorBufferInfo)],
        ssbo_infos: &[(u32, vk::DescriptorBufferInfo)],
        image_infos: &[(u32, vk::DescriptorImageInfo)],
        storage_img_infos: &[(u32, vk::DescriptorImageInfo)],
    ) -> Option<Self> {
        let total_bufs = buffer_infos.len().saturating_add(ssbo_infos.len());
        let total_imgs = image_infos.len().saturating_add(storage_img_infos.len());
        if total_bufs > 16 || total_imgs > 16 {
            return None;
        }
        let mut buf_slots = [(0u32, 0u64, 0u64, 0u64); 16];
        for (slot, info) in buf_slots
            .iter_mut()
            .zip(buffer_infos.iter().chain(ssbo_infos))
        {
            *slot = buffer_key(info);
        }
        let mut img_slots = [(0u32, 0u64, 0u64, 0i32); 16];
        for (slot, info) in img_slots
            .iter_mut()
            .zip(image_infos.iter().chain(storage_img_infos))
        {
            *slot = image_key(info);
        }
        Some(Self {
            pipe_layout_raw: vk::Handle::as_raw(pipe_layout),
            buf_len: u8::try_from(total_bufs).ok()?,
            img_len: u8::try_from(total_imgs).ok()?,
            buf_slots,
            img_slots,
        })
    }
}

#[expect(
    clippy::too_many_arguments,
    reason = "internal descriptor-set preparation helper receives UBO, SSBO, shared-SSBO, texture, and storage image inputs"
)]
#[expect(
    clippy::too_many_lines,
    reason = "prepares each binding kind of descriptor set 0 in binding order"
)]
fn prepare_descriptors(
    ctx: &VkHeadlessContext,
    dev: &ash::Device,
    pipe: &Maxwell3dVkPipeline,
    cbufs: &[(ShaderStage, u32, &[u8])],
    cbuf_ids: &[u64],
    ssbos: &[(ShaderStage, u32, &[u8])],
    shared_ssbos: &[Maxwell3dSharedSsboGroup<'_>],
    storage_images: &[Maxwell3dStorageImageInput<'_>],
    resident_storage_views: &[(ShaderStage, u32, vk::ImageView)],
    bound_textures: &FxHashMap<(u8, u32), BoundTextureSlot>,
    max_uniform_buffer_range: u32,
    ubo_offset_align: u64,
    min_ssbo_offset_align: u64,
    ring: &mut VkUploadStreamRing,
    reusable_pool: vk::DescriptorPool,
    transient: &mut DrawTransient,
    resident_ssbos: &mut ResidentSsboBuffers,
    mut uniform_keep_cache: Option<&mut UniformKeepCache>,
    desc_set_cache: Option<&mut FxHashMap<DescSetCacheKey, vk::DescriptorSet>>,
    mut last_desc_set: Option<&mut Option<(DescSetCacheKey, vk::DescriptorSet)>>,
    perf: Option<&Vk3dPerfAtomics>,
    mut ubo_gpu_copies: Option<&mut Vec<(vk::Buffer, u64, vk::Buffer, u64)>>,
) -> Res<Option<PreparedSet0>> {
    let timing_on = perf.is_some_and(Vk3dPerfAtomics::timing_enabled);
    let t_cb = timing_on.then(Instant::now);
    let provided_large = if cbufs.len() <= 8 {
        validate_cbufs_small(cbufs)?;
        None
    } else {
        Some(validate_cbufs_into_stack(cbufs, cbuf_ids)?)
    };
    if pipe.cbuf_bindings.is_empty()
        && pipe.ssbo_bindings.is_empty()
        && pipe.tex2d_bindings.is_empty()
        && pipe.storage_image_bindings.is_empty()
    {
        return Ok(None);
    }
    let host_flags = Mpf::HOST_VISIBLE.bitor(Mpf::HOST_COHERENT);
    let use_dynamic_ubos = pipe.use_dynamic_ubos;
    let mut dyn_offsets = [0u32; MAX_DYNAMIC_UBOS];
    let mut dyn_offset_count = 0u8;

    let mut alloc_or_keep_cbuf = |data: &[u8],
                                  cbuf_id: u64,
                                  upload_u64: u64,
                                  upload_usize: usize,
                                  transient: &mut DrawTransient|
     -> Res<(vk::Buffer, u64)> {
        if cbuf_id != 0
            && let Some(cache) = uniform_keep_cache.as_deref()
            && let Some(&cached) = cache.get(&(cbuf_id, upload_u64))
        {
            return Ok(cached);
        }
        let upload_slice = data
            .get(..upload_usize)
            .ok_or(E::RecorderStateViolation("cbuf_buffer_too_small"))?;
        let pair = alloc_transient_buffer(
            ctx,
            ring,
            upload_slice,
            ubo_offset_align,
            BufUse::UNIFORM_BUFFER,
            host_flags,
            transient,
        )?;
        if cbuf_id != 0
            && let Some(cache) = uniform_keep_cache.as_deref_mut()
            && cache.len() < 2048
        {
            cache.insert((cbuf_id, upload_u64), pair);
        }
        Ok(pair)
    };
    let mut resolve_cbuf_desc = |spec: &CbufBindingSpec,
                                 transient: &mut DrawTransient,
                                 resident_ssbos: &mut ResidentSsboBuffers,
                                 ubo_gpu_copies: &mut Option<
        &mut Vec<(vk::Buffer, u64, vk::Buffer, u64)>,
    >|
     -> Res<(vk::Buffer, u64, u64)> {
        if let Some((cid, buf_offset, len)) =
            resident_ssbos.resident_ubo_binding(spec.stage, spec.slot)
        {
            let (upload_u64, _) =
                validate_cbuf_upload_range(len, spec.min_bytes, max_uniform_buffer_range)?;
            let req_end = buf_offset
                .checked_add(upload_u64)
                .ok_or(E::RecorderStateViolation("ubo_range_overflow"))?;
            let src_buf = resident_ssbos
                .buffer_by_content_id(ctx, cid, req_end, host_flags)?
                .ok_or(E::RecorderStateViolation("missing_resident_3d_ubo"))?;
            let direct_ok = buf_offset.is_multiple_of(ubo_offset_align)
                && (!use_dynamic_ubos || u32::try_from(buf_offset).is_ok());
            if direct_ok {
                return Ok((src_buf, buf_offset, upload_u64));
            }
            if let Some(copies) = ubo_gpu_copies.as_deref_mut() {
                let dst = VkBufferEntry::create(
                    ctx,
                    upload_u64.max(16),
                    BufUse::UNIFORM_BUFFER.bitor(BufUse::TRANSFER_DST),
                    Mpf::DEVICE_LOCAL,
                    true,
                )?;
                let dst_buf = dst.buffer;
                transient.owned_buffers.push(dst);
                copies.push((src_buf, buf_offset, dst_buf, upload_u64));
                return Ok((dst_buf, 0, upload_u64));
            }
        }
        let (data, cbuf_id) = match provided_large.as_ref() {
            Some(table) => lookup_validated_cbuf(table, cbufs, cbuf_ids, spec.stage, spec.slot),
            None => lookup_cbuf_small(cbufs, cbuf_ids, spec.stage, spec.slot),
        }
        .ok_or(E::RecorderStateViolation("missing_cbuf_binding"))?;
        let (upload_u64, upload_usize) =
            validate_cbuf_upload_range(data.len(), spec.min_bytes, max_uniform_buffer_range)?;
        let (buf, offset) = alloc_or_keep_cbuf(data, cbuf_id, upload_u64, upload_usize, transient)?;
        Ok((buf, offset, upload_u64))
    };
    let mut buf_stack = [(0u32, vk::DescriptorBufferInfo::default()); 8];
    let mut buf_heap: Vec<(u32, vk::DescriptorBufferInfo)>;
    let buffer_infos: &[(u32, vk::DescriptorBufferInfo)] = if pipe.cbuf_bindings.len() <= 8 {
        for (slot, spec) in buf_stack.iter_mut().zip(&pipe.cbuf_bindings) {
            let (buf, offset, upload_u64) =
                resolve_cbuf_desc(spec, transient, resident_ssbos, &mut ubo_gpu_copies)?;
            let desc_offset = if use_dynamic_ubos {
                push_dynamic_offset(&mut dyn_offsets, &mut dyn_offset_count, offset)?;
                0
            } else {
                offset
            };
            let info = vk::DescriptorBufferInfo::default()
                .buffer(buf)
                .offset(desc_offset)
                .range(upload_u64);
            *slot = (spec.descriptor_binding, info);
        }
        buf_stack
            .get(..pipe.cbuf_bindings.len())
            .unwrap_or(&buf_stack)
    } else {
        buf_heap = Vec::with_capacity(pipe.cbuf_bindings.len());
        for spec in &pipe.cbuf_bindings {
            let (buf, offset, upload_u64) =
                resolve_cbuf_desc(spec, transient, resident_ssbos, &mut ubo_gpu_copies)?;
            let desc_offset = if use_dynamic_ubos {
                push_dynamic_offset(&mut dyn_offsets, &mut dyn_offset_count, offset)?;
                0
            } else {
                offset
            };
            let info = vk::DescriptorBufferInfo::default()
                .buffer(buf)
                .offset(desc_offset)
                .range(upload_u64);
            buf_heap.push((spec.descriptor_binding, info));
        }
        &buf_heap
    };
    if let (Some(p), Some(t)) = (perf, t_cb) {
        Vk3dPerfAtomics::add_ns(&p.wk_cb_ns, t);
    }

    let ssbo_infos = if pipe.ssbo_bindings.is_empty() && shared_ssbos.is_empty() {
        if !resident_ssbos.draw_contents.is_empty() {
            resident_ssbos.draw_contents.clear();
        }
        if !resident_ssbos.draw_resident_bindings.is_empty() {
            resident_ssbos.draw_resident_bindings.clear();
        }
        Vec::new()
    } else {
        let t_ssbo = timing_on.then(Instant::now);
        let infos = prepare_ssbo_descriptors(
            ctx,
            &pipe.ssbo_bindings,
            ssbos,
            shared_ssbos,
            min_ssbo_offset_align,
            host_flags,
            ring,
            transient,
            resident_ssbos,
        )?;
        if let (Some(p), Some(t)) = (perf, t_ssbo) {
            Vk3dPerfAtomics::add_ns(&p.wk_ssbo_ns, t);
        }
        infos
    };

    let mut img_stack = [(0u32, vk::DescriptorImageInfo::default()); 8];
    let mut img_heap: Vec<(u32, vk::DescriptorImageInfo)>;
    let mut texel_buf_infos: Vec<(u32, vk::BufferView)> = Vec::new();
    let image_infos: &[(u32, vk::DescriptorImageInfo)] = if pipe.tex2d_bindings.len() <= 8 {
        let mut n = 0usize;
        for spec in &pipe.tex2d_bindings {
            let tex = bound_textures
                .get(&(spec.stage.as_u8(), spec.slot))
                .ok_or(E::RecorderStateViolation("missing_texture_2d_binding"))?;
            if spec.is_texel_buffer {
                if tex.buffer_view == vk::BufferView::null() {
                    return Err(E::RecorderStateViolation("missing_texel_buffer_view"));
                }
                texel_buf_infos.push((spec.descriptor_binding, tex.buffer_view));
            } else {
                let info = vk::DescriptorImageInfo::default()
                    .sampler(tex.sampler)
                    .image_view(tex.view)
                    .image_layout(tex.layout);
                if let Some(slot) = img_stack.get_mut(n) {
                    *slot = (spec.descriptor_binding, info);
                    n = n.saturating_add(1);
                }
            }
        }
        img_stack.get(..n).unwrap_or(&img_stack)
    } else {
        img_heap = Vec::with_capacity(pipe.tex2d_bindings.len());
        for spec in &pipe.tex2d_bindings {
            let tex = bound_textures
                .get(&(spec.stage.as_u8(), spec.slot))
                .ok_or(E::RecorderStateViolation("missing_texture_2d_binding"))?;
            if spec.is_texel_buffer {
                if tex.buffer_view == vk::BufferView::null() {
                    return Err(E::RecorderStateViolation("missing_texel_buffer_view"));
                }
                texel_buf_infos.push((spec.descriptor_binding, tex.buffer_view));
            } else {
                let info = vk::DescriptorImageInfo::default()
                    .sampler(tex.sampler)
                    .image_view(tex.view)
                    .image_layout(tex.layout);
                img_heap.push((spec.descriptor_binding, info));
            }
        }
        &img_heap
    };
    let storage_img_infos = if pipe.storage_image_bindings.is_empty() && storage_images.is_empty() {
        Vec::new()
    } else {
        let t_simg = timing_on.then(Instant::now);
        let infos = prepare_graphics_storage_images(
            ctx,
            dev,
            &pipe.storage_image_bindings,
            storage_images,
            resident_storage_views,
            host_flags,
            transient,
        )?;
        if let (Some(p), Some(t)) = (perf, t_simg) {
            Vk3dPerfAtomics::add_ns(&p.wk_simg_ns, t);
        }
        infos
    };
    let t_dset = timing_on.then(Instant::now);
    let cacheable_set = reusable_pool != vk::DescriptorPool::null() && texel_buf_infos.is_empty();
    if cacheable_set
        && let Some(Some((last_key, last_set))) = last_desc_set.as_deref()
        && last_key.matches_infos(
            pipe.pipeline_layout,
            buffer_infos,
            &ssbo_infos,
            image_infos,
            &storage_img_infos,
        )
    {
        if let (Some(p), Some(t)) = (perf, t_dset) {
            Vk3dPerfAtomics::add_ns(&p.wk_dset_ns, t);
        }
        return Ok(Some(PreparedSet0 {
            set: *last_set,
            dyn_offset_count,
            dyn_offsets,
        }));
    }
    let cache_key = if cacheable_set && desc_set_cache.is_some() {
        DescSetCacheKey::from_infos(
            pipe.pipeline_layout,
            buffer_infos,
            &ssbo_infos,
            image_infos,
            &storage_img_infos,
        )
    } else {
        None
    };
    if let (Some(key), Some(cache)) = (cache_key, desc_set_cache.as_deref())
        && let Some(&cached_set) = cache.get(&key)
    {
        if let Some(last) = last_desc_set.as_deref_mut() {
            *last = Some((key, cached_set));
        }
        if let (Some(p), Some(t)) = (perf, t_dset) {
            Vk3dPerfAtomics::add_ns(&p.wk_dset_ns, t);
        }
        return Ok(Some(PreparedSet0 {
            set: cached_set,
            dyn_offset_count,
            dyn_offsets,
        }));
    }
    let res = allocate_and_write_set0_descriptor_set(
        dev,
        pipe,
        buffer_infos,
        &ssbo_infos,
        image_infos,
        &texel_buf_infos,
        &storage_img_infos,
        reusable_pool,
        transient,
    );
    if let (Ok(set), Some(key), Some(cache)) = (&res, cache_key, desc_set_cache)
        && transient.desc_pool == vk::DescriptorPool::null()
    {
        cache.insert(key, *set);
        if let Some(last) = last_desc_set {
            *last = Some((key, *set));
        }
    }
    let res = res.map(|set| {
        Some(PreparedSet0 {
            set,
            dyn_offset_count,
            dyn_offsets,
        })
    });
    if let (Some(p), Some(t)) = (perf, t_dset) {
        Vk3dPerfAtomics::add_ns(&p.wk_dset_ns, t);
    }
    res
}

#[expect(
    clippy::too_many_arguments,
    reason = "internal descriptor-set helper accepts reusable pool alongside per-draw fallback pool"
)]
#[expect(
    clippy::too_many_lines,
    reason = "writes one descriptor per binding kind of the set"
)]
fn allocate_and_write_set0_descriptor_set(
    dev: &ash::Device,
    pipe: &Maxwell3dVkPipeline,
    buffer_infos: &[(u32, vk::DescriptorBufferInfo)],
    ssbo_infos: &[(u32, vk::DescriptorBufferInfo)],
    image_infos: &[(u32, vk::DescriptorImageInfo)],
    texel_buf_infos: &[(u32, vk::BufferView)],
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
        let mut set = vk::DescriptorSet::null();
        // SAFETY: `dev`, `reusable_pool`, and `pipe.descriptor_set_layout` are valid handles and
        // `alloc_info.descriptor_set_count == 1`, so writing one handle into `set` is sound.
        let alloc_res = unsafe {
            (dev.fp_v1_0().allocate_descriptor_sets)(
                dev.handle(),
                &raw const alloc_info,
                &raw mut set,
            )
        };
        (alloc_res == vk::Result::SUCCESS).then_some(set)
    };

    let ubo_desc_type = if pipe.use_dynamic_ubos {
        vk::DescriptorType::UNIFORM_BUFFER_DYNAMIC
    } else {
        vk::DescriptorType::UNIFORM_BUFFER
    };
    let desc_set = if let Some(set) = reusable_set {
        set
    } else {
        let mut pool_sizes = Vec::with_capacity(5);
        let texel_buf_count = pipe
            .tex2d_bindings
            .iter()
            .filter(|s| s.is_texel_buffer)
            .count();
        let sampled_img_count = pipe.tex2d_bindings.len().saturating_sub(texel_buf_count);
        for (count, ty, err_tag) in [
            (
                pipe.cbuf_bindings.len(),
                ubo_desc_type,
                "cbuf_count_overflow",
            ),
            (
                pipe.ssbo_bindings.len(),
                vk::DescriptorType::STORAGE_BUFFER,
                "ssbo_count_overflow",
            ),
            (
                sampled_img_count,
                vk::DescriptorType::COMBINED_IMAGE_SAMPLER,
                "texture_2d_count_overflow",
            ),
            (
                texel_buf_count,
                vk::DescriptorType::UNIFORM_TEXEL_BUFFER,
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

    let total_writes = buffer_infos
        .len()
        .saturating_add(ssbo_infos.len())
        .saturating_add(image_infos.len())
        .saturating_add(texel_buf_infos.len())
        .saturating_add(storage_img_infos.len());
    macro_rules! fill_writes {
        ($push:expr) => {
            for (binding, buf_info) in buffer_infos {
                $push(
                    vk::WriteDescriptorSet::default()
                        .dst_set(desc_set)
                        .dst_binding(*binding)
                        .descriptor_type(ubo_desc_type)
                        .buffer_info(std::slice::from_ref(buf_info)),
                );
            }
            for (binding, sb_info) in ssbo_infos {
                $push(
                    vk::WriteDescriptorSet::default()
                        .dst_set(desc_set)
                        .dst_binding(*binding)
                        .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                        .buffer_info(std::slice::from_ref(sb_info)),
                );
            }
            for (binding, img_info) in image_infos {
                $push(
                    vk::WriteDescriptorSet::default()
                        .dst_set(desc_set)
                        .dst_binding(*binding)
                        .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
                        .image_info(std::slice::from_ref(img_info)),
                );
            }
            for (binding, view) in texel_buf_infos {
                $push(
                    vk::WriteDescriptorSet::default()
                        .dst_set(desc_set)
                        .dst_binding(*binding)
                        .descriptor_type(vk::DescriptorType::UNIFORM_TEXEL_BUFFER)
                        .texel_buffer_view(std::slice::from_ref(view)),
                );
            }
            for (binding, si_info) in storage_img_infos {
                $push(
                    vk::WriteDescriptorSet::default()
                        .dst_set(desc_set)
                        .dst_binding(*binding)
                        .descriptor_type(vk::DescriptorType::STORAGE_IMAGE)
                        .image_info(std::slice::from_ref(si_info)),
                );
            }
        };
    }
    if total_writes <= 64 {
        let mut writes_arr = [vk::WriteDescriptorSet::default(); 64];
        let mut write_len = 0usize;
        fill_writes!(|w| {
            if let Some(slot) = writes_arr.get_mut(write_len) {
                *slot = w;
                write_len = write_len.saturating_add(1);
            }
        });
        let writes = writes_arr.get(..write_len).unwrap_or(&writes_arr);
        // SAFETY: `desc_set`, buffers, and image views/samplers are valid and idle.
        unsafe { dev.update_descriptor_sets(writes, &[]) };
    } else {
        let mut writes: Vec<vk::WriteDescriptorSet<'_>> = Vec::with_capacity(total_writes);
        fill_writes!(|w| writes.push(w));
        // SAFETY: `desc_set`, buffers, and image views/samplers are valid and idle.
        unsafe { dev.update_descriptor_sets(&writes, &[]) };
    }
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
        Lay::SHADER_READ_ONLY_OPTIMAL => (
            vk::PipelineStageFlags2::VERTEX_SHADER
                | vk::PipelineStageFlags2::FRAGMENT_SHADER
                | vk::PipelineStageFlags2::COMPUTE_SHADER,
            vk::AccessFlags2::SHADER_SAMPLED_READ,
        ),
        Lay::DEPTH_STENCIL_READ_ONLY_OPTIMAL => (
            vk::PipelineStageFlags2::VERTEX_SHADER
                | vk::PipelineStageFlags2::FRAGMENT_SHADER
                | vk::PipelineStageFlags2::COMPUTE_SHADER
                | vk::PipelineStageFlags2::EARLY_FRAGMENT_TESTS
                | vk::PipelineStageFlags2::LATE_FRAGMENT_TESTS,
            vk::AccessFlags2::SHADER_SAMPLED_READ | vk::AccessFlags2::DEPTH_STENCIL_ATTACHMENT_READ,
        ),
        Lay::TRANSFER_SRC_OPTIMAL => (
            vk::PipelineStageFlags2::TRANSFER,
            vk::AccessFlags2::TRANSFER_READ,
        ),
        Lay::TRANSFER_DST_OPTIMAL => (
            vk::PipelineStageFlags2::TRANSFER,
            vk::AccessFlags2::TRANSFER_WRITE,
        ),
        Lay::GENERAL => (
            vk::PipelineStageFlags2::COMPUTE_SHADER
                | vk::PipelineStageFlags2::FRAGMENT_SHADER
                | vk::PipelineStageFlags2::VERTEX_SHADER
                | vk::PipelineStageFlags2::COLOR_ATTACHMENT_OUTPUT
                | vk::PipelineStageFlags2::EARLY_FRAGMENT_TESTS
                | vk::PipelineStageFlags2::LATE_FRAGMENT_TESTS
                | vk::PipelineStageFlags2::TRANSFER,
            vk::AccessFlags2::SHADER_STORAGE_READ
                | vk::AccessFlags2::SHADER_STORAGE_WRITE
                | vk::AccessFlags2::SHADER_SAMPLED_READ
                | vk::AccessFlags2::COLOR_ATTACHMENT_READ
                | vk::AccessFlags2::COLOR_ATTACHMENT_WRITE
                | vk::AccessFlags2::DEPTH_STENCIL_ATTACHMENT_READ
                | vk::AccessFlags2::DEPTH_STENCIL_ATTACHMENT_WRITE
                | vk::AccessFlags2::TRANSFER_READ
                | vk::AccessFlags2::TRANSFER_WRITE,
        ),
        _ => (
            vk::PipelineStageFlags2::ALL_COMMANDS,
            vk::AccessFlags2::MEMORY_READ | vk::AccessFlags2::MEMORY_WRITE,
        ),
    }
}

fn cmd_post_render_pass_general_barrier(dev: &ash::Device, cb: vk::CommandBuffer) {
    let mem_barrier = [vk::MemoryBarrier2::default()
        .src_stage_mask(
            vk::PipelineStageFlags2::COLOR_ATTACHMENT_OUTPUT
                | vk::PipelineStageFlags2::EARLY_FRAGMENT_TESTS
                | vk::PipelineStageFlags2::LATE_FRAGMENT_TESTS,
        )
        .src_access_mask(
            vk::AccessFlags2::COLOR_ATTACHMENT_WRITE
                | vk::AccessFlags2::DEPTH_STENCIL_ATTACHMENT_WRITE,
        )
        .dst_stage_mask(
            vk::PipelineStageFlags2::VERTEX_SHADER
                | vk::PipelineStageFlags2::FRAGMENT_SHADER
                | vk::PipelineStageFlags2::COMPUTE_SHADER
                | vk::PipelineStageFlags2::COLOR_ATTACHMENT_OUTPUT
                | vk::PipelineStageFlags2::EARLY_FRAGMENT_TESTS
                | vk::PipelineStageFlags2::LATE_FRAGMENT_TESTS
                | vk::PipelineStageFlags2::TRANSFER,
        )
        .dst_access_mask(
            vk::AccessFlags2::SHADER_SAMPLED_READ
                | vk::AccessFlags2::SHADER_STORAGE_READ
                | vk::AccessFlags2::SHADER_STORAGE_WRITE
                | vk::AccessFlags2::COLOR_ATTACHMENT_READ
                | vk::AccessFlags2::COLOR_ATTACHMENT_WRITE
                | vk::AccessFlags2::DEPTH_STENCIL_ATTACHMENT_READ
                | vk::AccessFlags2::DEPTH_STENCIL_ATTACHMENT_WRITE
                | vk::AccessFlags2::TRANSFER_READ
                | vk::AccessFlags2::TRANSFER_WRITE,
        )];
    let dep_info = vk::DependencyInfo::default().memory_barriers(&mem_barrier);
    // SAFETY: `dev` enables Vulkan 1.3 `synchronization2` and `cb` is outside dynamic rendering.
    unsafe { dev.cmd_pipeline_barrier2(cb, &dep_info) };
}

fn cmd_resident_surface_barrier(
    dev: &ash::Device,
    cb: vk::CommandBuffer,
    image: vk::Image,
    aspect_mask: vk::ImageAspectFlags,
    old_layout: Lay,
    new_layout: Lay,
) {
    cmd_resident_surface_barrier_layers(dev, cb, image, aspect_mask, 1, old_layout, new_layout);
}

#[expect(
    clippy::too_many_arguments,
    reason = "each argument is one field of the image barrier"
)]
fn cmd_resident_surface_barrier_mip(
    dev: &ash::Device,
    cb: vk::CommandBuffer,
    image: vk::Image,
    aspect_mask: vk::ImageAspectFlags,
    base_mip_level: u32,
    base_array_layer: u32,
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
            base_mip_level,
            level_count: 1,
            base_array_layer,
            layer_count: 1,
        })];
    let dep_info = vk::DependencyInfo::default().image_memory_barriers(&img_barrier);
    // SAFETY: `dev` enables Vulkan 1.3 `synchronization2` and `cb` is outside dynamic rendering.
    unsafe { dev.cmd_pipeline_barrier2(cb, &dep_info) };
}

fn cmd_resident_surface_barrier_layers(
    dev: &ash::Device,
    cb: vk::CommandBuffer,
    image: vk::Image,
    aspect_mask: vk::ImageAspectFlags,
    layer_count: u32,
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
            layer_count: layer_count.max(1),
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
        /// Guest instance ID of `first_instance`.
        instance_id_offset: u32,
    },
    Indexed {
        indices: &'a [u8],
        index_type: Maxwell3dIndexType,
        index_count: u32,
        instance_count: u32,
        first_index: u32,
        vertex_offset: i32,
        first_instance: u32,
        /// Guest instance ID of `first_instance`.
        instance_id_offset: u32,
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
    pub xfb_config: Option<Arc<XfbConfig>>,
    pub xfb_buffers: &'a [XfbBufferTarget],
}

pub(crate) struct FusedDrawOutput {
    pub color_raw: Vec<Vec<u8>>,
    pub depth: Option<Vec<u8>>,
    pub stencil: Option<Vec<u8>>,
    pub ssbo_readbacks: Vec<(u32, Vec<u8>)>,
    pub storage_image_readbacks: Vec<(u32, Vec<u8>)>,
    pub xfb_readbacks: Vec<(u8, Vec<u8>)>,
}

/// Source for a resident RT/ZETA sampled as a 2D texture in a draw (`Lote 3C-1`).
#[derive(Debug, Clone)]
pub(crate) enum ResidentTexSource {
    /// Sample directly from the resident `VkImage` (not an active write target of this draw).
    Direct {
        handle: Option<ImageHandle>,
        surface_key: ResidentSurfaceKey,
        vk_format: vk::Format,
        aspect: vk::ImageAspectFlags,
        swizzle: [vk::ComponentSwizzle; 4],
    },
    /// Bound as an active write target of this draw (or cropped to logical GOB-unaligned width):
    /// copy GPU-to-GPU via `vkCmdCopyImage` first.
    FeedbackCopy {
        handle: Option<ImageHandle>,
        surface_key: ResidentSurfaceKey,
        vk_format: vk::Format,
        aspect: vk::ImageAspectFlags,
        swizzle: [vk::ComponentSwizzle; 4],
        copy_extent: Option<(u32, u32)>,
    },
    /// Multi-mip 2D or 6-face Cubemap view whose slices are individually resident surfaces:
    /// assemble GPU-to-GPU via per-slice `vkCmdCopyImage` into a cached `VkImage`.
    MipChainAssemble {
        /// Ordered `(surface_key, dst_layer, dst_mip, width, height)` for each face/mip slice.
        mips: Arc<[MipChainSlice]>,
        mip_levels: u32,
        array_layers: u32,
        cube_compatible: bool,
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

const SOFT_BATCHED_RESIDENT_OPS: u32 = 2048;
const MAX_BATCHED_RESIDENT_OPS: u32 = 4096;
const MAX_IN_FLIGHT_BATCHES: usize = 8;
const MAX_EAGER_STAGING_POOL: usize = 8;

struct InFlightBatch {
    cb: vk::CommandBuffer,
    desc_pool: vk::DescriptorPool,
    upload_ring: Option<VkUploadStreamRing>,
    transient: DrawTransient,
    fence: GpuFenceSeq,
}

struct FreeBatchSlot {
    cb: vk::CommandBuffer,
    desc_pool: vk::DescriptorPool,
    upload_ring: Option<VkUploadStreamRing>,
}
const MIN_BATCH_RING_HEADROOM_BYTES: u64 = 2 * 1024 * 1024;

type PendingCoherenceCommit = (
    ResidentSurfaceKey,
    Option<u64>,
    Arc<[(PageIndex, ContentEpoch)]>,
);

/// Lightweight snapshot of a resident surface entry for sink-side RT-as-texture & hit checks.
#[derive(Debug, Clone)]
pub(crate) struct ResidentSurfaceSnapshot {
    pub(crate) handle: Option<ImageHandle>,
    pub(crate) key: ResidentSurfaceKey,
    pub(crate) image_id: u64,
    pub(crate) base_format: vk::Format,
    pub(crate) supports_storage: bool,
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

/// Per-RT attachment descriptor for [`Maxwell3dVkSession::execute_resident_draw`].
pub(crate) struct ResidentRtAttachmentReq {
    pub(crate) handle: Option<ImageHandle>,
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
    pub(crate) handle: Option<ImageHandle>,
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
    /// TIC indices cleared back to null during an incremental patch (`resident_only == true`).
    pub(crate) cleared_tics: &'a [u32],
    /// Samplers by TSC index.
    pub(crate) samplers: &'a [(u32, Maxwell3dSamplerConfig)],
    /// When true, only `textures`, `resident_bindings`, `cleared_tics`, and `samplers` are
    /// patched on top of the existing heap state.
    pub(crate) resident_only: bool,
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

/// Resident VRAM storage image binding (2D or 2D-array) for a graphics draw.
pub(crate) struct ResidentGraphicsStorageImageReq {
    pub(crate) stage: ShaderStage,
    pub(crate) descriptor_binding: u32,
    pub(crate) target: viberden_shader::TexTarget,
    pub(crate) handle: Option<ImageHandle>,
    pub(crate) key: ResidentSurfaceKey,
    pub(crate) vk_format: vk::Format,
    pub(crate) writable: bool,
    pub(crate) initial_pixels: Option<Vec<u8>>,
    pub(crate) packing_meta: ResidentSurfacePackingMeta,
    pub(crate) region_write_epoch: Option<u64>,
    pub(crate) page_stamps: Arc<[(PageIndex, ContentEpoch)]>,
}

/// Draw request for [`Maxwell3dVkSession::execute_resident_draw`].
pub(crate) struct ResidentDrawRequest<'a> {
    pub(crate) rts: &'a [Option<ResidentRtAttachmentReq>],
    pub(crate) zeta: Option<&'a ResidentZetaAttachmentReq>,
    /// Render area `(width, height)` used when both `rts` and `zeta` are absent (targetless draws).
    pub(crate) fallback_render_extent: (u32, u32),
    pub(crate) resident_textures: &'a [ResidentTexBinding],
    pub(crate) normal_textures: &'a [(ShaderStage, u32, Maxwell3dTextureUpload<'a>, u64)],
    pub(crate) evict_texture_content_ids: &'a [u64],
    /// Bindless heap content when a stage reads the heap.
    pub(crate) heap: Option<HeapDrawInput<'a>>,
    pub(crate) desc: &'a Maxwell3dDrawDesc<'a>,
    pub(crate) cbuf_ids: &'a [u64],
    pub(crate) vs_digest: Option<ShaderBytecodeDigest>,
    pub(crate) fs_digest: Option<ShaderBytecodeDigest>,
    pub(crate) tessellation: Option<Maxwell3dTessellationStages<'a>>,
    pub(crate) extra_blend_states: &'a [BlendState],
    pub(crate) ssbos: &'a [(ShaderStage, u32, &'a [u8])],
    pub(crate) ssbo_updates: &'a [ResidentSsboUpdate],
    pub(crate) shared_ssbos: &'a [Maxwell3dSharedSsboGroup<'a>],
    pub(crate) storage_images: &'a [Maxwell3dStorageImageInput<'a>],
    pub(crate) resident_storage_images: &'a [ResidentGraphicsStorageImageReq],
    /// GPU-resident vertex buffer bindings `(binding, content_id, offset, size_bytes)` stored in
    /// `self.resident_ssbos`, avoiding per-draw CPU reads and upload-ring copies.
    pub(crate) resident_vbs: &'a [(u32, u64, u64, u64)],
    /// GPU-resident index buffer binding `(content_id, offset_at_first_index, slice_bytes)` stored
    /// in `self.resident_ssbos`.
    pub(crate) resident_ib: Option<(u64, u64, u64)>,
    /// Precomputed maximum non-restart index for indexed draws so the worker skips rescanning.
    pub(crate) cached_max_index: MaxIndexScan,
    pub(crate) xfb_config: Option<Arc<XfbConfig>>,
    pub(crate) xfb_buffers: &'a [XfbBufferTarget],
    pub(crate) kind: DrawKind<'a>,
}

/// Result of [`Maxwell3dVkSession::execute_resident_draw`].
pub(crate) struct ResidentDrawOutput {
    pub(crate) rt_ids: [(u64, u64, bool); MAX_COLOR_ATTACHMENTS],
    pub(crate) rt_ids_len: u8,
    pub(crate) zeta_id: Option<(u64, u64, bool)>,
    pub(crate) storage_img_ids: Vec<(u64, u64, bool)>,
    pub(crate) ssbo_readbacks: Vec<(u32, Vec<u8>)>,
    pub(crate) storage_image_readbacks: Vec<(u32, Vec<u8>)>,
    pub(crate) xfb_readbacks: Vec<(u8, Vec<u8>)>,
}

impl ResidentDrawOutput {
    #[inline]
    pub(crate) fn rt_ids(&self) -> &[(u64, u64, bool)] {
        self.rt_ids
            .get(..usize::from(self.rt_ids_len))
            .unwrap_or(&self.rt_ids)
    }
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
/// Incremental lifecycle updates for GPU-resident SSBOs (`SsboContentCache` -> worker).
pub(crate) enum ResidentSsboUpdate {
    Upload {
        content_id: u64,
        bytes: Arc<Vec<u8>>,
        /// When `true`, allocates `HOST_CACHED` readback memory and retains a CPU shadow copy
        /// so writable compute dispatches can diff changed spans directly on the mapped pointer.
        host_cached: bool,
    },
    Patch {
        content_id: u64,
        patches: Vec<(u64, Vec<u8>)>,
    },
    Evict {
        content_id: u64,
    },
}

/// Read-only 4 KiB page-granular diff between `shadow` and a mapped `HOST_CACHED` GPU staging
/// slice, returning only changed `(offset, bytes)` spans without mutating `shadow`.
pub(crate) fn diff_against_shadow(shadow: &[u8], live: &[u8]) -> Vec<(usize, Vec<u8>)> {
    const PAGE: usize = 4096;
    let len = shadow.len().min(live.len());
    let mut out: Vec<(usize, Vec<u8>)> = Vec::new();
    let mut page_start = 0usize;
    while page_start < len {
        let page_end = page_start.saturating_add(PAGE).min(len);
        if let (Some(sh_pg), Some(lv_pg)) = (
            shadow.get(page_start..page_end),
            live.get(page_start..page_end),
        ) && sh_pg != lv_pg
        {
            // One span covers everything between the first and last change of a page, so strided GPU
            // writes give one writeback per page instead of hundreds.
            let mut first = 0usize;
            let pg_len = sh_pg.len();
            while first < pg_len && sh_pg.get(first) == lv_pg.get(first) {
                first = first.saturating_add(1);
            }
            let mut last = pg_len;
            while last > first
                && sh_pg.get(last.saturating_sub(1)) == lv_pg.get(last.saturating_sub(1))
            {
                last = last.saturating_sub(1);
            }
            if first < last
                && let Some(slice) = lv_pg.get(first..last)
            {
                let abs_first = page_start.saturating_add(first);
                if let Some((prev_start, prev_bytes)) = out.last_mut()
                    && prev_start.saturating_add(prev_bytes.len()) == abs_first
                {
                    prev_bytes.extend_from_slice(slice);
                } else {
                    out.push((abs_first, slice.to_vec()));
                }
            }
        }
        page_start = page_end;
    }
    out
}

/// Fast 4 KiB page-granular diff between a shadow buffer and a persistently mapped `HOST_CACHED`
/// GPU buffer, updating `shadow` in place and returning only the changed `(offset, bytes)` spans.
pub(crate) fn diff_and_update_shadow(shadow: &mut [u8], live: &[u8]) -> Vec<(usize, Vec<u8>)> {
    let spans = diff_against_shadow(shadow, live);
    for (start, bytes) in &spans {
        if let Some(stale) = shadow.get_mut(*start..start.saturating_add(bytes.len())) {
            stale.copy_from_slice(bytes);
        }
    }
    spans
}

/// Compute SSBO binding payload for [`Maxwell3dVkSession::execute_resident_compute_dispatch`].
pub(crate) enum ResidentComputeSsboSlice {
    Resident {
        content_id: u64,
        buf_offset: u64,
        len: usize,
        sub_offset: usize,
        /// Exact writable byte length starting at `buf_offset + sub_offset` (proven shader write
        /// extent when bounded, else `len.saturating_sub(sub_offset)`).
        dirty_len: usize,
    },
    Inline(Vec<u8>),
}

/// Sparse changed-byte readback for a writable resident compute SSBO.
pub(crate) struct ResidentComputeSsboDiff {
    pub(crate) binding: u32,
    pub(crate) spans: Vec<(usize, Vec<u8>)>,
}

/// Controls which history-predicted SSBOs are skipped when coalescing eager DMA copies on batch
/// submission (e.g. to avoid duplicating copies already recorded by `readback_dirty_resident_ssbos`).
#[derive(Clone, Copy)]
enum EagerSkip<'a> {
    None,
    All,
    Ids(&'a [u64]),
}

/// Constant-buffer payload for a resident compute dispatch: either CPU-uploaded bytes or a
/// zero-readback slice directly backed by a live GPU-resident SSBO `vk::Buffer`.
pub(crate) enum ResidentComputeUbo {
    Inline(crate::maxwell_3d_sink::CbufData),
    ResidentSsbo {
        content_id: u64,
        buf_offset: u64,
        len: usize,
        /// When `true` (e.g. same-dispatch writable SSBO overlaps this UBO), snapshot via a
        /// GPU-to-GPU `vkCmdCopyBuffer` into a transient UBO buffer instead of aliasing live.
        snapshot_copy: bool,
    },
}

/// Request payload for executing a compute dispatch directly on [`Maxwell3dVkSession`].
pub(crate) struct ResidentComputeReq {
    pub(crate) spirv: Arc<[u32]>,
    pub(crate) spirv_hash: [u8; 32],
    pub(crate) grid: [u32; 3],
    pub(crate) uses_bindless_heap: bool,
    pub(crate) ubos: Vec<(u32, ResidentComputeUbo)>,
    pub(crate) ssbos: Vec<(u32, ResidentComputeSsboSlice, bool)>,
    pub(crate) ssbo_updates: Vec<ResidentSsboUpdate>,
    pub(crate) shared_ssbos: Vec<crate::kepler_compute_sink::ComputeSharedSsboGroup>,
    pub(crate) storage_images: Vec<crate::kepler_compute_sink::ComputeStorageImageReq>,
    pub(crate) sampled_textures: Vec<crate::kepler_compute_sink::ComputeSampledTextureReq>,
    pub(crate) evict_texture_content_ids: Vec<u64>,
    pub(crate) eager_readback_ids: Vec<(u64, u64)>,
}

/// Readback result from [`Maxwell3dVkSession::execute_resident_compute_dispatch`].
#[derive(Default)]
pub(crate) struct ResidentComputeOutput {
    pub(crate) resident_ssbo_diffs: Vec<ResidentComputeSsboDiff>,
    pub(crate) inline_ssbo_readbacks: Vec<(u32, Vec<u8>)>,
    pub(crate) image_readbacks: Vec<(u32, Vec<u8>)>,
    pub(crate) newly_dirty_surfaces: Vec<DirtySurfaceRanges>,
    /// 0 = deferred, 1 = `sync_wr_inline_ssbo`, 2 = `sync_wr_inline_simg`, 3 = `sync_other`.
    pub(crate) defer_status: u8,
}

#[derive(Default)]
struct ResidentComputeState {
    pipelines: FxHashMap<
        crate::kepler_compute_sink::ComputePipelineKey,
        crate::kepler_compute_sink::CachedComputePipeline,
    >,
    ubo_pool: Vec<VkBufferEntry>,
    ssbo_upload_pool: Vec<VkBufferEntry>,
    ssbo_readback_pool: Vec<VkBufferEntry>,
    image_pool: Vec<(
        crate::kepler_compute_sink::PooledComputeImageKey,
        crate::kepler_compute_sink::PooledComputeImage,
    )>,
    img_upload_staging_pool: Vec<VkBufferEntry>,
    img_readback_staging_pool: Vec<VkBufferEntry>,
}

impl ResidentComputeState {
    fn destroy(&mut self, ctx: &VkHeadlessContext, dev: &ash::Device) {
        for b in self
            .ubo_pool
            .drain(..)
            .chain(self.ssbo_upload_pool.drain(..))
            .chain(self.ssbo_readback_pool.drain(..))
            .chain(self.img_upload_staging_pool.drain(..))
            .chain(self.img_readback_staging_pool.drain(..))
        {
            b.destroy(ctx);
        }
        for (_, img) in self.image_pool.drain(..) {
            img.destroy(ctx);
        }
        for (_, pipe) in self.pipelines.drain() {
            pipe.destroy(dev);
        }
    }
}

struct SsboPatchCopy {
    src_buf: vk::Buffer,
    src_off: u64,
    dst_buf: vk::Buffer,
    dst_off: u64,
    size: u64,
}

/// Reserved `content_id` for shared zero-filled dummy buffers backing NULL guest SSBO pointers.
pub(crate) const NULL_SSBO_CONTENT_ID: u64 = u64::MAX;

struct PendingEagerSsboReadback {
    /// Sorted disjoint dirty spans `(start, end, stg_off)` copied into `staging`.
    spans: Vec<(usize, usize, u64)>,
    total_bytes: u64,
    write_gen: u64,
    puller_write_seq: u64,
    fence: u64,
    staging: VkBufferEntry,
}

#[derive(Default)]
pub(crate) struct ResidentSsboBuffers {
    /// This draw's slices that name cached content, by `(data address, len)`. The request owning
    /// those bytes outlives the draw; the map is set before the draw and cleared once its
    /// descriptors are prepared.
    draw_contents: FxHashMap<(usize, usize), u64>,
    /// Direct `(stage, descriptor_binding) -> (content_id, offset, len)` bindings for resident SSBOs
    /// whose backing bytes already live in `self.buffers` (avoids cloning `Arc<Vec<u8>>`).
    draw_resident_bindings: FxHashMap<(u8, u32), (u64, u64, usize)>,
    /// Direct `(stage, cbuf_slot) -> (content_id, offset, len)` bindings for 3D UBOs backed directly
    /// by a live GPU-dirty resident SSBO `vk::Buffer` (zero GPU-to-CPU landing).
    draw_resident_ubos: FxHashMap<(u8, u32), (u64, u64, usize)>,
    buffers: FxHashMap<u64, ResidentSsboBuffer>,
    /// Reusable `HOST_CACHED` staging buffer for DMA readbacks of `DEVICE_LOCAL` dirty SSBOs.
    readback_staging: Option<VkBufferEntry>,
    /// Non-blocking eager readback copies already submitted on the GPU for history-predicted SSBOs.
    eager_readbacks: FxHashMap<u64, PendingEagerSsboReadback>,
    /// Completed `HOST_CACHED` staging buffers ready to be reused by future eager readbacks.
    eager_staging_pool: Vec<VkBufferEntry>,
    total_bytes: u64,
    seq: u64,
}

struct ResidentSsboBuffer {
    entry: VkBufferEntry,
    shadow: Option<Vec<u8>>,
    dirty_min: usize,
    dirty_max: usize,
    /// Sorted, disjoint, non-adjacent dirty byte intervals `[start, end)` within `entry`.
    dirty_spans: Vec<(usize, usize)>,
    write_gen: u64,
    puller_write_seq: u64,
    eager_history: bool,
    last_used: u64,
}

impl ResidentSsboBuffer {
    fn clear_dirty(&mut self) {
        self.dirty_min = usize::MAX;
        self.dirty_max = 0;
        self.dirty_spans.clear();
    }

    fn insert_dirty_span(&mut self, start: usize, end: usize) {
        if start >= end {
            return;
        }
        self.dirty_min = self.dirty_min.min(start);
        self.dirty_max = self.dirty_max.max(end);
        // Fast path: already contained in an existing interval.
        if self
            .dirty_spans
            .iter()
            .any(|&(s, e)| start >= s && end <= e)
        {
            return;
        }
        let pos = self.dirty_spans.partition_point(|&(s, _)| s < start);
        self.dirty_spans.insert(pos, (start, end));
        // Merge any touching or overlapping intervals.
        let mut w = 0usize;
        for r in 1..self.dirty_spans.len() {
            if let (Some(&(s, e)), Some(&(_, cur_end))) =
                (self.dirty_spans.get(r), self.dirty_spans.get(w))
            {
                if s <= cur_end {
                    if let Some(slot) = self.dirty_spans.get_mut(w) {
                        slot.1 = cur_end.max(e);
                    }
                } else {
                    w = w.saturating_add(1);
                    if let Some(slot) = self.dirty_spans.get_mut(w) {
                        *slot = (s, e);
                    }
                }
            }
        }
        self.dirty_spans.truncate(w.saturating_add(1));
    }
}

impl ResidentSsboBuffers {
    pub(crate) fn note_draw_contents(
        &mut self,
        contents: impl IntoIterator<Item = (usize, usize, u64)>,
    ) {
        self.seq = self.seq.saturating_add(1);
        self.draw_contents.clear();
        self.draw_contents.extend(
            contents
                .into_iter()
                .map(|(addr, len, id)| ((addr, len), id)),
        );
    }

    pub(crate) fn note_resident_bindings(
        &mut self,
        bindings: impl IntoIterator<Item = (ShaderStage, u32, u64, u64, usize)>,
    ) {
        self.seq = self.seq.saturating_add(1);
        self.draw_resident_bindings.clear();
        self.draw_resident_bindings.extend(
            bindings
                .into_iter()
                .map(|(st, b, id, offset, len)| ((st.as_u8(), b), (id, offset, len))),
        );
    }

    pub(crate) fn note_resident_ubos(
        &mut self,
        bindings: impl IntoIterator<Item = (ShaderStage, u32, u64, u64, usize)>,
    ) {
        self.seq = self.seq.saturating_add(1);
        self.draw_resident_ubos.clear();
        self.draw_resident_ubos.extend(
            bindings
                .into_iter()
                .map(|(st, slot, id, offset, len)| ((st.as_u8(), slot), (id, offset, len))),
        );
    }

    #[inline]
    pub(crate) fn clear_resident_ubos(&mut self) {
        if !self.draw_resident_ubos.is_empty() {
            self.draw_resident_ubos.clear();
        }
    }

    #[inline]
    pub(crate) fn has_resident_ubos(&self) -> bool {
        !self.draw_resident_ubos.is_empty()
    }

    #[inline]
    fn resident_ubo_binding(&self, stage: ShaderStage, slot: u32) -> Option<(u64, u64, usize)> {
        if self.draw_resident_ubos.is_empty() {
            return None;
        }
        self.draw_resident_ubos.get(&(stage.as_u8(), slot)).copied()
    }

    fn apply_updates(
        &mut self,
        ctx: &VkHeadlessContext,
        ring: &mut VkUploadStreamRing,
        host_flags: Mpf,
        updates: &[ResidentSsboUpdate],
        transient: &mut DrawTransient,
    ) -> Res<Vec<SsboPatchCopy>> {
        let mut copies = Vec::new();
        let seq = self.seq;
        let ssbo_usage = BufUse::STORAGE_BUFFER
            .bitor(BufUse::UNIFORM_BUFFER)
            .bitor(BufUse::TRANSFER_DST)
            .bitor(BufUse::TRANSFER_SRC)
            .bitor(BufUse::VERTEX_BUFFER)
            .bitor(BufUse::INDEX_BUFFER);
        for upd in updates {
            match upd {
                ResidentSsboUpdate::Evict { content_id } => {
                    if let Some(removed) = self.buffers.remove(content_id) {
                        self.total_bytes =
                            self.total_bytes.saturating_sub(removed.entry.size_bytes);
                        transient.owned_buffers.push(removed.entry);
                    }
                }
                ResidentSsboUpdate::Upload {
                    content_id,
                    bytes,
                    host_cached,
                } => {
                    if let Some(prev) = self.buffers.remove(content_id) {
                        self.total_bytes = self.total_bytes.saturating_sub(prev.entry.size_bytes);
                        transient.owned_buffers.push(prev.entry);
                    }
                    let len = u64::try_from(bytes.len())
                        .map_err(|_| E::RecorderStateViolation("ssbo_range_overflow"))?
                        .max(4);
                    // Keep all resident SSBOs in `DEVICE_LOCAL` VRAM (falling back to host-visible
                    // only on software/UMA devices) so compute/3D shaders run at full VRAM bandwidth
                    // instead of across PCIe. Initial bytes transfer via `vkCmdCopyBuffer`.
                    let entry =
                        VkBufferEntry::create(ctx, len, ssbo_usage, Mpf::DEVICE_LOCAL, true)?;
                    if !bytes.is_empty() {
                        let dst_buf = entry.buffer;
                        let (src_buf, src_off) = match alloc_transient_buffer(
                            ctx,
                            ring,
                            bytes,
                            4,
                            BufUse::TRANSFER_SRC,
                            host_flags,
                            transient,
                        ) {
                            Ok(v) => v,
                            Err(e) => {
                                entry.destroy(ctx);
                                return Err(e);
                            }
                        };
                        copies.push(SsboPatchCopy {
                            src_buf,
                            src_off,
                            dst_buf,
                            dst_off: 0,
                            size: bytes.len() as u64,
                        });
                    }
                    self.total_bytes = self.total_bytes.saturating_add(len);
                    self.buffers.insert(
                        *content_id,
                        ResidentSsboBuffer {
                            entry,
                            shadow: host_cached.then(|| bytes.as_ref().clone()),
                            dirty_min: usize::MAX,
                            dirty_max: 0,
                            dirty_spans: Vec::new(),
                            write_gen: 1,
                            puller_write_seq: 0,
                            eager_history: false,
                            last_used: seq,
                        },
                    );
                }
                ResidentSsboUpdate::Patch {
                    content_id,
                    patches,
                } => {
                    let Some(buf) = self.buffers.get_mut(content_id) else {
                        continue;
                    };
                    buf.last_used = seq;
                    buf.write_gen = buf.write_gen.wrapping_add(1);
                    let dst_buf = buf.entry.buffer;
                    let dst_size = buf.entry.size_bytes;
                    for (dst_off, patch_bytes) in patches {
                        let size = u64::try_from(patch_bytes.len()).unwrap_or(0);
                        if size == 0 || dst_off.saturating_add(size) > dst_size {
                            continue;
                        }
                        if let Some(ref mut shadow) = buf.shadow
                            && let Ok(off_u) = usize::try_from(*dst_off)
                            && let Some(dst_slice) =
                                shadow.get_mut(off_u..off_u.saturating_add(patch_bytes.len()))
                        {
                            dst_slice.copy_from_slice(patch_bytes);
                        }
                        let (src_buf, src_off) = alloc_transient_buffer(
                            ctx,
                            ring,
                            patch_bytes,
                            4,
                            BufUse::TRANSFER_SRC,
                            host_flags,
                            transient,
                        )?;
                        copies.push(SsboPatchCopy {
                            src_buf,
                            src_off,
                            dst_buf,
                            dst_off: *dst_off,
                            size,
                        });
                    }
                }
            }
        }
        Ok(copies)
    }

    fn resident_for_binding(
        &mut self,
        ctx: &VkHeadlessContext,
        stage: ShaderStage,
        binding: u32,
        host_flags: Mpf,
    ) -> Res<Option<(vk::Buffer, u64, u64)>> {
        let Some(&(content_id, offset_u64, len_usize)) =
            self.draw_resident_bindings.get(&(stage.as_u8(), binding))
        else {
            return Ok(None);
        };
        let len_u64 = u64::try_from(len_usize)
            .map_err(|_| E::RecorderStateViolation("ssbo_range_overflow"))?;
        if len_u64 == 0 || len_u64 > MAX_SSBO_BIND_RANGE {
            return Err(E::RecorderStateViolation("ssbo_range_overflow"));
        }
        let end_u64 = offset_u64
            .checked_add(len_u64)
            .ok_or(E::RecorderStateViolation("ssbo_range_overflow"))?;
        let seq = self.seq;
        if let Some(buf) = self.buffers.get_mut(&content_id)
            && buf.entry.size_bytes >= end_u64
        {
            buf.last_used = seq;
            return Ok(Some((buf.entry.buffer, offset_u64, len_u64)));
        }
        if content_id == NULL_SSBO_CONTENT_ID && offset_u64 == 0 {
            let alloc_len = len_u64.max(4096);
            let ssbo_usage = BufUse::STORAGE_BUFFER
                .bitor(BufUse::TRANSFER_DST)
                .bitor(BufUse::VERTEX_BUFFER)
                .bitor(BufUse::INDEX_BUFFER);
            let entry = VkBufferEntry::create(ctx, alloc_len, ssbo_usage, host_flags, false)?;
            let zeros = vec![0u8; usize::try_from(alloc_len).unwrap_or(4096)];
            if let Err(e) = entry.write_host(ctx, &zeros) {
                entry.destroy(ctx);
                return Err(e);
            }
            let buffer = entry.buffer;
            self.total_bytes = self.total_bytes.saturating_add(alloc_len);
            self.buffers.insert(
                content_id,
                ResidentSsboBuffer {
                    entry,
                    shadow: None,
                    dirty_min: usize::MAX,
                    dirty_max: 0,
                    dirty_spans: Vec::new(),
                    write_gen: 0,
                    puller_write_seq: 0,
                    eager_history: false,
                    last_used: seq,
                },
            );
            return Ok(Some((buffer, 0, len_u64)));
        }
        Ok(None)
    }

    fn resident_geom_buffer(
        &mut self,
        content_id: u64,
        offset: u64,
        size_bytes: u64,
    ) -> Option<(vk::Buffer, u64, u64)> {
        let end = offset.checked_add(size_bytes)?;
        let seq = self.seq;
        let buf = self.buffers.get_mut(&content_id)?;
        if buf.entry.size_bytes >= end {
            buf.last_used = seq;
            Some((buf.entry.buffer, offset, size_bytes))
        } else {
            None
        }
    }

    fn buffer_by_content_id(
        &mut self,
        ctx: &VkHeadlessContext,
        content_id: u64,
        len_u64: u64,
        host_flags: Mpf,
    ) -> Res<Option<vk::Buffer>> {
        let seq = self.seq;
        if let Some(buf) = self.buffers.get_mut(&content_id)
            && buf.entry.size_bytes >= len_u64
        {
            buf.last_used = seq;
            return Ok(Some(buf.entry.buffer));
        }
        if content_id == NULL_SSBO_CONTENT_ID {
            let alloc_len = len_u64.max(4096);
            let ssbo_usage = BufUse::STORAGE_BUFFER
                .bitor(BufUse::TRANSFER_DST)
                .bitor(BufUse::VERTEX_BUFFER)
                .bitor(BufUse::INDEX_BUFFER);
            let entry = VkBufferEntry::create(ctx, alloc_len, ssbo_usage, host_flags, false)?;
            let zeros = vec![0u8; usize::try_from(alloc_len).unwrap_or(4096)];
            if let Err(e) = entry.write_host(ctx, &zeros) {
                entry.destroy(ctx);
                return Err(e);
            }
            let buffer = entry.buffer;
            self.total_bytes = self.total_bytes.saturating_add(alloc_len);
            self.buffers.insert(
                content_id,
                ResidentSsboBuffer {
                    entry,
                    shadow: None,
                    dirty_min: usize::MAX,
                    dirty_max: 0,
                    dirty_spans: Vec::new(),
                    write_gen: 0,
                    puller_write_seq: 0,
                    eager_history: false,
                    last_used: seq,
                },
            );
            return Ok(Some(buffer));
        }
        Ok(None)
    }

    fn mark_dirty_range(&mut self, content_id: u64, dirty_start: u64, dirty_len: usize) -> Res<()> {
        let Some(buf) = self.buffers.get_mut(&content_id) else {
            return Err(E::RecorderStateViolation("missing_resident_writable_ssbo"));
        };
        let start = usize::try_from(dirty_start)
            .map_err(|_| E::RecorderStateViolation("ssbo_range_overflow"))?;
        let max_size = usize::try_from(buf.entry.size_bytes).unwrap_or(usize::MAX);
        let end = start
            .checked_add(dirty_len)
            .ok_or(E::RecorderStateViolation("ssbo_range_overflow"))?
            .min(max_size);
        if start < end {
            buf.insert_dirty_span(start, end);
            buf.write_gen = buf.write_gen.wrapping_add(1);
        }
        Ok(())
    }

    fn collect_dirty_copy_jobs(&self, filter_ids: Option<&[u64]>) -> (Vec<DirtyCopyJob>, u64) {
        let mut jobs = Vec::new();
        let mut cur_off = 0u64;
        for (&content_id, buf) in &self.buffers {
            if buf.dirty_spans.is_empty() {
                continue;
            }
            if let Some(ids) = filter_ids
                && !ids.contains(&content_id)
            {
                continue;
            }
            for &(start, end) in &buf.dirty_spans {
                if start >= end {
                    continue;
                }
                let len_u64 = end.saturating_sub(start) as u64;
                let stg_off = (cur_off.saturating_add(15)) & !15;
                cur_off = stg_off.saturating_add(len_u64);
                jobs.push((content_id, buf.entry.buffer, start, end, stg_off));
            }
        }
        (jobs, cur_off)
    }

    fn diff_dirty_from_staging(
        &mut self,
        jobs: &[DirtyCopyJob],
        total_staging_bytes: u64,
    ) -> Res<Vec<SsboReadback>> {
        let total_usize = usize::try_from(total_staging_bytes)
            .map_err(|_| E::RecorderStateViolation("ssbo_range_overflow"))?;
        let Some(ref staging) = self.readback_staging else {
            return Err(E::RecorderStateViolation("missing_ssbo_readback_staging"));
        };
        let live_all = staging.mapped_slice(total_usize)?;
        let mut out: Vec<SsboReadback> = Vec::with_capacity(jobs.len());
        for &(content_id, _, start, end, stg_off) in jobs {
            let Some(buf) = self.buffers.get_mut(&content_id) else {
                continue;
            };
            buf.clear_dirty();
            let Some(ref mut shadow) = buf.shadow else {
                return Err(E::RecorderStateViolation("missing_resident_ssbo_shadow"));
            };
            if shadow.len() < end {
                shadow.resize(end, 0);
            }
            let stg_start = usize::try_from(stg_off)
                .map_err(|_| E::RecorderStateViolation("ssbo_range_overflow"))?;
            let stg_end = stg_start
                .checked_add(end.saturating_sub(start))
                .ok_or(E::RecorderStateViolation("ssbo_range_overflow"))?;
            let live = live_all
                .get(stg_start..stg_end)
                .ok_or(E::RecorderStateViolation("ssbo_range_overflow"))?;
            let stale = shadow
                .get_mut(start..end)
                .ok_or(E::RecorderStateViolation("ssbo_range_overflow"))?;
            let spans = diff_and_update_shadow(stale, live);
            if let Some((_, existing)) = out.iter_mut().find(|(cid, _)| *cid == content_id) {
                existing.reserve(spans.len());
                for (rel, bytes) in spans {
                    existing.push((start.saturating_add(rel), bytes));
                }
            } else {
                let shifted: Vec<(usize, Vec<u8>)> = spans
                    .into_iter()
                    .map(|(rel, bytes)| (start.saturating_add(rel), bytes))
                    .collect();
                out.push((content_id, shifted));
            }
        }
        Ok(out)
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
        let Some(&content_id) = self
            .draw_contents
            .get(&(data.as_ptr() as usize, data.len()))
        else {
            return Ok(None);
        };
        let len = u64::try_from(data.len())
            .map_err(|_| E::RecorderStateViolation("ssbo_range_overflow"))?;
        let seq = self.seq;
        if let Some(buf) = self.buffers.get_mut(&content_id) {
            if buf.entry.size_bytes >= len {
                buf.last_used = seq;
                return Ok(Some(buf.entry.buffer));
            }
            // Previous draw bound a shorter trimmed prefix of this same `content_id`; replace
            // with the larger prefix and defer-destroy the smaller buffer safely.
            if let Some(smaller) = self.buffers.remove(&content_id) {
                self.total_bytes = self.total_bytes.saturating_sub(smaller.entry.size_bytes);
                transient.owned_buffers.push(smaller.entry);
            }
        }
        let alloc_len = if content_id == NULL_SSBO_CONTENT_ID {
            len.max(4096)
        } else {
            len
        };
        let budget = CacheBudget::ssbos_from_device_local(ctx.handles().map_or(0, |h| {
            crate::context::sum_device_local_vram_bytes(&h.memory_properties)
        }));
        for victim in collect_lru(
            budget,
            self.total_bytes,
            alloc_len,
            self.buffers
                .iter()
                .filter(|(id, b)| {
                    **id != NULL_SSBO_CONTENT_ID
                        && (**id & (1u64 << 62)) == 0
                        && b.last_used != seq
                        && b.dirty_min >= b.dirty_max
                })
                .map(|(k, b)| (*k, b.last_used, b.entry.size_bytes)),
        ) {
            if let Some(removed) = self.buffers.remove(&victim) {
                self.total_bytes = self.total_bytes.saturating_sub(removed.entry.size_bytes);
                transient.owned_buffers.push(removed.entry);
            }
        }
        let ssbo_usage = BufUse::STORAGE_BUFFER
            .bitor(BufUse::TRANSFER_DST)
            .bitor(BufUse::VERTEX_BUFFER)
            .bitor(BufUse::INDEX_BUFFER);
        let entry = VkBufferEntry::create(ctx, alloc_len, ssbo_usage, host_flags, false)?;
        let write_res = if content_id == NULL_SSBO_CONTENT_ID {
            let zeros = vec![0u8; usize::try_from(alloc_len).unwrap_or(4096)];
            entry.write_host(ctx, &zeros)
        } else {
            entry.write_host(ctx, data)
        };
        if let Err(e) = write_res {
            entry.destroy(ctx);
            return Err(e);
        }
        let buffer = entry.buffer;
        self.total_bytes = self.total_bytes.saturating_add(alloc_len);
        self.buffers.insert(
            content_id,
            ResidentSsboBuffer {
                entry,
                shadow: None,
                dirty_min: usize::MAX,
                dirty_max: 0,
                dirty_spans: Vec::new(),
                write_gen: 0,
                puller_write_seq: 0,
                eager_history: false,
                last_used: seq,
            },
        );
        Ok(Some(buffer))
    }

    fn destroy(&mut self, ctx: &VkHeadlessContext) {
        if let Some(stg) = self.readback_staging.take() {
            stg.destroy(ctx);
        }
        for (_, eager) in self.eager_readbacks.drain() {
            eager.staging.destroy(ctx);
        }
        for stg in self.eager_staging_pool.drain(..) {
            stg.destroy(ctx);
        }
        for (_, buf) in self.buffers.drain() {
            buf.entry.destroy(ctx);
        }
        self.draw_contents.clear();
        self.draw_resident_bindings.clear();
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
    staging: Option<(vk::Buffer, u64)>,
    aspect: vk::ImageAspectFlags,
    mip_levels: u32,
    array_layers: u32,
    mip_regions: Arc<[Maxwell3dMipCopyRegion]>,
    astc_gpu_block_dims: Option<(u32, u32)>,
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
    rasterizer_state: &RasterizerState,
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

const MAX_RESIDENT_SAMPLERS: usize = 3500;

struct SamplerCacheEntry {
    sampler: vk::Sampler,
    last_used: u64,
}

#[derive(Debug, Clone)]
enum LastPresentedSource {
    None,
    Resident {
        key: ResidentSurfaceKey,
        crop: Option<[u32; 4]>,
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
    pub(crate) timing_enabled: AtomicBool,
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
    pub(crate) heap_hits: AtomicU64,
    pub(crate) heap_res_hits: AtomicU64,
    pub(crate) heap_misses_mirror: AtomicU64,
    pub(crate) heap_mir_topo: AtomicU64,
    pub(crate) heap_mir_stale: AtomicU64,
    pub(crate) heap_mir_clean: AtomicU64,
    pub(crate) heap_misses_tic: AtomicU64,
    pub(crate) heap_misses_watch: AtomicU64,
    pub(crate) heap_misses_other: AtomicU64,
    pub(crate) ssbo_ro_hits: AtomicU64,
    pub(crate) ssbo_ro_misses: AtomicU64,
    pub(crate) ssbo_rw_count: AtomicU64,
    pub(crate) land_pre_calls: AtomicU64,
    pub(crate) land_tic_calls: AtomicU64,
    pub(crate) land_rblit_calls: AtomicU64,
    pub(crate) land_bus_calls: AtomicU64,
    pub(crate) land_host_calls: AtomicU64,
    pub(crate) draw_pre_ns: AtomicU64,
    pub(crate) draw_sh_ns: AtomicU64,
    pub(crate) draw_cbuf_ns: AtomicU64,
    pub(crate) draw_simg_ns: AtomicU64,
    pub(crate) draw_geom_ns: AtomicU64,
    pub(crate) draw_rt_ns: AtomicU64,
    pub(crate) draw_send_ns: AtomicU64,
    pub(crate) draw_post_ns: AtomicU64,
    pub(crate) wk_draw_ns: AtomicU64,
    pub(crate) wk_tex_ns: AtomicU64,
    pub(crate) wk_surf_ns: AtomicU64,
    pub(crate) wk_overlap_evicts: AtomicU64,
    pub(crate) wk_fb_ns: AtomicU64,
    pub(crate) wk_fb_copies: AtomicU64,
    pub(crate) wk_pipe_ns: AtomicU64,
    pub(crate) wk_desc_ns: AtomicU64,
    pub(crate) wk_rec_ns: AtomicU64,
    pub(crate) wk_retain_ns: AtomicU64,
    pub(crate) wk_blit_ns: AtomicU64,
    pub(crate) wk_pres_ns: AtomicU64,
    pub(crate) wk_retire_ns: AtomicU64,
    pub(crate) wk_vb_ns: AtomicU64,
    pub(crate) wk_vb_bytes: AtomicU64,
    pub(crate) wk_cb_ns: AtomicU64,
    pub(crate) wk_ssbo_ns: AtomicU64,
    pub(crate) wk_simg_ns: AtomicU64,
    pub(crate) wk_dset_ns: AtomicU64,
}

impl Vk3dPerfAtomics {
    #[inline]
    pub(crate) fn timing_enabled(&self) -> bool {
        self.timing_enabled.load(Ordering::Relaxed)
    }

    #[inline]
    pub(crate) fn set_timing_enabled(&self, enabled: bool) {
        self.timing_enabled.store(enabled, Ordering::Relaxed);
    }

    #[inline]
    pub(crate) fn start_timer(&self) -> Option<Instant> {
        self.timing_enabled().then(Instant::now)
    }

    #[inline]
    pub(crate) fn add_ns_opt(counter: &AtomicU64, started: Option<Instant>) {
        if let Some(t) = started {
            let ns = u64::try_from(t.elapsed().as_nanos()).unwrap_or(u64::MAX);
            counter.fetch_add(ns, Ordering::Relaxed);
        }
    }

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
            heap_hits: self.heap_hits.load(Ordering::Relaxed),
            heap_res_hits: self.heap_res_hits.load(Ordering::Relaxed),
            heap_misses_mirror: self.heap_misses_mirror.load(Ordering::Relaxed),
            heap_mir_topo: self.heap_mir_topo.load(Ordering::Relaxed),
            heap_mir_stale: self.heap_mir_stale.load(Ordering::Relaxed),
            heap_mir_clean: self.heap_mir_clean.load(Ordering::Relaxed),
            heap_misses_tic: self.heap_misses_tic.load(Ordering::Relaxed),
            heap_misses_watch: self.heap_misses_watch.load(Ordering::Relaxed),
            heap_misses_other: self.heap_misses_other.load(Ordering::Relaxed),
            ssbo_ro_hits: self.ssbo_ro_hits.load(Ordering::Relaxed),
            ssbo_ro_misses: self.ssbo_ro_misses.load(Ordering::Relaxed),
            ssbo_rw_count: self.ssbo_rw_count.load(Ordering::Relaxed),
            land_pre_calls: self.land_pre_calls.load(Ordering::Relaxed),
            land_tic_calls: self.land_tic_calls.load(Ordering::Relaxed),
            land_rblit_calls: self.land_rblit_calls.load(Ordering::Relaxed),
            land_bus_calls: self.land_bus_calls.load(Ordering::Relaxed),
            land_host_calls: self.land_host_calls.load(Ordering::Relaxed),
            draw_pre_ns: self.draw_pre_ns.load(Ordering::Relaxed),
            draw_sh_ns: self.draw_sh_ns.load(Ordering::Relaxed),
            draw_cbuf_ns: self.draw_cbuf_ns.load(Ordering::Relaxed),
            draw_simg_ns: self.draw_simg_ns.load(Ordering::Relaxed),
            draw_geom_ns: self.draw_geom_ns.load(Ordering::Relaxed),
            draw_rt_ns: self.draw_rt_ns.load(Ordering::Relaxed),
            draw_send_ns: self.draw_send_ns.load(Ordering::Relaxed),
            draw_post_ns: self.draw_post_ns.load(Ordering::Relaxed),
            wk_draw_ns: self.wk_draw_ns.load(Ordering::Relaxed),
            wk_tex_ns: self.wk_tex_ns.load(Ordering::Relaxed),
            wk_surf_ns: self.wk_surf_ns.load(Ordering::Relaxed),
            wk_overlap_evicts: self.wk_overlap_evicts.load(Ordering::Relaxed),
            wk_fb_ns: self.wk_fb_ns.load(Ordering::Relaxed),
            wk_fb_copies: self.wk_fb_copies.load(Ordering::Relaxed),
            wk_pipe_ns: self.wk_pipe_ns.load(Ordering::Relaxed),
            wk_desc_ns: self.wk_desc_ns.load(Ordering::Relaxed),
            wk_rec_ns: self.wk_rec_ns.load(Ordering::Relaxed),
            wk_retain_ns: self.wk_retain_ns.load(Ordering::Relaxed),
            wk_blit_ns: self.wk_blit_ns.load(Ordering::Relaxed),
            wk_pres_ns: self.wk_pres_ns.load(Ordering::Relaxed),
            wk_retire_ns: self.wk_retire_ns.load(Ordering::Relaxed),
            wk_vb_ns: self.wk_vb_ns.load(Ordering::Relaxed),
            wk_vb_bytes: self.wk_vb_bytes.load(Ordering::Relaxed),
            wk_cb_ns: self.wk_cb_ns.load(Ordering::Relaxed),
            wk_ssbo_ns: self.wk_ssbo_ns.load(Ordering::Relaxed),
            wk_simg_ns: self.wk_simg_ns.load(Ordering::Relaxed),
            wk_dset_ns: self.wk_dset_ns.load(Ordering::Relaxed),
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
    pub heap_hits: u64,
    pub heap_res_hits: u64,
    pub heap_misses_mirror: u64,
    pub heap_mir_topo: u64,
    pub heap_mir_stale: u64,
    pub heap_mir_clean: u64,
    pub heap_misses_tic: u64,
    pub heap_misses_watch: u64,
    pub heap_misses_other: u64,
    pub ssbo_ro_hits: u64,
    pub ssbo_ro_misses: u64,
    pub ssbo_rw_count: u64,
    pub land_pre_calls: u64,
    pub land_tic_calls: u64,
    pub land_rblit_calls: u64,
    pub land_bus_calls: u64,
    pub land_host_calls: u64,
    pub draw_pre_ns: u64,
    pub draw_sh_ns: u64,
    pub draw_cbuf_ns: u64,
    pub draw_simg_ns: u64,
    pub draw_geom_ns: u64,
    pub draw_rt_ns: u64,
    pub draw_send_ns: u64,
    pub draw_post_ns: u64,
    pub wk_draw_ns: u64,
    pub wk_tex_ns: u64,
    pub wk_surf_ns: u64,
    pub wk_overlap_evicts: u64,
    pub wk_fb_ns: u64,
    pub wk_fb_copies: u64,
    pub wk_pipe_ns: u64,
    pub wk_desc_ns: u64,
    pub wk_rec_ns: u64,
    pub wk_retain_ns: u64,
    pub wk_blit_ns: u64,
    pub wk_pres_ns: u64,
    pub wk_retire_ns: u64,
    pub wk_vb_ns: u64,
    pub wk_vb_bytes: u64,
    pub wk_cb_ns: u64,
    pub wk_ssbo_ns: u64,
    pub wk_simg_ns: u64,
    pub wk_dset_ns: u64,
}

#[derive(Clone, Copy, PartialEq, Eq)]
struct ActiveRenderPassKey {
    render_area: vk::Rect2D,
    rasterizer_discard: bool,
    /// `(image_view, image_layout, store)` per color attachment (`[..color_view_count]`).
    color_views: [(vk::ImageView, vk::ImageLayout, bool); MAX_COLOR_ATTACHMENTS],
    color_view_count: usize,
    depth_view: Option<(vk::ImageView, vk::ImageLayout, bool)>,
    stencil_view: Option<(vk::ImageView, vk::ImageLayout, bool)>,
}

/// Reusable per-draw scratch vectors owned by [`Maxwell3dVkSession`] so steady-state resident
/// draws avoid per-draw Windows process-heap alloc/free churn.
#[derive(Default)]
struct ResidentDrawScratch {
    transient_bound_keys: Vec<(u8, u32)>,
    protected_handles: Vec<ImageHandle>,
    rt_handles: Vec<Option<ImageHandle>>,
    rt_upload_bufs: Vec<Option<(ImageHandle, vk::Buffer, u32, u32)>>,
    feedback_copies: Vec<(
        ImageHandle,
        vk::Image,
        vk::ImageAspectFlags,
        u32,
        u32,
        vk::ImageLayout,
        vk::ImageLayout,
    )>,
    mip_chain_copies: Vec<MipChainCopy>,
    direct_tex_transitions: Vec<(ImageHandle, vk::ImageAspectFlags)>,
    rsi_handles: Vec<ImageHandle>,
    rsi_upload_bufs: Vec<(ImageHandle, vk::Buffer, u32, u32, u32, u32)>,
    resident_storage_views: Vec<(ShaderStage, u32, vk::ImageView)>,
    vbs: Vec<(u32, vk::Buffer, u64, u64)>,
}

impl ResidentDrawScratch {
    fn clear(&mut self) {
        self.transient_bound_keys.clear();
        self.protected_handles.clear();
        self.rt_handles.clear();
        self.rt_upload_bufs.clear();
        self.feedback_copies.clear();
        self.mip_chain_copies.clear();
        self.direct_tex_transitions.clear();
        self.rsi_handles.clear();
        self.rsi_upload_bufs.clear();
        self.resident_storage_views.clear();
        self.vbs.clear();
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
struct ActivePassFastKey {
    rt_count: u8,
    rts: [Option<(ImageHandle, vk::Format)>; MAX_COLOR_ATTACHMENTS],
    zeta: Option<(ImageHandle, bool)>,
    rasterizer_discard: bool,
}

#[derive(Clone)]
struct LocalPipelineCacheEntry {
    vs_digest: ShaderBytecodeDigest,
    fs_digest: ShaderBytecodeDigest,
    target_formats: [MaxwellRtFormat; MAX_COLOR_ATTACHMENTS],
    target_format_len: u8,
    depth_format: MaxwellDepthFormat,
    emulated_d24: bool,
    topology: Maxwell3dTopology,
    vertex_layout: Maxwell3dVertexLayout,
    depth_state: DepthState,
    stencil_state: StencilState,
    blend_states: [BlendState; MAX_COLOR_ATTACHMENTS],
    blend_state_len: u8,
    rasterizer_state: RasterizerState,
    pipe: Arc<Maxwell3dVkPipeline>,
}

#[expect(
    clippy::struct_excessive_bools,
    reason = "each flag is an independent device capability or session option"
)]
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
    use_general_resident_layout: bool,
    /// Resident handles currently bound in the bindless heap, protected from LRU eviction even
    /// when `HitNone` skips resending unchanged heap resident bindings.
    heap_resident_handles: Vec<ImageHandle>,
    vk_pipeline_cache: vk::PipelineCache,
    device_limits: Maxwell3dDeviceLimits,
    bound_textures: FxHashMap<(u8, u32), BoundTextureSlot>,
    /// Bindless texture heap (set 1), created on the first draw whose pipeline reads it.
    bindless_heap: Option<BindlessHeap>,
    /// Lazily-created Vulkan compute ASTC -> BC3 transcoder (`astc_decode=gpu`).
    astc_gpu: Option<crate::astc_gpu::AstcGpuTranscoder>,
    /// Zero 1x1 textures behind the heap's empty slots (one per heap target) and its sampler.
    heap_null_textures: Vec<ResidentTextureImage>,
    heap_null_sampler: vk::Sampler,
    /// Samplers the heap holds or is about to hold; sampler-cache eviction spares them.
    heap_sampler_pins: FxHashSet<vk::Sampler>,
    /// Heap descriptor writes and the batch flushes they forced (diagnostic counters).
    bindless_heap_writes: u64,
    bindless_heap_flushes: u64,
    resident_textures: FxHashMap<ResidentTextureKey, ResidentTextureEntry>,
    pub(crate) resident_ssbos: ResidentSsboBuffers,
    resident_texture_bytes: usize,
    resident_texture_seq: u64,
    resident_texture_evict_gen: u64,
    resident_surfaces: ResidentSurfaceTable,
    format_blend_cache: FxHashMap<vk::Format, bool>,
    format_storage_cache: FxHashMap<vk::Format, bool>,
    compute_state: ResidentComputeState,
    unkeyed_texture_seq: u64,
    sampler_cache: FxHashMap<Maxwell3dSamplerConfig, SamplerCacheEntry>,
    sampler_seq: u64,
    rt_upload_staging: Vec<Option<VkBufferEntry>>,
    rt_readback_staging: Vec<Option<VkBufferEntry>>,
    depth_upload_staging: Option<VkBufferEntry>,
    depth_readback_staging: Option<VkBufferEntry>,
    stencil_upload_staging: Option<VkBufferEntry>,
    stencil_readback_staging: Option<VkBufferEntry>,
    upload_ring: Option<VkUploadStreamRing>,
    reusable_desc_pool: vk::DescriptorPool,
    uniform_keep_cache: UniformKeepCache,
    desc_set_cache: FxHashMap<DescSetCacheKey, vk::DescriptorSet>,
    last_desc_set: Option<(DescSetCacheKey, vk::DescriptorSet)>,
    active_batch_cb: Option<vk::CommandBuffer>,
    pending_cb: Option<vk::CommandBuffer>,
    active_render_pass: Option<ActiveRenderPassKey>,
    active_pass_fast: Option<ActivePassFastKey>,
    bound_graphics_pipeline: vk::Pipeline,
    bound_set0: Option<(vk::PipelineLayout, PreparedSet0)>,
    bound_heap_set: (vk::PipelineLayout, vk::DescriptorSet),
    bound_viewport: Option<[u32; 6]>,
    bound_scissor: Option<vk::Rect2D>,
    bound_blend_constants: Option<[u32; 4]>,
    bound_depth_bias: Option<([u32; 3], bool)>,
    bound_vbs: [Option<(vk::Buffer, u64, u64)>; 16],
    bound_ib: Option<(vk::Buffer, u64, vk::IndexType)>,
    pending_transient: DrawTransient,
    pending_ops: u32,
    in_flight_batches: std::collections::VecDeque<InFlightBatch>,
    free_batch_slots: Vec<FreeBatchSlot>,
    feedback_image_pool: Vec<PooledFeedbackImage>,
    feedback_copy_cache: FxHashMap<(ImageHandle, u32, u32), CachedFeedbackImage>,
    mip_chain_cache:
        FxHashMap<(ResidentSurfaceKey, u32, u32, bool, vk::Format), CachedMipChainImage>,
    feedback_copy_seq: u64,
    depth_to_r32_pool: Vec<VkBufferEntry>,
    resident_batch_flushes: u64,
    pending_coherence_commits: Vec<PendingCoherenceCommit>,
    gpu_profiler: GpuProfiler,
    gpu_prof_pass_begins: u32,
    gpu_prof_pass_reuses: u32,
    cp_dirty_surfaces: FxHashSet<ResidentSurfaceKey>,
    cp_dirty_ssbos: FxHashSet<u64>,
    cp_dirty_any_inline: bool,
    gfx_wrote_general_surface: bool,
    /// Graphics draw bound a resident SSBO directly as a vertex/index buffer since the last
    /// compute write barrier (needs a `VERTEX_INPUT -> COMPUTE_SHADER` `WaR` execution barrier
    /// before compute overwrites any resident SSBO in the same command buffer).
    gfx_read_ssbo_as_geom: bool,
    /// A `vkCmdCopyImage` read a `Lay::GENERAL` resident surface directly without transitioning
    /// it out of `GENERAL`; emit one `TRANSFER -> COMPUTE_SHADER` `WaR` execution barrier before
    /// the next compute write to a resident storage image in this command buffer.
    general_transfer_read_pending: bool,
    pool: PipelineCompilePool,
    shader_builds: Arc<ShaderBuildCounters>,
    /// Single-owner zero-alloc pipeline lookup cache mirroring `pool` for standard VS+FS draws
    /// with precomputed digests (cleared before `pool.destroy_cached_pipelines` and on eviction).
    local_pipeline_cache: FxHashMap<u64, Vec<LocalPipelineCacheEntry>>,
    last_local_pipeline: Option<LocalPipelineCacheEntry>,
    local_pipe_count: usize,
    local_pipe_hits: u64,
    local_pipe_evicted_seen: u64,
    fence_seq: GpuFenceSeq,
    depth_reconfigure_count: u64,
    d24_emulated_via_d32_count: u64,
    d24_early_z_unquantized_fallback_count: u64,
    oob_vertex_index_draws: u64,
    ssbo_conservative_dirty_bytes: u64,
    depth_fallback_logs: Vec<String>,
    resident_draw_scratch: ResidentDrawScratch,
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
    #[expect(
        clippy::too_many_lines,
        reason = "initializes every pool and cache of the session"
    )]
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
        let mut translate_config = config.translate_config.clone();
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
            Arc::clone(&config.shader_builds),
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
        let mut format_blend_cache = FxHashMap::default();
        format_blend_cache.insert(target.vk_format, target.supports_blend);
        let device_local_bytes = context.handles().map_or(0, |h| {
            crate::context::sum_device_local_vram_bytes(&h.memory_properties)
        });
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
            use_general_resident_layout: config.use_general_resident_layout,
            heap_resident_handles: Vec::new(),
            vk_pipeline_cache,
            device_limits,
            bound_textures: FxHashMap::default(),
            bindless_heap: None,
            astc_gpu: None,
            heap_null_textures: Vec::new(),
            heap_null_sampler: vk::Sampler::null(),
            heap_sampler_pins: FxHashSet::default(),
            bindless_heap_writes: 0,
            bindless_heap_flushes: 0,
            resident_textures: FxHashMap::default(),
            resident_ssbos: ResidentSsboBuffers::default(),
            resident_texture_bytes: 0,
            resident_texture_seq: 0,
            resident_texture_evict_gen: 0,
            resident_surfaces: ResidentSurfaceTable::from_device_local(device_local_bytes),
            format_blend_cache,
            format_storage_cache: FxHashMap::default(),
            compute_state: ResidentComputeState::default(),
            unkeyed_texture_seq: 0,
            sampler_cache: FxHashMap::default(),
            sampler_seq: 0,
            rt_upload_staging: Vec::new(),
            rt_readback_staging: Vec::new(),
            depth_upload_staging: None,
            depth_readback_staging: None,
            stencil_upload_staging: None,
            stencil_readback_staging: None,
            upload_ring: None,
            reusable_desc_pool,
            uniform_keep_cache: FxHashMap::default(),
            desc_set_cache: FxHashMap::default(),
            last_desc_set: None,
            active_batch_cb: None,
            pending_cb: None,
            active_render_pass: None,
            active_pass_fast: None,
            bound_graphics_pipeline: vk::Pipeline::null(),
            bound_set0: None,
            bound_heap_set: (vk::PipelineLayout::null(), vk::DescriptorSet::null()),
            bound_viewport: None,
            bound_scissor: None,
            bound_blend_constants: None,
            bound_depth_bias: None,
            bound_vbs: [None; 16],
            bound_ib: None,
            pending_transient: DrawTransient::empty(),
            pending_ops: 0,
            in_flight_batches: std::collections::VecDeque::new(),
            free_batch_slots: Vec::new(),
            feedback_image_pool: Vec::new(),
            feedback_copy_cache: FxHashMap::default(),
            mip_chain_cache: FxHashMap::default(),
            feedback_copy_seq: 0,
            depth_to_r32_pool: Vec::new(),
            resident_batch_flushes: 0,
            pending_coherence_commits: Vec::new(),
            gpu_profiler: GpuProfiler::new(config.gpu_profile.clone()),
            gpu_prof_pass_begins: 0,
            gpu_prof_pass_reuses: 0,
            cp_dirty_surfaces: FxHashSet::default(),
            cp_dirty_ssbos: FxHashSet::default(),
            cp_dirty_any_inline: false,
            gfx_wrote_general_surface: false,
            gfx_read_ssbo_as_geom: false,
            general_transfer_read_pending: false,
            pool,
            shader_builds: Arc::clone(&config.shader_builds),
            local_pipeline_cache: FxHashMap::default(),
            last_local_pipeline: None,
            local_pipe_count: 0,
            local_pipe_hits: 0,
            local_pipe_evicted_seen: 0,
            fence_seq: GpuFenceSeq::ZERO,
            depth_reconfigure_count: 0,
            d24_emulated_via_d32_count,
            d24_early_z_unquantized_fallback_count: 0,
            oob_vertex_index_draws: 0,
            ssbo_conservative_dirty_bytes: 0,
            depth_fallback_logs,
            resident_draw_scratch: ResidentDrawScratch::default(),
            blend_constants: [0.0; 4],
            depth_bias: DepthBiasParams::default(),
            perf: Arc::new(Vk3dPerfAtomics::default()),
            _not_send_or_sync: PhantomData,
        })
    }

    pub(crate) fn set_perf_atomics(&mut self, perf: Arc<Vk3dPerfAtomics>) {
        self.perf = perf;
    }

    /// Returns `true` when at least one submitted eager SSBO readback copy is still awaiting
    /// completion or early host landing.
    #[must_use]
    pub(crate) fn has_pending_eager_readbacks(&self) -> bool {
        !self.resident_ssbos.eager_readbacks.is_empty()
    }

    /// Polls the timeline semaphore (non-blocking) and invokes `try_land(cid, puller_write_seq,
    /// diff_spans)` for any completed fresh eager SSBO readback so guest CPU reads find the bytes
    /// already landed in `HostMemory` without faulting or draining the Puller.
    pub(crate) fn drain_completed_eager_ssbo_readbacks<F>(&mut self, mut try_land: F) -> Res<()>
    where
        F: FnMut(u64, u64, &[(usize, Vec<u8>)]) -> bool,
    {
        if self.resident_ssbos.eager_readbacks.is_empty() {
            return Ok(());
        }
        let completed = {
            let Some(ctx) = self.context.as_ref() else {
                return Ok(());
            };
            let (h, dev) = dev_handles(ctx)?;
            // SAFETY: `h.timeline_semaphore` is live for the lifetime of `ctx`.
            unsafe { dev.get_semaphore_counter_value(h.timeline_semaphore) }.unwrap_or(0)
        };
        let ready_cids: Vec<u64> = self
            .resident_ssbos
            .eager_readbacks
            .iter()
            .filter_map(|(&cid, eager)| (eager.fence <= completed).then_some(cid))
            .collect();
        if ready_cids.is_empty() {
            return Ok(());
        }
        for cid in ready_cids {
            let Some(eager) = self.resident_ssbos.eager_readbacks.remove(&cid) else {
                continue;
            };
            let is_fresh = self.resident_ssbos.buffers.get(&cid).is_some_and(|buf| {
                buf.write_gen == eager.write_gen
                    && buf.shadow.is_some()
                    && !buf.dirty_spans.is_empty()
                    && eager.puller_write_seq > 0
            });
            if is_fresh
                && let Ok(total_usize) = usize::try_from(eager.total_bytes)
                && let Ok(live_all) = eager.staging.mapped_slice(total_usize)
                && let Some(buf) = self.resident_ssbos.buffers.get_mut(&cid)
                && let Some(ref mut shadow) = buf.shadow
            {
                if let Some(&(_, max_end, _)) = eager.spans.last()
                    && shadow.len() < max_end
                {
                    shadow.resize(max_end, 0);
                }
                let mut shifted: Vec<(usize, Vec<u8>)> = Vec::new();
                let mut spans_ok = true;
                for &(start, end, stg_off) in &eager.spans {
                    let Ok(stg_start) = usize::try_from(stg_off) else {
                        spans_ok = false;
                        break;
                    };
                    let Some(stg_end) = stg_start.checked_add(end.saturating_sub(start)) else {
                        spans_ok = false;
                        break;
                    };
                    let (Some(live), Some(shadow_slice)) =
                        (live_all.get(stg_start..stg_end), shadow.get(start..end))
                    else {
                        spans_ok = false;
                        break;
                    };
                    let diffs = diff_against_shadow(shadow_slice, live);
                    shifted.reserve(diffs.len());
                    for (rel, bytes) in diffs {
                        shifted.push((start.saturating_add(rel), bytes));
                    }
                }
                if spans_ok && try_land(cid, eager.puller_write_seq, &shifted) {
                    for &(start, end, stg_off) in &eager.spans {
                        if let Ok(stg_start) = usize::try_from(stg_off)
                            && let Some(stg_end) = stg_start.checked_add(end.saturating_sub(start))
                            && let (Some(live), Some(shadow_slice)) =
                                (live_all.get(stg_start..stg_end), shadow.get_mut(start..end))
                        {
                            shadow_slice.copy_from_slice(live);
                        }
                    }
                    buf.clear_dirty();
                }
            }
            if self.resident_ssbos.eager_staging_pool.len() < MAX_EAGER_STAGING_POOL {
                self.resident_ssbos.eager_staging_pool.push(eager.staging);
            } else if let Some(ctx) = self.context.as_ref() {
                eager.staging.destroy(ctx);
            }
        }
        Ok(())
    }

    fn recycle_stale_eager_readbacks(&mut self, completed_fence: u64) {
        if self.resident_ssbos.eager_readbacks.is_empty() {
            return;
        }
        let stale_cids: Vec<u64> = self
            .resident_ssbos
            .eager_readbacks
            .iter()
            .filter_map(|(&cid, eager)| {
                let stale = self.resident_ssbos.buffers.get(&cid).is_none_or(|buf| {
                    buf.write_gen != eager.write_gen || buf.dirty_min >= buf.dirty_max
                });
                (eager.fence <= completed_fence && stale).then_some(cid)
            })
            .collect();
        for cid in stale_cids {
            if let Some(eager) = self.resident_ssbos.eager_readbacks.remove(&cid) {
                if self.resident_ssbos.eager_staging_pool.len() < MAX_EAGER_STAGING_POOL {
                    self.resident_ssbos.eager_staging_pool.push(eager.staging);
                } else if let Some(ctx) = self.context.as_ref() {
                    eager.staging.destroy(ctx);
                }
            }
        }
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
        self.pool.cache_hits().saturating_add(self.local_pipe_hits)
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
    /// Bytes of the device's `DEVICE_LOCAL` heaps (`0` before the context exists).
    pub(crate) fn device_local_bytes(&self) -> u64 {
        self.context
            .as_ref()
            .and_then(|ctx| ctx.handles().ok())
            .map_or(0, |h| {
                crate::context::sum_device_local_vram_bytes(&h.memory_properties)
            })
    }

    /// Returns the physical-device limits snapshot captured at session creation.
    #[must_use]
    pub const fn device_limits(&self) -> Maxwell3dDeviceLimits {
        self.device_limits
    }

    pub(crate) fn compute_device_limits(&self) -> crate::kepler_compute_sink::ComputeDeviceLimits {
        if let Some(ctx) = self.context.as_ref()
            && let Ok(h) = ctx.handles()
        {
            // SAFETY: `h.instance` and `h.physical_device` are live Vulkan handles.
            let props = unsafe { h.instance.get_physical_device_properties(h.physical_device) };
            crate::kepler_compute_sink::ComputeDeviceLimits::from_vk_limits(
                &props.limits,
                ctx.sampler_mirror_clamp_to_edge_enabled(),
                ctx.sampler_filter_minmax_enabled(),
                self.device_limits.storage_image_extended_formats,
                self.device_limits.min_subgroup_size,
                self.device_limits.subgroup_size,
                self.device_limits.subgroup_supported_operations,
                self.device_limits.subgroup_supported_stages,
            )
        } else {
            crate::kepler_compute_sink::ComputeDeviceLimits::default()
        }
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

    fn cached_format_supports_storage(&mut self, vk_format: vk::Format) -> Res<bool> {
        if let Some(&supports) = self.format_storage_cache.get(&vk_format) {
            return Ok(supports);
        }
        let ctx = self.context.as_ref().ok_or_else(finished_err)?;
        let (h, _) = dev_handles(ctx)?;
        // SAFETY: `h.instance` and `h.physical_device` are live Vulkan handles.
        let props = unsafe {
            h.instance
                .get_physical_device_format_properties(h.physical_device, vk_format)
        };
        let supports = props
            .optimal_tiling_features
            .contains(vk::FormatFeatureFlags::STORAGE_IMAGE);
        self.format_storage_cache.insert(vk_format, supports);
        Ok(supports)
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
    #[expect(
        clippy::too_many_lines,
        reason = "builds the pipeline key and handles the hit, pending and compile cases"
    )]
    fn get_or_compile_pipeline_for_formats(
        &mut self,
        target_formats: &[(MaxwellRtFormat, bool)],
        depth_format: MaxwellDepthFormat,
        emulated_d24: bool,
        vs_bytecode: &[u8],
        vs_digest: Option<ShaderBytecodeDigest>,
        tessellation: Option<Maxwell3dTessellationStages<'_>>,
        gs_bytecode: Option<&[u8]>,
        fs_bytecode: &[u8],
        fs_digest: Option<ShaderBytecodeDigest>,
        topology: Maxwell3dTopology,
        vertex_layout: &Maxwell3dVertexLayout,
        depth_state: DepthState,
        stencil_state: StencilState,
        blend_states: &[BlendState],
        rasterizer_state: &RasterizerState,
        xfb: Option<&Arc<XfbConfig>>,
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
        let mut formats_arr = [MaxwellRtFormat::A8B8G8R8Unorm; MAX_COLOR_ATTACHMENTS];
        let mut norm_blends_arr = [BlendState::default(); MAX_COLOR_ATTACHMENTS];
        let fmt_len = target_formats.len();
        for (idx, (&(rt_format, supports_blend), &blend)) in
            target_formats.iter().zip(blend_states.iter()).enumerate()
        {
            validate_rt_blend_support(blend.enable, rt_format, supports_blend)?;
            if let Some(slot) = formats_arr.get_mut(idx) {
                *slot = rt_format;
            }
            if let Some(slot) = norm_blends_arr.get_mut(idx) {
                *slot = blend.normalized_for_key();
            }
        }
        let formats_only = formats_arr.get(..fmt_len).unwrap_or(&formats_arr);
        let norm_blends = norm_blends_arr.get(..fmt_len).unwrap_or(&norm_blends_arr);

        // Zero-alloc session-local pipeline lookup fast path for standard VS+FS draws with
        // precomputed digests: avoids 7 per-draw Vec allocations, TranslateConfig builds,
        // ShaderCacheKey hashing, and the shared pool mutex on hits.
        let fast_lookup_meta = if tessellation.is_none()
            && gs_bytecode.is_none()
            && xfb.is_none()
            && let (Some(vs_d), Some(fs_d)) = (vs_digest, fs_digest)
            && vs_d.stage == ShaderStage::Vertex
            && fs_d.stage == ShaderStage::Fragment
        {
            let cur_evicted = self.pool.pipelines_evicted();
            if cur_evicted != self.local_pipe_evicted_seen {
                self.local_pipeline_cache.clear();
                self.last_local_pipeline = None;
                self.local_pipe_count = 0;
                self.local_pipe_evicted_seen = cur_evicted;
            }
            let norm_depth = depth_state.normalized_for_key();
            let norm_stencil = stencil_state.normalized_for_key();
            let norm_rast = RasterizerState {
                polygon_mode: effective_polygon_mode(topology, rasterizer_state.polygon_mode),
                alpha_test: canonical_alpha_test(rasterizer_state.alpha_test),
                ..*rasterizer_state
            };
            if let Some(ref e) = self.last_local_pipeline
                && e.vs_digest == vs_d
                && e.fs_digest == fs_d
                && usize::from(e.target_format_len) == fmt_len
                && e.target_formats.get(..fmt_len) == Some(formats_only)
                && e.depth_format == depth_format
                && e.emulated_d24 == emulated_d24
                && e.topology == topology
                && e.depth_state == norm_depth
                && e.stencil_state == norm_stencil
                && usize::from(e.blend_state_len) == fmt_len
                && e.blend_states.get(..fmt_len) == Some(norm_blends)
                && e.rasterizer_state == norm_rast
                && e.vertex_layout == *vertex_layout
            {
                self.local_pipe_hits = self.local_pipe_hits.saturating_add(1);
                record_d24_early_z_unquantized_fallback(
                    emulated_d24,
                    depth_state,
                    rasterizer_state,
                    &mut self.d24_early_z_unquantized_fallback_count,
                    &mut self.depth_fallback_logs,
                );
                return Ok(Arc::clone(&e.pipe));
            }
            let hash = {
                use std::hash::{Hash, Hasher};
                let mut h = crate::resident_surfaces::FxHasher::default();
                vs_d.hash(&mut h);
                fs_d.hash(&mut h);
                formats_only.hash(&mut h);
                depth_format.hash(&mut h);
                emulated_d24.hash(&mut h);
                topology.hash(&mut h);
                vertex_layout.hash(&mut h);
                norm_depth.hash(&mut h);
                norm_stencil.hash(&mut h);
                norm_blends.hash(&mut h);
                norm_rast.hash(&mut h);
                h.finish()
            };
            if let Some(bucket) = self.local_pipeline_cache.get(&hash)
                && let Some(entry) = bucket.iter().find(|e| {
                    e.vs_digest == vs_d
                        && e.fs_digest == fs_d
                        && usize::from(e.target_format_len) == fmt_len
                        && e.target_formats.get(..fmt_len) == Some(formats_only)
                        && e.depth_format == depth_format
                        && e.emulated_d24 == emulated_d24
                        && e.topology == topology
                        && e.depth_state == norm_depth
                        && e.stencil_state == norm_stencil
                        && usize::from(e.blend_state_len) == fmt_len
                        && e.blend_states.get(..fmt_len) == Some(norm_blends)
                        && e.rasterizer_state == norm_rast
                        && e.vertex_layout == *vertex_layout
                })
            {
                let hit_entry = entry.clone();
                let pipe_out = Arc::clone(&hit_entry.pipe);
                self.last_local_pipeline = Some(hit_entry);
                self.local_pipe_hits = self.local_pipe_hits.saturating_add(1);
                record_d24_early_z_unquantized_fallback(
                    emulated_d24,
                    depth_state,
                    rasterizer_state,
                    &mut self.d24_early_z_unquantized_fallback_count,
                    &mut self.depth_fallback_logs,
                );
                return Ok(pipe_out);
            }
            Some((hash, vs_d, fs_d, norm_depth, norm_stencil, norm_rast))
        } else {
            None
        };

        let pipe = self.pool.get_or_compile_with_digests(
            vs_bytecode,
            vs_digest,
            tessellation.map(|t| t.tcs_bytecode),
            tessellation.map(|t| t.tes_bytecode),
            gs_bytecode,
            fs_bytecode,
            fs_digest,
            formats_only,
            depth_format,
            topology,
            vertex_layout,
            depth_state,
            stencil_state,
            blend_states,
            rasterizer_state,
            xfb,
        )?;
        if let Some((hash, vs_d, fs_d, norm_depth, norm_stencil, norm_rast)) = fast_lookup_meta {
            const MAX_LOCAL_PIPE_CACHE_ENTRIES: usize = 4096;
            if self.local_pipe_count >= MAX_LOCAL_PIPE_CACHE_ENTRIES {
                self.local_pipeline_cache.clear();
                self.last_local_pipeline = None;
                self.local_pipe_count = 0;
            }
            if let Ok(len_u8) = u8::try_from(fmt_len) {
                let entry = LocalPipelineCacheEntry {
                    vs_digest: vs_d,
                    fs_digest: fs_d,
                    target_formats: formats_arr,
                    target_format_len: len_u8,
                    depth_format,
                    emulated_d24,
                    topology,
                    vertex_layout: vertex_layout.clone(),
                    depth_state: norm_depth,
                    stencil_state: norm_stencil,
                    blend_states: norm_blends_arr,
                    blend_state_len: len_u8,
                    rasterizer_state: norm_rast,
                    pipe: Arc::clone(&pipe),
                };
                self.last_local_pipeline = Some(entry.clone());
                self.local_pipeline_cache
                    .entry(hash)
                    .or_default()
                    .push(entry);
                self.local_pipe_count = self.local_pipe_count.saturating_add(1);
            }
        }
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
        rasterizer_state: &RasterizerState,
    ) -> Res<Arc<Maxwell3dVkPipeline>> {
        self.get_or_compile_pipeline_with_xfb(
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
            None,
        )
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "internal pipeline lookup takes all optional shader stages, rasterizer state, and optional XFB"
    )]
    fn get_or_compile_pipeline_with_xfb(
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
        rasterizer_state: &RasterizerState,
        xfb: Option<&Arc<XfbConfig>>,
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
            None,
            tessellation,
            gs_bytecode,
            fs_bytecode,
            None,
            topology,
            vertex_layout,
            depth_state,
            stencil_state,
            blend_states,
            rasterizer_state,
            xfb,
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
        if upload.sampler.reduction_mode_create_info().is_some() && !limits.sampler_filter_minmax {
            return Err(E::UnsupportedDeviceFeature("sampler_filter_minmax"));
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
        let mut reduction_info = cfg.reduction_mode_create_info();
        if reduction_info.is_some() && !self.device_limits.sampler_filter_minmax {
            return Err(E::UnsupportedDeviceFeature("sampler_filter_minmax"));
        }
        let mut sampler_info = cfg.to_vk_create_info(
            self.device_limits.sampler_anisotropy(),
            self.device_limits.max_sampler_anisotropy,
            self.device_limits.max_sampler_lod_bias,
        );
        if let Some(ref mut ri) = reduction_info {
            sampler_info = sampler_info.push_next(ri);
        }
        // SAFETY: `dev` is live and `sampler_info` (plus optional `reduction_info`) stay alive across the call.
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
        // Safety ceiling sits +1 GiB above main-thread `TextureDecodeCache` so explicit FIFO
        // evictions fire first and the worker never silently evicts a texture whose host pixels
        // were already dropped.
        let budget =
            CacheBudget::textures_worker_safety_from_device_local(self.device_local_bytes());
        let total = u64::try_from(self.resident_texture_bytes).unwrap_or(u64::MAX);
        let incoming = u64::try_from(incoming_bytes).unwrap_or(u64::MAX);
        if !budget.needs_collection(total, incoming) {
            return;
        }
        // Bound images (draw slots and bindless heap slots) and main-thread-managed cached textures
        // (`0 < content_id < (1 << 63)`, whose lifecycle is governed in exact FIFO order by
        // `TextureDecodeCache` via `evict_resident_textures_by_content_ids`) are never evicted
        // behind the main thread's back, so elided host-RAM pixels can never miss `resident_textures`.
        let bound: HashSet<vk::Image> = self.bound_textures.values().map(|b| b.image).collect();
        let victims = collect_lru(
            budget,
            total,
            incoming,
            self.resident_textures
                .iter()
                .filter(|(k, e)| {
                    (k.content_id == 0 || (k.content_id & UNKEYED_ID_BIT) != 0)
                        && !bound.contains(&e.image.image)
                })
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
                self.resident_texture_evict_gen = self.resident_texture_evict_gen.wrapping_add(1);
                retired.push(removed.image);
            }
        }
    }

    pub(crate) fn evict_resident_textures_by_content_ids(
        &mut self,
        content_ids: &[u64],
        retired: &mut Vec<ResidentTextureImage>,
    ) {
        if content_ids.is_empty() || self.resident_textures.is_empty() {
            return;
        }
        let id_set: HashSet<u64> = content_ids.iter().copied().collect();
        let keys: Vec<ResidentTextureKey> = self
            .resident_textures
            .iter()
            .filter(|(k, _)| id_set.contains(&k.content_id))
            .map(|(k, _)| *k)
            .collect();
        if keys.is_empty() {
            return;
        }
        // Main-thread `TextureDecodeCache` has already dropped these content IDs and will not
        // re-send their eviction. Never skip currently bound slots (which commonly still hold the
        // previous frame's dynamic texture before the new draw rebinds the slot): move the image
        // into `retired` (alive until GPU fence completion), clear stale `bound_textures` entries,
        // and invalidate cached descriptor sets referencing retired views.
        let mut retired_images: HashSet<vk::Image> = HashSet::with_capacity(keys.len());
        for key in keys {
            if let Some(removed) = self.resident_textures.remove(&key) {
                self.resident_texture_bytes = self
                    .resident_texture_bytes
                    .saturating_sub(removed.image.byte_size);
                self.resident_texture_evict_gen = self.resident_texture_evict_gen.wrapping_add(1);
                retired_images.insert(removed.image.image);
                retired.push(removed.image);
            }
        }
        if !retired_images.is_empty() {
            let prev_bound_len = self.bound_textures.len();
            self.bound_textures
                .retain(|_, b| !retired_images.contains(&b.image));
            if self.bound_textures.len() != prev_bound_len {
                self.desc_set_cache.clear();
                self.last_desc_set = None;
            }
        }
    }

    /// Streams newly-decoded resident textures directly into `self.resident_textures` via the
    /// upload ring and async batching without modifying `self.bound_textures`. Used to overlap
    /// bindless heap ASTC decoding on the main thread with GPU uploads while keeping host RAM flat.
    #[expect(
        clippy::too_many_lines,
        reason = "stages and records the upload of each surface kind"
    )]
    pub(crate) fn preload_resident_textures(
        &mut self,
        items: &[(Maxwell3dTextureUpload<'_>, u64)],
        evict_content_ids: &[u64],
        clear_heap_bindings: bool,
    ) -> Res<()> {
        const PRELOAD_RING_ALIGN: u64 = 256;
        const PRELOAD_CHUNK_MAX_BYTES: u64 = 48 * 1024 * 1024;
        let t_tex = Instant::now();
        let mut transient = DrawTransient::empty();
        if clear_heap_bindings {
            self.bound_textures
                .retain(|&(stage, _), _| stage != HEAP_BIND_STAGE);
        }
        if !evict_content_ids.is_empty() {
            self.evict_resident_textures_by_content_ids(
                evict_content_ids,
                &mut transient.retired_textures,
            );
        }
        let host_flags = Mpf::HOST_VISIBLE.bitor(Mpf::HOST_COHERENT);
        let mut uploads: Vec<FusedTexUpload> = Vec::new();
        let mut chunk_bytes: u64 = 0;

        let res: Res<()> = (|| {
            for (upload, content_id) in items {
                let content_id = *content_id;
                if content_id == 0 {
                    continue;
                }
                let res_key = ResidentTextureKey::from_upload(0, 1, content_id, upload);
                if self.resident_textures.contains_key(&res_key)
                    || transient
                        .pending_textures
                        .iter()
                        .any(|(k, _)| *k == res_key)
                {
                    continue;
                }
                let metadata_only = upload.data.is_empty() && upload.mip_regions.is_empty();
                if upload.data.is_empty() && !metadata_only {
                    continue;
                }
                let data_len = u64::try_from(upload.data.len())
                    .map_err(|_| E::RecorderStateViolation("invalid_maxwell_texture_upload"))?;
                let ring_low = !metadata_only
                    && data_len <= 16 * 1024 * 1024
                    && self.upload_ring.as_ref().is_some_and(|r| {
                        r.remaining_before_wrap() < data_len.saturating_add(PRELOAD_RING_ALIGN)
                    });
                if !uploads.is_empty()
                    && (chunk_bytes.saturating_add(data_len) > PRELOAD_CHUNK_MAX_BYTES || ring_low)
                {
                    let cb = self.acquire_batched_command_buffer()?;
                    {
                        let dev = {
                            let ctx = self.context.as_ref().ok_or_else(finished_err)?;
                            let (_, dev) = dev_handles(ctx)?;
                            dev.clone()
                        };
                        self.end_active_render_pass(&dev, cb);
                        let ctx = self.context.as_ref().ok_or_else(finished_err)?;
                        Self::record_fused_tex_uploads(
                            &mut self.astc_gpu,
                            ctx,
                            &dev,
                            cb,
                            &uploads,
                            &mut transient,
                        )?;
                    }
                    uploads.clear();
                    chunk_bytes = 0;
                    let pending_now = std::mem::take(&mut transient.pending_textures);
                    for (k, img) in pending_now {
                        self.insert_resident_texture(k, img, &mut transient.retired_textures);
                    }
                    self.pending_transient
                        .tex_stagings
                        .append(&mut transient.tex_stagings);
                    self.pending_transient
                        .retired_textures
                        .append(&mut transient.retired_textures);
                    self.pending_transient
                        .feedback_images
                        .append(&mut transient.feedback_images);
                    self.pending_transient
                        .extra_desc_pools
                        .append(&mut transient.extra_desc_pools);
                    self.submit_pending_batch_async()?;
                }
                let (tex, staging_pair, owned_staging) = {
                    let ctx = self.context.as_ref().ok_or_else(finished_err)?;
                    let tex = ResidentTextureImage::create_general(ctx, upload)?;
                    if metadata_only {
                        (tex, None, None)
                    } else {
                        let ring_alloc = if data_len <= 16 * 1024 * 1024 {
                            let ring = ensure_upload_ring(&mut self.upload_ring, ctx)?;
                            ring.try_alloc(upload.data, PRELOAD_RING_ALIGN, 1, 0)
                        } else {
                            None
                        };
                        if let Some((buf, off)) = ring_alloc {
                            (tex, Some((buf, off)), None)
                        } else {
                            let buf = match VkBufferEntry::create(
                                ctx,
                                data_len,
                                BufUse::TRANSFER_SRC.bitor(BufUse::STORAGE_BUFFER),
                                host_flags,
                                false,
                            ) {
                                Ok(b) => b,
                                Err(e) => {
                                    tex.destroy(ctx);
                                    return Err(e);
                                }
                            };
                            if let Err(e) = buf.write_host(ctx, upload.data) {
                                buf.destroy(ctx);
                                tex.destroy(ctx);
                                return Err(e);
                            }
                            let vk_buf = buf.buffer;
                            (tex, Some((vk_buf, 0)), Some(buf))
                        }
                    }
                };
                let image = tex.image;
                if let Some(buf) = owned_staging {
                    transient.tex_stagings.push(buf);
                }
                chunk_bytes = chunk_bytes.saturating_add(data_len);
                transient.pending_textures.push((res_key, tex));
                uploads.push(FusedTexUpload {
                    image,
                    staging: staging_pair,
                    aspect: upload.aspect,
                    mip_levels: upload.mip_levels,
                    array_layers: upload.array_layers,
                    mip_regions: upload.mip_regions.clone(),
                    astc_gpu_block_dims: upload.astc_gpu_block_dims,
                });
            }
            if !uploads.is_empty() {
                let cb = self.acquire_batched_command_buffer()?;
                {
                    let dev = {
                        let ctx = self.context.as_ref().ok_or_else(finished_err)?;
                        let (_, dev) = dev_handles(ctx)?;
                        dev.clone()
                    };
                    self.end_active_render_pass(&dev, cb);
                    let ctx = self.context.as_ref().ok_or_else(finished_err)?;
                    Self::record_fused_tex_uploads(
                        &mut self.astc_gpu,
                        ctx,
                        &dev,
                        cb,
                        &uploads,
                        &mut transient,
                    )?;
                }
                let pending_now = std::mem::take(&mut transient.pending_textures);
                for (k, img) in pending_now {
                    self.insert_resident_texture(k, img, &mut transient.retired_textures);
                }
                self.pending_transient
                    .tex_stagings
                    .append(&mut transient.tex_stagings);
                self.pending_transient
                    .retired_textures
                    .append(&mut transient.retired_textures);
                self.pending_transient
                    .feedback_images
                    .append(&mut transient.feedback_images);
                self.pending_transient
                    .extra_desc_pools
                    .append(&mut transient.extra_desc_pools);
                self.submit_pending_batch_async()?;
            } else if !transient.retired_textures.is_empty() {
                self.pending_transient
                    .retired_textures
                    .append(&mut transient.retired_textures);
            }
            Ok(())
        })();
        if res.is_err() {
            let _ = self.flush_pending_batch();
            self.uniform_keep_cache.clear();
            self.desc_set_cache.clear();
            self.last_desc_set = None;
            if let Some(ctx) = self.context.as_ref() {
                transient.destroy(ctx);
            }
        }
        Vk3dPerfAtomics::add_ns(&self.perf.wk_tex_ns, t_tex);
        res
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
            self.resident_texture_evict_gen = self.resident_texture_evict_gen.wrapping_add(1);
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
        let sampler = self.get_or_create_sampler(
            upload
                .sampler
                .for_view_format_and_aspect(upload.vk_format, upload.aspect),
        )?;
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
                        buffer_view: vk::BufferView::null(),
                        sampler,
                        layout: Lay::SHADER_READ_ONLY_OPTIMAL,
                        fast_hit: None,
                    },
                );
                return Ok(());
            }
        }

        if upload.data.is_empty() != upload.mip_regions.is_empty() {
            return Err(E::RecorderStateViolation("invalid_maxwell_texture_upload"));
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
                    tex.destroy(ctx);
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
                        tex.destroy(ctx);
                        return Err(e);
                    }
                };
                if let Err(e) = buf.write_host(ctx, upload.data) {
                    buf.destroy(ctx);
                    tex.destroy(ctx);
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
            if let Some(ctx) = self.context.as_ref() {
                tex.destroy(ctx);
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
                buffer_view: vk::BufferView::null(),
                sampler,
                layout: Lay::SHADER_READ_ONLY_OPTIMAL,
                fast_hit: None,
            },
        );
        if !retired.is_empty()
            && let Some(ctx) = self.context.as_ref()
        {
            for old in retired {
                old.destroy(ctx);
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
                mip_regions: Arc::from([Maxwell3dMipCopyRegion {
                    mip_level: 0,
                    width: 1,
                    height: 1,
                    depth: 1,
                    buffer_offset: 0,
                    buffer_row_length: 0,
                    buffer_image_height: 0,
                }]),
                data: &data,
                sampler: Maxwell3dSamplerConfig::default(),
                astc_gpu_block_dims: None,
                is_texel_buffer: false,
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
    #[expect(
        clippy::too_many_lines,
        reason = "handles the unchanged, patched and rebuilt heap cases"
    )]
    fn sync_bindless_heap(&mut self, input: Option<&HeapDrawInput<'_>>) -> Res<vk::DescriptorSet> {
        let t0 = Instant::now();
        self.ensure_bindless_heap()?;
        if let Some(input) = input {
            if input.resident_only {
                let mut updates = Vec::with_capacity(
                    input
                        .textures
                        .len()
                        .saturating_add(input.resident_bindings.len()),
                );
                for (tic, upload, _) in input.textures {
                    if let Some(binding) = upload.target.heap_binding()
                        && let Some(b) = self.bound_textures.get(&(HEAP_BIND_STAGE, *tic))
                    {
                        updates.push(HeapImageSlot {
                            tic: *tic,
                            binding,
                            view: b.view,
                            layout: b.layout,
                        });
                    }
                }
                for r in &input.resident_bindings {
                    if let Some(binding) =
                        crate::bindless_heap::heap_binding_for_view_type(r.view_type)
                        && let Some(b) = self.bound_textures.get(&(HEAP_BIND_STAGE, r.slot))
                    {
                        updates.push(HeapImageSlot {
                            tic: r.slot,
                            binding,
                            view: b.view,
                            layout: b.layout,
                        });
                    }
                }
                for &tic in input.cleared_tics {
                    self.bound_textures.remove(&(HEAP_BIND_STAGE, tic));
                }
                let mut samplers = Vec::with_capacity(input.samplers.len());
                for &(tsc, cfg) in input.samplers {
                    let sampler = self.get_or_create_sampler(cfg)?;
                    self.heap_sampler_pins.insert(sampler);
                    samplers.push((tsc, sampler));
                }
                let heap = self.bindless_heap.as_ref().ok_or_else(finished_err)?;
                let diff = heap.diff_patch(&updates, input.cleared_tics, &samplers);
                if !diff.is_empty() {
                    let active_idle = heap.active_is_idle();
                    if active_idle {
                        self.bindless_heap_writes = self
                            .bindless_heap_writes
                            .saturating_add(u64::try_from(diff.len()).unwrap_or(u64::MAX));
                        let ctx = self.context.as_ref().ok_or_else(finished_err)?;
                        let (_, dev) = dev_handles(ctx)?;
                        let heap = self.bindless_heap.as_mut().ok_or_else(finished_err)?;
                        heap.apply_patch(dev, &diff, &updates, input.cleared_tics, &samplers);
                    } else {
                        self.recycle_completed_in_flight_batches(false)?;
                        let mut idle_slot = self
                            .bindless_heap
                            .as_ref()
                            .and_then(BindlessHeap::find_idle_slot);
                        if idle_slot.is_none() && self.pending_ops > 0 {
                            // Prefer non-blocking async submission over stalling the GPU pipeline.
                            self.submit_pending_batch_async()?;
                            self.recycle_completed_in_flight_batches(false)?;
                            idle_slot = self
                                .bindless_heap
                                .as_ref()
                                .and_then(BindlessHeap::find_idle_slot);
                        }
                        if let Some(next_idx) = idle_slot {
                            let (target_images, target_samplers) = self
                                .bindless_heap
                                .as_ref()
                                .ok_or_else(finished_err)?
                                .build_patched_target(&updates, input.cleared_tics, &samplers);
                            let ctx = self.context.as_ref().ok_or_else(finished_err)?;
                            let (_, dev) = dev_handles(ctx)?;
                            let heap = self.bindless_heap.as_mut().ok_or_else(finished_err)?;
                            heap.switch_to_slot(next_idx);
                            let ring_diff = heap.diff(&target_images, &target_samplers);
                            self.bindless_heap_writes = self
                                .bindless_heap_writes
                                .saturating_add(u64::try_from(ring_diff.len()).unwrap_or(u64::MAX));
                            heap.apply(dev, &ring_diff, &target_images, &target_samplers);
                        } else {
                            self.flush_pending_batch()?;
                            self.bindless_heap_flushes =
                                self.bindless_heap_flushes.saturating_add(1);
                            self.perf
                                .vk_bindless_flushes
                                .fetch_add(1, Ordering::Relaxed);
                            self.bindless_heap_writes = self
                                .bindless_heap_writes
                                .saturating_add(u64::try_from(diff.len()).unwrap_or(u64::MAX));
                            let ctx = self.context.as_ref().ok_or_else(finished_err)?;
                            let (_, dev) = dev_handles(ctx)?;
                            let heap = self.bindless_heap.as_mut().ok_or_else(finished_err)?;
                            heap.apply_patch(dev, &diff, &updates, input.cleared_tics, &samplers);
                        }
                    }
                }
            } else {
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
                if !diff.is_empty() {
                    if !heap.active_is_idle() {
                        self.recycle_completed_in_flight_batches(false)?;
                        let mut idle_slot = self
                            .bindless_heap
                            .as_ref()
                            .and_then(BindlessHeap::find_idle_slot);
                        if idle_slot.is_none() && self.pending_ops > 0 {
                            self.submit_pending_batch_async()?;
                            self.recycle_completed_in_flight_batches(false)?;
                            idle_slot = self
                                .bindless_heap
                                .as_ref()
                                .and_then(BindlessHeap::find_idle_slot);
                        }
                        if let Some(next_idx) = idle_slot {
                            let heap = self.bindless_heap.as_mut().ok_or_else(finished_err)?;
                            heap.switch_to_slot(next_idx);
                        } else {
                            self.flush_pending_batch()?;
                            self.bindless_heap_flushes =
                                self.bindless_heap_flushes.saturating_add(1);
                            self.perf
                                .vk_bindless_flushes
                                .fetch_add(1, Ordering::Relaxed);
                        }
                    }
                    let ctx = self.context.as_ref().ok_or_else(finished_err)?;
                    let (_, dev) = dev_handles(ctx)?;
                    let heap = self.bindless_heap.as_mut().ok_or_else(finished_err)?;
                    let eff_diff = heap.diff(&images, &samplers);
                    self.bindless_heap_writes = self
                        .bindless_heap_writes
                        .saturating_add(u64::try_from(eff_diff.len()).unwrap_or(u64::MAX));
                    heap.apply(dev, &eff_diff, &images, &samplers);
                }
                self.heap_sampler_pins = samplers.iter().map(|&(_, s)| s).collect();
            }
        }
        let heap = self.bindless_heap.as_mut().ok_or_else(finished_err)?;
        heap.mark_pending_used();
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
                    tex.destroy(ctx);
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
                    tex.destroy(ctx);
                    return Err(e);
                }
            };
            if let Err(e) = staging.write_host(ctx, upload.pixels) {
                staging.destroy(ctx);
                tex.destroy(ctx);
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
            if let Some(ctx) = self.context.as_ref() {
                tex.destroy(ctx);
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
                buffer_view: vk::BufferView::null(),
                sampler,
                layout: Lay::SHADER_READ_ONLY_OPTIMAL,
                fast_hit: None,
            },
        );
        if !retired.is_empty()
            && let Some(ctx) = self.context.as_ref()
        {
            for old in retired {
                old.destroy(ctx);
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

    fn alloc_primary_command_buffer(&self) -> Res<vk::CommandBuffer> {
        let ctx = self.context.as_ref().ok_or_else(finished_err)?;
        let (h, dev) = dev_handles(ctx)?;
        let info = vk::CommandBufferAllocateInfo::default()
            .command_pool(h.command_pool)
            .level(vk::CommandBufferLevel::PRIMARY)
            .command_buffer_count(1);
        // SAFETY: `h.command_pool` belongs to `dev` and is single-owner on this thread.
        let cbs = unsafe { dev.allocate_command_buffers(&info) }
            .map_err(|e| vk_err("vkAllocateCommandBuffers", e))?;
        cbs.first()
            .copied()
            .ok_or(E::RecorderStateViolation("empty_command_buffer_alloc"))
    }

    fn acquire_batched_command_buffer(&mut self) -> Res<vk::CommandBuffer> {
        if let Some(cb) = self.pending_cb {
            return Ok(cb);
        }
        let cb = if let Some(cb) = self.active_batch_cb {
            cb
        } else {
            let cb = self.alloc_primary_command_buffer()?;
            self.active_batch_cb = Some(cb);
            cb
        };
        let ctx = self.context.as_ref().ok_or_else(finished_err)?;
        let (_, dev) = dev_handles(ctx)?;
        // SAFETY: `cb` is not in-flight (recycled only after its timeline semaphore signaled).
        unsafe { dev.reset_command_buffer(cb, vk::CommandBufferResetFlags::empty()) }
            .map_err(|e| vk_err("vkResetCommandBuffer", e))?;
        let begin_info = vk::CommandBufferBeginInfo::default()
            .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT);
        // SAFETY: `cb` was reset above and belongs to `dev`.
        unsafe { dev.begin_command_buffer(cb, &begin_info) }
            .map_err(|e| vk_err("vkBeginCommandBuffer", e))?;
        self.pending_cb = Some(cb);
        self.active_render_pass = None;
        self.active_pass_fast = None;
        self.bound_graphics_pipeline = vk::Pipeline::null();
        self.bound_set0 = None;
        self.bound_heap_set = (vk::PipelineLayout::null(), vk::DescriptorSet::null());
        self.bound_viewport = None;
        self.bound_scissor = None;
        self.bound_blend_constants = None;
        self.bound_depth_bias = None;
        self.bound_vbs = [None; 16];
        self.bound_ib = None;
        self.gfx_read_ssbo_as_geom = false;
        self.general_transfer_read_pending = false;
        self.gpu_prof_pass_begins = 0;
        self.gpu_prof_pass_reuses = 0;
        self.gpu_profiler.command_buffer_span = None;
        if self
            .gpu_profiler
            .profiles_command_buffers(self.perf.vk_submits.load(Ordering::Relaxed))
        {
            let ctx = self.context.as_ref().ok_or_else(finished_err)?;
            self.gpu_profiler.command_buffer_span = self.gpu_profiler.begin(ctx, cb)?;
        }
        Ok(cb)
    }

    fn end_active_render_pass(&mut self, dev: &ash::Device, cb: vk::CommandBuffer) {
        self.active_pass_fast = None;
        if self.active_render_pass.take().is_some() {
            // SAFETY: `cb` is recording with an open dynamic rendering pass started by `cmd_begin_rendering`.
            unsafe { dev.cmd_end_rendering(cb) };
            if self.use_general_resident_layout {
                cmd_post_render_pass_general_barrier(dev, cb);
            }
        }
        self.bound_graphics_pipeline = vk::Pipeline::null();
        self.bound_set0 = None;
        self.bound_heap_set = (vk::PipelineLayout::null(), vk::DescriptorSet::null());
    }

    fn restore_resident_to_general_if_needed(
        &mut self,
        dev: &ash::Device,
        cb: vk::CommandBuffer,
        key: &ResidentSurfaceKey,
    ) {
        if !self.use_general_resident_layout {
            return;
        }
        if let Some(entry) = self.resident_surfaces.get_mut(key)
            && entry.current_layout != Lay::GENERAL
        {
            let aspect = if entry.key.is_depth_stencil {
                if entry.base_format == vk::Format::D32_SFLOAT {
                    vk::ImageAspectFlags::DEPTH
                } else {
                    vk::ImageAspectFlags::DEPTH.bitor(vk::ImageAspectFlags::STENCIL)
                }
            } else {
                vk::ImageAspectFlags::COLOR
            };
            cmd_resident_surface_barrier_layers(
                dev,
                cb,
                entry.image,
                aspect,
                entry.key.array_layers.max(1),
                entry.current_layout,
                Lay::GENERAL,
            );
            entry.current_layout = Lay::GENERAL;
        }
    }

    /// Honors a guest 3D barrier (`WAIT_FOR_IDLE`, `FRAGMENT_BARRIER`, `TILED_CACHE_BARRIER`) by
    /// ending any active render pass so subsequent draws observe prior attachment writes.
    pub(crate) fn record_graphics_barrier(&mut self) -> Res<()> {
        if self.active_render_pass.is_none() {
            return Ok(());
        }
        if let Some(cb) = self.pending_cb {
            let dev = {
                let ctx = self.context.as_ref().ok_or_else(finished_err)?;
                let (_, dev) = dev_handles(ctx)?;
                dev.clone()
            };
            self.end_active_render_pass(&dev, cb);
        }
        Ok(())
    }

    fn apply_coherence_with_rollback_by_handle(
        &mut self,
        handle: ImageHandle,
        key: &ResidentSurfaceKey,
        epoch: Option<u64>,
        stamps: &Arc<[(PageIndex, ContentEpoch)]>,
    ) {
        if epoch.is_none() && stamps.is_empty() {
            return;
        }
        let mut changed = false;
        if let Some(entry) = self.resident_surfaces.get_mut_by_handle(handle) {
            let epoch_changed = epoch.is_some() && entry.region_write_epoch != epoch;
            let stamps_changed = !stamps.is_empty()
                && !Arc::ptr_eq(&entry.page_stamps, stamps)
                && entry.page_stamps.as_ref() != stamps.as_ref();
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

    fn recycle_completed_in_flight_batches(&mut self, wait_oldest: bool) -> Res<()> {
        if self.in_flight_batches.is_empty() {
            return Ok(());
        }
        let ctx = self.context.as_ref().ok_or_else(finished_err)?;
        let (h, dev) = dev_handles(ctx)?;
        // SAFETY: `h.timeline_semaphore` belongs to `dev`.
        let mut completed = unsafe { dev.get_semaphore_counter_value(h.timeline_semaphore) }
            .map_err(|e| vk_err("vkGetSemaphoreCounterValue", e))?;
        if wait_oldest
            && let Some(front) = self.in_flight_batches.front()
            && completed < front.fence.get()
        {
            let t0 = Instant::now();
            wait_timeline_semaphore_raw(dev, h.timeline_semaphore, front.fence)
                .map_err(|e| vk_err("vkWaitSemaphores", e))?;
            Vk3dPerfAtomics::add_ns(&self.perf.vk_submit_wait_ns, t0);
            completed = front.fence.get();
        }
        while let Some(front) = self.in_flight_batches.front() {
            if front.fence.get() > completed {
                break;
            }
            if let Some(mut batch) = self.in_flight_batches.pop_front() {
                let t_ret = Instant::now();
                reclaim_transient_pools(
                    &mut self.feedback_image_pool,
                    &mut self.depth_to_r32_pool,
                    &mut self.compute_state,
                    &mut batch.transient,
                );
                batch.transient.destroy(ctx);
                if let Some(ring) = batch.upload_ring.as_mut() {
                    ring.reset_idle();
                }
                if batch.desc_pool != vk::DescriptorPool::null() {
                    // SAFETY: `batch.fence` completed, so no GPU work references `batch.desc_pool`.
                    let _ = unsafe {
                        dev.reset_descriptor_pool(
                            batch.desc_pool,
                            vk::DescriptorPoolResetFlags::empty(),
                        )
                    };
                }
                Vk3dPerfAtomics::add_ns(&self.perf.wk_retire_ns, t_ret);
                self.free_batch_slots.push(FreeBatchSlot {
                    cb: batch.cb,
                    desc_pool: batch.desc_pool,
                    upload_ring: batch.upload_ring,
                });
            }
        }
        if let Some(heap) = self.bindless_heap.as_mut() {
            heap.on_fence_completed(completed);
        }
        self.recycle_stale_eager_readbacks(completed);
        Ok(())
    }

    fn retire_resident_surfaces(&mut self, retired: Vec<ResidentSurfaceEntry>) -> Res<()> {
        if retired.is_empty() {
            return Ok(());
        }
        let mut evicted_fb: Vec<PooledFeedbackImage> = Vec::new();
        for r in &retired {
            if let Some(h) = r.handle {
                let stale_keys: Vec<(ImageHandle, u32, u32)> = self
                    .feedback_copy_cache
                    .keys()
                    .copied()
                    .filter(|&(fh, _, _)| fh == h)
                    .collect();
                for k in stale_keys {
                    if let Some(old) = self.feedback_copy_cache.remove(&k) {
                        evicted_fb.push(old.fb);
                    }
                }
            }
        }
        let hits_last_presented = matches!(
            &self.last_presented,
            LastPresentedSource::Resident { key, .. } if retired.iter().any(|r| r.key == *key)
        );
        if hits_last_presented {
            self.wait_swapchain_idle()?;
            self.last_presented = LastPresentedSource::None;
        }
        if self.pending_cb.is_some() {
            self.pending_transient.retired_surfaces.extend(retired);
            self.pending_transient
                .pooled_feedback_images
                .extend(evicted_fb);
        } else if let Some(last_batch) = self.in_flight_batches.back_mut() {
            last_batch.transient.retired_surfaces.extend(retired);
            last_batch
                .transient
                .pooled_feedback_images
                .extend(evicted_fb);
        } else if let Some(ctx) = self.context.as_ref()
            && let Ok((_, dev)) = dev_handles(ctx)
        {
            for r in retired {
                r.destroy(dev);
            }
            self.feedback_image_pool.extend(evicted_fb);
        }
        Ok(())
    }

    pub(crate) fn wait_all_in_flight_batches(&mut self) -> Res<()> {
        if self.in_flight_batches.is_empty() {
            return Ok(());
        }
        let target_fence = self
            .in_flight_batches
            .back()
            .map_or(self.fence_seq, |b| b.fence);
        let ctx = self.context.as_ref().ok_or_else(finished_err)?;
        let (h, dev) = dev_handles(ctx)?;
        let t0 = Instant::now();
        wait_timeline_semaphore_raw(dev, h.timeline_semaphore, target_fence)
            .map_err(|e| vk_err("vkWaitSemaphores", e))?;
        Vk3dPerfAtomics::add_ns(&self.perf.vk_submit_wait_ns, t0);
        while let Some(mut batch) = self.in_flight_batches.pop_front() {
            let t_ret = Instant::now();
            reclaim_transient_pools(
                &mut self.feedback_image_pool,
                &mut self.depth_to_r32_pool,
                &mut self.compute_state,
                &mut batch.transient,
            );
            batch.transient.destroy(ctx);
            if let Some(ring) = batch.upload_ring.as_mut() {
                ring.reset_idle();
            }
            if batch.desc_pool != vk::DescriptorPool::null() {
                // SAFETY: `target_fence >= batch.fence` completed above.
                let _ = unsafe {
                    dev.reset_descriptor_pool(
                        batch.desc_pool,
                        vk::DescriptorPoolResetFlags::empty(),
                    )
                };
            }
            Vk3dPerfAtomics::add_ns(&self.perf.wk_retire_ns, t_ret);
            self.free_batch_slots.push(FreeBatchSlot {
                cb: batch.cb,
                desc_pool: batch.desc_pool,
                upload_ring: batch.upload_ring,
            });
        }
        if let Some(heap) = self.bindless_heap.as_mut() {
            heap.on_fence_completed(u64::MAX);
        }
        self.recycle_stale_eager_readbacks(u64::MAX);
        self.flush_gpu_prof_timestamps();
        Ok(())
    }

    fn flush_gpu_prof_timestamps(&mut self) {
        if let Some(ctx) = self.context.as_ref()
            && let Ok((_, dev)) = dev_handles(ctx)
        {
            let submit = self.perf.vk_submits.load(Ordering::Relaxed);
            self.gpu_profiler.flush(dev, submit);
        }
    }

    /// Closes the profiled span of a command buffer about to be submitted.
    fn end_command_buffer_profile(&mut self, dev: &ash::Device, cb: vk::CommandBuffer) {
        if let Some(span) = self.gpu_profiler.command_buffer_span.take() {
            self.gpu_profiler.end(dev, cb, span);
            let label = format!(
                "CB_TOTAL ops={} pass_begins={} pass_reuses={}",
                self.pending_ops, self.gpu_prof_pass_begins, self.gpu_prof_pass_reuses
            );
            self.gpu_profiler.label(span, label);
        }
    }

    /// Returns `true` when `pending_cb` contains at least one dirty history-predicted SSBO whose
    /// current `write_gen` has not yet been submitted with an eager DMA readback copy.
    pub(crate) fn has_pending_eager_ssbo_readbacks(&self) -> bool {
        if self.pending_cb.is_none() {
            return false;
        }
        self.resident_ssbos.buffers.iter().any(|(&cid, buf)| {
            buf.eager_history
                && !buf.dirty_spans.is_empty()
                && buf.shadow.is_some()
                && self
                    .resident_ssbos
                    .eager_readbacks
                    .get(&cid)
                    .is_none_or(|e| e.write_gen != buf.write_gen)
        })
    }

    /// Submits `pending_cb` asynchronously when the worker is about to block waiting for messages
    /// and either an eager SSBO readback is pending or enough non-render-pass ops accumulated.
    pub(crate) fn maybe_submit_idle_batch(&mut self) -> Res<()> {
        if self.pending_cb.is_none() {
            return Ok(());
        }
        if self.has_pending_eager_ssbo_readbacks()
            || (self.pending_ops >= 256 && self.active_render_pass.is_none())
        {
            self.submit_pending_batch_async()?;
        }
        Ok(())
    }

    /// Submits `pending_cb` asynchronously if any history-predicted dirty SSBO is awaiting eager
    /// DMA readback (e.g. at a compute-to-graphics phase boundary).
    pub(crate) fn submit_if_eager_ssbo_pending(&mut self) -> Res<()> {
        if self.has_pending_eager_ssbo_readbacks() {
            self.submit_pending_batch_async()?;
        }
        Ok(())
    }

    pub(crate) fn submit_pending_batch_async(&mut self) -> Res<()> {
        let _ = self.submit_pending_batch_async_inner(EagerSkip::None)?;
        Ok(())
    }

    #[expect(
        clippy::too_many_lines,
        reason = "the submit order of eager copies, fences and recycling is the contract"
    )]
    fn submit_pending_batch_async_inner(
        &mut self,
        skip_eager: EagerSkip<'_>,
    ) -> Res<Option<GpuFenceSeq>> {
        let Some(cb) = self.pending_cb else {
            return Ok(None);
        };
        // `early-no-flush`: coalesce eager readback copies for history-predicted dirty SSBOs into
        // this batch right before submission so zero extra `vkQueueSubmit`s are forced. Only the
        // exact disjoint `dirty_spans` are packed into staging (never the unmapped/clean gaps).
        let eager_jobs: Vec<EagerReadbackJob> = if matches!(skip_eager, EagerSkip::All) {
            Vec::new()
        } else {
            self.resident_ssbos
                .buffers
                .iter()
                .filter_map(|(&cid, buf)| {
                    if !buf.eager_history || buf.dirty_spans.is_empty() || buf.shadow.is_none() {
                        return None;
                    }
                    if let EagerSkip::Ids(ids) = skip_eager
                        && ids.contains(&cid)
                    {
                        return None;
                    }
                    let already_fresh = self
                        .resident_ssbos
                        .eager_readbacks
                        .get(&cid)
                        .is_some_and(|e| e.write_gen == buf.write_gen);
                    if already_fresh {
                        return None;
                    }
                    let mut spans: Vec<(usize, usize, u64)> =
                        Vec::with_capacity(buf.dirty_spans.len());
                    let mut cur_off = 0u64;
                    for &(start, end) in &buf.dirty_spans {
                        if start >= end {
                            continue;
                        }
                        let stg_off = (cur_off.saturating_add(15)) & !15;
                        let len_u64 = (end.saturating_sub(start)) as u64;
                        cur_off = stg_off.saturating_add(len_u64);
                        spans.push((start, end, stg_off));
                    }
                    if spans.is_empty() || cur_off == 0 {
                        return None;
                    }
                    Some((
                        cid,
                        buf.entry.buffer,
                        spans,
                        cur_off,
                        buf.write_gen,
                        buf.puller_write_seq,
                    ))
                })
                .collect()
        };
        let mut staged_eager: Vec<StagedEagerReadback> = Vec::new();
        if !eager_jobs.is_empty() {
            let dev = {
                let ctx = self.context.as_ref().ok_or_else(finished_err)?;
                let (_, dev) = dev_handles(ctx)?;
                dev.clone()
            };
            self.end_active_render_pass(&dev, cb);
            let ctx = self.context.as_ref().ok_or_else(finished_err)?;
            let pre_bar = vk::MemoryBarrier::default()
                .src_access_mask(Acc::SHADER_WRITE)
                .dst_access_mask(Acc::TRANSFER_READ);
            // SAFETY: `cb` is recording outside any render pass.
            unsafe {
                dev.cmd_pipeline_barrier(
                    cb,
                    Stg::COMPUTE_SHADER
                        .bitor(Stg::VERTEX_SHADER)
                        .bitor(Stg::FRAGMENT_SHADER),
                    Stg::TRANSFER,
                    vk::DependencyFlags::empty(),
                    std::slice::from_ref(&pre_bar),
                    &[],
                    &[],
                );
            }
            staged_eager.reserve(eager_jobs.len());
            let mut regions: Vec<vk::BufferCopy> = Vec::new();
            for (cid, vk_buf, spans, total_bytes, write_gen, puller_write_seq) in eager_jobs {
                let pool_idx = self
                    .resident_ssbos
                    .eager_staging_pool
                    .iter()
                    .position(|b| b.size_bytes >= total_bytes);
                let stg = if let Some(idx) = pool_idx {
                    self.resident_ssbos.eager_staging_pool.swap_remove(idx)
                } else {
                    let alloc_bytes = total_bytes.next_power_of_two().max(4096);
                    match VkBufferEntry::create_readback(ctx, alloc_bytes, BufUse::TRANSFER_DST) {
                        Ok(b) => b,
                        Err(e) => {
                            for (_, _, _, _, _, b) in staged_eager.drain(..) {
                                if self.resident_ssbos.eager_staging_pool.len()
                                    < MAX_EAGER_STAGING_POOL
                                {
                                    self.resident_ssbos.eager_staging_pool.push(b);
                                } else {
                                    b.destroy(ctx);
                                }
                            }
                            return Err(e);
                        }
                    }
                };
                regions.clear();
                regions.reserve(spans.len());
                for &(start, end, stg_off) in &spans {
                    regions.push(vk::BufferCopy {
                        src_offset: start as u64,
                        dst_offset: stg_off,
                        size: (end.saturating_sub(start)) as u64,
                    });
                }
                // SAFETY: `vk_buf` and `stg.buffer` are live and all copy ranges are bounds-checked.
                unsafe { dev.cmd_copy_buffer(cb, vk_buf, stg.buffer, &regions) };
                staged_eager.push((cid, spans, total_bytes, write_gen, puller_write_seq, stg));
            }
            let post_bar = vk::MemoryBarrier::default()
                .src_access_mask(Acc::TRANSFER_WRITE)
                .dst_access_mask(Acc::HOST_READ);
            // SAFETY: `cb` is recording; publishes DMA writes to host read.
            unsafe {
                dev.cmd_pipeline_barrier(
                    cb,
                    Stg::TRANSFER,
                    Stg::HOST,
                    vk::DependencyFlags::empty(),
                    std::slice::from_ref(&post_bar),
                    &[],
                    &[],
                );
            }
        }
        let Some(cb) = self.pending_cb.take() else {
            return Ok(None);
        };
        let _ = self.active_batch_cb.take();
        self.resident_batch_flushes = self.resident_batch_flushes.saturating_add(1);
        self.perf.vk_batch_flushes.fetch_add(1, Ordering::Relaxed);
        let submit_res = self.submit_async(cb);
        let next_fence = match submit_res {
            Ok(f) => {
                if let Some(heap) = self.bindless_heap.as_mut() {
                    heap.on_batch_submitted(f.get());
                }
                self.pending_coherence_commits.clear();
                for (cid, spans, total_bytes, write_gen, puller_write_seq, staging) in staged_eager
                {
                    if let Some(old) = self.resident_ssbos.eager_readbacks.insert(
                        cid,
                        PendingEagerSsboReadback {
                            spans,
                            total_bytes,
                            write_gen,
                            puller_write_seq,
                            fence: f.get(),
                            staging,
                        },
                    ) {
                        self.pending_transient.owned_buffers.push(old.staging);
                    }
                }
                f
            }
            Err(err) => {
                if let Some(ctx) = self.context.as_ref() {
                    for (_, _, _, _, _, staging) in staged_eager {
                        if self.resident_ssbos.eager_staging_pool.len() < MAX_EAGER_STAGING_POOL {
                            self.resident_ssbos.eager_staging_pool.push(staging);
                        } else {
                            staging.destroy(ctx);
                        }
                    }
                }
                if let Some(heap) = self.bindless_heap.as_mut() {
                    heap.on_batch_submitted(0);
                }
                self.rollback_pending_coherence();
                self.active_batch_cb = Some(cb);
                let transient =
                    std::mem::replace(&mut self.pending_transient, DrawTransient::empty());
                if let Some(ctx) = self.context.as_ref() {
                    transient.destroy(ctx);
                }
                self.reset_transient_draw_pools();
                self.pending_ops = 0;
                return Err(err);
            }
        };
        let old_desc_pool =
            std::mem::replace(&mut self.reusable_desc_pool, vk::DescriptorPool::null());
        let old_ring = self.upload_ring.take();
        self.uniform_keep_cache.clear();
        self.desc_set_cache.clear();
        self.last_desc_set = None;
        let old_transient = std::mem::replace(&mut self.pending_transient, DrawTransient::empty());
        self.pending_ops = 0;
        self.in_flight_batches.push_back(InFlightBatch {
            cb,
            desc_pool: old_desc_pool,
            upload_ring: old_ring,
            transient: old_transient,
            fence: next_fence,
        });
        let must_wait = self.free_batch_slots.is_empty()
            && self.in_flight_batches.len() > MAX_IN_FLIGHT_BATCHES;
        self.recycle_completed_in_flight_batches(must_wait)?;
        if let Some(slot) = self.free_batch_slots.pop() {
            self.active_batch_cb = Some(slot.cb);
            self.reusable_desc_pool = slot.desc_pool;
            self.upload_ring = slot.upload_ring;
        } else {
            let new_cb = self.alloc_primary_command_buffer()?;
            let ctx = self.context.as_ref().ok_or_else(finished_err)?;
            let (_, dev) = dev_handles(ctx)?;
            let new_pool = create_reusable_descriptor_pool(dev)?;
            self.active_batch_cb = Some(new_cb);
            self.reusable_desc_pool = new_pool;
            self.upload_ring = None;
        }
        Ok(Some(next_fence))
    }

    pub(crate) fn flush_pending_batch(&mut self) -> Res<()> {
        if self.pending_cb.is_some() {
            self.submit_pending_batch_async()?;
        }
        self.wait_all_in_flight_batches()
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
        if self.pending_ops >= MAX_BATCHED_RESIDENT_OPS
            || (self.pending_ops >= SOFT_BATCHED_RESIDENT_OPS && self.active_render_pass.is_none())
        {
            self.perf
                .vk_defer_reject_cap
                .fetch_add(1, Ordering::Relaxed);
            return false;
        }
        if self
            .upload_ring
            .as_ref()
            .is_some_and(|r| r.remaining_before_wrap() < MIN_BATCH_RING_HEADROOM_BYTES)
        {
            self.perf
                .vk_defer_reject_ring
                .fetch_add(1, Ordering::Relaxed);
            return false;
        }
        true
    }

    fn flush_pending_cp_barriers(
        &mut self,
        dev: &ash::Device,
        cb: vk::CommandBuffer,
        dst_stage: Stg,
        dst_access: Acc,
    ) {
        let has_cp = !self.cp_dirty_surfaces.is_empty()
            || !self.cp_dirty_ssbos.is_empty()
            || self.cp_dirty_any_inline;
        if !has_cp && !self.gfx_wrote_general_surface {
            return;
        }
        self.end_active_render_pass(dev, cb);
        let mut src_stage = Stg::empty();
        if has_cp {
            src_stage = src_stage.bitor(Stg::COMPUTE_SHADER);
        }
        if self.gfx_wrote_general_surface {
            src_stage = src_stage.bitor(Stg::ALL_GRAPHICS);
        }
        let mem_bar = vk::MemoryBarrier::default()
            .src_access_mask(Acc::SHADER_WRITE)
            .dst_access_mask(dst_access);
        // SAFETY: `cb` is recording outside any render pass.
        unsafe {
            dev.cmd_pipeline_barrier(
                cb,
                src_stage,
                dst_stage,
                vk::DependencyFlags::empty(),
                std::slice::from_ref(&mem_bar),
                &[],
                &[],
            );
        }
        self.cp_dirty_surfaces.clear();
        self.cp_dirty_ssbos.clear();
        self.cp_dirty_any_inline = false;
        self.gfx_wrote_general_surface = false;
    }

    fn flush_pending_cp_barriers_all(&mut self, dev: &ash::Device, cb: vk::CommandBuffer) {
        let dst_access = Acc::HOST_READ
            .bitor(Acc::TRANSFER_READ)
            .bitor(Acc::TRANSFER_WRITE)
            .bitor(Acc::SHADER_READ)
            .bitor(Acc::SHADER_WRITE)
            .bitor(Acc::VERTEX_ATTRIBUTE_READ)
            .bitor(Acc::INDEX_READ)
            .bitor(Acc::UNIFORM_READ)
            .bitor(Acc::COLOR_ATTACHMENT_READ)
            .bitor(Acc::COLOR_ATTACHMENT_WRITE)
            .bitor(Acc::DEPTH_STENCIL_ATTACHMENT_READ)
            .bitor(Acc::DEPTH_STENCIL_ATTACHMENT_WRITE);
        self.flush_pending_cp_barriers(dev, cb, Stg::ALL_COMMANDS, dst_access);
    }

    fn submit_async(&mut self, cb: vk::CommandBuffer) -> Res<GpuFenceSeq> {
        let ctx = self.context.as_ref().ok_or_else(finished_err)?;
        let (h, dev) = dev_handles(ctx)?;
        let dev = dev.clone();
        let queue = h.queue;
        let timeline_semaphore = h.timeline_semaphore;
        self.end_active_render_pass(&dev, cb);
        self.flush_pending_cp_barriers_all(&dev, cb);
        self.end_command_buffer_profile(&dev, cb);
        // SAFETY: `cb` is recording outside any render pass.
        unsafe { dev.end_command_buffer(cb) }.map_err(|e| vk_err("vkEndCommandBuffer", e))?;
        let next_val = self
            .fence_seq
            .get()
            .checked_add(1)
            .ok_or(E::FenceExhausted)?;
        let next_fence = GpuFenceSeq::new(next_val);
        let vals = [next_fence.get()];
        let sems = [timeline_semaphore];
        let cbs = [cb];
        let mut tl = vk::TimelineSemaphoreSubmitInfo::default().signal_semaphore_values(&vals);
        let sub = vk::SubmitInfo::default()
            .command_buffers(&cbs)
            .signal_semaphores(&sems)
            .push_next(&mut tl);
        // SAFETY: `cb` is executable and `timeline_semaphore` belongs to `dev`.
        unsafe { dev.queue_submit(queue, &[sub], vk::Fence::null()) }
            .map_err(|e| vk_err("vkQueueSubmit", e))?;
        self.fence_seq = next_fence;
        self.perf.vk_submits.fetch_add(1, Ordering::Relaxed);
        Ok(next_fence)
    }

    fn submit_and_wait(&mut self, cb: vk::CommandBuffer) -> Res<()> {
        let t0 = Instant::now();
        let ctx = self.context.as_ref().ok_or_else(finished_err)?;
        let (h, dev) = dev_handles(ctx)?;
        let dev = dev.clone();
        let queue = h.queue;
        let timeline_semaphore = h.timeline_semaphore;
        self.end_active_render_pass(&dev, cb);
        self.flush_pending_cp_barriers_all(&dev, cb);
        self.end_command_buffer_profile(&dev, cb);
        // SAFETY: `cb` is recording outside any render pass.
        unsafe { dev.end_command_buffer(cb) }.map_err(|e| vk_err("vkEndCommandBuffer", e))?;
        let next_val = self
            .fence_seq
            .get()
            .checked_add(1)
            .ok_or(E::FenceExhausted)?;
        let next_fence = GpuFenceSeq::new(next_val);
        let vals = [next_fence.get()];
        let sems = [timeline_semaphore];
        let cbs = [cb];
        let mut tl = vk::TimelineSemaphoreSubmitInfo::default().signal_semaphore_values(&vals);
        let sub = vk::SubmitInfo::default()
            .command_buffers(&cbs)
            .signal_semaphores(&sems)
            .push_next(&mut tl);
        // SAFETY: `cb` is executable and `timeline_semaphore` belongs to `dev`.
        unsafe { dev.queue_submit(queue, &[sub], vk::Fence::null()) }
            .map_err(|e| vk_err("vkQueueSubmit", e))?;
        self.fence_seq = next_fence;
        let res = wait_timeline_semaphore_raw(&dev, timeline_semaphore, next_fence)
            .map_err(|e| vk_err("vkWaitSemaphores", e));
        self.perf.vk_submits.fetch_add(1, Ordering::Relaxed);
        Vk3dPerfAtomics::add_ns(&self.perf.vk_submit_wait_ns, t0);
        if res.is_ok() {
            self.flush_gpu_prof_timestamps();
        }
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
                instance_id_offset: 0,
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
                instance_id_offset: 0,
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
                ..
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
                ..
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
            &desc.rasterizer_state,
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
            emulated_d24 && desc.rasterizer_state.depth_bias_mode == DepthBiasMode::Enabled,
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
        force_unorm_depth_bias: bool,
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
            let (h, dev) = dev_handles(ctx)?;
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
            cmd_set_depth_bias_with_repr(
                h.depth_bias_control.as_ref(),
                dev,
                cb,
                depth_bias,
                force_unorm_depth_bias,
            );
            if let Some(prep) = desc_set {
                // SAFETY: `prep.set` was allocated from `transient.desc_pool` matching `pipe.pipeline_layout`.
                unsafe {
                    dev.cmd_bind_descriptor_sets(
                        cb,
                        vk::PipelineBindPoint::GRAPHICS,
                        pipe.pipeline_layout,
                        0,
                        &[prep.set],
                        prep.dynamic_offsets(),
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
            record_draw_invocation(dev, cb, pipe, kind, transient)?;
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
    ) -> Res<Option<PreparedSet0>> {
        let host_flags = Mpf::HOST_VISIBLE.bitor(Mpf::HOST_COHERENT);
        let max_ubo_range = self.device_limits.max_uniform_buffer_range;
        let ubo_offset_align = self.device_limits.effective_ubo_offset_align();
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
            &[],
            ssbos,
            shared_ssbos,
            storage_images,
            &[],
            &self.bound_textures,
            max_ubo_range,
            ubo_offset_align,
            min_ssbo_align,
            ring,
            reusable_pool,
            transient,
            &mut self.resident_ssbos,
            None,
            None,
            None,
            None,
            None,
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
                ..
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
                ..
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

    fn validate_resident_draw_kind<'a>(
        &mut self,
        req: &ResidentDrawRequest<'a>,
    ) -> Res<(Option<std::borrow::Cow<'a, [u8]>>, bool)> {
        if req.resident_vbs.is_empty()
            && req.resident_ib.is_none()
            && req.cached_max_index.is_none()
        {
            return self.validate_fused_draw_kind(req.desc, req.kind);
        }
        let vb_len_for = |binding: u32| -> Option<u64> {
            if let Some(&(_, _, _, sz)) = req.resident_vbs.iter().find(|&&(b, ..)| b == binding) {
                return Some(sz);
            }
            find_vertex_buffer_bytes(req.desc.vertex_buffers, binding)
                .and_then(|b| u64::try_from(b.len()).ok())
        };
        let check_streams =
            |max_vertex_idx: Option<u64>, first_instance: u32, instance_count: u32| -> Res<bool> {
                let layout = req.desc.vertex_layout;
                if layout.attributes.is_empty() {
                    return Ok(true);
                }
                let oob = || E::RecorderStateViolation("draw_vertex_buffer_oob");
                let last_i = u64::from(first_instance)
                    .checked_add(u64::from(instance_count))
                    .ok_or_else(oob)?
                    .checked_sub(1);
                for stream in &layout.streams {
                    let Some(vb_len) = vb_len_for(stream.binding) else {
                        return Ok(false);
                    };
                    let max_attr_end =
                        stream_max_attr_end(layout, stream.binding).ok_or_else(oob)?;
                    if max_attr_end == 0 {
                        continue;
                    }
                    let stride = u64::from(stream.stride);
                    let max_idx_opt = match stream.input_rate {
                        Maxwell3dVertexInputRate::Vertex => max_vertex_idx,
                        Maxwell3dVertexInputRate::Instance => last_i,
                    };
                    if let Some(max_idx) = max_idx_opt {
                        let Some(end) = max_idx
                            .checked_mul(stride)
                            .and_then(|o| o.checked_add(max_attr_end))
                        else {
                            return Ok(false);
                        };
                        if end > vb_len {
                            return Ok(false);
                        }
                    }
                }
                Ok(true)
            };
        match req.kind {
            DrawKind::Arrays {
                vertex_count,
                instance_count,
                first_vertex,
                first_instance,
                ..
            } => {
                if vertex_count == 0 || instance_count == 0 {
                    return Ok((None, true));
                }
                let last_v = u64::from(first_vertex)
                    .checked_add(u64::from(vertex_count))
                    .and_then(|v| v.checked_sub(1));
                if !check_streams(last_v, first_instance, instance_count)? {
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
                ..
            } => {
                if index_count == 0 || instance_count == 0 {
                    return Ok((None, true));
                }
                let (ib_slice_opt, ib_ok) = if req.resident_ib.is_some() {
                    (None, true)
                } else {
                    let (slice, ok) =
                        slice_indexed_draw_buffer(indices, index_type, first_index, index_count)?;
                    (Some(slice), ok)
                };
                let max_vertex_idx = match req.cached_max_index {
                    Some(Some(max_idx)) => {
                        let shifted = i64::from(max_idx).saturating_add(i64::from(vertex_offset));
                        if shifted < 0 {
                            self.oob_vertex_index_draws =
                                self.oob_vertex_index_draws.saturating_add(1);
                            return Ok((ib_slice_opt, false));
                        }
                        u64::try_from(shifted).ok()
                    }
                    Some(None) | None => None,
                };
                let vb_ok = check_streams(max_vertex_idx, first_instance, instance_count)?;
                if !ib_ok || !vb_ok {
                    self.oob_vertex_index_draws = self.oob_vertex_index_draws.saturating_add(1);
                }
                Ok((ib_slice_opt, false))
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
        let mut transient_bound_keys: Vec<(u8, u32)> = Vec::new();
        let tex_uploads = self.prepare_fused_texture_uploads(
            req.textures,
            req.heap.as_ref(),
            transient,
            Some(&mut transient_bound_keys),
            false,
        )?;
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
            Some(self.get_or_compile_pipeline_with_xfb(
                req.desc.vs_bytecode,
                req.tessellation,
                req.desc.gs_bytecode,
                req.desc.fs_bytecode,
                req.desc.topology,
                req.desc.vertex_layout,
                req.desc.depth_state,
                req.desc.stencil_state,
                &blend_states,
                &req.desc.rasterizer_state,
                req.xfb_config.as_ref(),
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
        if !zero_draw && !req.xfb_buffers.is_empty() {
            if !self.device_limits.transform_feedback {
                return Err(E::UnsupportedDeviceFeature("VK_EXT_transform_feedback"));
            }
            let ctx = self.context.as_ref().ok_or_else(finished_err)?;
            transient.xfb = allocate_transient_xfb(ctx, req.xfb_buffers)?;
        }

        let cb = self.begin_command_buffer()?;
        let final_depth_layout = {
            let ctx = self.context.as_ref().ok_or_else(finished_err)?;
            let (h, dev) = dev_handles(ctx)?;
            let mut cur_depth_layout =
                self.record_fused_rt_and_ds_uploads(dev, cb, rt_uploads, ds_upload)?;
            Self::record_fused_tex_uploads(
                &mut self.astc_gpu,
                ctx,
                dev,
                cb,
                &tex_uploads,
                transient,
            )?;
            if let Some(ref p) = pipe {
                self.record_fused_rendering_pass(
                    h.depth_bias_control.as_ref(),
                    h.transform_feedback.as_ref(),
                    dev,
                    cb,
                    req,
                    p,
                    desc_set,
                    transient,
                    eff_vp,
                    vk_sc,
                    depth_bias,
                    emulated_d24
                        && req.desc.rasterizer_state.depth_bias_mode == DepthBiasMode::Enabled,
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
        let submit_res = self.submit_and_wait(cb);
        for key in transient_bound_keys {
            self.bound_textures.remove(&key);
        }
        submit_res?;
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
        self.uniform_keep_cache.clear();
        self.desc_set_cache.clear();
        self.last_desc_set = None;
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

    #[expect(
        clippy::too_many_lines,
        reason = "plans all uploads of a draw before recording any of them"
    )]
    fn prepare_fused_texture_uploads(
        &mut self,
        textures: &[(ShaderStage, u32, Maxwell3dTextureUpload<'_>, u64)],
        heap: Option<&HeapDrawInput<'_>>,
        transient: &mut DrawTransient,
        mut transient_bound_keys: Option<&mut Vec<(u8, u32)>>,
        allow_chunked_flush: bool,
    ) -> Res<Vec<FusedTexUpload>> {
        const TEX_CHUNK_MAX_COUNT: usize = 128;
        const TEX_CHUNK_MAX_BYTES: u64 = 48 * 1024 * 1024;
        const TEX_RING_ALIGN: u64 = 256;

        let host_flags = Mpf::HOST_VISIBLE.bitor(Mpf::HOST_COHERENT);
        let mut uploads: Vec<FusedTexUpload> = Vec::new();
        let mut chunk_bytes: u64 = 0;
        if let Some(heap) = heap
            && !heap.resident_only
        {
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
            if upload.is_texel_buffer {
                let ctx = self.context.as_ref().ok_or_else(finished_err)?;
                let metadata_only = upload.data.is_empty() && upload.mip_regions.is_empty();
                let tb = crate::kepler_compute_sink::TransientTexelBuffer::create_uniform(
                    ctx,
                    slot,
                    upload.vk_format,
                    upload.data,
                    metadata_only.then_some(upload.width),
                )?;
                let buffer_view = tb.view;
                transient.compute_texel_buffers.push(tb);
                if let Some(keys) = transient_bound_keys.as_deref_mut() {
                    keys.push(map_key);
                }
                self.bound_textures.insert(
                    map_key,
                    crate::maxwell_3d_state::BoundTextureSlot {
                        image: vk::Image::null(),
                        view: vk::ImageView::null(),
                        buffer_view,
                        sampler: vk::Sampler::null(),
                        layout: Lay::UNDEFINED,
                        fast_hit: None,
                    },
                );
                continue;
            }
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
            let want_fast = BoundTexFastHit {
                res_key,
                view_key,
                sampler: upload.sampler,
                evict_gen: self.resident_texture_evict_gen,
            };
            if content_id != 0
                && let Some(bound_slot) = self.bound_textures.get(&map_key)
                && bound_slot.fast_hit == Some(want_fast)
            {
                continue;
            }
            Self::validate_texture_upload(stage, slot, upload, &self.device_limits)?;
            let sampler = self.get_or_create_sampler(upload.sampler)?;
            if content_id != 0
                && let Some(entry) = self.resident_textures.get_mut(&res_key)
            {
                self.resident_texture_seq = self.resident_texture_seq.saturating_add(1);
                entry.last_used = self.resident_texture_seq;
                let ctx = self.context.as_ref().ok_or_else(finished_err)?;
                let (_, dev) = dev_handles(ctx)?;
                let view = entry.image.get_or_create_view(dev, view_key)?;
                let image = entry.image.image;
                self.bound_textures.insert(
                    map_key,
                    crate::maxwell_3d_state::BoundTextureSlot {
                        image,
                        view,
                        buffer_view: vk::BufferView::null(),
                        sampler,
                        layout: Lay::SHADER_READ_ONLY_OPTIMAL,
                        fast_hit: Some(want_fast),
                    },
                );
                continue;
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
                        buffer_view: vk::BufferView::null(),
                        sampler,
                        layout: Lay::SHADER_READ_ONLY_OPTIMAL,
                        fast_hit: None,
                    },
                );
                continue;
            }
            if upload.data.is_empty() != upload.mip_regions.is_empty() {
                return Err(E::ReadbackError(format!(
                    "invalid_maxwell_texture_upload: cid={content_id} data_len={} mips={} dims={}x{}x{} layers={} fmt={:?} target={:?} res_cnt={} res_mib={}",
                    upload.data.len(),
                    upload.mip_regions.len(),
                    upload.width,
                    upload.height,
                    upload.depth,
                    upload.array_layers,
                    upload.vk_format,
                    upload.target,
                    self.resident_textures.len(),
                    self.resident_texture_bytes / (1024 * 1024),
                )));
            }
            let metadata_only = upload.data.is_empty() && upload.mip_regions.is_empty();
            let data_len = u64::try_from(upload.data.len())
                .map_err(|_| E::RecorderStateViolation("invalid_maxwell_texture_upload"))?;
            let ring_low = allow_chunked_flush
                && !metadata_only
                && data_len <= 16 * 1024 * 1024
                && self.upload_ring.as_ref().is_some_and(|r| {
                    r.remaining_before_wrap() < data_len.saturating_add(TEX_RING_ALIGN)
                });
            if allow_chunked_flush
                && !uploads.is_empty()
                && (uploads.len() >= TEX_CHUNK_MAX_COUNT
                    || chunk_bytes.saturating_add(data_len) > TEX_CHUNK_MAX_BYTES
                    || ring_low)
            {
                let cb = self.acquire_batched_command_buffer()?;
                {
                    let dev = {
                        let ctx = self.context.as_ref().ok_or_else(finished_err)?;
                        let (_, dev) = dev_handles(ctx)?;
                        dev.clone()
                    };
                    self.end_active_render_pass(&dev, cb);
                    let ctx = self.context.as_ref().ok_or_else(finished_err)?;
                    Self::record_fused_tex_uploads(
                        &mut self.astc_gpu,
                        ctx,
                        &dev,
                        cb,
                        &uploads,
                        transient,
                    )?;
                }
                uploads.clear();
                chunk_bytes = 0;
                let pending_now = std::mem::take(&mut transient.pending_textures);
                for (k, img) in pending_now {
                    self.insert_resident_texture(k, img, &mut transient.retired_textures);
                }
                self.pending_transient
                    .tex_stagings
                    .append(&mut transient.tex_stagings);
                self.pending_transient
                    .retired_textures
                    .append(&mut transient.retired_textures);
                self.pending_transient
                    .feedback_images
                    .append(&mut transient.feedback_images);
                self.pending_transient
                    .extra_desc_pools
                    .append(&mut transient.extra_desc_pools);
                self.submit_pending_batch_async()?;
            }
            let (tex, view, staging_pair, owned_staging) = {
                let ctx = self.context.as_ref().ok_or_else(finished_err)?;
                let mut tex = ResidentTextureImage::create_general(ctx, upload)?;
                let (_, dev) = dev_handles(ctx)?;
                let view = match tex.get_or_create_view(dev, view_key) {
                    Ok(v) => v,
                    Err(e) => {
                        tex.destroy(ctx);
                        return Err(e);
                    }
                };
                if metadata_only {
                    (tex, view, None, None)
                } else {
                    let ring_alloc = if allow_chunked_flush && data_len <= 16 * 1024 * 1024 {
                        let ring = ensure_upload_ring(&mut self.upload_ring, ctx)?;
                        ring.try_alloc(upload.data, TEX_RING_ALIGN, 1, 0)
                    } else {
                        None
                    };
                    if let Some((buf, off)) = ring_alloc {
                        (tex, view, Some((buf, off)), None)
                    } else {
                        let buf = match VkBufferEntry::create(
                            ctx,
                            data_len,
                            BufUse::TRANSFER_SRC.bitor(BufUse::STORAGE_BUFFER),
                            host_flags,
                            false,
                        ) {
                            Ok(buf) => buf,
                            Err(e) => {
                                tex.destroy(ctx);
                                return Err(e);
                            }
                        };
                        if let Err(e) = buf.write_host(ctx, upload.data) {
                            buf.destroy(ctx);
                            tex.destroy(ctx);
                            return Err(e);
                        }
                        let vk_buf = buf.buffer;
                        (tex, view, Some((vk_buf, 0)), Some(buf))
                    }
                }
            };
            let image = tex.image;
            if let Some(buf) = owned_staging {
                transient.tex_stagings.push(buf);
            }
            chunk_bytes = chunk_bytes.saturating_add(data_len);
            if content_id != 0 {
                transient.pending_textures.push((res_key, tex));
            } else {
                transient.transient_textures.push(tex);
                if let Some(keys) = transient_bound_keys.as_deref_mut() {
                    keys.push(map_key);
                }
            }
            self.bound_textures.insert(
                map_key,
                crate::maxwell_3d_state::BoundTextureSlot {
                    image,
                    view,
                    buffer_view: vk::BufferView::null(),
                    sampler,
                    layout: Lay::SHADER_READ_ONLY_OPTIMAL,
                    fast_hit: None,
                },
            );
            uploads.push(FusedTexUpload {
                image,
                staging: staging_pair,
                aspect: upload.aspect,
                mip_levels: upload.mip_levels,
                array_layers: upload.array_layers,
                mip_regions: upload.mip_regions.clone(),
                astc_gpu_block_dims: upload.astc_gpu_block_dims,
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
    ) -> Res<Option<PreparedSet0>> {
        let Some(p) = pipe else {
            return Ok(None);
        };
        let host_flags = Mpf::HOST_VISIBLE.bitor(Mpf::HOST_COHERENT);
        let max_ubo_range = self.device_limits.max_uniform_buffer_range;
        let ubo_offset_align = self.device_limits.effective_ubo_offset_align();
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
            &[],
            req.ssbos,
            req.shared_ssbos,
            req.storage_images,
            &[],
            &self.bound_textures,
            max_ubo_range,
            ubo_offset_align,
            min_ssbo_align,
            ring,
            reusable_pool,
            transient,
            &mut self.resident_ssbos,
            None,
            None,
            None,
            None,
            None,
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
        astc_gpu: &mut Option<crate::astc_gpu::AstcGpuTranscoder>,
        ctx: &VkHeadlessContext,
        dev: &ash::Device,
        cb: vk::CommandBuffer,
        tex_uploads: &[FusedTexUpload],
        transient: &mut DrawTransient,
    ) -> Res<()> {
        let mut astc_items: Vec<crate::astc_gpu::AstcGpuUploadItem<'_>> = Vec::new();
        for up in tex_uploads {
            let full_range = vk::ImageSubresourceRange {
                aspect_mask: up.aspect,
                base_mip_level: 0,
                level_count: up.mip_levels,
                base_array_layer: 0,
                layer_count: up.array_layers,
            };
            let Some((staging_buf, staging_off)) = up.staging else {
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
            if let Some(block_dims) = up.astc_gpu_block_dims {
                astc_items.push(crate::astc_gpu::AstcGpuUploadItem {
                    dst_image: up.image,
                    staging_buf,
                    staging_off,
                    aspect: up.aspect,
                    mip_levels: up.mip_levels,
                    array_layers: up.array_layers,
                    block_dims,
                    mip_regions: &up.mip_regions,
                });
                continue;
            }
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
                        .buffer_offset(staging_off.saturating_add(r.buffer_offset))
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
            // SAFETY: `staging_buf` holds all mip regions at `staging_off` and `up.image` is `TRANSFER_DST_OPTIMAL`.
            unsafe {
                dev.cmd_copy_buffer_to_image(
                    cb,
                    staging_buf,
                    up.image,
                    Lay::TRANSFER_DST_OPTIMAL,
                    &copies,
                );
            }
            cmd_tex_to_shader_read_range(dev, cb, up.image, full_range);
        }
        if !astc_items.is_empty() {
            let transcoder = match astc_gpu {
                Some(t) => t,
                None => astc_gpu.insert(crate::astc_gpu::AstcGpuTranscoder::new(ctx)?),
            };
            transcoder.record_batch(
                ctx,
                dev,
                cb,
                &astc_items,
                &mut transient.feedback_images,
                &mut transient.tex_stagings,
                &mut transient.extra_desc_pools,
            )?;
        }
        Ok(())
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "records dynamic rendering pass and draw commands in the fused command buffer"
    )]
    fn record_fused_rendering_pass(
        &self,
        depth_bias_ctrl: Option<&ash::ext::depth_bias_control::Device>,
        tfb_dev: Option<&ash::ext::transform_feedback::Device>,
        dev: &ash::Device,
        cb: vk::CommandBuffer,
        req: &FusedDrawRequest<'_>,
        pipe: &Maxwell3dVkPipeline,
        desc_set: Option<PreparedSet0>,
        transient: &DrawTransient,
        vk_vp: vk::Viewport,
        vk_sc: vk::Rect2D,
        depth_bias: (f32, f32, f32),
        force_unorm_depth_bias: bool,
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
        cmd_set_depth_bias_with_repr(depth_bias_ctrl, dev, cb, depth_bias, force_unorm_depth_bias);
        if let Some(prep) = desc_set {
            // SAFETY: `prep.set` was allocated from `transient.desc_pool` matching `pipe.pipeline_layout`.
            unsafe {
                dev.cmd_bind_descriptor_sets(
                    cb,
                    vk::PipelineBindPoint::GRAPHICS,
                    pipe.pipeline_layout,
                    0,
                    &[prep.set],
                    prep.dynamic_offsets(),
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
        if let Some(ref xfb) = transient.xfb {
            let tfb = tfb_dev.ok_or(E::UnsupportedDeviceFeature("VK_EXT_transform_feedback"))?;
            cmd_begin_xfb(tfb, cb, xfb);
        }
        let draw_res = record_draw_invocation(dev, cb, pipe, req.kind, transient);
        if let Some(ref xfb) = transient.xfb {
            let tfb = tfb_dev.ok_or(E::UnsupportedDeviceFeature("VK_EXT_transform_feedback"))?;
            cmd_end_xfb(tfb, cb, xfb);
        }
        draw_res?;
        // SAFETY: Dynamic rendering pass was opened in this function.
        unsafe { dev.cmd_end_rendering(cb) };
        cmd_ssbo_write_barrier_if_needed(dev, cb, &transient.ssbos);
        record_storage_images_readback(dev, cb, &transient.storage_images);
        if let Some(ref xfb) = transient.xfb {
            cmd_xfb_host_barrier(dev, cb, xfb);
        }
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
        let (ssbo_readbacks, storage_image_readbacks, xfb_readbacks) = if zero_draw {
            (Vec::new(), Vec::new(), Vec::new())
        } else {
            (
                self.readback_writable_ssbos(&transient.ssbos)?,
                self.readback_writable_storage_images(&transient.storage_images)?,
                self.readback_transient_xfb(transient.xfb.as_ref())?,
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
                xfb_readbacks,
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
            xfb_readbacks,
        })
    }

    fn readback_transient_xfb(&self, xfb: Option<&TransientXfbCapture>) -> Res<Vec<(u8, Vec<u8>)>> {
        let Some(xfb) = xfb else {
            return Ok(Vec::new());
        };
        let Some(ctx) = self.context.as_ref() else {
            return Ok(Vec::new());
        };
        let counts_raw = xfb.counter_buf.mapped_slice(16)?;
        let mut out = Vec::new();
        for (slot, opt) in xfb.buffers.iter().enumerate() {
            let Some((alloc_sz, entry)) = opt else {
                continue;
            };
            let off = slot.saturating_mul(4);
            let bytes4 = counts_raw
                .get(off..off.saturating_add(4))
                .ok_or_else(finished_err)?;
            let written = u32::from_le_bytes([
                *bytes4.first().unwrap_or(&0),
                *bytes4.get(1).unwrap_or(&0),
                *bytes4.get(2).unwrap_or(&0),
                *bytes4.get(3).unwrap_or(&0),
            ]);
            let copy_len = usize::try_from(written.min(*alloc_sz)).unwrap_or(0);
            if copy_len > 0 {
                let data = entry.read_host(ctx, copy_len)?;
                let slot_u8 = u8::try_from(slot).unwrap_or(0);
                out.push((slot_u8, data));
            }
        }
        Ok(out)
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
                handle: e.handle,
                key: e.key.clone(),
                image_id: e.image_id,
                base_format: e.base_format,
                supports_storage: e.supports_storage,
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

    /// Presents with `display` from now on and repaints the last frame with it.
    ///
    /// Returns `false` when this session hosts no window.
    pub(crate) fn set_window_display(&mut self, display: DisplayConfig) -> Res<bool> {
        let Some(core) = self.swapchain.as_mut() else {
            return Ok(false);
        };
        core.set_display(display);
        self.poll_window_repaint()?;
        Ok(true)
    }

    /// Returns a snapshot of the attached swapchain's presentation telemetry, if present.
    #[must_use]
    pub(crate) fn swapchain_stats(&self) -> Option<SwapchainPresentStats> {
        self.swapchain.as_ref().map(WindowSwapchainCore::stats)
    }

    fn present_sample_view_format(format: vk::Format) -> vk::Format {
        // The Win32 swapchain (`R8G8B8A8_UNORM` / `B8G8R8A8_UNORM`, `SRGB_NONLINEAR`) displays
        // sRGB-encoded bytes directly without hardware linear->sRGB encode on store. Sampling an
        // `*_SRGB` resident RT through an `*_SRGB` view decodes sRGB->linear in hardware and
        // causes double-gamma (`c^2.2`) darkening; aliasing to the mutable `*_UNORM` twin preserves
        // the exact sRGB bytes produced by the guest (matching `try_readback_resident_rgba8`).
        match format {
            vk::Format::R8G8B8A8_SRGB => vk::Format::R8G8B8A8_UNORM,
            vk::Format::B8G8R8A8_SRGB => vk::Format::B8G8R8A8_UNORM,
            other => other,
        }
    }

    const fn normalize_present_crop(
        crop: Option<[u32; 4]>,
        width: u32,
        height: u32,
    ) -> Option<[u32; 4]> {
        match crop {
            Some([0, 0, cw, ch]) if cw == width && ch == height => None,
            other => other,
        }
    }

    fn present_resident_by_key(
        &mut self,
        key: &ResidentSurfaceKey,
        crop: Option<[u32; 4]>,
        flip_v: bool,
        params_override: Option<WindowSwapchainParams>,
        screenshot_out: Option<&mut Option<PresentedScreenshot>>,
    ) -> Res<bool> {
        if screenshot_out.is_some() {
            self.flush_pending_batch()?;
        } else {
            self.submit_pending_batch_async()?;
        }
        let ctx = self.context.as_ref().ok_or_else(finished_err)?;
        let (_, dev) = dev_handles(ctx)?;
        let (image, view, mut layout, base_format, w, h) = {
            let Some(entry) = self.resident_surfaces.get_mut(key) else {
                return Ok(false);
            };
            let base_format = entry.base_format;
            let view = entry.get_or_create_view(
                dev,
                (
                    Self::present_sample_view_format(base_format),
                    vk::ImageAspectFlags::COLOR,
                    IDENTITY_SWIZZLE,
                    vk::ImageViewType::TYPE_2D,
                ),
            )?;
            (
                entry.image,
                view,
                entry.current_layout,
                base_format,
                key.width,
                key.height,
            )
        };
        self.resident_surfaces.touch(key);
        let eff_crop = Self::normalize_present_crop(crop, w, h);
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
                base_format,
                w,
                h,
                eff_crop,
                flip_v,
                screenshot_out,
            )
        } else {
            sc.present_external_image_view(
                ctx,
                image,
                view,
                &mut layout,
                base_format,
                w,
                h,
                eff_crop,
                flip_v,
                screenshot_out,
            )
            .map(|()| true)
        };
        if let Some(entry) = self.resident_surfaces.get_mut(key) {
            entry.current_layout = layout;
        }
        if present_res.is_ok() && self.use_general_resident_layout && layout != Lay::GENERAL {
            let cb = self.acquire_batched_command_buffer()?;
            let dev = {
                let ctx = self.context.as_ref().ok_or_else(finished_err)?;
                let (_, dev) = dev_handles(ctx)?;
                dev.clone()
            };
            self.restore_resident_to_general_if_needed(&dev, cb, key);
        }
        present_res
    }

    /// Presents a live resident Color RT directly from VRAM onto the attached swapchain without
    /// CPU readback or swizzle. Returns `Ok(true)` if matched and presented, or `Ok(false)` to
    /// fall back to CPU upload.
    /// Non-destructively reads back a live resident Color RT covering `phys_ranges` into tightly
    /// packed linear `RGBA8888` pixels (without clearing `dirty_on_gpu` or landing to guest RAM).
    #[expect(clippy::similar_names, reason = "w and h pairs of source and output")]
    pub(crate) fn try_readback_resident_rgba8(
        &mut self,
        phys_ranges: &[(u64, u64)],
        width: u32,
        height: u32,
        crop: Option<[u32; 4]>,
        flip_v: bool,
        force_opaque_alpha: bool,
    ) -> Res<Option<(u32, u32, Vec<u8>)>> {
        self.recycle_completed_in_flight_batches(false)?;
        let Some(key) =
            self.resident_surfaces
                .find_presentable_color_key(phys_ranges, width, height)
        else {
            return Ok(None);
        };
        let Some(base_format) = self.resident_surfaces.get(&key).and_then(|e| {
            let valid_dims = e.key.width == width
                && e.key.height == height
                && e.key.bpp_bytes == 4
                && e.key.depth.max(1) == 1
                && e.key.array_layers.max(1) == 1;
            let supported_fmt = matches!(
                e.base_format,
                vk::Format::R8G8B8A8_UNORM
                    | vk::Format::R8G8B8A8_SRGB
                    | vk::Format::B8G8R8A8_UNORM
                    | vk::Format::B8G8R8A8_SRGB
                    | vk::Format::A2B10G10R10_UNORM_PACK32
            );
            (valid_dims && supported_fmt).then_some(e.base_format)
        }) else {
            return Ok(None);
        };
        let (crop_x, crop_y, out_w, out_h) = match crop {
            None => (0usize, 0usize, width, height),
            Some([cx, cy, cw, ch]) => {
                if cw == 0
                    || ch == 0
                    || cx.saturating_add(cw) > width
                    || cy.saturating_add(ch) > height
                {
                    return Ok(None);
                }
                let (Ok(cxu), Ok(cyu)) = (usize::try_from(cx), usize::try_from(cy)) else {
                    return Ok(None);
                };
                (cxu, cyu, cw, ch)
            }
        };
        self.flush_pending_batch()?;
        let Some((linear, _)) = self.readback_resident_surface_by_key(&key)? else {
            return Ok(None);
        };
        let (Ok(w_usize), Ok(out_w_usize), Ok(out_h_usize)) = (
            usize::try_from(width),
            usize::try_from(out_w),
            usize::try_from(out_h),
        ) else {
            return Ok(None);
        };
        let Some(row_bytes) = out_w_usize.checked_mul(4) else {
            return Ok(None);
        };
        let Some(out_len) = row_bytes.checked_mul(out_h_usize) else {
            return Ok(None);
        };
        let mut rgba = vec![0u8; out_len];
        for (dst_y, dst_row) in rgba.chunks_exact_mut(row_bytes).enumerate() {
            let rel_y = if flip_v {
                out_h_usize.saturating_sub(1).saturating_sub(dst_y)
            } else {
                dst_y
            };
            let Some(src_off) = crop_y
                .checked_add(rel_y)
                .and_then(|y| y.checked_mul(w_usize))
                .and_then(|o| o.checked_add(crop_x))
                .and_then(|o| o.checked_mul(4))
            else {
                return Ok(None);
            };
            let Some(src_end) = src_off.checked_add(row_bytes) else {
                return Ok(None);
            };
            let Some(src_row) = linear.get(src_off..src_end) else {
                return Ok(None);
            };
            dst_row.copy_from_slice(src_row);
            let (pixels, _) = dst_row.as_chunks_mut::<4>();
            match base_format {
                vk::Format::R8G8B8A8_UNORM | vk::Format::R8G8B8A8_SRGB => {
                    if force_opaque_alpha {
                        for px in pixels {
                            px[3] = 0xFF;
                        }
                    }
                }
                vk::Format::B8G8R8A8_UNORM | vk::Format::B8G8R8A8_SRGB => {
                    for px in pixels {
                        px.swap(0, 2);
                        if force_opaque_alpha {
                            px[3] = 0xFF;
                        }
                    }
                }
                vk::Format::A2B10G10R10_UNORM_PACK32 => {
                    for px in pixels {
                        let word = u32::from_le_bytes(*px);
                        let r = u8::try_from(
                            (word & 0x3FF).saturating_mul(255).saturating_add(511) / 1023,
                        )
                        .unwrap_or(0);
                        let g = u8::try_from(
                            ((word >> 10) & 0x3FF)
                                .saturating_mul(255)
                                .saturating_add(511)
                                / 1023,
                        )
                        .unwrap_or(0);
                        let b = u8::try_from(
                            ((word >> 20) & 0x3FF)
                                .saturating_mul(255)
                                .saturating_add(511)
                                / 1023,
                        )
                        .unwrap_or(0);
                        let a = if force_opaque_alpha {
                            255
                        } else {
                            match (word >> 30) & 0x3 {
                                0 => 0,
                                1 => 85,
                                2 => 170,
                                _ => 255,
                            }
                        };
                        *px = [r, g, b, a];
                    }
                }
                _ => return Ok(None),
            }
        }
        Ok(Some((out_w, out_h, rgba)))
    }

    pub(crate) fn try_present_resident(
        &mut self,
        phys_ranges: &[(u64, u64)],
        width: u32,
        height: u32,
        crop: Option<[u32; 4]>,
        flip_v: bool,
    ) -> Res<bool> {
        let t_pres = Instant::now();
        if self.swapchain.is_none() {
            return Err(E::SwapchainStateViolation("window_swapchain_not_attached"));
        }
        self.recycle_completed_in_flight_batches(false)?;
        let Some(key) =
            self.resident_surfaces
                .find_presentable_color_key(phys_ranges, width, height)
        else {
            self.flush_pending_batch()?;
            Vk3dPerfAtomics::add_ns(&self.perf.wk_pres_ns, t_pres);
            return Ok(false);
        };
        let presented = self.present_resident_by_key(&key, crop, flip_v, None, None)?;
        if presented {
            self.last_presented = LastPresentedSource::Resident { key, crop, flip_v };
        }
        Vk3dPerfAtomics::add_ns(&self.perf.wk_pres_ns, t_pres);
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
            LastPresentedSource::Resident { key, crop, flip_v } => {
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
                    return self.present_resident_by_key(&key, crop, flip_v, Some(params), None);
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
            LastPresentedSource::Resident { key, crop, flip_v } => {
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
                            crop,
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
            for r in &retired {
                if let Some(h) = r.handle {
                    let stale_keys: Vec<(ImageHandle, u32, u32)> = self
                        .feedback_copy_cache
                        .keys()
                        .copied()
                        .filter(|&(fh, _, _)| fh == h)
                        .collect();
                    for k in stale_keys {
                        if let Some(old) = self.feedback_copy_cache.remove(&k) {
                            self.feedback_image_pool.push(old.fb);
                        }
                    }
                }
            }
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

    #[expect(
        clippy::too_many_arguments,
        reason = "each argument is one property of the image it creates"
    )]
    fn ensure_resident_color_entry(
        &mut self,
        handle: Option<ImageHandle>,
        key: &ResidentSurfaceKey,
        vk_format: vk::Format,
        packing_meta: ResidentSurfacePackingMeta,
        clear_coherence: bool,
        discard_covered_dirty: bool,
        protected_handles: &[ImageHandle],
    ) -> Res<Option<ImageHandle>> {
        let existing_h = handle
            .filter(|&h| self.resident_surfaces.get_by_handle(h).is_some())
            .or_else(|| self.resident_surfaces.handle_for_key(key));
        if let Some(h) = existing_h
            && let Some(entry) = self.resident_surfaces.get_mut_by_handle(h)
        {
            entry.packing_meta = packing_meta;
            let mut cleared = false;
            if clear_coherence {
                entry.producer_gen = entry.producer_gen.saturating_add(1);
                if entry.region_write_epoch.is_some() || !entry.page_stamps.is_empty() {
                    entry.region_write_epoch = None;
                    entry.page_stamps = Arc::from([]);
                    cleared = true;
                }
            }
            self.resident_surfaces.touch_handle(h);
            if cleared {
                self.resident_surfaces.mark_snapshot_changed();
            }
            return Ok(Some(h));
        }
        let t_surf = Instant::now();
        let mut overlap_retired = self.resident_surfaces.remove_clean_overlapping(key);
        if discard_covered_dirty {
            overlap_retired.extend(self.resident_surfaces.remove_covered_dirty_overlapping(key));
        }
        if !overlap_retired.is_empty() {
            self.perf
                .wk_overlap_evicts
                .fetch_add(overlap_retired.len() as u64, Ordering::Relaxed);
            self.retire_resident_surfaces(overlap_retired)?;
        }
        let footprint_bytes = usize::try_from(
            u64::from(key.width)
                .saturating_mul(u64::from(key.height))
                .saturating_mul(u64::from(key.bpp_bytes)),
        )
        .unwrap_or(usize::MAX);
        let storage_alias_fmt =
            crate::kepler_compute_sink::storage_image_linear_vk_format(vk_format);
        let supports_storage = self.cached_format_supports_storage(storage_alias_fmt)?;
        let mut usage = vk::ImageUsageFlags::COLOR_ATTACHMENT
            .bitor(vk::ImageUsageFlags::TRANSFER_SRC)
            .bitor(vk::ImageUsageFlags::TRANSFER_DST)
            .bitor(vk::ImageUsageFlags::SAMPLED);
        let mut extra_flags = vk::ImageCreateFlags::empty();
        if supports_storage {
            usage = usage.bitor(vk::ImageUsageFlags::STORAGE);
            if storage_alias_fmt != vk_format {
                extra_flags = extra_flags.bitor(vk::ImageCreateFlags::EXTENDED_USAGE);
            }
        }
        let compat = compatible_formats_for(vk_format);
        let (image, memory) = {
            let ctx = self.context.as_ref().ok_or_else(finished_err)?;
            crate::resources::create_2d_mip_array_image_mutable_with_flags(
                ctx,
                key.width,
                key.height,
                1,
                key.array_layers.max(1),
                vk_format,
                compat,
                key.sample_count.to_vk(),
                usage,
                extra_flags,
            )?
        };
        let image_id = self.resident_surfaces.allocate_image_id();
        let entry = ResidentSurfaceEntry {
            handle: None,
            key: key.clone(),
            image,
            memory,
            base_format: vk_format,
            supports_storage,
            current_layout: Lay::UNDEFINED,
            views: FxHashMap::default(),
            dirty_on_gpu: false,
            producer_gen: 0,
            image_id,
            region_write_epoch: None,
            page_stamps: Arc::from([]),
            packing_meta,
            footprint_bytes,
            last_used_seq: 0,
        };
        let (new_handle, retired) = self
            .resident_surfaces
            .insert_or_replace_with_handles(entry, protected_handles);
        if !retired.is_empty() {
            self.retire_resident_surfaces(retired)?;
        }
        Vk3dPerfAtomics::add_ns(&self.perf.wk_surf_ns, t_surf);
        Ok(new_handle)
    }

    fn ensure_resident_storage_image_entry(
        &mut self,
        handle: Option<ImageHandle>,
        key: &ResidentSurfaceKey,
        vk_format: vk::Format,
        packing_meta: ResidentSurfacePackingMeta,
        clear_coherence: bool,
        protected_handles: &[ImageHandle],
    ) -> Res<Option<ImageHandle>> {
        let existing_h = handle
            .filter(|&h| self.resident_surfaces.get_by_handle(h).is_some())
            .or_else(|| self.resident_surfaces.handle_for_key(key));
        if let Some(h) = existing_h
            && let Some(entry) = self.resident_surfaces.get_mut_by_handle(h)
        {
            entry.packing_meta = packing_meta;
            let mut cleared = false;
            if clear_coherence {
                entry.producer_gen = entry.producer_gen.saturating_add(1);
                if entry.region_write_epoch.is_some() || !entry.page_stamps.is_empty() {
                    entry.region_write_epoch = None;
                    entry.page_stamps = Arc::from([]);
                    cleared = true;
                }
            }
            self.resident_surfaces.touch_handle(h);
            if cleared {
                self.resident_surfaces.mark_snapshot_changed();
            }
            return Ok(Some(h));
        }
        let t_surf = Instant::now();
        let overlap_retired = self.resident_surfaces.remove_clean_overlapping(key);
        if !overlap_retired.is_empty() {
            self.perf
                .wk_overlap_evicts
                .fetch_add(overlap_retired.len() as u64, Ordering::Relaxed);
            self.retire_resident_surfaces(overlap_retired)?;
        }
        let layers = key.array_layers.max(1);
        let depth = key.depth.max(1);
        let footprint_bytes = usize::try_from(
            u64::from(key.width)
                .saturating_mul(u64::from(key.height))
                .saturating_mul(u64::from(depth))
                .saturating_mul(u64::from(layers))
                .saturating_mul(u64::from(key.bpp_bytes)),
        )
        .unwrap_or(usize::MAX);
        let usage = vk::ImageUsageFlags::STORAGE
            .bitor(vk::ImageUsageFlags::TRANSFER_SRC)
            .bitor(vk::ImageUsageFlags::TRANSFER_DST)
            .bitor(vk::ImageUsageFlags::SAMPLED);
        let compat = compatible_formats_for(vk_format);
        let (image, memory) = {
            let ctx = self.context.as_ref().ok_or_else(finished_err)?;
            if key.is_3d {
                crate::resources::create_3d_image_mutable_with_formats(
                    ctx, key.width, key.height, depth, vk_format, compat, usage,
                )?
            } else {
                create_2d_array_image_mutable_with_formats(
                    ctx,
                    key.width,
                    key.height,
                    layers,
                    vk_format,
                    compat,
                    key.sample_count.to_vk(),
                    usage,
                )?
            }
        };
        let image_id = self.resident_surfaces.allocate_image_id();
        let entry = ResidentSurfaceEntry {
            handle: None,
            key: key.clone(),
            image,
            memory,
            base_format: vk_format,
            supports_storage: true,
            current_layout: Lay::UNDEFINED,
            views: FxHashMap::default(),
            dirty_on_gpu: false,
            producer_gen: 0,
            image_id,
            region_write_epoch: None,
            page_stamps: Arc::from([]),
            packing_meta,
            footprint_bytes,
            last_used_seq: 0,
        };
        let (new_handle, retired) = self
            .resident_surfaces
            .insert_or_replace_with_handles(entry, protected_handles);
        if !retired.is_empty() {
            self.retire_resident_surfaces(retired)?;
        }
        Vk3dPerfAtomics::add_ns(&self.perf.wk_surf_ns, t_surf);
        Ok(new_handle)
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "each argument is one property of the image it creates"
    )]
    fn ensure_resident_zeta_entry(
        &mut self,
        handle: Option<ImageHandle>,
        key: &ResidentSurfaceKey,
        depth_format: MaxwellDepthFormat,
        packing_meta: ResidentSurfacePackingMeta,
        clear_coherence: bool,
        discard_covered_dirty: bool,
        protected_handles: &[ImageHandle],
    ) -> Res<Option<ImageHandle>> {
        let existing_h = handle
            .filter(|&h| self.resident_surfaces.get_by_handle(h).is_some())
            .or_else(|| self.resident_surfaces.handle_for_key(key));
        if let Some(h) = existing_h
            && let Some(entry) = self.resident_surfaces.get_mut_by_handle(h)
        {
            entry.packing_meta = packing_meta;
            let mut cleared = false;
            if clear_coherence {
                entry.producer_gen = entry.producer_gen.saturating_add(1);
                if entry.region_write_epoch.is_some() || !entry.page_stamps.is_empty() {
                    entry.region_write_epoch = None;
                    entry.page_stamps = Arc::from([]);
                    cleared = true;
                }
            }
            self.resident_surfaces.touch_handle(h);
            if cleared {
                self.resident_surfaces.mark_snapshot_changed();
            }
            return Ok(Some(h));
        }
        let mut overlap_retired = self.resident_surfaces.remove_clean_overlapping(key);
        if discard_covered_dirty {
            overlap_retired.extend(self.resident_surfaces.remove_covered_dirty_overlapping(key));
        }
        if !overlap_retired.is_empty() {
            self.perf
                .wk_overlap_evicts
                .fetch_add(overlap_retired.len() as u64, Ordering::Relaxed);
            self.retire_resident_surfaces(overlap_retired)?;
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
            handle: None,
            key: key.clone(),
            image,
            memory,
            base_format: vk_format,
            supports_storage: false,
            current_layout: Lay::UNDEFINED,
            views: FxHashMap::default(),
            dirty_on_gpu: false,
            producer_gen: 0,
            image_id,
            region_write_epoch: None,
            page_stamps: Arc::from([]),
            packing_meta,
            footprint_bytes,
            last_used_seq: 0,
        };
        let (new_handle, retired) = self
            .resident_surfaces
            .insert_or_replace_with_handles(entry, protected_handles);
        if !retired.is_empty() {
            self.retire_resident_surfaces(retired)?;
        }
        Ok(new_handle)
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

        let mut protected_handles = Vec::new();
        if let Some(c) = color_req
            && let Some(h) = self.resident_surfaces.handle_for_key(&c.key)
        {
            protected_handles.push(h);
        }
        if let Some(z) = zeta_req
            && let Some(h) = self.resident_surfaces.handle_for_key(&z.key)
        {
            protected_handles.push(h);
        }
        let color_info = if let Some(c) = color_req {
            self.ensure_resident_color_entry(
                None,
                &c.key,
                c.vk_format,
                c.packing_meta.clone(),
                c.initial_pixels.is_some(),
                c.clear_rect.is_none(),
                &protected_handles,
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
            let full_zeta_clear = z.clear_rect.is_none()
                && z.clear_depth.is_some()
                && (z.key.zeta_guest_format == Some(0x0A) || z.clear_stencil.is_some());
            self.ensure_resident_zeta_entry(
                None,
                &z.key,
                z.depth_format,
                z.packing_meta.clone(),
                z.initial_depth.is_some() || z.initial_stencil.is_some(),
                full_zeta_clear,
                &protected_handles,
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
        {
            let ctx = self.context.as_ref().ok_or_else(finished_err)?;
            let (_, dev) = dev_handles(ctx)?;
            let dev = dev.clone();
            self.end_active_render_pass(&dev, cb);
            self.flush_pending_cp_barriers_all(&dev, cb);
        }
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
                let clear_color_layout = if self.use_general_resident_layout {
                    Lay::GENERAL
                } else {
                    Lay::COLOR_ATTACHMENT_OPTIMAL
                };
                if entry.current_layout != clear_color_layout || !self.use_general_resident_layout {
                    cmd_resident_surface_barrier(
                        dev,
                        cb,
                        entry.image,
                        vk::ImageAspectFlags::COLOR,
                        entry.current_layout,
                        clear_color_layout,
                    );
                    entry.current_layout = clear_color_layout;
                }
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
                            .image_layout(clear_color_layout)
                            .load_op(vk::AttachmentLoadOp::LOAD)
                            .store_op(vk::AttachmentStoreOp::STORE),
                    );
                    color_partial_clear = Some((vk_cc, vk_rect));
                } else {
                    color_att_storage = Some(
                        vk::RenderingAttachmentInfo::default()
                            .image_view(view)
                            .image_layout(clear_color_layout)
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
                let clear_zeta_layout = if self.use_general_resident_layout {
                    Lay::GENERAL
                } else {
                    Lay::DEPTH_STENCIL_ATTACHMENT_OPTIMAL
                };
                if entry.current_layout != clear_zeta_layout || !self.use_general_resident_layout {
                    cmd_resident_surface_barrier(
                        dev,
                        cb,
                        entry.image,
                        aspect,
                        entry.current_layout,
                        clear_zeta_layout,
                    );
                    entry.current_layout = clear_zeta_layout;
                }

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
                                .image_layout(clear_zeta_layout)
                                .load_op(vk::AttachmentLoadOp::LOAD)
                                .store_op(vk::AttachmentStoreOp::STORE),
                        );
                    }
                    if clear_s.is_some() && aspect.contains(vk::ImageAspectFlags::STENCIL) {
                        stencil_att_storage = Some(
                            vk::RenderingAttachmentInfo::default()
                                .image_view(view)
                                .image_layout(clear_zeta_layout)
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
                                .image_layout(clear_zeta_layout)
                                .load_op(vk::AttachmentLoadOp::CLEAR)
                                .store_op(vk::AttachmentStoreOp::STORE)
                                .clear_value(clear_val),
                        );
                    }
                    if clear_s.is_some() && aspect.contains(vk::ImageAspectFlags::STENCIL) {
                        stencil_att_storage = Some(
                            vk::RenderingAttachmentInfo::default()
                                .image_view(view)
                                .image_layout(clear_zeta_layout)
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
            if self.use_general_resident_layout {
                cmd_post_render_pass_general_barrier(dev, cb);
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
            if force_flush {
                self.flush_pending_batch()?;
            } else {
                self.submit_pending_batch_async()?;
            }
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
        let t_draw = self.perf.start_timer();
        let mut transient = DrawTransient::empty();
        // Always apply main-thread cache evictions and resident SSBO/geom updates before any
        // fallible draw validation/pipeline step so Puller-side `TextureDecodeCache`,
        // `SsboContentCache`, and `GeomBufferCache` stay synchronized with the worker even if
        // this draw returns an error (preventing cascading `missing_index_buffer` / stale slots).
        if !req.evict_texture_content_ids.is_empty() {
            self.evict_resident_textures_by_content_ids(
                req.evict_texture_content_ids,
                &mut transient.retired_textures,
            );
        }
        let mut ssbo_patch_copies = if req.ssbo_updates.is_empty() {
            Vec::new()
        } else {
            let t_ss_upd = self.perf.start_timer();
            let host_flags = Mpf::HOST_VISIBLE.bitor(Mpf::HOST_COHERENT);
            let ctx = self.context.as_ref().ok_or_else(finished_err)?;
            let ring = ensure_upload_ring(&mut self.upload_ring, ctx)?;
            let copies = match self.resident_ssbos.apply_updates(
                ctx,
                ring,
                host_flags,
                req.ssbo_updates,
                &mut transient,
            ) {
                Ok(c) => c,
                Err(e) => {
                    let _ = self.flush_pending_batch();
                    if let Some(ctx) = self.context.as_ref() {
                        transient.destroy(ctx);
                    }
                    return Err(e);
                }
            };
            Vk3dPerfAtomics::add_ns_opt(&self.perf.wk_ssbo_ns, t_ss_upd);
            copies
        };
        let mut ssbo_patches_recorded = false;
        let mut scratch = std::mem::take(&mut self.resident_draw_scratch);
        scratch.clear();
        let mut tex_uploads = Vec::new();
        let mut tex_uploads_recorded = false;
        let res = (|| -> Res<ResidentDrawOutput> {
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
            let (prepared_ib, zero_draw) = self.validate_resident_draw_kind(req)?;
            self.execute_resident_draw_inner(
                req,
                prepared_ib.as_deref(),
                zero_draw,
                vk_vp,
                vk_sc,
                depth_bias,
                force_flush,
                &mut transient,
                &mut scratch,
                &ssbo_patch_copies,
                &mut ssbo_patches_recorded,
                &mut tex_uploads,
                &mut tex_uploads_recorded,
            )
        })();
        if res.is_err() {
            // Commit any already-applied resident SSBO/geom buffer uploads and first-time
            // resident texture uploads before flushing so subsequent async draws referencing
            // those content IDs never observe uninitialized or missing resident resources.
            if !ssbo_patches_recorded && !ssbo_patch_copies.is_empty() {
                let _ = (|| -> Res<()> {
                    let cb = self.acquire_batched_command_buffer()?;
                    let dev = {
                        let ctx = self.context.as_ref().ok_or_else(finished_err)?;
                        let (_, dev) = dev_handles(ctx)?;
                        dev.clone()
                    };
                    self.end_active_render_pass(&dev, cb);
                    Self::record_ssbo_patch_copies(&dev, cb, &ssbo_patch_copies);
                    ssbo_patches_recorded = true;
                    Ok(())
                })();
                ssbo_patch_copies.clear();
            }
            if !transient.pending_textures.is_empty() {
                if !tex_uploads_recorded && !tex_uploads.is_empty() {
                    let upload_ok = (|| -> Res<()> {
                        let cb = self.acquire_batched_command_buffer()?;
                        let dev = {
                            let ctx = self.context.as_ref().ok_or_else(finished_err)?;
                            let (_, dev) = dev_handles(ctx)?;
                            dev.clone()
                        };
                        self.end_active_render_pass(&dev, cb);
                        let ctx = self.context.as_ref().ok_or_else(finished_err)?;
                        Self::record_fused_tex_uploads(
                            &mut self.astc_gpu,
                            ctx,
                            &dev,
                            cb,
                            &tex_uploads,
                            &mut transient,
                        )
                    })()
                    .is_ok();
                    tex_uploads_recorded = upload_ok;
                }
                if tex_uploads_recorded {
                    let pending_now = std::mem::take(&mut transient.pending_textures);
                    for (k, img) in pending_now {
                        self.insert_resident_texture(k, img, &mut transient.retired_textures);
                    }
                }
            }
            let _ = self.flush_pending_batch();
            self.uniform_keep_cache.clear();
            self.desc_set_cache.clear();
            self.last_desc_set = None;
            if let Some(ctx) = self.context.as_ref() {
                transient.destroy(ctx);
            }
            let t_ret = self.perf.start_timer();
            let live: HashSet<vk::Image> = self
                .resident_textures
                .values()
                .map(|r| r.image.image)
                .chain(self.resident_surfaces.values().map(|s| s.image))
                .collect();
            self.bound_textures.retain(|_, b| live.contains(&b.image));
            Vk3dPerfAtomics::add_ns_opt(&self.perf.wk_retain_ns, t_ret);
        } else if !scratch.transient_bound_keys.is_empty() {
            let t_ret = self.perf.start_timer();
            for &key in &scratch.transient_bound_keys {
                self.bound_textures.remove(&key);
            }
            Vk3dPerfAtomics::add_ns_opt(&self.perf.wk_retain_ns, t_ret);
        }
        scratch.clear();
        self.resident_draw_scratch = scratch;
        Vk3dPerfAtomics::add_ns_opt(&self.perf.wk_draw_ns, t_draw);
        res
    }

    fn record_ssbo_patch_copies(
        dev: &ash::Device,
        cb: vk::CommandBuffer,
        ssbo_patch_copies: &[SsboPatchCopy],
    ) {
        if ssbo_patch_copies.is_empty() {
            return;
        }
        let mut patched_bufs: Vec<vk::Buffer> = Vec::with_capacity(ssbo_patch_copies.len());
        for c in ssbo_patch_copies {
            if !patched_bufs.contains(&c.dst_buf) {
                patched_bufs.push(c.dst_buf);
            }
        }
        let read_access = Acc::SHADER_READ
            .bitor(Acc::UNIFORM_READ)
            .bitor(Acc::VERTEX_ATTRIBUTE_READ)
            .bitor(Acc::INDEX_READ)
            .bitor(Acc::TRANSFER_READ);
        let pre_bars: Vec<vk::BufferMemoryBarrier<'_>> = patched_bufs
            .iter()
            .map(|&buf| {
                vk::BufferMemoryBarrier::default()
                    .src_access_mask(read_access)
                    .dst_access_mask(Acc::TRANSFER_WRITE)
                    .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                    .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                    .buffer(buf)
                    .offset(0)
                    .size(vk::WHOLE_SIZE)
            })
            .collect();
        let shader_stages = Stg::VERTEX_INPUT
            .bitor(Stg::VERTEX_SHADER)
            .bitor(Stg::FRAGMENT_SHADER)
            .bitor(Stg::TRANSFER);
        // SAFETY: `cb` is recording outside any render pass and every `buf` is live.
        unsafe {
            dev.cmd_pipeline_barrier(
                cb,
                shader_stages,
                Stg::TRANSFER,
                vk::DependencyFlags::empty(),
                &[],
                &pre_bars,
                &[],
            );
        }
        for c in ssbo_patch_copies {
            let region = [vk::BufferCopy {
                src_offset: c.src_off,
                dst_offset: c.dst_off,
                size: c.size,
            }];
            // SAFETY: `src_buf` and `dst_buf` are live and ranges are bounds-checked.
            unsafe { dev.cmd_copy_buffer(cb, c.src_buf, c.dst_buf, &region) };
        }
        let post_bars: Vec<vk::BufferMemoryBarrier<'_>> = patched_bufs
            .iter()
            .map(|&buf| {
                vk::BufferMemoryBarrier::default()
                    .src_access_mask(Acc::TRANSFER_WRITE)
                    .dst_access_mask(read_access)
                    .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                    .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                    .buffer(buf)
                    .offset(0)
                    .size(vk::WHOLE_SIZE)
            })
            .collect();
        // SAFETY: `cb` is recording outside any render pass; publishes transfer writes to shaders.
        unsafe {
            dev.cmd_pipeline_barrier(
                cb,
                Stg::TRANSFER,
                shader_stages,
                vk::DependencyFlags::empty(),
                &[],
                &post_bars,
                &[],
            );
        }
    }

    #[expect(
        clippy::too_many_arguments,
        clippy::too_many_lines,
        reason = "orchestrates resident RT/ZETA draw with RT-as-texture and feedback copy"
    )]
    #[expect(
        clippy::similar_names,
        reason = "t_ prefixes name the timer of each phase"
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
        scratch: &mut ResidentDrawScratch,
        ssbo_patch_copies: &[SsboPatchCopy],
        ssbo_patches_recorded: &mut bool,
        tex_uploads_out: &mut Vec<FusedTexUpload>,
        tex_uploads_recorded: &mut bool,
    ) -> Res<ResidentDrawOutput> {
        let host_flags = Mpf::HOST_VISIBLE.bitor(Mpf::HOST_COHERENT);
        let t_tex = self.perf.start_timer();
        *tex_uploads_out = self.prepare_fused_texture_uploads(
            req.normal_textures,
            req.heap.as_ref(),
            transient,
            Some(&mut scratch.transient_bound_keys),
            true,
        )?;
        let tex_uploads = &*tex_uploads_out;
        Vk3dPerfAtomics::add_ns_opt(&self.perf.wk_tex_ns, t_tex);

        // Protect all RTs, ZETA, and bound resident textures from LRU eviction during this draw (`[D3]`).
        let protected_handles = &mut scratch.protected_handles;
        for rt in req.rts.iter().flatten() {
            if let Some(h) = rt
                .handle
                .or_else(|| self.resident_surfaces.handle_for_key(&rt.key))
            {
                protected_handles.push(h);
            }
        }
        if let Some(z) = req.zeta
            && let Some(h) = z
                .handle
                .or_else(|| self.resident_surfaces.handle_for_key(&z.key))
        {
            protected_handles.push(h);
        }
        for rtex in req.resident_textures {
            match &rtex.source {
                ResidentTexSource::Direct {
                    handle,
                    surface_key,
                    ..
                }
                | ResidentTexSource::FeedbackCopy {
                    handle,
                    surface_key,
                    ..
                } => {
                    if let Some(h) =
                        (*handle).or_else(|| self.resident_surfaces.handle_for_key(surface_key))
                    {
                        protected_handles.push(h);
                    }
                }
                ResidentTexSource::MipChainAssemble { mips, .. } => {
                    for (mip_key, _, _, _, _) in mips.iter() {
                        if let Some(h) = self.resident_surfaces.handle_for_key(mip_key) {
                            protected_handles.push(h);
                        }
                    }
                }
            }
        }
        for rsi in req.resident_storage_images {
            if let Some(h) = rsi
                .handle
                .or_else(|| self.resident_surfaces.handle_for_key(&rsi.key))
            {
                protected_handles.push(h);
            }
        }
        if let Some(ref heap_in) = req.heap
            && (!heap_in.resident_bindings.is_empty() || !heap_in.resident_only)
        {
            self.heap_resident_handles.clear();
            for rtex in &heap_in.resident_bindings {
                match &rtex.source {
                    ResidentTexSource::Direct {
                        handle,
                        surface_key,
                        ..
                    }
                    | ResidentTexSource::FeedbackCopy {
                        handle,
                        surface_key,
                        ..
                    } => {
                        if let Some(h) =
                            (*handle).or_else(|| self.resident_surfaces.handle_for_key(surface_key))
                        {
                            self.heap_resident_handles.push(h);
                        }
                    }
                    ResidentTexSource::MipChainAssemble { mips, .. } => {
                        for (mip_key, _, _, _, _) in mips.iter() {
                            if let Some(h) = self.resident_surfaces.handle_for_key(mip_key) {
                                self.heap_resident_handles.push(h);
                            }
                        }
                    }
                }
            }
        }
        protected_handles.extend_from_slice(&self.heap_resident_handles);

        // Ensure all RT and ZETA resident entries exist and upload initial data for misses.
        let rt_handles = &mut scratch.rt_handles;
        let rt_upload_bufs = &mut scratch.rt_upload_bufs;
        for opt_rt in req.rts {
            let Some(rt) = opt_rt else {
                rt_handles.push(None);
                rt_upload_bufs.push(None);
                continue;
            };
            let h = if rt.initial_pixels.is_none()
                && let Some(cand_h) = rt.handle
                && let Some(entry) = self.resident_surfaces.get_mut_by_handle(cand_h)
            {
                if entry.packing_meta != rt.packing_meta {
                    entry.packing_meta = rt.packing_meta.clone();
                }
                self.resident_surfaces.touch_handle(cand_h);
                cand_h
            } else {
                let h_opt = self.ensure_resident_color_entry(
                    rt.handle,
                    &rt.key,
                    rt.vk_format,
                    rt.packing_meta.clone(),
                    rt.initial_pixels.is_some(),
                    false,
                    protected_handles,
                )?;
                h_opt.ok_or_else(finished_err)?
            };
            rt_handles.push(Some(h));
            if let Some(ref pixels) = rt.initial_pixels {
                let ctx = self.context.as_ref().ok_or_else(finished_err)?;
                let len = u64::try_from(pixels.len())
                    .map_err(|_| E::RecorderStateViolation("color_upload_size_mismatch"))?;
                let buf = VkBufferEntry::create(ctx, len, BufUse::TRANSFER_SRC, host_flags, false)?;
                buf.write_host(ctx, pixels)?;
                let vk_buf = buf.buffer;
                transient.owned_buffers.push(buf);
                rt_upload_bufs.push(Some((h, vk_buf, rt.key.width, rt.key.height)));
            } else {
                rt_upload_bufs.push(None);
            }
        }

        let mut zeta_handle: Option<ImageHandle> = None;
        let mut zeta_upload_bufs: Option<ZetaUpload> = None;
        if let Some(z) = req.zeta {
            let h = if z.initial_depth.is_none()
                && z.initial_stencil.is_none()
                && let Some(cand_h) = z.handle
                && let Some(entry) = self.resident_surfaces.get_mut_by_handle(cand_h)
            {
                if entry.packing_meta != z.packing_meta {
                    entry.packing_meta = z.packing_meta.clone();
                }
                self.resident_surfaces.touch_handle(cand_h);
                cand_h
            } else {
                let h_opt = self.ensure_resident_zeta_entry(
                    z.handle,
                    &z.key,
                    z.depth_format,
                    z.packing_meta.clone(),
                    z.initial_depth.is_some() || z.initial_stencil.is_some(),
                    false,
                    protected_handles,
                )?;
                h_opt.ok_or_else(finished_err)?
            };
            zeta_handle = Some(h);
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
                zeta_upload_bufs = Some((h, d_buf, s_buf, z.key.width, z.key.height));
            }
        }

        // Prepare resident RT-as-texture and feedback-copy bindings before descriptor creation.
        let t_fb = self.perf.start_timer();
        let feedback_copies = &mut scratch.feedback_copies;
        let mip_chain_copies = &mut scratch.mip_chain_copies;
        let direct_tex_transitions = &mut scratch.direct_tex_transitions;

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
            let (rtex_vk_format, rtex_aspect) = match &rtex.source {
                ResidentTexSource::Direct {
                    vk_format, aspect, ..
                }
                | ResidentTexSource::FeedbackCopy {
                    vk_format, aspect, ..
                }
                | ResidentTexSource::MipChainAssemble {
                    vk_format, aspect, ..
                } => (*vk_format, *aspect),
            };
            let sampler = self.get_or_create_sampler(
                rtex.sampler
                    .for_view_format_and_aspect(rtex_vk_format, rtex_aspect),
            )?;
            match &rtex.source {
                ResidentTexSource::Direct {
                    handle,
                    surface_key,
                    vk_format,
                    aspect,
                    swizzle,
                } => {
                    let ctx = self.context.as_ref().ok_or_else(finished_err)?;
                    let (_, dev) = dev_handles(ctx)?;
                    let resolved_h = (*handle)
                        .filter(|&h| self.resident_surfaces.get_by_handle(h).is_some())
                        .or_else(|| self.resident_surfaces.handle_for_key(surface_key))
                        .ok_or_else(finished_err)?;
                    let entry = self
                        .resident_surfaces
                        .get_mut_by_handle(resolved_h)
                        .ok_or_else(finished_err)?;
                    let view = entry
                        .get_or_create_view(dev, (*vk_format, *aspect, *swizzle, rtex.view_type))?;
                    let image = entry.image;
                    let tex_layout = if self.use_general_resident_layout {
                        Lay::GENERAL
                    } else if entry.key.is_depth_stencil {
                        Lay::DEPTH_STENCIL_READ_ONLY_OPTIMAL
                    } else {
                        Lay::SHADER_READ_ONLY_OPTIMAL
                    };
                    self.bound_textures.insert(
                        map_key,
                        BoundTextureSlot {
                            image,
                            view,
                            buffer_view: vk::BufferView::null(),
                            sampler,
                            layout: tex_layout,
                            fast_hit: None,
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
                    direct_tex_transitions.push((resolved_h, aspect_all));
                }
                ResidentTexSource::FeedbackCopy {
                    handle,
                    surface_key,
                    vk_format,
                    aspect,
                    swizzle,
                    copy_extent,
                } => {
                    let resolved_h = (*handle)
                        .filter(|&h| self.resident_surfaces.get_by_handle(h).is_some())
                        .or_else(|| self.resident_surfaces.handle_for_key(surface_key))
                        .ok_or_else(finished_err)?;
                    let (
                        src_w,
                        src_h,
                        base_format,
                        sample_count,
                        aspect_all,
                        src_image_id,
                        src_producer_gen,
                    ) = {
                        let entry = self
                            .resident_surfaces
                            .get_by_handle(resolved_h)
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
                        let (cw, ch) =
                            copy_extent.map_or((entry.key.width, entry.key.height), |(w, h)| {
                                (
                                    w.min(entry.key.width).max(1),
                                    h.min(entry.key.height).max(1),
                                )
                            });
                        (
                            cw,
                            ch,
                            entry.base_format,
                            entry.key.sample_count.to_vk(),
                            a,
                            entry.image_id,
                            entry.producer_gen,
                        )
                    };
                    self.feedback_copy_seq = self.feedback_copy_seq.saturating_add(1);
                    let fb_seq = self.feedback_copy_seq;
                    let cache_key = (resolved_h, src_w, src_h);
                    let format_mismatch =
                        self.feedback_copy_cache.get(&cache_key).is_some_and(|c| {
                            c.fb.base_format != base_format || c.fb.sample_count != sample_count
                        });
                    if format_mismatch
                        && let Some(old) = self.feedback_copy_cache.remove(&cache_key)
                    {
                        transient.pooled_feedback_images.push(old.fb);
                    }
                    if !self.feedback_copy_cache.contains_key(&cache_key) {
                        const MAX_CACHED_FEEDBACK_COPIES: usize = 64;
                        if self.feedback_copy_cache.len() >= MAX_CACHED_FEEDBACK_COPIES
                            && let Some(victim_key) = self
                                .feedback_copy_cache
                                .iter()
                                .filter(|(_, v)| v.last_used != fb_seq)
                                .min_by_key(|(_, v)| v.last_used)
                                .map(|(k, _)| *k)
                            && let Some(evicted) = self.feedback_copy_cache.remove(&victim_key)
                        {
                            transient.pooled_feedback_images.push(evicted.fb);
                        }
                        let fb = if let Some(pos) = self.feedback_image_pool.iter().position(|p| {
                            p.width == src_w
                                && p.height == src_h
                                && p.mip_levels == 1
                                && p.array_layers == 1
                                && !p.cube_compatible
                                && p.base_format == base_format
                                && p.sample_count == sample_count
                        }) {
                            self.feedback_image_pool.swap_remove(pos)
                        } else {
                            let ctx = self.context.as_ref().ok_or_else(finished_err)?;
                            let compat = compatible_formats_for(base_format);
                            let (fb_img, fb_mem) = create_2d_image_mutable_with_formats(
                                ctx,
                                src_w,
                                src_h,
                                base_format,
                                compat,
                                sample_count,
                                vk::ImageUsageFlags::TRANSFER_DST
                                    .bitor(vk::ImageUsageFlags::TRANSFER_SRC)
                                    .bitor(vk::ImageUsageFlags::SAMPLED),
                            )?;
                            PooledFeedbackImage {
                                width: src_w,
                                height: src_h,
                                mip_levels: 1,
                                array_layers: 1,
                                cube_compatible: false,
                                base_format,
                                sample_count,
                                image: fb_img,
                                memory: fb_mem,
                                views: FxHashMap::default(),
                            }
                        };
                        self.feedback_copy_cache.insert(
                            cache_key,
                            CachedFeedbackImage {
                                fb,
                                source_image_id: 0,
                                source_producer_gen: u64::MAX,
                                current_layout: Lay::UNDEFINED,
                                last_used: fb_seq,
                            },
                        );
                    }
                    let ctx = self.context.as_ref().ok_or_else(finished_err)?;
                    let (_, dev) = dev_handles(ctx)?;
                    let cached = self
                        .feedback_copy_cache
                        .get_mut(&cache_key)
                        .ok_or_else(finished_err)?;
                    cached.last_used = fb_seq;
                    let fb_view = cached
                        .fb
                        .get_or_create_view(dev, (*vk_format, *aspect, *swizzle, rtex.view_type))?;
                    let fb_img = cached.fb.image;
                    let tex_layout = Lay::SHADER_READ_ONLY_OPTIMAL;
                    if cached.source_image_id != src_image_id
                        || cached.source_producer_gen != src_producer_gen
                    {
                        let old_fb_layout = cached.current_layout;
                        cached.source_image_id = src_image_id;
                        cached.source_producer_gen = src_producer_gen;
                        cached.current_layout = tex_layout;
                        self.perf.wk_fb_copies.fetch_add(1, Ordering::Relaxed);
                        feedback_copies.push((
                            resolved_h,
                            fb_img,
                            aspect_all,
                            src_w,
                            src_h,
                            old_fb_layout,
                            tex_layout,
                        ));
                    }
                    scratch.transient_bound_keys.push(map_key);
                    self.bound_textures.insert(
                        map_key,
                        BoundTextureSlot {
                            image: fb_img,
                            view: fb_view,
                            buffer_view: vk::BufferView::null(),
                            sampler,
                            layout: tex_layout,
                            fast_hit: None,
                        },
                    );
                }
                ResidentTexSource::MipChainAssemble {
                    mips,
                    mip_levels,
                    array_layers,
                    cube_compatible,
                    vk_format,
                    aspect,
                    swizzle,
                } => {
                    let (mc_img, mc_view) = self.prepare_mip_chain_assemble(
                        mips,
                        *mip_levels,
                        *array_layers,
                        *cube_compatible,
                        *vk_format,
                        *aspect,
                        *swizzle,
                        rtex.view_type,
                        transient,
                        &mut *mip_chain_copies,
                    )?;
                    scratch.transient_bound_keys.push(map_key);
                    self.bound_textures.insert(
                        map_key,
                        BoundTextureSlot {
                            image: mc_img,
                            view: mc_view,
                            buffer_view: vk::BufferView::null(),
                            sampler,
                            layout: Lay::SHADER_READ_ONLY_OPTIMAL,
                            fast_hit: None,
                        },
                    );
                }
            }
        }
        Vk3dPerfAtomics::add_ns_opt(&self.perf.wk_fb_ns, t_fb);

        let t_pipe = self.perf.start_timer();
        let (pipe, eff_vp, force_unorm_depth_bias) = if zero_draw {
            (None, vk_vp, false)
        } else {
            let mut render_w = u32::MAX;
            let mut render_h = u32::MAX;
            for rt in req.rts.iter().flatten() {
                render_w = render_w.min(rt.key.width);
                render_h = render_h.min(rt.key.height);
            }
            if let Some(z) = req.zeta {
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
            let mut target_formats_stack =
                [(MaxwellRtFormat::A8B8G8R8Unorm, false); MAX_COLOR_ATTACHMENTS];
            let mut target_formats_heap: Vec<(MaxwellRtFormat, bool)>;
            let target_formats: &[(MaxwellRtFormat, bool)] = if req.rts.is_empty() {
                let t0 = self.targets.first().ok_or_else(finished_err)?;
                target_formats_stack[0] = (t0.rt_format, t0.supports_blend);
                &target_formats_stack[..1]
            } else if req.rts.len() <= MAX_COLOR_ATTACHMENTS {
                for (slot, opt_rt) in target_formats_stack.iter_mut().zip(req.rts) {
                    *slot = if let Some(rt) = opt_rt {
                        let supports_blend = self.cached_rt_format_supports_blend(rt.rt_format)?;
                        (rt.rt_format, supports_blend)
                    } else {
                        (MaxwellRtFormat::A8B8G8R8Unorm, true)
                    };
                }
                target_formats_stack
                    .get(..req.rts.len())
                    .unwrap_or(&target_formats_stack)
            } else {
                target_formats_heap = Vec::with_capacity(req.rts.len());
                for opt_rt in req.rts {
                    if let Some(rt) = opt_rt {
                        let supports_blend = self.cached_rt_format_supports_blend(rt.rt_format)?;
                        target_formats_heap.push((rt.rt_format, supports_blend));
                    } else {
                        target_formats_heap.push((MaxwellRtFormat::A8B8G8R8Unorm, true));
                    }
                }
                &target_formats_heap
            };
            let (depth_format, emulated_d24) = if let Some(z) = req.zeta {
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
            let blend_len = req.extra_blend_states.len().saturating_add(1);
            let mut blend_stack = [req.desc.blend_state; MAX_COLOR_ATTACHMENTS];
            let mut blend_heap: Vec<BlendState>;
            let blend_states: &[BlendState] = if blend_len <= MAX_COLOR_ATTACHMENTS {
                for (slot, state) in blend_stack.iter_mut().skip(1).zip(req.extra_blend_states) {
                    *slot = *state;
                }
                blend_stack.get(..blend_len).unwrap_or(&blend_stack)
            } else {
                blend_heap = Vec::with_capacity(blend_len);
                blend_heap.push(req.desc.blend_state);
                blend_heap.extend_from_slice(req.extra_blend_states);
                &blend_heap
            };
            let p = self.get_or_compile_pipeline_for_formats(
                target_formats,
                depth_format,
                emulated_d24,
                req.desc.vs_bytecode,
                req.vs_digest,
                req.tessellation,
                req.desc.gs_bytecode,
                req.desc.fs_bytecode,
                req.fs_digest,
                req.desc.topology,
                req.desc.vertex_layout,
                req.desc.depth_state,
                req.desc.stencil_state,
                blend_states,
                &req.desc.rasterizer_state,
                req.xfb_config.as_ref(),
            )?;
            let eff_vp = effective_vk_viewport_for_depth_clamp(
                vk_vp,
                emulated_d24,
                req.desc.rasterizer_state.depth_clamp_enable,
            );
            let force_unorm =
                emulated_d24 && req.desc.rasterizer_state.depth_bias_mode == DepthBiasMode::Enabled;
            (Some(p), eff_vp, force_unorm)
        };
        Vk3dPerfAtomics::add_ns_opt(&self.perf.wk_pipe_ns, t_pipe);

        if let Some(ref p) = pipe
            && p.uses_bindless_heap()
        {
            self.sync_bindless_heap(req.heap.as_ref())?;
        }
        let rsi_handles = &mut scratch.rsi_handles;
        let rsi_upload_bufs = &mut scratch.rsi_upload_bufs;
        let resident_storage_views = &mut scratch.resident_storage_views;
        for rsi in req.resident_storage_images {
            let h_opt = self.ensure_resident_storage_image_entry(
                rsi.handle,
                &rsi.key,
                rsi.vk_format,
                rsi.packing_meta.clone(),
                rsi.initial_pixels.is_some(),
                protected_handles,
            )?;
            let h = h_opt.ok_or_else(finished_err)?;
            rsi_handles.push(h);
            if let Some(ref pixels) = rsi.initial_pixels {
                let ctx = self.context.as_ref().ok_or_else(finished_err)?;
                let len = u64::try_from(pixels.len())
                    .map_err(|_| E::RecorderStateViolation("storage_image_size_overflow"))?;
                let buf = VkBufferEntry::create(
                    ctx,
                    len.max(4),
                    BufUse::TRANSFER_SRC,
                    host_flags,
                    false,
                )?;
                if !pixels.is_empty() {
                    buf.write_host(ctx, pixels)?;
                }
                let vk_buf = buf.buffer;
                transient.owned_buffers.push(buf);
                rsi_upload_bufs.push((
                    h,
                    vk_buf,
                    rsi.key.width,
                    rsi.key.height,
                    rsi.key.depth.max(1),
                    rsi.key.array_layers.max(1),
                ));
            }
            let ctx = self.context.as_ref().ok_or_else(finished_err)?;
            let (_, dev) = dev_handles(ctx)?;
            let view_type = match rsi.target {
                viberden_shader::TexTarget::ColorArray2D => vk::ImageViewType::TYPE_2D_ARRAY,
                _ => vk::ImageViewType::TYPE_2D,
            };
            let entry = self
                .resident_surfaces
                .get_mut_by_handle(h)
                .ok_or_else(finished_err)?;
            let view = entry.get_or_create_view(
                dev,
                (
                    rsi.vk_format,
                    vk::ImageAspectFlags::COLOR,
                    IDENTITY_SWIZZLE,
                    view_type,
                ),
            )?;
            resident_storage_views.push((rsi.stage, rsi.descriptor_binding, view));
        }

        let t_desc = self.perf.start_timer();
        let (desc_set, ubo_gpu_copies) = if let Some(ref p) = pipe {
            let max_ubo_range = self.device_limits.max_uniform_buffer_range;
            let ubo_offset_align = self.device_limits.effective_ubo_offset_align();
            let min_ssbo_align = u64::from(self.device_limits.effective_ssbo_offset_align());
            let reusable_pool = self.reusable_desc_pool;
            let ctx = self.context.as_ref().ok_or_else(finished_err)?;
            let (_, dev) = dev_handles(ctx)?;
            let ring = ensure_upload_ring(&mut self.upload_ring, ctx)?;
            let t_vb = self.perf.start_timer();
            let mut vb_ib_bytes = 0u64;
            if !req.desc.vertex_layout.attributes.is_empty() {
                for stream in &req.desc.vertex_layout.streams {
                    if let Some(&(_, cid, off, sz)) = req
                        .resident_vbs
                        .iter()
                        .find(|&&(b, ..)| b == stream.binding)
                        && let Some((buf, b_off, b_sz)) =
                            self.resident_ssbos.resident_geom_buffer(cid, off, sz)
                    {
                        if cid & (1u64 << 62) == 0 {
                            self.gfx_read_ssbo_as_geom = true;
                        }
                        scratch.vbs.push((stream.binding, buf, b_off, b_sz));
                        continue;
                    }
                    let bytes = find_vertex_buffer_bytes(req.desc.vertex_buffers, stream.binding)
                        .filter(|b| !b.is_empty())
                        .unwrap_or(&DUMMY_ZERO_VERTEX_INDEX_BYTES);
                    vb_ib_bytes = vb_ib_bytes.saturating_add(bytes.len() as u64);
                    let (buf, offset) = alloc_transient_buffer(
                        ctx,
                        ring,
                        bytes,
                        VERTEX_INDEX_RING_ALIGN,
                        BufUse::VERTEX_BUFFER,
                        host_flags,
                        transient,
                    )?;
                    let size_bytes = u64::try_from(bytes.len()).map_err(|_| {
                        E::RecorderStateViolation("invalid_maxwell_vertex_buffer_size")
                    })?;
                    scratch.vbs.push((stream.binding, buf, offset, size_bytes));
                }
            }
            if let Some((cid, off, sz)) = req.resident_ib
                && let Some((buf, b_off, _)) =
                    self.resident_ssbos.resident_geom_buffer(cid, off, sz)
            {
                transient.ib = Some((buf, b_off));
            } else if let Some(ib_bytes) = prepared_ib {
                vb_ib_bytes = vb_ib_bytes.saturating_add(ib_bytes.len() as u64);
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
            Vk3dPerfAtomics::add_ns_opt(&self.perf.wk_vb_ns, t_vb);
            self.perf
                .wk_vb_bytes
                .fetch_add(vb_ib_bytes, Ordering::Relaxed);
            let has_res_ubos = self.resident_ssbos.has_resident_ubos();
            if has_res_ubos {
                self.gfx_read_ssbo_as_geom = true;
            }
            let mut ubo_gpu_copies_local: Vec<(vk::Buffer, u64, vk::Buffer, u64)> = Vec::new();
            let ps = prepare_descriptors(
                ctx,
                dev,
                p,
                req.desc.cbufs,
                req.cbuf_ids,
                req.ssbos,
                req.shared_ssbos,
                req.storage_images,
                resident_storage_views,
                &self.bound_textures,
                max_ubo_range,
                ubo_offset_align,
                min_ssbo_align,
                ring,
                reusable_pool,
                transient,
                &mut self.resident_ssbos,
                Some(&mut self.uniform_keep_cache),
                Some(&mut self.desc_set_cache),
                Some(&mut self.last_desc_set),
                Some(&self.perf),
                Some(&mut ubo_gpu_copies_local),
            )?;
            self.resident_ssbos.clear_resident_ubos();
            if !req.xfb_buffers.is_empty() {
                if !self.device_limits.transform_feedback {
                    return Err(E::UnsupportedDeviceFeature("VK_EXT_transform_feedback"));
                }
                transient.xfb = allocate_transient_xfb(ctx, req.xfb_buffers)?;
            }
            (ps, ubo_gpu_copies_local)
        } else {
            self.resident_ssbos.clear_resident_ubos();
            (None, Vec::new())
        };
        Vk3dPerfAtomics::add_ns_opt(&self.perf.wk_desc_ns, t_desc);

        let t_rec = self.perf.start_timer();
        let cb = self.acquire_batched_command_buffer()?;
        let (dev, depth_bias_ctrl, tfb_dev) = {
            let ctx = self.context.as_ref().ok_or_else(finished_err)?;
            let (h, dev) = dev_handles(ctx)?;
            (
                dev.clone(),
                h.depth_bias_control.clone(),
                h.transform_feedback.clone(),
            )
        };
        self.flush_pending_cp_barriers_all(&dev, cb);
        {
            let any_direct_tex_barrier = direct_tex_transitions.iter().any(|&(h, _)| {
                self.resident_surfaces
                    .get_by_handle(h)
                    .is_some_and(|entry| {
                        let target_layout = if self.use_general_resident_layout {
                            Lay::GENERAL
                        } else if entry.key.is_depth_stencil {
                            Lay::DEPTH_STENCIL_READ_ONLY_OPTIMAL
                        } else {
                            Lay::SHADER_READ_ONLY_OPTIMAL
                        };
                        entry.current_layout != target_layout
                    })
            });
            let needs_outside_pass = !ssbo_patch_copies.is_empty()
                || !ubo_gpu_copies.is_empty()
                || rt_upload_bufs.iter().any(Option::is_some)
                || zeta_upload_bufs.is_some()
                || !rsi_upload_bufs.is_empty()
                || !req.resident_storage_images.is_empty()
                || !tex_uploads.is_empty()
                || !feedback_copies.is_empty()
                || !mip_chain_copies.is_empty()
                || any_direct_tex_barrier
                || !transient.storage_images.is_empty();
            if needs_outside_pass {
                self.end_active_render_pass(&dev, cb);
            }

            // 0. Apply incremental GPU-timeline SSBO buffer patches before any draw reads them.
            if !ssbo_patch_copies.is_empty() {
                Self::record_ssbo_patch_copies(&dev, cb, ssbo_patch_copies);
                *ssbo_patches_recorded = true;
            }
            if !ubo_gpu_copies.is_empty() {
                for &(src_buf, src_off, dst_buf, size) in &ubo_gpu_copies {
                    let region = [vk::BufferCopy {
                        src_offset: src_off,
                        dst_offset: 0,
                        size,
                    }];
                    // SAFETY: `src_buf` and `dst_buf` are live and ranges are bounds-checked.
                    unsafe { dev.cmd_copy_buffer(cb, src_buf, dst_buf, &region) };
                }
                let ubo_bars: Vec<vk::BufferMemoryBarrier<'_>> = ubo_gpu_copies
                    .iter()
                    .map(|&(_, _, dst_buf, size)| {
                        vk::BufferMemoryBarrier::default()
                            .src_access_mask(Acc::TRANSFER_WRITE)
                            .dst_access_mask(Acc::UNIFORM_READ)
                            .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                            .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                            .buffer(dst_buf)
                            .offset(0)
                            .size(size)
                    })
                    .collect();
                // SAFETY: `cb` is recording outside any render pass; publishes UBO copies to 3D shaders.
                unsafe {
                    dev.cmd_pipeline_barrier(
                        cb,
                        Stg::TRANSFER,
                        Stg::VERTEX_SHADER.bitor(Stg::FRAGMENT_SHADER),
                        vk::DependencyFlags::empty(),
                        &[],
                        &ubo_bars,
                        &[],
                    );
                }
            }

            // 1. Upload initial RT & ZETA pixels for misses.
            for &(h, buf, w, h_px) in rt_upload_bufs.iter().flatten() {
                let entry = self
                    .resident_surfaces
                    .get_mut_by_handle(h)
                    .ok_or_else(finished_err)?;
                cmd_resident_surface_barrier(
                    &dev,
                    cb,
                    entry.image,
                    vk::ImageAspectFlags::COLOR,
                    entry.current_layout,
                    Lay::TRANSFER_DST_OPTIMAL,
                );
                let copy = [vk::BufferImageCopy::default()
                    .image_subresource(COLOR_LAYERS)
                    .image_extent(vk::Extent3D {
                        width: w,
                        height: h_px,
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
            if let Some((h, d_buf, s_buf, w, h_px)) = zeta_upload_bufs {
                let entry = self
                    .resident_surfaces
                    .get_mut_by_handle(h)
                    .ok_or_else(finished_err)?;
                let aspect = if entry.base_format == vk::Format::D32_SFLOAT {
                    vk::ImageAspectFlags::DEPTH
                } else {
                    vk::ImageAspectFlags::DEPTH.bitor(vk::ImageAspectFlags::STENCIL)
                };
                cmd_resident_surface_barrier(
                    &dev,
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
                            height: h_px,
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
                            height: h_px,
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

            // 1b. Upload initial resident storage image pixels for misses and transition to GENERAL.
            for &(h, buf, w, h_px, d, layers) in rsi_upload_bufs.iter() {
                let entry = self
                    .resident_surfaces
                    .get_mut_by_handle(h)
                    .ok_or_else(finished_err)?;
                cmd_resident_surface_barrier_layers(
                    &dev,
                    cb,
                    entry.image,
                    vk::ImageAspectFlags::COLOR,
                    layers,
                    entry.current_layout,
                    Lay::TRANSFER_DST_OPTIMAL,
                );
                let copy = [vk::BufferImageCopy::default()
                    .image_subresource(vk::ImageSubresourceLayers {
                        aspect_mask: vk::ImageAspectFlags::COLOR,
                        mip_level: 0,
                        base_array_layer: 0,
                        layer_count: layers,
                    })
                    .image_extent(vk::Extent3D {
                        width: w,
                        height: h_px,
                        depth: d,
                    })];
                // SAFETY: `buf` holds all layer bytes and `entry.image` is `TRANSFER_DST_OPTIMAL`.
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
            for &h in rsi_handles.iter() {
                let entry = self
                    .resident_surfaces
                    .get_mut_by_handle(h)
                    .ok_or_else(finished_err)?;
                cmd_resident_surface_barrier_layers(
                    &dev,
                    cb,
                    entry.image,
                    vk::ImageAspectFlags::COLOR,
                    entry.key.array_layers.max(1),
                    entry.current_layout,
                    Lay::GENERAL,
                );
                entry.current_layout = Lay::GENERAL;
                self.gfx_wrote_general_surface = true;
            }

            // 2. Upload normal textures.
            if !tex_uploads.is_empty() {
                let ctx = self.context.as_ref().ok_or_else(finished_err)?;
                Self::record_fused_tex_uploads(
                    &mut self.astc_gpu,
                    ctx,
                    &dev,
                    cb,
                    tex_uploads,
                    transient,
                )?;
                *tex_uploads_recorded = true;
            }

            // 3. Feedback copies (GPU-to-GPU vkCmdCopyImage) and direct RT-as-texture transitions.
            for &(h, fb_img, aspect_all, w, h_px, old_fb_layout, target_layout) in
                feedback_copies.iter()
            {
                let (src_img, src_layout) = {
                    let entry = self
                        .resident_surfaces
                        .get_mut_by_handle(h)
                        .ok_or_else(finished_err)?;
                    if self.use_general_resident_layout && entry.current_layout == Lay::GENERAL {
                        (entry.image, Lay::GENERAL)
                    } else {
                        let dst_src_layout = if self.use_general_resident_layout {
                            Lay::GENERAL
                        } else {
                            Lay::TRANSFER_SRC_OPTIMAL
                        };
                        cmd_resident_surface_barrier(
                            &dev,
                            cb,
                            entry.image,
                            aspect_all,
                            entry.current_layout,
                            dst_src_layout,
                        );
                        entry.current_layout = dst_src_layout;
                        (entry.image, dst_src_layout)
                    }
                };
                cmd_resident_surface_barrier(
                    &dev,
                    cb,
                    fb_img,
                    aspect_all,
                    old_fb_layout,
                    Lay::TRANSFER_DST_OPTIMAL,
                );
                let sub = vk::ImageSubresourceLayers {
                    aspect_mask: aspect_all,
                    mip_level: 0,
                    base_array_layer: 0,
                    layer_count: 1,
                };
                let region = [vk::ImageCopy::default()
                    .src_subresource(sub)
                    .dst_subresource(sub)
                    .extent(vk::Extent3D {
                        width: w,
                        height: h_px,
                        depth: 1,
                    })];
                // SAFETY: `src_img` is `src_layout` (`GENERAL` or `TRANSFER_SRC_OPTIMAL`), `fb_img` is `TRANSFER_DST_OPTIMAL`, matching format/extent.
                unsafe {
                    dev.cmd_copy_image(
                        cb,
                        src_img,
                        src_layout,
                        fb_img,
                        Lay::TRANSFER_DST_OPTIMAL,
                        &region,
                    );
                }
                cmd_resident_surface_barrier(
                    &dev,
                    cb,
                    fb_img,
                    aspect_all,
                    Lay::TRANSFER_DST_OPTIMAL,
                    target_layout,
                );
            }
            for (
                src_key,
                dst_img,
                aspect_all,
                dst_layer,
                dst_mip,
                w,
                h,
                old_dst_layout,
                target_layout,
            ) in mip_chain_copies.iter()
            {
                let (src_image, src_layout) = {
                    let entry = self
                        .resident_surfaces
                        .get_mut(src_key)
                        .ok_or_else(finished_err)?;
                    if entry.current_layout == Lay::GENERAL {
                        // `vkCmdCopyImage` accepts `GENERAL` directly (`flush_pending_cp_barriers_all`
                        // already synchronized prior compute/graphics writes to `TRANSFER_READ`),
                        // avoiding per-face `TRANSFER_SRC_OPTIMAL <-> GENERAL` stalls next frame.
                        self.general_transfer_read_pending = true;
                        (entry.image, Lay::GENERAL)
                    } else {
                        cmd_resident_surface_barrier(
                            &dev,
                            cb,
                            entry.image,
                            *aspect_all,
                            entry.current_layout,
                            Lay::TRANSFER_SRC_OPTIMAL,
                        );
                        entry.current_layout = Lay::TRANSFER_SRC_OPTIMAL;
                        (entry.image, Lay::TRANSFER_SRC_OPTIMAL)
                    }
                };
                cmd_resident_surface_barrier_mip(
                    &dev,
                    cb,
                    *dst_img,
                    *aspect_all,
                    *dst_mip,
                    *dst_layer,
                    *old_dst_layout,
                    Lay::TRANSFER_DST_OPTIMAL,
                );
                let src_sub = vk::ImageSubresourceLayers {
                    aspect_mask: *aspect_all,
                    mip_level: 0,
                    base_array_layer: 0,
                    layer_count: 1,
                };
                let dst_sub = vk::ImageSubresourceLayers {
                    aspect_mask: *aspect_all,
                    mip_level: *dst_mip,
                    base_array_layer: *dst_layer,
                    layer_count: 1,
                };
                let region = [vk::ImageCopy::default()
                    .src_subresource(src_sub)
                    .dst_subresource(dst_sub)
                    .extent(vk::Extent3D {
                        width: *w,
                        height: *h,
                        depth: 1,
                    })];
                // SAFETY: `src_image` (mip 0) is in `src_layout` (`GENERAL` or `TRANSFER_SRC_OPTIMAL`),
                // `dst_img` (`dst_layer`, `dst_mip`) is `TRANSFER_DST_OPTIMAL`, matching format and extent.
                unsafe {
                    dev.cmd_copy_image(
                        cb,
                        src_image,
                        src_layout,
                        *dst_img,
                        Lay::TRANSFER_DST_OPTIMAL,
                        &region,
                    );
                }
                cmd_resident_surface_barrier_mip(
                    &dev,
                    cb,
                    *dst_img,
                    *aspect_all,
                    *dst_mip,
                    *dst_layer,
                    Lay::TRANSFER_DST_OPTIMAL,
                    *target_layout,
                );
            }
            for &(h, aspect_all) in direct_tex_transitions.iter() {
                let entry = self
                    .resident_surfaces
                    .get_mut_by_handle(h)
                    .ok_or_else(finished_err)?;
                let target_layout = if self.use_general_resident_layout {
                    Lay::GENERAL
                } else if entry.key.is_depth_stencil {
                    Lay::DEPTH_STENCIL_READ_ONLY_OPTIMAL
                } else {
                    Lay::SHADER_READ_ONLY_OPTIMAL
                };
                if entry.current_layout != target_layout {
                    cmd_resident_surface_barrier_layers(
                        &dev,
                        cb,
                        entry.image,
                        aspect_all,
                        entry.key.array_layers.max(1),
                        entry.current_layout,
                        target_layout,
                    );
                    entry.current_layout = target_layout;
                }
            }
            if !transient.storage_images.is_empty() {
                record_storage_images_upload(&dev, cb, &transient.storage_images);
            }

            // 4. Coalesce consecutive draws sharing identical dynamic rendering attachments and
            // execute draw pass without redundant vkCmdEndRendering / vkCmdBeginRendering or
            // intra-pass RT/ZETA barriers.
            if let Some(ref p) = pipe {
                let rasterizer_discard = req.desc.rasterizer_state.rasterizer_discard_enable;
                let zeta_writes_pass = req.desc.depth_state.write_enable
                    || (req.desc.stencil_state.enable
                        && ((req.desc.stencil_state.front.write_mask & 0xFF) != 0
                            || (req.desc.stencil_state.back.write_mask & 0xFF) != 0));
                let fast_pass_key = if !req.rts.is_empty()
                    && req.rts.len() <= MAX_COLOR_ATTACHMENTS
                    && (req.rts.iter().any(Option::is_some) || req.zeta.is_some())
                {
                    let mut rts_arr = [None; MAX_COLOR_ATTACHMENTS];
                    let mut ok = true;
                    for (slot, (i, opt_rt)) in rts_arr.iter_mut().zip(req.rts.iter().enumerate()) {
                        if let Some(rt) = opt_rt {
                            if let Some(h) = rt_handles.get(i).copied().flatten() {
                                *slot = Some((h, rt.vk_format));
                            } else {
                                ok = false;
                                break;
                            }
                        }
                    }
                    ok.then(|| ActivePassFastKey {
                        rt_count: u8::try_from(req.rts.len()).unwrap_or(0),
                        rts: rts_arr,
                        zeta: zeta_handle.map(|h| (h, zeta_writes_pass)),
                        rasterizer_discard,
                    })
                } else {
                    None
                };
                let fast_reuse_hit = if let Some(fk) = fast_pass_key
                    && self.active_render_pass.is_some()
                    && self.active_pass_fast == Some(fk)
                {
                    let rt_layout = if self.use_general_resident_layout {
                        Lay::GENERAL
                    } else {
                        Lay::COLOR_ATTACHMENT_OPTIMAL
                    };
                    let rts_ready =
                        fk.rts
                            .iter()
                            .take(usize::from(fk.rt_count))
                            .all(|slot| match slot {
                                None => true,
                                Some((h, _)) => self
                                    .resident_surfaces
                                    .get_by_handle(*h)
                                    .is_some_and(|e| e.current_layout == rt_layout),
                            });
                    let zeta_ready = match fk.zeta {
                        Some((zh, zw)) => {
                            let z_layout = if self.use_general_resident_layout {
                                Lay::GENERAL
                            } else if !zw {
                                Lay::DEPTH_STENCIL_READ_ONLY_OPTIMAL
                            } else {
                                Lay::DEPTH_STENCIL_ATTACHMENT_OPTIMAL
                            };
                            self.resident_surfaces
                                .get_by_handle(zh)
                                .is_some_and(|e| e.current_layout == z_layout)
                        }
                        None => self
                            .depth_target
                            .as_ref()
                            .is_some_and(|d| d.layout == Lay::DEPTH_STENCIL_ATTACHMENT_OPTIMAL),
                    };
                    rts_ready && zeta_ready
                } else {
                    false
                };
                if fast_reuse_hit {
                    self.gpu_prof_pass_reuses = self.gpu_prof_pass_reuses.saturating_add(1);
                } else {
                    let mut color_atts =
                        [vk::RenderingAttachmentInfo::default(); MAX_COLOR_ATTACHMENTS];
                    let mut color_view_keys =
                        [(vk::ImageView::null(), vk::ImageLayout::UNDEFINED, false);
                            MAX_COLOR_ATTACHMENTS];
                    let mut color_att_count = 0usize;
                    let mut render_w = u32::MAX;
                    let mut render_h = u32::MAX;
                    let mut all_layouts_ready = true;
                    for (i, opt_rt) in req.rts.iter().enumerate() {
                        let Some(rt) = opt_rt else {
                            if let (Some(view_key), Some(att)) = (
                                color_view_keys.get_mut(color_att_count),
                                color_atts.get_mut(color_att_count),
                            ) {
                                *view_key =
                                    (vk::ImageView::null(), vk::ImageLayout::UNDEFINED, false);
                                *att = vk::RenderingAttachmentInfo::default()
                                    .image_view(vk::ImageView::null());
                                color_att_count = color_att_count.saturating_add(1);
                            }
                            continue;
                        };
                        render_w = render_w.min(rt.key.width);
                        render_h = render_h.min(rt.key.height);
                        let h = rt_handles
                            .get(i)
                            .copied()
                            .flatten()
                            .ok_or_else(finished_err)?;
                        let entry = self
                            .resident_surfaces
                            .get_mut_by_handle(h)
                            .ok_or_else(finished_err)?;
                        let view = entry.get_or_create_view(
                            &dev,
                            (
                                rt.vk_format,
                                vk::ImageAspectFlags::COLOR,
                                IDENTITY_SWIZZLE,
                                vk::ImageViewType::TYPE_2D,
                            ),
                        )?;
                        let rt_layout = if self.use_general_resident_layout {
                            Lay::GENERAL
                        } else {
                            Lay::COLOR_ATTACHMENT_OPTIMAL
                        };
                        if entry.current_layout != rt_layout {
                            all_layouts_ready = false;
                        }
                        if let (Some(view_key), Some(att)) = (
                            color_view_keys.get_mut(color_att_count),
                            color_atts.get_mut(color_att_count),
                        ) {
                            *view_key = (view, rt_layout, true);
                            *att = vk::RenderingAttachmentInfo::default()
                                .image_view(view)
                                .image_layout(rt_layout)
                                .load_op(vk::AttachmentLoadOp::LOAD)
                                .store_op(vk::AttachmentStoreOp::STORE);
                            color_att_count = color_att_count.saturating_add(1);
                        }
                    }

                    if req.rts.is_empty() {
                        // A depth-only draw: the pipeline still declares one color target, so bind the
                        // session's own, which the draw masks out.
                        let t = self.targets.first().ok_or_else(finished_err)?;
                        if t.layout != Lay::COLOR_ATTACHMENT_OPTIMAL {
                            all_layouts_ready = false;
                        }
                        color_view_keys[0] = (t.view, Lay::COLOR_ATTACHMENT_OPTIMAL, false);
                        color_atts[0] = vk::RenderingAttachmentInfo::default()
                            .image_view(t.view)
                            .image_layout(Lay::COLOR_ATTACHMENT_OPTIMAL)
                            .load_op(vk::AttachmentLoadOp::DONT_CARE)
                            .store_op(vk::AttachmentStoreOp::DONT_CARE);
                        color_att_count = 1;
                    }

                    let mut zeta_barrier_info: Option<(vk::ImageAspectFlags, bool, Lay)> = None;
                    let (depth_att_storage, stencil_att_storage, depth_view_key, stencil_view_key) =
                        if let Some(z) = req.zeta {
                            render_w = render_w.min(z.key.width);
                            render_h = render_h.min(z.key.height);
                            let h = zeta_handle.ok_or_else(finished_err)?;
                            let entry = self
                                .resident_surfaces
                                .get_mut_by_handle(h)
                                .ok_or_else(finished_err)?;
                            let aspect = if entry.base_format == vk::Format::D32_SFLOAT {
                                vk::ImageAspectFlags::DEPTH
                            } else {
                                vk::ImageAspectFlags::DEPTH.bitor(vk::ImageAspectFlags::STENCIL)
                            };
                            let view = entry.get_or_create_view(
                                &dev,
                                (
                                    entry.base_format,
                                    aspect,
                                    IDENTITY_SWIZZLE,
                                    vk::ImageViewType::TYPE_2D,
                                ),
                            )?;
                            let zeta_writes = req.desc.depth_state.write_enable
                                || (req.desc.stencil_state.enable
                                    && ((req.desc.stencil_state.front.write_mask & 0xFF) != 0
                                        || (req.desc.stencil_state.back.write_mask & 0xFF) != 0));
                            let zeta_read_only = !zeta_writes;
                            let zeta_layout = if self.use_general_resident_layout {
                                Lay::GENERAL
                            } else if zeta_read_only {
                                Lay::DEPTH_STENCIL_READ_ONLY_OPTIMAL
                            } else {
                                Lay::DEPTH_STENCIL_ATTACHMENT_OPTIMAL
                            };
                            let zeta_store_op = if zeta_read_only {
                                vk::AttachmentStoreOp::NONE
                            } else {
                                vk::AttachmentStoreOp::STORE
                            };
                            if entry.current_layout != zeta_layout {
                                all_layouts_ready = false;
                            }
                            zeta_barrier_info = Some((aspect, zeta_read_only, zeta_layout));
                            let d_att = Some(
                                vk::RenderingAttachmentInfo::default()
                                    .image_view(view)
                                    .image_layout(zeta_layout)
                                    .load_op(vk::AttachmentLoadOp::LOAD)
                                    .store_op(zeta_store_op),
                            );
                            let s_att = if aspect.contains(vk::ImageAspectFlags::STENCIL) {
                                Some(
                                    vk::RenderingAttachmentInfo::default()
                                        .image_view(view)
                                        .image_layout(zeta_layout)
                                        .load_op(vk::AttachmentLoadOp::LOAD)
                                        .store_op(zeta_store_op),
                                )
                            } else {
                                None
                            };
                            let d_key = Some((view, zeta_layout, !zeta_read_only));
                            let s_key = if aspect.contains(vk::ImageAspectFlags::STENCIL) {
                                Some((view, zeta_layout, !zeta_read_only))
                            } else {
                                None
                            };
                            (d_att, s_att, d_key, s_key)
                        } else {
                            let d = self.depth_target.as_ref().ok_or_else(finished_err)?;
                            if d.layout != Lay::DEPTH_STENCIL_ATTACHMENT_OPTIMAL {
                                all_layouts_ready = false;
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
                            let key = Some((d.view, Lay::DEPTH_STENCIL_ATTACHMENT_OPTIMAL, false));
                            (d_att, s_att, key, key)
                        };

                    if render_w == u32::MAX || render_h == u32::MAX {
                        let (fw, fh) = req.fallback_render_extent;
                        render_w = fw.max(1);
                        render_h = fh.max(1);
                    }
                    let area = vk::Rect2D::default().extent(vk::Extent2D {
                        width: render_w,
                        height: render_h,
                    });
                    let rasterizer_discard = req.desc.rasterizer_state.rasterizer_discard_enable;
                    let desired_pass_key = ActiveRenderPassKey {
                        render_area: area,
                        rasterizer_discard,
                        color_views: if rasterizer_discard {
                            [(vk::ImageView::null(), vk::ImageLayout::UNDEFINED, false);
                                MAX_COLOR_ATTACHMENTS]
                        } else {
                            color_view_keys
                        },
                        color_view_count: if rasterizer_discard {
                            0
                        } else {
                            color_att_count
                        },
                        depth_view: if rasterizer_discard {
                            None
                        } else {
                            depth_view_key
                        },
                        stencil_view: if rasterizer_discard {
                            None
                        } else {
                            stencil_view_key
                        },
                    };
                    let reuse_pass = self.active_render_pass.as_ref() == Some(&desired_pass_key)
                        && all_layouts_ready;
                    if reuse_pass {
                        self.active_pass_fast = fast_pass_key;
                        self.gpu_prof_pass_reuses = self.gpu_prof_pass_reuses.saturating_add(1);
                    } else {
                        self.end_active_render_pass(&dev, cb);
                        let rt_layout = if self.use_general_resident_layout {
                            Lay::GENERAL
                        } else {
                            Lay::COLOR_ATTACHMENT_OPTIMAL
                        };
                        for &h in rt_handles.iter().flatten() {
                            let entry = self
                                .resident_surfaces
                                .get_mut_by_handle(h)
                                .ok_or_else(finished_err)?;
                            if !self.use_general_resident_layout
                                || entry.current_layout != rt_layout
                            {
                                cmd_resident_surface_barrier(
                                    &dev,
                                    cb,
                                    entry.image,
                                    vk::ImageAspectFlags::COLOR,
                                    entry.current_layout,
                                    rt_layout,
                                );
                                entry.current_layout = rt_layout;
                            }
                        }
                        if req.rts.is_empty() {
                            let t = self.targets.first_mut().ok_or_else(finished_err)?;
                            if t.layout != Lay::COLOR_ATTACHMENT_OPTIMAL {
                                cmd_image_barrier(
                                    &dev,
                                    cb,
                                    t.image,
                                    t.layout,
                                    Lay::COLOR_ATTACHMENT_OPTIMAL,
                                )?;
                                t.layout = Lay::COLOR_ATTACHMENT_OPTIMAL;
                            }
                        }
                        if let Some(h) = zeta_handle {
                            if let Some((aspect, zeta_read_only, zeta_layout)) = zeta_barrier_info {
                                let entry = self
                                    .resident_surfaces
                                    .get_mut_by_handle(h)
                                    .ok_or_else(finished_err)?;
                                if (!self.use_general_resident_layout && !zeta_read_only)
                                    || entry.current_layout != zeta_layout
                                {
                                    cmd_resident_surface_barrier(
                                        &dev,
                                        cb,
                                        entry.image,
                                        aspect,
                                        entry.current_layout,
                                        zeta_layout,
                                    );
                                    entry.current_layout = zeta_layout;
                                }
                            }
                        } else {
                            let d = self.depth_target.as_mut().ok_or_else(finished_err)?;
                            if d.layout != Lay::DEPTH_STENCIL_ATTACHMENT_OPTIMAL {
                                cmd_depth_barrier_to_attachment(&dev, cb, d.image, d.layout);
                                d.layout = Lay::DEPTH_STENCIL_ATTACHMENT_OPTIMAL;
                            }
                        }
                        let info = if rasterizer_discard {
                            vk::RenderingInfo::default()
                                .render_area(area)
                                .layer_count(1)
                        } else {
                            let mut ri = vk::RenderingInfo::default()
                                .render_area(area)
                                .layer_count(1)
                                .color_attachments(
                                    color_atts.get(..color_att_count).unwrap_or(&color_atts),
                                );
                            if let Some(ref d_att) = depth_att_storage {
                                ri = ri.depth_attachment(d_att);
                            }
                            if let Some(ref s_att) = stencil_att_storage {
                                ri = ri.stencil_attachment(s_att);
                            }
                            ri
                        };
                        // SAFETY: `dev` has `dynamicRendering` enabled and all attachment views are in attachment-optimal layout.
                        unsafe { dev.cmd_begin_rendering(cb, &info) };
                        self.active_render_pass = Some(desired_pass_key);
                        self.active_pass_fast = fast_pass_key;
                        self.gpu_prof_pass_begins = self.gpu_prof_pass_begins.saturating_add(1);
                    }
                }

                if self.bound_graphics_pipeline != p.pipeline {
                    // SAFETY: `cb` is inside dynamic rendering and `p.pipeline` belongs to `dev`.
                    unsafe {
                        dev.cmd_bind_pipeline(cb, vk::PipelineBindPoint::GRAPHICS, p.pipeline);
                    }
                    self.bound_graphics_pipeline = p.pipeline;
                    transient.retained_pipelines.push(Arc::clone(p));
                }
                let vp_bits = [
                    eff_vp.x.to_bits(),
                    eff_vp.y.to_bits(),
                    eff_vp.width.to_bits(),
                    eff_vp.height.to_bits(),
                    eff_vp.min_depth.to_bits(),
                    eff_vp.max_depth.to_bits(),
                ];
                if self.bound_viewport != Some(vp_bits) {
                    // SAFETY: `cb` is recording and pipeline enables `DynamicState::VIEWPORT`.
                    unsafe { dev.cmd_set_viewport(cb, 0, &[eff_vp]) };
                    self.bound_viewport = Some(vp_bits);
                }
                if self.bound_scissor != Some(vk_sc) {
                    // SAFETY: `cb` is recording and pipeline enables `DynamicState::SCISSOR`.
                    unsafe { dev.cmd_set_scissor(cb, 0, &[vk_sc]) };
                    self.bound_scissor = Some(vk_sc);
                }
                let bc_bits = [
                    self.blend_constants[0].to_bits(),
                    self.blend_constants[1].to_bits(),
                    self.blend_constants[2].to_bits(),
                    self.blend_constants[3].to_bits(),
                ];
                if self.bound_blend_constants != Some(bc_bits) {
                    // SAFETY: `cb` is recording and pipeline enables `DynamicState::BLEND_CONSTANTS`.
                    unsafe { dev.cmd_set_blend_constants(cb, &self.blend_constants) };
                    self.bound_blend_constants = Some(bc_bits);
                }
                let db_state = (
                    [
                        depth_bias.0.to_bits(),
                        depth_bias.1.to_bits(),
                        depth_bias.2.to_bits(),
                    ],
                    force_unorm_depth_bias,
                );
                if self.bound_depth_bias != Some(db_state) {
                    cmd_set_depth_bias_with_repr(
                        depth_bias_ctrl.as_ref(),
                        &dev,
                        cb,
                        depth_bias,
                        force_unorm_depth_bias,
                    );
                    self.bound_depth_bias = Some(db_state);
                }
                if let Some(prep) = desc_set {
                    if self.bound_heap_set.0 != p.pipeline_layout {
                        self.bound_heap_set =
                            (vk::PipelineLayout::null(), vk::DescriptorSet::null());
                    }
                    let want_set0 = (p.pipeline_layout, prep);
                    if self.bound_set0 != Some(want_set0) {
                        // SAFETY: `prep.set` was allocated from `transient.desc_pool` / `reusable_desc_pool`
                        // matching `p.pipeline_layout`, and `prep.dynamic_offsets()` matches all dynamic UBO bindings.
                        unsafe {
                            dev.cmd_bind_descriptor_sets(
                                cb,
                                vk::PipelineBindPoint::GRAPHICS,
                                p.pipeline_layout,
                                0,
                                &[prep.set],
                                prep.dynamic_offsets(),
                            );
                        }
                        self.bound_set0 = Some(want_set0);
                    }
                }
                if p.uses_bindless_heap()
                    && let Some(heap) = self.bindless_heap.as_ref()
                {
                    let want = (p.pipeline_layout, heap.set);
                    if self.bound_heap_set != want {
                        if self
                            .bound_set0
                            .is_some_and(|(pl, _)| pl != p.pipeline_layout)
                        {
                            self.bound_set0 = None;
                        }
                        bind_bindless_heap(&dev, cb, p, Some(heap));
                        self.bound_heap_set = want;
                    }
                }
                for &(binding, buf, offset, size_bytes) in &scratch.vbs {
                    let b_idx = usize::try_from(binding).unwrap_or(usize::MAX);
                    if let Some(bound) = self.bound_vbs.get_mut(b_idx) {
                        let want_vb = Some((buf, offset, size_bytes));
                        if *bound == want_vb {
                            continue;
                        }
                        *bound = want_vb;
                    }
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
                if let Some(ref xfb) = transient.xfb {
                    let tfb = tfb_dev
                        .as_ref()
                        .ok_or(E::UnsupportedDeviceFeature("VK_EXT_transform_feedback"))?;
                    cmd_begin_xfb(tfb, cb, xfb);
                }
                let draw_inv_res = record_draw_invocation_cached(
                    &dev,
                    cb,
                    p,
                    req.kind,
                    transient,
                    Some(&mut self.bound_ib),
                );
                if let Some(ref xfb) = transient.xfb {
                    let tfb = tfb_dev
                        .as_ref()
                        .ok_or(E::UnsupportedDeviceFeature("VK_EXT_transform_feedback"))?;
                    cmd_end_xfb(tfb, cb, xfb);
                }
                draw_inv_res?;
                let has_writable_draw_res = transient.ssbos.iter().any(|(_, w, ..)| *w)
                    || transient.storage_images.iter().any(|s| s.writable)
                    || transient.xfb.is_some();
                if has_writable_draw_res {
                    self.end_active_render_pass(&dev, cb);
                    cmd_ssbo_write_barrier_if_needed(&dev, cb, &transient.ssbos);
                    record_storage_images_readback(&dev, cb, &transient.storage_images);
                    if let Some(ref xfb) = transient.xfb {
                        cmd_xfb_host_barrier(&dev, cb, xfb);
                    }
                }
            }
        }
        let pending_textures = std::mem::take(&mut transient.pending_textures);
        for (key, img) in pending_textures {
            self.insert_resident_texture(key, img, &mut transient.retired_textures);
        }
        for (i, opt_rt) in req.rts.iter().enumerate() {
            let Some(rt) = opt_rt else {
                continue;
            };
            if let Some(h) = rt_handles.get(i).copied().flatten() {
                self.apply_coherence_with_rollback_by_handle(
                    h,
                    &rt.key,
                    rt.region_write_epoch,
                    &rt.page_stamps,
                );
            } else {
                self.apply_coherence_with_rollback(&rt.key, rt.region_write_epoch, &rt.page_stamps);
            }
        }
        if let Some(z) = req.zeta {
            if let Some(h) = zeta_handle {
                self.apply_coherence_with_rollback_by_handle(
                    h,
                    &z.key,
                    z.region_write_epoch,
                    &z.page_stamps,
                );
            } else {
                self.apply_coherence_with_rollback(&z.key, z.region_write_epoch, &z.page_stamps);
            }
        }
        for (rsi, &h) in req.resident_storage_images.iter().zip(rsi_handles.iter()) {
            self.apply_coherence_with_rollback_by_handle(
                h,
                &rsi.key,
                rsi.region_write_epoch,
                &rsi.page_stamps,
            );
        }

        let has_writable_resources = transient.ssbos.iter().any(|(_, w, ..)| *w)
            || transient.storage_images.iter().any(|s| s.writable)
            || transient.xfb.is_some();
        let can_defer =
            self.can_defer_current_op(force_flush, has_writable_resources, transient.desc_pool);
        let taken = std::mem::replace(transient, DrawTransient::empty());
        let (ssbo_readbacks, storage_image_readbacks, xfb_readbacks) = if can_defer {
            self.pending_transient.merge_from(taken);
            self.pending_ops = self.pending_ops.saturating_add(1);
            (Vec::new(), Vec::new(), Vec::new())
        } else if !has_writable_resources && !force_flush {
            self.pending_transient.merge_from(taken);
            self.pending_ops = self.pending_ops.saturating_add(1);
            self.submit_pending_batch_async()?;
            (Vec::new(), Vec::new(), Vec::new())
        } else {
            let submit_res = if let Some(cb) = self.pending_cb.take() {
                self.resident_batch_flushes = self.resident_batch_flushes.saturating_add(1);
                self.submit_and_wait(cb)
            } else {
                Ok(())
            };
            if submit_res.is_ok() {
                self.pending_coherence_commits.clear();
                let _ = self.wait_all_in_flight_batches();
            } else {
                self.rollback_pending_coherence();
            }
            let readbacks = submit_res.and_then(|()| {
                if zero_draw {
                    Ok((Vec::new(), Vec::new(), Vec::new()))
                } else {
                    let ssbos = self.readback_writable_ssbos(&taken.ssbos)?;
                    let imgs = self.readback_writable_storage_images(&taken.storage_images)?;
                    let xfb = self.readback_transient_xfb(taken.xfb.as_ref())?;
                    Ok((ssbos, imgs, xfb))
                }
            });
            let mut prev = std::mem::replace(&mut self.pending_transient, DrawTransient::empty());
            let mut taken = taken;
            reclaim_transient_pools(
                &mut self.feedback_image_pool,
                &mut self.depth_to_r32_pool,
                &mut self.compute_state,
                &mut prev,
            );
            reclaim_transient_pools(
                &mut self.feedback_image_pool,
                &mut self.depth_to_r32_pool,
                &mut self.compute_state,
                &mut taken,
            );
            if let Some(ctx) = self.context.as_ref() {
                prev.destroy(ctx);
                taken.destroy(ctx);
            }
            self.reset_transient_draw_pools();
            self.pending_ops = 0;
            readbacks?
        };
        let mut any_newly_dirty = false;
        let mut rt_ids = [(0u64, 0u64, false); MAX_COLOR_ATTACHMENTS];
        let mut rt_ids_len = 0u8;
        if !zero_draw && !req.desc.rasterizer_state.rasterizer_discard_enable {
            for &h in rt_handles.iter().flatten() {
                let entry = self
                    .resident_surfaces
                    .get_mut_by_handle(h)
                    .ok_or_else(finished_err)?;
                let newly_dirty = !entry.dirty_on_gpu;
                entry.dirty_on_gpu = true;
                entry.producer_gen = entry.producer_gen.saturating_add(1);
                any_newly_dirty |= newly_dirty;
                if let Some(slot) = rt_ids.get_mut(usize::from(rt_ids_len)) {
                    *slot = (entry.image_id, entry.producer_gen, newly_dirty);
                    rt_ids_len = rt_ids_len.saturating_add(1);
                }
            }
        }

        let zeta_writes = req.desc.depth_state.write_enable
            || (req.desc.stencil_state.enable
                && ((req.desc.stencil_state.front.write_mask & 0xFF) != 0
                    || (req.desc.stencil_state.back.write_mask & 0xFF) != 0));
        let zeta_id = if let Some(h) = zeta_handle
            && !zero_draw
            && !req.desc.rasterizer_state.rasterizer_discard_enable
            && zeta_writes
        {
            let entry = self
                .resident_surfaces
                .get_mut_by_handle(h)
                .ok_or_else(finished_err)?;
            let newly_dirty = !entry.dirty_on_gpu;
            entry.dirty_on_gpu = true;
            entry.producer_gen = entry.producer_gen.saturating_add(1);
            any_newly_dirty |= newly_dirty;
            Some((entry.image_id, entry.producer_gen, newly_dirty))
        } else {
            None
        };
        let mut storage_img_ids = Vec::with_capacity(req.resident_storage_images.len());
        if !zero_draw {
            for (rsi, &h) in req.resident_storage_images.iter().zip(rsi_handles.iter()) {
                if rsi.writable {
                    let entry = self
                        .resident_surfaces
                        .get_mut_by_handle(h)
                        .ok_or_else(finished_err)?;
                    let newly_dirty = !entry.dirty_on_gpu;
                    entry.dirty_on_gpu = true;
                    entry.producer_gen = entry.producer_gen.saturating_add(1);
                    any_newly_dirty |= newly_dirty;
                    storage_img_ids.push((entry.image_id, entry.producer_gen, newly_dirty));
                }
            }
        }
        if any_newly_dirty {
            self.resident_surfaces.mark_snapshot_changed();
        }
        Vk3dPerfAtomics::add_ns_opt(&self.perf.wk_rec_ns, t_rec);

        Ok(ResidentDrawOutput {
            rt_ids,
            rt_ids_len,
            zeta_id,
            storage_img_ids,
            ssbo_readbacks,
            storage_image_readbacks,
            xfb_readbacks,
        })
    }

    pub(crate) fn resident_blit_2d(
        &mut self,
        req: &ResidentBlit2dReq<'_>,
        force_flush: bool,
    ) -> Res<Option<ResidentBlit2dResult>> {
        let t_blit = self.perf.start_timer();
        let res = self.resident_blit_2d_inner(req, force_flush);
        Vk3dPerfAtomics::add_ns_opt(&self.perf.wk_blit_ns, t_blit);
        res
    }

    #[expect(
        clippy::too_many_lines,
        reason = "records GPU-to-GPU vkCmdBlitImage over resident Color RT surfaces with self-overlap guard"
    )]
    fn resident_blit_2d_inner(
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
        let is_depth_copy = req.src_key.is_depth_stencil && req.dst_key.is_depth_stencil;
        let is_depth_to_color = req.src_key.is_depth_stencil && !req.dst_key.is_depth_stencil;
        let src_format = src_resident.unwrap_or(req.src_vk_format);
        let dst_format = dst_resident.unwrap_or(req.dst_vk_format);
        let host_flags = Mpf::HOST_VISIBLE.bitor(Mpf::HOST_COHERENT);
        let mut transient = DrawTransient::empty();

        let dst_full_overwrite = !self_overlap
            && req.dst_offsets[0].x == 0
            && req.dst_offsets[0].y == 0
            && req.dst_offsets[1].x == i32::try_from(req.dst_key.width).unwrap_or(-1)
            && req.dst_offsets[1].y == i32::try_from(req.dst_key.height).unwrap_or(-1);
        let forward_1to1 = req.src_offsets[1].x > req.src_offsets[0].x
            && req.src_offsets[1].y > req.src_offsets[0].y
            && req.dst_offsets[1].x > req.dst_offsets[0].x
            && req.dst_offsets[1].y > req.dst_offsets[0].y
            && req.src_offsets[1].x.abs_diff(req.src_offsets[0].x)
                == req.dst_offsets[1].x.abs_diff(req.dst_offsets[0].x)
            && req.src_offsets[1].y.abs_diff(req.src_offsets[0].y)
                == req.dst_offsets[1].y.abs_diff(req.dst_offsets[0].y);
        let is_depth_to_r32_direct_copy =
            is_depth_to_color && forward_1to1 && dst_format == vk::Format::R32_SFLOAT;
        let is_depth_to_color_blit = is_depth_to_color && !is_depth_to_r32_direct_copy;
        let raw_same_bpp_copy = !is_depth_copy
            && !is_depth_to_color
            && !self_overlap
            && forward_1to1
            && src_format != dst_format
            && req.src_key.bpp_bytes == req.dst_key.bpp_bytes;

        if is_depth_copy {
            let depth_fmt = MaxwellDepthFormat::D32SfloatS8Uint;
            let mut protected_handles = Vec::new();
            if let Some(h) = self.resident_surfaces.handle_for_key(&req.src_key) {
                protected_handles.push(h);
            }
            if let Some(h) = self.resident_surfaces.handle_for_key(&req.dst_key) {
                protected_handles.push(h);
            }
            self.ensure_resident_zeta_entry(
                None,
                &req.src_key,
                depth_fmt,
                req.src_packing_meta.clone(),
                req.initial_src.is_some(),
                false,
                &protected_handles,
            )?;
            self.ensure_resident_zeta_entry(
                None,
                &req.dst_key,
                depth_fmt,
                req.dst_packing_meta.clone(),
                req.initial_dst.is_some(),
                dst_full_overwrite,
                &protected_handles,
            )?;
        } else if is_depth_to_color {
            let depth_fmt = MaxwellDepthFormat::D32SfloatS8Uint;
            let mut protected_handles = Vec::new();
            if let Some(h) = self.resident_surfaces.handle_for_key(&req.src_key) {
                protected_handles.push(h);
            }
            if let Some(h) = self.resident_surfaces.handle_for_key(&req.dst_key) {
                protected_handles.push(h);
            }
            self.ensure_resident_zeta_entry(
                None,
                &req.src_key,
                depth_fmt,
                req.src_packing_meta.clone(),
                req.initial_src.is_some(),
                false,
                &protected_handles,
            )?;
            self.ensure_resident_color_entry(
                None,
                &req.dst_key,
                dst_format,
                req.dst_packing_meta.clone(),
                req.initial_dst.is_some(),
                dst_full_overwrite,
                &protected_handles,
            )?;
        } else {
            let mut protected_handles = Vec::new();
            if let Some(h) = self.resident_surfaces.handle_for_key(&req.src_key) {
                protected_handles.push(h);
            }
            if let Some(h) = self.resident_surfaces.handle_for_key(&req.dst_key) {
                protected_handles.push(h);
            }
            self.ensure_resident_color_entry(
                None,
                &req.src_key,
                src_format,
                req.src_packing_meta.clone(),
                req.initial_src.is_some(),
                false,
                &protected_handles,
            )?;
            self.ensure_resident_color_entry(
                None,
                &req.dst_key,
                dst_format,
                req.dst_packing_meta.clone(),
                req.initial_dst.is_some(),
                dst_full_overwrite,
                &protected_handles,
            )?;
        }

        let depth_to_r32_buf = if is_depth_to_color {
            let (copy_w, copy_h) = if is_depth_to_r32_direct_copy {
                let [s0, s1] = req.src_offsets;
                (s1.x.abs_diff(s0.x), s1.y.abs_diff(s0.y))
            } else {
                (req.src_key.width, req.src_key.height)
            };
            let buf_bytes = u64::from(copy_w)
                .saturating_mul(u64::from(copy_h))
                .saturating_mul(4)
                .max(4);
            let buf = if let Some(pos) = self
                .depth_to_r32_pool
                .iter()
                .position(|b| b.size_bytes >= buf_bytes)
            {
                self.depth_to_r32_pool.swap_remove(pos)
            } else {
                let ctx = self.context.as_ref().ok_or_else(finished_err)?;
                VkBufferEntry::create(
                    ctx,
                    buf_bytes,
                    BufUse::TRANSFER_DST.bitor(BufUse::TRANSFER_SRC),
                    Mpf::DEVICE_LOCAL,
                    false,
                )?
            };
            let vk_buf = buf.buffer;
            transient.pooled_depth_to_r32_bufs.push(buf);
            Some(vk_buf)
        } else {
            None
        };

        let depth_to_r32_blit_img = if is_depth_to_color_blit {
            let (w, h) = (req.src_key.width, req.src_key.height);
            let pooled = if let Some(pos) = self.feedback_image_pool.iter().position(|p| {
                p.width == w
                    && p.height == h
                    && p.mip_levels == 1
                    && p.array_layers == 1
                    && !p.cube_compatible
                    && p.base_format == vk::Format::R32_SFLOAT
                    && p.sample_count == vk::SampleCountFlags::TYPE_1
            }) {
                self.feedback_image_pool.swap_remove(pos)
            } else {
                let ctx = self.context.as_ref().ok_or_else(finished_err)?;
                let (img, mem) = create_2d_image_mutable_with_formats(
                    ctx,
                    w,
                    h,
                    vk::Format::R32_SFLOAT,
                    &[],
                    vk::SampleCountFlags::TYPE_1,
                    vk::ImageUsageFlags::TRANSFER_DST
                        .bitor(vk::ImageUsageFlags::TRANSFER_SRC)
                        .bitor(vk::ImageUsageFlags::SAMPLED),
                )?;
                PooledFeedbackImage {
                    width: w,
                    height: h,
                    mip_levels: 1,
                    array_layers: 1,
                    cube_compatible: false,
                    base_format: vk::Format::R32_SFLOAT,
                    sample_count: vk::SampleCountFlags::TYPE_1,
                    image: img,
                    memory: mem,
                    views: FxHashMap::default(),
                }
            };
            let vk_img = pooled.image;
            transient.pooled_feedback_images.push(pooled);
            Some(vk_img)
        } else {
            None
        };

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

        let overlap_copy_img = if self_overlap && !is_depth_copy && !is_depth_to_color {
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
        {
            let ctx = self.context.as_ref().ok_or_else(finished_err)?;
            let (_, dev) = dev_handles(ctx)?;
            let dev = dev.clone();
            self.end_active_render_pass(&dev, cb);
            self.flush_pending_cp_barriers_all(&dev, cb);
        }
        let rec_res = (|| -> Res<()> {
            let ctx = self.context.as_ref().ok_or_else(finished_err)?;
            let (_, dev) = dev_handles(ctx)?;

            if is_depth_copy {
                let src_aspect_all = if src_format == vk::Format::D32_SFLOAT {
                    vk::ImageAspectFlags::DEPTH
                } else {
                    vk::ImageAspectFlags::DEPTH.bitor(vk::ImageAspectFlags::STENCIL)
                };
                let src_img = {
                    let src_entry = self
                        .resident_surfaces
                        .get_mut(&req.src_key)
                        .ok_or_else(finished_err)?;
                    cmd_resident_surface_barrier(
                        dev,
                        cb,
                        src_entry.image,
                        src_aspect_all,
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
                    src_aspect_all,
                    dst_entry.current_layout,
                    Lay::TRANSFER_DST_OPTIMAL,
                );
                dst_entry.current_layout = Lay::TRANSFER_DST_OPTIMAL;
                let depth_layers = vk::ImageSubresourceLayers {
                    aspect_mask: vk::ImageAspectFlags::DEPTH,
                    mip_level: 0,
                    base_array_layer: 0,
                    layer_count: 1,
                };
                let [s0, s1] = req.src_offsets;
                let region = [vk::ImageCopy::default()
                    .src_subresource(depth_layers)
                    .src_offset(s0)
                    .dst_subresource(depth_layers)
                    .dst_offset(req.dst_offsets[0])
                    .extent(vk::Extent3D {
                        width: s1.x.abs_diff(s0.x),
                        height: s1.y.abs_diff(s0.y),
                        depth: 1,
                    })];
                // SAFETY: `src_img` is `TRANSFER_SRC_OPTIMAL`, `dst_entry.image` is
                // `TRANSFER_DST_OPTIMAL`, both share the same depth format and 1:1 extent.
                unsafe {
                    dev.cmd_copy_image(
                        cb,
                        src_img,
                        Lay::TRANSFER_SRC_OPTIMAL,
                        dst_entry.image,
                        Lay::TRANSFER_DST_OPTIMAL,
                        &region,
                    );
                }
                return Ok(());
            }

            if is_depth_to_r32_direct_copy && let Some(scratch_buf) = depth_to_r32_buf {
                let src_aspect_all = if src_format == vk::Format::D32_SFLOAT {
                    vk::ImageAspectFlags::DEPTH
                } else {
                    vk::ImageAspectFlags::DEPTH.bitor(vk::ImageAspectFlags::STENCIL)
                };
                let src_img = {
                    let src_entry = self
                        .resident_surfaces
                        .get_mut(&req.src_key)
                        .ok_or_else(finished_err)?;
                    cmd_resident_surface_barrier(
                        dev,
                        cb,
                        src_entry.image,
                        src_aspect_all,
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
                let [s0, s1] = req.src_offsets;
                let extent = vk::Extent3D {
                    width: s1.x.abs_diff(s0.x),
                    height: s1.y.abs_diff(s0.y),
                    depth: 1,
                };
                let depth_layers = vk::ImageSubresourceLayers {
                    aspect_mask: vk::ImageAspectFlags::DEPTH,
                    mip_level: 0,
                    base_array_layer: 0,
                    layer_count: 1,
                };
                let to_buf = [vk::BufferImageCopy::default()
                    .image_subresource(depth_layers)
                    .image_offset(s0)
                    .image_extent(extent)];
                let from_buf = [vk::BufferImageCopy::default()
                    .image_subresource(COLOR_LAYERS)
                    .image_offset(req.dst_offsets[0])
                    .image_extent(extent)];
                let xfer_barrier = vk::MemoryBarrier::default()
                    .src_access_mask(vk::AccessFlags::TRANSFER_WRITE)
                    .dst_access_mask(vk::AccessFlags::TRANSFER_READ);
                // SAFETY: `src_img` is `TRANSFER_SRC_OPTIMAL`, `dst_entry.image` is
                // `TRANSFER_DST_OPTIMAL`, and `scratch_buf` holds `width * height * 4` bytes.
                unsafe {
                    dev.cmd_copy_image_to_buffer(
                        cb,
                        src_img,
                        Lay::TRANSFER_SRC_OPTIMAL,
                        scratch_buf,
                        &to_buf,
                    );
                }
                // SAFETY: `cb` is recording outside any render pass.
                unsafe {
                    dev.cmd_pipeline_barrier(
                        cb,
                        vk::PipelineStageFlags::TRANSFER,
                        vk::PipelineStageFlags::TRANSFER,
                        vk::DependencyFlags::empty(),
                        std::slice::from_ref(&xfer_barrier),
                        &[],
                        &[],
                    );
                }
                // SAFETY: as for the copy above, and the barrier made its writes visible.
                unsafe {
                    dev.cmd_copy_buffer_to_image(
                        cb,
                        scratch_buf,
                        dst_entry.image,
                        Lay::TRANSFER_DST_OPTIMAL,
                        &from_buf,
                    );
                }
                return Ok(());
            }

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

            let blit_src = if let (Some(scratch_buf), Some(r32_img)) =
                (depth_to_r32_buf, depth_to_r32_blit_img)
            {
                let src_aspect_all = if src_format == vk::Format::D32_SFLOAT {
                    vk::ImageAspectFlags::DEPTH
                } else {
                    vk::ImageAspectFlags::DEPTH.bitor(vk::ImageAspectFlags::STENCIL)
                };
                let src_img = {
                    let src_entry = self
                        .resident_surfaces
                        .get_mut(&req.src_key)
                        .ok_or_else(finished_err)?;
                    cmd_resident_surface_barrier(
                        dev,
                        cb,
                        src_entry.image,
                        src_aspect_all,
                        src_entry.current_layout,
                        Lay::TRANSFER_SRC_OPTIMAL,
                    );
                    src_entry.current_layout = Lay::TRANSFER_SRC_OPTIMAL;
                    src_entry.image
                };
                let extent = vk::Extent3D {
                    width: req.src_key.width,
                    height: req.src_key.height,
                    depth: 1,
                };
                let depth_layers = vk::ImageSubresourceLayers {
                    aspect_mask: vk::ImageAspectFlags::DEPTH,
                    mip_level: 0,
                    base_array_layer: 0,
                    layer_count: 1,
                };
                let to_buf = [vk::BufferImageCopy::default()
                    .image_subresource(depth_layers)
                    .image_extent(extent)];
                let from_buf = [vk::BufferImageCopy::default()
                    .image_subresource(COLOR_LAYERS)
                    .image_extent(extent)];
                let xfer_barrier = vk::MemoryBarrier::default()
                    .src_access_mask(vk::AccessFlags::TRANSFER_WRITE)
                    .dst_access_mask(vk::AccessFlags::TRANSFER_READ);
                cmd_resident_surface_barrier(
                    dev,
                    cb,
                    r32_img,
                    vk::ImageAspectFlags::COLOR,
                    Lay::UNDEFINED,
                    Lay::TRANSFER_DST_OPTIMAL,
                );
                // SAFETY: `src_img` is `TRANSFER_SRC_OPTIMAL`, `r32_img` is `TRANSFER_DST_OPTIMAL`,
                // and `scratch_buf` holds `src_key.width * src_key.height * 4` bytes.
                unsafe {
                    dev.cmd_copy_image_to_buffer(
                        cb,
                        src_img,
                        Lay::TRANSFER_SRC_OPTIMAL,
                        scratch_buf,
                        &to_buf,
                    );
                }
                // SAFETY: `cb` is recording outside any render pass.
                unsafe {
                    dev.cmd_pipeline_barrier(
                        cb,
                        vk::PipelineStageFlags::TRANSFER,
                        vk::PipelineStageFlags::TRANSFER,
                        vk::DependencyFlags::empty(),
                        std::slice::from_ref(&xfer_barrier),
                        &[],
                        &[],
                    );
                }
                // SAFETY: as for the copy above, and the barrier made its writes visible.
                unsafe {
                    dev.cmd_copy_buffer_to_image(
                        cb,
                        scratch_buf,
                        r32_img,
                        Lay::TRANSFER_DST_OPTIMAL,
                        &from_buf,
                    );
                }
                cmd_resident_surface_barrier(
                    dev,
                    cb,
                    r32_img,
                    vk::ImageAspectFlags::COLOR,
                    Lay::TRANSFER_DST_OPTIMAL,
                    Lay::TRANSFER_SRC_OPTIMAL,
                );
                r32_img
            } else if let Some(copy_img) = overlap_copy_img {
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

            if raw_copy || raw_same_bpp_copy {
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

        if rec_res.is_ok() && self.use_general_resident_layout {
            let dev = {
                let ctx = self.context.as_ref().ok_or_else(finished_err)?;
                let (_, dev) = dev_handles(ctx)?;
                dev.clone()
            };
            self.restore_resident_to_general_if_needed(&dev, cb, &req.src_key);
            self.restore_resident_to_general_if_needed(&dev, cb, &req.dst_key);
        }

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
            if force_flush {
                self.flush_pending_batch()?;
            } else {
                self.submit_pending_batch_async()?;
            }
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
        clippy::too_many_arguments,
        reason = "prepares GPU-to-GPU multi-mip 2D or 6-face cubemap assembly from resident surfaces"
    )]
    #[expect(
        clippy::too_many_lines,
        reason = "plans the copies of every level and layer of the chain"
    )]
    fn prepare_mip_chain_assemble(
        &mut self,
        slices: &[MipChainSlice],
        mip_levels: u32,
        array_layers: u32,
        cube_compatible: bool,
        vk_format: vk::Format,
        aspect: vk::ImageAspectFlags,
        swizzle: [vk::ComponentSwizzle; 4],
        view_type: vk::ImageViewType,
        transient: &mut DrawTransient,
        mip_chain_copies: &mut Vec<MipChainCopy>,
    ) -> Res<(vk::Image, vk::ImageView)> {
        let Some((mip0_key, _, _, mip0_w, mip0_h)) = slices.first() else {
            return Err(finished_err());
        };
        let mip_levels = mip_levels.max(1);
        let array_layers = array_layers.max(1);
        let (base_format, aspect_all) = {
            let entry = self
                .resident_surfaces
                .get(mip0_key)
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
            (entry.base_format, a)
        };
        self.feedback_copy_seq = self.feedback_copy_seq.saturating_add(1);
        let fb_seq = self.feedback_copy_seq;
        let cache_key = (
            mip0_key.clone(),
            mip_levels,
            array_layers,
            cube_compatible,
            base_format,
        );
        let extent_mismatch = self.mip_chain_cache.get(&cache_key).is_some_and(|c| {
            c.fb.width != *mip0_w || c.fb.height != *mip0_h || c.mip_sources.len() != slices.len()
        });
        if extent_mismatch && let Some(old) = self.mip_chain_cache.remove(&cache_key) {
            transient.pooled_feedback_images.push(old.fb);
        }
        if !self.mip_chain_cache.contains_key(&cache_key) {
            const MAX_CACHED_MIP_CHAINS: usize = 256;
            if self.mip_chain_cache.len() >= MAX_CACHED_MIP_CHAINS {
                let heap_ref = self.bindless_heap.as_ref();
                if let Some(victim_key) = self
                    .mip_chain_cache
                    .iter()
                    .filter(|(_, v)| {
                        v.last_used != fb_seq
                            && !heap_ref.is_some_and(|h| {
                                v.fb.views
                                    .values()
                                    .any(|&view| h.any_slot_contains_view(view))
                            })
                    })
                    .min_by_key(|(_, v)| v.last_used)
                    .map(|(k, _)| k.clone())
                    && let Some(evicted) = self.mip_chain_cache.remove(&victim_key)
                {
                    transient.pooled_feedback_images.push(evicted.fb);
                }
            }
            let fb = if let Some(pos) = self.feedback_image_pool.iter().position(|p| {
                p.width == *mip0_w
                    && p.height == *mip0_h
                    && p.mip_levels == mip_levels
                    && p.array_layers == array_layers
                    && p.cube_compatible == cube_compatible
                    && p.base_format == base_format
                    && p.sample_count == vk::SampleCountFlags::TYPE_1
            }) {
                self.feedback_image_pool.swap_remove(pos)
            } else {
                let ctx = self.context.as_ref().ok_or_else(finished_err)?;
                let compat = compatible_formats_for(base_format);
                let extra_flags = if cube_compatible {
                    vk::ImageCreateFlags::CUBE_COMPATIBLE
                } else {
                    vk::ImageCreateFlags::empty()
                };
                let (mc_img, mc_mem) = create_2d_mip_array_image_mutable_with_flags(
                    ctx,
                    *mip0_w,
                    *mip0_h,
                    mip_levels,
                    array_layers,
                    base_format,
                    compat,
                    vk::SampleCountFlags::TYPE_1,
                    vk::ImageUsageFlags::TRANSFER_DST
                        .bitor(vk::ImageUsageFlags::TRANSFER_SRC)
                        .bitor(vk::ImageUsageFlags::SAMPLED),
                    extra_flags,
                )?;
                PooledFeedbackImage {
                    width: *mip0_w,
                    height: *mip0_h,
                    mip_levels,
                    array_layers,
                    cube_compatible,
                    base_format,
                    sample_count: vk::SampleCountFlags::TYPE_1,
                    image: mc_img,
                    memory: mc_mem,
                    views: FxHashMap::default(),
                }
            };
            self.mip_chain_cache.insert(
                cache_key.clone(),
                CachedMipChainImage {
                    fb,
                    mip_sources: vec![(0, u64::MAX); slices.len()],
                    mip_layouts: vec![Lay::UNDEFINED; slices.len()],
                    last_used: fb_seq,
                },
            );
        }
        let mut src_gens: Vec<(u64, u64)> = Vec::with_capacity(slices.len());
        for (slice_key, _, _, _, _) in slices {
            let entry = self
                .resident_surfaces
                .get(slice_key)
                .ok_or_else(finished_err)?;
            src_gens.push((entry.image_id, entry.producer_gen));
        }
        let ctx = self.context.as_ref().ok_or_else(finished_err)?;
        let (_, dev) = dev_handles(ctx)?;
        let cached = self
            .mip_chain_cache
            .get_mut(&cache_key)
            .ok_or_else(finished_err)?;
        cached.last_used = fb_seq;
        let mc_view = cached
            .fb
            .get_or_create_view(dev, (vk_format, aspect, swizzle, view_type))?;
        let mc_img = cached.fb.image;
        let tex_layout = Lay::SHADER_READ_ONLY_OPTIMAL;
        for (slice_idx, ((slice_key, dst_layer, dst_mip, mw, mh), &(src_id, src_gen))) in
            slices.iter().zip(src_gens.iter()).enumerate()
        {
            if cached.mip_sources.get(slice_idx) != Some(&(src_id, src_gen)) {
                let old_lay = cached
                    .mip_layouts
                    .get(slice_idx)
                    .copied()
                    .unwrap_or(Lay::UNDEFINED);
                if let Some(slot) = cached.mip_sources.get_mut(slice_idx) {
                    *slot = (src_id, src_gen);
                }
                if let Some(slot) = cached.mip_layouts.get_mut(slice_idx) {
                    *slot = tex_layout;
                }
                self.perf.wk_fb_copies.fetch_add(1, Ordering::Relaxed);
                mip_chain_copies.push((
                    slice_key.clone(),
                    mc_img,
                    aspect_all,
                    *dst_layer,
                    *dst_mip,
                    *mw,
                    *mh,
                    old_lay,
                    tex_layout,
                ));
            }
        }
        Ok((mc_img, mc_view))
    }

    /// Executes a Kepler/Ampere compute dispatch directly on the 3D Vulkan device and queue so
    /// resident Color RTs and cached SSBOs stay in VRAM without CPU landings or unswizzle copies.
    #[expect(
        clippy::too_many_lines,
        reason = "orchestrates resident compute pipeline, VRAM storage image & SSBO binding, and sparse readback"
    )]
    pub(crate) fn execute_resident_compute_dispatch(
        &mut self,
        req: &ResidentComputeReq,
    ) -> Res<ResidentComputeOutput> {
        use crate::kepler_compute_sink::{
            ComputePipelineKey, HOST_VISIBLE_COHERENT, ImageBarrierSpec, SAMPLED_IMG_USAGE,
            SHADER_READ_WRITE_ACCESS, STORAGE_IMG_USAGE, TransientImage, TransientImageDesc,
            cmd_image_layout_barrier, create_compute_pipeline, create_transient_image_pooled,
            take_pooled_buffer,
        };

        let host_flags = Mpf::HOST_VISIBLE.bitor(Mpf::HOST_COHERENT);
        let mut transient = DrawTransient::empty();
        if !req.evict_texture_content_ids.is_empty() {
            self.evict_resident_textures_by_content_ids(
                &req.evict_texture_content_ids,
                &mut transient.retired_textures,
            );
        }

        // 1. Apply any pending SSBO uploads/patches/evictions before binding descriptors.
        let ssbo_patch_copies = if req.ssbo_updates.is_empty() {
            Vec::new()
        } else {
            let ctx = self.context.as_ref().ok_or_else(finished_err)?;
            let ring = ensure_upload_ring(&mut self.upload_ring, ctx)?;
            self.resident_ssbos.apply_updates(
                ctx,
                ring,
                host_flags,
                &req.ssbo_updates,
                &mut transient,
            )?
        };

        // 2. Build descriptor layout bindings & look up or compile cached compute pipeline.
        let mut bindings: Vec<(u32, vk::DescriptorType)> = Vec::new();
        for (b, _) in &req.ubos {
            bindings.push((*b, vk::DescriptorType::UNIFORM_BUFFER));
        }
        for (b, _, _) in &req.ssbos {
            bindings.push((*b, vk::DescriptorType::STORAGE_BUFFER));
        }
        for g in &req.shared_ssbos {
            for &(_, b, _, _) in &g.members {
                bindings.push((b, vk::DescriptorType::STORAGE_BUFFER));
            }
        }
        for img in &req.storage_images {
            let desc_ty = if img.is_texel_buffer {
                vk::DescriptorType::STORAGE_TEXEL_BUFFER
            } else {
                vk::DescriptorType::STORAGE_IMAGE
            };
            bindings.push((img.binding, desc_ty));
        }
        for tex in &req.sampled_textures {
            let desc_ty = if tex.is_texel_buffer {
                vk::DescriptorType::UNIFORM_TEXEL_BUFFER
            } else {
                vk::DescriptorType::COMBINED_IMAGE_SAMPLER
            };
            bindings.push((tex.binding, desc_ty));
        }
        bindings.sort_by_key(|&(b, _)| b);

        let pipe_key = ComputePipelineKey {
            spirv_hash: req.spirv_hash,
            bindings: bindings.iter().map(|&(b, ty)| (b, ty.as_raw())).collect(),
            uses_bindless_heap: req.uses_bindless_heap,
        };
        let pipe_hash_u64 = u64::from_le_bytes([
            pipe_key.spirv_hash[0],
            pipe_key.spirv_hash[1],
            pipe_key.spirv_hash[2],
            pipe_key.spirv_hash[3],
            pipe_key.spirv_hash[4],
            pipe_key.spirv_hash[5],
            pipe_key.spirv_hash[6],
            pipe_key.spirv_hash[7],
        ]);
        let (set_layout, pipeline_layout, pipeline) =
            if let Some(entry) = self.compute_state.pipelines.get(&pipe_key) {
                (entry.set_layout, entry.pipeline_layout, entry.pipeline)
            } else {
                let ctx = self.context.as_ref().ok_or_else(finished_err)?;
                let _building = self.shader_builds.start();
                let created = create_compute_pipeline(
                    ctx,
                    &req.spirv,
                    &bindings,
                    req.uses_bindless_heap,
                    self.vk_pipeline_cache,
                )?;
                let out = (
                    created.set_layout,
                    created.pipeline_layout,
                    created.pipeline,
                );
                self.compute_state.pipelines.insert(pipe_key, created);
                out
            };
        let heap_set = if req.uses_bindless_heap {
            Some(self.sync_bindless_heap(None)?)
        } else {
            None
        };

        // 3. Populate buffers (UBOs via upload_ring), resident VRAM storage images, and inline fallback images.
        let mut ubo_descs: Vec<(u32, vk::Buffer, u64, u64)> = Vec::with_capacity(req.ubos.len());
        let mut inline_ssbo_bufs: Vec<(u32, VkBufferEntry, usize, bool)> = Vec::new();
        let mut ssbo_descs: Vec<(u32, vk::Buffer, u64, u64)> = Vec::new();
        let mut resident_writable_ssbos: Vec<(u32, u64, u64, usize)> = Vec::new();
        let mut resident_storage_views: Vec<(u32, ResidentSurfaceKey, vk::ImageView, bool)> =
            Vec::new();
        let mut resident_sampled_views: Vec<(
            u32,
            ResidentSurfaceKey,
            vk::ImageView,
            vk::Sampler,
            vk::ImageLayout,
            vk::ImageAspectFlags,
        )> = Vec::new();
        let mut inline_storage_imgs: Vec<TransientImage> = Vec::new();
        let mut inline_texel_bufs: Vec<crate::kepler_compute_sink::TransientTexelBuffer> =
            Vec::new();
        let mut inline_sampled_imgs: Vec<TransientImage> = Vec::new();
        let mut inline_uniform_texel_bufs: Vec<crate::kepler_compute_sink::TransientTexelBuffer> =
            Vec::new();
        let mut resident_sampled_samplers: Vec<Option<vk::Sampler>> =
            Vec::with_capacity(req.sampled_textures.len());
        for tex in &req.sampled_textures {
            if !tex.is_texel_buffer
                && (tex.resident_surface.is_some()
                    || tex.resident_assemble.is_some()
                    || tex.content_id != 0
                    || tex.metadata_only)
            {
                let eff_sampler = tex
                    .sampler
                    .for_view_format_and_aspect(tex.vk_format, tex.aspect);
                resident_sampled_samplers.push(Some(self.get_or_create_sampler(eff_sampler)?));
            } else {
                resident_sampled_samplers.push(None);
            }
        }

        // Promote any eligible compute storage images into `ResidentSurfaceTable` before building
        // descriptor views (protecting all surfaces referenced by this dispatch from LRU eviction).
        let mut protected_keys: Vec<ResidentSurfaceKey> = Vec::with_capacity(
            req.storage_images
                .len()
                .saturating_add(req.sampled_textures.len()),
        );
        for img in &req.storage_images {
            if let Some(ref k) = img.resident_surface {
                protected_keys.push(k.clone());
            }
        }
        for tex in &req.sampled_textures {
            if let Some(ref k) = tex.resident_surface {
                protected_keys.push(k.clone());
            }
            if let Some(ref asm) = tex.resident_assemble {
                for (sk, _, _, _, _) in &asm.slices {
                    protected_keys.push(sk.clone());
                }
            }
        }
        let mut rsi_upload_bufs: Vec<(ResidentSurfaceKey, vk::Buffer, u32, u32, u32, u32)> =
            Vec::new();
        for img in &req.storage_images {
            let Some(ref promo) = img.promote else {
                continue;
            };
            self.ensure_resident_storage_image_entry(
                None,
                &promo.key,
                promo.vk_format,
                promo.packing_meta.clone(),
                promo.initial_pixels.is_some(),
                &[],
            )?;
            if let Some(ref pixels) = promo.initial_pixels {
                let ctx = self.context.as_ref().ok_or_else(finished_err)?;
                let len = u64::try_from(pixels.len())
                    .map_err(|_| E::RecorderStateViolation("storage_image_size_overflow"))?;
                let buf = VkBufferEntry::create(
                    ctx,
                    len.max(4),
                    BufUse::TRANSFER_SRC,
                    host_flags,
                    false,
                )?;
                if !pixels.is_empty() {
                    buf.write_host(ctx, pixels)?;
                }
                let vk_buf = buf.buffer;
                transient.owned_buffers.push(buf);
                rsi_upload_bufs.push((
                    promo.key.clone(),
                    vk_buf,
                    promo.key.width,
                    promo.key.height,
                    promo.key.depth.max(1),
                    promo.key.array_layers.max(1),
                ));
            }
            if promo.initial_pixels.is_some() {
                self.apply_coherence_with_rollback(
                    &promo.key,
                    promo.region_write_epoch,
                    &promo.page_stamps,
                );
            }
        }

        // Prepare GPU-to-GPU assembled cubemaps/mip-chains and cached static read-only textures
        // before building the descriptor pool so both stay 100% VRAM-resident & deferrable.
        let mut cp_mip_chain_copies: Vec<MipChainCopy> = Vec::new();
        let mut cp_static_tex_uploads: Vec<FusedTexUpload> = Vec::new();
        let mut resident_static_sampled_views: Vec<(u32, vk::ImageView, vk::Sampler)> = Vec::new();
        for (tex_idx, tex) in req.sampled_textures.iter().enumerate() {
            if tex.is_texel_buffer {
                continue;
            }
            if let Some(ref asm) = tex.resident_assemble {
                let sampler = resident_sampled_samplers
                    .get(tex_idx)
                    .and_then(|s| *s)
                    .ok_or_else(finished_err)?;
                let view_type = if asm.cube_compatible {
                    vk::ImageViewType::CUBE
                } else if asm.array_layers > 1 {
                    vk::ImageViewType::TYPE_2D_ARRAY
                } else {
                    vk::ImageViewType::TYPE_2D
                };
                let (_, view) = self.prepare_mip_chain_assemble(
                    &asm.slices,
                    asm.mip_levels,
                    asm.array_layers,
                    asm.cube_compatible,
                    asm.vk_format,
                    asm.aspect,
                    tex.swizzle,
                    view_type,
                    &mut transient,
                    &mut cp_mip_chain_copies,
                )?;
                resident_static_sampled_views.push((tex.binding, view, sampler));
            } else if tex.resident_surface.is_none() && (tex.content_id != 0 || tex.metadata_only) {
                let sampler = resident_sampled_samplers
                    .get(tex_idx)
                    .and_then(|s| *s)
                    .ok_or_else(finished_err)?;
                let upload = Maxwell3dTextureUpload {
                    target: tex.target,
                    width: tex.width,
                    height: tex.height,
                    depth: tex.depth,
                    array_layers: tex.array_layers,
                    mip_levels: tex.mip_levels,
                    vk_format: tex.vk_format,
                    is_bc: is_bc_vk_format(tex.vk_format),
                    aspect: tex.aspect,
                    swizzle: tex.swizzle,
                    mip_regions: tex.mip_regions.clone(),
                    data: &tex.pixels,
                    sampler: tex.sampler,
                    astc_gpu_block_dims: None,
                    is_texel_buffer: false,
                };
                // Metadata-only (`TXQ`) images carry no texels (`content_id == 0`); key them under
                // sentinel `address = u64::MAX` so they never collide with real uploaded textures
                // and stay permanently resident in `SHADER_READ_ONLY_OPTIMAL` (zero per-dispatch
                // transient images or layout barriers).
                let (key_addr, key_cid) = if tex.metadata_only {
                    (u64::MAX, 0)
                } else {
                    (0, tex.content_id)
                };
                let res_key = ResidentTextureKey::from_upload(key_addr, 1, key_cid, &upload);
                let (_, view_type, _) = tex_target_to_vk_types(tex.target);
                let view_key = ResidentImageViewKey {
                    view_type,
                    vk_format: tex.vk_format,
                    aspect: tex.aspect,
                    mip_levels: tex.mip_levels,
                    array_layers: tex.array_layers,
                    swizzle: tex.swizzle,
                };
                if self.resident_textures.contains_key(&res_key) {
                    self.resident_texture_seq = self.resident_texture_seq.saturating_add(1);
                    let seq = self.resident_texture_seq;
                    let ctx = self.context.as_ref().ok_or_else(finished_err)?;
                    let (_, dev) = dev_handles(ctx)?;
                    if let Some(entry) = self.resident_textures.get_mut(&res_key) {
                        entry.last_used = seq;
                        let view = entry.image.get_or_create_view(dev, view_key)?;
                        resident_static_sampled_views.push((tex.binding, view, sampler));
                        continue;
                    }
                }
                let data_len = u64::try_from(tex.pixels.len())
                    .map_err(|_| E::RecorderStateViolation("invalid_maxwell_texture_upload"))?;
                let (img, view, staging_opt) = {
                    let ctx = self.context.as_ref().ok_or_else(finished_err)?;
                    let mut img = ResidentTextureImage::create_general(ctx, &upload)?;
                    let (_, dev) = dev_handles(ctx)?;
                    let view = match img.get_or_create_view(dev, view_key) {
                        Ok(v) => v,
                        Err(e) => {
                            img.destroy(ctx);
                            return Err(e);
                        }
                    };
                    let staging_opt = if data_len > 0 {
                        let st = match VkBufferEntry::create(
                            ctx,
                            data_len,
                            BufUse::TRANSFER_SRC.bitor(BufUse::STORAGE_BUFFER),
                            host_flags,
                            false,
                        ) {
                            Ok(b) => b,
                            Err(e) => {
                                img.destroy(ctx);
                                return Err(e);
                            }
                        };
                        if let Err(e) = st.write_host(ctx, &tex.pixels) {
                            st.destroy(ctx);
                            img.destroy(ctx);
                            return Err(e);
                        }
                        Some(st)
                    } else {
                        None
                    };
                    (img, view, staging_opt)
                };
                let vk_img = img.image;
                let staging_pair = if let Some(st) = staging_opt {
                    let vk_buf = st.buffer;
                    transient.tex_stagings.push(st);
                    Some((vk_buf, 0))
                } else {
                    None
                };
                let mip_regions = if tex.mip_regions.is_empty() && staging_pair.is_some() {
                    Arc::from([Maxwell3dMipCopyRegion {
                        mip_level: 0,
                        width: tex.width,
                        height: tex.height,
                        depth: tex.depth,
                        buffer_offset: 0,
                        buffer_row_length: 0,
                        buffer_image_height: 0,
                    }])
                } else {
                    Arc::clone(&tex.mip_regions)
                };
                cp_static_tex_uploads.push(FusedTexUpload {
                    image: vk_img,
                    staging: staging_pair,
                    aspect: tex.aspect,
                    mip_levels: tex.mip_levels,
                    array_layers: tex.array_layers,
                    mip_regions,
                    astc_gpu_block_dims: None,
                });
                let _ = img.image;
                self.insert_resident_texture(res_key, img, &mut transient.retired_textures);
                resident_static_sampled_views.push((tex.binding, view, sampler));
            }
        }

        let min_ssbo_align = u64::from(self.device_limits.effective_ssbo_offset_align());
        let min_ubo_align = self.device_limits.effective_ubo_offset_align();
        let mut ubo_gpu_copies: Vec<(vk::Buffer, u64, vk::Buffer, u64)> = Vec::new();
        let setup_res: Res<(vk::DescriptorPool, vk::DescriptorSet)> = (|| {
            let ctx = self.context.as_ref().ok_or_else(finished_err)?;
            let (_, dev) = dev_handles(ctx)?;
            if !req.ubos.is_empty() {
                for (binding, ubo) in &req.ubos {
                    match ubo {
                        ResidentComputeUbo::Inline(data) => {
                            let ring = ensure_upload_ring(&mut self.upload_ring, ctx)?;
                            let padded;
                            let src: &[u8] = if data.len() >= 16 {
                                data.as_ref()
                            } else {
                                let mut p = data.to_vec();
                                p.resize(16, 0);
                                padded = p;
                                padded.as_slice()
                            };
                            let size = u64::try_from(src.len()).unwrap_or(16);
                            let (vk_buf, offset) = alloc_transient_buffer(
                                ctx,
                                ring,
                                src,
                                min_ubo_align,
                                vk::BufferUsageFlags::UNIFORM_BUFFER,
                                host_flags,
                                &mut transient,
                            )?;
                            ubo_descs.push((*binding, vk_buf, offset, size));
                        }
                        ResidentComputeUbo::ResidentSsbo {
                            content_id,
                            buf_offset,
                            len,
                            snapshot_copy,
                        } => {
                            let size = u64::try_from((*len).max(16)).unwrap_or(16);
                            let req_end = buf_offset
                                .checked_add(size)
                                .ok_or(E::RecorderStateViolation("ubo_range_overflow"))?;
                            let src_buf = self
                                .resident_ssbos
                                .buffer_by_content_id(ctx, *content_id, req_end, host_flags)?
                                .ok_or(E::RecorderStateViolation("missing_resident_compute_ubo"))?;
                            if !snapshot_copy && buf_offset.is_multiple_of(min_ubo_align) {
                                ubo_descs.push((*binding, src_buf, *buf_offset, size));
                            } else {
                                let dst = match take_pooled_buffer(
                                    &mut self.compute_state.ubo_pool,
                                    size,
                                ) {
                                    Some(b) => b,
                                    None => VkBufferEntry::create(
                                        ctx,
                                        size,
                                        vk::BufferUsageFlags::UNIFORM_BUFFER
                                            .bitor(vk::BufferUsageFlags::TRANSFER_DST),
                                        Mpf::DEVICE_LOCAL,
                                        true,
                                    )?,
                                };
                                let dst_buf = dst.buffer;
                                transient.compute_ubo_bufs.push(dst);
                                ubo_gpu_copies.push((src_buf, *buf_offset, dst_buf, size));
                                ubo_descs.push((*binding, dst_buf, 0, size));
                            }
                        }
                    }
                }
            }
            for (binding, slice, writable) in &req.ssbos {
                match slice {
                    ResidentComputeSsboSlice::Resident {
                        content_id,
                        buf_offset,
                        len,
                        sub_offset,
                        dirty_len,
                    } => {
                        let size = u64::try_from((*len).max(4)).unwrap_or(4);
                        let req_end = buf_offset
                            .checked_add(size)
                            .ok_or(E::RecorderStateViolation("ssbo_range_overflow"))?;
                        let vk_buf = self
                            .resident_ssbos
                            .buffer_by_content_id(ctx, *content_id, req_end, host_flags)?
                            .ok_or(E::RecorderStateViolation("missing_resident_compute_ssbo"))?;
                        ssbo_descs.push((*binding, vk_buf, *buf_offset, size));
                        if *writable {
                            let dirty_start = buf_offset.saturating_add(*sub_offset as u64);
                            let clamped_dirty = (*dirty_len).min(len.saturating_sub(*sub_offset));
                            if clamped_dirty > 0 {
                                resident_writable_ssbos.push((
                                    *binding,
                                    *content_id,
                                    dirty_start,
                                    clamped_dirty,
                                ));
                            }
                        }
                    }
                    ResidentComputeSsboSlice::Inline(data) => {
                        let size = u64::try_from(data.len().max(4)).unwrap_or(4);
                        let buf = if *writable {
                            match take_pooled_buffer(
                                &mut self.compute_state.ssbo_readback_pool,
                                size,
                            ) {
                                Some(b) => b,
                                None => VkBufferEntry::create_readback(
                                    ctx,
                                    size,
                                    vk::BufferUsageFlags::STORAGE_BUFFER,
                                )?,
                            }
                        } else {
                            match take_pooled_buffer(&mut self.compute_state.ssbo_upload_pool, size)
                            {
                                Some(b) => b,
                                None => VkBufferEntry::create(
                                    ctx,
                                    size,
                                    vk::BufferUsageFlags::STORAGE_BUFFER,
                                    HOST_VISIBLE_COHERENT,
                                    true,
                                )?,
                            }
                        };
                        let vk_buf = buf.buffer;
                        buf.write_host(ctx, data)?;
                        inline_ssbo_bufs.push((*binding, buf, data.len(), *writable));
                        ssbo_descs.push((*binding, vk_buf, 0, size));
                    }
                }
            }
            for group in &req.shared_ssbos {
                if let Some(meta) = group.resident {
                    let group_len = u64::try_from(meta.span_len)
                        .map_err(|_| E::RecorderStateViolation("ssbo_range_overflow"))?;
                    validate_shared_ssbo_group_bounds(group_len, &group.members, min_ssbo_align)?;
                    let req_end = meta
                        .buf_offset
                        .checked_add(group_len)
                        .ok_or(E::RecorderStateViolation("ssbo_range_overflow"))?;
                    let vk_buf = self
                        .resident_ssbos
                        .buffer_by_content_id(ctx, meta.content_id, req_end, host_flags)?
                        .ok_or(E::RecorderStateViolation("missing_resident_compute_ssbo"))?;
                    for &(_, binding, offset, range) in &group.members {
                        ssbo_descs.push((
                            binding,
                            vk_buf,
                            meta.buf_offset.saturating_add(offset),
                            range,
                        ));
                    }
                    if group.writable {
                        if group.dirty_spans.is_empty() {
                            let dirty_len = meta.span_len.saturating_sub(meta.sub_offset);
                            if dirty_len > 0 {
                                resident_writable_ssbos.push((
                                    group.readback_binding,
                                    meta.content_id,
                                    meta.buf_offset.saturating_add(meta.sub_offset as u64),
                                    dirty_len,
                                ));
                            }
                        } else {
                            for &(rel_off, span_len) in &group.dirty_spans {
                                let clamped = span_len.min(meta.span_len.saturating_sub(rel_off));
                                if clamped > 0 {
                                    resident_writable_ssbos.push((
                                        group.readback_binding,
                                        meta.content_id,
                                        meta.buf_offset.saturating_add(rel_off as u64),
                                        clamped,
                                    ));
                                }
                            }
                        }
                    }
                    continue;
                }
                let group_len = u64::try_from(group.bytes.len())
                    .map_err(|_| E::RecorderStateViolation("ssbo_range_overflow"))?;
                validate_shared_ssbo_group_bounds(group_len, &group.members, min_ssbo_align)?;
                let buf = if group.writable {
                    match take_pooled_buffer(&mut self.compute_state.ssbo_readback_pool, group_len)
                    {
                        Some(b) => b,
                        None => VkBufferEntry::create_readback(
                            ctx,
                            group_len,
                            vk::BufferUsageFlags::STORAGE_BUFFER,
                        )?,
                    }
                } else {
                    match take_pooled_buffer(&mut self.compute_state.ssbo_upload_pool, group_len) {
                        Some(b) => b,
                        None => VkBufferEntry::create(
                            ctx,
                            group_len,
                            vk::BufferUsageFlags::STORAGE_BUFFER,
                            HOST_VISIBLE_COHERENT,
                            true,
                        )?,
                    }
                };
                let vk_buf = buf.buffer;
                buf.write_host(ctx, &group.bytes)?;
                inline_ssbo_bufs.push((
                    group.readback_binding,
                    buf,
                    group.bytes.len(),
                    group.writable,
                ));
                for &(_, binding, offset, range) in &group.members {
                    ssbo_descs.push((binding, vk_buf, offset, range));
                }
            }
            let id_swiz = [
                vk::ComponentSwizzle::IDENTITY,
                vk::ComponentSwizzle::IDENTITY,
                vk::ComponentSwizzle::IDENTITY,
                vk::ComponentSwizzle::IDENTITY,
            ];
            for img in &req.storage_images {
                if img.is_texel_buffer {
                    let tb = crate::kepler_compute_sink::TransientTexelBuffer::create(
                        ctx,
                        img.binding,
                        img.vk_format,
                        &img.pixels,
                        img.writable,
                    )?;
                    inline_texel_bufs.push(tb);
                    continue;
                }
                if let Some(ref surface_key) = img.resident_surface {
                    let view_type = match img.target {
                        viberden_shader::TexTarget::Color3D => vk::ImageViewType::TYPE_3D,
                        viberden_shader::TexTarget::ColorArray2D => {
                            vk::ImageViewType::TYPE_2D_ARRAY
                        }
                        _ => vk::ImageViewType::TYPE_2D,
                    };
                    let entry = self
                        .resident_surfaces
                        .get_mut(surface_key)
                        .ok_or_else(finished_err)?;
                    let view = entry.get_or_create_view(
                        dev,
                        (
                            img.vk_format,
                            vk::ImageAspectFlags::COLOR,
                            id_swiz,
                            view_type,
                        ),
                    )?;
                    self.resident_surfaces.touch(surface_key);
                    resident_storage_views.push((
                        img.binding,
                        surface_key.clone(),
                        view,
                        img.writable,
                    ));
                } else {
                    let ti = create_transient_image_pooled(
                        ctx,
                        &TransientImageDesc {
                            target: img.target,
                            vk_format: img.vk_format,
                            aspect: vk::ImageAspectFlags::COLOR,
                            width: img.width,
                            height: img.height,
                            depth: img.depth,
                            array_layers: img.array_layers,
                            mip_levels: 1,
                            usage: STORAGE_IMG_USAGE,
                            swizzle: id_swiz,
                            sampler_cfg: None,
                            mip_regions: &[],
                            pixels: &img.pixels,
                            binding: img.binding,
                            writable: img.writable,
                            metadata_only: false,
                        },
                        Some(&mut self.compute_state.image_pool),
                        Some(&mut self.compute_state.img_upload_staging_pool),
                        Some(&mut self.compute_state.img_readback_staging_pool),
                    )?;
                    inline_storage_imgs.push(ti);
                }
            }
            for (tex_idx, tex) in req.sampled_textures.iter().enumerate() {
                if tex.is_texel_buffer {
                    let tb = crate::kepler_compute_sink::TransientTexelBuffer::create_uniform(
                        ctx,
                        tex.binding,
                        tex.vk_format,
                        &tex.pixels,
                        tex.metadata_only.then_some(tex.width),
                    )?;
                    inline_uniform_texel_bufs.push(tb);
                    continue;
                }
                if tex.resident_assemble.is_some()
                    || (tex.resident_surface.is_none()
                        && (tex.content_id != 0 || tex.metadata_only))
                {
                    continue;
                }
                if let Some(ref surface_key) = tex.resident_surface {
                    let sampler = resident_sampled_samplers
                        .get(tex_idx)
                        .and_then(|s| *s)
                        .ok_or_else(finished_err)?;
                    let view_type = match tex.target {
                        viberden_shader::TexTarget::Color3D => vk::ImageViewType::TYPE_3D,
                        viberden_shader::TexTarget::ColorArray2D => {
                            vk::ImageViewType::TYPE_2D_ARRAY
                        }
                        _ => vk::ImageViewType::TYPE_2D,
                    };
                    let entry = self
                        .resident_surfaces
                        .get_mut(surface_key)
                        .ok_or_else(finished_err)?;
                    let view = entry.get_or_create_view(
                        dev,
                        (tex.vk_format, tex.aspect, tex.swizzle, view_type),
                    )?;
                    let is_also_storage = resident_storage_views
                        .iter()
                        .any(|(_, k, _, _)| k == surface_key);
                    let layout = if is_also_storage || self.use_general_resident_layout {
                        Lay::GENERAL
                    } else if entry.key.is_depth_stencil {
                        Lay::DEPTH_STENCIL_READ_ONLY_OPTIMAL
                    } else {
                        Lay::SHADER_READ_ONLY_OPTIMAL
                    };
                    let aspect_all = if entry.key.is_depth_stencil {
                        if entry.base_format == vk::Format::D32_SFLOAT {
                            vk::ImageAspectFlags::DEPTH
                        } else {
                            vk::ImageAspectFlags::DEPTH.bitor(vk::ImageAspectFlags::STENCIL)
                        }
                    } else {
                        vk::ImageAspectFlags::COLOR
                    };
                    self.resident_surfaces.touch(surface_key);
                    resident_sampled_views.push((
                        tex.binding,
                        surface_key.clone(),
                        view,
                        sampler,
                        layout,
                        aspect_all,
                    ));
                    continue;
                }
                let ti = create_transient_image_pooled(
                    ctx,
                    &TransientImageDesc {
                        target: tex.target,
                        vk_format: tex.vk_format,
                        aspect: tex.aspect,
                        width: tex.width,
                        height: tex.height,
                        depth: tex.depth,
                        array_layers: tex.array_layers,
                        mip_levels: tex.mip_levels,
                        usage: SAMPLED_IMG_USAGE,
                        swizzle: tex.swizzle,
                        sampler_cfg: Some(tex.sampler),
                        mip_regions: &tex.mip_regions,
                        pixels: &tex.pixels,
                        binding: tex.binding,
                        writable: false,
                        metadata_only: tex.metadata_only,
                    },
                    Some(&mut self.compute_state.image_pool),
                    Some(&mut self.compute_state.img_upload_staging_pool),
                    Some(&mut self.compute_state.img_readback_staging_pool),
                )?;
                inline_sampled_imgs.push(ti);
            }

            let mut pool_sizes = Vec::new();
            let total_simgs = resident_storage_views
                .len()
                .saturating_add(inline_storage_imgs.len());
            let total_sampled = resident_sampled_views
                .len()
                .saturating_add(resident_static_sampled_views.len())
                .saturating_add(inline_sampled_imgs.len());
            for (ty, count) in [
                (vk::DescriptorType::UNIFORM_BUFFER, ubo_descs.len()),
                (vk::DescriptorType::STORAGE_BUFFER, ssbo_descs.len()),
                (vk::DescriptorType::STORAGE_IMAGE, total_simgs),
                (
                    vk::DescriptorType::STORAGE_TEXEL_BUFFER,
                    inline_texel_bufs.len(),
                ),
                (vk::DescriptorType::COMBINED_IMAGE_SAMPLER, total_sampled),
                (
                    vk::DescriptorType::UNIFORM_TEXEL_BUFFER,
                    inline_uniform_texel_bufs.len(),
                ),
            ] {
                if count > 0 {
                    pool_sizes.push(vk::DescriptorPoolSize {
                        ty,
                        descriptor_count: u32::try_from(count).unwrap_or(1),
                    });
                }
            }
            if pool_sizes.is_empty() {
                return Ok((vk::DescriptorPool::null(), vk::DescriptorSet::null()));
            }
            // Fast path: allocate from the batch-reusable descriptor pool to avoid per-dispatch
            // `vkCreateDescriptorPool` / `vkDestroyDescriptorPool` overhead.
            if self.reusable_desc_pool != vk::DescriptorPool::null() {
                let alloc_info = vk::DescriptorSetAllocateInfo::default()
                    .descriptor_pool(self.reusable_desc_pool)
                    .set_layouts(std::slice::from_ref(&set_layout));
                // SAFETY: `self.reusable_desc_pool` and `set_layout` are live handles on `dev`.
                if let Ok(sets) = unsafe { dev.allocate_descriptor_sets(&alloc_info) }
                    && let Some(&set) = sets.first()
                {
                    return Ok((vk::DescriptorPool::null(), set));
                }
            }
            let pool_info = vk::DescriptorPoolCreateInfo::default()
                .max_sets(1)
                .pool_sizes(&pool_sizes);
            // SAFETY: `dev` is live and `pool_sizes` is non-empty.
            let desc_pool = unsafe { dev.create_descriptor_pool(&pool_info, None) }
                .map_err(|e| vk_err("vkCreateDescriptorPool", e))?;
            let alloc_info = vk::DescriptorSetAllocateInfo::default()
                .descriptor_pool(desc_pool)
                .set_layouts(std::slice::from_ref(&set_layout));
            // SAFETY: `desc_pool` and `set_layout` are live handles on `dev`.
            let sets = match unsafe { dev.allocate_descriptor_sets(&alloc_info) } {
                Ok(s) => s,
                Err(e) => {
                    // SAFETY: `desc_pool` was just created and is unreferenced.
                    unsafe { dev.destroy_descriptor_pool(desc_pool, None) };
                    return Err(vk_err("vkAllocateDescriptorSets", e));
                }
            };
            let Some(&set) = sets.first() else {
                // SAFETY: `desc_pool` was just created and is unreferenced.
                unsafe { dev.destroy_descriptor_pool(desc_pool, None) };
                return Err(vk_err(
                    "vkAllocateDescriptorSets",
                    vk::Result::ERROR_INITIALIZATION_FAILED,
                ));
            };
            Ok((desc_pool, set))
        })();

        let (desc_pool, desc_set) = match setup_res {
            Ok(p) => p,
            Err(e) => {
                if let Some(ctx) = self.context.as_ref() {
                    for (_, b, _, _) in inline_ssbo_bufs {
                        b.destroy(ctx);
                    }
                    for img in inline_storage_imgs {
                        img.destroy(ctx);
                    }
                    for tb in inline_texel_bufs {
                        tb.destroy(ctx);
                    }
                    for tb in inline_uniform_texel_bufs {
                        tb.destroy(ctx);
                    }
                    for img in inline_sampled_imgs {
                        img.destroy(ctx);
                    }
                    transient.destroy(ctx);
                }
                return Err(e);
            }
        };

        // 4. Write descriptor set and record compute dispatch into the active 3D command buffer.
        if desc_set != vk::DescriptorSet::null() {
            let ctx = self.context.as_ref().ok_or_else(finished_err)?;
            let (_, dev) = dev_handles(ctx)?;
            let set = desc_set;
            let mut buf_infos =
                Vec::with_capacity(ubo_descs.len().saturating_add(ssbo_descs.len()));
            for &(_, buffer, offset, range) in &ubo_descs {
                buf_infos.push(
                    vk::DescriptorBufferInfo::default()
                        .buffer(buffer)
                        .offset(offset)
                        .range(range),
                );
            }
            for &(_, buffer, offset, range) in &ssbo_descs {
                buf_infos.push(
                    vk::DescriptorBufferInfo::default()
                        .buffer(buffer)
                        .offset(offset)
                        .range(range),
                );
            }
            let mut img_infos = Vec::with_capacity(
                resident_storage_views
                    .len()
                    .saturating_add(inline_storage_imgs.len())
                    .saturating_add(resident_sampled_views.len())
                    .saturating_add(resident_static_sampled_views.len())
                    .saturating_add(inline_sampled_imgs.len()),
            );
            for &(_, _, view, _) in &resident_storage_views {
                img_infos.push(
                    vk::DescriptorImageInfo::default()
                        .image_view(view)
                        .image_layout(Lay::GENERAL),
                );
            }
            for img in &inline_storage_imgs {
                img_infos.push(
                    vk::DescriptorImageInfo::default()
                        .image_view(img.view)
                        .image_layout(Lay::GENERAL),
                );
            }
            for &(_, _, view, sampler, layout, _) in &resident_sampled_views {
                img_infos.push(
                    vk::DescriptorImageInfo::default()
                        .sampler(sampler)
                        .image_view(view)
                        .image_layout(layout),
                );
            }
            for &(_, view, sampler) in &resident_static_sampled_views {
                img_infos.push(
                    vk::DescriptorImageInfo::default()
                        .sampler(sampler)
                        .image_view(view)
                        .image_layout(Lay::SHADER_READ_ONLY_OPTIMAL),
                );
            }
            for img in &inline_sampled_imgs {
                img_infos.push(
                    vk::DescriptorImageInfo::default()
                        .sampler(img.sampler.unwrap_or(vk::Sampler::null()))
                        .image_view(img.view)
                        .image_layout(Lay::SHADER_READ_ONLY_OPTIMAL),
                );
            }
            let mut writes = Vec::new();
            let mut next_buf_info = buf_infos.iter();
            for &(binding, _, _, _) in &ubo_descs {
                if let Some(info) = next_buf_info.next() {
                    writes.push(
                        vk::WriteDescriptorSet::default()
                            .dst_set(set)
                            .dst_binding(binding)
                            .descriptor_type(vk::DescriptorType::UNIFORM_BUFFER)
                            .buffer_info(std::slice::from_ref(info)),
                    );
                }
            }
            for &(binding, _, _, _) in &ssbo_descs {
                if let Some(info) = next_buf_info.next() {
                    writes.push(
                        vk::WriteDescriptorSet::default()
                            .dst_set(set)
                            .dst_binding(binding)
                            .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                            .buffer_info(std::slice::from_ref(info)),
                    );
                }
            }
            let mut next_img_info = img_infos.iter();
            for &(binding, _, _, _) in &resident_storage_views {
                if let Some(info) = next_img_info.next() {
                    writes.push(
                        vk::WriteDescriptorSet::default()
                            .dst_set(set)
                            .dst_binding(binding)
                            .descriptor_type(vk::DescriptorType::STORAGE_IMAGE)
                            .image_info(std::slice::from_ref(info)),
                    );
                }
            }
            for img in &inline_storage_imgs {
                if let Some(info) = next_img_info.next() {
                    writes.push(
                        vk::WriteDescriptorSet::default()
                            .dst_set(set)
                            .dst_binding(img.binding)
                            .descriptor_type(vk::DescriptorType::STORAGE_IMAGE)
                            .image_info(std::slice::from_ref(info)),
                    );
                }
            }
            for tb in &inline_texel_bufs {
                writes.push(
                    vk::WriteDescriptorSet::default()
                        .dst_set(set)
                        .dst_binding(tb.binding)
                        .descriptor_type(vk::DescriptorType::STORAGE_TEXEL_BUFFER)
                        .texel_buffer_view(std::slice::from_ref(&tb.view)),
                );
            }
            for &(binding, _, _, _, _, _) in &resident_sampled_views {
                if let Some(info) = next_img_info.next() {
                    writes.push(
                        vk::WriteDescriptorSet::default()
                            .dst_set(set)
                            .dst_binding(binding)
                            .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
                            .image_info(std::slice::from_ref(info)),
                    );
                }
            }
            for &(binding, _, _) in &resident_static_sampled_views {
                if let Some(info) = next_img_info.next() {
                    writes.push(
                        vk::WriteDescriptorSet::default()
                            .dst_set(set)
                            .dst_binding(binding)
                            .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
                            .image_info(std::slice::from_ref(info)),
                    );
                }
            }
            for img in &inline_sampled_imgs {
                if let Some(info) = next_img_info.next() {
                    writes.push(
                        vk::WriteDescriptorSet::default()
                            .dst_set(set)
                            .dst_binding(img.binding)
                            .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
                            .image_info(std::slice::from_ref(info)),
                    );
                }
            }
            for tb in &inline_uniform_texel_bufs {
                writes.push(
                    vk::WriteDescriptorSet::default()
                        .dst_set(set)
                        .dst_binding(tb.binding)
                        .descriptor_type(vk::DescriptorType::UNIFORM_TEXEL_BUFFER)
                        .texel_buffer_view(std::slice::from_ref(&tb.view)),
                );
            }
            // SAFETY: `set` and all descriptor info slices live across `vkUpdateDescriptorSets`.
            unsafe { dev.update_descriptor_sets(&writes, &[]) };
        }

        let cb = self.acquire_batched_command_buffer()?;
        {
            let ctx = self.context.as_ref().ok_or_else(finished_err)?;
            let (_, dev) = dev_handles(ctx)?;
            let dev = dev.clone();
            self.end_active_render_pass(&dev, cb);
        }
        let prof_haz_mask: u32;
        {
            // Hazard-tracked compute barrier: emit COMPUTE->COMPUTE|TRANSFER only when this
            // dispatch reads or writes a surface/SSBO dirtied by an earlier compute dispatch
            // (or binds the bindless heap while a compute-written surface is pending).
            let haz_inline = self.cp_dirty_any_inline;
            let haz_gfx = self.gfx_wrote_general_surface;
            let haz_heap = heap_set.is_some()
                && !self.cp_dirty_surfaces.is_empty()
                && self.bindless_heap.as_ref().is_some_and(|h| {
                    self.cp_dirty_surfaces.iter().any(|k| {
                        self.resident_surfaces
                            .get(k)
                            .is_some_and(|e| e.views.values().any(|v| h.active_contains_view(*v)))
                    })
                });
            let haz_rsimg = !self.cp_dirty_surfaces.is_empty()
                && resident_storage_views
                    .iter()
                    .any(|(_, k, _, _)| self.cp_dirty_surfaces.contains(k));
            let haz_rsamp = !self.cp_dirty_surfaces.is_empty()
                && resident_sampled_views
                    .iter()
                    .any(|(_, k, _, _, _, _)| self.cp_dirty_surfaces.contains(k));
            let haz_mip = !self.cp_dirty_surfaces.is_empty()
                && cp_mip_chain_copies
                    .iter()
                    .any(|(k, ..)| self.cp_dirty_surfaces.contains(k));
            let haz_ssbo = !self.cp_dirty_ssbos.is_empty()
                && (req.ssbos.iter().any(|(_, s, _)| {
                    matches!(
                        s,
                        ResidentComputeSsboSlice::Resident { content_id, .. }
                            if self.cp_dirty_ssbos.contains(content_id)
                    )
                }) || req.shared_ssbos.iter().any(|g| {
                    g.resident
                        .is_some_and(|m| self.cp_dirty_ssbos.contains(&m.content_id))
                }) || req.ubos.iter().any(|(_, u)| {
                    matches!(
                        u,
                        ResidentComputeUbo::ResidentSsbo { content_id, .. }
                            if self.cp_dirty_ssbos.contains(content_id)
                    )
                }));
            prof_haz_mask = (u32::from(haz_inline))
                | (u32::from(haz_gfx) << 1)
                | (u32::from(haz_heap) << 2)
                | (u32::from(haz_rsimg) << 3)
                | (u32::from(haz_rsamp) << 4)
                | (u32::from(haz_mip) << 5)
                | (u32::from(haz_ssbo) << 6);
            let cp_hazard = prof_haz_mask != 0;
            if cp_hazard {
                let ctx = self.context.as_ref().ok_or_else(finished_err)?;
                let (_, dev) = dev_handles(ctx)?;
                let dev = dev.clone();
                self.flush_pending_cp_barriers(
                    &dev,
                    cb,
                    Stg::COMPUTE_SHADER.bitor(Stg::TRANSFER),
                    Acc::SHADER_READ
                        .bitor(Acc::SHADER_WRITE)
                        .bitor(Acc::UNIFORM_READ)
                        .bitor(Acc::TRANSFER_READ)
                        .bitor(Acc::TRANSFER_WRITE),
                );
            }
            let has_writable_res_ssbo = req
                .ssbos
                .iter()
                .any(|(_, s, w)| *w && matches!(s, ResidentComputeSsboSlice::Resident { .. }))
                || req
                    .shared_ssbos
                    .iter()
                    .any(|g| g.writable && g.resident.is_some());
            if self.gfx_read_ssbo_as_geom && has_writable_res_ssbo {
                let ctx = self.context.as_ref().ok_or_else(finished_err)?;
                let (_, dev) = dev_handles(ctx)?;
                // SAFETY: `cb` is recording outside any render pass (`end_active_render_pass` ran above).
                // Execution-only WaR barrier ensures prior 3D vertex/shader fetches finish before compute overwrites SSBOs.
                unsafe {
                    dev.cmd_pipeline_barrier(
                        cb,
                        Stg::VERTEX_INPUT
                            .bitor(Stg::VERTEX_SHADER)
                            .bitor(Stg::FRAGMENT_SHADER),
                        Stg::COMPUTE_SHADER,
                        vk::DependencyFlags::empty(),
                        &[],
                        &[],
                        &[],
                    );
                }
                self.gfx_read_ssbo_as_geom = false;
            }
            if self.general_transfer_read_pending
                && resident_storage_views.iter().any(|(_, _, _, w)| *w)
            {
                let ctx = self.context.as_ref().ok_or_else(finished_err)?;
                let (_, dev) = dev_handles(ctx)?;
                // SAFETY: `cb` is recording outside any render pass. Execution-only WaR barrier
                // ensures prior `vkCmdCopyImage` reads from `GENERAL` surfaces complete before
                // compute overwrites any resident storage image.
                unsafe {
                    dev.cmd_pipeline_barrier(
                        cb,
                        Stg::TRANSFER,
                        Stg::COMPUTE_SHADER,
                        vk::DependencyFlags::empty(),
                        &[],
                        &[],
                        &[],
                    );
                }
                self.general_transfer_read_pending = false;
            }
        }
        {
            let ctx = self.context.as_ref().ok_or_else(finished_err)?;
            let (_, dev) = dev_handles(ctx)?;

            // Record incremental SSBO patches before dispatch.
            if !ssbo_patch_copies.is_empty() {
                let mut patched_bufs: Vec<vk::Buffer> = Vec::with_capacity(ssbo_patch_copies.len());
                for c in &ssbo_patch_copies {
                    if !patched_bufs.contains(&c.dst_buf) {
                        patched_bufs.push(c.dst_buf);
                    }
                }
                let shader_stages = Stg::VERTEX_SHADER
                    .bitor(Stg::FRAGMENT_SHADER)
                    .bitor(Stg::COMPUTE_SHADER);
                let pre_bars: Vec<vk::BufferMemoryBarrier<'_>> = patched_bufs
                    .iter()
                    .map(|&buf| {
                        vk::BufferMemoryBarrier::default()
                            .src_access_mask(
                                Acc::SHADER_READ
                                    .bitor(Acc::SHADER_WRITE)
                                    .bitor(Acc::UNIFORM_READ),
                            )
                            .dst_access_mask(Acc::TRANSFER_WRITE)
                            .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                            .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                            .buffer(buf)
                            .offset(0)
                            .size(vk::WHOLE_SIZE)
                    })
                    .collect();
                // SAFETY: `cb` is recording outside any render pass and every `buf` is live.
                unsafe {
                    dev.cmd_pipeline_barrier(
                        cb,
                        shader_stages,
                        Stg::TRANSFER,
                        vk::DependencyFlags::empty(),
                        &[],
                        &pre_bars,
                        &[],
                    );
                }
                for c in &ssbo_patch_copies {
                    let region = [vk::BufferCopy {
                        src_offset: c.src_off,
                        dst_offset: c.dst_off,
                        size: c.size,
                    }];
                    // SAFETY: `src_buf` and `dst_buf` are live and ranges are bounds-checked.
                    unsafe { dev.cmd_copy_buffer(cb, c.src_buf, c.dst_buf, &region) };
                }
                let post_bars: Vec<vk::BufferMemoryBarrier<'_>> = patched_bufs
                    .iter()
                    .map(|&buf| {
                        vk::BufferMemoryBarrier::default()
                            .src_access_mask(Acc::TRANSFER_WRITE)
                            .dst_access_mask(
                                Acc::SHADER_READ
                                    .bitor(Acc::SHADER_WRITE)
                                    .bitor(Acc::UNIFORM_READ)
                                    .bitor(Acc::TRANSFER_READ),
                            )
                            .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                            .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                            .buffer(buf)
                            .offset(0)
                            .size(vk::WHOLE_SIZE)
                    })
                    .collect();
                // SAFETY: `cb` is recording outside any render pass; publishes transfer writes.
                unsafe {
                    dev.cmd_pipeline_barrier(
                        cb,
                        Stg::TRANSFER,
                        shader_stages.bitor(Stg::TRANSFER),
                        vk::DependencyFlags::empty(),
                        &[],
                        &post_bars,
                        &[],
                    );
                }
            }
            // Snapshot any unaligned or self-aliased resident-SSBO UBOs GPU-to-GPU before dispatch.
            if !ubo_gpu_copies.is_empty() {
                for &(src_buf, src_off, dst_buf, size) in &ubo_gpu_copies {
                    let region = [vk::BufferCopy {
                        src_offset: src_off,
                        dst_offset: 0,
                        size,
                    }];
                    // SAFETY: `src_buf` and `dst_buf` are live and ranges are bounds-checked.
                    unsafe { dev.cmd_copy_buffer(cb, src_buf, dst_buf, &region) };
                }
                let ubo_bars: Vec<vk::BufferMemoryBarrier<'_>> = ubo_gpu_copies
                    .iter()
                    .map(|&(_, _, dst_buf, size)| {
                        vk::BufferMemoryBarrier::default()
                            .src_access_mask(Acc::TRANSFER_WRITE)
                            .dst_access_mask(Acc::UNIFORM_READ)
                            .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                            .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                            .buffer(dst_buf)
                            .offset(0)
                            .size(size)
                    })
                    .collect();
                // SAFETY: `cb` is recording outside any render pass; publishes UBO copy writes.
                unsafe {
                    dev.cmd_pipeline_barrier(
                        cb,
                        Stg::TRANSFER,
                        Stg::COMPUTE_SHADER,
                        vk::DependencyFlags::empty(),
                        &[],
                        &ubo_bars,
                        &[],
                    );
                }
            }

            // Upload initial pixels for any newly-promoted resident storage images.
            for (key, buf, w, h, d, layers) in &rsi_upload_bufs {
                let entry = self
                    .resident_surfaces
                    .get_mut(key)
                    .ok_or_else(finished_err)?;
                cmd_resident_surface_barrier_layers(
                    dev,
                    cb,
                    entry.image,
                    vk::ImageAspectFlags::COLOR,
                    *layers,
                    entry.current_layout,
                    Lay::TRANSFER_DST_OPTIMAL,
                );
                let copy = [vk::BufferImageCopy::default()
                    .image_subresource(vk::ImageSubresourceLayers {
                        aspect_mask: vk::ImageAspectFlags::COLOR,
                        mip_level: 0,
                        base_array_layer: 0,
                        layer_count: *layers,
                    })
                    .image_extent(vk::Extent3D {
                        width: *w,
                        height: *h,
                        depth: *d,
                    })];
                // SAFETY: `cb` is recording outside a render pass; `buf` and `entry.image` are valid.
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

            // Transition resident VRAM storage images into `GENERAL` only on layout change;
            // same-layout compute-to-compute hazards are handled by `cp_dirty_surfaces` above.
            for (_, surface_key, _, _) in &resident_storage_views {
                let entry = self
                    .resident_surfaces
                    .get_mut(surface_key)
                    .ok_or_else(finished_err)?;
                if entry.current_layout != Lay::GENERAL {
                    cmd_resident_surface_barrier_layers(
                        dev,
                        cb,
                        entry.image,
                        vk::ImageAspectFlags::COLOR,
                        entry.key.array_layers.max(1),
                        entry.current_layout,
                        Lay::GENERAL,
                    );
                    entry.current_layout = Lay::GENERAL;
                }
            }

            // Assemble any multi-mip 2D / 6-face cubemap resident sampled textures GPU-to-GPU.
            for (
                src_key,
                dst_img,
                aspect_all,
                dst_layer,
                dst_mip,
                w,
                h,
                old_dst_layout,
                target_layout,
            ) in &cp_mip_chain_copies
            {
                let (src_image, src_layout) = {
                    let entry = self
                        .resident_surfaces
                        .get_mut(src_key)
                        .ok_or_else(finished_err)?;
                    if entry.current_layout == Lay::GENERAL {
                        self.general_transfer_read_pending = true;
                        (entry.image, Lay::GENERAL)
                    } else {
                        cmd_resident_surface_barrier(
                            dev,
                            cb,
                            entry.image,
                            *aspect_all,
                            entry.current_layout,
                            Lay::TRANSFER_SRC_OPTIMAL,
                        );
                        entry.current_layout = Lay::TRANSFER_SRC_OPTIMAL;
                        (entry.image, Lay::TRANSFER_SRC_OPTIMAL)
                    }
                };
                cmd_resident_surface_barrier_mip(
                    dev,
                    cb,
                    *dst_img,
                    *aspect_all,
                    *dst_mip,
                    *dst_layer,
                    *old_dst_layout,
                    Lay::TRANSFER_DST_OPTIMAL,
                );
                let src_sub = vk::ImageSubresourceLayers {
                    aspect_mask: *aspect_all,
                    mip_level: 0,
                    base_array_layer: 0,
                    layer_count: 1,
                };
                let dst_sub = vk::ImageSubresourceLayers {
                    aspect_mask: *aspect_all,
                    mip_level: *dst_mip,
                    base_array_layer: *dst_layer,
                    layer_count: 1,
                };
                let region = [vk::ImageCopy::default()
                    .src_subresource(src_sub)
                    .dst_subresource(dst_sub)
                    .extent(vk::Extent3D {
                        width: *w,
                        height: *h,
                        depth: 1,
                    })];
                // SAFETY: `src_image` (mip 0) is in `src_layout` (`GENERAL` or `TRANSFER_SRC_OPTIMAL`),
                // `dst_img` (`dst_layer`, `dst_mip`) is `TRANSFER_DST_OPTIMAL`, matching format and extent.
                unsafe {
                    dev.cmd_copy_image(
                        cb,
                        src_image,
                        src_layout,
                        *dst_img,
                        Lay::TRANSFER_DST_OPTIMAL,
                        &region,
                    );
                }
                cmd_resident_surface_barrier_mip(
                    dev,
                    cb,
                    *dst_img,
                    *aspect_all,
                    *dst_mip,
                    *dst_layer,
                    Lay::TRANSFER_DST_OPTIMAL,
                    *target_layout,
                );
            }

            // Upload any newly-cached static read-only compute sampled textures.
            if !cp_static_tex_uploads.is_empty() {
                let ctx = self.context.as_ref().ok_or_else(finished_err)?;
                Self::record_fused_tex_uploads(
                    &mut self.astc_gpu,
                    ctx,
                    dev,
                    cb,
                    &cp_static_tex_uploads,
                    &mut transient,
                )?;
            }

            // Transition resident VRAM sampled textures into their sampled layout (zero landing!).
            for (_, surface_key, _, _, target_layout, aspect_all) in &resident_sampled_views {
                let entry = self
                    .resident_surfaces
                    .get_mut(surface_key)
                    .ok_or_else(finished_err)?;
                if entry.current_layout != *target_layout {
                    cmd_resident_surface_barrier_layers(
                        dev,
                        cb,
                        entry.image,
                        *aspect_all,
                        entry.key.array_layers.max(1),
                        entry.current_layout,
                        *target_layout,
                    );
                    entry.current_layout = *target_layout;
                }
            }

            // Upload any inline storage images & sampled textures.
            for (img, final_layout, final_access) in inline_storage_imgs
                .iter()
                .map(|i| (i, Lay::GENERAL, SHADER_READ_WRITE_ACCESS))
                .chain(
                    inline_sampled_imgs
                        .iter()
                        .map(|i| (i, Lay::SHADER_READ_ONLY_OPTIMAL, Acc::SHADER_READ)),
                )
            {
                if img.metadata_only {
                    cmd_image_layout_barrier(
                        dev,
                        cb,
                        img.image,
                        ImageBarrierSpec {
                            old_layout: Lay::UNDEFINED,
                            new_layout: final_layout,
                            src_stage: Stg::TOP_OF_PIPE,
                            src_access: Acc::empty(),
                            dst_stage: Stg::COMPUTE_SHADER,
                            dst_access: final_access,
                            aspect: img.aspect,
                            mip_levels: img.mip_levels,
                            array_layers: img.array_layers,
                        },
                    );
                    continue;
                }
                let Some(staging) = img.staging.as_ref() else {
                    continue;
                };
                cmd_image_layout_barrier(
                    dev,
                    cb,
                    img.image,
                    ImageBarrierSpec {
                        old_layout: Lay::UNDEFINED,
                        new_layout: Lay::TRANSFER_DST_OPTIMAL,
                        src_stage: Stg::TOP_OF_PIPE,
                        src_access: Acc::empty(),
                        dst_stage: Stg::TRANSFER,
                        dst_access: Acc::TRANSFER_WRITE,
                        aspect: img.aspect,
                        mip_levels: img.mip_levels,
                        array_layers: img.array_layers,
                    },
                );
                let copies: Vec<vk::BufferImageCopy> = if img.mip_regions.is_empty() {
                    vec![
                        vk::BufferImageCopy::default()
                            .image_subresource(vk::ImageSubresourceLayers {
                                aspect_mask: img.aspect,
                                mip_level: 0,
                                base_array_layer: 0,
                                layer_count: img.array_layers.max(1),
                            })
                            .image_extent(vk::Extent3D {
                                width: img.width,
                                height: img.height,
                                depth: img.depth,
                            }),
                    ]
                } else {
                    img.mip_regions
                        .iter()
                        .map(|reg| {
                            vk::BufferImageCopy::default()
                                .buffer_offset(reg.buffer_offset)
                                .buffer_row_length(reg.buffer_row_length)
                                .buffer_image_height(reg.buffer_image_height)
                                .image_subresource(vk::ImageSubresourceLayers {
                                    aspect_mask: img.aspect,
                                    mip_level: reg.mip_level,
                                    base_array_layer: 0,
                                    layer_count: img.array_layers.max(1),
                                })
                                .image_extent(vk::Extent3D {
                                    width: reg.width.max(1),
                                    height: reg.height.max(1),
                                    depth: reg.depth.max(1),
                                })
                        })
                        .collect()
                };
                // SAFETY: `cb` is recording; `staging.buffer` and `img.image` are valid.
                unsafe {
                    dev.cmd_copy_buffer_to_image(
                        cb,
                        staging.buffer,
                        img.image,
                        Lay::TRANSFER_DST_OPTIMAL,
                        &copies,
                    );
                }
                cmd_image_layout_barrier(
                    dev,
                    cb,
                    img.image,
                    ImageBarrierSpec {
                        old_layout: Lay::TRANSFER_DST_OPTIMAL,
                        new_layout: final_layout,
                        src_stage: Stg::TRANSFER,
                        src_access: Acc::TRANSFER_WRITE,
                        dst_stage: Stg::COMPUTE_SHADER,
                        dst_access: final_access,
                        aspect: img.aspect,
                        mip_levels: img.mip_levels,
                        array_layers: img.array_layers,
                    },
                );
            }

            // SAFETY: `cb` is recording outside any render pass and `pipeline` belongs to `dev`.
            unsafe { dev.cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, pipeline) };
            if desc_set != vk::DescriptorSet::null() {
                // SAFETY: `desc_set` matches `pipeline_layout` set 0.
                unsafe {
                    dev.cmd_bind_descriptor_sets(
                        cb,
                        vk::PipelineBindPoint::COMPUTE,
                        pipeline_layout,
                        0,
                        std::slice::from_ref(&desc_set),
                        &[],
                    );
                }
            }
            if let Some(hset) = heap_set {
                // SAFETY: `pipeline_layout` includes the bindless heap layout at set 1 and
                // `hset` is owned by `self.bindless_heap` for the lifetime of this batch.
                unsafe {
                    dev.cmd_bind_descriptor_sets(
                        cb,
                        vk::PipelineBindPoint::COMPUTE,
                        pipeline_layout,
                        viberden_shader::BINDLESS_HEAP_SET,
                        std::slice::from_ref(&hset),
                        &[],
                    );
                }
                if let Some(heap) = self.bindless_heap.as_mut() {
                    heap.mark_pending_used();
                }
            }
            // Optional hardware GPU timestamp profiling (`VIBERDEN_GPU_PROFILE=1`).
            let submit = self.perf.vk_submits.load(Ordering::Relaxed);
            let prof_span = if self.gpu_profiler.profiles_dispatches(submit) {
                self.gpu_profiler.begin(ctx, cb)?
            } else {
                None
            };
            if let Some(span) = prof_span {
                let simg_info = if let Some(im) = inline_storage_imgs.first() {
                    format!(
                        "inline_simg={}x{}x{}x{} bytes={} wr={}",
                        im.width, im.height, im.depth, im.array_layers, im.byte_len, im.writable
                    )
                } else {
                    String::new()
                };
                let rsimg_key0 = resident_storage_views.first().map_or(0u64, |(_, k, _, _)| {
                    k.phys_ranges.first().map_or(0, |&(p, _)| p)
                });
                self.gpu_profiler.label(
                        span,
                        format!(
                            "CP hash={pipe_hash_u64:#018x} grid={:?} spv_w={} ssbo={} rsimg={} haz={:#x} mip={} isamp={} rsamp={} heap={} key0={:#x} {simg_info}",
                            req.grid,
                            req.spirv.len(),
                            ssbo_descs.len(),
                            resident_storage_views.len(),
                            prof_haz_mask,
                            cp_mip_chain_copies.len(),
                            inline_sampled_imgs.len(),
                            resident_sampled_views.len(),
                            u8::from(heap_set.is_some()),
                            rsimg_key0,
                        ),
                    );
            }

            // SAFETY: Grid dimensions were validated against compute limits.
            unsafe { dev.cmd_dispatch(cb, req.grid[0], req.grid[1], req.grid[2]) };

            if let Some(span) = prof_span {
                self.gpu_profiler.end(dev, cb, span);
            }

            // Record compute writes for hazard-tracked barriers instead of unconditionally
            // stalling every subsequent independent compute dispatch.
            for (_, surface_key, _, writable) in &resident_storage_views {
                if *writable {
                    self.cp_dirty_surfaces.insert(surface_key.clone());
                }
            }
            for &(_, content_id, _, _) in &resident_writable_ssbos {
                self.cp_dirty_ssbos.insert(content_id);
            }
            if inline_ssbo_bufs.iter().any(|(_, _, _, w)| *w)
                || inline_texel_bufs.iter().any(|tb| tb.writable)
            {
                self.cp_dirty_any_inline = true;
            }
            if inline_texel_bufs.iter().any(|tb| tb.writable) {
                let host_bar = vk::MemoryBarrier::default()
                    .src_access_mask(Acc::SHADER_WRITE)
                    .dst_access_mask(Acc::HOST_READ);
                // SAFETY: `cb` is recording outside a render pass; publishes storage texel buffer
                // writes for host readback.
                unsafe {
                    dev.cmd_pipeline_barrier(
                        cb,
                        Stg::COMPUTE_SHADER,
                        Stg::HOST,
                        vk::DependencyFlags::empty(),
                        std::slice::from_ref(&host_bar),
                        &[],
                        &[],
                    );
                }
            }

            // Copy writable inline storage images to readback staging.
            for img in inline_storage_imgs.iter().filter(|i| i.writable) {
                let Some(staging) = img.staging.as_ref() else {
                    continue;
                };
                cmd_image_layout_barrier(
                    dev,
                    cb,
                    img.image,
                    ImageBarrierSpec {
                        old_layout: Lay::GENERAL,
                        new_layout: Lay::TRANSFER_SRC_OPTIMAL,
                        src_stage: Stg::COMPUTE_SHADER,
                        src_access: Acc::SHADER_WRITE,
                        dst_stage: Stg::TRANSFER,
                        dst_access: Acc::TRANSFER_READ,
                        aspect: img.aspect,
                        mip_levels: img.mip_levels,
                        array_layers: img.array_layers,
                    },
                );
                let region = vk::BufferImageCopy::default()
                    .image_subresource(vk::ImageSubresourceLayers {
                        aspect_mask: img.aspect,
                        mip_level: 0,
                        base_array_layer: 0,
                        layer_count: img.array_layers.max(1),
                    })
                    .image_extent(vk::Extent3D {
                        width: img.width,
                        height: img.height,
                        depth: img.depth,
                    });
                // SAFETY: `cb` is recording; `img.image` and `staging.buffer` are valid.
                unsafe {
                    dev.cmd_copy_image_to_buffer(
                        cb,
                        img.image,
                        Lay::TRANSFER_SRC_OPTIMAL,
                        staging.buffer,
                        std::slice::from_ref(&region),
                    );
                }
                let xfer_bar = vk::MemoryBarrier::default()
                    .src_access_mask(Acc::TRANSFER_WRITE)
                    .dst_access_mask(Acc::HOST_READ);
                // SAFETY: `cb` is recording; publishes transfer write to host read.
                unsafe {
                    dev.cmd_pipeline_barrier(
                        cb,
                        Stg::TRANSFER,
                        Stg::HOST,
                        vk::DependencyFlags::empty(),
                        std::slice::from_ref(&xfer_bar),
                        &[],
                        &[],
                    );
                }
            }
        }

        // 5. Defer into the active pending batch whenever no writable inline SSBOs or writable
        //    inline storage images exist: read-only inline sampled/storage images and buffers are
        //    owned by `pending_transient` and recycled on batch completion; writable resident SSBOs
        //    stay GPU-dirty in `self.resident_ssbos` and land on demand or at end of `submit_gpfifo`.
        let has_wr_inline_ssbo = inline_ssbo_bufs.iter().any(|(_, _, _, w)| *w);
        let has_wr_inline_simg = inline_storage_imgs.iter().any(|i| i.writable)
            || inline_texel_bufs.iter().any(|tb| tb.writable);
        let can_defer_compute =
            !has_wr_inline_ssbo && !has_wr_inline_simg && self.pending_cb.is_some();
        let sync_reason: u8 = if has_wr_inline_ssbo {
            1
        } else if has_wr_inline_simg {
            2
        } else {
            3
        };
        if can_defer_compute {
            for &(_, content_id, dirty_start, dirty_len) in &resident_writable_ssbos {
                self.resident_ssbos
                    .mark_dirty_range(content_id, dirty_start, dirty_len)?;
            }
            let mut any_newly_dirty = false;
            let mut newly_dirty_surfaces = Vec::new();
            for (_, surface_key, _, writable) in &resident_storage_views {
                if *writable && let Some(entry) = self.resident_surfaces.get_mut(surface_key) {
                    let newly = !entry.dirty_on_gpu;
                    entry.dirty_on_gpu = true;
                    entry.producer_gen = entry.producer_gen.saturating_add(1);
                    if newly {
                        any_newly_dirty = true;
                        newly_dirty_surfaces.push((entry.image_id, entry.key.phys_ranges.clone()));
                    }
                }
            }
            if any_newly_dirty {
                self.resident_surfaces.mark_snapshot_changed();
            }
            for (_, b, _, _) in inline_ssbo_bufs {
                self.pending_transient.compute_ssbo_bufs.push(b);
            }
            self.pending_transient
                .compute_transient_images
                .extend(inline_storage_imgs);
            self.pending_transient
                .compute_texel_buffers
                .extend(inline_texel_bufs);
            self.pending_transient
                .compute_texel_buffers
                .extend(inline_uniform_texel_bufs);
            self.pending_transient
                .compute_transient_images
                .extend(inline_sampled_imgs);
            if desc_pool != vk::DescriptorPool::null() {
                self.pending_transient.extra_desc_pools.push(desc_pool);
            }
            self.pending_transient.merge_from(transient);
            self.pending_ops = self.pending_ops.saturating_add(1);
            for &(cid, pws) in &req.eager_readback_ids {
                if let Some(buf) = self.resident_ssbos.buffers.get_mut(&cid) {
                    buf.eager_history = true;
                    buf.puller_write_seq = buf.puller_write_seq.max(pws);
                }
            }
            if self.pending_ops >= MAX_BATCHED_RESIDENT_OPS
                || (self.pending_ops >= SOFT_BATCHED_RESIDENT_OPS
                    && self.active_render_pass.is_none())
            {
                self.submit_pending_batch_async()?;
            }
            return Ok(ResidentComputeOutput {
                newly_dirty_surfaces,
                defer_status: 0,
                ..ResidentComputeOutput::default()
            });
        }

        // Submit & wait so host readbacks and pooled compute resources are immediately reusable.
        let submit_res = if let Some(cb_done) = self.pending_cb.take() {
            self.resident_batch_flushes = self.resident_batch_flushes.saturating_add(1);
            self.submit_and_wait(cb_done)
        } else {
            Ok(())
        };
        if submit_res.is_ok() {
            self.pending_coherence_commits.clear();
            let _ = self.wait_all_in_flight_batches();
        } else {
            self.rollback_pending_coherence();
        }

        let mut prev = std::mem::replace(&mut self.pending_transient, DrawTransient::empty());
        reclaim_transient_pools(
            &mut self.feedback_image_pool,
            &mut self.depth_to_r32_pool,
            &mut self.compute_state,
            &mut prev,
        );
        reclaim_transient_pools(
            &mut self.feedback_image_pool,
            &mut self.depth_to_r32_pool,
            &mut self.compute_state,
            &mut transient,
        );
        if let Some(ctx) = self.context.as_ref() {
            prev.destroy(ctx);
            transient.destroy(ctx);
        }
        self.reset_transient_draw_pools();
        self.pending_ops = 0;

        // Collect readbacks before recycling pooled compute buffers/images.
        let output_res: Res<ResidentComputeOutput> = submit_res.and_then(|()| {
            for &(_, content_id, dirty_start, dirty_len) in &resident_writable_ssbos {
                self.resident_ssbos
                    .mark_dirty_range(content_id, dirty_start, dirty_len)?;
            }
            let ctx = self.context.as_ref().ok_or_else(finished_err)?;
            let mut inline_ssbo_readbacks = Vec::new();
            for &(binding, ref buf, len, writable) in &inline_ssbo_bufs {
                if writable {
                    inline_ssbo_readbacks.push((binding, buf.read_host(ctx, len)?));
                }
            }
            let mut image_readbacks = Vec::new();
            for img in &inline_storage_imgs {
                if img.writable
                    && let Some(staging) = img.staging.as_ref()
                {
                    image_readbacks.push((img.binding, staging.read_host(ctx, img.byte_len)?));
                }
            }
            for tb in &inline_texel_bufs {
                if tb.writable {
                    image_readbacks.push((tb.binding, tb.buffer.read_host(ctx, tb.byte_len)?));
                }
            }
            Ok(ResidentComputeOutput {
                resident_ssbo_diffs: Vec::new(),
                inline_ssbo_readbacks,
                image_readbacks,
                newly_dirty_surfaces: Vec::new(),
                defer_status: sync_reason,
            })
        });

        // Mark any writable resident storage images dirty on GPU.
        let mut newly_dirty_surfaces = Vec::new();
        if output_res.is_ok() {
            let mut any_newly_dirty = false;
            for (_, surface_key, _, writable) in &resident_storage_views {
                if *writable && let Some(entry) = self.resident_surfaces.get_mut(surface_key) {
                    let newly = !entry.dirty_on_gpu;
                    entry.dirty_on_gpu = true;
                    entry.producer_gen = entry.producer_gen.saturating_add(1);
                    if newly {
                        any_newly_dirty = true;
                        newly_dirty_surfaces.push((entry.image_id, entry.key.phys_ranges.clone()));
                    }
                }
            }
            if any_newly_dirty {
                self.resident_surfaces.mark_snapshot_changed();
            }
        }
        let output_res = output_res.map(|mut out| {
            out.newly_dirty_surfaces = newly_dirty_surfaces;
            out
        });

        // Recycle pooled compute resources & destroy temporary descriptor pool.
        if let Some(ctx) = self.context.as_ref() {
            if let Ok((_, dev)) = dev_handles(ctx)
                && desc_pool != vk::DescriptorPool::null()
            {
                // SAFETY: GPU work completed above; `desc_pool` is unreferenced.
                unsafe { dev.destroy_descriptor_pool(desc_pool, None) };
            }
            for (_, b, _, writable) in inline_ssbo_bufs {
                let pool = if writable {
                    &mut self.compute_state.ssbo_readback_pool
                } else {
                    &mut self.compute_state.ssbo_upload_pool
                };
                if pool.len() < MAX_POOLED_BUFFERS {
                    pool.push(b);
                } else {
                    b.destroy(ctx);
                }
            }
            for tb in inline_texel_bufs {
                tb.destroy(ctx);
            }
            for tb in inline_uniform_texel_bufs {
                tb.destroy(ctx);
            }
            for mut img in inline_storage_imgs.into_iter().chain(inline_sampled_imgs) {
                if let Some(staging) = img.staging.take() {
                    let sp = if img.writable {
                        &mut self.compute_state.img_readback_staging_pool
                    } else {
                        &mut self.compute_state.img_upload_staging_pool
                    };
                    if sp.len() < MAX_POOLED_BUFFERS {
                        sp.push(staging);
                    } else {
                        staging.destroy(ctx);
                    }
                }
                if let Some(key) = img.pool_key.take()
                    && self.compute_state.image_pool.len() < MAX_POOLED_IMAGES
                {
                    self.compute_state.image_pool.push((
                        key,
                        crate::kepler_compute_sink::PooledComputeImage {
                            image: img.image,
                            memory: img.memory,
                            view: img.view,
                            sampler: img.sampler,
                        },
                    ));
                } else {
                    img.destroy(ctx);
                }
            }
        }
        output_res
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
                let read_src_layout = if self.use_general_resident_layout {
                    Lay::GENERAL
                } else {
                    Lay::TRANSFER_SRC_OPTIMAL
                };
                cmd_resident_surface_barrier(dev, cb, image, aspect, old_layout, read_src_layout);
                let d_copy = [vk::BufferImageCopy::default()
                    .image_subresource(DEPTH_LAYERS)
                    .image_extent(vk::Extent3D {
                        width,
                        height,
                        depth: 1,
                    })];
                // SAFETY: `image` is in `read_src_layout` (`GENERAL` or `TRANSFER_SRC_OPTIMAL`) and `d_staging` fits `d_u64`.
                unsafe {
                    dev.cmd_copy_image_to_buffer(
                        cb,
                        image,
                        read_src_layout,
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
                    // SAFETY: `image` is in `read_src_layout` (`GENERAL` or `TRANSFER_SRC_OPTIMAL`) and `ss` fits `s_u64`.
                    unsafe {
                        dev.cmd_copy_image_to_buffer(
                            cb,
                            image,
                            read_src_layout,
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
                        entry.current_layout = if self.use_general_resident_layout {
                            Lay::GENERAL
                        } else {
                            Lay::TRANSFER_SRC_OPTIMAL
                        };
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
            let layers = key.array_layers.max(1);
            let depth = key.depth.max(1);
            let rb_u64 = u64::from(width)
                .checked_mul(u64::from(height))
                .and_then(|px| px.checked_mul(u64::from(depth)))
                .and_then(|px| px.checked_mul(u64::from(layers)))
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
                let read_src_layout = if self.use_general_resident_layout {
                    Lay::GENERAL
                } else {
                    Lay::TRANSFER_SRC_OPTIMAL
                };
                cmd_resident_surface_barrier_layers(
                    dev,
                    cb,
                    image,
                    vk::ImageAspectFlags::COLOR,
                    layers,
                    old_layout,
                    read_src_layout,
                );
                let copy = [vk::BufferImageCopy::default()
                    .image_subresource(vk::ImageSubresourceLayers {
                        aspect_mask: vk::ImageAspectFlags::COLOR,
                        mip_level: 0,
                        base_array_layer: 0,
                        layer_count: layers,
                    })
                    .image_extent(vk::Extent3D {
                        width,
                        height,
                        depth,
                    })];
                // SAFETY: `image` is in `read_src_layout` (`GENERAL` or `TRANSFER_SRC_OPTIMAL`) and `staging` fits `rb_u64`.
                unsafe {
                    dev.cmd_copy_image_to_buffer(cb, image, read_src_layout, staging.buffer, &copy);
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
                        entry.current_layout = if self.use_general_resident_layout {
                            Lay::GENERAL
                        } else {
                            Lay::TRANSFER_SRC_OPTIMAL
                        };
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

    #[expect(
        clippy::too_many_lines,
        reason = "covers the eager and the flushing readback paths"
    )]
    pub(crate) fn readback_dirty_resident_ssbos(
        &mut self,
        filter_ids: Option<&[u64]>,
    ) -> Res<Vec<SsboReadback>> {
        let (jobs, total_bytes) = self.resident_ssbos.collect_dirty_copy_jobs(filter_ids);
        if jobs.is_empty() || total_bytes == 0 {
            return Ok(Vec::new());
        }
        // Fast path: if every requested dirty SSBO already has a fresh eager DMA copy submitted
        // for the exact current `write_gen`, wait only for that copy's fence (no batch flush or
        // `wait_all_in_flight_batches`).
        let all_covered_by_eager = jobs.iter().all(|&(cid, ..)| {
            self.resident_ssbos
                .eager_readbacks
                .get(&cid)
                .is_some_and(|e| {
                    self.resident_ssbos
                        .buffers
                        .get(&cid)
                        .is_some_and(|b| b.shadow.is_some() && e.write_gen == b.write_gen)
                })
        });
        if all_covered_by_eager {
            let mut taken: Vec<(u64, PendingEagerSsboReadback)> = Vec::with_capacity(jobs.len());
            let mut max_fence = 0u64;
            for &(cid, ..) in &jobs {
                if let Some(eager) = self.resident_ssbos.eager_readbacks.remove(&cid) {
                    max_fence = max_fence.max(eager.fence);
                    taken.push((cid, eager));
                }
            }
            {
                let ctx = self.context.as_ref().ok_or_else(finished_err)?;
                let (h, dev) = dev_handles(ctx)?;
                // SAFETY: `h.timeline_semaphore` is live for the lifetime of `ctx`.
                let completed =
                    unsafe { dev.get_semaphore_counter_value(h.timeline_semaphore) }.unwrap_or(0);
                if completed < max_fence {
                    let t0 = Instant::now();
                    wait_timeline_semaphore_raw(
                        dev,
                        h.timeline_semaphore,
                        GpuFenceSeq::new(max_fence),
                    )
                    .map_err(|e| vk_err("vkWaitSemaphores", e))?;
                    Vk3dPerfAtomics::add_ns(&self.perf.vk_submit_wait_ns, t0);
                }
            }
            let mut out = Vec::with_capacity(taken.len());
            for (cid, eager) in taken {
                let total_usize = usize::try_from(eager.total_bytes)
                    .map_err(|_| E::RecorderStateViolation("ssbo_range_overflow"))?;
                if let Some(buf) = self.resident_ssbos.buffers.get_mut(&cid) {
                    buf.clear_dirty();
                    if let Some(ref mut shadow) = buf.shadow {
                        if let Some(&(_, max_end, _)) = eager.spans.last()
                            && shadow.len() < max_end
                        {
                            shadow.resize(max_end, 0);
                        }
                        let live_all = eager.staging.mapped_slice(total_usize)?;
                        let mut shifted: Vec<(usize, Vec<u8>)> = Vec::new();
                        for &(start, end, stg_off) in &eager.spans {
                            let stg_start = usize::try_from(stg_off)
                                .map_err(|_| E::RecorderStateViolation("ssbo_range_overflow"))?;
                            let stg_end = stg_start
                                .checked_add(end.saturating_sub(start))
                                .ok_or(E::RecorderStateViolation("ssbo_range_overflow"))?;
                            let live = live_all
                                .get(stg_start..stg_end)
                                .ok_or(E::RecorderStateViolation("ssbo_range_overflow"))?;
                            let Some(shadow_slice) = shadow.get_mut(start..end) else {
                                return Err(E::RecorderStateViolation("ssbo_range_overflow"));
                            };
                            let spans = diff_and_update_shadow(shadow_slice, live);
                            shifted.reserve(spans.len());
                            for (rel, bytes) in spans {
                                shifted.push((start.saturating_add(rel), bytes));
                            }
                        }
                        out.push((cid, shifted));
                    }
                }
                if self.resident_ssbos.eager_staging_pool.len() < MAX_EAGER_STAGING_POOL {
                    self.resident_ssbos.eager_staging_pool.push(eager.staging);
                } else if let Some(ctx) = self.context.as_ref() {
                    eager.staging.destroy(ctx);
                }
            }
            return Ok(out);
        }
        // Fallback: retire any stale eager staging buffers covering `jobs` after the sync wait.
        for &(cid, ..) in &jobs {
            if let Some(stale) = self.resident_ssbos.eager_readbacks.remove(&cid) {
                self.pending_transient.owned_buffers.push(stale.staging);
            }
        }
        // Grow the reusable `HOST_CACHED` DMA readback staging buffer if needed.
        let need_alloc = self
            .resident_ssbos
            .readback_staging
            .as_ref()
            .is_none_or(|b| b.size_bytes < total_bytes);
        if need_alloc {
            let ctx = self.context.as_ref().ok_or_else(finished_err)?;
            let alloc_bytes = total_bytes.next_power_of_two().max(4096);
            let new_stg = VkBufferEntry::create_readback(ctx, alloc_bytes, BufUse::TRANSFER_DST)?;
            if let Some(old_stg) = self.resident_ssbos.readback_staging.replace(new_stg) {
                self.pending_transient.owned_buffers.push(old_stg);
            }
        }
        let stg_vk_buf = self
            .resident_ssbos
            .readback_staging
            .as_ref()
            .map(|b| b.buffer)
            .ok_or(E::RecorderStateViolation("missing_ssbo_readback_staging"))?;
        let cb = self.acquire_batched_command_buffer()?;
        {
            let ctx = self.context.as_ref().ok_or_else(finished_err)?;
            let (_, dev) = dev_handles(ctx)?;
            let dev = dev.clone();
            self.end_active_render_pass(&dev, cb);
            let pre_bar = vk::MemoryBarrier::default()
                .src_access_mask(Acc::SHADER_WRITE)
                .dst_access_mask(Acc::TRANSFER_READ);
            // SAFETY: `cb` is recording outside any render pass.
            unsafe {
                dev.cmd_pipeline_barrier(
                    cb,
                    Stg::COMPUTE_SHADER
                        .bitor(Stg::VERTEX_SHADER)
                        .bitor(Stg::FRAGMENT_SHADER),
                    Stg::TRANSFER,
                    vk::DependencyFlags::empty(),
                    std::slice::from_ref(&pre_bar),
                    &[],
                    &[],
                );
            }
            for &(_, vk_buf, start, end, stg_off) in &jobs {
                let region = [vk::BufferCopy {
                    src_offset: start as u64,
                    dst_offset: stg_off,
                    size: end.saturating_sub(start) as u64,
                }];
                // SAFETY: `vk_buf` and `stg_vk_buf` are live and copy ranges are bounds-checked.
                unsafe { dev.cmd_copy_buffer(cb, vk_buf, stg_vk_buf, &region) };
            }
            let post_bar = vk::MemoryBarrier::default()
                .src_access_mask(Acc::TRANSFER_WRITE)
                .dst_access_mask(Acc::HOST_READ);
            // SAFETY: `cb` is recording; publishes DMA writes to host read.
            unsafe {
                dev.cmd_pipeline_barrier(
                    cb,
                    Stg::TRANSFER,
                    Stg::HOST,
                    vk::DependencyFlags::empty(),
                    std::slice::from_ref(&post_bar),
                    &[],
                    &[],
                );
            }
        }
        let skip_eager = match filter_ids {
            Some(ids) => EagerSkip::Ids(ids),
            None => EagerSkip::All,
        };
        let target_fence = self
            .submit_pending_batch_async_inner(skip_eager)?
            .or_else(|| self.in_flight_batches.back().map(|b| b.fence));
        if let Some(fence) = target_fence {
            {
                let ctx = self.context.as_ref().ok_or_else(finished_err)?;
                let (h, dev) = dev_handles(ctx)?;
                let t0 = Instant::now();
                wait_timeline_semaphore_raw(dev, h.timeline_semaphore, fence)
                    .map_err(|e| vk_err("vkWaitSemaphores", e))?;
                Vk3dPerfAtomics::add_ns(&self.perf.vk_submit_wait_ns, t0);
            }
            self.recycle_completed_in_flight_batches(false)?;
        }
        self.resident_ssbos
            .diff_dirty_from_staging(&jobs, total_bytes)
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
        self.local_pipeline_cache.clear();
        self.local_pipe_count = 0;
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
        for batch in self.in_flight_batches.drain(..) {
            batch.transient.destroy(ctx);
            if batch.desc_pool != vk::DescriptorPool::null() {
                // SAFETY: Device is idle.
                unsafe { dev.destroy_descriptor_pool(batch.desc_pool, None) };
            }
            if let Some(ring) = batch.upload_ring {
                ring.destroy(ctx);
            }
        }
        for slot in self.free_batch_slots.drain(..) {
            if slot.desc_pool != vk::DescriptorPool::null() {
                // SAFETY: Device is idle.
                unsafe { dev.destroy_descriptor_pool(slot.desc_pool, None) };
            }
            if let Some(ring) = slot.upload_ring {
                ring.destroy(ctx);
            }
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
        if let Some(astc_gpu) = self.astc_gpu.take() {
            astc_gpu.destroy(ctx);
        }
        for tex in std::mem::take(&mut self.heap_null_textures) {
            tex.destroy(ctx);
        }
        if self.heap_null_sampler != vk::Sampler::null() {
            // SAFETY: Device is idle and the heap that referenced the sampler is destroyed.
            unsafe { dev.destroy_sampler(self.heap_null_sampler, None) };
            self.heap_null_sampler = vk::Sampler::null();
        }
        self.heap_sampler_pins.clear();
        for (_, entry) in std::mem::take(&mut self.resident_textures) {
            entry.image.destroy(ctx);
        }
        self.gpu_profiler.destroy(dev);
        self.resident_ssbos.destroy(ctx);
        self.compute_state.destroy(ctx, dev);
        for (_, cached) in std::mem::take(&mut self.feedback_copy_cache) {
            cached.fb.destroy(dev);
        }
        for (_, cached) in std::mem::take(&mut self.mip_chain_cache) {
            cached.fb.destroy(dev);
        }
        for fb in std::mem::take(&mut self.feedback_image_pool) {
            fb.destroy(dev);
        }
        for buf in std::mem::take(&mut self.depth_to_r32_pool) {
            buf.destroy(ctx);
        }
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
mod tests;
