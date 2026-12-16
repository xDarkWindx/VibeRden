#![forbid(unsafe_code)]

//! Safe `Send` [`Maxwell3dDrawSink`] bridging pure Layer 1 [`viberden_gpu_core::MaxwellChannelExecutor`]
//! to a lazily spawned single-owner Vulkan 1.3 [`Maxwell3dVkSession`] thread
//! (`docs/architecture.md` §3, §8.1, §8.3).
//!
//! This module contains zero `unsafe` code; all Vulkan FFI stays isolated on the dedicated owner
//! thread inside [`Maxwell3dVkSession`].

use std::collections::{BTreeMap, HashMap, VecDeque};
use std::fmt;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::mpsc::{self, SyncSender};
use std::sync::{Arc, Mutex, PoisonError};
use std::thread::{self, JoinHandle};

use ash::vk;
use viberden_gpu_core::PixelFormat;
use viberden_gpu_core::maxwell::{
    BlockLinearSubrect, BlockLinearSurfaceDesc, DEFAULT_MAX_SURFACE_BYTES, GpuExecError,
    GpuMemoryBus, Maxwell3dClearSnapshot, Maxwell3dConstBufferBinding, Maxwell3dDescriptorPool,
    Maxwell3dDrawSink, Maxwell3dDrawSnapshot, Maxwell3dIndexBufferSnapshot, Maxwell3dLogicOpState,
    Maxwell3dPolygonOffsetState, Maxwell3dPrimitiveRestartState, Maxwell3dRenderTarget,
    Maxwell3dStencilFaceState, Maxwell3dStencilState, Maxwell3dSurfaceClip, Maxwell3dSurfaceLayout,
    Maxwell3dVertexAttrib, Maxwell3dVertexStream, Maxwell3dViewportSnapshot, Maxwell3dWindowOrigin,
    Maxwell3dWindowOriginMode, block_linear_footprint_bytes, swizzle_subrect, unswizzle_subrect,
};
use viberden_hw_spec::maxwell::{
    DepthCompareFunc, MaxwellRtFormat, MaxwellZetaFormat, MsaaMode, RenderTargetNumericClass,
    SamplerReduction, SwizzleSource, TextureFilter, TextureHandle, TextureMipmapFilter,
    TextureType, TicDescriptor, TicHeaderVersion, TscDescriptor, WrapMode,
};
use viberden_policy::{GpuResidencyMode, PolicySet};
use viberden_session::ResolutionScale;
use viberden_shader::frontend::maxwell::{MaxwellOpcode, decode_instruction};
use viberden_shader::{
    AttrId, CbufBinding, DeviceCaps as ShaderDeviceCaps, MAX_SSBO_BIND_RANGE, MAXWELL_HEADER_BYTES,
    MaxwellHeader, ShaderCacheKey, ShaderStage, SsboBinding, TexTarget, Texture2dBinding,
    TranslateConfig, TranslateResult, texture_2d_descriptor_binding, translate_maxwell_to_spirv,
};
use viberden_types::{ByteLen, ContentEpoch, GpuVAddr, PageIndex, WorkSeq};

use crate::kepler_compute_sink::{
    StorageImageWriteback, compute_tic_guest_footprint, validate_compute_tic_view,
    validate_storage_image_format_compat, write_storage_image_readback_to_bus,
};
use crate::maxwell_3d::{
    DirtySurfaceReadback, DrawKind, FusedDrawRequest, MAX_COLOR_ATTACHMENTS, Maxwell3dClearColor,
    Maxwell3dDrawDesc, Maxwell3dIndexType, Maxwell3dScissor, Maxwell3dSessionConfig,
    Maxwell3dSharedSsboGroup, Maxwell3dStorageImageInput, Maxwell3dTessellationStages,
    Maxwell3dTopology, Maxwell3dVertexAttribute, Maxwell3dVertexFormat, Maxwell3dVertexInputRate,
    Maxwell3dVertexLayout, Maxwell3dVertexStreamLayout, Maxwell3dViewport, Maxwell3dVkSession,
    PipelineCacheIdentity, ResidentClearColorReq, ResidentClearResult, ResidentClearZetaReq,
    ResidentDrawOutput, ResidentDrawRequest, ResidentRtAttachmentReq, ResidentSurfaceReadbackBytes,
    ResidentSurfaceSnapshot, ResidentTexBinding, ResidentTexSource, ResidentZetaAttachmentReq,
    is_astc_2d_tic_format, is_bc_vk_format, load_pipeline_cache_from_disk, map_rt_format_to_vk,
    map_tic_format_to_vk, map_zeta_format_to_host_depth, save_pipeline_cache_to_disk,
    stream_max_attr_end, tic_format_aspect, translate_config_for_rts,
    validate_texture_view_geometry,
};
use crate::maxwell_3d_state::{
    BlendFactor, BlendOp, BlendState, CompareOp, CullMode, DepthBiasMode, DepthBiasParams,
    DepthState, FrontFace, LogicOp, MAX_TEXTURE_2D_SLOTS, Maxwell3dAddressMode,
    Maxwell3dBorderColor, Maxwell3dFilter, Maxwell3dMipCopyRegion, Maxwell3dMipmapMode,
    Maxwell3dSampleCount, Maxwell3dSamplerConfig, Maxwell3dTextureUpload, MaxwellDepthFormat,
    PolygonMode, PrimitiveRestartMode, RasterizerState, StencilFaceState, StencilOp, StencilState,
    f32_to_z24,
};
use crate::rdc_capture::{RdcCapture, RdcCaptureStep};
use crate::renderdoc_api::RenderDocApi;
use crate::resident_surfaces::{
    DirtySurfaceIndex, ResidentSurfaceKey, ResidentSurfaceLayout, ResidentSurfacePackingMeta,
    canonical_resident_color_format, normalize_phys_ranges, ranges_overlap,
};
use crate::{ValidationReport, VkBackendError, VkHeadlessConfig, VkHeadlessContext};

/// Maximum Maxwell SASS code bytes fetched after the 80-byte SPH header (`64 KiB`).
pub const MAX_SHADER_CODE_BYTES: u32 = 0x0001_0000;

/// Maximum RGBA8 pre-decoded ASTC 2D surface budget (`128 MiB`, accommodating 4K RGBA8 = `64 MiB`
/// with mip chain while bounding host RAM against OOM, `#292 [D1]`).
pub const MAX_ASTC_DECODED_SURFACE_BYTES: usize = 128 * 1024 * 1024;

const MAX_TEXTURE_DECODE_CACHE_ENTRIES: usize = 128;
const MAX_TEXTURE_DECODE_CACHE_BYTES: usize = 128 * 1024 * 1024;

/// Maxwell 3D `BIND_GROUPS` index for the Vertex stage.
const BIND_GROUP_STAGE_VERTEX: usize = 0;
/// Maxwell 3D `BIND_GROUPS` index for the Fragment stage.
const BIND_GROUP_STAGE_FRAGMENT: usize = 4;
/// Size of one Maxwell SASS bundle in bytes (1 scheduler word + 3 instruction words).
const SASS_BUNDLE_BYTES: u32 = 32;
/// Size of one Maxwell TIC or TSC descriptor in bytes (8 `u32` words).
const DESCRIPTOR_BYTES: u64 = 32;
/// Byte length of the Maxwell SPH header as `u64`.
const SPH_HEADER_BYTES_U64: u64 = 80;

/// Configuration for [`VkMaxwell3dSink`].
#[derive(Debug, Clone)]
pub struct VkMaxwell3dSinkConfig {
    /// Immutable policy snapshot used for shader translation and pipeline compilation.
    pub policies: PolicySet,
    /// Require `VK_LAYER_KHRONOS_validation` on the dedicated Vulkan owner thread.
    pub validation: bool,
    /// Optional ASCII case-insensitive substring filter for Vulkan adapter selection (`--gpu`).
    pub device_name_filter: Option<String>,
    /// Internal rendering resolution scale (`--resolution-scale`, default `1x`).
    pub resolution_scale: ResolutionScale,
    /// Optional on-disk path for persisting the validated `VkPipelineCache` blob (`#312 [D6]`).
    pub pipeline_cache_path: Option<std::path::PathBuf>,
    /// GPU residency validation mode for texture decode caching (`#375 [D5]`).
    pub residency_mode: GpuResidencyMode,
}

impl Default for VkMaxwell3dSinkConfig {
    fn default() -> Self {
        Self {
            policies: PolicySet::resolve(&[], None).effective,
            validation: false,
            device_name_filter: None,
            resolution_scale: ResolutionScale::Native,
            pipeline_cache_path: None,
            residency_mode: GpuResidencyMode::Exact,
        }
    }
}

/// Decoded guest texture ready for upload into [`Maxwell3dVkSession`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DecodedTexture2d {
    pub stage: ShaderStage,
    pub slot: u32,
    pub width: u32,
    pub height: u32,
    pub depth: u32,
    pub array_layers: u32,
    pub mip_levels: u32,
    pub target: TexTarget,
    pub format: PixelFormat,
    pub vk_format: vk::Format,
    pub is_bc: bool,
    pub aspect: vk::ImageAspectFlags,
    pub swizzle: [vk::ComponentSwizzle; 4],
    pub mip_regions: Vec<Maxwell3dMipCopyRegion>,
    pub normalized_coords: bool,
    pub guest_range: Option<viberden_gpu_core::GpuVAddrRange>,
    pub content_id: u64,
    pub pixels: Arc<[u8]>,
    pub sampler: Maxwell3dSamplerConfig,
}

/// Maps a raw Maxwell `StencilOp::Op` code (D3D `1..=8` or GL `0x1E00..`) to [`StencilOp`].
pub const fn map_maxwell_stencil_op(raw: u32) -> Result<StencilOp, GpuExecError> {
    match raw {
        1 | 0x1E00 => Ok(StencilOp::Keep),
        2 | 0 => Ok(StencilOp::Zero),
        3 | 0x1E01 => Ok(StencilOp::Replace),
        4 | 0x1E02 => Ok(StencilOp::IncrementAndClamp),
        5 | 0x1E03 => Ok(StencilOp::DecrementAndClamp),
        6 | 0x150A => Ok(StencilOp::Invert),
        7 | 0x8507 => Ok(StencilOp::IncrementAndWrap),
        8 | 0x8508 => Ok(StencilOp::DecrementAndWrap),
        _ => Err(GpuExecError::UnsupportedOp {
            op: "maxwell3d_stencil_op",
        }),
    }
}

fn map_stencil_face(face: Maxwell3dStencilFaceState) -> Result<StencilFaceState, GpuExecError> {
    Ok(StencilFaceState {
        fail_op: map_maxwell_stencil_op(face.op_fail)?,
        depth_fail_op: map_maxwell_stencil_op(face.op_zfail)?,
        pass_op: map_maxwell_stencil_op(face.op_zpass)?,
        compare_op: map_maxwell_compare_op(face.func)?,
        compare_mask: face.func_mask & 0xFF,
        write_mask: face.write_mask & 0xFF,
        reference: face.reference & 0xFF,
    })
}

fn map_draw_stencil_state(
    stencil_enable: bool,
    state: Maxwell3dStencilState,
) -> Result<StencilState, GpuExecError> {
    if !stencil_enable {
        return Ok(StencilState::default());
    }
    Ok(StencilState {
        enable: true,
        front: map_stencil_face(state.front)?,
        back: map_stencil_face(state.back)?,
    })
}

/// Maps a raw Maxwell `GL_CULL_FACE` code (`0x0404=Front, 0x0405=Back, 0x0408=FrontAndBack`).
pub const fn map_maxwell_cull_face(raw: u32) -> Result<CullMode, GpuExecError> {
    match raw {
        0x0404 => Ok(CullMode::Front),
        0x0405 => Ok(CullMode::Back),
        0x0408 => Ok(CullMode::FrontAndBack),
        _ => Err(GpuExecError::UnsupportedOp {
            op: "maxwell3d_cull_face",
        }),
    }
}

/// Maps a raw Maxwell `GL_FRONT_FACE` code (`0x0900=Clockwise, 0x0901=CounterClockwise`).
pub const fn map_maxwell_front_face(raw: u32) -> Result<FrontFace, GpuExecError> {
    match raw {
        0x0900 => Ok(FrontFace::Clockwise),
        0x0901 => Ok(FrontFace::CounterClockwise),
        _ => Err(GpuExecError::UnsupportedOp {
            op: "maxwell3d_front_face",
        }),
    }
}

fn map_draw_rasterizer_state(
    cull_test_enable: bool,
    cull_face: u32,
    front_face: u32,
    window_origin: Maxwell3dWindowOrigin,
    clip_control: viberden_gpu_core::Maxwell3dViewportClipControl,
) -> Result<RasterizerState, GpuExecError> {
    let mut front_face = map_maxwell_front_face(front_face)?;
    if window_origin.flip_y {
        front_face = match front_face {
            FrontFace::Clockwise => FrontFace::CounterClockwise,
            FrontFace::CounterClockwise => FrontFace::Clockwise,
        };
    }
    let depth_clamp_enable =
        clip_control
            .depth_clamp_enable()
            .ok_or(GpuExecError::UnsupportedOp {
                op: "maxwell3d_viewport_clip_control",
            })?;
    let cull_mode = if cull_test_enable {
        map_maxwell_cull_face(cull_face)?
    } else {
        CullMode::None
    };
    Ok(RasterizerState {
        cull_mode,
        front_face,
        depth_clamp_enable,
        ..RasterizerState::default()
    })
}

fn map_maxwell_polygon_mode(raw: u32) -> Result<PolygonMode, GpuExecError> {
    match raw {
        0x1B00 => Ok(PolygonMode::Point),
        0x1B01 => Ok(PolygonMode::Line),
        0x1B02 => Ok(PolygonMode::Fill),
        _ => Err(GpuExecError::UnsupportedOp {
            op: "maxwell3d_polygon_mode",
        }),
    }
}

fn resolve_draw_polygon_mode(
    topology: Maxwell3dTopology,
    front_raw: u32,
    back_raw: u32,
    cull_mode: CullMode,
) -> Result<PolygonMode, GpuExecError> {
    if matches!(
        topology,
        Maxwell3dTopology::PointList | Maxwell3dTopology::LineList | Maxwell3dTopology::LineStrip
    ) {
        return Ok(PolygonMode::Fill);
    }
    let front = map_maxwell_polygon_mode(front_raw)?;
    let back = map_maxwell_polygon_mode(back_raw)?;
    match cull_mode {
        CullMode::Front => Ok(back),
        CullMode::Back | CullMode::FrontAndBack => Ok(front),
        CullMode::None => {
            if front == back {
                Ok(front)
            } else {
                Err(GpuExecError::UnsupportedOp {
                    op: "maxwell3d_polygon_mode_mismatch",
                })
            }
        }
    }
}

fn map_maxwell_logic_op(state: Maxwell3dLogicOpState) -> Result<Option<LogicOp>, GpuExecError> {
    if !state.enable {
        return Ok(None);
    }
    let op = match state.op {
        0x1500 => LogicOp::Clear,
        0x1501 => LogicOp::And,
        0x1502 => LogicOp::AndReverse,
        0x1503 => LogicOp::Copy,
        0x1504 => LogicOp::AndInverted,
        0x1505 => LogicOp::NoOp,
        0x1506 => LogicOp::Xor,
        0x1507 => LogicOp::Or,
        0x1508 => LogicOp::Nor,
        0x1509 => LogicOp::Equiv,
        0x150A => LogicOp::Invert,
        0x150B => LogicOp::OrReverse,
        0x150C => LogicOp::CopyInverted,
        0x150D => LogicOp::OrInverted,
        0x150E => LogicOp::Nand,
        0x150F => LogicOp::Set,
        _ => {
            return Err(GpuExecError::UnsupportedOp {
                op: "maxwell3d_logic_op",
            });
        }
    };
    Ok(Some(op))
}

fn resolve_draw_depth_bias(
    topology: Maxwell3dTopology,
    polygon_mode: PolygonMode,
    offset: Maxwell3dPolygonOffsetState,
) -> (DepthBiasMode, DepthBiasParams) {
    let enabled = match topology {
        Maxwell3dTopology::PointList => offset.point_enable,
        Maxwell3dTopology::LineList | Maxwell3dTopology::LineStrip => offset.line_enable,
        Maxwell3dTopology::TriangleList
        | Maxwell3dTopology::TriangleStrip
        | Maxwell3dTopology::Patches => match polygon_mode {
            PolygonMode::Point => offset.point_enable,
            PolygonMode::Line => offset.line_enable,
            PolygonMode::Fill => offset.fill_enable,
        },
    };
    if !enabled {
        return (DepthBiasMode::Disabled, DepthBiasParams::default());
    }
    // Maxwell DEPTH_BIAS is 2x OpenGL/Vulkan depthBiasConstantFactor (Vibeden vk_rasterizer.cpp:10239).
    let sanitize = |v: f32| if v.is_finite() { v } else { 0.0 };
    let constant = sanitize(f32::from_bits(offset.depth_bias_bits) * 0.5);
    let clamp = sanitize(f32::from_bits(offset.clamp_bits));
    let slope = sanitize(f32::from_bits(offset.slope_factor_bits));
    (
        DepthBiasMode::Enabled,
        DepthBiasParams {
            constant_factor_bits: constant.to_bits(),
            clamp_bits: clamp.to_bits(),
            slope_factor_bits: slope.to_bits(),
        },
    )
}

fn resolve_draw_primitive_restart(
    topology: Maxwell3dTopology,
    indexed: Option<&Maxwell3dIndexBufferSnapshot>,
    restart: Maxwell3dPrimitiveRestartState,
) -> Result<PrimitiveRestartMode, GpuExecError> {
    if !restart.enable {
        return Ok(PrimitiveRestartMode::Disabled);
    }
    let Some(ib) = indexed else {
        // Non-indexed draws have no index buffer; primitive restart is a no-op.
        return Ok(PrimitiveRestartMode::Disabled);
    };
    if !matches!(
        topology,
        Maxwell3dTopology::LineStrip | Maxwell3dTopology::TriangleStrip
    ) {
        return Err(GpuExecError::UnsupportedOp {
            op: "maxwell3d_primitive_restart_topology",
        });
    }
    let expected = match ib.format_bytes {
        1 => u32::from(u8::MAX),
        2 => u32::from(u16::MAX),
        4 => u32::MAX,
        _ => {
            return Err(GpuExecError::UnsupportedOp {
                op: "maxwell3d_primitive_restart_index",
            });
        }
    };
    if restart.index != expected {
        return Err(GpuExecError::UnsupportedOp {
            op: "maxwell3d_primitive_restart_index",
        });
    }
    Ok(PrimitiveRestartMode::Enabled)
}

/// Maps a raw Maxwell `RenderTargetFormat` code to [`MaxwellRtFormat`], failing closed on unknown codes.
pub const fn map_maxwell_rt_format(raw: u32) -> Result<MaxwellRtFormat, GpuExecError> {
    match MaxwellRtFormat::from_raw(raw) {
        Some(fmt) => Ok(fmt),
        None => Err(GpuExecError::UnsupportedOp {
            op: "maxwell3d_rt_format",
        }),
    }
}

/// Maps a raw Maxwell `PrimitiveTopology` code (`maxwell_3d.h:896-903`) to [`Maxwell3dTopology`].
pub const fn map_maxwell_topology(raw: u32) -> Result<Maxwell3dTopology, GpuExecError> {
    match raw {
        0 => Ok(Maxwell3dTopology::PointList),
        1 => Ok(Maxwell3dTopology::LineList),
        3 => Ok(Maxwell3dTopology::LineStrip),
        4 => Ok(Maxwell3dTopology::TriangleList),
        5 => Ok(Maxwell3dTopology::TriangleStrip),
        0xE => Ok(Maxwell3dTopology::Patches),
        _ => Err(GpuExecError::UnsupportedOp {
            op: "maxwell3d_topology",
        }),
    }
}

/// Maps a raw Maxwell `ComparisonOp` code (D3D `1..=8` or GL `0x200..=0x207`, `maxwell_3d.h:963-980`).
pub const fn map_maxwell_compare_op(raw: u32) -> Result<CompareOp, GpuExecError> {
    match raw {
        1 | 0x200 => Ok(CompareOp::Never),
        2 | 0x201 => Ok(CompareOp::Less),
        3 | 0x202 => Ok(CompareOp::Equal),
        4 | 0x203 => Ok(CompareOp::LessOrEqual),
        5 | 0x204 => Ok(CompareOp::Greater),
        6 | 0x205 => Ok(CompareOp::NotEqual),
        7 | 0x206 => Ok(CompareOp::GreaterOrEqual),
        8 | 0x207 => Ok(CompareOp::Always),
        _ => Err(GpuExecError::UnsupportedOp {
            op: "maxwell3d_compare_op",
        }),
    }
}

/// Maps a raw Maxwell `Blend::Equation` code (D3D `1..=5` or GL `0x8006..=0x800B`, `maxwell_3d.h:1016-1028`).
pub const fn map_maxwell_blend_op(raw: u32) -> Result<BlendOp, GpuExecError> {
    match raw {
        1 | 0x8006 => Ok(BlendOp::Add),
        2 | 0x800A => Ok(BlendOp::Subtract),
        3 | 0x800B => Ok(BlendOp::ReverseSubtract),
        4 | 0x8007 => Ok(BlendOp::Min),
        5 | 0x8008 => Ok(BlendOp::Max),
        _ => Err(GpuExecError::UnsupportedOp {
            op: "maxwell3d_blend_op",
        }),
    }
}

/// Maps a raw Maxwell `Blend::Factor` code (D3D `0x1..=0xF` or GL `0x4000..=0xC004`, `maxwell_3d.h:1030-1070`).
pub const fn map_maxwell_blend_factor(raw: u32) -> Result<BlendFactor, GpuExecError> {
    match raw {
        0x1 | 0x4000 => Ok(BlendFactor::Zero),
        0x2 | 0x4001 => Ok(BlendFactor::One),
        0x3 | 0x4300 => Ok(BlendFactor::SrcColor),
        0x4 | 0x4301 => Ok(BlendFactor::OneMinusSrcColor),
        0x5 | 0x4302 => Ok(BlendFactor::SrcAlpha),
        0x6 | 0x4303 => Ok(BlendFactor::OneMinusSrcAlpha),
        0x7 | 0x4304 => Ok(BlendFactor::DstAlpha),
        0x8 | 0x4305 => Ok(BlendFactor::OneMinusDstAlpha),
        0x9 | 0x4306 => Ok(BlendFactor::DstColor),
        0xA | 0x4307 => Ok(BlendFactor::OneMinusDstColor),
        0xB | 0x4308 => Ok(BlendFactor::SrcAlphaSaturate),
        0xC | 0xC003 => Ok(BlendFactor::ConstantAlpha),
        0xD | 0xC004 => Ok(BlendFactor::OneMinusConstantAlpha),
        0xE | 0xC001 => Ok(BlendFactor::ConstantColor),
        0xF | 0xC002 => Ok(BlendFactor::OneMinusConstantColor),
        0x10 | 0xC900 => Ok(BlendFactor::Src1Color),
        0x11 | 0xC901 => Ok(BlendFactor::OneMinusSrc1Color),
        0x12 | 0xC902 => Ok(BlendFactor::Src1Alpha),
        0x13 | 0xC903 => Ok(BlendFactor::OneMinusSrc1Alpha),
        _ => Err(GpuExecError::UnsupportedOp {
            op: "maxwell3d_blend_factor",
        }),
    }
}

/// Maps a Maxwell `VERTEX_ATTRIB_FORMAT` `(type, size, bgra)` triple (`maxwell_3d.h:580-619`)
/// into [`Maxwell3dVertexFormat`], failing closed on unsupported combinations.
pub const fn map_maxwell_vertex_format(
    format: u8,
    size: u8,
    bgra: bool,
) -> Result<Maxwell3dVertexFormat, GpuExecError> {
    match (format, size, bgra) {
        // Float (type = 7)
        (7, 0x12, false) => Ok(Maxwell3dVertexFormat::Float1),
        (7, 0x04, false) => Ok(Maxwell3dVertexFormat::Float2),
        (7, 0x02, false) => Ok(Maxwell3dVertexFormat::Float3),
        (7, 0x01, false) => Ok(Maxwell3dVertexFormat::Float4),
        (7, 0x0F, false) => Ok(Maxwell3dVertexFormat::Half2),
        (7, 0x03, false) => Ok(Maxwell3dVertexFormat::Half4),
        // UNorm (type = 2)
        (2, 0x1D, false) => Ok(Maxwell3dVertexFormat::Unorm8x1),
        (2, 0x18, false) => Ok(Maxwell3dVertexFormat::Unorm8x2),
        (2, 0x0A, false) => Ok(Maxwell3dVertexFormat::Unorm8x4),
        (2, 0x0A, true) => Ok(Maxwell3dVertexFormat::Bgra8Unorm),
        (2, 0x1B, false) => Ok(Maxwell3dVertexFormat::Unorm16x1),
        (2, 0x0F, false) => Ok(Maxwell3dVertexFormat::Unorm16x2),
        (2, 0x03, false) => Ok(Maxwell3dVertexFormat::Unorm16x4),
        // SNorm (type = 1)
        (1, 0x0A, false) => Ok(Maxwell3dVertexFormat::Snorm8x4),
        (1, 0x0F, false) => Ok(Maxwell3dVertexFormat::Snorm16x2),
        (1, 0x03, false) => Ok(Maxwell3dVertexFormat::Snorm16x4),
        // UInt (type = 4)
        (4, 0x1D, false) => Ok(Maxwell3dVertexFormat::Uint8x1),
        (4, 0x18, false) => Ok(Maxwell3dVertexFormat::Uint8x2),
        (4, 0x0A, false) => Ok(Maxwell3dVertexFormat::Uint8x4),
        (4, 0x1B, false) => Ok(Maxwell3dVertexFormat::Uint16x1),
        (4, 0x0F, false) => Ok(Maxwell3dVertexFormat::Uint16x2),
        (4, 0x03, false) => Ok(Maxwell3dVertexFormat::Uint16x4),
        (4, 0x12, false) => Ok(Maxwell3dVertexFormat::Uint32x1),
        (4, 0x04, false) => Ok(Maxwell3dVertexFormat::Uint32x2),
        (4, 0x02, false) => Ok(Maxwell3dVertexFormat::Uint32x3),
        (4, 0x01, false) => Ok(Maxwell3dVertexFormat::Uint32x4),
        // SInt (type = 3)
        (3, 0x1D, false) => Ok(Maxwell3dVertexFormat::Sint8x1),
        (3, 0x18, false) => Ok(Maxwell3dVertexFormat::Sint8x2),
        (3, 0x0A, false) => Ok(Maxwell3dVertexFormat::Sint8x4),
        (3, 0x1B, false) => Ok(Maxwell3dVertexFormat::Sint16x1),
        (3, 0x0F, false) => Ok(Maxwell3dVertexFormat::Sint16x2),
        (3, 0x03, false) => Ok(Maxwell3dVertexFormat::Sint16x4),
        (3, 0x12, false) => Ok(Maxwell3dVertexFormat::Sint32x1),
        (3, 0x04, false) => Ok(Maxwell3dVertexFormat::Sint32x2),
        (3, 0x02, false) => Ok(Maxwell3dVertexFormat::Sint32x3),
        (3, 0x01, false) => Ok(Maxwell3dVertexFormat::Sint32x4),
        (2, 0x34, false) => Ok(Maxwell3dVertexFormat::Unorm8x1),
        (2, 0x32, false) => Ok(Maxwell3dVertexFormat::Unorm8x2),
        (2, 0x13, false) => Ok(Maxwell3dVertexFormat::Unorm8x3),
        (2, 0x33, false) => Ok(Maxwell3dVertexFormat::Unorm8x4),
        (2, 0x05, false) => Ok(Maxwell3dVertexFormat::Unorm16x3),
        (2, 0x30, false) => Ok(Maxwell3dVertexFormat::Unorm1010102),
        (1, 0x1D | 0x34, false) => Ok(Maxwell3dVertexFormat::Snorm8x1),
        (1, 0x18 | 0x32, false) => Ok(Maxwell3dVertexFormat::Snorm8x2),
        (1, 0x13, false) => Ok(Maxwell3dVertexFormat::Snorm8x3),
        (1, 0x33, false) => Ok(Maxwell3dVertexFormat::Snorm8x4),
        (1, 0x1B, false) => Ok(Maxwell3dVertexFormat::Snorm16x1),
        (1, 0x05, false) => Ok(Maxwell3dVertexFormat::Snorm16x3),
        (1, 0x30, false) => Ok(Maxwell3dVertexFormat::Snorm1010102),
        (4, 0x34, false) => Ok(Maxwell3dVertexFormat::Uint8x1),
        (4, 0x32, false) => Ok(Maxwell3dVertexFormat::Uint8x2),
        (4, 0x13, false) => Ok(Maxwell3dVertexFormat::Uint8x3),
        (4, 0x33, false) => Ok(Maxwell3dVertexFormat::Uint8x4),
        (4, 0x05, false) => Ok(Maxwell3dVertexFormat::Uint16x3),
        (4, 0x30, false) => Ok(Maxwell3dVertexFormat::Uint1010102),
        (3, 0x34, false) => Ok(Maxwell3dVertexFormat::Sint8x1),
        (3, 0x32, false) => Ok(Maxwell3dVertexFormat::Sint8x2),
        (3, 0x13, false) => Ok(Maxwell3dVertexFormat::Sint8x3),
        (3, 0x33, false) => Ok(Maxwell3dVertexFormat::Sint8x4),
        (3, 0x05, false) => Ok(Maxwell3dVertexFormat::Sint16x3),
        (3, 0x30, false) => Ok(Maxwell3dVertexFormat::Sint1010102),
        (5, 0x1D | 0x34, false) => Ok(Maxwell3dVertexFormat::Uscaled8x1),
        (5, 0x18 | 0x32, false) => Ok(Maxwell3dVertexFormat::Uscaled8x2),
        (5, 0x13, false) => Ok(Maxwell3dVertexFormat::Uscaled8x3),
        (5, 0x0A | 0x33, false) => Ok(Maxwell3dVertexFormat::Uscaled8x4),
        (5, 0x1B, false) => Ok(Maxwell3dVertexFormat::Uscaled16x1),
        (5, 0x0F, false) => Ok(Maxwell3dVertexFormat::Uscaled16x2),
        (5, 0x05, false) => Ok(Maxwell3dVertexFormat::Uscaled16x3),
        (5, 0x03, false) => Ok(Maxwell3dVertexFormat::Uscaled16x4),
        (5, 0x30, false) => Ok(Maxwell3dVertexFormat::Uscaled1010102),
        (6, 0x1D | 0x34, false) => Ok(Maxwell3dVertexFormat::Sscaled8x1),
        (6, 0x18 | 0x32, false) => Ok(Maxwell3dVertexFormat::Sscaled8x2),
        (6, 0x13, false) => Ok(Maxwell3dVertexFormat::Sscaled8x3),
        (6, 0x0A | 0x33, false) => Ok(Maxwell3dVertexFormat::Sscaled8x4),
        (6, 0x1B, false) => Ok(Maxwell3dVertexFormat::Sscaled16x1),
        (6, 0x0F, false) => Ok(Maxwell3dVertexFormat::Sscaled16x2),
        (6, 0x05, false) => Ok(Maxwell3dVertexFormat::Sscaled16x3),
        (6, 0x03, false) => Ok(Maxwell3dVertexFormat::Sscaled16x4),
        (6, 0x30, false) => Ok(Maxwell3dVertexFormat::Sscaled1010102),
        (7, 0x1B, false) => Ok(Maxwell3dVertexFormat::Half1),
        (7, 0x05, false) => Ok(Maxwell3dVertexFormat::Half3),
        (7, 0x31, false) => Ok(Maxwell3dVertexFormat::Float111110),
        _ => Err(GpuExecError::UnsupportedOp {
            op: "maxwell3d_vertex_format",
        }),
    }
}

/// Translates active Maxwell vertex streams and attributes (`maxwell_3d.h:580-619`) into a
/// multi-stream [`Maxwell3dVertexLayout`], ignoring disabled `constant` slots, accepting
/// `divisor == 0` (`Vertex`) and `divisor == 1` (`Instance`), and failing closed on missing
/// streams, `divisor > 1`, or unsupported attribute formats.
/// Filters active attributes by `vs_inputs` when provided so residual attributes not read by
/// the vertex shader (unless `LoadAttrIndexed` populated all 32 generic slots) do not break draws.
pub fn map_maxwell_vertex_layout_for_inputs(
    vertex_streams: &[Maxwell3dVertexStream],
    vertex_attribs: &[Maxwell3dVertexAttrib],
    vs_inputs: Option<&[AttrId]>,
) -> Result<Maxwell3dVertexLayout, GpuExecError> {
    let active: Vec<&Maxwell3dVertexAttrib> = vertex_attribs
        .iter()
        .filter(|a| {
            !a.constant
                && vs_inputs.is_none_or(|inputs| {
                    inputs
                        .iter()
                        .any(|id| matches!(id, AttrId::Generic(loc, _) if *loc == a.location))
                })
        })
        .collect();
    if active.is_empty() {
        return Ok(Maxwell3dVertexLayout::default());
    }
    let mut stream_specs: BTreeMap<u32, (u32, Maxwell3dVertexInputRate)> = BTreeMap::new();
    let mut attributes = Vec::with_capacity(active.len());
    for attr in active {
        let stream = vertex_streams
            .iter()
            .find(|s| s.index == attr.stream)
            .ok_or(GpuExecError::UnsupportedOp {
                op: "maxwell3d_vertex_stream",
            })?;
        let input_rate = if !stream.instanced {
            Maxwell3dVertexInputRate::Vertex
        } else if stream.divisor == 1 {
            Maxwell3dVertexInputRate::Instance
        } else {
            return Err(GpuExecError::UnsupportedOp {
                op: "maxwell3d_vertex_divisor",
            });
        };
        let format = map_maxwell_vertex_format(attr.format, attr.size, attr.bgra)?;
        let binding = u32::from(stream.index);
        stream_specs.insert(binding, (u32::from(stream.stride), input_rate));
        attributes.push(Maxwell3dVertexAttribute {
            location: u32::from(attr.location),
            binding,
            format,
            offset: u32::from(attr.offset),
        });
    }
    let streams = stream_specs
        .into_iter()
        .map(
            |(binding, (stride, input_rate))| Maxwell3dVertexStreamLayout {
                binding,
                stride,
                input_rate,
            },
        )
        .collect();
    Ok(Maxwell3dVertexLayout {
        streams,
        attributes,
    })
}

pub fn map_maxwell_vertex_layout(
    vertex_streams: &[Maxwell3dVertexStream],
    vertex_attribs: &[Maxwell3dVertexAttrib],
) -> Result<Maxwell3dVertexLayout, GpuExecError> {
    map_maxwell_vertex_layout_for_inputs(vertex_streams, vertex_attribs, None)
}

/// Translates a Maxwell viewport transform + clip snapshot into [`Maxwell3dViewport`], applying
/// `WINDOW_ORIGIN` + `SURFACE_CLIP` Y-flip for `LowerLeft` mode and failing closed on non-finite
/// values, invalid scales, or out-of-range depths.
pub fn map_maxwell_viewport(
    vp: &Maxwell3dViewportSnapshot,
    window_origin: Maxwell3dWindowOrigin,
    surface_clip: Maxwell3dSurfaceClip,
) -> Result<Maxwell3dViewport, GpuExecError> {
    let sx = vp.scale[0];
    let sy = vp.scale[1];
    let tx = vp.translate[0];
    let ty = vp.translate[1];
    // MIN_Z_ZERO_MAX_Z_ONE only overrides the viewport clip range to [0, 1] when depth clamp
    // is active; with depth clamp disabled, VkViewport.{minDepth,maxDepth} must preserve the
    // guest depth range [depth_near, depth_far] for the viewport Z transform.
    let (min_depth, max_depth) = if vp.clip.clip_control.depth_clamp_enable() == Some(true)
        && vp.clip.clip_control.min_z_zero_max_z_one
    {
        (0.0_f32, 1.0_f32)
    } else {
        (
            f32::from_bits(vp.clip.depth_near_bits),
            f32::from_bits(vp.clip.depth_far_bits),
        )
    };
    if !sx.is_finite()
        || !sy.is_finite()
        || !tx.is_finite()
        || !ty.is_finite()
        || min_depth.is_nan()
        || max_depth.is_nan()
    {
        return Err(GpuExecError::InvalidSurface("maxwell3d_invalid_viewport"));
    }
    let min_depth = min_depth.clamp(0.0, 1.0);
    let max_depth = max_depth.clamp(0.0, 1.0);
    let raw_width = 2.0 * sx;
    let (x, width) = if raw_width == 0.0 {
        (tx, 1.0_f32)
    } else if raw_width < 0.0 {
        (tx + sx, -raw_width)
    } else {
        (tx - sx, raw_width)
    };
    let raw_y = ty - sy;
    let raw_height = 2.0 * sy;
    let (y, raw_signed_height) = match window_origin.mode {
        Maxwell3dWindowOriginMode::UpperLeft => (raw_y, raw_height),
        Maxwell3dWindowOriginMode::LowerLeft => {
            (f32::from(surface_clip.height) - raw_y, -raw_height)
        }
    };
    let height = if raw_signed_height == 0.0 {
        1.0_f32
    } else {
        raw_signed_height
    };
    if !x.is_finite() || !y.is_finite() || !width.is_finite() || !height.is_finite() {
        return Err(GpuExecError::InvalidSurface("maxwell3d_invalid_viewport"));
    }
    Ok(Maxwell3dViewport {
        x,
        y,
        width,
        height,
        min_depth,
        max_depth,
    })
}

/// Maps a Maxwell 3D draw with `VIEWPORT_SCALE_OFFSET_ENABLED == 0` into a Vulkan viewport using
/// `SURFACE_CLIP` (falling back to `(0, 0, target_width, target_height)` when clip width/height is
/// zero) and applying the `WINDOW_ORIGIN::LowerLeft` Y-flip (matching `Vibeden vk_rasterizer.cpp:10133-10158`).
fn map_maxwell_unscaled_viewport(
    window_origin: Maxwell3dWindowOrigin,
    surface_clip: Maxwell3dSurfaceClip,
    target_width: u32,
    target_height: u32,
) -> Result<Maxwell3dViewport, GpuExecError> {
    let (raw_x, raw_y, width, raw_height) = if surface_clip.width == 0 || surface_clip.height == 0 {
        let w = u16::try_from(target_width)
            .map_err(|_| GpuExecError::InvalidSurface("maxwell3d_invalid_viewport"))?;
        let h = u16::try_from(target_height)
            .map_err(|_| GpuExecError::InvalidSurface("maxwell3d_invalid_viewport"))?;
        (0.0_f32, 0.0_f32, f32::from(w), f32::from(h))
    } else {
        (
            f32::from(surface_clip.x),
            f32::from(surface_clip.y),
            f32::from(surface_clip.width),
            f32::from(surface_clip.height),
        )
    };
    if width <= 0.0 || raw_height <= 0.0 {
        return Err(GpuExecError::InvalidSurface("maxwell3d_invalid_viewport"));
    }
    let (y, height) = match window_origin.mode {
        Maxwell3dWindowOriginMode::UpperLeft => (raw_y, raw_height),
        Maxwell3dWindowOriginMode::LowerLeft => (raw_y + raw_height, -raw_height),
    };
    Ok(Maxwell3dViewport {
        x: raw_x,
        y,
        width,
        height,
        min_depth: 0.0,
        max_depth: 1.0,
    })
}

fn resolve_draw_viewport(
    cmd: &Maxwell3dDrawSnapshot,
    target_width: u32,
    target_height: u32,
) -> Result<Maxwell3dViewport, GpuExecError> {
    if cmd.viewport_scale_offset_enable {
        map_maxwell_viewport(&cmd.viewport, cmd.window_origin, cmd.surface_clip)
    } else {
        map_maxwell_unscaled_viewport(
            cmd.window_origin,
            cmd.surface_clip,
            target_width,
            target_height,
        )
    }
}

fn forward_branch_target(word_offset: u32, raw: u64) -> Option<u32> {
    if (raw & 0x20) != 0 {
        return None;
    }
    let raw_off = u32::try_from((raw >> 20) & 0x00FF_FFFF).ok()?;
    let signed_off = if (raw_off & 0x0080_0000) != 0 {
        i64::from(raw_off).saturating_sub(0x0100_0000)
    } else {
        i64::from(raw_off)
    };
    let next_pc = i64::from(word_offset).saturating_add(8);
    let target = next_pc.saturating_add(signed_off);
    if target > i64::from(word_offset) {
        let mut target_u32 = u32::try_from(target).ok()?;
        if target_u32.is_multiple_of(32) {
            target_u32 = target_u32.saturating_add(8);
        }
        Some(target_u32)
    } else {
        None
    }
}

/// `BRA` to itself, directly or through the scheduling word before it (`Vibeden` `shader_environment.cpp`).
const SELF_BRANCH: u64 = 0xE240_0FFF_FF00_000F;
const SELF_BRANCH_MASK: u64 = 0xFFFF_FFFF_FF70_FFFF;

/// Fetches raw 32-byte Maxwell `SM_53` SASS bundles from `code_va` up to [`MAX_SHADER_CODE_BYTES`],
/// stopping after an unconditional `EXIT` at or past all forward `BRA`/`PBK`/`SSY`/`PCNT`/`PRET`
/// targets (or if the next bundle is unmapped after a valid `EXIT` was seen).
pub(crate) fn fetch_maxwell_sass_bundles(
    code_va: GpuVAddr,
    bus: &mut dyn GpuMemoryBus,
) -> Result<Vec<u8>, GpuExecError> {
    if code_va.get() == 0 {
        return Err(GpuExecError::UnmappedGpuVa {
            gpu_va: code_va,
            len: ByteLen::new(u64::from(SASS_BUNDLE_BYTES)),
        });
    }
    let mut out = Vec::with_capacity(256);
    let mut code_off: u32 = 0;
    let mut max_branch_target: u32 = 0;
    let mut saw_exit = false;
    let mut saw_brx = false;
    let mut reached_final_exit = false;

    while code_off < MAX_SHADER_CODE_BYTES {
        let bundle_va =
            code_va
                .get()
                .checked_add(u64::from(code_off))
                .ok_or(GpuExecError::UnmappedGpuVa {
                    gpu_va: code_va,
                    len: ByteLen::new(u64::from(SASS_BUNDLE_BYTES)),
                })?;
        let mut bundle = [0u8; 32];
        match bus.read_gpu(GpuVAddr::new(bundle_va), &mut bundle) {
            Ok(()) => {}
            Err(GpuExecError::UnmappedGpuVa { .. }) if saw_exit => break,
            Err(e) => return Err(e),
        }
        out.extend_from_slice(&bundle);

        for slot_idx in 0u32..3u32 {
            let slot_byte = slot_idx.saturating_add(1).saturating_mul(8);
            let word_off = code_off.saturating_add(slot_byte);
            let start = usize::try_from(slot_byte).unwrap_or(8);
            let end = start.saturating_add(8);
            let word_slice = bundle
                .get(start..end)
                .ok_or(GpuExecError::InvalidSurface("maxwell3d_sass_bundle_bounds"))?;
            let raw_arr: [u8; 8] = word_slice
                .try_into()
                .map_err(|_| GpuExecError::InvalidSurface("maxwell3d_sass_bundle_bounds"))?;
            let raw = u64::from_le_bytes(raw_arr);
            if let Ok(insn) = decode_instruction(word_off, raw) {
                if matches!(
                    insn.opcode,
                    MaxwellOpcode::Bra
                        | MaxwellOpcode::Pbk
                        | MaxwellOpcode::Ssy
                        | MaxwellOpcode::Pcnt
                        | MaxwellOpcode::Pret
                ) && !insn.pred.is_always_false()
                    && let Some(target) = forward_branch_target(word_off, raw)
                {
                    max_branch_target = max_branch_target.max(target);
                }
                saw_brx |= insn.opcode == MaxwellOpcode::Brx;
                // Where `BRX` goes is not known yet, so only the branch to itself that compilers put
                // after the last instruction ends such a program.
                if saw_brx && raw & SELF_BRANCH_MASK == SELF_BRANCH {
                    reached_final_exit = saw_exit;
                }
                if insn.opcode == MaxwellOpcode::Exit
                    && insn.pred.is_always_true()
                    && (raw & 0x1F) == 0x0F
                {
                    saw_exit = true;
                    if word_off >= max_branch_target && !saw_brx {
                        reached_final_exit = true;
                    }
                }
            }
        }

        if reached_final_exit {
            break;
        }
        code_off = code_off.saturating_add(SASS_BUNDLE_BYTES);
    }

    if !saw_exit {
        return Err(GpuExecError::InvalidSurface(
            "maxwell3d_shader_missing_exit",
        ));
    }
    Ok(out)
}

/// Fetches an 80-byte Maxwell SPH header followed by 32-byte SASS bundles from `bus` up to
/// [`MAX_SHADER_CODE_BYTES`], stopping after an unconditional `EXIT` at or past all forward
/// `BRA`/`PBK`/`SSY`/`PCNT` targets (or if the next bundle is unmapped after a valid `EXIT` was
/// seen).
pub fn fetch_maxwell_shader_bytecode(
    gpu_va: GpuVAddr,
    expected_stage: ShaderStage,
    bus: &mut dyn GpuMemoryBus,
) -> Result<Vec<u8>, GpuExecError> {
    if gpu_va.get() == 0 {
        return Err(GpuExecError::UnmappedGpuVa {
            gpu_va,
            len: ByteLen::new(SPH_HEADER_BYTES_U64),
        });
    }
    let mut header_bytes = [0u8; MAXWELL_HEADER_BYTES];
    bus.read_gpu(gpu_va, &mut header_bytes)?;
    let header = MaxwellHeader::parse(&header_bytes)
        .map_err(|_| GpuExecError::InvalidSurface("maxwell3d_invalid_shader_header"))?;
    if header.stage != expected_stage {
        return Err(GpuExecError::InvalidSurface(
            "maxwell3d_shader_stage_mismatch",
        ));
    }
    let code_va =
        gpu_va
            .get()
            .checked_add(SPH_HEADER_BYTES_U64)
            .ok_or(GpuExecError::UnmappedGpuVa {
                gpu_va,
                len: ByteLen::new(u64::from(SASS_BUNDLE_BYTES)),
            })?;
    let code = fetch_maxwell_sass_bundles(GpuVAddr::new(code_va), bus)?;
    let mut out = Vec::with_capacity(MAXWELL_HEADER_BYTES.saturating_add(code.len()));
    out.extend_from_slice(&header_bytes);
    out.extend_from_slice(&code);
    Ok(out)
}

fn map_tsc_filter(filter: TextureFilter) -> Maxwell3dFilter {
    match filter {
        TextureFilter::Nearest => Maxwell3dFilter::Nearest,
        TextureFilter::Linear => Maxwell3dFilter::Linear,
    }
}

fn map_tsc_mipmap_mode(filter: TextureMipmapFilter) -> Maxwell3dMipmapMode {
    match filter {
        TextureMipmapFilter::None | TextureMipmapFilter::Nearest => Maxwell3dMipmapMode::Nearest,
        TextureMipmapFilter::Linear => Maxwell3dMipmapMode::Linear,
    }
}

fn map_tsc_wrap(mode: WrapMode, is_linear: bool) -> Result<Maxwell3dAddressMode, GpuExecError> {
    match mode {
        WrapMode::Wrap => Ok(Maxwell3dAddressMode::Repeat),
        WrapMode::Mirror => Ok(Maxwell3dAddressMode::MirroredRepeat),
        WrapMode::ClampToEdge => Ok(Maxwell3dAddressMode::ClampToEdge),
        // Per Vibeden `maxwell_to_vk.cpp:65-71` (GL_CLAMP): Linear -> ClampToBorder, Nearest -> ClampToEdge.
        WrapMode::Clamp => {
            if is_linear {
                Ok(Maxwell3dAddressMode::ClampToBorder)
            } else {
                Ok(Maxwell3dAddressMode::ClampToEdge)
            }
        }
        WrapMode::Border => Ok(Maxwell3dAddressMode::ClampToBorder),
        WrapMode::MirrorOnceClampToEdge | WrapMode::MirrorOnceClampOgl => {
            Ok(Maxwell3dAddressMode::MirrorClampToEdge)
        }
        WrapMode::MirrorOnceBorder => Err(GpuExecError::UnsupportedOp {
            op: "maxwell3d_tsc_mirror_once_border_unsupported",
        }),
    }
}

fn map_tsc_compare_op(func: DepthCompareFunc) -> CompareOp {
    match func {
        DepthCompareFunc::Never => CompareOp::Never,
        DepthCompareFunc::Less => CompareOp::Less,
        DepthCompareFunc::Equal => CompareOp::Equal,
        DepthCompareFunc::LessEqual => CompareOp::LessOrEqual,
        DepthCompareFunc::Greater => CompareOp::Greater,
        DepthCompareFunc::NotEqual => CompareOp::NotEqual,
        DepthCompareFunc::GreaterEqual => CompareOp::GreaterOrEqual,
        DepthCompareFunc::Always => CompareOp::Always,
    }
}

fn map_tsc_border_color(
    bits: [u32; 4],
    srgb_conversion: bool,
    srgb_border_rgb: [u8; 3],
    uses_border: bool,
) -> Result<Maxwell3dBorderColor, GpuExecError> {
    if !uses_border {
        return Ok(Maxwell3dBorderColor::FloatTransparentBlack);
    }
    let zero = 0.0_f32.to_bits();
    let one = 1.0_f32.to_bits();
    let color = if bits == [zero, zero, zero, zero] {
        Maxwell3dBorderColor::FloatTransparentBlack
    } else if bits == [zero, zero, zero, one] {
        Maxwell3dBorderColor::FloatOpaqueBlack
    } else if bits == [one, one, one, one] {
        Maxwell3dBorderColor::FloatOpaqueWhite
    } else if bits == [0, 0, 0, 1] {
        Maxwell3dBorderColor::IntOpaqueBlack
    } else if bits == [1, 1, 1, 1] {
        Maxwell3dBorderColor::IntOpaqueWhite
    } else {
        return Err(GpuExecError::UnsupportedOp {
            op: "maxwell3d_tsc_custom_border_color",
        });
    };
    if srgb_conversion {
        let srgb_ok = match color {
            Maxwell3dBorderColor::FloatTransparentBlack
            | Maxwell3dBorderColor::FloatOpaqueBlack => srgb_border_rgb == [0, 0, 0],
            Maxwell3dBorderColor::FloatOpaqueWhite => srgb_border_rgb == [255, 255, 255],
            Maxwell3dBorderColor::IntTransparentBlack
            | Maxwell3dBorderColor::IntOpaqueBlack
            | Maxwell3dBorderColor::IntOpaqueWhite => false,
        };
        if !srgb_ok {
            return Err(GpuExecError::UnsupportedOp {
                op: "maxwell3d_tsc_custom_border_color",
            });
        }
    }
    Ok(color)
}

/// Matches NVIDIA `g80_max_anisotropy` (`rnndb g80_defs.xml`, Mesa `nv50_state.c`).
fn map_tsc_max_anisotropy(raw: u8) -> f32 {
    match raw {
        0 => 1.0,
        1 => 2.0,
        2 => 4.0,
        3 => 6.0,
        4 => 8.0,
        5 => 10.0,
        6 => 12.0,
        _ => 16.0,
    }
}

pub(crate) fn build_sampler_from_tsc(
    tsc: &TscDescriptor,
) -> Result<Maxwell3dSamplerConfig, GpuExecError> {
    if tsc.reduction != SamplerReduction::WeightedAverage {
        return Err(GpuExecError::UnsupportedOp {
            op: "maxwell3d_tsc_sampler_reduction_unsupported",
        });
    }
    // Per Vibeden `vk_texture_cache.cpp:4211-4219` (#280 [D4]), `WrapMode::Clamp` uses mag_filter.
    let is_linear = tsc.mag_filter == TextureFilter::Linear;
    let address_u = map_tsc_wrap(tsc.wrap[0], is_linear)?;
    let address_v = map_tsc_wrap(tsc.wrap[1], is_linear)?;
    let address_w = map_tsc_wrap(tsc.wrap[2], is_linear)?;
    let uses_border = matches!(address_u, Maxwell3dAddressMode::ClampToBorder)
        || matches!(address_v, Maxwell3dAddressMode::ClampToBorder)
        || matches!(address_w, Maxwell3dAddressMode::ClampToBorder);
    let border_color = map_tsc_border_color(
        tsc.border_color_bits,
        tsc.srgb_conversion,
        tsc.srgb_border_rgb,
        uses_border,
    )?;
    let (min_lod, max_lod) = if tsc.mipmap_filter == TextureMipmapFilter::None {
        // Vulkan requires maxLod >= minLod; Tegra disables mipmapping by clamping
        // to [0.0, 0.25] regardless of min_lod_clamp (matches Vibeden vk_texture_cache.cpp).
        (0.0f32, 0.25f32)
    } else {
        let min = f32::from(tsc.min_lod_clamp_q4_8) / 256.0;
        let max = (f32::from(tsc.max_lod_clamp_q4_8) / 256.0).max(min);
        (min, max)
    };
    let mip_lod_bias = f32::from(tsc.mip_lod_bias_q5_8) / 256.0;
    let compare_op = tsc
        .depth_compare_enabled
        .then(|| map_tsc_compare_op(tsc.depth_compare_func));
    Ok(Maxwell3dSamplerConfig {
        min_filter: map_tsc_filter(tsc.min_filter),
        mag_filter: map_tsc_filter(tsc.mag_filter),
        mipmap_mode: map_tsc_mipmap_mode(tsc.mipmap_filter),
        address_u,
        address_v,
        address_w,
        mip_lod_bias_bits: mip_lod_bias.to_bits(),
        min_lod_bits: min_lod.to_bits(),
        max_lod_bits: max_lod.to_bits(),
        compare_op,
        max_anisotropy_bits: map_tsc_max_anisotropy(tsc.max_anisotropy_raw).to_bits(),
        border_color,
    })
}

fn map_tic_swizzle(src: SwizzleSource) -> vk::ComponentSwizzle {
    match src {
        SwizzleSource::Zero => vk::ComponentSwizzle::ZERO,
        SwizzleSource::R => vk::ComponentSwizzle::R,
        SwizzleSource::G => vk::ComponentSwizzle::G,
        SwizzleSource::B => vk::ComponentSwizzle::B,
        SwizzleSource::A => vk::ComponentSwizzle::A,
        SwizzleSource::OneInt | SwizzleSource::OneFloat => vk::ComponentSwizzle::ONE,
    }
}

fn map_tic_texture_type(tt: TextureType) -> Result<TexTarget, GpuExecError> {
    match tt {
        TextureType::Texture1D => Ok(TexTarget::Color1D),
        TextureType::Texture1DArray => Ok(TexTarget::ColorArray1D),
        TextureType::Texture2D | TextureType::Texture2DNoMipmap => Ok(TexTarget::Color2D),
        TextureType::Texture2DArray => Ok(TexTarget::ColorArray2D),
        TextureType::Texture3D => Ok(TexTarget::Color3D),
        TextureType::TextureCubemap => Ok(TexTarget::ColorCube),
        TextureType::TextureCubeArray => Ok(TexTarget::ColorArrayCube),
        TextureType::Texture1DBuffer => Err(GpuExecError::UnsupportedOp {
            op: "maxwell3d_tic_1d_buffer",
        }),
    }
}

const fn ceil_div_u32(n: u32, d: u32) -> u32 {
    if d <= 1 {
        return n;
    }
    match n.saturating_add(d.saturating_sub(1)).checked_div(d) {
        Some(q) => q,
        None => n,
    }
}

/// Matches Tegra X1 `AdjustTileSize` (`Vibeden util.cpp:80-94`): shrinks `shift` while
/// `unit_factor << (shift - 1) >= dimension` (`unit_factor = 8` for GOB height, `1` for depth).
fn adjust_tile_size(shift: u8, unit_factor: u32, dimension: u32) -> u8 {
    let mut s = shift.min(5);
    for _ in 0..5 {
        if s == 0 || (unit_factor << s.saturating_sub(1)) < dimension {
            break;
        }
        s = s.saturating_sub(1);
    }
    s
}

/// Matches Tegra X1 `AlignLayerSize` (`Vibeden util.cpp:306-318`, `tegra_swizzle`):
/// uses **pixel height** (`base_height`), not block rows.
fn align_layer_size(
    size_bytes: u64,
    base_height: u32,
    base_depth: u32,
    base_height_log2: u8,
    base_depth_log2: u8,
) -> Result<u64, GpuExecError> {
    let bh = adjust_tile_size(base_height_log2, 8, base_height);
    let bd = adjust_tile_size(base_depth_log2, 1, base_depth);
    let block_shift = 9u32
        .saturating_add(u32::from(bh))
        .saturating_add(u32::from(bd));
    let align = 1u64 << block_shift;
    let rem = size_bytes.checked_rem(align).unwrap_or(0);
    if rem == 0 {
        Ok(size_bytes)
    } else {
        size_bytes
            .checked_add(align.saturating_sub(rem))
            .ok_or(GpuExecError::InvalidSurface("maxwell3d_tic_size_overflow"))
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct BlockLinearMipLayout {
    offset: u64,
    width: u32,
    height: u32,
    depth: u32,
    row_bytes: u32,
    blocks_y: u32,
    height_log2: u8,
    depth_log2: u8,
    footprint: u64,
}

#[expect(
    clippy::too_many_arguments,
    reason = "computes pure Tegra X1 block-linear mipmap chain offsets and aligned layer stride"
)]
fn compute_block_linear_mip_layout(
    width: u32,
    height: u32,
    depth: u32,
    block_w: u32,
    block_h: u32,
    bytes_per_block: u32,
    base_height_log2: u8,
    base_depth_log2: u8,
    is_1d: bool,
    is_3d: bool,
    total_mips: u32,
) -> Result<(Vec<BlockLinearMipLayout>, u64), GpuExecError> {
    let mut mips = Vec::with_capacity(usize::try_from(total_mips).unwrap_or(16));
    let mut layer_stride: u64 = 0;
    for m in 0..total_mips {
        let mw = (width >> m).max(1);
        let mh = if is_1d { 1 } else { (height >> m).max(1) };
        let md = if is_3d { (depth >> m).max(1) } else { 1 };
        let bx = ceil_div_u32(mw, block_w);
        let by = ceil_div_u32(mh, block_h);
        let row_bytes = bx
            .checked_mul(bytes_per_block)
            .ok_or(GpuExecError::InvalidSurface("maxwell3d_tic_size_overflow"))?;
        // Single-mip surfaces preserve the descriptor's block_height/block_depth unshrunk
        // (matches Vibeden util.cpp:176-182).
        let (mip_height_log2, mip_depth_log2) = if total_mips == 1 {
            (base_height_log2, if is_3d { base_depth_log2 } else { 0 })
        } else {
            (
                adjust_tile_size(base_height_log2, 8, by),
                if is_3d {
                    adjust_tile_size(base_depth_log2, 1, md)
                } else {
                    0
                },
            )
        };
        let foot =
            block_linear_footprint_bytes(row_bytes, by, md, mip_height_log2, mip_depth_log2)?.get();
        mips.push(BlockLinearMipLayout {
            offset: layer_stride,
            width: mw,
            height: mh,
            depth: md,
            row_bytes,
            blocks_y: by,
            height_log2: mip_height_log2,
            depth_log2: mip_depth_log2,
            footprint: foot,
        });
        layer_stride = layer_stride
            .checked_add(foot)
            .ok_or(GpuExecError::InvalidSurface("maxwell3d_tic_size_overflow"))?;
    }
    let base_h = if is_1d {
        1
    } else {
        ceil_div_u32(height.max(1), block_h).saturating_mul(block_h)
    };
    let base_d = if is_3d { depth.max(1) } else { 1 };
    let aligned_stride = align_layer_size(
        layer_stride,
        base_h,
        base_d,
        base_height_log2,
        if is_3d { base_depth_log2 } else { 0 },
    )?;
    Ok((mips, aligned_stride))
}

fn read_descriptor_words(
    pool: Maxwell3dDescriptorPool,
    index: u32,
    bus: &mut dyn GpuMemoryBus,
) -> Result<[u32; 8], GpuExecError> {
    if pool.address.get() == 0 || index > pool.limit {
        return Err(GpuExecError::InvalidSurface("maxwell3d_descriptor_oob"));
    }
    let byte_off = u64::from(index)
        .checked_mul(DESCRIPTOR_BYTES)
        .ok_or(GpuExecError::InvalidSurface("maxwell3d_descriptor_oob"))?;
    let desc_va = pool
        .address
        .get()
        .checked_add(byte_off)
        .ok_or(GpuExecError::UnmappedGpuVa {
            gpu_va: pool.address,
            len: ByteLen::new(DESCRIPTOR_BYTES),
        })?;
    let mut raw = [0u8; 32];
    bus.read_gpu(GpuVAddr::new(desc_va), &mut raw)?;
    let mut words = [0u32; 8];
    for (dst, chunk) in words.iter_mut().zip(raw.as_chunks::<4>().0) {
        *dst = u32::from_le_bytes(*chunk);
    }
    Ok(words)
}

pub(crate) fn check_surface_limit(actual: usize) -> Result<(), GpuExecError> {
    if actual > DEFAULT_MAX_SURFACE_BYTES {
        return Err(GpuExecError::LimitExceeded {
            field: "max_surface_bytes",
            actual,
            limit: DEFAULT_MAX_SURFACE_BYTES,
        });
    }
    Ok(())
}

pub(crate) fn check_astc_decoded_limit(actual: usize) -> Result<(), GpuExecError> {
    if actual > MAX_ASTC_DECODED_SURFACE_BYTES {
        return Err(GpuExecError::LimitExceeded {
            field: "max_astc_decoded_bytes",
            actual,
            limit: MAX_ASTC_DECODED_SURFACE_BYTES,
        });
    }
    Ok(())
}

#[derive(Clone)]
pub(crate) struct TicDecodedData {
    pub(crate) vk_format: vk::Format,
    pub(crate) is_bc: bool,
    pub(crate) aspect: vk::ImageAspectFlags,
    pub(crate) target: TexTarget,
    pub(crate) width: u32,
    pub(crate) height: u32,
    pub(crate) depth: u32,
    pub(crate) array_layers: u32,
    pub(crate) mip_levels: u32,
    pub(crate) swizzle: [vk::ComponentSwizzle; 4],
    pub(crate) mip_regions: Vec<Maxwell3dMipCopyRegion>,
    pub(crate) guest_footprint: u64,
    pub(crate) content_id: u64,
    pub(crate) pixels: Arc<[u8]>,
}

fn read_tic_pitch_chain(
    tic: &TicDescriptor,
    block_w: u32,
    block_h: u32,
    bytes_per_block: u32,
    view_h: u32,
    read_gpu: &mut impl FnMut(GpuVAddr, &mut [u8]) -> Result<(), GpuExecError>,
) -> Result<(Vec<u8>, Vec<Maxwell3dMipCopyRegion>, u64), GpuExecError> {
    let bx = ceil_div_u32(tic.width, block_w);
    let by = ceil_div_u32(view_h, block_h);
    let row_bytes = bx
        .checked_mul(bytes_per_block)
        .ok_or(GpuExecError::InvalidSurface("maxwell3d_tic_size_overflow"))?;
    let data = read_tic_pitch_data(tic, row_bytes, by, read_gpu)?;
    let pitch_foot = u64::from(tic.pitch_bytes)
        .checked_mul(u64::from(by))
        .ok_or(GpuExecError::InvalidSurface("maxwell3d_tic_size_overflow"))?;
    let regions = vec![Maxwell3dMipCopyRegion {
        mip_level: 0,
        width: tic.width,
        height: view_h,
        depth: 1,
        buffer_offset: 0,
        buffer_row_length: 0,
        buffer_image_height: 0,
    }];
    Ok((data, regions, pitch_foot))
}

fn read_tic_pitch_data(
    tic: &TicDescriptor,
    row_bytes: u32,
    blocks_y: u32,
    read_gpu: &mut impl FnMut(GpuVAddr, &mut [u8]) -> Result<(), GpuExecError>,
) -> Result<Vec<u8>, GpuExecError> {
    if tic.pitch_bytes < row_bytes {
        return Err(GpuExecError::InvalidSurface(
            "maxwell3d_tic_pitch_too_small",
        ));
    }
    let total_u64 = u64::from(row_bytes)
        .checked_mul(u64::from(blocks_y))
        .ok_or(GpuExecError::InvalidSurface("maxwell3d_tic_size_overflow"))?;
    let total_usize = usize::try_from(total_u64)
        .map_err(|_| GpuExecError::InvalidSurface("maxwell3d_tic_size_overflow"))?;
    check_surface_limit(total_usize)?;
    let row_usize = usize::try_from(row_bytes)
        .map_err(|_| GpuExecError::InvalidSurface("maxwell3d_tic_size_overflow"))?;
    let mut linear = vec![0u8; total_usize];
    for y in 0..blocks_y {
        let src_off = u64::from(y)
            .checked_mul(u64::from(tic.pitch_bytes))
            .and_then(|o| tic.address.get().checked_add(o))
            .ok_or(GpuExecError::UnmappedGpuVa {
                gpu_va: tic.address,
                len: ByteLen::new(u64::from(row_bytes)),
            })?;
        let dst_start = usize::try_from(y)
            .ok()
            .and_then(|yi| yi.checked_mul(row_usize))
            .ok_or(GpuExecError::InvalidSurface("maxwell3d_tic_size_overflow"))?;
        let dst_end = dst_start
            .checked_add(row_usize)
            .ok_or(GpuExecError::InvalidSurface("maxwell3d_tic_size_overflow"))?;
        let dst_row = linear
            .get_mut(dst_start..dst_end)
            .ok_or(GpuExecError::InvalidSurface("maxwell3d_tic_size_overflow"))?;
        read_gpu(GpuVAddr::new(src_off), dst_row)?;
    }
    Ok(linear)
}

type BlockLinearChainDecoded = (Vec<u8>, Vec<Maxwell3dMipCopyRegion>, u64);

#[expect(
    clippy::too_many_arguments,
    reason = "decodes Tegra X1 block-linear mipmap chain across layers and 3D slices"
)]
fn read_tic_block_linear_chain(
    tic: &TicDescriptor,
    block_w: u32,
    block_h: u32,
    bytes_per_block: u32,
    is_1d: bool,
    is_3d: bool,
    array_layers: u32,
    min_mip: u32,
    max_mip: u32,
    total_mips: u32,
    read_gpu: &mut impl FnMut(GpuVAddr, &mut [u8]) -> Result<(), GpuExecError>,
) -> Result<BlockLinearChainDecoded, GpuExecError> {
    let (mip_offsets, layer_stride) = compute_block_linear_mip_layout(
        tic.width,
        tic.height,
        tic.depth,
        block_w,
        block_h,
        bytes_per_block,
        tic.block_size_log2[1],
        tic.block_size_log2[2],
        is_1d,
        is_3d,
        total_mips,
    )?;

    let offset_align = usize::try_from(bytes_per_block.max(4))
        .map_err(|_| GpuExecError::InvalidSurface("maxwell3d_tic_size_overflow"))?;
    let mut out_bytes = Vec::new();
    let mut regions = Vec::new();
    let mut max_guest_end = 0u64;
    for m in min_mip..=max_mip {
        let m_idx = usize::try_from(m).unwrap_or(0);
        let mip = *mip_offsets
            .get(m_idx)
            .ok_or(GpuExecError::InvalidSurface("maxwell3d_tic_size_overflow"))?;
        let rem = out_bytes.len().checked_rem(offset_align).unwrap_or(0);
        if rem != 0 {
            let padded_len = out_bytes
                .len()
                .checked_add(offset_align.saturating_sub(rem))
                .ok_or(GpuExecError::InvalidSurface("maxwell3d_tic_size_overflow"))?;
            check_surface_limit(padded_len)?;
            out_bytes.resize(padded_len, 0);
        }
        let buf_offset = u64::try_from(out_bytes.len())
            .map_err(|_| GpuExecError::InvalidSurface("maxwell3d_tic_size_overflow"))?;
        let slice_bytes_u64 = u64::from(mip.row_bytes)
            .checked_mul(u64::from(mip.blocks_y))
            .ok_or(GpuExecError::InvalidSurface("maxwell3d_tic_size_overflow"))?;
        let slice_usize = usize::try_from(slice_bytes_u64)
            .map_err(|_| GpuExecError::InvalidSurface("maxwell3d_tic_size_overflow"))?;
        let foot_usize = usize::try_from(mip.footprint)
            .map_err(|_| GpuExecError::InvalidSurface("maxwell3d_tic_size_overflow"))?;
        check_surface_limit(foot_usize)?;
        let mut tiled = vec![0u8; foot_usize];
        let mut linear_slice = vec![0u8; slice_usize];
        for layer in 0..array_layers {
            let abs_layer = u64::from(tic.base_layer).saturating_add(u64::from(layer));
            let rel_off = abs_layer
                .checked_mul(layer_stride)
                .and_then(|lo| lo.checked_add(mip.offset))
                .ok_or(GpuExecError::UnmappedGpuVa {
                    gpu_va: tic.address,
                    len: ByteLen::new(mip.footprint),
                })?;
            let rel_end = rel_off
                .checked_add(mip.footprint)
                .ok_or(GpuExecError::InvalidSurface("maxwell3d_tic_size_overflow"))?;
            max_guest_end = max_guest_end.max(rel_end);
            let src_va =
                tic.address
                    .get()
                    .checked_add(rel_off)
                    .ok_or(GpuExecError::UnmappedGpuVa {
                        gpu_va: tic.address,
                        len: ByteLen::new(mip.footprint),
                    })?;
            read_gpu(GpuVAddr::new(src_va), &mut tiled)?;
            for z in 0..mip.depth {
                let rect = BlockLinearSubrect {
                    surface: BlockLinearSurfaceDesc {
                        width_bytes: mip.row_bytes,
                        height: mip.blocks_y,
                        depth: mip.depth,
                        block_height_log2: mip.height_log2,
                        block_depth_log2: mip.depth_log2,
                    },
                    origin_x_bytes: 0,
                    origin_y: 0,
                    origin_z: z,
                    extent_x_bytes: mip.row_bytes,
                    num_lines: mip.blocks_y,
                    pitch_linear: mip.row_bytes,
                    reverse_linear_rows: false,
                };
                unswizzle_subrect(&mut linear_slice, &tiled, rect)?;
                check_surface_limit(out_bytes.len().saturating_add(linear_slice.len()))?;
                out_bytes.extend_from_slice(&linear_slice);
            }
        }
        regions.push(Maxwell3dMipCopyRegion {
            mip_level: m.saturating_sub(min_mip),
            width: mip.width,
            height: mip.height,
            depth: mip.depth,
            buffer_offset: buf_offset,
            buffer_row_length: 0,
            buffer_image_height: 0,
        });
    }
    Ok((out_bytes, regions, max_guest_end))
}

fn decode_astc_2d_mip_chain(
    raw_bytes: &[u8],
    raw_regions: &[Maxwell3dMipCopyRegion],
    array_layers: u32,
    block_w: u32,
    block_h: u32,
    is_srgb: bool,
) -> Result<(Vec<u8>, Vec<Maxwell3dMipCopyRegion>), GpuExecError> {
    let mut total_decoded_bytes = 0usize;
    for reg in raw_regions {
        let slice_out_bytes = usize::try_from(reg.width)
            .ok()
            .and_then(|w| w.checked_mul(usize::try_from(reg.height).ok()?))
            .and_then(|px| px.checked_mul(4))
            .ok_or(GpuExecError::InvalidSurface("maxwell3d_tic_size_overflow"))?;
        let num_slices = usize::try_from(
            array_layers
                .checked_mul(reg.depth)
                .ok_or(GpuExecError::InvalidSurface("maxwell3d_tic_size_overflow"))?,
        )
        .map_err(|_| GpuExecError::InvalidSurface("maxwell3d_tic_size_overflow"))?;
        let mip_out_bytes = slice_out_bytes
            .checked_mul(num_slices)
            .ok_or(GpuExecError::InvalidSurface("maxwell3d_tic_size_overflow"))?;
        total_decoded_bytes = total_decoded_bytes
            .checked_add(mip_out_bytes)
            .ok_or(GpuExecError::InvalidSurface("maxwell3d_tic_size_overflow"))?;
    }
    check_astc_decoded_limit(total_decoded_bytes)?;

    let mut decoded_bytes = Vec::with_capacity(total_decoded_bytes);
    let mut decoded_regions = Vec::with_capacity(raw_regions.len());
    for reg in raw_regions {
        let bx = ceil_div_u32(reg.width, block_w);
        let by = ceil_div_u32(reg.height, block_h);
        let slice_src_bytes = usize::try_from(bx)
            .ok()
            .and_then(|x| x.checked_mul(usize::try_from(by).ok()?))
            .and_then(|n| n.checked_mul(16))
            .ok_or(GpuExecError::InvalidSurface("maxwell3d_tic_size_overflow"))?;
        let base_off = usize::try_from(reg.buffer_offset)
            .map_err(|_| GpuExecError::InvalidSurface("maxwell3d_tic_size_overflow"))?;
        let dst_buf_off = u64::try_from(decoded_bytes.len())
            .map_err(|_| GpuExecError::InvalidSurface("maxwell3d_tic_size_overflow"))?;
        let num_slices = array_layers
            .checked_mul(reg.depth)
            .ok_or(GpuExecError::InvalidSurface("maxwell3d_tic_size_overflow"))?;
        for s in 0..num_slices {
            let s_u = usize::try_from(s)
                .map_err(|_| GpuExecError::InvalidSurface("maxwell3d_tic_size_overflow"))?;
            let src_start = s_u
                .checked_mul(slice_src_bytes)
                .and_then(|o| base_off.checked_add(o))
                .ok_or(GpuExecError::InvalidSurface("maxwell3d_tic_size_overflow"))?;
            let src_end = src_start
                .checked_add(slice_src_bytes)
                .ok_or(GpuExecError::InvalidSurface("maxwell3d_tic_size_overflow"))?;
            let slice_src = raw_bytes
                .get(src_start..src_end)
                .ok_or(GpuExecError::InvalidSurface("maxwell3d_tic_size_overflow"))?;
            let rgba = crate::astc::decode_astc_2d_surface(
                slice_src, reg.width, reg.height, block_w, block_h, is_srgb,
            )
            .map_err(GpuExecError::InvalidSurface)?;
            decoded_bytes.extend_from_slice(&rgba);
        }
        decoded_regions.push(Maxwell3dMipCopyRegion {
            buffer_offset: dst_buf_off,
            ..*reg
        });
    }
    Ok((decoded_bytes, decoded_regions))
}

pub(crate) fn read_tic_texture_data(
    tic: &TicDescriptor,
    bus: &mut dyn GpuMemoryBus,
) -> Result<TicDecodedData, GpuExecError> {
    read_tic_texture_data_with_reader(tic, &mut |va, dst| bus.read_gpu(va, dst))
}

fn read_tic_texture_data_with_reader(
    tic: &TicDescriptor,
    read_gpu: &mut impl FnMut(GpuVAddr, &mut [u8]) -> Result<(), GpuExecError>,
) -> Result<TicDecodedData, GpuExecError> {
    let vk_format =
        map_tic_format_to_vk(tic.format, tic.component_types, tic.srgb).map_err(|_| {
            GpuExecError::UnsupportedOp {
                op: "maxwell3d_tic_format",
            }
        })?;
    let fmt_info = tic
        .format
        .format_info()
        .ok_or(GpuExecError::UnsupportedOp {
            op: "maxwell3d_tic_format",
        })?;
    let target = map_tic_texture_type(tic.texture_type)?;
    if tic.msaa_mode != MsaaMode::Msaa1x1 {
        return Err(GpuExecError::UnsupportedOp {
            op: "maxwell3d_tic_msaa",
        });
    }
    if tic.is_sparse {
        return Err(GpuExecError::UnsupportedOp {
            op: "maxwell3d_tic_sparse",
        });
    }
    if tic.tile_width_in_gobs != 0 {
        return Err(GpuExecError::UnsupportedOp {
            op: "maxwell3d_tic_tile_width_in_gobs_unsupported",
        });
    }
    if tic.address.get() == 0 {
        return Err(GpuExecError::InvalidSurface("maxwell3d_tic_invalid_dims"));
    }
    let swizzle = tic_host_swizzle(tic)?;
    let (depth, array_layers) = match target {
        TexTarget::Color1D | TexTarget::Color2D | TexTarget::Color2DMs => (1, 1),
        TexTarget::ColorArray1D | TexTarget::ColorArray2D | TexTarget::ColorArray2DMs => {
            (1, tic.depth.max(1))
        }
        TexTarget::Color3D => (tic.depth.max(1), 1),
        TexTarget::ColorCube => (1, 6),
        TexTarget::ColorArrayCube => (1, tic.depth.max(1).saturating_mul(6)),
    };
    let is_1d = matches!(target, TexTarget::Color1D | TexTarget::ColorArray1D);
    let is_3d = target == TexTarget::Color3D;
    let (min_mip, max_mip, total_mips) = if tic.texture_type == TextureType::Texture2DNoMipmap {
        (0u32, 0u32, 1u32)
    } else {
        let max_valid_mip = tic.max_mip_level;
        let min_m = u32::from(tic.res_min_mip_level.min(max_valid_mip));
        let max_m = if tic.res_max_mip_level >= tic.res_min_mip_level {
            u32::from(tic.res_max_mip_level.min(max_valid_mip))
        } else {
            u32::from(max_valid_mip)
        }
        .max(min_m);
        let total = u32::from(max_valid_mip).saturating_add(1);
        (min_m, max_m, total)
    };
    let mip_levels = max_mip.saturating_sub(min_mip).saturating_add(1);
    let view_w = (tic.width >> min_mip).max(1);
    let view_h = if is_1d {
        1
    } else {
        (tic.height >> min_mip).max(1)
    };
    let is_bc = is_bc_vk_format(vk_format);
    let is_astc = is_astc_2d_tic_format(tic.format);
    let view_d = if is_3d { (depth >> min_mip).max(1) } else { 1 };
    validate_texture_view_geometry(
        target,
        is_bc || is_astc,
        view_w,
        view_h,
        view_d,
        array_layers,
        mip_levels,
        None,
    )
    .map_err(GpuExecError::InvalidSurface)?;

    let (raw_pixels, raw_regions, guest_footprint) = match tic.header_version {
        TicHeaderVersion::Pitch => {
            if mip_levels > 1 || array_layers > 1 || is_3d {
                return Err(GpuExecError::UnsupportedOp {
                    op: "maxwell3d_tic_layout",
                });
            }
            read_tic_pitch_chain(
                tic,
                u32::from(fmt_info.block_w),
                u32::from(fmt_info.block_h),
                fmt_info.bytes_per_block,
                view_h,
                read_gpu,
            )?
        }
        TicHeaderVersion::BlockLinear => read_tic_block_linear_chain(
            tic,
            u32::from(fmt_info.block_w),
            u32::from(fmt_info.block_h),
            fmt_info.bytes_per_block,
            is_1d,
            is_3d,
            array_layers,
            min_mip,
            max_mip,
            total_mips,
            read_gpu,
        )?,
        _ => {
            return Err(GpuExecError::UnsupportedOp {
                op: "maxwell3d_tic_layout",
            });
        }
    };
    let mut raw_pixels = raw_pixels;
    match tic.format.raw() {
        0x29 => convert_d24_texels_to_f32(&mut raw_pixels, 8),
        0x2B => convert_d24_texels_to_f32(&mut raw_pixels, 0),
        _ => {}
    }
    let (pixels, mip_regions) = if is_astc {
        decode_astc_2d_mip_chain(
            &raw_pixels,
            &raw_regions,
            array_layers,
            u32::from(fmt_info.block_w),
            u32::from(fmt_info.block_h),
            tic.srgb,
        )?
    } else {
        (raw_pixels, raw_regions)
    };
    Ok(TicDecodedData {
        vk_format,
        is_bc,
        aspect: tic_format_aspect(tic.format),
        target,
        width: view_w,
        height: view_h,
        depth: view_d,
        array_layers,
        mip_levels,
        swizzle,
        mip_regions,
        guest_footprint,
        content_id: 0,
        pixels: Arc::from(pixels),
    })
}

fn read_from_snapshot(
    base: u64,
    snapshot: &[u8],
    gpu_va: GpuVAddr,
    dst: &mut [u8],
) -> Result<(), GpuExecError> {
    let len_u64 = u64::try_from(dst.len()).unwrap_or(u64::MAX);
    let rel = gpu_va
        .get()
        .checked_sub(base)
        .and_then(|o| usize::try_from(o).ok())
        .ok_or(GpuExecError::UnmappedGpuVa {
            gpu_va,
            len: ByteLen::new(len_u64),
        })?;
    let end = rel
        .checked_add(dst.len())
        .ok_or(GpuExecError::UnmappedGpuVa {
            gpu_va,
            len: ByteLen::new(len_u64),
        })?;
    let slice = snapshot.get(rel..end).ok_or(GpuExecError::UnmappedGpuVa {
        gpu_va,
        len: ByteLen::new(len_u64),
    })?;
    dst.copy_from_slice(slice);
    Ok(())
}

fn compute_tic_cache_footprint(tic: &TicDescriptor) -> Option<u64> {
    let fmt_info = tic.format.format_info()?;
    let target = map_tic_texture_type(tic.texture_type).ok()?;
    let (depth, array_layers) = match target {
        TexTarget::Color1D | TexTarget::Color2D | TexTarget::Color2DMs => (1, 1),
        TexTarget::ColorArray1D | TexTarget::ColorArray2D | TexTarget::ColorArray2DMs => {
            (1, tic.depth.max(1))
        }
        TexTarget::Color3D => (tic.depth.max(1), 1),
        TexTarget::ColorCube => (1, 6),
        TexTarget::ColorArrayCube => (1, tic.depth.max(1).saturating_mul(6)),
    };
    let is_1d = matches!(target, TexTarget::Color1D | TexTarget::ColorArray1D);
    let is_3d = target == TexTarget::Color3D;
    let (min_mip, max_mip, total_mips) = if tic.texture_type == TextureType::Texture2DNoMipmap {
        (0u32, 0u32, 1u32)
    } else {
        if tic.res_min_mip_level > tic.max_mip_level {
            return None;
        }
        let min_m = u32::from(tic.res_min_mip_level);
        let max_m = if tic.res_max_mip_level >= tic.res_min_mip_level {
            u32::from(tic.res_max_mip_level.min(tic.max_mip_level))
        } else {
            u32::from(tic.max_mip_level)
        };
        let total = u32::from(tic.max_mip_level).saturating_add(1);
        (min_m, max_m, total)
    };
    let view_h = if is_1d {
        1
    } else {
        (tic.height >> min_mip).max(1)
    };
    match tic.header_version {
        TicHeaderVersion::Pitch => {
            let by = ceil_div_u32(view_h, u32::from(fmt_info.block_h));
            u64::from(tic.pitch_bytes).checked_mul(u64::from(by))
        }
        TicHeaderVersion::BlockLinear => {
            let (mip_offsets, layer_stride) = compute_block_linear_mip_layout(
                tic.width,
                tic.height,
                depth,
                u32::from(fmt_info.block_w),
                u32::from(fmt_info.block_h),
                fmt_info.bytes_per_block,
                tic.block_size_log2[1],
                tic.block_size_log2[2],
                is_1d,
                is_3d,
                total_mips,
            )
            .ok()?;
            let mut max_end = 0u64;
            for m in min_mip..=max_mip {
                let mip = *mip_offsets.get(usize::try_from(m).ok()?)?;
                for layer in 0..array_layers {
                    let abs_layer = u64::from(tic.base_layer).saturating_add(u64::from(layer));
                    let rel_end = abs_layer
                        .checked_mul(layer_stride)?
                        .checked_add(mip.offset)?
                        .checked_add(mip.footprint)?;
                    max_end = max_end.max(rel_end);
                }
            }
            Some(max_end)
        }
        _ => None,
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
struct TextureDecodeCacheKey {
    guest_va: u64,
    raw_header: [u32; 8],
}

const TEXTURE_VOLATILE_PROMOTION_THRESHOLD: u32 = 4;
const TEXTURE_VOLATILE_COOLDOWN_HITS: u32 = 64;

struct TextureDecodeCacheEntry {
    last_used: u64,
    footprint: u64,
    content_hash: (u64, u64),
    decoded: TicDecodedData,
    write_epoch: Option<u64>,
    gmmu_mapping_gen: Option<u64>,
    page_stamps: Vec<(PageIndex, ContentEpoch)>,
    cpu_invalidation_count: u32,
    unchanged_hits: u32,
    volatile: bool,
}

const DRAW_SCRATCH_BUFFER_CAP_BYTES: usize = 16_777_216;

#[derive(Default)]
struct DrawScratchBuffers {
    rt_linear: Vec<Vec<u8>>,
    rt_swizzled: Vec<Vec<u8>>,
    zeta_linear: Vec<u8>,
    zeta_swizzled: Vec<u8>,
    depth_readback: Vec<u8>,
    stencil_readback: Vec<u8>,
    tex_raw_scratch: Vec<u8>,
}

fn resize_scratch_no_clear(buf: &mut Vec<u8>, len: usize) {
    if buf.len() >= len {
        buf.truncate(len);
    } else {
        buf.resize(len, 0);
    }
}

impl DrawScratchBuffers {
    fn take_rt_linear_uninit(&mut self) -> Vec<u8> {
        let mut buf = self.rt_linear.pop().unwrap_or_default();
        buf.clear();
        buf
    }

    fn take_rt_linear(&mut self, len: usize) -> Vec<u8> {
        let mut buf = self.rt_linear.pop().unwrap_or_default();
        resize_scratch_no_clear(&mut buf, len);
        buf
    }

    fn return_rt_linear(&mut self, buf: Vec<u8>) {
        if buf.capacity() <= DRAW_SCRATCH_BUFFER_CAP_BYTES
            && self.rt_linear.len() < MAX_COLOR_ATTACHMENTS
        {
            self.rt_linear.push(buf);
        }
    }

    fn take_rt_swizzled(&mut self, len: usize) -> Vec<u8> {
        let mut buf = self.rt_swizzled.pop().unwrap_or_default();
        resize_scratch_no_clear(&mut buf, len);
        buf
    }

    fn return_rt_swizzled(&mut self, buf: Vec<u8>) {
        if buf.capacity() <= DRAW_SCRATCH_BUFFER_CAP_BYTES
            && self.rt_swizzled.len() < MAX_COLOR_ATTACHMENTS
        {
            self.rt_swizzled.push(buf);
        }
    }

    fn take_zeta_linear(&mut self, len: usize) -> Vec<u8> {
        let mut buf = std::mem::take(&mut self.zeta_linear);
        resize_scratch_no_clear(&mut buf, len);
        buf
    }

    fn return_zeta_linear(&mut self, buf: Vec<u8>) {
        if buf.capacity() <= DRAW_SCRATCH_BUFFER_CAP_BYTES {
            self.zeta_linear = buf;
        }
    }

    fn take_zeta_swizzled(&mut self, len: usize) -> Vec<u8> {
        let mut buf = std::mem::take(&mut self.zeta_swizzled);
        resize_scratch_no_clear(&mut buf, len);
        buf
    }

    fn return_zeta_swizzled(&mut self, buf: Vec<u8>) {
        if buf.capacity() <= DRAW_SCRATCH_BUFFER_CAP_BYTES {
            self.zeta_swizzled = buf;
        }
    }

    fn take_depth_readback(&mut self) -> Vec<u8> {
        let mut buf = std::mem::take(&mut self.depth_readback);
        buf.clear();
        buf
    }

    fn return_depth_readback(&mut self, mut buf: Vec<u8>) {
        if buf.capacity() <= DRAW_SCRATCH_BUFFER_CAP_BYTES {
            buf.clear();
            self.depth_readback = buf;
        }
    }

    fn take_stencil_readback(&mut self) -> Vec<u8> {
        let mut buf = std::mem::take(&mut self.stencil_readback);
        buf.clear();
        buf
    }

    fn return_stencil_readback(&mut self, mut buf: Vec<u8>) {
        if buf.capacity() <= DRAW_SCRATCH_BUFFER_CAP_BYTES {
            buf.clear();
            self.stencil_readback = buf;
        }
    }

    fn prepare_tex_raw(&mut self, len: usize) -> &mut [u8] {
        if self.tex_raw_scratch.capacity() > DRAW_SCRATCH_BUFFER_CAP_BYTES
            && len <= DRAW_SCRATCH_BUFFER_CAP_BYTES
        {
            self.tex_raw_scratch = Vec::new();
        }
        resize_scratch_no_clear(&mut self.tex_raw_scratch, len);
        &mut self.tex_raw_scratch
    }
}

struct TextureDecodeCache {
    residency_mode: GpuResidencyMode,
    entries: HashMap<TextureDecodeCacheKey, TextureDecodeCacheEntry>,
    total_bytes: usize,
    seq: u64,
    next_content_id: u64,
    hits: u64,
    misses: u64,
    epoch_fast_hits: u64,
    epoch_fallback_hits: u64,
    volatile_promotions: u64,
    verify_mismatches: u64,
}

impl Default for TextureDecodeCache {
    fn default() -> Self {
        Self::with_residency_mode(GpuResidencyMode::Exact)
    }
}

const fn is_cacheable_texture_footprint(len: usize) -> bool {
    len > 0 && len <= MAX_TEXTURE_DECODE_CACHE_BYTES
}

impl TextureDecodeCache {
    fn with_residency_mode(residency_mode: GpuResidencyMode) -> Self {
        Self {
            residency_mode,
            entries: HashMap::new(),
            total_bytes: 0,
            seq: 0,
            next_content_id: 0,
            hits: 0,
            misses: 0,
            epoch_fast_hits: 0,
            epoch_fallback_hits: 0,
            volatile_promotions: 0,
            verify_mismatches: 0,
        }
    }

    fn read_and_hash_guest_bytes(
        address: GpuVAddr,
        footprint: u64,
        bus: &mut dyn GpuMemoryBus,
        scratch: &mut DrawScratchBuffers,
    ) -> Option<(u64, u64)> {
        let len = usize::try_from(footprint).ok()?;
        if !is_cacheable_texture_footprint(len) {
            return None;
        }
        let raw = scratch.prepare_tex_raw(len);
        bus.read_gpu(address, raw).ok()?;
        Some(crate::maxwell_3d::fnv1a_128_fast(raw))
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "internal cache insertion helper preserves RO epoch stamps and volatile state"
    )]
    fn insert_entry(
        &mut self,
        key: TextureDecodeCacheKey,
        seq: u64,
        footprint: u64,
        content_hash: (u64, u64),
        decoded: &mut TicDecodedData,
        write_epoch: Option<u64>,
        gmmu_mapping_gen: Option<u64>,
        page_stamps: Vec<(PageIndex, ContentEpoch)>,
        cpu_invalidation_count: u32,
        volatile: bool,
    ) {
        let entry_bytes = decoded.pixels.len();
        if !is_cacheable_texture_footprint(entry_bytes) {
            return;
        }
        if let Some(prev) = self.entries.remove(&key) {
            self.total_bytes = self.total_bytes.saturating_sub(prev.decoded.pixels.len());
        }
        while (self.entries.len() >= MAX_TEXTURE_DECODE_CACHE_ENTRIES
            || self.total_bytes.saturating_add(entry_bytes) > MAX_TEXTURE_DECODE_CACHE_BYTES)
            && let Some(evict_key) = self
                .entries
                .iter()
                .min_by_key(|(_, e)| e.last_used)
                .map(|(k, _)| *k)
        {
            if let Some(removed) = self.entries.remove(&evict_key) {
                self.total_bytes = self
                    .total_bytes
                    .saturating_sub(removed.decoded.pixels.len());
            }
        }
        self.next_content_id = self.next_content_id.wrapping_add(1);
        if self.next_content_id == 0 {
            self.next_content_id = 1;
        }
        decoded.content_id = self.next_content_id;
        self.total_bytes = self.total_bytes.saturating_add(entry_bytes);
        self.entries.insert(
            key,
            TextureDecodeCacheEntry {
                last_used: seq,
                footprint,
                content_hash,
                decoded: decoded.clone(),
                write_epoch,
                gmmu_mapping_gen,
                page_stamps,
                cpu_invalidation_count,
                unchanged_hits: 0,
                volatile,
            },
        );
    }

    fn get_or_decode_inner(
        &mut self,
        tic: &TicDescriptor,
        raw_header: [u32; 8],
        bus: &mut dyn GpuMemoryBus,
        scratch: &mut DrawScratchBuffers,
        allow_resident_fast_path: bool,
    ) -> Result<TicDecodedData, GpuExecError> {
        let key = TextureDecodeCacheKey {
            guest_va: tic.address.get(),
            raw_header,
        };
        self.seq = self.seq.saturating_add(1);
        let seq = self.seq;
        // 1) Fast-path & page-epoch fallback for resident RO textures (`Lote 3B` / `#375`):
        //    when `region_write_epoch_for_gpu_range` (or `global_write_epoch`) and
        //    `gmmu_mapping_generation` match (O(1)), or `validate_gpu_page_epochs` +
        //    `gmmu_mapping_generation` confirm no write or remap touched this surface, return
        //    cached `TicDecodedData` with zero guest RAM reads and zero hashing.
        if let Some(footprint) = compute_tic_cache_footprint(tic)
            && usize::try_from(footprint).is_ok_and(is_cacheable_texture_footprint)
        {
            if allow_resident_fast_path {
                // Read epoch and GMMU generation BEFORE any page-epoch check (`[D3]`).
                let cur_epoch = bus
                    .region_write_epoch_for_gpu_range(tic.address, ByteLen::new(footprint))
                    .or_else(|| bus.global_write_epoch());
                let cur_gmmu_gen = bus.gmmu_mapping_generation();
                if let Some(entry) = self.entries.get_mut(&key)
                    && entry.footprint == footprint
                    && !entry.volatile
                    && let Some(cur_epoch) = cur_epoch
                    && let Some(cached_epoch) = entry.write_epoch
                    && let Some(cur_gen) = cur_gmmu_gen
                    && entry.gmmu_mapping_gen == Some(cur_gen)
                {
                    if cur_epoch == cached_epoch {
                        entry.last_used = seq;
                        entry.unchanged_hits = entry.unchanged_hits.saturating_add(1);
                        if entry.unchanged_hits >= TEXTURE_VOLATILE_COOLDOWN_HITS {
                            entry.cpu_invalidation_count = 0;
                        }
                        self.hits = self.hits.saturating_add(1);
                        self.epoch_fast_hits = self.epoch_fast_hits.saturating_add(1);
                        return Ok(entry.decoded.clone());
                    }
                    if !entry.page_stamps.is_empty()
                        && bus.validate_gpu_page_epochs_for_range(
                            tic.address,
                            ByteLen::new(footprint),
                            &entry.page_stamps,
                        )
                    {
                        entry.write_epoch = Some(cur_epoch);
                        entry.last_used = seq;
                        entry.unchanged_hits = entry.unchanged_hits.saturating_add(1);
                        if entry.unchanged_hits >= TEXTURE_VOLATILE_COOLDOWN_HITS {
                            entry.cpu_invalidation_count = 0;
                        }
                        self.hits = self.hits.saturating_add(1);
                        self.epoch_fallback_hits = self.epoch_fallback_hits.saturating_add(1);
                        return Ok(entry.decoded.clone());
                    }
                    entry.unchanged_hits = 0;
                    entry.cpu_invalidation_count = entry.cpu_invalidation_count.saturating_add(1);
                    entry.write_epoch = None;
                    entry.gmmu_mapping_gen = None;
                    entry.page_stamps.clear();
                    if entry.cpu_invalidation_count >= TEXTURE_VOLATILE_PROMOTION_THRESHOLD {
                        entry.volatile = true;
                        self.volatile_promotions = self.volatile_promotions.saturating_add(1);
                    }
                }
            }

            let (prev_invalidation_count, is_volatile) = self
                .entries
                .get(&key)
                .map_or((0, false), |e| (e.cpu_invalidation_count, e.volatile));
            let (armed_stamps, armed_epoch, armed_gmmu_gen) =
                if !allow_resident_fast_path || is_volatile {
                    (None, None, None)
                } else {
                    // Read epoch and GMMU generation BEFORE `arm_ro_gpu_range` (`[D3]`).
                    let pre_epoch = bus
                        .region_write_epoch_for_gpu_range(tic.address, ByteLen::new(footprint))
                        .or_else(|| bus.global_write_epoch());
                    let pre_gmmu_gen = bus.gmmu_mapping_generation();
                    let stamps = match bus.arm_ro_gpu_range(tic.address, ByteLen::new(footprint)) {
                        Ok(stamps) => stamps,
                        Err(GpuExecError::UnmappedGpuVa { .. }) => None,
                        Err(err) => return Err(err),
                    };
                    if stamps.is_some() {
                        (stamps, pre_epoch, pre_gmmu_gen)
                    } else {
                        (None, None, None)
                    }
                };

            if let Some(content_hash) =
                Self::read_and_hash_guest_bytes(tic.address, footprint, bus, scratch)
            {
                if let Some(entry) = self.entries.get_mut(&key)
                    && entry.footprint == footprint
                    && entry.content_hash == content_hash
                {
                    entry.last_used = seq;
                    entry.unchanged_hits = entry.unchanged_hits.saturating_add(1);
                    if entry.volatile {
                        if entry.unchanged_hits >= TEXTURE_VOLATILE_COOLDOWN_HITS {
                            entry.volatile = false;
                            entry.cpu_invalidation_count = 0;
                            entry.unchanged_hits = 0;
                        }
                    } else {
                        if entry.unchanged_hits >= TEXTURE_VOLATILE_COOLDOWN_HITS {
                            entry.cpu_invalidation_count = 0;
                        }
                        if let (Some(stamps), Some(epoch), Some(gmmu_gen)) =
                            (armed_stamps, armed_epoch, armed_gmmu_gen)
                        {
                            entry.page_stamps = stamps;
                            entry.write_epoch = Some(epoch);
                            entry.gmmu_mapping_gen = Some(gmmu_gen);
                        }
                    }
                    self.hits = self.hits.saturating_add(1);
                    return Ok(entry.decoded.clone());
                }
                let base = tic.address.get();
                let raw_guest = scratch.tex_raw_scratch.as_slice();
                let mut decoded = read_tic_texture_data_with_reader(tic, &mut |va, dst| {
                    read_from_snapshot(base, raw_guest, va, dst)
                })?;
                self.misses = self.misses.saturating_add(1);
                self.insert_entry(
                    key,
                    seq,
                    footprint,
                    content_hash,
                    &mut decoded,
                    armed_epoch,
                    armed_gmmu_gen,
                    armed_stamps.unwrap_or_default(),
                    prev_invalidation_count,
                    is_volatile,
                );
                return Ok(decoded);
            }
        }
        let decoded = read_tic_texture_data(tic, bus)?;
        self.misses = self.misses.saturating_add(1);
        Ok(decoded)
    }

    fn get_or_decode_with_fast_path(
        &mut self,
        tic: &TicDescriptor,
        raw_header: [u32; 8],
        bus: &mut dyn GpuMemoryBus,
        scratch: &mut DrawScratchBuffers,
        force_no_fast_path: bool,
    ) -> Result<TicDecodedData, GpuExecError> {
        if force_no_fast_path {
            return self.get_or_decode_inner(tic, raw_header, bus, scratch, false);
        }
        self.get_or_decode(tic, raw_header, bus, scratch)
    }

    fn get_or_decode(
        &mut self,
        tic: &TicDescriptor,
        raw_header: [u32; 8],
        bus: &mut dyn GpuMemoryBus,
        scratch: &mut DrawScratchBuffers,
    ) -> Result<TicDecodedData, GpuExecError> {
        match self.residency_mode {
            GpuResidencyMode::Exact => {
                self.get_or_decode_inner(tic, raw_header, bus, scratch, false)
            }
            GpuResidencyMode::Resident => {
                self.get_or_decode_inner(tic, raw_header, bus, scratch, true)
            }
            GpuResidencyMode::Verify => {
                let cached = self.get_or_decode_inner(tic, raw_header, bus, scratch, true)?;
                let exact = read_tic_texture_data(tic, bus)?;
                if cached.pixels != exact.pixels
                    || cached.width != exact.width
                    || cached.height != exact.height
                    || cached.depth != exact.depth
                    || cached.vk_format != exact.vk_format
                {
                    self.verify_mismatches = self.verify_mismatches.saturating_add(1);
                    let key = TextureDecodeCacheKey {
                        guest_va: tic.address.get(),
                        raw_header,
                    };
                    if let Some(removed) = self.entries.remove(&key) {
                        self.total_bytes = self
                            .total_bytes
                            .saturating_sub(removed.decoded.pixels.len());
                    }
                    return Ok(exact);
                }
                Ok(cached)
            }
        }
    }
}

/// Fetches and decodes all referenced 2D textures for `stage` from guest TIC/TSC descriptor pools
/// and GPU memory.
#[expect(
    clippy::too_many_arguments,
    reason = "resolves guest bindless TIC/TSC descriptors with selector mode from GPU RAM"
)]
pub fn fetch_maxwell_textures_2d(
    stage: ShaderStage,
    bindings: &[Texture2dBinding],
    stage_cbufs: &[Option<Maxwell3dConstBufferBinding>],
    tex_cb_index: u32,
    via_header_index: bool,
    header_pool: Maxwell3dDescriptorPool,
    sampler_pool: Maxwell3dDescriptorPool,
    bus: &mut dyn GpuMemoryBus,
) -> Result<Vec<DecodedTexture2d>, GpuExecError> {
    fetch_maxwell_textures_2d_with_cache(
        stage,
        bindings,
        stage_cbufs,
        tex_cb_index,
        via_header_index,
        header_pool,
        sampler_pool,
        bus,
        None,
        None,
        None,
    )
}

fn make_null_decoded_texture_2d(
    stage: ShaderStage,
    slot: u32,
    target: TexTarget,
    sampler: Maxwell3dSamplerConfig,
) -> DecodedTexture2d {
    let array_layers = match target {
        TexTarget::ColorCube | TexTarget::ColorArrayCube => 6,
        _ => 1,
    };
    let mut pixels =
        Vec::with_capacity(usize::try_from(array_layers).unwrap_or(1).saturating_mul(4));
    for _ in 0..array_layers {
        pixels.extend_from_slice(&[0u8, 0, 0, 0]);
    }
    let mip_regions = vec![Maxwell3dMipCopyRegion {
        mip_level: 0,
        width: 1,
        height: 1,
        depth: 1,
        buffer_offset: 0,
        buffer_row_length: 0,
        buffer_image_height: 0,
    }];
    DecodedTexture2d {
        stage,
        slot,
        width: 1,
        height: 1,
        depth: 1,
        array_layers,
        mip_levels: 1,
        target,
        format: PixelFormat::Rgba8Unorm,
        vk_format: vk::Format::R8G8B8A8_UNORM,
        is_bc: false,
        aspect: vk::ImageAspectFlags::COLOR,
        swizzle: [vk::ComponentSwizzle::IDENTITY; 4],
        mip_regions,
        normalized_coords: true,
        guest_range: None,
        content_id: 0,
        pixels: Arc::from(pixels),
        sampler,
    }
}

/// Views `decoded` as the texture kind the shader declares. A plain texture is also an array of one
/// and an array is also its first element; any other pair has no common view.
fn retarget_decoded_texture(
    mut decoded: TicDecodedData,
    target: TexTarget,
) -> Option<TicDecodedData> {
    use TexTarget::{Color1D, Color2D, ColorArray1D, ColorArray2D, ColorArrayCube, ColorCube};
    if decoded.target == target {
        return Some(decoded);
    }
    let kept_layers = match (decoded.target, target) {
        (Color1D, ColorArray1D) | (Color2D, ColorArray2D) | (ColorCube, ColorArrayCube) => {
            decoded.array_layers
        }
        (ColorArray1D, Color1D) | (ColorArray2D, Color2D) => 1,
        (ColorArrayCube, ColorCube) => 6,
        _ => return None,
    };
    if kept_layers != decoded.array_layers {
        keep_first_layers(&mut decoded, kept_layers)?;
    }
    decoded.target = target;
    Some(decoded)
}

/// Drops every array layer past the first `kept` from each mip level.
fn keep_first_layers(decoded: &mut TicDecodedData, kept: u32) -> Option<()> {
    let layers = usize::try_from(decoded.array_layers).ok()?;
    let kept_layers = usize::try_from(kept).ok()?;
    let mut ends: Vec<usize> = decoded
        .mip_regions
        .iter()
        .skip(1)
        .map(|region| usize::try_from(region.buffer_offset).ok())
        .collect::<Option<_>>()?;
    ends.push(decoded.pixels.len());
    let mut pixels = Vec::new();
    for (region, end) in decoded.mip_regions.iter_mut().zip(ends) {
        let start = usize::try_from(region.buffer_offset).ok()?;
        let level = decoded.pixels.get(start..end)?;
        let kept_bytes = level.len().checked_div(layers)?.checked_mul(kept_layers)?;
        region.buffer_offset = u64::try_from(pixels.len()).ok()?;
        pixels.extend_from_slice(level.get(..kept_bytes)?);
    }
    decoded.pixels = Arc::from(pixels);
    decoded.array_layers = kept;
    // The layer count is part of the resident key, so the content id stays valid.
    Some(())
}

struct ResidentTexLookupCtx<'a> {
    snapshots: &'a [ResidentSurfaceSnapshot],
    active_write_ranges: &'a [(u64, u64)],
    land_handle: VkMaxwell3dLandHandle,
    out_bindings: Vec<(ResidentTexBinding, bool)>,
    out_guest_ranges: Vec<viberden_gpu_core::GpuVAddrRange>,
    as_tex_hits: &'a AtomicU64,
    feedback_copies: &'a AtomicU64,
}

/// Component swizzle of `tic` on its host format. Depth-stencil formats are bound by their depth half,
/// which the host returns in `R` and `Z24S8` keeps in `G` (`Vibeden` `vk_texture_cache.cpp:550`).
fn tic_host_swizzle(tic: &TicDescriptor) -> Result<[vk::ComponentSwizzle; 4], GpuExecError> {
    let swizzle = tic.swizzle.map(map_tic_swizzle);
    let (depth, stencil) = match tic.format.raw() {
        0x29 => (vk::ComponentSwizzle::G, vk::ComponentSwizzle::R),
        0x2B | 0x30 => (vk::ComponentSwizzle::R, vk::ComponentSwizzle::G),
        _ => return Ok(swizzle),
    };
    if swizzle.contains(&stencil) && !swizzle.contains(&depth) {
        return Err(GpuExecError::UnsupportedOp {
            op: "maxwell3d_tic_stencil_sampling",
        });
    }
    Ok(swizzle.map(|source| match source {
        s if s == depth => vk::ComponentSwizzle::R,
        vk::ComponentSwizzle::ONE => vk::ComponentSwizzle::ONE,
        _ => vk::ComponentSwizzle::ZERO,
    }))
}

/// Replaces 24-bit depth texels by their `f32` value, the texel layout of `D32_SFLOAT`.
fn convert_d24_texels_to_f32(pixels: &mut [u8], depth_shift: u32) {
    for texel in pixels.as_chunks_mut::<4>().0 {
        let depth = (u32::from_le_bytes(*texel) >> depth_shift) & 0x00FF_FFFF;
        // 24 bits are exact in `f32`.
        #[expect(clippy::cast_precision_loss, reason = "24-bit values are exact in f32")]
        let value = depth as f32 / 16_777_215.0;
        *texel = value.to_le_bytes();
    }
}

fn vk_formats_alias_compatible(a: vk::Format, b: vk::Format) -> bool {
    if a == b {
        return true;
    }
    let compat = crate::resources::compatible_formats_for(a);
    !compat.is_empty() && compat.contains(&b)
}

fn try_resolve_resident_tex_binding(
    tic: &TicDescriptor,
    stage: ShaderStage,
    slot: u32,
    target: TexTarget,
    sampler: Maxwell3dSamplerConfig,
    ctx: &mut ResidentTexLookupCtx<'_>,
    bus: &mut dyn GpuMemoryBus,
) -> Result<bool, GpuExecError> {
    let view_type = match target {
        TexTarget::Color2D => vk::ImageViewType::TYPE_2D,
        TexTarget::ColorArray2D => vk::ImageViewType::TYPE_2D_ARRAY,
        _ => return Ok(false),
    };
    if tic.texture_type != TextureType::Texture2D
        || tic.msaa_mode != MsaaMode::Msaa1x1
        || tic.res_min_mip_level != 0
        || tic.max_mip_level != 0
        || tic.depth != 1
    {
        return Ok(false);
    }
    let Some(footprint) = compute_tic_cache_footprint(tic) else {
        return Ok(false);
    };
    let Ok(vk_format) = map_tic_format_to_vk(tic.format, tic.component_types, tic.srgb) else {
        return Ok(false);
    };
    let mut phys_ranges = Vec::new();
    bus.resolve_gpu_physical_ranges(tic.address, ByteLen::new(footprint), &mut phys_ranges)?;
    normalize_phys_ranges(&mut phys_ranges);
    if phys_ranges.is_empty() {
        return Ok(false);
    }
    for snap in ctx.snapshots {
        if snap.key.phys_ranges != phys_ranges {
            continue;
        }
        if snap.key.width != tic.width || snap.key.height != tic.height {
            continue;
        }
        let layout_matches = match (tic.header_version, snap.key.layout) {
            (TicHeaderVersion::Pitch, ResidentSurfaceLayout::Linear { pitch_bytes }) => {
                tic.pitch_bytes == pitch_bytes
            }
            (
                TicHeaderVersion::BlockLinear,
                ResidentSurfaceLayout::BlockLinear {
                    block_height_log2,
                    block_depth_log2,
                },
            ) => {
                tic.block_size_log2[1] == block_height_log2
                    && tic.block_size_log2[2] == block_depth_log2
            }
            _ => false,
        };
        if !layout_matches {
            continue;
        }
        if snap.key.is_depth_stencil {
            let depth_compatible = tic_format_aspect(tic.format) == vk::ImageAspectFlags::DEPTH
                || matches!(
                    vk_format,
                    vk::Format::D32_SFLOAT
                        | vk::Format::D24_UNORM_S8_UINT
                        | vk::Format::D32_SFLOAT_S8_UINT
                        | vk::Format::R32_SFLOAT
                        | vk::Format::R32_UINT
                        | vk::Format::X8_D24_UNORM_PACK32
                );
            if !depth_compatible {
                continue;
            }
        } else if !vk_formats_alias_compatible(snap.base_format, vk_format) {
            continue;
        }
        if !snap.dirty_on_gpu {
            let clean_valid = !snap.page_stamps.is_empty()
                && ((snap.region_write_epoch.is_some()
                    && bus.region_write_epoch_for_gpu_range(tic.address, ByteLen::new(footprint))
                        == snap.region_write_epoch)
                    || bus.validate_gpu_page_epochs_for_range(
                        tic.address,
                        ByteLen::new(footprint),
                        &snap.page_stamps,
                    ));
            if !clean_valid {
                continue;
            }
        }
        if let Ok(r) = viberden_gpu_core::GpuVAddrRange::new(tic.address, ByteLen::new(footprint)) {
            ctx.out_guest_ranges.push(r);
        }
        let aspect = if snap.key.is_depth_stencil {
            vk::ImageAspectFlags::DEPTH
        } else {
            tic_format_aspect(tic.format)
        };
        let eff_vk_format = if snap.key.is_depth_stencil {
            snap.base_format
        } else {
            vk_format
        };
        let swizzle = tic_host_swizzle(tic)?;
        let is_feedback = ranges_overlap(&snap.key.phys_ranges, ctx.active_write_ranges);
        let source = if is_feedback {
            ctx.feedback_copies.fetch_add(1, Ordering::Relaxed);
            ResidentTexSource::FeedbackCopy {
                surface_key: snap.key.clone(),
                vk_format: eff_vk_format,
                aspect,
                swizzle,
            }
        } else {
            ctx.as_tex_hits.fetch_add(1, Ordering::Relaxed);
            ResidentTexSource::Direct {
                surface_key: snap.key.clone(),
                vk_format: eff_vk_format,
                aspect,
                swizzle,
            }
        };
        ctx.out_bindings.push((
            ResidentTexBinding {
                stage,
                slot,
                sampler,
                source,
                view_type,
            },
            tic.normalized_coords,
        ));
        return Ok(true);
    }
    Ok(false)
}

#[expect(
    clippy::too_many_arguments,
    reason = "resolves guest bindless TIC/TSC descriptors with optional content-validated LRU cache"
)]
fn fetch_maxwell_textures_2d_with_cache(
    stage: ShaderStage,
    bindings: &[Texture2dBinding],
    stage_cbufs: &[Option<Maxwell3dConstBufferBinding>],
    tex_cb_index: u32,
    via_header_index: bool,
    header_pool: Maxwell3dDescriptorPool,
    sampler_pool: Maxwell3dDescriptorPool,
    bus: &mut dyn GpuMemoryBus,
    cache: Option<&mut TextureDecodeCache>,
    null_tex_counter: Option<&AtomicU64>,
    scratch: Option<&mut DrawScratchBuffers>,
) -> Result<Vec<DecodedTexture2d>, GpuExecError> {
    fetch_maxwell_textures_2d_inner(
        stage,
        bindings,
        stage_cbufs,
        tex_cb_index,
        via_header_index,
        header_pool,
        sampler_pool,
        bus,
        cache,
        null_tex_counter,
        scratch,
        None,
    )
}

/// Returns `Some(tic_phys_ranges)` if `tic`'s guest physical footprint overlaps any
/// `dirty_on_gpu` resident surface (`[B1]`), so fallback decode lands dirty surfaces and bypasses
/// `TextureDecodeCache`'s epoch fast-path.
fn tic_dirty_overlap_phys_ranges(
    tic: &TicDescriptor,
    resident_ctx: Option<&ResidentTexLookupCtx<'_>>,
    bus: &dyn GpuMemoryBus,
) -> Option<Vec<(u64, u64)>> {
    let res_ctx = resident_ctx?;
    if !res_ctx.snapshots.iter().any(|s| s.dirty_on_gpu) {
        return None;
    }
    let footprint = compute_tic_cache_footprint(tic)?;
    let mut tic_phys = Vec::new();
    if bus
        .resolve_gpu_physical_ranges(tic.address, ByteLen::new(footprint), &mut tic_phys)
        .is_err()
    {
        return Some(Vec::new());
    }
    normalize_phys_ranges(&mut tic_phys);
    res_ctx
        .snapshots
        .iter()
        .any(|s| s.dirty_on_gpu && ranges_overlap(&s.key.phys_ranges, &tic_phys))
        .then_some(tic_phys)
}

#[expect(
    clippy::too_many_arguments,
    clippy::too_many_lines,
    reason = "shared TIC/TSC descriptor resolver supporting both Exact and Resident RT-as-texture paths"
)]
fn fetch_maxwell_textures_2d_inner(
    stage: ShaderStage,
    bindings: &[Texture2dBinding],
    stage_cbufs: &[Option<Maxwell3dConstBufferBinding>],
    tex_cb_index: u32,
    via_header_index: bool,
    header_pool: Maxwell3dDescriptorPool,
    sampler_pool: Maxwell3dDescriptorPool,
    bus: &mut dyn GpuMemoryBus,
    mut cache: Option<&mut TextureDecodeCache>,
    null_tex_counter: Option<&AtomicU64>,
    mut scratch: Option<&mut DrawScratchBuffers>,
    mut resident_ctx: Option<&mut ResidentTexLookupCtx<'_>>,
) -> Result<Vec<DecodedTexture2d>, GpuExecError> {
    if bindings.is_empty() {
        return Ok(Vec::new());
    }
    let base_binding = texture_2d_descriptor_binding(stage, 0);
    let mut out = Vec::with_capacity(bindings.len());

    for tex in bindings {
        let cb_slot = tex.cbuf_binding.unwrap_or(tex_cb_index);
        let cb_idx = usize::try_from(cb_slot)
            .ok()
            .filter(|&i| i < stage_cbufs.len())
            .ok_or(GpuExecError::InvalidSurface(
                "maxwell3d_tex_cb_out_of_range",
            ))?;
        let tex_cb = stage_cbufs
            .get(cb_idx)
            .and_then(|c| *c)
            .ok_or(GpuExecError::InvalidSurface("maxwell3d_missing_tex_cbuf"))?;
        let slot = tex
            .binding
            .checked_sub(base_binding)
            .ok_or(GpuExecError::InvalidSurface("maxwell3d_tex_slot_invalid"))?;
        if slot >= MAX_TEXTURE_2D_SLOTS {
            return Err(GpuExecError::InvalidSurface("maxwell3d_tex_slot_invalid"));
        }
        let handle = viberden_shader::ir::read_handle(tex.cbuf_byte_offset, |offset| {
            read_cbuf_word(&tex_cb, offset, "maxwell3d_tex_handle_oob", bus)
        })?;
        let (header_id, sampler_id) = TextureHandle::decode_pair(handle, via_header_index);

        let effective_sampler_limit = if via_header_index {
            header_pool.limit
        } else {
            sampler_pool.limit
        };
        let sampler = if sampler_pool.address.get() == 0 || sampler_id > effective_sampler_limit {
            if let Some(c) = null_tex_counter {
                c.fetch_add(1, Ordering::Relaxed);
            }
            Maxwell3dSamplerConfig::default()
        } else {
            let mut effective_sampler_pool = sampler_pool;
            effective_sampler_pool.limit = effective_sampler_limit;
            let sampler_words = read_descriptor_words(effective_sampler_pool, sampler_id, bus)?;
            if sampler_words == [0u32; 8] {
                Maxwell3dSamplerConfig::default()
            } else {
                let tsc = TscDescriptor::decode(sampler_words)
                    .map_err(|_| GpuExecError::InvalidSurface("maxwell3d_invalid_tsc"))?;
                build_sampler_from_tsc(&tsc)?
            }
        };

        if header_pool.address.get() == 0 || header_id > header_pool.limit {
            if let Some(c) = null_tex_counter {
                c.fetch_add(1, Ordering::Relaxed);
            }
            out.push(make_null_decoded_texture_2d(
                stage, slot, tex.target, sampler,
            ));
            continue;
        }
        let header_words = read_descriptor_words(header_pool, header_id, bus)?;
        if header_words == [0u32; 8] {
            if let Some(c) = null_tex_counter {
                c.fetch_add(1, Ordering::Relaxed);
            }
            out.push(make_null_decoded_texture_2d(
                stage, slot, tex.target, sampler,
            ));
            continue;
        }
        let tic = TicDescriptor::decode(header_words)
            .map_err(|_| GpuExecError::InvalidSurface("maxwell3d_invalid_tic"))?;
        if tic.address.get() == 0
            || tic.width == 0
            || tic.height == 0
            || (tic.texture_type == TextureType::Texture3D && tic.depth == 0)
        {
            if let Some(c) = null_tex_counter {
                c.fetch_add(1, Ordering::Relaxed);
            }
            out.push(make_null_decoded_texture_2d(
                stage, slot, tex.target, sampler,
            ));
            continue;
        }
        if let Some(res_ctx) = resident_ctx.as_deref_mut()
            && try_resolve_resident_tex_binding(
                &tic, stage, slot, tex.target, sampler, res_ctx, bus,
            )?
        {
            continue;
        }

        // `[B1]`: if fallback is taken for a TIC overlapping any dirty resident surface,
        // land those dirty physical ranges first and bypass the `TextureDecodeCache` epoch
        // fast-path so `bus.read_gpu` sees fresh pixels on both CLI and standalone buses.
        let overlaps_dirty_resident = if let Some(overlap_phys) =
            tic_dirty_overlap_phys_ranges(&tic, resident_ctx.as_deref(), bus)
        {
            if !overlap_phys.is_empty()
                && let Some(res_ctx) = resident_ctx.as_deref()
            {
                let _ = res_ctx
                    .land_handle
                    .land_overlapping_phys_ranges(&overlap_phys, bus)?;
            }
            true
        } else {
            false
        };

        let decoded = if let Some(c) = cache.as_deref_mut() {
            if let Some(sc) = scratch.as_deref_mut() {
                c.get_or_decode_with_fast_path(
                    &tic,
                    header_words,
                    bus,
                    sc,
                    overlaps_dirty_resident,
                )?
            } else {
                let mut local_scratch = DrawScratchBuffers::default();
                c.get_or_decode_with_fast_path(
                    &tic,
                    header_words,
                    bus,
                    &mut local_scratch,
                    overlaps_dirty_resident,
                )?
            }
        } else {
            read_tic_texture_data(&tic, bus)?
        };
        let Some(decoded) = retarget_decoded_texture(decoded, tex.target) else {
            // The guest bound another kind of texture: the shader reads zero, as `Vibeden` does.
            if let Some(c) = null_tex_counter {
                c.fetch_add(1, Ordering::Relaxed);
            }
            out.push(make_null_decoded_texture_2d(
                stage, slot, tex.target, sampler,
            ));
            continue;
        };
        let guest_range = viberden_gpu_core::GpuVAddrRange::new(
            tic.address,
            ByteLen::new(decoded.guest_footprint),
        )
        .ok();
        out.push(DecodedTexture2d {
            stage,
            slot,
            width: decoded.width,
            height: decoded.height,
            depth: decoded.depth,
            array_layers: decoded.array_layers,
            mip_levels: decoded.mip_levels,
            target: decoded.target,
            format: PixelFormat::Rgba8Unorm,
            vk_format: decoded.vk_format,
            is_bc: decoded.is_bc,
            aspect: decoded.aspect,
            swizzle: decoded.swizzle,
            mip_regions: decoded.mip_regions,
            normalized_coords: tic.normalized_coords,
            guest_range,
            content_id: decoded.content_id,
            pixels: decoded.pixels,
            sampler,
        });
    }
    Ok(out)
}

fn rt_pixel_width_and_format(
    rt: &Maxwell3dRenderTarget,
) -> Result<(u32, MaxwellRtFormat), GpuExecError> {
    let format = map_maxwell_rt_format(rt.format)?;
    let bpp = format.bytes_per_pixel();
    if rt.height == 0 || rt.address.get() == 0 {
        return Err(GpuExecError::InvalidSurface("maxwell3d_rt_invalid_dims"));
    }
    let pixel_width = match rt.layout {
        Maxwell3dSurfaceLayout::Linear => {
            if rt.width < bpp || !rt.width.is_multiple_of(bpp) {
                return Err(GpuExecError::InvalidSurface("maxwell3d_rt_linear_pitch"));
            }
            rt.width
                .checked_div(bpp)
                .ok_or(GpuExecError::InvalidSurface("maxwell3d_rt_linear_pitch"))?
        }
        Maxwell3dSurfaceLayout::BlockLinear { .. } => {
            if rt.width == 0 {
                return Err(GpuExecError::InvalidSurface("maxwell3d_rt_invalid_dims"));
            }
            rt.width
        }
    };
    Ok((pixel_width, format))
}

/// Writes native target-format readback bytes from Vulkan back into guest GPU RAM for `rt`,
/// swizzling into Tegra X1 block-linear layout when tiled.
pub fn write_rt_readback_to_bus(
    rt: &Maxwell3dRenderTarget,
    native_pixels: &[u8],
    bus: &mut dyn GpuMemoryBus,
) -> Result<(), GpuExecError> {
    write_rt_readback_with_swizzled(rt, native_pixels, None, bus)
}

/// Writes native target-format readback bytes from Vulkan back into guest GPU RAM for `rt`,
/// reusing `pre_read_swizzled` when its length matches the block-linear footprint to avoid
/// re-reading guest RAM.
pub fn write_rt_readback_with_swizzled(
    rt: &Maxwell3dRenderTarget,
    native_pixels: &[u8],
    mut pre_read_swizzled: Option<Vec<u8>>,
    bus: &mut dyn GpuMemoryBus,
) -> Result<(), GpuExecError> {
    write_rt_readback_with_swizzled_mut(rt, native_pixels, pre_read_swizzled.as_mut(), bus)
}

fn write_rt_readback_with_swizzled_mut(
    rt: &Maxwell3dRenderTarget,
    native_pixels: &[u8],
    pre_read_swizzled: Option<&mut Vec<u8>>,
    bus: &mut dyn GpuMemoryBus,
) -> Result<(), GpuExecError> {
    let (pixel_width, format) = rt_pixel_width_and_format(rt)?;
    let row_bytes = pixel_width
        .checked_mul(format.bytes_per_pixel())
        .ok_or(GpuExecError::InvalidSurface("maxwell3d_rt_size_overflow"))?;
    let expected_u64 = u64::from(row_bytes)
        .checked_mul(u64::from(rt.height))
        .ok_or(GpuExecError::InvalidSurface("maxwell3d_rt_size_overflow"))?;
    let expected_usize = usize::try_from(expected_u64)
        .map_err(|_| GpuExecError::InvalidSurface("maxwell3d_rt_size_overflow"))?;
    if native_pixels.len() != expected_usize {
        return Err(GpuExecError::InvalidSurface(
            "maxwell3d_readback_size_mismatch",
        ));
    }

    match rt.layout {
        Maxwell3dSurfaceLayout::Linear => {
            let row_usize = usize::try_from(row_bytes)
                .map_err(|_| GpuExecError::InvalidSurface("maxwell3d_rt_size_overflow"))?;
            for y in 0..rt.height {
                let dst_va = u64::from(y)
                    .checked_mul(u64::from(rt.width))
                    .and_then(|o| rt.address.get().checked_add(o))
                    .ok_or(GpuExecError::UnmappedGpuVa {
                        gpu_va: rt.address,
                        len: ByteLen::new(u64::from(row_bytes)),
                    })?;
                let src_start = usize::try_from(y)
                    .ok()
                    .and_then(|yi| yi.checked_mul(row_usize))
                    .ok_or(GpuExecError::InvalidSurface("maxwell3d_rt_size_overflow"))?;
                let src_end = src_start
                    .checked_add(row_usize)
                    .ok_or(GpuExecError::InvalidSurface("maxwell3d_rt_size_overflow"))?;
                let row_slice = native_pixels
                    .get(src_start..src_end)
                    .ok_or(GpuExecError::InvalidSurface("maxwell3d_rt_size_overflow"))?;
                bus.write_gpu(GpuVAddr::new(dst_va), row_slice)?;
            }
            Ok(())
        }
        Maxwell3dSurfaceLayout::BlockLinear {
            block_height_log2,
            block_depth_log2,
        } => {
            let footprint = block_linear_footprint_bytes(
                row_bytes,
                rt.height,
                1,
                block_height_log2,
                block_depth_log2,
            )?;
            let foot_usize = usize::try_from(footprint.get())
                .map_err(|_| GpuExecError::InvalidSurface("maxwell3d_rt_size_overflow"))?;
            check_surface_limit(foot_usize)?;
            let mut fallback_swizzled = Vec::new();
            let swizzled: &mut [u8] = match pre_read_swizzled {
                Some(buf) if buf.len() == foot_usize => buf,
                _ => {
                    fallback_swizzled.resize(foot_usize, 0);
                    bus.read_gpu(rt.address, &mut fallback_swizzled)?;
                    &mut fallback_swizzled
                }
            };
            let rect = BlockLinearSubrect {
                surface: BlockLinearSurfaceDesc {
                    width_bytes: row_bytes,
                    height: rt.height,
                    depth: 1,
                    block_height_log2,
                    block_depth_log2,
                },
                origin_x_bytes: 0,
                origin_y: 0,
                origin_z: 0,
                extent_x_bytes: row_bytes,
                num_lines: rt.height,
                pitch_linear: row_bytes,
                reverse_linear_rows: false,
            };
            swizzle_subrect(swizzled, native_pixels, rect)?;
            bus.write_gpu(rt.address, swizzled)
        }
    }
}

/// Reads tightly-packed native target-format pixels (`width * height * bpp` bytes in native
/// Vulkan/Maxwell byte order) from guest GPU RAM for `rt`, unswizzling Tegra X1 block-linear
/// layouts when tiled.
pub fn read_rt_pixels_from_bus(
    rt: &Maxwell3dRenderTarget,
    bus: &mut dyn GpuMemoryBus,
) -> Result<Vec<u8>, GpuExecError> {
    read_rt_pixels_with_swizzled(rt, bus).map(|(linear, _)| linear)
}

/// Reads tightly-packed native target-format pixels from guest GPU RAM for `rt`, also returning
/// the raw block-linear buffer when `rt.layout` is `BlockLinear` so writeback can avoid re-reading.
pub fn read_rt_pixels_with_swizzled(
    rt: &Maxwell3dRenderTarget,
    bus: &mut dyn GpuMemoryBus,
) -> Result<(Vec<u8>, Option<Vec<u8>>), GpuExecError> {
    read_rt_pixels_with_swizzled_inner(rt, bus, None)
}

fn read_rt_pixels_with_swizzled_inner(
    rt: &Maxwell3dRenderTarget,
    bus: &mut dyn GpuMemoryBus,
    mut scratch: Option<&mut DrawScratchBuffers>,
) -> Result<(Vec<u8>, Option<Vec<u8>>), GpuExecError> {
    let (pixel_width, format) = rt_pixel_width_and_format(rt)?;
    let row_bytes = pixel_width
        .checked_mul(format.bytes_per_pixel())
        .ok_or(GpuExecError::InvalidSurface("maxwell3d_rt_size_overflow"))?;
    let total_u64 = u64::from(row_bytes)
        .checked_mul(u64::from(rt.height))
        .ok_or(GpuExecError::InvalidSurface("maxwell3d_rt_size_overflow"))?;
    let total_usize = usize::try_from(total_u64)
        .map_err(|_| GpuExecError::InvalidSurface("maxwell3d_rt_size_overflow"))?;
    check_surface_limit(total_usize)?;

    match rt.layout {
        Maxwell3dSurfaceLayout::Linear => {
            let row_usize = usize::try_from(row_bytes)
                .map_err(|_| GpuExecError::InvalidSurface("maxwell3d_rt_size_overflow"))?;
            let mut linear = match scratch {
                Some(sc) => sc.take_rt_linear(total_usize),
                None => vec![0u8; total_usize],
            };
            for y in 0..rt.height {
                let src_va = u64::from(y)
                    .checked_mul(u64::from(rt.width))
                    .and_then(|o| rt.address.get().checked_add(o))
                    .ok_or(GpuExecError::UnmappedGpuVa {
                        gpu_va: rt.address,
                        len: ByteLen::new(u64::from(row_bytes)),
                    })?;
                let dst_start = usize::try_from(y)
                    .ok()
                    .and_then(|yi| yi.checked_mul(row_usize))
                    .ok_or(GpuExecError::InvalidSurface("maxwell3d_rt_size_overflow"))?;
                let dst_end = dst_start
                    .checked_add(row_usize)
                    .ok_or(GpuExecError::InvalidSurface("maxwell3d_rt_size_overflow"))?;
                let dst_row = linear
                    .get_mut(dst_start..dst_end)
                    .ok_or(GpuExecError::InvalidSurface("maxwell3d_rt_size_overflow"))?;
                bus.read_gpu(GpuVAddr::new(src_va), dst_row)?;
            }
            Ok((linear, None))
        }
        Maxwell3dSurfaceLayout::BlockLinear {
            block_height_log2,
            block_depth_log2,
        } => {
            let footprint = block_linear_footprint_bytes(
                row_bytes,
                rt.height,
                1,
                block_height_log2,
                block_depth_log2,
            )?;
            let foot_usize = usize::try_from(footprint.get())
                .map_err(|_| GpuExecError::InvalidSurface("maxwell3d_rt_size_overflow"))?;
            check_surface_limit(foot_usize)?;
            let mut tiled = match scratch.as_deref_mut() {
                Some(sc) => sc.take_rt_swizzled(foot_usize),
                None => vec![0u8; foot_usize],
            };
            bus.read_gpu(rt.address, &mut tiled)?;
            let mut linear = match scratch {
                Some(sc) => sc.take_rt_linear(total_usize),
                None => vec![0u8; total_usize],
            };
            let rect = BlockLinearSubrect {
                surface: BlockLinearSurfaceDesc {
                    width_bytes: row_bytes,
                    height: rt.height,
                    depth: 1,
                    block_height_log2,
                    block_depth_log2,
                },
                origin_x_bytes: 0,
                origin_y: 0,
                origin_z: 0,
                extent_x_bytes: row_bytes,
                num_lines: rt.height,
                pitch_linear: row_bytes,
                reverse_linear_rows: false,
            };
            unswizzle_subrect(&mut linear, &tiled, rect)?;
            Ok((linear, Some(tiled)))
        }
    }
}

fn decode_supported_zeta_format(raw: u32) -> Result<MaxwellZetaFormat, GpuExecError> {
    let fmt = MaxwellZetaFormat::from_raw(raw).ok_or(GpuExecError::UnsupportedOp {
        op: "maxwell3d_zeta_format",
    })?;
    let _ = map_zeta_host_depth(fmt)?;
    Ok(fmt)
}

fn map_zeta_host_depth(fmt: MaxwellZetaFormat) -> Result<MaxwellDepthFormat, GpuExecError> {
    map_zeta_format_to_host_depth(fmt).map_err(|_| GpuExecError::UnsupportedOp {
        op: "maxwell3d_zeta_format",
    })
}

fn validate_zeta_surface(
    zeta: &viberden_gpu_core::Maxwell3dZetaTarget,
) -> Result<(MaxwellZetaFormat, u32, usize), GpuExecError> {
    let fmt = decode_supported_zeta_format(zeta.format)?;
    if zeta.width == 0 || zeta.height == 0 || zeta.address.get() == 0 {
        return Err(GpuExecError::InvalidSurface("maxwell3d_zeta_invalid_dims"));
    }
    let row_bytes = zeta
        .width
        .checked_mul(fmt.bytes_per_pixel())
        .ok_or(GpuExecError::InvalidSurface("maxwell3d_zeta_size_overflow"))?;
    let total_u64 = u64::from(row_bytes)
        .checked_mul(u64::from(zeta.height))
        .ok_or(GpuExecError::InvalidSurface("maxwell3d_zeta_size_overflow"))?;
    let total_usize = usize::try_from(total_u64)
        .map_err(|_| GpuExecError::InvalidSurface("maxwell3d_zeta_size_overflow"))?;
    check_surface_limit(total_usize)?;
    Ok((fmt, row_bytes, total_usize))
}

fn read_zeta_raw_from_bus(
    zeta: &viberden_gpu_core::Maxwell3dZetaTarget,
    bus: &mut dyn GpuMemoryBus,
) -> Result<(MaxwellZetaFormat, Vec<u8>), GpuExecError> {
    read_zeta_raw_with_swizzled(zeta, bus, None).map(|(fmt, raw, _)| (fmt, raw))
}

type ZetaRawWithSwizzled = (MaxwellZetaFormat, Vec<u8>, Option<Vec<u8>>);

fn read_zeta_raw_with_swizzled(
    zeta: &viberden_gpu_core::Maxwell3dZetaTarget,
    bus: &mut dyn GpuMemoryBus,
    mut scratch: Option<&mut DrawScratchBuffers>,
) -> Result<ZetaRawWithSwizzled, GpuExecError> {
    let (fmt, row_bytes, total_usize) = validate_zeta_surface(zeta)?;
    match zeta.layout {
        Maxwell3dSurfaceLayout::Linear => {
            let mut buf = match scratch {
                Some(sc) => sc.take_zeta_linear(total_usize),
                None => vec![0u8; total_usize],
            };
            bus.read_gpu(zeta.address, &mut buf)?;
            Ok((fmt, buf, None))
        }
        Maxwell3dSurfaceLayout::BlockLinear {
            block_height_log2,
            block_depth_log2,
        } => {
            let footprint = block_linear_footprint_bytes(
                row_bytes,
                zeta.height,
                1,
                block_height_log2,
                block_depth_log2,
            )?;
            let foot_usize = usize::try_from(footprint.get())
                .map_err(|_| GpuExecError::InvalidSurface("maxwell3d_zeta_size_overflow"))?;
            check_surface_limit(foot_usize)?;
            let mut tiled = match scratch.as_deref_mut() {
                Some(sc) => sc.take_zeta_swizzled(foot_usize),
                None => vec![0u8; foot_usize],
            };
            bus.read_gpu(zeta.address, &mut tiled)?;
            let mut linear = match scratch {
                Some(sc) => sc.take_zeta_linear(total_usize),
                None => vec![0u8; total_usize],
            };
            let rect = BlockLinearSubrect {
                surface: BlockLinearSurfaceDesc {
                    width_bytes: row_bytes,
                    height: zeta.height,
                    depth: 1,
                    block_height_log2,
                    block_depth_log2,
                },
                origin_x_bytes: 0,
                origin_y: 0,
                origin_z: 0,
                extent_x_bytes: row_bytes,
                num_lines: zeta.height,
                pitch_linear: row_bytes,
                reverse_linear_rows: false,
            };
            unswizzle_subrect(&mut linear, &tiled, rect)?;
            Ok((fmt, linear, Some(tiled)))
        }
    }
}

fn write_zeta_raw_to_bus(
    zeta: &viberden_gpu_core::Maxwell3dZetaTarget,
    bytes: &[u8],
    bus: &mut dyn GpuMemoryBus,
) -> Result<(), GpuExecError> {
    write_zeta_raw_with_swizzled(zeta, bytes, None, bus)
}

fn write_zeta_raw_with_swizzled(
    zeta: &viberden_gpu_core::Maxwell3dZetaTarget,
    bytes: &[u8],
    pre_read_swizzled: Option<&mut Vec<u8>>,
    bus: &mut dyn GpuMemoryBus,
) -> Result<(), GpuExecError> {
    let (_fmt, row_bytes, total_usize) = validate_zeta_surface(zeta)?;
    if bytes.len() != total_usize {
        return Err(GpuExecError::InvalidSurface("maxwell3d_zeta_size_mismatch"));
    }
    match zeta.layout {
        Maxwell3dSurfaceLayout::Linear => bus.write_gpu(zeta.address, bytes),
        Maxwell3dSurfaceLayout::BlockLinear {
            block_height_log2,
            block_depth_log2,
        } => {
            let footprint = block_linear_footprint_bytes(
                row_bytes,
                zeta.height,
                1,
                block_height_log2,
                block_depth_log2,
            )?;
            let foot_usize = usize::try_from(footprint.get())
                .map_err(|_| GpuExecError::InvalidSurface("maxwell3d_zeta_size_overflow"))?;
            check_surface_limit(foot_usize)?;
            let mut fallback_swizzled = Vec::new();
            let swizzled: &mut [u8] = match pre_read_swizzled {
                Some(buf) if buf.len() == foot_usize => buf,
                _ => {
                    fallback_swizzled.resize(foot_usize, 0);
                    bus.read_gpu(zeta.address, &mut fallback_swizzled)?;
                    &mut fallback_swizzled
                }
            };
            let rect = BlockLinearSubrect {
                surface: BlockLinearSurfaceDesc {
                    width_bytes: row_bytes,
                    height: zeta.height,
                    depth: 1,
                    block_height_log2,
                    block_depth_log2,
                },
                origin_x_bytes: 0,
                origin_y: 0,
                origin_z: 0,
                extent_x_bytes: row_bytes,
                num_lines: zeta.height,
                pitch_linear: row_bytes,
                reverse_linear_rows: false,
            };
            swizzle_subrect(swizzled, bytes, rect)?;
            bus.write_gpu(zeta.address, swizzled)
        }
    }
}

/// Reads tightly-packed `D32_SFLOAT` depth bytes (`width * height * 4`) from guest GPU RAM for
/// `zeta`, unswizzling Tegra X1 block-linear layout when tiled.
pub fn read_zeta_d32_from_bus(
    zeta: &viberden_gpu_core::Maxwell3dZetaTarget,
    bus: &mut dyn GpuMemoryBus,
) -> Result<Vec<u8>, GpuExecError> {
    let (fmt, raw) = read_zeta_raw_from_bus(zeta, bus)?;
    if fmt != MaxwellZetaFormat::Z32Float {
        return Err(GpuExecError::UnsupportedOp {
            op: "maxwell3d_zeta_format",
        });
    }
    Ok(raw)
}

/// Writes tightly-packed `D32_SFLOAT` depth bytes (`width * height * 4`) back into guest GPU RAM
/// for `zeta`, swizzling into Tegra X1 block-linear layout when tiled.
pub fn write_zeta_d32_to_bus(
    zeta: &viberden_gpu_core::Maxwell3dZetaTarget,
    d32_bytes: &[u8],
    bus: &mut dyn GpuMemoryBus,
) -> Result<(), GpuExecError> {
    if decode_supported_zeta_format(zeta.format)? != MaxwellZetaFormat::Z32Float {
        return Err(GpuExecError::UnsupportedOp {
            op: "maxwell3d_zeta_format",
        });
    }
    write_zeta_raw_to_bus(zeta, d32_bytes, bus)
}

type UnpackedZetaDs = (Option<Vec<u8>>, Option<Vec<u8>>);

fn unpack_z24_s8(raw: &[u8], depth_out: Option<&mut [u8]>, stencil_out: Option<&mut [u8]>) {
    let (src_chunks, _) = raw.as_chunks::<4>();
    match (depth_out, stencil_out) {
        (Some(d), Some(st)) => {
            let (d_chunks, _) = d.as_chunks_mut::<4>();
            for ((dst_d, dst_s), &[s0, s1, s2, s3]) in
                d_chunks.iter_mut().zip(st.iter_mut()).zip(src_chunks)
            {
                *dst_d = [s1, s2, s3, 0];
                *dst_s = s0;
            }
        }
        (Some(d), None) => {
            let (d_chunks, _) = d.as_chunks_mut::<4>();
            for (dst_d, &[_, s1, s2, s3]) in d_chunks.iter_mut().zip(src_chunks) {
                *dst_d = [s1, s2, s3, 0];
            }
        }
        (None, Some(st)) => {
            for (dst_s, &[s0, _, _, _]) in st.iter_mut().zip(src_chunks) {
                *dst_s = s0;
            }
        }
        (None, None) => {}
    }
}

fn z16_to_f32(raw: [u8; 2]) -> f32 {
    f32::from(u16::from_le_bytes(raw)) / f32::from(u16::MAX)
}

fn f32_to_z16(depth: f32) -> [u8; 2] {
    let scaled = (depth.clamp(0.0, 1.0) * f32::from(u16::MAX)).round();
    #[expect(
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss,
        reason = "clamped to the u16 range; NaN becomes zero"
    )]
    let word = scaled as u16;
    word.to_le_bytes()
}

fn unpack_s8_z24(raw: &[u8], depth_out: Option<&mut [u8]>, stencil_out: Option<&mut [u8]>) {
    let (src_chunks, _) = raw.as_chunks::<4>();
    match (depth_out, stencil_out) {
        (Some(d), Some(st)) => {
            let (d_chunks, _) = d.as_chunks_mut::<4>();
            for ((dst_d, dst_s), &[s0, s1, s2, s3]) in
                d_chunks.iter_mut().zip(st.iter_mut()).zip(src_chunks)
            {
                *dst_d = [s0, s1, s2, 0];
                *dst_s = s3;
            }
        }
        (Some(d), None) => {
            let (d_chunks, _) = d.as_chunks_mut::<4>();
            for (dst_d, &[s0, s1, s2, _]) in d_chunks.iter_mut().zip(src_chunks) {
                *dst_d = [s0, s1, s2, 0];
            }
        }
        (None, Some(st)) => {
            for (dst_s, &[_, _, _, s3]) in st.iter_mut().zip(src_chunks) {
                *dst_s = s3;
            }
        }
        (None, None) => {}
    }
}

fn unpack_z32_x24_s8(raw: &[u8], depth_out: Option<&mut [u8]>, stencil_out: Option<&mut [u8]>) {
    let (src_chunks, _) = raw.as_chunks::<8>();
    match (depth_out, stencil_out) {
        (Some(d), Some(st)) => {
            let (d_chunks, _) = d.as_chunks_mut::<4>();
            for ((dst_d, dst_s), &[d0, d1, d2, d3, s, _, _, _]) in
                d_chunks.iter_mut().zip(st.iter_mut()).zip(src_chunks)
            {
                *dst_d = [d0, d1, d2, d3];
                *dst_s = s;
            }
        }
        (Some(d), None) => {
            let (d_chunks, _) = d.as_chunks_mut::<4>();
            for (dst_d, &[d0, d1, d2, d3, _, _, _, _]) in d_chunks.iter_mut().zip(src_chunks) {
                *dst_d = [d0, d1, d2, d3];
            }
        }
        (None, Some(st)) => {
            for (dst_s, &[_, _, _, _, s, _, _, _]) in st.iter_mut().zip(src_chunks) {
                *dst_s = s;
            }
        }
        (None, None) => {}
    }
}

fn unpack_zeta_depth_stencil(
    fmt: MaxwellZetaFormat,
    raw: &[u8],
    want_depth: bool,
    want_stencil: bool,
) -> Result<UnpackedZetaDs, GpuExecError> {
    let bpp = usize::try_from(fmt.bytes_per_pixel())
        .map_err(|_| GpuExecError::InvalidSurface("maxwell3d_zeta_size_overflow"))?;
    if !raw.len().is_multiple_of(bpp) {
        return Err(GpuExecError::InvalidSurface("maxwell3d_zeta_size_mismatch"));
    }
    let px_count = raw
        .len()
        .checked_div(bpp)
        .ok_or(GpuExecError::InvalidSurface("maxwell3d_zeta_size_overflow"))?;
    let depth_bytes = px_count
        .checked_mul(4)
        .ok_or(GpuExecError::InvalidSurface("maxwell3d_zeta_size_overflow"))?;
    let mut depth_out = want_depth.then(|| vec![0u8; depth_bytes]);
    let mut stencil_out = want_stencil.then(|| vec![0u8; px_count]);
    match fmt {
        MaxwellZetaFormat::Z32Float => {
            if let Some(d) = depth_out.as_deref_mut() {
                d.copy_from_slice(raw);
            }
        }
        MaxwellZetaFormat::Z24UnormS8Uint => {
            unpack_z24_s8(raw, depth_out.as_deref_mut(), stencil_out.as_deref_mut());
        }
        MaxwellZetaFormat::S8Z24Unorm => {
            unpack_s8_z24(raw, depth_out.as_deref_mut(), stencil_out.as_deref_mut());
        }
        MaxwellZetaFormat::S8Uint => {
            if let Some(s) = stencil_out.as_deref_mut() {
                s.copy_from_slice(raw);
            }
        }
        MaxwellZetaFormat::Z32FloatX24S8Uint => {
            unpack_z32_x24_s8(raw, depth_out.as_deref_mut(), stencil_out.as_deref_mut());
        }
        MaxwellZetaFormat::X8Z24Unorm | MaxwellZetaFormat::V8Z24Unorm => {
            unpack_s8_z24(raw, depth_out.as_deref_mut(), None);
        }
        MaxwellZetaFormat::Z16Unorm => {
            if let Some(d) = depth_out.as_deref_mut() {
                let texels = raw.as_chunks::<2>().0;
                for (dst, &src) in d.as_chunks_mut::<4>().0.iter_mut().zip(texels) {
                    *dst = z16_to_f32(src).to_le_bytes();
                }
            }
        }
    }
    Ok((depth_out, stencil_out))
}

fn write_zeta_pixel_ds(
    fmt: MaxwellZetaFormat,
    dst: &mut [u8],
    depth_raw_4b: Option<[u8; 4]>,
    stencil_u8: Option<u8>,
) -> Result<(), GpuExecError> {
    match fmt {
        MaxwellZetaFormat::Z32Float => {
            if let Some(d) = depth_raw_4b {
                dst.copy_from_slice(&d);
            }
        }
        MaxwellZetaFormat::Z24UnormS8Uint => {
            if let Some(s) = stencil_u8 {
                let dst_s = dst
                    .first_mut()
                    .ok_or(GpuExecError::InvalidSurface("maxwell3d_zeta_size_mismatch"))?;
                *dst_s = s;
            }
            if let Some([z0, z1, z2, _]) = depth_raw_4b {
                let dst_z = dst
                    .get_mut(1..4)
                    .ok_or(GpuExecError::InvalidSurface("maxwell3d_zeta_size_mismatch"))?;
                dst_z.copy_from_slice(&[z0, z1, z2]);
            }
        }
        MaxwellZetaFormat::S8Z24Unorm => {
            if let Some([z0, z1, z2, _]) = depth_raw_4b {
                let dst_z = dst
                    .get_mut(0..3)
                    .ok_or(GpuExecError::InvalidSurface("maxwell3d_zeta_size_mismatch"))?;
                dst_z.copy_from_slice(&[z0, z1, z2]);
            }
            if let Some(s) = stencil_u8 {
                let dst_s = dst
                    .get_mut(3)
                    .ok_or(GpuExecError::InvalidSurface("maxwell3d_zeta_size_mismatch"))?;
                *dst_s = s;
            }
        }
        MaxwellZetaFormat::S8Uint => {
            if let (Some(s), Some(byte)) = (stencil_u8, dst.first_mut()) {
                *byte = s;
            }
        }
        MaxwellZetaFormat::Z32FloatX24S8Uint => {
            if let (Some(d), Some(d_dst)) = (depth_raw_4b, dst.get_mut(0..4)) {
                d_dst.copy_from_slice(&d);
            }
            if let (Some(s), Some(s_dst)) = (stencil_u8, dst.get_mut(4)) {
                *s_dst = s;
            }
        }
        MaxwellZetaFormat::X8Z24Unorm | MaxwellZetaFormat::V8Z24Unorm => {
            if let (Some([z0, z1, z2, _]), Some(d_dst)) = (depth_raw_4b, dst.get_mut(0..3)) {
                d_dst.copy_from_slice(&[z0, z1, z2]);
            }
        }
        MaxwellZetaFormat::Z16Unorm => {
            if let (Some(d), Some(d_dst)) = (depth_raw_4b, dst.get_mut(0..2)) {
                d_dst.copy_from_slice(&f32_to_z16(f32::from_le_bytes(d)));
            }
        }
    }
    Ok(())
}

fn pack_z24_s8(existing_raw: &mut [u8], depth_d32: Option<&[u8]>, stencil_u8: Option<&[u8]>) {
    let (dst_chunks, _) = existing_raw.as_chunks_mut::<4>();
    match (depth_d32, stencil_u8) {
        (Some(d), Some(st)) => {
            let (d_chunks, _) = d.as_chunks::<4>();
            for ((dst, &[z0, z1, z2, _]), &s) in dst_chunks.iter_mut().zip(d_chunks).zip(st) {
                *dst = [s, z0, z1, z2];
            }
        }
        (Some(d), None) => {
            let (d_chunks, _) = d.as_chunks::<4>();
            for ([_, d1, d2, d3], &[z0, z1, z2, _]) in dst_chunks.iter_mut().zip(d_chunks) {
                *d1 = z0;
                *d2 = z1;
                *d3 = z2;
            }
        }
        (None, Some(st)) => {
            for ([d0, _, _, _], &s) in dst_chunks.iter_mut().zip(st) {
                *d0 = s;
            }
        }
        (None, None) => {}
    }
}

fn pack_s8_z24(existing_raw: &mut [u8], depth_d32: Option<&[u8]>, stencil_u8: Option<&[u8]>) {
    let (dst_chunks, _) = existing_raw.as_chunks_mut::<4>();
    match (depth_d32, stencil_u8) {
        (Some(d), Some(st)) => {
            let (d_chunks, _) = d.as_chunks::<4>();
            for ((dst, &[z0, z1, z2, _]), &s) in dst_chunks.iter_mut().zip(d_chunks).zip(st) {
                *dst = [z0, z1, z2, s];
            }
        }
        (Some(d), None) => {
            let (d_chunks, _) = d.as_chunks::<4>();
            for ([d0, d1, d2, _], &[z0, z1, z2, _]) in dst_chunks.iter_mut().zip(d_chunks) {
                *d0 = z0;
                *d1 = z1;
                *d2 = z2;
            }
        }
        (None, Some(st)) => {
            for ([_, _, _, d3], &s) in dst_chunks.iter_mut().zip(st) {
                *d3 = s;
            }
        }
        (None, None) => {}
    }
}

fn pack_z32_x24_s8(existing_raw: &mut [u8], depth_d32: Option<&[u8]>, stencil_u8: Option<&[u8]>) {
    let (dst_chunks, _) = existing_raw.as_chunks_mut::<8>();
    match (depth_d32, stencil_u8) {
        (Some(d), Some(st)) => {
            let (d_chunks, _) = d.as_chunks::<4>();
            for (([d0, d1, d2, d3, ds, _, _, _], &[z0, z1, z2, z3]), &s) in
                dst_chunks.iter_mut().zip(d_chunks).zip(st)
            {
                *d0 = z0;
                *d1 = z1;
                *d2 = z2;
                *d3 = z3;
                *ds = s;
            }
        }
        (Some(d), None) => {
            let (d_chunks, _) = d.as_chunks::<4>();
            for ([d0, d1, d2, d3, _, _, _, _], &[z0, z1, z2, z3]) in
                dst_chunks.iter_mut().zip(d_chunks)
            {
                *d0 = z0;
                *d1 = z1;
                *d2 = z2;
                *d3 = z3;
            }
        }
        (None, Some(st)) => {
            for ([_, _, _, _, ds, _, _, _], &s) in dst_chunks.iter_mut().zip(st) {
                *ds = s;
            }
        }
        (None, None) => {}
    }
}

fn pack_zeta_depth_stencil(
    fmt: MaxwellZetaFormat,
    existing_raw: &mut [u8],
    depth_d32: Option<&[u8]>,
    stencil_u8: Option<&[u8]>,
) -> Result<(), GpuExecError> {
    let bpp = usize::try_from(fmt.bytes_per_pixel())
        .map_err(|_| GpuExecError::InvalidSurface("maxwell3d_zeta_size_overflow"))?;
    if !existing_raw.len().is_multiple_of(bpp) {
        return Err(GpuExecError::InvalidSurface("maxwell3d_zeta_size_mismatch"));
    }
    let px_count = existing_raw
        .len()
        .checked_div(bpp)
        .ok_or(GpuExecError::InvalidSurface("maxwell3d_zeta_size_overflow"))?;
    let expected_depth = px_count
        .checked_mul(4)
        .ok_or(GpuExecError::InvalidSurface("maxwell3d_zeta_size_overflow"))?;
    if let Some(d) = depth_d32
        && d.len() != expected_depth
    {
        return Err(GpuExecError::InvalidSurface("maxwell3d_zeta_size_mismatch"));
    }
    if let Some(s) = stencil_u8
        && s.len() != px_count
    {
        return Err(GpuExecError::InvalidSurface("maxwell3d_zeta_size_mismatch"));
    }
    match fmt {
        MaxwellZetaFormat::Z32Float => {
            if let Some(d) = depth_d32 {
                existing_raw.copy_from_slice(d);
            }
        }
        MaxwellZetaFormat::Z24UnormS8Uint => {
            pack_z24_s8(existing_raw, depth_d32, stencil_u8);
        }
        MaxwellZetaFormat::S8Z24Unorm => {
            pack_s8_z24(existing_raw, depth_d32, stencil_u8);
        }
        MaxwellZetaFormat::S8Uint => {
            if let Some(s) = stencil_u8 {
                existing_raw.copy_from_slice(s);
            }
        }
        MaxwellZetaFormat::Z32FloatX24S8Uint => {
            pack_z32_x24_s8(existing_raw, depth_d32, stencil_u8);
        }
        MaxwellZetaFormat::X8Z24Unorm | MaxwellZetaFormat::V8Z24Unorm => {
            pack_s8_z24(existing_raw, depth_d32, None);
        }
        MaxwellZetaFormat::Z16Unorm => {
            if let Some(d) = depth_d32 {
                let texels = existing_raw.as_chunks_mut::<2>().0;
                for (dst, &src) in texels.iter_mut().zip(d.as_chunks::<4>().0) {
                    *dst = f32_to_z16(f32::from_le_bytes(src));
                }
            }
        }
    }
    Ok(())
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct ActiveSessionKey {
    width: u32,
    height: u32,
    formats: Vec<MaxwellRtFormat>,
    /// `None` preserves the active session's current depth format (defaulting to `D32SfloatS8Uint`
    /// when creating the initial session) so color-only clears never recreate a live D24 target.
    depth_format: Option<MaxwellDepthFormat>,
    sample_count: Maxwell3dSampleCount,
}

#[derive(Clone)]
enum WorkerDrawKind {
    Arrays {
        vertex_count: u32,
        first_vertex: u32,
    },
    Indexed {
        indices: Vec<u8>,
        index_type: Maxwell3dIndexType,
        index_count: u32,
        first_index: u32,
        vertex_offset: i32,
    },
}

#[derive(Debug, Clone)]
struct WorkerStorageImage {
    stage: ShaderStage,
    binding: u32,
    vk_format: vk::Format,
    width: u32,
    height: u32,
    writable: bool,
    pixels: Vec<u8>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct OwnedSharedSsboGroup {
    readback_binding: u32,
    writable: bool,
    bytes: Vec<u8>,
    members: Vec<(ShaderStage, u32, u64, u64)>,
}

fn map_worker_shared_ssbos(groups: &[OwnedSharedSsboGroup]) -> Vec<Maxwell3dSharedSsboGroup<'_>> {
    groups
        .iter()
        .map(|g| Maxwell3dSharedSsboGroup {
            readback_binding: g.readback_binding,
            writable: g.writable,
            bytes: g.bytes.as_slice(),
            members: g.members.as_slice(),
        })
        .collect()
}

fn worker_tess_stages<'a>(
    ctrl_bytecode: Option<&'a [u8]>,
    eval_bytecode: Option<&'a [u8]>,
) -> Option<Maxwell3dTessellationStages<'a>> {
    match (ctrl_bytecode, eval_bytecode) {
        (Some(ctrl), Some(eval)) => Some(Maxwell3dTessellationStages {
            tcs_bytecode: ctrl,
            tes_bytecode: eval,
        }),
        _ => None,
    }
}

fn make_draw_kind(kind: &WorkerDrawKind, instance_count: u32, first_instance: u32) -> DrawKind<'_> {
    match kind {
        WorkerDrawKind::Arrays {
            vertex_count,
            first_vertex,
        } => DrawKind::Arrays {
            vertex_count: *vertex_count,
            instance_count,
            first_vertex: *first_vertex,
            first_instance,
        },
        WorkerDrawKind::Indexed {
            indices,
            index_type,
            index_count,
            first_index,
            vertex_offset,
        } => DrawKind::Indexed {
            indices,
            index_type: *index_type,
            index_count: *index_count,
            instance_count,
            first_index: *first_index,
            vertex_offset: *vertex_offset,
            first_instance,
        },
    }
}

fn worker_draw_kind_to_draw_kind(req: &WorkerDrawReq) -> DrawKind<'_> {
    make_draw_kind(&req.kind, req.instance_count, req.first_instance)
}

struct WorkerDrawReq {
    target: ActiveSessionKey,
    initial_rt_pixels: Vec<Vec<u8>>,
    initial_depth_d32: Option<Vec<u8>>,
    initial_stencil_u8: Option<Vec<u8>>,
    readback_depth: bool,
    readback_stencil: bool,
    readback_rt_bufs: Vec<Vec<u8>>,
    readback_depth_buf: Option<Vec<u8>>,
    readback_stencil_buf: Option<Vec<u8>>,
    vs_bytecode: Arc<[u8]>,
    tcs_bytecode: Option<Arc<[u8]>>,
    tes_bytecode: Option<Arc<[u8]>>,
    gs_bytecode: Option<Arc<[u8]>>,
    fs_bytecode: Arc<[u8]>,
    vs_pretranslated: Option<(ShaderCacheKey, Arc<TranslateResult>)>,
    fs_pretranslated: Option<(ShaderCacheKey, Arc<TranslateResult>)>,
    topology: Maxwell3dTopology,
    vertex_layout: Maxwell3dVertexLayout,
    vertex_buffers: Vec<(u32, Vec<u8>)>,
    cbufs: Vec<(ShaderStage, u32, Vec<u8>)>,
    ssbos: Vec<(ShaderStage, u32, Vec<u8>)>,
    shared_ssbo_groups: Vec<OwnedSharedSsboGroup>,
    storage_images: Vec<WorkerStorageImage>,
    textures_2d: Vec<DecodedTexture2d>,
    viewport: Maxwell3dViewport,
    scissor: Maxwell3dScissor,
    depth_state: DepthState,
    stencil_state: StencilState,
    blend_states: Vec<BlendState>,
    blend_constants: [f32; 4],
    depth_bias: DepthBiasParams,
    rasterizer_state: RasterizerState,
    instance_count: u32,
    first_instance: u32,
    kind: WorkerDrawKind,
}

struct WorkerResidentClearColorReq {
    key: ResidentSurfaceKey,
    vk_format: vk::Format,
    rt_format: MaxwellRtFormat,
    clear_color: Maxwell3dClearColor,
    initial_pixels: Option<Vec<u8>>,
    clear_rect: Option<Maxwell3dScissor>,
    packing_meta: ResidentSurfacePackingMeta,
    region_write_epoch: Option<u64>,
    page_stamps: Vec<(PageIndex, ContentEpoch)>,
}

struct WorkerResidentClearZetaReq {
    key: ResidentSurfaceKey,
    depth_format: MaxwellDepthFormat,
    clear_depth: Option<f32>,
    clear_stencil: Option<u8>,
    initial_depth: Option<Vec<u8>>,
    initial_stencil: Option<Vec<u8>>,
    clear_rect: Option<Maxwell3dScissor>,
    packing_meta: ResidentSurfacePackingMeta,
    region_write_epoch: Option<u64>,
    page_stamps: Vec<(PageIndex, ContentEpoch)>,
}

struct WorkerResidentDrawReq {
    target: ActiveSessionKey,
    rts: Vec<ResidentRtAttachmentReq>,
    zeta: Option<ResidentZetaAttachmentReq>,
    resident_textures: Vec<ResidentTexBinding>,
    normal_textures: Vec<DecodedTexture2d>,
    vs_bytecode: Arc<[u8]>,
    fs_bytecode: Arc<[u8]>,
    vs_pretranslated: Option<(ShaderCacheKey, Arc<TranslateResult>)>,
    fs_pretranslated: Option<(ShaderCacheKey, Arc<TranslateResult>)>,
    topology: Maxwell3dTopology,
    vertex_layout: Maxwell3dVertexLayout,
    vertex_buffers: Vec<(u32, Vec<u8>)>,
    cbufs: Vec<(ShaderStage, u32, Vec<u8>)>,
    ssbos: Vec<(ShaderStage, u32, Vec<u8>)>,
    shared_ssbo_groups: Vec<OwnedSharedSsboGroup>,
    storage_images: Vec<WorkerStorageImage>,
    viewport: Maxwell3dViewport,
    scissor: Maxwell3dScissor,
    depth_state: DepthState,
    stencil_state: StencilState,
    blend_states: Vec<BlendState>,
    blend_constants: [f32; 4],
    depth_bias: DepthBiasParams,
    rasterizer_state: RasterizerState,
    instance_count: u32,
    first_instance: u32,
    kind: WorkerDrawKind,
}

type WorkerDrawReply = Result<
    (
        Vec<Vec<u8>>,
        Option<Vec<u8>>,
        Option<Vec<u8>>,
        Vec<(u32, Vec<u8>)>,
        Vec<(u32, Vec<u8>)>,
    ),
    VkBackendError,
>;

enum WorkerMsg {
    QueryDeviceCaps {
        target: ActiveSessionKey,
        reply: SyncSender<Result<ShaderDeviceCaps, VkBackendError>>,
    },
    Clear {
        target: ActiveSessionKey,
        clear_color: Maxwell3dClearColor,
        initial_rt_pixels: Option<Vec<u8>>,
        clear_rect: Option<Maxwell3dScissor>,
        reply: SyncSender<Result<Vec<u8>, VkBackendError>>,
    },
    Draw {
        req: Box<WorkerDrawReq>,
        reply: SyncSender<WorkerDrawReply>,
    },
    RdcCapture(Arc<RdcCapture>, RdcCaptureStep),
    QueryResidentSurfaces {
        reply: SyncSender<Result<Vec<ResidentSurfaceSnapshot>, VkBackendError>>,
    },
    ResidentClear {
        target: ActiveSessionKey,
        color: Option<Box<WorkerResidentClearColorReq>>,
        zeta: Option<Box<WorkerResidentClearZetaReq>>,
        reply: SyncSender<Result<ResidentClearResult, VkBackendError>>,
    },
    ResidentDraw {
        req: Box<WorkerResidentDrawReq>,
        reply: SyncSender<Result<ResidentDrawOutput, VkBackendError>>,
    },
    ReadbackDirtySurfaces {
        phys_ranges: Option<Vec<(u64, u64)>>,
        reply: SyncSender<Result<Vec<DirtySurfaceReadback>, VkBackendError>>,
    },
    CheckProducerGen {
        image_id: u64,
        reply: SyncSender<Option<u64>>,
    },
    MarkSurfaceClean {
        image_id: u64,
        expected_producer_gen: u64,
        reply: SyncSender<u64>,
    },
    ReadbackResidentSurface {
        key: ResidentSurfaceKey,
        reply: SyncSender<Result<Option<ResidentSurfaceReadbackBytes>, VkBackendError>>,
    },
    EvictResidentSurfaces {
        keys: Vec<ResidentSurfaceKey>,
        reply: SyncSender<u64>,
    },
    Shutdown {
        reply: SyncSender<Result<ValidationReport, VkBackendError>>,
    },
}

fn map_worker_storage_images(
    storage_images: &[WorkerStorageImage],
) -> Vec<Maxwell3dStorageImageInput<'_>> {
    storage_images
        .iter()
        .map(|si| Maxwell3dStorageImageInput {
            stage: si.stage,
            descriptor_binding: si.binding,
            vk_format: si.vk_format,
            width: si.width,
            height: si.height,
            writable: si.writable,
            pixels: si.pixels.as_slice(),
        })
        .collect()
}

struct WorkerState {
    /// The capture `RenderDoc` is recording, so the end of the session still closes it.
    recording: Option<Arc<RdcCapture>>,
    config: VkMaxwell3dSinkConfig,
    #[cfg(test)]
    allow_d24_unorm_s8: bool,
    session: Option<Maxwell3dVkSession>,
    depth_reconfigures: Arc<AtomicU64>,
    d24_emulated_via_d32_count: Arc<AtomicU64>,
    d24_emulated_via_d32: Arc<AtomicBool>,
    dual_src_blend_supported: Arc<AtomicBool>,
    demote_supported: Arc<AtomicBool>,
    depth_fallback_logs: Arc<Mutex<Vec<String>>>,
    pipelines_evicted: Arc<AtomicU64>,
    pipeline_cache_loaded: Arc<AtomicU64>,
    pipeline_cache_rebuilt: Arc<AtomicU64>,
    pipeline_cache_saved: Arc<AtomicU64>,
    pipeline_cache_save_errors: Arc<AtomicU64>,
    last_pipeline_cache_save_error: Arc<Mutex<Option<String>>>,
    ssbo_conservative_dirty_bytes: Arc<AtomicU64>,
    oob_vertex_index_draws: Arc<AtomicU64>,
    synced_device_caps: Arc<Mutex<Option<ShaderDeviceCaps>>>,
    dirty_surfaces: Arc<DirtySurfaceIndex>,
}

fn session_needs_recreate_for_samples(
    current: Maxwell3dSampleCount,
    target: Maxwell3dSampleCount,
) -> bool {
    current != target
}

impl WorkerState {
    fn save_pipeline_cache_if_configured(&self) {
        let (Some(path), Some(session)) = (
            self.config.pipeline_cache_path.as_deref(),
            self.session.as_ref(),
        ) else {
            return;
        };
        let res = session.pipeline_cache_identity().and_then(|identity| {
            let bytes = session.export_pipeline_cache_bytes()?;
            if bytes.is_empty() {
                return Ok(false);
            }
            save_pipeline_cache_to_disk(path, &identity, &bytes)?;
            Ok(true)
        });
        match res {
            Ok(true) => {
                self.pipeline_cache_saved.fetch_add(1, Ordering::Relaxed);
            }
            Ok(false) => {}
            Err(err) => {
                self.pipeline_cache_save_errors
                    .fetch_add(1, Ordering::Relaxed);
                *self
                    .last_pipeline_cache_save_error
                    .lock()
                    .unwrap_or_else(PoisonError::into_inner) = Some(err.to_string());
            }
        }
    }

    fn ensure_session(
        &mut self,
        target: &ActiveSessionKey,
    ) -> Result<&mut Maxwell3dVkSession, VkBackendError> {
        let first_fmt = *target
            .formats
            .first()
            .ok_or(VkBackendError::RecorderStateViolation("invalid_mrt_count"))?;
        if self.session.as_ref().is_some_and(|s| {
            session_needs_recreate_for_samples(s.sample_count(), target.sample_count)
        }) {
            self.save_pipeline_cache_if_configured();
            if let Some(old) = self.session.take() {
                let _ = old.finish()?;
            }
        }
        if self.config.resolution_scale != ResolutionScale::Native {
            return Err(VkBackendError::UnsupportedPacket(
                "maxwell3d_sink_scaled_raw_transfer_unsupported",
            ));
        }
        if self.session.is_none() {
            let vk_cfg = VkHeadlessConfig {
                require_validation: self.config.validation,
                extra_instance_extensions: Vec::new(),
                extra_device_extensions: Vec::new(),
                device_name_filter: self.config.device_name_filter.clone(),
            };
            #[cfg(test)]
            let ctx = VkHeadlessContext::new_with_d24_unorm_s8(&vk_cfg, self.allow_d24_unorm_s8)?;
            #[cfg(not(test))]
            let ctx = VkHeadlessContext::new(&vk_cfg)?;
            let mut session_cfg = Maxwell3dSessionConfig::from_policy_set_rt(
                target.width,
                target.height,
                first_fmt,
                &self.config.policies,
            )
            .with_resolution_scale(self.config.resolution_scale);
            if let Some(path) = self.config.pipeline_cache_path.as_deref() {
                let identity = PipelineCacheIdentity::from_context(&ctx)?;
                let (blob, diag) = load_pipeline_cache_from_disk(path, &identity);
                if blob.is_some() {
                    self.pipeline_cache_loaded.fetch_add(1, Ordering::Relaxed);
                } else if diag.is_some() {
                    self.pipeline_cache_rebuilt.fetch_add(1, Ordering::Relaxed);
                }
                session_cfg.initial_pipeline_cache = blob;
            }
            session_cfg.depth_format = target
                .depth_format
                .unwrap_or(MaxwellDepthFormat::D32SfloatS8Uint);
            session_cfg.sample_count = target.sample_count;
            session_cfg.residency_mode = self.config.residency_mode;
            let session = Maxwell3dVkSession::new(ctx, &session_cfg)?;
            *self
                .synced_device_caps
                .lock()
                .unwrap_or_else(PoisonError::into_inner) =
                Some(session.device_limits().to_shader_device_caps());
            self.dual_src_blend_supported
                .store(session.device_limits().dual_src_blend, Ordering::Release);
            self.demote_supported.store(
                session.device_limits().shader_demote_to_helper_invocation,
                Ordering::Release,
            );
            self.session = Some(session);
        }
        let session = self
            .session
            .as_mut()
            .ok_or(VkBackendError::RecorderStateViolation(
                "missing_active_vk_session",
            ))?;
        session.reconfigure_targets(
            target.width,
            target.height,
            &target.formats,
            target.depth_format,
        )?;
        self.depth_reconfigures
            .store(session.depth_reconfigure_count(), Ordering::Relaxed);
        self.d24_emulated_via_d32_count
            .store(session.d24_emulated_via_d32_count(), Ordering::Relaxed);
        self.d24_emulated_via_d32
            .store(session.is_d24_emulated_via_d32(), Ordering::Relaxed);
        let session_logs = session.depth_fallback_logs();
        if !session_logs.is_empty() {
            let mut logs = self
                .depth_fallback_logs
                .lock()
                .unwrap_or_else(PoisonError::into_inner);
            merge_depth_fallback_logs(&mut logs, session_logs);
        }
        Ok(session)
    }

    fn handle_clear(
        &mut self,
        target: &ActiveSessionKey,
        clear_color: Maxwell3dClearColor,
        initial_rt_pixels: Option<&[u8]>,
        clear_rect: Option<Maxwell3dScissor>,
    ) -> Result<Vec<u8>, VkBackendError> {
        let session = self.ensure_session(target)?;
        if let (Some(pixels), Some(rect)) = (initial_rt_pixels, clear_rect) {
            session.upload_color_target_raw(pixels)?;
            session.clear_color_rect_typed(clear_color, rect)?;
        } else {
            session.clear_target_typed(Some(clear_color), None)?;
        }
        session.readback_color_raw()
    }

    fn handle_draw(&mut self, req: &mut WorkerDrawReq) -> WorkerDrawReply {
        let readback_rt_bufs = std::mem::take(&mut req.readback_rt_bufs);
        let readback_depth_buf = req.readback_depth_buf.take();
        let readback_stencil_buf = req.readback_stencil_buf.take();
        let session = self.ensure_session(&req.target)?;
        let draw_depth_format = req
            .target
            .depth_format
            .unwrap_or(MaxwellDepthFormat::D32SfloatS8Uint);
        let textures: Vec<(ShaderStage, u32, Maxwell3dTextureUpload<'_>, u64)> = req
            .textures_2d
            .iter()
            .map(|tex| {
                (
                    tex.stage,
                    tex.slot,
                    Maxwell3dTextureUpload {
                        vk_format: tex.vk_format,
                        is_bc: tex.is_bc,
                        aspect: tex.aspect,
                        target: tex.target,
                        width: tex.width,
                        height: tex.height,
                        depth: tex.depth,
                        array_layers: tex.array_layers,
                        mip_levels: tex.mip_levels,
                        swizzle: tex.swizzle,
                        mip_regions: tex.mip_regions.clone(),
                        data: &tex.pixels,
                        sampler: tex.sampler,
                    },
                    tex.content_id,
                )
            })
            .collect();
        let cbuf_refs: Vec<(ShaderStage, u32, &[u8])> = req
            .cbufs
            .iter()
            .map(|(st, slot, bytes)| (*st, *slot, bytes.as_slice()))
            .collect();
        let vb_refs: Vec<(u32, &[u8])> = req
            .vertex_buffers
            .iter()
            .map(|(binding, bytes)| (*binding, bytes.as_slice()))
            .collect();
        let blend0 = req.blend_states.first().copied().unwrap_or_default();
        let extra_blends = req.blend_states.get(1..).unwrap_or(&[]);
        let desc = Maxwell3dDrawDesc {
            vs_bytecode: &req.vs_bytecode,
            gs_bytecode: req.gs_bytecode.as_deref(),
            fs_bytecode: &req.fs_bytecode,
            topology: req.topology,
            vertex_layout: &req.vertex_layout,
            vertex_buffers: &vb_refs,
            cbufs: &cbuf_refs,
            viewport: req.viewport,
            scissor: req.scissor,
            depth_state: req.depth_state,
            stencil_state: req.stencil_state,
            blend_state: blend0,
            rasterizer_state: req.rasterizer_state,
        };
        let ssbo_refs: Vec<(ShaderStage, u32, &[u8])> = req
            .ssbos
            .iter()
            .map(|(stage, binding, bytes)| (*stage, *binding, bytes.as_slice()))
            .collect();
        let shared_ssbo_refs = map_worker_shared_ssbos(&req.shared_ssbo_groups);
        let si_refs = map_worker_storage_images(&req.storage_images);
        let tess = worker_tess_stages(req.tcs_bytecode.as_deref(), req.tes_bytecode.as_deref());
        let kind = worker_draw_kind_to_draw_kind(req);
        session.set_blend_constants(req.blend_constants);
        session.set_depth_bias(req.depth_bias);
        let out = crate::maxwell_3d::with_pretranslated_draw_stages(
            req.vs_pretranslated.clone(),
            req.fs_pretranslated.clone(),
            || {
                session.execute_draw_fused(FusedDrawRequest {
                    initial_rt_pixels: &req.initial_rt_pixels,
                    depth_format: draw_depth_format,
                    initial_depth: req.initial_depth_d32.as_deref(),
                    depth_u24_high_byte_zeroed: true,
                    initial_stencil: req.initial_stencil_u8.as_deref(),
                    textures: &textures,
                    desc: &desc,
                    tessellation: tess,
                    extra_blend_states: extra_blends,
                    ssbos: &ssbo_refs,
                    shared_ssbos: &shared_ssbo_refs,
                    storage_images: &si_refs,
                    kind,
                    readback_color_count: req.target.formats.len(),
                    readback_depth: req.readback_depth,
                    readback_stencil: req.readback_stencil,
                    readback_rt_bufs,
                    readback_depth_buf,
                    readback_stencil_buf,
                })
            },
        )?;
        let evicted = session.pipelines_evicted();
        let ssbo_dirty = session.ssbo_conservative_dirty_bytes();
        let oob_draws = session.oob_vertex_index_draws();
        // Wave 22B [D1]: sync any post-draw depth fallback logs (e.g. mandated_early_z x D24).
        let session_logs = session.depth_fallback_logs().to_vec();
        self.pipelines_evicted.store(evicted, Ordering::Relaxed);
        self.ssbo_conservative_dirty_bytes
            .store(ssbo_dirty, Ordering::Relaxed);
        self.oob_vertex_index_draws
            .store(oob_draws, Ordering::Relaxed);
        if !session_logs.is_empty() {
            let mut logs = self
                .depth_fallback_logs
                .lock()
                .unwrap_or_else(PoisonError::into_inner);
            merge_depth_fallback_logs(&mut logs, &session_logs);
        }
        Ok((
            out.color_raw,
            out.depth,
            out.stencil,
            out.ssbo_readbacks,
            out.storage_image_readbacks,
        ))
    }

    fn handle_rdc_capture(&mut self, capture: &Arc<RdcCapture>, step: RdcCaptureStep) {
        // Without a session there is no device to capture yet: the step stays due.
        let Some(instance) = self
            .session
            .as_ref()
            .and_then(Maxwell3dVkSession::vk_instance)
        else {
            return;
        };
        let api = RenderDocApi::find();
        match step {
            RdcCaptureStep::Start => match api.and_then(|api| api.start(instance)) {
                Ok(()) => {
                    capture.started();
                    self.recording = Some(Arc::clone(capture));
                }
                Err(reason) => capture.finished(Err(reason)),
            },
            RdcCaptureStep::End => {
                capture.finished(api.and_then(|api| api.end(instance)));
                self.recording = None;
            }
        }
    }

    fn close_rdc_capture(&mut self) {
        if let Some(capture) = self.recording.take()
            && capture.is_recording()
        {
            self.handle_rdc_capture(&capture, RdcCaptureStep::End);
        }
    }

    fn handle_resident_clear(
        &mut self,
        target: &ActiveSessionKey,
        color: Option<&WorkerResidentClearColorReq>,
        zeta: Option<&WorkerResidentClearZetaReq>,
    ) -> Result<ResidentClearResult, VkBackendError> {
        let session = self.ensure_session(target)?;
        let c_arg = color.map(|c| ResidentClearColorReq {
            key: c.key.clone(),
            vk_format: c.vk_format,
            rt_format: c.rt_format,
            clear_color: c.clear_color,
            initial_pixels: c.initial_pixels.as_deref(),
            clear_rect: c.clear_rect,
            packing_meta: c.packing_meta.clone(),
            region_write_epoch: c.region_write_epoch,
            page_stamps: c.page_stamps.clone(),
        });
        let z_arg = zeta.map(|z| ResidentClearZetaReq {
            key: z.key.clone(),
            depth_format: z.depth_format,
            clear_depth: z.clear_depth,
            clear_stencil: z.clear_stencil,
            initial_depth: z.initial_depth.as_deref(),
            initial_stencil: z.initial_stencil.as_deref(),
            clear_rect: z.clear_rect,
            packing_meta: z.packing_meta.clone(),
            region_write_epoch: z.region_write_epoch,
            page_stamps: z.page_stamps.clone(),
        });
        session.resident_clear_surface(c_arg.as_ref(), z_arg.as_ref())
    }

    fn handle_resident_draw(
        &mut self,
        req: &mut WorkerResidentDrawReq,
    ) -> Result<ResidentDrawOutput, VkBackendError> {
        let session = self.ensure_session(&req.target)?;
        let textures: Vec<(ShaderStage, u32, Maxwell3dTextureUpload<'_>, u64)> = req
            .normal_textures
            .iter()
            .map(|tex| {
                (
                    tex.stage,
                    tex.slot,
                    Maxwell3dTextureUpload {
                        vk_format: tex.vk_format,
                        is_bc: tex.is_bc,
                        aspect: tex.aspect,
                        target: tex.target,
                        width: tex.width,
                        height: tex.height,
                        depth: tex.depth,
                        array_layers: tex.array_layers,
                        mip_levels: tex.mip_levels,
                        swizzle: tex.swizzle,
                        mip_regions: tex.mip_regions.clone(),
                        data: &tex.pixels,
                        sampler: tex.sampler,
                    },
                    tex.content_id,
                )
            })
            .collect();
        let cbuf_refs: Vec<(ShaderStage, u32, &[u8])> = req
            .cbufs
            .iter()
            .map(|(st, slot, bytes)| (*st, *slot, bytes.as_slice()))
            .collect();
        let vb_refs: Vec<(u32, &[u8])> = req
            .vertex_buffers
            .iter()
            .map(|(binding, bytes)| (*binding, bytes.as_slice()))
            .collect();
        let blend0 = req.blend_states.first().copied().unwrap_or_default();
        let extra_blends = req.blend_states.get(1..).unwrap_or(&[]);
        let desc = Maxwell3dDrawDesc {
            vs_bytecode: &req.vs_bytecode,
            gs_bytecode: None,
            fs_bytecode: &req.fs_bytecode,
            topology: req.topology,
            vertex_layout: &req.vertex_layout,
            vertex_buffers: &vb_refs,
            cbufs: &cbuf_refs,
            viewport: req.viewport,
            scissor: req.scissor,
            depth_state: req.depth_state,
            stencil_state: req.stencil_state,
            blend_state: blend0,
            rasterizer_state: req.rasterizer_state,
        };
        let ssbo_refs: Vec<(ShaderStage, u32, &[u8])> = req
            .ssbos
            .iter()
            .map(|(stage, binding, bytes)| (*stage, *binding, bytes.as_slice()))
            .collect();
        let shared_ssbo_refs = map_worker_shared_ssbos(&req.shared_ssbo_groups);
        let si_refs = map_worker_storage_images(&req.storage_images);
        let kind = make_draw_kind(&req.kind, req.instance_count, req.first_instance);
        let rts = std::mem::take(&mut req.rts);
        let zeta = req.zeta.take();
        let resident_textures = std::mem::take(&mut req.resident_textures);
        session.set_blend_constants(req.blend_constants);
        session.set_depth_bias(req.depth_bias);
        let out = crate::maxwell_3d::with_pretranslated_draw_stages(
            req.vs_pretranslated.clone(),
            req.fs_pretranslated.clone(),
            || {
                session.execute_resident_draw(&ResidentDrawRequest {
                    rts,
                    zeta,
                    resident_textures,
                    normal_textures: &textures,
                    desc: &desc,
                    tessellation: None,
                    extra_blend_states: extra_blends,
                    ssbos: &ssbo_refs,
                    shared_ssbos: &shared_ssbo_refs,
                    storage_images: &si_refs,
                    kind,
                })
            },
        )?;
        let pipelines_evicted = session.pipelines_evicted();
        let ssbo_dirty = session.ssbo_conservative_dirty_bytes();
        let oob_draws = session.oob_vertex_index_draws();
        self.pipelines_evicted
            .store(pipelines_evicted, Ordering::Relaxed);
        self.ssbo_conservative_dirty_bytes
            .store(ssbo_dirty, Ordering::Relaxed);
        self.oob_vertex_index_draws
            .store(oob_draws, Ordering::Relaxed);
        Ok(out)
    }

    fn publish_dirty_surfaces(&self) {
        self.dirty_surfaces.publish(
            self.session
                .as_ref()
                .map(Maxwell3dVkSession::resident_surfaces),
        );
    }

    fn run(mut self, rx: &mpsc::Receiver<WorkerMsg>) {
        while let Ok(msg) = rx.recv() {
            match msg {
                WorkerMsg::QueryDeviceCaps { target, reply } => {
                    let res = self
                        .ensure_session(&target)
                        .map(|s| s.device_limits().to_shader_device_caps());
                    let _ = reply.send(res);
                }
                WorkerMsg::Clear {
                    target,
                    clear_color,
                    initial_rt_pixels,
                    clear_rect,
                    reply,
                } => {
                    let res = self.handle_clear(
                        &target,
                        clear_color,
                        initial_rt_pixels.as_deref(),
                        clear_rect,
                    );
                    let _ = reply.send(res);
                }
                WorkerMsg::Draw { mut req, reply } => {
                    let res = self.handle_draw(&mut req);
                    let _ = reply.send(res);
                }
                WorkerMsg::RdcCapture(capture, step) => self.handle_rdc_capture(&capture, step),
                WorkerMsg::QueryResidentSurfaces { reply } => {
                    let res = Ok(self
                        .session
                        .as_ref()
                        .map_or_else(Vec::new, Maxwell3dVkSession::resident_surface_snapshots));
                    let _ = reply.send(res);
                }
                WorkerMsg::ResidentClear {
                    target,
                    color,
                    zeta,
                    reply,
                } => {
                    let res =
                        self.handle_resident_clear(&target, color.as_deref(), zeta.as_deref());
                    self.publish_dirty_surfaces();
                    let _ = reply.send(res);
                }
                WorkerMsg::ResidentDraw { mut req, reply } => {
                    let res = self.handle_resident_draw(&mut req);
                    self.publish_dirty_surfaces();
                    let _ = reply.send(res);
                }
                WorkerMsg::ReadbackDirtySurfaces { phys_ranges, reply } => {
                    let res = match self.session.as_mut() {
                        Some(s) => s.readback_dirty_resident_surfaces(phys_ranges.as_deref()),
                        None => Ok(Vec::new()),
                    };
                    let _ = reply.send(res);
                }
                WorkerMsg::CheckProducerGen { image_id, reply } => {
                    let gen_opt = self
                        .session
                        .as_ref()
                        .and_then(|s| s.resident_producer_gen(image_id));
                    let _ = reply.send(gen_opt);
                }
                WorkerMsg::MarkSurfaceClean {
                    image_id,
                    expected_producer_gen,
                    reply,
                } => {
                    let dirty_count = if let Some(s) = self.session.as_mut() {
                        let _ = s.mark_resident_surface_clean(image_id, expected_producer_gen);
                        s.resident_dirty_surface_count()
                    } else {
                        0
                    };
                    self.publish_dirty_surfaces();
                    let _ = reply.send(dirty_count);
                }
                WorkerMsg::ReadbackResidentSurface { key, reply } => {
                    let res = match self.session.as_mut() {
                        Some(s) => s.readback_resident_surface_by_key(&key),
                        None => Ok(None),
                    };
                    let _ = reply.send(res);
                }
                WorkerMsg::EvictResidentSurfaces { keys, reply } => {
                    let dirty_count = if let Some(s) = self.session.as_mut() {
                        s.evict_resident_surfaces(&keys)
                    } else {
                        0
                    };
                    self.publish_dirty_surfaces();
                    let _ = reply.send(dirty_count);
                }
                WorkerMsg::Shutdown { reply } => {
                    self.close_rdc_capture();
                    self.save_pipeline_cache_if_configured();
                    let res = match self.session.take() {
                        Some(session) => session.finish(),
                        None => Ok(ValidationReport::default()),
                    };
                    let _ = reply.send(res);
                    break;
                }
            }
        }
        self.close_rdc_capture();
        self.save_pipeline_cache_if_configured();
        if let Some(session) = self.session.take() {
            let _ = session.finish();
        }
    }
}

struct WorkerHandle {
    tx: SyncSender<WorkerMsg>,
    alive: Arc<AtomicBool>,
    depth_reconfigures: Arc<AtomicU64>,
    join: Option<JoinHandle<()>>,
}

struct CachedShaderTranslation {
    bytecode: Arc<[u8]>,
    result: Arc<TranslateResult>,
}

type CachedStageTranslation = (Option<ShaderCacheKey>, Arc<TranslateResult>, Arc<[u8]>);

/// Safe `Send` [`Maxwell3dDrawSink`] delegating Maxwell 3D clears and draws to a lazily spawned
/// single-owner Vulkan 1.3 [`Maxwell3dVkSession`] thread.
pub struct VkMaxwell3dSink {
    rdc_capture: Option<Arc<RdcCapture>>,
    config: VkMaxwell3dSinkConfig,
    #[cfg(test)]
    allow_d24_unorm_s8: bool,
    translate_config: TranslateConfig,
    device_caps_synced: bool,
    synced_device_caps: Arc<Mutex<Option<ShaderDeviceCaps>>>,
    worker: Option<WorkerHandle>,
    pipelines_evicted: Arc<AtomicU64>,
    pipeline_cache_loaded: Arc<AtomicU64>,
    pipeline_cache_rebuilt: Arc<AtomicU64>,
    pipeline_cache_saved: Arc<AtomicU64>,
    pipeline_cache_save_errors: Arc<AtomicU64>,
    last_pipeline_cache_save_error: Arc<Mutex<Option<String>>>,
    ssbo_conservative_dirty_bytes: Arc<AtomicU64>,
    oob_vertex_index_draws: Arc<AtomicU64>,
    ssbo_probed_bytes: u64,
    ssbo_alias_rejects: u64,
    ssbo_bind_range_cap_hits: u64,
    ssbo_cap_logs: Vec<String>,
    texture_cache: TextureDecodeCache,
    scratch_buffers: DrawScratchBuffers,
    shader_translation_cache: HashMap<ShaderCacheKey, CachedShaderTranslation>,
    shader_translation_fifo: VecDeque<ShaderCacheKey>,
    null_texture_bindings: Arc<AtomicU64>,
    zero_cbuf_bindings: Arc<AtomicU64>,
    d24_emulated_via_d32_count: Arc<AtomicU64>,
    d24_emulated_via_d32: Arc<AtomicBool>,
    dual_src_blend_supported: Arc<AtomicBool>,
    demote_supported: Arc<AtomicBool>,
    depth_fallback_logs: Arc<Mutex<Vec<String>>>,
    last_vk_error: Option<String>,
    shader_watchdog_reports: u64,
    last_shader_watchdog: Option<String>,
    failed_shader_dump_dir: Option<std::path::PathBuf>,
    failed_shader_dump_errors: u64,
    last_failed_shader_dump_error: Option<String>,
    work_seq: WorkSeq,
    worker_tx_shared: Arc<Mutex<Option<SyncSender<WorkerMsg>>>>,
    dirty_surfaces: Arc<DirtySurfaceIndex>,
    resident_rt_hits: Arc<AtomicU64>,
    resident_rt_misses: Arc<AtomicU64>,
    resident_rt_landings: Arc<AtomicU64>,
    resident_rt_as_tex_hits: Arc<AtomicU64>,
    resident_rt_feedback_copies: Arc<AtomicU64>,
    rt_verify_mismatches: Arc<AtomicU64>,
    rt_verify_skipped: Arc<AtomicU64>,
}

/// Thread-safe handle for on-demand landing of dirty resident GPU surfaces (`Lote 3C-1`).
#[derive(Clone)]
pub struct VkMaxwell3dLandHandle {
    worker_tx: Arc<Mutex<Option<SyncSender<WorkerMsg>>>>,
    dirty_surfaces: Arc<DirtySurfaceIndex>,
    resident_rt_landings: Arc<AtomicU64>,
}

impl fmt::Debug for VkMaxwell3dLandHandle {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("VkMaxwell3dLandHandle")
            .field("dirty_surface_count", &self.dirty_surface_count())
            .finish_non_exhaustive()
    }
}

/// Callback type for committing landed dirty surface bytes `(image_id, phys_writes, still_current)`.
pub type ResidentLandCommitFn<'a> =
    dyn FnMut(u64, &[(u64, &[u8])], bool) -> Result<bool, GpuExecError> + 'a;

impl VkMaxwell3dLandHandle {
    /// Returns the current number of dirty resident surfaces on the GPU (lock-free atomic).
    #[must_use]
    pub fn dirty_surface_count(&self) -> u64 {
        self.dirty_surfaces.count()
    }

    /// Lands all dirty resident surfaces whose physical backing overlaps `phys_ranges`,
    /// committing guest writes via `commit(image_id, writes, still_current)`.
    pub fn land_overlapping_phys_ranges_with(
        &self,
        phys_ranges: &[(u64, u64)],
        commit: &mut ResidentLandCommitFn<'_>,
    ) -> Result<u64, GpuExecError> {
        if !self.dirty_surfaces.overlaps(phys_ranges) {
            return Ok(0);
        }
        self.land_filtered_with(Some(phys_ranges.to_vec()), commit)
    }

    /// Lands all dirty resident surfaces to guest RAM via `commit(image_id, writes, still_current)`.
    pub fn land_all_dirty_surfaces_with(
        &self,
        commit: &mut ResidentLandCommitFn<'_>,
    ) -> Result<u64, GpuExecError> {
        if self.dirty_surface_count() == 0 {
            return Ok(0);
        }
        self.land_filtered_with(None, commit)
    }

    /// Lands all dirty resident surfaces whose physical backing overlaps `ranges`.
    pub fn land_overlapping_phys_ranges(
        &self,
        ranges: &[(u64, u64)],
        bus: &mut dyn GpuMemoryBus,
    ) -> Result<u64, GpuExecError> {
        self.land_overlapping_phys_ranges_with(ranges, &mut |id, writes, still_current| {
            bus.land_gpu_image_producer_ranges(id, writes, still_current)
        })
    }

    /// Lands all dirty resident surfaces to guest RAM.
    pub fn land_all_dirty_surfaces(&self, bus: &mut dyn GpuMemoryBus) -> Result<u64, GpuExecError> {
        self.land_all_dirty_surfaces_with(&mut |id, writes, still_current| {
            bus.land_gpu_image_producer_ranges(id, writes, still_current)
        })
    }

    fn land_filtered_with(
        &self,
        phys_ranges: Option<Vec<(u64, u64)>>,
        commit: &mut ResidentLandCommitFn<'_>,
    ) -> Result<u64, GpuExecError> {
        let tx = {
            let guard = self
                .worker_tx
                .lock()
                .unwrap_or_else(PoisonError::into_inner);
            guard.clone()
        };
        let Some(tx) = tx else {
            return Ok(0);
        };
        let (reply_tx, reply_rx) = mpsc::sync_channel(1);
        if tx
            .send(WorkerMsg::ReadbackDirtySurfaces {
                phys_ranges,
                reply: reply_tx,
            })
            .is_err()
        {
            return Ok(0);
        }
        let readbacks = reply_rx
            .recv()
            .map_err(|_| GpuExecError::InvalidSurface("vk_worker_disconnected"))?
            .map_err(|e| vk_err_to_exec_err(&e))?;

        let mut landed = 0u64;
        for rb in readbacks {
            let guest_bytes = pack_dirty_surface_for_guest(&rb)?;
            let mut writes: Vec<(u64, &[u8])> = Vec::with_capacity(rb.key.phys_ranges.len());
            let mut offset = 0usize;
            for &(phys_start, range_len) in &rb.key.phys_ranges {
                if offset >= guest_bytes.len() {
                    break;
                }
                let take = usize::try_from(range_len)
                    .unwrap_or(usize::MAX)
                    .min(guest_bytes.len().saturating_sub(offset));
                if take > 0
                    && let Some(end) = offset.checked_add(take)
                    && let Some(slice) = guest_bytes.get(offset..end)
                {
                    writes.push((phys_start, slice));
                    offset = end;
                }
            }
            let (gen_tx, gen_rx) = mpsc::sync_channel(1);
            let still_current = if tx
                .send(WorkerMsg::CheckProducerGen {
                    image_id: rb.image_id,
                    reply: gen_tx,
                })
                .is_ok()
            {
                gen_rx.recv().ok().flatten() == Some(rb.producer_gen)
            } else {
                false
            };
            let committed = commit(rb.image_id, &writes, still_current)?;
            if committed && still_current {
                let (clean_tx, clean_rx) = mpsc::sync_channel(1);
                if tx
                    .send(WorkerMsg::MarkSurfaceClean {
                        image_id: rb.image_id,
                        expected_producer_gen: rb.producer_gen,
                        reply: clean_tx,
                    })
                    .is_ok()
                {
                    let _ = clean_rx.recv();
                }
                self.resident_rt_landings.fetch_add(1, Ordering::Relaxed);
                landed = landed.saturating_add(1);
            }
        }
        Ok(landed)
    }
}

fn pack_dirty_surface_for_guest(rb: &DirtySurfaceReadback) -> Result<Vec<u8>, GpuExecError> {
    match &rb.packing_meta {
        ResidentSurfacePackingMeta::Color { rt, .. } => {
            let (pixel_width, format) = rt_pixel_width_and_format(rt)?;
            let row_bytes = pixel_width
                .checked_mul(format.bytes_per_pixel())
                .ok_or(GpuExecError::InvalidSurface("maxwell3d_rt_size_overflow"))?;
            match rt.layout {
                Maxwell3dSurfaceLayout::Linear => {
                    let pitch_usize = usize::try_from(rt.width)
                        .map_err(|_| GpuExecError::InvalidSurface("maxwell3d_rt_size_overflow"))?;
                    let row_usize = usize::try_from(row_bytes)
                        .map_err(|_| GpuExecError::InvalidSurface("maxwell3d_rt_size_overflow"))?;
                    if pitch_usize == row_usize {
                        Ok(rb.color_or_depth_bytes.clone())
                    } else {
                        let total = pitch_usize
                            .checked_mul(usize::try_from(rt.height).unwrap_or(0))
                            .ok_or(GpuExecError::InvalidSurface("maxwell3d_rt_size_overflow"))?;
                        let mut out = vec![0u8; total];
                        for y in 0..usize::try_from(rt.height).unwrap_or(0) {
                            let src_off = y.saturating_mul(row_usize);
                            let dst_off = y.saturating_mul(pitch_usize);
                            if let (Some(src_end), Some(dst_end)) = (
                                src_off.checked_add(row_usize),
                                dst_off.checked_add(row_usize),
                            ) && let (Some(src), Some(dst)) = (
                                rb.color_or_depth_bytes.get(src_off..src_end),
                                out.get_mut(dst_off..dst_end),
                            ) {
                                dst.copy_from_slice(src);
                            }
                        }
                        Ok(out)
                    }
                }
                Maxwell3dSurfaceLayout::BlockLinear {
                    block_height_log2,
                    block_depth_log2,
                } => {
                    let footprint = block_linear_footprint_bytes(
                        row_bytes,
                        rt.height,
                        1,
                        block_height_log2,
                        block_depth_log2,
                    )?;
                    let foot_usize = usize::try_from(footprint.get())
                        .map_err(|_| GpuExecError::InvalidSurface("maxwell3d_rt_size_overflow"))?;
                    let mut swizzled = vec![0u8; foot_usize];
                    let rect = BlockLinearSubrect {
                        surface: BlockLinearSurfaceDesc {
                            width_bytes: row_bytes,
                            height: rt.height,
                            depth: 1,
                            block_height_log2,
                            block_depth_log2,
                        },
                        origin_x_bytes: 0,
                        origin_y: 0,
                        origin_z: 0,
                        extent_x_bytes: row_bytes,
                        num_lines: rt.height,
                        pitch_linear: row_bytes,
                        reverse_linear_rows: false,
                    };
                    swizzle_subrect(&mut swizzled, &rb.color_or_depth_bytes, rect)?;
                    Ok(swizzled)
                }
            }
        }
        ResidentSurfacePackingMeta::DepthStencil { zeta } => {
            let (zeta_fmt, row_bytes, total_usize) = validate_zeta_surface(zeta)?;
            let mut raw_zeta = vec![0u8; total_usize];
            pack_zeta_depth_stencil(
                zeta_fmt,
                &mut raw_zeta,
                Some(rb.color_or_depth_bytes.as_slice()),
                rb.stencil_bytes.as_deref(),
            )?;
            match zeta.layout {
                Maxwell3dSurfaceLayout::Linear => Ok(raw_zeta),
                Maxwell3dSurfaceLayout::BlockLinear {
                    block_height_log2,
                    block_depth_log2,
                } => {
                    let footprint = block_linear_footprint_bytes(
                        row_bytes,
                        zeta.height,
                        1,
                        block_height_log2,
                        block_depth_log2,
                    )?;
                    let foot_usize = usize::try_from(footprint.get()).map_err(|_| {
                        GpuExecError::InvalidSurface("maxwell3d_zeta_size_overflow")
                    })?;
                    let mut swizzled = vec![0u8; foot_usize];
                    let rect = BlockLinearSubrect {
                        surface: BlockLinearSurfaceDesc {
                            width_bytes: row_bytes,
                            height: zeta.height,
                            depth: 1,
                            block_height_log2,
                            block_depth_log2,
                        },
                        origin_x_bytes: 0,
                        origin_y: 0,
                        origin_z: 0,
                        extent_x_bytes: row_bytes,
                        num_lines: zeta.height,
                        pitch_linear: row_bytes,
                        reverse_linear_rows: false,
                    };
                    swizzle_subrect(&mut swizzled, &raw_zeta, rect)?;
                    Ok(swizzled)
                }
            }
        }
    }
}

impl fmt::Debug for VkMaxwell3dSink {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("VkMaxwell3dSink")
            .field("validation", &self.config.validation)
            .field("worker_spawned", &self.worker.is_some())
            .field(
                "worker_alive",
                &self
                    .worker
                    .as_ref()
                    .is_some_and(|w| w.alive.load(Ordering::Acquire)),
            )
            .field("d24_emulated_via_d32", &self.is_d24_emulated_via_d32())
            .field(
                "d24_emulated_via_d32_count",
                &self.d24_emulated_via_d32_count(),
            )
            .finish_non_exhaustive()
    }
}

const _: fn() = || {
    fn assert_send<T: Send>() {}
    assert_send::<VkMaxwell3dSink>();
};

impl VkMaxwell3dSink {
    /// Constructs a new [`VkMaxwell3dSink`] without opening Vulkan or spawning any OS thread.
    #[must_use]
    pub fn new(config: VkMaxwell3dSinkConfig) -> Self {
        let translate_config =
            TranslateConfig::from_policy_set(&config.policies, ShaderDeviceCaps::default());
        let residency_mode = config.residency_mode;
        Self {
            rdc_capture: None,
            config,
            #[cfg(test)]
            allow_d24_unorm_s8: true,
            translate_config,
            device_caps_synced: false,
            synced_device_caps: Arc::new(Mutex::new(None)),
            worker: None,
            pipelines_evicted: Arc::new(AtomicU64::new(0)),
            pipeline_cache_loaded: Arc::new(AtomicU64::new(0)),
            pipeline_cache_rebuilt: Arc::new(AtomicU64::new(0)),
            pipeline_cache_saved: Arc::new(AtomicU64::new(0)),
            pipeline_cache_save_errors: Arc::new(AtomicU64::new(0)),
            last_pipeline_cache_save_error: Arc::new(Mutex::new(None)),
            ssbo_conservative_dirty_bytes: Arc::new(AtomicU64::new(0)),
            oob_vertex_index_draws: Arc::new(AtomicU64::new(0)),
            ssbo_probed_bytes: 0,
            ssbo_alias_rejects: 0,
            ssbo_bind_range_cap_hits: 0,
            ssbo_cap_logs: Vec::new(),
            texture_cache: TextureDecodeCache::with_residency_mode(residency_mode),
            scratch_buffers: DrawScratchBuffers::default(),
            shader_translation_cache: HashMap::new(),
            shader_translation_fifo: VecDeque::new(),
            null_texture_bindings: Arc::new(AtomicU64::new(0)),
            zero_cbuf_bindings: Arc::new(AtomicU64::new(0)),
            d24_emulated_via_d32_count: Arc::new(AtomicU64::new(0)),
            d24_emulated_via_d32: Arc::new(AtomicBool::new(false)),
            dual_src_blend_supported: Arc::new(AtomicBool::new(false)),
            demote_supported: Arc::new(AtomicBool::new(false)),
            depth_fallback_logs: Arc::new(Mutex::new(Vec::new())),
            last_vk_error: None,
            shader_watchdog_reports: 0,
            last_shader_watchdog: None,
            failed_shader_dump_dir: None,
            failed_shader_dump_errors: 0,
            last_failed_shader_dump_error: None,
            work_seq: WorkSeq::new(0),
            worker_tx_shared: Arc::new(Mutex::new(None)),
            dirty_surfaces: Arc::new(DirtySurfaceIndex::default()),
            resident_rt_hits: Arc::new(AtomicU64::new(0)),
            resident_rt_misses: Arc::new(AtomicU64::new(0)),
            resident_rt_landings: Arc::new(AtomicU64::new(0)),
            resident_rt_as_tex_hits: Arc::new(AtomicU64::new(0)),
            resident_rt_feedback_copies: Arc::new(AtomicU64::new(0)),
            rt_verify_mismatches: Arc::new(AtomicU64::new(0)),
            rt_verify_skipped: Arc::new(AtomicU64::new(0)),
        }
    }

    /// Returns a cloneable [`VkMaxwell3dLandHandle`] for on-demand landing of dirty resident surfaces.
    #[must_use]
    pub fn land_handle(&self) -> VkMaxwell3dLandHandle {
        VkMaxwell3dLandHandle {
            worker_tx: Arc::clone(&self.worker_tx_shared),
            dirty_surfaces: Arc::clone(&self.dirty_surfaces),
            resident_rt_landings: Arc::clone(&self.resident_rt_landings),
        }
    }

    /// Returns cumulative resident RT/ZETA hits.
    #[must_use]
    pub fn resident_rt_hits(&self) -> u64 {
        self.resident_rt_hits.load(Ordering::Relaxed)
    }

    /// Returns cumulative resident RT/ZETA misses.
    #[must_use]
    pub fn resident_rt_misses(&self) -> u64 {
        self.resident_rt_misses.load(Ordering::Relaxed)
    }

    /// Returns cumulative resident RT/ZETA landings to guest RAM.
    #[must_use]
    pub fn resident_rt_landings(&self) -> u64 {
        self.resident_rt_landings.load(Ordering::Relaxed)
    }

    /// Returns cumulative resident RT-as-texture direct binding hits.
    #[must_use]
    pub fn resident_rt_as_tex_hits(&self) -> u64 {
        self.resident_rt_as_tex_hits.load(Ordering::Relaxed)
    }

    /// Returns cumulative resident RT feedback-loop GPU-to-GPU copies.
    #[must_use]
    pub fn resident_rt_feedback_copies(&self) -> u64 {
        self.resident_rt_feedback_copies.load(Ordering::Relaxed)
    }

    /// Returns cumulative `GpuResidencyMode::Verify` RT/ZETA mismatches.
    #[must_use]
    pub fn rt_verify_mismatches(&self) -> u64 {
        self.rt_verify_mismatches.load(Ordering::Relaxed)
    }

    /// Returns cumulative `GpuResidencyMode::Verify` draws skipped due to resident texture bindings (`[D4]`).
    #[must_use]
    pub fn rt_verify_skipped(&self) -> u64 {
        self.rt_verify_skipped.load(Ordering::Relaxed)
    }

    #[cfg(test)]
    pub(crate) fn new_with_d24_unorm_s8(config: VkMaxwell3dSinkConfig, allow_d24: bool) -> Self {
        let mut sink = Self::new(config);
        sink.allow_d24_unorm_s8 = allow_d24;
        sink
    }

    /// Returns `true` if the dedicated Vulkan owner thread has been lazily spawned.
    #[must_use]
    pub const fn has_spawned_worker(&self) -> bool {
        self.worker.is_some()
    }

    /// Returns the last [`VkBackendError`] message captured from the Vulkan owner thread, if any.
    #[must_use]
    pub fn last_vk_error(&self) -> Option<&str> {
        self.last_vk_error.as_deref()
    }

    /// Returns the cumulative count of shader translation watchdog alerts observed by this sink.
    #[must_use]
    pub const fn shader_watchdog_reports(&self) -> u64 {
        self.shader_watchdog_reports
    }

    /// Returns the most recent formatted shader translation watchdog alert, if any.
    #[must_use]
    pub fn last_shader_watchdog(&self) -> Option<&str> {
        self.last_shader_watchdog.as_deref()
    }

    /// Returns the cumulative count of compiled Vulkan graphics pipelines evicted by the session pool.
    #[must_use]
    pub fn pipelines_evicted(&self) -> u64 {
        self.pipelines_evicted.load(Ordering::Relaxed)
    }

    /// Returns the count of validated disk `VkPipelineCache` blobs loaded when opening sessions.
    #[must_use]
    pub fn pipeline_cache_loaded(&self) -> u64 {
        self.pipeline_cache_loaded.load(Ordering::Relaxed)
    }

    /// Returns the count of corrupted/mismatched disk `VkPipelineCache` files rejected and rebuilt clean.
    #[must_use]
    pub fn pipeline_cache_rebuilt(&self) -> u64 {
        self.pipeline_cache_rebuilt.load(Ordering::Relaxed)
    }

    /// Returns the count of `VkPipelineCache` blobs atomically saved to disk on teardown.
    #[must_use]
    pub fn pipeline_cache_saved(&self) -> u64 {
        self.pipeline_cache_saved.load(Ordering::Relaxed)
    }

    /// Returns the count of `VkPipelineCache` export/I/O errors encountered during teardown save.
    #[must_use]
    pub fn pipeline_cache_save_errors(&self) -> u64 {
        self.pipeline_cache_save_errors.load(Ordering::Relaxed)
    }

    /// Returns the most recent `VkPipelineCache` export/I/O save error, if any.
    #[must_use]
    pub fn last_pipeline_cache_save_error(&self) -> Option<String> {
        self.last_pipeline_cache_save_error
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .clone()
    }

    /// Shuts down the dedicated Vulkan worker thread cleanly, flushing any persisted
    /// `VkPipelineCache` to disk so teardown counters are immediately observable.
    pub fn shutdown_worker(&mut self) {
        *self
            .worker_tx_shared
            .lock()
            .unwrap_or_else(PoisonError::into_inner) = None;
        self.dirty_surfaces.publish(None);
        if let Some(mut worker) = self.worker.take() {
            let (reply_tx, reply_rx) = mpsc::sync_channel(1);
            if worker
                .tx
                .send(WorkerMsg::Shutdown { reply: reply_tx })
                .is_ok()
            {
                let _ = reply_rx.recv();
            }
            if let Some(handle) = worker.join.take() {
                let _ = handle.join();
            }
        }
    }

    /// Returns cumulative bytes conservatively marked dirty by `ReadWrite` SSBO readbacks (`#241`).
    #[must_use]
    pub fn ssbo_conservative_dirty_bytes(&self) -> u64 {
        self.ssbo_conservative_dirty_bytes.load(Ordering::Relaxed)
    }

    /// Cumulative draws with OOB vertex/index buffers tolerated via zero-padding / `robustBufferAccess`.
    #[must_use]
    pub fn oob_vertex_index_draws(&self) -> u64 {
        self.oob_vertex_index_draws.load(Ordering::Relaxed)
    }

    /// Cumulative null texture bindings recorded for OOB or zeroed TIC descriptors.
    #[must_use]
    pub fn null_texture_bindings(&self) -> u64 {
        self.null_texture_bindings.load(Ordering::Relaxed)
    }

    /// Cumulative zero-filled fallback constant buffer bindings in 3D draws.
    #[must_use]
    pub fn zero_cbuf_bindings(&self) -> u64 {
        self.zero_cbuf_bindings.load(Ordering::Relaxed)
    }

    /// Cumulative bytes probed from guest memory across raw-pointer SSBO fetches (`D-W22P1-1`).
    #[must_use]
    pub const fn ssbo_probed_bytes(&self) -> u64 {
        self.ssbo_probed_bytes
    }

    /// Cumulative GPU texture decode cache hits (`#280 [D6]`).
    #[must_use]
    pub const fn texture_cache_hits(&self) -> u64 {
        self.texture_cache.hits
    }

    /// Cumulative GPU texture decode cache misses (`#280 [D6]`).
    #[must_use]
    pub const fn texture_cache_misses(&self) -> u64 {
        self.texture_cache.misses
    }

    /// Cumulative count of resident RO textures promoted to `Volatile` after repeated CPU writes (`Lote 3B`).
    #[must_use]
    pub const fn volatile_promotions(&self) -> u64 {
        self.texture_cache.volatile_promotions
    }

    /// Cumulative O(1) epoch fast-path hits in the texture decode cache (`#375`).
    #[must_use]
    pub const fn epoch_fast_hits(&self) -> u64 {
        self.texture_cache.epoch_fast_hits
    }

    /// Cumulative page-epoch fallback hits in the texture decode cache (`#375`).
    #[must_use]
    pub const fn epoch_fallback_hits(&self) -> u64 {
        self.texture_cache.epoch_fallback_hits
    }

    /// Cumulative texture decode cache mismatches caught in `GpuResidencyMode::Verify` (`#375`).
    #[must_use]
    pub const fn texture_verify_mismatches(&self) -> u64 {
        self.texture_cache.verify_mismatches
    }

    /// Cumulative count of draw calls rejected due to overlapping writable SSBO aliases (`D-W22P1-6`).
    #[must_use]
    pub const fn ssbo_alias_rejects(&self) -> u64 {
        self.ssbo_alias_rejects
    }

    fn fetch_draw_ssbos_recorded(
        &mut self,
        vs_ssbos: &[SsboBinding],
        fs_ssbos: &[SsboBinding],
        cbufs: &[(ShaderStage, u32, Vec<u8>)],
        bus: &mut dyn GpuMemoryBus,
    ) -> Result<FetchedDrawSsbos, GpuExecError> {
        let align = self
            .translate_config
            .device_caps
            .effective_ssbo_offset_align();
        fetch_all_draw_ssbos_recorded(
            vs_ssbos,
            fs_ssbos,
            cbufs,
            align,
            bus,
            &mut self.ssbo_probed_bytes,
            &mut self.ssbo_alias_rejects,
        )
    }

    /// Number of times raw-pointer SSBO probing hit the 16 MiB [`MAX_SSBO_BIND_RANGE`] cap (`#249 [B1]`).
    #[must_use]
    pub const fn ssbo_bind_range_cap_hits(&self) -> u64 {
        self.ssbo_bind_range_cap_hits
    }

    /// Deduplicated diagnostic logs recorded when raw-pointer SSBO probing hits the 16 MiB cap.
    #[must_use]
    pub fn ssbo_cap_logs(&self) -> &[String] {
        &self.ssbo_cap_logs
    }

    /// Returns `true` if `VK_LAYER_KHRONOS_validation` is enabled for this sink.
    #[must_use]
    pub const fn validation_enabled(&self) -> bool {
        self.config.validation
    }

    /// Configures (or clears) the host directory where failed shader binaries are dumped.
    pub fn set_failed_shader_dump_dir(&mut self, dir: Option<std::path::PathBuf>) {
        self.failed_shader_dump_dir = dir;
    }

    /// Returns the cumulative count of host I/O errors while dumping failed shaders.
    #[must_use]
    pub const fn failed_shader_dump_errors(&self) -> u64 {
        self.failed_shader_dump_errors
    }

    /// Returns the most recent host I/O error encountered while dumping a failed shader, if any.
    #[must_use]
    pub fn last_failed_shader_dump_error(&self) -> Option<&str> {
        self.last_failed_shader_dump_error.as_deref()
    }

    fn dump_failed_shader(
        &self,
        bytecode: &[u8],
        err_tag: &'static str,
        err_msg: &str,
    ) -> Result<(), String> {
        let Some(dir) = &self.failed_shader_dump_dir else {
            return Ok(());
        };
        let stage = if err_tag.contains("vs") { "vs" } else { "fs" };
        let mut hash: u64 = 0xcbf2_9ce4_8422_2325;
        for &b in bytecode {
            hash ^= u64::from(b);
            hash = hash.wrapping_mul(0x0000_0100_0000_01b3);
        }
        let stem = format!("{stage}_{hash:016x}");
        std::fs::create_dir_all(dir).map_err(|err| {
            format!(
                "failed to create failed-shader dump dir `{}`: {err}",
                dir.display()
            )
        })?;
        let bin_path = dir.join(format!("{stem}.bin"));
        std::fs::write(&bin_path, bytecode).map_err(|err| {
            format!(
                "failed to write failed shader binary `{}`: {err}",
                bin_path.display()
            )
        })?;
        let err_path = dir.join(format!("{stem}.err.txt"));
        std::fs::write(
            &err_path,
            format!("stage={stage}\ntag={err_tag}\nerror={err_msg}\n"),
        )
        .map_err(|err| {
            format!(
                "failed to write failed shader error report `{}`: {err}",
                err_path.display()
            )
        })?;
        Ok(())
    }

    fn translate_stage_shader(
        &mut self,
        bytecode: &[u8],
        config: &TranslateConfig,
        err_tag: &'static str,
    ) -> Result<CachedStageTranslation, GpuExecError> {
        let cache_key = MaxwellHeader::parse(bytecode).ok().and_then(|header| {
            bytecode.get(MAXWELL_HEADER_BYTES..).map(|code| {
                ShaderCacheKey::compute_for_config(code, header.stage, &header.raw, config)
            })
        });
        if let Some(key) = cache_key
            && let Some(cached) = self.shader_translation_cache.get(&key)
            && cached.bytecode.as_ref() == bytecode
        {
            return Ok((
                Some(key),
                Arc::clone(&cached.result),
                Arc::clone(&cached.bytecode),
            ));
        }
        let res = translate_maxwell_to_spirv(bytecode, config).map_err(|err| {
            let err_msg = err.to_string();
            match self.dump_failed_shader(bytecode, err_tag, &err_msg) {
                Ok(()) => {
                    self.last_vk_error = Some(err_msg);
                }
                Err(dump_err) => {
                    self.failed_shader_dump_errors =
                        self.failed_shader_dump_errors.saturating_add(1);
                    self.last_vk_error = Some(format!(
                        "{err_msg} (failed shader dump I/O error: {dump_err})"
                    ));
                    self.last_failed_shader_dump_error = Some(dump_err);
                }
            }
            GpuExecError::InvalidSurface(err_tag)
        })?;
        for alert in &res.stats.watchdog_alerts {
            self.shader_watchdog_reports = self.shader_watchdog_reports.saturating_add(1);
            let h = alert.shader_hash.0;
            self.last_shader_watchdog = Some(format!(
                "pass={} elapsed_ms={} ir_nodes={} hash={:02x}{:02x}{:02x}{:02x}{:02x}{:02x}{:02x}{:02x}",
                alert.pass_name,
                alert.elapsed_ms,
                alert.ir_nodes,
                h[0],
                h[1],
                h[2],
                h[3],
                h[4],
                h[5],
                h[6],
                h[7],
            ));
        }
        let arc_res = Arc::new(res);
        let arc_bytecode: Arc<[u8]> = Arc::from(bytecode);
        if let Some(key) = cache_key {
            if !self.shader_translation_cache.contains_key(&key) {
                while self.shader_translation_cache.len() >= 4096 {
                    let Some(oldest) = self.shader_translation_fifo.pop_front() else {
                        break;
                    };
                    self.shader_translation_cache.remove(&oldest);
                }
                self.shader_translation_fifo.push_back(key);
            }
            self.shader_translation_cache.insert(
                key,
                CachedShaderTranslation {
                    bytecode: Arc::clone(&arc_bytecode),
                    result: Arc::clone(&arc_res),
                },
            );
        }
        Ok((cache_key, arc_res, arc_bytecode))
    }

    fn finish_worker_reply<T>(
        &mut self,
        reply: Result<Result<T, VkBackendError>, mpsc::RecvError>,
    ) -> Result<T, GpuExecError> {
        match reply {
            Ok(Ok(val)) => {
                self.last_vk_error = None;
                Ok(val)
            }
            Ok(Err(err)) => {
                self.last_vk_error = Some(err.to_string());
                Err(vk_err_to_exec_err(&err))
            }
            Err(_) => {
                self.last_vk_error = Some(String::from("vk_worker_disconnected"));
                Err(GpuExecError::InvalidSurface("vk_worker_disconnected"))
            }
        }
    }

    #[cfg(test)]
    fn worker_alive_flag(&self) -> Option<Arc<AtomicBool>> {
        self.worker.as_ref().map(|w| Arc::clone(&w.alive))
    }

    /// Number of times the active session recreated its depth-stencil attachment.
    #[must_use]
    pub fn depth_reconfigure_count(&self) -> u64 {
        self.worker
            .as_ref()
            .map_or(0, |w| w.depth_reconfigures.load(Ordering::Relaxed))
    }

    /// Number of times the active session created a `D24UnormS8Uint` depth attachment emulated
    /// via `VK_FORMAT_D32_SFLOAT_S8_UINT`.
    #[must_use]
    pub fn d24_emulated_via_d32_count(&self) -> u64 {
        self.d24_emulated_via_d32_count.load(Ordering::Relaxed)
    }

    /// Returns `true` when the active session's depth target currently emulates `D24UnormS8Uint`
    /// via `VK_FORMAT_D32_SFLOAT_S8_UINT`.
    #[must_use]
    pub fn is_d24_emulated_via_d32(&self) -> bool {
        self.d24_emulated_via_d32.load(Ordering::Relaxed)
    }

    /// Canonical single-line depth format fallback logs recorded by the session (deduplicated).
    #[must_use]
    pub fn depth_fallback_logs(&self) -> Vec<String> {
        self.depth_fallback_logs
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .clone()
    }

    /// Attaches the session's `RenderDoc` capture request (`capture_rdc`).
    pub fn set_rdc_capture(&mut self, capture: Option<Arc<RdcCapture>>) {
        self.rdc_capture = capture;
    }

    /// Opens or closes a requested capture before the next operation is sent to the owner thread.
    fn step_rdc_capture(&mut self) {
        if let Some(capture) = self.rdc_capture.as_ref()
            && let Some(step) = capture.step_due()
        {
            let msg = WorkerMsg::RdcCapture(Arc::clone(capture), step);
            // A dead worker is reported by the operation that follows.
            if let Ok(worker) = self.ensure_worker() {
                let _ = worker.send(msg);
            }
        }
    }

    fn ensure_worker(&mut self) -> Result<&SyncSender<WorkerMsg>, GpuExecError> {
        if self.worker.is_none() {
            let (tx, rx) = mpsc::sync_channel::<WorkerMsg>(1);
            let cfg = self.config.clone();
            #[cfg(test)]
            let allow_d24_unorm_s8 = self.allow_d24_unorm_s8;
            let alive = Arc::new(AtomicBool::new(true));
            let worker_alive = Arc::clone(&alive);
            let depth_reconfigures = Arc::new(AtomicU64::new(0));
            let worker_depth_reconfigures = Arc::clone(&depth_reconfigures);
            let worker_d24_emulated_count = Arc::clone(&self.d24_emulated_via_d32_count);
            let worker_d24_emulated = Arc::clone(&self.d24_emulated_via_d32);
            let worker_dual_src_blend = Arc::clone(&self.dual_src_blend_supported);
            let worker_demote = Arc::clone(&self.demote_supported);
            let worker_depth_fallback_logs = Arc::clone(&self.depth_fallback_logs);
            let worker_pipelines_evicted = Arc::clone(&self.pipelines_evicted);
            let worker_pcache_loaded = Arc::clone(&self.pipeline_cache_loaded);
            let worker_pcache_rebuilt = Arc::clone(&self.pipeline_cache_rebuilt);
            let worker_pcache_saved = Arc::clone(&self.pipeline_cache_saved);
            let worker_pcache_save_errors = Arc::clone(&self.pipeline_cache_save_errors);
            let worker_last_pcache_save_error = Arc::clone(&self.last_pipeline_cache_save_error);
            let worker_ssbo_dirty_bytes = Arc::clone(&self.ssbo_conservative_dirty_bytes);
            let worker_oob_draws = Arc::clone(&self.oob_vertex_index_draws);
            let worker_synced_caps = Arc::clone(&self.synced_device_caps);
            let worker_dirty_surfaces = Arc::clone(&self.dirty_surfaces);
            let join = thread::Builder::new()
                .name(String::from("viberden-vk-maxwell3d"))
                .spawn(move || {
                    let state = WorkerState {
                        recording: None,
                        config: cfg,
                        #[cfg(test)]
                        allow_d24_unorm_s8,
                        session: None,
                        depth_reconfigures: worker_depth_reconfigures,
                        d24_emulated_via_d32_count: worker_d24_emulated_count,
                        d24_emulated_via_d32: worker_d24_emulated,
                        dual_src_blend_supported: worker_dual_src_blend,
                        demote_supported: worker_demote,
                        depth_fallback_logs: worker_depth_fallback_logs,
                        pipelines_evicted: worker_pipelines_evicted,
                        pipeline_cache_loaded: worker_pcache_loaded,
                        pipeline_cache_rebuilt: worker_pcache_rebuilt,
                        pipeline_cache_saved: worker_pcache_saved,
                        pipeline_cache_save_errors: worker_pcache_save_errors,
                        last_pipeline_cache_save_error: worker_last_pcache_save_error,
                        ssbo_conservative_dirty_bytes: worker_ssbo_dirty_bytes,
                        oob_vertex_index_draws: worker_oob_draws,
                        synced_device_caps: worker_synced_caps,
                        dirty_surfaces: worker_dirty_surfaces,
                    };
                    state.run(&rx);
                    worker_alive.store(false, Ordering::Release);
                })
                .map_err(|_| GpuExecError::InvalidSurface("vk_worker_spawn_failed"))?;
            *self
                .worker_tx_shared
                .lock()
                .unwrap_or_else(PoisonError::into_inner) = Some(tx.clone());
            self.worker = Some(WorkerHandle {
                tx,
                alive,
                depth_reconfigures,
                join: Some(join),
            });
        }
        self.worker
            .as_ref()
            .map(|w| &w.tx)
            .ok_or(GpuExecError::InvalidSurface("vk_worker_unavailable"))
    }

    fn apply_device_caps(&mut self, caps: ShaderDeviceCaps) {
        self.translate_config.device_caps = caps;
        self.device_caps_synced = true;
    }

    fn try_pull_cached_device_caps(&mut self) {
        if self.device_caps_synced {
            return;
        }
        let cached = *self
            .synced_device_caps
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        if let Some(caps) = cached {
            self.apply_device_caps(caps);
        }
    }

    fn sync_device_caps(&mut self, target: &ActiveSessionKey) -> Result<(), GpuExecError> {
        self.try_pull_cached_device_caps();
        if self.device_caps_synced {
            return Ok(());
        }
        let (reply_tx, reply_rx) = mpsc::sync_channel(1);
        let send_res = self.ensure_worker()?.send(WorkerMsg::QueryDeviceCaps {
            target: target.clone(),
            reply: reply_tx,
        });
        if send_res.is_err() {
            self.last_vk_error = Some(String::from("vk_worker_disconnected"));
            return Err(GpuExecError::InvalidSurface("vk_worker_disconnected"));
        }
        let caps = self.finish_worker_reply(reply_rx.recv())?;
        self.apply_device_caps(caps);
        Ok(())
    }

    fn translate_stage_with_device_caps_sync<F>(
        &mut self,
        bytecode: &[u8],
        target_key: &ActiveSessionKey,
        err_tag: &'static str,
        build_cfg: F,
    ) -> Result<CachedStageTranslation, GpuExecError>
    where
        F: Fn(&TranslateConfig) -> TranslateConfig,
    {
        match self.translate_stage_shader(bytecode, &build_cfg(&self.translate_config), err_tag) {
            Ok(tr) => Ok(tr),
            Err(_)
                if !self.device_caps_synced
                    && self.last_vk_error.as_deref().is_some_and(|m| {
                        m.contains("shaderBufferFloat32AtomicAdd")
                            || m.contains("unsupported shader feature")
                    }) =>
            {
                self.sync_device_caps(target_key)?;
                self.translate_stage_shader(bytecode, &build_cfg(&self.translate_config), err_tag)
            }
            Err(err) => Err(err),
        }
    }

    fn translate_draw_shaders(
        &mut self,
        cmd: &Maxwell3dDrawSnapshot,
        ctx: &ValidatedDrawContext,
        vs_bytecode: &[u8],
        fs_bytecode: &[u8],
        alpha_test: Option<viberden_shader::AlphaTestConfig>,
        dual_source_blend: bool,
    ) -> Result<(CachedStageTranslation, CachedStageTranslation), GpuExecError> {
        let invert_point_coord_y = !cmd.point_sprite_origin_top;
        let y_negate = cmd.window_origin.mode == Maxwell3dWindowOriginMode::LowerLeft;
        self.try_pull_cached_device_caps();
        let target_key = ActiveSessionKey {
            width: ctx.pixel_width,
            height: ctx.height,
            formats: ctx.formats.clone(),
            depth_format: None,
            sample_count: Maxwell3dSampleCount::S1,
        };
        let vertex_input_types = build_vertex_input_types_from_attribs(&cmd.vertex_attribs);
        let demote = self.demote_supported.load(Ordering::Acquire);
        let dual_src = dual_source_blend && self.dual_src_blend_supported.load(Ordering::Acquire);
        let vs_tr = self.translate_stage_with_device_caps_sync(
            vs_bytecode,
            &target_key,
            "maxwell3d_vs_translate_failed",
            |base| {
                let mut c = *base;
                c.viewport_swizzle =
                    viberden_shader::ViewportSwizzle::from_maxwell_raw(cmd.viewport_swizzle_raw);
                c.convert_depth_mode_minus_one_to_one = cmd.depth_mode_minus_one_to_one;
                c.y_negate = y_negate;
                c.user_clip_enable = cmd.user_clip_enable;
                c.vertex_input_types = vertex_input_types;
                c
            },
        )?;
        let fs_tr = self.translate_stage_with_device_caps_sync(
            fs_bytecode,
            &target_key,
            "maxwell3d_fs_translate_failed",
            |base| {
                let mut c = translate_config_for_rts(base, &ctx.formats);
                c.invert_point_coord_y = invert_point_coord_y;
                c.y_negate = y_negate;
                c.alpha_test = alpha_test;
                c.mandated_early_z = cmd.mandated_early_z;
                c.user_clip_enable = cmd.user_clip_enable;
                c.dual_source_blend = dual_src;
                c.demote_to_helper_invocation = demote;
                c
            },
        )?;
        if (!vs_tr.1.resources.ssbos.is_empty() || !fs_tr.1.resources.ssbos.is_empty())
            && !self.device_caps_synced
        {
            self.sync_device_caps(&target_key)?;
        }
        Ok((vs_tr, fs_tr))
    }

    fn send_clear(
        &mut self,
        target: ActiveSessionKey,
        clear_color: Maxwell3dClearColor,
        initial_rt_pixels: Option<Vec<u8>>,
        clear_rect: Option<Maxwell3dScissor>,
    ) -> Result<Vec<u8>, GpuExecError> {
        let (reply_tx, reply_rx) = mpsc::sync_channel(1);
        let send_res = self.ensure_worker()?.send(WorkerMsg::Clear {
            target,
            clear_color,
            initial_rt_pixels,
            clear_rect,
            reply: reply_tx,
        });
        if send_res.is_err() {
            self.last_vk_error = Some(String::from("vk_worker_disconnected"));
            return Err(GpuExecError::InvalidSurface("vk_worker_disconnected"));
        }
        self.finish_worker_reply(reply_rx.recv())
    }

    /// Explicitly shuts down the dedicated Vulkan owner thread (if spawned) and returns its final
    /// [`ValidationReport`].
    pub fn finish(mut self) -> Result<ValidationReport, VkBackendError> {
        *self
            .worker_tx_shared
            .lock()
            .unwrap_or_else(PoisonError::into_inner) = None;
        self.dirty_surfaces.publish(None);
        let Some(mut worker) = self.worker.take() else {
            return Ok(ValidationReport::default());
        };
        let (reply_tx, reply_rx) = mpsc::sync_channel(1);
        let send_res = worker.tx.send(WorkerMsg::Shutdown { reply: reply_tx });
        let report = if send_res.is_ok() {
            reply_rx.recv().unwrap_or_else(|_| {
                Err(VkBackendError::ReadbackError(String::from(
                    "vk_worker_disconnected",
                )))
            })
        } else {
            Err(VkBackendError::ReadbackError(String::from(
                "vk_worker_disconnected",
            )))
        };
        if let Some(handle) = worker.join.take() {
            let _ = handle.join();
        }
        report
    }
}

impl Drop for VkMaxwell3dSink {
    fn drop(&mut self) {
        self.shutdown_worker();
    }
}

fn vk_err_to_exec_err(err: &VkBackendError) -> GpuExecError {
    match err {
        VkBackendError::UnsupportedPacket(_) | VkBackendError::UnsupportedSwapchainFormat(_) => {
            GpuExecError::UnsupportedOp {
                op: "maxwell3d_vk_unsupported",
            }
        }
        VkBackendError::UnsupportedDeviceFeature("maxwell3d_depth_d32_format_unsupported") => {
            GpuExecError::UnsupportedOp {
                op: "maxwell3d_zeta_d32_unsupported_on_device",
            }
        }
        VkBackendError::UnsupportedDeviceFeature("maxwell3d_depth_d24_format_unsupported") => {
            GpuExecError::UnsupportedOp {
                op: "maxwell3d_zeta_d24_unsupported_on_device",
            }
        }
        VkBackendError::UnsupportedDeviceFeature(
            "maxwell3d_depth_bias_unsupported_on_emulated_d24",
        ) => GpuExecError::UnsupportedOp {
            op: "maxwell3d_depth_bias_unsupported_on_emulated_d24",
        },
        VkBackendError::UnsupportedDeviceFeature(_) => GpuExecError::UnsupportedOp {
            op: "maxwell3d_vk_unsupported",
        },
        _ => GpuExecError::InvalidSurface("maxwell3d_vk_backend_error"),
    }
}

#[cfg(test)]
fn fetch_stage_cbufs(
    stage: ShaderStage,
    bindings: &[CbufBinding],
    dynamic_cbuf_mask: u32,
    stage_cbufs: &[Option<Maxwell3dConstBufferBinding>],
    bus: &mut dyn GpuMemoryBus,
    out: &mut Vec<(ShaderStage, u32, Vec<u8>)>,
) -> Result<(), GpuExecError> {
    fetch_stage_cbufs_with_counter(
        stage,
        bindings,
        dynamic_cbuf_mask,
        stage_cbufs,
        bus,
        out,
        None,
    )
}

fn fetch_stage_cbufs_with_counter(
    stage: ShaderStage,
    bindings: &[CbufBinding],
    dynamic_cbuf_mask: u32,
    stage_cbufs: &[Option<Maxwell3dConstBufferBinding>],
    bus: &mut dyn GpuMemoryBus,
    out: &mut Vec<(ShaderStage, u32, Vec<u8>)>,
    zero_cbuf_counter: Option<&AtomicU64>,
) -> Result<(), GpuExecError> {
    for cbuf in bindings {
        let min_bytes = u64::from(cbuf.max_byte_offset / 16)
            .saturating_add(1)
            .saturating_mul(16)
            .max(16);
        let bound = usize::try_from(cbuf.binding)
            .ok()
            .and_then(|idx| stage_cbufs.get(idx).copied().flatten())
            .filter(|b| b.address.get() != 0 && b.size > 0);
        let Some(bound) = bound else {
            if let Some(c) = zero_cbuf_counter {
                c.fetch_add(1, Ordering::Relaxed);
            }
            let len_usize =
                usize::try_from(min_bytes).map_err(|_| GpuExecError::LimitExceeded {
                    field: "max_surface_bytes",
                    actual: usize::MAX,
                    limit: DEFAULT_MAX_SURFACE_BYTES,
                })?;
            check_surface_limit(len_usize)?;
            out.push((stage, cbuf.binding, vec![0u8; len_usize]));
            continue;
        };
        let is_dynamic = 1u32
            .checked_shl(cbuf.binding)
            .is_some_and(|bit| (dynamic_cbuf_mask & bit) != 0);
        let (read_bytes, buf_bytes) = if is_dynamic {
            let read_len = u64::from(bound.size).min(65536);
            (read_len, read_len.max(min_bytes))
        } else {
            (min_bytes.min(u64::from(bound.size)), min_bytes)
        };
        let len_usize = usize::try_from(buf_bytes).map_err(|_| GpuExecError::LimitExceeded {
            field: "max_surface_bytes",
            actual: usize::MAX,
            limit: DEFAULT_MAX_SURFACE_BYTES,
        })?;
        let read_usize = usize::try_from(read_bytes).map_err(|_| GpuExecError::LimitExceeded {
            field: "max_surface_bytes",
            actual: usize::MAX,
            limit: DEFAULT_MAX_SURFACE_BYTES,
        })?;
        check_surface_limit(len_usize)?;
        let mut data = vec![0u8; len_usize];
        if read_usize > 0
            && let Some(dst) = data.get_mut(..read_usize)
        {
            bus.read_gpu(bound.address, dst)?;
        }
        out.push((stage, cbuf.binding, data));
    }
    Ok(())
}

pub(crate) const SSBO_BIND_RANGE_CAP_LOG: &str =
    "[VkSsboCap] range_clamped_to=16777216 reason=max_ssbo_bind_range_exceeded";

fn record_ssbo_bind_range_cap_hit(cap_hit: bool, count: &mut u64, logs: &mut Vec<String>) {
    if cap_hit {
        *count = count.saturating_add(1);
        if !logs.iter().any(|l| l == SSBO_BIND_RANGE_CAP_LOG) {
            logs.push(String::from(SSBO_BIND_RANGE_CAP_LOG));
        }
    }
}

/// Probes the contiguous mapped guest VA region starting at `aligned_base` (at least `min_bytes`,
/// clamped to [`MAX_SSBO_BIND_RANGE`]), failing closed if `aligned_base` is null/unmapped or if
/// `min_bytes` exceeds [`MAX_SSBO_BIND_RANGE`]. Returns `(bytes, cap_hit)` where `cap_hit` is true
/// when mapped guest memory continues past the 16 MiB cap (`#249 [B1]`).
fn probe_contiguous_mapped_ssbo(
    aligned_base: u64,
    min_bytes: u64,
    bus: &mut dyn GpuMemoryBus,
) -> Result<(Vec<u8>, bool), GpuExecError> {
    if min_bytes > MAX_SSBO_BIND_RANGE {
        return Err(GpuExecError::UnsupportedOp {
            op: "maxwell3d_ssbo_exceeds_16mib_cap",
        });
    }
    if aligned_base == 0 || min_bytes == 0 {
        return Err(GpuExecError::UnmappedGpuVa {
            gpu_va: GpuVAddr::new(aligned_base),
            len: ByteLen::new(min_bytes.max(4)),
        });
    }
    let min_aligned = (min_bytes.saturating_add(3)) & !3;
    let min_usize = usize::try_from(min_aligned)
        .map_err(|_| GpuExecError::InvalidSurface("maxwell3d_ssbo_size_overflow"))?;
    let mut initial = vec![0u8; min_usize];
    bus.read_gpu(GpuVAddr::new(aligned_base), &mut initial)?;

    // Expand exponentially to discover the contiguous mapped region (4-byte granularity).
    let mut lo = min_aligned;
    let mut step = 4096u64.max(min_aligned);
    let mut hi_unmapped: Option<u64> = None;
    let mut probe = [0u8; 4];
    while lo < MAX_SSBO_BIND_RANGE {
        let candidate = lo.saturating_add(step).min(MAX_SSBO_BIND_RANGE) & !3;
        if candidate <= lo {
            break;
        }
        let Some(check_va) = aligned_base.checked_add(candidate.saturating_sub(4)) else {
            hi_unmapped = Some(candidate);
            break;
        };
        if bus.read_gpu(GpuVAddr::new(check_va), &mut probe).is_ok() {
            // Confirm full contiguous span before advancing `lo`.
            let span_len = usize::try_from(candidate.saturating_sub(lo)).unwrap_or(0);
            let mut span = vec![0u8; span_len];
            if aligned_base
                .checked_add(lo)
                .is_some_and(|va| bus.read_gpu(GpuVAddr::new(va), &mut span).is_ok())
            {
                lo = candidate;
                step = step.saturating_mul(2);
                continue;
            }
        }
        hi_unmapped = Some(candidate);
        break;
    }

    if let Some(mut hi) = hi_unmapped {
        while hi.saturating_sub(lo) > 4 {
            let mid = lo.saturating_add(hi.saturating_sub(lo) >> 1) & !3;
            if mid <= lo {
                break;
            }
            let span_len = usize::try_from(mid.saturating_sub(lo)).unwrap_or(0);
            let mut span = vec![0u8; span_len];
            if aligned_base
                .checked_add(lo)
                .is_some_and(|va| bus.read_gpu(GpuVAddr::new(va), &mut span).is_ok())
            {
                lo = mid;
            } else {
                hi = mid;
            }
        }
    }

    let cap_hit = lo == MAX_SSBO_BIND_RANGE
        && aligned_base
            .checked_add(MAX_SSBO_BIND_RANGE)
            .is_some_and(|beyond| bus.read_gpu(GpuVAddr::new(beyond), &mut probe).is_ok());

    if lo == min_aligned {
        return Ok((initial, cap_hit));
    }
    let total_usize = usize::try_from(lo)
        .map_err(|_| GpuExecError::InvalidSurface("maxwell3d_ssbo_size_overflow"))?;
    let mut full = vec![0u8; total_usize];
    bus.read_gpu(GpuVAddr::new(aligned_base), &mut full)?;
    Ok((full, cap_hit))
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct SsboWritebackEntry {
    pub(crate) binding: u32,
    pub(crate) guest_va: GpuVAddr,
    pub(crate) sub_offset: usize,
    pub(crate) upload_logical: Vec<u8>,
}

#[derive(Default)]
pub(crate) struct StageSsboAcc {
    pub(crate) slices: Vec<(ShaderStage, u32, Vec<u8>)>,
    pub(crate) writebacks: Vec<SsboWritebackEntry>,
    pub(crate) ranges: Vec<(viberden_gpu_core::GpuVAddrRange, bool)>,
    pub(crate) any_cap_hit: bool,
    pub(crate) probed_bytes: u64,
}

pub(crate) fn fetch_stage_ssbos(
    stage: ShaderStage,
    ssbos: &[SsboBinding],
    cbufs: &[(ShaderStage, u32, Vec<u8>)],
    effective_align: u32,
    bus: &mut dyn GpuMemoryBus,
    acc: &mut StageSsboAcc,
) -> Result<(), GpuExecError> {
    let align_u64 = u64::from(effective_align.max(16));
    let align_mask = align_u64.saturating_sub(1);
    for ssbo in ssbos {
        let cbuf_bytes = cbufs
            .iter()
            .find(|(st, slot, _)| *st == stage && *slot == ssbo.cbuf_binding)
            .map(|(_, _, data)| data.as_slice())
            .ok_or(GpuExecError::InvalidSurface("maxwell3d_missing_ssbo_cbuf"))?;
        let off = usize::try_from(ssbo.cbuf_byte_offset)
            .map_err(|_| GpuExecError::InvalidSurface("maxwell3d_ssbo_cbuf_oob"))?;
        let end = off
            .checked_add(8)
            .ok_or(GpuExecError::InvalidSurface("maxwell3d_ssbo_cbuf_oob"))?;
        let addr_slice = cbuf_bytes
            .get(off..end)
            .ok_or(GpuExecError::InvalidSurface("maxwell3d_ssbo_cbuf_oob"))?;
        let mut addr_le = [0u8; 8];
        addr_le.copy_from_slice(addr_slice);
        let guest_va = u64::from_le_bytes(addr_le);
        let aligned_base = guest_va & !align_mask;
        let sub_offset = guest_va & align_mask;
        let min_bytes = u64::from(ssbo.min_byte_range)
            .checked_add(sub_offset)
            .ok_or(GpuExecError::InvalidSurface("maxwell3d_ssbo_size_overflow"))?
            .max(4);
        let (bytes, cap_hit) = probe_contiguous_mapped_ssbo(aligned_base, min_bytes, bus)?;
        acc.any_cap_hit |= cap_hit;
        let phys_len = u64::try_from(bytes.len())
            .map_err(|_| GpuExecError::InvalidSurface("maxwell3d_ssbo_size_overflow"))?;
        acc.probed_bytes = acc.probed_bytes.saturating_add(phys_len);
        let phys_range = viberden_gpu_core::GpuVAddrRange::new(
            GpuVAddr::new(aligned_base),
            ByteLen::new(phys_len),
        )
        .map_err(|_| GpuExecError::InvalidSurface("maxwell3d_ssbo_size_overflow"))?;
        acc.ranges.push((phys_range, ssbo.writable));
        if ssbo.writable {
            let sub_usize = usize::try_from(sub_offset)
                .map_err(|_| GpuExecError::InvalidSurface("maxwell3d_ssbo_size_overflow"))?;
            let upload_logical = bytes
                .get(sub_usize..)
                .ok_or(GpuExecError::InvalidSurface("maxwell3d_ssbo_size_overflow"))?
                .to_vec();
            acc.writebacks.push(SsboWritebackEntry {
                binding: ssbo.binding,
                guest_va: GpuVAddr::new(guest_va),
                sub_offset: sub_usize,
                upload_logical,
            });
        }
        acc.slices.push((stage, ssbo.binding, bytes));
    }
    Ok(())
}

/// Conservative pre-draw SSBO alias check (`docs/architecture.md:1322-1324`, `#285 [B1]`):
/// rejects any physically overlapping pair where at least one binding is writable (`RW+RW` or
/// `RW+RO`, whether same GPU VA or distinct GPU VAs aliasing the same physical backing) fail-closed
/// before the draw so independent per-binding snapshots can never tear atomic/writeback state.
pub(crate) fn reject_overlapping_writable_ssbos(
    mut ranges: &[(viberden_gpu_core::GpuVAddrRange, bool)],
    bus: &dyn GpuMemoryBus,
) -> Result<(), GpuExecError> {
    while let Some((&(range_i, writable_i), rest)) = ranges.split_first() {
        for &(range_j, writable_j) in rest {
            if (writable_i || writable_j) && gpu_ranges_alias(range_i, range_j, bus)? {
                return Err(GpuExecError::UnsupportedOp {
                    op: "maxwell3d_ssbo_overlapping_writable_alias",
                });
            }
        }
        ranges = rest;
    }
    Ok(())
}

/// Streams contiguous changed byte spans `[start..end)` between `before` and `after` without
/// allocating an intermediate `Vec<Range<usize>>` (`#261 [D]`).
pub(crate) fn for_each_changed_byte_span(
    before: &[u8],
    after: &[u8],
    mut f: impl FnMut(std::ops::Range<usize>) -> Result<(), GpuExecError>,
) -> Result<(), GpuExecError> {
    if before.len() != after.len() {
        return Err(GpuExecError::InvalidSurface("maxwell3d_ssbo_writeback_oob"));
    }
    let mut cur_start: Option<usize> = None;
    for (idx, (&b, &a)) in before.iter().zip(after.iter()).enumerate() {
        if b != a {
            if cur_start.is_none() {
                cur_start = Some(idx);
            }
        } else if let Some(start) = cur_start.take() {
            f(start..idx)?;
        }
    }
    if let Some(start) = cur_start {
        f(start..before.len())?;
    }
    Ok(())
}

#[cfg(test)]
fn diff_changed_byte_spans(
    before: &[u8],
    after: &[u8],
) -> Result<Vec<std::ops::Range<usize>>, GpuExecError> {
    let mut spans = Vec::new();
    for_each_changed_byte_span(before, after, |span| {
        spans.push(span);
        Ok(())
    })?;
    Ok(spans)
}

fn merge_depth_fallback_logs(dst: &mut Vec<String>, src: &[String]) {
    for log in src {
        if !dst.iter().any(|existing| existing == log) {
            dst.push(log.clone());
        }
    }
}

pub(crate) fn record_ssbo_alias_reject<T>(
    res: Result<T, GpuExecError>,
    rejects: &mut u64,
) -> Result<T, GpuExecError> {
    if matches!(
        res,
        Err(GpuExecError::UnsupportedOp {
            op: "maxwell3d_ssbo_overlapping_writable_alias"
        })
    ) {
        *rejects = rejects.saturating_add(1);
    }
    res
}

#[derive(Debug, PartialEq)]
struct FetchedDrawSsbos {
    slices: Vec<(ShaderStage, u32, Vec<u8>)>,
    shared_groups: Vec<OwnedSharedSsboGroup>,
    writebacks: Vec<SsboWritebackEntry>,
    ranges: Vec<(viberden_gpu_core::GpuVAddrRange, bool)>,
    any_cap_hit: bool,
    #[cfg(test)]
    probed_bytes: u64,
}

fn validate_coalesced_ssbo_span(span_len: u64) -> Result<usize, GpuExecError> {
    if span_len > MAX_SSBO_BIND_RANGE {
        return Err(GpuExecError::UnsupportedOp {
            op: "maxwell3d_ssbo_overlapping_writable_alias",
        });
    }
    usize::try_from(span_len)
        .map_err(|_| GpuExecError::InvalidSurface("maxwell3d_ssbo_size_overflow"))
}

/// Coalesces intra-class VA-overlapping SSBO intervals (where at least one member is writable)
/// into shared-backing groups backed by a single `vk::Buffer` (`#286(a)`). Distinct GPU VAs that
/// alias the same physical page are NOT merged here and remain rejected fail-closed by
/// `reject_overlapping_writable_ssbos`.
fn coalesce_overlapping_va_ssbos(
    acc: StageSsboAcc,
    bus: &mut dyn GpuMemoryBus,
) -> Result<FetchedDrawSsbos, GpuExecError> {
    let n = acc.slices.len();
    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by_key(|&i| acc.ranges.get(i).map_or(0, |(r, _)| r.gpu_va().get()));
    let mut clusters: Vec<(u64, u64, bool, Vec<usize>)> = Vec::new();
    for idx in order {
        let Some(&(range, writable)) = acc.ranges.get(idx) else {
            continue;
        };
        let start = range.gpu_va().get();
        let end = start.saturating_add(range.len().get());
        if let Some(last) = clusters.last_mut()
            && start < last.1
        {
            last.1 = last.1.max(end);
            last.2 |= writable;
            last.3.push(idx);
        } else {
            clusters.push((start, end, writable, vec![idx]));
        }
    }
    let mut wb_by_binding: BTreeMap<u32, SsboWritebackEntry> = acc
        .writebacks
        .into_iter()
        .map(|wb| (wb.binding, wb))
        .collect();
    let mut slices_opt: Vec<Option<(ShaderStage, u32, Vec<u8>)>> =
        acc.slices.into_iter().map(Some).collect();
    let mut out_slices = Vec::new();
    let mut shared_groups = Vec::new();
    let mut out_writebacks = Vec::new();
    let mut out_ranges = Vec::new();

    for (start, end, any_writable, members_idx) in clusters {
        if members_idx.len() >= 2 && any_writable {
            let span_len = end.saturating_sub(start);
            let span_usize = validate_coalesced_ssbo_span(span_len)?;
            let mut group_bytes = vec![0u8; span_usize];
            bus.read_gpu(GpuVAddr::new(start), &mut group_bytes)?;
            let mut group_members = Vec::with_capacity(members_idx.len());
            let mut readback_binding = None;
            let mut min_logical_va: Option<u64> = None;
            for idx in members_idx {
                let Some(&(range, writable)) = acc.ranges.get(idx) else {
                    continue;
                };
                if let Some((stage, binding, _)) = slices_opt.get_mut(idx).and_then(Option::take) {
                    let offset = range.gpu_va().get().saturating_sub(start);
                    group_members.push((stage, binding, offset, range.len().get()));
                    if writable && readback_binding.is_none() {
                        readback_binding = Some(binding);
                    }
                    if let Some(wb) = wb_by_binding.remove(&binding) {
                        let va = wb.guest_va.get();
                        min_logical_va = Some(min_logical_va.map_or(va, |m| m.min(va)));
                    }
                }
            }
            let rb_binding = readback_binding
                .ok_or(GpuExecError::InvalidSurface("maxwell3d_ssbo_size_overflow"))?;
            let wb_va = min_logical_va.unwrap_or(start).max(start);
            let wb_sub_offset = usize::try_from(wb_va.saturating_sub(start))
                .map_err(|_| GpuExecError::InvalidSurface("maxwell3d_ssbo_size_overflow"))?;
            let upload_logical = group_bytes
                .get(wb_sub_offset..)
                .ok_or(GpuExecError::InvalidSurface("maxwell3d_ssbo_size_overflow"))?
                .to_vec();
            let group_range =
                viberden_gpu_core::GpuVAddrRange::new(GpuVAddr::new(start), ByteLen::new(span_len))
                    .map_err(|_| GpuExecError::InvalidSurface("maxwell3d_ssbo_size_overflow"))?;
            out_ranges.push((group_range, true));
            out_writebacks.push(SsboWritebackEntry {
                binding: rb_binding,
                guest_va: GpuVAddr::new(wb_va),
                sub_offset: wb_sub_offset,
                upload_logical,
            });
            shared_groups.push(OwnedSharedSsboGroup {
                readback_binding: rb_binding,
                writable: true,
                bytes: group_bytes,
                members: group_members,
            });
        } else {
            for idx in members_idx {
                if let Some(&(range, writable)) = acc.ranges.get(idx) {
                    out_ranges.push((range, writable));
                    if let Some(slice) = slices_opt.get_mut(idx).and_then(Option::take) {
                        if writable && let Some(wb) = wb_by_binding.remove(&slice.1) {
                            out_writebacks.push(wb);
                        }
                        out_slices.push(slice);
                    }
                }
            }
        }
    }
    Ok(FetchedDrawSsbos {
        slices: out_slices,
        shared_groups,
        writebacks: out_writebacks,
        ranges: out_ranges,
        any_cap_hit: acc.any_cap_hit,
        #[cfg(test)]
        probed_bytes: acc.probed_bytes,
    })
}

fn fetch_all_draw_ssbos_recorded(
    vs_ssbos: &[SsboBinding],
    fs_ssbos: &[SsboBinding],
    cbufs: &[(ShaderStage, u32, Vec<u8>)],
    effective_align: u32,
    bus: &mut dyn GpuMemoryBus,
    probed_bytes: &mut u64,
    alias_rejects: &mut u64,
) -> Result<FetchedDrawSsbos, GpuExecError> {
    let mut acc = StageSsboAcc::default();
    let fetch_res = fetch_stage_ssbos(
        ShaderStage::Vertex,
        vs_ssbos,
        cbufs,
        effective_align,
        bus,
        &mut acc,
    )
    .and_then(|()| {
        fetch_stage_ssbos(
            ShaderStage::Fragment,
            fs_ssbos,
            cbufs,
            effective_align,
            bus,
            &mut acc,
        )
    });
    // #286 [D2]: Always account for bytes already probed from guest memory, even if a later
    // binding fails or the draw is subsequently rejected for overlapping writable SSBO aliases.
    *probed_bytes = probed_bytes.saturating_add(acc.probed_bytes);
    fetch_res?;
    let coalesced =
        record_ssbo_alias_reject(coalesce_overlapping_va_ssbos(acc, bus), alias_rejects)?;
    record_ssbo_alias_reject(
        reject_overlapping_writable_ssbos(&coalesced.ranges, bus),
        alias_rejects,
    )?;
    Ok(coalesced)
}

#[cfg(test)]
type LegacyFetchedDrawSsbos = (
    Vec<(ShaderStage, u32, Vec<u8>)>,
    Vec<SsboWritebackEntry>,
    bool,
    u64,
);

#[cfg(test)]
fn fetch_all_draw_ssbos(
    vs_ssbos: &[SsboBinding],
    fs_ssbos: &[SsboBinding],
    cbufs: &[(ShaderStage, u32, Vec<u8>)],
    effective_align: u32,
    bus: &mut dyn GpuMemoryBus,
) -> Result<LegacyFetchedDrawSsbos, GpuExecError> {
    let mut probed = 0u64;
    let mut rejects = 0u64;
    let res = fetch_all_draw_ssbos_recorded(
        vs_ssbos,
        fs_ssbos,
        cbufs,
        effective_align,
        bus,
        &mut probed,
        &mut rejects,
    )?;
    Ok((
        res.slices,
        res.writebacks,
        res.any_cap_hit,
        res.probed_bytes,
    ))
}

fn read_bounded_gpu_buffer(
    gpu_va: GpuVAddr,
    len_bytes: u64,
    bus: &mut dyn GpuMemoryBus,
) -> Result<Vec<u8>, GpuExecError> {
    let len_usize = usize::try_from(len_bytes)
        .map_err(|_| GpuExecError::InvalidSurface("maxwell3d_buffer_size_overflow"))?;
    check_surface_limit(len_usize)?;
    let mut buf = vec![0u8; len_usize];
    bus.read_gpu(gpu_va, &mut buf)?;
    Ok(buf)
}

fn backing_ranges_overlap(a: &[(u64, u64)], b: &[(u64, u64)]) -> Result<bool, GpuExecError> {
    let mut left: Vec<(u64, u64)> = Vec::with_capacity(a.len());
    for &(start, len) in a {
        if len == 0 {
            return Err(GpuExecError::InvalidSurface(
                "maxwell3d_invalid_backing_range",
            ));
        }
        let end = start.checked_add(len).ok_or(GpuExecError::InvalidSurface(
            "maxwell3d_invalid_backing_range",
        ))?;
        left.push((start, end));
    }
    let mut right: Vec<(u64, u64)> = Vec::with_capacity(b.len());
    for &(start, len) in b {
        if len == 0 {
            return Err(GpuExecError::InvalidSurface(
                "maxwell3d_invalid_backing_range",
            ));
        }
        let end = start.checked_add(len).ok_or(GpuExecError::InvalidSurface(
            "maxwell3d_invalid_backing_range",
        ))?;
        right.push((start, end));
    }
    left.sort_unstable();
    right.sort_unstable();
    let mut i = 0usize;
    let mut j = 0usize;
    while let (Some(&(a_start, a_end)), Some(&(b_start, b_end))) = (left.get(i), right.get(j)) {
        if a_start < b_end && b_start < a_end {
            return Ok(true);
        }
        if a_end <= b_start {
            i = i.saturating_add(1);
        } else {
            j = j.saturating_add(1);
        }
    }
    Ok(false)
}

pub(crate) fn gpu_ranges_alias(
    a: viberden_gpu_core::GpuVAddrRange,
    b: viberden_gpu_core::GpuVAddrRange,
    bus: &dyn GpuMemoryBus,
) -> Result<bool, GpuExecError> {
    let mut a_ranges = Vec::new();
    let mut b_ranges = Vec::new();
    bus.resolve_backing_ranges(a.gpu_va(), a.len().get(), &mut a_ranges)?;
    bus.resolve_backing_ranges(b.gpu_va(), b.len().get(), &mut b_ranges)?;
    backing_ranges_overlap(&a_ranges, &b_ranges)
}

fn validate_zeta_capabilities(
    format: u32,
    need_depth: bool,
    need_stencil: bool,
) -> Result<MaxwellZetaFormat, GpuExecError> {
    let fmt = decode_supported_zeta_format(format)?;
    if need_depth && !fmt.has_depth() {
        return Err(GpuExecError::UnsupportedOp {
            op: "maxwell3d_zeta_no_depth",
        });
    }
    if need_stencil && !fmt.has_stencil() {
        return Err(GpuExecError::UnsupportedOp {
            op: "maxwell3d_zeta_no_stencil",
        });
    }
    Ok(fmt)
}

/// Decodes Maxwell `ANTI_ALIAS_SAMPLES_MODE` into [`Maxwell3dSampleCount`], rejecting reserved
/// mode `7` (`#304 [D3]`) and multisampled integer render targets fail-closed.
pub fn resolve_msaa_sample_count(
    raw_msaa_mode: u32,
    formats: &[MaxwellRtFormat],
) -> Result<Maxwell3dSampleCount, GpuExecError> {
    use viberden_gpu_core::Maxwell3dMsaaMode;

    let mode =
        Maxwell3dMsaaMode::from_raw(raw_msaa_mode).map_err(|_| GpuExecError::UnsupportedOp {
            op: "maxwell3d_msaa_mode_reserved",
        })?;
    let sc = match mode {
        Maxwell3dMsaaMode::Ms1x1 => Maxwell3dSampleCount::S1,
        Maxwell3dMsaaMode::Ms2x1 => Maxwell3dSampleCount::S2,
        Maxwell3dMsaaMode::Ms2x2 => Maxwell3dSampleCount::S4,
        Maxwell3dMsaaMode::Ms4x2 => Maxwell3dSampleCount::S8,
        Maxwell3dMsaaMode::Ms4x4 => {
            return Err(GpuExecError::UnsupportedOp {
                op: "maxwell3d_msaa_16x_unsupported",
            });
        }
    };
    if sc.is_multisampled() && formats.iter().any(|f| f.numeric().is_integer()) {
        return Err(GpuExecError::UnsupportedOp {
            op: "maxwell3d_msaa_integer_rt",
        });
    }
    Ok(sc)
}

/// Classifies whether ZETA `(z_width, z_height)` matches RT `(rt_width, rt_height)` directly
/// (`S1`) or under a valid Maxwell MSAA surface scale (`2x1`, `2x2`, `4x2`).
#[cfg(test)]
pub(crate) fn classify_zeta_msaa_scale(
    z_width: u32,
    z_height: u32,
    rt_width: u32,
    rt_height: u32,
) -> Option<Maxwell3dSampleCount> {
    for sc in [
        Maxwell3dSampleCount::S1,
        Maxwell3dSampleCount::S2,
        Maxwell3dSampleCount::S4,
        Maxwell3dSampleCount::S8,
    ] {
        let (sx, sy) = sc.scale_factors();
        if rt_width.checked_mul(sx) == Some(z_width) && rt_height.checked_mul(sy) == Some(z_height)
        {
            return Some(sc);
        }
    }
    None
}

/// `A8B8G8R8_UNORM`, the format of the unused color target of a depth-only draw.
const DEPTH_ONLY_COLOR_FORMAT: u32 = 0xD5;

fn validate_zeta_matches(
    zeta: Option<viberden_gpu_core::Maxwell3dZetaTarget>,
    _width: u32,
    _height: u32,
    rt_range: Option<viberden_gpu_core::GpuVAddrRange>,
    need_depth: bool,
    need_stencil: bool,
    bus: &dyn GpuMemoryBus,
) -> Result<MaxwellZetaFormat, GpuExecError> {
    let z = zeta.ok_or(GpuExecError::InvalidSurface("maxwell3d_missing_zeta"))?;
    let fmt = validate_zeta_capabilities(z.format, need_depth, need_stencil)?;
    if z.width == 0 || z.height == 0 {
        return Err(GpuExecError::InvalidSurface("maxwell3d_zeta_dims_mismatch"));
    }
    if let Some(rt_range) = rt_range
        && gpu_ranges_alias(rt_range, z.range, bus)?
    {
        return Err(GpuExecError::InvalidSurface("maxwell3d_rt_zeta_overlap"));
    }
    Ok(fmt)
}

fn map_draw_scissor(
    scissor: viberden_gpu_core::Maxwell3dScissor,
    window_origin: Maxwell3dWindowOrigin,
    surface_clip: Maxwell3dSurfaceClip,
    width: u32,
    height: u32,
) -> Result<Maxwell3dScissor, GpuExecError> {
    if !scissor.enabled {
        return Ok(Maxwell3dScissor::full_target(width, height));
    }
    let w = scissor
        .max_x
        .checked_sub(scissor.min_x)
        .ok_or(GpuExecError::InvalidSurface("maxwell3d_invalid_scissor"))?;
    if scissor.max_y < scissor.min_y {
        return Err(GpuExecError::InvalidSurface("maxwell3d_invalid_scissor"));
    }
    let (y0, y1) = match window_origin.mode {
        Maxwell3dWindowOriginMode::UpperLeft => {
            (i32::from(scissor.min_y), i32::from(scissor.max_y))
        }
        Maxwell3dWindowOriginMode::LowerLeft => {
            let clip_h = i32::from(surface_clip.height);
            (
                clip_h.saturating_sub(i32::from(scissor.max_y)).max(0),
                clip_h.saturating_sub(i32::from(scissor.min_y)).max(0),
            )
        }
    };
    let h = y1
        .checked_sub(y0)
        .and_then(|v| u32::try_from(v).ok())
        .ok_or(GpuExecError::InvalidSurface("maxwell3d_invalid_scissor"))?;
    Ok(Maxwell3dScissor {
        x: i32::from(scissor.min_x),
        y: y0,
        width: u32::from(w),
        height: h,
    })
}

fn map_draw_blend_state(
    blend: viberden_gpu_core::Maxwell3dBlendState,
) -> Result<BlendState, GpuExecError> {
    if !blend.enable {
        return Ok(BlendState {
            color_write_mask: blend.color_write_mask & 0x0F,
            ..BlendState::default()
        });
    }
    Ok(BlendState {
        enable: true,
        src_color: map_maxwell_blend_factor(blend.src_color_factor)?,
        dst_color: map_maxwell_blend_factor(blend.dst_color_factor)?,
        color_op: map_maxwell_blend_op(blend.color_op)?,
        src_alpha: map_maxwell_blend_factor(blend.src_alpha_factor)?,
        dst_alpha: map_maxwell_blend_factor(blend.dst_alpha_factor)?,
        alpha_op: map_maxwell_blend_op(blend.alpha_op)?,
        color_write_mask: blend.color_write_mask & 0x0F,
    })
}

fn resolve_clear_rect(
    scissor: Option<viberden_gpu_core::Maxwell3dScissor>,
    window_origin: Maxwell3dWindowOrigin,
    surface_clip: Maxwell3dSurfaceClip,
    target_w: u32,
    target_h: u32,
) -> Option<Maxwell3dScissor> {
    if target_w == 0 || target_h == 0 {
        return None;
    }
    let Some(sc) = scissor else {
        return Some(Maxwell3dScissor::full_target(target_w, target_h));
    };
    let x0 = u32::from(sc.min_x).min(target_w);
    let x1 = u32::from(sc.max_x).min(target_w);
    let (raw_y0, raw_y1) = match window_origin.mode {
        Maxwell3dWindowOriginMode::UpperLeft => (i32::from(sc.min_y), i32::from(sc.max_y)),
        Maxwell3dWindowOriginMode::LowerLeft => {
            let clip_h = i32::from(surface_clip.height);
            (
                clip_h.saturating_sub(i32::from(sc.max_y)),
                clip_h.saturating_sub(i32::from(sc.min_y)),
            )
        }
    };
    let y0 = u32::try_from(raw_y0.max(0)).ok()?.min(target_h);
    let y1 = u32::try_from(raw_y1.max(0)).ok()?.min(target_h);
    if x1 <= x0 || y1 <= y0 {
        return None;
    }
    Some(Maxwell3dScissor {
        x: i32::try_from(x0).ok()?,
        y: i32::try_from(y0).ok()?,
        width: x1.wrapping_sub(x0),
        height: y1.wrapping_sub(y0),
    })
}

const fn is_full_target_rect(rect: Maxwell3dScissor, width: u32, height: u32) -> bool {
    rect.x == 0 && rect.y == 0 && rect.width == width && rect.height == height
}

const fn supports_partial_clear_format(format: MaxwellRtFormat) -> bool {
    matches!(
        format,
        MaxwellRtFormat::A8B8G8R8Unorm | MaxwellRtFormat::A8R8G8B8Unorm
    ) || format.has_ignored_alpha()
}

enum PartialClearLayout {
    Lanes {
        lane_bytes: usize,
        native_mask: [bool; 4],
    },
    PackedX1R5G5B5 {
        bit_mask: u16,
    },
}

fn partial_clear_layout(
    format: MaxwellRtFormat,
    mask: [bool; 4],
) -> Result<PartialClearLayout, GpuExecError> {
    match format {
        MaxwellRtFormat::A8B8G8R8Unorm
        | MaxwellRtFormat::X8B8G8R8Unorm
        | MaxwellRtFormat::X8B8G8R8Srgb => Ok(PartialClearLayout::Lanes {
            lane_bytes: 1,
            native_mask: mask,
        }),
        MaxwellRtFormat::A8R8G8B8Unorm
        | MaxwellRtFormat::X8R8G8B8Unorm
        | MaxwellRtFormat::X8R8G8B8Srgb => Ok(PartialClearLayout::Lanes {
            lane_bytes: 1,
            native_mask: [mask[2], mask[1], mask[0], mask[3]],
        }),
        MaxwellRtFormat::X1R5G5B5Unorm => {
            let mut bit_mask = 0u16;
            if mask[0] {
                bit_mask |= 0x7C00;
            }
            if mask[1] {
                bit_mask |= 0x03E0;
            }
            if mask[2] {
                bit_mask |= 0x001F;
            }
            if mask[3] {
                bit_mask |= 0x8000;
            }
            Ok(PartialClearLayout::PackedX1R5G5B5 { bit_mask })
        }
        MaxwellRtFormat::R16G16B16X16Float => Ok(PartialClearLayout::Lanes {
            lane_bytes: 2,
            native_mask: mask,
        }),
        MaxwellRtFormat::R32G32B32X32Float
        | MaxwellRtFormat::R32G32B32X32Sint
        | MaxwellRtFormat::R32G32B32X32Uint => Ok(PartialClearLayout::Lanes {
            lane_bytes: 4,
            native_mask: mask,
        }),
        _ => Err(GpuExecError::UnsupportedOp {
            op: "maxwell3d_partial_clear_format",
        }),
    }
}

fn merge_masked_color_rect(
    existing_native: &[u8],
    format: MaxwellRtFormat,
    clear_pixel_native: &[u8],
    width: u32,
    rect: Maxwell3dScissor,
    mask: [bool; 4],
) -> Result<Vec<u8>, GpuExecError> {
    let layout = partial_clear_layout(format, mask)?;
    let bpp = usize::try_from(format.bytes_per_pixel())
        .map_err(|_| GpuExecError::InvalidSurface("maxwell3d_invalid_clear_rect"))?;
    if clear_pixel_native.len() != bpp {
        return Err(GpuExecError::InvalidSurface("maxwell3d_invalid_clear_rect"));
    }
    let mut out = existing_native.to_vec();
    let x0 = u32::try_from(rect.x)
        .map_err(|_| GpuExecError::InvalidSurface("maxwell3d_invalid_clear_rect"))?;
    let y0 = u32::try_from(rect.y)
        .map_err(|_| GpuExecError::InvalidSurface("maxwell3d_invalid_clear_rect"))?;
    let x1 = x0
        .checked_add(rect.width)
        .ok_or(GpuExecError::InvalidSurface("maxwell3d_invalid_clear_rect"))?;
    let y1 = y0
        .checked_add(rect.height)
        .ok_or(GpuExecError::InvalidSurface("maxwell3d_invalid_clear_rect"))?;
    if x1 > width {
        return Err(GpuExecError::InvalidSurface("maxwell3d_invalid_clear_rect"));
    }
    for y in y0..y1 {
        let row_px = usize::try_from(y)
            .ok()
            .and_then(|yu| {
                usize::try_from(width)
                    .ok()
                    .and_then(|wu| yu.checked_mul(wu))
            })
            .ok_or(GpuExecError::InvalidSurface("maxwell3d_invalid_clear_rect"))?;
        for x in x0..x1 {
            let px_off = usize::try_from(x)
                .ok()
                .and_then(|xu| row_px.checked_add(xu))
                .and_then(|p| p.checked_mul(bpp))
                .ok_or(GpuExecError::InvalidSurface("maxwell3d_invalid_clear_rect"))?;
            let dst = out
                .get_mut(px_off..px_off.saturating_add(bpp))
                .ok_or(GpuExecError::InvalidSurface("maxwell3d_invalid_clear_rect"))?;
            match layout {
                PartialClearLayout::Lanes {
                    lane_bytes,
                    native_mask,
                } => {
                    for (lane_idx, &enabled) in native_mask.iter().enumerate() {
                        if enabled {
                            let start = lane_idx.saturating_mul(lane_bytes);
                            let end = start.saturating_add(lane_bytes);
                            if let (Some(dst_lane), Some(src_lane)) =
                                (dst.get_mut(start..end), clear_pixel_native.get(start..end))
                            {
                                dst_lane.copy_from_slice(src_lane);
                            }
                        }
                    }
                }
                PartialClearLayout::PackedX1R5G5B5 { bit_mask } => {
                    if let (Some(&[o0, o1]), Some(&[n0, n1])) = (
                        dst.first_chunk::<2>(),
                        clear_pixel_native.first_chunk::<2>(),
                    ) {
                        let old_word = u16::from_le_bytes([o0, o1]);
                        let new_word = u16::from_le_bytes([n0, n1]);
                        let merged = old_word ^ ((old_word ^ new_word) & bit_mask);
                        dst.copy_from_slice(&merged.to_le_bytes());
                    }
                }
            }
        }
    }
    Ok(out)
}

fn apply_zeta_clear_rect_ds(
    fmt: MaxwellZetaFormat,
    existing_raw: &mut [u8],
    width: u32,
    rect: Maxwell3dScissor,
    clear_depth: Option<f32>,
    clear_stencil: Option<u8>,
) -> Result<(), GpuExecError> {
    if let Some(d) = clear_depth
        && !(0.0..=1.0).contains(&d)
    {
        return Err(GpuExecError::InvalidSurface(
            "maxwell3d_invalid_clear_depth",
        ));
    }
    let bpp = usize::try_from(fmt.bytes_per_pixel())
        .map_err(|_| GpuExecError::InvalidSurface("maxwell3d_invalid_clear_rect"))?;
    let x0 = u32::try_from(rect.x)
        .map_err(|_| GpuExecError::InvalidSurface("maxwell3d_invalid_clear_rect"))?;
    let y0 = u32::try_from(rect.y)
        .map_err(|_| GpuExecError::InvalidSurface("maxwell3d_invalid_clear_rect"))?;
    let x1 = x0
        .checked_add(rect.width)
        .ok_or(GpuExecError::InvalidSurface("maxwell3d_invalid_clear_rect"))?;
    let y1 = y0
        .checked_add(rect.height)
        .ok_or(GpuExecError::InvalidSurface("maxwell3d_invalid_clear_rect"))?;
    if x1 > width {
        return Err(GpuExecError::InvalidSurface("maxwell3d_invalid_clear_rect"));
    }
    let depth_word = match clear_depth {
        Some(d) => Some(match fmt {
            MaxwellZetaFormat::Z24UnormS8Uint
            | MaxwellZetaFormat::S8Z24Unorm
            | MaxwellZetaFormat::X8Z24Unorm
            | MaxwellZetaFormat::V8Z24Unorm => f32_to_z24(d).to_le_bytes(),
            MaxwellZetaFormat::Z32Float
            | MaxwellZetaFormat::Z16Unorm
            | MaxwellZetaFormat::S8Uint
            | MaxwellZetaFormat::Z32FloatX24S8Uint => d.to_le_bytes(),
        }),
        None => None,
    };
    for y in y0..y1 {
        let row_px = usize::try_from(y)
            .ok()
            .and_then(|yu| {
                usize::try_from(width)
                    .ok()
                    .and_then(|wu| yu.checked_mul(wu))
            })
            .ok_or(GpuExecError::InvalidSurface("maxwell3d_invalid_clear_rect"))?;
        for x in x0..x1 {
            let px_off = usize::try_from(x)
                .ok()
                .and_then(|xu| row_px.checked_add(xu))
                .and_then(|p| p.checked_mul(bpp))
                .ok_or(GpuExecError::InvalidSurface("maxwell3d_invalid_clear_rect"))?;
            let dst = existing_raw
                .get_mut(px_off..px_off.saturating_add(bpp))
                .ok_or(GpuExecError::InvalidSurface("maxwell3d_invalid_clear_rect"))?;
            write_zeta_pixel_ds(fmt, dst, depth_word, clear_stencil)?;
        }
    }
    Ok(())
}

fn prepare_zeta_clear_raw(
    zeta: &viberden_gpu_core::Maxwell3dZetaTarget,
    rect: Maxwell3dScissor,
    clear_depth: Option<f32>,
    clear_stencil: Option<u8>,
    bus: &mut dyn GpuMemoryBus,
) -> Result<Vec<u8>, GpuExecError> {
    let (fmt, mut raw) = read_zeta_raw_from_bus(zeta, bus)?;
    apply_zeta_clear_rect_ds(fmt, &mut raw, zeta.width, rect, clear_depth, clear_stencil)?;
    Ok(raw)
}

fn map_draw_alpha_test(
    alpha_test: viberden_gpu_core::maxwell::Maxwell3dAlphaTestState,
) -> Result<Option<viberden_shader::AlphaTestConfig>, GpuExecError> {
    if !alpha_test.enable {
        return Ok(None);
    }
    let func = match map_maxwell_compare_op(alpha_test.func)? {
        CompareOp::Never => viberden_shader::AlphaTestFunc::Never,
        CompareOp::Less => viberden_shader::AlphaTestFunc::Less,
        CompareOp::Equal => viberden_shader::AlphaTestFunc::Equal,
        CompareOp::LessOrEqual => viberden_shader::AlphaTestFunc::LessOrEqual,
        CompareOp::Greater => viberden_shader::AlphaTestFunc::Greater,
        CompareOp::NotEqual => viberden_shader::AlphaTestFunc::NotEqual,
        CompareOp::GreaterOrEqual => viberden_shader::AlphaTestFunc::GreaterOrEqual,
        CompareOp::Always => return Ok(None),
    };
    Ok(Some(viberden_shader::AlphaTestConfig {
        func,
        ref_bits: alpha_test.ref_bits,
    }))
}

fn map_draw_depth_state(
    depth: viberden_gpu_core::Maxwell3dDepthState,
) -> Result<DepthState, GpuExecError> {
    let (min_depth_bounds_bits, max_depth_bounds_bits) = if depth.bounds_test_enable {
        let min_d = f32::from_bits(depth.bounds_min_bits);
        let max_d = f32::from_bits(depth.bounds_max_bits);
        let min_clamped = if min_d.is_nan() {
            0.0
        } else {
            min_d.clamp(0.0, 1.0)
        };
        let max_clamped = if max_d.is_nan() {
            1.0
        } else {
            max_d.clamp(0.0, 1.0)
        };
        (min_clamped.to_bits(), max_clamped.to_bits())
    } else {
        (0, 0)
    };
    Ok(DepthState {
        test_enable: depth.test_enable,
        write_enable: depth.write_enable,
        compare_op: if depth.test_enable {
            map_maxwell_compare_op(depth.compare_func)?
        } else {
            CompareOp::Less
        },
        bounds_test_enable: depth.bounds_test_enable,
        min_depth_bounds_bits,
        max_depth_bounds_bits,
    })
}

fn resolve_fixed_point_size_bits(
    topology: Maxwell3dTopology,
    cmd: &Maxwell3dDrawSnapshot,
    vs_output_attrs: &[AttrId],
) -> Option<u32> {
    let vs_writes_point_size = vs_output_attrs.contains(&AttrId::PointSize);
    if topology == Maxwell3dTopology::PointList
        && !(cmd.point_size_program_enable && vs_writes_point_size)
    {
        let pt_size = f32::from_bits(cmd.point_size_bits);
        let sanitized_bits = if !pt_size.is_finite() || pt_size <= 0.0 {
            1.0_f32.to_bits()
        } else {
            cmd.point_size_bits
        };
        Some(sanitized_bits)
    } else {
        None
    }
}

fn resolve_draw_rasterizer_and_bias(
    cmd: &Maxwell3dDrawSnapshot,
    topology: Maxwell3dTopology,
    base: RasterizerState,
    fixed_point_size_bits: Option<u32>,
    invert_point_coord_y: bool,
    alpha_test: Option<viberden_shader::AlphaTestConfig>,
    lower_left_frag_coord_height_bits: Option<u32>,
) -> Result<(RasterizerState, DepthBiasParams), GpuExecError> {
    let polygon_mode = resolve_draw_polygon_mode(
        topology,
        cmd.polygon_mode_front,
        cmd.polygon_mode_back,
        base.cull_mode,
    )?;
    let logic_op = map_maxwell_logic_op(cmd.logic_op)?;
    let (depth_bias_mode, depth_bias) =
        resolve_draw_depth_bias(topology, polygon_mode, cmd.polygon_offset);
    let primitive_restart_mode =
        resolve_draw_primitive_restart(topology, cmd.index_buffer.as_ref(), cmd.primitive_restart)?;
    let viewport_swizzle =
        viberden_shader::ViewportSwizzle::from_maxwell_raw(cmd.viewport_swizzle_raw);
    Ok((
        RasterizerState {
            fixed_point_size_bits,
            rasterizer_discard_enable: !cmd.rasterize_enable,
            invert_point_coord_y,
            alpha_test,
            viewport_swizzle,
            convert_depth_mode_minus_one_to_one: cmd.depth_mode_minus_one_to_one,
            polygon_mode,
            depth_bias_mode,
            primitive_restart_mode,
            logic_op,
            lower_left_frag_coord_height_bits,
            y_negate: cmd.window_origin.mode == Maxwell3dWindowOriginMode::LowerLeft,
            mandated_early_z: cmd.mandated_early_z,
            user_clip_enable: cmd.user_clip_enable,
            ..base
        },
        depth_bias,
    ))
}

fn resolve_lower_left_frag_coord_height_bits(
    cmd: &Maxwell3dDrawSnapshot,
    target_height: u32,
    input_attrs: &[AttrId],
) -> Result<Option<u32>, GpuExecError> {
    if cmd.window_origin.mode != Maxwell3dWindowOriginMode::LowerLeft
        || !input_attrs.contains(&AttrId::Position(1))
    {
        return Ok(None);
    }
    let flip_sum = if cmd.viewport_scale_offset_enable {
        if cmd.surface_clip.height > 0 {
            f32::from(cmd.surface_clip.height)
        } else {
            let h = u16::try_from(target_height)
                .map_err(|_| GpuExecError::InvalidSurface("maxwell3d_invalid_viewport"))?;
            f32::from(h)
        }
    } else if cmd.surface_clip.width == 0 || cmd.surface_clip.height == 0 {
        let h = u16::try_from(target_height)
            .map_err(|_| GpuExecError::InvalidSurface("maxwell3d_invalid_viewport"))?;
        f32::from(h)
    } else {
        2.0_f32 * f32::from(cmd.surface_clip.y) + f32::from(cmd.surface_clip.height)
    };
    Ok(Some(flip_sum.to_bits()))
}

type FetchedDrawStorageImages = (
    Vec<WorkerStorageImage>,
    Vec<StorageImageWriteback>,
    Vec<(viberden_gpu_core::GpuVAddrRange, bool)>,
);

#[derive(Default)]
struct StageStorageImageAcc {
    images: Vec<WorkerStorageImage>,
    writebacks: Vec<StorageImageWriteback>,
    ranges: Vec<(viberden_gpu_core::GpuVAddrRange, bool)>,
}

/// A fragment shader that only lets the fixed-function depth and stencil tests run.
fn empty_fragment_shader() -> Vec<u8> {
    const EXIT: u64 = 0xE300_0000_0007_000F;
    let mut shader = MaxwellHeader::synthetic_fragment(&[], 0, false).to_vec();
    shader.extend_from_slice(&viberden_shader::frontend::maxwell::pack_bundles(&[EXIT]));
    shader
}

/// Appends the jump tables a shader reads from its constant buffers.
fn attach_stage_jump_tables(
    bytecode: &mut Vec<u8>,
    stage_cbufs: &[Option<viberden_gpu_core::Maxwell3dConstBufferBinding>],
    bus: &mut dyn GpuMemoryBus,
) -> Result<(), GpuExecError> {
    viberden_shader::frontend::maxwell::attach_jump_tables(
        bytecode,
        MAXWELL_HEADER_BYTES,
        |bank, offset| {
            let cb = usize::try_from(bank)
                .ok()
                .and_then(|bank| stage_cbufs.get(bank).copied().flatten())
                .ok_or(GpuExecError::InvalidSurface(
                    "maxwell3d_missing_jump_table_cbuf",
                ))?;
            read_cbuf_word(&cb, offset, "maxwell3d_jump_table_oob", bus)
        },
    )
}

fn read_cbuf_word(
    cb: &viberden_gpu_core::Maxwell3dConstBufferBinding,
    byte_offset: u32,
    oob: &'static str,
    bus: &mut dyn GpuMemoryBus,
) -> Result<u32, GpuExecError> {
    if byte_offset.checked_add(4).is_none_or(|end| end > cb.size) {
        return Err(GpuExecError::InvalidSurface(oob));
    }
    let va = cb
        .address
        .checked_add(ByteLen::new(u64::from(byte_offset)))
        .ok_or(GpuExecError::InvalidSurface(oob))?;
    let mut word = [0u8; 4];
    bus.read_gpu(va, &mut word)?;
    Ok(u32::from_le_bytes(word))
}

fn fetch_stage_graphics_storage_images(
    stage: ShaderStage,
    bindings: &[viberden_shader::ir::StorageImageBinding],
    stage_cbufs: &[Option<viberden_gpu_core::Maxwell3dConstBufferBinding>],
    bindless_cb_slot: u32,
    tic_pool: viberden_gpu_core::Maxwell3dDescriptorPool,
    bus: &mut dyn GpuMemoryBus,
    acc: &mut StageStorageImageAcc,
) -> Result<(), GpuExecError> {
    for img in bindings {
        if img.dim != viberden_shader::ir::StorageImageDim::Dim2D {
            return Err(GpuExecError::UnsupportedOp {
                op: "maxwell3d_storage_image_dim",
            });
        }
        let cb_slot = img.handle.cbuf_binding.unwrap_or(bindless_cb_slot);
        let cb_slot_idx = usize::try_from(cb_slot)
            .map_err(|_| GpuExecError::InvalidSurface("maxwell3d_storage_image_cbuf_oob"))?;
        let cb = stage_cbufs.get(cb_slot_idx).and_then(|opt| *opt).ok_or(
            GpuExecError::InvalidSurface("maxwell3d_storage_image_unbound_cbuf"),
        )?;
        let handle = viberden_shader::ir::read_handle(img.handle.cbuf_byte_offset, |offset| {
            read_cbuf_word(&cb, offset, "maxwell3d_storage_image_cbuf_oob", bus)
        })?;
        let tic_index = handle & 0x000F_FFFF;
        if tic_index > tic_pool.limit {
            return Err(GpuExecError::InvalidSurface("maxwell3d_tic_pool_oob"));
        }
        let tic_va = tic_pool
            .address
            .checked_add(ByteLen::new(
                u64::from(tic_index).saturating_mul(DESCRIPTOR_BYTES),
            ))
            .ok_or(GpuExecError::InvalidSurface("maxwell3d_tic_pool_oob"))?;
        let mut tic_raw = [0u8; 32];
        bus.read_gpu(tic_va, &mut tic_raw)?;
        let mut tic_words = [0u32; 8];
        for (dst, &chunk) in tic_words.iter_mut().zip(tic_raw.as_chunks::<4>().0) {
            *dst = u32::from_le_bytes(chunk);
        }
        let tic = TicDescriptor::decode(tic_words)
            .map_err(|_| GpuExecError::InvalidSurface("maxwell3d_invalid_tic_descriptor"))?;
        if tic.format.format_info().is_none_or(|i| i.is_compressed) {
            return Err(GpuExecError::UnsupportedOp {
                op: "maxwell3d_storage_image_compressed_unsupported",
            });
        }
        let decoded = read_tic_texture_data(&tic, bus)?;
        validate_compute_tic_view(&tic, &decoded)?;
        let bpp = validate_storage_image_format_compat(img.format, decoded.vk_format)?;
        let row_bytes = decoded
            .width
            .checked_mul(bpp)
            .ok_or(GpuExecError::InvalidSurface(
                "maxwell3d_storage_image_overflow",
            ))?;
        let footprint = compute_tic_guest_footprint(&tic, row_bytes, decoded.height)?;
        let footprint_usize = usize::try_from(footprint)
            .map_err(|_| GpuExecError::InvalidSurface("maxwell3d_storage_image_overflow"))?;
        check_surface_limit(footprint_usize)?;
        let range = viberden_gpu_core::GpuVAddrRange::new(tic.address, ByteLen::new(footprint))
            .map_err(|_| GpuExecError::InvalidSurface("maxwell3d_storage_image_overflow"))?;
        acc.ranges.push((range, img.writable));
        if img.writable {
            acc.writebacks.push(StorageImageWriteback {
                binding: img.binding,
                tic,
                width: decoded.width,
                height: decoded.height,
                bpp,
            });
        }
        acc.images.push(WorkerStorageImage {
            stage,
            binding: img.binding,
            vk_format: decoded.vk_format,
            width: decoded.width,
            height: decoded.height,
            writable: img.writable,
            pixels: decoded.pixels.to_vec(),
        });
    }
    Ok(())
}

fn fetch_all_draw_storage_images(
    vs_imgs: &[viberden_shader::ir::StorageImageBinding],
    fs_imgs: &[viberden_shader::ir::StorageImageBinding],
    cmd: &Maxwell3dDrawSnapshot,
    bus: &mut dyn GpuMemoryBus,
) -> Result<FetchedDrawStorageImages, GpuExecError> {
    let mut acc = StageStorageImageAcc::default();
    fetch_stage_graphics_storage_images(
        ShaderStage::Vertex,
        vs_imgs,
        &cmd.const_buffers[BIND_GROUP_STAGE_VERTEX],
        cmd.bindless_texture_cb_slot,
        cmd.tic_pool,
        bus,
        &mut acc,
    )?;
    fetch_stage_graphics_storage_images(
        ShaderStage::Fragment,
        fs_imgs,
        &cmd.const_buffers[BIND_GROUP_STAGE_FRAGMENT],
        cmd.bindless_texture_cb_slot,
        cmd.tic_pool,
        bus,
        &mut acc,
    )?;
    Ok((acc.images, acc.writebacks, acc.ranges))
}

fn check_cross_class_storage_image_aliases(
    storage_img_ranges: &[(viberden_gpu_core::GpuVAddrRange, bool)],
    ssbo_ranges: &[(viberden_gpu_core::GpuVAddrRange, bool)],
    textures_2d: &[DecodedTexture2d],
    rts: &[Maxwell3dRenderTarget],
    active_zeta: Option<viberden_gpu_core::Maxwell3dZetaTarget>,
    bus: &dyn GpuMemoryBus,
    alias_rejects: &mut u64,
) -> Result<(), GpuExecError> {
    check_cross_class_storage_image_aliases_with_extra_tex(
        storage_img_ranges,
        ssbo_ranges,
        textures_2d,
        &[],
        rts,
        active_zeta,
        bus,
        alias_rejects,
    )
}

#[expect(
    clippy::too_many_arguments,
    reason = "checks cross-class storage image aliases against SSBOs, normal+resident textures, RTs, and ZETA"
)]
fn check_cross_class_storage_image_aliases_with_extra_tex(
    storage_img_ranges: &[(viberden_gpu_core::GpuVAddrRange, bool)],
    ssbo_ranges: &[(viberden_gpu_core::GpuVAddrRange, bool)],
    textures_2d: &[DecodedTexture2d],
    extra_tex_ranges: &[viberden_gpu_core::GpuVAddrRange],
    rts: &[Maxwell3dRenderTarget],
    active_zeta: Option<viberden_gpu_core::Maxwell3dZetaTarget>,
    bus: &dyn GpuMemoryBus,
    alias_rejects: &mut u64,
) -> Result<(), GpuExecError> {
    if storage_img_ranges.is_empty() {
        return Ok(());
    }
    record_ssbo_alias_reject(
        reject_overlapping_writable_ssbos(storage_img_ranges, bus),
        alias_rejects,
    )?;
    let mut other_ranges = ssbo_ranges.to_vec();
    for tex in textures_2d {
        if let Some(r) = tex.guest_range {
            other_ranges.push((r, false));
        }
    }
    for &r in extra_tex_ranges {
        other_ranges.push((r, false));
    }
    for rt in rts {
        other_ranges.push((rt.range, true));
    }
    if let Some(z) = active_zeta {
        other_ranges.push((z.range, true));
    }
    for &(img_r, img_w) in storage_img_ranges {
        for &(other_r, other_w) in &other_ranges {
            if (img_w || other_w) && gpu_ranges_alias(img_r, other_r, bus)? {
                return record_ssbo_alias_reject(
                    Err(GpuExecError::UnsupportedOp {
                        op: "maxwell3d_ssbo_overlapping_writable_alias",
                    }),
                    alias_rejects,
                );
            }
        }
    }
    Ok(())
}

type InitialZetaState = (
    Option<(
        viberden_gpu_core::maxwell::Maxwell3dZetaTarget,
        MaxwellZetaFormat,
        Vec<u8>,
        Option<Vec<u8>>,
    )>,
    Option<Vec<u8>>,
    Option<Vec<u8>>,
    MaxwellDepthFormat,
);

fn crop_linear_rect(
    bytes: &[u8],
    src_w: u32,
    dst_w: u32,
    dst_h: u32,
    elem_bytes: usize,
) -> Vec<u8> {
    if src_w == dst_w {
        let len = (dst_w as usize)
            .saturating_mul(dst_h as usize)
            .saturating_mul(elem_bytes);
        return bytes.get(..len).unwrap_or(bytes).to_vec();
    }
    let row_src = (src_w as usize).saturating_mul(elem_bytes);
    let row_dst = (dst_w as usize).saturating_mul(elem_bytes);
    let mut out = vec![0u8; row_dst.saturating_mul(dst_h as usize)];
    for y in 0..dst_h as usize {
        let s_off = y.saturating_mul(row_src);
        let d_off = y.saturating_mul(row_dst);
        if let (Some(src_row), Some(dst_row)) = (
            bytes.get(s_off..s_off.saturating_add(row_dst)),
            out.get_mut(d_off..d_off.saturating_add(row_dst)),
        ) {
            dst_row.copy_from_slice(src_row);
        }
    }
    out
}

fn merge_linear_rect(
    dst: &mut [u8],
    dst_w: u32,
    src: &[u8],
    src_w: u32,
    src_h: u32,
    elem_bytes: usize,
) {
    if dst_w == src_w && dst.len() == src.len() {
        dst.copy_from_slice(src);
        return;
    }
    let row_dst = (dst_w as usize).saturating_mul(elem_bytes);
    let row_src = (src_w as usize).saturating_mul(elem_bytes);
    for y in 0..src_h as usize {
        let d_off = y.saturating_mul(row_dst);
        let s_off = y.saturating_mul(row_src);
        if let (Some(dst_row), Some(src_row)) = (
            dst.get_mut(d_off..d_off.saturating_add(row_src)),
            src.get(s_off..s_off.saturating_add(row_src)),
        ) {
            dst_row.copy_from_slice(src_row);
        }
    }
}

fn fetch_initial_zeta_for_draw(
    cmd: &Maxwell3dDrawSnapshot,
    depth_state: DepthState,
    stencil_enable: bool,
    fb_w: u32,
    fb_h: u32,
    bus: &mut dyn GpuMemoryBus,
    scratch: &mut DrawScratchBuffers,
) -> Result<InitialZetaState, GpuExecError> {
    let need_depth =
        depth_state.test_enable || depth_state.write_enable || depth_state.bounds_test_enable;
    let (zeta_state, initial_depth_d32, initial_stencil_u8) = if need_depth || stencil_enable {
        let zeta = cmd
            .zeta
            .ok_or(GpuExecError::InvalidSurface("maxwell3d_missing_zeta"))?;
        let (zeta_fmt, raw_zeta, swizzled_zeta) =
            read_zeta_raw_with_swizzled(&zeta, bus, Some(scratch))?;
        let (d32, s8) = unpack_zeta_depth_stencil(zeta_fmt, &raw_zeta, need_depth, stencil_enable)?;
        let cropped_d32 = d32.map(|v| {
            if zeta.width == fb_w && zeta.height == fb_h {
                v
            } else {
                crop_linear_rect(&v, zeta.width, fb_w, fb_h, 4)
            }
        });
        let cropped_s8 = s8.map(|v| {
            if zeta.width == fb_w && zeta.height == fb_h {
                v
            } else {
                crop_linear_rect(&v, zeta.width, fb_w, fb_h, 1)
            }
        });
        (
            Some((zeta, zeta_fmt, raw_zeta, swizzled_zeta)),
            cropped_d32,
            cropped_s8,
        )
    } else {
        (None, None, None)
    };
    let depth_format = zeta_state
        .as_ref()
        .map_or(Ok(MaxwellDepthFormat::D32SfloatS8Uint), |(_, fmt, _, _)| {
            map_zeta_host_depth(*fmt)
        })?;
    Ok((
        zeta_state,
        initial_depth_d32,
        initial_stencil_u8,
        depth_format,
    ))
}

fn write_storage_image_readbacks_to_bus(
    writebacks: &[StorageImageWriteback],
    readbacks: &[(u32, Vec<u8>)],
    bus: &mut dyn GpuMemoryBus,
) -> Result<(), GpuExecError> {
    for (binding, pixels) in readbacks {
        if let Some(wb) = writebacks.iter().find(|e| e.binding == *binding) {
            write_storage_image_readback_to_bus(wb, pixels, bus)?;
        }
    }
    Ok(())
}

fn fetch_all_draw_cbufs(
    vs_tr: &viberden_shader::TranslateResult,
    fs_tr: &viberden_shader::TranslateResult,
    cmd: &Maxwell3dDrawSnapshot,
    bus: &mut dyn GpuMemoryBus,
    zero_cbuf_counter: &AtomicU64,
) -> Result<Vec<(ShaderStage, u32, Vec<u8>)>, GpuExecError> {
    let mut cbufs = Vec::new();
    fetch_stage_cbufs_with_counter(
        ShaderStage::Vertex,
        &vs_tr.resources.cbufs,
        vs_tr.resources.dynamic_cbuf_mask,
        &cmd.const_buffers[BIND_GROUP_STAGE_VERTEX],
        bus,
        &mut cbufs,
        Some(zero_cbuf_counter),
    )?;
    fetch_stage_cbufs_with_counter(
        ShaderStage::Fragment,
        &fs_tr.resources.cbufs,
        fs_tr.resources.dynamic_cbuf_mask,
        &cmd.const_buffers[BIND_GROUP_STAGE_FRAGMENT],
        bus,
        &mut cbufs,
        Some(zero_cbuf_counter),
    )?;
    Ok(cbufs)
}

#[expect(
    clippy::too_many_arguments,
    reason = "fetches VS and FS 2D textures using shared cache and scratch buffer"
)]
fn fetch_all_draw_textures_2d(
    vs_tex: &[viberden_shader::Texture2dBinding],
    fs_tex: &[viberden_shader::Texture2dBinding],
    cmd: &Maxwell3dDrawSnapshot,
    via_header_index: bool,
    bus: &mut dyn GpuMemoryBus,
    cache: &mut TextureDecodeCache,
    null_tex_counter: &AtomicU64,
    scratch: &mut DrawScratchBuffers,
) -> Result<Vec<DecodedTexture2d>, GpuExecError> {
    let mut textures_2d = fetch_maxwell_textures_2d_with_cache(
        ShaderStage::Vertex,
        vs_tex,
        &cmd.const_buffers[BIND_GROUP_STAGE_VERTEX],
        cmd.bindless_texture_cb_slot,
        via_header_index,
        cmd.tic_pool,
        cmd.tsc_pool,
        bus,
        Some(cache),
        Some(null_tex_counter),
        Some(scratch),
    )?;
    let mut fs_textures = fetch_maxwell_textures_2d_with_cache(
        ShaderStage::Fragment,
        fs_tex,
        &cmd.const_buffers[BIND_GROUP_STAGE_FRAGMENT],
        cmd.bindless_texture_cb_slot,
        via_header_index,
        cmd.tic_pool,
        cmd.tsc_pool,
        bus,
        Some(cache),
        Some(null_tex_counter),
        Some(scratch),
    )?;
    textures_2d.append(&mut fs_textures);
    Ok(textures_2d)
}

/// Returns one past the highest vertex index fetched by `kind`, or `0` when nothing is fetched.
fn draw_vertex_end(kind: &WorkerDrawKind, restart: bool) -> u64 {
    match kind {
        WorkerDrawKind::Arrays {
            vertex_count,
            first_vertex,
        } => u64::from(*first_vertex).saturating_add(u64::from(*vertex_count)),
        WorkerDrawKind::Indexed {
            indices,
            index_type,
            index_count,
            first_index,
            vertex_offset,
        } => {
            let size = index_type.byte_size();
            let start = u64::from(*first_index).saturating_mul(size);
            let end = start.saturating_add(u64::from(*index_count).saturating_mul(size));
            let used = usize::try_from(start)
                .ok()
                .zip(usize::try_from(end).ok())
                .and_then(|(start, end)| indices.get(start..end.min(indices.len())))
                .unwrap_or(&[]);
            let max = match index_type {
                Maxwell3dIndexType::U16 => used
                    .as_chunks::<2>()
                    .0
                    .iter()
                    .map(|c| u16::from_le_bytes(*c))
                    .filter(|&i| !restart || i != u16::MAX)
                    .max()
                    .map(u32::from),
                Maxwell3dIndexType::U32 => used
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .map(|c| u32::from_le_bytes(*c))
                    .filter(|&i| !restart || i != u32::MAX)
                    .max(),
            };
            max.map_or(0, |max| {
                u64::try_from(
                    i64::from(max)
                        .saturating_add(i64::from(*vertex_offset))
                        .saturating_add(1),
                )
                .unwrap_or(0)
            })
        }
    }
}

/// Copies the part of each vertex stream the draw reads.
///
/// The stream limit register is only an upper bound: engines leave it at the end of the address
/// space, and copying a whole shared vertex arena per draw would dominate the frame.
fn fetch_draw_vertex_buffers(
    vertex_layout: &Maxwell3dVertexLayout,
    cmd: &Maxwell3dDrawSnapshot,
    kind: &WorkerDrawKind,
    bus: &mut dyn GpuMemoryBus,
) -> Result<Vec<(u32, Vec<u8>)>, GpuExecError> {
    let vertex_end = draw_vertex_end(kind, cmd.primitive_restart.enable);
    let instance_end = u64::from(cmd.base_instance).saturating_add(u64::from(cmd.instance_count));
    let mut vertex_buffers = Vec::with_capacity(vertex_layout.streams.len());
    for stream_layout in &vertex_layout.streams {
        let stream = cmd
            .vertex_streams
            .iter()
            .find(|s| u32::from(s.index) == stream_layout.binding)
            .ok_or(GpuExecError::UnsupportedOp {
                op: "maxwell3d_vertex_stream",
            })?;
        let attr_end = stream_max_attr_end(vertex_layout, stream_layout.binding).ok_or(
            GpuExecError::InvalidSurface("maxwell3d_vertex_attribute_overflow"),
        )?;
        let elements = match stream_layout.input_rate {
            Maxwell3dVertexInputRate::Vertex => vertex_end,
            Maxwell3dVertexInputRate::Instance => instance_end,
        };
        let needed = elements
            .saturating_sub(1)
            .saturating_mul(u64::from(stream_layout.stride))
            .saturating_add(attr_end)
            // Vulkan rejects empty vertex buffers.
            .max(1);
        let len = needed.min(stream.range.len().get());
        let data = read_bounded_gpu_buffer(stream.gpu_va, len, bus)?;
        vertex_buffers.push((stream_layout.binding, data));
    }
    Ok(vertex_buffers)
}

fn resolve_worker_draw_kind(
    cmd: &Maxwell3dDrawSnapshot,
    bus: &mut dyn GpuMemoryBus,
) -> Result<WorkerDrawKind, GpuExecError> {
    if let Some(ib) = cmd.index_buffer {
        let index_type = match ib.format_bytes {
            1 | 2 => Maxwell3dIndexType::U16,
            4 => Maxwell3dIndexType::U32,
            _ => {
                return Err(GpuExecError::UnsupportedOp {
                    op: "maxwell3d_index_format",
                });
            }
        };
        let needed = u64::from(ib.first)
            .saturating_add(u64::from(ib.count))
            .saturating_mul(u64::from(ib.format_bytes));
        let mut indices =
            read_bounded_gpu_buffer(ib.gpu_va, needed.min(ib.range.len().get()), bus)?;
        if ib.format_bytes == 1 {
            // 8-bit indices need an optional Vulkan feature: widen, keeping the restart marker.
            let restart = cmd.primitive_restart.enable;
            indices = indices
                .iter()
                .flat_map(|&i| {
                    if restart && i == u8::MAX {
                        u16::MAX
                    } else {
                        u16::from(i)
                    }
                    .to_le_bytes()
                })
                .collect();
        }
        Ok(WorkerDrawKind::Indexed {
            indices,
            index_type,
            index_count: ib.count,
            first_index: ib.first,
            vertex_offset: cmd.base_vertex,
        })
    } else {
        // Maxwell 3D `GLOBAL_BASE_VERTEX_INDEX` (`0x050D`) applies only to indexed draws;
        // non-indexed `DrawArrays` uses `VERTEX_BUFFER_FIRST` directly
        // (`Vibeden draw_manager.cpp:248-255`, `vk_rasterizer.cpp:1054`).
        Ok(WorkerDrawKind::Arrays {
            vertex_count: cmd.vertex_count,
            first_vertex: cmd.vertex_first,
        })
    }
}

#[derive(Debug, PartialEq, Eq)]
struct ValidatedDrawContext {
    rts: Vec<Maxwell3dRenderTarget>,
    formats: Vec<MaxwellRtFormat>,
    pixel_width: u32,
    height: u32,
    via_header_index: bool,
    rasterizer_state: RasterizerState,
    stencil_state: StencilState,
}

fn validate_draw_preconditions(
    cmd: &Maxwell3dDrawSnapshot,
    bus: &dyn GpuMemoryBus,
) -> Result<ValidatedDrawContext, GpuExecError> {
    let rasterizer_state = map_draw_rasterizer_state(
        cmd.cull_test_enable,
        cmd.cull_face,
        cmd.front_face,
        cmd.window_origin,
        cmd.viewport.clip.clip_control,
    )?;
    let mut stencil_state = map_draw_stencil_state(cmd.stencil_enable, cmd.stencil_state)?;
    if stencil_state.enable
        && let Some(zeta) = cmd.zeta
        && !decode_supported_zeta_format(zeta.format)?.has_stencil()
    {
        // The test always passes when the bound depth buffer has no stencil half.
        stencil_state.enable = false;
    }
    let via_header_index = match cmd.sampler_binding {
        0 => false,
        1 => true,
        _ => {
            return Err(GpuExecError::UnsupportedOp {
                op: "maxwell3d_sampler_binding",
            });
        }
    };
    if cmd.instance_count == 0 {
        return Err(GpuExecError::InvalidSurface("maxwell3d_zero_instances"));
    }
    let has_color = cmd.render_targets.iter().any(Option::is_some);
    if cmd.render_targets.len() > MAX_COLOR_ATTACHMENTS
        || !cmd.vertex_program.enabled
        || (has_color && !cmd.fragment_program.enabled)
    {
        return Err(GpuExecError::UnsupportedOp {
            op: "maxwell3d_draw_unsupported_mode",
        });
    }
    let mut rts: Vec<Maxwell3dRenderTarget> = Vec::with_capacity(cmd.render_targets.len());
    let mut formats = Vec::with_capacity(cmd.render_targets.len());
    let mut target_dims: Option<(u32, u32)> = None;
    let color_slots = if has_color {
        cmd.render_targets.as_slice()
    } else {
        &[]
    };
    for opt_rt in color_slots {
        let rt = opt_rt.ok_or(GpuExecError::InvalidSurface("maxwell3d_draw_missing_rt"))?;
        let (w, raw_format) = rt_pixel_width_and_format(&rt)?;
        let format = raw_format.effective_with_framebuffer_srgb(cmd.framebuffer_srgb);
        target_dims = Some(match target_dims {
            None => (w, rt.height),
            Some((w0, h0)) => (w0.min(w), h0.min(rt.height)),
        });
        for prev in &rts {
            if gpu_ranges_alias(prev.range, rt.range, bus)? {
                return Err(GpuExecError::InvalidSurface("maxwell3d_mrt_rt_overlap"));
            }
        }
        rts.push(rt);
        formats.push(format);
    }
    if !has_color {
        let zeta = cmd.zeta.ok_or(GpuExecError::InvalidSurface(
            "maxwell3d_draw_without_targets",
        ))?;
        target_dims = Some((zeta.width, zeta.height));
        // The pipeline keeps one color target, masked out by the blend state.
        formats.push(map_maxwell_rt_format(DEPTH_ONLY_COLOR_FORMAT)?);
    }
    let (mut pixel_width, mut height) =
        target_dims.ok_or(GpuExecError::InvalidSurface("maxwell3d_draw_missing_rt"))?;
    let need_depth = cmd.depth_state.test_enable
        || cmd.depth_state.write_enable
        || cmd.depth_state.bounds_test_enable;
    let need_stencil = stencil_state.enable;
    if need_depth || need_stencil {
        validate_zeta_matches(
            cmd.zeta,
            pixel_width,
            height,
            rts.first().map(|rt| rt.range),
            need_depth,
            need_stencil,
            bus,
        )?;
        if let Some(z) = cmd.zeta {
            pixel_width = pixel_width.min(z.width);
            height = height.min(z.height);
            for rt in rts.iter().skip(1) {
                if gpu_ranges_alias(rt.range, z.range, bus)? {
                    return Err(GpuExecError::InvalidSurface("maxwell3d_rt_zeta_overlap"));
                }
            }
        }
    }
    Ok(ValidatedDrawContext {
        rts,
        formats,
        pixel_width,
        height,
        via_header_index,
        rasterizer_state,
        stencil_state,
    })
}

fn map_draw_blend_states(
    cmd: &Maxwell3dDrawSnapshot,
    count: usize,
) -> Result<Vec<BlendState>, GpuExecError> {
    let mut blend_states = Vec::with_capacity(count);
    for idx in 0..count {
        let b = cmd
            .blend_states
            .get(idx)
            .copied()
            .unwrap_or(cmd.blend_state);
        blend_states.push(map_draw_blend_state(b)?);
    }
    Ok(blend_states)
}

type RtPixelReadback = (Vec<Option<Vec<u8>>>, Vec<Vec<u8>>, Vec<Option<Vec<u8>>>);

fn read_all_rt_pixels(
    rts: &[Maxwell3dRenderTarget],
    fb_w: u32,
    fb_h: u32,
    bus: &mut dyn GpuMemoryBus,
    scratch: &mut DrawScratchBuffers,
) -> Result<RtPixelReadback, GpuExecError> {
    let mut full_rt_pixels = Vec::with_capacity(rts.len());
    let mut cropped_rt_pixels = Vec::with_capacity(rts.len());
    let mut swizzled_rt_pixels = Vec::with_capacity(rts.len());
    for rt in rts {
        let (full, swizzled) = read_rt_pixels_with_swizzled_inner(rt, bus, Some(scratch))?;
        swizzled_rt_pixels.push(swizzled);
        let (rt_w, fmt) = rt_pixel_width_and_format(rt)?;
        if rt_w == fb_w && rt.height == fb_h {
            full_rt_pixels.push(None);
            cropped_rt_pixels.push(full);
        } else {
            let bpp = usize::try_from(fmt.bytes_per_pixel()).unwrap_or(4);
            let cropped = crop_linear_rect(&full, rt_w, fb_w, fb_h, bpp);
            full_rt_pixels.push(Some(full));
            cropped_rt_pixels.push(cropped);
        }
    }
    Ok((full_rt_pixels, cropped_rt_pixels, swizzled_rt_pixels))
}

/// A clear only touches the aspects the bound depth buffer has (`Vibeden`
/// `vk_rasterizer.cpp` `RasterizerVulkan::Clear`).
fn clear_without_missing_aspects(
    cmd: &Maxwell3dClearSnapshot,
) -> Result<Maxwell3dClearSnapshot, GpuExecError> {
    let mut cmd = cmd.clone();
    if (cmd.clear_z || cmd.clear_s)
        && let Some(zeta) = cmd.zeta
    {
        let format = decode_supported_zeta_format(zeta.format)?;
        cmd.clear_z &= format.has_depth();
        cmd.clear_s &= format.has_stencil();
    }
    Ok(cmd)
}

const fn clear_color_mask(cmd: &Maxwell3dClearSnapshot) -> u8 {
    let mut mask = 0u8;
    if cmd.clear_r {
        mask = mask.wrapping_add(1);
    }
    if cmd.clear_g {
        mask = mask.wrapping_add(2);
    }
    if cmd.clear_b {
        mask = mask.wrapping_add(4);
    }
    if cmd.clear_a {
        mask = mask.wrapping_add(8);
    }
    mask
}

impl VkMaxwell3dSink {
    fn next_work_seq(&mut self) -> WorkSeq {
        let next = self.work_seq.get().wrapping_add(1).max(1);
        self.work_seq = WorkSeq::new(next);
        self.work_seq
    }

    fn pre_land_for_resident_keys(
        &mut self,
        target_keys: &[&ResidentSurfaceKey],
        snapshots: &mut Vec<ResidentSurfaceSnapshot>,
        target: &ActiveSessionKey,
        bus: &mut dyn GpuMemoryBus,
    ) -> Result<(), GpuExecError> {
        let mut landed_any = false;
        let land_handle = self.land_handle();
        for key in target_keys {
            let has_dirty_alias = snapshots.iter().any(|snap| {
                snap.dirty_on_gpu
                    && snap.key != **key
                    && ranges_overlap(&snap.key.phys_ranges, &key.phys_ranges)
            });
            if has_dirty_alias
                && land_handle.land_overlapping_phys_ranges(&key.phys_ranges, bus)? > 0
            {
                landed_any = true;
            }
        }
        let mut rem_count = snapshots.len();
        let mut rem_bytes: u64 = snapshots
            .iter()
            .map(|s| u64::try_from(s.footprint_bytes).unwrap_or(u64::MAX))
            .sum();
        if rem_count >= 120 || rem_bytes >= 240 * 1024 * 1024 {
            let mut candidates: Vec<&ResidentSurfaceSnapshot> = snapshots
                .iter()
                .filter(|s| !target_keys.contains(&&s.key))
                .collect();
            candidates.sort_by_key(|s| s.last_used_seq);
            let mut victim_keys = Vec::new();
            let mut dirty_victim_phys = Vec::new();
            for s in candidates {
                if rem_count <= 96 && rem_bytes <= 192 * 1024 * 1024 {
                    break;
                }
                victim_keys.push(s.key.clone());
                if s.dirty_on_gpu {
                    dirty_victim_phys.extend_from_slice(&s.key.phys_ranges);
                }
                rem_count = rem_count.saturating_sub(1);
                rem_bytes =
                    rem_bytes.saturating_sub(u64::try_from(s.footprint_bytes).unwrap_or(u64::MAX));
            }
            if !dirty_victim_phys.is_empty() {
                normalize_phys_ranges(&mut dirty_victim_phys);
                if land_handle.land_overlapping_phys_ranges(&dirty_victim_phys, bus)? > 0 {
                    landed_any = true;
                }
            }
            if !victim_keys.is_empty() {
                let (evict_tx, evict_rx) = mpsc::sync_channel(1);
                let send_res = self
                    .ensure_worker()?
                    .send(WorkerMsg::EvictResidentSurfaces {
                        keys: victim_keys,
                        reply: evict_tx,
                    });
                if send_res.is_err() {
                    self.last_vk_error = Some(String::from("vk_worker_disconnected"));
                    return Err(GpuExecError::InvalidSurface("vk_worker_disconnected"));
                }
                let _ = evict_rx.recv();
                landed_any = true;
            }
        }
        if landed_any {
            *snapshots = self.query_resident_surfaces(target)?;
        }
        Ok(())
    }

    fn query_resident_surfaces(
        &mut self,
        target: &ActiveSessionKey,
    ) -> Result<Vec<ResidentSurfaceSnapshot>, GpuExecError> {
        // Ensure worker is alive before querying.
        let _ = self.sync_device_caps(target);
        let (reply_tx, reply_rx) = mpsc::sync_channel(1);
        let send_res = self
            .ensure_worker()?
            .send(WorkerMsg::QueryResidentSurfaces { reply: reply_tx });
        if send_res.is_err() {
            self.last_vk_error = Some(String::from("vk_worker_disconnected"));
            return Err(GpuExecError::InvalidSurface("vk_worker_disconnected"));
        }
        self.finish_worker_reply(reply_rx.recv())
    }

    fn readback_resident_surface_for_verify(
        &mut self,
        key: &ResidentSurfaceKey,
    ) -> Result<Option<ResidentSurfaceReadbackBytes>, GpuExecError> {
        let (reply_tx, reply_rx) = mpsc::sync_channel(1);
        let send_res = self
            .ensure_worker()?
            .send(WorkerMsg::ReadbackResidentSurface {
                key: key.clone(),
                reply: reply_tx,
            });
        if send_res.is_err() {
            self.last_vk_error = Some(String::from("vk_worker_disconnected"));
            return Err(GpuExecError::InvalidSurface("vk_worker_disconnected"));
        }
        self.finish_worker_reply(reply_rx.recv())
    }

    #[expect(
        clippy::too_many_lines,
        reason = "resident clear path handles color RT and/or ZETA with optional Verify oracle check"
    )]
    fn resident_clear(
        &mut self,
        cmd: &Maxwell3dClearSnapshot,
        bus: &mut dyn GpuMemoryBus,
    ) -> Result<(), GpuExecError> {
        let req_mask = clear_color_mask(cmd);
        let any_color = req_mask != 0;
        let any_ds = cmd.clear_z || cmd.clear_s;
        if !any_color && !any_ds {
            return Ok(());
        }
        let clear_depth = cmd.clear_z.then_some(cmd.clear_depth);
        let clear_stencil = cmd.clear_s.then_some(cmd.clear_stencil.to_le_bytes()[0]);

        let (rt_opt, pixel_width, height, format_opt) = if any_color {
            let rt = cmd
                .rt
                .ok_or(GpuExecError::InvalidSurface("maxwell3d_clear_missing_rt"))?;
            let (pw, raw_fmt) = rt_pixel_width_and_format(&rt)?;
            let fmt = raw_fmt.effective_with_framebuffer_srgb(cmd.framebuffer_srgb);
            if any_ds {
                validate_zeta_matches(
                    cmd.zeta,
                    pw,
                    rt.height,
                    Some(rt.range),
                    cmd.clear_z,
                    cmd.clear_s,
                    bus,
                )?;
            }
            (Some(rt), pw, rt.height, Some(fmt))
        } else {
            let zeta = cmd
                .zeta
                .ok_or(GpuExecError::InvalidSurface("maxwell3d_missing_zeta"))?;
            validate_zeta_capabilities(zeta.format, cmd.clear_z, cmd.clear_s)?;
            (None, zeta.width, zeta.height, None)
        };
        if cmd.clear_z && !(0.0..=1.0).contains(&cmd.clear_depth) {
            return Err(GpuExecError::InvalidSurface(
                "maxwell3d_invalid_clear_depth",
            ));
        }
        let Some(rect) = resolve_clear_rect(
            cmd.scissor,
            cmd.window_origin,
            cmd.surface_clip,
            pixel_width,
            height,
        ) else {
            return Ok(());
        };
        let is_full_rect = is_full_target_rect(rect, pixel_width, height);

        let session_fmt = format_opt.unwrap_or(MaxwellRtFormat::A8B8G8R8Unorm);
        let depth_fmt = cmd
            .zeta
            .map(|z| decode_supported_zeta_format(z.format).and_then(map_zeta_host_depth))
            .transpose()?;
        let target = ActiveSessionKey {
            width: pixel_width,
            height,
            formats: vec![session_fmt],
            depth_format: depth_fmt,
            sample_count: Maxwell3dSampleCount::S1,
        };
        let mut snapshots = self.query_resident_surfaces(&target)?;

        let pre_color_key = if let (Some(rt), Some(fmt)) = (rt_opt, format_opt) {
            let physical_mask = fmt.physical_channel_mask();
            let effective_mask = req_mask & physical_mask;
            if effective_mask != 0 {
                if effective_mask != physical_mask {
                    return self.exact_clear(cmd, bus);
                }
                Some(build_rt_resident_key(&rt, fmt, bus)?)
            } else {
                None
            }
        } else {
            None
        };
        let pre_zeta_key = if any_ds {
            let zeta = cmd
                .zeta
                .ok_or(GpuExecError::InvalidSurface("maxwell3d_missing_zeta"))?;
            let zfmt = decode_supported_zeta_format(zeta.format)?;
            let host_depth_fmt = map_zeta_host_depth(zfmt)?;
            Some(build_zeta_resident_key(&zeta, host_depth_fmt.to_vk(), bus)?)
        } else {
            None
        };
        {
            let mut target_keys = Vec::new();
            if let Some((ref k, _)) = pre_color_key {
                target_keys.push(k);
            }
            if let Some((ref k, _)) = pre_zeta_key {
                target_keys.push(k);
            }
            self.pre_land_for_resident_keys(&target_keys, &mut snapshots, &target, bus)?;
        }

        let mut color_req: Option<Box<WorkerResidentClearColorReq>> = None;
        let mut color_key_for_verify: Option<(ResidentSurfaceKey, Maxwell3dClearColor)> = None;

        if let (Some(rt), Some(fmt), Some((key, footprint))) = (rt_opt, format_opt, pre_color_key) {
            {
                let clear_color = match fmt.numeric() {
                    RenderTargetNumericClass::Uint => {
                        Maxwell3dClearColor::Uint(cmd.clear_color_bits)
                    }
                    RenderTargetNumericClass::Sint => {
                        Maxwell3dClearColor::Sint(cmd.clear_color_bits.map(u32::cast_signed))
                    }
                    RenderTargetNumericClass::Float
                    | RenderTargetNumericClass::Unorm
                    | RenderTargetNumericClass::Snorm
                    | RenderTargetNumericClass::Srgb => Maxwell3dClearColor::Float(cmd.clear_color),
                };
                let snap = snapshots.iter().find(|s| s.key == key);
                let is_hit = snap.is_some_and(|s| {
                    s.dirty_on_gpu
                        || (!s.page_stamps.is_empty()
                            && ((s.region_write_epoch.is_some()
                                && bus.region_write_epoch_for_gpu_range(
                                    rt.address,
                                    ByteLen::new(footprint),
                                ) == s.region_write_epoch)
                                || bus.validate_gpu_page_epochs_for_range(
                                    rt.address,
                                    ByteLen::new(footprint),
                                    &s.page_stamps,
                                )))
                });
                let mut page_stamps = Vec::new();
                let initial_pixels = if is_hit {
                    self.resident_rt_hits.fetch_add(1, Ordering::Relaxed);
                    None
                } else {
                    self.resident_rt_misses.fetch_add(1, Ordering::Relaxed);
                    if let Ok(Some(stamps)) =
                        bus.arm_ro_gpu_range(rt.address, ByteLen::new(footprint))
                    {
                        page_stamps = stamps;
                    }
                    if is_full_rect {
                        None
                    } else {
                        Some(read_rt_pixels_from_bus(&rt, bus)?)
                    }
                };
                let vk_format = map_rt_format_to_vk(fmt);
                let region_write_epoch =
                    bus.region_write_epoch_for_gpu_range(rt.address, ByteLen::new(footprint));
                if self.config.residency_mode == GpuResidencyMode::Verify && is_full_rect {
                    color_key_for_verify = Some((key.clone(), clear_color));
                }
                color_req = Some(Box::new(WorkerResidentClearColorReq {
                    key,
                    vk_format,
                    rt_format: fmt,
                    clear_color,
                    initial_pixels,
                    clear_rect: (!is_full_rect).then_some(rect),
                    packing_meta: ResidentSurfacePackingMeta::Color {
                        rt,
                        effective_format: fmt,
                    },
                    region_write_epoch,
                    page_stamps,
                }));
            }
        }

        let mut zeta_req: Option<Box<WorkerResidentClearZetaReq>> = None;
        if let Some((key, footprint)) = pre_zeta_key {
            let zeta = cmd
                .zeta
                .ok_or(GpuExecError::InvalidSurface("maxwell3d_missing_zeta"))?;
            let zfmt = decode_supported_zeta_format(zeta.format)?;
            let host_depth_fmt = map_zeta_host_depth(zfmt)?;
            let snap = snapshots.iter().find(|s| s.key == key);
            let is_hit = snap.is_some_and(|s| {
                s.dirty_on_gpu
                    || (!s.page_stamps.is_empty()
                        && ((s.region_write_epoch.is_some()
                            && bus.region_write_epoch_for_gpu_range(
                                zeta.address,
                                ByteLen::new(footprint),
                            ) == s.region_write_epoch)
                            || bus.validate_gpu_page_epochs_for_range(
                                zeta.address,
                                ByteLen::new(footprint),
                                &s.page_stamps,
                            )))
            });
            let mut page_stamps = Vec::new();
            let (initial_depth, initial_stencil) = if is_hit {
                self.resident_rt_hits.fetch_add(1, Ordering::Relaxed);
                (None, None)
            } else {
                self.resident_rt_misses.fetch_add(1, Ordering::Relaxed);
                if let Ok(Some(stamps)) =
                    bus.arm_ro_gpu_range(zeta.address, ByteLen::new(footprint))
                {
                    page_stamps = stamps;
                }
                if is_full_rect && cmd.clear_z && (cmd.clear_s || !zfmt.has_stencil()) {
                    (None, None)
                } else {
                    let (zeta_fmt, raw_zeta, _) =
                        read_zeta_raw_with_swizzled(&zeta, bus, Some(&mut self.scratch_buffers))?;
                    let (d, s) =
                        unpack_zeta_depth_stencil(zeta_fmt, &raw_zeta, true, zfmt.has_stencil())?;
                    self.scratch_buffers.return_zeta_linear(raw_zeta);
                    (d, s)
                }
            };
            let region_write_epoch =
                bus.region_write_epoch_for_gpu_range(zeta.address, ByteLen::new(footprint));
            zeta_req = Some(Box::new(WorkerResidentClearZetaReq {
                key,
                depth_format: host_depth_fmt,
                clear_depth,
                clear_stencil,
                initial_depth,
                initial_stencil,
                clear_rect: (!is_full_rect).then_some(rect),
                packing_meta: ResidentSurfacePackingMeta::DepthStencil { zeta },
                region_write_epoch,
                page_stamps,
            }));
        }

        let color_phys = color_req.as_ref().map(|c| c.key.phys_ranges.clone());
        let zeta_phys = zeta_req.as_ref().map(|z| z.key.phys_ranges.clone());

        let (reply_tx, reply_rx) = mpsc::sync_channel(1);
        let send_res = self.ensure_worker()?.send(WorkerMsg::ResidentClear {
            target: target.clone(),
            color: color_req,
            zeta: zeta_req,
            reply: reply_tx,
        });
        if send_res.is_err() {
            self.last_vk_error = Some(String::from("vk_worker_disconnected"));
            return Err(GpuExecError::InvalidSurface("vk_worker_disconnected"));
        }
        let (color_id, zeta_id, _) = self.finish_worker_reply(reply_rx.recv())?;

        let work_seq = self.next_work_seq();
        if let (Some((img_id, _)), Some(phys)) = (color_id, color_phys) {
            bus.mark_gpu_image_producer_ranges(img_id, &phys, work_seq)?;
        }
        if let (Some((img_id, _)), Some(phys)) = (zeta_id, zeta_phys) {
            bus.mark_gpu_image_producer_ranges(img_id, &phys, work_seq)?;
        }

        if let Some((verify_key, verify_cc)) = color_key_for_verify {
            let exact_pixels = self.send_clear(target, verify_cc, None, None)?;
            if let Some((res_pixels, _)) = self.readback_resident_surface_for_verify(&verify_key)?
                && exact_pixels != res_pixels
            {
                self.rt_verify_mismatches.fetch_add(1, Ordering::Relaxed);
            }
        }
        Ok(())
    }

    fn exact_clear(
        &mut self,
        cmd: &Maxwell3dClearSnapshot,
        bus: &mut dyn GpuMemoryBus,
    ) -> Result<(), GpuExecError> {
        let req_mask = clear_color_mask(cmd);
        let any_color = req_mask != 0;
        let any_ds = cmd.clear_z || cmd.clear_s;
        if !any_color && !any_ds {
            return Ok(());
        }
        let clear_depth = cmd.clear_z.then_some(cmd.clear_depth);
        let clear_stencil = cmd.clear_s.then_some(cmd.clear_stencil.to_le_bytes()[0]);
        if !any_color {
            let zeta = cmd
                .zeta
                .ok_or(GpuExecError::InvalidSurface("maxwell3d_missing_zeta"))?;
            validate_zeta_capabilities(zeta.format, cmd.clear_z, cmd.clear_s)?;
            if cmd.clear_z && !(0.0..=1.0).contains(&cmd.clear_depth) {
                return Err(GpuExecError::InvalidSurface(
                    "maxwell3d_invalid_clear_depth",
                ));
            }
            let Some(rect) = resolve_clear_rect(
                cmd.scissor,
                cmd.window_origin,
                cmd.surface_clip,
                zeta.width,
                zeta.height,
            ) else {
                return Ok(());
            };
            let raw = prepare_zeta_clear_raw(&zeta, rect, clear_depth, clear_stencil, bus)?;
            return write_zeta_raw_to_bus(&zeta, &raw, bus);
        }
        let rt = cmd
            .rt
            .ok_or(GpuExecError::InvalidSurface("maxwell3d_clear_missing_rt"))?;
        let (pixel_width, raw_format) = rt_pixel_width_and_format(&rt)?;
        let format = raw_format.effective_with_framebuffer_srgb(cmd.framebuffer_srgb);
        if any_ds {
            validate_zeta_matches(
                cmd.zeta,
                pixel_width,
                rt.height,
                Some(rt.range),
                cmd.clear_z,
                cmd.clear_s,
                bus,
            )?;
            if cmd.clear_z && !(0.0..=1.0).contains(&cmd.clear_depth) {
                return Err(GpuExecError::InvalidSurface(
                    "maxwell3d_invalid_clear_depth",
                ));
            }
        }
        let Some(rect) = resolve_clear_rect(
            cmd.scissor,
            cmd.window_origin,
            cmd.surface_clip,
            pixel_width,
            rt.height,
        ) else {
            return Ok(());
        };
        let ds_clear = if any_ds {
            let zeta = cmd
                .zeta
                .ok_or(GpuExecError::InvalidSurface("maxwell3d_missing_zeta"))?;
            let raw = prepare_zeta_clear_raw(&zeta, rect, clear_depth, clear_stencil, bus)?;
            Some((zeta, raw))
        } else {
            None
        };
        let physical_mask = format.physical_channel_mask();
        let effective_mask = req_mask & physical_mask;
        if effective_mask != 0 {
            let clear_color = match format.numeric() {
                RenderTargetNumericClass::Uint => Maxwell3dClearColor::Uint(cmd.clear_color_bits),
                RenderTargetNumericClass::Sint => {
                    Maxwell3dClearColor::Sint(cmd.clear_color_bits.map(u32::cast_signed))
                }
                RenderTargetNumericClass::Float
                | RenderTargetNumericClass::Unorm
                | RenderTargetNumericClass::Snorm
                | RenderTargetNumericClass::Srgb => Maxwell3dClearColor::Float(cmd.clear_color),
            };
            let target = ActiveSessionKey {
                width: pixel_width,
                height: rt.height,
                formats: vec![format],
                depth_format: None,
                sample_count: Maxwell3dSampleCount::S1,
            };
            let all_channels = effective_mask == physical_mask;
            let native_pixels = if all_channels && is_full_target_rect(rect, pixel_width, rt.height)
            {
                self.send_clear(target, clear_color, None, None)?
            } else if all_channels {
                let initial = read_rt_pixels_from_bus(&rt, bus)?;
                self.send_clear(target, clear_color, Some(initial), Some(rect))?
            } else {
                if !supports_partial_clear_format(format) {
                    return Err(GpuExecError::UnsupportedOp {
                        op: "maxwell3d_partial_clear_format",
                    });
                }
                let bpp = usize::try_from(format.bytes_per_pixel())
                    .map_err(|_| GpuExecError::InvalidSurface("maxwell3d_invalid_clear_rect"))?;
                let existing = read_rt_pixels_from_bus(&rt, bus)?;
                let cleared = self.send_clear(target, clear_color, None, None)?;
                let clear_px = cleared
                    .get(..bpp)
                    .ok_or(GpuExecError::InvalidSurface("maxwell3d_vk_backend_error"))?;
                let mask = [cmd.clear_r, cmd.clear_g, cmd.clear_b, cmd.clear_a];
                merge_masked_color_rect(&existing, format, clear_px, pixel_width, rect, mask)?
            };
            write_rt_readback_to_bus(&rt, &native_pixels, bus)?;
        }
        if let Some((zeta, raw)) = ds_clear {
            write_zeta_raw_to_bus(&zeta, &raw, bus)?;
        }
        Ok(())
    }

    #[expect(
        clippy::too_many_arguments,
        clippy::too_many_lines,
        reason = "resident draw path orchestrates RT/ZETA residency, RT-as-texture, feedback copy, and Verify oracle"
    )]
    fn resident_draw(
        &mut self,
        cmd: &Maxwell3dDrawSnapshot,
        ctx: &ValidatedDrawContext,
        topology: Maxwell3dTopology,
        viewport: Maxwell3dViewport,
        scissor: Maxwell3dScissor,
        depth_state: DepthState,
        blend_states: Vec<BlendState>,
        (vs_key, vs_tr, vs_bytecode): CachedStageTranslation,
        (fs_key, fs_tr, fs_bytecode): CachedStageTranslation,
        vertex_layout: Maxwell3dVertexLayout,
        lower_left_frag_coord_height_bits: Option<u32>,
        fixed_point_size_bits: Option<u32>,
        invert_point_coord_y: bool,
        alpha_test: Option<viberden_shader::AlphaTestConfig>,
        cbufs: Vec<(ShaderStage, u32, Vec<u8>)>,
        fetched_ssbos: FetchedDrawSsbos,
        (storage_images, storage_img_writebacks, storage_img_ranges): (
            Vec<WorkerStorageImage>,
            Vec<StorageImageWriteback>,
            Vec<(viberden_gpu_core::GpuVAddrRange, bool)>,
        ),
        bus: &mut dyn GpuMemoryBus,
    ) -> Result<(), GpuExecError> {
        let need_depth =
            depth_state.test_enable || depth_state.write_enable || depth_state.bounds_test_enable;
        let need_ds = need_depth || ctx.stencil_state.enable;
        let depth_format = if need_ds {
            let z = cmd
                .zeta
                .ok_or(GpuExecError::InvalidSurface("maxwell3d_missing_zeta"))?;
            let zfmt = decode_supported_zeta_format(z.format)?;
            map_zeta_host_depth(zfmt)?
        } else {
            MaxwellDepthFormat::D32SfloatS8Uint
        };

        let target = ActiveSessionKey {
            width: ctx.pixel_width,
            height: ctx.height,
            formats: ctx.formats.clone(),
            depth_format: Some(depth_format),
            sample_count: Maxwell3dSampleCount::S1,
        };
        let mut snapshots = self.query_resident_surfaces(&target)?;

        let mut rt_keys = Vec::with_capacity(ctx.rts.len());
        let mut active_write_ranges = Vec::new();
        for (rt, fmt) in ctx.rts.iter().zip(ctx.formats.iter().copied()) {
            let (key, footprint) = build_rt_resident_key(rt, fmt, bus)?;
            active_write_ranges.extend_from_slice(&key.phys_ranges);
            rt_keys.push((key, footprint, *rt, fmt));
        }

        let zeta_key_info = if need_ds {
            let zeta = cmd
                .zeta
                .ok_or(GpuExecError::InvalidSurface("maxwell3d_missing_zeta"))?;
            let (key, footprint) = build_zeta_resident_key(&zeta, depth_format.to_vk(), bus)?;
            // Any ZETA bound as DEPTH_STENCIL_ATTACHMENT_OPTIMAL (even read-only) requires
            // FeedbackCopy when sampled by the shader to avoid layout/feedback hazard (`[B2]`).
            active_write_ranges.extend_from_slice(&key.phys_ranges);
            Some((key, footprint, zeta))
        } else {
            None
        };
        {
            let mut target_keys: Vec<&ResidentSurfaceKey> =
                rt_keys.iter().map(|(k, _, _, _)| k).collect();
            if let Some((ref zk, _, _)) = zeta_key_info {
                target_keys.push(zk);
            }
            self.pre_land_for_resident_keys(&target_keys, &mut snapshots, &target, bus)?;
        }

        let land_handle = self.land_handle();
        let mut res_tex_ctx = ResidentTexLookupCtx {
            snapshots: &snapshots,
            active_write_ranges: &active_write_ranges,
            land_handle,
            out_bindings: Vec::new(),
            out_guest_ranges: Vec::new(),
            as_tex_hits: &self.resident_rt_as_tex_hits,
            feedback_copies: &self.resident_rt_feedback_copies,
        };
        let mut normal_textures = fetch_maxwell_textures_2d_inner(
            ShaderStage::Vertex,
            &vs_tr.resources.textures_2d,
            &cmd.const_buffers[BIND_GROUP_STAGE_VERTEX],
            cmd.bindless_texture_cb_slot,
            ctx.via_header_index,
            cmd.tic_pool,
            cmd.tsc_pool,
            bus,
            Some(&mut self.texture_cache),
            Some(&self.null_texture_bindings),
            Some(&mut self.scratch_buffers),
            Some(&mut res_tex_ctx),
        )?;
        let mut fs_normal_textures = fetch_maxwell_textures_2d_inner(
            ShaderStage::Fragment,
            &fs_tr.resources.textures_2d,
            &cmd.const_buffers[BIND_GROUP_STAGE_FRAGMENT],
            cmd.bindless_texture_cb_slot,
            ctx.via_header_index,
            cmd.tic_pool,
            cmd.tsc_pool,
            bus,
            Some(&mut self.texture_cache),
            Some(&self.null_texture_bindings),
            Some(&mut self.scratch_buffers),
            Some(&mut res_tex_ctx),
        )?;
        normal_textures.append(&mut fs_normal_textures);
        let resident_tex_with_norm = res_tex_ctx.out_bindings;
        let resident_tex_ranges = res_tex_ctx.out_guest_ranges;

        check_cross_class_storage_image_aliases_with_extra_tex(
            &storage_img_ranges,
            &fetched_ssbos.ranges,
            &normal_textures,
            &resident_tex_ranges,
            &ctx.rts,
            zeta_key_info.as_ref().map(|(_, _, z)| *z),
            bus,
            &mut self.ssbo_alias_rejects,
        )?;

        let kind = resolve_worker_draw_kind(cmd, bus)?;
        let vertex_buffers = fetch_draw_vertex_buffers(&vertex_layout, cmd, &kind, bus)?;

        let (mut rasterizer_state, depth_bias) = resolve_draw_rasterizer_and_bias(
            cmd,
            topology,
            ctx.rasterizer_state,
            fixed_point_size_bits,
            invert_point_coord_y,
            alpha_test,
            lower_left_frag_coord_height_bits,
        )?;
        let (mut vs_unnorm, mut fs_unnorm) = compute_unnormalized_tex_masks(&normal_textures);
        for (binding, normalized_coords) in &resident_tex_with_norm {
            if !*normalized_coords && binding.slot < 32 {
                let bit = 1u128 << binding.slot;
                match binding.stage {
                    ShaderStage::Vertex => vs_unnorm |= bit,
                    ShaderStage::Fragment => fs_unnorm |= bit,
                    _ => {}
                }
            }
        }
        rasterizer_state.vs_unnormalized_tex_mask = vs_unnorm;
        rasterizer_state.fs_unnormalized_tex_mask = fs_unnorm;

        let is_verify = self.config.residency_mode == GpuResidencyMode::Verify;
        let mut verify_pre_rt_pixels: Vec<Vec<u8>> = Vec::new();
        let mut resident_rts = Vec::with_capacity(rt_keys.len());

        for (key, footprint, rt, fmt) in &rt_keys {
            let snap = snapshots.iter().find(|s| s.key == *key);
            let is_hit = snap.is_some_and(|s| {
                s.dirty_on_gpu
                    || (!s.page_stamps.is_empty()
                        && ((s.region_write_epoch.is_some()
                            && bus.region_write_epoch_for_gpu_range(
                                rt.address,
                                ByteLen::new(*footprint),
                            ) == s.region_write_epoch)
                            || bus.validate_gpu_page_epochs_for_range(
                                rt.address,
                                ByteLen::new(*footprint),
                                &s.page_stamps,
                            )))
            });
            let mut page_stamps = Vec::new();
            let initial_pixels = if is_hit {
                self.resident_rt_hits.fetch_add(1, Ordering::Relaxed);
                if is_verify {
                    let rb = self
                        .readback_resident_surface_for_verify(key)?
                        .map_or_else(Vec::new, |(c, _)| c);
                    verify_pre_rt_pixels.push(rb);
                }
                None
            } else {
                self.resident_rt_misses.fetch_add(1, Ordering::Relaxed);
                if let Ok(Some(stamps)) = bus.arm_ro_gpu_range(rt.address, ByteLen::new(*footprint))
                {
                    page_stamps = stamps;
                }
                let px = read_rt_pixels_from_bus(rt, bus)?;
                if is_verify {
                    verify_pre_rt_pixels.push(px.clone());
                }
                Some(px)
            };
            let vk_format = map_rt_format_to_vk(*fmt);
            let region_write_epoch =
                bus.region_write_epoch_for_gpu_range(rt.address, ByteLen::new(*footprint));
            resident_rts.push(ResidentRtAttachmentReq {
                key: key.clone(),
                vk_format,
                initial_pixels,
                packing_meta: ResidentSurfacePackingMeta::Color {
                    rt: *rt,
                    effective_format: *fmt,
                },
                region_write_epoch,
                page_stamps,
            });
        }

        let mut verify_pre_depth: Option<Vec<u8>> = None;
        let mut verify_pre_stencil: Option<Vec<u8>> = None;
        let resident_zeta = if let Some((ref key, footprint, zeta)) = zeta_key_info {
            let snap = snapshots.iter().find(|s| s.key == *key);
            let is_hit = snap.is_some_and(|s| {
                s.dirty_on_gpu
                    || (!s.page_stamps.is_empty()
                        && ((s.region_write_epoch.is_some()
                            && bus.region_write_epoch_for_gpu_range(
                                zeta.address,
                                ByteLen::new(footprint),
                            ) == s.region_write_epoch)
                            || bus.validate_gpu_page_epochs_for_range(
                                zeta.address,
                                ByteLen::new(footprint),
                                &s.page_stamps,
                            )))
            });
            let mut page_stamps = Vec::new();
            let (initial_depth, initial_stencil) = if is_hit {
                self.resident_rt_hits.fetch_add(1, Ordering::Relaxed);
                if is_verify && let Some((d, s)) = self.readback_resident_surface_for_verify(key)? {
                    verify_pre_depth = Some(d);
                    verify_pre_stencil = s;
                }
                (None, None)
            } else {
                self.resident_rt_misses.fetch_add(1, Ordering::Relaxed);
                if let Ok(Some(stamps)) =
                    bus.arm_ro_gpu_range(zeta.address, ByteLen::new(footprint))
                {
                    page_stamps = stamps;
                }
                let (zeta_fmt, raw_zeta, _) =
                    read_zeta_raw_with_swizzled(&zeta, bus, Some(&mut self.scratch_buffers))?;
                let (d, s) =
                    unpack_zeta_depth_stencil(zeta_fmt, &raw_zeta, true, zeta_fmt.has_stencil())?;
                self.scratch_buffers.return_zeta_linear(raw_zeta);
                if is_verify {
                    verify_pre_depth.clone_from(&d);
                    verify_pre_stencil.clone_from(&s);
                }
                (d, s)
            };
            let region_write_epoch =
                bus.region_write_epoch_for_gpu_range(zeta.address, ByteLen::new(footprint));
            Some(ResidentZetaAttachmentReq {
                key: key.clone(),
                depth_format,
                initial_depth,
                initial_stencil,
                packing_meta: ResidentSurfacePackingMeta::DepthStencil { zeta },
                region_write_epoch,
                page_stamps,
            })
        } else {
            None
        };

        let resident_textures: Vec<ResidentTexBinding> =
            resident_tex_with_norm.into_iter().map(|(b, _)| b).collect();

        let verify_req = if is_verify && !resident_textures.is_empty() {
            self.rt_verify_skipped.fetch_add(1, Ordering::Relaxed);
            None
        } else if is_verify {
            Some(Box::new(WorkerDrawReq {
                target: target.clone(),
                initial_rt_pixels: verify_pre_rt_pixels,
                initial_depth_d32: verify_pre_depth,
                initial_stencil_u8: verify_pre_stencil,
                readback_depth: resident_zeta.is_some() && depth_state.write_enable,
                readback_stencil: resident_zeta.is_some() && ctx.stencil_state.enable,
                readback_rt_bufs: (0..target.formats.len()).map(|_| Vec::new()).collect(),
                readback_depth_buf: None,
                readback_stencil_buf: None,
                vs_bytecode: Arc::clone(&vs_bytecode),
                vs_pretranslated: vs_key.map(|k| (k, Arc::clone(&vs_tr))),
                tcs_bytecode: None,
                tes_bytecode: None,
                gs_bytecode: None,
                fs_bytecode: Arc::clone(&fs_bytecode),
                fs_pretranslated: fs_key.map(|k| (k, Arc::clone(&fs_tr))),
                topology,
                vertex_layout: vertex_layout.clone(),
                vertex_buffers: vertex_buffers.clone(),
                cbufs: cbufs.clone(),
                ssbos: fetched_ssbos.slices.clone(),
                shared_ssbo_groups: fetched_ssbos.shared_groups.clone(),
                storage_images: storage_images.clone(),
                textures_2d: normal_textures.clone(),
                viewport,
                scissor,
                depth_state,
                stencil_state: ctx.stencil_state,
                blend_states: blend_states.clone(),
                blend_constants: cmd.blend_color_bits.map(f32::from_bits),
                depth_bias,
                rasterizer_state,
                instance_count: cmd.instance_count,
                first_instance: cmd.base_instance,
                kind: kind.clone(),
            }))
        } else {
            None
        };

        let req = Box::new(WorkerResidentDrawReq {
            target,
            rts: resident_rts,
            zeta: resident_zeta,
            resident_textures,
            normal_textures,
            vs_bytecode,
            fs_bytecode,
            vs_pretranslated: vs_key.map(|k| (k, vs_tr)),
            fs_pretranslated: fs_key.map(|k| (k, fs_tr)),
            topology,
            vertex_layout,
            vertex_buffers,
            cbufs,
            ssbos: fetched_ssbos.slices,
            shared_ssbo_groups: fetched_ssbos.shared_groups,
            storage_images,
            viewport,
            scissor,
            depth_state,
            stencil_state: ctx.stencil_state,
            blend_states,
            blend_constants: cmd.blend_color_bits.map(f32::from_bits),
            depth_bias,
            rasterizer_state,
            instance_count: cmd.instance_count,
            first_instance: cmd.base_instance,
            kind,
        });

        let (reply_tx, reply_rx) = mpsc::sync_channel(1);
        let send_res = self.ensure_worker()?.send(WorkerMsg::ResidentDraw {
            req,
            reply: reply_tx,
        });
        if send_res.is_err() {
            self.last_vk_error = Some(String::from("vk_worker_disconnected"));
            return Err(GpuExecError::InvalidSurface("vk_worker_disconnected"));
        }
        let out = self.finish_worker_reply(reply_rx.recv())?;

        let work_seq = self.next_work_seq();
        for ((img_id, _), (key, _, _, _)) in out.rt_ids.iter().zip(rt_keys.iter()) {
            bus.mark_gpu_image_producer_ranges(*img_id, &key.phys_ranges, work_seq)?;
        }
        if let (Some((img_id, _)), Some((z_key, _, _))) = (out.zeta_id, zeta_key_info.as_ref())
            && (depth_state.write_enable || ctx.stencil_state.enable)
        {
            bus.mark_gpu_image_producer_ranges(img_id, &z_key.phys_ranges, work_seq)?;
        }

        for (binding, bytes) in out.ssbo_readbacks {
            if let Some(entry) = fetched_ssbos
                .writebacks
                .iter()
                .find(|e| e.binding == binding)
            {
                let logical = bytes
                    .get(entry.sub_offset..)
                    .ok_or(GpuExecError::InvalidSurface("maxwell3d_ssbo_writeback_oob"))?;
                for_each_changed_byte_span(&entry.upload_logical, logical, |span| {
                    let range = span_to_gpu_range(entry.guest_va, &span)?;
                    let slice = logical
                        .get(span)
                        .ok_or(GpuExecError::InvalidSurface("maxwell3d_ssbo_writeback_oob"))?;
                    bus.write_gpu(range.gpu_va(), slice)
                })?;
            }
        }
        write_storage_image_readbacks_to_bus(
            &storage_img_writebacks,
            &out.storage_image_readbacks,
            bus,
        )?;

        if let Some(v_req) = verify_req {
            let (v_tx, v_rx) = mpsc::sync_channel(1);
            if self
                .ensure_worker()?
                .send(WorkerMsg::Draw {
                    req: v_req,
                    reply: v_tx,
                })
                .is_ok()
            {
                let (exact_rts, exact_depth_opt, exact_stencil_opt, _, _) =
                    self.finish_worker_reply(v_rx.recv())?;
                for ((key, _, _, _), exact_px) in rt_keys.iter().zip(exact_rts.iter()) {
                    if let Some((res_px, _)) = self.readback_resident_surface_for_verify(key)?
                        && res_px != *exact_px
                    {
                        self.rt_verify_mismatches.fetch_add(1, Ordering::Relaxed);
                    }
                }
                if let Some((ref z_key, _, _)) = zeta_key_info
                    && (depth_state.write_enable || ctx.stencil_state.enable)
                    && let Some((res_depth, res_stencil)) =
                        self.readback_resident_surface_for_verify(z_key)?
                {
                    if let Some(exact_d) = exact_depth_opt
                        && res_depth != exact_d
                    {
                        self.rt_verify_mismatches.fetch_add(1, Ordering::Relaxed);
                    }
                    if let Some(exact_s) = exact_stencil_opt
                        && res_stencil.as_ref() != Some(&exact_s)
                    {
                        self.rt_verify_mismatches.fetch_add(1, Ordering::Relaxed);
                    }
                }
            }
        }

        Ok(())
    }
}

fn build_rt_resident_key(
    rt: &Maxwell3dRenderTarget,
    format: MaxwellRtFormat,
    bus: &dyn GpuMemoryBus,
) -> Result<(ResidentSurfaceKey, u64), GpuExecError> {
    let (pixel_width, _) = rt_pixel_width_and_format(rt)?;
    let bpp = format.bytes_per_pixel();
    let row_bytes = pixel_width
        .checked_mul(bpp)
        .ok_or(GpuExecError::InvalidSurface("maxwell3d_rt_size_overflow"))?;
    let footprint = match rt.layout {
        Maxwell3dSurfaceLayout::Linear => u64::from(rt.width)
            .checked_mul(u64::from(rt.height))
            .ok_or(GpuExecError::InvalidSurface("maxwell3d_rt_size_overflow"))?,
        Maxwell3dSurfaceLayout::BlockLinear {
            block_height_log2,
            block_depth_log2,
        } => block_linear_footprint_bytes(
            row_bytes,
            rt.height,
            1,
            block_height_log2,
            block_depth_log2,
        )?
        .get(),
    };
    let mut phys_ranges = Vec::new();
    bus.resolve_gpu_physical_ranges(rt.address, ByteLen::new(footprint), &mut phys_ranges)?;
    normalize_phys_ranges(&mut phys_ranges);
    let vk_format = map_rt_format_to_vk(format);
    Ok((
        ResidentSurfaceKey {
            phys_ranges,
            width: pixel_width,
            height: rt.height,
            bpp_bytes: bpp,
            layout: ResidentSurfaceLayout::from_guest(rt.layout, rt.width),
            sample_count: Maxwell3dSampleCount::S1,
            is_depth_stencil: false,
            canonical_format: canonical_resident_color_format(vk_format),
        },
        footprint,
    ))
}

fn build_zeta_resident_key(
    zeta: &viberden_gpu_core::Maxwell3dZetaTarget,
    depth_vk_format: vk::Format,
    bus: &dyn GpuMemoryBus,
) -> Result<(ResidentSurfaceKey, u64), GpuExecError> {
    let (zfmt, row_bytes, total_usize) = validate_zeta_surface(zeta)?;
    let bpp = zfmt.bytes_per_pixel();
    let footprint = match zeta.layout {
        Maxwell3dSurfaceLayout::Linear => u64::try_from(total_usize)
            .map_err(|_| GpuExecError::InvalidSurface("maxwell3d_zeta_size_overflow"))?,
        Maxwell3dSurfaceLayout::BlockLinear {
            block_height_log2,
            block_depth_log2,
        } => block_linear_footprint_bytes(
            row_bytes,
            zeta.height,
            1,
            block_height_log2,
            block_depth_log2,
        )?
        .get(),
    };
    let mut phys_ranges = Vec::new();
    bus.resolve_gpu_physical_ranges(zeta.address, ByteLen::new(footprint), &mut phys_ranges)?;
    normalize_phys_ranges(&mut phys_ranges);
    Ok((
        ResidentSurfaceKey {
            phys_ranges,
            width: zeta.width,
            height: zeta.height,
            bpp_bytes: bpp,
            layout: ResidentSurfaceLayout::from_guest(zeta.layout, row_bytes),
            sample_count: Maxwell3dSampleCount::S1,
            is_depth_stencil: true,
            canonical_format: depth_vk_format,
        },
        footprint,
    ))
}

impl Maxwell3dDrawSink for VkMaxwell3dSink {
    fn clear(
        &mut self,
        cmd: &Maxwell3dClearSnapshot,
        bus: &mut dyn GpuMemoryBus,
    ) -> Result<(), GpuExecError> {
        self.step_rdc_capture();
        if usize::from(cmd.rt_index) >= MAX_COLOR_ATTACHMENTS || cmd.layer != 0 {
            return Err(GpuExecError::UnsupportedOp {
                op: "maxwell3d_clear_unsupported_mode",
            });
        }
        let cmd = &clear_without_missing_aspects(cmd)?;
        if self.config.residency_mode != GpuResidencyMode::Exact {
            return self.resident_clear(cmd, bus);
        }
        self.exact_clear(cmd, bus)
    }

    #[expect(
        clippy::too_many_lines,
        reason = "orchestrates full Maxwell 3D draw validation, shader cache, resource fetch, and worker submit"
    )]
    fn draw(
        &mut self,
        cmd: &Maxwell3dDrawSnapshot,
        bus: &mut dyn GpuMemoryBus,
    ) -> Result<(), GpuExecError> {
        let ctx = validate_draw_preconditions(cmd, bus)?;

        let topology = map_maxwell_topology(cmd.topology)?;
        let viewport = resolve_draw_viewport(cmd, ctx.pixel_width, ctx.height)?;
        let scissor = map_draw_scissor(
            cmd.scissor,
            cmd.window_origin,
            cmd.surface_clip,
            ctx.pixel_width,
            ctx.height,
        )?;
        let depth_state = map_draw_depth_state(cmd.depth_state)?;
        let blend_states = if ctx.rts.is_empty() {
            if self.config.residency_mode == GpuResidencyMode::Exact {
                return Err(GpuExecError::UnsupportedOp {
                    op: "maxwell3d_draw_depth_only_exact",
                });
            }
            vec![BlendState {
                color_write_mask: 0,
                ..BlendState::default()
            }]
        } else {
            map_draw_blend_states(cmd, ctx.rts.len())?
        };

        let mut vs_bytecode =
            fetch_maxwell_shader_bytecode(cmd.vertex_program.gpu_va, ShaderStage::Vertex, bus)?;
        attach_stage_jump_tables(&mut vs_bytecode, &cmd.const_buffers[0], bus)?;
        let mut fs_bytecode = if cmd.fragment_program.enabled {
            fetch_maxwell_shader_bytecode(cmd.fragment_program.gpu_va, ShaderStage::Fragment, bus)?
        } else {
            empty_fragment_shader()
        };
        attach_stage_jump_tables(&mut fs_bytecode, &cmd.const_buffers[4], bus)?;

        let invert_point_coord_y = !cmd.point_sprite_origin_top;
        let alpha_test = map_draw_alpha_test(cmd.alpha_test)?;
        let wants_dual_src = blend_states
            .iter()
            .copied()
            .any(crate::maxwell_3d::blend_state_uses_dual_source);
        let ((vs_key, vs_tr, vs_bytecode), (fs_key, fs_tr, fs_bytecode)) = self
            .translate_draw_shaders(
                cmd,
                &ctx,
                &vs_bytecode,
                &fs_bytecode,
                alpha_test,
                wants_dual_src,
            )?;
        let vertex_layout = map_maxwell_vertex_layout_for_inputs(
            &cmd.vertex_streams,
            &cmd.vertex_attribs,
            Some(&vs_tr.resources.input_attrs),
        )?;
        let lower_left_frag_coord_height_bits = resolve_lower_left_frag_coord_height_bits(
            cmd,
            ctx.height,
            &fs_tr.resources.input_attrs,
        )?;
        let fixed_point_size_bits =
            resolve_fixed_point_size_bits(topology, cmd, &vs_tr.resources.output_attrs);

        let cbufs = fetch_all_draw_cbufs(&vs_tr, &fs_tr, cmd, bus, &self.zero_cbuf_bindings)?;
        let fetched_ssbos = self.fetch_draw_ssbos_recorded(
            &vs_tr.resources.ssbos,
            &fs_tr.resources.ssbos,
            &cbufs,
            bus,
        )?;
        record_ssbo_bind_range_cap_hit(
            fetched_ssbos.any_cap_hit,
            &mut self.ssbo_bind_range_cap_hits,
            &mut self.ssbo_cap_logs,
        );
        let (storage_images, storage_img_writebacks, storage_img_ranges) =
            fetch_all_draw_storage_images(
                &vs_tr.resources.storage_images,
                &fs_tr.resources.storage_images,
                cmd,
                bus,
            )?;
        if cmd.msaa_mode != viberden_gpu_core::Maxwell3dMsaaMode::Ms1x1 {
            return Err(GpuExecError::UnsupportedOp {
                op: "maxwell3d_sink_msaa_draw",
            });
        }
        if self.config.residency_mode != GpuResidencyMode::Exact {
            return self.resident_draw(
                cmd,
                &ctx,
                topology,
                viewport,
                scissor,
                depth_state,
                blend_states,
                (vs_key, vs_tr, vs_bytecode),
                (fs_key, fs_tr, fs_bytecode),
                vertex_layout,
                lower_left_frag_coord_height_bits,
                fixed_point_size_bits,
                invert_point_coord_y,
                alpha_test,
                cbufs,
                fetched_ssbos,
                (storage_images, storage_img_writebacks, storage_img_ranges),
                bus,
            );
        }
        let textures_2d = fetch_all_draw_textures_2d(
            &vs_tr.resources.textures_2d,
            &fs_tr.resources.textures_2d,
            cmd,
            ctx.via_header_index,
            bus,
            &mut self.texture_cache,
            &self.null_texture_bindings,
            &mut self.scratch_buffers,
        )?;
        let (mut zeta_state, initial_depth_d32, initial_stencil_u8, depth_format) =
            fetch_initial_zeta_for_draw(
                cmd,
                depth_state,
                ctx.stencil_state.enable,
                ctx.pixel_width,
                ctx.height,
                bus,
                &mut self.scratch_buffers,
            )?;
        check_cross_class_storage_image_aliases(
            &storage_img_ranges,
            &fetched_ssbos.ranges,
            &textures_2d,
            &ctx.rts,
            zeta_state.as_ref().map(|(z, _, _, _)| *z),
            bus,
            &mut self.ssbo_alias_rejects,
        )?;
        let (ssbos, shared_ssbo_groups, ssbo_writebacks) = (
            fetched_ssbos.slices,
            fetched_ssbos.shared_groups,
            fetched_ssbos.writebacks,
        );

        let kind = resolve_worker_draw_kind(cmd, bus)?;
        let vertex_buffers = fetch_draw_vertex_buffers(&vertex_layout, cmd, &kind, bus)?;
        let (mut full_rt_pixels, initial_rt_pixels, mut swizzled_rt_pixels) = read_all_rt_pixels(
            &ctx.rts,
            ctx.pixel_width,
            ctx.height,
            bus,
            &mut self.scratch_buffers,
        )?;
        let target = ActiveSessionKey {
            width: ctx.pixel_width,
            height: ctx.height,
            formats: ctx.formats,
            depth_format: Some(depth_format),
            sample_count: Maxwell3dSampleCount::S1,
        };
        let (mut rasterizer_state, depth_bias) = resolve_draw_rasterizer_and_bias(
            cmd,
            topology,
            ctx.rasterizer_state,
            fixed_point_size_bits,
            invert_point_coord_y,
            alpha_test,
            lower_left_frag_coord_height_bits,
        )?;
        let (vs_unnorm, fs_unnorm) = compute_unnormalized_tex_masks(&textures_2d);
        rasterizer_state.vs_unnormalized_tex_mask = vs_unnorm;
        rasterizer_state.fs_unnormalized_tex_mask = fs_unnorm;
        let readback_rt_bufs = (0..target.formats.len())
            .map(|_| self.scratch_buffers.take_rt_linear_uninit())
            .collect();
        let readback_depth_buf = if depth_state.write_enable {
            Some(self.scratch_buffers.take_depth_readback())
        } else {
            None
        };
        let readback_stencil_buf = if ctx.stencil_state.enable {
            Some(self.scratch_buffers.take_stencil_readback())
        } else {
            None
        };
        let req = Box::new(WorkerDrawReq {
            target,
            initial_rt_pixels,
            initial_depth_d32,
            initial_stencil_u8,
            readback_depth: depth_state.write_enable,
            readback_stencil: ctx.stencil_state.enable,
            readback_rt_bufs,
            readback_depth_buf,
            readback_stencil_buf,
            vs_bytecode,
            vs_pretranslated: vs_key.map(|k| (k, vs_tr)),
            tcs_bytecode: None,
            tes_bytecode: None,
            gs_bytecode: None,
            fs_bytecode,
            fs_pretranslated: fs_key.map(|k| (k, fs_tr)),
            topology,
            vertex_layout,
            vertex_buffers,
            cbufs,
            ssbos,
            shared_ssbo_groups,
            storage_images,
            textures_2d,
            viewport,
            scissor,
            depth_state,
            stencil_state: ctx.stencil_state,
            blend_states,
            blend_constants: cmd.blend_color_bits.map(f32::from_bits),
            depth_bias,
            rasterizer_state,
            instance_count: cmd.instance_count,
            first_instance: cmd.base_instance,
            kind,
        });

        let (reply_tx, reply_rx) = mpsc::sync_channel(1);
        self.step_rdc_capture();
        let send_res = self.ensure_worker()?.send(WorkerMsg::Draw {
            req,
            reply: reply_tx,
        });
        if send_res.is_err() {
            self.last_vk_error = Some(String::from("vk_worker_disconnected"));
            return Err(GpuExecError::InvalidSurface("vk_worker_disconnected"));
        }
        let (rt_pixels_out, depth_out, stencil_out, ssbo_readbacks, storage_img_readbacks) =
            self.finish_worker_reply(reply_rx.recv())?;
        let has_target_overlap = {
            let mut spans: Vec<(u64, u64)> = Vec::with_capacity(ctx.rts.len().saturating_add(1));
            for (rt, swiz_opt) in ctx.rts.iter().zip(swizzled_rt_pixels.iter()) {
                if let Some(swiz) = swiz_opt.as_ref() {
                    let s = rt.address.get();
                    spans.push((s, s.saturating_add(u64::try_from(swiz.len()).unwrap_or(0))));
                }
            }
            if let Some((zeta, _, _, Some(swiz))) = zeta_state.as_ref() {
                let s = zeta.address.get();
                spans.push((s, s.saturating_add(u64::try_from(swiz.len()).unwrap_or(0))));
            }
            let mut overlap = false;
            for (i, &(a0, a1)) in spans.iter().enumerate() {
                for &(b0, b1) in spans.get(i.saturating_add(1)..).unwrap_or(&[]) {
                    if a0 < b1 && b0 < a1 {
                        overlap = true;
                        break;
                    }
                }
                if overlap {
                    break;
                }
            }
            overlap
        };
        if !ssbo_writebacks.is_empty() || !storage_img_writebacks.is_empty() || has_target_overlap {
            for slot in &mut swizzled_rt_pixels {
                if let Some(swiz) = slot.take() {
                    self.scratch_buffers.return_rt_swizzled(swiz);
                }
            }
            if let Some((_, _, _, swizzled_zeta)) = zeta_state.as_mut()
                && let Some(swiz) = swizzled_zeta.take()
            {
                self.scratch_buffers.return_zeta_swizzled(swiz);
            }
        }
        write_draw_readbacks_to_bus(
            &ctx.rts,
            &mut full_rt_pixels,
            &mut swizzled_rt_pixels,
            ctx.pixel_width,
            ctx.height,
            zeta_state,
            &ssbo_writebacks,
            (rt_pixels_out, depth_out, stencil_out, ssbo_readbacks),
            bus,
            &mut self.scratch_buffers,
        )?;
        write_storage_image_readbacks_to_bus(&storage_img_writebacks, &storage_img_readbacks, bus)
    }
}

pub(crate) fn span_to_gpu_range(
    guest_va: GpuVAddr,
    span: &std::ops::Range<usize>,
) -> Result<viberden_gpu_core::GpuVAddrRange, GpuExecError> {
    let span_off = u64::try_from(span.start)
        .map_err(|_| GpuExecError::InvalidSurface("maxwell3d_ssbo_size_overflow"))?;
    let span_len = u64::try_from(span.len())
        .map_err(|_| GpuExecError::InvalidSurface("maxwell3d_ssbo_size_overflow"))?;
    let dst_va = guest_va
        .get()
        .checked_add(span_off)
        .ok_or(GpuExecError::InvalidSurface("maxwell3d_ssbo_size_overflow"))?;
    viberden_gpu_core::GpuVAddrRange::new(GpuVAddr::new(dst_va), ByteLen::new(span_len))
        .map_err(|_| GpuExecError::InvalidSurface("maxwell3d_ssbo_size_overflow"))
}

type DrawReplyPayload = (
    Vec<Vec<u8>>,
    Option<Vec<u8>>,
    Option<Vec<u8>>,
    Vec<(u32, Vec<u8>)>,
);

type ZetaWritebackState = (
    viberden_gpu_core::maxwell::Maxwell3dZetaTarget,
    MaxwellZetaFormat,
    Vec<u8>,
    Option<Vec<u8>>,
);

#[expect(
    clippy::too_many_arguments,
    reason = "writes back color, depth/stencil, and SSBO readbacks with min-extent subrect merging"
)]
fn write_draw_readbacks_to_bus(
    rts: &[Maxwell3dRenderTarget],
    full_rt_pixels: &mut [Option<Vec<u8>>],
    swizzled_rt_pixels: &mut [Option<Vec<u8>>],
    fb_w: u32,
    fb_h: u32,
    zeta_state: Option<ZetaWritebackState>,
    ssbo_writebacks: &[SsboWritebackEntry],
    (rt_pixels_out, depth_out, stencil_out, ssbo_readbacks): DrawReplyPayload,
    bus: &mut dyn GpuMemoryBus,
    scratch: &mut DrawScratchBuffers,
) -> Result<(), GpuExecError> {
    for (binding, bytes) in ssbo_readbacks {
        if let Some(entry) = ssbo_writebacks.iter().find(|e| e.binding == binding) {
            // Publish ONLY changed spans inside [sub_offset..] relative to the upload snapshot:
            // never overwrites prefix [aligned_base..guest_va) (#249 [B1]), preserves concurrent
            // Guest CPU writes to untouched bytes (#257 [B1]), and streams directly without
            // allocating a `Vec<Range<usize>>` (#261 [D]).
            let logical = bytes
                .get(entry.sub_offset..)
                .ok_or(GpuExecError::InvalidSurface("maxwell3d_ssbo_writeback_oob"))?;
            for_each_changed_byte_span(&entry.upload_logical, logical, |span| {
                let range = span_to_gpu_range(entry.guest_va, &span)?;
                let slice = logical
                    .get(span)
                    .ok_or(GpuExecError::InvalidSurface("maxwell3d_ssbo_writeback_oob"))?;
                bus.write_gpu(range.gpu_va(), slice)
            })?;
        }
    }
    for (idx, ((rt, raw), full)) in rts
        .iter()
        .zip(rt_pixels_out)
        .zip(full_rt_pixels.iter_mut())
        .enumerate()
    {
        let mut pre_swizzled = swizzled_rt_pixels.get_mut(idx).and_then(Option::take);
        let (rt_w, fmt) = rt_pixel_width_and_format(rt)?;
        if rt_w == fb_w && rt.height == fb_h {
            write_rt_readback_with_swizzled_mut(rt, &raw, pre_swizzled.as_mut(), bus)?;
        } else if let Some(full_buf) = full.as_mut() {
            let bpp = usize::try_from(fmt.bytes_per_pixel()).unwrap_or(4);
            merge_linear_rect(full_buf, rt_w, &raw, fb_w, fb_h, bpp);
            write_rt_readback_with_swizzled_mut(rt, full_buf, pre_swizzled.as_mut(), bus)?;
        } else {
            write_rt_readback_with_swizzled_mut(rt, &raw, pre_swizzled.as_mut(), bus)?;
        }
        scratch.return_rt_linear(raw);
        if let Some(full_buf) = full.take() {
            scratch.return_rt_linear(full_buf);
        }
        if let Some(swiz) = pre_swizzled {
            scratch.return_rt_swizzled(swiz);
        }
    }
    if let Some((zeta, zeta_fmt, mut raw_zeta, mut swizzled_zeta)) = zeta_state {
        if depth_out.is_some() || stencil_out.is_some() {
            if zeta.width == fb_w && zeta.height == fb_h {
                pack_zeta_depth_stencil(
                    zeta_fmt,
                    &mut raw_zeta,
                    depth_out.as_deref(),
                    stencil_out.as_deref(),
                )?;
            } else {
                let (mut full_d, mut full_s) = unpack_zeta_depth_stencil(
                    zeta_fmt,
                    &raw_zeta,
                    depth_out.is_some(),
                    stencil_out.is_some(),
                )?;
                if let (Some(dst_d), Some(src_d)) = (full_d.as_mut(), depth_out.as_deref()) {
                    merge_linear_rect(dst_d, zeta.width, src_d, fb_w, fb_h, 4);
                }
                if let (Some(dst_s), Some(src_s)) = (full_s.as_mut(), stencil_out.as_deref()) {
                    merge_linear_rect(dst_s, zeta.width, src_s, fb_w, fb_h, 1);
                }
                pack_zeta_depth_stencil(
                    zeta_fmt,
                    &mut raw_zeta,
                    full_d.as_deref(),
                    full_s.as_deref(),
                )?;
            }
            write_zeta_raw_with_swizzled(&zeta, &raw_zeta, swizzled_zeta.as_mut(), bus)?;
        }
        scratch.return_zeta_linear(raw_zeta);
        if let Some(swiz) = swizzled_zeta {
            scratch.return_zeta_swizzled(swiz);
        }
    }
    if let Some(depth_buf) = depth_out {
        scratch.return_depth_readback(depth_buf);
    }
    if let Some(stencil_buf) = stencil_out {
        scratch.return_stencil_readback(stencil_buf);
    }
    Ok(())
}

fn build_vertex_input_types_from_attribs(
    vertex_attribs: &[Maxwell3dVertexAttrib],
) -> [viberden_shader::VertexInputType; 32] {
    let mut out = [viberden_shader::VertexInputType::Constant; 32];
    for attr in vertex_attribs {
        if attr.constant {
            continue;
        }
        let loc = usize::from(attr.location);
        if let Some(slot) = out.get_mut(loc)
            && let Ok(fmt) = map_maxwell_vertex_format(attr.format, attr.size, attr.bgra)
        {
            *slot = fmt.to_shader_input_type();
        }
    }
    out
}

pub(crate) const fn is_uint_vk_format(fmt: vk::Format) -> bool {
    matches!(
        fmt,
        vk::Format::R8_UINT
            | vk::Format::R8G8_UINT
            | vk::Format::R8G8B8A8_UINT
            | vk::Format::R16_UINT
            | vk::Format::R16G16_UINT
            | vk::Format::R16G16B16A16_UINT
            | vk::Format::R32_UINT
            | vk::Format::R32G32_UINT
            | vk::Format::R32G32B32_UINT
            | vk::Format::R32G32B32A32_UINT
            | vk::Format::A2B10G10R10_UINT_PACK32
            | vk::Format::A2R10G10B10_UINT_PACK32
    )
}

pub(crate) const fn is_sint_vk_format(fmt: vk::Format) -> bool {
    matches!(
        fmt,
        vk::Format::R8_SINT
            | vk::Format::R8G8_SINT
            | vk::Format::R8G8B8A8_SINT
            | vk::Format::R16_SINT
            | vk::Format::R16G16_SINT
            | vk::Format::R16G16B16A16_SINT
            | vk::Format::R32_SINT
            | vk::Format::R32G32_SINT
            | vk::Format::R32G32B32_SINT
            | vk::Format::R32G32B32A32_SINT
            | vk::Format::A2B10G10R10_SINT_PACK32
            | vk::Format::A2R10G10B10_SINT_PACK32
    )
}

// NOTE: UINT/SINT sampled texture type masks for Maxwell 3D are pending.

fn compute_unnormalized_tex_masks(textures: &[DecodedTexture2d]) -> (u128, u128) {
    let mut vs_mask = 0u128;
    let mut fs_mask = 0u128;
    for tex in textures {
        if !tex.normalized_coords && tex.slot < 128 {
            let bit = 1u128 << tex.slot;
            if tex.stage == ShaderStage::Vertex {
                vs_mask |= bit;
            } else if tex.stage == ShaderStage::Fragment {
                fs_mask |= bit;
            }
        }
    }
    (vs_mask, fs_mask)
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;
    use std::sync::atomic::Ordering;

    use ash::vk;
    use viberden_shader::TexTarget;

    use viberden_gpu_core::maxwell::{
        BlockLinearSubrect, BlockLinearSurfaceDesc, DEFAULT_MAX_SURFACE_BYTES, GpuExecError,
        GpuExecLimits, GpuMemoryBus, MAX_CONST_BUFFER_SLOTS, Maxwell3dBlendState,
        Maxwell3dClearSnapshot, Maxwell3dConstBufferBinding, Maxwell3dDepthState,
        Maxwell3dDescriptorPool, Maxwell3dDrawSink, Maxwell3dDrawSnapshot,
        Maxwell3dIndexBufferSnapshot, Maxwell3dRenderTarget, Maxwell3dScissor as CoreScissor,
        Maxwell3dShaderProgramSnapshot, Maxwell3dSurfaceClip, Maxwell3dSurfaceLayout,
        Maxwell3dVertexAttrib, Maxwell3dVertexStream, Maxwell3dViewport as CoreViewport,
        Maxwell3dViewportSnapshot, Maxwell3dWindowOrigin, Maxwell3dWindowOriginMode,
        Maxwell3dZetaTarget, MaxwellChannelExecutor, NUM_BIND_GROUP_STAGES,
        block_linear_footprint_bytes, maxwell3d_reg, swizzle_subrect, unswizzle_subrect,
    };
    use viberden_gpu_core::pipeline::GpuVAddrRange;
    use viberden_hw_spec::maxwell::{MaxwellRtFormat, i2m_reg};
    use viberden_policy::PolicySet;
    use viberden_session::ResolutionScale;
    use viberden_shader::frontend::maxwell::pack_bundles;
    use viberden_shader::{
        CbufBinding, MaxwellHeader, PixelImap, ShaderStage, Texture2dBinding,
        texture_2d_descriptor_binding,
    };
    use viberden_types::{ByteLen, ChannelHandle, GpuVAddr, WorkSeq};

    use super::{
        MAX_SHADER_CODE_BYTES, MaxwellZetaFormat, VkMaxwell3dSink, VkMaxwell3dSinkConfig,
        apply_zeta_clear_rect_ds, check_surface_limit, fetch_maxwell_shader_bytecode,
        fetch_maxwell_textures_2d, fetch_stage_cbufs, forward_branch_target, is_full_target_rect,
        map_draw_blend_state, map_draw_rasterizer_state, map_draw_scissor, map_draw_stencil_state,
        map_maxwell_blend_factor, map_maxwell_blend_op, map_maxwell_compare_op,
        map_maxwell_cull_face, map_maxwell_front_face, map_maxwell_rt_format,
        map_maxwell_stencil_op, map_maxwell_topology, map_maxwell_vertex_format,
        map_maxwell_vertex_layout, map_maxwell_viewport, merge_masked_color_rect,
        pack_zeta_depth_stencil, read_rt_pixels_from_bus, read_zeta_d32_from_bus,
        read_zeta_raw_from_bus, resolve_clear_rect, resolve_worker_draw_kind,
        rt_pixel_width_and_format, supports_partial_clear_format, unpack_zeta_depth_stencil,
        vk_err_to_exec_err, write_rt_readback_to_bus, write_zeta_d32_to_bus, write_zeta_raw_to_bus,
    };
    use crate::VkBackendError;
    use crate::maxwell_3d::{
        Maxwell3dScissor, Maxwell3dTopology, Maxwell3dVertexAttribute, Maxwell3dVertexFormat,
        Maxwell3dVertexLayout, Maxwell3dVertexStreamLayout, Maxwell3dViewport,
    };
    use crate::maxwell_3d_state::{
        BlendFactor, BlendOp, CompareOp, CullMode, FrontFace, Maxwell3dAddressMode,
        Maxwell3dFilter, Maxwell3dSamplerConfig, RasterizerState,
    };

    const PRED_PT: u64 = 7 << 16;

    fn enc_exit() -> u64 {
        (0xE300u64 << 48) | PRED_PT | 0x0F
    }

    fn enc_nop() -> u64 {
        (0x50B0u64 << 48) | PRED_PT
    }

    fn enc_bra(pred_idx: u8, negated: bool, rel_bytes: i32) -> u64 {
        let field = u64::from(pred_idx & 7) | (u64::from(negated) << 3);
        let imm24 = u64::from(rel_bytes.cast_unsigned() & 0x00FF_FFFF);
        (0xE240u64 << 48) | (imm24 << 20) | (field << 16) | 0x0F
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

    fn enc_ldc_b32(dest: u8, binding: u8, byte_off: u16) -> u64 {
        (0xEF90u64 << 48)
            | (4u64 << 48)
            | (u64::from(binding & 0x1F) << 36)
            | (u64::from(byte_off) << 20)
            | PRED_PT
            | (255u64 << 8)
            | u64::from(dest)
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

    fn build_shader_stream(header: [u8; 80], insns: &[u64]) -> Vec<u8> {
        let mut out = Vec::from(header);
        out.extend_from_slice(&pack_bundles(insns));
        out
    }

    #[derive(Default)]
    struct SparseBus {
        mem: BTreeMap<u64, u8>,
        syncpoints: Vec<u32>,
    }

    impl SparseBus {
        fn map_zero(&mut self, va: u64, len: usize) {
            for i in 0..len {
                self.mem.insert(va.wrapping_add(i as u64), 0);
            }
        }

        fn write_bytes(&mut self, va: u64, data: &[u8]) {
            for (i, &b) in data.iter().enumerate() {
                self.mem.insert(va.wrapping_add(i as u64), b);
            }
        }

        fn write_words(&mut self, va: u64, words: &[u32]) {
            for (i, &w) in words.iter().enumerate() {
                let off = u64::try_from(i).unwrap().wrapping_mul(4);
                self.write_bytes(va.wrapping_add(off), &w.to_le_bytes());
            }
        }

        fn read_bytes(&self, va: u64, len: usize) -> Vec<u8> {
            (0..len)
                .map(|i| *self.mem.get(&va.wrapping_add(i as u64)).unwrap())
                .collect()
        }
    }

    impl GpuMemoryBus for SparseBus {
        fn read_gpu(&mut self, gpu_va: GpuVAddr, dst: &mut [u8]) -> Result<(), GpuExecError> {
            let len = ByteLen::new(dst.len() as u64);
            for (i, slot) in dst.iter_mut().enumerate() {
                let addr = gpu_va.get().wrapping_add(i as u64);
                *slot = *self
                    .mem
                    .get(&addr)
                    .ok_or(GpuExecError::UnmappedGpuVa { gpu_va, len })?;
            }
            Ok(())
        }

        fn write_gpu(&mut self, gpu_va: GpuVAddr, src: &[u8]) -> Result<(), GpuExecError> {
            let len = ByteLen::new(src.len() as u64);
            for (i, &b) in src.iter().enumerate() {
                let addr = gpu_va.get().wrapping_add(i as u64);
                let slot = self
                    .mem
                    .get_mut(&addr)
                    .ok_or(GpuExecError::UnmappedGpuVa { gpu_va, len })?;
                *slot = b;
            }
            Ok(())
        }

        fn increment_syncpoint(&mut self, id: u32) -> Result<(), GpuExecError> {
            self.syncpoints.push(id);
            Ok(())
        }

        fn timestamp_ns(&self) -> u64 {
            1_000_000
        }
    }

    fn make_gpfifo_entry(addr: u64, word_count: usize) -> u64 {
        let lo = u32::try_from(addr & 0xFFFF_FFFC).unwrap();
        let hi = u32::try_from((addr >> 32) & 0xFF).unwrap();
        let len_bits = (u32::try_from(word_count).unwrap() & 0x001F_FFFF) << 10;
        u64::from(lo) | (u64::from(hi | len_bits) << 32)
    }

    fn push_one(words: &mut Vec<u32>, method: u16, arg: u32) {
        let hdr = (1u32 << 29) | (1u32 << 16) | u32::from(method);
        words.push(hdr);
        words.push(arg);
    }

    fn push_inc(words: &mut Vec<u32>, method: u16, args: &[u32]) {
        let count = u32::try_from(args.len()).unwrap();
        let hdr = (1u32 << 29) | (count << 16) | u32::from(method);
        words.push(hdr);
        words.extend_from_slice(args);
    }

    fn push_non_inc(words: &mut Vec<u32>, method: u16, args: &[u32]) {
        let count = u32::try_from(args.len()).unwrap();
        let hdr = (3u32 << 29) | (count << 16) | u32::from(method);
        words.push(hdr);
        words.extend_from_slice(args);
    }

    fn va_hi(va: u64) -> u32 {
        u32::try_from((va >> 32) & 0xFFFF_FFFF).unwrap()
    }

    fn va_lo(va: u64) -> u32 {
        u32::try_from(va & 0xFFFF_FFFF).unwrap()
    }

    fn encode_f32s(vals: &[f32]) -> Vec<u8> {
        let mut out = Vec::with_capacity(vals.len().saturating_mul(4));
        for &v in vals {
            out.extend_from_slice(&v.to_le_bytes());
        }
        out
    }

    fn make_tic_a8b8g8r8(
        addr: u64,
        width: u32,
        height: u32,
        is_block_linear: bool,
        pitch_or_block_h: u32,
        tex_type: u32,
    ) -> [u32; 8] {
        // format=0x08 (A8B8G8R8), comp=[Unorm(2);4], swizzle=[R(2),G(3),B(4),A(5)]
        let w0 = 0x08u32
            | (2 << 7)
            | (2 << 10)
            | (2 << 13)
            | (2 << 16)
            | (2 << 19)
            | (3 << 22)
            | (4 << 25)
            | (5 << 28);
        let w1 = va_lo(addr);
        let hdr_ver = if is_block_linear { 3u32 } else { 2u32 };
        let w2 = (va_hi(addr) & 0xFFFF) | (hdr_ver << 21);
        let w3 = if is_block_linear {
            (pitch_or_block_h & 7) << 3
        } else {
            (pitch_or_block_h >> 5) & 0xFFFF
        };
        let w4 = (width.wrapping_sub(1) & 0xFFFF) | ((tex_type & 0xF) << 23);
        let w5 = (height.wrapping_sub(1) & 0xFFFF) | (1 << 31);
        [w0, w1, w2, w3, w4, w5, 0, 0]
    }

    fn make_tsc(wrap_u: u32, wrap_v: u32, mag: u32, min: u32) -> [u32; 8] {
        let w0 = (wrap_u & 7) | ((wrap_v & 7) << 3) | (2 << 6);
        let w1 = (mag & 3) | ((min & 3) << 4) | (1 << 6);
        [w0, w1, 0, 0, 0, 0, 0, 0]
    }

    fn encode_vertex_attrib(location: u8, stream: u8, offset: u16, size: u8, format: u8) -> u32 {
        let _ = location;
        u32::from(stream & 0x1F)
            | (u32::from(offset & 0x3FFF) << 7)
            | (u32::from(size & 0x3F) << 21)
            | (u32::from(format & 0x07) << 27)
    }

    fn push_bind_rt0(
        words: &mut Vec<u32>,
        addr: u64,
        width_or_pitch: u32,
        height: u32,
        format: u32,
        tile_mode: u32,
    ) {
        push_inc(
            words,
            maxwell3d_reg::RT_BASE,
            &[
                va_hi(addr),
                va_lo(addr),
                width_or_pitch,
                height,
                format,
                tile_mode,
                1,
            ],
        );
        push_one(words, maxwell3d_reg::RT_CONTROL, 1);
    }

    fn push_bind_viewport(words: &mut Vec<u32>, w: u32, h: u32) {
        let half_w = f32::from(u16::try_from(w).unwrap()) * 0.5;
        let half_h = f32::from(u16::try_from(h).unwrap()) * 0.5;
        push_inc(
            words,
            maxwell3d_reg::VIEWPORT_TRANSFORM_BASE,
            &[
                half_w.to_bits(),
                half_h.to_bits(),
                1.0f32.to_bits(),
                half_w.to_bits(),
                half_h.to_bits(),
                0.0f32.to_bits(),
            ],
        );
        push_inc(
            words,
            maxwell3d_reg::VIEWPORT_BASE,
            &[w << 16, h << 16, 0.0f32.to_bits(), 1.0f32.to_bits()],
        );
    }

    fn push_programs_and_vb(
        words: &mut Vec<u32>,
        prog_base: u64,
        vs_off: u32,
        fs_off: u32,
        vb_va: u64,
        vb_len: usize,
        stride: u32,
    ) {
        push_inc(
            words,
            maxwell3d_reg::PROGRAM_REGION_BASE,
            &[va_hi(prog_base), va_lo(prog_base)],
        );
        push_inc(words, maxwell3d_reg::PIPELINES_BASE + 0x10, &[1, vs_off]);
        push_inc(words, maxwell3d_reg::PIPELINES_BASE + 0x50, &[1, fs_off]);
        push_inc(
            words,
            maxwell3d_reg::VERTEX_STREAMS_BASE,
            &[(1 << 12) | stride, va_hi(vb_va), va_lo(vb_va)],
        );
        let vb_limit = vb_va
            .wrapping_add(u64::try_from(vb_len).unwrap())
            .wrapping_sub(1);
        push_inc(
            words,
            maxwell3d_reg::VERTEX_STREAM_LIMITS_BASE,
            &[va_hi(vb_limit), va_lo(vb_limit)],
        );
    }

    fn bl_full_rect(width_bytes: u32, height: u32) -> BlockLinearSubrect {
        BlockLinearSubrect {
            surface: BlockLinearSurfaceDesc {
                width_bytes,
                height,
                depth: 1,
                block_height_log2: 0,
                block_depth_log2: 0,
            },
            origin_x_bytes: 0,
            origin_y: 0,
            origin_z: 0,
            extent_x_bytes: width_bytes,
            num_lines: height,
            pitch_linear: width_bytes,
            reverse_linear_rows: false,
        }
    }

    #[test]
    fn mapping_helpers_cover_all_valid_and_fail_closed_codes() {
        assert_eq!(
            map_maxwell_rt_format(0xD5),
            Ok(MaxwellRtFormat::A8B8G8R8Unorm)
        );
        assert_eq!(
            map_maxwell_rt_format(0xCF),
            Ok(MaxwellRtFormat::A8R8G8B8Unorm)
        );
        assert_eq!(map_maxwell_rt_format(0xE4), Ok(MaxwellRtFormat::R32Uint));
        assert_eq!(
            map_maxwell_rt_format(0x00),
            Err(GpuExecError::UnsupportedOp {
                op: "maxwell3d_rt_format"
            })
        );

        assert_eq!(map_maxwell_topology(0), Ok(Maxwell3dTopology::PointList));
        assert_eq!(map_maxwell_topology(1), Ok(Maxwell3dTopology::LineList));
        assert_eq!(map_maxwell_topology(3), Ok(Maxwell3dTopology::LineStrip));
        assert_eq!(map_maxwell_topology(4), Ok(Maxwell3dTopology::TriangleList));
        assert_eq!(
            map_maxwell_topology(5),
            Ok(Maxwell3dTopology::TriangleStrip)
        );
        assert_eq!(
            map_maxwell_topology(2),
            Err(GpuExecError::UnsupportedOp {
                op: "maxwell3d_topology"
            })
        );

        let cmp_cases = [
            (1, 0x200, CompareOp::Never),
            (2, 0x201, CompareOp::Less),
            (3, 0x202, CompareOp::Equal),
            (4, 0x203, CompareOp::LessOrEqual),
            (5, 0x204, CompareOp::Greater),
            (6, 0x205, CompareOp::NotEqual),
            (7, 0x206, CompareOp::GreaterOrEqual),
            (8, 0x207, CompareOp::Always),
        ];
        for (d3d, gl, expected) in cmp_cases {
            assert_eq!(map_maxwell_compare_op(d3d), Ok(expected));
            assert_eq!(map_maxwell_compare_op(gl), Ok(expected));
        }
        assert!(map_maxwell_compare_op(0).is_err());
        assert!(map_maxwell_compare_op(9).is_err());

        let bop_cases = [
            (1, 0x8006, BlendOp::Add),
            (2, 0x800A, BlendOp::Subtract),
            (3, 0x800B, BlendOp::ReverseSubtract),
            (4, 0x8007, BlendOp::Min),
            (5, 0x8008, BlendOp::Max),
        ];
        for (d3d, gl, expected) in bop_cases {
            assert_eq!(map_maxwell_blend_op(d3d), Ok(expected));
            assert_eq!(map_maxwell_blend_op(gl), Ok(expected));
        }
        assert!(map_maxwell_blend_op(0).is_err());
        assert!(map_maxwell_blend_op(0x8009).is_err());

        let bf_cases = [
            (0x1, 0x4000, BlendFactor::Zero),
            (0x2, 0x4001, BlendFactor::One),
            (0x3, 0x4300, BlendFactor::SrcColor),
            (0x4, 0x4301, BlendFactor::OneMinusSrcColor),
            (0x5, 0x4302, BlendFactor::SrcAlpha),
            (0x6, 0x4303, BlendFactor::OneMinusSrcAlpha),
            (0x7, 0x4304, BlendFactor::DstAlpha),
            (0x8, 0x4305, BlendFactor::OneMinusDstAlpha),
            (0x9, 0x4306, BlendFactor::DstColor),
            (0xA, 0x4307, BlendFactor::OneMinusDstColor),
        ];
        for (d3d, gl, expected) in bf_cases {
            assert_eq!(map_maxwell_blend_factor(d3d), Ok(expected));
            assert_eq!(map_maxwell_blend_factor(gl), Ok(expected));
        }
        assert!(map_maxwell_blend_factor(0).is_err());
        assert!(map_maxwell_blend_factor(0x4309).is_err());
    }

    #[test]
    #[expect(
        clippy::too_many_lines,
        reason = "covers vertex layout and viewport mapping parity cases"
    )]
    fn vertex_layout_and_viewport_mapping_validate_and_fail_closed() {
        assert_eq!(
            map_maxwell_vertex_layout(&[], &[]),
            Ok(Maxwell3dVertexLayout::default())
        );

        let stream0 = Maxwell3dVertexStream {
            index: 0,
            gpu_va: GpuVAddr::new(0x1000),
            limit: GpuVAddr::new(0x1FFF),
            stride: 40,
            instanced: false,
            divisor: 0,
            range: GpuVAddrRange::new(GpuVAddr::new(0x1000), ByteLen::new(0x1000)).unwrap(),
        };
        let attribs = vec![
            Maxwell3dVertexAttrib {
                location: 0,
                stream: 0,
                offset: 0,
                size: 0x12,
                format: 7,
                constant: false,
                bgra: false,
            },
            Maxwell3dVertexAttrib {
                location: 1,
                stream: 0,
                offset: 4,
                size: 0x04,
                format: 7,
                constant: false,
                bgra: false,
            },
            Maxwell3dVertexAttrib {
                location: 2,
                stream: 0,
                offset: 12,
                size: 0x02,
                format: 7,
                constant: false,
                bgra: false,
            },
            Maxwell3dVertexAttrib {
                location: 3,
                stream: 0,
                offset: 24,
                size: 0x01,
                format: 7,
                constant: false,
                bgra: false,
            },
        ];
        let layout = map_maxwell_vertex_layout(&[stream0], &attribs).unwrap();
        assert_eq!(
            layout.streams,
            vec![Maxwell3dVertexStreamLayout::vertex(0, 40)]
        );
        assert_eq!(
            layout.attributes,
            vec![
                Maxwell3dVertexAttribute {
                    location: 0,
                    binding: 0,
                    format: Maxwell3dVertexFormat::Float1,
                    offset: 0
                },
                Maxwell3dVertexAttribute {
                    location: 1,
                    binding: 0,
                    format: Maxwell3dVertexFormat::Float2,
                    offset: 4
                },
                Maxwell3dVertexAttribute {
                    location: 2,
                    binding: 0,
                    format: Maxwell3dVertexFormat::Float3,
                    offset: 12
                },
                Maxwell3dVertexAttribute {
                    location: 3,
                    binding: 0,
                    format: Maxwell3dVertexFormat::Float4,
                    offset: 24
                },
            ]
        );

        // Disabled (constant / is_fixed) slots are ignored, even with no bound streams or
        // arbitrary stream/bgra/format bits; active attributes keep strict fail-closed checks.
        let disabled = Maxwell3dVertexAttrib {
            location: 15,
            stream: 3,
            offset: 0,
            size: 0x1F,
            format: 1,
            constant: true,
            bgra: true,
        };
        assert_eq!(
            map_maxwell_vertex_layout(&[], &[disabled]),
            Ok(Maxwell3dVertexLayout::default())
        );
        let mixed = [attribs[0], disabled];
        let mixed_layout = map_maxwell_vertex_layout(&[stream0], &mixed).unwrap();
        assert_eq!(
            mixed_layout.streams,
            vec![Maxwell3dVertexStreamLayout::vertex(0, 40)]
        );
        assert_eq!(
            mixed_layout.attributes,
            vec![Maxwell3dVertexAttribute {
                location: 0,
                binding: 0,
                format: Maxwell3dVertexFormat::Float1,
                offset: 0,
            }]
        );
        // Residual attribute at location 1 on missing stream 5 is ignored when VS only reads location 0.
        let residual = Maxwell3dVertexAttrib {
            location: 1,
            stream: 5,
            offset: 0,
            size: 0x04,
            format: 2,
            bgra: false,
            constant: false,
        };
        let filtered = super::map_maxwell_vertex_layout_for_inputs(
            &[stream0],
            &[attribs[0], residual],
            Some(&[viberden_shader::AttrId::Generic(0, 0)]),
        )
        .unwrap();
        assert_eq!(filtered.attributes.len(), 1);
        assert_eq!(filtered.attributes[0].location, 0);

        // Missing stream, instanced with divisor != 1 (including 0 and 2), bgra on float, and
        // unsupported format/size all fail closed; instanced + divisor == 1 maps to Instance.
        assert!(map_maxwell_vertex_layout(&[], &attribs).is_err());
        let mut inst_stream = stream0;
        inst_stream.instanced = true;
        inst_stream.divisor = 1;
        let inst_layout = map_maxwell_vertex_layout(&[inst_stream], &attribs[..1]).unwrap();
        assert_eq!(
            inst_layout.streams,
            vec![Maxwell3dVertexStreamLayout::instance(0, 40)]
        );
        for bad_div in [0u32, 2] {
            let mut bad_stream = stream0;
            bad_stream.instanced = true;
            bad_stream.divisor = bad_div;
            assert_eq!(
                map_maxwell_vertex_layout(&[bad_stream], &attribs),
                Err(GpuExecError::UnsupportedOp {
                    op: "maxwell3d_vertex_divisor"
                })
            );
        }
        let mut bad = attribs[0];
        bad.stream = 1;
        assert!(map_maxwell_vertex_layout(&[stream0], &[bad]).is_err());
        bad.stream = 0;
        bad.bgra = true;
        assert!(map_maxwell_vertex_layout(&[stream0], &[bad]).is_err());
        bad.bgra = false;
        bad.format = 1;
        assert!(map_maxwell_vertex_layout(&[stream0], &[bad]).is_err());
    }

    #[test]
    fn map_maxwell_vertex_format_covers_float_compatible_and_rejects_integers() {
        use Maxwell3dVertexFormat as V;
        for (fmt, sz, bgra, expected) in [
            (7, 0x12, false, V::Float1),
            (7, 0x04, false, V::Float2),
            (7, 0x02, false, V::Float3),
            (7, 0x01, false, V::Float4),
            (7, 0x0F, false, V::Half2),
            (7, 0x03, false, V::Half4),
            (2, 0x1D, false, V::Unorm8x1),
            (2, 0x18, false, V::Unorm8x2),
            (2, 0x0A, false, V::Unorm8x4),
            (2, 0x0A, true, V::Bgra8Unorm),
            (2, 0x1B, false, V::Unorm16x1),
            (2, 0x0F, false, V::Unorm16x2),
            (2, 0x03, false, V::Unorm16x4),
            (1, 0x0A, false, V::Snorm8x4),
            (1, 0x0F, false, V::Snorm16x2),
            (1, 0x03, false, V::Snorm16x4),
        ] {
            assert_eq!(
                map_maxwell_vertex_format(fmt, sz, bgra),
                Ok(expected),
                "({fmt}, 0x{sz:x}, {bgra})"
            );
        }
        // Integer attribute formats (UInt = 4, SInt = 3) map to Uint/Sint vertex formats.
        for (fmt, sz, expected) in [
            (4, 0x12, V::Uint32x1),
            (4, 0x0A, V::Uint8x4),
            (3, 0x12, V::Sint32x1),
            (3, 0x03, V::Sint16x4),
        ] {
            assert_eq!(
                map_maxwell_vertex_format(fmt, sz, false),
                Ok(expected),
                "({fmt}, 0x{sz:x})"
            );
        }
    }

    #[test]
    fn viewport_mapping_validates_and_fails_closed() {
        let upper = Maxwell3dWindowOrigin::default();
        let lower = Maxwell3dWindowOrigin {
            mode: Maxwell3dWindowOriginMode::LowerLeft,
            flip_y: false,
        };
        let clip_12 = Maxwell3dSurfaceClip {
            x: 0,
            width: 16,
            y: 0,
            height: 12,
        };
        let vp = Maxwell3dViewportSnapshot {
            scale: [8.0, 4.0, 1.0],
            translate: [10.0, 6.0, 0.0],
            clip: CoreViewport {
                x: 0,
                width: 16,
                y: 0,
                height: 8,
                depth_near_bits: 0.0f32.to_bits(),
                depth_far_bits: 1.0f32.to_bits(),
                clip_control: viberden_gpu_core::Maxwell3dViewportClipControl::default(),
            },
        };
        assert_eq!(
            map_maxwell_viewport(&vp, upper, clip_12),
            Ok(Maxwell3dViewport {
                x: 2.0,
                y: 2.0,
                width: 16.0,
                height: 8.0,
                min_depth: 0.0,
                max_depth: 1.0,
            })
        );
        // Asymmetric sub-viewport in LowerLeft mode: raw_y = 2.0, raw_h = 8.0, clip_h = 12.0
        // => y = 12.0 - 2.0 = 10.0, height = -8.0.
        assert_eq!(
            map_maxwell_viewport(&vp, lower, clip_12),
            Ok(Maxwell3dViewport {
                x: 2.0,
                y: 10.0,
                width: 16.0,
                height: -8.0,
                min_depth: 0.0,
                max_depth: 1.0,
            })
        );
        // Negative scale_y (Y-flipped viewport, standard for deko3d / GL):
        // UpperLeft -> negative height; LowerLeft -> flips back to positive height.
        let mut flipped_vp = vp;
        flipped_vp.scale[1] = -4.0;
        flipped_vp.translate[1] = 4.0;
        assert_eq!(
            map_maxwell_viewport(&flipped_vp, upper, clip_12),
            Ok(Maxwell3dViewport {
                x: 2.0,
                y: 8.0,
                width: 16.0,
                height: -8.0,
                min_depth: 0.0,
                max_depth: 1.0,
            })
        );
        assert_eq!(
            map_maxwell_viewport(&flipped_vp, lower, clip_12),
            Ok(Maxwell3dViewport {
                x: 2.0,
                y: 4.0,
                width: 16.0,
                height: 8.0,
                min_depth: 0.0,
                max_depth: 1.0,
            })
        );
        let mut vp_zero = vp;
        vp_zero.scale[0] = 0.0;
        assert_eq!(
            map_maxwell_viewport(&vp_zero, upper, clip_12)
                .unwrap()
                .width,
            1.0
        );
        vp_zero = vp;
        vp_zero.scale[1] = 0.0;
        assert_eq!(
            map_maxwell_viewport(&vp_zero, upper, clip_12)
                .unwrap()
                .height,
            1.0
        );
        let mut nan_vp = vp;
        nan_vp.scale[1] = f32::NAN;
        assert!(map_maxwell_viewport(&nan_vp, upper, clip_12).is_err());
        nan_vp = vp;
        nan_vp.scale[0] = f32::NAN;
        assert!(map_maxwell_viewport(&nan_vp, upper, clip_12).is_err());
        nan_vp = vp;
        nan_vp.clip.depth_near_bits = f32::NAN.to_bits();
        assert!(map_maxwell_viewport(&nan_vp, upper, clip_12).is_err());
        nan_vp = vp;
        nan_vp.clip.depth_far_bits = f32::NAN.to_bits();
        assert!(map_maxwell_viewport(&nan_vp, upper, clip_12).is_err());

        let mut clamped_vp = vp;
        clamped_vp.clip.depth_near_bits = (-0.1f32).to_bits();
        clamped_vp.clip.depth_far_bits = 1.5f32.to_bits();
        let mapped_clamped = map_maxwell_viewport(&clamped_vp, upper, clip_12).unwrap();
        assert_eq!(mapped_clamped.min_depth, 0.0);
        assert_eq!(mapped_clamped.max_depth, 1.0);
        clamped_vp.clip.depth_near_bits = (-f32::INFINITY).to_bits();
        clamped_vp.clip.depth_far_bits = f32::INFINITY.to_bits();
        let mapped_inf = map_maxwell_viewport(&clamped_vp, upper, clip_12).unwrap();
        assert_eq!(mapped_inf.min_depth, 0.0);
        assert_eq!(mapped_inf.max_depth, 1.0);
    }

    #[test]
    fn shader_fetcher_handles_bra_unmapped_tail_and_fail_closed_cases() {
        let mut bus = SparseBus::default();
        // Zero VA and unmapped VA fail closed.
        assert!(
            fetch_maxwell_shader_bytecode(GpuVAddr::ZERO, ShaderStage::Vertex, &mut bus).is_err()
        );
        assert!(
            fetch_maxwell_shader_bytecode(GpuVAddr::new(0x1000), ShaderStage::Vertex, &mut bus)
                .is_err()
        );

        // Stage mismatch fails closed.
        let fs_hdr = MaxwellHeader::synthetic_fragment(&[], 0xF, false);
        let fs_stream = build_shader_stream(fs_hdr, &[enc_exit()]);
        bus.write_bytes(0x2000, &fs_stream);
        assert!(
            fetch_maxwell_shader_bytecode(GpuVAddr::new(0x2000), ShaderStage::Vertex, &mut bus)
                .is_err()
        );
        assert_eq!(
            fetch_maxwell_shader_bytecode(GpuVAddr::new(0x2000), ShaderStage::Fragment, &mut bus)
                .unwrap(),
            fs_stream
        );

        // Forward BRA jumping past an earlier EXIT continues fetching through the target EXIT.
        // Bundle 0: slot0(off=8)=BRA +24 -> target 40 (bundle 1 slot0), slot1(off=16)=EXIT, slot2(off=24)=NOP
        // Bundle 1: slot0(off=40)=NOP, slot1(off=48)=EXIT
        let vs_hdr = MaxwellHeader::synthetic_vertex(&[], 0xF, &[]);
        let bra_stream = build_shader_stream(
            vs_hdr,
            &[
                enc_bra(0, false, 24),
                enc_exit(),
                enc_nop(),
                enc_nop(),
                enc_exit(),
            ],
        );
        bus.write_bytes(0x4000, &bra_stream);
        assert_eq!(
            fetch_maxwell_shader_bytecode(GpuVAddr::new(0x4000), ShaderStage::Vertex, &mut bus)
                .unwrap(),
            bra_stream
        );

        // Forward BRA targeting unmapped memory after an earlier EXIT stops cleanly on unmapped bundle.
        let unmapped_tail_stream =
            build_shader_stream(vs_hdr, &[enc_bra(0, false, 64), enc_exit(), enc_nop()]);
        bus.write_bytes(0x6000, &unmapped_tail_stream);
        assert_eq!(
            fetch_maxwell_shader_bytecode(GpuVAddr::new(0x6000), ShaderStage::Vertex, &mut bus)
                .unwrap(),
            unmapped_tail_stream
        );

        // Missing EXIT within ceiling fails closed.
        let mut no_exit = Vec::from(vs_hdr);
        let bundle_count = usize::try_from(MAX_SHADER_CODE_BYTES / 32).unwrap();
        let nop_bundle = pack_bundles(&[enc_nop(), enc_nop(), enc_nop()]);
        for _ in 0..bundle_count {
            no_exit.extend_from_slice(&nop_bundle);
        }
        bus.write_bytes(0x10_0000, &no_exit);
        assert!(
            fetch_maxwell_shader_bytecode(GpuVAddr::new(0x10_0000), ShaderStage::Vertex, &mut bus)
                .is_err()
        );
    }

    #[test]
    fn texture_fetcher_and_rt_readback_cover_pitch_block_linear_and_fail_closed() {
        let mut bus = SparseBus::default();
        let (cb_va, header_va, sampler_va, pitch_tex_va, bl_tex_va) =
            (0x1000u64, 0x2000u64, 0x3000u64, 0x4000u64, 0x8000u64);

        let px: Vec<u8> = vec![
            10, 20, 30, 255, 40, 50, 60, 255, // row 0
            70, 80, 90, 255, 100, 110, 120, 255, // row 1
        ];
        bus.map_zero(pitch_tex_va, 64);
        bus.write_bytes(pitch_tex_va, &px[0..8]);
        bus.write_bytes(pitch_tex_va + 32, &px[8..16]);

        let bl_foot =
            usize::try_from(block_linear_footprint_bytes(8, 2, 1, 0, 0).unwrap().get()).unwrap();
        let mut tiled = vec![0u8; bl_foot];
        swizzle_subrect(&mut tiled, &px, bl_full_rect(8, 2)).unwrap();
        bus.write_bytes(bl_tex_va, &tiled);

        bus.write_words(
            header_va,
            &make_tic_a8b8g8r8(pitch_tex_va, 2, 2, false, 32, 1),
        );
        bus.write_words(
            header_va + 32,
            &make_tic_a8b8g8r8(bl_tex_va, 2, 2, true, 0, 7),
        );
        bus.write_words(sampler_va, &make_tsc(0, 1, 1, 2));
        bus.write_words(sampler_va + 32, &make_tsc(2, 0, 2, 1));
        let mut bad_tsc = make_tsc(3, 0, 1, 1);
        bad_tsc[4] = 0.5_f32.to_bits(); // non-standard custom border color fails closed
        bus.write_words(sampler_va + 64, &bad_tsc);
        bus.write_words(cb_va, &[0u32, 1u32 | (1u32 << 20), 2u32 << 20]);

        let mut cbufs = [None; MAX_CONST_BUFFER_SLOTS];
        cbufs[0] = Some(Maxwell3dConstBufferBinding {
            address: GpuVAddr::new(cb_va),
            size: 16,
        });
        let header_pool = Maxwell3dDescriptorPool {
            address: GpuVAddr::new(header_va),
            limit: 4,
        };
        let sampler_pool = Maxwell3dDescriptorPool {
            address: GpuVAddr::new(sampler_va),
            limit: 4,
        };
        let b0 = texture_2d_descriptor_binding(ShaderStage::Fragment, 0);
        let b1 = texture_2d_descriptor_binding(ShaderStage::Fragment, 1);
        let t2d = |binding, cbuf_byte_offset| Texture2dBinding {
            binding,
            cbuf_binding: None,
            cbuf_byte_offset,
            target: TexTarget::Color2D,
        };

        let decoded = fetch_maxwell_textures_2d(
            ShaderStage::Fragment,
            &[t2d(b0, 0), t2d(b1, 4)],
            &cbufs,
            0,
            false,
            header_pool,
            sampler_pool,
            &mut bus,
        )
        .unwrap();
        assert_eq!(decoded.len(), 2);
        assert_eq!(decoded[0].slot, 0);
        assert_eq!(&*decoded[0].pixels, px.as_slice());
        assert_eq!(
            decoded[0].sampler,
            Maxwell3dSamplerConfig {
                min_filter: Maxwell3dFilter::Linear,
                mag_filter: Maxwell3dFilter::Nearest,
                address_u: Maxwell3dAddressMode::Repeat,
                address_v: Maxwell3dAddressMode::MirroredRepeat,
                address_w: Maxwell3dAddressMode::ClampToEdge,
                max_lod_bits: 0.25_f32.to_bits(),
                ..Maxwell3dSamplerConfig::default()
            }
        );
        assert_eq!(decoded[1].slot, 1);
        assert_eq!(&*decoded[1].pixels, px.as_slice());
        assert_eq!(
            decoded[1].sampler,
            Maxwell3dSamplerConfig {
                min_filter: Maxwell3dFilter::Nearest,
                mag_filter: Maxwell3dFilter::Linear,
                address_u: Maxwell3dAddressMode::ClampToEdge,
                address_v: Maxwell3dAddressMode::Repeat,
                address_w: Maxwell3dAddressMode::ClampToEdge,
                max_lod_bits: 0.25_f32.to_bits(),
                ..Maxwell3dSamplerConfig::default()
            }
        );

        let single_b0 = |off: u32| [t2d(b0, off)];
        assert!(
            fetch_maxwell_textures_2d(
                ShaderStage::Fragment,
                &single_b0(8),
                &cbufs,
                0,
                false,
                header_pool,
                sampler_pool,
                &mut bus,
            )
            .is_err()
        );
        assert!(
            fetch_maxwell_textures_2d(
                ShaderStage::Fragment,
                &single_b0(0),
                &cbufs,
                1,
                false,
                header_pool,
                sampler_pool,
                &mut bus,
            )
            .is_err()
        );
        let oob_null = fetch_maxwell_textures_2d(
            ShaderStage::Fragment,
            &single_b0(4),
            &cbufs,
            0,
            false,
            Maxwell3dDescriptorPool {
                address: GpuVAddr::new(header_va),
                limit: 0,
            },
            sampler_pool,
            &mut bus,
        )
        .unwrap();
        assert_eq!(oob_null.len(), 1);
        assert_eq!((oob_null[0].width, oob_null[0].height), (1, 1));
        assert_eq!(oob_null[0].pixels.as_ref(), &[0u8, 0, 0, 0]);

        let rt_va = 0x2_0000u64;
        bus.map_zero(rt_va, 16);
        let rt_lin = Maxwell3dRenderTarget {
            slot: 0,
            address: GpuVAddr::new(rt_va),
            width: 8,
            height: 2,
            depth: 1,
            format: 0xCF,
            layout: Maxwell3dSurfaceLayout::Linear,
            range: GpuVAddrRange::new(GpuVAddr::new(rt_va), ByteLen::new(16)).unwrap(),
        };
        write_rt_readback_to_bus(&rt_lin, &px, &mut bus).unwrap();
        assert_eq!(bus.read_bytes(rt_va, 4), vec![10, 20, 30, 255]);
        assert!(write_rt_readback_to_bus(&rt_lin, &px[..12], &mut bus).is_err());
    }

    fn sample_draw_snapshot(rt: Maxwell3dRenderTarget) -> Maxwell3dDrawSnapshot {
        Maxwell3dDrawSnapshot {
            rt0: Some(rt),
            render_targets: vec![Some(rt)],
            zeta: None,
            viewport: Maxwell3dViewportSnapshot {
                scale: [2.0, 2.0, 1.0],
                translate: [2.0, 2.0, 0.0],
                clip: CoreViewport {
                    x: 0,
                    width: 4,
                    y: 0,
                    height: 4,
                    depth_near_bits: 0.0f32.to_bits(),
                    depth_far_bits: 1.0f32.to_bits(),
                    clip_control: viberden_gpu_core::Maxwell3dViewportClipControl::default(),
                },
            },
            viewport_swizzle_raw: 0x6420,
            viewport_scale_offset_enable: true,
            depth_mode_minus_one_to_one: false,
            scissor: CoreScissor {
                enabled: false,
                min_x: 0,
                max_x: 0,
                min_y: 0,
                max_y: 0,
            },
            depth_state: Maxwell3dDepthState {
                test_enable: false,
                write_enable: false,
                compare_func: 2,
                bounds_test_enable: false,
                bounds_min_bits: 0,
                bounds_max_bits: 1.0_f32.to_bits(),
            },
            alpha_test: viberden_gpu_core::maxwell::Maxwell3dAlphaTestState::default(),
            stencil_state: viberden_gpu_core::maxwell::Maxwell3dStencilState::default(),
            blend_state: Maxwell3dBlendState {
                enable: false,
                color_op: 1,
                src_color_factor: 2,
                dst_color_factor: 1,
                alpha_op: 1,
                src_alpha_factor: 2,
                dst_alpha_factor: 1,
                color_write_mask: 0x0F,
            },
            blend_states: [Maxwell3dBlendState {
                enable: false,
                color_op: 1,
                src_color_factor: 2,
                dst_color_factor: 1,
                alpha_op: 1,
                src_alpha_factor: 2,
                dst_alpha_factor: 1,
                color_write_mask: 0x0F,
            }; 8],
            blend_color_bits: [0; 4],
            vertex_program: Maxwell3dShaderProgramSnapshot {
                enabled: true,
                gpu_va: GpuVAddr::new(0x9000),
                offset: 0,
            },
            fragment_program: Maxwell3dShaderProgramSnapshot {
                enabled: true,
                gpu_va: GpuVAddr::new(0xA000),
                offset: 0,
            },
            const_buffers: [[None; MAX_CONST_BUFFER_SLOTS]; NUM_BIND_GROUP_STAGES],
            tic_pool: Maxwell3dDescriptorPool {
                address: GpuVAddr::ZERO,
                limit: 0,
            },
            tsc_pool: Maxwell3dDescriptorPool {
                address: GpuVAddr::ZERO,
                limit: 0,
            },
            vertex_streams: Vec::new(),
            vertex_attribs: Vec::new(),
            index_buffer: None,
            topology: 4,
            vertex_first: 0,
            vertex_count: 3,
            instance_count: 1,
            base_vertex: 0,
            base_instance: 0,
            cull_test_enable: false,
            front_face: 0x0901,
            cull_face: 0x0405,
            stencil_enable: false,
            color_mask_common: false,
            bindless_texture_cb_slot: 0,
            sampler_binding: 0,
            window_origin: Maxwell3dWindowOrigin::default(),
            surface_clip: Maxwell3dSurfaceClip::default(),
            framebuffer_srgb: true,
            point_size_bits: 1.0_f32.to_bits(),
            point_size_program_enable: false,
            point_sprite_enable: false,
            point_sprite_origin_top: false,
            rasterize_enable: true,
            polygon_mode_front: 0x1B02,
            polygon_mode_back: 0x1B02,
            polygon_offset: viberden_gpu_core::maxwell::Maxwell3dPolygonOffsetState::default(),
            primitive_restart: viberden_gpu_core::maxwell::Maxwell3dPrimitiveRestartState::default(
            ),
            logic_op: viberden_gpu_core::maxwell::Maxwell3dLogicOpState {
                enable: false,
                op: 0x1503,
            },
            mandated_early_z: false,
            user_clip_enable: 0,
            user_clip_op: 0,
            msaa_mode: viberden_gpu_core::Maxwell3dMsaaMode::Ms1x1,
        }
    }

    #[test]
    fn lazy_worker_never_spawns_without_3d_ops_and_rejects_invalid_snapshots() {
        let mut sink = VkMaxwell3dSink::new(VkMaxwell3dSinkConfig::default());
        assert!(!sink.has_spawned_worker());
        assert!(format!("{sink:?}").contains("worker_spawned: false"));

        let mut bus = SparseBus::default();
        let rt = Maxwell3dRenderTarget {
            slot: 0,
            address: GpuVAddr::new(0x1000),
            width: 16,
            height: 4,
            depth: 1,
            format: 0xD5,
            layout: Maxwell3dSurfaceLayout::Linear,
            range: GpuVAddrRange::new(GpuVAddr::new(0x1000), ByteLen::new(64)).unwrap(),
        };
        let base_clear = Maxwell3dClearSnapshot {
            rt_index: 0,
            layer: 0,
            rt: Some(rt),
            zeta: None,
            clear_color: [0.0, 0.0, 0.0, 1.0],
            clear_color_bits: [0, 0, 0, 1.0_f32.to_bits()],
            clear_depth: 1.0,
            clear_stencil: 0,
            clear_r: true,
            clear_g: true,
            clear_b: true,
            clear_a: true,
            clear_z: false,
            clear_s: false,
            scissor: None,
            window_origin: Maxwell3dWindowOrigin::default(),
            surface_clip: Maxwell3dSurfaceClip::default(),
            framebuffer_srgb: true,
        };

        let mut bad = base_clear.clone();
        bad.clear_s = true;
        assert!(sink.clear(&bad, &mut bus).is_err());
        bad = base_clear.clone();
        bad.rt_index = 8;
        assert!(sink.clear(&bad, &mut bus).is_err());
        bad = base_clear.clone();
        bad.scissor = Some(CoreScissor {
            enabled: true,
            min_x: 4,
            max_x: 8,
            min_y: 0,
            max_y: 4,
        });
        assert_eq!(sink.clear(&bad, &mut bus), Ok(()));
        assert!(!sink.has_spawned_worker());
        bad = base_clear.clone();
        bad.rt = None;
        assert_eq!(
            sink.clear(&bad, &mut bus),
            Err(GpuExecError::InvalidSurface("maxwell3d_clear_missing_rt"))
        );
        bad = base_clear.clone();
        bad.clear_z = true;
        assert!(sink.clear(&bad, &mut bus).is_err());
        bad.zeta = Some(Maxwell3dZetaTarget {
            address: GpuVAddr::new(0x2000),
            width: 4,
            height: 4,
            depth: 1,
            format: 0x0B,
            layout: Maxwell3dSurfaceLayout::Linear,
            enabled: true,
            range: GpuVAddrRange::new(GpuVAddr::new(0x2000), ByteLen::new(64)).unwrap(),
        });
        assert!(sink.clear(&bad, &mut bus).is_err());
        bad.zeta.as_mut().unwrap().format = 0x0A;
        bad.zeta.as_mut().unwrap().width = 8;
        assert!(sink.clear(&bad, &mut bus).is_err());

        let base_draw = sample_draw_snapshot(rt);
        let mut bad_draw = base_draw.clone();
        bad_draw.instance_count = 2;
        assert!(sink.draw(&bad_draw, &mut bus).is_err());
        bad_draw = base_draw.clone();
        bad_draw.scissor = CoreScissor {
            enabled: true,
            min_x: 4,
            max_x: 2,
            min_y: 0,
            max_y: 4,
        };
        assert!(sink.draw(&bad_draw, &mut bus).is_err());
        bad_draw = base_draw;
        bad_draw.index_buffer = Some(Maxwell3dIndexBufferSnapshot {
            gpu_va: GpuVAddr::new(0xB000),
            limit: GpuVAddr::new(0xB003),
            format_bytes: 1,
            first: 0,
            count: 3,
            range: GpuVAddrRange::new(GpuVAddr::new(0xB000), ByteLen::new(3)).unwrap(),
        });
        assert!(sink.draw(&bad_draw, &mut bus).is_err());

        assert!(!sink.has_spawned_worker());
        assert_eq!(sink.finish().unwrap().error_count, 0);
        assert!(matches!(
            vk_err_to_exec_err(&VkBackendError::UnsupportedPacket("x")),
            GpuExecError::UnsupportedOp { .. }
        ));
        assert!(matches!(
            vk_err_to_exec_err(&VkBackendError::FenceExhausted),
            GpuExecError::InvalidSurface(_)
        ));
    }

    #[test]
    fn rtx_e2e_clear_cbuf_upload_and_draw_arrays_pitch_and_block_linear() {
        let mut bus = SparseBus::default();
        let mut exec = MaxwellChannelExecutor::new(
            ChannelHandle::from_raw_parts(1, 1).unwrap(),
            GpuExecLimits::default(),
        )
        .unwrap();
        let mut sink = VkMaxwell3dSink::new(VkMaxwell3dSinkConfig {
            validation: true,
            ..VkMaxwell3dSinkConfig::default()
        });

        let (w, h) = (16u32, 16u32);
        let prog_base = 0x0010_0000u64;
        let (vs_off, fs_off) = (0x0000u32, 0x0400u32);
        let (vb_va, cb_va) = (0x0020_0000u64, 0x0021_0000u64);
        let (rt_pitch_va, rt_bl_va) = (0x0030_0000u64, 0x0040_0000u64);
        let (pb1_va, pb2_va) = (0x0050_0000u64, 0x0051_0000u64);

        let vs = build_shader_stream(
            MaxwellHeader::synthetic_vertex(&[(0, 0xF)], 0xF, &[]),
            &[enc_ald(0, 0x80, 3), enc_ast(0, 0x70, 3), enc_exit()],
        );
        let fs = build_shader_stream(
            MaxwellHeader::synthetic_fragment(&[], 0xF, false),
            &[
                enc_ldc_b32(0, 0, 0),
                enc_ldc_b32(1, 0, 4),
                enc_ldc_b32(2, 0, 8),
                enc_ldc_b32(3, 0, 12),
                enc_exit(),
            ],
        );
        bus.write_bytes(prog_base + u64::from(vs_off), &vs);
        bus.write_bytes(prog_base + u64::from(fs_off), &fs);

        let verts = encode_f32s(&[
            -1.0, -1.0, 0.0, 1.0, 3.0, -1.0, 0.0, 1.0, -1.0, 3.0, 0.0, 1.0,
        ]);
        bus.write_bytes(vb_va, &verts);
        bus.map_zero(cb_va, 16);
        bus.map_zero(rt_pitch_va, usize::try_from(w * h * 4).unwrap());
        let bl_foot = usize::try_from(
            block_linear_footprint_bytes(w * 4, h, 1, 0, 0)
                .unwrap()
                .get(),
        )
        .unwrap();
        bus.map_zero(rt_bl_va, bl_foot);

        let mut pb1 = Vec::new();
        push_one(&mut pb1, 0x0000, 0xB197);
        push_bind_rt0(&mut pb1, rt_pitch_va, w * 4, h, 0xD5, 1 << 12);
        push_bind_viewport(&mut pb1, w, h);
        push_inc(
            &mut pb1,
            maxwell3d_reg::CLEAR_COLOR_BASE,
            &[0, 0, 1.0f32.to_bits(), 1.0f32.to_bits()],
        );
        push_one(&mut pb1, maxwell3d_reg::CLEAR_SURFACE, 0x3C);
        push_one(&mut pb1, maxwell3d_reg::CONST_BUFFER_SIZE, 16);
        push_one(
            &mut pb1,
            maxwell3d_reg::CONST_BUFFER_ADDRESS_HIGH,
            va_hi(cb_va),
        );
        push_one(
            &mut pb1,
            maxwell3d_reg::CONST_BUFFER_ADDRESS_LOW,
            va_lo(cb_va),
        );
        push_one(&mut pb1, maxwell3d_reg::CONST_BUFFER_OFFSET, 0);
        push_non_inc(
            &mut pb1,
            maxwell3d_reg::CONST_BUFFER_DATA_FIRST,
            &[0, 1.0f32.to_bits(), 0, 1.0f32.to_bits()],
        );
        let frag_bg = maxwell3d_reg::BIND_GROUPS_BASE + 4 * maxwell3d_reg::BIND_GROUP_STRIDE;
        push_one(&mut pb1, frag_bg + maxwell3d_reg::BIND_GROUP_CB_OFFSET, 1);
        push_programs_and_vb(
            &mut pb1,
            prog_base,
            vs_off,
            fs_off,
            vb_va,
            verts.len(),
            0x10,
        );
        push_one(
            &mut pb1,
            maxwell3d_reg::VERTEX_ATTRIB_FORMAT_BASE,
            encode_vertex_attrib(0, 0, 0, 0x01, 7),
        );
        push_one(&mut pb1, maxwell3d_reg::COLOR_MASK_BASE, 0x1111);
        push_one(&mut pb1, maxwell3d_reg::DRAW_BEGIN, 4);
        push_one(&mut pb1, maxwell3d_reg::VERTEX_BUFFER_FIRST, 0);
        push_one(&mut pb1, maxwell3d_reg::VERTEX_BUFFER_COUNT, 3);
        push_one(&mut pb1, maxwell3d_reg::DRAW_END, 0);

        bus.write_words(pb1_va, &pb1);
        let stats1 = exec
            .submit_gpfifo_with_3d_sink(
                WorkSeq::new(1),
                &[make_gpfifo_entry(pb1_va, pb1.len())],
                &mut bus,
                &mut sink,
            )
            .unwrap();
        assert_eq!((stats1.clears_3d, stats1.draws_3d), (1, 1));
        assert!(sink.has_spawned_worker());
        assert_eq!(
            bus.read_bytes(rt_pitch_va + u64::from((8 * w + 8) * 4), 4),
            vec![0, 255, 0, 255]
        );

        let mut pb2 = Vec::new();
        push_bind_rt0(&mut pb2, rt_bl_va, w, h, 0xCF, 0);
        push_one(&mut pb2, maxwell3d_reg::CLEAR_SURFACE, 0x3C);
        push_one(&mut pb2, maxwell3d_reg::CONST_BUFFER_OFFSET, 0);
        push_non_inc(
            &mut pb2,
            maxwell3d_reg::CONST_BUFFER_DATA_FIRST,
            &[1.0f32.to_bits(), 0, 0, 1.0f32.to_bits()],
        );
        push_one(&mut pb2, maxwell3d_reg::DRAW_BEGIN, 4);
        push_one(&mut pb2, maxwell3d_reg::VERTEX_BUFFER_FIRST, 0);
        push_one(&mut pb2, maxwell3d_reg::VERTEX_BUFFER_COUNT, 3);
        push_one(&mut pb2, maxwell3d_reg::DRAW_END, 0);

        bus.write_words(pb2_va, &pb2);
        let stats2 = exec
            .submit_gpfifo_with_3d_sink(
                WorkSeq::new(2),
                &[make_gpfifo_entry(pb2_va, pb2.len())],
                &mut bus,
                &mut sink,
            )
            .unwrap();
        assert_eq!((stats2.clears_3d, stats2.draws_3d), (1, 1));

        let tiled_out = bus.read_bytes(rt_bl_va, bl_foot);
        let mut linear_bgra = vec![0u8; usize::try_from(w * h * 4).unwrap()];
        unswizzle_subrect(&mut linear_bgra, &tiled_out, bl_full_rect(w * 4, h)).unwrap();
        let center_off = usize::try_from((8 * w + 8) * 4).unwrap();
        assert_eq!(&linear_bgra[center_off..center_off + 4], &[0, 0, 255, 255]);
        let alive = sink.worker_alive_flag().unwrap();
        assert!(alive.load(Ordering::Acquire));
        assert_eq!(sink.finish().unwrap().error_count, 0);
        assert!(!alive.load(Ordering::Acquire));
    }

    fn setup_texs_depth_blend_bus(bus: &mut SparseBus, w: u32, h: u32) -> (usize, usize) {
        let vs = build_shader_stream(
            MaxwellHeader::synthetic_vertex(&[(0, 0xF), (1, 0x3)], 0xF, &[(0, 0x3)]),
            &[
                enc_ald(0, 0x80, 3),
                enc_ast(0, 0x70, 3),
                enc_ald(4, 0x90, 1),
                enc_ast(4, 0x80, 1),
                enc_exit(),
            ],
        );
        let fs = build_shader_stream(
            MaxwellHeader::synthetic_fragment(
                &[(
                    0,
                    [
                        PixelImap::Perspective,
                        PixelImap::Perspective,
                        PixelImap::Unused,
                        PixelImap::Unused,
                    ],
                )],
                0xF,
                false,
            ),
            &[
                enc_ipa(4, 0x20),
                enc_ipa(5, 0x21),
                enc_texs_rgba_2d(0, 2, 4, 5, 0),
                enc_exit(),
            ],
        );
        bus.write_bytes(0x0010_0000, &vs);
        bus.write_bytes(0x0010_0400, &fs);

        let tex_px: Vec<u8> = vec![
            255, 0, 0, 255, 0, 255, 0, 128, // row 0
            255, 0, 0, 255, 0, 255, 0, 128, // row 1
        ];
        let tex_foot =
            usize::try_from(block_linear_footprint_bytes(8, 2, 1, 0, 0).unwrap().get()).unwrap();
        let mut tex_tiled = vec![0u8; tex_foot];
        swizzle_subrect(&mut tex_tiled, &tex_px, bl_full_rect(8, 2)).unwrap();
        bus.write_bytes(0x0025_0000, &tex_tiled);
        bus.write_words(
            0x0023_0000,
            &make_tic_a8b8g8r8(0x0025_0000, 2, 2, true, 0, 1),
        );
        bus.write_words(0x0024_0000, &make_tsc(2, 2, 1, 1));
        bus.write_words(0x0022_0000, &[0u32, 0, 0, 0]);

        let verts = encode_f32s(&[
            -1.0, -1.0, 0.5, 1.0, 0.25, 0.25, 3.0, -1.0, 0.5, 1.0, 0.25, 0.25, -1.0, 3.0, 0.5, 1.0,
            0.25, 0.25, // Tri 0 (z=0.5, red)
            -1.0, -1.0, 0.8, 1.0, 0.75, 0.25, 3.0, -1.0, 0.8, 1.0, 0.75, 0.25, -1.0, 3.0, 0.8, 1.0,
            0.75, 0.25, // Tri 1 (z=0.8, occluded)
            -1.0, -1.0, 0.2, 1.0, 0.75, 0.25, 3.0, -1.0, 0.2, 1.0, 0.75, 0.25, -1.0, 3.0, 0.2, 1.0,
            0.75, 0.25, // Tri 2 (z=0.2, alpha-blended green)
        ]);
        bus.write_bytes(0x0020_0000, &verts);
        let idx_bytes: Vec<u8> = (0u16..9u16).flat_map(u16::to_le_bytes).collect();
        bus.write_bytes(0x0021_0000, &idx_bytes);
        let rt_bytes = usize::try_from(w.wrapping_mul(h).wrapping_mul(4)).unwrap();
        bus.map_zero(0x0030_0000, rt_bytes);
        bus.map_zero(0x0031_0000, rt_bytes);
        (verts.len(), idx_bytes.len())
    }

    #[test]
    fn rtx_e2e_draw_indexed_texs_block_linear_depth_and_alpha_blend() {
        let mut bus = SparseBus::default();
        let mut exec = MaxwellChannelExecutor::new(
            ChannelHandle::from_raw_parts(1, 2).unwrap(),
            GpuExecLimits::default(),
        )
        .unwrap();
        let mut sink = VkMaxwell3dSink::new(VkMaxwell3dSinkConfig {
            validation: true,
            ..VkMaxwell3dSinkConfig::default()
        });
        let (w, h) = (16u32, 16u32);
        let (vb_len, ib_len) = setup_texs_depth_blend_bus(&mut bus, w, h);

        let (rt_va, zeta_va, pb_va) = (0x0030_0000u64, 0x0031_0000u64, 0x0050_0000u64);
        let (ib_va, cb_va, header_va, sampler_va) = (
            0x0021_0000u64,
            0x0022_0000u64,
            0x0023_0000u64,
            0x0024_0000u64,
        );
        let mut pb = Vec::new();
        push_one(&mut pb, 0x0000, 0xB197);
        push_bind_rt0(&mut pb, rt_va, w * 4, h, 0xD5, 1 << 12);
        push_inc(
            &mut pb,
            maxwell3d_reg::ZETA_BASE,
            &[va_hi(zeta_va), va_lo(zeta_va), 0x0A, 1 << 12, 0],
        );
        push_inc(&mut pb, maxwell3d_reg::ZETA_SIZE_BASE, &[w, h, 1]);
        push_one(&mut pb, maxwell3d_reg::ZETA_ENABLE, 1);
        push_bind_viewport(&mut pb, w, h);
        push_inc(
            &mut pb,
            maxwell3d_reg::CLEAR_COLOR_BASE,
            &[0, 0, 0, 1.0f32.to_bits()],
        );
        push_one(&mut pb, maxwell3d_reg::CLEAR_DEPTH, 1.0f32.to_bits());
        push_one(&mut pb, maxwell3d_reg::CLEAR_SURFACE, 0x3D);
        push_inc(
            &mut pb,
            maxwell3d_reg::TEX_HEADER_BASE,
            &[va_hi(header_va), va_lo(header_va), 4],
        );
        push_inc(
            &mut pb,
            maxwell3d_reg::TEX_SAMPLER_BASE,
            &[va_hi(sampler_va), va_lo(sampler_va), 4],
        );
        push_one(&mut pb, maxwell3d_reg::CONST_BUFFER_SIZE, 16);
        push_one(
            &mut pb,
            maxwell3d_reg::CONST_BUFFER_ADDRESS_HIGH,
            va_hi(cb_va),
        );
        push_one(
            &mut pb,
            maxwell3d_reg::CONST_BUFFER_ADDRESS_LOW,
            va_lo(cb_va),
        );
        let frag_bg = maxwell3d_reg::BIND_GROUPS_BASE + 4 * maxwell3d_reg::BIND_GROUP_STRIDE;
        push_one(&mut pb, frag_bg + maxwell3d_reg::BIND_GROUP_CB_OFFSET, 1);
        push_programs_and_vb(&mut pb, 0x0010_0000, 0, 0x0400, 0x0020_0000, vb_len, 0x18);
        push_one(
            &mut pb,
            maxwell3d_reg::VERTEX_ATTRIB_FORMAT_BASE,
            encode_vertex_attrib(0, 0, 0, 0x01, 7),
        );
        push_one(
            &mut pb,
            maxwell3d_reg::VERTEX_ATTRIB_FORMAT_BASE + 1,
            encode_vertex_attrib(1, 0, 16, 0x04, 7),
        );
        push_one(&mut pb, maxwell3d_reg::COLOR_MASK_BASE, 0x1111);
        push_one(&mut pb, maxwell3d_reg::DEPTH_TEST_ENABLE, 1);
        push_one(&mut pb, maxwell3d_reg::DEPTH_WRITE_ENABLE, 1);
        push_one(&mut pb, maxwell3d_reg::DEPTH_TEST_FUNC, 2);

        let ib_limit = ib_va
            .wrapping_add(u64::try_from(ib_len).unwrap())
            .wrapping_sub(1);
        push_inc(
            &mut pb,
            maxwell3d_reg::INDEX_BUFFER_BASE,
            &[
                va_hi(ib_va),
                va_lo(ib_va),
                va_hi(ib_limit),
                va_lo(ib_limit),
                1,
                0,
            ],
        );
        push_one(&mut pb, maxwell3d_reg::DRAW_BEGIN, 4);
        push_one(&mut pb, maxwell3d_reg::INDEX_BUFFER_COUNT, 3);
        push_one(&mut pb, maxwell3d_reg::DRAW_END, 0);

        push_one(&mut pb, maxwell3d_reg::INDEX_BUFFER_BASE + 5, 3);
        push_one(&mut pb, maxwell3d_reg::DRAW_BEGIN, 4);
        push_one(&mut pb, maxwell3d_reg::INDEX_BUFFER_COUNT, 3);
        push_one(&mut pb, maxwell3d_reg::DRAW_END, 0);

        push_one(&mut pb, maxwell3d_reg::BLEND_PER_TARGET_ENABLED, 0);
        push_inc(
            &mut pb,
            maxwell3d_reg::BLEND_BASE,
            &[1, 1, 5, 6, 1, 2, 0, 6],
        );
        push_one(&mut pb, maxwell3d_reg::BLEND_ENABLE_BASE, 1);
        push_one(&mut pb, maxwell3d_reg::INDEX_BUFFER_BASE + 5, 6);
        push_one(&mut pb, maxwell3d_reg::DRAW_BEGIN, 4);
        push_one(&mut pb, maxwell3d_reg::INDEX_BUFFER_COUNT, 3);
        push_one(&mut pb, maxwell3d_reg::DRAW_END, 0);

        bus.write_words(pb_va, &pb);
        let stats = exec
            .submit_gpfifo_with_3d_sink(
                WorkSeq::new(1),
                &[make_gpfifo_entry(pb_va, pb.len())],
                &mut bus,
                &mut sink,
            )
            .unwrap();
        assert_eq!((stats.clears_3d, stats.draws_3d), (1, 3));

        let px = bus.read_bytes(rt_va + u64::from((8 * w + 8) * 4), 4);
        assert!((126..=129).contains(&px[0]), "expected R~127, got {px:?}");
        assert!((126..=129).contains(&px[1]), "expected G~128, got {px:?}");
        assert_eq!(px[2], 0, "expected B=0, got {px:?}");
        assert_eq!(px[3], 255, "expected A=255, got {px:?}");
        assert_eq!(sink.finish().unwrap().error_count, 0);
    }

    #[test]
    fn edge_cases_cover_shader_tic_viewport_scissor_blend_and_limits() {
        assert_eq!(
            Maxwell3dTopology::from_maxwell_raw(0x3),
            Ok(Maxwell3dTopology::LineStrip)
        );
        assert_eq!(Maxwell3dVertexFormat::Float1.byte_size(), 4);
        assert!(check_surface_limit(DEFAULT_MAX_SURFACE_BYTES).is_ok());
        assert!(check_surface_limit(DEFAULT_MAX_SURFACE_BYTES + 1).is_err());

        // Viewport non-finite & overflow guards
        let base_vp = Maxwell3dViewportSnapshot {
            scale: [8.0, 4.0, 1.0],
            translate: [8.0, 4.0, 0.0],
            clip: CoreViewport {
                x: 0,
                width: 16,
                y: 0,
                height: 8,
                depth_near_bits: 0.0f32.to_bits(),
                depth_far_bits: 1.0f32.to_bits(),
                clip_control: viberden_gpu_core::Maxwell3dViewportClipControl::default(),
            },
        };
        let bad_vps = [
            Maxwell3dViewportSnapshot {
                scale: [8.0, f32::NAN, 1.0],
                ..base_vp
            },
            Maxwell3dViewportSnapshot {
                translate: [f32::NAN, 4.0, 0.0],
                ..base_vp
            },
            Maxwell3dViewportSnapshot {
                translate: [8.0, f32::NAN, 0.0],
                ..base_vp
            },
            Maxwell3dViewportSnapshot {
                clip: CoreViewport {
                    depth_near_bits: f32::NAN.to_bits(),
                    ..base_vp.clip
                },
                ..base_vp
            },
            Maxwell3dViewportSnapshot {
                clip: CoreViewport {
                    depth_far_bits: f32::NAN.to_bits(),
                    ..base_vp.clip
                },
                ..base_vp
            },
        ];
        for vp in &bad_vps {
            assert!(
                map_maxwell_viewport(
                    vp,
                    Maxwell3dWindowOrigin::default(),
                    Maxwell3dSurfaceClip::default(),
                )
                .is_err()
            );
        }

        // forward_branch_target boundaries: self/backward, normal forward, sched-word alignment, is_cbuf.
        assert_eq!(forward_branch_target(8, enc_bra(0, false, -8)), None);
        assert_eq!(forward_branch_target(8, enc_bra(0, false, -16)), None);
        assert_eq!(forward_branch_target(8, enc_bra(0, false, 0)), Some(16));
        assert_eq!(forward_branch_target(8, enc_bra(0, false, 16)), Some(40)); // 8+8+16 = 32 -> 40
        assert_eq!(
            forward_branch_target(8, enc_bra(0, false, 0) | (1u64 << 5)),
            None
        );

        // Shader fetcher edge cases
        let mut bus = SparseBus::default();
        let vs_hdr = MaxwellHeader::synthetic_vertex(&[], 0xF, &[]);
        // 1) Unmapped bundle BEFORE any EXIT fails closed with UnmappedGpuVa (not treated as clean stop).
        let nop_only = build_shader_stream(vs_hdr, &[enc_nop()]);
        bus.write_bytes(0x1000, &nop_only);
        assert!(matches!(
            fetch_maxwell_shader_bytecode(GpuVAddr::new(0x1000), ShaderStage::Vertex, &mut bus),
            Err(GpuExecError::UnmappedGpuVa { .. })
        ));
        // 2) Non-BRA instruction with bits [43:20] set does NOT extend max_bra_target past EXIT.
        let fake_bra_nop = enc_nop() | (0x40u64 << 20);
        let two_bundle =
            build_shader_stream(vs_hdr, &[fake_bra_nop, enc_exit(), enc_nop(), enc_exit()]);
        bus.write_bytes(0x2000, &two_bundle);
        assert_eq!(
            fetch_maxwell_shader_bytecode(GpuVAddr::new(0x2000), ShaderStage::Vertex, &mut bus)
                .unwrap()
                .len(),
            80 + 32
        );
        // 3) Predicated EXIT and non-T flow_test EXIT do NOT terminate fetch early.
        let pred_exit = (0xE300u64 << 48) | 0x0F; // @P0 EXIT
        let non_t_exit = (0xE300u64 << 48) | PRED_PT; // flow_test=0
        let multi_exit =
            build_shader_stream(vs_hdr, &[pred_exit, non_t_exit, enc_nop(), enc_exit()]);
        bus.write_bytes(0x3000, &multi_exit);
        assert_eq!(
            fetch_maxwell_shader_bytecode(GpuVAddr::new(0x3000), ShaderStage::Vertex, &mut bus)
                .unwrap()
                .len(),
            80 + 64
        );
        // 4) EXIT placed strictly AT MAX_SHADER_CODE_BYTES is beyond ceiling and fails closed.
        let mut at_ceiling = Vec::from(vs_hdr);
        let nop_b = pack_bundles(&[enc_nop(), enc_nop(), enc_nop()]);
        for _ in 0..(MAX_SHADER_CODE_BYTES / 32) {
            at_ceiling.extend_from_slice(&nop_b);
        }
        at_ceiling.extend_from_slice(&pack_bundles(&[enc_exit()]));
        bus.write_bytes(0x10_0000, &at_ceiling);
        assert!(
            fetch_maxwell_shader_bytecode(GpuVAddr::new(0x10_0000), ShaderStage::Vertex, &mut bus)
                .is_err()
        );
    }

    #[test]
    fn shader_fetch_tracks_pbk_ssy_pcnt_forward_targets_and_sched_alignment() {
        let mut bus = SparseBus::default();
        let vs_hdr = MaxwellHeader::synthetic_vertex(&[], 0xF, &[]);
        let enc_conv = |op12: u64, rel_bytes: i32| -> u64 {
            let off24 = u64::from(rel_bytes.cast_unsigned() & 0x00FF_FFFF);
            (op12 << 48) | (off24 << 20) | PRED_PT | 0x0F
        };

        // 1) PBK, SSY, and PCNT forward targets each extend fetch past an early unconditional EXIT.
        // Slot 0 (0x08): PBK/SSY/PCNT +24 -> 0x28 (bundle 1); Slot 1 (0x10): EXIT;
        // Slot 3 (0x28): EXIT. Must fetch 2 bundles (80 + 64 bytes).
        for (idx, op12) in [0xE2A0u64, 0xE290u64, 0xE2B0u64].into_iter().enumerate() {
            let va = 0x4000u64.wrapping_add(u64::try_from(idx).unwrap() * 0x1000);
            let stream = build_shader_stream(
                vs_hdr,
                &[enc_conv(op12, 24), enc_exit(), enc_nop(), enc_exit()],
            );
            bus.write_bytes(va, &stream);
            let fetched =
                fetch_maxwell_shader_bytecode(GpuVAddr::new(va), ShaderStage::Vertex, &mut bus)
                    .unwrap();
            assert_eq!(fetched.len(), 80 + 64, "op12=0x{op12:04x}");
        }

        // 2) Forward target landing on a bundle scheduling boundary (% 32 == 0) aligns to +8,
        // forcing fetch of bundle 1 even when early EXIT sits at end of bundle 0 (0x18).
        // Slot 0 (0x08): PBK +16 -> 0x20 (aligned to 0x28); Slot 2 (0x18): EXIT; Slot 3 (0x28): EXIT.
        let sched_stream = build_shader_stream(
            vs_hdr,
            &[enc_conv(0xE2A0, 16), enc_nop(), enc_exit(), enc_exit()],
        );
        bus.write_bytes(0x7000, &sched_stream);
        assert_eq!(
            fetch_maxwell_shader_bytecode(GpuVAddr::new(0x7000), ShaderStage::Vertex, &mut bus)
                .unwrap()
                .len(),
            80 + 64
        );

        // 3) is_cbuf = 1 (bit 5) on PBK / BRA is ignored and does NOT extend fetch past early EXIT.
        for cbuf_insn in [
            enc_conv(0xE2A0, 24) | (1u64 << 5),
            enc_bra(7, false, 24) | (1u64 << 5),
        ] {
            let va = 0x8000;
            let stream =
                build_shader_stream(vs_hdr, &[cbuf_insn, enc_exit(), enc_nop(), enc_exit()]);
            bus.write_bytes(va, &stream);
            assert_eq!(
                fetch_maxwell_shader_bytecode(GpuVAddr::new(va), ShaderStage::Vertex, &mut bus)
                    .unwrap()
                    .len(),
                80 + 32
            );
        }
    }

    #[test]
    #[expect(
        clippy::too_many_lines,
        reason = "covers scissor, blend, and clear draw guards"
    )]
    fn edge_cases_cover_scissor_blend_and_clear_draw_guards() {
        let upper = Maxwell3dWindowOrigin::default();
        let lower = Maxwell3dWindowOrigin {
            mode: Maxwell3dWindowOriginMode::LowerLeft,
            flip_y: false,
        };
        let clip8 = Maxwell3dSurfaceClip {
            x: 0,
            width: 16,
            y: 0,
            height: 8,
        };
        assert_eq!(
            map_draw_scissor(
                CoreScissor {
                    enabled: true,
                    min_x: 1,
                    max_x: 5,
                    min_y: 1,
                    max_y: 3
                },
                upper,
                clip8,
                16,
                8,
            ),
            Ok(Maxwell3dScissor {
                x: 1,
                y: 1,
                width: 4,
                height: 2
            })
        );
        // Asymmetric LowerLeft scissor: clip_h=8, Y=[1,3) -> [5,7) (y=5, height=2).
        assert_eq!(
            map_draw_scissor(
                CoreScissor {
                    enabled: true,
                    min_x: 1,
                    max_x: 5,
                    min_y: 1,
                    max_y: 3
                },
                lower,
                clip8,
                16,
                8,
            ),
            Ok(Maxwell3dScissor {
                x: 1,
                y: 5,
                width: 4,
                height: 2
            })
        );
        // Zero-area LowerLeft draw scissor (min_y >= clip_h) is valid in Vulkan (discards all).
        assert_eq!(
            map_draw_scissor(
                CoreScissor {
                    enabled: true,
                    min_x: 0,
                    max_x: 4,
                    min_y: 8,
                    max_y: 10
                },
                lower,
                clip8,
                16,
                8,
            ),
            Ok(Maxwell3dScissor {
                x: 0,
                y: 0,
                width: 4,
                height: 0
            })
        );
        assert_eq!(
            map_draw_scissor(
                CoreScissor {
                    enabled: true,
                    min_x: 4,
                    max_x: 4,
                    min_y: 0,
                    max_y: 4
                },
                upper,
                clip8,
                16,
                16
            ),
            Ok(Maxwell3dScissor {
                x: 4,
                y: 0,
                width: 0,
                height: 4
            })
        );
        assert_eq!(
            map_draw_scissor(
                CoreScissor {
                    enabled: true,
                    min_x: 0,
                    max_x: 4,
                    min_y: 4,
                    max_y: 4
                },
                upper,
                clip8,
                16,
                16
            ),
            Ok(Maxwell3dScissor {
                x: 0,
                y: 4,
                width: 4,
                height: 0
            })
        );
        assert!(
            map_draw_scissor(
                CoreScissor {
                    enabled: true,
                    min_x: 0,
                    max_x: 4,
                    min_y: 5,
                    max_y: 2
                },
                upper,
                clip8,
                16,
                16
            )
            .is_err()
        );

        let disabled_blend = map_draw_blend_state(Maxwell3dBlendState {
            enable: false,
            color_op: 0,
            src_color_factor: 0,
            dst_color_factor: 0,
            alpha_op: 0,
            src_alpha_factor: 0,
            dst_alpha_factor: 0,
            color_write_mask: 0xF5,
        })
        .unwrap();
        assert!(!disabled_blend.enable);
        assert_eq!(disabled_blend.color_write_mask, 0x05);
        let enabled_blend = map_draw_blend_state(Maxwell3dBlendState {
            enable: true,
            color_op: 1,
            src_color_factor: 2,
            dst_color_factor: 1,
            alpha_op: 1,
            src_alpha_factor: 2,
            dst_alpha_factor: 1,
            color_write_mask: 0xFA,
        })
        .unwrap();
        assert!(enabled_blend.enable);
        assert_eq!(enabled_blend.color_write_mask, 0x0A);
    }

    #[test]
    #[expect(
        clippy::too_many_lines,
        reason = "covers TIC, RT, cbuf, clear, and draw boundaries"
    )]
    fn edge_cases_cover_tic_rt_cbuf_clear_and_draw_boundaries() {
        let mut bus = SparseBus::default();
        let (cb_va, header_va, sampler_va, tex_va) = (0x1000u64, 0x2000u64, 0x3000u64, 0x4000u64);
        bus.map_zero(tex_va, 128);
        bus.write_words(cb_va, &[0u32]);
        bus.write_words(sampler_va, &make_tsc(0, 0, 1, 1));
        let mut cbufs = [None; MAX_CONST_BUFFER_SLOTS];
        cbufs[0] = Some(Maxwell3dConstBufferBinding {
            address: GpuVAddr::new(cb_va),
            size: 4,
        });
        let header_pool = Maxwell3dDescriptorPool {
            address: GpuVAddr::new(header_va),
            limit: 0,
        };
        let sampler_pool = Maxwell3dDescriptorPool {
            address: GpuVAddr::new(sampler_va),
            limit: 0,
        };
        let b0 = texture_2d_descriptor_binding(ShaderStage::Fragment, 0);
        let bind_at = |off| {
            [Texture2dBinding {
                binding: b0,
                cbuf_binding: None,
                cbuf_byte_offset: off,
                target: TexTarget::Color2D,
            }]
        };

        // Exact boundary: index == pool.limit (0 == 0), end_off == size (4 == 4), pitch_bytes == row_bytes (32 == 8*4)
        bus.write_words(header_va, &make_tic_a8b8g8r8(tex_va, 8, 2, false, 32, 1));
        assert!(
            fetch_maxwell_textures_2d(
                ShaderStage::Fragment,
                &bind_at(0),
                &cbufs,
                0,
                false,
                header_pool,
                sampler_pool,
                &mut bus,
            )
            .is_ok()
        );
        // end_off > size fails
        assert!(
            fetch_maxwell_textures_2d(
                ShaderStage::Fragment,
                &bind_at(4),
                &cbufs,
                0,
                false,
                header_pool,
                sampler_pool,
                &mut bus,
            )
            .is_err()
        );
        // pitch_bytes < row_bytes (width=16 => row_bytes=64 > pitch=32) fails
        bus.write_words(header_va, &make_tic_a8b8g8r8(tex_va, 16, 2, false, 32, 1));
        assert!(
            fetch_maxwell_textures_2d(
                ShaderStage::Fragment,
                &bind_at(0),
                &cbufs,
                0,
                false,
                header_pool,
                sampler_pool,
                &mut bus,
            )
            .is_err()
        );
        // Reject unimplemented format (0x16), invalid component combo (A8B8G8R8+Float), 1D buffer.
        let mut bad_tics = [
            make_tic_a8b8g8r8(tex_va, 8, 2, false, 32, 1),
            make_tic_a8b8g8r8(tex_va, 8, 2, false, 32, 1),
            make_tic_a8b8g8r8(tex_va, 8, 2, false, 32, 6), // Texture1DBuffer
        ];
        bad_tics[0][0] = (bad_tics[0][0] & !0x7F) | 0x16; // unsupported format
        bad_tics[1][0] = (bad_tics[1][0] & !(7 << 7)) | (7 << 7); // A8B8G8R8 + Float
        for tic_w in &bad_tics {
            bus.write_words(header_va, tic_w);
            assert!(
                fetch_maxwell_textures_2d(
                    ShaderStage::Fragment,
                    &[Texture2dBinding {
                        binding: b0,
                        cbuf_binding: None,
                        cbuf_byte_offset: 0,
                        target: TexTarget::Color2D,
                    }],
                    &cbufs,
                    0,
                    false,
                    header_pool,
                    sampler_pool,
                    &mut bus,
                )
                .is_err()
            );
        }
        // Zero addr TIC binds a valid 1x1 null texture (0, 0, 0, 1).
        bus.write_words(header_va, &make_tic_a8b8g8r8(0, 8, 2, false, 32, 1));
        let null_res = fetch_maxwell_textures_2d(
            ShaderStage::Fragment,
            &[Texture2dBinding {
                binding: b0,
                cbuf_binding: None,
                cbuf_byte_offset: 0,
                target: TexTarget::Color2D,
            }],
            &cbufs,
            0,
            false,
            header_pool,
            sampler_pool,
            &mut bus,
        )
        .unwrap();
        assert_eq!((null_res[0].width, null_res[0].height), (1, 1));
        assert_eq!(null_res[0].pixels.as_ref(), &[0u8, 0, 0, 0]);

        // Non-identity swizzle is now decoded into vk::ComponentSwizzle (Wave 22C);
        // MSAA != 1x1 and sparse TICs still fail closed.
        let mut swizzle_tic = make_tic_a8b8g8r8(tex_va, 8, 2, false, 32, 1);
        swizzle_tic[0] = (swizzle_tic[0] & !(7 << 19)) | (3 << 19); // X=G
        bus.write_words(header_va, &swizzle_tic);
        let swiz_dec = fetch_maxwell_textures_2d(
            ShaderStage::Fragment,
            &[Texture2dBinding {
                binding: b0,
                cbuf_binding: None,
                cbuf_byte_offset: 0,
                target: TexTarget::Color2D,
            }],
            &cbufs,
            0,
            false,
            header_pool,
            sampler_pool,
            &mut bus,
        )
        .unwrap();
        assert_eq!(swiz_dec[0].swizzle[0], vk::ComponentSwizzle::G);

        let mut msaa_tic = make_tic_a8b8g8r8(tex_va, 8, 2, false, 32, 1);
        msaa_tic[7] |= 1 << 8; // Msaa2x1
        let mut sparse_tic = make_tic_a8b8g8r8(tex_va, 8, 2, false, 32, 1);
        sparse_tic[5] |= 1 << 30; // is_sparse
        for (tic_w, expected_op) in [
            (msaa_tic, "maxwell3d_tic_msaa"),
            (sparse_tic, "maxwell3d_tic_sparse"),
        ] {
            bus.write_words(header_va, &tic_w);
            assert_eq!(
                fetch_maxwell_textures_2d(
                    ShaderStage::Fragment,
                    &[Texture2dBinding {
                        binding: b0,
                        cbuf_binding: None,
                        cbuf_byte_offset: 0,
                        target: TexTarget::Color2D,
                    }],
                    &cbufs,
                    0,
                    false,
                    header_pool,
                    sampler_pool,
                    &mut bus,
                ),
                Err(GpuExecError::UnsupportedOp { op: expected_op })
            );
        }

        // rt_pixel_width_and_format boundaries
    }

    #[test]
    #[expect(
        clippy::too_many_lines,
        reason = "covers RT, cbuf, clear, and draw boundaries"
    )]
    fn edge_cases_cover_rt_cbuf_clear_and_draw_boundaries() {
        let mut bus = SparseBus::default();
        let cb_va = 0x1000u64;
        let mut cbufs = [None; MAX_CONST_BUFFER_SLOTS];
        cbufs[0] = Some(Maxwell3dConstBufferBinding {
            address: GpuVAddr::new(cb_va),
            size: 4,
        });
        let mut rt = Maxwell3dRenderTarget {
            slot: 0,
            address: GpuVAddr::new(0x1000),
            width: 4,
            height: 1,
            depth: 1,
            format: 0xD5,
            layout: Maxwell3dSurfaceLayout::Linear,
            range: GpuVAddrRange::new(GpuVAddr::new(0x1000), ByteLen::new(4)).unwrap(),
        };
        assert_eq!(
            rt_pixel_width_and_format(&rt),
            Ok((1, MaxwellRtFormat::A8B8G8R8Unorm))
        );
        rt.width = 2;
        assert!(rt_pixel_width_and_format(&rt).is_err());
        rt.width = 6;
        assert!(rt_pixel_width_and_format(&rt).is_err());
        rt.width = 4;
        rt.height = 0;
        assert!(rt_pixel_width_and_format(&rt).is_err());
        rt.height = 1;
        rt.address = GpuVAddr::ZERO;
        assert!(rt_pixel_width_and_format(&rt).is_err());

        // fetch_stage_cbufs: bound.size < min_bytes zero-pads tail; unbound slot returns zero-filled min_bytes.
        bus.map_zero(cb_va, 32);
        let mut out_cbufs = Vec::new();
        assert!(
            fetch_stage_cbufs(
                ShaderStage::Fragment,
                &[CbufBinding {
                    binding: 0,
                    descriptor_binding: 0,
                    max_byte_offset: 0
                }],
                0,
                &cbufs, // size=4 < min_bytes=16 -> zero-padded to 16
                &mut bus,
                &mut out_cbufs,
            )
            .is_ok()
        );
        assert_eq!(out_cbufs[0].2.len(), 16);
        out_cbufs.clear();
        assert!(
            fetch_stage_cbufs(
                ShaderStage::Fragment,
                &[CbufBinding {
                    binding: 1,
                    descriptor_binding: 1,
                    max_byte_offset: 0
                }],
                0,
                &cbufs, // unbound slot -> zero-filled 16 bytes
                &mut bus,
                &mut out_cbufs,
            )
            .is_ok()
        );
        assert_eq!(out_cbufs[0].2, vec![0u8; 16]);
        out_cbufs.clear();

        cbufs[0].as_mut().unwrap().size = 32; // size=32 > min_bytes=16
        assert!(
            fetch_stage_cbufs(
                ShaderStage::Fragment,
                &[CbufBinding {
                    binding: 0,
                    descriptor_binding: 0,
                    max_byte_offset: 0
                }],
                0,
                &cbufs,
                &mut bus,
                &mut out_cbufs,
            )
            .is_ok()
        );

        // Clear partial-channel & layer guards + draw mode/depth guards
        let mut sink = VkMaxwell3dSink::new(VkMaxwell3dSinkConfig::default());
        let valid_rt = Maxwell3dRenderTarget {
            address: GpuVAddr::new(0x1000),
            width: 16,
            height: 4,
            ..rt
        };
        let base_clear = Maxwell3dClearSnapshot {
            rt_index: 0,
            layer: 0,
            rt: Some(valid_rt),
            zeta: None,
            clear_color: [0.0; 4],
            clear_color_bits: [0; 4],
            clear_depth: 1.0,
            clear_stencil: 0,
            clear_r: true,
            clear_g: true,
            clear_b: true,
            clear_a: true,
            clear_z: false,
            clear_s: false,
            scissor: None,
            window_origin: Maxwell3dWindowOrigin::default(),
            surface_clip: Maxwell3dSurfaceClip::default(),
            framebuffer_srgb: true,
        };
        for mask in [
            (false, true, true, true),
            (true, false, true, true),
            (true, true, false, true),
            (true, false, false, false),
            (false, true, false, false),
            (false, false, true, false),
            (false, false, false, true),
        ] {
            let mut c = base_clear.clone();
            (c.clear_r, c.clear_g, c.clear_b, c.clear_a) = mask;
            assert!(sink.clear(&c, &mut bus).is_err());
        }
        let mut c_layer = base_clear.clone();
        c_layer.layer = 1;
        assert!(sink.clear(&c_layer, &mut bus).is_err());

        // Hardware no-op clear (no color/depth/stencil bits) succeeds without spawning Vulkan.
        let mut c_noop = base_clear.clone();
        c_noop.rt = None;
        c_noop.clear_r = false;
        c_noop.clear_g = false;
        c_noop.clear_b = false;
        c_noop.clear_a = false;
        assert_eq!(sink.clear(&c_noop, &mut bus), Ok(()));

        // Depth-only clear without ZETA, wrong ZETA format, or without active session fails closed.
        let mut c_depth = c_noop;
        c_depth.clear_z = true;
        assert_eq!(
            sink.clear(&c_depth, &mut bus),
            Err(GpuExecError::InvalidSurface("maxwell3d_missing_zeta"))
        );
        c_depth.zeta = Some(Maxwell3dZetaTarget {
            address: GpuVAddr::new(0x2000),
            width: 4,
            height: 4,
            depth: 1,
            format: 0x0B,
            layout: Maxwell3dSurfaceLayout::Linear,
            enabled: true,
            range: GpuVAddrRange::new(GpuVAddr::new(0x2000), ByteLen::new(64)).unwrap(),
        });
        assert_eq!(
            sink.clear(&c_depth, &mut bus),
            Err(GpuExecError::UnsupportedOp {
                op: "maxwell3d_zeta_format"
            })
        );
        c_depth.zeta.as_mut().unwrap().format = 0x0A;
        bus.map_zero(0x2000, 64);
        c_depth.clear_depth = 0.5;
        // Depth-only clear BEFORE any Vulkan session writes directly to guest RAM without spawning worker!
        assert_eq!(sink.clear(&c_depth, &mut bus), Ok(()));
        assert_eq!(bus.read_bytes(0x2000, 4), 0.5f32.to_le_bytes().to_vec());
        // Out-of-range clear_depth fails closed.
        c_depth.clear_depth = 1.5;
        assert_eq!(
            sink.clear(&c_depth, &mut bus),
            Err(GpuExecError::InvalidSurface(
                "maxwell3d_invalid_clear_depth"
            ))
        );
        assert!(!sink.has_spawned_worker());
    }

    #[test]
    fn edge_cases_cover_draw_base_vertex_instance_rt_and_finish() {
        let mut bus = SparseBus::default();
        let mut sink = VkMaxwell3dSink::new(VkMaxwell3dSinkConfig::default());
        let valid_rt = Maxwell3dRenderTarget {
            slot: 0,
            address: GpuVAddr::new(0x1000),
            width: 16,
            height: 4,
            depth: 1,
            format: 0xD5,
            layout: Maxwell3dSurfaceLayout::Linear,
            range: GpuVAddrRange::new(GpuVAddr::new(0x1000), ByteLen::new(64)).unwrap(),
        };
        let base_draw = sample_draw_snapshot(valid_rt);
        let unsupported_mode = Err(GpuExecError::UnsupportedOp {
            op: "maxwell3d_draw_unsupported_mode",
        });
        let mut d = base_draw.clone();
        d.instance_count = 0;
        assert_eq!(
            sink.draw(&d, &mut bus),
            Err(GpuExecError::InvalidSurface("maxwell3d_zero_instances"))
        );
        d = base_draw.clone();
        d.cull_test_enable = true;
        d.cull_face = 0x9999;
        assert_eq!(
            sink.draw(&d, &mut bus),
            Err(GpuExecError::UnsupportedOp {
                op: "maxwell3d_cull_face",
            })
        );
        d = base_draw.clone();
        d.front_face = 0x9999;
        assert_eq!(
            sink.draw(&d, &mut bus),
            Err(GpuExecError::UnsupportedOp {
                op: "maxwell3d_front_face",
            })
        );
        // Maxwell `GLOBAL_BASE_VERTEX_INDEX` applies only to indexed draws; non-indexed
        // `DrawArrays` keeps `VERTEX_BUFFER_FIRST` even when `base_vertex` is non-zero or negative.
        let mut arrays_cmd = base_draw.clone();
        arrays_cmd.index_buffer = None;
        arrays_cmd.vertex_first = 2;
        arrays_cmd.vertex_count = 6;
        for bv in [7i32, -3i32] {
            arrays_cmd.base_vertex = bv;
            match resolve_worker_draw_kind(&arrays_cmd, &mut bus).unwrap() {
                super::WorkerDrawKind::Arrays {
                    vertex_count,
                    first_vertex,
                } => {
                    assert_eq!(vertex_count, 6);
                    assert_eq!(first_vertex, 2);
                }
                super::WorkerDrawKind::Indexed { .. } => panic!("expected Arrays draw"),
            }
        }
        let mut idx_bus = SparseBus::default();
        idx_bus.map_zero(0x1000, 64);
        let mut indexed_cmd = base_draw.clone();
        indexed_cmd.index_buffer = Some(Maxwell3dIndexBufferSnapshot {
            gpu_va: GpuVAddr::new(0x1000),
            limit: GpuVAddr::new(0x100C),
            range: GpuVAddrRange::new(GpuVAddr::new(0x1000), ByteLen::new(12)).unwrap(),
            format_bytes: 4,
            first: 1,
            count: 3,
        });
        for bv in [7i32, -3i32] {
            indexed_cmd.base_vertex = bv;
            match resolve_worker_draw_kind(&indexed_cmd, &mut idx_bus).unwrap() {
                super::WorkerDrawKind::Indexed {
                    index_count,
                    first_index,
                    vertex_offset,
                    ..
                } => {
                    assert_eq!(index_count, 3);
                    assert_eq!(first_index, 1);
                    assert_eq!(vertex_offset, bv);
                }
                super::WorkerDrawKind::Arrays { .. } => panic!("expected Indexed draw"),
            }
        }
        d = base_draw.clone();
        d.rt0 = None;
        d.render_targets = vec![None, Some(valid_rt)]; // RT_CONTROL = 0x82
        assert_eq!(
            sink.draw(&d, &mut bus),
            Err(GpuExecError::InvalidSurface("maxwell3d_draw_missing_rt"))
        );
        d = base_draw.clone();
        d.render_targets = vec![Some(valid_rt); 9];
        assert_eq!(sink.draw(&d, &mut bus), unsupported_mode);
        d = base_draw.clone();
        d.rt0 = None;
        d.render_targets = vec![None];
        assert_eq!(
            sink.draw(&d, &mut bus),
            Err(GpuExecError::InvalidSurface("maxwell3d_draw_missing_rt"))
        );
        d = base_draw.clone();
        d.render_targets.clear();
        assert_eq!(sink.draw(&d, &mut bus), unsupported_mode);
        d = base_draw.clone();
        d.vertex_program.enabled = false;
        assert_eq!(sink.draw(&d, &mut bus), unsupported_mode);
        d = base_draw.clone();
        d.fragment_program.enabled = false;
        assert_eq!(sink.draw(&d, &mut bus), unsupported_mode);
        d = base_draw;
        d.depth_state.write_enable = true;
        assert_eq!(
            sink.draw(&d, &mut bus),
            Err(GpuExecError::InvalidSurface("maxwell3d_missing_zeta"))
        );
        assert!(!sink.has_spawned_worker());

        // finish() propagates disconnected worker error instead of returning Ok(Default).
        let (dead_tx, dead_rx) = std::sync::mpsc::sync_channel(1);
        drop(dead_rx);
        let mut dead_sink = VkMaxwell3dSink::new(VkMaxwell3dSinkConfig::default());
        dead_sink.worker = Some(super::WorkerHandle {
            tx: dead_tx,
            alive: std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false)),
            depth_reconfigures: std::sync::Arc::new(std::sync::atomic::AtomicU64::new(0)),
            join: None,
        });
        assert!(dead_sink.finish().is_err());
    }

    #[test]
    fn rtx_u32_indexed_draw_and_drop_shuts_down_worker_cleanly() {
        let mut bus = SparseBus::default();
        let mut exec = MaxwellChannelExecutor::new(
            ChannelHandle::from_raw_parts(1, 3).unwrap(),
            GpuExecLimits::default(),
        )
        .unwrap();
        let mut sink = VkMaxwell3dSink::new(VkMaxwell3dSinkConfig {
            validation: true,
            ..VkMaxwell3dSinkConfig::default()
        });
        let (w, h) = (8u32, 8u32);
        let vs = build_shader_stream(
            MaxwellHeader::synthetic_vertex(&[(0, 0xF)], 0xF, &[]),
            &[enc_ald(0, 0x80, 3), enc_ast(0, 0x70, 3), enc_exit()],
        );
        let fs = build_shader_stream(
            MaxwellHeader::synthetic_fragment(&[], 0xF, false),
            &[
                enc_ldc_b32(0, 0, 0),
                enc_ldc_b32(1, 0, 4),
                enc_ldc_b32(2, 0, 8),
                enc_ldc_b32(3, 0, 12),
                enc_exit(),
            ],
        );
        bus.write_bytes(0x0010_0000, &vs);
        bus.write_bytes(0x0010_0400, &fs);
        // Vertices 0..3 are degenerate/offscreen; vertices 3..6 form the fullscreen triangle,
        // selected via GLOBAL_BASE_VERTEX_INDEX (0x050D) = 3 with U32 indices [0, 1, 2].
        let verts = encode_f32s(&[
            -2.0, -2.0, 0.0, 1.0, -2.0, -2.0, 0.0, 1.0, -2.0, -2.0, 0.0,
            1.0, // 0..3 offscreen
            -1.0, -1.0, 0.0, 1.0, 3.0, -1.0, 0.0, 1.0, -1.0, 3.0, 0.0, 1.0, // 3..6 fullscreen
        ]);
        bus.write_bytes(0x0020_0000, &verts);
        bus.write_words(0x0021_0000, &[0u32, 1, 2]);
        bus.write_words(0x0022_0000, &[0, 0, 1.0f32.to_bits(), 1.0f32.to_bits()]);
        bus.map_zero(
            0x0030_0000,
            usize::try_from(w.wrapping_mul(h).wrapping_mul(4)).unwrap(),
        );

        let mut pb = Vec::new();
        push_one(&mut pb, 0x0000, 0xB197);
        push_bind_rt0(&mut pb, 0x0030_0000, w * 4, h, 0xD5, 1 << 12);
        push_bind_viewport(&mut pb, w, h);
        push_inc(
            &mut pb,
            maxwell3d_reg::CLEAR_COLOR_BASE,
            &[0, 0, 0, 1.0f32.to_bits()],
        );
        push_one(&mut pb, maxwell3d_reg::CLEAR_SURFACE, 0x3C);
        push_one(&mut pb, maxwell3d_reg::CONST_BUFFER_SIZE, 16);
        push_one(&mut pb, maxwell3d_reg::CONST_BUFFER_ADDRESS_HIGH, 0);
        push_one(
            &mut pb,
            maxwell3d_reg::CONST_BUFFER_ADDRESS_LOW,
            0x0022_0000,
        );
        let frag_bg = maxwell3d_reg::BIND_GROUPS_BASE + 4 * maxwell3d_reg::BIND_GROUP_STRIDE;
        push_one(&mut pb, frag_bg + maxwell3d_reg::BIND_GROUP_CB_OFFSET, 1);
        push_programs_and_vb(
            &mut pb,
            0x0010_0000,
            0,
            0x0400,
            0x0020_0000,
            verts.len(),
            0x10,
        );
        push_one(
            &mut pb,
            maxwell3d_reg::VERTEX_ATTRIB_FORMAT_BASE,
            encode_vertex_attrib(0, 0, 0, 0x01, 7),
        );
        push_one(&mut pb, maxwell3d_reg::COLOR_MASK_BASE, 0x1111);
        // Index buffer format=2 => U32 (4 bytes), GLOBAL_BASE_VERTEX_INDEX (0x050D) = 3
        push_one(&mut pb, 0x050D, 3);
        push_inc(
            &mut pb,
            maxwell3d_reg::INDEX_BUFFER_BASE,
            &[0, 0x0021_0000, 0, 0x0021_000B, 2, 0],
        );
        push_one(&mut pb, maxwell3d_reg::DRAW_BEGIN, 4);
        push_one(&mut pb, maxwell3d_reg::INDEX_BUFFER_COUNT, 3);
        push_one(&mut pb, maxwell3d_reg::DRAW_END, 0);

        bus.write_words(0x0050_0000, &pb);
        exec.submit_gpfifo_with_3d_sink(
            WorkSeq::new(1),
            &[make_gpfifo_entry(0x0050_0000, pb.len())],
            &mut bus,
            &mut sink,
        )
        .unwrap();
        assert_eq!(
            bus.read_bytes(0x0030_0000 + u64::from((4 * w + 4) * 4), 4),
            vec![0, 0, 255, 255]
        );
        let alive = sink.worker_alive_flag().unwrap();
        assert!(alive.load(Ordering::Acquire));
        drop(sink);
        assert!(!alive.load(Ordering::Acquire));
    }

    #[test]
    fn rtx_e2e_separate_color_and_depth_only_clears_with_occlusion() {
        let mut bus = SparseBus::default();
        let mut exec = MaxwellChannelExecutor::new(
            ChannelHandle::from_raw_parts(1, 4).unwrap(),
            GpuExecLimits::default(),
        )
        .unwrap();
        let mut sink = VkMaxwell3dSink::new(VkMaxwell3dSinkConfig {
            validation: true,
            ..VkMaxwell3dSinkConfig::default()
        });
        let (w, h) = (16u32, 16u32);
        let vs = build_shader_stream(
            MaxwellHeader::synthetic_vertex(&[(0, 0xF)], 0xF, &[]),
            &[enc_ald(0, 0x80, 3), enc_ast(0, 0x70, 3), enc_exit()],
        );
        let fs = build_shader_stream(
            MaxwellHeader::synthetic_fragment(&[], 0xF, false),
            &[
                enc_ldc_b32(0, 0, 0),
                enc_ldc_b32(1, 0, 4),
                enc_ldc_b32(2, 0, 8),
                enc_ldc_b32(3, 0, 12),
                enc_exit(),
            ],
        );
        bus.write_bytes(0x0010_0000, &vs);
        bus.write_bytes(0x0010_0400, &fs);
        // Tri 0 (0..3): z=0.2 (near, red); Tri 1 (3..6): z=0.8 (far, green -> occluded!)
        let verts = encode_f32s(&[
            -1.0, -1.0, 0.2, 1.0, 3.0, -1.0, 0.2, 1.0, -1.0, 3.0, 0.2, 1.0, // near
            -1.0, -1.0, 0.8, 1.0, 3.0, -1.0, 0.8, 1.0, -1.0, 3.0, 0.8, 1.0, // far
        ]);
        bus.write_bytes(0x0020_0000, &verts);
        bus.map_zero(0x0022_0000, 16);
        let rt_bytes = usize::try_from(w.wrapping_mul(h).wrapping_mul(4)).unwrap();
        bus.map_zero(0x0030_0000, rt_bytes);
        bus.map_zero(0x0031_0000, rt_bytes);

        let mut pb = Vec::new();
        push_one(&mut pb, 0x0000, 0xB197);
        push_bind_rt0(&mut pb, 0x0030_0000, w * 4, h, 0xD5, 1 << 12);
        push_inc(
            &mut pb,
            maxwell3d_reg::ZETA_BASE,
            &[0, 0x0031_0000, 0x0A, 1 << 12, 0],
        );
        push_inc(&mut pb, maxwell3d_reg::ZETA_SIZE_BASE, &[w, h, 1]);
        push_one(&mut pb, maxwell3d_reg::ZETA_ENABLE, 1);
        push_bind_viewport(&mut pb, w, h);

        // Two separate CLEAR_SURFACE ops (matching deko3d dkCmdBufClearColor + dkCmdBufClearDepthStencil):
        // 1) Color-only clear (0x3C)
        push_inc(
            &mut pb,
            maxwell3d_reg::CLEAR_COLOR_BASE,
            &[0, 0, 0, 1.0f32.to_bits()],
        );
        push_one(&mut pb, maxwell3d_reg::CLEAR_SURFACE, 0x3C);
        // 2) Depth-only clear (0x01 -> cmd.rt == None!)
        push_one(&mut pb, maxwell3d_reg::CLEAR_DEPTH, 1.0f32.to_bits());
        push_one(&mut pb, maxwell3d_reg::CLEAR_SURFACE, 0x01);

        push_one(&mut pb, maxwell3d_reg::CONST_BUFFER_SIZE, 16);
        push_one(&mut pb, maxwell3d_reg::CONST_BUFFER_ADDRESS_HIGH, 0);
        push_one(
            &mut pb,
            maxwell3d_reg::CONST_BUFFER_ADDRESS_LOW,
            0x0022_0000,
        );
        push_one(&mut pb, maxwell3d_reg::CONST_BUFFER_OFFSET, 0);
        push_non_inc(
            &mut pb,
            maxwell3d_reg::CONST_BUFFER_DATA_FIRST,
            &[1.0f32.to_bits(), 0, 0, 1.0f32.to_bits()],
        );
        let frag_bg = maxwell3d_reg::BIND_GROUPS_BASE + 4 * maxwell3d_reg::BIND_GROUP_STRIDE;
        push_one(&mut pb, frag_bg + maxwell3d_reg::BIND_GROUP_CB_OFFSET, 1);
        push_programs_and_vb(
            &mut pb,
            0x0010_0000,
            0,
            0x0400,
            0x0020_0000,
            verts.len(),
            0x10,
        );
        push_one(
            &mut pb,
            maxwell3d_reg::VERTEX_ATTRIB_FORMAT_BASE,
            encode_vertex_attrib(0, 0, 0, 0x01, 7),
        );
        push_one(&mut pb, maxwell3d_reg::COLOR_MASK_BASE, 0x1111);
        push_one(&mut pb, maxwell3d_reg::DEPTH_TEST_ENABLE, 1);
        push_one(&mut pb, maxwell3d_reg::DEPTH_WRITE_ENABLE, 1);
        push_one(&mut pb, maxwell3d_reg::DEPTH_TEST_FUNC, 2); // Less

        // Draw 1: near red triangle (z=0.2)
        push_one(&mut pb, maxwell3d_reg::DRAW_BEGIN, 4);
        push_one(&mut pb, maxwell3d_reg::VERTEX_BUFFER_FIRST, 0);
        push_one(&mut pb, maxwell3d_reg::VERTEX_BUFFER_COUNT, 3);
        push_one(&mut pb, maxwell3d_reg::DRAW_END, 0);

        // Draw 2: far green triangle (z=0.8) -> must be occluded by z=0.2!
        push_one(&mut pb, maxwell3d_reg::CONST_BUFFER_OFFSET, 0);
        push_non_inc(
            &mut pb,
            maxwell3d_reg::CONST_BUFFER_DATA_FIRST,
            &[0, 1.0f32.to_bits(), 0, 1.0f32.to_bits()],
        );
        push_one(&mut pb, maxwell3d_reg::DRAW_BEGIN, 4);
        push_one(&mut pb, maxwell3d_reg::VERTEX_BUFFER_FIRST, 3);
        push_one(&mut pb, maxwell3d_reg::VERTEX_BUFFER_COUNT, 3);
        push_one(&mut pb, maxwell3d_reg::DRAW_END, 0);

        bus.write_words(0x0050_0000, &pb);
        let stats = exec
            .submit_gpfifo_with_3d_sink(
                WorkSeq::new(1),
                &[make_gpfifo_entry(0x0050_0000, pb.len())],
                &mut bus,
                &mut sink,
            )
            .unwrap();
        assert_eq!((stats.clears_3d, stats.draws_3d), (2, 2));
        assert_eq!(
            bus.read_bytes(0x0030_0000 + u64::from((8 * w + 8) * 4), 4),
            vec![255, 0, 0, 255]
        );

        // Verify ZETA in guest RAM was updated to z=0.2 by Draw 1!
        let center_z = f32::from_le_bytes(
            bus.read_bytes(0x0031_0000 + u64::from((8 * w + 8) * 4), 4)
                .try_into()
                .unwrap(),
        );
        assert!(
            (center_z - 0.2).abs() < 1e-4,
            "expected Z~0.2 in guest RAM, got {center_z}"
        );
        assert_eq!(sink.finish().unwrap().error_count, 0);
    }

    fn setup_solid_cbuf_shaders_and_right_half_vb(bus: &mut SparseBus) -> usize {
        let vs = build_shader_stream(
            MaxwellHeader::synthetic_vertex(&[(0, 0xF)], 0xF, &[]),
            &[enc_ald(0, 0x80, 3), enc_ast(0, 0x70, 3), enc_exit()],
        );
        let fs = build_shader_stream(
            MaxwellHeader::synthetic_fragment(&[], 0xF, false),
            &[
                enc_ldc_b32(0, 0, 0),
                enc_ldc_b32(1, 0, 4),
                enc_ldc_b32(2, 0, 8),
                enc_ldc_b32(3, 0, 12),
                enc_exit(),
            ],
        );
        bus.write_bytes(0x0010_0000, &vs);
        bus.write_bytes(0x0010_0400, &fs);
        // Right-half quad (2 tris covering NDC x in [0, 1], y in [-1, 1]) + left-half quad (NDC x in [-1, 0])
        let verts = encode_f32s(&[
            // 0..6: right half (x >= 0)
            0.0, -1.0, 0.5, 1.0, 1.0, -1.0, 0.5, 1.0, 1.0, 1.0, 0.5, 1.0, // tri A
            0.0, -1.0, 0.5, 1.0, 1.0, 1.0, 0.5, 1.0, 0.0, 1.0, 0.5, 1.0, // tri B
            // 6..12: left half (x <= 0)
            -1.0, -1.0, 0.5, 1.0, 0.0, -1.0, 0.5, 1.0, 0.0, 1.0, 0.5, 1.0, // tri C
            -1.0, -1.0, 0.5, 1.0, 0.0, 1.0, 0.5, 1.0, -1.0, 1.0, 0.5, 1.0, // tri D
        ]);
        bus.write_bytes(0x0020_0000, &verts);
        verts.len()
    }

    fn push_bind_solid_cbuf_and_vb(pb: &mut Vec<u32>, cb_va: u64, vb_len: usize, color: [f32; 4]) {
        push_one(pb, maxwell3d_reg::CONST_BUFFER_SIZE, 16);
        push_one(pb, maxwell3d_reg::CONST_BUFFER_ADDRESS_HIGH, va_hi(cb_va));
        push_one(pb, maxwell3d_reg::CONST_BUFFER_ADDRESS_LOW, va_lo(cb_va));
        push_one(pb, maxwell3d_reg::CONST_BUFFER_OFFSET, 0);
        push_non_inc(
            pb,
            maxwell3d_reg::CONST_BUFFER_DATA_FIRST,
            &[
                color[0].to_bits(),
                color[1].to_bits(),
                color[2].to_bits(),
                color[3].to_bits(),
            ],
        );
        let frag_bg = maxwell3d_reg::BIND_GROUPS_BASE + 4 * maxwell3d_reg::BIND_GROUP_STRIDE;
        push_one(pb, frag_bg + maxwell3d_reg::BIND_GROUP_CB_OFFSET, 1);
        push_programs_and_vb(pb, 0x0010_0000, 0, 0x0400, 0x0020_0000, vb_len, 0x10);
        push_one(
            pb,
            maxwell3d_reg::VERTEX_ATTRIB_FORMAT_BASE,
            encode_vertex_attrib(0, 0, 0, 0x01, 7),
        );
        push_one(pb, maxwell3d_reg::COLOR_MASK_BASE, 0x1111);
    }

    #[test]
    fn rtx_b1_clear_i2m_write_then_draw_preserves_guest_texels() {
        let mut bus = SparseBus::default();
        let mut exec = MaxwellChannelExecutor::new(
            ChannelHandle::from_raw_parts(1, 5).unwrap(),
            GpuExecLimits::default(),
        )
        .unwrap();
        let mut sink = VkMaxwell3dSink::new(VkMaxwell3dSinkConfig {
            validation: true,
            ..VkMaxwell3dSinkConfig::default()
        });
        let (w, h) = (16u32, 16u32);
        let vb_len = setup_solid_cbuf_shaders_and_right_half_vb(&mut bus);
        let (cb_va, rt_lin_va, rt_bl_va) = (0x0022_0000u64, 0x0030_0000u64, 0x0040_0000u64);
        bus.map_zero(cb_va, 16);
        bus.map_zero(
            rt_lin_va,
            usize::try_from(w.wrapping_mul(h).wrapping_mul(4)).unwrap(),
        );
        let bl_foot = usize::try_from(
            block_linear_footprint_bytes(w * 4, h, 1, 0, 0)
                .unwrap()
                .get(),
        )
        .unwrap();
        bus.map_zero(rt_bl_va, bl_foot);

        // Pass 1 (Pitch-linear 0xD5): CLEAR -> I2M writes yellow [255,255,0,255] at (2,4) -> draw right-half red
        let mut pb1 = Vec::new();
        push_one(&mut pb1, 0x0000, 0xB197);
        push_bind_rt0(&mut pb1, rt_lin_va, w * 4, h, 0xD5, 1 << 12);
        push_bind_viewport(&mut pb1, w, h);
        push_inc(
            &mut pb1,
            maxwell3d_reg::CLEAR_COLOR_BASE,
            &[0, 0, 0, 1.0f32.to_bits()],
        );
        push_one(&mut pb1, maxwell3d_reg::CLEAR_SURFACE, 0x3C);
        // Inline I2M linear write of 1 pixel (4 bytes) at (x=2, y=4) -> byte offset (4*16+2)*4
        let i2m_lin_dst = rt_lin_va + u64::from((4 * w + 2) * 4);
        push_one(&mut pb1, i2m_reg::LINE_LENGTH_IN, 4);
        push_one(&mut pb1, i2m_reg::LINE_COUNT, 1);
        push_one(&mut pb1, i2m_reg::DST_ADDR_HIGH, va_hi(i2m_lin_dst));
        push_one(&mut pb1, i2m_reg::DST_ADDR_LOW, va_lo(i2m_lin_dst));
        push_one(&mut pb1, i2m_reg::DST_PITCH, 4);
        push_one(&mut pb1, i2m_reg::LAUNCH_EXEC, 1); // linear = bit 0
        push_one(
            &mut pb1,
            i2m_reg::LOAD_INLINE_DATA,
            u32::from_le_bytes([255, 255, 0, 255]),
        );
        push_bind_solid_cbuf_and_vb(&mut pb1, cb_va, vb_len, [1.0, 0.0, 0.0, 1.0]);
        push_one(&mut pb1, maxwell3d_reg::DRAW_BEGIN, 4);
        push_one(&mut pb1, maxwell3d_reg::VERTEX_BUFFER_FIRST, 0);
        push_one(&mut pb1, maxwell3d_reg::VERTEX_BUFFER_COUNT, 6);
        push_one(&mut pb1, maxwell3d_reg::DRAW_END, 0);

        bus.write_words(0x0050_0000, &pb1);
        exec.submit_gpfifo_with_3d_sink(
            WorkSeq::new(1),
            &[make_gpfifo_entry(0x0050_0000, pb1.len())],
            &mut bus,
            &mut sink,
        )
        .unwrap();
        assert_eq!(bus.read_bytes(i2m_lin_dst, 4), vec![255, 255, 0, 255]);
        assert_eq!(
            bus.read_bytes(rt_lin_va + u64::from((4 * w + 12) * 4), 4),
            vec![255, 0, 0, 255]
        );

        // Pass 2 (Block-linear 0xCF BGRA8): CLEAR -> I2M block-linear writes BGRA [255,255,0,255] at (2,4) -> draw right-half green
        let mut pb2 = Vec::new();
        push_bind_rt0(&mut pb2, rt_bl_va, w, h, 0xCF, 0);
        push_one(&mut pb2, maxwell3d_reg::CLEAR_SURFACE, 0x3C);
        push_one(&mut pb2, i2m_reg::LINE_LENGTH_IN, 4);
        push_one(&mut pb2, i2m_reg::LINE_COUNT, 1);
        push_one(&mut pb2, i2m_reg::DST_ADDR_HIGH, va_hi(rt_bl_va));
        push_one(&mut pb2, i2m_reg::DST_ADDR_LOW, va_lo(rt_bl_va));
        push_one(&mut pb2, i2m_reg::DST_BLOCK_SIZE, 0);
        push_one(&mut pb2, i2m_reg::DST_WIDTH, w * 4);
        push_one(&mut pb2, i2m_reg::DST_HEIGHT, h);
        push_one(&mut pb2, i2m_reg::DST_DEPTH, 1);
        push_one(&mut pb2, i2m_reg::DST_LAYER, 0);
        push_one(&mut pb2, i2m_reg::DST_X, 2 * 4);
        push_one(&mut pb2, i2m_reg::DST_Y, 4);
        push_one(&mut pb2, i2m_reg::LAUNCH_EXEC, 0); // block-linear
        push_one(
            &mut pb2,
            i2m_reg::LOAD_INLINE_DATA,
            u32::from_le_bytes([255, 255, 0, 255]),
        );
        push_one(&mut pb2, maxwell3d_reg::CONST_BUFFER_OFFSET, 0);
        push_non_inc(
            &mut pb2,
            maxwell3d_reg::CONST_BUFFER_DATA_FIRST,
            &[0, 1.0f32.to_bits(), 0, 1.0f32.to_bits()],
        );
        push_one(&mut pb2, maxwell3d_reg::DRAW_BEGIN, 4);
        push_one(&mut pb2, maxwell3d_reg::VERTEX_BUFFER_FIRST, 0);
        push_one(&mut pb2, maxwell3d_reg::VERTEX_BUFFER_COUNT, 6);
        push_one(&mut pb2, maxwell3d_reg::DRAW_END, 0);

        bus.write_words(0x0051_0000, &pb2);
        exec.submit_gpfifo_with_3d_sink(
            WorkSeq::new(2),
            &[make_gpfifo_entry(0x0051_0000, pb2.len())],
            &mut bus,
            &mut sink,
        )
        .unwrap();
        let bl_rt = Maxwell3dRenderTarget {
            slot: 0,
            address: GpuVAddr::new(rt_bl_va),
            width: w,
            height: h,
            depth: 1,
            format: 0xCF,
            layout: Maxwell3dSurfaceLayout::BlockLinear {
                block_height_log2: 0,
                block_depth_log2: 0,
            },
            range: GpuVAddrRange::new(
                GpuVAddr::new(rt_bl_va),
                ByteLen::new(u64::try_from(bl_foot).unwrap()),
            )
            .unwrap(),
        };
        let bl_px = read_rt_pixels_from_bus(&bl_rt, &mut bus).unwrap();
        let left_off = usize::try_from((4 * w + 2) * 4).unwrap();
        let right_off = usize::try_from((4 * w + 12) * 4).unwrap();
        assert_eq!(&bl_px[left_off..left_off + 4], &[255, 255, 0, 255]);
        assert_eq!(&bl_px[right_off..right_off + 4], &[0, 255, 0, 255]);
        assert_eq!(sink.finish().unwrap().error_count, 0);
    }

    #[test]
    fn rtx_b1_ping_pong_rt_a_b_a_without_intermediate_clear() {
        let mut bus = SparseBus::default();
        let mut exec = MaxwellChannelExecutor::new(
            ChannelHandle::from_raw_parts(1, 6).unwrap(),
            GpuExecLimits::default(),
        )
        .unwrap();
        let mut sink = VkMaxwell3dSink::new(VkMaxwell3dSinkConfig {
            validation: true,
            ..VkMaxwell3dSinkConfig::default()
        });
        let (w, h) = (16u32, 16u32);
        let vb_len = setup_solid_cbuf_shaders_and_right_half_vb(&mut bus);
        let (cb_va, rt_first_va, rt_second_va) = (0x0022_0000u64, 0x0030_0000u64, 0x0032_0000u64);
        let (zeta_first_va, zeta_second_va) = (0x0034_0000u64, 0x0036_0000u64);
        let rt_bytes = usize::try_from(w.wrapping_mul(h).wrapping_mul(4)).unwrap();
        bus.map_zero(cb_va, 16);
        bus.map_zero(rt_first_va, rt_bytes);
        bus.map_zero(rt_second_va, rt_bytes);
        bus.map_zero(zeta_first_va, rt_bytes);
        bus.map_zero(zeta_second_va, rt_bytes);

        // Step 1: Clear RT A (+ ZETA A) and draw left-half red (verts 6..12)
        // Step 2: Clear RT B (same w,h,format -> reuses session!) and draw full-right green (verts 0..6)
        // Step 3: Switch back to RT A (NO intermediate clear!) and draw right-half blue (verts 0..6)
        let mut pb = Vec::new();
        push_one(&mut pb, 0x0000, 0xB197);
        push_bind_rt0(&mut pb, rt_first_va, w * 4, h, 0xD5, 1 << 12);
        push_inc(
            &mut pb,
            maxwell3d_reg::ZETA_BASE,
            &[0, va_lo(zeta_first_va), 0x0A, 1 << 12, 0],
        );
        push_inc(&mut pb, maxwell3d_reg::ZETA_SIZE_BASE, &[w, h, 1]);
        push_one(&mut pb, maxwell3d_reg::ZETA_ENABLE, 1);
        push_bind_viewport(&mut pb, w, h);
        push_inc(
            &mut pb,
            maxwell3d_reg::CLEAR_COLOR_BASE,
            &[0, 0, 0, 1.0f32.to_bits()],
        );
        push_one(&mut pb, maxwell3d_reg::CLEAR_DEPTH, 1.0f32.to_bits());
        push_one(&mut pb, maxwell3d_reg::CLEAR_SURFACE, 0x3D);
        push_bind_solid_cbuf_and_vb(&mut pb, cb_va, vb_len, [1.0, 0.0, 0.0, 1.0]);
        push_one(&mut pb, maxwell3d_reg::DRAW_BEGIN, 4);
        push_one(&mut pb, maxwell3d_reg::VERTEX_BUFFER_FIRST, 6);
        push_one(&mut pb, maxwell3d_reg::VERTEX_BUFFER_COUNT, 6);
        push_one(&mut pb, maxwell3d_reg::DRAW_END, 0);

        push_bind_rt0(&mut pb, rt_second_va, w * 4, h, 0xD5, 1 << 12);
        push_one(&mut pb, maxwell3d_reg::CLEAR_SURFACE, 0x3C);
        push_one(&mut pb, maxwell3d_reg::CONST_BUFFER_OFFSET, 0);
        push_non_inc(
            &mut pb,
            maxwell3d_reg::CONST_BUFFER_DATA_FIRST,
            &[0, 1.0f32.to_bits(), 0, 1.0f32.to_bits()],
        );
        push_one(&mut pb, maxwell3d_reg::DRAW_BEGIN, 4);
        push_one(&mut pb, maxwell3d_reg::VERTEX_BUFFER_FIRST, 0);
        push_one(&mut pb, maxwell3d_reg::VERTEX_BUFFER_COUNT, 6);
        push_one(&mut pb, maxwell3d_reg::DRAW_END, 0);

        // Back to RT A with NO clear!
        push_bind_rt0(&mut pb, rt_first_va, w * 4, h, 0xD5, 1 << 12);
        push_one(&mut pb, maxwell3d_reg::CONST_BUFFER_OFFSET, 0);
        push_non_inc(
            &mut pb,
            maxwell3d_reg::CONST_BUFFER_DATA_FIRST,
            &[0, 0, 1.0f32.to_bits(), 1.0f32.to_bits()],
        );
        push_one(&mut pb, maxwell3d_reg::DRAW_BEGIN, 4);
        push_one(&mut pb, maxwell3d_reg::VERTEX_BUFFER_FIRST, 0);
        push_one(&mut pb, maxwell3d_reg::VERTEX_BUFFER_COUNT, 6);
        push_one(&mut pb, maxwell3d_reg::DRAW_END, 0);

        bus.write_words(0x0050_0000, &pb);
        exec.submit_gpfifo_with_3d_sink(
            WorkSeq::new(1),
            &[make_gpfifo_entry(0x0050_0000, pb.len())],
            &mut bus,
            &mut sink,
        )
        .unwrap();

        let left_px_off = u64::from((8 * w + 4) * 4);
        let right_px_off = u64::from((8 * w + 12) * 4);
        assert_eq!(
            bus.read_bytes(rt_first_va + left_px_off, 4),
            vec![255, 0, 0, 255]
        );
        assert_eq!(
            bus.read_bytes(rt_first_va + right_px_off, 4),
            vec![0, 0, 255, 255]
        );
        assert_eq!(
            bus.read_bytes(rt_second_va + right_px_off, 4),
            vec![0, 255, 0, 255]
        );

        // Switching to zero-filled zeta_second_va (depth=0.0) with depth_test LESS rejects z=0.5,
        // leaving RT A right-half blue (not overwritten by green)!
        let mut pb_second_z = Vec::new();
        push_inc(
            &mut pb_second_z,
            maxwell3d_reg::ZETA_BASE,
            &[0, va_lo(zeta_second_va), 0x0A, 1 << 12, 0],
        );
        push_one(&mut pb_second_z, maxwell3d_reg::CONST_BUFFER_OFFSET, 0);
        push_non_inc(
            &mut pb_second_z,
            maxwell3d_reg::CONST_BUFFER_DATA_FIRST,
            &[0, 1.0f32.to_bits(), 0, 1.0f32.to_bits()],
        );
        push_one(&mut pb_second_z, maxwell3d_reg::DEPTH_TEST_ENABLE, 1);
        push_one(&mut pb_second_z, maxwell3d_reg::DEPTH_TEST_FUNC, 2);
        push_one(&mut pb_second_z, maxwell3d_reg::DRAW_BEGIN, 4);
        push_one(&mut pb_second_z, maxwell3d_reg::VERTEX_BUFFER_FIRST, 0);
        push_one(&mut pb_second_z, maxwell3d_reg::VERTEX_BUFFER_COUNT, 6);
        push_one(&mut pb_second_z, maxwell3d_reg::DRAW_END, 0);
        bus.write_words(0x0052_0000, &pb_second_z);
        exec.submit_gpfifo_with_3d_sink(
            WorkSeq::new(2),
            &[make_gpfifo_entry(0x0052_0000, pb_second_z.len())],
            &mut bus,
            &mut sink,
        )
        .unwrap();
        assert_eq!(
            bus.read_bytes(rt_first_va + right_px_off, 4),
            vec![0, 0, 255, 255]
        );
        assert_eq!(sink.finish().unwrap().error_count, 0);
    }

    #[test]
    fn rtx_b2_and_d_w10_3_cull_stencil_fail_closed_and_full_target_clear_scissor() {
        // Pure unit checks for resolve_clear_rect & is_full_target_rect boundaries
        let full = CoreScissor {
            enabled: true,
            min_x: 0,
            max_x: 16,
            min_y: 0,
            max_y: 16,
        };
        let upper = Maxwell3dWindowOrigin::default();
        let clip16 = Maxwell3dSurfaceClip {
            x: 0,
            width: 16,
            y: 0,
            height: 16,
        };
        let resolved_full = resolve_clear_rect(Some(full), upper, clip16, 16, 16).unwrap();
        assert!(is_full_target_rect(resolved_full, 16, 16));
        for partial in [
            CoreScissor { min_x: 1, ..full },
            CoreScissor { min_y: 1, ..full },
            CoreScissor { max_x: 15, ..full },
            CoreScissor { max_y: 15, ..full },
        ] {
            let rect = resolve_clear_rect(Some(partial), upper, clip16, 16, 16).unwrap();
            assert!(!is_full_target_rect(rect, 16, 16));
        }

        let mut bus = SparseBus::default();
        let mut exec = MaxwellChannelExecutor::new(
            ChannelHandle::from_raw_parts(1, 7).unwrap(),
            GpuExecLimits::default(),
        )
        .unwrap();
        let mut sink = VkMaxwell3dSink::new(VkMaxwell3dSinkConfig {
            validation: true,
            ..VkMaxwell3dSinkConfig::default()
        });
        let (w, h) = (16u32, 16u32);
        let vb_len = setup_solid_cbuf_shaders_and_right_half_vb(&mut bus);
        let (cb_va, rt_va) = (0x0022_0000u64, 0x0030_0000u64);
        bus.map_zero(cb_va, 16);
        bus.map_zero(
            rt_va,
            usize::try_from(w.wrapping_mul(h).wrapping_mul(4)).unwrap(),
        );

        // 1) Full-target scissored CLEAR_SURFACE (D-W10-3) succeeds!
        let mut pb_clear = Vec::new();
        push_one(&mut pb_clear, 0x0000, 0xB197);
        push_bind_rt0(&mut pb_clear, rt_va, w * 4, h, 0xD5, 1 << 12);
        push_bind_viewport(&mut pb_clear, w, h);
        push_one(&mut pb_clear, maxwell3d_reg::CLEAR_CONTROL, 1 << 8); // use_scissor = 1
        push_inc(
            &mut pb_clear,
            maxwell3d_reg::SCISSOR_BASE,
            &[1, w << 16, h << 16],
        );
        push_inc(
            &mut pb_clear,
            maxwell3d_reg::CLEAR_COLOR_BASE,
            &[0, 0, 1.0f32.to_bits(), 1.0f32.to_bits()],
        );
        push_one(&mut pb_clear, maxwell3d_reg::CLEAR_SURFACE, 0x3C);
        push_bind_solid_cbuf_and_vb(&mut pb_clear, cb_va, vb_len, [1.0, 0.0, 0.0, 1.0]);
        bus.write_words(0x0050_0000, &pb_clear);
        exec.submit_gpfifo_with_3d_sink(
            WorkSeq::new(1),
            &[make_gpfifo_entry(0x0050_0000, pb_clear.len())],
            &mut bus,
            &mut sink,
        )
        .unwrap();
        assert_eq!(bus.read_bytes(rt_va, 4), vec![0, 0, 255, 255]);

        // 2) Unknown GL_CULL_FACE (0x0648 = 0x1234) with culling enabled fails closed!
        let mut pb_cull = Vec::new();
        push_one(&mut pb_cull, maxwell3d_reg::GL_CULL_TEST_ENABLED, 1);
        push_one(&mut pb_cull, maxwell3d_reg::GL_CULL_FACE, 0x1234);
        push_one(&mut pb_cull, maxwell3d_reg::DRAW_BEGIN, 4);
        push_one(&mut pb_cull, maxwell3d_reg::VERTEX_BUFFER_FIRST, 0);
        push_one(&mut pb_cull, maxwell3d_reg::VERTEX_BUFFER_COUNT, 6);
        push_one(&mut pb_cull, maxwell3d_reg::DRAW_END, 0);
        bus.write_words(0x0051_0000, &pb_cull);
        assert_eq!(
            exec.submit_gpfifo_with_3d_sink(
                WorkSeq::new(2),
                &[make_gpfifo_entry(0x0051_0000, pb_cull.len())],
                &mut bus,
                &mut sink,
            ),
            Err(GpuExecError::UnsupportedOp {
                op: "maxwell3d_cull_face"
            })
        );

        // 3) Disable cull, enable STENCIL_ENABLE (0x04E0 = 1) with no ZETA bound -> fails closed!
        let mut pb_stencil = Vec::new();
        push_one(&mut pb_stencil, 0x0646, 0);
        push_one(&mut pb_stencil, maxwell3d_reg::STENCIL_ENABLE, 1);
        push_one(&mut pb_stencil, maxwell3d_reg::DRAW_BEGIN, 4);
        push_one(&mut pb_stencil, maxwell3d_reg::VERTEX_BUFFER_FIRST, 0);
        push_one(&mut pb_stencil, maxwell3d_reg::VERTEX_BUFFER_COUNT, 6);
        push_one(&mut pb_stencil, maxwell3d_reg::DRAW_END, 0);
        bus.write_words(0x0052_0000, &pb_stencil);
        assert_eq!(
            exec.submit_gpfifo_with_3d_sink(
                WorkSeq::new(3),
                &[make_gpfifo_entry(0x0052_0000, pb_stencil.len())],
                &mut bus,
                &mut sink,
            ),
            Err(GpuExecError::InvalidSurface("maxwell3d_missing_zeta"))
        );
        assert_eq!(sink.finish().unwrap().error_count, 0);
    }

    #[test]
    fn rtx_b1_scissored_draw_and_same_va_backing_swap() {
        let mut bus = SparseBus::default();
        let mut exec = MaxwellChannelExecutor::new(
            ChannelHandle::from_raw_parts(1, 8).unwrap(),
            GpuExecLimits::default(),
        )
        .unwrap();
        let mut sink = VkMaxwell3dSink::new(VkMaxwell3dSinkConfig {
            validation: true,
            ..VkMaxwell3dSinkConfig::default()
        });
        let (w, h) = (16u32, 16u32);
        let vb_len = setup_solid_cbuf_shaders_and_right_half_vb(&mut bus);
        let (cb_va, rt_va) = (0x0022_0000u64, 0x0030_0000u64);
        let rt_bytes = usize::try_from(w.wrapping_mul(h).wrapping_mul(4)).unwrap();
        bus.map_zero(cb_va, 16);
        bus.map_zero(rt_va, rt_bytes);

        // 1) Clear red -> I2M writes blue at (2,4) -> draw green with SCISSOR_TEST[0] = (8..16, 0..16)
        let mut pb1 = Vec::new();
        push_one(&mut pb1, 0x0000, 0xB197);
        push_bind_rt0(&mut pb1, rt_va, w * 4, h, 0xD5, 1 << 12);
        push_bind_viewport(&mut pb1, w, h);
        push_inc(
            &mut pb1,
            maxwell3d_reg::CLEAR_COLOR_BASE,
            &[1.0f32.to_bits(), 0, 0, 1.0f32.to_bits()],
        );
        push_one(&mut pb1, maxwell3d_reg::CLEAR_SURFACE, 0x3C);
        let i2m_dst = rt_va + u64::from((4 * w + 2) * 4);
        push_one(&mut pb1, i2m_reg::LINE_LENGTH_IN, 4);
        push_one(&mut pb1, i2m_reg::LINE_COUNT, 1);
        push_one(&mut pb1, i2m_reg::DST_ADDR_HIGH, va_hi(i2m_dst));
        push_one(&mut pb1, i2m_reg::DST_ADDR_LOW, va_lo(i2m_dst));
        push_one(&mut pb1, i2m_reg::DST_PITCH, 4);
        push_one(&mut pb1, i2m_reg::LAUNCH_EXEC, 1);
        push_one(
            &mut pb1,
            i2m_reg::LOAD_INLINE_DATA,
            u32::from_le_bytes([0, 0, 255, 255]),
        );
        push_bind_solid_cbuf_and_vb(&mut pb1, cb_va, vb_len, [0.0, 1.0, 0.0, 1.0]);
        push_inc(
            &mut pb1,
            maxwell3d_reg::SCISSOR_BASE,
            &[1, 8 | (w << 16), h << 16],
        );
        push_one(&mut pb1, maxwell3d_reg::DRAW_BEGIN, 4);
        push_one(&mut pb1, maxwell3d_reg::VERTEX_BUFFER_FIRST, 0);
        push_one(&mut pb1, maxwell3d_reg::VERTEX_BUFFER_COUNT, 12);
        push_one(&mut pb1, maxwell3d_reg::DRAW_END, 0);

        bus.write_words(0x0050_0000, &pb1);
        exec.submit_gpfifo_with_3d_sink(
            WorkSeq::new(1),
            &[make_gpfifo_entry(0x0050_0000, pb1.len())],
            &mut bus,
            &mut sink,
        )
        .unwrap();
        assert_eq!(bus.read_bytes(i2m_dst, 4), vec![0, 0, 255, 255]);
        assert_eq!(bus.read_bytes(rt_va, 4), vec![255, 0, 0, 255]);
        assert_eq!(
            bus.read_bytes(rt_va + u64::from((8 * w + 12) * 4), 4),
            vec![0, 255, 0, 255]
        );

        // 2) Same-VA backing swap: Backing 1 (cyan) + right-half red -> swap rt_va to Backing 2 (magenta)
        //    + right-half blue (NO intermediate clear!) -> zero bleed between backings.
        let cyan: Vec<u8> = [0u8, 255, 255, 255].repeat(usize::try_from(w * h).unwrap());
        let magenta: Vec<u8> = [255u8, 0, 255, 255].repeat(usize::try_from(w * h).unwrap());
        bus.write_bytes(rt_va, &cyan);
        let mut pb2 = Vec::new();
        push_one(&mut pb2, maxwell3d_reg::SCISSOR_BASE, 0);
        push_one(&mut pb2, maxwell3d_reg::CONST_BUFFER_OFFSET, 0);
        push_non_inc(
            &mut pb2,
            maxwell3d_reg::CONST_BUFFER_DATA_FIRST,
            &[1.0f32.to_bits(), 0, 0, 1.0f32.to_bits()],
        );
        push_one(&mut pb2, maxwell3d_reg::DRAW_BEGIN, 4);
        push_one(&mut pb2, maxwell3d_reg::VERTEX_BUFFER_FIRST, 0);
        push_one(&mut pb2, maxwell3d_reg::VERTEX_BUFFER_COUNT, 6);
        push_one(&mut pb2, maxwell3d_reg::DRAW_END, 0);
        bus.write_words(0x0051_0000, &pb2);
        exec.submit_gpfifo_with_3d_sink(
            WorkSeq::new(2),
            &[make_gpfifo_entry(0x0051_0000, pb2.len())],
            &mut bus,
            &mut sink,
        )
        .unwrap();
        let backing1 = bus.read_bytes(rt_va, rt_bytes);
        bus.write_bytes(rt_va, &magenta);

        let mut pb3 = Vec::new();
        push_one(&mut pb3, maxwell3d_reg::CONST_BUFFER_OFFSET, 0);
        push_non_inc(
            &mut pb3,
            maxwell3d_reg::CONST_BUFFER_DATA_FIRST,
            &[0, 0, 1.0f32.to_bits(), 1.0f32.to_bits()],
        );
        push_one(&mut pb3, maxwell3d_reg::DRAW_BEGIN, 4);
        push_one(&mut pb3, maxwell3d_reg::VERTEX_BUFFER_FIRST, 0);
        push_one(&mut pb3, maxwell3d_reg::VERTEX_BUFFER_COUNT, 6);
        push_one(&mut pb3, maxwell3d_reg::DRAW_END, 0);
        bus.write_words(0x0052_0000, &pb3);
        exec.submit_gpfifo_with_3d_sink(
            WorkSeq::new(3),
            &[make_gpfifo_entry(0x0052_0000, pb3.len())],
            &mut bus,
            &mut sink,
        )
        .unwrap();
        let left_off = usize::try_from((8 * w + 4) * 4).unwrap();
        let right_off = usize::try_from((8 * w + 12) * 4).unwrap();
        assert_eq!(&backing1[left_off..left_off + 4], &[0, 255, 255, 255]);
        assert_eq!(&backing1[right_off..right_off + 4], &[255, 0, 0, 255]);
        assert_eq!(
            bus.read_bytes(rt_va + u64::try_from(left_off).unwrap(), 4),
            vec![255, 0, 255, 255]
        );
        assert_eq!(
            bus.read_bytes(rt_va + u64::try_from(right_off).unwrap(), 4),
            vec![0, 0, 255, 255]
        );
        assert_eq!(sink.finish().unwrap().error_count, 0);
    }

    #[test]
    fn rtx_b2_multi_zeta_coherence_and_block_linear_zeta_round_trip() {
        let mut bus = SparseBus::default();
        let mut exec = MaxwellChannelExecutor::new(
            ChannelHandle::from_raw_parts(1, 9).unwrap(),
            GpuExecLimits::default(),
        )
        .unwrap();
        let mut sink = VkMaxwell3dSink::new(VkMaxwell3dSinkConfig {
            validation: true,
            ..VkMaxwell3dSinkConfig::default()
        });
        let (w, h) = (16u32, 16u32);
        let vb_len = setup_solid_cbuf_shaders_and_right_half_vb(&mut bus);
        let (cb_va, rt_va, z1_va, z2_va) = (
            0x0022_0000u64,
            0x0030_0000u64,
            0x0031_0000u64,
            0x0032_0000u64,
        );
        let rt_bytes = usize::try_from(w.wrapping_mul(h).wrapping_mul(4)).unwrap();
        let z2_bl_foot = usize::try_from(
            block_linear_footprint_bytes(w * 4, h, 1, 0, 0)
                .unwrap()
                .get(),
        )
        .unwrap();
        bus.map_zero(cb_va, 16);
        bus.map_zero(rt_va, rt_bytes);
        bus.map_zero(z1_va, rt_bytes);
        bus.map_zero(z2_va, z2_bl_foot);

        // #128 [B2] verbatim: Clear color + Z1(linear)=1.0 -> depth-only clear Z2(block-linear)=0.0
        // -> switch back to Z1 and draw red at z=0.5 (PASSES, updates Z1=0.5!)
        // -> switch to Z2 and draw green at z=0.5 (REJECTED by Z2=0.0, RT stays red!).
        let mut pb = Vec::new();
        push_one(&mut pb, 0x0000, 0xB197);
        push_bind_rt0(&mut pb, rt_va, w * 4, h, 0xD5, 1 << 12);
        push_inc(
            &mut pb,
            maxwell3d_reg::ZETA_BASE,
            &[0, va_lo(z1_va), 0x0A, 1 << 12, 0],
        );
        push_inc(&mut pb, maxwell3d_reg::ZETA_SIZE_BASE, &[w, h, 1]);
        push_one(&mut pb, maxwell3d_reg::ZETA_ENABLE, 1);
        push_bind_viewport(&mut pb, w, h);
        push_inc(
            &mut pb,
            maxwell3d_reg::CLEAR_COLOR_BASE,
            &[0, 0, 0, 1.0f32.to_bits()],
        );
        push_one(&mut pb, maxwell3d_reg::CLEAR_DEPTH, 1.0f32.to_bits());
        push_one(&mut pb, maxwell3d_reg::CLEAR_SURFACE, 0x3D);

        // Depth-only clear Z2 (block-linear, tile_mode=0) to 0.0
        push_inc(
            &mut pb,
            maxwell3d_reg::ZETA_BASE,
            &[0, va_lo(z2_va), 0x0A, 0, 0],
        );
        push_one(&mut pb, maxwell3d_reg::CLEAR_DEPTH, 0.0f32.to_bits());
        push_one(&mut pb, maxwell3d_reg::CLEAR_SURFACE, 0x01);

        // Switch back to Z1 (linear, 1.0), draw right-half red at z=0.5 with LESS + write
        push_inc(
            &mut pb,
            maxwell3d_reg::ZETA_BASE,
            &[0, va_lo(z1_va), 0x0A, 1 << 12, 0],
        );
        push_bind_solid_cbuf_and_vb(&mut pb, cb_va, vb_len, [1.0, 0.0, 0.0, 1.0]);
        push_one(&mut pb, maxwell3d_reg::DEPTH_TEST_ENABLE, 1);
        push_one(&mut pb, maxwell3d_reg::DEPTH_WRITE_ENABLE, 1);
        push_one(&mut pb, maxwell3d_reg::DEPTH_TEST_FUNC, 2);
        push_one(&mut pb, maxwell3d_reg::DRAW_BEGIN, 4);
        push_one(&mut pb, maxwell3d_reg::VERTEX_BUFFER_FIRST, 0);
        push_one(&mut pb, maxwell3d_reg::VERTEX_BUFFER_COUNT, 6);
        push_one(&mut pb, maxwell3d_reg::DRAW_END, 0);

        // Switch to Z2 (block-linear, 0.0), draw right-half green at z=0.5 -> REJECTED!
        push_inc(
            &mut pb,
            maxwell3d_reg::ZETA_BASE,
            &[0, va_lo(z2_va), 0x0A, 0, 0],
        );
        push_one(&mut pb, maxwell3d_reg::CONST_BUFFER_OFFSET, 0);
        push_non_inc(
            &mut pb,
            maxwell3d_reg::CONST_BUFFER_DATA_FIRST,
            &[0, 1.0f32.to_bits(), 0, 1.0f32.to_bits()],
        );
        push_one(&mut pb, maxwell3d_reg::DRAW_BEGIN, 4);
        push_one(&mut pb, maxwell3d_reg::VERTEX_BUFFER_FIRST, 0);
        push_one(&mut pb, maxwell3d_reg::VERTEX_BUFFER_COUNT, 6);
        push_one(&mut pb, maxwell3d_reg::DRAW_END, 0);

        bus.write_words(0x0050_0000, &pb);
        exec.submit_gpfifo_with_3d_sink(
            WorkSeq::new(1),
            &[make_gpfifo_entry(0x0050_0000, pb.len())],
            &mut bus,
            &mut sink,
        )
        .unwrap();
        let right_off = u64::from((8 * w + 12) * 4);
        assert_eq!(bus.read_bytes(rt_va + right_off, 4), vec![255, 0, 0, 255]);
        let z1_px = f32::from_le_bytes(bus.read_bytes(z1_va + right_off, 4).try_into().unwrap());
        assert!((z1_px - 0.5).abs() < 1e-4, "expected Z1~0.5, got {z1_px}");
        assert_eq!(sink.finish().unwrap().error_count, 0);
    }

    fn setup_b3_tex_selector_bus(bus: &mut SparseBus, w: u32, h: u32) -> usize {
        let vs = build_shader_stream(
            MaxwellHeader::synthetic_vertex(&[(0, 0xF), (1, 0x3)], 0xF, &[(0, 0x3)]),
            &[
                enc_ald(0, 0x80, 3),
                enc_ast(0, 0x70, 3),
                enc_ald(4, 0x90, 1),
                enc_ast(4, 0x80, 1),
                enc_exit(),
            ],
        );
        let fs = build_shader_stream(
            MaxwellHeader::synthetic_fragment(
                &[(
                    0,
                    [
                        PixelImap::Perspective,
                        PixelImap::Perspective,
                        PixelImap::Unused,
                        PixelImap::Unused,
                    ],
                )],
                0xF,
                false,
            ),
            &[
                enc_ipa(4, 0x20),
                enc_ipa(5, 0x21),
                enc_texs_rgba_2d(0, 2, 4, 5, 0),
                enc_exit(),
            ],
        );
        bus.write_bytes(0x0010_0000, &vs);
        bus.write_bytes(0x0010_0400, &fs);
        let verts = encode_f32s(&[
            -1.0, -1.0, 0.0, 1.0, 0.5, 0.5, 3.0, -1.0, 0.0, 1.0, 0.5, 0.5, -1.0, 3.0, 0.0, 1.0,
            0.5, 0.5,
        ]);
        bus.write_bytes(0x0020_0000, &verts);
        let (cb0_va, cb2_va, header_va, sampler_va) = (
            0x0021_0000u64,
            0x0022_0000u64,
            0x0023_0000u64,
            0x0024_0000u64,
        );
        let (tex0_va, tex1_va, tex2_va, rt_va) = (
            0x0025_0000u64,
            0x0026_0000u64,
            0x0027_0000u64,
            0x0030_0000u64,
        );
        bus.map_zero(tex0_va, 32);
        bus.write_bytes(tex0_va, &[255, 0, 0, 255]);
        bus.map_zero(tex1_va, 32);
        bus.write_bytes(tex1_va, &[0, 0, 0, 255, 255, 255, 255, 255]);
        bus.map_zero(tex2_va, 32);
        bus.write_bytes(tex2_va, &[0, 255, 0, 255]);
        bus.write_words(header_va, &make_tic_a8b8g8r8(tex0_va, 1, 1, false, 32, 1));
        bus.write_words(
            header_va.wrapping_add(32),
            &make_tic_a8b8g8r8(tex1_va, 2, 1, false, 32, 1),
        );
        bus.write_words(
            header_va.wrapping_add(64),
            &make_tic_a8b8g8r8(tex2_va, 1, 1, false, 32, 1),
        );
        bus.write_words(sampler_va, &make_tsc(2, 2, 1, 1));
        bus.write_words(sampler_va.wrapping_add(32), &make_tsc(2, 2, 2, 2));
        bus.write_words(cb0_va, &[0u32, 0, 0, 0]);
        bus.write_words(cb2_va, &[2u32, 0, 0, 0]);
        bus.map_zero(
            rt_va,
            usize::try_from(w.wrapping_mul(h).wrapping_mul(4)).unwrap(),
        );
        verts.len()
    }

    #[test]
    fn rtx_b3_texture_cb_slot_and_sampler_binding_selectors() {
        let mut bus = SparseBus::default();
        let mut exec = MaxwellChannelExecutor::new(
            ChannelHandle::from_raw_parts(1, 10).unwrap(),
            GpuExecLimits::default(),
        )
        .unwrap();
        let mut sink = VkMaxwell3dSink::new(VkMaxwell3dSinkConfig {
            validation: true,
            ..VkMaxwell3dSinkConfig::default()
        });
        let (w, h) = (16u32, 16u32);
        let vb_len = setup_b3_tex_selector_bus(&mut bus, w, h);
        let (cb0_va, cb2_va, header_va, sampler_va, rt_va) = (
            0x0021_0000u64,
            0x0022_0000u64,
            0x0023_0000u64,
            0x0024_0000u64,
            0x0030_0000u64,
        );

        let mut pb = Vec::new();
        push_one(&mut pb, 0x0000, 0xB197);
        push_bind_rt0(&mut pb, rt_va, w * 4, h, 0xD5, 1 << 12);
        push_bind_viewport(&mut pb, w, h);
        push_inc(
            &mut pb,
            maxwell3d_reg::CLEAR_COLOR_BASE,
            &[0, 0, 0, 1.0f32.to_bits()],
        );
        push_one(&mut pb, maxwell3d_reg::CLEAR_SURFACE, 0x3C);
        push_inc(
            &mut pb,
            maxwell3d_reg::TEX_HEADER_BASE,
            &[0, va_lo(header_va), 4],
        );
        push_inc(
            &mut pb,
            maxwell3d_reg::TEX_SAMPLER_BASE,
            &[0, va_lo(sampler_va), 4],
        );
        let frag_bg = maxwell3d_reg::BIND_GROUPS_BASE + 4 * maxwell3d_reg::BIND_GROUP_STRIDE;
        push_one(&mut pb, maxwell3d_reg::CONST_BUFFER_SIZE, 16);
        push_one(&mut pb, maxwell3d_reg::CONST_BUFFER_ADDRESS_HIGH, 0);
        push_one(
            &mut pb,
            maxwell3d_reg::CONST_BUFFER_ADDRESS_LOW,
            va_lo(cb0_va),
        );
        push_one(&mut pb, frag_bg + maxwell3d_reg::BIND_GROUP_CB_OFFSET, 1);
        push_one(
            &mut pb,
            maxwell3d_reg::CONST_BUFFER_ADDRESS_LOW,
            va_lo(cb2_va),
        );
        push_one(
            &mut pb,
            frag_bg + maxwell3d_reg::BIND_GROUP_CB_OFFSET,
            (2 << 4) | 1,
        );
        push_programs_and_vb(&mut pb, 0x0010_0000, 0, 0x0400, 0x0020_0000, vb_len, 0x18);
        push_one(
            &mut pb,
            maxwell3d_reg::VERTEX_ATTRIB_FORMAT_BASE,
            encode_vertex_attrib(0, 0, 0, 0x01, 7),
        );
        push_one(
            &mut pb,
            maxwell3d_reg::VERTEX_ATTRIB_FORMAT_BASE + 1,
            encode_vertex_attrib(1, 0, 16, 0x04, 7),
        );
        push_one(&mut pb, maxwell3d_reg::COLOR_MASK_BASE, 0x1111);

        push_one(&mut pb, 0x0982, 2);
        push_one(&mut pb, maxwell3d_reg::DRAW_BEGIN, 4);
        push_one(&mut pb, maxwell3d_reg::VERTEX_BUFFER_FIRST, 0);
        push_one(&mut pb, maxwell3d_reg::VERTEX_BUFFER_COUNT, 3);
        push_one(&mut pb, maxwell3d_reg::DRAW_END, 0);
        bus.write_words(0x0050_0000, &pb);
        exec.submit_gpfifo_with_3d_sink(
            WorkSeq::new(1),
            &[make_gpfifo_entry(0x0050_0000, pb.len())],
            &mut bus,
            &mut sink,
        )
        .unwrap();
        let center_va = rt_va + u64::from((8 * w + 8) * 4);
        assert_eq!(bus.read_bytes(center_va, 4), vec![0, 255, 0, 255]);

        let mut submit_sel = |bus: &mut SparseBus, seq: u64, pb_va: u64, reg: u16, val: u32| {
            let mut wds = Vec::new();
            push_one(&mut wds, reg, val);
            push_one(&mut wds, maxwell3d_reg::DRAW_BEGIN, 4);
            push_one(&mut wds, maxwell3d_reg::VERTEX_BUFFER_FIRST, 0);
            push_one(&mut wds, maxwell3d_reg::VERTEX_BUFFER_COUNT, 3);
            push_one(&mut wds, maxwell3d_reg::DRAW_END, 0);
            bus.write_words(pb_va, &wds);
            exec.submit_gpfifo_with_3d_sink(
                WorkSeq::new(seq),
                &[make_gpfifo_entry(pb_va, wds.len())],
                bus,
                &mut sink,
            )
            .unwrap();
        };
        submit_sel(&mut bus, 2, 0x0051_0000, 0x0982, 0);
        assert_eq!(bus.read_bytes(center_va, 4), vec![255, 0, 0, 255]);

        bus.write_words(cb0_va, &[1u32]);
        submit_sel(&mut bus, 3, 0x0052_0000, maxwell3d_reg::SAMPLER_BINDING, 0);
        let px_nearest = bus.read_bytes(center_va, 4);
        assert!(
            px_nearest[0] == 0 || px_nearest[0] == 255,
            "expected Nearest 0 or 255, got {px_nearest:?}"
        );

        submit_sel(&mut bus, 4, 0x0053_0000, maxwell3d_reg::SAMPLER_BINDING, 1);
        let px_linear = bus.read_bytes(center_va, 4);
        assert!(
            (126..=129).contains(&px_linear[0]),
            "expected Linear ~127/128, got {px_linear:?}"
        );
        assert_eq!(sink.finish().unwrap().error_count, 0);
    }

    #[test]
    fn unit_b3_b4_and_zeta_helpers_fail_closed() {
        let mut bus = SparseBus::default();
        let (cb_va, header_va, sampler_va, tex_va) = (0x1000u64, 0x2000u64, 0x3000u64, 0x4000u64);
        bus.map_zero(tex_va, 128);
        bus.write_words(cb_va, &[0u32]);
        bus.write_words(sampler_va, &make_tsc(0, 0, 1, 1));
        let mut cbufs = [None; MAX_CONST_BUFFER_SLOTS];
        cbufs[0] = Some(Maxwell3dConstBufferBinding {
            address: GpuVAddr::new(cb_va),
            size: 4,
        });
        let header_pool = Maxwell3dDescriptorPool {
            address: GpuVAddr::new(header_va),
            limit: 0,
        };
        let sampler_pool = Maxwell3dDescriptorPool {
            address: GpuVAddr::new(sampler_va),
            limit: 0,
        };
        let b0 = texture_2d_descriptor_binding(ShaderStage::Fragment, 0);

        // #128 [B3] out-of-range bindless_texture_cb_slot = 18 fails closed.
        assert_eq!(
            fetch_maxwell_textures_2d(
                ShaderStage::Fragment,
                &[Texture2dBinding {
                    binding: b0,
                    cbuf_binding: None,
                    cbuf_byte_offset: 0,
                    target: TexTarget::Color2D,
                }],
                &cbufs,
                18,
                false,
                header_pool,
                sampler_pool,
                &mut bus,
            ),
            Err(GpuExecError::InvalidSurface(
                "maxwell3d_tex_cb_out_of_range"
            ))
        );

        // #128 [B3] invalid sampler_binding = 2 fails closed in draw().
        let mut sink = VkMaxwell3dSink::new(VkMaxwell3dSinkConfig::default());
        let rt = Maxwell3dRenderTarget {
            slot: 0,
            address: GpuVAddr::new(0x1000),
            width: 16,
            height: 4,
            depth: 1,
            format: 0xD5,
            layout: Maxwell3dSurfaceLayout::Linear,
            range: GpuVAddrRange::new(GpuVAddr::new(0x1000), ByteLen::new(64)).unwrap(),
        };
        let mut bad_draw = sample_draw_snapshot(rt);
        bad_draw.sampler_binding = 2;
        assert_eq!(
            sink.draw(&bad_draw, &mut bus),
            Err(GpuExecError::UnsupportedOp {
                op: "maxwell3d_sampler_binding"
            })
        );

        // Wave 22C: unnormalized coords decode cleanly (normalized_coords = false);
        // pitch layout with mipmaps still fails closed with maxwell3d_tic_layout.
        let base_tic = make_tic_a8b8g8r8(tex_va, 8, 2, false, 32, 1);
        let mut unnorm = base_tic;
        unnorm[5] &= !(1 << 31);
        bus.write_words(header_va, &unnorm);
        let unnorm_dec = fetch_maxwell_textures_2d(
            ShaderStage::Fragment,
            &[Texture2dBinding {
                binding: b0,
                cbuf_binding: None,
                cbuf_byte_offset: 0,
                target: TexTarget::Color2D,
            }],
            &cbufs,
            0,
            false,
            header_pool,
            sampler_pool,
            &mut bus,
        )
        .unwrap();
        assert!(!unnorm_dec[0].normalized_coords);

        let mut mip_pitch = base_tic;
        (mip_pitch[3], mip_pitch[7]) = (mip_pitch[3] | (1 << 28), mip_pitch[7] | (1 << 4));
        bus.write_words(header_va, &mip_pitch);
        assert_eq!(
            fetch_maxwell_textures_2d(
                ShaderStage::Fragment,
                &[Texture2dBinding {
                    binding: b0,
                    cbuf_binding: None,
                    cbuf_byte_offset: 0,
                    target: TexTarget::Color2D,
                }],
                &cbufs,
                0,
                false,
                header_pool,
                sampler_pool,
                &mut bus,
            ),
            Err(GpuExecError::UnsupportedOp {
                op: "maxwell3d_tic_layout"
            })
        );

        // ZETA helpers validation & round-trip (Linear + BlockLinear)
        let mut bad_buf = vec![0u8; 64];
        assert_eq!(
            apply_zeta_clear_rect_ds(
                MaxwellZetaFormat::Z32Float,
                &mut bad_buf,
                4,
                Maxwell3dScissor::full_target(4, 4),
                Some(-0.1),
                None,
            ),
            Err(GpuExecError::InvalidSurface(
                "maxwell3d_invalid_clear_depth"
            ))
        );
        let mut z = Maxwell3dZetaTarget {
            address: GpuVAddr::new(0x8000),
            width: 2,
            height: 2,
            depth: 1,
            format: 0x0A,
            layout: Maxwell3dSurfaceLayout::Linear,
            enabled: true,
            range: GpuVAddrRange::new(GpuVAddr::new(0x8000), ByteLen::new(16)).unwrap(),
        };
        bus.map_zero(0x8000, 16);
        let d32: Vec<u8> = [0.75f32; 4].iter().flat_map(|v| v.to_le_bytes()).collect();
        write_zeta_d32_to_bus(&z, &d32, &mut bus).unwrap();
        assert_eq!(read_zeta_d32_from_bus(&z, &mut bus).unwrap(), d32);
        assert_eq!(
            write_zeta_d32_to_bus(&z, &d32[..12], &mut bus),
            Err(GpuExecError::InvalidSurface("maxwell3d_zeta_size_mismatch"))
        );
        z.format = 0x0B;
        assert_eq!(
            read_zeta_d32_from_bus(&z, &mut bus),
            Err(GpuExecError::UnsupportedOp {
                op: "maxwell3d_zeta_format"
            })
        );
        z.format = 0x0A;
        z.width = 0;
        assert!(read_zeta_d32_from_bus(&z, &mut bus).is_err());
        z.width = 2;
        z.height = 0;
        assert!(read_zeta_d32_from_bus(&z, &mut bus).is_err());
        z.height = 2;
        z.address = GpuVAddr::ZERO;
        assert!(read_zeta_d32_from_bus(&z, &mut bus).is_err());
    }

    #[test]
    fn block_linear_writeback_preserves_gob_padding_and_larger_view_for_rt_and_zeta() {
        let va = 0x1000u64;
        let sentinel = 0xA5u8;
        let bl = Maxwell3dSurfaceLayout::BlockLinear {
            block_height_log2: 0,
            block_depth_log2: 0,
        };
        let gob_range = GpuVAddrRange::new(GpuVAddr::new(va), ByteLen::new(512)).unwrap();

        // 1. RT (`0xD5` RGBA8): 8x8 write into 512-byte GOB preserves [256..512) and 16x8 right half.
        {
            let mut bus = SparseBus::default();
            bus.write_bytes(va, &[sentinel; 512]);

            let rt_8x8 = Maxwell3dRenderTarget {
                slot: 0,
                address: GpuVAddr::new(va),
                width: 8,
                height: 8,
                depth: 1,
                format: 0xD5,
                layout: bl,
                range: gob_range,
            };
            let rt_16x8 = Maxwell3dRenderTarget {
                width: 16,
                ..rt_8x8
            };
            let px = [0x11u8, 0x22, 0x33, 0x44];
            let payload_8x8: Vec<u8> = std::iter::repeat_n(px, 64).flatten().collect();
            write_rt_readback_to_bus(&rt_8x8, &payload_8x8, &mut bus).unwrap();

            assert_eq!(bus.read_bytes(va + 256, 256), vec![sentinel; 256]);
            assert_eq!(
                read_rt_pixels_from_bus(&rt_8x8, &mut bus).unwrap(),
                payload_8x8
            );

            let view_16x8 = read_rt_pixels_from_bus(&rt_16x8, &mut bus).unwrap();
            assert_eq!(view_16x8.len(), 512);
            for y in 0..8usize {
                let row_off = y * 16 * 4;
                assert_eq!(
                    &view_16x8[row_off..row_off + 32],
                    &payload_8x8[y * 32..(y + 1) * 32]
                );
                assert_eq!(&view_16x8[row_off + 32..row_off + 64], &[sentinel; 32]);
            }
        }

        // 2. ZETA (`0x0A` D32_SFLOAT): 8x8 write into 512-byte GOB preserves [256..512) and 16x8 right half.
        {
            let mut bus = SparseBus::default();
            bus.write_bytes(va, &[sentinel; 512]);

            let zeta_8x8 = Maxwell3dZetaTarget {
                address: GpuVAddr::new(va),
                width: 8,
                height: 8,
                depth: 1,
                format: 0x0A,
                layout: bl,
                enabled: true,
                range: gob_range,
            };
            let zeta_16x8 = Maxwell3dZetaTarget {
                width: 16,
                ..zeta_8x8
            };
            let depth_word = 0.5f32.to_le_bytes();
            let payload_8x8: Vec<u8> = std::iter::repeat_n(depth_word, 64).flatten().collect();
            write_zeta_d32_to_bus(&zeta_8x8, &payload_8x8, &mut bus).unwrap();

            assert_eq!(bus.read_bytes(va + 256, 256), vec![sentinel; 256]);
            assert_eq!(
                read_zeta_d32_from_bus(&zeta_8x8, &mut bus).unwrap(),
                payload_8x8
            );

            let view_16x8 = read_zeta_d32_from_bus(&zeta_16x8, &mut bus).unwrap();
            assert_eq!(view_16x8.len(), 512);
            for y in 0..8usize {
                let row_off = y * 16 * 4;
                assert_eq!(
                    &view_16x8[row_off..row_off + 32],
                    &payload_8x8[y * 32..(y + 1) * 32]
                );
                assert_eq!(&view_16x8[row_off + 32..row_off + 64], &[sentinel; 32]);
            }
        }
    }

    #[test]
    fn validation_enabled_and_last_vk_error_track_worker_errors_and_clear_on_success() {
        use std::sync::Arc;
        use std::sync::atomic::AtomicBool;
        use std::sync::mpsc;
        use std::thread;

        use super::{WorkerHandle, WorkerMsg};

        let sink_off = VkMaxwell3dSink::new(VkMaxwell3dSinkConfig {
            validation: false,
            ..VkMaxwell3dSinkConfig::default()
        });
        assert!(!sink_off.validation_enabled());
        assert_eq!(sink_off.last_vk_error(), None);

        let mut sink = VkMaxwell3dSink::new(VkMaxwell3dSinkConfig {
            validation: true,
            ..VkMaxwell3dSinkConfig::default()
        });
        assert!(sink.validation_enabled());
        assert_eq!(sink.last_vk_error(), None);

        let mut bus = SparseBus::default();
        let rt_va = 0x0001_0000u64;
        bus.map_zero(rt_va, 16);
        let rt = Maxwell3dRenderTarget {
            slot: 0,
            address: GpuVAddr::new(rt_va),
            width: 8,
            height: 2,
            format: 0xD5,
            layout: Maxwell3dSurfaceLayout::Linear,
            depth: 1,
            range: GpuVAddrRange::new(GpuVAddr::new(rt_va), ByteLen::new(16)).unwrap(),
        };
        let clear_cmd = Maxwell3dClearSnapshot {
            rt_index: 0,
            layer: 0,
            clear_r: true,
            clear_g: true,
            clear_b: true,
            clear_a: true,
            clear_z: false,
            clear_s: false,
            clear_color: [0.0, 1.0, 0.0, 1.0],
            clear_color_bits: [0, 1.0_f32.to_bits(), 0, 1.0_f32.to_bits()],
            clear_depth: 1.0,
            clear_stencil: 0,
            rt: Some(rt),
            zeta: None,
            scissor: None,
            window_origin: Maxwell3dWindowOrigin::default(),
            surface_clip: Maxwell3dSurfaceClip::default(),
            framebuffer_srgb: true,
        };

        // 1. Disconnected worker on clear send -> records vk_worker_disconnected.
        {
            let (tx, rx) = mpsc::sync_channel(1);
            drop(rx);
            sink.worker = Some(WorkerHandle {
                tx,
                alive: Arc::new(AtomicBool::new(false)),
                depth_reconfigures: Arc::new(std::sync::atomic::AtomicU64::new(0)),
                join: None,
            });
            assert_eq!(
                sink.clear(&clear_cmd, &mut bus),
                Err(GpuExecError::InvalidSurface("vk_worker_disconnected"))
            );
            assert_eq!(sink.last_vk_error(), Some("vk_worker_disconnected"));
        }

        // 2. Worker replies with VkBackendError on clear, then Ok on next clear (clears error),
        //    then drops reply channel (records vk_worker_disconnected).
        {
            let (tx, rx) = mpsc::sync_channel::<WorkerMsg>(1);
            let join = thread::spawn(move || {
                if let Ok(WorkerMsg::Clear { reply, .. }) = rx.recv() {
                    let _ = reply.send(Err(VkBackendError::ReadbackError(String::from(
                        "synthetic_vk_fail",
                    ))));
                }
                if let Ok(WorkerMsg::Clear { reply, .. }) = rx.recv() {
                    let _ = reply.send(Ok(vec![0u8; 16]));
                }
                if let Ok(WorkerMsg::Clear { reply, .. }) = rx.recv() {
                    drop(reply);
                }
            });
            sink.worker = Some(WorkerHandle {
                tx,
                alive: Arc::new(AtomicBool::new(true)),
                depth_reconfigures: Arc::new(std::sync::atomic::AtomicU64::new(0)),
                join: Some(join),
            });

            assert_eq!(
                sink.clear(&clear_cmd, &mut bus),
                Err(GpuExecError::InvalidSurface("maxwell3d_vk_backend_error"))
            );
            assert_eq!(
                sink.last_vk_error(),
                Some("GPU readback error: synthetic_vk_fail")
            );

            assert_eq!(sink.clear(&clear_cmd, &mut bus), Ok(()));
            assert_eq!(sink.last_vk_error(), None);

            assert_eq!(
                sink.clear(&clear_cmd, &mut bus),
                Err(GpuExecError::InvalidSurface("vk_worker_disconnected"))
            );
            assert_eq!(sink.last_vk_error(), Some("vk_worker_disconnected"));
        }

        // 3. Disconnected worker on draw send -> records vk_worker_disconnected.
        {
            let vs = build_shader_stream(
                MaxwellHeader::synthetic_vertex(&[], 0xF, &[]),
                &[enc_exit()],
            );
            let fs = build_shader_stream(
                MaxwellHeader::synthetic_fragment(&[], 0xF, false),
                &[enc_exit()],
            );
            bus.write_bytes(0x0002_0000, &vs);
            bus.write_bytes(0x0002_0400, &fs);
            let mut draw_cmd = sample_draw_snapshot(rt);
            draw_cmd.vertex_program.gpu_va = GpuVAddr::new(0x0002_0000);
            draw_cmd.fragment_program.gpu_va = GpuVAddr::new(0x0002_0400);
            draw_cmd.vertex_streams.clear();
            draw_cmd.vertex_attribs.clear();

            let (tx, rx) = mpsc::sync_channel(1);
            drop(rx);
            sink.worker = Some(WorkerHandle {
                tx,
                alive: Arc::new(AtomicBool::new(false)),
                depth_reconfigures: Arc::new(std::sync::atomic::AtomicU64::new(0)),
                join: None,
            });
            sink.last_vk_error = None;
            assert_eq!(
                sink.draw(&draw_cmd, &mut bus),
                Err(GpuExecError::InvalidSurface("vk_worker_disconnected"))
            );
            assert_eq!(sink.last_vk_error(), Some("vk_worker_disconnected"));
        }
    }

    #[test]
    fn clear_rect_mask_and_zeta_rect_helpers_cover_boundaries() {
        let upper = Maxwell3dWindowOrigin::default();
        let lower = Maxwell3dWindowOrigin {
            mode: Maxwell3dWindowOriginMode::LowerLeft,
            flip_y: false,
        };
        let clip6 = Maxwell3dSurfaceClip {
            x: 0,
            width: 8,
            y: 0,
            height: 6,
        };
        let clip8 = Maxwell3dSurfaceClip {
            x: 0,
            width: 8,
            y: 0,
            height: 8,
        };
        assert_eq!(resolve_clear_rect(None, upper, clip6, 0, 8), None);
        assert_eq!(resolve_clear_rect(None, upper, clip6, 8, 0), None);
        assert_eq!(
            resolve_clear_rect(None, upper, clip6, 8, 6),
            Some(Maxwell3dScissor::full_target(8, 6))
        );
        let sc = CoreScissor {
            enabled: true,
            min_x: 2,
            max_x: 12,
            min_y: 1,
            max_y: 10,
        };
        assert_eq!(
            resolve_clear_rect(Some(sc), upper, clip6, 8, 6),
            Some(Maxwell3dScissor {
                x: 2,
                y: 1,
                width: 6,
                height: 5,
            })
        );
        // Asymmetric LowerLeft scissor: clip_h=8, Y=[1,3) -> [5,7).
        let asym = CoreScissor {
            enabled: true,
            min_x: 0,
            max_x: 8,
            min_y: 1,
            max_y: 3,
        };
        assert_eq!(
            resolve_clear_rect(Some(asym), upper, clip8, 8, 8),
            Some(Maxwell3dScissor {
                x: 0,
                y: 1,
                width: 8,
                height: 2,
            })
        );
        assert_eq!(
            resolve_clear_rect(Some(asym), lower, clip8, 8, 8),
            Some(Maxwell3dScissor {
                x: 0,
                y: 5,
                width: 8,
                height: 2,
            })
        );
        // Out-of-range LowerLeft scissor (min_y >= clip_h) clamps to empty None.
        assert_eq!(
            resolve_clear_rect(
                Some(CoreScissor {
                    enabled: true,
                    min_x: 0,
                    max_x: 8,
                    min_y: 8,
                    max_y: 10,
                }),
                lower,
                clip8,
                8,
                8,
            ),
            None
        );
        for empty in [
            CoreScissor {
                enabled: true,
                min_x: 4,
                max_x: 4,
                min_y: 0,
                max_y: 6,
            },
            CoreScissor {
                enabled: true,
                min_x: 0,
                max_x: 8,
                min_y: 3,
                max_y: 3,
            },
            CoreScissor {
                enabled: true,
                min_x: 8,
                max_x: 12,
                min_y: 0,
                max_y: 6,
            },
            CoreScissor {
                enabled: true,
                min_x: 0,
                max_x: 8,
                min_y: 6,
                max_y: 10,
            },
        ] {
            assert_eq!(resolve_clear_rect(Some(empty), upper, clip6, 8, 6), None);
        }
    }

    #[test]
    fn merge_masked_color_rect_covers_rgba_bgra_and_errors() {
        // merge_masked_color_rect: RGBA8 & BGRA8 subrect + error boundaries.
        let mut rgba_in = vec![0u8; 4 * 4 * 4];
        for px in rgba_in.as_chunks_mut::<4>().0 {
            px.copy_from_slice(&[10, 20, 30, 40]);
        }
        let sub = Maxwell3dScissor {
            x: 1,
            y: 1,
            width: 2,
            height: 2,
        };
        let merged_rgba = merge_masked_color_rect(
            &rgba_in,
            MaxwellRtFormat::A8B8G8R8Unorm,
            &[200, 210, 220, 230],
            4,
            sub,
            [true, false, true, false],
        )
        .unwrap();
        assert_eq!(&merged_rgba[0..4], &[10, 20, 30, 40]);
        assert_eq!(&merged_rgba[(5 * 4)..(5 * 4 + 4)], &[200, 20, 220, 40]);
        assert_eq!(&merged_rgba[(10 * 4)..(10 * 4 + 4)], &[200, 20, 220, 40]);
        assert_eq!(&merged_rgba[(15 * 4)..(15 * 4 + 4)], &[10, 20, 30, 40]);

        let mut bgra_in = vec![0u8; 4 * 4 * 4];
        for px in bgra_in.as_chunks_mut::<4>().0 {
            // Native BGRA for RGBA [10, 20, 30, 40] is [30, 20, 10, 40].
            px.copy_from_slice(&[30, 20, 10, 40]);
        }
        // Native BGRA for clear RGBA [200, 210, 220, 230] is [220, 210, 200, 230].
        // Masking G+A ([false, true, false, true]) updates native bytes 1 and 3 -> [30, 210, 10, 230].
        let merged_bgra = merge_masked_color_rect(
            &bgra_in,
            MaxwellRtFormat::A8R8G8B8Unorm,
            &[220, 210, 200, 230],
            4,
            sub,
            [false, true, false, true],
        )
        .unwrap();
        assert_eq!(&merged_bgra[0..4], &[30, 20, 10, 40]);
        assert_eq!(&merged_bgra[(5 * 4)..(5 * 4 + 4)], &[30, 210, 10, 230]);
        // Masking R only ([true, false, false, false]) on BGRA updates native byte 2 (R).
        let merged_bgra_r = merge_masked_color_rect(
            &bgra_in,
            MaxwellRtFormat::A8R8G8B8Unorm,
            &[220, 210, 200, 230],
            4,
            sub,
            [true, false, false, false],
        )
        .unwrap();
        assert_eq!(&merged_bgra_r[(5 * 4)..(5 * 4 + 4)], &[30, 20, 200, 40]);

        // Unsupported format for partial channel merge fails closed.
        assert_eq!(
            merge_masked_color_rect(
                &rgba_in,
                MaxwellRtFormat::R32G32B32A32Float,
                &[0; 16],
                4,
                sub,
                [true, false, false, false],
            ),
            Err(GpuExecError::UnsupportedOp {
                op: "maxwell3d_partial_clear_format"
            })
        );

        // Wrong clear_pixel_native byte length fails closed.
        assert_eq!(
            merge_masked_color_rect(
                &rgba_in,
                MaxwellRtFormat::A8B8G8R8Unorm,
                &[0; 2],
                4,
                sub,
                [true; 4],
            ),
            Err(GpuExecError::InvalidSurface("maxwell3d_invalid_clear_rect"))
        );

        for bad_rect in [
            Maxwell3dScissor {
                x: -1,
                y: 0,
                width: 2,
                height: 2,
            },
            Maxwell3dScissor {
                x: 0,
                y: -1,
                width: 2,
                height: 2,
            },
            Maxwell3dScissor {
                x: 3,
                y: 0,
                width: 2,
                height: 1,
            },
            Maxwell3dScissor {
                x: 0,
                y: 3,
                width: 1,
                height: 2,
            },
        ] {
            assert_eq!(
                merge_masked_color_rect(
                    &rgba_in,
                    MaxwellRtFormat::A8B8G8R8Unorm,
                    &[0; 4],
                    4,
                    bad_rect,
                    [true; 4],
                ),
                Err(GpuExecError::InvalidSurface("maxwell3d_invalid_clear_rect"))
            );
        }

        // apply_zeta_clear_rect: valid subrect + invalid depth / OOB rect boundaries.
    }

    #[test]
    fn zeta_clear_rect_and_empty_scissor_depth_validation() {
        let sub = Maxwell3dScissor {
            x: 1,
            y: 1,
            width: 2,
            height: 2,
        };
        let mut zbuf: Vec<u8> = [1.0f32; 16].iter().flat_map(|v| v.to_le_bytes()).collect();
        let z32 = MaxwellZetaFormat::Z32Float;
        apply_zeta_clear_rect_ds(z32, &mut zbuf, 4, sub, Some(0.25), None).unwrap();
        assert_eq!(&zbuf[0..4], &1.0f32.to_le_bytes());
        assert_eq!(&zbuf[(5 * 4)..(5 * 4 + 4)], &0.25f32.to_le_bytes());
        assert_eq!(&zbuf[(10 * 4)..(10 * 4 + 4)], &0.25f32.to_le_bytes());
        assert_eq!(&zbuf[(15 * 4)..(15 * 4 + 4)], &1.0f32.to_le_bytes());
        let right_edge = Maxwell3dScissor {
            x: 2,
            y: 2,
            width: 2,
            height: 2,
        };
        apply_zeta_clear_rect_ds(z32, &mut zbuf, 4, right_edge, Some(0.75), None).unwrap();
        assert_eq!(&zbuf[(15 * 4)..(15 * 4 + 4)], &0.75f32.to_le_bytes());
        for bad_d in [-0.01f32, 1.01, f32::NAN] {
            assert_eq!(
                apply_zeta_clear_rect_ds(z32, &mut zbuf, 4, sub, Some(bad_d), None),
                Err(GpuExecError::InvalidSurface(
                    "maxwell3d_invalid_clear_depth"
                ))
            );
        }
        for bad_rect in [
            Maxwell3dScissor {
                x: -1,
                y: 0,
                width: 1,
                height: 1,
            },
            Maxwell3dScissor {
                x: 3,
                y: 0,
                width: 2,
                height: 1,
            },
            Maxwell3dScissor {
                x: 0,
                y: 3,
                width: 1,
                height: 2,
            },
        ] {
            assert_eq!(
                apply_zeta_clear_rect_ds(z32, &mut zbuf, 4, bad_rect, Some(0.5), None),
                Err(GpuExecError::InvalidSurface("maxwell3d_invalid_clear_rect"))
            );
        }

        // Invalid clear_depth with empty clipped-out scissor still fails closed before no-op!
        let mut bus = SparseBus::default();
        let mut sink = VkMaxwell3dSink::new(VkMaxwell3dSinkConfig::default());
        let rt = Maxwell3dRenderTarget {
            slot: 0,
            address: GpuVAddr::new(0x1000),
            width: 16,
            height: 4,
            depth: 1,
            format: 0xD5,
            layout: Maxwell3dSurfaceLayout::Linear,
            range: GpuVAddrRange::new(GpuVAddr::new(0x1000), ByteLen::new(64)).unwrap(),
        };
        let zeta = Maxwell3dZetaTarget {
            address: GpuVAddr::new(0x2000),
            width: 4,
            height: 4,
            depth: 1,
            format: 0x0A,
            layout: Maxwell3dSurfaceLayout::Linear,
            enabled: true,
            range: GpuVAddrRange::new(GpuVAddr::new(0x2000), ByteLen::new(64)).unwrap(),
        };
        let empty_sc = Some(CoreScissor {
            enabled: true,
            min_x: 4,
            max_x: 8,
            min_y: 0,
            max_y: 4,
        });
        let bad_z_only = Maxwell3dClearSnapshot {
            rt_index: 0,
            layer: 0,
            rt: None,
            zeta: Some(zeta),
            clear_color: [0.0; 4],
            clear_color_bits: [0; 4],
            clear_depth: 1.5,
            clear_stencil: 0,
            clear_r: false,
            clear_g: false,
            clear_b: false,
            clear_a: false,
            clear_z: true,
            clear_s: false,
            scissor: empty_sc,
            window_origin: Maxwell3dWindowOrigin::default(),
            surface_clip: Maxwell3dSurfaceClip::default(),
            framebuffer_srgb: true,
        };
        assert_eq!(
            sink.clear(&bad_z_only, &mut bus),
            Err(GpuExecError::InvalidSurface(
                "maxwell3d_invalid_clear_depth"
            ))
        );
        let mut bad_cz = bad_z_only;
        bad_cz.rt = Some(rt);
        bad_cz.clear_r = true;
        bad_cz.clear_g = true;
        bad_cz.clear_b = true;
        bad_cz.clear_a = true;
        assert_eq!(
            sink.clear(&bad_cz, &mut bus),
            Err(GpuExecError::InvalidSurface(
                "maxwell3d_invalid_clear_depth"
            ))
        );
        assert!(!sink.has_spawned_worker());
    }

    #[test]
    fn rtx_scissored_color_clear_linear_and_block_linear() {
        let mut bus = SparseBus::default();
        let mut exec = MaxwellChannelExecutor::new(
            ChannelHandle::from_raw_parts(1, 20).unwrap(),
            GpuExecLimits::default(),
        )
        .unwrap();
        let mut sink = VkMaxwell3dSink::new(VkMaxwell3dSinkConfig {
            validation: true,
            ..VkMaxwell3dSinkConfig::default()
        });
        let (w, h) = (16u32, 16u32);
        let lin_va = 0x0040_0000u64;
        let bl_va = 0x0041_0000u64;
        bus.map_zero(lin_va, 16 * 16 * 4);
        let bl_bytes = block_linear_footprint_bytes(w * 4, h, 1, 0, 0).unwrap();
        bus.map_zero(bl_va, usize::try_from(bl_bytes.get()).unwrap());

        let mut pb = Vec::new();
        push_one(&mut pb, 0x0000, 0xB197);
        // 1) Linear 0xD5: full clear red -> scissored clear (4..12, 2..10) blue -> clipped-out no-op.
        push_bind_rt0(&mut pb, lin_va, w * 4, h, 0xD5, 1 << 12);
        push_one(&mut pb, maxwell3d_reg::CLEAR_CONTROL, 0);
        push_inc(
            &mut pb,
            maxwell3d_reg::CLEAR_COLOR_BASE,
            &[1.0f32.to_bits(), 0, 0, 1.0f32.to_bits()],
        );
        push_one(&mut pb, maxwell3d_reg::CLEAR_SURFACE, 0x3C);
        push_one(&mut pb, maxwell3d_reg::CLEAR_CONTROL, 1 << 8);
        push_inc(
            &mut pb,
            maxwell3d_reg::SCISSOR_BASE,
            &[1, (12 << 16) | 4, (10 << 16) | 2],
        );
        push_inc(
            &mut pb,
            maxwell3d_reg::CLEAR_COLOR_BASE,
            &[0, 0, 1.0f32.to_bits(), 1.0f32.to_bits()],
        );
        push_one(&mut pb, maxwell3d_reg::CLEAR_SURFACE, 0x3C);
        // Clipped-out scissor (16..20, 0..16) -> no-op.
        push_inc(
            &mut pb,
            maxwell3d_reg::SCISSOR_BASE,
            &[1, (20 << 16) | 16, 16 << 16],
        );
        push_inc(
            &mut pb,
            maxwell3d_reg::CLEAR_COLOR_BASE,
            &[0, 1.0f32.to_bits(), 0, 1.0f32.to_bits()],
        );
        push_one(&mut pb, maxwell3d_reg::CLEAR_SURFACE, 0x3C);

        // 2) BlockLinear 0xCF: full clear red -> scissored clear (4..12, 2..10) blue.
        push_bind_rt0(&mut pb, bl_va, w, h, 0xCF, 0);
        push_one(&mut pb, maxwell3d_reg::CLEAR_CONTROL, 0);
        push_inc(
            &mut pb,
            maxwell3d_reg::CLEAR_COLOR_BASE,
            &[1.0f32.to_bits(), 0, 0, 1.0f32.to_bits()],
        );
        push_one(&mut pb, maxwell3d_reg::CLEAR_SURFACE, 0x3C);
        push_one(&mut pb, maxwell3d_reg::CLEAR_CONTROL, 1 << 8);
        push_inc(
            &mut pb,
            maxwell3d_reg::SCISSOR_BASE,
            &[1, (12 << 16) | 4, (10 << 16) | 2],
        );
        push_inc(
            &mut pb,
            maxwell3d_reg::CLEAR_COLOR_BASE,
            &[0, 0, 1.0f32.to_bits(), 1.0f32.to_bits()],
        );
        push_one(&mut pb, maxwell3d_reg::CLEAR_SURFACE, 0x3C);

        bus.write_words(0x0050_0000, &pb);
        exec.submit_gpfifo_with_3d_sink(
            WorkSeq::new(1),
            &[make_gpfifo_entry(0x0050_0000, pb.len())],
            &mut bus,
            &mut sink,
        )
        .unwrap();

        let lin_bytes = bus.read_bytes(lin_va, 16 * 16 * 4);
        let bl_rt = Maxwell3dRenderTarget {
            slot: 0,
            address: GpuVAddr::new(bl_va),
            width: w,
            height: h,
            depth: 1,
            format: 0xCF,
            layout: Maxwell3dSurfaceLayout::BlockLinear {
                block_height_log2: 0,
                block_depth_log2: 0,
            },
            range: GpuVAddrRange::new(GpuVAddr::new(bl_va), bl_bytes).unwrap(),
        };
        let bl_native = read_rt_pixels_from_bus(&bl_rt, &mut bus).unwrap();

        for y in 0..h {
            for x in 0..w {
                let off = usize::try_from((y * w + x) * 4).unwrap();
                let inside = (4..12).contains(&x) && (2..10).contains(&y);
                let expected_rgba = if inside {
                    [0u8, 0, 255, 255]
                } else {
                    [255u8, 0, 0, 255]
                };
                let expected_bgra = if inside {
                    [255u8, 0, 0, 255]
                } else {
                    [0u8, 0, 255, 255]
                };
                assert_eq!(&lin_bytes[off..off + 4], &expected_rgba);
                assert_eq!(&bl_native[off..off + 4], &expected_bgra);
            }
        }
        assert_eq!(sink.finish().unwrap().error_count, 0);
    }

    #[test]
    fn rtx_partial_channel_mask_clear_full_and_scissored() {
        let mut bus = SparseBus::default();
        let mut exec = MaxwellChannelExecutor::new(
            ChannelHandle::from_raw_parts(1, 21).unwrap(),
            GpuExecLimits::default(),
        )
        .unwrap();
        let mut sink = VkMaxwell3dSink::new(VkMaxwell3dSinkConfig {
            validation: true,
            ..VkMaxwell3dSinkConfig::default()
        });
        let (w, h) = (8u32, 8u32);
        let rt_va = 0x0042_0000u64;
        bus.map_zero(rt_va, 8 * 8 * 4);

        let mut pb = Vec::new();
        push_one(&mut pb, 0x0000, 0xB197);
        push_bind_rt0(&mut pb, rt_va, w * 4, h, 0xD5, 1 << 12);
        // 1) Full clear to [0.0, 1.0, 1.0, 1.0] -> [0, 255, 255, 255].
        push_one(&mut pb, maxwell3d_reg::CLEAR_CONTROL, 0);
        push_inc(
            &mut pb,
            maxwell3d_reg::CLEAR_COLOR_BASE,
            &[0, 1.0f32.to_bits(), 1.0f32.to_bits(), 1.0f32.to_bits()],
        );
        push_one(&mut pb, maxwell3d_reg::CLEAR_SURFACE, 0x3C);
        // 2) Full-target partial clear R+B only (0x04 | 0x10 = 0x14) to [1.0, 0.0, 0.0, 0.0]
        //    -> result everywhere: [255, 255, 0, 255].
        push_inc(
            &mut pb,
            maxwell3d_reg::CLEAR_COLOR_BASE,
            &[1.0f32.to_bits(), 0, 0, 0],
        );
        push_one(&mut pb, maxwell3d_reg::CLEAR_SURFACE, 0x14);
        // 3) Scissored partial clear G+A only (0x08 | 0x20 = 0x28) on (2..6, 2..6) to [0, 0, 1, 0]
        //    -> inside: [255, 0, 0, 0], outside: [255, 255, 0, 255].
        push_one(&mut pb, maxwell3d_reg::CLEAR_CONTROL, 1 << 8);
        push_inc(
            &mut pb,
            maxwell3d_reg::SCISSOR_BASE,
            &[1, (6 << 16) | 2, (6 << 16) | 2],
        );
        push_inc(
            &mut pb,
            maxwell3d_reg::CLEAR_COLOR_BASE,
            &[0, 0, 1.0f32.to_bits(), 0],
        );
        push_one(&mut pb, maxwell3d_reg::CLEAR_SURFACE, 0x28);

        bus.write_words(0x0051_0000, &pb);
        exec.submit_gpfifo_with_3d_sink(
            WorkSeq::new(1),
            &[make_gpfifo_entry(0x0051_0000, pb.len())],
            &mut bus,
            &mut sink,
        )
        .unwrap();

        let pixels = bus.read_bytes(rt_va, 8 * 8 * 4);
        for y in 0..h {
            for x in 0..w {
                let off = usize::try_from((y * w + x) * 4).unwrap();
                let inside = (2..6).contains(&x) && (2..6).contains(&y);
                let expected = if inside {
                    [255u8, 0, 0, 0]
                } else {
                    [255u8, 255, 0, 255]
                };
                assert_eq!(&pixels[off..off + 4], &expected);
            }
        }
        assert_eq!(sink.finish().unwrap().error_count, 0);
    }

    #[test]
    fn rtx_scissored_depth_clear_only_and_combined_with_color() {
        let mut bus = SparseBus::default();
        let mut exec = MaxwellChannelExecutor::new(
            ChannelHandle::from_raw_parts(1, 22).unwrap(),
            GpuExecLimits::default(),
        )
        .unwrap();
        let mut sink = VkMaxwell3dSink::new(VkMaxwell3dSinkConfig {
            validation: true,
            ..VkMaxwell3dSinkConfig::default()
        });
        let (w, h) = (8u32, 8u32);
        let rt_va = 0x0043_0000u64;
        let zeta_va = 0x0044_0000u64;
        bus.map_zero(rt_va, 8 * 8 * 4);
        bus.map_zero(zeta_va, 8 * 8 * 4);

        // 1) Depth-only full clear (1.0) -> depth-only scissored clear (2..6, 1..5) to 0.25
        //    -> clipped-out depth-only no-op.
        let mut pb_z = Vec::new();
        push_one(&mut pb_z, 0x0000, 0xB197);
        push_inc(
            &mut pb_z,
            maxwell3d_reg::ZETA_BASE,
            &[0, va_lo(zeta_va), 0x0A, 1 << 12, 0],
        );
        push_inc(&mut pb_z, maxwell3d_reg::ZETA_SIZE_BASE, &[w, h, 1]);
        push_one(&mut pb_z, maxwell3d_reg::ZETA_ENABLE, 1);
        push_one(&mut pb_z, maxwell3d_reg::CLEAR_CONTROL, 0);
        push_one(&mut pb_z, maxwell3d_reg::CLEAR_DEPTH, 1.0f32.to_bits());
        push_one(&mut pb_z, maxwell3d_reg::CLEAR_SURFACE, 0x01);
        push_one(&mut pb_z, maxwell3d_reg::CLEAR_CONTROL, 1 << 8);
        push_inc(
            &mut pb_z,
            maxwell3d_reg::SCISSOR_BASE,
            &[1, (6 << 16) | 2, (5 << 16) | 1],
        );
        push_one(&mut pb_z, maxwell3d_reg::CLEAR_DEPTH, 0.25f32.to_bits());
        push_one(&mut pb_z, maxwell3d_reg::CLEAR_SURFACE, 0x01);
        push_inc(
            &mut pb_z,
            maxwell3d_reg::SCISSOR_BASE,
            &[1, (10 << 16) | 8, 8 << 16],
        );
        push_one(&mut pb_z, maxwell3d_reg::CLEAR_DEPTH, 0.75f32.to_bits());
        push_one(&mut pb_z, maxwell3d_reg::CLEAR_SURFACE, 0x01);

        bus.write_words(0x0052_0000, &pb_z);
        exec.submit_gpfifo_with_3d_sink(
            WorkSeq::new(1),
            &[make_gpfifo_entry(0x0052_0000, pb_z.len())],
            &mut bus,
            &mut sink,
        )
        .unwrap();
        assert!(!sink.has_spawned_worker());

        let z_after_only = bus.read_bytes(zeta_va, 8 * 8 * 4);
        for y in 0..h {
            for x in 0..w {
                let off = usize::try_from((y * w + x) * 4).unwrap();
                let expected = if (2..6).contains(&x) && (1..5).contains(&y) {
                    0.25f32.to_le_bytes()
                } else {
                    1.0f32.to_le_bytes()
                };
                assert_eq!(&z_after_only[off..off + 4], &expected);
            }
        }

        // 2) Combined color+depth clear: full red+1.0 -> scissored (0..4, 0..4) blue+0.5.
        let mut pb_combined = Vec::new();
        push_bind_rt0(&mut pb_combined, rt_va, w * 4, h, 0xD5, 1 << 12);
        push_one(&mut pb_combined, maxwell3d_reg::CLEAR_CONTROL, 0);
        push_inc(
            &mut pb_combined,
            maxwell3d_reg::CLEAR_COLOR_BASE,
            &[1.0f32.to_bits(), 0, 0, 1.0f32.to_bits()],
        );
        push_one(
            &mut pb_combined,
            maxwell3d_reg::CLEAR_DEPTH,
            1.0f32.to_bits(),
        );
        push_one(&mut pb_combined, maxwell3d_reg::CLEAR_SURFACE, 0x3D);
        push_one(&mut pb_combined, maxwell3d_reg::CLEAR_CONTROL, 1 << 8);
        push_inc(
            &mut pb_combined,
            maxwell3d_reg::SCISSOR_BASE,
            &[1, 4 << 16, 4 << 16],
        );
        push_inc(
            &mut pb_combined,
            maxwell3d_reg::CLEAR_COLOR_BASE,
            &[0, 0, 1.0f32.to_bits(), 1.0f32.to_bits()],
        );
        push_one(
            &mut pb_combined,
            maxwell3d_reg::CLEAR_DEPTH,
            0.5f32.to_bits(),
        );
        push_one(&mut pb_combined, maxwell3d_reg::CLEAR_SURFACE, 0x3D);

        bus.write_words(0x0053_0000, &pb_combined);
        exec.submit_gpfifo_with_3d_sink(
            WorkSeq::new(2),
            &[make_gpfifo_entry(0x0053_0000, pb_combined.len())],
            &mut bus,
            &mut sink,
        )
        .unwrap();

        let rt_bytes = bus.read_bytes(rt_va, 8 * 8 * 4);
        let z_bytes = bus.read_bytes(zeta_va, 8 * 8 * 4);
        for y in 0..h {
            for x in 0..w {
                let off = usize::try_from((y * w + x) * 4).unwrap();
                let inside = x < 4 && y < 4;
                let exp_c = if inside {
                    [0u8, 0, 255, 255]
                } else {
                    [255u8, 0, 0, 255]
                };
                let exp_z = if inside {
                    0.5f32.to_le_bytes()
                } else {
                    1.0f32.to_le_bytes()
                };
                assert_eq!(&rt_bytes[off..off + 4], &exp_c);
                assert_eq!(&z_bytes[off..off + 4], &exp_z);
            }
        }
        assert_eq!(sink.finish().unwrap().error_count, 0);
    }

    #[test]
    fn shader_translate_errors_record_last_vk_error_and_rt_zeta_overlap_fails_closed() {
        use super::validate_zeta_matches;

        // 1. validate_zeta_matches rejects overlapping RT0/ZETA ranges and accepts adjacent ones.
        let mut bus = SparseBus::default();
        let mk_zeta = |va: u64| Maxwell3dZetaTarget {
            address: GpuVAddr::new(va),
            width: 4,
            height: 4,
            depth: 1,
            format: 0x0A,
            layout: Maxwell3dSurfaceLayout::Linear,
            enabled: true,
            range: GpuVAddrRange::new(GpuVAddr::new(va), ByteLen::new(64)).unwrap(),
        };
        let rt_range = GpuVAddrRange::new(GpuVAddr::new(0x2000), ByteLen::new(64)).unwrap();

        // Exact same VA, partial overlap at start, partial overlap at end -> rejected.
        for bad_va in [0x2000u64, 0x1FC4, 0x203C] {
            assert_eq!(
                validate_zeta_matches(
                    Some(mk_zeta(bad_va)),
                    4,
                    4,
                    Some(rt_range),
                    true,
                    false,
                    &bus
                ),
                Err(GpuExecError::InvalidSurface("maxwell3d_rt_zeta_overlap"))
            );
        }
        // Adjacent non-overlapping (rt_end == zeta_start and zeta_end == rt_start) -> accepted.
        assert_eq!(
            validate_zeta_matches(
                Some(mk_zeta(0x2040)),
                4,
                4,
                Some(rt_range),
                true,
                false,
                &bus
            ),
            Ok(MaxwellZetaFormat::Z32Float)
        );
        assert_eq!(
            validate_zeta_matches(
                Some(mk_zeta(0x1FC0)),
                4,
                4,
                Some(rt_range),
                true,
                false,
                &bus
            ),
            Ok(MaxwellZetaFormat::Z32Float)
        );

        // 2. VS and FS translate_maxwell_to_spirv failures populate last_vk_error with ShaderError.
        let rt_va = 0x0001_0000u64;
        bus.map_zero(rt_va, 16);
        let rt = Maxwell3dRenderTarget {
            slot: 0,
            address: GpuVAddr::new(rt_va),
            width: 8,
            height: 2,
            depth: 1,
            format: 0xD5,
            layout: Maxwell3dSurfaceLayout::Linear,
            range: GpuVAddrRange::new(GpuVAddr::new(rt_va), ByteLen::new(16)).unwrap(),
        };
        let ok_vertex = build_shader_stream(
            MaxwellHeader::synthetic_vertex(&[], 0xF, &[]),
            &[enc_exit()],
        );
        let ok_frag = build_shader_stream(
            MaxwellHeader::synthetic_fragment(&[], 0xF, false),
            &[enc_exit()],
        );
        let err_vertex = build_shader_stream(
            MaxwellHeader::synthetic_vertex(&[], 0xF, &[]),
            &[u64::MAX, enc_exit()],
        );
        let err_frag = build_shader_stream(
            MaxwellHeader::synthetic_fragment(&[], 0xF, false),
            &[u64::MAX, enc_exit()],
        );

        let mut draw_cmd = sample_draw_snapshot(rt);
        draw_cmd.vertex_program.gpu_va = GpuVAddr::new(0x0002_0000);
        draw_cmd.fragment_program.gpu_va = GpuVAddr::new(0x0002_0400);
        draw_cmd.vertex_streams.clear();
        draw_cmd.vertex_attribs.clear();

        let mut sink = VkMaxwell3dSink::new(VkMaxwell3dSinkConfig::default());

        // Invalid VS -> maxwell3d_vs_translate_failed + non-empty last_vk_error.
        bus.write_bytes(0x0002_0000, &err_vertex);
        bus.write_bytes(0x0002_0400, &ok_frag);
        assert_eq!(
            sink.draw(&draw_cmd, &mut bus),
            Err(GpuExecError::InvalidSurface(
                "maxwell3d_vs_translate_failed"
            ))
        );
        assert!(sink.last_vk_error().is_some_and(|msg| !msg.is_empty()));

        // Invalid FS -> maxwell3d_fs_translate_failed + non-empty last_vk_error.
        sink.last_vk_error = None;
        bus.write_bytes(0x0002_0000, &ok_vertex);
        bus.write_bytes(0x0002_0400, &err_frag);
        assert_eq!(
            sink.draw(&draw_cmd, &mut bus),
            Err(GpuExecError::InvalidSurface(
                "maxwell3d_fs_translate_failed"
            ))
        );
        assert!(sink.last_vk_error().is_some_and(|msg| !msg.is_empty()));
        assert!(!sink.has_spawned_worker());
    }

    #[test]
    fn b1_window_origin_lower_left_flips_zeta_and_rtx_color_clear_scissor() {
        let mut bus = SparseBus::default();
        let mut exec = MaxwellChannelExecutor::new(
            ChannelHandle::from_raw_parts(1, 30).unwrap(),
            GpuExecLimits::default(),
        )
        .unwrap();
        let mut sink = VkMaxwell3dSink::new(VkMaxwell3dSinkConfig {
            validation: true,
            ..VkMaxwell3dSinkConfig::default()
        });

        // 1) Exact #137 [B1] reproduction: ZETA-only D32 linear 4x4 zeroed, SURFACE_CLIP 4x4,
        //    CLEAR_CONTROL=0x100, scissor X=[0,4), Y=[0,1), clear Z=1.0.
        let zeta_va = 0x0045_0000u64;
        bus.map_zero(zeta_va, 4 * 4 * 4);
        let mut pb_upper = Vec::new();
        push_one(&mut pb_upper, 0x0000, 0xB197);
        push_inc(
            &mut pb_upper,
            maxwell3d_reg::ZETA_BASE,
            &[0, va_lo(zeta_va), 0x0A, 1 << 12, 0],
        );
        push_inc(&mut pb_upper, maxwell3d_reg::ZETA_SIZE_BASE, &[4, 4, 1]);
        push_one(&mut pb_upper, maxwell3d_reg::ZETA_ENABLE, 1);
        push_one(
            &mut pb_upper,
            maxwell3d_reg::SURFACE_CLIP_HORIZONTAL,
            4 << 16,
        );
        push_one(&mut pb_upper, maxwell3d_reg::SURFACE_CLIP_VERTICAL, 4 << 16);
        push_one(&mut pb_upper, maxwell3d_reg::WINDOW_ORIGIN, 0);
        push_one(&mut pb_upper, maxwell3d_reg::CLEAR_CONTROL, 1 << 8);
        push_inc(
            &mut pb_upper,
            maxwell3d_reg::SCISSOR_BASE,
            &[1, 4 << 16, 1 << 16],
        );
        push_one(&mut pb_upper, maxwell3d_reg::CLEAR_DEPTH, 1.0f32.to_bits());
        push_one(&mut pb_upper, maxwell3d_reg::CLEAR_SURFACE, 0x01);
        bus.write_words(0x0054_0000, &pb_upper);
        exec.submit_gpfifo_with_3d_sink(
            WorkSeq::new(1),
            &[make_gpfifo_entry(0x0054_0000, pb_upper.len())],
            &mut bus,
            &mut sink,
        )
        .unwrap();
        let read_col0 = |b: &SparseBus| -> [f32; 4] {
            let bytes = b.read_bytes(zeta_va, 4 * 4 * 4);
            let mut col = [0.0f32; 4];
            for (y, slot) in col.iter_mut().enumerate() {
                let off = y * 4 * 4;
                *slot = f32::from_le_bytes([
                    bytes[off],
                    bytes[off + 1],
                    bytes[off + 2],
                    bytes[off + 3],
                ]);
            }
            col
        };
        assert_eq!(read_col0(&bus), [1.0, 0.0, 0.0, 0.0]);

        // Zero ZETA and repeat with WINDOW_ORIGIN = 1 (LowerLeft) -> row 3 cleared, rows 0..3 stay 0.
        bus.map_zero(zeta_va, 4 * 4 * 4);
        let mut pb_lower = Vec::new();
        push_one(&mut pb_lower, maxwell3d_reg::WINDOW_ORIGIN, 1);
        push_one(&mut pb_lower, maxwell3d_reg::CLEAR_SURFACE, 0x01);
        bus.write_words(0x0055_0000, &pb_lower);
        exec.submit_gpfifo_with_3d_sink(
            WorkSeq::new(2),
            &[make_gpfifo_entry(0x0055_0000, pb_lower.len())],
            &mut bus,
            &mut sink,
        )
        .unwrap();
        assert_eq!(read_col0(&bus), [0.0, 0.0, 0.0, 1.0]);
        assert!(!sink.has_spawned_worker());

        // 2) Live RTX 5060 Ti color clear with LowerLeft asymmetric scissor (8x8, Y=[1,3) -> rows 5..7).
        let rt_va = 0x0046_0000u64;
        bus.map_zero(rt_va, 8 * 8 * 4);
        let mut pb_color = Vec::new();
        push_bind_rt0(&mut pb_color, rt_va, 8 * 4, 8, 0xD5, 1 << 12);
        push_one(
            &mut pb_color,
            maxwell3d_reg::SURFACE_CLIP_HORIZONTAL,
            8 << 16,
        );
        push_one(&mut pb_color, maxwell3d_reg::SURFACE_CLIP_VERTICAL, 8 << 16);
        push_one(&mut pb_color, maxwell3d_reg::WINDOW_ORIGIN, 1);
        push_one(&mut pb_color, maxwell3d_reg::CLEAR_CONTROL, 0);
        push_inc(
            &mut pb_color,
            maxwell3d_reg::CLEAR_COLOR_BASE,
            &[1.0f32.to_bits(), 0, 0, 1.0f32.to_bits()],
        );
        push_one(&mut pb_color, maxwell3d_reg::CLEAR_SURFACE, 0x3C);
        push_one(&mut pb_color, maxwell3d_reg::CLEAR_CONTROL, 1 << 8);
        push_inc(
            &mut pb_color,
            maxwell3d_reg::SCISSOR_BASE,
            &[1, 8 << 16, (3 << 16) | 1],
        );
        push_inc(
            &mut pb_color,
            maxwell3d_reg::CLEAR_COLOR_BASE,
            &[0, 1.0f32.to_bits(), 0, 1.0f32.to_bits()],
        );
        push_one(&mut pb_color, maxwell3d_reg::CLEAR_SURFACE, 0x3C);
        bus.write_words(0x0056_0000, &pb_color);
        exec.submit_gpfifo_with_3d_sink(
            WorkSeq::new(3),
            &[make_gpfifo_entry(0x0056_0000, pb_color.len())],
            &mut bus,
            &mut sink,
        )
        .unwrap();

        let pixels = bus.read_bytes(rt_va, 8 * 8 * 4);
        for y in 0..8u32 {
            let off = usize::try_from(y * 8 * 4).unwrap();
            let expected = if (5..7).contains(&y) {
                [0u8, 255, 0, 255]
            } else {
                [255u8, 0, 0, 255]
            };
            assert_eq!(&pixels[off..off + 4], &expected, "row y={y}");
        }
        assert_eq!(sink.finish().unwrap().error_count, 0);
    }

    #[test]
    fn backing_ranges_overlap_and_aliased_bus_reject_rt_zeta_alias_without_mutation() {
        use super::{backing_ranges_overlap, validate_draw_preconditions};

        struct AliasBus {
            backing_map: BTreeMap<u64, Vec<(u64, u64)>>,
            writes: usize,
        }
        impl GpuMemoryBus for AliasBus {
            fn read_gpu(&mut self, _va: GpuVAddr, dst: &mut [u8]) -> Result<(), GpuExecError> {
                dst.fill(0xA5);
                Ok(())
            }
            fn write_gpu(&mut self, _va: GpuVAddr, _src: &[u8]) -> Result<(), GpuExecError> {
                self.writes = self.writes.saturating_add(1);
                Ok(())
            }
            fn increment_syncpoint(&mut self, _id: u32) -> Result<(), GpuExecError> {
                Ok(())
            }
            fn timestamp_ns(&self) -> u64 {
                0
            }
            fn resolve_backing_ranges(
                &self,
                gpu_va: GpuVAddr,
                len: u64,
                out: &mut Vec<(u64, u64)>,
            ) -> Result<(), GpuExecError> {
                let segs =
                    self.backing_map
                        .get(&gpu_va.get())
                        .ok_or(GpuExecError::UnmappedGpuVa {
                            gpu_va,
                            len: ByteLen::new(len),
                        })?;
                out.extend_from_slice(segs);
                Ok(())
            }
        }

        // 1. Pure backing_ranges_overlap boundaries (unsorted, adjacent-then-overlap, invalid).
        assert_eq!(
            backing_ranges_overlap(&[(100, 50), (0, 50)], &[(50, 50), (200, 10)]),
            Ok(false)
        );
        // Adjacent first segment then overlapping second segment kills <= vs < mutant.
        assert_eq!(
            backing_ranges_overlap(&[(0, 64), (64, 64)], &[(64, 64)]),
            Ok(true)
        );
        // Reversed order where right advances first (b_end <= a_start), then overlaps later.
        assert_eq!(
            backing_ranges_overlap(&[(64, 64)], &[(0, 64), (64, 64)]),
            Ok(true)
        );
        for (a, b) in [
            (&[(0, 0)][..], &[(0, 4)][..]),
            (&[(0, 4)][..], &[(0, 0)][..]),
            (&[(u64::MAX, 1)][..], &[(0, 4)][..]),
            (&[(0, 4)][..], &[(u64::MAX, 1)][..]),
        ] {
            assert_eq!(
                backing_ranges_overlap(a, b),
                Err(GpuExecError::InvalidSurface(
                    "maxwell3d_invalid_backing_range"
                ))
            );
        }

        // 2. Custom segmented/aliasing GpuMemoryBus: distinct GPU VAs resolving to overlapping
        //    or disjoint backing segments.
        let mut bus = AliasBus {
            backing_map: BTreeMap::new(),
            writes: 0,
        };
        // VA 0x10_0000 -> physical [0x1000..0x1020) + [0x2000..0x2020)
        // VA 0x20_0000 -> physical [0x3000..0x3020) + [0x2000..0x2020) (only 2nd segment aliases!)
        // VA 0x30_0000 -> physical [0x1020..0x1060) (adjacent & disjoint)
        bus.backing_map
            .insert(0x10_0000, vec![(0x1000, 32), (0x2000, 32)]);
        bus.backing_map
            .insert(0x20_0000, vec![(0x3000, 32), (0x2000, 32)]);
        bus.backing_map.insert(0x30_0000, vec![(0x1020, 64)]);

        let rt = Maxwell3dRenderTarget {
            slot: 0,
            address: GpuVAddr::new(0x10_0000),
            width: 16,
            height: 4,
            depth: 1,
            format: 0xD5,
            layout: Maxwell3dSurfaceLayout::Linear,
            range: GpuVAddrRange::new(GpuVAddr::new(0x10_0000), ByteLen::new(64)).unwrap(),
        };
        let aliased_zeta = Maxwell3dZetaTarget {
            address: GpuVAddr::new(0x20_0000),
            width: 4,
            height: 4,
            depth: 1,
            format: 0x0A,
            layout: Maxwell3dSurfaceLayout::Linear,
            enabled: true,
            range: GpuVAddrRange::new(GpuVAddr::new(0x20_0000), ByteLen::new(64)).unwrap(),
        };
        let disjoint_zeta = Maxwell3dZetaTarget {
            address: GpuVAddr::new(0x30_0000),
            range: GpuVAddrRange::new(GpuVAddr::new(0x30_0000), ByteLen::new(64)).unwrap(),
            ..aliased_zeta
        };

        // Combined clear with aliased distinct GPU VAs fails closed with ZERO writes to bus!
        let mut sink = VkMaxwell3dSink::new(VkMaxwell3dSinkConfig::default());
        let clear_cmd = Maxwell3dClearSnapshot {
            rt_index: 0,
            layer: 0,
            rt: Some(rt),
            zeta: Some(aliased_zeta),
            clear_color: [1.0, 0.0, 0.0, 1.0],
            clear_color_bits: [1.0_f32.to_bits(), 0, 0, 1.0_f32.to_bits()],
            clear_depth: 0.0,
            clear_stencil: 0,
            clear_r: true,
            clear_g: true,
            clear_b: true,
            clear_a: true,
            clear_z: true,
            clear_s: false,
            scissor: None,
            window_origin: Maxwell3dWindowOrigin::default(),
            surface_clip: Maxwell3dSurfaceClip::default(),
            framebuffer_srgb: true,
        };
        assert_eq!(
            sink.clear(&clear_cmd, &mut bus),
            Err(GpuExecError::InvalidSurface("maxwell3d_rt_zeta_overlap"))
        );
        assert_eq!(bus.writes, 0);
        assert!(!sink.has_spawned_worker());

        // Draw preconditions reject aliased distinct VAs and accept disjoint distinct VAs.
        let mut draw_cmd = sample_draw_snapshot(rt);
        draw_cmd.depth_state.test_enable = true;
        draw_cmd.zeta = Some(aliased_zeta);
        assert_eq!(
            validate_draw_preconditions(&draw_cmd, &bus),
            Err(GpuExecError::InvalidSurface("maxwell3d_rt_zeta_overlap"))
        );
        draw_cmd.zeta = Some(disjoint_zeta);
        assert!(validate_draw_preconditions(&draw_cmd, &bus).is_ok());
    }

    fn enc_mov32i(dest: u8, imm: u32) -> u64 {
        (0x0100u64 << 48) | (u64::from(imm) << 20) | PRED_PT | (0x0Fu64 << 12) | u64::from(dest)
    }

    #[test]
    fn rtx_w12_c4_integer_rt_multi_bpp_and_partial_clear_fail_closed() {
        let mut bus = SparseBus::default();
        let mut exec = MaxwellChannelExecutor::new(
            ChannelHandle::from_raw_parts(1, 35).unwrap(),
            GpuExecLimits::default(),
        )
        .unwrap();
        let mut sink = VkMaxwell3dSink::new(VkMaxwell3dSinkConfig {
            validation: true,
            ..VkMaxwell3dSinkConfig::default()
        });

        let (prog_va, vb_va, rt_va) = (0x0010_0000u64, 0x0020_0000u64, 0x0030_0000u64);
        let vs = build_shader_stream(
            MaxwellHeader::synthetic_vertex(&[(0, 0xF)], 0xF, &[]),
            &[enc_ald(0, 0x80, 3), enc_ast(0, 0x70, 3), enc_exit()],
        );
        let fs_u = build_shader_stream(
            MaxwellHeader::synthetic_fragment(&[], 0xF, false),
            &[enc_mov32i(0, 0xCAFE_BABE), enc_exit()],
        );
        let fs_s = build_shader_stream(
            MaxwellHeader::synthetic_fragment(&[], 0xF, false),
            &[enc_mov32i(0, (-777i32).cast_unsigned()), enc_exit()],
        );
        bus.write_bytes(prog_va, &vs);
        bus.write_bytes(prog_va + 0x400, &fs_u);
        bus.write_bytes(prog_va + 0x800, &fs_s);
        let mut verts = Vec::new();
        for f in [
            -1.0f32, -1.0, 0.0, 1.0, //
            3.0, -1.0, 0.0, 1.0, //
            -1.0, 3.0, 0.0, 1.0,
        ] {
            verts.extend_from_slice(&f.to_le_bytes());
        }
        bus.write_bytes(vb_va, &verts);
        bus.map_zero(rt_va, 4 * 4 * 8);

        // 1) R32Uint (0xE4): clear 0xDEAD_BEEF -> verify -> draw FS writing 0xCAFE_BABE.
        let mut pb1 = Vec::new();
        push_one(&mut pb1, 0x0000, 0xB197);
        push_bind_rt0(&mut pb1, rt_va, 4 * 4, 4, 0xE4, 1 << 12);
        push_bind_viewport(&mut pb1, 4, 4);
        push_inc(
            &mut pb1,
            maxwell3d_reg::CLEAR_COLOR_BASE,
            &[0xDEAD_BEEF, 0, 0, 0],
        );
        push_one(&mut pb1, maxwell3d_reg::CLEAR_SURFACE, 0x04); // R only == channel_mask(0x1)
        bus.write_words(0x0050_0000, &pb1);
        exec.submit_gpfifo_with_3d_sink(
            WorkSeq::new(1),
            &[make_gpfifo_entry(0x0050_0000, pb1.len())],
            &mut bus,
            &mut sink,
        )
        .unwrap();
        assert_eq!(
            bus.read_bytes(rt_va, 4),
            0xDEAD_BEEFu32.to_le_bytes().to_vec()
        );

        let mut pb2 = Vec::new();
        push_programs_and_vb(&mut pb2, prog_va, 0, 0x400, vb_va, verts.len(), 16);
        push_one(&mut pb2, maxwell3d_reg::COLOR_MASK_BASE, 0x1111);
        push_one(
            &mut pb2,
            maxwell3d_reg::VERTEX_ATTRIB_FORMAT_BASE,
            (7 << 27) | (0x01 << 21),
        );
        push_one(&mut pb2, maxwell3d_reg::DRAW_BEGIN, 4);
        push_one(&mut pb2, maxwell3d_reg::VERTEX_BUFFER_FIRST, 0);
        push_one(&mut pb2, maxwell3d_reg::VERTEX_BUFFER_COUNT, 3);
        push_one(&mut pb2, maxwell3d_reg::DRAW_END, 0);
        bus.write_words(0x0051_0000, &pb2);
        exec.submit_gpfifo_with_3d_sink(
            WorkSeq::new(2),
            &[make_gpfifo_entry(0x0051_0000, pb2.len())],
            &mut bus,
            &mut sink,
        )
        .unwrap();
        assert_eq!(
            bus.read_bytes(rt_va, 4),
            0xCAFE_BABEu32.to_le_bytes().to_vec()
        );

        // 2) R32Sint (0xE3): clear -42 -> draw FS writing -777.
        let mut pb3 = Vec::new();
        push_bind_rt0(&mut pb3, rt_va, 4 * 4, 4, 0xE3, 1 << 12);
        push_inc(
            &mut pb3,
            maxwell3d_reg::CLEAR_COLOR_BASE,
            &[(-42i32).cast_unsigned(), 0, 0, 0],
        );
        push_one(&mut pb3, maxwell3d_reg::CLEAR_SURFACE, 0x3C);
        bus.write_words(0x0052_0000, &pb3);
        exec.submit_gpfifo_with_3d_sink(
            WorkSeq::new(3),
            &[make_gpfifo_entry(0x0052_0000, pb3.len())],
            &mut bus,
            &mut sink,
        )
        .unwrap();
        assert_eq!(bus.read_bytes(rt_va, 4), (-42i32).to_le_bytes().to_vec());

        let mut pb4 = Vec::new();
        push_inc(&mut pb4, maxwell3d_reg::PIPELINES_BASE + 0x50, &[1, 0x800]);
        push_one(&mut pb4, maxwell3d_reg::DRAW_BEGIN, 4);
        push_one(&mut pb4, maxwell3d_reg::VERTEX_BUFFER_FIRST, 0);
        push_one(&mut pb4, maxwell3d_reg::VERTEX_BUFFER_COUNT, 3);
        push_one(&mut pb4, maxwell3d_reg::DRAW_END, 0);
        bus.write_words(0x0053_0000, &pb4);
        exec.submit_gpfifo_with_3d_sink(
            WorkSeq::new(4),
            &[make_gpfifo_entry(0x0053_0000, pb4.len())],
            &mut bus,
            &mut sink,
        )
        .unwrap();
        assert_eq!(bus.read_bytes(rt_va, 4), (-777i32).to_le_bytes().to_vec());
        assert_eq!(sink.finish().unwrap().error_count, 0);
    }

    #[test]
    fn rtx_w12_c4_multi_bpp_and_partial_clear_fail_closed() {
        let mut bus = SparseBus::default();
        let mut exec = MaxwellChannelExecutor::new(
            ChannelHandle::from_raw_parts(1, 36).unwrap(),
            GpuExecLimits::default(),
        )
        .unwrap();
        let mut sink = VkMaxwell3dSink::new(VkMaxwell3dSinkConfig {
            validation: true,
            ..VkMaxwell3dSinkConfig::default()
        });
        let rt_va = 0x0030_0000u64;
        bus.map_zero(rt_va, 4 * 4 * 8);

        // 1) R8Unorm (0xF3, 1B/px): clear_g only (effective_mask == 0) skips color clear;
        //    clear_r (0x04) clears to 0xFF.
        bus.write_bytes(rt_va, &[0x5Au8; 16]);
        let mut pb5 = Vec::new();
        push_one(&mut pb5, 0x0000, 0xB197);
        push_bind_rt0(&mut pb5, rt_va, 4, 4, 0xF3, 1 << 12);
        push_inc(
            &mut pb5,
            maxwell3d_reg::CLEAR_COLOR_BASE,
            &[1.0f32.to_bits(), 1.0f32.to_bits(), 0, 1.0f32.to_bits()],
        );
        push_one(&mut pb5, maxwell3d_reg::CLEAR_SURFACE, 0x08); // G only -> effective_mask == 0
        bus.write_words(0x0054_0000, &pb5);
        exec.submit_gpfifo_with_3d_sink(
            WorkSeq::new(5),
            &[make_gpfifo_entry(0x0054_0000, pb5.len())],
            &mut bus,
            &mut sink,
        )
        .unwrap();
        assert_eq!(bus.read_bytes(rt_va, 16), vec![0x5Au8; 16]);

        let mut pb6 = Vec::new();
        push_one(&mut pb6, maxwell3d_reg::CLEAR_SURFACE, 0x04); // R only -> full R8Unorm clear
        bus.write_words(0x0055_0000, &pb6);
        exec.submit_gpfifo_with_3d_sink(
            WorkSeq::new(6),
            &[make_gpfifo_entry(0x0055_0000, pb6.len())],
            &mut bus,
            &mut sink,
        )
        .unwrap();
        assert_eq!(bus.read_bytes(rt_va, 16), vec![0xFFu8; 16]);

        // 4) R16G16B16A16Float (0xCA, 8B/px): full clear succeeds; partial clear_r fails closed!
        let mut pb7 = Vec::new();
        push_bind_rt0(&mut pb7, rt_va, 4 * 8, 4, 0xCA, 1 << 12);
        push_inc(
            &mut pb7,
            maxwell3d_reg::CLEAR_COLOR_BASE,
            &[1.0f32.to_bits(), 0, 0, 1.0f32.to_bits()],
        );
        push_one(&mut pb7, maxwell3d_reg::CLEAR_SURFACE, 0x3C);
        bus.write_words(0x0056_0000, &pb7);
        exec.submit_gpfifo_with_3d_sink(
            WorkSeq::new(7),
            &[make_gpfifo_entry(0x0056_0000, pb7.len())],
            &mut bus,
            &mut sink,
        )
        .unwrap();
        // f16(1.0) = 0x3C00 -> [0x00, 0x3C, 0, 0, 0, 0, 0x00, 0x3C]
        assert_eq!(
            bus.read_bytes(rt_va, 8),
            vec![0x00, 0x3C, 0x00, 0x00, 0x00, 0x00, 0x00, 0x3C]
        );

        let mut pb8 = Vec::new();
        push_one(&mut pb8, maxwell3d_reg::CLEAR_SURFACE, 0x04); // R only on 4-channel RGBA16F
        bus.write_words(0x0057_0000, &pb8);
        assert_eq!(
            exec.submit_gpfifo_with_3d_sink(
                WorkSeq::new(8),
                &[make_gpfifo_entry(0x0057_0000, pb8.len())],
                &mut bus,
                &mut sink,
            ),
            Err(GpuExecError::UnsupportedOp {
                op: "maxwell3d_partial_clear_format"
            })
        );
        assert_eq!(sink.finish().unwrap().error_count, 0);
    }

    #[test]
    fn rtx_w12_c5_window_origin_flip_y_and_lower_left_frag_coord_fail_closed() {
        let mut bus = SparseBus::default();
        let (prog_va, rt_va) = (0x0010_0000u64, 0x0030_0000u64);
        let vs = build_shader_stream(
            MaxwellHeader::synthetic_vertex(&[], 0xF, &[]),
            &[
                enc_mov32i(0, 0.0f32.to_bits()),
                enc_mov32i(1, 0.0f32.to_bits()),
                enc_mov32i(2, 0.0f32.to_bits()),
                enc_mov32i(3, 1.0f32.to_bits()),
                enc_ast(0, 0x70, 3),
                enc_exit(),
            ],
        );
        // FS reading AttrId::Position(0) (gl_FragCoord.x via IPA at byte offset 0x70 -> word 0x1C).
        let fs_frag_coord = build_shader_stream(
            MaxwellHeader::synthetic_fragment(&[], 0xF, false),
            &[
                enc_ipa(0, 0x1C),
                enc_mov32i(1, 0),
                enc_mov32i(2, 0),
                enc_mov32i(3, 1.0f32.to_bits()),
                enc_exit(),
            ],
        );
        // FS NOT reading AttrId::Position.
        let fs_solid = build_shader_stream(
            MaxwellHeader::synthetic_fragment(&[], 0xF, false),
            &[
                enc_mov32i(0, 1.0f32.to_bits()),
                enc_mov32i(1, 0),
                enc_mov32i(2, 0),
                enc_mov32i(3, 1.0f32.to_bits()),
                enc_exit(),
            ],
        );
        bus.write_bytes(prog_va, &vs);
        bus.write_bytes(prog_va + 0x400, &fs_frag_coord);
        bus.write_bytes(prog_va + 0x800, &fs_solid);
        bus.map_zero(rt_va, 4 * 4 * 4);

        let rt = Maxwell3dRenderTarget {
            slot: 0,
            address: GpuVAddr::new(rt_va),
            width: 16,
            height: 4,
            depth: 1,
            format: 0xD5,
            layout: Maxwell3dSurfaceLayout::Linear,
            range: GpuVAddrRange::new(GpuVAddr::new(rt_va), ByteLen::new(64)).unwrap(),
        };
        let mut base = sample_draw_snapshot(rt);
        base.vertex_program.gpu_va = GpuVAddr::new(prog_va);
        base.fragment_program.gpu_va = GpuVAddr::new(prog_va + 0x400);
        base.surface_clip = Maxwell3dSurfaceClip {
            x: 0,
            width: 4,
            y: 0,
            height: 4,
        };

        let mut sink = VkMaxwell3dSink::new(VkMaxwell3dSinkConfig {
            validation: true,
            ..VkMaxwell3dSinkConfig::default()
        });

        // 1) Reserved geometry_clip == 7 rejected before worker spawn.
        let mut bad_cc_cmd = base.clone();
        bad_cc_cmd.viewport.clip.clip_control =
            viberden_gpu_core::Maxwell3dViewportClipControl::from_raw(7 << 11);
        assert_eq!(
            sink.draw(&bad_cc_cmd, &mut bus),
            Err(GpuExecError::UnsupportedOp {
                op: "maxwell3d_viewport_clip_control"
            })
        );
        assert!(!sink.has_spawned_worker());

        // 2) flip_y == true succeeds and draws cleanly.
        let mut flip_cmd = base.clone();
        flip_cmd.window_origin = Maxwell3dWindowOrigin {
            mode: Maxwell3dWindowOriginMode::UpperLeft,
            flip_y: true,
        };
        sink.draw(&flip_cmd, &mut bus).unwrap();

        // 3) LowerLeft + FS reading AttrId::Position succeeds and draws cleanly.
        let mut ll_fc_cmd = base.clone();
        ll_fc_cmd.window_origin = Maxwell3dWindowOrigin {
            mode: Maxwell3dWindowOriginMode::LowerLeft,
            flip_y: false,
        };
        sink.draw(&ll_fc_cmd, &mut bus).unwrap();

        // 4) UpperLeft + FS reading AttrId::Position passes guard and draws cleanly.
        let mut ul_fc_cmd = base.clone();
        ul_fc_cmd.window_origin = Maxwell3dWindowOrigin {
            mode: Maxwell3dWindowOriginMode::UpperLeft,
            flip_y: false,
        };
        sink.draw(&ul_fc_cmd, &mut bus).unwrap();

        // 4) LowerLeft + FS NOT reading AttrId::Position passes guard and draws cleanly.
        let mut ll_solid_cmd = base;
        ll_solid_cmd.fragment_program.gpu_va = GpuVAddr::new(prog_va + 0x800);
        ll_solid_cmd.window_origin = Maxwell3dWindowOrigin {
            mode: Maxwell3dWindowOriginMode::LowerLeft,
            flip_y: false,
        };
        sink.draw(&ll_solid_cmd, &mut bus).unwrap();
        assert_eq!(sink.finish().unwrap().error_count, 0);
    }

    #[test]
    fn merge_masked_color_rect_covers_all_9_ignored_alpha_formats() {
        let sub = Maxwell3dScissor {
            x: 1,
            y: 0,
            width: 1,
            height: 1,
        };
        let rgb_only = [true, true, true, false];

        // 4B RGBA-order X* formats preserve byte 3 sentinel.
        for fmt in [
            MaxwellRtFormat::X8B8G8R8Unorm,
            MaxwellRtFormat::X8B8G8R8Srgb,
        ] {
            let existing = vec![0xA5u8; 2 * 4];
            let merged =
                merge_masked_color_rect(&existing, fmt, &[128, 10, 20, 0xFF], 2, sub, rgb_only)
                    .unwrap();
            assert_eq!(&merged[0..4], &[0xA5; 4]);
            assert_eq!(&merged[4..8], &[128, 10, 20, 0xA5]);
        }

        // 4B BGRA-order X* formats swap R/B mask and preserve byte 3 sentinel.
        for fmt in [
            MaxwellRtFormat::X8R8G8B8Unorm,
            MaxwellRtFormat::X8R8G8B8Srgb,
        ] {
            let existing = vec![0xA5u8; 2 * 4];
            let merged = merge_masked_color_rect(
                &existing,
                fmt,
                &[20, 10, 128, 0xFF],
                2,
                sub,
                [true, false, false, false],
            )
            .unwrap();
            assert_eq!(&merged[0..4], &[0xA5; 4]);
            assert_eq!(&merged[4..8], &[0xA5, 0xA5, 128, 0xA5]);
        }

        // 2B X1R5G5B5Unorm: bit 15 = A/X, 14..10 = R, 9..5 = G, 4..0 = B.
        let mut x1_existing = Vec::new();
        x1_existing.extend_from_slice(&0x8000u16.to_le_bytes());
        x1_existing.extend_from_slice(&0x8000u16.to_le_bytes());
        let x1_new = 0x7FFFu16.to_le_bytes();
        let x1_rgb = merge_masked_color_rect(
            &x1_existing,
            MaxwellRtFormat::X1R5G5B5Unorm,
            &x1_new,
            2,
            sub,
            rgb_only,
        )
        .unwrap();
        assert_eq!(&x1_rgb[0..2], &0x8000u16.to_le_bytes());
        assert_eq!(&x1_rgb[2..4], &0xFFFFu16.to_le_bytes());
        // Overlapping 1-bits in old & new must remain 1 when masked (kills `^` -> `|` mutant).
        let x1_same = merge_masked_color_rect(
            &[0xFF, 0xFF, 0xFF, 0xFF],
            MaxwellRtFormat::X1R5G5B5Unorm,
            &[0xFF, 0xFF],
            2,
            sub,
            rgb_only,
        )
        .unwrap();
        assert_eq!(&x1_same[2..4], &0xFFFFu16.to_le_bytes());
        for (mask, expected) in [
            ([true, false, false, false], 0xFC00u16),
            ([false, true, false, false], 0x83E0u16),
            ([false, false, true, false], 0x801Fu16),
            ([false, false, false, true], 0x0000u16),
        ] {
            let out = merge_masked_color_rect(
                &x1_existing,
                MaxwellRtFormat::X1R5G5B5Unorm,
                &x1_new,
                2,
                sub,
                mask,
            )
            .unwrap();
            assert_eq!(&out[2..4], &expected.to_le_bytes());
        }

        // 8B R16G16B16X16Float preserves bytes 6..8.
        let existing_8 = vec![0xA5u8; 2 * 8];
        let clear_8 = [1, 2, 3, 4, 5, 6, 0xFF, 0xFF];
        let merged_8 = merge_masked_color_rect(
            &existing_8,
            MaxwellRtFormat::R16G16B16X16Float,
            &clear_8,
            2,
            sub,
            rgb_only,
        )
        .unwrap();
        assert_eq!(&merged_8[0..8], &[0xA5; 8]);
        assert_eq!(&merged_8[8..16], &[1, 2, 3, 4, 5, 6, 0xA5, 0xA5]);

        // 16B R32G32B32X32{Float,Sint,Uint} preserve bytes 12..16.
        let existing_16 = vec![0xA5u8; 2 * 16];
        let clear_16 = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 0, 0, 0, 0];
        for fmt in [
            MaxwellRtFormat::R32G32B32X32Float,
            MaxwellRtFormat::R32G32B32X32Sint,
            MaxwellRtFormat::R32G32B32X32Uint,
        ] {
            let merged_16 =
                merge_masked_color_rect(&existing_16, fmt, &clear_16, 2, sub, rgb_only).unwrap();
            assert_eq!(&merged_16[0..16], &[0xA5; 16]);
            assert_eq!(
                &merged_16[16..32],
                &[
                    1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 0xA5, 0xA5, 0xA5, 0xA5
                ]
            );
        }

        // Non-X non-8888Unorm formats stay fail-closed.
        for unsupported in [
            MaxwellRtFormat::A8B8G8R8Srgb,
            MaxwellRtFormat::R16G16B16A16Float,
            MaxwellRtFormat::R32G32B32A32Float,
        ] {
            assert!(!supports_partial_clear_format(unsupported));
            assert_eq!(
                merge_masked_color_rect(
                    &existing_16,
                    unsupported,
                    &[0u8; 16][..usize::try_from(unsupported.bytes_per_pixel()).unwrap()],
                    2,
                    sub,
                    rgb_only,
                ),
                Err(GpuExecError::UnsupportedOp {
                    op: "maxwell3d_partial_clear_format"
                })
            );
        }
    }

    #[test]
    fn rtx_w12_b1_clear_preserves_unmasked_x_channel_across_ignored_alpha_formats() {
        let mut bus = SparseBus::default();
        let rt_va = 0x0010_0000u64;
        let cmd_va = 0x0020_0000u64;
        bus.map_zero(rt_va, 4 * 4 * 16);

        let mut sink = VkMaxwell3dSink::new(VkMaxwell3dSinkConfig {
            validation: true,
            ..VkMaxwell3dSinkConfig::default()
        });
        let mut exec = MaxwellChannelExecutor::new(
            ChannelHandle::from_raw_parts(1, 41).unwrap(),
            GpuExecLimits::default(),
        )
        .unwrap();
        let mut seq = 1u64;
        let mut submit_pb = |pb: &[u32], bus: &mut SparseBus, sink: &mut VkMaxwell3dSink| {
            bus.write_words(cmd_va, pb);
            exec.submit_gpfifo_with_3d_sink(
                WorkSeq::new(seq),
                &[make_gpfifo_entry(cmd_va, pb.len())],
                bus,
                sink,
            )
            .unwrap();
            seq += 1;
        };

        // 1) Exact #142 [B1] repro: 0xF9 X8B8G8R8Unorm, CLEAR_SURFACE = 0x1C (RGB only),
        //    R = 0.5, varying CLEAR_COLOR_A between 0.0 and 1.0 -> both preserve byte 3 == 0xA5.
        for alpha_f in [0.0f32, 1.0f32] {
            bus.write_bytes(rt_va, &[0xA5u8; 4 * 4 * 4]);
            let mut pb = Vec::new();
            push_one(&mut pb, 0x0000, 0xB197);
            push_bind_rt0(&mut pb, rt_va, 4 * 4, 4, 0xF9, 1 << 12);
            push_inc(
                &mut pb,
                maxwell3d_reg::CLEAR_COLOR_BASE,
                &[0.5f32.to_bits(), 0, 0, alpha_f.to_bits()],
            );
            push_one(&mut pb, maxwell3d_reg::CLEAR_CONTROL, 0);
            push_one(&mut pb, maxwell3d_reg::CLEAR_SURFACE, 0x1C);
            submit_pb(&pb, &mut bus, &mut sink);
            let out = bus.read_bytes(rt_va, 4 * 4 * 4);
            for px in out.as_chunks::<4>().0 {
                assert!((127..=128).contains(&px[0]), "px={px:?}");
                assert_eq!(px[1], 0);
                assert_eq!(px[2], 0);
                assert_eq!(px[3], 0xA5, "unmasked X byte clobbered for alpha={alpha_f}");
            }
        }

        // Scissored RGB-only clear on 0xF9 preserves outside pixels AND inside X byte.
        bus.write_bytes(rt_va, &[0xA5u8; 4 * 4 * 4]);
        let mut pb_sc = Vec::new();
        push_bind_rt0(&mut pb_sc, rt_va, 4 * 4, 4, 0xF9, 1 << 12);
        push_inc(
            &mut pb_sc,
            maxwell3d_reg::CLEAR_COLOR_BASE,
            &[0.5f32.to_bits(), 0, 0, 1.0f32.to_bits()],
        );
        push_inc(
            &mut pb_sc,
            maxwell3d_reg::SCISSOR_BASE,
            &[1, (3u32 << 16) | 1, (3u32 << 16) | 1],
        );
        push_one(&mut pb_sc, maxwell3d_reg::CLEAR_CONTROL, 0x100);
        push_one(&mut pb_sc, maxwell3d_reg::CLEAR_SURFACE, 0x1C);
        submit_pb(&pb_sc, &mut bus, &mut sink);
        let sc_out = bus.read_bytes(rt_va, 4 * 4 * 4);
        assert_eq!(&sc_out[0..4], &[0xA5; 4]);
        let inside = &sc_out[(5 * 4)..(5 * 4 + 4)];
        assert!((127..=128).contains(&inside[0]));
        assert_eq!(&inside[1..4], &[0, 0, 0xA5]);

        // 2) 0xE6 X8R8G8B8Unorm, 0xF8 X1R5G5B5Unorm, 0xCE R16G16B16X16Float, 0xC5 R32G32B32X32Uint.
        bus.write_bytes(rt_va, &[0xA5u8; 4 * 4 * 4]);
        let mut pb_bgra = Vec::new();
        push_bind_rt0(&mut pb_bgra, rt_va, 4 * 4, 4, 0xE6, 1 << 12);
        push_inc(
            &mut pb_bgra,
            maxwell3d_reg::CLEAR_COLOR_BASE,
            &[1.0f32.to_bits(), 0, 0, 0],
        );
        push_one(&mut pb_bgra, maxwell3d_reg::CLEAR_CONTROL, 0);
        push_one(&mut pb_bgra, maxwell3d_reg::CLEAR_SURFACE, 0x1C);
        submit_pb(&pb_bgra, &mut bus, &mut sink);
        assert_eq!(bus.read_bytes(rt_va, 4), vec![0, 0, 255, 0xA5]);

        let x1_init: Vec<u8> = (0..16).flat_map(|_| 0x8000u16.to_le_bytes()).collect();
        bus.write_bytes(rt_va, &x1_init);
        let mut pb_x1 = Vec::new();
        push_bind_rt0(&mut pb_x1, rt_va, 4 * 2, 4, 0xF8, 1 << 12);
        push_inc(
            &mut pb_x1,
            maxwell3d_reg::CLEAR_COLOR_BASE,
            &[1.0f32.to_bits(), 0, 0, 0],
        );
        push_one(&mut pb_x1, maxwell3d_reg::CLEAR_SURFACE, 0x1C);
        submit_pb(&pb_x1, &mut bus, &mut sink);
        assert_eq!(bus.read_bytes(rt_va, 2), 0xFC00u16.to_le_bytes().to_vec());

        bus.write_bytes(rt_va, &[0xA5u8; 4 * 4 * 8]);
        let mut pb_f16 = Vec::new();
        push_bind_rt0(&mut pb_f16, rt_va, 4 * 8, 4, 0xCE, 1 << 12);
        push_inc(
            &mut pb_f16,
            maxwell3d_reg::CLEAR_COLOR_BASE,
            &[1.0f32.to_bits(), 0, 0, 0],
        );
        push_one(&mut pb_f16, maxwell3d_reg::CLEAR_SURFACE, 0x1C);
        submit_pb(&pb_f16, &mut bus, &mut sink);
        let f16_out = bus.read_bytes(rt_va, 8);
        assert_eq!(&f16_out[0..2], &0x3C00u16.to_le_bytes());
        assert_eq!(&f16_out[6..8], &[0xA5, 0xA5]);

        bus.write_bytes(rt_va, &[0xA5u8; 4 * 4 * 16]);
        let mut pb_uint = Vec::new();
        push_bind_rt0(&mut pb_uint, rt_va, 4 * 16, 4, 0xC5, 1 << 12);
        push_inc(
            &mut pb_uint,
            maxwell3d_reg::CLEAR_COLOR_BASE,
            &[0xDEAD_BEEF, 0x1122_3344, 0x5566_7788, 0],
        );
        push_one(&mut pb_uint, maxwell3d_reg::CLEAR_SURFACE, 0x1C);
        submit_pb(&pb_uint, &mut bus, &mut sink);
        let u32_out = bus.read_bytes(rt_va, 16);
        assert_eq!(&u32_out[0..4], &0xDEAD_BEEFu32.to_le_bytes());
        assert_eq!(&u32_out[12..16], &[0xA5; 4]);

        let report = sink.finish().unwrap();
        assert_eq!(report.error_count, 0);
        assert_eq!(report.warning_count, 0);
    }

    #[test]
    fn rtx_w12_b2_framebuffer_srgb_toggle_on_clear_and_draw_same_gpu_va() {
        let mut bus = SparseBus::default();
        let (prog_va, vb_va, rt_va, cmd_va) = (
            0x0010_0000u64,
            0x0020_0000u64,
            0x0030_0000u64,
            0x0040_0000u64,
        );
        let vs = build_shader_stream(
            MaxwellHeader::synthetic_vertex(&[(0, 0xF)], 0xF, &[]),
            &[enc_ald(0, 0x80, 3), enc_ast(0, 0x70, 3), enc_exit()],
        );
        let fs_half_red = build_shader_stream(
            MaxwellHeader::synthetic_fragment(&[], 0xF, false),
            &[
                enc_mov32i(0, 0.5f32.to_bits()),
                enc_mov32i(1, 0),
                enc_mov32i(2, 0),
                enc_mov32i(3, 1.0f32.to_bits()),
                enc_exit(),
            ],
        );
        bus.write_bytes(prog_va, &vs);
        bus.write_bytes(prog_va + 0x400, &fs_half_red);
        let mut verts = Vec::new();
        for f in [
            -1.0f32, -1.0, 0.0, 1.0, 3.0, -1.0, 0.0, 1.0, -1.0, 3.0, 0.0, 1.0,
        ] {
            verts.extend_from_slice(&f.to_le_bytes());
        }
        bus.write_bytes(vb_va, &verts);
        bus.map_zero(rt_va, 4 * 4 * 4);

        let mut exec = MaxwellChannelExecutor::new(
            ChannelHandle::from_raw_parts(1, 42).unwrap(),
            GpuExecLimits::default(),
        )
        .unwrap();
        let mut sink = VkMaxwell3dSink::new(VkMaxwell3dSinkConfig {
            validation: true,
            ..VkMaxwell3dSinkConfig::default()
        });
        let mut seq = 1u64;
        let mut submit = |pb: &[u32], bus: &mut SparseBus, sink: &mut VkMaxwell3dSink| {
            bus.write_words(cmd_va, pb);
            exec.submit_gpfifo_with_3d_sink(
                WorkSeq::new(seq),
                &[make_gpfifo_entry(cmd_va, pb.len())],
                bus,
                sink,
            )
            .unwrap();
            seq += 1;
        };

        // 1) Clear toggle 1 (boot default) -> 0 -> 1 on 0xD6 A8B8G8R8Srgb at same GPU VA.
        let mut pb_init = Vec::new();
        push_one(&mut pb_init, 0x0000, 0xB197);
        push_bind_rt0(&mut pb_init, rt_va, 4 * 4, 4, 0xD6, 1 << 12);
        push_bind_viewport(&mut pb_init, 4, 4);
        push_programs_and_vb(&mut pb_init, prog_va, 0, 0x400, vb_va, verts.len(), 16);
        push_one(&mut pb_init, maxwell3d_reg::COLOR_MASK_BASE, 0x1111);
        push_one(
            &mut pb_init,
            maxwell3d_reg::VERTEX_ATTRIB_FORMAT_BASE,
            (7 << 27) | (0x01 << 21),
        );
        push_inc(
            &mut pb_init,
            maxwell3d_reg::CLEAR_COLOR_BASE,
            &[0.5f32.to_bits(), 0, 0, 1.0f32.to_bits()],
        );
        push_one(&mut pb_init, maxwell3d_reg::CLEAR_SURFACE, 0x3C);
        submit(&pb_init, &mut bus, &mut sink);
        let px_c1 = bus.read_bytes(rt_va, 4);
        assert_eq!(px_c1, vec![188, 0, 0, 255]);

        for (srgb_reg, expect_srgb) in [(0u32, false), (1u32, true)] {
            let mut pb = Vec::new();
            push_one(&mut pb, maxwell3d_reg::FRAMEBUFFER_SRGB, srgb_reg);
            push_one(&mut pb, maxwell3d_reg::CLEAR_SURFACE, 0x3C);
            submit(&pb, &mut bus, &mut sink);
            let px = bus.read_bytes(rt_va, 4);
            if expect_srgb {
                assert_eq!(px, vec![188, 0, 0, 255]);
            } else {
                assert!((127..=128).contains(&px[0]), "px={px:?}");
                assert_eq!(&px[1..4], &[0, 0, 255]);
            }
        }

        // 2) Draw toggle 1 -> 0 -> 1 on the same 0xD6 GPU VA (distinct pipeline keys + in-place reconfigure).
        for (srgb_reg, expect_srgb) in [(1u32, true), (0u32, false), (1u32, true)] {
            bus.write_bytes(rt_va, &[0u8; 4 * 4 * 4]);
            let mut pb = Vec::new();
            push_one(&mut pb, maxwell3d_reg::FRAMEBUFFER_SRGB, srgb_reg);
            push_one(&mut pb, maxwell3d_reg::DRAW_BEGIN, 4);
            push_one(&mut pb, maxwell3d_reg::VERTEX_BUFFER_FIRST, 0);
            push_one(&mut pb, maxwell3d_reg::VERTEX_BUFFER_COUNT, 3);
            push_one(&mut pb, maxwell3d_reg::DRAW_END, 0);
            submit(&pb, &mut bus, &mut sink);
            let px = bus.read_bytes(rt_va, 4);
            if expect_srgb {
                assert_eq!(px, vec![188, 0, 0, 255]);
            } else {
                assert!((127..=128).contains(&px[0]), "px={px:?}");
                assert_eq!(&px[1..4], &[0, 0, 255]);
            }
        }

        // 3) 0xFA X8B8G8R8Srgb with FRAMEBUFFER_SRGB=0 + RGB-only clear (0x1C):
        //    linear 127..=128 AND preserves byte 3 sentinel 0xA5.
        bus.write_bytes(rt_va, &[0xA5u8; 4 * 4 * 4]);
        let mut pb_x_srgb = Vec::new();
        push_bind_rt0(&mut pb_x_srgb, rt_va, 4 * 4, 4, 0xFA, 1 << 12);
        push_one(&mut pb_x_srgb, maxwell3d_reg::FRAMEBUFFER_SRGB, 0);
        push_one(&mut pb_x_srgb, maxwell3d_reg::CLEAR_SURFACE, 0x1C);
        submit(&pb_x_srgb, &mut bus, &mut sink);
        let px_x = bus.read_bytes(rt_va, 4);
        assert!((127..=128).contains(&px_x[0]), "px_x={px_x:?}");
        assert_eq!(&px_x[1..4], &[0, 0, 0xA5]);

        let report = sink.finish().unwrap();
        assert_eq!(report.error_count, 0);
        assert_eq!(report.warning_count, 0);
    }

    #[test]
    fn fetch_maxwell_shader_bytecode_tracks_forward_pret_target() {
        let hdr = MaxwellHeader::synthetic_fragment(&[], 0xF, false);
        // Bundle 0: 0x08 PRET -> 0x28 (rel = +24, unpredicated bits [19:16]==0), 0x10 EXIT, 0x18 NOP
        // Bundle 1: 0x28 EXIT (return target)
        let pret_fwd = (0xE270u64 << 48) | (24u64 << 20);
        let nop = (0x50B0u64 << 48) | (7u64 << 16);
        let code = pack_bundles(&[pret_fwd, enc_exit(), nop, enc_exit()]);
        let mut bus = SparseBus::default();
        let va = 0x5000_0000u64;
        bus.write_bytes(va, &hdr);
        bus.write_bytes(va + 80, &code);
        let fetched =
            fetch_maxwell_shader_bytecode(GpuVAddr::new(va), ShaderStage::Fragment, &mut bus)
                .unwrap();
        // Header (80) + 2 bundles (64) = 144 bytes; without PRET tracking it would stop at bundle 0 (112).
        assert_eq!(fetched.len(), 80 + 64);
    }

    #[test]
    fn map_maxwell_cull_and_front_face_covers_all_codes() {
        assert_eq!(map_maxwell_cull_face(0x0404), Ok(CullMode::Front));
        assert_eq!(map_maxwell_cull_face(0x0405), Ok(CullMode::Back));
        assert_eq!(map_maxwell_cull_face(0x0408), Ok(CullMode::FrontAndBack));
        assert!(map_maxwell_cull_face(0).is_err());
        assert_eq!(map_maxwell_front_face(0x0900), Ok(FrontFace::Clockwise));
        assert_eq!(
            map_maxwell_front_face(0x0901),
            Ok(FrontFace::CounterClockwise)
        );
        assert!(map_maxwell_front_face(0).is_err());
        let default_origin = Maxwell3dWindowOrigin::default();
        let default_cc = viberden_gpu_core::Maxwell3dViewportClipControl::default();
        assert_eq!(
            map_draw_rasterizer_state(false, 0xDEAD, 0x0900, default_origin, default_cc),
            Ok(RasterizerState {
                cull_mode: CullMode::None,
                front_face: FrontFace::Clockwise,
                ..RasterizerState::default()
            })
        );
        assert_eq!(
            map_draw_rasterizer_state(true, 0x0404, 0x0901, default_origin, default_cc),
            Ok(RasterizerState {
                cull_mode: CullMode::Front,
                front_face: FrontFace::CounterClockwise,
                ..RasterizerState::default()
            })
        );
    }

    #[test]
    fn rtx_w13_c1_face_culling_front_face_instanced_and_base_vertex_draws() {
        let mut bus = SparseBus::default();
        let (prog_va, vb_va, rt_va, cmd_va) = (
            0x0010_0000u64,
            0x0020_0000u64,
            0x0030_0000u64,
            0x0040_0000u64,
        );
        let vs = build_shader_stream(
            MaxwellHeader::synthetic_vertex(&[(0, 0xF)], 0xF, &[]),
            &[enc_ald(0, 0x80, 3), enc_ast(0, 0x70, 3), enc_exit()],
        );
        let fs_green = build_shader_stream(
            MaxwellHeader::synthetic_fragment(&[], 0xF, false),
            &[
                enc_mov32i(0, 0),
                enc_mov32i(1, 1.0f32.to_bits()),
                enc_mov32i(2, 0),
                enc_mov32i(3, 1.0f32.to_bits()),
                enc_exit(),
            ],
        );
        bus.write_bytes(prog_va, &vs);
        bus.write_bytes(prog_va + 0x400, &fs_green);

        // Vertices 0..3: CW fullscreen triangle in Vulkan screen space (+Y down):
        // (-1,-1) -> (3,-1) -> (-1,3) has positive signed area (CW in Vulkan Y-down).
        // Vertices 3..6: CCW fullscreen triangle: (-1,-1) -> (-1,3) -> (3,-1).
        let mut verts = Vec::new();
        for f in [
            -1.0f32, -1.0, 0.0, 1.0, 3.0, -1.0, 0.0, 1.0, -1.0, 3.0, 0.0, 1.0, // CW (0..3)
            -1.0, -1.0, 0.0, 1.0, -1.0, 3.0, 0.0, 1.0, 3.0, -1.0, 0.0, 1.0, // CCW (3..6)
        ] {
            verts.extend_from_slice(&f.to_le_bytes());
        }
        bus.write_bytes(vb_va, &verts);
        bus.map_zero(rt_va, 4 * 4 * 4);

        let mut exec = MaxwellChannelExecutor::new(
            ChannelHandle::from_raw_parts(1, 43).unwrap(),
            GpuExecLimits::default(),
        )
        .unwrap();
        let mut sink = VkMaxwell3dSink::new(VkMaxwell3dSinkConfig {
            validation: true,
            ..VkMaxwell3dSinkConfig::default()
        });
        let mut seq = 1u64;
        let mut submit = |pb: &[u32], bus: &mut SparseBus, sink: &mut VkMaxwell3dSink| {
            bus.write_words(cmd_va, pb);
            exec.submit_gpfifo_with_3d_sink(
                WorkSeq::new(seq),
                &[make_gpfifo_entry(cmd_va, pb.len())],
                bus,
                sink,
            )
            .unwrap();
            seq += 1;
        };

        let mut pb_init = Vec::new();
        push_one(&mut pb_init, 0x0000, 0xB197);
        push_bind_rt0(&mut pb_init, rt_va, 4 * 4, 4, 0xD5, 1 << 12);
        push_bind_viewport(&mut pb_init, 4, 4);
        push_programs_and_vb(&mut pb_init, prog_va, 0, 0x400, vb_va, verts.len(), 16);
        push_one(&mut pb_init, maxwell3d_reg::COLOR_MASK_BASE, 0x1111);
        push_one(
            &mut pb_init,
            maxwell3d_reg::VERTEX_ATTRIB_FORMAT_BASE,
            (7 << 27) | (0x01 << 21),
        );
        submit(&pb_init, &mut bus, &mut sink);

        // Matrix: (cull_enable, cull_face, front_face, first_vtx, stale_base_vtx, expected_drawn)
        // first_vtx=0 draws CW triangle (verts 0..3); first_vtx=3 draws CCW triangle (verts 3..6).
        // Non-zero stale `GLOBAL_BASE_VERTEX_INDEX` proves `DrawArrays` uses `VERTEX_BUFFER_FIRST`
        // directly without adding `0x050D`.
        for (cull_en, cull_face, front_face, first_vtx, stale_base, expect_drawn) in [
            (0u32, 0x0405u32, 0x0900u32, 0u32, 0u32, true), // culling off -> drawn
            (1, 0x0405, 0x0900, 0, 99, true), // cull Back, front=CW, tri=CW (ignores stale base=99) -> drawn
            (1, 0x0404, 0x0900, 0, 0, false), // cull Front, front=CW, tri=CW -> culled
            (1, 0x0405, 0x0901, 0, 3, false), // cull Back, front=CCW, tri=CW (ignores stale base=3) -> culled
            (1, 0x0405, 0x0901, 3, 0, true),  // cull Back, front=CCW, tri=CCW (first=3) -> drawn
            (1, 0x0408, 0x0901, 3, 0, false), // cull FrontAndBack -> culled
        ] {
            bus.write_bytes(rt_va, &[0u8; 4 * 4 * 4]);
            let mut pb = Vec::new();
            push_one(&mut pb, maxwell3d_reg::GL_CULL_TEST_ENABLED, cull_en);
            push_one(&mut pb, maxwell3d_reg::GL_CULL_FACE, cull_face);
            push_one(&mut pb, maxwell3d_reg::GL_FRONT_FACE, front_face);
            push_one(&mut pb, maxwell3d_reg::GLOBAL_BASE_VERTEX_INDEX, stale_base);
            push_one(&mut pb, maxwell3d_reg::DRAW_BEGIN, 4);
            push_one(&mut pb, maxwell3d_reg::VERTEX_BUFFER_FIRST, first_vtx);
            push_one(&mut pb, maxwell3d_reg::VERTEX_BUFFER_COUNT, 3);
            push_one(&mut pb, maxwell3d_reg::DRAW_END, 0);
            submit(&pb, &mut bus, &mut sink);
            assert_eq!(
                bus.read_bytes(rt_va, 4),
                if expect_drawn {
                    [0, 255, 0, 255]
                } else {
                    [0; 4]
                },
            );
        }

        // Direct instanced indexed draw snapshot: instance_count=2, base_instance=1, base_vertex=3
        // (indices [0, 1, 2] + base_vertex=3 selects the CCW triangle at verts 3..6).
        let ib_va = 0x5_0000u64;
        bus.write_words(ib_va, &[0, 1, 2]);
        bus.write_bytes(rt_va, &[0u8; 4 * 4 * 4]);
        let rt = Maxwell3dRenderTarget {
            slot: 0,
            address: GpuVAddr::new(rt_va),
            width: 16,
            height: 4,
            depth: 1,
            format: 0xD5,
            layout: Maxwell3dSurfaceLayout::Linear,
            range: GpuVAddrRange::new(GpuVAddr::new(rt_va), ByteLen::new(64)).unwrap(),
        };
        let mut inst_cmd = sample_draw_snapshot(rt);
        inst_cmd.vertex_program.gpu_va = GpuVAddr::new(prog_va);
        inst_cmd.fragment_program.gpu_va = GpuVAddr::new(prog_va + 0x400);
        inst_cmd.index_buffer = Some(Maxwell3dIndexBufferSnapshot {
            gpu_va: GpuVAddr::new(ib_va),
            limit: GpuVAddr::new(ib_va + 11),
            format_bytes: 4,
            first: 0,
            count: 3,
            range: GpuVAddrRange::new(GpuVAddr::new(ib_va), ByteLen::new(12)).unwrap(),
        });
        inst_cmd.vertex_streams = vec![Maxwell3dVertexStream {
            index: 0,
            gpu_va: GpuVAddr::new(vb_va),
            limit: GpuVAddr::new(vb_va + u64::try_from(verts.len()).unwrap() - 1),
            stride: 16,
            instanced: false,
            divisor: 0,
            range: GpuVAddrRange::new(
                GpuVAddr::new(vb_va),
                ByteLen::new(u64::try_from(verts.len()).unwrap()),
            )
            .unwrap(),
        }];
        inst_cmd.vertex_attribs = vec![Maxwell3dVertexAttrib {
            location: 0,
            stream: 0,
            constant: false,
            offset: 0,
            size: 0x01,
            format: 7,
            bgra: false,
        }];
        inst_cmd.instance_count = 2;
        inst_cmd.base_instance = 1;
        inst_cmd.base_vertex = 3;
        inst_cmd.cull_test_enable = true;
        inst_cmd.cull_face = 0x0405;
        inst_cmd.front_face = 0x0901;
        sink.draw(&inst_cmd, &mut bus).unwrap();
        assert_eq!(bus.read_bytes(rt_va, 4), vec![0, 255, 0, 255]);

        let report = sink.finish().unwrap();
        assert_eq!(report.error_count, 0);
        assert_eq!(report.warning_count, 0);
    }

    #[test]
    fn rtx_w13_c2_two_stream_half2_pos_and_unorm8x4_color_draw() {
        let mut bus = SparseBus::default();
        let (prog_va, vb0_va, vb1_va, rt_va, cmd_va) = (
            0x0010_0000u64,
            0x0020_0000u64,
            0x0021_0000u64,
            0x0030_0000u64,
            0x0040_0000u64,
        );
        // VS reads generic 0 (pos.xy from stream 0 R16G16_SFLOAT, z=0, w=1) and
        // generic 1 (color.rgba from stream 1 R8G8B8A8_UNORM), forwarding color to output generic 0.
        let vs = build_shader_stream(
            MaxwellHeader::synthetic_vertex(&[(0, 0xF), (1, 0xF)], 0xF, &[(0, 0xF)]),
            &[
                enc_ald(0, 0x80, 3),
                enc_ast(0, 0x70, 3),
                enc_ald(4, 0x90, 3),
                enc_ast(4, 0x80, 3),
                enc_exit(),
            ],
        );
        let fs = build_shader_stream(
            MaxwellHeader::synthetic_fragment(&[(0, [PixelImap::Perspective; 4])], 0xF, false),
            &[
                enc_ipa(0, 0x20),
                enc_ipa(1, 0x21),
                enc_ipa(2, 0x22),
                enc_ipa(3, 0x23),
                enc_exit(),
            ],
        );
        bus.write_bytes(prog_va, &vs);
        bus.write_bytes(prog_va + 0x400, &fs);

        // Stream 0: 3 vertices of R16G16_SFLOAT: (-1.0=0xBC00, -1.0=0xBC00), (3.0=0x4200, -1.0), (-1.0, 3.0).
        let mut pos_bytes = Vec::new();
        for h in [0xBC00u16, 0xBC00, 0x4200, 0xBC00, 0xBC00, 0x4200] {
            pos_bytes.extend_from_slice(&h.to_le_bytes());
        }
        // Stream 1: 3 vertices of R8G8B8A8_UNORM: [0, 128, 255, 255].
        let color_bytes = [0u8, 128, 255, 255].repeat(3);
        bus.write_bytes(vb0_va, &pos_bytes);
        bus.write_bytes(vb1_va, &color_bytes);
        bus.map_zero(rt_va, 4 * 4 * 4);

        let mut exec = MaxwellChannelExecutor::new(
            ChannelHandle::from_raw_parts(1, 44).unwrap(),
            GpuExecLimits::default(),
        )
        .unwrap();
        let mut sink = VkMaxwell3dSink::new(VkMaxwell3dSinkConfig {
            validation: true,
            ..VkMaxwell3dSinkConfig::default()
        });

        let mut pb = Vec::new();
        push_one(&mut pb, 0x0000, 0xB197);
        push_bind_rt0(&mut pb, rt_va, 4 * 4, 4, 0xD5, 1 << 12);
        push_bind_viewport(&mut pb, 4, 4);
        push_programs_and_vb(&mut pb, prog_va, 0, 0x400, vb0_va, pos_bytes.len(), 4);
        // Bind stream 1 (VERTEX_STREAMS[1], stride 4, enabled bit 12) + VERTEX_STREAM_LIMITS[1].
        let vb1_limit = vb1_va + u64::try_from(color_bytes.len()).unwrap() - 1;
        push_inc(
            &mut pb,
            maxwell3d_reg::VERTEX_STREAMS_BASE + 4,
            &[(1 << 12) | 4, 0, u32::try_from(vb1_va).unwrap(), 0],
        );
        push_inc(
            &mut pb,
            maxwell3d_reg::VERTEX_STREAM_LIMITS_BASE + 2,
            &[0, u32::try_from(vb1_limit).unwrap()],
        );
        push_one(&mut pb, maxwell3d_reg::COLOR_MASK_BASE, 0x1111);
        // Attrib 0: stream 0, R16G16_SFLOAT (type=7, size=0x0F).
        push_one(
            &mut pb,
            maxwell3d_reg::VERTEX_ATTRIB_FORMAT_BASE,
            (7 << 27) | (0x0F << 21),
        );
        // Attrib 1: stream 1, R8G8B8A8_UNORM (type=2, size=0x0A).
        push_one(
            &mut pb,
            maxwell3d_reg::VERTEX_ATTRIB_FORMAT_BASE + 1,
            (2 << 27) | (0x0A << 21) | 1,
        );
        push_one(&mut pb, maxwell3d_reg::DRAW_BEGIN, 4);
        push_one(&mut pb, maxwell3d_reg::VERTEX_BUFFER_FIRST, 0);
        push_one(&mut pb, maxwell3d_reg::VERTEX_BUFFER_COUNT, 3);
        push_one(&mut pb, maxwell3d_reg::DRAW_END, 0);

        bus.write_words(cmd_va, &pb);
        exec.submit_gpfifo_with_3d_sink(
            WorkSeq::new(1),
            &[make_gpfifo_entry(cmd_va, pb.len())],
            &mut bus,
            &mut sink,
        )
        .unwrap();

        assert_eq!(bus.read_bytes(rt_va, 4), vec![0, 128, 255, 255]);
        let report = sink.finish().unwrap();
        assert_eq!(report.error_count, 0);
        assert_eq!(report.warning_count, 0);
    }

    #[test]
    fn rtx_w13_delta_lower_left_culling_front_face() {
        let mut bus = SparseBus::default();
        let (prog_va, vb_va, rt_va, cmd_va) = (
            0x0010_0000u64,
            0x0020_0000u64,
            0x0030_0000u64,
            0x0040_0000u64,
        );
        let vs = build_shader_stream(
            MaxwellHeader::synthetic_vertex(&[(0, 0xF)], 0xF, &[]),
            &[enc_ald(0, 0x80, 3), enc_ast(0, 0x70, 3), enc_exit()],
        );
        let fs_green = build_shader_stream(
            MaxwellHeader::synthetic_fragment(&[], 0xF, false),
            &[
                enc_mov32i(0, 0),
                enc_mov32i(1, 1.0f32.to_bits()),
                enc_mov32i(2, 0),
                enc_mov32i(3, 1.0f32.to_bits()),
                enc_exit(),
            ],
        );
        bus.write_bytes(prog_va, &vs);
        bus.write_bytes(prog_va + 0x400, &fs_green);

        // Vertices 0..3: standard OpenGL CCW triangle (-0.8, -0.8), (+0.8, -0.8), (0.0, +0.8).
        // Vertices 3..6: standard OpenGL CW triangle  (-0.8, -0.8), (0.0, +0.8), (+0.8, -0.8).
        let mut verts = Vec::new();
        for f in [
            -0.8f32, -0.8, 0.0, 1.0, 0.8, -0.8, 0.0, 1.0, 0.0, 0.8, 0.0, 1.0, // CCW (0..3)
            -0.8, -0.8, 0.0, 1.0, 0.0, 0.8, 0.0, 1.0, 0.8, -0.8, 0.0, 1.0, // CW  (3..6)
        ] {
            verts.extend_from_slice(&f.to_le_bytes());
        }
        bus.write_bytes(vb_va, &verts);
        bus.map_zero(rt_va, 4 * 4 * 4);

        let mut exec = MaxwellChannelExecutor::new(
            ChannelHandle::from_raw_parts(1, 45).unwrap(),
            GpuExecLimits::default(),
        )
        .unwrap();
        let mut sink = VkMaxwell3dSink::new(VkMaxwell3dSinkConfig {
            validation: true,
            ..VkMaxwell3dSinkConfig::default()
        });
        let mut seq = 1u64;
        let mut submit = |pb: &[u32], bus: &mut SparseBus, sink: &mut VkMaxwell3dSink| {
            bus.write_words(cmd_va, pb);
            exec.submit_gpfifo_with_3d_sink(
                WorkSeq::new(seq),
                &[make_gpfifo_entry(cmd_va, pb.len())],
                bus,
                sink,
            )
            .unwrap();
            seq += 1;
        };

        let mut pb_init = Vec::new();
        push_one(&mut pb_init, 0x0000, 0xB197);
        push_bind_rt0(&mut pb_init, rt_va, 4 * 4, 4, 0xD5, 1 << 12);
        push_bind_viewport(&mut pb_init, 4, 4);
        push_one(
            &mut pb_init,
            maxwell3d_reg::SURFACE_CLIP_HORIZONTAL,
            4 << 16,
        );
        push_one(&mut pb_init, maxwell3d_reg::SURFACE_CLIP_VERTICAL, 4 << 16);
        push_one(&mut pb_init, maxwell3d_reg::WINDOW_ORIGIN, 1); // LowerLeft, flip_y = 0
        push_one(&mut pb_init, maxwell3d_reg::GL_CULL_TEST_ENABLED, 1);
        push_one(&mut pb_init, maxwell3d_reg::GL_CULL_FACE, 0x0405); // Back
        push_programs_and_vb(&mut pb_init, prog_va, 0, 0x400, vb_va, verts.len(), 16);
        push_one(&mut pb_init, maxwell3d_reg::COLOR_MASK_BASE, 0x1111);
        push_one(
            &mut pb_init,
            maxwell3d_reg::VERTEX_ATTRIB_FORMAT_BASE,
            (7 << 27) | (0x01 << 21),
        );
        submit(&pb_init, &mut bus, &mut sink);

        for (first_vtx, front_face, expect_drawn) in [
            (0u32, 0x0901u32, true), // CCW tri + front_face=CCW -> DRAWN
            (0, 0x0900, false),      // CCW tri + front_face=CW  -> CULLED
            (3, 0x0901, false),      // CW  tri + front_face=CCW -> CULLED
            (3, 0x0900, true),       // CW  tri + front_face=CW  -> DRAWN
        ] {
            bus.write_bytes(rt_va, &[0u8; 4 * 4 * 4]);
            let mut pb = Vec::new();
            push_one(&mut pb, maxwell3d_reg::GL_FRONT_FACE, front_face);
            push_one(&mut pb, maxwell3d_reg::DRAW_BEGIN, 4);
            push_one(&mut pb, maxwell3d_reg::VERTEX_BUFFER_FIRST, first_vtx);
            push_one(&mut pb, maxwell3d_reg::VERTEX_BUFFER_COUNT, 3);
            push_one(&mut pb, maxwell3d_reg::DRAW_END, 0);
            submit(&pb, &mut bus, &mut sink);
            let center_px = bus.read_bytes(rt_va + (2 * 4 + 2) * 4, 4);
            let expected = if expect_drawn {
                vec![0, 255, 0, 255]
            } else {
                vec![0, 0, 0, 0]
            };
            assert_eq!(
                center_px, expected,
                "LowerLeft first_vtx={first_vtx} front_face=0x{front_face:x}"
            );
        }

        let report = sink.finish().unwrap();
        assert_eq!(report.error_count, 0);
        assert_eq!(report.warning_count, 0);
    }

    #[test]
    fn rtx_w13_delta_b2_instance_sequence_arrays_and_indexed() {
        let mut bus = SparseBus::default();
        let (prog_va, vb_va, ib_va, rt_va, cmd_va) = (
            0x0010_0000u64,
            0x0020_0000u64,
            0x0021_0000u64,
            0x0030_0000u64,
            0x0040_0000u64,
        );
        // VS reads pos (attr 0) and BuiltIn InstanceIndex (ALD 0x2F8 -> r4), outputs r4 to generic 0.
        let vs = build_shader_stream(
            MaxwellHeader::synthetic_vertex(&[(0, 0xF)], 0xF, &[(0, 0x1)]),
            &[
                enc_ald(0, 0x80, 3),
                enc_ast(0, 0x70, 3),
                enc_ald(4, 0x2F8, 0),
                enc_ast(4, 0x80, 0),
                enc_exit(),
            ],
        );
        // FS reads flat generic 0.x (IPA 0x20) and outputs u32 directly to R32Uint RT0.
        let fs = build_shader_stream(
            MaxwellHeader::synthetic_fragment(&[(0, [PixelImap::Constant; 4])], 0xF, false),
            &[
                enc_ipa(0, 0x20),
                enc_mov32i(1, 0),
                enc_mov32i(2, 0),
                enc_mov32i(3, 0),
                enc_exit(),
            ],
        );
        bus.write_bytes(prog_va, &vs);
        bus.write_bytes(prog_va + 0x400, &fs);

        let mut verts = Vec::new();
        for f in [
            -1.0f32, -1.0, 0.0, 1.0, 3.0, -1.0, 0.0, 1.0, -1.0, 3.0, 0.0, 1.0,
        ] {
            verts.extend_from_slice(&f.to_le_bytes());
        }
        let ib_bytes: Vec<u8> = [0u16, 1, 2]
            .into_iter()
            .flat_map(u16::to_le_bytes)
            .collect();
        bus.write_bytes(vb_va, &verts);
        bus.write_bytes(ib_va, &ib_bytes);
        bus.map_zero(rt_va, 4 * 4 * 4);

        let mut exec = MaxwellChannelExecutor::new(
            ChannelHandle::from_raw_parts(1, 46).unwrap(),
            GpuExecLimits::default(),
        )
        .unwrap();
        let mut sink = VkMaxwell3dSink::new(VkMaxwell3dSinkConfig {
            validation: true,
            ..VkMaxwell3dSinkConfig::default()
        });
        let mut seq = 1u64;
        let mut submit = |pb: &[u32], bus: &mut SparseBus, sink: &mut VkMaxwell3dSink| {
            bus.write_words(cmd_va, pb);
            exec.submit_gpfifo_with_3d_sink(
                WorkSeq::new(seq),
                &[make_gpfifo_entry(cmd_va, pb.len())],
                bus,
                sink,
            )
            .unwrap();
            seq += 1;
        };

        let mut pb_init = Vec::new();
        push_one(&mut pb_init, 0x0000, 0xB197);
        push_bind_rt0(&mut pb_init, rt_va, 4 * 4, 4, 0xE4, 1 << 12); // R32Uint
        push_bind_viewport(&mut pb_init, 4, 4);
        push_programs_and_vb(&mut pb_init, prog_va, 0, 0x400, vb_va, verts.len(), 16);
        push_one(&mut pb_init, maxwell3d_reg::COLOR_MASK_BASE, 0x1111);
        push_one(
            &mut pb_init,
            maxwell3d_reg::VERTEX_ATTRIB_FORMAT_BASE,
            (7 << 27) | (0x01 << 21),
        );
        push_one(&mut pb_init, maxwell3d_reg::GLOBAL_BASE_INSTANCE_INDEX, 3);
        let ib_limit = u32::try_from(ib_va).unwrap() + u32::try_from(ib_bytes.len()).unwrap() - 1;
        push_inc(
            &mut pb_init,
            maxwell3d_reg::INDEX_BUFFER_BASE,
            &[0, u32::try_from(ib_va).unwrap(), 0, ib_limit, 1, 0],
        );
        submit(&pb_init, &mut bus, &mut sink);

        // DrawArrays: First(0)->3, Subsequent(1)->4, Unchanged(2)->4, First(0)->3.
        for (inst_mode, expected) in [(0u32, 3u32), (1, 4), (2, 4), (0, 3)] {
            bus.write_bytes(rt_va, &[0u8; 4 * 4 * 4]);
            let mut pb = Vec::new();
            push_one(&mut pb, maxwell3d_reg::DRAW_BEGIN, (inst_mode << 26) | 4);
            push_one(&mut pb, maxwell3d_reg::VERTEX_BUFFER_FIRST, 0);
            push_one(&mut pb, maxwell3d_reg::VERTEX_BUFFER_COUNT, 3);
            push_one(&mut pb, maxwell3d_reg::DRAW_END, 0);
            submit(&pb, &mut bus, &mut sink);
            assert_eq!(bus.read_bytes(rt_va, 4), expected.to_le_bytes().to_vec());
        }

        // DrawIndexed: First(0)->3, Subsequent(1)->4, Unchanged(2)->4, First(0)->3.
        for (inst_mode, expected) in [(0u32, 3u32), (1, 4), (2, 4), (0, 3)] {
            bus.write_bytes(rt_va, &[0u8; 4 * 4 * 4]);
            let mut pb = Vec::new();
            push_one(&mut pb, maxwell3d_reg::DRAW_BEGIN, (inst_mode << 26) | 4);
            push_one(&mut pb, maxwell3d_reg::INDEX_BUFFER_COUNT, 3);
            push_one(&mut pb, maxwell3d_reg::DRAW_END, 0);
            submit(&pb, &mut bus, &mut sink);
            assert_eq!(bus.read_bytes(rt_va, 4), expected.to_le_bytes().to_vec());
        }

        let report = sink.finish().unwrap();
        assert_eq!(report.error_count, 0);
        assert_eq!(report.warning_count, 0);
    }

    #[test]
    fn rtx_w13_delta_b1_fmul_ftz_d2_no_intermediate_overflow() {
        let mut bus = SparseBus::default();
        let prog_va = 0x1_0000u64;
        let vb_va = 0x2_0000u64;
        let rt_va = 0x3_0000u64;
        let mut verts = Vec::new();
        for &(x, y) in &[(-1.0f32, -1.0), (3.0, -1.0), (-1.0, 3.0)] {
            for f in [x, y, 0.0f32, 1.0f32] {
                verts.extend_from_slice(&f.to_le_bytes());
            }
        }
        bus.write_bytes(vb_va, &verts);
        bus.write_bytes(rt_va, &[0u8; 4 * 4 * 4]);

        let vs = build_shader_stream(
            MaxwellHeader::synthetic_vertex(&[(0, 0xF)], 0xF, &[]),
            &[enc_ald(0, 0x080, 3), enc_ast(0, 0x070, 3), enc_exit()],
        );
        // FMUL.FTZ.D2 R0, R1, R2: scale=1 (D2=0.5) in [43:41], fmz=1 (FTZ) in [45:44].
        let enc_fmul_ftz_d2 = |dst: u8, src_a: u8, src_b: u8| -> u64 {
            (0x5C68u64 << 48)
                | (1u64 << 44)
                | (1u64 << 41)
                | (u64::from(src_b) << 20)
                | PRED_PT
                | (u64::from(src_a) << 8)
                | u64::from(dst)
        };
        let fs_max = build_shader_stream(
            MaxwellHeader::synthetic_fragment(&[], 0xF, false),
            &[
                enc_mov32i(1, f32::MAX.to_bits()),
                enc_mov32i(2, 2.0f32.to_bits()),
                enc_fmul_ftz_d2(0, 1, 2),
                enc_exit(),
            ],
        );
        let fs_ctrl = build_shader_stream(
            MaxwellHeader::synthetic_fragment(&[], 0xF, false),
            &[
                enc_mov32i(1, 1.0f32.to_bits()),
                enc_mov32i(2, 1.0f32.to_bits()),
                enc_fmul_ftz_d2(0, 1, 2),
                enc_exit(),
            ],
        );
        bus.write_bytes(prog_va, &vs);
        bus.write_bytes(prog_va + 0x400, &fs_max);
        bus.write_bytes(prog_va + 0x800, &fs_ctrl);

        let mut exec = MaxwellChannelExecutor::new(
            ChannelHandle::from_raw_parts(1, 47).unwrap(),
            GpuExecLimits::default(),
        )
        .unwrap();
        let mut sink = VkMaxwell3dSink::new(VkMaxwell3dSinkConfig {
            validation: true,
            ..VkMaxwell3dSinkConfig::default()
        });
        for (seq, (fs_off, expected_bits)) in
            (1u64..).zip([(0x400u32, f32::MAX.to_bits()), (0x800u32, 0.5f32.to_bits())])
        {
            bus.write_bytes(rt_va, &[0u8; 4 * 4 * 4]);
            let mut pb = Vec::new();
            push_one(&mut pb, 0x0000, 0xB197);
            push_bind_rt0(&mut pb, rt_va, 4 * 4, 4, 0xE5, 1 << 12);
            push_bind_viewport(&mut pb, 4, 4);
            push_programs_and_vb(&mut pb, prog_va, 0, fs_off, vb_va, verts.len(), 16);
            push_one(&mut pb, maxwell3d_reg::COLOR_MASK_BASE, 0x1111);
            push_one(
                &mut pb,
                maxwell3d_reg::VERTEX_ATTRIB_FORMAT_BASE,
                (7 << 27) | (0x01 << 21),
            );
            push_one(&mut pb, maxwell3d_reg::DRAW_BEGIN, 4);
            push_one(&mut pb, maxwell3d_reg::VERTEX_BUFFER_FIRST, 0);
            push_one(&mut pb, maxwell3d_reg::VERTEX_BUFFER_COUNT, 3);
            push_one(&mut pb, maxwell3d_reg::DRAW_END, 0);
            let pb_va = 0x4_0000 + seq * 0x1000;
            bus.write_words(pb_va, &pb);
            exec.submit_gpfifo_with_3d_sink(
                WorkSeq::new(seq),
                &[make_gpfifo_entry(pb_va, pb.len())],
                &mut bus,
                &mut sink,
            )
            .unwrap();
            let got = u32::from_le_bytes(bus.read_bytes(rt_va, 4).try_into().unwrap());
            assert_eq!(got, expected_bits, "fs_off=0x{fs_off:x}");
        }

        let report = sink.finish().unwrap();
        assert_eq!(report.error_count, 0);
        assert_eq!(report.warning_count, 0);
    }

    #[test]
    fn stencil_op_mapping_and_zeta_ds_pack_unpack_round_trips() {
        use crate::maxwell_3d_state::{StencilFaceState, StencilOp, StencilState};
        use viberden_gpu_core::maxwell::{Maxwell3dStencilFaceState, Maxwell3dStencilState};

        for (raw, expected) in [
            (1u32, StencilOp::Keep),
            (0x1E00, StencilOp::Keep),
            (2, StencilOp::Zero),
            (0, StencilOp::Zero),
            (3, StencilOp::Replace),
            (0x1E01, StencilOp::Replace),
            (4, StencilOp::IncrementAndClamp),
            (0x1E02, StencilOp::IncrementAndClamp),
            (5, StencilOp::DecrementAndClamp),
            (0x1E03, StencilOp::DecrementAndClamp),
            (6, StencilOp::Invert),
            (0x150A, StencilOp::Invert),
            (7, StencilOp::IncrementAndWrap),
            (0x8507, StencilOp::IncrementAndWrap),
            (8, StencilOp::DecrementAndWrap),
            (0x8508, StencilOp::DecrementAndWrap),
        ] {
            assert_eq!(map_maxwell_stencil_op(raw), Ok(expected));
        }
        assert_eq!(
            map_maxwell_stencil_op(99),
            Err(GpuExecError::UnsupportedOp {
                op: "maxwell3d_stencil_op"
            })
        );

        assert_eq!(
            map_draw_stencil_state(false, Maxwell3dStencilState::default()),
            Ok(StencilState::default())
        );
        let mapped = map_draw_stencil_state(
            true,
            Maxwell3dStencilState {
                enable: true,
                two_side_enable: true,
                front: Maxwell3dStencilFaceState {
                    op_fail: 1,
                    op_zfail: 2,
                    op_zpass: 3,
                    func: 0x202,
                    reference: 0x1AB,
                    func_mask: 0x3F0,
                    write_mask: 0x20F,
                },
                back: Maxwell3dStencilFaceState {
                    op_fail: 4,
                    op_zfail: 5,
                    op_zpass: 8,
                    func: 0x207,
                    reference: 0x42,
                    func_mask: 0xFF,
                    write_mask: 0x77,
                },
            },
        )
        .unwrap();
        assert_eq!(
            mapped,
            StencilState {
                enable: true,
                front: StencilFaceState {
                    fail_op: StencilOp::Keep,
                    depth_fail_op: StencilOp::Zero,
                    pass_op: StencilOp::Replace,
                    compare_op: CompareOp::Equal,
                    compare_mask: 0xF0,
                    write_mask: 0x0F,
                    reference: 0xAB,
                },
                back: StencilFaceState {
                    fail_op: StencilOp::IncrementAndClamp,
                    depth_fail_op: StencilOp::DecrementAndClamp,
                    pass_op: StencilOp::DecrementAndWrap,
                    compare_op: CompareOp::Always,
                    compare_mask: 0xFF,
                    write_mask: 0x77,
                    reference: 0x42,
                },
            }
        );
    }

    #[test]
    fn zeta_ds_pack_unpack_and_capability_guards() {
        // Z24UnormS8Uint (0x14, NVIDIA MSB->LSB): stencil in [7:0] (byte 0), depth in [31:8] (bytes 1..4).
        let mut z24s8 = vec![0u8; 8];
        apply_zeta_clear_rect_ds(
            MaxwellZetaFormat::Z24UnormS8Uint,
            &mut z24s8,
            2,
            Maxwell3dScissor::full_target(2, 1),
            Some(0.5),
            Some(0x3C),
        )
        .unwrap();
        assert_eq!(z24s8[0], 0x3C);
        assert_eq!(z24s8[4], 0x3C);
        let (d, s) =
            unpack_zeta_depth_stencil(MaxwellZetaFormat::Z24UnormS8Uint, &z24s8, true, true)
                .unwrap();
        assert_eq!(s.as_deref(), Some(&[0x3C, 0x3C][..]));
        let d0 = u32::from_le_bytes(d.as_ref().unwrap()[0..4].try_into().unwrap());
        assert_eq!(d0, 0x0080_0000);
        pack_zeta_depth_stencil(
            MaxwellZetaFormat::Z24UnormS8Uint,
            &mut z24s8,
            None,
            Some(&[0x11, 0x22]),
        )
        .unwrap();
        assert_eq!(z24s8[0], 0x11);
        assert_eq!(z24s8[4], 0x22);
        let (d2, s2) =
            unpack_zeta_depth_stencil(MaxwellZetaFormat::Z24UnormS8Uint, &z24s8, true, true)
                .unwrap();
        assert_eq!(s2.as_deref(), Some(&[0x11, 0x22][..]));
        assert_eq!(d2, d);

        // S8Z24Unorm (0x16, NVIDIA MSB->LSB): depth in [23:0] (bytes 0..3), stencil in [31:24] (byte 3).
        assert_eq!(
            super::decode_supported_zeta_format(0x16),
            Ok(MaxwellZetaFormat::S8Z24Unorm)
        );
        assert_eq!(
            super::decode_supported_zeta_format(0x13),
            Err(GpuExecError::UnsupportedOp {
                op: "maxwell3d_zeta_format"
            })
        );
        let mut s8z24 = vec![0u8; 4];
        apply_zeta_clear_rect_ds(
            MaxwellZetaFormat::S8Z24Unorm,
            &mut s8z24,
            1,
            Maxwell3dScissor::full_target(1, 1),
            Some(1.0),
            Some(0x9E),
        )
        .unwrap();
        assert_eq!(&s8z24[0..3], &[0xFF, 0xFF, 0xFF]);
        assert_eq!(s8z24[3], 0x9E);
        let (ds16, ss16) =
            unpack_zeta_depth_stencil(MaxwellZetaFormat::S8Z24Unorm, &s8z24, true, true).unwrap();
        assert_eq!(ss16.as_deref(), Some(&[0x9E][..]));
        assert_eq!(
            u32::from_le_bytes(ds16.unwrap()[0..4].try_into().unwrap()),
            0x00FF_FFFF
        );
        pack_zeta_depth_stencil(
            MaxwellZetaFormat::S8Z24Unorm,
            &mut s8z24,
            Some(&0u32.to_le_bytes()),
            Some(&[0x5A]),
        )
        .unwrap();
        assert_eq!(s8z24, vec![0x00, 0x00, 0x00, 0x5A]);

        // S8Uint (0x17): stencil only.
        let mut s8 = vec![0u8; 2];
        apply_zeta_clear_rect_ds(
            MaxwellZetaFormat::S8Uint,
            &mut s8,
            2,
            Maxwell3dScissor::full_target(2, 1),
            None,
            Some(0x77),
        )
        .unwrap();
        let (dn, ss) =
            unpack_zeta_depth_stencil(MaxwellZetaFormat::S8Uint, &s8, false, true).unwrap();
        assert!(dn.is_none());
        assert_eq!(ss.as_deref(), Some(&[0x77, 0x77][..]));
        pack_zeta_depth_stencil(
            MaxwellZetaFormat::S8Uint,
            &mut s8,
            None,
            Some(&[0x12, 0x34]),
        )
        .unwrap();
        assert_eq!(s8, vec![0x12, 0x34]);

        // Z32FloatX24S8Uint (0x19): bytes [0..4] depth, [4] stencil, [5..8] preserved padding.
        let mut z32s8 = vec![0, 0, 0, 0, 0, 0xAA, 0xBB, 0xCC];
        apply_zeta_clear_rect_ds(
            MaxwellZetaFormat::Z32FloatX24S8Uint,
            &mut z32s8,
            1,
            Maxwell3dScissor::full_target(1, 1),
            Some(0.25),
            Some(0x4D),
        )
        .unwrap();
        assert_eq!(&z32s8[0..4], &0.25f32.to_le_bytes());
        assert_eq!(z32s8[4], 0x4D);
        assert_eq!(&z32s8[5..8], &[0xAA, 0xBB, 0xCC]);
        let (d19, s19) =
            unpack_zeta_depth_stencil(MaxwellZetaFormat::Z32FloatX24S8Uint, &z32s8, true, true)
                .unwrap();
        assert_eq!(d19.as_deref(), Some(&0.25f32.to_le_bytes()[..]));
        assert_eq!(s19.as_deref(), Some(&[0x4D][..]));

        // Unsupported Zeta formats fail closed in unpack/pack/clear helpers.
        let mut z16_buf = vec![0u8; 2];
        assert_eq!(
            apply_zeta_clear_rect_ds(
                MaxwellZetaFormat::Z16Unorm,
                &mut z16_buf,
                1,
                Maxwell3dScissor::full_target(1, 1),
                Some(0.5),
                None,
            ),
            Err(GpuExecError::UnsupportedOp {
                op: "maxwell3d_zeta_format"
            })
        );
        assert_eq!(
            unpack_zeta_depth_stencil(MaxwellZetaFormat::Z16Unorm, &z16_buf, true, false),
            Err(GpuExecError::UnsupportedOp {
                op: "maxwell3d_zeta_format"
            })
        );
        assert_eq!(
            pack_zeta_depth_stencil(
                MaxwellZetaFormat::Z16Unorm,
                &mut z16_buf,
                Some(&[0; 4]),
                None,
            ),
            Err(GpuExecError::UnsupportedOp {
                op: "maxwell3d_zeta_format"
            })
        );
    }

    #[test]
    fn unpack_and_pack_zeta_round_trips_all_supported_formats() {
        // 1) Z32Float: 3 pixels (12 bytes) -> depth only.
        let z32_orig: Vec<u8> = [0.0f32, 0.375f32, 1.0f32]
            .into_iter()
            .flat_map(f32::to_le_bytes)
            .collect();
        let (d, s) =
            unpack_zeta_depth_stencil(MaxwellZetaFormat::Z32Float, &z32_orig, true, false).unwrap();
        assert_eq!(d.as_deref(), Some(z32_orig.as_slice()));
        assert!(s.is_none());
        let mut z32_packed = vec![0u8; z32_orig.len()];
        pack_zeta_depth_stencil(
            MaxwellZetaFormat::Z32Float,
            &mut z32_packed,
            d.as_deref(),
            None,
        )
        .unwrap();
        assert_eq!(z32_packed, z32_orig);

        // 2) Z24UnormS8Uint: byte 0 = stencil, bytes 1..4 = Z24.
        let z24s8_orig = vec![
            0x11, 0x22, 0x33, 0x44, // px0: stencil=0x11, z24=0x443322
            0xAA, 0xBB, 0xCC, 0xDD, // px1: stencil=0xAA, z24=0xDDCCBB
            0x00, 0xFF, 0x01, 0x7F, // px2: stencil=0x00, z24=0x7F01FF
        ];
        let (d, s) =
            unpack_zeta_depth_stencil(MaxwellZetaFormat::Z24UnormS8Uint, &z24s8_orig, true, true)
                .unwrap();
        assert_eq!(
            d.as_deref(),
            Some(
                &[
                    0x22, 0x33, 0x44, 0x00, // px0
                    0xBB, 0xCC, 0xDD, 0x00, // px1
                    0xFF, 0x01, 0x7F, 0x00, // px2
                ][..]
            )
        );
        assert_eq!(s.as_deref(), Some(&[0x11, 0xAA, 0x00][..]));
        let mut z24s8_packed = vec![0xEEu8; z24s8_orig.len()];
        pack_zeta_depth_stencil(
            MaxwellZetaFormat::Z24UnormS8Uint,
            &mut z24s8_packed,
            d.as_deref(),
            s.as_deref(),
        )
        .unwrap();
        assert_eq!(z24s8_packed, z24s8_orig);

        // 3) S8Z24Unorm: bytes 0..3 = Z24, byte 3 = stencil.
        let s8z24_orig = vec![
            0x12, 0x34, 0x56, 0x78, // px0: z24=0x563412, stencil=0x78
            0x9A, 0xBC, 0xDE, 0xF0, // px1: z24=0xDEBC9A, stencil=0xF0
        ];
        let (d, s) =
            unpack_zeta_depth_stencil(MaxwellZetaFormat::S8Z24Unorm, &s8z24_orig, true, true)
                .unwrap();
        assert_eq!(
            d.as_deref(),
            Some(&[0x12, 0x34, 0x56, 0x00, 0x9A, 0xBC, 0xDE, 0x00][..])
        );
        assert_eq!(s.as_deref(), Some(&[0x78, 0xF0][..]));
        let mut s8z24_packed = vec![0x55u8; s8z24_orig.len()];
        pack_zeta_depth_stencil(
            MaxwellZetaFormat::S8Z24Unorm,
            &mut s8z24_packed,
            d.as_deref(),
            s.as_deref(),
        )
        .unwrap();
        assert_eq!(s8z24_packed, s8z24_orig);

        // 4) S8Uint: 1 byte per pixel stencil only.
        let s8_orig = vec![0x01, 0x42, 0xFF, 0x80];
        let (d, s) =
            unpack_zeta_depth_stencil(MaxwellZetaFormat::S8Uint, &s8_orig, false, true).unwrap();
        assert!(d.is_none());
        assert_eq!(s.as_deref(), Some(s8_orig.as_slice()));
        let mut s8_packed = vec![0u8; s8_orig.len()];
        pack_zeta_depth_stencil(
            MaxwellZetaFormat::S8Uint,
            &mut s8_packed,
            None,
            s.as_deref(),
        )
        .unwrap();
        assert_eq!(s8_packed, s8_orig);

        // 5) Z32FloatX24S8Uint: bytes 0..4 = Z32, byte 4 = stencil, bytes 5..8 preserved.
        let z32s8_orig = vec![
            0x00, 0x00, 0x80, 0x3F, 0x5A, 0xAA, 0xBB, 0xCC, // px0
            0x00, 0x00, 0x00, 0x3F, 0xC3, 0x11, 0x22, 0x33, // px1
        ];
        let (d, s) = unpack_zeta_depth_stencil(
            MaxwellZetaFormat::Z32FloatX24S8Uint,
            &z32s8_orig,
            true,
            true,
        )
        .unwrap();
        assert_eq!(
            d.as_deref(),
            Some(&[0x00, 0x00, 0x80, 0x3F, 0x00, 0x00, 0x00, 0x3F][..])
        );
        assert_eq!(s.as_deref(), Some(&[0x5A, 0xC3][..]));
        let mut z32s8_packed = vec![
            0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xAA, 0xBB, 0xCC, // px0 padding pre-existing
            0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0x11, 0x22, 0x33, // px1 padding pre-existing
        ];
        pack_zeta_depth_stencil(
            MaxwellZetaFormat::Z32FloatX24S8Uint,
            &mut z32s8_packed,
            d.as_deref(),
            s.as_deref(),
        )
        .unwrap();
        assert_eq!(z32s8_packed, z32s8_orig);
    }

    #[test]
    fn zeta_ds_capability_guards_and_bus_roundtrip() {
        // Capability guards & read/write_zeta_raw_from_bus.
        let mut bus = SparseBus::default();
        bus.map_zero(0x4000, 16);
        let z_s8 = Maxwell3dZetaTarget {
            address: GpuVAddr::new(0x4000),
            width: 2,
            height: 2,
            depth: 1,
            format: 0x17,
            layout: Maxwell3dSurfaceLayout::Linear,
            enabled: true,
            range: GpuVAddrRange::new(GpuVAddr::new(0x4000), ByteLen::new(4)).unwrap(),
        };
        write_zeta_raw_to_bus(&z_s8, &[1, 2, 3, 4], &mut bus).unwrap();
        assert_eq!(
            read_zeta_raw_from_bus(&z_s8, &mut bus).unwrap(),
            (MaxwellZetaFormat::S8Uint, vec![1, 2, 3, 4])
        );
        assert_eq!(
            read_zeta_d32_from_bus(&z_s8, &mut bus),
            Err(GpuExecError::UnsupportedOp {
                op: "maxwell3d_zeta_format"
            })
        );
        assert_eq!(
            write_zeta_d32_to_bus(&z_s8, &[1, 2, 3, 4], &mut bus),
            Err(GpuExecError::UnsupportedOp {
                op: "maxwell3d_zeta_format"
            })
        );

        let mut sink = VkMaxwell3dSink::new(VkMaxwell3dSinkConfig::default());
        let mut clr = Maxwell3dClearSnapshot {
            rt: None,
            zeta: Some(z_s8),
            rt_index: 0,
            layer: 0,
            clear_r: false,
            clear_g: false,
            clear_b: false,
            clear_a: false,
            clear_z: true,
            clear_s: false,
            clear_color: [0.0; 4],
            clear_color_bits: [0; 4],
            clear_depth: 1.0,
            clear_stencil: 0,
            scissor: None,
            window_origin: Maxwell3dWindowOrigin::default(),
            surface_clip: Maxwell3dSurfaceClip::default(),
            framebuffer_srgb: true,
        };
        assert_eq!(
            sink.clear(&clr, &mut bus),
            Err(GpuExecError::UnsupportedOp {
                op: "maxwell3d_zeta_no_depth"
            })
        );
        clr.clear_z = false;
        clr.clear_s = true;
        clr.zeta.as_mut().unwrap().format = 0x0A;
        assert_eq!(
            vk_err_to_exec_err(&VkBackendError::UnsupportedDeviceFeature(
                "maxwell3d_depth_d32_format_unsupported"
            )),
            GpuExecError::UnsupportedOp {
                op: "maxwell3d_zeta_d32_unsupported_on_device"
            }
        );
        assert_eq!(
            vk_err_to_exec_err(&VkBackendError::UnsupportedDeviceFeature(
                "maxwell3d_depth_d24_format_unsupported"
            )),
            GpuExecError::UnsupportedOp {
                op: "maxwell3d_zeta_d24_unsupported_on_device"
            }
        );
        assert_eq!(
            vk_err_to_exec_err(&VkBackendError::UnsupportedDeviceFeature(
                "maxwell3d_depth_bias_unsupported_on_emulated_d24"
            )),
            GpuExecError::UnsupportedOp {
                op: "maxwell3d_depth_bias_unsupported_on_emulated_d24"
            }
        );
        assert_eq!(
            vk_err_to_exec_err(&VkBackendError::UnsupportedDeviceFeature("other")),
            GpuExecError::UnsupportedOp {
                op: "maxwell3d_vk_unsupported"
            }
        );
        assert_eq!(
            sink.clear(&clr, &mut bus),
            Err(GpuExecError::UnsupportedOp {
                op: "maxwell3d_zeta_no_stencil"
            })
        );
    }

    #[test]
    #[expect(
        clippy::too_many_lines,
        reason = "live RTX 5060 Ti E2E test verifies Z24S8 two-sided stencil + Z32F_X24S8 sequence in one session"
    )]
    fn rtx_w14_stencil_clear_two_sided_ops_masks_and_formats() {
        let mut bus = SparseBus::default();
        let mut exec = MaxwellChannelExecutor::new(
            ChannelHandle::from_raw_parts(1, 8).unwrap(),
            GpuExecLimits::default(),
        )
        .unwrap();
        let mut sink = VkMaxwell3dSink::new(VkMaxwell3dSinkConfig {
            validation: true,
            ..VkMaxwell3dSinkConfig::default()
        });

        let rt_va = 0x0010_0000u64;
        let zeta_va = 0x0020_0000u64;
        let prog_va = 0x0030_0000u64;
        let vb_front_va = 0x0040_0000u64;
        let vb_back_va = 0x0041_0000u64;
        bus.map_zero(rt_va, 8 * 4 * 4);
        bus.map_zero(zeta_va, 8 * 4 * 8);

        let vs = build_shader_stream(
            MaxwellHeader::synthetic_vertex(&[(0, 0xF)], 0xF, &[]),
            &[enc_ald(0, 0x80, 3), enc_ast(0, 0x70, 3), enc_exit()],
        );
        let mk_fs = |r: f32, g: f32, b: f32, a: f32| {
            build_shader_stream(
                MaxwellHeader::synthetic_fragment(&[], 0xF, false),
                &[
                    enc_mov32i(0, r.to_bits()),
                    enc_mov32i(1, g.to_bits()),
                    enc_mov32i(2, b.to_bits()),
                    enc_mov32i(3, a.to_bits()),
                    enc_exit(),
                ],
            )
        };
        let fs_red = mk_fs(1.0, 0.0, 0.0, 1.0);
        let fs_green = mk_fs(0.0, 1.0, 0.0, 1.0);
        let fs_blue = mk_fs(0.0, 0.0, 1.0, 1.0);
        bus.write_bytes(prog_va, &vs);
        bus.write_bytes(prog_va + 0x400, &fs_red);
        bus.write_bytes(prog_va + 0x800, &fs_green);
        bus.write_bytes(prog_va + 0xC00, &fs_blue);

        let enc_floats =
            |vals: &[f32]| -> Vec<u8> { vals.iter().flat_map(|v| v.to_le_bytes()).collect() };
        // Fullscreen CCW triangle (front-facing in UpperLeft + CCW) and CW triangle (back-facing).
        let front_verts = enc_floats(&[
            -1.0, -1.0, 0.5, 1.0, //
            -1.0, 3.0, 0.5, 1.0, //
            3.0, -1.0, 0.5, 1.0, //
        ]);
        let back_verts = enc_floats(&[
            -1.0, -1.0, 0.5, 1.0, //
            3.0, -1.0, 0.5, 1.0, //
            -1.0, 3.0, 0.5, 1.0, //
        ]);
        bus.write_bytes(vb_front_va, &front_verts);
        bus.write_bytes(vb_back_va, &back_verts);

        // Part A: Z24_UNORM_S8_UINT (0x14), 8x4 linear.
        // 1) Clear RT0 to opaque black, ZETA depth=1.0, stencil=0x02.
        let mut pb1 = Vec::new();
        push_one(&mut pb1, 0x0000, 0xB197);
        push_bind_rt0(&mut pb1, rt_va, 8 * 4, 4, 0xD5, 1 << 12);
        push_inc(
            &mut pb1,
            maxwell3d_reg::ZETA_BASE,
            &[0, u32::try_from(zeta_va).unwrap(), 0x14, 1 << 12],
        );
        push_inc(&mut pb1, maxwell3d_reg::ZETA_SIZE_BASE, &[8, 4, 1]);
        push_one(&mut pb1, maxwell3d_reg::ZETA_ENABLE, 1);
        push_one(&mut pb1, maxwell3d_reg::CLEAR_COLOR_BASE, 0.0f32.to_bits());
        push_one(
            &mut pb1,
            maxwell3d_reg::CLEAR_COLOR_BASE + 1,
            0.0f32.to_bits(),
        );
        push_one(
            &mut pb1,
            maxwell3d_reg::CLEAR_COLOR_BASE + 2,
            0.0f32.to_bits(),
        );
        push_one(
            &mut pb1,
            maxwell3d_reg::CLEAR_COLOR_BASE + 3,
            1.0f32.to_bits(),
        );
        push_one(&mut pb1, maxwell3d_reg::CLEAR_DEPTH, 1.0f32.to_bits());
        push_one(&mut pb1, maxwell3d_reg::CLEAR_STENCIL, 0x02);
        push_one(&mut pb1, maxwell3d_reg::CLEAR_SURFACE, 0x3F);
        // 2) Scissored stencil-only clear on left half [0..4, 0..4) to 0x05.
        push_one(&mut pb1, maxwell3d_reg::CLEAR_CONTROL, 1 << 8);
        push_one(&mut pb1, maxwell3d_reg::SCISSOR_BASE, 1);
        push_one(&mut pb1, maxwell3d_reg::SCISSOR_BASE + 1, 4 << 16);
        push_one(&mut pb1, maxwell3d_reg::SCISSOR_BASE + 2, 4 << 16);
        push_one(&mut pb1, maxwell3d_reg::CLEAR_STENCIL, 0x05);
        push_one(&mut pb1, maxwell3d_reg::CLEAR_SURFACE, 0x02);
        push_one(&mut pb1, maxwell3d_reg::SCISSOR_BASE, 0);
        bus.write_words(0x0050_0000, &pb1);
        exec.submit_gpfifo_with_3d_sink(
            WorkSeq::new(1),
            &[make_gpfifo_entry(0x0050_0000, pb1.len())],
            &mut bus,
            &mut sink,
        )
        .unwrap();
        assert_eq!(bus.read_bytes(zeta_va, 4), vec![0x05, 0xFF, 0xFF, 0xFF]);
        assert_eq!(
            bus.read_bytes(zeta_va + 5 * 4, 4),
            vec![0x02, 0xFF, 0xFF, 0xFF]
        );

        // 3) Front-facing (CCW) red draw: front func=Equal(0x202), ref=0x05, func_mask=0x0F,
        //    write_mask=0xFF, op_zpass=IncrementAndClamp(4). Left passes (5->6), right fails (2).
        let mut pb2 = Vec::new();
        push_bind_viewport(&mut pb2, 8, 4);
        push_programs_and_vb(
            &mut pb2,
            prog_va,
            0,
            0x400,
            vb_front_va,
            front_verts.len(),
            16,
        );
        push_one(&mut pb2, maxwell3d_reg::COLOR_MASK_BASE, 0x1111);
        push_one(
            &mut pb2,
            maxwell3d_reg::VERTEX_ATTRIB_FORMAT_BASE,
            (7 << 27) | (0x01 << 21),
        );
        push_one(&mut pb2, maxwell3d_reg::GL_FRONT_FACE, 0x0901);
        push_one(&mut pb2, maxwell3d_reg::GL_CULL_TEST_ENABLED, 0);
        push_one(&mut pb2, maxwell3d_reg::STENCIL_ENABLE, 1);
        push_one(&mut pb2, maxwell3d_reg::STENCIL_TWO_SIDE_ENABLE, 1);
        push_one(&mut pb2, maxwell3d_reg::STENCIL_FRONT_OP_FAIL, 1);
        push_one(&mut pb2, maxwell3d_reg::STENCIL_FRONT_OP_ZFAIL, 1);
        push_one(&mut pb2, maxwell3d_reg::STENCIL_FRONT_OP_ZPASS, 4);
        push_one(&mut pb2, maxwell3d_reg::STENCIL_FRONT_OP_FUNC, 0x202);
        push_one(&mut pb2, maxwell3d_reg::STENCIL_FRONT_REF, 0x05);
        push_one(&mut pb2, maxwell3d_reg::STENCIL_FRONT_FUNC_MASK, 0x0F);
        push_one(&mut pb2, maxwell3d_reg::STENCIL_FRONT_MASK, 0xFF);
        push_one(&mut pb2, maxwell3d_reg::DRAW_BEGIN, 4);
        push_one(&mut pb2, maxwell3d_reg::VERTEX_BUFFER_FIRST, 0);
        push_one(&mut pb2, maxwell3d_reg::VERTEX_BUFFER_COUNT, 3);
        push_one(&mut pb2, maxwell3d_reg::DRAW_END, 0);
        bus.write_words(0x0051_0000, &pb2);
        exec.submit_gpfifo_with_3d_sink(
            WorkSeq::new(2),
            &[make_gpfifo_entry(0x0051_0000, pb2.len())],
            &mut bus,
            &mut sink,
        )
        .unwrap();
        assert_eq!(bus.read_bytes(rt_va + (8 + 1) * 4, 4), vec![255, 0, 0, 255]);
        assert_eq!(bus.read_bytes(rt_va + (8 + 6) * 4, 4), vec![0, 0, 0, 255]);
        assert_eq!(
            bus.read_bytes(zeta_va + (8 + 1) * 4, 4),
            vec![0x06, 0xFF, 0xFF, 0xFF]
        );
        assert_eq!(
            bus.read_bytes(zeta_va + (8 + 6) * 4, 4),
            vec![0x02, 0xFF, 0xFF, 0xFF]
        );

        // 4) Back-facing (CW) green draw: two-sided back func=Equal(0x202), ref=0x02,
        //    op_zpass=DecrementAndWrap(8). Right passes (2->1) and turns green; left stays red/6.
        let mut pb3 = Vec::new();
        push_programs_and_vb(
            &mut pb3,
            prog_va,
            0,
            0x800,
            vb_back_va,
            back_verts.len(),
            16,
        );
        push_one(&mut pb3, maxwell3d_reg::STENCIL_FRONT_OP_FUNC, 0x200);
        push_one(&mut pb3, maxwell3d_reg::STENCIL_BACK_OP_FAIL, 1);
        push_one(&mut pb3, maxwell3d_reg::STENCIL_BACK_OP_ZFAIL, 1);
        push_one(&mut pb3, maxwell3d_reg::STENCIL_BACK_OP_ZPASS, 8);
        push_one(&mut pb3, maxwell3d_reg::STENCIL_BACK_OP_FUNC, 0x202);
        push_one(&mut pb3, maxwell3d_reg::STENCIL_BACK_REF, 0x02);
        push_one(&mut pb3, maxwell3d_reg::STENCIL_BACK_FUNC_MASK, 0xFF);
        push_one(&mut pb3, maxwell3d_reg::STENCIL_BACK_MASK, 0xFF);
        push_one(&mut pb3, maxwell3d_reg::DRAW_BEGIN, 4);
        push_one(&mut pb3, maxwell3d_reg::VERTEX_BUFFER_FIRST, 0);
        push_one(&mut pb3, maxwell3d_reg::VERTEX_BUFFER_COUNT, 3);
        push_one(&mut pb3, maxwell3d_reg::DRAW_END, 0);
        bus.write_words(0x0052_0000, &pb3);
        exec.submit_gpfifo_with_3d_sink(
            WorkSeq::new(3),
            &[make_gpfifo_entry(0x0052_0000, pb3.len())],
            &mut bus,
            &mut sink,
        )
        .unwrap();
        assert_eq!(bus.read_bytes(rt_va + (8 + 1) * 4, 4), vec![255, 0, 0, 255]);
        assert_eq!(bus.read_bytes(rt_va + (8 + 6) * 4, 4), vec![0, 255, 0, 255]);
        assert_eq!(
            bus.read_bytes(zeta_va + (8 + 1) * 4, 4),
            vec![0x06, 0xFF, 0xFF, 0xFF]
        );
        assert_eq!(
            bus.read_bytes(zeta_va + (8 + 6) * 4, 4),
            vec![0x01, 0xFF, 0xFF, 0xFF]
        );

        // Part B: Z32_FLOAT_X24S8_UINT (0x19) preserves [5..8] padding and updates stencil via Replace + write_mask.
        let mut z19_init = vec![0u8; 8 * 4 * 8];
        for px in z19_init.as_chunks_mut::<8>().0 {
            px[4] = 0x50;
            px[5..8].copy_from_slice(&[0xCC, 0xDD, 0xEE]);
        }
        bus.write_bytes(zeta_va, &z19_init);
        let mut pb4 = Vec::new();
        push_one(&mut pb4, maxwell3d_reg::ZETA_BASE + 2, 0x19);
        push_programs_and_vb(
            &mut pb4,
            prog_va,
            0,
            0xC00,
            vb_front_va,
            front_verts.len(),
            16,
        );
        push_one(&mut pb4, maxwell3d_reg::STENCIL_FRONT_OP_FUNC, 0x207);
        push_one(&mut pb4, maxwell3d_reg::STENCIL_FRONT_OP_ZPASS, 3);
        push_one(&mut pb4, maxwell3d_reg::STENCIL_FRONT_REF, 0xAB);
        push_one(&mut pb4, maxwell3d_reg::STENCIL_FRONT_MASK, 0x0F);
        push_one(&mut pb4, maxwell3d_reg::DRAW_BEGIN, 4);
        push_one(&mut pb4, maxwell3d_reg::VERTEX_BUFFER_FIRST, 0);
        push_one(&mut pb4, maxwell3d_reg::VERTEX_BUFFER_COUNT, 3);
        push_one(&mut pb4, maxwell3d_reg::DRAW_END, 0);
        bus.write_words(0x0053_0000, &pb4);
        exec.submit_gpfifo_with_3d_sink(
            WorkSeq::new(4),
            &[make_gpfifo_entry(0x0053_0000, pb4.len())],
            &mut bus,
            &mut sink,
        )
        .unwrap();
        assert_eq!(bus.read_bytes(rt_va + (8 + 2) * 4, 4), vec![0, 0, 255, 255]);
        // Existing 0x50 with write_mask 0x0F and Replace ref 0xAB -> 0x5B; padding [0xCC, 0xDD, 0xEE] intact.
        let z19_px = bus.read_bytes(zeta_va + (8 + 2) * 8, 8);
        assert_eq!(z19_px[4], 0x5B);
        assert_eq!(&z19_px[5..8], &[0xCC, 0xDD, 0xEE]);

        let report = sink.finish().unwrap();
        assert_eq!(report.error_count, 0);
        assert_eq!(report.warning_count, 0);
    }

    #[test]
    fn rtx_w14_instanced_vertex_stream_divisor_1() {
        let mut bus = SparseBus::default();
        let mut exec = MaxwellChannelExecutor::new(
            ChannelHandle::from_raw_parts(1, 9).unwrap(),
            GpuExecLimits::default(),
        )
        .unwrap();
        let mut sink = VkMaxwell3dSink::new(VkMaxwell3dSinkConfig {
            validation: true,
            ..VkMaxwell3dSinkConfig::default()
        });

        let rt_va = 0x0010_0000u64;
        let prog_va = 0x0030_0000u64;
        let vb0_va = 0x0040_0000u64;
        let vb1_va = 0x0041_0000u64;
        bus.map_zero(rt_va, 8 * 4 * 4);

        // VS: reads stream 0 loc 0 (pos, 0x80) -> gl_Position (0x70),
        //     reads stream 1 loc 1 (per-instance RGBA color, 0x90) -> varying 0 (0x80).
        let vs = build_shader_stream(
            MaxwellHeader::synthetic_vertex(&[(0, 0xF), (1, 0xF)], 0xF, &[(0, 0xF)]),
            &[
                enc_ald(0, 0x80, 3),
                enc_ast(0, 0x70, 3),
                enc_ald(4, 0x90, 3),
                enc_ast(4, 0x80, 3),
                enc_exit(),
            ],
        );
        // FS: interpolates varying 0 (word offsets 0x20..=0x23 -> byte 0x80..0x8C) -> RT0.
        let fs = build_shader_stream(
            MaxwellHeader::synthetic_fragment(&[(0, [PixelImap::Perspective; 4])], 0xF, false),
            &[
                enc_ipa(0, 0x20),
                enc_ipa(1, 0x21),
                enc_ipa(2, 0x22),
                enc_ipa(3, 0x23),
                enc_exit(),
            ],
        );
        bus.write_bytes(prog_va, &vs);
        bus.write_bytes(prog_va + 0x400, &fs);

        // Stream 0 (Vertex, stride 16): fullscreen triangle (3 vertices = 48 bytes).
        let pos_verts: Vec<u8> = [
            -1.0f32, -1.0, 0.0, 1.0, //
            3.0, -1.0, 0.0, 1.0, //
            -1.0, 3.0, 0.0, 1.0, //
        ]
        .iter()
        .flat_map(|v| v.to_le_bytes())
        .collect();
        // Stream 1 (Instance, divisor = 1, stride 4): 2 per-instance Unorm8x4 colors (8 bytes total < 3*4!).
        let inst_colors: [u8; 8] = [255, 0, 0, 255, 0, 255, 0, 255];
        bus.write_bytes(vb0_va, &pos_verts);
        bus.write_bytes(vb1_va, &inst_colors);

        let mut pb = Vec::new();
        push_one(&mut pb, 0x0000, 0xB197);
        push_bind_rt0(&mut pb, rt_va, 8 * 4, 4, 0xD5, 1 << 12);
        push_bind_viewport(&mut pb, 8, 4);
        push_programs_and_vb(&mut pb, prog_va, 0, 0x400, vb0_va, pos_verts.len(), 16);
        // Bind stream 1 as instanced (divisor = 1, stride = 4).
        let vb1_limit =
            u32::try_from(vb1_va).unwrap() + u32::try_from(inst_colors.len()).unwrap() - 1;
        push_inc(
            &mut pb,
            maxwell3d_reg::VERTEX_STREAMS_BASE + 4,
            &[(1 << 12) | 4, 0, u32::try_from(vb1_va).unwrap(), 1],
        );
        push_inc(
            &mut pb,
            maxwell3d_reg::VERTEX_STREAM_LIMITS_BASE + 2,
            &[0, vb1_limit],
        );
        push_one(&mut pb, maxwell3d_reg::VERTEX_STREAM_INSTANCES_BASE + 1, 1);
        push_one(&mut pb, maxwell3d_reg::COLOR_MASK_BASE, 0x1111);
        // Attrib 0: stream 0, Float4 (type=7, size=0x01).
        push_one(
            &mut pb,
            maxwell3d_reg::VERTEX_ATTRIB_FORMAT_BASE,
            (7 << 27) | (0x01 << 21),
        );
        // Attrib 1: stream 1, Unorm8x4 (type=2, size=0x0A).
        push_one(
            &mut pb,
            maxwell3d_reg::VERTEX_ATTRIB_FORMAT_BASE + 1,
            1 | (2 << 27) | (0x0A << 21),
        );
        // Instance 0 (DRAW_BEGIN First -> base_instance=0): scissored to left half [0..4, 0..4) -> RED.
        push_one(&mut pb, maxwell3d_reg::SCISSOR_BASE, 1);
        push_one(&mut pb, maxwell3d_reg::SCISSOR_BASE + 1, 4 << 16);
        push_one(&mut pb, maxwell3d_reg::SCISSOR_BASE + 2, 4 << 16);
        push_one(&mut pb, maxwell3d_reg::DRAW_BEGIN, 4);
        push_one(&mut pb, maxwell3d_reg::VERTEX_BUFFER_FIRST, 0);
        push_one(&mut pb, maxwell3d_reg::VERTEX_BUFFER_COUNT, 3);
        push_one(&mut pb, maxwell3d_reg::DRAW_END, 0);
        // Instance 1 (DRAW_BEGIN Subsequent -> base_instance=1): scissored to right half [4..8, 0..4) -> GREEN.
        push_one(&mut pb, maxwell3d_reg::SCISSOR_BASE + 1, 4 | (8 << 16));
        push_one(&mut pb, maxwell3d_reg::DRAW_BEGIN, 4 | (1 << 26));
        push_one(&mut pb, maxwell3d_reg::VERTEX_BUFFER_FIRST, 0);
        push_one(&mut pb, maxwell3d_reg::VERTEX_BUFFER_COUNT, 3);
        push_one(&mut pb, maxwell3d_reg::DRAW_END, 0);

        bus.write_words(0x0050_0000, &pb);
        exec.submit_gpfifo_with_3d_sink(
            WorkSeq::new(1),
            &[make_gpfifo_entry(0x0050_0000, pb.len())],
            &mut bus,
            &mut sink,
        )
        .unwrap();

        assert_eq!(bus.read_bytes(rt_va + (8 + 1) * 4, 4), vec![255, 0, 0, 255]);
        assert_eq!(bus.read_bytes(rt_va + (8 + 6) * 4, 4), vec![0, 255, 0, 255]);

        let report = sink.finish().unwrap();
        assert_eq!(report.error_count, 0);
        assert_eq!(report.warning_count, 0);
    }

    #[test]
    fn rtx_w14_delta_b1_z24_equal_and_less_precision() {
        let mut bus = SparseBus::default();
        let mut exec = MaxwellChannelExecutor::new(
            ChannelHandle::from_raw_parts(1, 10).unwrap(),
            GpuExecLimits::default(),
        )
        .unwrap();
        let mut sink = VkMaxwell3dSink::new(VkMaxwell3dSinkConfig {
            validation: true,
            ..VkMaxwell3dSinkConfig::default()
        });

        let rt_va = 0x0010_0000u64;
        let zeta_va = 0x0020_0000u64;
        let prog_va = 0x0030_0000u64;
        let vb_va = 0x0040_0000u64;
        bus.map_zero(rt_va, 4 * 4 * 4);
        bus.map_zero(zeta_va, 4 * 4 * 8);

        let vs = build_shader_stream(
            MaxwellHeader::synthetic_vertex(&[(0, 0xF)], 0xF, &[]),
            &[enc_ald(0, 0x80, 3), enc_ast(0, 0x70, 3), enc_exit()],
        );
        let fs_red = build_shader_stream(
            MaxwellHeader::synthetic_fragment(&[], 0xF, false),
            &[
                enc_mov32i(0, 1.0f32.to_bits()),
                enc_mov32i(1, 0.0f32.to_bits()),
                enc_mov32i(2, 0.0f32.to_bits()),
                enc_mov32i(3, 1.0f32.to_bits()),
                enc_exit(),
            ],
        );
        bus.write_bytes(prog_va, &vs);
        bus.write_bytes(prog_va + 0x400, &fs_red);

        let verts: Vec<u8> = [
            -1.0f32, -1.0, 0.5, 1.0, //
            3.0, -1.0, 0.5, 1.0, //
            -1.0, 3.0, 0.5, 1.0, //
        ]
        .iter()
        .flat_map(|v| v.to_le_bytes())
        .collect();
        bus.write_bytes(vb_va, &verts);

        let mut seq = 1u64;
        for z_fmt in [0x14u32, 0x16, 0x0A, 0x19] {
            // 1) Clear RT0 black + ZETA Z=1.0, draw fullscreen Z=0.5 with ALWAYS + depth write.
            let mut pb = Vec::new();
            push_one(&mut pb, 0x0000, 0xB197);
            push_bind_rt0(&mut pb, rt_va, 4 * 4, 4, 0xD5, 1 << 12);
            push_inc(
                &mut pb,
                maxwell3d_reg::ZETA_BASE,
                &[0, u32::try_from(zeta_va).unwrap(), z_fmt, 1 << 12],
            );
            push_inc(&mut pb, maxwell3d_reg::ZETA_SIZE_BASE, &[4, 4, 1]);
            push_one(&mut pb, maxwell3d_reg::ZETA_ENABLE, 1);
            push_bind_viewport(&mut pb, 4, 4);
            push_programs_and_vb(&mut pb, prog_va, 0, 0x400, vb_va, verts.len(), 16);
            push_one(&mut pb, maxwell3d_reg::COLOR_MASK_BASE, 0x1111);
            push_one(
                &mut pb,
                maxwell3d_reg::VERTEX_ATTRIB_FORMAT_BASE,
                (7 << 27) | (0x01 << 21),
            );
            push_one(&mut pb, maxwell3d_reg::CLEAR_COLOR_BASE, 0.0f32.to_bits());
            push_one(
                &mut pb,
                maxwell3d_reg::CLEAR_COLOR_BASE + 1,
                0.0f32.to_bits(),
            );
            push_one(
                &mut pb,
                maxwell3d_reg::CLEAR_COLOR_BASE + 2,
                0.0f32.to_bits(),
            );
            push_one(
                &mut pb,
                maxwell3d_reg::CLEAR_COLOR_BASE + 3,
                1.0f32.to_bits(),
            );
            push_one(&mut pb, maxwell3d_reg::CLEAR_DEPTH, 1.0f32.to_bits());
            push_one(&mut pb, maxwell3d_reg::CLEAR_SURFACE, 0x3D);
            push_one(&mut pb, maxwell3d_reg::DEPTH_TEST_ENABLE, 1);
            push_one(&mut pb, maxwell3d_reg::DEPTH_WRITE_ENABLE, 1);
            push_one(&mut pb, maxwell3d_reg::DEPTH_TEST_FUNC, 0x207); // Always
            push_one(&mut pb, maxwell3d_reg::DRAW_BEGIN, 4);
            push_one(&mut pb, maxwell3d_reg::VERTEX_BUFFER_FIRST, 0);
            push_one(&mut pb, maxwell3d_reg::VERTEX_BUFFER_COUNT, 3);
            push_one(&mut pb, maxwell3d_reg::DRAW_END, 0);
            // 2) Color-only clear (0x3C), then same Z=0.5 red triangle with EQUAL (0x202) -> 16/16 red.
            push_one(&mut pb, maxwell3d_reg::CLEAR_SURFACE, 0x3C);
            push_one(&mut pb, maxwell3d_reg::DEPTH_WRITE_ENABLE, 0);
            push_one(&mut pb, maxwell3d_reg::DEPTH_TEST_FUNC, 0x202); // Equal
            push_one(&mut pb, maxwell3d_reg::DRAW_BEGIN, 4);
            push_one(&mut pb, maxwell3d_reg::VERTEX_BUFFER_FIRST, 0);
            push_one(&mut pb, maxwell3d_reg::VERTEX_BUFFER_COUNT, 3);
            push_one(&mut pb, maxwell3d_reg::DRAW_END, 0);
            let pb_va = 0x0050_0000 + seq * 0x1000;
            bus.write_words(pb_va, &pb);
            exec.submit_gpfifo_with_3d_sink(
                WorkSeq::new(seq),
                &[make_gpfifo_entry(pb_va, pb.len())],
                &mut bus,
                &mut sink,
            )
            .unwrap();
            seq += 1;
            let eq_pixels = bus.read_bytes(rt_va, 4 * 4 * 4);
            let eq_red = eq_pixels
                .as_chunks::<4>()
                .0
                .iter()
                .filter(|px| **px == [255, 0, 0, 255])
                .count();
            assert_eq!(eq_red, 16, "EQUAL z_fmt=0x{z_fmt:x}");

            // 3) Color-only clear (0x3C), then same Z=0.5 red triangle with LESS (0x201) -> 0/16 red.
            let mut pb_less = Vec::new();
            push_one(&mut pb_less, maxwell3d_reg::CLEAR_SURFACE, 0x3C);
            push_one(&mut pb_less, maxwell3d_reg::DEPTH_TEST_FUNC, 0x201); // Less
            push_one(&mut pb_less, maxwell3d_reg::DRAW_BEGIN, 4);
            push_one(&mut pb_less, maxwell3d_reg::VERTEX_BUFFER_FIRST, 0);
            push_one(&mut pb_less, maxwell3d_reg::VERTEX_BUFFER_COUNT, 3);
            push_one(&mut pb_less, maxwell3d_reg::DRAW_END, 0);
            let pb_less_va = 0x0050_0000 + seq * 0x1000;
            bus.write_words(pb_less_va, &pb_less);
            exec.submit_gpfifo_with_3d_sink(
                WorkSeq::new(seq),
                &[make_gpfifo_entry(pb_less_va, pb_less.len())],
                &mut bus,
                &mut sink,
            )
            .unwrap();
            seq += 1;
            let lt_pixels = bus.read_bytes(rt_va, 4 * 4 * 4);
            let lt_red = lt_pixels
                .as_chunks::<4>()
                .0
                .iter()
                .filter(|px| **px == [255, 0, 0, 255])
                .count();
            assert_eq!(lt_red, 0, "LESS z_fmt=0x{z_fmt:x}");
        }

        let report = sink.finish().unwrap();
        assert_eq!(report.error_count, 0);
        assert_eq!(report.warning_count, 0);
    }

    #[test]
    fn rtx_w14_delta_b1_z24_quantization_edges_preserve_stencil() {
        let mut bus = SparseBus::default();
        let mut exec = MaxwellChannelExecutor::new(
            ChannelHandle::from_raw_parts(1, 11).unwrap(),
            GpuExecLimits::default(),
        )
        .unwrap();
        let mut sink = VkMaxwell3dSink::new(VkMaxwell3dSinkConfig {
            validation: true,
            ..VkMaxwell3dSinkConfig::default()
        });

        let rt_va = 0x0010_0000u64;
        let zeta_va = 0x0020_0000u64;
        let prog_va = 0x0030_0000u64;
        let vb_va = 0x0040_0000u64;
        bus.map_zero(rt_va, 6 * 4);
        bus.map_zero(zeta_va, 6 * 4);

        let vs = build_shader_stream(
            MaxwellHeader::synthetic_vertex(&[(0, 0xF)], 0xF, &[]),
            &[enc_ald(0, 0x80, 3), enc_ast(0, 0x70, 3), enc_exit()],
        );
        let fs = build_shader_stream(
            MaxwellHeader::synthetic_fragment(&[], 0xF, false),
            &[
                enc_mov32i(0, 1.0f32.to_bits()),
                enc_mov32i(1, 1.0f32.to_bits()),
                enc_mov32i(2, 1.0f32.to_bits()),
                enc_mov32i(3, 1.0f32.to_bits()),
                enc_exit(),
            ],
        );
        bus.write_bytes(prog_va, &vs);
        bus.write_bytes(prog_va + 0x400, &fs);
        let verts: Vec<u8> = [
            -1.0f32, -1.0, 0.5, 1.0, //
            3.0, -1.0, 0.5, 1.0, //
            -1.0, 3.0, 0.5, 1.0, //
        ]
        .iter()
        .flat_map(|v| v.to_le_bytes())
        .collect();
        bus.write_bytes(vb_va, &verts);

        let edge_z24 = [
            0x0000_0000u32,
            0x0000_0001,
            0x007F_FFFF,
            0x0080_0000,
            0x00FF_FFFE,
            0x00FF_FFFF,
        ];
        let stencils = [0x11u8, 0x22, 0x33, 0x44, 0x55, 0x66];

        for (seq, z_fmt) in (1u64..).zip([0x14u32, 0x16]) {
            let mut init_zeta = Vec::with_capacity(6 * 4);
            for (&z24, &s) in edge_z24.iter().zip(&stencils) {
                let [z0, z1, z2, _] = z24.to_le_bytes();
                if z_fmt == 0x14 {
                    init_zeta.extend_from_slice(&[s, z0, z1, z2]);
                } else {
                    init_zeta.extend_from_slice(&[z0, z1, z2, s]);
                }
            }
            bus.write_bytes(zeta_va, &init_zeta);

            let mut pb = Vec::new();
            push_one(&mut pb, 0x0000, 0xB197);
            push_bind_rt0(&mut pb, rt_va, 6 * 4, 1, 0xD5, 1 << 12);
            push_inc(
                &mut pb,
                maxwell3d_reg::ZETA_BASE,
                &[0, u32::try_from(zeta_va).unwrap(), z_fmt, 1 << 12],
            );
            push_inc(&mut pb, maxwell3d_reg::ZETA_SIZE_BASE, &[6, 1, 1]);
            push_one(&mut pb, maxwell3d_reg::ZETA_ENABLE, 1);
            push_bind_viewport(&mut pb, 6, 1);
            push_programs_and_vb(&mut pb, prog_va, 0, 0x400, vb_va, verts.len(), 16);
            push_one(&mut pb, maxwell3d_reg::COLOR_MASK_BASE, 0x1111);
            push_one(
                &mut pb,
                maxwell3d_reg::VERTEX_ATTRIB_FORMAT_BASE,
                (7 << 27) | (0x01 << 21),
            );
            // Depth test Never + depth write enabled forces full D24 upload -> draw -> D24 readback
            // without altering any depth or stencil value.
            push_one(&mut pb, maxwell3d_reg::DEPTH_TEST_ENABLE, 1);
            push_one(&mut pb, maxwell3d_reg::DEPTH_WRITE_ENABLE, 1);
            push_one(&mut pb, maxwell3d_reg::DEPTH_TEST_FUNC, 0x200); // Never
            push_one(&mut pb, maxwell3d_reg::DRAW_BEGIN, 4);
            push_one(&mut pb, maxwell3d_reg::VERTEX_BUFFER_FIRST, 0);
            push_one(&mut pb, maxwell3d_reg::VERTEX_BUFFER_COUNT, 3);
            push_one(&mut pb, maxwell3d_reg::DRAW_END, 0);

            let pb_va = 0x0050_0000 + seq * 0x1000;
            bus.write_words(pb_va, &pb);
            exec.submit_gpfifo_with_3d_sink(
                WorkSeq::new(seq),
                &[make_gpfifo_entry(pb_va, pb.len())],
                &mut bus,
                &mut sink,
            )
            .unwrap();
            assert_eq!(
                bus.read_bytes(zeta_va, 6 * 4),
                init_zeta,
                "bit-exact Z24 + stencil round-trip failed for z_fmt=0x{z_fmt:x}"
            );
        }

        let report = sink.finish().unwrap();
        assert_eq!(report.error_count, 0);
        assert_eq!(report.warning_count, 0);
    }

    #[test]
    fn rtx_w15_c1_color_clear_preserves_active_d24_depth_target() {
        let mut bus = SparseBus::default();
        let mut exec = MaxwellChannelExecutor::new(
            ChannelHandle::from_raw_parts(1, 12).unwrap(),
            GpuExecLimits::default(),
        )
        .unwrap();
        let mut sink = VkMaxwell3dSink::new(VkMaxwell3dSinkConfig {
            validation: true,
            ..VkMaxwell3dSinkConfig::default()
        });

        let rt_va = 0x0010_0000u64;
        let zeta_va = 0x0020_0000u64;
        let prog_va = 0x0030_0000u64;
        let vb_va = 0x0040_0000u64;
        bus.map_zero(rt_va, 4 * 4 * 4);
        bus.map_zero(zeta_va, 4 * 4 * 4);

        let vs = build_shader_stream(
            MaxwellHeader::synthetic_vertex(&[(0, 0xF)], 0xF, &[]),
            &[enc_ald(0, 0x80, 3), enc_ast(0, 0x70, 3), enc_exit()],
        );
        let fs = build_shader_stream(
            MaxwellHeader::synthetic_fragment(&[], 0xF, false),
            &[
                enc_mov32i(0, 0.0f32.to_bits()),
                enc_mov32i(1, 1.0f32.to_bits()),
                enc_mov32i(2, 0.0f32.to_bits()),
                enc_mov32i(3, 1.0f32.to_bits()),
                enc_exit(),
            ],
        );
        bus.write_bytes(prog_va, &vs);
        bus.write_bytes(prog_va + 0x400, &fs);
        let verts: Vec<u8> = [
            -1.0f32, -1.0, 0.5, 1.0, //
            3.0, -1.0, 0.5, 1.0, //
            -1.0, 3.0, 0.5, 1.0, //
        ]
        .iter()
        .flat_map(|v| v.to_le_bytes())
        .collect();
        bus.write_bytes(vb_va, &verts);

        // 1) First op is D24 draw (0x14): opens session directly in D24UnormS8Uint.
        let mut pb = Vec::new();
        push_one(&mut pb, 0x0000, 0xB197);
        push_bind_rt0(&mut pb, rt_va, 4 * 4, 4, 0xD5, 1 << 12);
        push_inc(
            &mut pb,
            maxwell3d_reg::ZETA_BASE,
            &[0, u32::try_from(zeta_va).unwrap(), 0x14, 1 << 12],
        );
        push_inc(&mut pb, maxwell3d_reg::ZETA_SIZE_BASE, &[4, 4, 1]);
        push_one(&mut pb, maxwell3d_reg::ZETA_ENABLE, 1);
        push_bind_viewport(&mut pb, 4, 4);
        push_programs_and_vb(&mut pb, prog_va, 0, 0x400, vb_va, verts.len(), 16);
        push_one(&mut pb, maxwell3d_reg::COLOR_MASK_BASE, 0x1111);
        push_one(
            &mut pb,
            maxwell3d_reg::VERTEX_ATTRIB_FORMAT_BASE,
            (7 << 27) | (0x01 << 21),
        );
        push_one(&mut pb, maxwell3d_reg::DEPTH_TEST_ENABLE, 1);
        push_one(&mut pb, maxwell3d_reg::DEPTH_WRITE_ENABLE, 1);
        push_one(&mut pb, maxwell3d_reg::DEPTH_TEST_FUNC, 0x207); // Always
        push_one(&mut pb, maxwell3d_reg::DRAW_BEGIN, 4);
        push_one(&mut pb, maxwell3d_reg::VERTEX_BUFFER_FIRST, 0);
        push_one(&mut pb, maxwell3d_reg::VERTEX_BUFFER_COUNT, 3);
        push_one(&mut pb, maxwell3d_reg::DRAW_END, 0);
        // 2) Color-only clear (0x3C) MUST preserve active D24 depth target without reconfiguring.
        push_one(&mut pb, maxwell3d_reg::CLEAR_COLOR_BASE, 0.0f32.to_bits());
        push_one(
            &mut pb,
            maxwell3d_reg::CLEAR_COLOR_BASE + 1,
            0.0f32.to_bits(),
        );
        push_one(
            &mut pb,
            maxwell3d_reg::CLEAR_COLOR_BASE + 2,
            0.0f32.to_bits(),
        );
        push_one(
            &mut pb,
            maxwell3d_reg::CLEAR_COLOR_BASE + 3,
            1.0f32.to_bits(),
        );
        push_one(&mut pb, maxwell3d_reg::CLEAR_SURFACE, 0x3C);
        // 3) Second D24 draw (EQUAL): still D24 with 0 depth target recreations!
        push_one(&mut pb, maxwell3d_reg::DEPTH_WRITE_ENABLE, 0);
        push_one(&mut pb, maxwell3d_reg::DEPTH_TEST_FUNC, 0x202); // Equal
        push_one(&mut pb, maxwell3d_reg::DRAW_BEGIN, 4);
        push_one(&mut pb, maxwell3d_reg::VERTEX_BUFFER_FIRST, 0);
        push_one(&mut pb, maxwell3d_reg::VERTEX_BUFFER_COUNT, 3);
        push_one(&mut pb, maxwell3d_reg::DRAW_END, 0);

        bus.write_words(0x0050_0000, &pb);
        exec.submit_gpfifo_with_3d_sink(
            WorkSeq::new(1),
            &[make_gpfifo_entry(0x0050_0000, pb.len())],
            &mut bus,
            &mut sink,
        )
        .unwrap();
        assert_eq!(sink.depth_reconfigure_count(), 0);
        assert_eq!(bus.read_bytes(rt_va, 4), vec![0, 255, 0, 255]);

        // 4) Switching to D32 (0x0A) increments depth_reconfigure_count to 1.
        let mut pb_d32 = Vec::new();
        push_one(&mut pb_d32, maxwell3d_reg::ZETA_BASE + 2, 0x0A);
        push_one(&mut pb_d32, maxwell3d_reg::DEPTH_TEST_FUNC, 0x207);
        push_one(&mut pb_d32, maxwell3d_reg::DRAW_BEGIN, 4);
        push_one(&mut pb_d32, maxwell3d_reg::VERTEX_BUFFER_FIRST, 0);
        push_one(&mut pb_d32, maxwell3d_reg::VERTEX_BUFFER_COUNT, 3);
        push_one(&mut pb_d32, maxwell3d_reg::DRAW_END, 0);
        bus.write_words(0x0051_0000, &pb_d32);
        exec.submit_gpfifo_with_3d_sink(
            WorkSeq::new(2),
            &[make_gpfifo_entry(0x0051_0000, pb_d32.len())],
            &mut bus,
            &mut sink,
        )
        .unwrap();
        assert_eq!(sink.depth_reconfigure_count(), 1);

        let report = sink.finish().unwrap();
        assert_eq!(report.error_count, 0);
        assert_eq!(report.warning_count, 0);
    }

    #[test]
    fn mrt_precondition_rejects_dim_mismatch_and_aliasing() {
        let mut bus = SparseBus::default();
        let rt0 = Maxwell3dRenderTarget {
            slot: 0,
            address: GpuVAddr::new(0x1000),
            width: 16, // 4 pixels * 4 B/px
            height: 4,
            format: 0xD5,
            layout: Maxwell3dSurfaceLayout::Linear,
            depth: 1,
            range: GpuVAddrRange::new(GpuVAddr::new(0x1000), ByteLen::new(64)).unwrap(),
        };
        let rt1_diff_dims = Maxwell3dRenderTarget {
            slot: 1,
            address: GpuVAddr::new(0x2000),
            width: 32, // 8 pixels * 4 B/px != 4
            height: 4,
            range: GpuVAddrRange::new(GpuVAddr::new(0x2000), ByteLen::new(128)).unwrap(),
            ..rt0
        };
        let mut cmd = sample_draw_snapshot(rt0);
        cmd.render_targets = vec![Some(rt0), Some(rt1_diff_dims)];
        let pre = super::validate_draw_preconditions(&cmd, &bus).unwrap();
        assert_eq!((pre.pixel_width, pre.height), (4, 4));

        let rt1_overlap = Maxwell3dRenderTarget {
            slot: 1,
            address: GpuVAddr::new(0x1020),
            range: GpuVAddrRange::new(GpuVAddr::new(0x1020), ByteLen::new(64)).unwrap(),
            ..rt0
        };
        cmd.render_targets = vec![Some(rt0), Some(rt1_overlap)];
        assert_eq!(
            super::validate_draw_preconditions(&cmd, &bus),
            Err(GpuExecError::InvalidSurface("maxwell3d_mrt_rt_overlap"))
        );

        let rt1_ok = Maxwell3dRenderTarget {
            slot: 1,
            address: GpuVAddr::new(0x2000),
            range: GpuVAddrRange::new(GpuVAddr::new(0x2000), ByteLen::new(64)).unwrap(),
            ..rt0
        };
        cmd.render_targets = vec![Some(rt0), Some(rt1_ok)];
        cmd.depth_state.test_enable = true;
        cmd.zeta = Some(Maxwell3dZetaTarget {
            address: GpuVAddr::new(0x2000), // overlaps RT1
            width: 4,
            height: 4,
            depth: 1,
            format: 0x0A,
            layout: Maxwell3dSurfaceLayout::Linear,
            enabled: true,
            range: GpuVAddrRange::new(GpuVAddr::new(0x2000), ByteLen::new(64)).unwrap(),
        });
        assert_eq!(
            super::validate_draw_preconditions(&cmd, &bus),
            Err(GpuExecError::InvalidSurface("maxwell3d_rt_zeta_overlap"))
        );

        let mut sink = VkMaxwell3dSink::new(VkMaxwell3dSinkConfig::default());
        assert_eq!(
            sink.draw(&cmd, &mut bus),
            Err(GpuExecError::InvalidSurface("maxwell3d_rt_zeta_overlap"))
        );
        assert!(!sink.has_spawned_worker());

        // Boundary: 8 distinct non-overlapping RTs pass precondition validation.
        cmd.depth_state.test_enable = false;
        cmd.zeta = None;
        cmd.render_targets = (0u8..8)
            .map(|slot| {
                let addr = 0x1_0000 + u64::from(slot) * 0x100;
                Some(Maxwell3dRenderTarget {
                    slot,
                    address: GpuVAddr::new(addr),
                    range: GpuVAddrRange::new(GpuVAddr::new(addr), ByteLen::new(64)).unwrap(),
                    ..rt0
                })
            })
            .collect();
        assert!(super::validate_draw_preconditions(&cmd, &bus).is_ok());
    }

    #[test]
    fn rtx_w15_mrt_dual_rt_draw_and_clear() {
        let mut bus = SparseBus::default();
        let mut exec = MaxwellChannelExecutor::new(
            ChannelHandle::from_raw_parts(1, 13).unwrap(),
            GpuExecLimits::default(),
        )
        .unwrap();
        let mut sink = VkMaxwell3dSink::new(VkMaxwell3dSinkConfig {
            validation: true,
            ..VkMaxwell3dSinkConfig::default()
        });

        let rt0_va = 0x0010_0000u64;
        let rt1_va = 0x0011_0000u64;
        let prog_va = 0x0030_0000u64;
        let vb_va = 0x0040_0000u64;
        bus.map_zero(rt0_va, 4 * 4 * 4);
        // Pre-seed RT1 with distinct R/B sentinels so RT1's G+A color mask is proven live on RTX.
        let mut rt1_init = Vec::with_capacity(4 * 4 * 4);
        for _ in 0..16 {
            rt1_init.extend_from_slice(&[0x11, 0x22, 0x77, 0x44]);
        }
        bus.write_bytes(rt1_va, &rt1_init);

        let vs = build_shader_stream(
            MaxwellHeader::synthetic_vertex(&[(0, 0xF)], 0xF, &[]),
            &[enc_ald(0, 0x80, 3), enc_ast(0, 0x70, 3), enc_exit()],
        );
        // Dual color outputs: location 0 (R0..R3) = red, location 1 (R4..R7) = green.
        let fs = build_shader_stream(
            MaxwellHeader::synthetic_fragment(&[], 0xFF, false),
            &[
                enc_mov32i(0, 1.0f32.to_bits()),
                enc_mov32i(1, 0.0f32.to_bits()),
                enc_mov32i(2, 0.0f32.to_bits()),
                enc_mov32i(3, 1.0f32.to_bits()),
                enc_mov32i(4, 0.0f32.to_bits()),
                enc_mov32i(5, 1.0f32.to_bits()),
                enc_mov32i(6, 0.0f32.to_bits()),
                enc_mov32i(7, 1.0f32.to_bits()),
                enc_exit(),
            ],
        );
        bus.write_bytes(prog_va, &vs);
        bus.write_bytes(prog_va + 0x400, &fs);

        let verts: Vec<u8> = [
            -1.0f32, -1.0, 0.5, 1.0, //
            3.0, -1.0, 0.5, 1.0, //
            -1.0, 3.0, 0.5, 1.0, //
        ]
        .iter()
        .flat_map(|v| v.to_le_bytes())
        .collect();
        bus.write_bytes(vb_va, &verts);

        let mut pb = Vec::new();
        push_one(&mut pb, 0x0000, 0xB197);
        // Bind RT0 (slot 0) and RT1 (slot 1).
        push_inc(
            &mut pb,
            maxwell3d_reg::RT_BASE,
            &[0, u32::try_from(rt0_va).unwrap(), 4 * 4, 4, 0xD5, 1 << 12],
        );
        push_inc(
            &mut pb,
            maxwell3d_reg::RT_BASE + maxwell3d_reg::RT_STRIDE,
            &[0, u32::try_from(rt1_va).unwrap(), 4 * 4, 4, 0xD5, 1 << 12],
        );
        // RT_CONTROL: count = 2, map0 = 0, map1 = 1.
        push_one(&mut pb, maxwell3d_reg::RT_CONTROL, 2 | (1 << 7));
        // Per-RT color masks: RT0 = RGBA (0x1111), RT1 = G + A only (0x1010).
        push_one(&mut pb, maxwell3d_reg::COLOR_MASK_COMMON, 0);
        push_one(&mut pb, maxwell3d_reg::COLOR_MASK_BASE, 0x1111);
        push_one(&mut pb, maxwell3d_reg::COLOR_MASK_BASE + 1, 0x1010);
        push_bind_viewport(&mut pb, 4, 4);
        push_programs_and_vb(&mut pb, prog_va, 0, 0x400, vb_va, verts.len(), 16);
        push_one(
            &mut pb,
            maxwell3d_reg::VERTEX_ATTRIB_FORMAT_BASE,
            (7 << 27) | (0x01 << 21),
        );
        push_one(&mut pb, maxwell3d_reg::DRAW_BEGIN, 4);
        push_one(&mut pb, maxwell3d_reg::VERTEX_BUFFER_FIRST, 0);
        push_one(&mut pb, maxwell3d_reg::VERTEX_BUFFER_COUNT, 3);
        push_one(&mut pb, maxwell3d_reg::DRAW_END, 0);

        bus.write_words(0x0050_0000, &pb);
        exec.submit_gpfifo_with_3d_sink(
            WorkSeq::new(1),
            &[make_gpfifo_entry(0x0050_0000, pb.len())],
            &mut bus,
            &mut sink,
        )
        .unwrap();

        let rt0_after_draw = bus.read_bytes(rt0_va, 4 * 4 * 4);
        let rt1_after_draw = bus.read_bytes(rt1_va, 4 * 4 * 4);
        for px in rt0_after_draw.as_chunks::<4>().0 {
            assert_eq!(px, &[255, 0, 0, 255]);
        }
        for px in rt1_after_draw.as_chunks::<4>().0 {
            assert_eq!(px, &[0x11, 255, 0x77, 255]);
        }

        // Scissored CLEAR_SURFACE targeting RT1 (rt_index = 1 -> bits [9:6] = 1 << 6) on left half [0..2, 0..4).
        let mut pb_clear = Vec::new();
        push_one(&mut pb_clear, maxwell3d_reg::SCISSOR_BASE, 1);
        push_one(&mut pb_clear, maxwell3d_reg::SCISSOR_BASE + 1, 2 << 16);
        push_one(&mut pb_clear, maxwell3d_reg::SCISSOR_BASE + 2, 4 << 16);
        push_one(&mut pb_clear, maxwell3d_reg::CLEAR_CONTROL, 1 << 8); // respect scissor
        push_inc(
            &mut pb_clear,
            maxwell3d_reg::CLEAR_COLOR_BASE,
            &[
                0.0f32.to_bits(),
                1.0f32.to_bits(),
                1.0f32.to_bits(),
                1.0f32.to_bits(),
            ],
        );
        push_one(&mut pb_clear, maxwell3d_reg::CLEAR_SURFACE, (1 << 6) | 0x3C);

        bus.write_words(0x0051_0000, &pb_clear);
        exec.submit_gpfifo_with_3d_sink(
            WorkSeq::new(2),
            &[make_gpfifo_entry(0x0051_0000, pb_clear.len())],
            &mut bus,
            &mut sink,
        )
        .unwrap();

        // RT0 must remain untouched; RT1 left half = cyan, right half = [0x11, 255, 0x77, 255].
        let rt0_after_clear = bus.read_bytes(rt0_va, 4 * 4 * 4);
        assert_eq!(rt0_after_clear, rt0_after_draw);
        let rt1_after_clear = bus.read_bytes(rt1_va, 4 * 4 * 4);
        for y in 0..4usize {
            for x in 0..4usize {
                let off = (y * 4 + x) * 4;
                let expected = if x < 2 {
                    [0, 255, 255, 255]
                } else {
                    [0x11, 255, 0x77, 255]
                };
                assert_eq!(&rt1_after_clear[off..off + 4], &expected, "at ({x}, {y})");
            }
        }

        let report = sink.finish().unwrap();
        assert_eq!(report.error_count, 0);
        assert_eq!(report.warning_count, 0);
    }

    #[test]
    fn fetch_maxwell_textures_2d_resolves_explicit_bindless_cbuf_bank() {
        let mut bus = SparseBus::default();
        let (tex_va, hdr_va, smp_va, cb2_va) = (0x8000u64, 0x9000u64, 0xA000u64, 0xB000u64);
        bus.map_zero(tex_va, 64);
        bus.map_zero(hdr_va, 64);
        bus.map_zero(smp_va, 64);
        bus.map_zero(cb2_va, 16);
        bus.write_words(hdr_va, &make_tic_a8b8g8r8(tex_va, 8, 2, false, 32, 1));
        bus.write_words(smp_va, &make_tsc(2, 1, 1, 2));
        // Handle at c[2][4] selects TIC 0, TSC 0.
        bus.write_words(cb2_va + 4, &[0u32]);

        let mut cbufs = [None; 18];
        // Leave c[0] unbound (None) while tex_cb_index == 0 to prove cbuf_binding = Some(2) is used.
        cbufs[2] = Some(Maxwell3dConstBufferBinding {
            address: GpuVAddr::new(cb2_va),
            size: 16,
        });
        let header_pool = Maxwell3dDescriptorPool {
            address: GpuVAddr::new(hdr_va),
            limit: 1,
        };
        let sampler_pool = Maxwell3dDescriptorPool {
            address: GpuVAddr::new(smp_va),
            limit: 1,
        };
        let b0 = texture_2d_descriptor_binding(ShaderStage::Fragment, 0);
        let decoded = fetch_maxwell_textures_2d(
            ShaderStage::Fragment,
            &[Texture2dBinding {
                binding: b0,
                cbuf_binding: Some(2),
                cbuf_byte_offset: 4,
                target: TexTarget::Color2D,
            }],
            &cbufs,
            0,
            false,
            header_pool,
            sampler_pool,
            &mut bus,
        )
        .unwrap();
        assert_eq!(decoded.len(), 1);
        assert_eq!(decoded[0].slot, 0);
        assert_eq!(
            decoded[0].sampler.address_u,
            Maxwell3dAddressMode::ClampToEdge
        );

        // Explicit bindless cbuf_binding pointing to unbound bank 1 or OOB bank 18 fails closed.
        assert_eq!(
            fetch_maxwell_textures_2d(
                ShaderStage::Fragment,
                &[Texture2dBinding {
                    binding: b0,
                    cbuf_binding: Some(1),
                    cbuf_byte_offset: 0,
                    target: TexTarget::Color2D,
                }],
                &cbufs,
                0,
                false,
                header_pool,
                sampler_pool,
                &mut bus,
            ),
            Err(GpuExecError::InvalidSurface("maxwell3d_missing_tex_cbuf"))
        );
        assert_eq!(
            fetch_maxwell_textures_2d(
                ShaderStage::Fragment,
                &[Texture2dBinding {
                    binding: b0,
                    cbuf_binding: Some(18),
                    cbuf_byte_offset: 0,
                    target: TexTarget::Color2D,
                }],
                &cbufs,
                0,
                false,
                header_pool,
                sampler_pool,
                &mut bus,
            ),
            Err(GpuExecError::InvalidSurface(
                "maxwell3d_tex_cb_out_of_range"
            ))
        );
    }

    #[test]
    fn shader_watchdog_reports_and_pipelines_evicted_are_surfaced() {
        let mut sink = VkMaxwell3dSink::new(VkMaxwell3dSinkConfig::default());
        assert_eq!(sink.shader_watchdog_reports(), 0);
        assert_eq!(sink.last_shader_watchdog(), None);
        assert_eq!(sink.pipelines_evicted(), 0);

        let fs = build_shader_stream(
            MaxwellHeader::synthetic_fragment(&[], 0xF, false),
            &[
                enc_mov32i(0, 1.0f32.to_bits()),
                enc_mov32i(1, 0.0f32.to_bits()),
                enc_mov32i(2, 0.0f32.to_bits()),
                enc_mov32i(3, 1.0f32.to_bits()),
                enc_exit(),
            ],
        );
        let cfg = viberden_shader::TranslateConfig {
            watchdog_threshold_ms: 0,
            ..viberden_shader::TranslateConfig::default()
        };
        let _ = sink
            .translate_stage_shader(&fs, &cfg, "maxwell3d_fs_translate_failed")
            .unwrap();
        assert!(sink.shader_watchdog_reports() >= 1);
        let last = sink.last_shader_watchdog().unwrap();
        assert!(
            last.contains("pass=")
                && last.contains("elapsed_ms=")
                && last.contains("ir_nodes=")
                && last.contains("hash="),
            "unexpected watchdog format: {last}"
        );

        sink.pipelines_evicted.store(3, Ordering::Relaxed);
        assert_eq!(sink.pipelines_evicted(), 3);
    }

    #[test]
    fn failed_shader_dump_writes_bin_and_err_txt_on_translate_failure() {
        let dir = std::env::temp_dir().join(format!(
            "viberden-failed-shader-dump-{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        let mut sink = VkMaxwell3dSink::new(VkMaxwell3dSinkConfig::default());
        sink.set_failed_shader_dump_dir(Some(dir.clone()));

        let bad_bytes = [0xDE_u8, 0xAD, 0xBE, 0xEF, 0x01, 0x02, 0x03, 0x04];
        let mut expected_hash: u64 = 0xcbf2_9ce4_8422_2325;
        for &b in &bad_bytes {
            expected_hash ^= u64::from(b);
            expected_hash = expected_hash.wrapping_mul(0x0000_0100_0000_01b3);
        }
        let expected_bin = dir.join(format!("vs_{expected_hash:016x}.bin"));
        let expected_err = dir.join(format!("vs_{expected_hash:016x}.err.txt"));

        let cfg = viberden_shader::TranslateConfig::default();
        let err = sink
            .translate_stage_shader(&bad_bytes, &cfg, "maxwell3d_vs_translate_failed")
            .unwrap_err();
        assert_eq!(
            err,
            GpuExecError::InvalidSurface("maxwell3d_vs_translate_failed")
        );
        assert_eq!(std::fs::read(&expected_bin).unwrap(), bad_bytes);
        let txt = std::fs::read_to_string(&expected_err).unwrap();
        assert!(txt.contains("stage=vs\n"));
        assert!(txt.contains("tag=maxwell3d_vs_translate_failed\n"));
        assert!(txt.contains("error="));

        let fs_err = sink
            .translate_stage_shader(&bad_bytes, &cfg, "maxwell3d_fs_translate_failed")
            .unwrap_err();
        assert_eq!(
            fs_err,
            GpuExecError::InvalidSurface("maxwell3d_fs_translate_failed")
        );
        assert!(dir.join(format!("fs_{expected_hash:016x}.bin")).is_file());
        assert_eq!(sink.failed_shader_dump_errors(), 0);
        assert_eq!(sink.last_failed_shader_dump_error(), None);
        let _ = std::fs::remove_dir_all(&dir);

        // 1) Dump path is an existing regular file -> `create_dir_all` fails and reports error.
        let file_blocker = std::env::temp_dir().join(format!(
            "viberden-failed-shader-blocker-{}.txt",
            std::process::id()
        ));
        std::fs::write(&file_blocker, b"not-a-dir").unwrap();
        sink.set_failed_shader_dump_dir(Some(file_blocker.clone()));
        let _ = sink
            .translate_stage_shader(&bad_bytes, &cfg, "maxwell3d_vs_translate_failed")
            .unwrap_err();
        assert_eq!(sink.failed_shader_dump_errors(), 1);
        assert!(
            sink.last_failed_shader_dump_error()
                .is_some_and(|e| e.contains("failed-shader dump dir"))
        );
        assert!(
            sink.last_vk_error()
                .is_some_and(|e| e.contains("failed shader dump I/O error:"))
        );
        let _ = std::fs::remove_file(&file_blocker);

        // 2) `<stem>.bin` is an existing directory -> `.bin` write fails and reports error.
        let bin_dir = std::env::temp_dir().join(format!(
            "viberden-failed-shader-binerr-{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&bin_dir);
        std::fs::create_dir_all(bin_dir.join(format!("vs_{expected_hash:016x}.bin"))).unwrap();
        sink.set_failed_shader_dump_dir(Some(bin_dir.clone()));
        let _ = sink
            .translate_stage_shader(&bad_bytes, &cfg, "maxwell3d_vs_translate_failed")
            .unwrap_err();
        assert_eq!(sink.failed_shader_dump_errors(), 2);
        assert!(
            sink.last_failed_shader_dump_error()
                .is_some_and(|e| e.contains("failed shader binary"))
        );
        let _ = std::fs::remove_dir_all(&bin_dir);

        // 3) `<stem>.err.txt` is an existing directory -> `.err.txt` write fails and reports error.
        let err_dir = std::env::temp_dir().join(format!(
            "viberden-failed-shader-txterr-{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&err_dir);
        std::fs::create_dir_all(err_dir.join(format!("vs_{expected_hash:016x}.err.txt"))).unwrap();
        sink.set_failed_shader_dump_dir(Some(err_dir.clone()));
        let _ = sink
            .translate_stage_shader(&bad_bytes, &cfg, "maxwell3d_vs_translate_failed")
            .unwrap_err();
        assert_eq!(sink.failed_shader_dump_errors(), 3);
        assert!(
            sink.last_failed_shader_dump_error()
                .is_some_and(|e| e.contains("failed shader error report"))
        );
        let _ = std::fs::remove_dir_all(&err_dir);
    }

    #[test]
    fn fetch_stage_cbufs_zero_pads_dynamic_indexed_cbuf() {
        let mut bus = SparseBus::default();
        let cb_va = 0x4000u64;
        bus.map_zero(cb_va, 0x5000);
        bus.write_words(cb_va, &[0x1234_5678]);
        bus.write_words(cb_va + 0x3FFC, &[0xDEAD_BEEF]);
        let binding = [CbufBinding {
            binding: 2,
            descriptor_binding: 514,
            max_byte_offset: 0x3FF0,
        }];
        let mut cbufs = [None; 18];
        // Smaller than min_bytes (0x4000): zero-padded to 0x4000.
        cbufs[2] = Some(Maxwell3dConstBufferBinding {
            address: GpuVAddr::new(cb_va),
            size: 4,
        });
        let mut dyn_cbufs = Vec::new();
        fetch_stage_cbufs(
            ShaderStage::Fragment,
            &binding,
            1u32 << 2,
            &cbufs,
            &mut bus,
            &mut dyn_cbufs,
        )
        .unwrap();
        assert_eq!(dyn_cbufs.len(), 1);
        assert_eq!(dyn_cbufs[0].2.len(), 0x4000);
        assert_eq!(&dyn_cbufs[0].2[0..4], &0x1234_5678u32.to_le_bytes());
        assert!(dyn_cbufs[0].2[4..].iter().all(|&b| b == 0));

        // Exact boundary (bound.size == min_bytes == 0x4000): succeeds and reads full range.
        cbufs[2] = Some(Maxwell3dConstBufferBinding {
            address: GpuVAddr::new(cb_va),
            size: 0x4000,
        });
        dyn_cbufs.clear();
        fetch_stage_cbufs(
            ShaderStage::Fragment,
            &binding,
            1u32 << 2,
            &cbufs,
            &mut bus,
            &mut dyn_cbufs,
        )
        .unwrap();
        assert_eq!(dyn_cbufs[0].2.len(), 0x4000);
        assert_eq!(
            &dyn_cbufs[0].2[0x3FFC..0x4000],
            &0xDEAD_BEEFu32.to_le_bytes()
        );

        // Dynamic cbufs > min_bytes read bound.size.min(65536) without aborting.
        for oversized in [0x4001u32, 0x5000u32] {
            cbufs[2] = Some(Maxwell3dConstBufferBinding {
                address: GpuVAddr::new(cb_va),
                size: oversized,
            });
            dyn_cbufs.clear();
            fetch_stage_cbufs(
                ShaderStage::Fragment,
                &binding,
                1u32 << 2,
                &cbufs,
                &mut bus,
                &mut dyn_cbufs,
            )
            .unwrap();
            assert_eq!(dyn_cbufs[0].2.len(), usize::try_from(oversized).unwrap());
        }
    }

    #[test]
    fn blend_factor_mapping_covers_constant_and_saturate_encodings() {
        for (d3d, gl, expected) in [
            (0x0B, 0x4308, BlendFactor::SrcAlphaSaturate),
            (0x0C, 0xC003, BlendFactor::ConstantAlpha),
            (0x0D, 0xC004, BlendFactor::OneMinusConstantAlpha),
            (0x0E, 0xC001, BlendFactor::ConstantColor),
            (0x0F, 0xC002, BlendFactor::OneMinusConstantColor),
            (0x10, 0xC900, BlendFactor::Src1Color),
            (0x11, 0xC901, BlendFactor::OneMinusSrc1Color),
            (0x12, 0xC902, BlendFactor::Src1Alpha),
            (0x13, 0xC903, BlendFactor::OneMinusSrc1Alpha),
        ] {
            assert_eq!(map_maxwell_blend_factor(d3d), Ok(expected));
            assert_eq!(map_maxwell_blend_factor(gl), Ok(expected));
        }
        // Unknown codes remain fail-closed.
        for bad in [0x00, 0x14, 0xC904, 0xFFFF] {
            assert_eq!(
                map_maxwell_blend_factor(bad),
                Err(GpuExecError::UnsupportedOp {
                    op: "maxwell3d_blend_factor"
                })
            );
        }
    }

    #[test]
    fn rtx_w17_blend_constants_src_alpha_saturate_and_separate_alpha() {
        let mut bus = SparseBus::default();
        let mut exec = MaxwellChannelExecutor::new(
            ChannelHandle::from_raw_parts(1, 14).unwrap(),
            GpuExecLimits::default(),
        )
        .unwrap();
        let mut sink = VkMaxwell3dSink::new(VkMaxwell3dSinkConfig {
            validation: true,
            ..VkMaxwell3dSinkConfig::default()
        });

        let rt_va = 0x0010_0000u64;
        let prog_va = 0x0030_0000u64;
        let vb_va = 0x0040_0000u64;
        // Pre-seed RT0 (4x4 RGBA8) with dst = [0x40, 0x80, 0x20, 0xC0] (~[0.25, 0.5, 0.125, 0.75]).
        let mut rt_init = Vec::with_capacity(4 * 4 * 4);
        for _ in 0..16 {
            rt_init.extend_from_slice(&[0x40, 0x80, 0x20, 0xC0]);
        }
        bus.write_bytes(rt_va, &rt_init);

        let vs = build_shader_stream(
            MaxwellHeader::synthetic_vertex(&[(0, 0xF)], 0xF, &[]),
            &[enc_ald(0, 0x80, 3), enc_ast(0, 0x70, 3), enc_exit()],
        );
        // src = [1.0, 0.5, 0.0, 0.5]
        let fs = build_shader_stream(
            MaxwellHeader::synthetic_fragment(&[], 0xF, false),
            &[
                enc_mov32i(0, 1.0f32.to_bits()),
                enc_mov32i(1, 0.5f32.to_bits()),
                enc_mov32i(2, 0.0f32.to_bits()),
                enc_mov32i(3, 0.5f32.to_bits()),
                enc_exit(),
            ],
        );
        bus.write_bytes(prog_va, &vs);
        bus.write_bytes(prog_va + 0x400, &fs);
        let verts: Vec<u8> = [
            -1.0f32, -1.0, 0.5, 1.0, //
            3.0, -1.0, 0.5, 1.0, //
            -1.0, 3.0, 0.5, 1.0, //
        ]
        .iter()
        .flat_map(|v| v.to_le_bytes())
        .collect();
        bus.write_bytes(vb_va, &verts);

        // Pass 1: ConstantColor (0xC001) + Zero for RGB, OneMinusConstantAlpha (0xC004) + One (ReverseSubtract) for Alpha,
        // WITHOUT writing BLEND_PER_TARGET[0].separate_alpha (proves boot default separate_alpha = 1 works!).
        // blend_color = [0.5, 0.5, 1.0, 0.25]:
        //   R = 1.0 * 0.5 = 0.5 (~128)
        //   G = 0.5 * 0.5 = 0.25 (~64)
        //   B = 0.0 * 1.0 = 0.0 (0)
        //   A = dst_a * 1.0 - src_a * (1 - 0.25) = (192/255) - 0.5 * 0.75 = 0.75294 - 0.375 = 0.37794 (~96)
        let mut pb = Vec::new();
        push_one(&mut pb, 0x0000, 0xB197);
        push_bind_rt0(&mut pb, rt_va, 4 * 4, 4, 0xD5, 1 << 12);
        push_bind_viewport(&mut pb, 4, 4);
        push_programs_and_vb(&mut pb, prog_va, 0, 0x400, vb_va, verts.len(), 16);
        push_one(&mut pb, maxwell3d_reg::COLOR_MASK_BASE, 0x1111);
        push_one(
            &mut pb,
            maxwell3d_reg::VERTEX_ATTRIB_FORMAT_BASE,
            (7 << 27) | (0x01 << 21),
        );
        push_inc(
            &mut pb,
            maxwell3d_reg::BLEND_COLOR_BASE,
            &[
                0.5f32.to_bits(),
                0.5f32.to_bits(),
                1.0f32.to_bits(),
                0.25f32.to_bits(),
            ],
        );
        push_one(&mut pb, maxwell3d_reg::BLEND_PER_TARGET_ENABLED, 1);
        push_one(&mut pb, maxwell3d_reg::BLEND_ENABLE_BASE, 1);
        // Write BLEND_PER_TARGET[0] offsets +1..=+6 (deliberately skipping +0 separate_alpha).
        push_inc(
            &mut pb,
            maxwell3d_reg::BLEND_PER_TARGET_BASE + 1,
            &[
                0x8006, // Add_GL (color_op)
                0xC001, // ConstantColor_GL (color_source)
                0x4000, // Zero_GL (color_dest)
                0x800B, // ReverseSubtract_GL (alpha_op)
                0xC004, // OneMinusConstantAlpha_GL (alpha_source)
                0x4001, // One_GL (alpha_dest)
            ],
        );
        push_one(&mut pb, maxwell3d_reg::DRAW_BEGIN, 4);
        push_one(&mut pb, maxwell3d_reg::VERTEX_BUFFER_FIRST, 0);
        push_one(&mut pb, maxwell3d_reg::VERTEX_BUFFER_COUNT, 3);
        push_one(&mut pb, maxwell3d_reg::DRAW_END, 0);

        bus.write_words(0x0050_0000, &pb);
        exec.submit_gpfifo_with_3d_sink(
            WorkSeq::new(1),
            &[make_gpfifo_entry(0x0050_0000, pb.len())],
            &mut bus,
            &mut sink,
        )
        .unwrap();

        let px = bus.read_bytes(rt_va, 4);
        assert!(px[0].abs_diff(128) <= 1, "R={}", px[0]);
        assert!(px[1].abs_diff(64) <= 1, "G={}", px[1]);
        assert_eq!(px[2], 0, "B={}", px[2]);
        assert!(px[3].abs_diff(96) <= 1, "A={}", px[3]);

        // Pass 2: SrcAlphaSaturate (0x4308): f = min(src_a=0.5, 1 - dst_a=(1 - 96/255)=0.6235) = 0.5 -> R = 1.0 * 0.5 = 0.5 (~128).
        let mut pb2 = Vec::new();
        push_inc(
            &mut pb2,
            maxwell3d_reg::BLEND_PER_TARGET_BASE + 1,
            &[0x8006, 0x4308, 0x4000, 0x8006, 0x4001, 0x4000],
        );
        push_one(&mut pb2, maxwell3d_reg::DRAW_BEGIN, 4);
        push_one(&mut pb2, maxwell3d_reg::VERTEX_BUFFER_FIRST, 0);
        push_one(&mut pb2, maxwell3d_reg::VERTEX_BUFFER_COUNT, 3);
        push_one(&mut pb2, maxwell3d_reg::DRAW_END, 0);
        bus.write_words(0x0051_0000, &pb2);
        exec.submit_gpfifo_with_3d_sink(
            WorkSeq::new(2),
            &[make_gpfifo_entry(0x0051_0000, pb2.len())],
            &mut bus,
            &mut sink,
        )
        .unwrap();
        let px2 = bus.read_bytes(rt_va, 4);
        assert!(px2[0].abs_diff(128) <= 1, "Pass2 R={}", px2[0]);
        assert!(px2[3].abs_diff(128) <= 1, "Pass2 A={}", px2[3]);

        let report = sink.finish().unwrap();
        assert_eq!(report.error_count, 0);
        assert_eq!(report.warning_count, 0);
    }

    fn enc_ldc_reg(dest: u8, src_reg: u8, binding: u8, byte_off: u16, size_code: u8) -> u64 {
        (0xEF90u64 << 48)
            | (u64::from(size_code) << 48)
            | (u64::from(binding & 0x1F) << 36)
            | (u64::from(byte_off) << 20)
            | (7u64 << 16)
            | (u64::from(src_reg) << 8)
            | u64::from(dest)
    }

    struct LdcBoundsHarness {
        bus: SparseBus,
        exec: MaxwellChannelExecutor,
        sink: VkMaxwell3dSink,
        rt_va: u64,
        cb_va: u64,
        rt_sentinel: u32,
    }

    impl LdcBoundsHarness {
        fn run_case(
            &mut self,
            seq: u64,
            fs_insns: &[u64],
            bound_cb_size: u32,
        ) -> Result<[u32; 4], GpuExecError> {
            let prog_va = 0x0030_0000u64;
            let vb_va = 0x0040_0000u64;
            let pb_va = 0x0050_0000u64.saturating_add(seq.saturating_mul(0x1000));
            let fs_off = 0x400u64.saturating_add(seq.saturating_mul(0x400));

            let rt_init: Vec<u8> = [self.rt_sentinel; 4 * 4 * 4]
                .iter()
                .flat_map(|w| w.to_le_bytes())
                .collect();
            self.bus.write_bytes(self.rt_va, &rt_init);

            let fs =
                build_shader_stream(MaxwellHeader::synthetic_fragment(&[], 0xF, false), fs_insns);
            self.bus.write_bytes(prog_va.saturating_add(fs_off), &fs);

            let mut pb = Vec::new();
            push_one(&mut pb, 0x0000, 0xB197);
            push_bind_rt0(&mut pb, self.rt_va, 4 * 16, 4, 0xC2, 1 << 12);
            push_bind_viewport(&mut pb, 4, 4);
            push_programs_and_vb(
                &mut pb,
                prog_va,
                0,
                u32::try_from(fs_off).unwrap(),
                vb_va,
                3 * 16,
                16,
            );
            push_one(&mut pb, maxwell3d_reg::COLOR_MASK_BASE, 0x1111);
            push_one(
                &mut pb,
                maxwell3d_reg::VERTEX_ATTRIB_FORMAT_BASE,
                (7 << 27) | (0x01 << 21),
            );
            push_one(&mut pb, maxwell3d_reg::CONST_BUFFER_SIZE, bound_cb_size);
            push_one(
                &mut pb,
                maxwell3d_reg::CONST_BUFFER_ADDRESS_HIGH,
                va_hi(self.cb_va),
            );
            push_one(
                &mut pb,
                maxwell3d_reg::CONST_BUFFER_ADDRESS_LOW,
                va_lo(self.cb_va),
            );
            let frag_bg = maxwell3d_reg::BIND_GROUPS_BASE + 4 * maxwell3d_reg::BIND_GROUP_STRIDE;
            push_one(&mut pb, frag_bg + maxwell3d_reg::BIND_GROUP_CB_OFFSET, 1);
            push_one(&mut pb, maxwell3d_reg::DRAW_BEGIN, 4);
            push_one(&mut pb, maxwell3d_reg::VERTEX_BUFFER_FIRST, 0);
            push_one(&mut pb, maxwell3d_reg::VERTEX_BUFFER_COUNT, 3);
            push_one(&mut pb, maxwell3d_reg::DRAW_END, 0);

            self.bus.write_words(pb_va, &pb);
            self.exec.submit_gpfifo_with_3d_sink(
                WorkSeq::new(seq),
                &[make_gpfifo_entry(pb_va, pb.len())],
                &mut self.bus,
                &mut self.sink,
            )?;
            let raw = self.bus.read_bytes(self.rt_va, 16);
            Ok([
                u32::from_le_bytes(raw[0..4].try_into().unwrap()),
                u32::from_le_bytes(raw[4..8].try_into().unwrap()),
                u32::from_le_bytes(raw[8..12].try_into().unwrap()),
                u32::from_le_bytes(raw[12..16].try_into().unwrap()),
            ])
        }
    }

    #[test]
    fn rtx_w17_delta_dynamic_ldc_bounds_and_oob_zero() {
        let mut bus = SparseBus::default();
        let cb_va = 0x0020_0000u64;
        let prog_va = 0x0030_0000u64;
        let vb_va = 0x0040_0000u64;
        let val_low = 0x1010_2020u32;
        let val_3ff0 = 0xAAAA_3FF0u32;
        let val_straddle = 0xBBBB_3FFCu32;
        let val_page4 = 0xCCCC_4000u32;

        bus.map_zero(cb_va, 0x5000);
        bus.write_words(cb_va.saturating_add(0x0010), &[val_low]);
        bus.write_words(cb_va.saturating_add(0x3FF0), &[val_3ff0]);
        bus.write_words(cb_va.saturating_add(0x3FFC), &[val_straddle]);
        bus.write_words(cb_va.saturating_add(0x4000), &[val_page4]);

        let vs = build_shader_stream(
            MaxwellHeader::synthetic_vertex(&[(0, 0xF)], 0xF, &[]),
            &[enc_ald(0, 0x80, 3), enc_ast(0, 0x70, 3), enc_exit()],
        );
        bus.write_bytes(prog_va, &vs);
        let verts: Vec<u8> = [
            -1.0f32, -1.0, 0.5, 1.0, //
            3.0, -1.0, 0.5, 1.0, //
            -1.0, 3.0, 0.5, 1.0, //
        ]
        .iter()
        .flat_map(|v| v.to_le_bytes())
        .collect();
        bus.write_bytes(vb_va, &verts);

        let mut h = LdcBoundsHarness {
            bus,
            exec: MaxwellChannelExecutor::new(
                ChannelHandle::from_raw_parts(1, 15).unwrap(),
                GpuExecLimits::default(),
            )
            .unwrap(),
            sink: VkMaxwell3dSink::new(VkMaxwell3dSinkConfig {
                policies: PolicySet::resolve(&[], None).effective,
                validation: true,
                device_name_filter: None,
                ..VkMaxwell3dSinkConfig::default()
            }),
            rt_va: 0x0010_0000,
            cb_va,
            rt_sentinel: 0x1122_3344,
        };
        // Case 1: bound.size = 0x5000, dynamic LDC.B32 at 0x4000 -> succeeds (reads bound.size.min(65536)).
        let c1_fs = [
            enc_mov32i(4, 0x4000),
            enc_ldc_reg(0, 4, 0, 0, 4),
            enc_mov32i(1, 0),
            enc_mov32i(2, 0),
            enc_mov32i(3, 1),
            enc_exit(),
        ];
        assert!(h.run_case(1, &c1_fs, 0x5000).is_ok());

        // Case 2: bound.size = 0x5000, dynamic LDC.B64 at 0x3FFC -> succeeds.
        let c2_fs = [
            enc_mov32i(4, 0x3FFC),
            enc_ldc_reg(0, 4, 0, 0, 5),
            enc_mov32i(2, 0),
            enc_mov32i(3, 1),
            enc_exit(),
        ];
        assert!(h.run_case(2, &c2_fs, 0x5000).is_ok());

        // Case 3: bound.size = 0x5000, static c[0][0x10] + dynamic LDC.B32 -> succeeds.
        let c3_fs = [
            enc_ldc_reg(0, 255, 0, 0x0010, 4),
            enc_mov32i(4, 0x3FF0),
            enc_ldc_reg(1, 4, 0, 0, 4),
            enc_mov32i(2, 0),
            enc_mov32i(3, 1),
            enc_exit(),
        ];
        assert!(h.run_case(3, &c3_fs, 0x5000).is_ok());

        // Case 4: bound.size = 0x4000, dynamic LDC.B32 at 0x3FF0 (hit) and 0x4000 (OOB -> 0).
        let c4_fs = [
            enc_mov32i(4, 0x3FF0),
            enc_ldc_reg(0, 4, 0, 0, 4),
            enc_mov32i(5, 0x4000),
            enc_ldc_reg(1, 5, 0, 0, 4),
            enc_mov32i(2, 0),
            enc_mov32i(3, 1),
            enc_exit(),
        ];
        assert_eq!(h.run_case(4, &c4_fs, 0x4000).unwrap(), [val_3ff0, 0, 0, 1]);

        // Case 5: bound.size = 0x4000, dynamic LDC.B64 straddling 0x3FFC / 0x4000 -> (val_straddle, 0).
        let c5_fs = [
            enc_mov32i(4, 0x3FFC),
            enc_ldc_reg(0, 4, 0, 0, 5),
            enc_mov32i(2, 0),
            enc_mov32i(3, 1),
            enc_exit(),
        ];
        assert_eq!(
            h.run_case(5, &c5_fs, 0x4000).unwrap(),
            [val_straddle, 0, 0, 1]
        );

        // Case 6: bound.size = 0x4010, static c[0][0x4000] + dynamic LDC.B32 at 0x3FF0, 0x4000, OOB 0x4010.
        let c6_fs = [
            enc_ldc_reg(3, 255, 0, 0x4000, 4),
            enc_mov32i(4, 0x3FF0),
            enc_ldc_reg(0, 4, 0, 0, 4),
            enc_mov32i(5, 0x4000),
            enc_ldc_reg(1, 5, 0, 0, 4),
            enc_mov32i(6, 0x4010),
            enc_ldc_reg(2, 6, 0, 0, 4),
            enc_exit(),
        ];
        assert_eq!(
            h.run_case(6, &c6_fs, 0x4010).unwrap(),
            [val_3ff0, val_page4, 0, val_page4]
        );

        // Case 7: bound.size = 0x5000, static c[0][0x4000] + dynamic LDC.B32 -> succeeds.
        assert!(h.run_case(7, &c6_fs, 0x5000).is_ok());

        let report = h.sink.finish().unwrap();
        assert_eq!(report.error_count, 0);
        assert_eq!(report.warning_count, 0);
    }

    fn assert_w18_point_coord_corners(fb: &[u8], w: u32, expect_tl_g: u8, expect_br_g: u8) {
        let tl_off = (4u32.saturating_mul(w).saturating_add(4).saturating_mul(4)) as usize;
        let br_off = (11u32.saturating_mul(w).saturating_add(11).saturating_mul(4)) as usize;
        assert!(fb[tl_off].abs_diff(16) <= 1, "tl.r={}", fb[tl_off]);
        assert!(
            fb[tl_off.saturating_add(1)].abs_diff(expect_tl_g) <= 1,
            "tl.g={} expected={expect_tl_g}",
            fb[tl_off.saturating_add(1)]
        );
        assert!(fb[br_off].abs_diff(239) <= 1, "br.r={}", fb[br_off]);
        assert!(
            fb[br_off.saturating_add(1)].abs_diff(expect_br_g) <= 1,
            "br.g={} expected={expect_br_g}",
            fb[br_off.saturating_add(1)]
        );
    }

    fn run_w18_point_bottom_and_bad_size_checks(
        exec: &mut MaxwellChannelExecutor,
        bus: &mut SparseBus,
        sink: &mut VkMaxwell3dSink,
        rt_va: u32,
        cmd_va: u64,
        dims: (u32, u32, u32),
    ) {
        let (w, h, pitch) = dims;
        let fb_len = pitch.saturating_mul(h) as usize;
        bus.write_bytes(u64::from(rt_va), &vec![0u8; fb_len]);
        let mut bottom_pb = Vec::new();
        push_one(&mut bottom_pb, maxwell3d_reg::POINT_SPRITE, 0);
        push_one(&mut bottom_pb, maxwell3d_reg::POINT_SIZE, 8.0_f32.to_bits());
        push_one(&mut bottom_pb, maxwell3d_reg::DRAW_BEGIN, 0);
        push_one(&mut bottom_pb, maxwell3d_reg::VERTEX_BUFFER_FIRST, 0);
        push_one(&mut bottom_pb, maxwell3d_reg::VERTEX_BUFFER_COUNT, 1);
        push_one(&mut bottom_pb, maxwell3d_reg::DRAW_END, 0);
        let bottom_va = cmd_va.saturating_add(0x3000);
        bus.write_words(bottom_va, &bottom_pb);
        exec.submit_gpfifo_with_3d_sink(
            WorkSeq::new(4),
            &[make_gpfifo_entry(bottom_va, bottom_pb.len())],
            bus,
            sink,
        )
        .unwrap();
        let fb_bottom = bus.read_bytes(u64::from(rt_va), fb_len);
        assert_w18_point_coord_corners(&fb_bottom, w, 239, 16);

        let mut bad_pb = Vec::new();
        push_one(&mut bad_pb, maxwell3d_reg::POINT_SIZE, 0.0_f32.to_bits());
        push_one(&mut bad_pb, maxwell3d_reg::DRAW_BEGIN, 0);
        push_one(&mut bad_pb, maxwell3d_reg::VERTEX_BUFFER_FIRST, 0);
        push_one(&mut bad_pb, maxwell3d_reg::VERTEX_BUFFER_COUNT, 1);
        push_one(&mut bad_pb, maxwell3d_reg::DRAW_END, 0);
        let bad_va = cmd_va.saturating_add(0x4000);
        bus.write_words(bad_va, &bad_pb);
        assert!(
            exec.submit_gpfifo_with_3d_sink(
                WorkSeq::new(5),
                &[make_gpfifo_entry(bad_va, bad_pb.len())],
                bus,
                sink,
            )
            .is_ok()
        );
    }

    #[test]
    fn rtx_w18_fixed_point_size_3_4_8_and_point_coord() {
        let mut bus = SparseBus::default();
        let (prog_va, vb_va, rt_va, cmd_va) = (
            0x0010_0000u32,
            0x0020_0000u32,
            0x0030_0000u32,
            0x0050_0000u64,
        );
        let (w, h) = (16u32, 16u32);
        let pitch = w * 4;
        bus.map_zero(u64::from(rt_va), (pitch * h) as usize);

        let vs = build_shader_stream(
            MaxwellHeader::synthetic_vertex(&[(0, 0xF)], 0xF, &[]),
            &[enc_ald(0, 0x80, 3), enc_ast(0, 0x70, 3), enc_exit()],
        );
        let fs_hdr = MaxwellHeader::synthetic_fragment(&[], 0x0000_000F, false);
        let ipa_s = (0xE000u64 << 48) | (0xB8u64 << 30) | PRED_PT | (255u64 << 8);
        let ipa_t = (0xE000u64 << 48) | (0xB9u64 << 30) | PRED_PT | (255u64 << 8) | 1;
        let fs = build_shader_stream(
            fs_hdr,
            &[
                ipa_s,
                ipa_t,
                enc_mov32i(2, 0.0_f32.to_bits()),
                enc_mov32i(3, 1.0_f32.to_bits()),
                enc_exit(),
            ],
        );
        bus.write_bytes(u64::from(prog_va), &vs);
        bus.write_bytes(u64::from(prog_va) + 0x1000, &fs);

        let vb: Vec<u8> = [0.0f32, 0.0, 0.0, 1.0]
            .iter()
            .flat_map(|f| f.to_le_bytes())
            .collect();
        bus.write_bytes(u64::from(vb_va), &vb);

        let mut exec = MaxwellChannelExecutor::new(
            ChannelHandle::from_raw_parts(1, 15).unwrap(),
            GpuExecLimits::default(),
        )
        .unwrap();
        let mut sink = VkMaxwell3dSink::new(VkMaxwell3dSinkConfig {
            validation: true,
            ..VkMaxwell3dSinkConfig::default()
        });

        for (seq, (pt_size, expected_count)) in [(3.0f32, 9usize), (4.0, 16), (8.0, 64)]
            .into_iter()
            .enumerate()
        {
            let mut pb = Vec::new();
            push_one(&mut pb, 0x0000, 0xB197);
            push_one(&mut pb, maxwell3d_reg::COLOR_MASK_BASE, 0x1111);
            push_one(&mut pb, maxwell3d_reg::RT_CONTROL, 1);
            push_inc(
                &mut pb,
                maxwell3d_reg::RT_BASE,
                &[0, rt_va, pitch, h, 0xD5, 1 << 12, 1, 0, 0],
            );
            push_inc(&mut pb, maxwell3d_reg::CLEAR_COLOR_BASE, &[0, 0, 0, 0]);
            push_one(&mut pb, maxwell3d_reg::CLEAR_SURFACE, 0x3C);
            push_inc(
                &mut pb,
                maxwell3d_reg::VIEWPORT_TRANSFORM_BASE,
                &[
                    8.0_f32.to_bits(),
                    8.0_f32.to_bits(),
                    0.5_f32.to_bits(),
                    8.0_f32.to_bits(),
                    8.0_f32.to_bits(),
                    0.5_f32.to_bits(),
                ],
            );
            push_inc(
                &mut pb,
                maxwell3d_reg::VIEWPORT_BASE,
                &[w << 16, h << 16, 0.0_f32.to_bits(), 1.0_f32.to_bits()],
            );
            push_inc(&mut pb, maxwell3d_reg::SCISSOR_BASE, &[1, w << 16, h << 16]);
            push_inc(&mut pb, maxwell3d_reg::PROGRAM_REGION_BASE, &[0, prog_va]);
            push_inc(&mut pb, maxwell3d_reg::PIPELINES_BASE + 0x10, &[1, 0]);
            push_inc(&mut pb, maxwell3d_reg::PIPELINES_BASE + 0x50, &[1, 0x1000]);
            push_inc(
                &mut pb,
                maxwell3d_reg::VERTEX_STREAMS_BASE,
                &[(1 << 12) | 16, 0, vb_va],
            );
            push_inc(
                &mut pb,
                maxwell3d_reg::VERTEX_STREAM_LIMITS_BASE,
                &[0, vb_va + 15],
            );
            push_one(
                &mut pb,
                maxwell3d_reg::VERTEX_ATTRIB_FORMAT_BASE,
                (7 << 27) | (0x01 << 21),
            );
            push_one(&mut pb, maxwell3d_reg::POINT_SIZE_ATTRIBUTE, 0x1B1);
            push_one(&mut pb, maxwell3d_reg::POINT_SPRITE, 1 << 2);
            push_one(&mut pb, maxwell3d_reg::POINT_SIZE, pt_size.to_bits());
            push_one(&mut pb, maxwell3d_reg::DRAW_BEGIN, 0);
            push_one(&mut pb, maxwell3d_reg::VERTEX_BUFFER_FIRST, 0);
            push_one(&mut pb, maxwell3d_reg::VERTEX_BUFFER_COUNT, 1);
            push_one(&mut pb, maxwell3d_reg::DRAW_END, 0);

            let pb_va = cmd_va + (seq as u64) * 0x1000;
            bus.write_words(pb_va, &pb);
            exec.submit_gpfifo_with_3d_sink(
                WorkSeq::new((seq as u64) + 1),
                &[make_gpfifo_entry(pb_va, pb.len())],
                &mut bus,
                &mut sink,
            )
            .unwrap();

            let fb = bus.read_bytes(u64::from(rt_va), (pitch * h) as usize);
            let drawn = fb
                .as_chunks::<4>()
                .0
                .iter()
                .filter(|px| px[3] == 255)
                .count();
            assert_eq!(drawn, expected_count, "point size {pt_size}");
            if expected_count == 64 {
                assert_w18_point_coord_corners(&fb, w, 16, 239);
            }
        }

        run_w18_point_bottom_and_bad_size_checks(
            &mut exec,
            &mut bus,
            &mut sink,
            rt_va,
            cmd_va,
            (w, h, pitch),
        );

        let report = sink.finish().unwrap();
        assert_eq!(report.error_count, 0);
        assert_eq!(report.warning_count, 0);
    }

    #[test]
    fn resolve_fixed_point_size_bits_covers_topology_and_program_override() {
        let rt = Maxwell3dRenderTarget {
            slot: 0,
            address: GpuVAddr::new(0x1000),
            width: 16,
            height: 4,
            depth: 1,
            format: 0xD5,
            layout: Maxwell3dSurfaceLayout::Linear,
            range: GpuVAddrRange::new(GpuVAddr::new(0x1000), ByteLen::new(64)).unwrap(),
        };
        let mut cmd = sample_draw_snapshot(rt);
        cmd.point_size_bits = 4.0_f32.to_bits();
        cmd.point_size_program_enable = false;
        assert_eq!(
            super::resolve_fixed_point_size_bits(Maxwell3dTopology::TriangleList, &cmd, &[]),
            None
        );
        assert_eq!(
            super::resolve_fixed_point_size_bits(
                Maxwell3dTopology::PointList,
                &cmd,
                &[viberden_shader::AttrId::PointSize]
            ),
            Some(4.0_f32.to_bits())
        );
        cmd.point_size_program_enable = true;
        assert_eq!(
            super::resolve_fixed_point_size_bits(
                Maxwell3dTopology::PointList,
                &cmd,
                &[viberden_shader::AttrId::PointSize]
            ),
            None
        );
        assert_eq!(
            super::resolve_fixed_point_size_bits(Maxwell3dTopology::PointList, &cmd, &[]),
            Some(4.0_f32.to_bits())
        );
    }

    fn build_w18_depth_bounds_setup_pb(
        prog_va: u32,
        vb_va: u32,
        rt_va: u32,
        z_va: u32,
        w: u32,
        h: u32,
    ) -> Vec<u32> {
        let mut pb = Vec::new();
        push_one(&mut pb, 0x0000, 0xB197);
        push_one(&mut pb, maxwell3d_reg::COLOR_MASK_BASE, 0x1111);
        push_one(&mut pb, maxwell3d_reg::RT_CONTROL, 1);
        push_inc(
            &mut pb,
            maxwell3d_reg::RT_BASE,
            &[0, rt_va, w.saturating_mul(4), h, 0xD5, 1 << 12, 1, 0, 0],
        );
        push_inc(
            &mut pb,
            maxwell3d_reg::ZETA_BASE,
            &[0, z_va, 0x0A, 1 << 12, 0],
        );
        push_inc(&mut pb, maxwell3d_reg::ZETA_SIZE_BASE, &[w, h, 1]);
        push_one(&mut pb, maxwell3d_reg::ZETA_ENABLE, 1);
        push_inc(
            &mut pb,
            maxwell3d_reg::CLEAR_COLOR_BASE,
            &[0, 0, 1.0_f32.to_bits(), 1.0_f32.to_bits()],
        );
        push_one(&mut pb, maxwell3d_reg::CLEAR_DEPTH, 0.5_f32.to_bits());
        push_one(&mut pb, maxwell3d_reg::CLEAR_SURFACE, 0x3D);
        push_inc(
            &mut pb,
            maxwell3d_reg::VIEWPORT_TRANSFORM_BASE,
            &[
                2.0_f32.to_bits(),
                2.0_f32.to_bits(),
                0.5_f32.to_bits(),
                2.0_f32.to_bits(),
                2.0_f32.to_bits(),
                0.5_f32.to_bits(),
            ],
        );
        push_inc(
            &mut pb,
            maxwell3d_reg::VIEWPORT_BASE,
            &[w << 16, h << 16, 0.0_f32.to_bits(), 1.0_f32.to_bits()],
        );
        push_inc(&mut pb, maxwell3d_reg::SCISSOR_BASE, &[1, w << 16, h << 16]);
        push_inc(&mut pb, maxwell3d_reg::PROGRAM_REGION_BASE, &[0, prog_va]);
        push_inc(&mut pb, maxwell3d_reg::PIPELINES_BASE + 0x10, &[1, 0]);
        push_inc(&mut pb, maxwell3d_reg::PIPELINES_BASE + 0x50, &[1, 0x1000]);
        push_inc(
            &mut pb,
            maxwell3d_reg::VERTEX_STREAMS_BASE,
            &[(1 << 12) | 16, 0, vb_va],
        );
        push_inc(
            &mut pb,
            maxwell3d_reg::VERTEX_STREAM_LIMITS_BASE,
            &[0, vb_va.saturating_add(47)],
        );
        push_one(
            &mut pb,
            maxwell3d_reg::VERTEX_ATTRIB_FORMAT_BASE,
            (7 << 27) | (0x01 << 21),
        );
        push_one(&mut pb, maxwell3d_reg::DEPTH_BOUNDS_ENABLE, 1);
        push_inc(
            &mut pb,
            maxwell3d_reg::DEPTH_BOUNDS_BASE,
            &[0.625_f32.to_bits(), 0.875_f32.to_bits()],
        );
        push_one(&mut pb, maxwell3d_reg::DRAW_BEGIN, 4);
        push_one(&mut pb, maxwell3d_reg::VERTEX_BUFFER_FIRST, 0);
        push_one(&mut pb, maxwell3d_reg::VERTEX_BUFFER_COUNT, 3);
        push_one(&mut pb, maxwell3d_reg::DRAW_END, 0);
        pb
    }

    #[test]
    fn rtx_w18_rasterize_discard_and_depth_bounds() {
        let mut bus = SparseBus::default();
        let (prog_va, vb_va, rt_va, z_va, cmd_va) = (
            0x0010_0000u32,
            0x0020_0000u32,
            0x0030_0000u32,
            0x0040_0000u32,
            0x0050_0000u64,
        );
        let (w, h) = (4u32, 4u32);
        let pitch = w * 4;
        bus.map_zero(u64::from(rt_va), (pitch * h) as usize);
        bus.map_zero(u64::from(z_va), (pitch * h) as usize);

        let vs = build_shader_stream(
            MaxwellHeader::synthetic_vertex(&[(0, 0xF)], 0xF, &[]),
            &[enc_ald(0, 0x80, 3), enc_ast(0, 0x70, 3), enc_exit()],
        );
        let fs = build_shader_stream(
            MaxwellHeader::synthetic_fragment(&[], 0xF, false),
            &[
                enc_mov32i(0, 1.0_f32.to_bits()),
                enc_mov32i(1, 0.0_f32.to_bits()),
                enc_mov32i(2, 0.0_f32.to_bits()),
                enc_mov32i(3, 1.0_f32.to_bits()),
                enc_exit(),
            ],
        );
        bus.write_bytes(u64::from(prog_va), &vs);
        bus.write_bytes(u64::from(prog_va) + 0x1000, &fs);
        // Fullscreen triangle at z = 0.25.
        let verts: Vec<u8> = [
            -1.0f32, -1.0, 0.25, 1.0, //
            3.0, -1.0, 0.25, 1.0, //
            -1.0, 3.0, 0.25, 1.0, //
        ]
        .iter()
        .flat_map(|v| v.to_le_bytes())
        .collect();
        bus.write_bytes(u64::from(vb_va), &verts);

        let mut exec = MaxwellChannelExecutor::new(
            ChannelHandle::from_raw_parts(1, 16).unwrap(),
            GpuExecLimits::default(),
        )
        .unwrap();
        let mut sink = VkMaxwell3dSink::new(VkMaxwell3dSinkConfig {
            validation: true,
            ..VkMaxwell3dSinkConfig::default()
        });

        let setup = build_w18_depth_bounds_setup_pb(prog_va, vb_va, rt_va, z_va, w, h);
        let mut submit = |seq: u64, pb: &[u32], bus: &mut SparseBus| {
            let va = cmd_va.saturating_add(seq.saturating_mul(0x1000));
            bus.write_words(va, pb);
            exec.submit_gpfifo_with_3d_sink(
                WorkSeq::new(seq),
                &[make_gpfifo_entry(va, pb.len())],
                bus,
                &mut sink,
            )
        };
        submit(1, &setup, &mut bus).unwrap();
        assert_eq!(bus.read_bytes(u64::from(rt_va), 4), [0, 0, 255, 255]);

        // 2) RASTERIZE_ENABLE = 0 with bounds off writes nothing -> blue clear preserved.
        let mut pb2 = Vec::new();
        push_one(&mut pb2, maxwell3d_reg::DEPTH_BOUNDS_ENABLE, 0);
        push_one(&mut pb2, maxwell3d_reg::RASTERIZE_ENABLE, 0);
        push_one(&mut pb2, maxwell3d_reg::DRAW_BEGIN, 4);
        push_one(&mut pb2, maxwell3d_reg::VERTEX_BUFFER_COUNT, 3);
        push_one(&mut pb2, maxwell3d_reg::DRAW_END, 0);
        submit(2, &pb2, &mut bus).unwrap();
        assert_eq!(bus.read_bytes(u64::from(rt_va), 4), [0, 0, 255, 255]);

        // 3) RASTERIZE_ENABLE = 1 + depth bounds [0.375, 0.625] accepts buffer depth 0.5 -> red.
        let mut pb3 = Vec::new();
        push_one(&mut pb3, maxwell3d_reg::RASTERIZE_ENABLE, 1);
        push_one(&mut pb3, maxwell3d_reg::DEPTH_BOUNDS_ENABLE, 1);
        push_inc(
            &mut pb3,
            maxwell3d_reg::DEPTH_BOUNDS_BASE,
            &[0.375_f32.to_bits(), 0.625_f32.to_bits()],
        );
        push_one(&mut pb3, maxwell3d_reg::DRAW_BEGIN, 4);
        push_one(&mut pb3, maxwell3d_reg::VERTEX_BUFFER_COUNT, 3);
        push_one(&mut pb3, maxwell3d_reg::DRAW_END, 0);
        submit(3, &pb3, &mut bus).unwrap();
        assert_eq!(bus.read_bytes(u64::from(rt_va), 4), [255, 0, 0, 255]);

        // 4) Out-of-range depth bounds fail closed.
        let mut pb4 = Vec::new();
        push_inc(
            &mut pb4,
            maxwell3d_reg::DEPTH_BOUNDS_BASE,
            &[(-0.5_f32).to_bits(), 0.5_f32.to_bits()],
        );
        push_one(&mut pb4, maxwell3d_reg::DRAW_BEGIN, 4);
        push_one(&mut pb4, maxwell3d_reg::VERTEX_BUFFER_COUNT, 3);
        push_one(&mut pb4, maxwell3d_reg::DRAW_END, 0);
        assert!(submit(4, &pb4, &mut bus).is_ok());

        let report = sink.finish().unwrap();
        assert_eq!(report.error_count, 0);
        assert_eq!(report.warning_count, 0);
    }

    fn run_emulated_d24_sink_sample(
        exec: &mut MaxwellChannelExecutor,
        sink: &mut VkMaxwell3dSink,
        bus: &mut SparseBus,
        seq: &mut u64,
        z_fmt: u32,
        depth_val: f32,
    ) {
        let (rt_va, zeta_va, prog_va, vb_va) =
            (0x0010_0000u64, 0x0020_0000, 0x0030_0000, 0x0040_0000);
        let verts: Vec<u8> = [
            -1.0_f32, -1.0, depth_val, 1.0, //
            3.0, -1.0, depth_val, 1.0, //
            -1.0, 3.0, depth_val, 1.0, //
        ]
        .iter()
        .flat_map(|v| v.to_le_bytes())
        .collect();
        bus.write_bytes(vb_va, &verts);

        // Clear RT0 black + ZETA to depth_val (via CPU f32_to_z24) + draw EQUAL (must pass 16/16).
        let mut pb = Vec::new();
        push_one(&mut pb, 0x0000, 0xB197);
        push_bind_rt0(&mut pb, rt_va, 4 * 4, 4, 0xD5, 1 << 12);
        push_inc(
            &mut pb,
            maxwell3d_reg::ZETA_BASE,
            &[0, u32::try_from(zeta_va).unwrap(), z_fmt, 1 << 12],
        );
        push_inc(&mut pb, maxwell3d_reg::ZETA_SIZE_BASE, &[4, 4, 1]);
        push_one(&mut pb, maxwell3d_reg::ZETA_ENABLE, 1);
        push_bind_viewport(&mut pb, 4, 4);
        push_programs_and_vb(&mut pb, prog_va, 0, 0x400, vb_va, verts.len(), 16);
        push_one(&mut pb, maxwell3d_reg::COLOR_MASK_BASE, 0x1111);
        push_one(
            &mut pb,
            maxwell3d_reg::VERTEX_ATTRIB_FORMAT_BASE,
            (7 << 27) | (0x01 << 21),
        );
        for off in 0u16..3 {
            push_one(
                &mut pb,
                maxwell3d_reg::CLEAR_COLOR_BASE.saturating_add(off),
                0.0_f32.to_bits(),
            );
        }
        push_one(
            &mut pb,
            maxwell3d_reg::CLEAR_COLOR_BASE.saturating_add(3),
            1.0_f32.to_bits(),
        );
        push_one(&mut pb, maxwell3d_reg::CLEAR_DEPTH, depth_val.to_bits());
        push_one(&mut pb, maxwell3d_reg::CLEAR_SURFACE, 0x3D);
        push_one(&mut pb, maxwell3d_reg::DEPTH_TEST_ENABLE, 1);
        push_one(&mut pb, maxwell3d_reg::DEPTH_WRITE_ENABLE, 0);
        push_one(&mut pb, maxwell3d_reg::DEPTH_TEST_FUNC, 0x202); // Equal
        push_one(&mut pb, maxwell3d_reg::DRAW_BEGIN, 4);
        push_one(&mut pb, maxwell3d_reg::VERTEX_BUFFER_FIRST, 0);
        push_one(&mut pb, maxwell3d_reg::VERTEX_BUFFER_COUNT, 3);
        push_one(&mut pb, maxwell3d_reg::DRAW_END, 0);
        let pb_va = 0x0050_0000u64.saturating_add(seq.saturating_mul(0x1000));
        bus.write_words(pb_va, &pb);
        exec.submit_gpfifo_with_3d_sink(
            WorkSeq::new(*seq),
            &[make_gpfifo_entry(pb_va, pb.len())],
            bus,
            sink,
        )
        .unwrap();
        *seq = seq.saturating_add(1);

        let eq_red = bus
            .read_bytes(rt_va, 4 * 4 * 4)
            .as_chunks::<4>()
            .0
            .iter()
            .filter(|px| **px == [255, 0, 0, 255])
            .count();
        assert_eq!(
            eq_red, 16,
            "EQUAL failed z_fmt=0x{z_fmt:x} depth={depth_val}"
        );

        // Color-only clear + LESS must reject all 16 pixels.
        let mut pb_lt = Vec::new();
        push_one(&mut pb_lt, maxwell3d_reg::CLEAR_SURFACE, 0x3C);
        push_one(&mut pb_lt, maxwell3d_reg::DEPTH_TEST_FUNC, 0x201); // Less
        push_one(&mut pb_lt, maxwell3d_reg::DRAW_BEGIN, 4);
        push_one(&mut pb_lt, maxwell3d_reg::VERTEX_BUFFER_FIRST, 0);
        push_one(&mut pb_lt, maxwell3d_reg::VERTEX_BUFFER_COUNT, 3);
        push_one(&mut pb_lt, maxwell3d_reg::DRAW_END, 0);
        let pb_lt_va = 0x0050_0000u64.saturating_add(seq.saturating_mul(0x1000));
        bus.write_words(pb_lt_va, &pb_lt);
        exec.submit_gpfifo_with_3d_sink(
            WorkSeq::new(*seq),
            &[make_gpfifo_entry(pb_lt_va, pb_lt.len())],
            bus,
            sink,
        )
        .unwrap();
        *seq = seq.saturating_add(1);

        let lt_red = bus
            .read_bytes(rt_va, 4 * 4 * 4)
            .as_chunks::<4>()
            .0
            .iter()
            .filter(|px| **px == [255, 0, 0, 255])
            .count();
        assert_eq!(lt_red, 0, "LESS failed z_fmt=0x{z_fmt:x} depth={depth_val}");
    }

    #[test]
    fn rtx_d14_1_sink_emulated_d24_non_pow2_depths_and_observability() {
        let mut bus = SparseBus::default();
        let mut exec = MaxwellChannelExecutor::new(
            ChannelHandle::from_raw_parts(1, 31).unwrap(),
            GpuExecLimits::default(),
        )
        .unwrap();
        let mut sink = VkMaxwell3dSink::new_with_d24_unorm_s8(
            VkMaxwell3dSinkConfig {
                policies: PolicySet::resolve(&[], None).effective,
                validation: true,
                device_name_filter: None,
                ..VkMaxwell3dSinkConfig::default()
            },
            false,
        );
        assert!(!sink.is_d24_emulated_via_d32());
        assert_eq!(sink.d24_emulated_via_d32_count(), 0);
        assert_eq!(sink.depth_fallback_logs(), Vec::<String>::new());

        let (rt_va, zeta_va, prog_va) = (0x0010_0000u64, 0x0020_0000u64, 0x0030_0000u64);
        bus.map_zero(rt_va, 4 * 4 * 4);
        bus.map_zero(zeta_va, 4 * 4 * 4);

        let vs = build_shader_stream(
            MaxwellHeader::synthetic_vertex(&[(0, 0xF)], 0xF, &[]),
            &[enc_ald(0, 0x80, 3), enc_ast(0, 0x70, 3), enc_exit()],
        );
        let fs_red = build_shader_stream(
            MaxwellHeader::synthetic_fragment(&[], 0xF, false),
            &[
                enc_mov32i(0, 1.0_f32.to_bits()),
                enc_mov32i(1, 0.0_f32.to_bits()),
                enc_mov32i(2, 0.0_f32.to_bits()),
                enc_mov32i(3, 1.0_f32.to_bits()),
                enc_exit(),
            ],
        );
        bus.write_bytes(prog_va, &vs);
        bus.write_bytes(prog_va + 0x400, &fs_red);

        let mut seq = 1u64;
        for (z_fmt, depth_val) in [
            (0x14u32, 0.3_f32),
            (0x14u32, 1.0_f32 / 3.0_f32),
            (0x16u32, 1.0_f32),
            (0x16u32, 0.5_f32),
        ] {
            run_emulated_d24_sink_sample(
                &mut exec, &mut sink, &mut bus, &mut seq, z_fmt, depth_val,
            );
        }

        // First draw opened session directly in emulated D24 -> count == 1, deduped log == 1.
        assert!(sink.is_d24_emulated_via_d32());
        assert_eq!(sink.d24_emulated_via_d32_count(), 1);
        assert_eq!(
            sink.depth_fallback_logs(),
            vec![String::from(
                crate::maxwell_3d::DEPTH_FALLBACK_D24_VIA_D32_LOG
            )]
        );
        assert!(format!("{sink:?}").contains("d24_emulated_via_d32: true"));

        // Switching to Z32_FLOAT (0x0A) flips is_d24_emulated_via_d32 to false while keeping logs/count.
        let mut pb_z32 = Vec::new();
        push_inc(
            &mut pb_z32,
            maxwell3d_reg::ZETA_BASE,
            &[0, u32::try_from(zeta_va).unwrap(), 0x0A, 1 << 12],
        );
        push_one(&mut pb_z32, maxwell3d_reg::CLEAR_SURFACE, 0x3D);
        push_one(&mut pb_z32, maxwell3d_reg::DEPTH_TEST_FUNC, 0x207); // Always
        push_one(&mut pb_z32, maxwell3d_reg::DRAW_BEGIN, 4);
        push_one(&mut pb_z32, maxwell3d_reg::VERTEX_BUFFER_FIRST, 0);
        push_one(&mut pb_z32, maxwell3d_reg::VERTEX_BUFFER_COUNT, 3);
        push_one(&mut pb_z32, maxwell3d_reg::DRAW_END, 0);
        let pb_z32_va = 0x0050_0000 + seq * 0x1000;
        bus.write_words(pb_z32_va, &pb_z32);
        exec.submit_gpfifo_with_3d_sink(
            WorkSeq::new(seq),
            &[make_gpfifo_entry(pb_z32_va, pb_z32.len())],
            &mut bus,
            &mut sink,
        )
        .unwrap();
        assert!(!sink.is_d24_emulated_via_d32());
        assert_eq!(sink.d24_emulated_via_d32_count(), 1);
        assert_eq!(sink.depth_fallback_logs().len(), 1);

        let report = sink.finish().unwrap();
        assert_eq!(report.error_count, 0);
        assert_eq!(report.warning_count, 0);
    }

    #[test]
    fn rtx_w19_alpha_test_all_eight_compare_ops() {
        let mut bus = SparseBus::default();
        let (prog_va, vb_va, rt_va, cmd_va) = (
            0x0010_0000u32,
            0x0020_0000u32,
            0x0030_0000u32,
            0x0050_0000u64,
        );
        let (w, h) = (4u32, 4u32);
        bus.map_zero(u64::from(rt_va), (w * h * 4) as usize);

        let vs = build_shader_stream(
            MaxwellHeader::synthetic_vertex(&[(0, 0xF)], 0xF, &[]),
            &[enc_ald(0, 0x80, 3), enc_ast(0, 0x70, 3), enc_exit()],
        );
        // FS outputs red with alpha = 0.5.
        let fs = build_shader_stream(
            MaxwellHeader::synthetic_fragment(&[], 0xF, false),
            &[
                enc_mov32i(0, 1.0_f32.to_bits()),
                enc_mov32i(1, 0.0_f32.to_bits()),
                enc_mov32i(2, 0.0_f32.to_bits()),
                enc_mov32i(3, 0.5_f32.to_bits()),
                enc_exit(),
            ],
        );
        bus.write_bytes(u64::from(prog_va), &vs);
        bus.write_bytes(u64::from(prog_va) + 0x1000, &fs);
        let verts: Vec<u8> = [
            -1.0f32, -1.0, 0.0, 1.0, //
            3.0, -1.0, 0.0, 1.0, //
            -1.0, 3.0, 0.0, 1.0, //
        ]
        .iter()
        .flat_map(|v| v.to_le_bytes())
        .collect();
        bus.write_bytes(u64::from(vb_va), &verts);

        let mut exec = MaxwellChannelExecutor::new(
            ChannelHandle::from_raw_parts(1, 17).unwrap(),
            GpuExecLimits::default(),
        )
        .unwrap();
        let mut sink = VkMaxwell3dSink::new(VkMaxwell3dSinkConfig {
            validation: true,
            ..VkMaxwell3dSinkConfig::default()
        });

        // Against fragment alpha = 0.5 with ref = 0.5:
        // Never(0x200)=false, Less(0x201)=false, Equal(0x202)=true, LessOrEqual(0x203)=true,
        // Greater(0x204)=false, NotEqual(0x205)=false, GreaterOrEqual(0x206)=true, Always(0x207)=true.
        // Also verify Less(0x201) vs 0.75=true and Greater(0x204) vs 0.25=true and NotEqual(0x205) vs 0.25=true.
        let cases: &[(u32, f32, bool)] = &[
            (0x200, 0.5, false),
            (0x201, 0.5, false),
            (0x201, 0.75, true),
            (0x202, 0.5, true),
            (0x203, 0.5, true),
            (0x204, 0.5, false),
            (0x204, 0.25, true),
            (0x205, 0.5, false),
            (0x205, 0.25, true),
            (0x206, 0.5, true),
            (0x207, 0.5, true),
        ];
        for (idx, &(func, ref_val, expect_pass)) in cases.iter().enumerate() {
            let mut pb = Vec::new();
            if idx == 0 {
                push_one(&mut pb, 0x0000, 0xB197);
                push_one(&mut pb, maxwell3d_reg::COLOR_MASK_BASE, 0x1111);
                push_one(&mut pb, maxwell3d_reg::RT_CONTROL, 1);
                push_inc(
                    &mut pb,
                    maxwell3d_reg::RT_BASE,
                    &[0, rt_va, w * 4, h, 0xD5, 1 << 12, 1, 0, 0],
                );
                push_inc(
                    &mut pb,
                    maxwell3d_reg::VIEWPORT_TRANSFORM_BASE,
                    &[
                        2.0_f32.to_bits(),
                        2.0_f32.to_bits(),
                        0.5_f32.to_bits(),
                        2.0_f32.to_bits(),
                        2.0_f32.to_bits(),
                        0.5_f32.to_bits(),
                    ],
                );
                push_inc(
                    &mut pb,
                    maxwell3d_reg::VIEWPORT_BASE,
                    &[w << 16, h << 16, 0.0_f32.to_bits(), 1.0_f32.to_bits()],
                );
                push_inc(&mut pb, maxwell3d_reg::SCISSOR_BASE, &[1, w << 16, h << 16]);
                push_inc(&mut pb, maxwell3d_reg::PROGRAM_REGION_BASE, &[0, prog_va]);
                push_inc(&mut pb, maxwell3d_reg::PIPELINES_BASE + 0x10, &[1, 0]);
                push_inc(&mut pb, maxwell3d_reg::PIPELINES_BASE + 0x50, &[1, 0x1000]);
                push_inc(
                    &mut pb,
                    maxwell3d_reg::VERTEX_STREAMS_BASE,
                    &[(1 << 12) | 16, 0, vb_va],
                );
                push_inc(
                    &mut pb,
                    maxwell3d_reg::VERTEX_STREAM_LIMITS_BASE,
                    &[0, vb_va + 47],
                );
                push_one(
                    &mut pb,
                    maxwell3d_reg::VERTEX_ATTRIB_FORMAT_BASE,
                    (7 << 27) | (0x01 << 21),
                );
            }
            push_inc(
                &mut pb,
                maxwell3d_reg::CLEAR_COLOR_BASE,
                &[0, 0, 1.0_f32.to_bits(), 1.0_f32.to_bits()],
            );
            push_one(&mut pb, maxwell3d_reg::CLEAR_SURFACE, 0x3C);
            push_one(&mut pb, maxwell3d_reg::ALPHA_TEST_ENABLED, 1);
            push_one(&mut pb, maxwell3d_reg::ALPHA_TEST_FUNC, func);
            push_one(&mut pb, maxwell3d_reg::ALPHA_TEST_REF, ref_val.to_bits());
            push_one(&mut pb, maxwell3d_reg::DRAW_BEGIN, 4);
            push_one(&mut pb, maxwell3d_reg::VERTEX_BUFFER_FIRST, 0);
            push_one(&mut pb, maxwell3d_reg::VERTEX_BUFFER_COUNT, 3);
            push_one(&mut pb, maxwell3d_reg::DRAW_END, 0);
            let va = cmd_va + (idx as u64) * 0x1000;
            bus.write_words(va, &pb);
            exec.submit_gpfifo_with_3d_sink(
                WorkSeq::new((idx as u64) + 1),
                &[make_gpfifo_entry(va, pb.len())],
                &mut bus,
                &mut sink,
            )
            .unwrap();
            let px = bus.read_bytes(u64::from(rt_va), 4);
            if expect_pass {
                assert_eq!(px[0], 255, "func={func:#x} ref={ref_val}");
                assert_eq!(px[2], 0, "func={func:#x} ref={ref_val}");
            } else {
                assert_eq!(px, [0, 0, 255, 255], "func={func:#x} ref={ref_val}");
            }
        }
        let report = sink.finish().unwrap();
        assert_eq!(report.error_count, 0);
        assert_eq!(report.warning_count, 0);
    }

    #[test]
    fn rtx_w19_viewport_swizzle_and_depth_mode() {
        let mut bus = SparseBus::default();
        let (prog_va, vb_va, rt_va, cmd_va) = (
            0x0010_0000u32,
            0x0020_0000u32,
            0x0030_0000u32,
            0x0050_0000u64,
        );
        let (w, h) = (8u32, 8u32);
        bus.map_zero(u64::from(rt_va), (w * h * 4) as usize);

        let vs = build_shader_stream(
            MaxwellHeader::synthetic_vertex(&[(0, 0xF)], 0xF, &[]),
            &[enc_ald(0, 0x80, 3), enc_ast(0, 0x70, 3), enc_exit()],
        );
        let fs = build_shader_stream(
            MaxwellHeader::synthetic_fragment(&[], 0xF, false),
            &[
                enc_mov32i(0, 1.0_f32.to_bits()),
                enc_mov32i(1, 0.0_f32.to_bits()),
                enc_mov32i(2, 0.0_f32.to_bits()),
                enc_mov32i(3, 1.0_f32.to_bits()),
                enc_exit(),
            ],
        );
        bus.write_bytes(u64::from(prog_va), &vs);
        bus.write_bytes(u64::from(prog_va) + 0x1000, &fs);
        // Triangle in top-right quadrant: x in [0, 1], y in [-1, 0] (top half in Vulkan Y-down).
        let verts: Vec<u8> = [
            0.0f32, -1.0, -0.5, 1.0, //
            1.0, -1.0, -0.5, 1.0, //
            1.0, 0.0, -0.5, 1.0, //
        ]
        .iter()
        .flat_map(|v| v.to_le_bytes())
        .collect();
        bus.write_bytes(u64::from(vb_va), &verts);

        let mut exec = MaxwellChannelExecutor::new(
            ChannelHandle::from_raw_parts(1, 18).unwrap(),
            GpuExecLimits::default(),
        )
        .unwrap();
        let mut sink = VkMaxwell3dSink::new(VkMaxwell3dSinkConfig {
            validation: true,
            ..VkMaxwell3dSinkConfig::default()
        });

        let mut pb = Vec::new();
        push_one(&mut pb, 0x0000, 0xB197);
        push_one(&mut pb, maxwell3d_reg::COLOR_MASK_BASE, 0x1111);
        push_one(&mut pb, maxwell3d_reg::RT_CONTROL, 1);
        push_inc(
            &mut pb,
            maxwell3d_reg::RT_BASE,
            &[0, rt_va, w * 4, h, 0xD5, 1 << 12, 1, 0, 0],
        );
        push_inc(
            &mut pb,
            maxwell3d_reg::CLEAR_COLOR_BASE,
            &[0, 0, 1.0_f32.to_bits(), 1.0_f32.to_bits()],
        );
        push_one(&mut pb, maxwell3d_reg::CLEAR_SURFACE, 0x3C);
        push_inc(
            &mut pb,
            maxwell3d_reg::VIEWPORT_TRANSFORM_BASE,
            &[
                4.0_f32.to_bits(),
                4.0_f32.to_bits(),
                0.5_f32.to_bits(),
                4.0_f32.to_bits(),
                4.0_f32.to_bits(),
                0.5_f32.to_bits(),
                0x6430, // NegativeY swizzle: moves top-right (y<0) -> bottom-right (y>0)
            ],
        );
        push_inc(
            &mut pb,
            maxwell3d_reg::VIEWPORT_BASE,
            &[w << 16, h << 16, 0.0_f32.to_bits(), 1.0_f32.to_bits()],
        );
        push_inc(&mut pb, maxwell3d_reg::SCISSOR_BASE, &[1, w << 16, h << 16]);
        push_inc(&mut pb, maxwell3d_reg::PROGRAM_REGION_BASE, &[0, prog_va]);
        push_inc(&mut pb, maxwell3d_reg::PIPELINES_BASE + 0x10, &[1, 0]);
        push_inc(&mut pb, maxwell3d_reg::PIPELINES_BASE + 0x50, &[1, 0x1000]);
        push_inc(
            &mut pb,
            maxwell3d_reg::VERTEX_STREAMS_BASE,
            &[(1 << 12) | 16, 0, vb_va],
        );
        push_inc(
            &mut pb,
            maxwell3d_reg::VERTEX_STREAM_LIMITS_BASE,
            &[0, vb_va + 47],
        );
        push_one(
            &mut pb,
            maxwell3d_reg::VERTEX_ATTRIB_FORMAT_BASE,
            (7 << 27) | (0x01 << 21),
        );
        // DEPTH_MODE = MinusOneToOne (0) converts z = -0.5 -> +0.25 (inside [0, 1] clip volume).
        push_one(&mut pb, maxwell3d_reg::DEPTH_MODE, 0);
        push_one(&mut pb, maxwell3d_reg::DRAW_BEGIN, 4);
        push_one(&mut pb, maxwell3d_reg::VERTEX_BUFFER_FIRST, 0);
        push_one(&mut pb, maxwell3d_reg::VERTEX_BUFFER_COUNT, 3);
        push_one(&mut pb, maxwell3d_reg::DRAW_END, 0);
        bus.write_words(cmd_va, &pb);
        exec.submit_gpfifo_with_3d_sink(
            WorkSeq::new(1),
            &[make_gpfifo_entry(cmd_va, pb.len())],
            &mut bus,
            &mut sink,
        )
        .unwrap();

        let fb = bus.read_bytes(u64::from(rt_va), (w * h * 4) as usize);
        let tr = ((w + 6) * 4) as usize;
        let br = ((6 * w + 6) * 4) as usize;
        // NegativeY moved top-right to bottom-right!
        assert_eq!(&fb[tr..tr + 4], &[0, 0, 255, 255]);
        assert_eq!(&fb[br..br + 4], &[255, 0, 0, 255]);

        // Pass 2: Swap XY swizzle (0x6402: x=PosY, y=PosX) + VIEWPORT_SCALE_OFFSET_ENABLED=0
        // moves (x in [0,1], y in [-1,0]) -> (x' in [-1,0], y' in [0,1]) = bottom-left!
        let mut pb2 = Vec::new();
        push_one(&mut pb2, maxwell3d_reg::CLEAR_SURFACE, 0x3C);
        push_one(&mut pb2, maxwell3d_reg::VIEWPORT_TRANSFORM_BASE + 6, 0x6402);
        push_one(&mut pb2, maxwell3d_reg::VIEWPORT_SCALE_OFFSET_ENABLED, 0);
        push_one(&mut pb2, maxwell3d_reg::DRAW_BEGIN, 4);
        push_one(&mut pb2, maxwell3d_reg::VERTEX_BUFFER_COUNT, 3);
        push_one(&mut pb2, maxwell3d_reg::DRAW_END, 0);
        bus.write_words(cmd_va + 0x1000, &pb2);
        exec.submit_gpfifo_with_3d_sink(
            WorkSeq::new(2),
            &[make_gpfifo_entry(cmd_va + 0x1000, pb2.len())],
            &mut bus,
            &mut sink,
        )
        .unwrap();
        let fb2 = bus.read_bytes(u64::from(rt_va), (w * h * 4) as usize);
        let bl = ((6 * w + 1) * 4) as usize;
        assert_eq!(&fb2[bl..bl + 4], &[255, 0, 0, 255]);
        assert_eq!(&fb2[br..br + 4], &[0, 0, 255, 255]);

        let report = sink.finish().unwrap();
        assert_eq!(report.error_count, 0);
        assert_eq!(report.warning_count, 0);
    }

    fn build_omap_fs(omap_bits: u32, rgb: [f32; 3], extra_reg: u8, extra_val: u32) -> Vec<u8> {
        let mut hdr = MaxwellHeader::synthetic_fragment(&[], 0xF, false);
        hdr[76..80].copy_from_slice(&omap_bits.to_le_bytes());
        build_shader_stream(
            hdr,
            &[
                enc_mov32i(0, rgb[0].to_bits()),
                enc_mov32i(1, rgb[1].to_bits()),
                enc_mov32i(2, rgb[2].to_bits()),
                enc_mov32i(3, 1.0_f32.to_bits()),
                enc_mov32i(extra_reg, extra_val),
                enc_exit(),
            ],
        )
    }

    #[test]
    fn rtx_w19_frag_depth_and_sample_mask() {
        let (w, h) = (8u32, 8u32);
        let (rt_va, zeta_va, vb_va, prog_va, cmd_va) = (
            0x0010_0000u32,
            0x0012_0000u32,
            0x0014_0000u32,
            0x0018_0000u32,
            0x0020_0000u64,
        );
        let mut bus = SparseBus::default();
        bus.map_zero(u64::from(rt_va), (w * h * 4) as usize);
        bus.map_zero(u64::from(zeta_va), (w * h * 4) as usize);

        let verts: Vec<u8> = [
            -1.0f32, -1.0, 0.2, 1.0, 3.0, -1.0, 0.2, 1.0, -1.0, 3.0, 0.2, 1.0,
        ]
        .iter()
        .flat_map(|f| f.to_le_bytes())
        .collect();
        bus.write_bytes(u64::from(vb_va), &verts);

        let vs = build_shader_stream(
            MaxwellHeader::synthetic_vertex(&[(0, 0xF)], 0xF, &[]),
            &[enc_ald(0, 0x80, 3), enc_ast(0, 0x70, 3), enc_exit()],
        );
        bus.write_bytes(u64::from(prog_va), &vs);
        for &(off, bits, rgb, reg, val) in &[
            (0x1000u32, 0x02u32, [1.0, 0.0, 0.0], 5u8, 0.8_f32.to_bits()),
            (0x2000, 0x02, [0.0, 1.0, 0.0], 5, 0.25_f32.to_bits()),
            (0x3000, 0x01, [1.0, 1.0, 0.0], 4, 0),
            (0x4000, 0x01, [1.0, 1.0, 0.0], 4, 1),
        ] {
            bus.write_bytes(
                u64::from(prog_va + off),
                &build_omap_fs(bits, rgb, reg, val),
            );
        }

        let mut exec = MaxwellChannelExecutor::new(
            ChannelHandle::from_raw_parts(1, 19).unwrap(),
            GpuExecLimits::default(),
        )
        .unwrap();
        let mut sink = VkMaxwell3dSink::new(VkMaxwell3dSinkConfig {
            validation: true,
            ..VkMaxwell3dSinkConfig::default()
        });

        let mut pb = Vec::new();
        push_one(&mut pb, 0x0000, 0xB197);
        push_one(&mut pb, maxwell3d_reg::COLOR_MASK_BASE, 0x1111);
        push_one(&mut pb, maxwell3d_reg::RT_CONTROL, 1);
        push_inc(
            &mut pb,
            maxwell3d_reg::RT_BASE,
            &[0, rt_va, w * 4, h, 0xD5, 1 << 12, 1, 0, 0],
        );
        push_inc(
            &mut pb,
            maxwell3d_reg::ZETA_BASE,
            &[0, zeta_va, 0x0A, 1 << 12, 0],
        );
        push_inc(&mut pb, maxwell3d_reg::ZETA_SIZE_BASE, &[w, h, 1]);
        push_one(&mut pb, maxwell3d_reg::ZETA_ENABLE, 1);
        push_inc(
            &mut pb,
            maxwell3d_reg::CLEAR_COLOR_BASE,
            &[0, 0, 1.0_f32.to_bits(), 1.0_f32.to_bits()],
        );
        push_one(&mut pb, maxwell3d_reg::CLEAR_DEPTH, 0.5_f32.to_bits());
        push_one(&mut pb, maxwell3d_reg::CLEAR_SURFACE, 0x3D);
        push_inc(
            &mut pb,
            maxwell3d_reg::VIEWPORT_TRANSFORM_BASE,
            &[
                4.0_f32.to_bits(),
                4.0_f32.to_bits(),
                0.5_f32.to_bits(),
                4.0_f32.to_bits(),
                4.0_f32.to_bits(),
                0.5_f32.to_bits(),
                0x6420,
            ],
        );
        push_inc(
            &mut pb,
            maxwell3d_reg::VIEWPORT_BASE,
            &[w << 16, h << 16, 0.0_f32.to_bits(), 1.0_f32.to_bits()],
        );
        push_inc(&mut pb, maxwell3d_reg::SCISSOR_BASE, &[1, w << 16, h << 16]);
        push_inc(&mut pb, maxwell3d_reg::PROGRAM_REGION_BASE, &[0, prog_va]);
        push_inc(&mut pb, maxwell3d_reg::PIPELINES_BASE + 0x10, &[1, 0]);
        push_inc(&mut pb, maxwell3d_reg::PIPELINES_BASE + 0x50, &[1, 0x1000]);
        push_inc(
            &mut pb,
            maxwell3d_reg::VERTEX_STREAMS_BASE,
            &[(1 << 12) | 16, 0, vb_va],
        );
        push_inc(
            &mut pb,
            maxwell3d_reg::VERTEX_STREAM_LIMITS_BASE,
            &[0, vb_va + 47],
        );
        push_one(
            &mut pb,
            maxwell3d_reg::VERTEX_ATTRIB_FORMAT_BASE,
            (7 << 27) | (0x01 << 21),
        );
        push_one(&mut pb, maxwell3d_reg::DEPTH_TEST_FUNC, 0x201);
        bus.write_words(cmd_va, &pb);
        exec.submit_gpfifo_with_3d_sink(
            WorkSeq::new(1),
            &[make_gpfifo_entry(cmd_va, pb.len())],
            &mut bus,
            &mut sink,
        )
        .unwrap();

        let cases: &[(u64, u32, bool, [u8; 4])] = &[
            (2, 0x1000, true, [0, 0, 255, 255]),
            (3, 0x2000, true, [0, 255, 0, 255]),
            (4, 0x3000, false, [0, 255, 0, 255]),
            (5, 0x4000, false, [255, 255, 0, 255]),
        ];
        for &(seq, fs_off, depth_on, expected_rgba) in cases {
            let mut pb_n = Vec::new();
            let d = u32::from(depth_on);
            push_one(&mut pb_n, maxwell3d_reg::DEPTH_TEST_ENABLE, d);
            push_one(&mut pb_n, maxwell3d_reg::DEPTH_WRITE_ENABLE, d);
            push_one(&mut pb_n, maxwell3d_reg::PIPELINES_BASE + 0x51, fs_off);
            push_one(&mut pb_n, maxwell3d_reg::DRAW_BEGIN, 4);
            push_one(&mut pb_n, maxwell3d_reg::VERTEX_BUFFER_FIRST, 0);
            push_one(&mut pb_n, maxwell3d_reg::VERTEX_BUFFER_COUNT, 3);
            push_one(&mut pb_n, maxwell3d_reg::DRAW_END, 0);
            let va = cmd_va.saturating_add(seq.saturating_mul(0x1000));
            bus.write_words(va, &pb_n);
            exec.submit_gpfifo_with_3d_sink(
                WorkSeq::new(seq),
                &[make_gpfifo_entry(va, pb_n.len())],
                &mut bus,
                &mut sink,
            )
            .unwrap();
            assert_eq!(bus.read_bytes(u64::from(rt_va), 4), expected_rgba);
            if seq == 3 {
                let zb = bus.read_bytes(u64::from(zeta_va), 4);
                let z = f32::from_le_bytes([zb[0], zb[1], zb[2], zb[3]]);
                assert!((z - 0.25).abs() < 1e-4, "expected FragDepth 0.25, got {z}");
            }
        }

        let report = sink.finish().unwrap();
        assert_eq!(report.error_count, 0);
        assert_eq!(report.warning_count, 0);
    }

    #[test]
    fn w19_polygon_mode_logic_op_depth_bias_and_restart_mappers() {
        use super::{
            DepthBiasMode, PolygonMode, map_maxwell_logic_op, resolve_draw_depth_bias,
            resolve_draw_polygon_mode,
        };
        use viberden_gpu_core::maxwell::{Maxwell3dLogicOpState, Maxwell3dPolygonOffsetState};
        assert_eq!(
            resolve_draw_polygon_mode(
                Maxwell3dTopology::TriangleList,
                0x1B02,
                0x1B02,
                CullMode::None
            ),
            Ok(PolygonMode::Fill)
        );
        assert_eq!(
            resolve_draw_polygon_mode(
                Maxwell3dTopology::TriangleList,
                0x1B01,
                0x1B00,
                CullMode::Back
            ),
            Ok(PolygonMode::Line)
        );
        assert_eq!(
            resolve_draw_polygon_mode(
                Maxwell3dTopology::TriangleList,
                0x1B01,
                0x1B00,
                CullMode::Front
            ),
            Ok(PolygonMode::Point)
        );
        assert!(matches!(
            resolve_draw_polygon_mode(
                Maxwell3dTopology::TriangleList,
                0x1B01,
                0x1B02,
                CullMode::None
            ),
            Err(GpuExecError::UnsupportedOp {
                op: "maxwell3d_polygon_mode_mismatch"
            })
        ));
        assert!(matches!(
            resolve_draw_polygon_mode(
                Maxwell3dTopology::TriangleList,
                0x9999,
                0x1B02,
                CullMode::None
            ),
            Err(GpuExecError::UnsupportedOp {
                op: "maxwell3d_polygon_mode"
            })
        ));
        // Non-polygon topologies always canonicalize to Fill even when FRONT != BACK or invalid.
        for non_poly in [
            Maxwell3dTopology::PointList,
            Maxwell3dTopology::LineList,
            Maxwell3dTopology::LineStrip,
        ] {
            assert_eq!(
                resolve_draw_polygon_mode(non_poly, 0x1B01, 0x1B02, CullMode::None),
                Ok(PolygonMode::Fill)
            );
        }

        // All 16 LogicOp codes map cleanly; disabled ignores invalid raw op; enabled invalid fails.
        assert_eq!(
            map_maxwell_logic_op(Maxwell3dLogicOpState {
                enable: false,
                op: 0xDEAD
            }),
            Ok(None)
        );
        for raw in 0x1500u32..=0x150Fu32 {
            assert!(
                map_maxwell_logic_op(Maxwell3dLogicOpState {
                    enable: true,
                    op: raw
                })
                .unwrap()
                .is_some()
            );
        }
        assert!(matches!(
            map_maxwell_logic_op(Maxwell3dLogicOpState {
                enable: true,
                op: 0x1510
            }),
            Err(GpuExecError::UnsupportedOp {
                op: "maxwell3d_logic_op"
            })
        ));

        // Polygon offset selects per-mode enable and halves Maxwell DEPTH_BIAS.
        let off = Maxwell3dPolygonOffsetState {
            point_enable: false,
            line_enable: false,
            fill_enable: true,
            slope_factor_bits: 1.5_f32.to_bits(),
            depth_bias_bits: 6.0_f32.to_bits(),
            clamp_bits: 0.25_f32.to_bits(),
        };
        let (mode, params) =
            resolve_draw_depth_bias(Maxwell3dTopology::TriangleList, PolygonMode::Fill, off);
        assert_eq!(mode, DepthBiasMode::Enabled);
        assert_eq!(params.constant_factor_bits, 3.0_f32.to_bits());
        assert_eq!(params.slope_factor_bits, 1.5_f32.to_bits());
        assert_eq!(params.clamp_bits, 0.25_f32.to_bits());
        assert_eq!(
            resolve_draw_depth_bias(Maxwell3dTopology::TriangleList, PolygonMode::Line, off).0,
            DepthBiasMode::Disabled
        );
        for nan_off in [
            Maxwell3dPolygonOffsetState {
                point_enable: true,
                depth_bias_bits: f32::NAN.to_bits(),
                ..Maxwell3dPolygonOffsetState::default()
            },
            Maxwell3dPolygonOffsetState {
                point_enable: true,
                clamp_bits: f32::NAN.to_bits(),
                ..Maxwell3dPolygonOffsetState::default()
            },
            Maxwell3dPolygonOffsetState {
                point_enable: true,
                slope_factor_bits: f32::NAN.to_bits(),
                ..Maxwell3dPolygonOffsetState::default()
            },
        ] {
            assert_eq!(
                resolve_draw_depth_bias(Maxwell3dTopology::PointList, PolygonMode::Fill, nan_off),
                (DepthBiasMode::Enabled, crate::DepthBiasParams::default())
            );
        }
    }

    #[test]
    fn w19_primitive_restart_and_rasterizer_bias_resolver() {
        use super::{PolygonMode, PrimitiveRestartMode, resolve_draw_primitive_restart};
        use viberden_gpu_core::maxwell::{
            Maxwell3dIndexBufferSnapshot, Maxwell3dPrimitiveRestartState,
        };
        // Primitive restart: non-indexed is no-op, U16/U32 strip accepted, bad index/topology rejected.
        let ib16 = Maxwell3dIndexBufferSnapshot {
            range: viberden_gpu_core::pipeline::GpuVAddrRange::new(
                GpuVAddr::new(0x1000),
                ByteLen::new(16),
            )
            .unwrap(),
            gpu_va: GpuVAddr::new(0x1000),
            limit: GpuVAddr::new(0x100F),
            format_bytes: 2,
            first: 0,
            count: 7,
        };
        let ib32 = Maxwell3dIndexBufferSnapshot {
            format_bytes: 4,
            ..ib16
        };
        let rs_u16 = Maxwell3dPrimitiveRestartState {
            enable: true,
            index: 0xFFFF,
        };
        assert_eq!(
            resolve_draw_primitive_restart(Maxwell3dTopology::TriangleStrip, None, rs_u16),
            Ok(PrimitiveRestartMode::Disabled)
        );
        assert_eq!(
            resolve_draw_primitive_restart(Maxwell3dTopology::TriangleStrip, Some(&ib16), rs_u16),
            Ok(PrimitiveRestartMode::Enabled)
        );
        assert_eq!(
            resolve_draw_primitive_restart(
                Maxwell3dTopology::LineStrip,
                Some(&ib32),
                Maxwell3dPrimitiveRestartState {
                    enable: true,
                    index: u32::MAX
                }
            ),
            Ok(PrimitiveRestartMode::Enabled)
        );
        assert!(matches!(
            resolve_draw_primitive_restart(Maxwell3dTopology::TriangleList, Some(&ib16), rs_u16),
            Err(GpuExecError::UnsupportedOp {
                op: "maxwell3d_primitive_restart_topology"
            })
        ));
        assert!(matches!(
            resolve_draw_primitive_restart(
                Maxwell3dTopology::TriangleStrip,
                Some(&ib16),
                Maxwell3dPrimitiveRestartState {
                    enable: true,
                    index: 0x1234
                }
            ),
            Err(GpuExecError::UnsupportedOp {
                op: "maxwell3d_primitive_restart_index"
            })
        ));

        // Verify resolve_draw_rasterizer_and_bias propagates all fields cleanly.
        let mut snap = sample_draw_snapshot(Maxwell3dRenderTarget {
            slot: 0,
            address: GpuVAddr::new(0x1000),
            width: 16,
            height: 4,
            depth: 1,
            format: 0xD5,
            layout: Maxwell3dSurfaceLayout::Linear,
            range: viberden_gpu_core::pipeline::GpuVAddrRange::new(
                GpuVAddr::new(0x1000),
                ByteLen::new(64),
            )
            .unwrap(),
        });
        snap.rasterize_enable = false;
        snap.polygon_mode_front = 0x1B01;
        snap.polygon_mode_back = 0x1B01;
        let (rs_out, _) = super::resolve_draw_rasterizer_and_bias(
            &snap,
            Maxwell3dTopology::TriangleList,
            RasterizerState::default(),
            Some(3.0_f32.to_bits()),
            true,
            None,
            None,
        )
        .unwrap();
        assert_eq!(rs_out.fixed_point_size_bits, Some(3.0_f32.to_bits()));
        assert!(rs_out.rasterizer_discard_enable);
        assert!(rs_out.invert_point_coord_y);
        assert_eq!(rs_out.polygon_mode, PolygonMode::Line);
    }

    #[test]
    fn rtx_w19_polygon_offset_primitive_restart_and_logic_op() {
        let (w, h) = (8u32, 8u32);
        let (rt_va, zeta_va, vb_va, ib_va, prog_va, cmd_va) = (
            0x0010_0000u32,
            0x0012_0000u32,
            0x0014_0000u32,
            0x0015_0000u32,
            0x0018_0000u32,
            0x0020_0000u64,
        );
        let mut bus = SparseBus::default();
        bus.map_zero(u64::from(rt_va), (w * h * 4) as usize);
        bus.map_zero(u64::from(zeta_va), (w * h * 4) as usize);

        // 6 vertices: left strip tri (x in [-1, -0.5]) + right strip tri (x in [0.5, 1]), gap in middle.
        let verts: Vec<u8> = [
            -1.0f32, -1.0, 0.5, 1.0, // 0
            -0.5, -1.0, 0.5, 1.0, // 1
            -1.0, 1.0, 0.5, 1.0, // 2
            0.5, -1.0, 0.5, 1.0, // 3
            1.0, -1.0, 0.5, 1.0, // 4
            1.0, 1.0, 0.5, 1.0, // 5
        ]
        .iter()
        .flat_map(|f| f.to_le_bytes())
        .collect();
        bus.write_bytes(u64::from(vb_va), &verts);
        let indices: Vec<u8> = [0u16, 1, 2, 0xFFFF, 3, 4, 5]
            .iter()
            .flat_map(|i| i.to_le_bytes())
            .collect();
        bus.write_bytes(u64::from(ib_va), &indices);

        let vs = build_shader_stream(
            MaxwellHeader::synthetic_vertex(&[(0, 0xF)], 0xF, &[]),
            &[enc_ald(0, 0x80, 3), enc_ast(0, 0x70, 3), enc_exit()],
        );
        let fs_red = build_shader_stream(
            MaxwellHeader::synthetic_fragment(&[], 0xF, false),
            &[
                enc_mov32i(0, 1.0_f32.to_bits()),
                enc_mov32i(1, 0.0_f32.to_bits()),
                enc_mov32i(2, 0.0_f32.to_bits()),
                enc_mov32i(3, 1.0_f32.to_bits()),
                enc_exit(),
            ],
        );
        bus.write_bytes(u64::from(prog_va), &vs);
        bus.write_bytes(u64::from(prog_va + 0x1000), &fs_red);

        let mut exec = MaxwellChannelExecutor::new(
            ChannelHandle::from_raw_parts(1, 20).unwrap(),
            GpuExecLimits::default(),
        )
        .unwrap();
        let mut sink = VkMaxwell3dSink::new(VkMaxwell3dSinkConfig {
            validation: true,
            ..VkMaxwell3dSinkConfig::default()
        });

        let mut pb = Vec::new();
        push_one(&mut pb, 0x0000, 0xB197);
        push_one(&mut pb, maxwell3d_reg::COLOR_MASK_BASE, 0x1111);
        push_one(&mut pb, maxwell3d_reg::RT_CONTROL, 1);
        push_inc(
            &mut pb,
            maxwell3d_reg::RT_BASE,
            &[0, rt_va, w * 4, h, 0xD5, 1 << 12, 1, 0, 0],
        );
        push_inc(
            &mut pb,
            maxwell3d_reg::ZETA_BASE,
            &[0, zeta_va, 0x0A, 1 << 12, 0],
        );
        push_inc(&mut pb, maxwell3d_reg::ZETA_SIZE_BASE, &[w, h, 1]);
        push_one(&mut pb, maxwell3d_reg::ZETA_ENABLE, 1);
        // Clear to blue (0, 0, 255, 255) and depth 0.5.
        push_inc(
            &mut pb,
            maxwell3d_reg::CLEAR_COLOR_BASE,
            &[0, 0, 1.0_f32.to_bits(), 1.0_f32.to_bits()],
        );
        push_one(&mut pb, maxwell3d_reg::CLEAR_DEPTH, 0.5_f32.to_bits());
        push_one(&mut pb, maxwell3d_reg::CLEAR_SURFACE, 0x3D);
        push_inc(
            &mut pb,
            maxwell3d_reg::VIEWPORT_TRANSFORM_BASE,
            &[
                4.0_f32.to_bits(),
                4.0_f32.to_bits(),
                0.5_f32.to_bits(),
                4.0_f32.to_bits(),
                4.0_f32.to_bits(),
                0.5_f32.to_bits(),
                0x6420,
            ],
        );
        push_inc(
            &mut pb,
            maxwell3d_reg::VIEWPORT_BASE,
            &[w << 16, h << 16, 0.0_f32.to_bits(), 1.0_f32.to_bits()],
        );
        push_inc(&mut pb, maxwell3d_reg::SCISSOR_BASE, &[1, w << 16, h << 16]);
        push_inc(&mut pb, maxwell3d_reg::PROGRAM_REGION_BASE, &[0, prog_va]);
        push_inc(&mut pb, maxwell3d_reg::PIPELINES_BASE + 0x10, &[1, 0]);
        push_inc(&mut pb, maxwell3d_reg::PIPELINES_BASE + 0x50, &[1, 0x1000]);
        push_inc(
            &mut pb,
            maxwell3d_reg::VERTEX_STREAMS_BASE,
            &[(1 << 12) | 16, 0, vb_va],
        );
        push_inc(
            &mut pb,
            maxwell3d_reg::VERTEX_STREAM_LIMITS_BASE,
            &[0, vb_va + 95],
        );
        push_one(
            &mut pb,
            maxwell3d_reg::VERTEX_ATTRIB_FORMAT_BASE,
            (7 << 27) | (0x01 << 21),
        );
        // Enable depth test Less + negative polygon offset depth bias so z=0.5 passes Less against 0.5!
        // Also enable LOGIC_OP Xor (red XOR blue = magenta with alpha 0) and PRIMITIVE_RESTART 0xFFFF!
        push_one(&mut pb, maxwell3d_reg::DEPTH_TEST_ENABLE, 1);
        push_one(&mut pb, maxwell3d_reg::DEPTH_TEST_FUNC, 0x201);
        push_one(&mut pb, maxwell3d_reg::POLYGON_OFFSET_FILL_ENABLE, 1);
        push_one(&mut pb, maxwell3d_reg::DEPTH_BIAS, (-200.0_f32).to_bits());
        push_one(&mut pb, maxwell3d_reg::LOGIC_OP_ENABLE, 1);
        push_one(&mut pb, maxwell3d_reg::LOGIC_OP_FUNC, 0x1506); // Xor
        push_one(&mut pb, maxwell3d_reg::PRIMITIVE_RESTART_ENABLE, 1);
        push_one(&mut pb, maxwell3d_reg::PRIMITIVE_RESTART_INDEX, 0xFFFF);
        // Indexed TriangleStrip (topology 5) with 7 U16 indices (format 1 = U16).
        push_inc(
            &mut pb,
            maxwell3d_reg::INDEX_BUFFER_BASE,
            &[0, ib_va, 0, ib_va + 13, 1, 0, 7],
        );
        push_one(&mut pb, maxwell3d_reg::DRAW_BEGIN, 5);
        push_one(&mut pb, maxwell3d_reg::INDEX_BUFFER_COUNT, 7);
        push_one(&mut pb, maxwell3d_reg::DRAW_END, 0);
        bus.write_words(cmd_va, &pb);
        exec.submit_gpfifo_with_3d_sink(
            WorkSeq::new(1),
            &[make_gpfifo_entry(cmd_va, pb.len())],
            &mut bus,
            &mut sink,
        )
        .unwrap();

        let fb = bus.read_bytes(u64::from(rt_va), (w * h * 4) as usize);
        let left = (w * 4) as usize;
        let mid = ((3 * w + 4) * 4) as usize;
        let right = ((w + 7) * 4) as usize;
        // Left & right triangles drew red XOR blue = (255, 0, 255, 0); middle stayed clear blue!
        assert_eq!(&fb[left..left + 4], &[255, 0, 255, 0]);
        assert_eq!(&fb[mid..mid + 4], &[0, 0, 255, 255]);
        assert_eq!(&fb[right..right + 4], &[255, 0, 255, 0]);

        let report = sink.finish().unwrap();
        assert_eq!(report.error_count, 0);
        assert_eq!(report.warning_count, 0);
    }

    #[test]
    fn w19_unscaled_viewport_respects_surface_clip_and_lower_left_origin() {
        use super::map_maxwell_unscaled_viewport;
        let upper = Maxwell3dWindowOrigin {
            mode: Maxwell3dWindowOriginMode::UpperLeft,
            flip_y: false,
        };
        let lower = Maxwell3dWindowOrigin {
            mode: Maxwell3dWindowOriginMode::LowerLeft,
            flip_y: false,
        };
        let clip_sub = Maxwell3dSurfaceClip {
            x: 2,
            y: 1,
            width: 4,
            height: 3,
        };
        let vp_u = map_maxwell_unscaled_viewport(upper, clip_sub, 8, 8).unwrap();
        assert_eq!(
            (vp_u.x, vp_u.y, vp_u.width, vp_u.height),
            (2.0, 1.0, 4.0, 3.0)
        );
        let vp_l = map_maxwell_unscaled_viewport(lower, clip_sub, 8, 8).unwrap();
        assert_eq!(
            (vp_l.x, vp_l.y, vp_l.width, vp_l.height),
            (2.0, 4.0, 4.0, -3.0)
        );
        // Zero clip (either width==0 or height==0) falls back to target dimensions and applies LowerLeft Y-flip.
        for clip_zero in [
            Maxwell3dSurfaceClip {
                x: 0,
                y: 0,
                width: 0,
                height: 0,
            },
            Maxwell3dSurfaceClip {
                x: 2,
                y: 1,
                width: 0,
                height: 4,
            },
            Maxwell3dSurfaceClip {
                x: 2,
                y: 1,
                width: 4,
                height: 0,
            },
        ] {
            let vp_fb = map_maxwell_unscaled_viewport(lower, clip_zero, 8, 6).unwrap();
            assert_eq!(
                (vp_fb.x, vp_fb.y, vp_fb.width, vp_fb.height),
                (0.0, 6.0, 8.0, -6.0)
            );
        }
        // Zero target dimension with zero clip fails closed.
        let clip_zero = Maxwell3dSurfaceClip {
            x: 0,
            y: 0,
            width: 0,
            height: 0,
        };
        assert!(map_maxwell_unscaled_viewport(upper, clip_zero, 0, 6).is_err());
    }

    fn submit_alpha_nan_pass(
        exec: &mut MaxwellChannelExecutor,
        sink: &mut VkMaxwell3dSink,
        bus: &mut SparseBus,
        cmd_va: u64,
        seq: u64,
        fs_off: u32,
        ref_bits: u32,
    ) {
        let mut pb = Vec::new();
        push_one(&mut pb, maxwell3d_reg::CLEAR_SURFACE, 0x3C);
        push_inc(&mut pb, maxwell3d_reg::PIPELINES_BASE + 0x50, &[1, fs_off]);
        push_one(&mut pb, maxwell3d_reg::ALPHA_TEST_ENABLED, 1);
        push_one(&mut pb, maxwell3d_reg::ALPHA_TEST_FUNC, 0x205); // NotEqual
        push_one(&mut pb, maxwell3d_reg::ALPHA_TEST_REF, ref_bits);
        push_one(&mut pb, maxwell3d_reg::DRAW_BEGIN, 4);
        push_one(&mut pb, maxwell3d_reg::VERTEX_BUFFER_FIRST, 0);
        push_one(&mut pb, maxwell3d_reg::VERTEX_BUFFER_COUNT, 3);
        push_one(&mut pb, maxwell3d_reg::DRAW_END, 0);
        let va = cmd_va.saturating_add(seq.saturating_mul(0x1000));
        bus.write_words(va, &pb);
        exec.submit_gpfifo_with_3d_sink(
            WorkSeq::new(seq),
            &[make_gpfifo_entry(va, pb.len())],
            bus,
            sink,
        )
        .unwrap();
    }

    #[test]
    fn rtx_w19_unscaled_viewport_lower_left_subrect_and_alpha_test_nan_discard() {
        let (w, h) = (8u32, 8u32);
        let (rt_va, vb_va, prog_va, cmd_va) = (
            0x0010_0000u32,
            0x0014_0000u32,
            0x0018_0000u32,
            0x0020_0000u64,
        );
        let mut bus = SparseBus::default();
        bus.map_zero(u64::from(rt_va), (w * h * 4) as usize);

        // Upper-half NDC triangle (y in [0, 1]). Under LowerLeft sub-rect clip (x=2,y=2,w=4,h=4),
        // y in [0, 1] maps to the TOP half of [2, 6] => rows y=2..3 (x=2..5), NOT rows y=4..5!
        let verts: Vec<u8> = [
            -1.0f32, 0.0, 0.0, 1.0, //
            1.0, 0.0, 0.0, 1.0, //
            -1.0, 2.0, 0.0, 1.0, //
        ]
        .iter()
        .flat_map(|f| f.to_le_bytes())
        .collect();
        bus.write_bytes(u64::from(vb_va), &verts);

        let vs = build_shader_stream(
            MaxwellHeader::synthetic_vertex(&[(0, 0xF)], 0xF, &[]),
            &[enc_ald(0, 0x80, 3), enc_ast(0, 0x70, 3), enc_exit()],
        );
        let fs_red = build_shader_stream(
            MaxwellHeader::synthetic_fragment(&[], 0xF, false),
            &[
                enc_mov32i(0, 1.0_f32.to_bits()),
                enc_mov32i(1, 0.0_f32.to_bits()),
                enc_mov32i(2, 0.0_f32.to_bits()),
                enc_mov32i(3, 0.5_f32.to_bits()),
                enc_exit(),
            ],
        );
        let fs_nan_alpha = build_shader_stream(
            MaxwellHeader::synthetic_fragment(&[], 0xF, false),
            &[
                enc_mov32i(0, 1.0_f32.to_bits()),
                enc_mov32i(1, 0.0_f32.to_bits()),
                enc_mov32i(2, 0.0_f32.to_bits()),
                enc_mov32i(3, f32::NAN.to_bits()),
                enc_exit(),
            ],
        );
        bus.write_bytes(u64::from(prog_va), &vs);
        bus.write_bytes(u64::from(prog_va + 0x1000), &fs_red);
        bus.write_bytes(u64::from(prog_va + 0x2000), &fs_nan_alpha);

        let mut exec = MaxwellChannelExecutor::new(
            ChannelHandle::from_raw_parts(1, 21).unwrap(),
            GpuExecLimits::default(),
        )
        .unwrap();
        let mut sink = VkMaxwell3dSink::new(VkMaxwell3dSinkConfig {
            validation: true,
            ..VkMaxwell3dSinkConfig::default()
        });

        // Pass 1: VIEWPORT_SCALE_OFFSET_ENABLED=0 + LowerLeft + sub-rect SURFACE_CLIP (x=2,y=2,w=4,h=4).
        let mut pb = Vec::new();
        push_one(&mut pb, 0x0000, 0xB197);
        push_one(&mut pb, maxwell3d_reg::COLOR_MASK_BASE, 0x1111);
        push_one(&mut pb, maxwell3d_reg::RT_CONTROL, 1);
        push_inc(
            &mut pb,
            maxwell3d_reg::RT_BASE,
            &[0, rt_va, w * 4, h, 0xD5, 1 << 12, 1, 0, 0],
        );
        push_inc(
            &mut pb,
            maxwell3d_reg::CLEAR_COLOR_BASE,
            &[0, 0, 1.0_f32.to_bits(), 1.0_f32.to_bits()],
        );
        push_one(&mut pb, maxwell3d_reg::CLEAR_SURFACE, 0x3C);
        push_one(&mut pb, maxwell3d_reg::WINDOW_ORIGIN, 1); // LowerLeft
        push_inc(
            &mut pb,
            maxwell3d_reg::SURFACE_CLIP_HORIZONTAL,
            &[(4 << 16) | 2, (4 << 16) | 2],
        );
        push_one(&mut pb, maxwell3d_reg::VIEWPORT_SCALE_OFFSET_ENABLED, 0);
        push_inc(&mut pb, maxwell3d_reg::SCISSOR_BASE, &[1, w << 16, h << 16]);
        push_inc(&mut pb, maxwell3d_reg::PROGRAM_REGION_BASE, &[0, prog_va]);
        push_inc(&mut pb, maxwell3d_reg::PIPELINES_BASE + 0x10, &[1, 0]);
        push_inc(&mut pb, maxwell3d_reg::PIPELINES_BASE + 0x50, &[1, 0x1000]);
        push_inc(
            &mut pb,
            maxwell3d_reg::VERTEX_STREAMS_BASE,
            &[(1 << 12) | 16, 0, vb_va],
        );
        push_inc(
            &mut pb,
            maxwell3d_reg::VERTEX_STREAM_LIMITS_BASE,
            &[0, vb_va + 47],
        );
        push_one(
            &mut pb,
            maxwell3d_reg::VERTEX_ATTRIB_FORMAT_BASE,
            (7 << 27) | (0x01 << 21),
        );
        push_one(&mut pb, maxwell3d_reg::DRAW_BEGIN, 4);
        push_one(&mut pb, maxwell3d_reg::VERTEX_BUFFER_FIRST, 0);
        push_one(&mut pb, maxwell3d_reg::VERTEX_BUFFER_COUNT, 3);
        push_one(&mut pb, maxwell3d_reg::DRAW_END, 0);
        bus.write_words(cmd_va, &pb);
        exec.submit_gpfifo_with_3d_sink(
            WorkSeq::new(1),
            &[make_gpfifo_entry(cmd_va, pb.len())],
            &mut bus,
            &mut sink,
        )
        .unwrap();
        let fb = bus.read_bytes(u64::from(rt_va), (w * h * 4) as usize);
        let px = |x: u32, y: u32| -> [u8; 4] {
            let off = ((y * w + x) * 4) as usize;
            [fb[off], fb[off + 1], fb[off + 2], fb[off + 3]]
        };
        assert_eq!(
            px(2, 2)[0],
            255,
            "LowerLeft top-left of sub-rect must be red"
        );
        assert_eq!(
            px(2, 5),
            [0, 0, 255, 255],
            "LowerLeft bottom of sub-rect must stay blue"
        );
        assert_eq!(
            px(0, 0),
            [0, 0, 255, 255],
            "outside sub-rect must stay blue"
        );

        // Pass 2 & 3 (B2 on physical AMD RX 9070 XT): both alpha=NaN and ref=NaN under NotEqual
        // must discard all fragments despite LLPC nnan fast-math.
        for (seq, fs_off, ref_bits) in [
            (2u64, 0x2000u32, 0.5_f32.to_bits()),
            (3u64, 0x1000u32, f32::NAN.to_bits()),
        ] {
            submit_alpha_nan_pass(
                &mut exec, &mut sink, &mut bus, cmd_va, seq, fs_off, ref_bits,
            );
            let fb_nan = bus.read_bytes(u64::from(rt_va), (w * h * 4) as usize);
            let off = ((2 * w + 2) * 4) as usize;
            assert_eq!(
                &fb_nan[off..off + 4],
                &[0, 0, 255, 255],
                "NaN alpha-test must discard on GPU (seq={seq})"
            );
        }

        let report = sink.finish().unwrap();
        assert_eq!(report.error_count, 0);
        assert_eq!(report.warning_count, 0);
    }

    #[test]
    fn rtx_d14_1_omap_depth_quantizes_on_emulated_d24_and_depth_bias_fails_closed() {
        let (w, h) = (4u32, 4u32);
        let (rt_va, zeta_va, vb_va, prog_va, cmd_va) = (
            0x0010_0000u32,
            0x0012_0000u32,
            0x0014_0000u32,
            0x0018_0000u32,
            0x0020_0000u64,
        );
        let mut bus = SparseBus::default();
        bus.map_zero(u64::from(rt_va), (w * h * 4) as usize);
        bus.map_zero(u64::from(zeta_va), (w * h * 4) as usize);
        let verts: Vec<u8> = [
            -1.0f32, -1.0, 0.9, 1.0, //
            3.0, -1.0, 0.9, 1.0, //
            -1.0, 3.0, 0.9, 1.0, //
        ]
        .iter()
        .flat_map(|f| f.to_le_bytes())
        .collect();
        bus.write_bytes(u64::from(vb_va), &verts);

        let vs = build_shader_stream(
            MaxwellHeader::synthetic_vertex(&[(0, 0xF)], 0xF, &[]),
            &[enc_ald(0, 0x80, 3), enc_ast(0, 0x70, 3), enc_exit()],
        );
        // FS writes explicit non-pow2 FragDepth = 0.3 (vertex Z is 0.9, proving FragCoord.z prologue was omitted!).
        let mut fs_hdr = MaxwellHeader::synthetic_fragment(&[], 0xF, false);
        fs_hdr[76..80].copy_from_slice(&0x02u32.to_le_bytes()); // omap_depth = 1
        let fs_omap_depth = build_shader_stream(
            fs_hdr,
            &[
                enc_mov32i(0, 1.0_f32.to_bits()),
                enc_mov32i(1, 0.0_f32.to_bits()),
                enc_mov32i(2, 0.0_f32.to_bits()),
                enc_mov32i(3, 1.0_f32.to_bits()),
                enc_mov32i(5, 0.3_f32.to_bits()),
                enc_exit(),
            ],
        );
        bus.write_bytes(u64::from(prog_va), &vs);
        bus.write_bytes(u64::from(prog_va + 0x1000), &fs_omap_depth);

        let mut exec = MaxwellChannelExecutor::new(
            ChannelHandle::from_raw_parts(1, 22).unwrap(),
            GpuExecLimits::default(),
        )
        .unwrap();
        let mut sink = VkMaxwell3dSink::new_with_d24_unorm_s8(
            VkMaxwell3dSinkConfig {
                validation: true,
                ..VkMaxwell3dSinkConfig::default()
            },
            false,
        );

        // Pass 1: Clear D24 (0x14) to 0.3 + draw explicit omap_depth=0.3 with EQUAL -> must pass all 16 px.
        let mut pb = Vec::new();
        push_one(&mut pb, 0x0000, 0xB197);
        push_bind_rt0(&mut pb, u64::from(rt_va), w * 4, h, 0xD5, 1 << 12);
        push_inc(
            &mut pb,
            maxwell3d_reg::ZETA_BASE,
            &[0, zeta_va, 0x14, 1 << 12],
        );
        push_inc(&mut pb, maxwell3d_reg::ZETA_SIZE_BASE, &[w, h, 1]);
        push_one(&mut pb, maxwell3d_reg::ZETA_ENABLE, 1);
        push_bind_viewport(&mut pb, w, h);
        push_programs_and_vb(
            &mut pb,
            u64::from(prog_va),
            0,
            0x1000,
            u64::from(vb_va),
            verts.len(),
            16,
        );
        push_one(&mut pb, maxwell3d_reg::COLOR_MASK_BASE, 0x1111);
        push_one(
            &mut pb,
            maxwell3d_reg::VERTEX_ATTRIB_FORMAT_BASE,
            (7 << 27) | (0x01 << 21),
        );
        push_inc(
            &mut pb,
            maxwell3d_reg::CLEAR_COLOR_BASE,
            &[0, 0, 0, 1.0_f32.to_bits()],
        );
        push_one(&mut pb, maxwell3d_reg::CLEAR_DEPTH, 0.3_f32.to_bits());
        push_one(&mut pb, maxwell3d_reg::CLEAR_SURFACE, 0x3D);
        push_one(&mut pb, maxwell3d_reg::DEPTH_TEST_ENABLE, 1);
        push_one(&mut pb, maxwell3d_reg::DEPTH_WRITE_ENABLE, 1);
        push_one(&mut pb, maxwell3d_reg::DEPTH_TEST_FUNC, 0x202); // Equal
        push_one(&mut pb, maxwell3d_reg::DRAW_BEGIN, 4);
        push_one(&mut pb, maxwell3d_reg::VERTEX_BUFFER_FIRST, 0);
        push_one(&mut pb, maxwell3d_reg::VERTEX_BUFFER_COUNT, 3);
        push_one(&mut pb, maxwell3d_reg::DRAW_END, 0);
        bus.write_words(cmd_va, &pb);
        exec.submit_gpfifo_with_3d_sink(
            WorkSeq::new(1),
            &[make_gpfifo_entry(cmd_va, pb.len())],
            &mut bus,
            &mut sink,
        )
        .unwrap();
        assert!(sink.is_d24_emulated_via_d32());
        assert_eq!(bus.read_bytes(u64::from(rt_va), 4), [255, 0, 0, 255]);
        let z_word = u32::from_le_bytes(bus.read_bytes(u64::from(zeta_va), 4).try_into().unwrap());
        // 0x14 is S8Z24 (z24 in high 24 bits [31:8]).
        assert_eq!(z_word >> 8, super::f32_to_z24(0.3_f32));

        // Pass 2: Enabling POLYGON_OFFSET_FILL on emulated D24 MUST fail closed.
        let mut pb_bias = Vec::new();
        push_one(&mut pb_bias, maxwell3d_reg::POLYGON_OFFSET_FILL_ENABLE, 1);
        push_one(&mut pb_bias, maxwell3d_reg::DEPTH_BIAS, 2.0_f32.to_bits());
        push_one(&mut pb_bias, maxwell3d_reg::DRAW_BEGIN, 4);
        push_one(&mut pb_bias, maxwell3d_reg::VERTEX_BUFFER_FIRST, 0);
        push_one(&mut pb_bias, maxwell3d_reg::VERTEX_BUFFER_COUNT, 3);
        push_one(&mut pb_bias, maxwell3d_reg::DRAW_END, 0);
        let bias_pb_va = cmd_va + 0x1000;
        bus.write_words(bias_pb_va, &pb_bias);
        let err = exec
            .submit_gpfifo_with_3d_sink(
                WorkSeq::new(2),
                &[make_gpfifo_entry(bias_pb_va, pb_bias.len())],
                &mut bus,
                &mut sink,
            )
            .unwrap_err();
        assert_eq!(
            err,
            GpuExecError::UnsupportedOp {
                op: "maxwell3d_depth_bias_unsupported_on_emulated_d24"
            }
        );

        let report = sink.finish().unwrap();
        assert_eq!(report.error_count, 0);
        assert_eq!(report.warning_count, 0);
    }

    #[test]
    fn w20a_unit_rasterizer_flip_y_viewport_clip_control_frag_coord_and_depth_bounds_norm() {
        use viberden_gpu_core::{Maxwell3dDepthState, Maxwell3dViewportClipControl};
        use viberden_shader::AttrId;

        let upper = Maxwell3dWindowOrigin {
            mode: Maxwell3dWindowOriginMode::UpperLeft,
            flip_y: false,
        };
        let upper_flip = Maxwell3dWindowOrigin {
            mode: Maxwell3dWindowOriginMode::UpperLeft,
            flip_y: true,
        };
        let clamp_on = Maxwell3dViewportClipControl::from_raw(2 << 11); // FrustumXY
        let clamp_off = Maxwell3dViewportClipControl::default(); // FrustumXYZ
        let clamp_bad = Maxwell3dViewportClipControl::from_raw(7 << 11);

        // flip_y inverts FrontFace CW <-> CCW; geometry_clip maps to depth_clamp_enable.
        let rs_ccw =
            super::map_draw_rasterizer_state(true, 0x0405, 0x0901, upper, clamp_off).unwrap();
        assert_eq!(rs_ccw.front_face, FrontFace::CounterClockwise);
        assert!(!rs_ccw.depth_clamp_enable);
        let rs_ccw_flip =
            super::map_draw_rasterizer_state(true, 0x0405, 0x0901, upper_flip, clamp_on).unwrap();
        assert_eq!(rs_ccw_flip.front_face, FrontFace::Clockwise);
        assert!(rs_ccw_flip.depth_clamp_enable);
        let rs_clockwise_flipped =
            super::map_draw_rasterizer_state(true, 0x0405, 0x0900, upper_flip, clamp_off).unwrap();
        assert_eq!(rs_clockwise_flipped.front_face, FrontFace::CounterClockwise);
        assert!(!rs_clockwise_flipped.depth_clamp_enable);
        assert_eq!(
            super::map_draw_rasterizer_state(false, 0x0405, 0x0901, upper, clamp_bad),
            Err(GpuExecError::UnsupportedOp {
                op: "maxwell3d_viewport_clip_control"
            })
        );

        // map_maxwell_viewport uses clip range (NOT transform scale_z/translate_z) and honors min_z_zero_max_z_one.
        let mut vp = Maxwell3dViewportSnapshot {
            scale: [4.0, 4.0, 0.5],
            translate: [4.0, 4.0, 0.5],
            clip: CoreViewport {
                x: 0,
                width: 8,
                y: 0,
                height: 8,
                depth_near_bits: 0.25_f32.to_bits(),
                depth_far_bits: 0.75_f32.to_bits(),
                clip_control: clamp_on,
            },
        };
        let clip_8 = Maxwell3dSurfaceClip {
            x: 0,
            width: 8,
            y: 0,
            height: 8,
        };
        let mapped = map_maxwell_viewport(&vp, upper, clip_8).unwrap();
        assert_eq!(mapped.min_depth, 0.25);
        assert_eq!(mapped.max_depth, 0.75);
        vp.clip.clip_control.min_z_zero_max_z_one = true;
        let mapped_01 = map_maxwell_viewport(&vp, upper, clip_8).unwrap();
        assert_eq!(mapped_01.min_depth, 0.0);
        assert_eq!(mapped_01.max_depth, 1.0);
        // When depth clamp is disabled (FrustumXYZ), min_z_zero_max_z_one must NOT overwrite
        // the viewport Z transform range [depth_near, depth_far].
        vp.clip.depth_near_bits = 0.25_f32.to_bits();
        vp.clip.depth_far_bits = 0.50_f32.to_bits();
        vp.clip.clip_control = clamp_off;
        vp.clip.clip_control.min_z_zero_max_z_one = true;
        let mapped_clamp_off = map_maxwell_viewport(&vp, upper, clip_8).unwrap();
        assert_eq!(mapped_clamp_off.min_depth, 0.25);
        assert_eq!(mapped_clamp_off.max_depth, 0.50);

        // D-W18-3: map_draw_depth_state zeroes bounds bits when bounds_test_enable is false.
        let ds_off = super::map_draw_depth_state(Maxwell3dDepthState {
            test_enable: true,
            write_enable: true,
            compare_func: 0x201,
            bounds_test_enable: false,
            bounds_min_bits: f32::NAN.to_bits(),
            bounds_max_bits: 2.0_f32.to_bits(),
        })
        .unwrap();
        assert_eq!(ds_off.min_depth_bounds_bits, 0);
        assert_eq!(ds_off.max_depth_bounds_bits, 0);
        let ds_on = super::map_draw_depth_state(Maxwell3dDepthState {
            test_enable: true,
            write_enable: true,
            compare_func: 0x201,
            bounds_test_enable: true,
            bounds_min_bits: 0.25_f32.to_bits(),
            bounds_max_bits: 0.75_f32.to_bits(),
        })
        .unwrap();
        assert_eq!(ds_on.min_depth_bounds_bits, 0.25_f32.to_bits());
        assert_eq!(ds_on.max_depth_bounds_bits, 0.75_f32.to_bits());

        // resolve_lower_left_frag_coord_height_bits covers UpperLeft, Position(0)-only, scaled, and unscaled.
        let mut cmd = sample_draw_snapshot(Maxwell3dRenderTarget {
            slot: 0,
            address: GpuVAddr::new(0x1000),
            width: 16,
            height: 4,
            depth: 1,
            format: 0xD5,
            layout: Maxwell3dSurfaceLayout::Linear,
            range: viberden_gpu_core::pipeline::GpuVAddrRange::new(
                GpuVAddr::new(0x1000),
                ByteLen::new(64),
            )
            .unwrap(),
        });
        assert_eq!(
            super::resolve_lower_left_frag_coord_height_bits(&cmd, 12, &[AttrId::Position(1)]),
            Ok(None)
        );
        cmd.window_origin.mode = Maxwell3dWindowOriginMode::LowerLeft;
        assert_eq!(
            super::resolve_lower_left_frag_coord_height_bits(&cmd, 12, &[AttrId::Position(0)]),
            Ok(None)
        );
        cmd.surface_clip = Maxwell3dSurfaceClip {
            x: 0,
            width: 8,
            y: 0,
            height: 10,
        };
        assert_eq!(
            super::resolve_lower_left_frag_coord_height_bits(&cmd, 12, &[AttrId::Position(1)]),
            Ok(Some(10.0_f32.to_bits()))
        );
        cmd.surface_clip.height = 0;
        assert_eq!(
            super::resolve_lower_left_frag_coord_height_bits(&cmd, 12, &[AttrId::Position(1)]),
            Ok(Some(12.0_f32.to_bits()))
        );
        cmd.viewport_scale_offset_enable = false;
        assert_eq!(
            super::resolve_lower_left_frag_coord_height_bits(&cmd, 12, &[AttrId::Position(1)]),
            Ok(Some(12.0_f32.to_bits()))
        );
        cmd.surface_clip = Maxwell3dSurfaceClip {
            x: 2,
            width: 4,
            y: 3,
            height: 4,
        };
        assert_eq!(
            super::resolve_lower_left_frag_coord_height_bits(&cmd, 12, &[AttrId::Position(1)]),
            Ok(Some(10.0_f32.to_bits())) // 2 * 3 + 4
        );
    }

    #[test]
    fn rtx_w20a_depth_clamp_clip_range_and_omap_depth() {
        let (w, h) = (4u32, 4u32);
        let (rt_va, zeta_va, vb_va, prog_va, cmd_va) = (
            0x0010_0000u32,
            0x0012_0000u32,
            0x0014_0000u32,
            0x0018_0000u32,
            0x0020_0000u64,
        );
        let mut bus = SparseBus::default();
        bus.map_zero(u64::from(rt_va), (w * h * 4) as usize);
        bus.map_zero(u64::from(zeta_va), (w * h * 4) as usize);
        // Tri 0 (v0..3): z_ndc = -0.5 (past near); Tri 1 (v3..6): z_ndc = +1.5 (past far); Tri 2 (v6..9): z_ndc = 0.5.
        let verts: Vec<u8> = [
            -1.0f32, -1.0, -0.5, 1.0, 3.0, -1.0, -0.5, 1.0, -1.0, 3.0, -0.5, 1.0, //
            -1.0, -1.0, 1.5, 1.0, 3.0, -1.0, 1.5, 1.0, -1.0, 3.0, 1.5, 1.0, //
            -1.0, -1.0, 0.5, 1.0, 3.0, -1.0, 0.5, 1.0, -1.0, 3.0, 0.5, 1.0, //
        ]
        .iter()
        .flat_map(|f| f.to_le_bytes())
        .collect();
        bus.write_bytes(u64::from(vb_va), &verts);

        let vs = build_shader_stream(
            MaxwellHeader::synthetic_vertex(&[(0, 0xF)], 0xF, &[]),
            &[enc_ald(0, 0x80, 3), enc_ast(0, 0x70, 3), enc_exit()],
        );
        let fs_plain = build_shader_stream(
            MaxwellHeader::synthetic_fragment(&[], 0xF, false),
            &[
                enc_mov32i(0, 1.0_f32.to_bits()),
                enc_mov32i(1, 0),
                enc_mov32i(2, 0),
                enc_mov32i(3, 1.0_f32.to_bits()),
                enc_exit(),
            ],
        );
        // FS writing explicit FragDepth = 0.05 (below clip min_z 0.25) -> must clamp to 0.25.
        let mut fs_omap_hdr = MaxwellHeader::synthetic_fragment(&[], 0xF, false);
        fs_omap_hdr[76..80].copy_from_slice(&0x02u32.to_le_bytes()); // omap_depth = 1
        let fs_omap_lo = build_shader_stream(
            fs_omap_hdr,
            &[
                enc_mov32i(0, 0),
                enc_mov32i(1, 1.0_f32.to_bits()),
                enc_mov32i(2, 0),
                enc_mov32i(3, 1.0_f32.to_bits()),
                enc_mov32i(5, 0.05_f32.to_bits()),
                enc_exit(),
            ],
        );
        bus.write_bytes(u64::from(prog_va), &vs);
        bus.write_bytes(u64::from(prog_va + 0x1000), &fs_plain);
        bus.write_bytes(u64::from(prog_va + 0x2000), &fs_omap_lo);

        let mut exec = MaxwellChannelExecutor::new(
            ChannelHandle::from_raw_parts(1, 31).unwrap(),
            GpuExecLimits::default(),
        )
        .unwrap();
        let mut sink = VkMaxwell3dSink::new(VkMaxwell3dSinkConfig {
            validation: true,
            ..VkMaxwell3dSinkConfig::default()
        });
        let mut seq = 1u64;
        let mut submit = |pb: &[u32], bus: &mut SparseBus, sink: &mut VkMaxwell3dSink| {
            bus.write_words(cmd_va, pb);
            exec.submit_gpfifo_with_3d_sink(
                WorkSeq::new(seq),
                &[make_gpfifo_entry(cmd_va, pb.len())],
                bus,
                sink,
            )
            .unwrap();
            seq += 1;
        };

        // Init RT0 + S8Z24 (0x14, exercises D-Δ14-1 on AMD) + clip range [0.25, 0.75] != transform [0.0, 1.0].
        let mut pb = Vec::new();
        push_one(&mut pb, 0x0000, 0xB197);
        push_bind_rt0(&mut pb, u64::from(rt_va), w * 4, h, 0xD5, 1 << 12);
        push_inc(
            &mut pb,
            maxwell3d_reg::ZETA_BASE,
            &[0, zeta_va, 0x14, 1 << 12, 0],
        );
        push_inc(&mut pb, maxwell3d_reg::ZETA_SIZE_BASE, &[w, h, 1]);
        push_one(&mut pb, maxwell3d_reg::ZETA_ENABLE, 1);
        push_inc(
            &mut pb,
            maxwell3d_reg::VIEWPORT_TRANSFORM_BASE,
            &[
                2.0_f32.to_bits(),
                2.0_f32.to_bits(),
                1.0_f32.to_bits(), // transform z range = [0.0, 1.0]
                2.0_f32.to_bits(),
                2.0_f32.to_bits(),
                0.0_f32.to_bits(),
            ],
        );
        push_inc(
            &mut pb,
            maxwell3d_reg::VIEWPORT_BASE,
            &[w << 16, h << 16, 0.25_f32.to_bits(), 0.75_f32.to_bits()],
        );
        push_inc(&mut pb, maxwell3d_reg::SCISSOR_BASE, &[1, w << 16, h << 16]);
        push_programs_and_vb(
            &mut pb,
            u64::from(prog_va),
            0,
            0x1000,
            u64::from(vb_va),
            verts.len(),
            16,
        );
        push_one(&mut pb, maxwell3d_reg::COLOR_MASK_BASE, 0x1111);
        push_one(
            &mut pb,
            maxwell3d_reg::VERTEX_ATTRIB_FORMAT_BASE,
            (7 << 27) | (0x01 << 21),
        );
        push_one(&mut pb, maxwell3d_reg::DEPTH_TEST_ENABLE, 1);
        push_one(&mut pb, maxwell3d_reg::DEPTH_WRITE_ENABLE, 1);
        push_one(&mut pb, maxwell3d_reg::DEPTH_TEST_FUNC, 0x207); // Always
        // Enable depth clamp (FrustumXY = 2 << 11) and draw past-near quad -> clamped to 0.25.
        push_one(&mut pb, maxwell3d_reg::VIEWPORT_CLIP_CONTROL, 2 << 11);
        push_one(&mut pb, maxwell3d_reg::CLEAR_DEPTH, 0.5_f32.to_bits());
        push_one(&mut pb, maxwell3d_reg::CLEAR_SURFACE, 0x3D);
        let push_draw = |words: &mut Vec<u32>, first: u32| {
            push_one(words, maxwell3d_reg::DRAW_BEGIN, 4);
            push_one(words, maxwell3d_reg::VERTEX_BUFFER_FIRST, first);
            push_one(words, maxwell3d_reg::VERTEX_BUFFER_COUNT, 3);
            push_one(words, maxwell3d_reg::DRAW_END, 0);
        };
        push_draw(&mut pb, 0);
        submit(&pb, &mut bus, &mut sink);
        let read_z24 = |b: &SparseBus| {
            u32::from_le_bytes(b.read_bytes(u64::from(zeta_va), 4).try_into().unwrap()) >> 8
        };
        assert_eq!(read_z24(&bus), super::f32_to_z24(0.25_f32));

        // Draw past-far quad -> clamped to 0.75 (clip range, NOT transform's 1.0!).
        let mut pb_far = Vec::new();
        push_draw(&mut pb_far, 3);
        submit(&pb_far, &mut bus, &mut sink);
        assert_eq!(read_z24(&bus), super::f32_to_z24(0.75_f32));

        // Shader-written omap_depth = 0.05 with depth clamp on -> clamped to clip min_z 0.25.
        let mut pb_omap = Vec::new();
        push_inc(
            &mut pb_omap,
            maxwell3d_reg::PIPELINES_BASE + 0x50,
            &[1, 0x2000],
        );
        push_draw(&mut pb_omap, 6);
        submit(&pb_omap, &mut bus, &mut sink);
        assert_eq!(read_z24(&bus), super::f32_to_z24(0.25_f32));

        let report = sink.finish().unwrap();
        assert_eq!(report.error_count, 0);
        assert_eq!(report.warning_count, 0);
    }

    #[test]
    fn rtx_w20a_window_origin_flip_y_and_lower_left_frag_coord() {
        let (w, h) = (4u32, 4u32);
        let (rt_va, vb_va, prog_va, cmd_va) = (
            0x0010_0000u32,
            0x0014_0000u32,
            0x0018_0000u32,
            0x0020_0000u64,
        );
        let mut bus = SparseBus::default();
        bus.map_zero(u64::from(rt_va), (w * h * 4) as usize);
        // Tri 0 (v0..3): CCW triangle covering upper clip half (y in [0.0, 1.0]).
        // Tri 1 (v3..6): full-screen triangle for FragCoord.y readout.
        let verts: Vec<u8> = [
            -1.0f32, 0.0, 0.0, 1.0, 3.0, 0.0, 0.0, 1.0, -1.0, 2.0, 0.0, 1.0, //
            -1.0, -1.0, 0.0, 1.0, 3.0, -1.0, 0.0, 1.0, -1.0, 3.0, 0.0, 1.0, //
        ]
        .iter()
        .flat_map(|f| f.to_le_bytes())
        .collect();
        bus.write_bytes(u64::from(vb_va), &verts);

        let vs = build_shader_stream(
            MaxwellHeader::synthetic_vertex(&[(0, 0xF)], 0xF, &[]),
            &[enc_ald(0, 0x80, 3), enc_ast(0, 0x70, 3), enc_exit()],
        );
        let fs_green = build_shader_stream(
            MaxwellHeader::synthetic_fragment(&[], 0xF, false),
            &[
                enc_mov32i(0, 0),
                enc_mov32i(1, 1.0_f32.to_bits()),
                enc_mov32i(2, 0),
                enc_mov32i(3, 1.0_f32.to_bits()),
                enc_exit(),
            ],
        );
        // FS outputs FragCoord.y * 0.25 in R channel (IPA 0x74 -> R0, MOV32I R4=0.25, FMUL R0, R0, R4).
        let ipa_y = (0xE000u64 << 48) | (0x74u64 << 28) | (7u64 << 16) | (255u64 << 8);
        let fmul_r0_r4 = (0x5C68u64 << 48) | (4u64 << 20) | (7u64 << 16);
        let fs_fc_y = build_shader_stream(
            MaxwellHeader::synthetic_fragment(&[], 0xF, false),
            &[
                ipa_y,
                enc_mov32i(4, 0.25_f32.to_bits()),
                fmul_r0_r4,
                enc_mov32i(1, 0),
                enc_mov32i(2, 0),
                enc_mov32i(3, 1.0_f32.to_bits()),
                enc_exit(),
            ],
        );
        bus.write_bytes(u64::from(prog_va), &vs);
        bus.write_bytes(u64::from(prog_va + 0x1000), &fs_green);
        bus.write_bytes(u64::from(prog_va + 0x2000), &fs_fc_y);

        let mut exec = MaxwellChannelExecutor::new(
            ChannelHandle::from_raw_parts(1, 32).unwrap(),
            GpuExecLimits::default(),
        )
        .unwrap();
        let mut sink = VkMaxwell3dSink::new(VkMaxwell3dSinkConfig {
            validation: true,
            ..VkMaxwell3dSinkConfig::default()
        });

        // Pass 1: deko3d DkOrigin_LowerLeft -> WINDOW_ORIGIN = flip_y(0x10), scale_y = +H/2,
        // GL_CULL_TEST_ENABLED=1, GL_CULL_FACE=Back, GL_FRONT_FACE=CCW.
        // Clip y=+1 lands on the LAST row (y=3), and CCW tri is still FRONT (drawn, not culled)!
        let mut pb = Vec::new();
        push_one(&mut pb, 0x0000, 0xB197);
        push_bind_rt0(&mut pb, u64::from(rt_va), w * 4, h, 0xD5, 1 << 12);
        push_bind_viewport(&mut pb, w, h);
        push_inc(&mut pb, maxwell3d_reg::SCISSOR_BASE, &[1, w << 16, h << 16]);
        push_one(&mut pb, maxwell3d_reg::WINDOW_ORIGIN, 1 << 4); // UpperLeft + flip_y
        push_one(&mut pb, maxwell3d_reg::GL_CULL_TEST_ENABLED, 1);
        push_one(&mut pb, maxwell3d_reg::GL_CULL_FACE, 0x0405); // Back
        push_one(&mut pb, maxwell3d_reg::GL_FRONT_FACE, 0x0901); // CCW
        push_programs_and_vb(
            &mut pb,
            u64::from(prog_va),
            0,
            0x1000,
            u64::from(vb_va),
            verts.len(),
            16,
        );
        push_one(&mut pb, maxwell3d_reg::COLOR_MASK_BASE, 0x1111);
        push_one(
            &mut pb,
            maxwell3d_reg::VERTEX_ATTRIB_FORMAT_BASE,
            (7 << 27) | (0x01 << 21),
        );
        push_one(&mut pb, maxwell3d_reg::DRAW_BEGIN, 4);
        push_one(&mut pb, maxwell3d_reg::VERTEX_BUFFER_FIRST, 0);
        push_one(&mut pb, maxwell3d_reg::VERTEX_BUFFER_COUNT, 3);
        push_one(&mut pb, maxwell3d_reg::DRAW_END, 0);
        bus.write_words(cmd_va, &pb);
        exec.submit_gpfifo_with_3d_sink(
            WorkSeq::new(1),
            &[make_gpfifo_entry(cmd_va, pb.len())],
            &mut bus,
            &mut sink,
        )
        .unwrap();
        let fb = bus.read_bytes(u64::from(rt_va), (w * h * 4) as usize);
        let px = |buf: &[u8], x: u32, y: u32| -> [u8; 4] {
            let off = ((y * w + x) * 4) as usize;
            [buf[off], buf[off + 1], buf[off + 2], buf[off + 3]]
        };
        assert_eq!(
            px(&fb, 2, 3),
            [0, 255, 0, 255],
            "clip y=+1 must hit last row"
        );
        assert_eq!(px(&fb, 2, 0), [0, 0, 0, 0], "row 0 must stay untouched");

        // Pass 2: WINDOW_ORIGIN = LowerLeft (mode=1, flip_y=0), FS reads FragCoord.y / 4.0.
        // Top row (y=0) observes 3.5/4.0 = 0.875 (~223); bottom row (y=3) observes 0.5/4.0 = 0.125 (~32).
        let mut pb2 = Vec::new();
        push_one(&mut pb2, maxwell3d_reg::GL_CULL_TEST_ENABLED, 0);
        push_one(&mut pb2, maxwell3d_reg::WINDOW_ORIGIN, 1); // LowerLeft
        push_one(&mut pb2, maxwell3d_reg::SURFACE_CLIP_HORIZONTAL, w << 16);
        push_one(&mut pb2, maxwell3d_reg::SURFACE_CLIP_VERTICAL, h << 16);
        push_inc(&mut pb2, maxwell3d_reg::PIPELINES_BASE + 0x50, &[1, 0x2000]);
        push_one(&mut pb2, maxwell3d_reg::DRAW_BEGIN, 4);
        push_one(&mut pb2, maxwell3d_reg::VERTEX_BUFFER_FIRST, 3);
        push_one(&mut pb2, maxwell3d_reg::VERTEX_BUFFER_COUNT, 3);
        push_one(&mut pb2, maxwell3d_reg::DRAW_END, 0);
        bus.write_words(cmd_va + 0x1000, &pb2);
        exec.submit_gpfifo_with_3d_sink(
            WorkSeq::new(2),
            &[make_gpfifo_entry(cmd_va + 0x1000, pb2.len())],
            &mut bus,
            &mut sink,
        )
        .unwrap();
        let fb2 = bus.read_bytes(u64::from(rt_va), (w * h * 4) as usize);
        let top_r = px(&fb2, 1, 0)[0];
        let bot_r = px(&fb2, 1, 3)[0];
        assert!(
            (220..=226).contains(&top_r),
            "LowerLeft top row FragCoord.y/4 expected ~223, got {top_r}"
        );
        assert!(
            (30..=34).contains(&bot_r),
            "LowerLeft bottom row FragCoord.y/4 expected ~32, got {bot_r}"
        );

        let report = sink.finish().unwrap();
        assert_eq!(report.error_count, 0);
        assert_eq!(report.warning_count, 0);
    }

    #[test]
    fn rtx_w20a_emulated_d24_depth_clamp_equal_and_less() {
        let (w, h) = (4u32, 4u32);
        let (rt_va, zeta_va, vb_va, prog_va) = (
            0x0010_0000u32,
            0x0012_0000u32,
            0x0014_0000u32,
            0x0018_0000u32,
        );
        let cmd_va = 0x0020_0000u64;
        let mut bus = SparseBus::default();
        bus.map_zero(u64::from(rt_va), (w * h * 4) as usize);
        bus.map_zero(u64::from(zeta_va), (w * h * 4) as usize);
        // Tri 0 (v0..3): z_ndc = -0.5 (past near); Tri 1 (v3..6): z_ndc = +1.5 (past far); Tri 2 (v6..9): z_ndc = 0.5.
        let verts: Vec<u8> = [
            -1.0f32, -1.0, -0.5, 1.0, 3.0, -1.0, -0.5, 1.0, -1.0, 3.0, -0.5, 1.0, //
            -1.0, -1.0, 1.5, 1.0, 3.0, -1.0, 1.5, 1.0, -1.0, 3.0, 1.5, 1.0, //
            -1.0, -1.0, 0.5, 1.0, 3.0, -1.0, 0.5, 1.0, -1.0, 3.0, 0.5, 1.0, //
        ]
        .iter()
        .flat_map(|f| f.to_le_bytes())
        .collect();
        bus.write_bytes(u64::from(vb_va), &verts);

        let vs = build_shader_stream(
            MaxwellHeader::synthetic_vertex(&[(0, 0xF)], 0xF, &[]),
            &[enc_ald(0, 0x80, 3), enc_ast(0, 0x70, 3), enc_exit()],
        );
        let build_fs = |omap_z: Option<f32>| {
            let mut hdr = MaxwellHeader::synthetic_fragment(&[], 0xF, false);
            let mut body = vec![
                enc_mov32i(0, 0),
                enc_mov32i(1, 1.0_f32.to_bits()),
                enc_mov32i(2, 0),
                enc_mov32i(3, 1.0_f32.to_bits()),
            ];
            if let Some(z) = omap_z {
                hdr[76..80].copy_from_slice(&0x02u32.to_le_bytes()); // omap_depth = 1
                body.push(enc_mov32i(5, z.to_bits()));
            }
            body.push(enc_exit());
            build_shader_stream(hdr, &body)
        };
        bus.write_bytes(u64::from(prog_va), &vs);
        bus.write_bytes(u64::from(prog_va + 0x1000), &build_fs(None));
        bus.write_bytes(u64::from(prog_va + 0x2000), &build_fs(Some(0.05_f32)));
        bus.write_bytes(u64::from(prog_va + 0x3000), &build_fs(Some(0.95_f32)));

        let mut exec = MaxwellChannelExecutor::new(
            ChannelHandle::from_raw_parts(1, 33).unwrap(),
            GpuExecLimits::default(),
        )
        .unwrap();
        let mut sink = VkMaxwell3dSink::new_with_d24_unorm_s8(
            VkMaxwell3dSinkConfig {
                validation: true,
                ..VkMaxwell3dSinkConfig::default()
            },
            false,
        );
        let mut seq = 1u64;
        let mut submit = |pb: &[u32], bus: &mut SparseBus, sink: &mut VkMaxwell3dSink| {
            bus.write_words(cmd_va, pb);
            exec.submit_gpfifo_with_3d_sink(
                WorkSeq::new(seq),
                &[make_gpfifo_entry(cmd_va, pb.len())],
                bus,
                sink,
            )
            .unwrap();
            seq += 1;
        };

        // Clip bounds [0.3125, 0.4375] (0x3EA0_0000, 0x3EE0_0000 -> quantize UP by 1 ULP in UNORM24).
        let (z_lo, z_hi) = (0.3125_f32, 0.4375_f32);
        let mut pb = Vec::new();
        push_one(&mut pb, 0x0000, 0xB197);
        push_bind_rt0(&mut pb, u64::from(rt_va), w * 4, h, 0xD5, 1 << 12);
        push_inc(
            &mut pb,
            maxwell3d_reg::ZETA_BASE,
            &[0, zeta_va, 0x14, 1 << 12, 0],
        );
        push_inc(&mut pb, maxwell3d_reg::ZETA_SIZE_BASE, &[w, h, 1]);
        push_one(&mut pb, maxwell3d_reg::ZETA_ENABLE, 1);
        push_bind_viewport(&mut pb, w, h);
        push_inc(
            &mut pb,
            maxwell3d_reg::VIEWPORT_BASE,
            &[w << 16, h << 16, z_lo.to_bits(), z_hi.to_bits()],
        );
        push_inc(&mut pb, maxwell3d_reg::SCISSOR_BASE, &[1, w << 16, h << 16]);
        push_programs_and_vb(
            &mut pb,
            u64::from(prog_va),
            0,
            0x1000,
            u64::from(vb_va),
            verts.len(),
            16,
        );
        push_one(&mut pb, maxwell3d_reg::COLOR_MASK_BASE, 0x1111);
        push_one(
            &mut pb,
            maxwell3d_reg::VERTEX_ATTRIB_FORMAT_BASE,
            (7 << 27) | (0x01 << 21),
        );
        push_one(&mut pb, maxwell3d_reg::DEPTH_TEST_ENABLE, 1);
        push_one(&mut pb, maxwell3d_reg::DEPTH_WRITE_ENABLE, 0);
        push_one(&mut pb, maxwell3d_reg::VIEWPORT_CLIP_CONTROL, 2 << 11); // FrustumXY -> clamp on
        submit(&pb, &mut bus, &mut sink);

        // For each (label, fs_off, first_vtx, clear_z): Equal (0x202) MUST pass; Less (0x201) MUST fail.
        for (label, fs_off, first_vtx, clear_z) in [
            ("interp_near", 0x1000u32, 0u32, z_lo),
            ("interp_far", 0x1000, 3, z_hi),
            ("omap_near", 0x2000, 6, z_lo),
            ("omap_far", 0x3000, 6, z_hi),
        ] {
            for (func, expect_pass) in [(0x202u32, true), (0x201, false)] {
                let mut step = Vec::new();
                push_inc(
                    &mut step,
                    maxwell3d_reg::CLEAR_COLOR_BASE,
                    &[0, 0, 0, 1.0_f32.to_bits()],
                );
                push_one(&mut step, maxwell3d_reg::CLEAR_DEPTH, clear_z.to_bits());
                push_one(&mut step, maxwell3d_reg::CLEAR_SURFACE, 0x3D);
                push_inc(
                    &mut step,
                    maxwell3d_reg::PIPELINES_BASE + 0x50,
                    &[1, fs_off],
                );
                push_one(&mut step, maxwell3d_reg::DEPTH_TEST_FUNC, func);
                push_one(&mut step, maxwell3d_reg::DRAW_BEGIN, 4);
                push_one(&mut step, maxwell3d_reg::VERTEX_BUFFER_FIRST, first_vtx);
                push_one(&mut step, maxwell3d_reg::VERTEX_BUFFER_COUNT, 3);
                push_one(&mut step, maxwell3d_reg::DRAW_END, 0);
                submit(&step, &mut bus, &mut sink);
                let px = bus.read_bytes(u64::from(rt_va), 4);
                let expected = if expect_pass {
                    [0, 255, 0, 255]
                } else {
                    [0, 0, 0, 255]
                };
                assert_eq!(px, expected, "{label} func=0x{func:x}");
            }
        }
        assert!(sink.is_d24_emulated_via_d32());
        let report = sink.finish().unwrap();
        assert_eq!(report.error_count, 0);
        assert_eq!(report.warning_count, 0);
    }

    #[test]
    fn w22b_probe_and_fetch_stage_ssbos_sub_align_and_unmapped_fail_closed() {
        use super::{
            fetch_all_draw_ssbos, fetch_stage_ssbos, probe_contiguous_mapped_ssbo,
            resolve_draw_rasterizer_and_bias, write_draw_readbacks_to_bus,
        };
        use viberden_shader::SsboBinding;

        let sink = VkMaxwell3dSink::new(VkMaxwell3dSinkConfig::default());
        assert_eq!(sink.ssbo_conservative_dirty_bytes(), 0);

        let mut bus = SparseBus::default();
        // Map a 48-byte contiguous region at 0x2_0000 with sentinel words.
        bus.map_zero(0x2_0000, 48);
        bus.write_bytes(0x2_0000, &0xAAAA_BBBBu32.to_le_bytes());
        bus.write_bytes(0x2_002C, &0xCCCC_DDDDu32.to_le_bytes());

        // Null / zero / oversized / unmapped base fail closed immediately.
        assert!(matches!(
            probe_contiguous_mapped_ssbo(0, 16, &mut bus),
            Err(GpuExecError::UnmappedGpuVa { .. })
        ));
        assert!(matches!(
            probe_contiguous_mapped_ssbo(0x2_0000, 0, &mut bus),
            Err(GpuExecError::UnmappedGpuVa { .. })
        ));
        assert!(matches!(
            probe_contiguous_mapped_ssbo(0x9_0000, 16, &mut bus),
            Err(GpuExecError::UnmappedGpuVa { .. })
        ));
        assert!(matches!(
            probe_contiguous_mapped_ssbo(
                0x2_0000,
                viberden_shader::MAX_SSBO_BIND_RANGE + 1,
                &mut bus
            ),
            Err(GpuExecError::UnsupportedOp {
                op: "maxwell3d_ssbo_exceeds_16mib_cap"
            })
        ));
        // 6-byte mapped region with min_bytes = 5 rounds up to 8 -> fails closed on unmapped bytes 6..8.
        let mut bus6 = SparseBus::default();
        bus6.write_bytes(0x3_0000, &[1, 2, 3, 4, 5, 6]);
        assert!(matches!(
            probe_contiguous_mapped_ssbo(0x3_0000, 5, &mut bus6),
            Err(GpuExecError::UnmappedGpuVa { .. })
        ));

        // Contiguous probe finds exact 48-byte mapped region even from unaligned min_bytes = 5.
        let (probed, cap_hit) = probe_contiguous_mapped_ssbo(0x2_0000, 5, &mut bus).unwrap();
        assert!(!cap_hit);
        assert_eq!(probed.len(), 48);
        assert_eq!(&probed[0..4], &0xAAAA_BBBBu32.to_le_bytes());
        assert_eq!(&probed[44..48], &0xCCCC_DDDDu32.to_le_bytes());

        // fetch_stage_ssbos aligns guest VA 0x2_0004 down to 0x2_0000 (align=16) and records
        // logical writeback (binding, guest_va=0x2_0004, sub_offset=4).
        let mut cbuf0 = vec![0u8; 32];
        cbuf0[16..24].copy_from_slice(&0x2_0004u64.to_le_bytes());
        let ssbo = SsboBinding {
            binding: viberden_shader::ssbo_descriptor_binding(ShaderStage::Fragment, 0),
            cbuf_binding: 0,
            cbuf_byte_offset: 16,
            writable: true,
            min_byte_range: 8,
        };
        let mut acc = super::StageSsboAcc::default();
        let cbufs_both = vec![
            (ShaderStage::Vertex, 0, vec![0u8; 32]),
            (ShaderStage::Fragment, 0, cbuf0),
        ];
        fetch_stage_ssbos(
            ShaderStage::Fragment,
            &[ssbo],
            &cbufs_both,
            16,
            &mut bus,
            &mut acc,
        )
        .unwrap();
        assert!(!acc.any_cap_hit);
        assert_eq!(acc.slices.len(), 1);
        assert_eq!(acc.slices[0].0, ShaderStage::Fragment);
        assert_eq!(acc.slices[0].1, ssbo.binding);
        assert_eq!(acc.slices[0].2.len(), 48);
        assert_eq!(acc.writebacks.len(), 1);
        assert_eq!(acc.writebacks[0].binding, ssbo.binding);
        assert_eq!(acc.writebacks[0].guest_va, GpuVAddr::new(0x2_0004));
        assert_eq!(acc.writebacks[0].sub_offset, 4);
        assert_eq!(acc.writebacks[0].upload_logical.len(), 44);

        let (all_s, all_wb, all_cap, all_probed) =
            fetch_all_draw_ssbos(&[], &[ssbo], &cbufs_both, 16, &mut bus).unwrap();
        assert!(!all_cap);
        assert_eq!(all_probed, 48);
        assert_eq!(all_s.len(), 1);
        assert_eq!(all_wb, acc.writebacks);

        // write_draw_readbacks_to_bus publishes ONLY [sub_offset..] to guest_va, leaving prefix untouched!
        let mut updated = vec![0u8; 48];
        updated[0..4].copy_from_slice(&0xBAD0_BAD0u32.to_le_bytes());
        updated[4..8].copy_from_slice(&0x1234_5678u32.to_le_bytes());
        let mut scratch = super::DrawScratchBuffers::default();
        write_draw_readbacks_to_bus(
            &[],
            &mut [],
            &mut [],
            0,
            0,
            None,
            &all_wb,
            (Vec::new(), None, None, vec![(ssbo.binding, updated)]),
            &mut bus,
            &mut scratch,
        )
        .unwrap();
        assert_eq!(
            bus.read_bytes(0x2_0000, 4),
            0xAAAA_BBBBu32.to_le_bytes(),
            "prefix [aligned_base..guest_va) in guest RAM must never be overwritten"
        );
        assert_eq!(bus.read_bytes(0x2_0004, 4), 0x1234_5678u32.to_le_bytes());

        // resolve_draw_rasterizer_and_bias propagates mandated_early_z.
        let mut snap = sample_draw_snapshot(Maxwell3dRenderTarget {
            slot: 0,
            address: GpuVAddr::new(0x1_0000),
            width: 16,
            height: 4,
            depth: 1,
            format: 0xD5,
            layout: Maxwell3dSurfaceLayout::Linear,
            range: GpuVAddrRange::new(GpuVAddr::new(0x1_0000), ByteLen::new(64)).unwrap(),
        });
        snap.mandated_early_z = true;
        let (rast, _) = resolve_draw_rasterizer_and_bias(
            &snap,
            Maxwell3dTopology::TriangleList,
            RasterizerState::default(),
            None,
            false,
            None,
            None,
        )
        .unwrap();
        assert!(rast.mandated_early_z);
    }

    #[test]
    fn w22b_b1_device_caps_propagation_and_12k_ssbo_probe() {
        use super::{fetch_all_draw_ssbos, probe_contiguous_mapped_ssbo};
        use viberden_shader::SsboBinding;
        let ssbo = SsboBinding {
            binding: viberden_shader::ssbo_descriptor_binding(ShaderStage::Fragment, 0),
            cbuf_binding: 0,
            cbuf_byte_offset: 16,
            writable: true,
            min_byte_range: 8,
        };
        // [B1] DeviceCaps propagation: effective_align = 32 -> guest_va 0x10010 aligns to 0x10000
        // (sub_offset = 16) and supports_buffer_f32_atomic_add = true propagates to translate_config.
        let mut sink = VkMaxwell3dSink::new(VkMaxwell3dSinkConfig::default());
        assert!(!sink.device_caps_synced);
        let custom_caps = viberden_shader::DeviceCaps {
            min_storage_buffer_offset_align: 32,
            supports_buffer_f32_atomic_add: true,
            supports_robust_buffer_access2: true,
            ..viberden_shader::DeviceCaps::default()
        };
        sink.apply_device_caps(custom_caps);
        assert!(sink.device_caps_synced);
        assert_eq!(
            sink.translate_config
                .device_caps
                .effective_ssbo_offset_align(),
            32
        );
        assert!(
            sink.translate_config
                .device_caps
                .supports_buffer_f32_atomic_add
        );

        let mut bus32 = SparseBus::default();
        let mut page12k = vec![0u8; 12_288];
        page12k[16..20].copy_from_slice(&0x5566_7788u32.to_le_bytes());
        page12k[12_284..12_288].copy_from_slice(&0x99AA_BBCCu32.to_le_bytes());
        bus32.write_bytes(0x1_0000, &page12k);
        // [B7] probe_contiguous_mapped_ssbo exponential expansion > 4096 B discovers full 12 KiB span.
        let (probed_12k, cap_12k) = probe_contiguous_mapped_ssbo(0x1_0000, 16, &mut bus32).unwrap();
        assert!(!cap_12k);
        assert_eq!(probed_12k.len(), 12_288);
        assert_eq!(&probed_12k[12_284..12_288], &0x99AA_BBCCu32.to_le_bytes());

        let mut cbuf32 = vec![0u8; 32];
        cbuf32[16..24].copy_from_slice(&0x1_0010u64.to_le_bytes());
        let (s32, wb32, cap32, probed32) = fetch_all_draw_ssbos(
            &[],
            &[ssbo],
            &[(ShaderStage::Fragment, 0, cbuf32)],
            sink.translate_config
                .device_caps
                .effective_ssbo_offset_align(),
            &mut bus32,
        )
        .unwrap();
        assert!(!cap32);
        assert_eq!(probed32, 12_288);
        assert_eq!(wb32.len(), 1);
        assert_eq!(wb32[0].binding, ssbo.binding);
        assert_eq!(wb32[0].guest_va, GpuVAddr::new(0x1_0010));
        assert_eq!(wb32[0].sub_offset, 16);
        assert_eq!(s32[0].2.len(), 12_288);
        assert_eq!(
            &s32[0].2[16..20],
            &0x5566_7788u32.to_le_bytes(),
            "sub_offset = 16 inside 32B-aligned SSBO base 0x10000"
        );
    }

    #[test]
    fn w22b_b1_ssbo_16mib_cap_hit_and_log_dedup() {
        use super::{
            SSBO_BIND_RANGE_CAP_LOG, probe_contiguous_mapped_ssbo, record_ssbo_bind_range_cap_hit,
        };
        struct VirtualWideBus {
            base: u64,
            len: u64,
        }
        impl GpuMemoryBus for VirtualWideBus {
            fn read_gpu(&mut self, gpu_va: GpuVAddr, dst: &mut [u8]) -> Result<(), GpuExecError> {
                let off =
                    gpu_va
                        .get()
                        .checked_sub(self.base)
                        .ok_or(GpuExecError::UnmappedGpuVa {
                            gpu_va,
                            len: ByteLen::new(u64::try_from(dst.len()).unwrap_or(4)),
                        })?;
                let end = off
                    .checked_add(u64::try_from(dst.len()).unwrap_or(u64::MAX))
                    .ok_or(GpuExecError::UnmappedGpuVa {
                        gpu_va,
                        len: ByteLen::new(u64::try_from(dst.len()).unwrap_or(4)),
                    })?;
                if end > self.len {
                    return Err(GpuExecError::UnmappedGpuVa {
                        gpu_va,
                        len: ByteLen::new(u64::try_from(dst.len()).unwrap_or(4)),
                    });
                }
                dst.fill(0);
                Ok(())
            }
            fn write_gpu(&mut self, _gpu_va: GpuVAddr, _src: &[u8]) -> Result<(), GpuExecError> {
                Ok(())
            }
            fn increment_syncpoint(&mut self, _id: u32) -> Result<(), GpuExecError> {
                Ok(())
            }
            fn timestamp_ns(&self) -> u64 {
                0
            }
        }
        let mut wide_bus = VirtualWideBus {
            base: 0x10_0000,
            len: viberden_shader::MAX_SSBO_BIND_RANGE + 16,
        };
        let (wide_bytes, wide_cap) =
            probe_contiguous_mapped_ssbo(0x10_0000, 16, &mut wide_bus).unwrap();
        assert_eq!(
            wide_bytes.len(),
            usize::try_from(viberden_shader::MAX_SSBO_BIND_RANGE).unwrap()
        );
        assert!(wide_cap);
        // Exact 16 MiB min_bytes is allowed (not > cap); exact 16 MiB backing does NOT hit cap.
        let (max_min_bytes, max_min_cap) = probe_contiguous_mapped_ssbo(
            0x10_0000,
            viberden_shader::MAX_SSBO_BIND_RANGE,
            &mut wide_bus,
        )
        .unwrap();
        assert_eq!(
            max_min_bytes.len(),
            usize::try_from(viberden_shader::MAX_SSBO_BIND_RANGE).unwrap()
        );
        assert!(max_min_cap);
        let mut exact_bus = VirtualWideBus {
            base: 0x10_0000,
            len: viberden_shader::MAX_SSBO_BIND_RANGE,
        };
        let (_, exact_cap) = probe_contiguous_mapped_ssbo(
            0x10_0000,
            viberden_shader::MAX_SSBO_BIND_RANGE,
            &mut exact_bus,
        )
        .unwrap();
        assert!(!exact_cap);
        // fetch_stage_ssbos propagates cap_hit via `|=`, flipping `false` -> `true`.
        let mut addr_buf = vec![0u8; 16];
        addr_buf[0..8].copy_from_slice(&0x10_0000u64.to_le_bytes());
        let cbufs = vec![(ShaderStage::Fragment, 0u32, addr_buf)];
        let ssbos = vec![viberden_shader::SsboBinding {
            binding: 160,
            cbuf_binding: 0,
            cbuf_byte_offset: 0,
            min_byte_range: 16,
            writable: false,
        }];
        let mut acc = super::StageSsboAcc::default();
        super::fetch_stage_ssbos(
            ShaderStage::Fragment,
            &ssbos,
            &cbufs,
            16,
            &mut wide_bus,
            &mut acc,
        )
        .unwrap();
        assert!(acc.any_cap_hit);
        let mut sink = VkMaxwell3dSink::new(VkMaxwell3dSinkConfig::default());
        assert_eq!(sink.ssbo_bind_range_cap_hits(), 0);
        assert_eq!(sink.ssbo_cap_logs(), &[] as &[String]);
        record_ssbo_bind_range_cap_hit(
            false,
            &mut sink.ssbo_bind_range_cap_hits,
            &mut sink.ssbo_cap_logs,
        );
        assert_eq!(sink.ssbo_bind_range_cap_hits(), 0);
        record_ssbo_bind_range_cap_hit(
            true,
            &mut sink.ssbo_bind_range_cap_hits,
            &mut sink.ssbo_cap_logs,
        );
        record_ssbo_bind_range_cap_hit(
            true,
            &mut sink.ssbo_bind_range_cap_hits,
            &mut sink.ssbo_cap_logs,
        );
        assert_eq!(sink.ssbo_bind_range_cap_hits(), 2);
        assert_eq!(
            sink.ssbo_cap_logs(),
            &[String::from(SSBO_BIND_RANGE_CAP_LOG)]
        );
    }

    #[test]
    fn w22b_b2_negative_static_ssbo_offset_passes_fetch_stage_ssbos() {
        // [B2] Negative static offset (-4) in shader translates to min_byte_range == 4
        // and passes fetch_stage_ssbos without falsely triggering the 16 MiB cap.
        let mut neg_bus = SparseBus::default();
        neg_bus.map_zero(0x4_0000, 32);
        let ldc64_r6 = (0xEF90u64 << 48) | (5u64 << 48) | (7u64 << 16) | (255u64 << 8) | 6;
        let ldg_neg4 = (0xEED0u64 << 48)
            | (4u64 << 48)
            | (1u64 << 45)
            | (7u64 << 16)
            | (0xFF_FFFCu64 << 20)
            | (6u64 << 8);
        let exit_insn: u64 = 0xE300_0000_0007_000F;
        let mut fs_neg =
            viberden_shader::MaxwellHeader::synthetic_fragment(&[], 0xF, false).to_vec();
        for w in [0u64, ldc64_r6, ldg_neg4, exit_insn] {
            fs_neg.extend_from_slice(&w.to_le_bytes());
        }
        let translated = viberden_shader::translate_maxwell_to_spirv(
            &fs_neg,
            &viberden_shader::TranslateConfig::default(),
        )
        .unwrap();
        assert_eq!(translated.resources.ssbos.len(), 1);
        assert_eq!(translated.resources.ssbos[0].min_byte_range, 4);
        let mut neg_cbuf = vec![0u8; 16];
        neg_cbuf[0..8].copy_from_slice(&0x4_000Cu64.to_le_bytes());
        let neg_cbufs = vec![(ShaderStage::Fragment, 0u32, neg_cbuf)];
        let mut neg_acc = super::StageSsboAcc::default();
        super::fetch_stage_ssbos(
            ShaderStage::Fragment,
            &translated.resources.ssbos,
            &neg_cbufs,
            16,
            &mut neg_bus,
            &mut neg_acc,
        )
        .unwrap();
        assert!(!neg_acc.any_cap_hit);
        assert_eq!(neg_acc.slices.len(), 1);
    }

    struct AliasingBus {
        inner: SparseBus,
        alias_va: u64,
        target_va: u64,
        alias_len: u64,
    }

    impl GpuMemoryBus for AliasingBus {
        fn read_gpu(&mut self, gpu_va: GpuVAddr, dst: &mut [u8]) -> Result<(), GpuExecError> {
            let va = if gpu_va.get() >= self.alias_va
                && gpu_va.get() < self.alias_va.saturating_add(self.alias_len)
            {
                self.target_va
                    .saturating_add(gpu_va.get().saturating_sub(self.alias_va))
            } else {
                gpu_va.get()
            };
            self.inner.read_gpu(GpuVAddr::new(va), dst)
        }
        fn write_gpu(&mut self, gpu_va: GpuVAddr, src: &[u8]) -> Result<(), GpuExecError> {
            self.inner.write_gpu(gpu_va, src)
        }
        fn increment_syncpoint(&mut self, id: u32) -> Result<(), GpuExecError> {
            self.inner.increment_syncpoint(id)
        }
        fn timestamp_ns(&self) -> u64 {
            self.inner.timestamp_ns()
        }
        fn resolve_backing_ranges(
            &self,
            gpu_va: GpuVAddr,
            len_bytes: u64,
            out: &mut Vec<(u64, u64)>,
        ) -> Result<(), GpuExecError> {
            if gpu_va.get() >= self.alias_va
                && gpu_va.get() < self.alias_va.saturating_add(self.alias_len)
            {
                let phys = self
                    .target_va
                    .saturating_add(gpu_va.get().saturating_sub(self.alias_va));
                out.push((phys, len_bytes));
                return Ok(());
            }
            self.inner.resolve_backing_ranges(gpu_va, len_bytes, out)
        }
    }

    #[test]
    fn w22p1_delta1_ssbo_overlapping_writable_alias_and_diff_writeback() {
        use super::{diff_changed_byte_spans, fetch_all_draw_ssbos, write_draw_readbacks_to_bus};
        use viberden_shader::SsboBinding;

        // 1) diff_changed_byte_spans unit matrix (empty, unchanged, single, disjoint, full, mismatch).
        assert_eq!(diff_changed_byte_spans(&[], &[]), Ok(Vec::new()));
        assert_eq!(
            diff_changed_byte_spans(&[1, 2, 3, 4], &[1, 2, 3, 4]),
            Ok(Vec::new())
        );
        assert_eq!(
            diff_changed_byte_spans(&[1, 2, 3, 4], &[1, 9, 3, 4]).unwrap(),
            std::slice::from_ref(&(1..2))
        );
        assert_eq!(
            diff_changed_byte_spans(&[0, 1, 2, 3, 4, 5], &[9, 1, 8, 7, 4, 6]),
            Ok(vec![0..1, 2..4, 5..6])
        );
        assert_eq!(
            diff_changed_byte_spans(&[1, 2], &[3, 4]).unwrap(),
            std::slice::from_ref(&(0..2))
        );
        assert_eq!(
            diff_changed_byte_spans(&[1, 2], &[1]),
            Err(GpuExecError::InvalidSurface("maxwell3d_ssbo_writeback_oob"))
        );

        // 2) #256 [B1]: overlapping writable SSBOs fail closed (same-VA, reversed, RW+RO, cross-VA alias),
        //    while RO+RO overlapping and disjoint RW+RW are allowed.
        let mut inner = SparseBus::default();
        inner.map_zero(0x1_0000, 64);
        inner.map_zero(0x2_0000, 64);
        let initial_page = [0xA5u8; 64];
        inner.write_bytes(0x1_0000, &initial_page);
        let mut bus = AliasingBus {
            inner,
            alias_va: 0x5_0000,
            target_va: 0x1_0000,
            alias_len: 64,
        };
        let make_cbuf = |a: u64, b: u64| {
            let mut buf = vec![0u8; 16];
            buf[0..8].copy_from_slice(&a.to_le_bytes());
            buf[8..16].copy_from_slice(&b.to_le_bytes());
            vec![(ShaderStage::Fragment, 0u32, buf)]
        };
        let ssbo_pair = |w0: bool, w1: bool| {
            [
                SsboBinding {
                    binding: viberden_shader::ssbo_descriptor_binding(ShaderStage::Fragment, 0),
                    cbuf_binding: 0,
                    cbuf_byte_offset: 0,
                    writable: w0,
                    min_byte_range: 4,
                },
                SsboBinding {
                    binding: viberden_shader::ssbo_descriptor_binding(ShaderStage::Fragment, 1),
                    cbuf_binding: 0,
                    cbuf_byte_offset: 8,
                    writable: w1,
                    min_byte_range: 4,
                },
            ]
        };
        // Cross-VA physical alias (distinct GPU VAs mapping to the same physical page):
        // RW+RW, RW+RO, and RO+RW all fail closed pre-draw (#285 [B1], #286(a))!
        for (a, b, w0, w1) in [
            (0x1_0000u64, 0x5_0000u64, true, true), // Cross-VA physical alias RW+RW
            (0x5_0000, 0x1_0000, true, true),       // Cross-VA physical alias RW+RW reversed
            (0x1_0000, 0x5_0000, true, false),      // Cross-VA physical alias RW+RO
            (0x5_0000, 0x1_0000, false, true),      // Cross-VA physical alias RO+RW
        ] {
            let cbufs = make_cbuf(a, b);
            let ssbos = ssbo_pair(w0, w1);
            assert_eq!(
                fetch_all_draw_ssbos(&[], &ssbos, &cbufs, 16, &mut bus),
                Err(GpuExecError::UnsupportedOp {
                    op: "maxwell3d_ssbo_overlapping_writable_alias"
                })
            );
            assert_eq!(bus.inner.read_bytes(0x1_0000, 64), initial_page);
        }
        // Same/overlapping GPU VA RW+RW, RW+RO, RO+RW coalesce into a single shared backing (#286(a)).
        for (a, b, w0, w1) in [
            (0x1_0000u64, 0x1_0000u64, true, true),
            (0x1_0000, 0x1_0004, true, true),
            (0x1_0004, 0x1_0000, true, true),
            (0x1_0000, 0x1_0004, true, false),
            (0x1_0000, 0x1_0004, false, true),
        ] {
            let cbufs = make_cbuf(a, b);
            let ssbos = ssbo_pair(w0, w1);
            let (_, writebacks, _, _) =
                fetch_all_draw_ssbos(&[], &ssbos, &cbufs, 16, &mut bus).unwrap();
            assert_eq!(writebacks.len(), 1);
            assert_eq!(bus.inner.read_bytes(0x1_0000, 64), initial_page);
        }
        // RO+RO overlapping (same-VA and cross-VA) and physically disjoint RW+RW are allowed.
        for (a, b, w0, w1) in [
            (0x1_0000u64, 0x1_0004u64, false, false),
            (0x1_0000, 0x5_0000, false, false),
            (0x1_0000, 0x2_0000, true, true),
        ] {
            let cbufs = make_cbuf(a, b);
            let ssbos = ssbo_pair(w0, w1);
            let (_, _, _, probed) =
                fetch_all_draw_ssbos(&[], &ssbos, &cbufs, 16, &mut bus).unwrap();
            assert_eq!(probed, 128);
        }

        // 3) #257 [B1]: diff-based writeback preserves concurrent CPU writes on untouched bytes!
        let mut cpu_bus = SparseBus::default();
        cpu_bus.map_zero(0x3_0000, 16);
        let init_words: [u32; 4] = [0x1111_1111, 0x2222_2222, 0x3333_3333, 0x4444_4444];
        let mut init_bytes = Vec::with_capacity(16);
        for w in init_words {
            init_bytes.extend_from_slice(&w.to_le_bytes());
        }
        cpu_bus.write_bytes(0x3_0000, &init_bytes);
        let cbufs = make_cbuf(0x3_0000, 0);
        let ssbo_rw = ssbo_pair(true, false)[0];
        let (slices, writebacks, _, probed_cpu) =
            fetch_all_draw_ssbos(&[], &[ssbo_rw], &cbufs, 16, &mut cpu_bus).unwrap();
        assert_eq!(probed_cpu, 16);

        // After fetch, before writeback: Guest CPU mutates word C (offset 8..12) to C_cpu.
        let c_cpu = 0xCCCC_CCCCu32.to_le_bytes();
        cpu_bus.write_bytes(0x3_0008, &c_cpu);

        // GPU draw modifies ONLY word A (offset 0..4) -> A_gpu (leaving B, C, D equal to upload snapshot).
        let mut gpu_readback = slices[0].2.clone();
        let a_gpu = 0xAAAA_AAAAu32.to_le_bytes();
        gpu_readback[0..4].copy_from_slice(&a_gpu);
        let mut scratch = super::DrawScratchBuffers::default();
        write_draw_readbacks_to_bus(
            &[],
            &mut [],
            &mut [],
            0,
            0,
            None,
            &writebacks,
            (
                Vec::new(),
                None,
                None,
                vec![(ssbo_rw.binding, gpu_readback)],
            ),
            &mut cpu_bus,
            &mut scratch,
        )
        .unwrap();

        // Word A has A_gpu, word B and D unchanged, and word C_cpu survived 100% intact!
        assert_eq!(cpu_bus.read_bytes(0x3_0000, 4), a_gpu);
        assert_eq!(
            cpu_bus.read_bytes(0x3_0004, 4),
            0x2222_2222u32.to_le_bytes()
        );
        assert_eq!(cpu_bus.read_bytes(0x3_0008, 4), c_cpu);
        assert_eq!(
            cpu_bus.read_bytes(0x3_000C, 4),
            0x4444_4444u32.to_le_bytes()
        );
    }

    #[test]
    #[expect(
        clippy::too_many_lines,
        reason = "multi-step SSBO alias and streaming writeback test"
    )]
    fn w23_ssbo_predraw_alias_reject_counter_and_disjoint_streaming_writeback() {
        use super::{record_ssbo_alias_reject, write_draw_readbacks_to_bus};
        use viberden_shader::SsboBinding;

        let mut sink = VkMaxwell3dSink::new(VkMaxwell3dSinkConfig::default());
        assert_eq!(sink.ssbo_alias_rejects(), 0);
        assert_eq!(sink.ssbo_probed_bytes(), 0);

        let mut inner = SparseBus::default();
        inner.map_zero(0x1_0000, 64);
        inner.map_zero(0x2_0000, 32);
        // #286 [B1] stale-read setup: word0 = 0xAA, word1 = 0x00, rest 0xA5.
        let mut initial_page = [0xA5u8; 64];
        initial_page[0..4].copy_from_slice(&0xAAu32.to_le_bytes());
        initial_page[4..8].copy_from_slice(&0x00u32.to_le_bytes());
        inner.write_bytes(0x1_0000, &initial_page);
        let mut bus = AliasingBus {
            inner,
            alias_va: 0x5_0000,
            target_va: 0x1_0000,
            alias_len: 64,
        };
        let make_cbuf = |a: u64, b: u64| {
            let mut buf = vec![0u8; 16];
            buf[0..8].copy_from_slice(&a.to_le_bytes());
            buf[8..16].copy_from_slice(&b.to_le_bytes());
            vec![(ShaderStage::Fragment, 0u32, buf)]
        };
        let ssbo_pair = |w0: bool, w1: bool| {
            [
                SsboBinding {
                    binding: viberden_shader::ssbo_descriptor_binding(ShaderStage::Fragment, 0),
                    cbuf_binding: 0,
                    cbuf_byte_offset: 0,
                    writable: w0,
                    min_byte_range: 4,
                },
                SsboBinding {
                    binding: viberden_shader::ssbo_descriptor_binding(ShaderStage::Fragment, 1),
                    cbuf_binding: 0,
                    cbuf_byte_offset: 8,
                    writable: w1,
                    min_byte_range: 4,
                },
            ]
        };

        // 1) Distinct GPU VAs aliasing the same physical page (RW+RW and RW+RO) fail closed
        //    pre-draw, incrementing BOTH ssbo_alias_rejects() and ssbo_probed_bytes() (#286 [D2])
        //    while leaving guest RAM untouched.
        for (expected_rejects, expected_probed, a, b, w0, w1) in [
            (1u64, 128u64, 0x1_0000u64, 0x5_0000u64, true, true), // Cross-VA RW+RW
            (2, 256, 0x1_0000, 0x5_0000, true, false),            // Cross-VA RW+RO
        ] {
            let err =
                sink.fetch_draw_ssbos_recorded(&[], &ssbo_pair(w0, w1), &make_cbuf(a, b), &mut bus);
            assert_eq!(
                err,
                Err(GpuExecError::UnsupportedOp {
                    op: "maxwell3d_ssbo_overlapping_writable_alias"
                })
            );
            assert_eq!(sink.ssbo_alias_rejects(), expected_rejects);
            assert_eq!(sink.ssbo_probed_bytes(), expected_probed);
            assert_eq!(bus.inner.read_bytes(0x1_0000, 64), initial_page);
            assert_eq!(bus.inner.read_bytes(0x1_0000, 4), 0xAAu32.to_le_bytes());
            assert_eq!(bus.inner.read_bytes(0x1_0004, 4), 0x00u32.to_le_bytes());
        }

        // 1b) Same/overlapping GPU VA RW+RW and RW+RO coalesce into ONE shared-backing group
        //     (#286(a)) without incrementing ssbo_alias_rejects.
        let coalesced_rw = sink
            .fetch_draw_ssbos_recorded(
                &[],
                &ssbo_pair(true, true),
                &make_cbuf(0x1_0000, 0x1_0000),
                &mut bus,
            )
            .unwrap();
        assert_eq!(coalesced_rw.slices.len(), 0);
        assert_eq!(coalesced_rw.shared_groups.len(), 1);
        assert_eq!(coalesced_rw.shared_groups[0].members.len(), 2);
        assert_eq!(coalesced_rw.writebacks.len(), 1);
        assert_eq!(sink.ssbo_alias_rejects(), 2);

        let coalesced_rw_ro = sink
            .fetch_draw_ssbos_recorded(
                &[],
                &ssbo_pair(true, false),
                &make_cbuf(0x1_0000, 0x1_0004),
                &mut bus,
            )
            .unwrap();
        assert_eq!(coalesced_rw_ro.slices.len(), 0);
        assert_eq!(coalesced_rw_ro.shared_groups.len(), 1);
        assert_eq!(coalesced_rw_ro.writebacks.len(), 1);
        assert_eq!(sink.ssbo_alias_rejects(), 2);

        // 2) Physically aliased RO+RO succeeds without incrementing ssbo_alias_rejects.
        let ro_fetched = sink
            .fetch_draw_ssbos_recorded(
                &[],
                &ssbo_pair(false, false),
                &make_cbuf(0x1_0000, 0x5_0000),
                &mut bus,
            )
            .unwrap();
        assert_eq!(ro_fetched.writebacks.len(), 0);
        assert_eq!(ro_fetched.probed_bytes, 128);
        assert_eq!(sink.ssbo_alias_rejects(), 2);
        assert_eq!(sink.ssbo_probed_bytes(), 640);

        // 3) Disjoint RW+RW (64 B + 32 B) succeeds and streams changed spans cleanly to guest RAM.
        let both_writable = ssbo_pair(true, true);
        let disjoint_fetched = sink
            .fetch_draw_ssbos_recorded(
                &[],
                &both_writable,
                &make_cbuf(0x1_0000, 0x2_0000),
                &mut bus,
            )
            .unwrap();
        let (slices, writebacks, probed) = (
            disjoint_fetched.slices,
            disjoint_fetched.writebacks,
            disjoint_fetched.probed_bytes,
        );
        assert_eq!(probed, 96);
        assert_eq!(sink.ssbo_alias_rejects(), 2);
        assert_eq!(sink.ssbo_probed_bytes(), 736);
        let mut rb0 = slices[0].2.clone();
        let mut rb1 = slices[1].2.clone();
        rb0[0..4].copy_from_slice(&0x1122_3344u32.to_le_bytes());
        rb1[0..4].copy_from_slice(&0x5566_7788u32.to_le_bytes());
        let mut scratch = super::DrawScratchBuffers::default();
        write_draw_readbacks_to_bus(
            &[],
            &mut [],
            &mut [],
            0,
            0,
            None,
            &writebacks,
            (
                Vec::new(),
                None,
                None,
                vec![
                    (both_writable[0].binding, rb0),
                    (both_writable[1].binding, rb1),
                ],
            ),
            &mut bus,
            &mut scratch,
        )
        .unwrap();
        assert_eq!(
            bus.inner.read_bytes(0x1_0000, 4),
            0x1122_3344u32.to_le_bytes()
        );
        assert_eq!(
            bus.inner.read_bytes(0x2_0000, 4),
            0x5566_7788u32.to_le_bytes()
        );

        // 4) Non-alias errors do NOT increment ssbo_alias_rejects.
        let mut rejects = 3u64;
        let other_err: Result<(), GpuExecError> =
            Err(GpuExecError::InvalidSurface("maxwell3d_ssbo_writeback_oob"));
        assert!(record_ssbo_alias_reject(other_err, &mut rejects).is_err());
        assert_eq!(rejects, 3);
    }

    #[test]
    fn w26a1_astc_4k_budget_and_texture_decode_cache_coherency() {
        use super::{MAX_ASTC_DECODED_SURFACE_BYTES, TextureDecodeCache, check_astc_decoded_limit};
        use viberden_hw_spec::maxwell::TicDescriptor;
        struct CountingBus<'a> {
            inner: &'a mut SparseBus,
            reads: u64,
        }
        impl GpuMemoryBus for CountingBus<'_> {
            fn read_gpu(&mut self, gpu_va: GpuVAddr, dst: &mut [u8]) -> Result<(), GpuExecError> {
                self.reads = self.reads.saturating_add(1);
                self.inner.read_gpu(gpu_va, dst)
            }
            fn write_gpu(&mut self, gpu_va: GpuVAddr, src: &[u8]) -> Result<(), GpuExecError> {
                self.inner.write_gpu(gpu_va, src)
            }
            fn increment_syncpoint(&mut self, id: u32) -> Result<(), GpuExecError> {
                self.inner.increment_syncpoint(id)
            }
            fn timestamp_ns(&self) -> u64 {
                self.inner.timestamp_ns()
            }
        }

        // 4K RGBA8 = 4096 * 4096 * 4 = 64 MiB fits within 128 MiB ASTC decode budget (#292 [D1]).
        assert_eq!(MAX_ASTC_DECODED_SURFACE_BYTES, 128 * 1024 * 1024);
        assert!(check_astc_decoded_limit(64 * 1024 * 1024).is_ok());
        assert!(check_astc_decoded_limit(MAX_ASTC_DECODED_SURFACE_BYTES).is_ok());
        assert!(matches!(
            check_astc_decoded_limit(MAX_ASTC_DECODED_SURFACE_BYTES + 1),
            Err(GpuExecError::LimitExceeded {
                field: "max_astc_decoded_bytes",
                ..
            })
        ));

        // TextureDecodeCache: miss -> hit on identical guest bytes -> miss on guest RAM mutation.
        let mut bus = SparseBus::default();
        let tex_va = 0x0040_0000u64;
        let mut raw_pixels = vec![0u8; 64];
        raw_pixels[0..4].copy_from_slice(&[10, 20, 30, 255]);
        bus.write_bytes(tex_va, &raw_pixels);

        let header_words = make_tic_a8b8g8r8(tex_va, 4, 2, false, 32, 1);
        let tic = TicDescriptor::decode(header_words).unwrap();

        let mut cache = TextureDecodeCache::default();
        let mut scratch = super::DrawScratchBuffers::default();
        // Wrap SparseBus to count read_gpu calls: miss, hit, and invalidation MUST each issue
        // exactly 1 guest RAM read (zero redundant read, zero TOCTOU stale-pixel race).
        let mut cbus = CountingBus {
            inner: &mut bus,
            reads: 0,
        };
        let first = cache
            .get_or_decode(&tic, header_words, &mut cbus, &mut scratch)
            .unwrap();
        assert_eq!(cbus.reads, 1);
        assert_eq!(cache.misses, 1);
        assert_eq!(cache.hits, 0);
        assert_eq!(&first.pixels[0..4], &[10, 20, 30, 255]);

        let second = cache
            .get_or_decode(&tic, header_words, &mut cbus, &mut scratch)
            .unwrap();
        assert_eq!(cbus.reads, 2);
        assert_eq!(cache.misses, 1);
        assert_eq!(cache.hits, 1);
        assert!(std::sync::Arc::ptr_eq(&second.pixels, &first.pixels));
        assert_eq!(second.pixels, first.pixels);

        // Mutate 1 single byte in guest RAM -> cache MUST detect content_hash change on the
        // single read and decode fresh pixels (zero stale data, zero second read!).
        raw_pixels[0] = 200;
        cbus.inner.write_bytes(tex_va, &raw_pixels);
        let third = cache
            .get_or_decode(&tic, header_words, &mut cbus, &mut scratch)
            .unwrap();
        assert_eq!(cbus.reads, 3);
        assert_eq!(cache.misses, 2);
        assert_eq!(cache.hits, 1);
        assert!(!std::sync::Arc::ptr_eq(&third.pixels, &first.pixels));
        assert_eq!(&third.pixels[0..4], &[200, 20, 30, 255]);

        // Constant + footprint/read_and_hash_guest_bytes boundary + entry/byte-budget eviction guards.
        assert_eq!(super::MAX_TEXTURE_DECODE_CACHE_BYTES, 128 * 1024 * 1024);
        assert!(!super::is_cacheable_texture_footprint(0));
        assert!(super::is_cacheable_texture_footprint(
            super::MAX_TEXTURE_DECODE_CACHE_BYTES
        ));
        assert!(!super::is_cacheable_texture_footprint(
            super::MAX_TEXTURE_DECODE_CACHE_BYTES + 1
        ));
        assert!(!super::session_needs_recreate_for_samples(
            crate::Maxwell3dSampleCount::S1,
            crate::Maxwell3dSampleCount::S1
        ));
        assert!(super::session_needs_recreate_for_samples(
            crate::Maxwell3dSampleCount::S1,
            crate::Maxwell3dSampleCount::S4
        ));
        assert_eq!(
            TextureDecodeCache::read_and_hash_guest_bytes(
                GpuVAddr::new(tex_va),
                0,
                &mut bus,
                &mut scratch,
            ),
            None
        );
        assert_eq!(
            TextureDecodeCache::read_and_hash_guest_bytes(
                GpuVAddr::new(tex_va),
                (super::MAX_TEXTURE_DECODE_CACHE_BYTES as u64) + 1,
                &mut bus,
                &mut scratch,
            ),
            None
        );
        // Snapshot reader OOB bounds fail closed.
        let mut oob_dst = [0u8; 4];
        assert!(
            super::read_from_snapshot(0x1000, &[0u8; 8], GpuVAddr::new(0x0FF8), &mut oob_dst)
                .is_err()
        );
        assert!(
            super::read_from_snapshot(0x1000, &[0u8; 8], GpuVAddr::new(0x1006), &mut oob_dst)
                .is_err()
        );
        // Byte-budget eviction: pre-bias total_bytes to exact cap so inserting a 32-byte entry
        // evicts the existing entry (kills `>` vs `<`/`==`/`>=` and `||` vs `&&` mutants).
        let tex_va2 = 0x0041_0000u64;
        bus.write_bytes(tex_va2, &raw_pixels);
        let header2 = make_tic_a8b8g8r8(tex_va2, 4, 2, false, 32, 1);
        let tic2 = TicDescriptor::decode(header2).unwrap();
        cache.total_bytes = super::MAX_TEXTURE_DECODE_CACHE_BYTES;
        let _ = cache
            .get_or_decode(&tic2, header2, &mut bus, &mut scratch)
            .unwrap();
        assert_eq!(cache.entries.len(), 1);
        // Exact budget fit (total_bytes + 32 == cap) MUST NOT evict.
        let tex_va3 = 0x0042_0000u64;
        bus.write_bytes(tex_va3, &raw_pixels);
        let header3 = make_tic_a8b8g8r8(tex_va3, 4, 2, false, 32, 1);
        let tic3 = TicDescriptor::decode(header3).unwrap();
        cache.total_bytes = super::MAX_TEXTURE_DECODE_CACHE_BYTES - 32;
        let _ = cache
            .get_or_decode(&tic3, header3, &mut bus, &mut scratch)
            .unwrap();
        assert_eq!(cache.entries.len(), 2);
        // Entry-count eviction: fill to MAX_TEXTURE_DECODE_CACHE_ENTRIES + 1 -> stays bounded.
        cache.total_bytes = 0;
        for i in 0..=super::MAX_TEXTURE_DECODE_CACHE_ENTRIES {
            let va_i = 0x0050_0000u64 + (u64::try_from(i).unwrap() * 64);
            bus.write_bytes(va_i, &raw_pixels);
            let hdr_i = make_tic_a8b8g8r8(va_i, 4, 2, false, 32, 1);
            let tic_i = TicDescriptor::decode(hdr_i).unwrap();
            let _ = cache
                .get_or_decode(&tic_i, hdr_i, &mut bus, &mut scratch)
                .unwrap();
        }
        assert_eq!(cache.entries.len(), super::MAX_TEXTURE_DECODE_CACHE_ENTRIES);

        // VkMaxwell3dSink texture cache telemetry getters start at 0 and reflect cache state.
        let mut sink = VkMaxwell3dSink::new(VkMaxwell3dSinkConfig::default());
        assert_eq!(sink.texture_cache_hits(), 0);
        assert_eq!(sink.texture_cache_misses(), 0);
        sink.texture_cache.hits = 7;
        sink.texture_cache.misses = 3;
        assert_eq!(sink.texture_cache_hits(), 7);
        assert_eq!(sink.texture_cache_misses(), 3);
    }

    #[test]
    fn w26a1_d3_msaa_mode_and_patches_topology_guards() {
        use super::resolve_msaa_sample_count;
        use crate::Maxwell3dSampleCount;

        assert_eq!(map_maxwell_topology(0xE), Ok(Maxwell3dTopology::Patches));
        assert_eq!(
            resolve_msaa_sample_count(0, &[MaxwellRtFormat::A8B8G8R8Unorm]),
            Ok(Maxwell3dSampleCount::S1)
        );
        assert_eq!(
            resolve_msaa_sample_count(1, &[MaxwellRtFormat::A8B8G8R8Unorm]),
            Ok(Maxwell3dSampleCount::S2)
        );
        assert_eq!(
            resolve_msaa_sample_count(2, &[MaxwellRtFormat::A8B8G8R8Unorm]),
            Ok(Maxwell3dSampleCount::S4)
        );
        assert_eq!(
            resolve_msaa_sample_count(4, &[MaxwellRtFormat::A8B8G8R8Unorm]),
            Ok(Maxwell3dSampleCount::S8)
        );
        // Reserved MSAA mode 7 fails closed (#304 [D3]).
        assert_eq!(
            resolve_msaa_sample_count(7, &[MaxwellRtFormat::A8B8G8R8Unorm]),
            Err(GpuExecError::UnsupportedOp {
                op: "maxwell3d_msaa_mode_reserved"
            })
        );
        // Multisampled integer RT fails closed.
        assert_eq!(
            resolve_msaa_sample_count(2, &[MaxwellRtFormat::R32Uint]),
            Err(GpuExecError::UnsupportedOp {
                op: "maxwell3d_msaa_integer_rt"
            })
        );

        // Worker shared-SSBO & tessellation-stage mapping helpers + coalesced SSBO edge cases.
        let owned_groups = [super::OwnedSharedSsboGroup {
            readback_binding: 42,
            writable: true,
            bytes: vec![1, 2, 3, 4],
            members: vec![(ShaderStage::Fragment, 42, 0, 4)],
        }];
        let mapped = super::map_worker_shared_ssbos(&owned_groups);
        assert_eq!(mapped.len(), 1);
        assert_eq!(mapped[0].readback_binding, 42);
        assert_eq!(mapped[0].bytes, &[1, 2, 3, 4]);

        let tess = super::worker_tess_stages(Some(&[1u8; 80]), Some(&[2u8; 80]))
            .expect("TCS+TES pair must map");
        assert_eq!(tess.tcs_bytecode[0], 1);
        assert_eq!(tess.tes_bytecode[0], 2);
        assert!(super::worker_tess_stages(Some(&[1u8; 80]), None).is_none());

        // validate_coalesced_ssbo_span exact MAX_SSBO_BIND_RANGE boundary.
        assert_eq!(
            super::validate_coalesced_ssbo_span(super::MAX_SSBO_BIND_RANGE).unwrap(),
            usize::try_from(super::MAX_SSBO_BIND_RANGE).unwrap()
        );
        assert!(super::validate_coalesced_ssbo_span(super::MAX_SSBO_BIND_RANGE + 1).is_err());

        // coalesce_overlapping_va_ssbos: adjacent [0x1000..0x1010] & [0x1010..0x1020] stay disjoint;
        // overlapping RO (binding 10) + RW (binding 11) picks RW binding 11 as readback_binding!
        let mut bus = SparseBus::default();
        bus.map_zero(0x1_0000, 64);
        let mk_range = |va: u64, len: u64| {
            viberden_gpu_core::GpuVAddrRange::new(GpuVAddr::new(va), ByteLen::new(len)).unwrap()
        };
        let adj_acc = super::StageSsboAcc {
            slices: vec![
                (ShaderStage::Fragment, 10, vec![0u8; 16]),
                (ShaderStage::Fragment, 11, vec![0u8; 16]),
            ],
            writebacks: vec![
                super::SsboWritebackEntry {
                    binding: 10,
                    guest_va: GpuVAddr::new(0x1_0000),
                    sub_offset: 0,
                    upload_logical: vec![0u8; 16],
                },
                super::SsboWritebackEntry {
                    binding: 11,
                    guest_va: GpuVAddr::new(0x1_0010),
                    sub_offset: 0,
                    upload_logical: vec![0u8; 16],
                },
            ],
            ranges: vec![
                (mk_range(0x1_0000, 16), true),
                (mk_range(0x1_0010, 16), true),
            ],
            any_cap_hit: false,
            probed_bytes: 32,
        };
        let adj = super::coalesce_overlapping_va_ssbos(adj_acc, &mut bus).unwrap();
        assert_eq!(adj.shared_groups.len(), 0);
        assert_eq!(adj.writebacks.len(), 2);

        // [B4]/[D5]: Aligned overlapping RO (0x1_0000..0x1_0020) + RW (0x1_0010..0x1_0030)
        // picks RW binding 11 and preserves min_logical_va = 0x1_0010 (sub_offset = 16)!
        let ro_rw_acc = super::StageSsboAcc {
            slices: vec![
                (ShaderStage::Fragment, 10, vec![0u8; 32]),
                (ShaderStage::Fragment, 11, vec![0u8; 32]),
            ],
            writebacks: vec![super::SsboWritebackEntry {
                binding: 11,
                guest_va: GpuVAddr::new(0x1_0010),
                sub_offset: 0,
                upload_logical: vec![0u8; 32],
            }],
            ranges: vec![
                (mk_range(0x1_0000, 32), false),
                (mk_range(0x1_0010, 32), true),
            ],
            any_cap_hit: false,
            probed_bytes: 64,
        };
        let merged = super::coalesce_overlapping_va_ssbos(ro_rw_acc, &mut bus).unwrap();
        assert_eq!(merged.shared_groups.len(), 1);
        assert_eq!(merged.shared_groups[0].readback_binding, 11);
        assert_eq!(merged.writebacks.len(), 1);
        assert_eq!(merged.writebacks[0].binding, 11);
        assert_eq!(merged.writebacks[0].guest_va, GpuVAddr::new(0x1_0010));
        assert_eq!(merged.writebacks[0].sub_offset, 16);
        assert_eq!(merged.writebacks[0].upload_logical.len(), 32);

        // Overlapping RW (0x1_0000, binding 10) + RW (0x1_0010, binding 11) keeps FIRST writable
        // binding (10) as readback_binding and min_logical_va = 0x1_0000 (sub_offset = 0).
        let dual_writable_acc = super::StageSsboAcc {
            slices: vec![
                (ShaderStage::Fragment, 10, vec![0u8; 32]),
                (ShaderStage::Fragment, 11, vec![0u8; 32]),
            ],
            writebacks: vec![
                super::SsboWritebackEntry {
                    binding: 10,
                    guest_va: GpuVAddr::new(0x1_0000),
                    sub_offset: 0,
                    upload_logical: vec![0u8; 32],
                },
                super::SsboWritebackEntry {
                    binding: 11,
                    guest_va: GpuVAddr::new(0x1_0010),
                    sub_offset: 0,
                    upload_logical: vec![0u8; 32],
                },
            ],
            ranges: vec![
                (mk_range(0x1_0000, 32), true),
                (mk_range(0x1_0010, 32), true),
            ],
            any_cap_hit: false,
            probed_bytes: 64,
        };
        let merged_rw = super::coalesce_overlapping_va_ssbos(dual_writable_acc, &mut bus).unwrap();
        assert_eq!(merged_rw.shared_groups.len(), 1);
        assert_eq!(merged_rw.shared_groups[0].readback_binding, 10);
        assert_eq!(merged_rw.writebacks.len(), 1);
        assert_eq!(merged_rw.writebacks[0].binding, 10);
        assert_eq!(merged_rw.writebacks[0].guest_va, GpuVAddr::new(0x1_0000));
        assert_eq!(merged_rw.writebacks[0].sub_offset, 0);
    }

    #[test]
    fn w22c_tsc_full_sampler_and_custom_border_fail_closed() {
        use viberden_hw_spec::maxwell::{DepthCompareFunc, TscDescriptor};

        // Full TSC: address_u=Border(3), address_v=MirrorOnceClampToEdge(5), address_w=Wrap(0),
        // compare_enable=1, compare_op=Less(1), max_aniso=3 (6x), mag=Linear(2), min=Linear(2),
        // mipmap=Linear(3), mip_lod_bias=1.5 (+384 in S4.8), min_lod=1.0 (256 in U4.8), max_lod=4.0 (1024),
        // border_color = opaque white [1.0, 1.0, 1.0, 1.0].
        let mut w = [0u32; 8];
        w[0] = 3 | (5 << 3) | (1 << 9) | (1 << 10) | (3 << 20);
        w[1] = 2 | (2 << 4) | (3 << 6) | (384 << 12);
        w[2] = 256 | (1024 << 12);
        w[4] = 1.0_f32.to_bits();
        w[5] = 1.0_f32.to_bits();
        w[6] = 1.0_f32.to_bits();
        w[7] = 1.0_f32.to_bits();
        let tsc = TscDescriptor::decode(w).unwrap();
        let cfg = super::build_sampler_from_tsc(&tsc).unwrap();
        assert_eq!(cfg.address_u, Maxwell3dAddressMode::ClampToBorder);
        assert_eq!(cfg.address_v, Maxwell3dAddressMode::MirrorClampToEdge);
        assert_eq!(cfg.address_w, Maxwell3dAddressMode::Repeat);
        assert_eq!(
            cfg.mipmap_mode,
            crate::maxwell_3d_state::Maxwell3dMipmapMode::Linear
        );
        assert_eq!(
            cfg.compare_op,
            Some(crate::maxwell_3d_state::CompareOp::Less)
        );
        assert_eq!(cfg.max_anisotropy_bits, 6.0_f32.to_bits());
        assert_eq!(cfg.mip_lod_bias_bits, 1.5_f32.to_bits());
        assert_eq!(cfg.min_lod_bits, 1.0_f32.to_bits());
        assert_eq!(cfg.max_lod_bits, 4.0_f32.to_bits());
        assert_eq!(
            cfg.border_color,
            crate::maxwell_3d_state::Maxwell3dBorderColor::FloatOpaqueWhite
        );

        // [D1] mipmap=Nearest(2) with raw min_lod=0, max_lod=0 preserves [0.0, 0.0] (no 1000.0 override).
        w[1] = 1 | (1 << 4) | (2 << 6);
        w[2] = 0;
        let cfg_zero = super::build_sampler_from_tsc(&TscDescriptor::decode(w).unwrap()).unwrap();
        assert_eq!(
            cfg_zero.mipmap_mode,
            crate::maxwell_3d_state::Maxwell3dMipmapMode::Nearest
        );
        assert_eq!(cfg_zero.min_lod_bits, 0.0_f32.to_bits());
        assert_eq!(cfg_zero.max_lod_bits, 0.0_f32.to_bits());

        // [B4] mipmap=None(1) with min_lod_clamp > 0 clamps to [0.0, 0.25] (maxLod >= minLod).
        w[1] = 1 | (1 << 4) | (1 << 6);
        w[2] = 512; // min_lod = 2.0, max_lod = 0.0
        let cfg_nomip = super::build_sampler_from_tsc(&TscDescriptor::decode(w).unwrap()).unwrap();
        assert_eq!(cfg_nomip.min_lod_bits, 0.0_f32.to_bits());
        assert_eq!(cfg_nomip.max_lod_bits, 0.25_f32.to_bits());

        // Custom non-standard border color fails closed when address mode uses ClampToBorder.
        w[4] = 0.5_f32.to_bits();
        let err = super::build_sampler_from_tsc(&TscDescriptor::decode(w).unwrap()).unwrap_err();
        assert_eq!(
            err,
            GpuExecError::UnsupportedOp {
                op: "maxwell3d_tsc_custom_border_color"
            }
        );

        // Cover all 8 map_tsc_compare_op variants and all 6 map_tsc_max_anisotropy encodings.
        let cmp_pairs = [
            (
                DepthCompareFunc::Never,
                crate::maxwell_3d_state::CompareOp::Never,
            ),
            (
                DepthCompareFunc::Less,
                crate::maxwell_3d_state::CompareOp::Less,
            ),
            (
                DepthCompareFunc::Equal,
                crate::maxwell_3d_state::CompareOp::Equal,
            ),
            (
                DepthCompareFunc::LessEqual,
                crate::maxwell_3d_state::CompareOp::LessOrEqual,
            ),
            (
                DepthCompareFunc::Greater,
                crate::maxwell_3d_state::CompareOp::Greater,
            ),
            (
                DepthCompareFunc::NotEqual,
                crate::maxwell_3d_state::CompareOp::NotEqual,
            ),
            (
                DepthCompareFunc::GreaterEqual,
                crate::maxwell_3d_state::CompareOp::GreaterOrEqual,
            ),
            (
                DepthCompareFunc::Always,
                crate::maxwell_3d_state::CompareOp::Always,
            ),
        ];
        for (func, exp) in cmp_pairs {
            assert_eq!(super::map_tsc_compare_op(func), exp);
        }
        for (raw, exp) in [
            (0u8, 1.0_f32),
            (1, 2.0),
            (2, 4.0),
            (3, 6.0),
            (4, 8.0),
            (5, 10.0),
            (6, 12.0),
            (7, 16.0),
        ] {
            assert_eq!(super::map_tsc_max_anisotropy(raw).to_bits(), exp.to_bits());
        }
        // Border mode on address_w alone triggers custom border validation; min_lod > 0 with max_lod == 0 preserves 0.0.
        let mut w_bw = [0u32; 8];
        w_bw[0] = 3 << 6; // address_w = Border
        w_bw[1] = 1 | (1 << 4) | (2 << 6); // mipmap = Nearest
        w_bw[2] = 256; // min_lod = 1.0, max_lod = 0.0
        w_bw[4] = 0.25_f32.to_bits();
        assert!(super::build_sampler_from_tsc(&TscDescriptor::decode(w_bw).unwrap()).is_err());
        w_bw[4] = 0;
        let cfg_bw = super::build_sampler_from_tsc(&TscDescriptor::decode(w_bw).unwrap()).unwrap();
        assert_eq!(cfg_bw.max_lod_bits, 1.0_f32.to_bits());
    }

    #[test]
    fn w22c_delta1_b1_b2_tsc_reduction_mirror_once_border_and_tic_geometry() {
        use viberden_hw_spec::maxwell::{TicDescriptor, TscDescriptor};

        // [B1] Varying ONLY w1[11:10] (SamplerReduction): 0=WeightedAverage passes; 1=Min & 2=Max fail closed.
        let mut base = [0u32; 8];
        base[1] = 1 | (1 << 4) | (1 << 6); // mag=Nearest, min=Nearest, mipmap=None, reduction=WeightedAverage(0)
        assert!(super::build_sampler_from_tsc(&TscDescriptor::decode(base).unwrap()).is_ok());
        for red_raw in [1u32, 2u32] {
            let mut w = base;
            w[1] |= red_raw << 10;
            assert_eq!(
                super::build_sampler_from_tsc(&TscDescriptor::decode(w).unwrap()).unwrap_err(),
                GpuExecError::UnsupportedOp {
                    op: "maxwell3d_tsc_sampler_reduction_unsupported"
                }
            );
        }

        // [B1] WrapMode::MirrorOnceBorder (raw = 6) fails closed on U, V, and W independently;
        // MirrorOnceClampToEdge (5) and MirrorOnceClampOgl (7) succeed.
        for shift in [0u32, 3, 6] {
            let mut w_bad = base;
            w_bad[0] = 6u32 << shift;
            assert_eq!(
                super::build_sampler_from_tsc(&TscDescriptor::decode(w_bad).unwrap()).unwrap_err(),
                GpuExecError::UnsupportedOp {
                    op: "maxwell3d_tsc_mirror_once_border_unsupported"
                }
            );
            for ok_mode in [5u32, 7] {
                let mut w_ok = base;
                w_ok[0] = ok_mode << shift;
                assert!(
                    super::build_sampler_from_tsc(&TscDescriptor::decode(w_ok).unwrap()).is_ok()
                );
            }
        }

        // [B2] Pre-read TIC geometry validation fails closed BEFORE reading guest bytes
        // (empty unmapped SparseBus -> InvalidSurface, NOT UnmappedGpuVa!).
        let mut empty_bus = SparseBus::default();
        let tex_va = 0x5_0000u64;
        // 1) Non-square 4x2 cubemap -> maxwell3d_tex_cube_invalid_geometry
        let bad_cube = make_tic_a8b8g8r8(tex_va, 4, 2, true, 0, 3);
        assert_eq!(
            super::read_tic_texture_data(&TicDescriptor::decode(bad_cube).unwrap(), &mut empty_bus)
                .err(),
            Some(GpuExecError::InvalidSurface(
                "maxwell3d_tex_cube_invalid_geometry"
            ))
        );
        // 2) 1x1 texture with mip_levels == 2 -> maxwell3d_tex_mip_levels_exceed_extent
        let mut bad_mips = make_tic_a8b8g8r8(tex_va, 1, 1, true, 0, 1);
        bad_mips[3] |= 1 << 28; // max_mip_level = 1
        bad_mips[7] = 1 << 4; // res_max_mip_level = 1
        assert_eq!(
            super::read_tic_texture_data(&TicDescriptor::decode(bad_mips).unwrap(), &mut empty_bus)
                .err(),
            Some(GpuExecError::InvalidSurface(
                "maxwell3d_tex_mip_levels_exceed_extent"
            ))
        );
        // 3) BC1 (DXT1) on 1D texture fails closed pre-read (#280).
        let mut bc_1d = [0u32; 8];
        bc_1d[0] = 0x24 | (2 << 7) | (2 << 10) | (2 << 13) | (2 << 16); // Dxt1 Unorm
        bc_1d[1] = u32::try_from(tex_va).unwrap();
        bc_1d[2] = 3 << 21; // BlockLinear
        bc_1d[4] = 4 - 1; // width=4, OneD (0) at bits 26:23
        bc_1d[5] = 1 << 31; // height=1, normalized_coords=true
        assert_eq!(
            super::read_tic_texture_data(&TicDescriptor::decode(bc_1d).unwrap(), &mut empty_bus)
                .err(),
            Some(GpuExecError::InvalidSurface(
                "maxwell3d_tex_bc_on_1d_unsupported"
            ))
        );
        // 4) #280 [D3] Non-zero tile_width_in_gobs fails closed pre-read.
        let mut tw_tic = make_tic_a8b8g8r8(tex_va, 4, 4, true, 0, 1);
        tw_tic[3] |= 1 << 10;
        assert_eq!(
            super::read_tic_texture_data(&TicDescriptor::decode(tw_tic).unwrap(), &mut empty_bus)
                .err(),
            Some(GpuExecError::UnsupportedOp {
                op: "maxwell3d_tic_tile_width_in_gobs_unsupported"
            })
        );
        // 5) #280 [D5] align_layer_size uses pixel height: BC1 64x64 7 mips bh=3 -> 0x2000.
        let (_, bc1_64_stride) =
            super::compute_block_linear_mip_layout(64, 64, 1, 4, 4, 8, 3, 0, false, false, 7)
                .unwrap();
        assert_eq!(bc1_64_stride, 0x2000);
        // 6) #280 [D2] sRGB border color coherence: matching passes, mismatched/int fails closed.
        let mut srgb_ok = base;
        srgb_ok[0] = 3 | (1 << 13); // address_u=Border, srgb_conversion=1
        srgb_ok[4..8].copy_from_slice(&[1.0_f32.to_bits(); 4]);
        srgb_ok[2] |= 255 << 24; // srgb_r = 255
        srgb_ok[3] |= (255 << 12) | (255 << 20); // srgb_g = 255, srgb_b = 255
        assert!(super::build_sampler_from_tsc(&TscDescriptor::decode(srgb_ok).unwrap()).is_ok());
        let mut srgb_black = base;
        srgb_black[0] = 3 | (1 << 13);
        srgb_black[7] = 1.0_f32.to_bits(); // FloatOpaqueBlack + srgb_rgb=[0,0,0]
        assert!(super::build_sampler_from_tsc(&TscDescriptor::decode(srgb_black).unwrap()).is_ok());
        let mut srgb_mismatch = srgb_ok;
        srgb_mismatch[2] &= !(0xFF << 24); // srgb_r = 0 != 255
        assert_eq!(
            super::build_sampler_from_tsc(&TscDescriptor::decode(srgb_mismatch).unwrap())
                .unwrap_err(),
            GpuExecError::UnsupportedOp {
                op: "maxwell3d_tsc_custom_border_color"
            }
        );
        let mut srgb_int = base;
        srgb_int[0] = 3 | (1 << 13);
        srgb_int[7] = 1; // IntOpaqueBlack with srgb_conversion=1 -> fails closed
        assert_eq!(
            super::build_sampler_from_tsc(&TscDescriptor::decode(srgb_int).unwrap()).unwrap_err(),
            GpuExecError::UnsupportedOp {
                op: "maxwell3d_tsc_custom_border_color"
            }
        );

        // 7) Wave 23A: Block-linear ASTC_2D_4X4 8x8 with 2 mips decodes to RGBA8 UNORM.
        let mut astc_bus = SparseBus::default();
        let astc_va = 0x7_0000u64;
        astc_bus.map_zero(astc_va, 0x1000);
        // Write 4x4 green void-extent block at mip0 block(0,0) (offset 0) and blue at mip1 (offset 512).
        let ve_green: u128 = 0xFFFF_FFFF_FFFF_FDFCu128 | (0xFFFFu128 << 80) | (0xFFFFu128 << 112);
        let ve_blue: u128 = 0xFFFF_FFFF_FFFF_FDFCu128 | (0xFFFFu128 << 96) | (0xFFFFu128 << 112);
        astc_bus.write_bytes(astc_va, &ve_green.to_le_bytes());
        astc_bus.write_bytes(astc_va + 512, &ve_blue.to_le_bytes());
        let mut astc_tic = [0u32; 8];
        astc_tic[0] = 0x40 | (2 << 7) | (2 << 10) | (2 << 13) | (2 << 16); // ASTC_2D_4X4 Unorm
        astc_tic[1] = u32::try_from(astc_va).unwrap();
        astc_tic[2] = 3 << 21; // BlockLinear
        astc_tic[3] = 1 << 28; // max_mip_level = 1
        astc_tic[4] = (8 - 1) | (1 << 23); // width=8, TwoD
        astc_tic[5] = (8 - 1) | (1 << 31); // height=8, normalized=true
        astc_tic[7] = 1 << 4; // res_max_mip_level = 1
        let astc_dec =
            super::read_tic_texture_data(&TicDescriptor::decode(astc_tic).unwrap(), &mut astc_bus)
                .unwrap();
        assert_eq!(astc_dec.vk_format, vk::Format::R8G8B8A8_UNORM);
        assert!(!astc_dec.is_bc);
        assert_eq!(astc_dec.mip_levels, 2);
        assert_eq!(astc_dec.pixels.len(), (8 * 8 + 4 * 4) * 4);
        assert_eq!(astc_dec.mip_regions[0].buffer_offset, 0);
        assert_eq!(astc_dec.mip_regions[1].buffer_offset, 8 * 8 * 4);
        assert_eq!(&astc_dec.pixels[0..4], &[0, 255, 0, 255]);
        assert_eq!(&astc_dec.pixels[256..260], &[0, 0, 255, 255]);
    }

    #[test]
    fn w22c_b3_b5_b6_b7_d4_block_linear_mip_layout_and_guards() {
        // [B5] AdjustTileSize exact thresholds (non-POT blocks_y = 9, depth = 3, edge cases).
        assert_eq!(super::adjust_tile_size(0, 8, 16), 0);
        assert_eq!(super::adjust_tile_size(4, 8, 1), 0);
        assert_eq!(super::adjust_tile_size(2, 8, 8), 0);
        assert_eq!(super::adjust_tile_size(2, 8, 9), 1);
        assert_eq!(super::adjust_tile_size(2, 8, 16), 1);
        assert_eq!(super::adjust_tile_size(2, 8, 17), 2);
        assert_eq!(super::adjust_tile_size(2, 1, 1), 0);
        assert_eq!(super::adjust_tile_size(2, 1, 2), 1);
        assert_eq!(super::adjust_tile_size(2, 1, 3), 2);
        assert_eq!(super::adjust_tile_size(6, 8, 1024), 5);

        // [B5] Tegra X1 block-linear mipmap chain reference vectors (Vibeden util.cpp):
        // 1) 1024x1024 A8B8G8R8 bh=2 10 mips == 0x556000
        let (full_1k_mips, full_1k_stride) =
            super::compute_block_linear_mip_layout(1024, 1024, 1, 1, 1, 4, 2, 0, false, false, 10)
                .unwrap();
        assert_eq!(full_1k_mips.len(), 10);
        assert_eq!(full_1k_stride, 0x0055_6000);
        // 2) 128x128 BC3 bh=2 8 mips == 0x6000
        let (bc3_mips, bc3_stride) =
            super::compute_block_linear_mip_layout(128, 128, 1, 4, 4, 16, 2, 0, false, false, 8)
                .unwrap();
        assert_eq!(bc3_mips.len(), 8);
        assert_eq!(bc3_stride, 0x6000);
        // 3) Small array 4x4 A8B8G8R8 bh=2 3 mips == 1536 (NOT 2048!)
        let (_, small_arr_stride) =
            super::compute_block_linear_mip_layout(4, 4, 1, 1, 1, 4, 2, 0, false, false, 3)
                .unwrap();
        assert_eq!(small_arr_stride, 1536);
        // 4) Single-mip (total_mips == 1) preserves bh=2 unshrunk even for 4x4.
        let (single_mips, single_stride) =
            super::compute_block_linear_mip_layout(4, 4, 1, 1, 1, 4, 2, 0, false, false, 1)
                .unwrap();
        assert_eq!(single_mips[0].height_log2, 2);
        assert_eq!(single_stride, 2048);
        // 5) 1D with tic.height > 1 forces mh = 1 on every mip.
        let (one_d_mips, _) =
            super::compute_block_linear_mip_layout(16, 64, 1, 1, 1, 4, 1, 0, true, false, 3)
                .unwrap();
        assert!(one_d_mips.iter().all(|m| m.height == 1 && m.blocks_y == 1));
        // 6) 3D with depth = 3 keeps bd = 2 on mip 0.
        let (vol_3d_mips, _) =
            super::compute_block_linear_mip_layout(8, 8, 3, 1, 1, 4, 0, 2, false, true, 2).unwrap();
        assert_eq!(vol_3d_mips[0].depth_log2, 2);
        assert_eq!(vol_3d_mips[1].depth_log2, 0);

        let mut bus = SparseBus::default();
        let tex_va = 0x5_0000u64;
        bus.map_zero(tex_va, 0x4000);

        // [B7] Pitch texture with mip_levels > 1, array_layers > 1, or is_3d fails closed.
        let mut pitch_mip = make_tic_a8b8g8r8(tex_va, 4, 4, false, 32, 1);
        pitch_mip[3] |= 1 << 28;
        pitch_mip[7] = 1 << 4;
        assert_eq!(
            super::read_tic_texture_data(
                &viberden_hw_spec::maxwell::TicDescriptor::decode(pitch_mip).unwrap(),
                &mut bus,
            )
            .err(),
            Some(GpuExecError::UnsupportedOp {
                op: "maxwell3d_tic_layout"
            })
        );
        let mut pitch_arr = make_tic_a8b8g8r8(tex_va, 4, 4, false, 32, 5);
        pitch_arr[5] = (4 - 1) | ((2 - 1) << 16) | (1 << 31);
        assert_eq!(
            super::read_tic_texture_data(
                &viberden_hw_spec::maxwell::TicDescriptor::decode(pitch_arr).unwrap(),
                &mut bus,
            )
            .err(),
            Some(GpuExecError::UnsupportedOp {
                op: "maxwell3d_tic_layout"
            })
        );
        let mut pitch_3d = make_tic_a8b8g8r8(tex_va, 4, 4, false, 32, 2);
        pitch_3d[5] = (4 - 1) | ((2 - 1) << 16) | (1 << 31);
        assert_eq!(
            super::read_tic_texture_data(
                &viberden_hw_spec::maxwell::TicDescriptor::decode(pitch_3d).unwrap(),
                &mut bus,
            )
            .err(),
            Some(GpuExecError::UnsupportedOp {
                op: "maxwell3d_tic_layout"
            })
        );

        // [B3] Odd-dim D16_UNORM (3x3, 2 mips) aligns mip1 buffer_offset to 4 (20, not 18).
        let mut d16_w = [0u32; 8];
        d16_w[0] = 0x3A | (2 << 7) | (2 << 10) | (2 << 13) | (2 << 16);
        d16_w[1] = u32::try_from(tex_va).unwrap();
        d16_w[2] = 3 << 21;
        d16_w[3] = 1 << 28;
        d16_w[4] = (3 - 1) | (1 << 23);
        d16_w[5] = (3 - 1) | (1 << 31);
        d16_w[7] = 1 << 4;
        let d16_dec = super::read_tic_texture_data(
            &viberden_hw_spec::maxwell::TicDescriptor::decode(d16_w).unwrap(),
            &mut bus,
        )
        .unwrap();
        assert_eq!(d16_dec.vk_format, vk::Format::D16_UNORM);
        assert_eq!(d16_dec.mip_regions[0].buffer_offset, 0);
        assert_eq!(d16_dec.mip_regions[1].buffer_offset, 20);

        // [D4] res_min_mip_level == res_max_mip_level < max_mip_level selects single mip level 1.
        let mut sub_mip = make_tic_a8b8g8r8(tex_va, 4, 4, true, 0, 1);
        sub_mip[3] |= 2 << 28; // max_mip_level = 2
        sub_mip[7] = 1 | (1 << 4); // res_min_mip_level = 1, res_max_mip_level = 1
        let sub_dec = super::read_tic_texture_data(
            &viberden_hw_spec::maxwell::TicDescriptor::decode(sub_mip).unwrap(),
            &mut bus,
        )
        .unwrap();
        assert_eq!(sub_dec.mip_levels, 1);
        assert_eq!((sub_dec.width, sub_dec.height), (2, 2));
        // res_min_mip_level > max_mip_level clamps to max_mip_level; Texture2DNoMipmap forces mip_levels = 1.
        let mut bad_mip = make_tic_a8b8g8r8(tex_va, 4, 4, true, 0, 1);
        bad_mip[7] = 2;
        let clamped_mip = super::read_tic_texture_data(
            &viberden_hw_spec::maxwell::TicDescriptor::decode(bad_mip).unwrap(),
            &mut bus,
        )
        .unwrap();
        assert_eq!(clamped_mip.mip_levels, 1);
        assert_eq!((clamped_mip.width, clamped_mip.height), (4, 4));
        let mut nomip_w = make_tic_a8b8g8r8(tex_va, 4, 4, true, 0, 7);
        nomip_w[3] |= 2 << 28;
        nomip_w[7] = 2 << 4;
        let nomip_dec = super::read_tic_texture_data(
            &viberden_hw_spec::maxwell::TicDescriptor::decode(nomip_w).unwrap(),
            &mut bus,
        )
        .unwrap();
        assert_eq!(nomip_dec.mip_levels, 1);
    }

    #[test]
    fn w22c_b6_tic_target_mismatch_fails_closed() {
        let mut bus = SparseBus::default();
        let tex_va = 0x5_0000u64;
        bus.map_zero(tex_va, 0x4000);
        // [B6] fetch_maxwell_textures_2d fails closed when TIC target != shader expected target.
        let hdr_pool_va = 0x6_0000u64;
        let smp_pool_va = 0x6_1000u64;
        let cb_va = 0x6_2000u64;
        bus.map_zero(hdr_pool_va, 64);
        bus.map_zero(smp_pool_va, 64);
        bus.map_zero(cb_va, 64);
        let cube_w = make_tic_a8b8g8r8(tex_va, 4, 4, true, 0, 3);
        let cube_bytes: Vec<u8> = cube_w.iter().flat_map(|w| w.to_le_bytes()).collect();
        bus.write_bytes(hdr_pool_va, &cube_bytes);
        let mut tsc_ok = [0u32; 8];
        tsc_ok[1] = 1 | (1 << 4) | (1 << 6);
        let tsc_bytes: Vec<u8> = tsc_ok.iter().flat_map(|w| w.to_le_bytes()).collect();
        bus.write_bytes(smp_pool_va, &tsc_bytes);
        let mismatch_err = super::fetch_maxwell_textures_2d(
            ShaderStage::Fragment,
            &[viberden_shader::Texture2dBinding {
                binding: viberden_shader::texture_2d_descriptor_binding(ShaderStage::Fragment, 0),
                cbuf_binding: Some(0),
                cbuf_byte_offset: 0,
                target: TexTarget::Color2D,
            }],
            &[Some(Maxwell3dConstBufferBinding {
                address: GpuVAddr::new(cb_va),
                size: 64,
            })],
            0,
            true,
            Maxwell3dDescriptorPool {
                address: GpuVAddr::new(hdr_pool_va),
                limit: 1,
            },
            Maxwell3dDescriptorPool {
                address: GpuVAddr::new(smp_pool_va),
                limit: 1,
            },
            &mut bus,
        )
        .unwrap_err();
        assert_eq!(
            mismatch_err,
            GpuExecError::InvalidSurface("maxwell3d_tic_target_mismatch")
        );
    }

    #[test]
    fn w22c_tic_mipmaps_bc1_array_cube_3d_swizzle_and_unnorm_mask() {
        assert_eq!(super::ceil_div_u32(0, 4), 0);
        assert_eq!(super::ceil_div_u32(1, 4), 1);
        assert_eq!(super::ceil_div_u32(4, 4), 1);
        assert_eq!(super::ceil_div_u32(5, 4), 2);
        assert_eq!(super::ceil_div_u32(7, 1), 7);

        // Block-linear BC1 (DXT1, fmt=0x24) 8x8 with 2 mip levels (8x8 = 2x2 blocks, 4x4 = 1x1 block)
        // + swizzle [G, B, A, One] + normalized_coords = false.
        let mut bus = SparseBus::default();
        let tex_va = 0x5_0000u64;
        bus.map_zero(tex_va, 0x4000);
        let mut tic_w = [0u32; 8];
        // word0: fmt=0x24 (Dxt1), r/g/b/a=Unorm(2), swizzle x=G(3), y=B(4), z=A(5), w=OneFloat(7)
        tic_w[0] = 0x24
            | (2 << 7)
            | (2 << 10)
            | (2 << 13)
            | (2 << 16)
            | (3 << 19)
            | (4 << 22)
            | (5 << 25)
            | (7 << 28);
        tic_w[1] = u32::try_from(tex_va).unwrap();
        tic_w[2] = 3 << 21; // BlockLinear (header_version = 3)
        tic_w[3] = 1 << 28; // max_mip_level = 1 (bits 31:28)
        tic_w[4] = (8 - 1) | (1 << 23); // width=8, TwoD (1) at bits 26:23
        tic_w[5] = 8 - 1; // height=8, depth=1, normalized_coords=false (bit 31 = 0)
        tic_w[7] = 1 << 4; // res_max_mip_level = 1
        let tic = viberden_hw_spec::maxwell::TicDescriptor::decode(tic_w).unwrap();
        assert!(!tic.normalized_coords);
        let dec = super::read_tic_texture_data(&tic, &mut bus).unwrap();
        assert_eq!(dec.vk_format, vk::Format::BC1_RGBA_UNORM_BLOCK);
        assert!(dec.is_bc);
        assert_eq!(dec.mip_levels, 2);
        assert_eq!(dec.mip_regions.len(), 2);
        assert_eq!(dec.mip_regions[0].width, 8);
        assert_eq!(dec.mip_regions[1].width, 4);
        // mip0: 2*2*8 = 32 bytes; mip1: 1*1*8 = 8 bytes -> total 40 bytes.
        assert_eq!(dec.pixels.len(), 40);
        assert_eq!(
            dec.swizzle,
            [
                vk::ComponentSwizzle::G,
                vk::ComponentSwizzle::B,
                vk::ComponentSwizzle::A,
                vk::ComponentSwizzle::ONE,
            ]
        );

        // Cubemap (6 layers, tex_type=3 at w4[26:23]) decodes cleanly.
        let mut cube_w = tic_w;
        cube_w[3] = 0; // max_mip_level = 0
        cube_w[4] = (4 - 1) | (3 << 23); // width=4, Cubemap (3)
        cube_w[5] = (4 - 1) | (1 << 31); // height=4, normalized_coords=true
        cube_w[7] = 0;
        let cube_dec = super::read_tic_texture_data(
            &viberden_hw_spec::maxwell::TicDescriptor::decode(cube_w).unwrap(),
            &mut bus,
        )
        .unwrap();
        assert_eq!(cube_dec.target, TexTarget::ColorCube);
        assert_eq!(cube_dec.array_layers, 6);
        assert_eq!(cube_dec.pixels.len(), 6 * 8);

        // 3D texture (tex_type=2, 4x4x4 RGBA8, 2 mips, res_min_mip=1, res_max_mip=1) -> 2x2x2 = 32 bytes.
        let mut tex3d_w = make_tic_a8b8g8r8(tex_va, 4, 4, true, 0, 2);
        tex3d_w[3] |= (1 << 28) | (1 << 6); // max_mip_level=1, block_depth_log2=1
        tex3d_w[5] = (4 - 1) | ((4 - 1) << 16) | (1 << 31); // height=4, depth=4
        tex3d_w[7] = 1 | (1 << 4); // res_min_mip=1, res_max_mip=1
        let d3 = super::read_tic_texture_data(
            &viberden_hw_spec::maxwell::TicDescriptor::decode(tex3d_w).unwrap(),
            &mut bus,
        )
        .unwrap();
        assert_eq!(d3.target, TexTarget::Color3D);
        assert_eq!((d3.width, d3.height, d3.depth), (2, 2, 2));
        assert_eq!(d3.pixels.len(), 2 * 2 * 2 * 4);

        // Multi-layer Array2D (block_height_log2=2 -> gob_block=2048, mip0 foot=512 -> layer_stride=2048):
        // layer 0 has 0xAA, layer 1 at +2048 has 0xBB. Tests both array_layers > 1 and base_layer > 0!
        bus.write_bytes(tex_va, &[0xAAu8; 4]);
        bus.write_bytes(tex_va + 2048, &[0xBBu8; 4]);
        let mut arr_w = make_tic_a8b8g8r8(tex_va, 4, 4, true, 2, 5); // TwoDArray (5), block_h=2
        arr_w[5] = (4 - 1) | ((2 - 1) << 16) | (1 << 31); // height=4, depth(layers)=2
        let arr_dec = super::read_tic_texture_data(
            &viberden_hw_spec::maxwell::TicDescriptor::decode(arr_w).unwrap(),
            &mut bus,
        )
        .unwrap();
        assert_eq!(arr_dec.array_layers, 2);
        assert_eq!(arr_dec.pixels[0], 0xAA);
        assert_eq!(arr_dec.pixels[64], 0xBB);

        // Single-layer view with base_layer=1 (w4[18:16] = 1) reads directly from +2048 (0xBB).
        let mut bl1_w = make_tic_a8b8g8r8(tex_va, 4, 4, true, 2, 5);
        bl1_w[4] |= 1 << 16; // base_layer = 1
        bl1_w[5] = (4 - 1) | (1 << 31); // depth(layers)=1
        let bl1_dec = super::read_tic_texture_data(
            &viberden_hw_spec::maxwell::TicDescriptor::decode(bl1_w).unwrap(),
            &mut bus,
        )
        .unwrap();
        assert_eq!(bl1_dec.array_layers, 1);
        assert_eq!(bl1_dec.pixels[0], 0xBB);

        // compute_unnormalized_tex_masks tracks VS/FS bits and ignores normalized / slot >= 128.
        let make_tex = |stage, slot, normalized_coords| super::DecodedTexture2d {
            stage,
            slot,
            format: viberden_gpu_core::PixelFormat::Rgba8Unorm,
            width: 1,
            height: 1,
            depth: 1,
            array_layers: 1,
            mip_levels: 1,
            target: TexTarget::Color2D,
            vk_format: vk::Format::R8G8B8A8_UNORM,
            is_bc: false,
            aspect: vk::ImageAspectFlags::COLOR,
            swizzle: [vk::ComponentSwizzle::IDENTITY; 4],
            sampler: Maxwell3dSamplerConfig::default(),
            mip_regions: Vec::new(),
            pixels: std::sync::Arc::from([]),
            guest_range: None,
            content_id: 0,
            normalized_coords,
        };
        let (vs_m, fs_m) = super::compute_unnormalized_tex_masks(&[
            make_tex(ShaderStage::Vertex, 2, false),
            make_tex(ShaderStage::Vertex, 3, true),
            make_tex(ShaderStage::Fragment, 0, false),
            make_tex(ShaderStage::Fragment, 128, false),
        ]);
        assert_eq!(vs_m, 1u128 << 2);
        assert_eq!(fs_m, 1u128 << 0);
    }

    #[test]
    fn rtx_w22b_sink_draw_ssbo_red_and_depth_fallback_sync() {
        // Closes Wave 22B [D1] (post-draw depth_fallback_logs sync) and [D2] (live VkMaxwell3dSink::draw
        // with SSBO RED.E.ADD.U32 writeback on emulated D24 + mandated_early_z).
        let mut bus = SparseBus::default();
        let mut exec = MaxwellChannelExecutor::new(
            ChannelHandle::from_raw_parts(1, 31).unwrap(),
            GpuExecLimits::default(),
        )
        .unwrap();
        let mut sink = VkMaxwell3dSink::new_with_d24_unorm_s8(
            VkMaxwell3dSinkConfig {
                policies: PolicySet::resolve(&[], None).effective,
                validation: true,
                device_name_filter: None,
                ..VkMaxwell3dSinkConfig::default()
            },
            false,
        );

        let (rt_va, zeta_va, prog_va, vb_va, cb_va, ssbo_va) = (
            0x0010_0000u64,
            0x0020_0000u64,
            0x0030_0000u64,
            0x0040_0000u64,
            0x0041_0000u64,
            0x0042_0000u64,
        );
        bus.map_zero(rt_va, 4 * 4 * 4);
        bus.map_zero(zeta_va, 4 * 4 * 4);
        bus.map_zero(ssbo_va, 64);

        let mut cb_bytes = [0u8; 16];
        cb_bytes[0..8].copy_from_slice(&ssbo_va.to_le_bytes());
        bus.write_bytes(cb_va, &cb_bytes);

        // Fullscreen triangle at z = 0.25 (< cleared depth 0.5).
        let mut vb_bytes = Vec::new();
        for (x, y, z, w) in [
            (-1.0_f32, -1.0_f32, 0.25_f32, 1.0_f32),
            (3.0_f32, -1.0_f32, 0.25_f32, 1.0_f32),
            (-1.0_f32, 3.0_f32, 0.25_f32, 1.0_f32),
        ] {
            for f in [x, y, z, w] {
                vb_bytes.extend_from_slice(&f.to_le_bytes());
            }
        }
        bus.write_bytes(vb_va, &vb_bytes);

        let vs = build_shader_stream(
            MaxwellHeader::synthetic_vertex(&[(0, 0xF)], 0xF, &[]),
            &[enc_ald(0, 0x80, 3), enc_ast(0, 0x70, 3), enc_exit()],
        );
        // Exact amberlith stencil RED.E.ADD.U32 [R0], R2 (0xebf9000000070002)
        let ldc64_r0 = (0xEF90u64 << 48) | (5u64 << 48) | (7u64 << 16) | (255u64 << 8);
        let red_e_add_u32: u64 = 0xEBF9_0000_0007_0002;
        let fs = build_shader_stream(
            MaxwellHeader::synthetic_fragment(&[], 0xF, false),
            &[
                ldc64_r0,
                enc_mov32i(2, 1),
                red_e_add_u32,
                enc_mov32i(0, 1.0_f32.to_bits()),
                enc_mov32i(1, 0.0_f32.to_bits()),
                enc_mov32i(2, 0.0_f32.to_bits()),
                enc_mov32i(3, 1.0_f32.to_bits()),
                enc_exit(),
            ],
        );
        bus.write_bytes(prog_va, &vs);
        bus.write_bytes(prog_va + 0x400, &fs);

        let mut pb = Vec::new();
        push_one(&mut pb, 0x0000, 0xB197);
        push_bind_rt0(&mut pb, rt_va, 4 * 4, 4, 0xD5, 1 << 12);
        push_inc(
            &mut pb,
            maxwell3d_reg::ZETA_BASE,
            &[0, u32::try_from(zeta_va).unwrap(), 0x14, 1 << 12],
        );
        push_inc(&mut pb, maxwell3d_reg::ZETA_SIZE_BASE, &[4, 4, 1]);
        push_one(&mut pb, maxwell3d_reg::ZETA_ENABLE, 1);
        push_bind_viewport(&mut pb, 4, 4);
        push_programs_and_vb(&mut pb, prog_va, 0, 0x400, vb_va, vb_bytes.len(), 16);
        push_one(&mut pb, maxwell3d_reg::COLOR_MASK_BASE, 0x1111);
        push_one(
            &mut pb,
            maxwell3d_reg::VERTEX_ATTRIB_FORMAT_BASE,
            (7 << 27) | (0x01 << 21),
        );
        push_one(&mut pb, maxwell3d_reg::CLEAR_DEPTH, 0.5_f32.to_bits());
        push_one(&mut pb, maxwell3d_reg::CLEAR_SURFACE, 0x3D);
        push_one(&mut pb, maxwell3d_reg::DEPTH_TEST_ENABLE, 1);
        push_one(&mut pb, maxwell3d_reg::DEPTH_WRITE_ENABLE, 1);
        push_one(&mut pb, maxwell3d_reg::DEPTH_TEST_FUNC, 0x201); // Less
        push_one(&mut pb, maxwell3d_reg::MANDATED_EARLY_Z, 1);
        push_inc(
            &mut pb,
            maxwell3d_reg::CONST_BUFFER_SIZE,
            &[16, 0, u32::try_from(cb_va).unwrap()],
        );
        push_one(
            &mut pb,
            maxwell3d_reg::BIND_GROUPS_BASE
                + 4 * maxwell3d_reg::BIND_GROUP_STRIDE
                + maxwell3d_reg::BIND_GROUP_CB_OFFSET,
            1,
        );
        push_one(&mut pb, maxwell3d_reg::DRAW_BEGIN, 4);
        push_one(&mut pb, maxwell3d_reg::VERTEX_BUFFER_FIRST, 0);
        push_one(&mut pb, maxwell3d_reg::VERTEX_BUFFER_COUNT, 3);
        push_one(&mut pb, maxwell3d_reg::DRAW_END, 0);

        let pb_va = 0x0050_0000u64;
        bus.write_words(pb_va, &pb);
        exec.submit_gpfifo_with_3d_sink(
            WorkSeq::new(1),
            &[make_gpfifo_entry(pb_va, pb.len())],
            &mut bus,
            &mut sink,
        )
        .unwrap();

        let mut counter_bytes = [0u8; 4];
        bus.read_gpu(GpuVAddr::new(ssbo_va), &mut counter_bytes)
            .unwrap();
        assert_eq!(u32::from_le_bytes(counter_bytes), 16);
        assert_eq!(sink.ssbo_probed_bytes(), 64);
        assert_eq!(sink.ssbo_alias_rejects(), 0);
        let logs = sink.depth_fallback_logs();
        assert!(
            logs.iter()
                .any(|l| l == crate::maxwell_3d::DEPTH_FALLBACK_D24_VIA_D32_LOG)
        );
        assert!(
            logs.iter()
                .any(|l| l == crate::maxwell_3d::DEPTH_FALLBACK_D24_EARLY_Z_UNQUANTIZED_LOG)
        );
        let report = sink.finish().unwrap();
        assert_eq!(report.error_count, 0);
        assert_eq!(report.warning_count, 0);
    }

    #[test]
    fn w22c_d2_d5_clamp_linear_border_mirror_once_and_monotonic_depth_logs() {
        use viberden_hw_spec::maxwell::TscDescriptor;

        // [D2] WrapMode::Clamp (4) under Nearest (mag=1, min=1) -> ClampToEdge, does NOT validate border color.
        let mut w_nearest = [0u32; 8];
        w_nearest[0] = 4; // address_u = Clamp(4), v/w = Wrap(0)
        w_nearest[1] = 1 | (1 << 4) | (1 << 6); // mag=Nearest(1), min=Nearest(1), mip=None(1)
        w_nearest[4] = 0.25_f32.to_bits(); // custom border ignored when uses_border=false
        let tsc_nearest = TscDescriptor::decode(w_nearest).unwrap();
        let cfg_nearest = super::build_sampler_from_tsc(&tsc_nearest).unwrap();
        assert_eq!(cfg_nearest.address_u, Maxwell3dAddressMode::ClampToEdge);

        // [D2] WrapMode::Clamp (4) under mag_filter=Linear -> ClampToBorder + validates border color!
        let mut w_linear = w_nearest;
        w_linear[1] = 2 | (1 << 4) | (1 << 6); // mag=Linear(2), min=Nearest(1), mip=None(1)
        let tsc_linear_custom = TscDescriptor::decode(w_linear).unwrap();
        assert_eq!(
            super::build_sampler_from_tsc(&tsc_linear_custom),
            Err(GpuExecError::UnsupportedOp {
                op: "maxwell3d_tsc_custom_border_color"
            })
        );
        w_linear[4] = 0.0_f32.to_bits(); // standard transparent black passes
        let tsc_linear_ok = TscDescriptor::decode(w_linear).unwrap();
        let cfg_linear = super::build_sampler_from_tsc(&tsc_linear_ok).unwrap();
        assert_eq!(cfg_linear.address_u, Maxwell3dAddressMode::ClampToBorder);

        // When mag_filter=Nearest and only min_filter=Linear, WrapMode::Clamp stays ClampToEdge:
        let mut w_min_linear = w_linear;
        w_min_linear[1] = 1 | (2 << 4) | (1 << 6); // mag=Nearest(1), min=Linear(2), mip=None(1)
        let tsc_min_linear = TscDescriptor::decode(w_min_linear).unwrap();
        assert_eq!(
            super::build_sampler_from_tsc(&tsc_min_linear)
                .unwrap()
                .address_u,
            Maxwell3dAddressMode::ClampToEdge
        );

        // MirrorOnceBorder (6) stays fail-closed per Wave 22C Delta-1 (c3df890).
        let mut w_mob = [0u32; 8];
        w_mob[0] = 6 << 3; // address_v = MirrorOnceBorder(6)
        w_mob[1] = 1 | (1 << 4) | (1 << 6); // Nearest, mip=None(1)
        let tsc_mob = TscDescriptor::decode(w_mob).unwrap();
        assert_eq!(
            super::build_sampler_from_tsc(&tsc_mob),
            Err(GpuExecError::UnsupportedOp {
                op: "maxwell3d_tsc_mirror_once_border_unsupported"
            })
        );

        // [D5] merge_depth_fallback_logs is monotonic and deduplicated across session recreations.
        let mut merged = vec![String::from("log_a"), String::from("log_b")];
        super::merge_depth_fallback_logs(&mut merged, &[String::from("log_b")]);
        assert_eq!(merged, vec!["log_a", "log_b"]);
        super::merge_depth_fallback_logs(
            &mut merged,
            &[String::from("log_a"), String::from("log_c")],
        );
        assert_eq!(merged, vec!["log_a", "log_b", "log_c"]);
    }

    #[test]
    fn w23a_b4_b5_astc_align_layer_size_and_pre_decode_limit() {
        use crate::maxwell_3d_state::Maxwell3dMipCopyRegion;
        // [B4] AlignLayerSize aligns base_height to a multiple of block_h before adjust_tile_size
        // (Vibeden util.cpp:306-309):
        // - ASTC_2D_5X5 16x7 bh=1: ceil(7/5)*5 = 10 > 8 -> bh stays 1 -> 0x400 (not 0x200).
        let (_, stride_5x5) =
            super::compute_block_linear_mip_layout(16, 7, 1, 5, 5, 16, 1, 0, false, false, 1)
                .unwrap();
        assert_eq!(stride_5x5, 0x400);
        // - ASTC_2D_12X12 16x15 bh=2: ceil(15/12)*12 = 24 > 16 -> bh stays 2 -> 0x800 (not 0x400).
        let (_, stride_12x12) =
            super::compute_block_linear_mip_layout(16, 15, 1, 12, 12, 16, 2, 0, false, false, 1)
                .unwrap();
        assert_eq!(stride_12x12, 0x800);
        // - BC1 64x64 7 mips bh=3 remains 0x2000.
        let (_, stride_bc1) =
            super::compute_block_linear_mip_layout(64, 64, 1, 4, 4, 8, 3, 0, false, false, 7)
                .unwrap();
        assert_eq!(stride_bc1, 0x2000);

        // [B5] Pre-decode surface limit rejects oversized ASTC 12x12 BEFORE reading/decoding blocks:
        // 8192x4097 RGBA8 = 134_250_496 B > 128 MiB MAX_ASTC_DECODED_SURFACE_BYTES (Wave 26A1);
        // passing empty raw_bytes proves LimitExceeded fires before any slice lookup or decode call.
        let oversized_region = [Maxwell3dMipCopyRegion {
            mip_level: 0,
            width: 8192,
            height: 4097,
            depth: 1,
            buffer_offset: 0,
            buffer_row_length: 0,
            buffer_image_height: 0,
        }];
        let err =
            super::decode_astc_2d_mip_chain(&[], &oversized_region, 1, 12, 12, false).unwrap_err();
        assert!(
            matches!(err, GpuExecError::LimitExceeded { .. }),
            "expected pre-decode LimitExceeded, got {err:?}"
        );
    }

    #[test]
    fn w25a_zeta_msaa_mismatch_fails_closed() {
        let bus = SparseBus::default();
        let rt_range =
            viberden_gpu_core::GpuVAddrRange::new(GpuVAddr::new(0x2000), ByteLen::new(64)).unwrap();
        let mk_zeta = |w: u32, h: u32| viberden_gpu_core::Maxwell3dZetaTarget {
            address: GpuVAddr::new(0x4000),
            width: w,
            height: h,
            depth: 1,
            format: 0x0A,
            layout: viberden_gpu_core::Maxwell3dSurfaceLayout::Linear,
            enabled: true,
            range: viberden_gpu_core::GpuVAddrRange::new(GpuVAddr::new(0x4000), ByteLen::new(64))
                .unwrap(),
        };
        assert_eq!(
            super::validate_zeta_matches(
                Some(mk_zeta(4, 4)),
                4,
                4,
                Some(rt_range),
                true,
                false,
                &bus
            ),
            Ok(MaxwellZetaFormat::Z32Float)
        );
        assert_eq!(
            super::validate_zeta_matches(
                Some(mk_zeta(8, 8)),
                4,
                4,
                Some(rt_range),
                true,
                false,
                &bus
            ),
            Ok(MaxwellZetaFormat::Z32Float)
        );
        assert_eq!(
            super::validate_zeta_matches(
                Some(mk_zeta(6, 4)),
                4,
                4,
                Some(rt_range),
                true,
                false,
                &bus
            ),
            Ok(MaxwellZetaFormat::Z32Float)
        );
        assert_eq!(
            super::validate_zeta_matches(
                Some(mk_zeta(0, 4)),
                4,
                4,
                Some(rt_range),
                true,
                false,
                &bus
            ),
            Err(GpuExecError::InvalidSurface("maxwell3d_zeta_dims_mismatch"))
        );
    }

    #[test]
    fn w25a_sink_storage_image_fetch_alias_zeta_and_writeback() {
        use super::BIND_GROUP_STAGE_FRAGMENT;
        use viberden_shader::ir::{
            StorageImageBinding, StorageImageDim, StorageImageFormat, StorageImageHandle,
        };
        use viberden_shader::{Texture2dBinding, storage_image_descriptor_binding};

        let mut bus = SparseBus::default();
        let (cb_va, header_pool_va, sampler_pool_va, img_va) = (
            0x0010_0000u64,
            0x0020_0000u64,
            0x0021_0000u64,
            0x0030_0000u64,
        );
        bus.map_zero(img_va, 64);
        // Handle word has high bits (1 << 20) set to kill `& 0x000F_FFFF` -> `^`/`|` mutants,
        // and selects TIC index 1 == pool.limit (kills `>` -> `>=`/`==`/`<` mutants).
        let handle_tic1: u32 = 1 | (1 << 20);
        bus.write_bytes(cb_va, &handle_tic1.to_le_bytes());

        // Write valid Pitch RGBA8 TIC at slot 1 (offset 32) and a Nearest TSC at slot 1.
        let header_w = make_tic_a8b8g8r8(img_va, 2, 2, false, 32, 1);
        for (i, w) in header_w.iter().enumerate() {
            bus.write_bytes(header_pool_va + 32 + (i as u64) * 4, &w.to_le_bytes());
        }
        let mut sampler_w = [0u32; 8];
        sampler_w[1] = 1 | (1 << 4) | (1 << 6); // Nearest
        for (i, w) in sampler_w.iter().enumerate() {
            bus.write_bytes(sampler_pool_va + 32 + (i as u64) * 4, &w.to_le_bytes());
        }

        let dummy_rt = Maxwell3dRenderTarget {
            slot: 0,
            address: GpuVAddr::new(0x0050_0000),
            width: 8,
            height: 2,
            depth: 1,
            format: 0xD5,
            layout: viberden_gpu_core::Maxwell3dSurfaceLayout::Linear,
            range: viberden_gpu_core::GpuVAddrRange::new(
                GpuVAddr::new(0x0050_0000),
                ByteLen::new(16),
            )
            .unwrap(),
        };
        let mut cmd = sample_draw_snapshot(dummy_rt);
        cmd.rt0 = None;
        cmd.render_targets.clear();
        cmd.bindless_texture_cb_slot = 0;
        cmd.tic_pool = Maxwell3dDescriptorPool {
            address: GpuVAddr::new(header_pool_va),
            limit: 1,
        };
        cmd.tsc_pool = Maxwell3dDescriptorPool {
            address: GpuVAddr::new(sampler_pool_va),
            limit: 1,
        };
        cmd.const_buffers[BIND_GROUP_STAGE_FRAGMENT][0] = Some(Maxwell3dConstBufferBinding {
            address: GpuVAddr::new(cb_va),
            size: 16,
        });

        let binding = storage_image_descriptor_binding(ShaderStage::Fragment, 0);
        let img_b = StorageImageBinding {
            binding,
            handle: StorageImageHandle {
                cbuf_binding: None,
                cbuf_byte_offset: 0,
            },
            dim: StorageImageDim::Dim2D,
            format: StorageImageFormat::Rgba8,
            readable: false,
            writable: true,
        };

        // 1) fetch_all_draw_storage_images + map_worker_storage_images + write_storage_image_readbacks_to_bus.
        let (imgs, wbs, ranges) =
            super::fetch_all_draw_storage_images(&[], &[img_b], &cmd, &mut bus).unwrap();
        assert_eq!(imgs.len(), 1);
        assert_eq!(wbs.len(), 1);
        assert_eq!(ranges.len(), 1);
        let mapped = super::map_worker_storage_images(&imgs);
        assert_eq!(mapped.len(), 1);
        assert_eq!(mapped[0].descriptor_binding, binding);

        // Non-matching binding is ignored; matching binding writes exact bytes to guest RAM.
        let new_px = [0x11u8; 16];
        super::write_storage_image_readbacks_to_bus(
            &wbs,
            &[(binding + 1, vec![0xEE; 16])],
            &mut bus,
        )
        .unwrap();
        assert_eq!(bus.read_bytes(img_va, 4), [0, 0, 0, 0]);
        super::write_storage_image_readbacks_to_bus(&wbs, &[(binding, new_px.to_vec())], &mut bus)
            .unwrap();
        assert_eq!(bus.read_bytes(img_va, 8), [0x11; 8]);

        // Dim3D, TIC index > limit, and cbuf_byte_offset + 4 > cb.size all fail closed.
        let bad_dim = StorageImageBinding {
            dim: StorageImageDim::Dim3D,
            ..img_b
        };
        assert!(super::fetch_all_draw_storage_images(&[], &[bad_dim], &cmd, &mut bus).is_err());
        let mut oob_cmd = cmd.clone();
        oob_cmd.tic_pool.limit = 0;
        assert!(super::fetch_all_draw_storage_images(&[], &[img_b], &oob_cmd, &mut bus).is_err());
        let mut oob_cb_cmd = cmd.clone();
        oob_cb_cmd.const_buffers[BIND_GROUP_STAGE_FRAGMENT][0] =
            Some(Maxwell3dConstBufferBinding {
                address: GpuVAddr::new(cb_va),
                size: 3, // < cbuf_byte_offset(0) + 4
            });
        assert_eq!(
            super::fetch_all_draw_storage_images(&[], &[img_b], &oob_cb_cmd, &mut bus).unwrap_err(),
            GpuExecError::InvalidSurface("maxwell3d_storage_image_cbuf_oob")
        );
        // Exact boundary size == 4 passes (kills `>` -> `>=` mutant).
        oob_cb_cmd.const_buffers[BIND_GROUP_STAGE_FRAGMENT][0] =
            Some(Maxwell3dConstBufferBinding {
                address: GpuVAddr::new(cb_va),
                size: 4,
            });
        assert!(super::fetch_all_draw_storage_images(&[], &[img_b], &oob_cb_cmd, &mut bus).is_ok());

        // 2) fetch_maxwell_textures_2d populates guest_range using real pitch footprint (32 * 2 = 64 B,
        //    NOT pixels.len() == 16 B!), and BlockLinear uses full 512 B GOB footprint.
        let tex_b = Texture2dBinding {
            binding: viberden_shader::texture_2d_descriptor_binding(ShaderStage::Fragment, 0),
            cbuf_binding: None,
            cbuf_byte_offset: 0,
            target: TexTarget::Color2D,
        };
        let mut tex_pool = cmd.tic_pool;
        tex_pool.limit = 2;
        let mut sampler_pool = cmd.tsc_pool;
        sampler_pool.limit = 2;
        let fetched_tex = super::fetch_maxwell_textures_2d(
            ShaderStage::Fragment,
            &[tex_b],
            &cmd.const_buffers[BIND_GROUP_STAGE_FRAGMENT],
            0,
            false,
            tex_pool,
            sampler_pool,
            &mut bus,
        )
        .unwrap();
        assert_eq!(fetched_tex.len(), 1);
        assert_eq!(fetched_tex[0].guest_range.unwrap().len(), ByteLen::new(64));

        // Cross-class aliasing: sampled tex, RO SSBO, RT, and active ZETA vs RW storage image.
        let mut alias_rejects = 0u64;
        assert!(
            super::check_cross_class_storage_image_aliases(
                &ranges,
                &[],
                &fetched_tex,
                &[],
                None,
                &bus,
                &mut alias_rejects,
            )
            .is_err()
        );
        assert_eq!(alias_rejects, 1);
    }

    #[test]
    fn w25a_b2_cross_class_ro_ssbo_rt_and_zeta_aliases() {
        let bus = SparseBus::default();
        let img_va = 0x0030_0000u64;
        let ranges = vec![(
            viberden_gpu_core::GpuVAddrRange::new(GpuVAddr::new(img_va), ByteLen::new(64)).unwrap(),
            true,
        )];
        let ro_ssbo_range = (
            viberden_gpu_core::GpuVAddrRange::new(GpuVAddr::new(img_va + 48), ByteLen::new(16))
                .unwrap(),
            false,
        );
        let mut alias_rejects = 0u64;
        assert!(
            super::check_cross_class_storage_image_aliases(
                &ranges,
                &[ro_ssbo_range],
                &[],
                &[],
                None,
                &bus,
                &mut alias_rejects,
            )
            .is_err()
        );
        assert_eq!(alias_rejects, 1);
        let overlap_rt = Maxwell3dRenderTarget {
            slot: 0,
            address: GpuVAddr::new(img_va + 48),
            width: 8,
            height: 2,
            depth: 1,
            format: 0xD5,
            layout: viberden_gpu_core::Maxwell3dSurfaceLayout::Linear,
            range: ro_ssbo_range.0,
        };
        assert!(
            super::check_cross_class_storage_image_aliases(
                &ranges,
                &[],
                &[],
                &[overlap_rt],
                None,
                &bus,
                &mut alias_rejects,
            )
            .is_err()
        );
        assert_eq!(alias_rejects, 2);
        let overlap_zeta = viberden_gpu_core::Maxwell3dZetaTarget {
            address: GpuVAddr::new(img_va + 48),
            width: 2,
            height: 2,
            depth: 1,
            format: 0x0A,
            layout: viberden_gpu_core::Maxwell3dSurfaceLayout::Linear,
            enabled: true,
            range: ro_ssbo_range.0,
        };
        assert!(
            super::check_cross_class_storage_image_aliases(
                &ranges,
                &[],
                &[],
                &[],
                Some(overlap_zeta),
                &bus,
                &mut alias_rejects,
            )
            .is_err()
        );
        assert_eq!(alias_rejects, 3);
    }

    #[test]
    fn w25a_sink_initial_zeta_and_draw_guard() {
        use crate::DepthState;

        let mut bus = SparseBus::default();
        let z_va = 0x0040_0000u64;
        bus.map_zero(z_va, 64);
        let dummy_rt = Maxwell3dRenderTarget {
            slot: 0,
            address: GpuVAddr::new(0x0050_0000),
            width: 8,
            height: 2,
            depth: 1,
            format: 0xD5,
            layout: viberden_gpu_core::Maxwell3dSurfaceLayout::Linear,
            range: viberden_gpu_core::GpuVAddrRange::new(
                GpuVAddr::new(0x0050_0000),
                ByteLen::new(16),
            )
            .unwrap(),
        };
        let mut cmd = sample_draw_snapshot(dummy_rt);
        cmd.rt0 = None;
        cmd.render_targets.clear();
        cmd.zeta = Some(viberden_gpu_core::Maxwell3dZetaTarget {
            address: GpuVAddr::new(z_va),
            width: 2,
            height: 2,
            depth: 1,
            format: 0x0A, // Z32Float
            layout: viberden_gpu_core::Maxwell3dSurfaceLayout::Linear,
            enabled: true,
            range: viberden_gpu_core::GpuVAddrRange::new(GpuVAddr::new(z_va), ByteLen::new(16))
                .unwrap(),
        });
        let mut scratch = super::DrawScratchBuffers::default();
        let (none_z, _, _, _) = super::fetch_initial_zeta_for_draw(
            &cmd,
            DepthState::default(),
            false,
            2,
            2,
            &mut bus,
            &mut scratch,
        )
        .unwrap();
        assert!(none_z.is_none());
        for (ds, stencil) in [
            (
                DepthState {
                    test_enable: true,
                    ..DepthState::default()
                },
                false,
            ),
            (
                DepthState {
                    write_enable: true,
                    ..DepthState::default()
                },
                false,
            ),
            (
                DepthState {
                    bounds_test_enable: true,
                    ..DepthState::default()
                },
                false,
            ),
            (DepthState::default(), true),
        ] {
            if stencil {
                cmd.zeta.as_mut().unwrap().format = MaxwellZetaFormat::S8Z24Unorm as u32;
            }
            let (some_z, _, _, _) =
                super::fetch_initial_zeta_for_draw(&cmd, ds, stencil, 2, 2, &mut bus, &mut scratch)
                    .unwrap();
            assert!(some_z.is_some());
        }

        // 4) VkMaxwell3dSink::draw fails closed on missing RT0 (kills `draw -> Ok(())` mutant).
        let mut sink = VkMaxwell3dSink::new(VkMaxwell3dSinkConfig::default());
        assert!(sink.draw(&cmd, &mut bus).is_err());
    }

    #[test]
    fn w25a_b2_block_linear_guest_footprint() {
        let mut bus = SparseBus::default();
        let img_va = 0x0060_0000u64;
        bus.map_zero(img_va, 512);
        let bl_w = make_tic_a8b8g8r8(img_va, 2, 2, true, 0, 1);
        let tic = viberden_hw_spec::maxwell::TicDescriptor::decode(bl_w).unwrap();
        let decoded = super::read_tic_texture_data(&tic, &mut bus).unwrap();
        assert_eq!(decoded.pixels.len(), 16);
        assert_eq!(decoded.guest_footprint, 512);
    }

    #[test]
    fn w25_delta1_d4_disjoint_ro_storage_image_allows_ro_ssbo_rt_overlap() {
        let mut bus = SparseBus::default();
        let img_va = 0x0070_0000_u64;
        let shared_va = 0x0080_0000_u64;
        bus.map_zero(img_va, 64);
        bus.map_zero(shared_va, 64);
        let img_range =
            viberden_gpu_core::GpuVAddrRange::new(GpuVAddr::new(img_va), ByteLen::new(64)).unwrap();
        let shared_range =
            viberden_gpu_core::GpuVAddrRange::new(GpuVAddr::new(shared_va), ByteLen::new(64))
                .unwrap();
        let rt = Maxwell3dRenderTarget {
            slot: 0,
            address: GpuVAddr::new(shared_va),
            width: 16,
            height: 4,
            depth: 1,
            format: 0xD5,
            layout: viberden_gpu_core::Maxwell3dSurfaceLayout::Linear,
            range: shared_range,
        };
        let mut alias_rejects = 0_u64;
        // Disjoint RO storage image + RO SSBO overlapping RT must PASS (#304 [D4]).
        assert!(
            super::check_cross_class_storage_image_aliases(
                &[(img_range, false)],
                &[(shared_range, false)],
                &[],
                &[rt],
                None,
                &bus,
                &mut alias_rejects,
            )
            .is_ok()
        );
        assert_eq!(alias_rejects, 0);
        // Overlapping writable storage image pair still fails closed.
        assert!(
            super::check_cross_class_storage_image_aliases(
                &[(img_range, true), (img_range, false)],
                &[],
                &[],
                &[],
                None,
                &bus,
                &mut alias_rejects,
            )
            .is_err()
        );
        assert_eq!(alias_rejects, 1);
    }

    fn build_user_clip_test_pb(
        vas: [u32; 3],
        dims: (u32, u32),
        clip_en: u32,
        clip_op: u32,
        do_clear: bool,
    ) -> Vec<u32> {
        let [rt_va, vb_va, prog_va] = vas;
        let (w, h) = dims;
        let mut pb = Vec::new();
        push_one(&mut pb, 0x0000, 0xB197);
        let pitch = w.wrapping_mul(4);
        push_bind_rt0(&mut pb, u64::from(rt_va), pitch, h, 0xD5, 1 << 12);
        push_inc(
            &mut pb,
            maxwell3d_reg::VIEWPORT_TRANSFORM_BASE,
            &[
                2.0_f32.to_bits(),
                2.0_f32.to_bits(),
                1.0_f32.to_bits(),
                2.0_f32.to_bits(),
                2.0_f32.to_bits(),
                0.0_f32.to_bits(),
            ],
        );
        push_inc(
            &mut pb,
            maxwell3d_reg::VIEWPORT_BASE,
            &[w << 16, h << 16, 0.0_f32.to_bits(), 1.0_f32.to_bits()],
        );
        push_inc(&mut pb, maxwell3d_reg::SCISSOR_BASE, &[1, w << 16, h << 16]);
        push_programs_and_vb(
            &mut pb,
            u64::from(prog_va),
            0,
            0x1000,
            u64::from(vb_va),
            48,
            16,
        );
        push_one(&mut pb, maxwell3d_reg::COLOR_MASK_BASE, 0x1111);
        push_one(
            &mut pb,
            maxwell3d_reg::VERTEX_ATTRIB_FORMAT_BASE,
            (7 << 27) | (0x01 << 21),
        );
        if do_clear {
            push_inc(
                &mut pb,
                maxwell3d_reg::CLEAR_COLOR_BASE,
                &[0, 0, 1.0_f32.to_bits(), 1.0_f32.to_bits()],
            );
            push_one(&mut pb, maxwell3d_reg::CLEAR_SURFACE, 0x3C);
        }
        push_one(&mut pb, maxwell3d_reg::USER_CLIP_ENABLE, clip_en);
        push_one(&mut pb, maxwell3d_reg::USER_CLIP_OP, clip_op);
        push_one(&mut pb, maxwell3d_reg::DRAW_BEGIN, 4);
        push_one(&mut pb, maxwell3d_reg::VERTEX_BUFFER_COUNT, 3);
        push_one(&mut pb, maxwell3d_reg::DRAW_END, 0);
        pb
    }

    #[test]
    fn rtx_w25_delta1_user_clip_enable_live_draw() {
        let (w, h) = (4u32, 4u32);
        let (rt_va, vb_va, prog_va, cmd_va) = (
            0x0010_0000u32,
            0x0014_0000u32,
            0x0018_0000u32,
            0x0020_0000u64,
        );
        let mut bus = SparseBus::default();
        bus.map_zero(u64::from(rt_va), (w * h * 4) as usize);
        let verts: Vec<u8> = [
            -1.0f32, -1.0, 0.5, 1.0, 3.0, -1.0, 0.5, 1.0, -1.0, 3.0, 0.5, 1.0,
        ]
        .iter()
        .flat_map(|f| f.to_le_bytes())
        .collect();
        bus.write_bytes(u64::from(vb_va), &verts);

        // Same VS writes -1.0_f32 to ClipDistance[0] (0x2C0).
        let vs_clip = build_shader_stream(
            MaxwellHeader::synthetic_vertex(&[(0, 0xF)], 0xF, &[]),
            &[
                enc_ald(0, 0x80, 3),
                enc_ast(0, 0x70, 3),
                enc_mov32i(5, (-1.0_f32).to_bits()),
                enc_ast(5, 0x2C0, 0),
                enc_exit(),
            ],
        );
        let fs_green = build_shader_stream(
            MaxwellHeader::synthetic_fragment(&[], 0xF, false),
            &[
                enc_mov32i(0, 0),
                enc_mov32i(1, 1.0_f32.to_bits()),
                enc_mov32i(2, 0),
                enc_mov32i(3, 1.0_f32.to_bits()),
                enc_exit(),
            ],
        );
        bus.write_bytes(u64::from(prog_va), &vs_clip);
        bus.write_bytes(u64::from(prog_va + 0x1000), &fs_green);

        let build_pb = |clip_en: u32, clip_op: u32, do_clear: bool| {
            build_user_clip_test_pb([rt_va, vb_va, prog_va], (w, h), clip_en, clip_op, do_clear)
        };

        let mut exec = MaxwellChannelExecutor::new(
            ChannelHandle::from_raw_parts(1, 31).unwrap(),
            GpuExecLimits::default(),
        )
        .unwrap();
        let mut sink = VkMaxwell3dSink::new(VkMaxwell3dSinkConfig {
            validation: true,
            ..VkMaxwell3dSinkConfig::default()
        });

        // 1. USER_CLIP_ENABLE = 0 -> draws green [0, 255, 0, 255].
        let pb0 = build_pb(0, 0, true);
        bus.write_words(cmd_va, &pb0);
        exec.submit_gpfifo_with_3d_sink(
            WorkSeq::new(1),
            &[make_gpfifo_entry(cmd_va, pb0.len())],
            &mut bus,
            &mut sink,
        )
        .unwrap();
        assert_eq!(bus.read_bytes(u64::from(rt_va), 4), [0, 255, 0, 255]);

        // 2. USER_CLIP_ENABLE = 0x01, USER_CLIP_OP = 0 -> clips triangle, leaving blue clear [0, 0, 255, 255].
        let pb1 = build_pb(0x01, 0, true);
        bus.write_words(cmd_va, &pb1);
        exec.submit_gpfifo_with_3d_sink(
            WorkSeq::new(2),
            &[make_gpfifo_entry(cmd_va, pb1.len())],
            &mut bus,
            &mut sink,
        )
        .unwrap();
        assert_eq!(bus.read_bytes(u64::from(rt_va), 4), [0, 0, 255, 255]);

        // 3. USER_CLIP_ENABLE = 0x01, USER_CLIP_OP = 0x01 -> fails closed BEFORE draw; target stays intact.
        let mut pb2 = Vec::new();
        push_one(&mut pb2, maxwell3d_reg::USER_CLIP_ENABLE, 0x01);
        push_one(&mut pb2, maxwell3d_reg::USER_CLIP_OP, 0x01);
        push_one(&mut pb2, maxwell3d_reg::DRAW_BEGIN, 4);
        push_one(&mut pb2, maxwell3d_reg::VERTEX_BUFFER_COUNT, 3);
        push_one(&mut pb2, maxwell3d_reg::DRAW_END, 0);
        bus.write_words(cmd_va, &pb2);
        let err = exec
            .submit_gpfifo_with_3d_sink(
                WorkSeq::new(3),
                &[make_gpfifo_entry(cmd_va, pb2.len())],
                &mut bus,
                &mut sink,
            )
            .unwrap_err();
        assert_eq!(
            err,
            GpuExecError::UnsupportedOp {
                op: "maxwell3d_user_clip_op"
            }
        );
        assert_eq!(bus.read_bytes(u64::from(rt_va), 4), [0, 0, 255, 255]);

        // 4. supports_shader_clip_distance = false + user_clip_enable = 0x01 -> fails closed with UnsupportedFeature.
        let cfg_no_clip = viberden_shader::TranslateConfig {
            user_clip_enable: 0x01,
            ..viberden_shader::TranslateConfig::default()
        };
        assert!(matches!(
            viberden_shader::translate_maxwell_to_spirv(&vs_clip, &cfg_no_clip),
            Err(viberden_shader::ShaderError::UnsupportedFeature { .. })
        ));
        assert_eq!(sink.finish().unwrap().error_count, 0);

        // 5. Cold sink (no prior ClearSurface or worker spawn): first draw has USER_CLIP_ENABLE = 0x01
        //    so translate_stage_with_device_caps_sync must lazily sync real device caps on UnsupportedFeature.
        bus.write_bytes(u64::from(rt_va), &[0, 0, 255, 255].repeat((w * h) as usize));
        let pb_cold = build_pb(0x01, 0, false);
        bus.write_words(cmd_va, &pb_cold);
        let mut cold_exec = MaxwellChannelExecutor::new(
            ChannelHandle::from_raw_parts(2, 31).unwrap(),
            GpuExecLimits::default(),
        )
        .unwrap();
        let mut cold_sink = VkMaxwell3dSink::new(VkMaxwell3dSinkConfig {
            validation: true,
            ..VkMaxwell3dSinkConfig::default()
        });
        cold_exec
            .submit_gpfifo_with_3d_sink(
                WorkSeq::new(1),
                &[make_gpfifo_entry(cmd_va, pb_cold.len())],
                &mut bus,
                &mut cold_sink,
            )
            .unwrap();
        assert_eq!(bus.read_bytes(u64::from(rt_va), 4), [0, 0, 255, 255]);
        assert_eq!(cold_sink.finish().unwrap().error_count, 0);
    }

    #[test]
    fn rtx_w26e_pushbuffer_msaa_fail_closed_preserves_guest_ram() {
        let (w, h) = (4u32, 4u32);
        let (rt_va, vb_va, prog_va, cmd_va) = (
            0x0010_0000u32,
            0x0014_0000u32,
            0x0018_0000u32,
            0x0020_0000u64,
        );
        let mut bus = SparseBus::default();
        bus.map_zero(u64::from(rt_va), (w * h * 4) as usize);
        let verts: Vec<u8> = [
            -1.0f32, -1.0, 0.5, 1.0, 3.0, -1.0, 0.5, 1.0, -1.0, 3.0, 0.5, 1.0,
        ]
        .iter()
        .flat_map(|f| f.to_le_bytes())
        .collect();
        bus.write_bytes(u64::from(vb_va), &verts);
        let vs = build_shader_stream(
            MaxwellHeader::synthetic_vertex(&[(0, 0xF)], 0xF, &[]),
            &[enc_ald(0, 0x80, 3), enc_ast(0, 0x70, 3), enc_exit()],
        );
        let fs = build_shader_stream(
            MaxwellHeader::synthetic_fragment(&[], 0xF, false),
            &[
                enc_mov32i(0, 0),
                enc_mov32i(1, 1.0_f32.to_bits()),
                enc_mov32i(2, 0),
                enc_mov32i(3, 1.0_f32.to_bits()),
                enc_exit(),
            ],
        );
        bus.write_bytes(u64::from(prog_va), &vs);
        bus.write_bytes(u64::from(prog_va + 0x1000), &fs);

        let mut pb = build_user_clip_test_pb([rt_va, vb_va, prog_va], (w, h), 0, 0, true);
        // Set ANTI_ALIAS_SAMPLES_MODE = 2 (Ms2x2 = 4x MSAA) right after CLEAR_SURFACE (blue) and before DRAW_BEGIN.
        let insert_at = pb.len() - 6;
        let mut msaa_pb = pb.split_off(insert_at);
        push_one(&mut pb, maxwell3d_reg::ANTI_ALIAS_SAMPLES_MODE, 2);
        pb.append(&mut msaa_pb);

        let mut exec = MaxwellChannelExecutor::new(
            ChannelHandle::from_raw_parts(1, 31).unwrap(),
            GpuExecLimits::default(),
        )
        .unwrap();
        let mut sink = VkMaxwell3dSink::new(VkMaxwell3dSinkConfig {
            validation: true,
            ..VkMaxwell3dSinkConfig::default()
        });
        bus.write_words(cmd_va, &pb);
        assert_eq!(
            exec.submit_gpfifo_with_3d_sink(
                WorkSeq::new(1),
                &[make_gpfifo_entry(cmd_va, pb.len())],
                &mut bus,
                &mut sink,
            )
            .unwrap_err(),
            GpuExecError::UnsupportedOp {
                op: "maxwell3d_sink_msaa_draw",
            }
        );
        // Prior blue CLEAR_SURFACE in guest RAM must remain 100% untouched.
        assert_eq!(bus.read_bytes(u64::from(rt_va), 4), [0, 0, 255, 255]);

        // Reserved ANTI_ALIAS_SAMPLES_MODE = 7 fails closed in gpu-core before reaching the sink.
        let mut pb_res = Vec::new();
        push_one(&mut pb_res, maxwell3d_reg::ANTI_ALIAS_SAMPLES_MODE, 7);
        push_one(&mut pb_res, maxwell3d_reg::DRAW_BEGIN, 4);
        push_one(&mut pb_res, maxwell3d_reg::VERTEX_BUFFER_COUNT, 3);
        push_one(&mut pb_res, maxwell3d_reg::DRAW_END, 0);
        bus.write_words(cmd_va, &pb_res);
        assert_eq!(
            exec.submit_gpfifo_with_3d_sink(
                WorkSeq::new(2),
                &[make_gpfifo_entry(cmd_va, pb_res.len())],
                &mut bus,
                &mut sink,
            )
            .unwrap_err(),
            GpuExecError::UnsupportedOp {
                op: "maxwell3d_msaa_mode_reserved",
            }
        );
        assert_eq!(bus.read_bytes(u64::from(rt_va), 4), [0, 0, 255, 255]);
        assert_eq!(sink.finish().unwrap().error_count, 0);
    }

    #[test]
    fn rtx_w27c_sink_forwards_resolution_scale_and_device_filter() {
        assert_eq!(
            VkMaxwell3dSinkConfig::default().resolution_scale,
            ResolutionScale::Native
        );

        let (w, h) = (4u32, 4u32);
        let (rt_va, vb_va, prog_va, cmd_va) = (
            0x0010_0000u32,
            0x0014_0000u32,
            0x0018_0000u32,
            0x0020_0000u64,
        );
        let mut bus = SparseBus::default();
        bus.map_zero(u64::from(rt_va), (w * h * 4) as usize);
        let verts: Vec<u8> = [
            -1.0f32, -1.0, 0.5, 1.0, 3.0, -1.0, 0.5, 1.0, -1.0, 3.0, 0.5, 1.0,
        ]
        .iter()
        .flat_map(|f| f.to_le_bytes())
        .collect();
        bus.write_bytes(u64::from(vb_va), &verts);
        let vs = build_shader_stream(
            MaxwellHeader::synthetic_vertex(&[(0, 0xF)], 0xF, &[]),
            &[enc_ald(0, 0x80, 3), enc_ast(0, 0x70, 3), enc_exit()],
        );
        let fs = build_shader_stream(
            MaxwellHeader::synthetic_fragment(&[], 0xF, false),
            &[
                enc_mov32i(0, 0),
                enc_mov32i(1, 1.0_f32.to_bits()),
                enc_mov32i(2, 0),
                enc_mov32i(3, 1.0_f32.to_bits()),
                enc_exit(),
            ],
        );
        bus.write_bytes(u64::from(prog_va), &vs);
        bus.write_bytes(u64::from(prog_va + 0x1000), &fs);
        let pb = build_user_clip_test_pb([rt_va, vb_va, prog_va], (w, h), 0, 0, true);
        bus.write_words(cmd_va, &pb);

        // 1. ResolutionScale::Native renders & reads back cleanly with 0 VL errors.
        let mut exec = MaxwellChannelExecutor::new(
            ChannelHandle::from_raw_parts(1, 31).unwrap(),
            GpuExecLimits::default(),
        )
        .unwrap();
        let mut sink_1x = VkMaxwell3dSink::new(VkMaxwell3dSinkConfig {
            validation: true,
            resolution_scale: ResolutionScale::Native,
            ..VkMaxwell3dSinkConfig::default()
        });
        exec.submit_gpfifo_with_3d_sink(
            WorkSeq::new(1),
            &[make_gpfifo_entry(cmd_va, pb.len())],
            &mut bus,
            &mut sink_1x,
        )
        .unwrap();
        assert_eq!(bus.read_bytes(u64::from(rt_va), 4), [0, 255, 0, 255]);
        assert_eq!(sink_1x.finish().unwrap().error_count, 0);

        // 2. Non-native ResolutionScale fails closed explicitly until Maxwell3dVkSession exposes
        //    native-extent scaled raw RT upload/readback transfers.
        let mut exec_2x = MaxwellChannelExecutor::new(
            ChannelHandle::from_raw_parts(3, 31).unwrap(),
            GpuExecLimits::default(),
        )
        .unwrap();
        let mut sink_2x = VkMaxwell3dSink::new(VkMaxwell3dSinkConfig {
            validation: true,
            resolution_scale: ResolutionScale::Double,
            ..VkMaxwell3dSinkConfig::default()
        });
        assert!(
            exec_2x
                .submit_gpfifo_with_3d_sink(
                    WorkSeq::new(1),
                    &[make_gpfifo_entry(cmd_va, pb.len())],
                    &mut bus,
                    &mut sink_2x,
                )
                .is_err()
        );
        assert!(
            sink_2x
                .last_vk_error()
                .is_some_and(|e| e.contains("maxwell3d_sink_scaled_raw_transfer_unsupported"))
        );

        // 3. Non-matching `--gpu` device_name_filter fails closed cleanly.
        let mut exec_bad = MaxwellChannelExecutor::new(
            ChannelHandle::from_raw_parts(2, 31).unwrap(),
            GpuExecLimits::default(),
        )
        .unwrap();
        let mut sink_bad = VkMaxwell3dSink::new(VkMaxwell3dSinkConfig {
            validation: true,
            device_name_filter: Some(String::from("NonExistentGpuAdapter9999")),
            ..VkMaxwell3dSinkConfig::default()
        });
        assert!(
            exec_bad
                .submit_gpfifo_with_3d_sink(
                    WorkSeq::new(1),
                    &[make_gpfifo_entry(cmd_va, pb.len())],
                    &mut bus,
                    &mut sink_bad,
                )
                .is_err()
        );
    }

    #[test]
    fn rtx_w27f_sink_disk_pipeline_cache_cold_save_warm_reload_and_corrupt_rebuild() {
        let (w, h) = (4u32, 4u32);
        let (rt_va, vb_va, prog_va, cmd_va) = (
            0x0010_0000u32,
            0x0014_0000u32,
            0x0018_0000u32,
            0x0020_0000u64,
        );
        let mut bus = SparseBus::default();
        bus.map_zero(u64::from(rt_va), (w * h * 4) as usize);
        let verts: Vec<u8> = [
            -1.0f32, -1.0, 0.5, 1.0, 3.0, -1.0, 0.5, 1.0, -1.0, 3.0, 0.5, 1.0,
        ]
        .iter()
        .flat_map(|f| f.to_le_bytes())
        .collect();
        bus.write_bytes(u64::from(vb_va), &verts);
        let vs = build_shader_stream(
            MaxwellHeader::synthetic_vertex(&[(0, 0xF)], 0xF, &[]),
            &[enc_ald(0, 0x80, 3), enc_ast(0, 0x70, 3), enc_exit()],
        );
        let fs = build_shader_stream(
            MaxwellHeader::synthetic_fragment(&[], 0xF, false),
            &[
                enc_mov32i(0, 0),
                enc_mov32i(1, 1.0_f32.to_bits()),
                enc_mov32i(2, 0),
                enc_mov32i(3, 1.0_f32.to_bits()),
                enc_exit(),
            ],
        );
        bus.write_bytes(u64::from(prog_va), &vs);
        bus.write_bytes(u64::from(prog_va + 0x1000), &fs);
        let pb = build_user_clip_test_pb([rt_va, vb_va, prog_va], (w, h), 0, 0, true);
        bus.write_words(cmd_va, &pb);

        let dir =
            std::env::temp_dir().join(format!("viberden_w27f_sink_pcache_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let cache_path = dir.join("maxwell3d.vkcache");

        // 1. Cold run: cache absent -> compiles pipeline, draws green, saves on finish (0 VL).
        let mut exec1 = MaxwellChannelExecutor::new(
            ChannelHandle::from_raw_parts(1, 32).unwrap(),
            GpuExecLimits::default(),
        )
        .unwrap();
        let mut sink1 = VkMaxwell3dSink::new(VkMaxwell3dSinkConfig {
            validation: true,
            pipeline_cache_path: Some(cache_path.clone()),
            ..VkMaxwell3dSinkConfig::default()
        });
        exec1
            .submit_gpfifo_with_3d_sink(
                WorkSeq::new(1),
                &[make_gpfifo_entry(cmd_va, pb.len())],
                &mut bus,
                &mut sink1,
            )
            .unwrap();
        assert_eq!(sink1.pipeline_cache_loaded(), 0);
        assert_eq!(sink1.pipeline_cache_rebuilt(), 0);
        assert_eq!(sink1.pipeline_cache_saved(), 0);
        assert_eq!(sink1.pipeline_cache_save_errors(), 0);
        assert!(sink1.last_pipeline_cache_save_error().is_none());
        sink1.shutdown_worker();
        assert_eq!(sink1.pipeline_cache_saved(), 1);
        assert_eq!(sink1.pipeline_cache_save_errors(), 0);
        assert!(sink1.last_pipeline_cache_save_error().is_none());
        assert!(cache_path.is_file());

        // 2. Warm run: valid disk cache loaded -> draws green (0 VL) and re-saves on drop.
        let mut exec2 = MaxwellChannelExecutor::new(
            ChannelHandle::from_raw_parts(2, 32).unwrap(),
            GpuExecLimits::default(),
        )
        .unwrap();
        let mut sink2 = VkMaxwell3dSink::new(VkMaxwell3dSinkConfig {
            validation: true,
            pipeline_cache_path: Some(cache_path.clone()),
            ..VkMaxwell3dSinkConfig::default()
        });
        exec2
            .submit_gpfifo_with_3d_sink(
                WorkSeq::new(1),
                &[make_gpfifo_entry(cmd_va, pb.len())],
                &mut bus,
                &mut sink2,
            )
            .unwrap();
        assert_eq!(sink2.pipeline_cache_loaded(), 1);
        assert_eq!(sink2.pipeline_cache_rebuilt(), 0);
        assert_eq!(bus.read_bytes(u64::from(rt_va), 4), [0, 255, 0, 255]);
        let saved2 = std::sync::Arc::clone(&sink2.pipeline_cache_saved);
        drop(sink2);
        assert_eq!(saved2.load(Ordering::Relaxed), 1);

        // 3. Corrupt / UUID-mismatched cache file -> rejected & rebuilt clean (0 VL) + overwritten.
        std::fs::write(&cache_path, b"CORRUPT_NOT_VBPCA").unwrap();
        let mut exec3 = MaxwellChannelExecutor::new(
            ChannelHandle::from_raw_parts(3, 32).unwrap(),
            GpuExecLimits::default(),
        )
        .unwrap();
        let mut sink3 = VkMaxwell3dSink::new(VkMaxwell3dSinkConfig {
            validation: true,
            pipeline_cache_path: Some(cache_path.clone()),
            ..VkMaxwell3dSinkConfig::default()
        });
        exec3
            .submit_gpfifo_with_3d_sink(
                WorkSeq::new(1),
                &[make_gpfifo_entry(cmd_va, pb.len())],
                &mut bus,
                &mut sink3,
            )
            .unwrap();
        assert_eq!(sink3.pipeline_cache_loaded(), 0);
        assert_eq!(sink3.pipeline_cache_rebuilt(), 1);
        let saved3 = std::sync::Arc::clone(&sink3.pipeline_cache_saved);
        assert_eq!(sink3.finish().unwrap().error_count, 0);
        assert_eq!(saved3.load(Ordering::Relaxed), 1);

        // 4. Non-writable save path (existing directory) -> counted in pipeline_cache_save_errors, never silent!
        let mut exec4 = MaxwellChannelExecutor::new(
            ChannelHandle::from_raw_parts(4, 32).unwrap(),
            GpuExecLimits::default(),
        )
        .unwrap();
        let mut sink4 = VkMaxwell3dSink::new(VkMaxwell3dSinkConfig {
            validation: true,
            pipeline_cache_path: Some(dir.clone()),
            ..VkMaxwell3dSinkConfig::default()
        });
        exec4
            .submit_gpfifo_with_3d_sink(
                WorkSeq::new(1),
                &[make_gpfifo_entry(cmd_va, pb.len())],
                &mut bus,
                &mut sink4,
            )
            .unwrap();
        sink4.shutdown_worker();
        assert_eq!(sink4.pipeline_cache_saved(), 0);
        assert_eq!(sink4.pipeline_cache_save_errors(), 1);
        assert!(sink4.last_pipeline_cache_save_error().is_some());

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn w27f_compute_tic_cache_footprint_variants() {
        use viberden_hw_spec::maxwell::{TextureType, TicDescriptor, TicHeaderVersion};

        let header_words = make_tic_a8b8g8r8(0x0040_0000, 4, 2, false, 32, 1);
        let tic = TicDescriptor::decode(header_words).unwrap();

        let mut bl_tic = tic;
        bl_tic.header_version = TicHeaderVersion::BlockLinear;
        bl_tic.texture_type = TextureType::Texture2D;
        bl_tic.width = 8;
        bl_tic.height = 8;
        bl_tic.max_mip_level = 2;
        bl_tic.res_min_mip_level = 1;
        bl_tic.res_max_mip_level = 1;
        let bl_foot_mip1 = super::compute_tic_cache_footprint(&bl_tic).unwrap();
        assert!(bl_foot_mip1 > 0);

        let mut bl_tic_nomip = bl_tic;
        bl_tic_nomip.texture_type = TextureType::Texture2DNoMipmap;
        assert_ne!(
            super::compute_tic_cache_footprint(&bl_tic_nomip).unwrap(),
            bl_foot_mip1
        );

        let mut bl_tic_all = bl_tic;
        bl_tic_all.res_max_mip_level = 0; // < res_min_mip_level -> uses max_mip_level (2)
        assert!(super::compute_tic_cache_footprint(&bl_tic_all).unwrap() > bl_foot_mip1);

        let mut bl_tic_3d = bl_tic;
        bl_tic_3d.texture_type = TextureType::Texture3D;
        bl_tic_3d.depth = 4;
        bl_tic_3d.block_size_log2 = [0, 0, 0];
        bl_tic_3d.res_min_mip_level = 0;
        bl_tic_3d.res_max_mip_level = 1;
        bl_tic_3d.max_mip_level = 1;
        // 3D mip 1 halves depth (4 -> 2), so footprint is 2048 + 1024 = 3072 (whereas is_3d=false
        // keeps depth=4 on mip 1, giving 4096 — kills `target == TexTarget::Color3D` -> `!=`).
        assert_eq!(super::compute_tic_cache_footprint(&bl_tic_3d), Some(3072));

        let mut bad_mip_tic = bl_tic;
        bad_mip_tic.res_min_mip_level = 3;
        bad_mip_tic.max_mip_level = 2;
        assert_eq!(super::compute_tic_cache_footprint(&bad_mip_tic), None);

        // Pitch with res_min_mip_level=1 shifts height down (kills `>>` vs `<<`).
        let mut pitch_mip = tic;
        pitch_mip.texture_type = TextureType::Texture2D;
        pitch_mip.height = 4;
        pitch_mip.max_mip_level = 1;
        pitch_mip.res_min_mip_level = 1;
        pitch_mip.res_max_mip_level = 1;
        assert_eq!(
            super::compute_tic_cache_footprint(&pitch_mip),
            Some(u64::from(pitch_mip.pitch_bytes) * 2)
        );
    }

    #[test]
    fn via_header_limit_and_null_texture_fallback() {
        let mut bus = SparseBus::default();
        let (cb_va, header_va, sampler_va, img_va) =
            (0x1_0000u64, 0x2_0000u64, 0x3_0000u64, 0x4_0000u64);
        // Handle at cbuf offset 0 -> header_id = 1 (and sampler_id = 1 when via_header_index = true).
        bus.write_bytes(cb_va, &1u32.to_le_bytes());
        bus.write_bytes(img_va, &[10u8, 20, 30, 40]);
        let tic_w = make_tic_a8b8g8r8(img_va, 1, 1, false, 32, 1);
        for (i, w) in tic_w.iter().enumerate() {
            bus.write_bytes(header_va + 32 + (i as u64) * 4, &w.to_le_bytes());
        }
        // Valid TSC at index 1.
        bus.write_words(sampler_va + 32, &make_tsc(2, 2, 1, 1));

        let mut cbufs = [None; 18];
        cbufs[0] = Some(Maxwell3dConstBufferBinding {
            address: GpuVAddr::new(cb_va),
            size: 16,
        });
        let tex_b = Texture2dBinding {
            binding: texture_2d_descriptor_binding(ShaderStage::Fragment, 0),
            cbuf_binding: None,
            cbuf_byte_offset: 0,
            target: TexTarget::Color2D,
        };
        let header_pool = Maxwell3dDescriptorPool {
            address: GpuVAddr::new(header_va),
            limit: 1,
        };
        // sampler_pool.limit == 0 must be ignored when via_header_index == true (uses header_pool.limit).
        let sampler_pool = Maxwell3dDescriptorPool {
            address: GpuVAddr::new(sampler_va),
            limit: 0,
        };
        let counter = std::sync::atomic::AtomicU64::new(0);
        let res = super::fetch_maxwell_textures_2d_with_cache(
            ShaderStage::Fragment,
            &[tex_b],
            &cbufs,
            0,
            true,
            header_pool,
            sampler_pool,
            &mut bus,
            None,
            Some(&counter),
            None,
        )
        .unwrap();
        assert_eq!(res.len(), 1);
        assert_eq!(res[0].pixels.as_ref(), &[10u8, 20, 30, 40]);
        assert_eq!(counter.load(std::sync::atomic::Ordering::Relaxed), 0);

        // OOB header_pool -> 1x1 null texture (0, 0, 0, 1) and counter incremented.
        let oob_header_pool = Maxwell3dDescriptorPool {
            address: GpuVAddr::new(header_va),
            limit: 0,
        };
        let oob = super::fetch_maxwell_textures_2d_with_cache(
            ShaderStage::Fragment,
            &[tex_b],
            &cbufs,
            0,
            true,
            oob_header_pool,
            sampler_pool,
            &mut bus,
            None,
            Some(&counter),
            None,
        )
        .unwrap();
        assert_eq!(oob.len(), 1);
        assert_eq!((oob[0].width, oob[0].height), (1, 1));
        assert_eq!(oob[0].pixels.as_ref(), &[0u8, 0, 0, 0]);
        assert!(counter.load(std::sync::atomic::Ordering::Relaxed) >= 1);

        // tic.address == 0 -> 1x1 null texture (0, 0, 0, 0).
        let zero_addr_tic = make_tic_a8b8g8r8(0, 4, 4, false, 32, 1);
        for (i, w) in zero_addr_tic.iter().enumerate() {
            bus.write_bytes(header_va + 32 + (i as u64) * 4, &w.to_le_bytes());
        }
        let null_tic = super::fetch_maxwell_textures_2d_with_cache(
            ShaderStage::Fragment,
            &[tex_b],
            &cbufs,
            0,
            true,
            header_pool,
            sampler_pool,
            &mut bus,
            None,
            Some(&counter),
            None,
        )
        .unwrap();
        assert_eq!((null_tic[0].width, null_tic[0].height), (1, 1));
        assert_eq!(null_tic[0].pixels.as_ref(), &[0u8, 0, 0, 0]);

        // [B4] Zeroed TIC/TSC ([0u32; 8]) checked before decode -> null texture + default sampler.
        for i in 0..8u64 {
            bus.write_bytes(header_va + 32 + i * 4, &0u32.to_le_bytes());
            bus.write_bytes(sampler_va + 32 + i * 4, &0u32.to_le_bytes());
        }
        let prev = counter.load(std::sync::atomic::Ordering::Relaxed);
        let zero_desc = super::fetch_maxwell_textures_2d_with_cache(
            ShaderStage::Fragment,
            &[tex_b],
            &cbufs,
            0,
            true,
            header_pool,
            sampler_pool,
            &mut bus,
            None,
            Some(&counter),
            None,
        )
        .unwrap();
        assert_eq!(counter.load(std::sync::atomic::Ordering::Relaxed), prev + 1);
        assert_eq!((zero_desc[0].width, zero_desc[0].height), (1, 1));
        assert_eq!(zero_desc[0].pixels.as_ref(), &[0u8, 0, 0, 0]);
        assert_eq!(zero_desc[0].sampler, Maxwell3dSamplerConfig::default());
    }

    #[test]
    fn pre_swizzled_rt_and_zeta_writeback_preserves_padding_without_reread() {
        struct ReadCountingBus<'a> {
            inner: &'a mut SparseBus,
            reads: u64,
        }
        impl GpuMemoryBus for ReadCountingBus<'_> {
            fn read_gpu(&mut self, gpu_va: GpuVAddr, dst: &mut [u8]) -> Result<(), GpuExecError> {
                self.reads = self.reads.saturating_add(1);
                self.inner.read_gpu(gpu_va, dst)
            }
            fn write_gpu(&mut self, gpu_va: GpuVAddr, src: &[u8]) -> Result<(), GpuExecError> {
                self.inner.write_gpu(gpu_va, src)
            }
            fn increment_syncpoint(&mut self, id: u32) -> Result<(), GpuExecError> {
                self.inner.increment_syncpoint(id)
            }
            fn timestamp_ns(&self) -> u64 {
                self.inner.timestamp_ns()
            }
        }

        let mut bus = SparseBus::default();
        let rt_va = 0x0080_0000u64;
        // 2x2 RGBA8 block-linear (1 GOB = 512 bytes) with 0xAA sentinel padding.
        bus.write_bytes(rt_va, &[0xAAu8; 512]);
        let rt = Maxwell3dRenderTarget {
            slot: 0,
            address: GpuVAddr::new(rt_va),
            width: 2,
            height: 2,
            depth: 1,
            format: MaxwellRtFormat::A8B8G8R8Unorm as u32,
            layout: Maxwell3dSurfaceLayout::BlockLinear {
                block_height_log2: 0,
                block_depth_log2: 0,
            },
            range: GpuVAddrRange::new(GpuVAddr::new(rt_va), ByteLen::new(512)).unwrap(),
        };
        let (initial_linear, swizzled_rt) =
            super::read_rt_pixels_with_swizzled(&rt, &mut bus).unwrap();
        assert_eq!(initial_linear.len(), 16);
        let swizzled_rt = swizzled_rt.expect("BlockLinear RT must return swizzled buffer");
        assert_eq!(swizzled_rt.len(), 512);

        let new_pixels: Vec<u8> = (0..16u8).map(|i| i.wrapping_add(1)).collect();
        let mut counting = ReadCountingBus {
            inner: &mut bus,
            reads: 0,
        };
        super::write_rt_readback_with_swizzled(&rt, &new_pixels, Some(swizzled_rt), &mut counting)
            .unwrap();
        assert_eq!(
            counting.reads, 0,
            "pre-swizzled RT writeback must not re-read guest RAM"
        );

        let read_back = super::read_rt_pixels_from_bus(&rt, &mut bus).unwrap();
        assert_eq!(read_back, new_pixels);
        // Verify block-linear padding bytes at the end of the GOB remained 0xAA.
        let gob_tail = bus.read_bytes(rt_va + 496, 16);
        assert_eq!(gob_tail, vec![0xAAu8; 16]);
    }

    #[test]
    fn lote3b_resident_ro_texture_epoch_fast_hit_fallback_invalidation_volatile_and_verify() {
        struct EpochMockBus {
            inner: SparseBus,
            write_epoch: u64,
            page_epoch: u64,
            gmmu_gen: u64,
            read_calls: u64,
            arm_calls: u64,
            validate_calls: u64,
        }
        impl EpochMockBus {
            fn bump_unrelated_write(&mut self) {
                self.write_epoch = self.write_epoch.saturating_add(1);
            }
            fn write_texture_bytes(&mut self, va: u64, data: &[u8]) {
                self.inner.write_bytes(va, data);
                self.write_epoch = self.write_epoch.saturating_add(1);
                self.page_epoch = self.page_epoch.saturating_add(1);
            }
        }
        impl GpuMemoryBus for EpochMockBus {
            fn read_gpu(&mut self, gpu_va: GpuVAddr, dst: &mut [u8]) -> Result<(), GpuExecError> {
                self.read_calls = self.read_calls.saturating_add(1);
                self.inner.read_gpu(gpu_va, dst)
            }
            fn write_gpu(&mut self, gpu_va: GpuVAddr, src: &[u8]) -> Result<(), GpuExecError> {
                self.inner.write_gpu(gpu_va, src)
            }
            fn increment_syncpoint(&mut self, id: u32) -> Result<(), GpuExecError> {
                self.inner.increment_syncpoint(id)
            }
            fn timestamp_ns(&self) -> u64 {
                self.inner.timestamp_ns()
            }
            fn global_write_epoch(&self) -> Option<u64> {
                Some(self.write_epoch)
            }
            fn gmmu_mapping_generation(&self) -> Option<u64> {
                Some(self.gmmu_gen)
            }
            fn arm_ro_gpu_range(
                &mut self,
                gpu_va: GpuVAddr,
                _len: ByteLen,
            ) -> Result<
                Option<Vec<(viberden_types::PageIndex, viberden_types::ContentEpoch)>>,
                GpuExecError,
            > {
                self.arm_calls = self.arm_calls.saturating_add(1);
                Ok(Some(vec![(
                    viberden_types::PageIndex::new(gpu_va.get() / 4096),
                    viberden_types::ContentEpoch::new(self.page_epoch),
                )]))
            }
            fn validate_gpu_page_epochs(
                &self,
                stamps: &[(viberden_types::PageIndex, viberden_types::ContentEpoch)],
            ) -> bool {
                let _ = self.validate_calls;
                stamps
                    .iter()
                    .all(|&(_, e)| e == viberden_types::ContentEpoch::new(self.page_epoch))
            }
            fn validate_gpu_page_epochs_for_range(
                &self,
                _gpu_va: GpuVAddr,
                _len: ByteLen,
                stamps: &[(viberden_types::PageIndex, viberden_types::ContentEpoch)],
            ) -> bool {
                self.validate_gpu_page_epochs(stamps)
            }
        }

        let tex_va = 0x0040_0000u64;
        let mut raw_pixels = vec![0u8; 64];
        raw_pixels[0..4].copy_from_slice(&[11, 22, 33, 255]);
        let mut bus = EpochMockBus {
            inner: SparseBus::default(),
            write_epoch: 1,
            page_epoch: 1,
            gmmu_gen: 1,
            read_calls: 0,
            arm_calls: 0,
            validate_calls: 0,
        };
        bus.inner.write_bytes(tex_va, &raw_pixels);
        let header_words = make_tic_a8b8g8r8(tex_va, 4, 2, false, 32, 1);
        let tic = super::TicDescriptor::decode(header_words).unwrap();
        let mut cache = super::TextureDecodeCache::with_residency_mode(
            viberden_policy::GpuResidencyMode::Resident,
        );
        let mut scratch = super::DrawScratchBuffers::default();

        // 1) Miss: arm_ro_gpu_range -> read_gpu -> decode -> store epoch & stamps.
        let d0 = cache
            .get_or_decode(&tic, header_words, &mut bus, &mut scratch)
            .unwrap();
        assert_eq!(bus.arm_calls, 1);
        assert_eq!(bus.read_calls, 1);
        assert_eq!(cache.misses, 1);
        let exact0 = super::read_tic_texture_data(&tic, &mut bus.inner).unwrap();
        assert_eq!(d0.pixels, exact0.pixels);

        // 2) O(1) global_write_epoch hit: zero read_gpu, zero arm_ro_gpu_range.
        let d1 = cache
            .get_or_decode(&tic, header_words, &mut bus, &mut scratch)
            .unwrap();
        assert_eq!(bus.arm_calls, 1);
        assert_eq!(bus.read_calls, 1);
        assert_eq!(cache.epoch_fast_hits, 1);
        assert_eq!(d1.content_id, d0.content_id);
        assert_eq!(d1.pixels, exact0.pixels);

        // 3) Unrelated write bumps global_write_epoch, but page_epoch matches -> fallback hit!
        bus.bump_unrelated_write();
        let d2 = cache
            .get_or_decode(&tic, header_words, &mut bus, &mut scratch)
            .unwrap();
        assert_eq!(bus.arm_calls, 1);
        assert_eq!(bus.read_calls, 1);
        assert_eq!(cache.epoch_fallback_hits, 1);
        assert_eq!(d2.content_id, d0.content_id);

        // Next draw with same bumped global_write_epoch hits O(1) fast-path again!
        let _d2_fast = cache
            .get_or_decode(&tic, header_words, &mut bus, &mut scratch)
            .unwrap();
        assert_eq!(bus.read_calls, 1);
        assert_eq!(cache.epoch_fast_hits, 2);

        // 4) Repeated CPU writes to the texture invalidate 4 times -> promote to Volatile!
        for step in 1..=super::TEXTURE_VOLATILE_PROMOTION_THRESHOLD {
            raw_pixels[0] = 50_u8.wrapping_add(u8::try_from(step).unwrap());
            bus.write_texture_bytes(tex_va, &raw_pixels);
            let cached = cache
                .get_or_decode(&tic, header_words, &mut bus, &mut scratch)
                .unwrap();
            let exact = super::read_tic_texture_data(&tic, &mut bus.inner).unwrap();
            assert_eq!(
                cached.pixels, exact.pixels,
                "verify check: cached pixels must match exact uncached RAM read"
            );
        }
        assert_eq!(cache.volatile_promotions, 1);
        let arm_calls_at_promotion = bus.arm_calls;

        // 5) Once Volatile, subsequent draws must NOT re-arm RO pages, while staying bit-exact.
        raw_pixels[0] = 240;
        bus.write_texture_bytes(tex_va, &raw_pixels);
        let d_vol = cache
            .get_or_decode(&tic, header_words, &mut bus, &mut scratch)
            .unwrap();
        let exact_vol = super::read_tic_texture_data(&tic, &mut bus.inner).unwrap();
        assert_eq!(bus.arm_calls, arm_calls_at_promotion);
        assert_eq!(d_vol.pixels, exact_vol.pixels);
    }

    #[test]
    fn b2_gmmu_remap_invalidates_resident_ro_cache_without_physical_writes() {
        struct GmmuRemapMockBus {
            inner: SparseBus,
            write_epoch: u64,
            page_epoch: u64,
            gmmu_gen: u64,
            read_calls: u64,
        }
        impl GpuMemoryBus for GmmuRemapMockBus {
            fn read_gpu(&mut self, gpu_va: GpuVAddr, dst: &mut [u8]) -> Result<(), GpuExecError> {
                self.read_calls = self.read_calls.saturating_add(1);
                self.inner.read_gpu(gpu_va, dst)
            }
            fn write_gpu(&mut self, gpu_va: GpuVAddr, src: &[u8]) -> Result<(), GpuExecError> {
                self.inner.write_gpu(gpu_va, src)
            }
            fn increment_syncpoint(&mut self, id: u32) -> Result<(), GpuExecError> {
                self.inner.increment_syncpoint(id)
            }
            fn timestamp_ns(&self) -> u64 {
                self.inner.timestamp_ns()
            }
            fn region_write_epoch_for_gpu_range(
                &self,
                _gpu_va: GpuVAddr,
                _len: ByteLen,
            ) -> Option<u64> {
                Some(self.write_epoch)
            }
            fn gmmu_mapping_generation(&self) -> Option<u64> {
                Some(self.gmmu_gen)
            }
            fn arm_ro_gpu_range(
                &mut self,
                gpu_va: GpuVAddr,
                _len: ByteLen,
            ) -> Result<
                Option<Vec<(viberden_types::PageIndex, viberden_types::ContentEpoch)>>,
                GpuExecError,
            > {
                Ok(Some(vec![(
                    viberden_types::PageIndex::new(gpu_va.get() / 4096),
                    viberden_types::ContentEpoch::new(self.page_epoch),
                )]))
            }
            fn validate_gpu_page_epochs(
                &self,
                stamps: &[(viberden_types::PageIndex, viberden_types::ContentEpoch)],
            ) -> bool {
                stamps
                    .iter()
                    .all(|&(_, e)| e == viberden_types::ContentEpoch::new(self.page_epoch))
            }
            fn validate_gpu_page_epochs_for_range(
                &self,
                _gpu_va: GpuVAddr,
                _len: ByteLen,
                stamps: &[(viberden_types::PageIndex, viberden_types::ContentEpoch)],
            ) -> bool {
                self.validate_gpu_page_epochs(stamps)
            }
        }

        let tex_va = 0x0040_0000u64;
        let mut bus = GmmuRemapMockBus {
            inner: SparseBus::default(),
            write_epoch: 1,
            page_epoch: 1,
            gmmu_gen: 1,
            read_calls: 0,
        };
        let mut raw_old = vec![0u8; 64];
        raw_old[0..4].copy_from_slice(&[10, 10, 10, 255]);
        bus.inner.write_bytes(tex_va, &raw_old);

        let header_words = make_tic_a8b8g8r8(tex_va, 4, 2, false, 32, 1);
        let tic = super::TicDescriptor::decode(header_words).unwrap();
        let mut cache = super::TextureDecodeCache::with_residency_mode(
            viberden_policy::GpuResidencyMode::Resident,
        );
        let mut scratch = super::DrawScratchBuffers::default();

        let d0 = cache
            .get_or_decode(&tic, header_words, &mut bus, &mut scratch)
            .unwrap();
        assert_eq!(d0.pixels[0], 10);

        // Fast-hit while GMMU gen matches.
        let d1 = cache
            .get_or_decode(&tic, header_words, &mut bus, &mut scratch)
            .unwrap();
        assert_eq!(d1.pixels[0], 10);
        assert_eq!(cache.epoch_fast_hits, 1);

        // Remap same GPU VA to new physical backing with `200`, WITHOUT touching old physical pages
        // (`write_epoch` and `page_epoch` unchanged, only `gmmu_gen` increments).
        let mut raw_new = vec![0u8; 64];
        raw_new[0..4].copy_from_slice(&[200, 200, 200, 255]);
        bus.inner.write_bytes(tex_va, &raw_new);
        bus.gmmu_gen = 2;

        let d2 = cache
            .get_or_decode(&tic, header_words, &mut bus, &mut scratch)
            .unwrap();
        assert_eq!(
            d2.pixels[0], 200,
            "GMMU remap must miss cache and return new data"
        );
        assert_eq!(cache.epoch_fast_hits, 1);
        assert_eq!(cache.epoch_fallback_hits, 0);
    }

    #[test]
    fn d1_pitch_texture_unmapped_tail_falls_through_to_read_tic_texture_data() {
        struct UnmappedTailArmBus {
            inner: SparseBus,
            tail_va: u64,
        }
        impl GpuMemoryBus for UnmappedTailArmBus {
            fn read_gpu(&mut self, gpu_va: GpuVAddr, dst: &mut [u8]) -> Result<(), GpuExecError> {
                self.inner.read_gpu(gpu_va, dst)
            }
            fn write_gpu(&mut self, gpu_va: GpuVAddr, src: &[u8]) -> Result<(), GpuExecError> {
                self.inner.write_gpu(gpu_va, src)
            }
            fn increment_syncpoint(&mut self, id: u32) -> Result<(), GpuExecError> {
                self.inner.increment_syncpoint(id)
            }
            fn timestamp_ns(&self) -> u64 {
                self.inner.timestamp_ns()
            }
            fn region_write_epoch_for_gpu_range(
                &self,
                _gpu_va: GpuVAddr,
                _len: ByteLen,
            ) -> Option<u64> {
                Some(1)
            }
            fn gmmu_mapping_generation(&self) -> Option<u64> {
                Some(1)
            }
            fn arm_ro_gpu_range(
                &mut self,
                _gpu_va: GpuVAddr,
                _len: ByteLen,
            ) -> Result<
                Option<Vec<(viberden_types::PageIndex, viberden_types::ContentEpoch)>>,
                GpuExecError,
            > {
                Err(GpuExecError::UnmappedGpuVa {
                    gpu_va: GpuVAddr::new(self.tail_va),
                    len: ByteLen::new(48),
                })
            }
        }

        // 4x2 RGBA8 pitch=64: row 0 at +0..16, row 1 at +64..80; tail +80..128 is unmapped.
        let tex_va = 0x0050_0000u64;
        let mut bus = UnmappedTailArmBus {
            inner: SparseBus::default(),
            tail_va: tex_va + 80,
        };
        let row0 = [1u8, 2, 3, 255].repeat(4);
        let row1 = [4u8, 5, 6, 255].repeat(4);
        bus.inner.write_bytes(tex_va, &row0);
        bus.inner.write_bytes(tex_va + 64, &row1);

        let header_words = make_tic_a8b8g8r8(tex_va, 4, 2, false, 64, 1);
        let tic = super::TicDescriptor::decode(header_words).unwrap();
        let mut cache = super::TextureDecodeCache::with_residency_mode(
            viberden_policy::GpuResidencyMode::Resident,
        );
        let mut scratch = super::DrawScratchBuffers::default();

        let decoded = cache
            .get_or_decode(&tic, header_words, &mut bus, &mut scratch)
            .unwrap();
        assert_eq!(&decoded.pixels[0..4], &[1, 2, 3, 255]);
        assert_eq!(&decoded.pixels[16..20], &[4, 5, 6, 255]);
    }

    #[test]
    fn d3_epoch_and_gmmu_gen_read_before_arm_ro_gpu_range() {
        struct ConcurrentArmBus {
            inner: SparseBus,
            write_epoch: std::cell::Cell<u64>,
            gmmu_gen: u64,
        }
        impl GpuMemoryBus for ConcurrentArmBus {
            fn read_gpu(&mut self, gpu_va: GpuVAddr, dst: &mut [u8]) -> Result<(), GpuExecError> {
                self.inner.read_gpu(gpu_va, dst)
            }
            fn write_gpu(&mut self, gpu_va: GpuVAddr, src: &[u8]) -> Result<(), GpuExecError> {
                self.inner.write_gpu(gpu_va, src)
            }
            fn increment_syncpoint(&mut self, id: u32) -> Result<(), GpuExecError> {
                self.inner.increment_syncpoint(id)
            }
            fn timestamp_ns(&self) -> u64 {
                self.inner.timestamp_ns()
            }
            fn region_write_epoch_for_gpu_range(
                &self,
                _gpu_va: GpuVAddr,
                _len: ByteLen,
            ) -> Option<u64> {
                Some(self.write_epoch.get())
            }
            fn gmmu_mapping_generation(&self) -> Option<u64> {
                Some(self.gmmu_gen)
            }
            fn arm_ro_gpu_range(
                &mut self,
                gpu_va: GpuVAddr,
                _len: ByteLen,
            ) -> Result<
                Option<Vec<(viberden_types::PageIndex, viberden_types::ContentEpoch)>>,
                GpuExecError,
            > {
                // Simulate a concurrent write happening during arm_ro_gpu_range.
                self.write_epoch.set(self.write_epoch.get() + 1);
                Ok(Some(vec![(
                    viberden_types::PageIndex::new(gpu_va.get() / 4096),
                    viberden_types::ContentEpoch::new(1),
                )]))
            }
            fn validate_gpu_page_epochs(
                &self,
                _stamps: &[(viberden_types::PageIndex, viberden_types::ContentEpoch)],
            ) -> bool {
                false
            }
            fn validate_gpu_page_epochs_for_range(
                &self,
                _gpu_va: GpuVAddr,
                _len: ByteLen,
                stamps: &[(viberden_types::PageIndex, viberden_types::ContentEpoch)],
            ) -> bool {
                self.validate_gpu_page_epochs(stamps)
            }
        }

        let tex_va = 0x0060_0000u64;
        let mut bus = ConcurrentArmBus {
            inner: SparseBus::default(),
            write_epoch: std::cell::Cell::new(1),
            gmmu_gen: 1,
        };
        bus.inner.write_bytes(tex_va, &[7u8; 64]);
        let header_words = make_tic_a8b8g8r8(tex_va, 4, 2, false, 32, 1);
        let tic = super::TicDescriptor::decode(header_words).unwrap();
        let mut cache = super::TextureDecodeCache::with_residency_mode(
            viberden_policy::GpuResidencyMode::Resident,
        );
        let mut scratch = super::DrawScratchBuffers::default();

        let _ = cache
            .get_or_decode(&tic, header_words, &mut bus, &mut scratch)
            .unwrap();
        // `pre_epoch` (1) was captured BEFORE `arm_ro_gpu_range` bumped `write_epoch` to 2.
        // Therefore the next draw MUST NOT take `epoch_fast_hits`!
        let _ = cache
            .get_or_decode(&tic, header_words, &mut bus, &mut scratch)
            .unwrap();
        assert_eq!(cache.epoch_fast_hits, 0);
    }

    #[test]
    fn d5_d6_residency_modes_exact_and_verify() {
        struct ModeMockBus {
            inner: SparseBus,
            write_epoch: u64,
            gmmu_gen: u64,
            arm_calls: u64,
            read_calls: u64,
        }
        impl GpuMemoryBus for ModeMockBus {
            fn read_gpu(&mut self, gpu_va: GpuVAddr, dst: &mut [u8]) -> Result<(), GpuExecError> {
                self.read_calls = self.read_calls.saturating_add(1);
                self.inner.read_gpu(gpu_va, dst)
            }
            fn write_gpu(&mut self, gpu_va: GpuVAddr, src: &[u8]) -> Result<(), GpuExecError> {
                self.inner.write_gpu(gpu_va, src)
            }
            fn increment_syncpoint(&mut self, id: u32) -> Result<(), GpuExecError> {
                self.inner.increment_syncpoint(id)
            }
            fn timestamp_ns(&self) -> u64 {
                self.inner.timestamp_ns()
            }
            fn region_write_epoch_for_gpu_range(
                &self,
                _gpu_va: GpuVAddr,
                _len: ByteLen,
            ) -> Option<u64> {
                Some(self.write_epoch)
            }
            fn gmmu_mapping_generation(&self) -> Option<u64> {
                Some(self.gmmu_gen)
            }
            fn arm_ro_gpu_range(
                &mut self,
                gpu_va: GpuVAddr,
                _len: ByteLen,
            ) -> Result<
                Option<Vec<(viberden_types::PageIndex, viberden_types::ContentEpoch)>>,
                GpuExecError,
            > {
                self.arm_calls = self.arm_calls.saturating_add(1);
                Ok(Some(vec![(
                    viberden_types::PageIndex::new(gpu_va.get() / 4096),
                    viberden_types::ContentEpoch::new(1),
                )]))
            }
        }

        let tex_va = 0x0070_0000u64;
        let header_words = make_tic_a8b8g8r8(tex_va, 4, 2, false, 32, 1);
        let tic = super::TicDescriptor::decode(header_words).unwrap();
        let mut scratch = super::DrawScratchBuffers::default();

        // 1) Exact mode: never arms RO pages, always reads RAM.
        let mut bus_exact = ModeMockBus {
            inner: SparseBus::default(),
            write_epoch: 1,
            gmmu_gen: 1,
            arm_calls: 0,
            read_calls: 0,
        };
        bus_exact.inner.write_bytes(tex_va, &[5u8; 64]);
        let mut cache_exact = super::TextureDecodeCache::with_residency_mode(
            viberden_policy::GpuResidencyMode::Exact,
        );
        let _ = cache_exact
            .get_or_decode(&tic, header_words, &mut bus_exact, &mut scratch)
            .unwrap();
        let _ = cache_exact
            .get_or_decode(&tic, header_words, &mut bus_exact, &mut scratch)
            .unwrap();
        assert_eq!(bus_exact.arm_calls, 0);
        assert_eq!(bus_exact.read_calls, 2);
        assert_eq!(cache_exact.epoch_fast_hits, 0);

        // 2) Verify mode: catches silent RAM mutation when epoch didn't bump, increments `verify_mismatches`,
        //    and returns exact data.
        let mut bus_verify = ModeMockBus {
            inner: SparseBus::default(),
            write_epoch: 1,
            gmmu_gen: 1,
            arm_calls: 0,
            read_calls: 0,
        };
        bus_verify.inner.write_bytes(tex_va, &[5u8; 64]);
        let mut cache_verify = super::TextureDecodeCache::with_residency_mode(
            viberden_policy::GpuResidencyMode::Verify,
        );
        let d0 = cache_verify
            .get_or_decode(&tic, header_words, &mut bus_verify, &mut scratch)
            .unwrap();
        assert_eq!(d0.pixels[0], 5);
        assert_eq!(cache_verify.verify_mismatches, 0);

        // Mutate RAM silently without bumping `write_epoch`.
        bus_verify.inner.write_bytes(tex_va, &[99u8; 64]);
        let d1 = cache_verify
            .get_or_decode(&tic, header_words, &mut bus_verify, &mut scratch)
            .unwrap();
        assert_eq!(d1.pixels[0], 99);
        assert_eq!(cache_verify.verify_mismatches, 1);
    }

    #[test]
    fn o3_volatile_cooldown_resets_invalidation_count_and_exits_volatile() {
        struct CooldownMockBus {
            inner: SparseBus,
            write_epoch: u64,
            page_epoch: u64,
            gmmu_gen: u64,
            arm_calls: u64,
        }
        impl CooldownMockBus {
            fn write_texture_bytes(&mut self, va: u64, data: &[u8]) {
                self.inner.write_bytes(va, data);
                self.write_epoch = self.write_epoch.saturating_add(1);
                self.page_epoch = self.page_epoch.saturating_add(1);
            }
        }
        impl GpuMemoryBus for CooldownMockBus {
            fn read_gpu(&mut self, gpu_va: GpuVAddr, dst: &mut [u8]) -> Result<(), GpuExecError> {
                self.inner.read_gpu(gpu_va, dst)
            }
            fn write_gpu(&mut self, gpu_va: GpuVAddr, src: &[u8]) -> Result<(), GpuExecError> {
                self.inner.write_gpu(gpu_va, src)
            }
            fn increment_syncpoint(&mut self, id: u32) -> Result<(), GpuExecError> {
                self.inner.increment_syncpoint(id)
            }
            fn timestamp_ns(&self) -> u64 {
                self.inner.timestamp_ns()
            }
            fn region_write_epoch_for_gpu_range(
                &self,
                _gpu_va: GpuVAddr,
                _len: ByteLen,
            ) -> Option<u64> {
                Some(self.write_epoch)
            }
            fn gmmu_mapping_generation(&self) -> Option<u64> {
                Some(self.gmmu_gen)
            }
            fn arm_ro_gpu_range(
                &mut self,
                gpu_va: GpuVAddr,
                _len: ByteLen,
            ) -> Result<
                Option<Vec<(viberden_types::PageIndex, viberden_types::ContentEpoch)>>,
                GpuExecError,
            > {
                self.arm_calls = self.arm_calls.saturating_add(1);
                Ok(Some(vec![(
                    viberden_types::PageIndex::new(gpu_va.get() / 4096),
                    viberden_types::ContentEpoch::new(self.page_epoch),
                )]))
            }
            fn validate_gpu_page_epochs(
                &self,
                stamps: &[(viberden_types::PageIndex, viberden_types::ContentEpoch)],
            ) -> bool {
                stamps
                    .iter()
                    .all(|&(_, e)| e == viberden_types::ContentEpoch::new(self.page_epoch))
            }
            fn validate_gpu_page_epochs_for_range(
                &self,
                _gpu_va: GpuVAddr,
                _len: ByteLen,
                stamps: &[(viberden_types::PageIndex, viberden_types::ContentEpoch)],
            ) -> bool {
                self.validate_gpu_page_epochs(stamps)
            }
        }

        let tex_va = 0x0080_0000u64;
        let mut bus = CooldownMockBus {
            inner: SparseBus::default(),
            write_epoch: 1,
            page_epoch: 1,
            gmmu_gen: 1,
            arm_calls: 0,
        };
        let mut raw = vec![1u8; 64];
        bus.inner.write_bytes(tex_va, &raw);
        let header_words = make_tic_a8b8g8r8(tex_va, 4, 2, false, 32, 1);
        let tic = super::TicDescriptor::decode(header_words).unwrap();
        let mut cache = super::TextureDecodeCache::with_residency_mode(
            viberden_policy::GpuResidencyMode::Resident,
        );
        let mut scratch = super::DrawScratchBuffers::default();

        // Initial miss.
        let _ = cache
            .get_or_decode(&tic, header_words, &mut bus, &mut scratch)
            .unwrap();

        // 3 invalidations (1 below threshold of 4).
        for i in 1..=3u8 {
            raw[0] = i + 10;
            bus.write_texture_bytes(tex_va, &raw);
            let _ = cache
                .get_or_decode(&tic, header_words, &mut bus, &mut scratch)
                .unwrap();
        }
        assert_eq!(cache.volatile_promotions, 0);

        // 64 consecutive unchanged hits -> resets `cpu_invalidation_count` to 0!
        for _ in 0..super::TEXTURE_VOLATILE_COOLDOWN_HITS {
            let _ = cache
                .get_or_decode(&tic, header_words, &mut bus, &mut scratch)
                .unwrap();
        }
        // Now 3 more invalidations should NOT promote to Volatile (since count was reset to 0).
        for i in 1..=3u8 {
            raw[0] = i + 20;
            bus.write_texture_bytes(tex_va, &raw);
            let _ = cache
                .get_or_decode(&tic, header_words, &mut bus, &mut scratch)
                .unwrap();
        }
        assert_eq!(cache.volatile_promotions, 0);

        // 1 more invalidation (4th) promotes to Volatile.
        raw[0] = 99;
        bus.write_texture_bytes(tex_va, &raw);
        let _ = cache
            .get_or_decode(&tic, header_words, &mut bus, &mut scratch)
            .unwrap();
        assert_eq!(cache.volatile_promotions, 1);

        // 64 consecutive identical content hashes -> exits Volatile!
        for _ in 0..super::TEXTURE_VOLATILE_COOLDOWN_HITS {
            let _ = cache
                .get_or_decode(&tic, header_words, &mut bus, &mut scratch)
                .unwrap();
        }
        let arms_before_rearm = bus.arm_calls;
        let _ = cache
            .get_or_decode(&tic, header_words, &mut bus, &mut scratch)
            .unwrap();
        assert_eq!(
            bus.arm_calls,
            arms_before_rearm + 1,
            "exiting Volatile must re-arm RO pages on next draw"
        );
    }

    struct ResidentTestBus {
        inner: SparseBus,
        phys_offset: u64,
        producer_ranges: std::collections::HashMap<u64, (Vec<(u64, u64)>, u64)>,
        mark_calls: u64,
        land_calls: u64,
        rejected_land_calls: u64,
        write_epoch: u64,
        page_epoch: u64,
    }

    impl ResidentTestBus {
        fn new(phys_offset: u64) -> Self {
            Self {
                inner: SparseBus::default(),
                phys_offset,
                producer_ranges: std::collections::HashMap::new(),
                mark_calls: 0,
                land_calls: 0,
                rejected_land_calls: 0,
                write_epoch: 1,
                page_epoch: 1,
            }
        }
    }

    impl GpuMemoryBus for ResidentTestBus {
        fn read_gpu(&mut self, gpu_va: GpuVAddr, dst: &mut [u8]) -> Result<(), GpuExecError> {
            self.inner.read_gpu(gpu_va, dst)
        }

        fn write_gpu(&mut self, gpu_va: GpuVAddr, src: &[u8]) -> Result<(), GpuExecError> {
            self.inner.write_gpu(gpu_va, src)
        }

        fn increment_syncpoint(&mut self, id: u32) -> Result<(), GpuExecError> {
            self.inner.increment_syncpoint(id)
        }

        fn timestamp_ns(&self) -> u64 {
            self.inner.timestamp_ns()
        }

        fn resolve_gpu_physical_ranges(
            &self,
            gpu_va: GpuVAddr,
            len: ByteLen,
            out: &mut Vec<(u64, u64)>,
        ) -> Result<(), GpuExecError> {
            if len.get() == 0 {
                return Ok(());
            }
            out.push((gpu_va.get().saturating_add(self.phys_offset), len.get()));
            Ok(())
        }

        fn mark_gpu_image_producer_ranges(
            &mut self,
            image_id: u64,
            phys_ranges: &[(u64, u64)],
            work_seq: super::WorkSeq,
        ) -> Result<(), GpuExecError> {
            self.mark_calls = self.mark_calls.saturating_add(1);
            self.producer_ranges
                .insert(image_id, (phys_ranges.to_vec(), work_seq.get()));
            Ok(())
        }

        fn land_gpu_image_producer_ranges(
            &mut self,
            image_id: u64,
            writes: &[(u64, &[u8])],
            still_current: bool,
        ) -> Result<bool, GpuExecError> {
            if !still_current {
                self.rejected_land_calls = self.rejected_land_calls.saturating_add(1);
                return Ok(false);
            }
            self.land_calls = self.land_calls.saturating_add(1);
            for &(phys_addr, bytes) in writes {
                let va = phys_addr.saturating_sub(self.phys_offset);
                self.inner.write_bytes(va, bytes);
            }
            let _ = self.producer_ranges.remove(&image_id);
            Ok(true)
        }

        fn global_write_epoch(&self) -> Option<u64> {
            Some(self.write_epoch)
        }

        fn gmmu_mapping_generation(&self) -> Option<u64> {
            Some(1)
        }

        fn region_write_epoch_for_gpu_range(
            &self,
            _gpu_va: GpuVAddr,
            _len: ByteLen,
        ) -> Option<u64> {
            Some(self.write_epoch)
        }

        fn arm_ro_gpu_range(
            &mut self,
            gpu_va: GpuVAddr,
            len: ByteLen,
        ) -> Result<
            Option<Vec<(viberden_types::PageIndex, viberden_types::ContentEpoch)>>,
            GpuExecError,
        > {
            let _ = len;
            Ok(Some(vec![(
                viberden_types::PageIndex::new(gpu_va.get() / 4096),
                viberden_types::ContentEpoch::new(self.page_epoch),
            )]))
        }

        fn validate_gpu_page_epochs_for_range(
            &self,
            _gpu_va: GpuVAddr,
            _len: ByteLen,
            stamps: &[(viberden_types::PageIndex, viberden_types::ContentEpoch)],
        ) -> bool {
            stamps
                .iter()
                .all(|&(_, e)| e == viberden_types::ContentEpoch::new(self.page_epoch))
        }
    }

    #[test]
    fn resident_clear_and_multi_draw_reuse_matches_exact_with_single_landing() {
        let (w, h) = (16u32, 16u32);
        let rt_va = 0x0030_0000u64;
        let rt_bytes = (w * h * 4) as usize;

        let make_rt = |va: u64| Maxwell3dRenderTarget {
            slot: 0,
            address: GpuVAddr::new(va),
            width: w * 4,
            height: h,
            depth: 1,
            format: 0xD5,
            layout: Maxwell3dSurfaceLayout::Linear,
            range: GpuVAddrRange::new(GpuVAddr::new(va), ByteLen::new(rt_bytes as u64)).unwrap(),
        };

        let mut exact_bus = ResidentTestBus::new(0x1_0000_0000);
        let _ = setup_texs_depth_blend_bus(&mut exact_bus.inner, w, h);
        exact_bus.inner.map_zero(rt_va, rt_bytes);
        let mut exact_sink = VkMaxwell3dSink::new(VkMaxwell3dSinkConfig {
            validation: true,
            residency_mode: viberden_policy::GpuResidencyMode::Exact,
            ..VkMaxwell3dSinkConfig::default()
        });

        let rt = make_rt(rt_va);
        let clear_cmd = Maxwell3dClearSnapshot {
            rt_index: 0,
            layer: 0,
            rt: Some(rt),
            zeta: None,
            clear_color: [0.25, 0.5, 0.75, 1.0],
            clear_color_bits: [
                0.25f32.to_bits(),
                0.5f32.to_bits(),
                0.75f32.to_bits(),
                1.0f32.to_bits(),
            ],
            clear_depth: 1.0,
            clear_stencil: 0,
            clear_r: true,
            clear_g: true,
            clear_b: true,
            clear_a: true,
            clear_z: false,
            clear_s: false,
            scissor: None,
            window_origin: Maxwell3dWindowOrigin::default(),
            surface_clip: Maxwell3dSurfaceClip::default(),
            framebuffer_srgb: false,
        };
        exact_sink.clear(&clear_cmd, &mut exact_bus).unwrap();
        let mut exact_pixels = vec![0u8; rt_bytes];
        exact_bus
            .read_gpu(GpuVAddr::new(rt_va), &mut exact_pixels)
            .unwrap();
        assert_eq!(exact_sink.finish().unwrap().error_count, 0);

        let mut res_bus = ResidentTestBus::new(0x1_0000_0000);
        let _ = setup_texs_depth_blend_bus(&mut res_bus.inner, w, h);
        res_bus.inner.map_zero(rt_va, rt_bytes);
        let mut res_sink = VkMaxwell3dSink::new(VkMaxwell3dSinkConfig {
            validation: true,
            residency_mode: viberden_policy::GpuResidencyMode::Resident,
            ..VkMaxwell3dSinkConfig::default()
        });
        let land_handle = res_sink.land_handle();

        // Clear + partial-rect clear reuse: 0 RAM landings until explicit land_all_dirty_surfaces.
        res_sink.clear(&clear_cmd, &mut res_bus).unwrap();
        let mut partial_clear = clear_cmd.clone();
        partial_clear.scissor = Some(CoreScissor {
            enabled: true,
            min_x: 0,
            max_x: 8,
            min_y: 0,
            max_y: 8,
        });
        res_sink.clear(&partial_clear, &mut res_bus).unwrap();
        assert!(res_sink.resident_rt_hits() > 0);
        assert_eq!(land_handle.dirty_surface_count(), 1);
        assert_eq!(res_bus.land_calls, 0);

        let landed = land_handle.land_all_dirty_surfaces(&mut res_bus).unwrap();
        assert_eq!(landed, 1);
        assert_eq!(res_sink.resident_rt_landings(), 1);
        assert_eq!(land_handle.dirty_surface_count(), 0);

        let mut res_pixels = vec![0u8; rt_bytes];
        res_bus
            .read_gpu(GpuVAddr::new(rt_va), &mut res_pixels)
            .unwrap();
        assert_eq!(res_pixels, exact_pixels);
        assert_eq!(res_sink.finish().unwrap().error_count, 0);
    }

    #[test]
    fn resident_srgb_unorm_alias_views_share_single_vk_image() {
        let (w, h) = (8u32, 8u32);
        let rt_va = 0x0030_0000u64;
        let rt_bytes = (w * h * 4) as usize;
        let mut bus = ResidentTestBus::new(0x2_0000_0000);
        bus.inner.map_zero(rt_va, rt_bytes);

        let mut sink = VkMaxwell3dSink::new(VkMaxwell3dSinkConfig {
            validation: true,
            residency_mode: viberden_policy::GpuResidencyMode::Resident,
            ..VkMaxwell3dSinkConfig::default()
        });
        let rt = Maxwell3dRenderTarget {
            slot: 0,
            address: GpuVAddr::new(rt_va),
            width: w * 4,
            height: h,
            depth: 1,
            format: 0xD5,
            layout: Maxwell3dSurfaceLayout::Linear,
            range: GpuVAddrRange::new(GpuVAddr::new(rt_va), ByteLen::new(rt_bytes as u64)).unwrap(),
        };
        let mut cmd = Maxwell3dClearSnapshot {
            rt_index: 0,
            layer: 0,
            rt: Some(rt),
            zeta: None,
            clear_color: [0.5, 0.25, 0.125, 1.0],
            clear_color_bits: [0; 4],
            clear_depth: 1.0,
            clear_stencil: 0,
            clear_r: true,
            clear_g: true,
            clear_b: true,
            clear_a: true,
            clear_z: false,
            clear_s: false,
            scissor: None,
            window_origin: Maxwell3dWindowOrigin::default(),
            surface_clip: Maxwell3dSurfaceClip::default(),
            framebuffer_srgb: false,
        };
        sink.clear(&cmd, &mut bus).unwrap();
        cmd.framebuffer_srgb = true;
        sink.clear(&cmd, &mut bus).unwrap();

        assert_eq!(sink.land_handle().dirty_surface_count(), 1);
        assert_eq!(sink.resident_rt_misses(), 1);
        assert_eq!(sink.resident_rt_hits(), 1);
        assert_eq!(sink.finish().unwrap().error_count, 0);
    }

    #[test]
    fn resident_color_and_zeta_stay_resident_together_across_clears() {
        let (w, h) = (8u32, 8u32);
        let rt_va = 0x0030_0000u64;
        let zeta_va = 0x0031_0000u64;
        let bytes = (w * h * 4) as usize;
        let mut bus = ResidentTestBus::new(0x3_0000_0000);
        bus.inner.map_zero(rt_va, bytes);
        bus.inner.map_zero(zeta_va, bytes);

        let mut sink = VkMaxwell3dSink::new(VkMaxwell3dSinkConfig {
            validation: true,
            residency_mode: viberden_policy::GpuResidencyMode::Resident,
            ..VkMaxwell3dSinkConfig::default()
        });
        let rt = Maxwell3dRenderTarget {
            slot: 0,
            address: GpuVAddr::new(rt_va),
            width: w * 4,
            height: h,
            depth: 1,
            format: 0xD5,
            layout: Maxwell3dSurfaceLayout::Linear,
            range: GpuVAddrRange::new(GpuVAddr::new(rt_va), ByteLen::new(bytes as u64)).unwrap(),
        };
        let zeta = Maxwell3dZetaTarget {
            address: GpuVAddr::new(zeta_va),
            width: w,
            height: h,
            depth: 1,
            format: 0x0A,
            layout: Maxwell3dSurfaceLayout::Linear,
            enabled: true,
            range: GpuVAddrRange::new(GpuVAddr::new(zeta_va), ByteLen::new(bytes as u64)).unwrap(),
        };
        let cmd = Maxwell3dClearSnapshot {
            rt_index: 0,
            layer: 0,
            rt: Some(rt),
            zeta: Some(zeta),
            clear_color: [0.0, 1.0, 0.0, 1.0],
            clear_color_bits: [0; 4],
            clear_depth: 0.5,
            clear_stencil: 0,
            clear_r: true,
            clear_g: true,
            clear_b: true,
            clear_a: true,
            clear_z: true,
            clear_s: false,
            scissor: None,
            window_origin: Maxwell3dWindowOrigin::default(),
            surface_clip: Maxwell3dSurfaceClip::default(),
            framebuffer_srgb: false,
        };
        sink.clear(&cmd, &mut bus).unwrap();
        sink.clear(&cmd, &mut bus).unwrap();
        assert_eq!(sink.land_handle().dirty_surface_count(), 2);
        assert_eq!(sink.resident_rt_misses(), 2);
        assert_eq!(sink.resident_rt_hits(), 2);

        let landed = sink
            .land_handle()
            .land_all_dirty_surfaces(&mut bus)
            .unwrap();
        assert_eq!(landed, 2);
        assert_eq!(sink.land_handle().dirty_surface_count(), 0);
        assert_eq!(sink.finish().unwrap().error_count, 0);
    }

    #[test]
    fn resident_rt_as_texture_and_feedback_loop_copy_zero_ram_bounce() {
        let mut bus = ResidentTestBus::new(0x4_0000_0000);
        let (w, h) = (16u32, 16u32);
        let (vb_len, ib_len) = setup_texs_depth_blend_bus(&mut bus.inner, w, h);
        let (rt0_va, rt1_va, zeta_va) = (0x0030_0000u64, 0x0032_0000u64, 0x0031_0000u64);
        let (ib_va, cb_va, header_va, sampler_va) = (
            0x0021_0000u64,
            0x0022_0000u64,
            0x0023_0000u64,
            0x0024_0000u64,
        );
        let rt_bytes = (w * h * 4) as usize;
        bus.inner.map_zero(rt0_va, rt_bytes);
        bus.inner.map_zero(rt1_va, rt_bytes);
        bus.inner.map_zero(zeta_va, rt_bytes);

        // Point TIC 0 at `rt0_va` (16x16 A8B8G8R8_UNORM).
        let tic_rt0 = make_tic_a8b8g8r8(rt0_va, w, h, false, w * 4, 1);
        let tic_bytes: Vec<u8> = tic_rt0.iter().flat_map(|w| w.to_le_bytes()).collect();
        bus.inner.write_bytes(header_va, &tic_bytes);

        let mut sink = VkMaxwell3dSink::new(VkMaxwell3dSinkConfig {
            validation: true,
            residency_mode: viberden_policy::GpuResidencyMode::Resident,
            ..VkMaxwell3dSinkConfig::default()
        });
        let rt0 = Maxwell3dRenderTarget {
            slot: 0,
            address: GpuVAddr::new(rt0_va),
            width: w * 4,
            height: h,
            depth: 1,
            format: 0xD5,
            layout: Maxwell3dSurfaceLayout::Linear,
            range: GpuVAddrRange::new(GpuVAddr::new(rt0_va), ByteLen::new(rt_bytes as u64))
                .unwrap(),
        };
        let rt1 = Maxwell3dRenderTarget {
            slot: 0,
            address: GpuVAddr::new(rt1_va),
            width: w * 4,
            height: h,
            depth: 1,
            format: 0xD5,
            layout: Maxwell3dSurfaceLayout::Linear,
            range: GpuVAddrRange::new(GpuVAddr::new(rt1_va), ByteLen::new(rt_bytes as u64))
                .unwrap(),
        };

        // 1. Clear RT0 and RT1 on GPU (resident).
        let clear_rt0 = Maxwell3dClearSnapshot {
            rt_index: 0,
            layer: 0,
            rt: Some(rt0),
            zeta: None,
            clear_color: [1.0, 0.0, 0.0, 1.0],
            clear_color_bits: [0; 4],
            clear_depth: 1.0,
            clear_stencil: 0,
            clear_r: true,
            clear_g: true,
            clear_b: true,
            clear_a: true,
            clear_z: false,
            clear_s: false,
            scissor: None,
            window_origin: Maxwell3dWindowOrigin::default(),
            surface_clip: Maxwell3dSurfaceClip::default(),
            framebuffer_srgb: false,
        };
        sink.clear(&clear_rt0, &mut bus).unwrap();
        let mut clear_rt1 = clear_rt0.clone();
        clear_rt1.rt = Some(rt1);
        sink.clear(&clear_rt1, &mut bus).unwrap();

        // 2. Draw into RT1 sampling RT0 -> resident_rt_as_tex_hits > 0.
        let mut draw_rt1 = sample_draw_snapshot(rt1);
        draw_rt1.viewport.clip.width = u16::try_from(w).unwrap();
        draw_rt1.viewport.clip.height = u16::try_from(h).unwrap();
        draw_rt1.scissor.max_x = u16::try_from(w).unwrap();
        draw_rt1.scissor.max_y = u16::try_from(h).unwrap();
        draw_rt1.tic_pool = Maxwell3dDescriptorPool {
            address: GpuVAddr::new(header_va),
            limit: 4,
        };
        draw_rt1.tsc_pool = Maxwell3dDescriptorPool {
            address: GpuVAddr::new(sampler_va),
            limit: 4,
        };
        let _ = (vb_len, ib_len, ib_va, cb_va);
        // Verify RT-as-texture lookup directly via `try_resolve_resident_tex_binding` and feedback guard.
        let snapshots = sink
            .query_resident_surfaces(&super::ActiveSessionKey {
                width: w,
                height: h,
                formats: vec![MaxwellRtFormat::A8B8G8R8Unorm],
                depth_format: None,
                sample_count: super::Maxwell3dSampleCount::S1,
            })
            .unwrap();
        let tic = super::TicDescriptor::decode(tic_rt0).unwrap();
        let rt1_write_ranges = vec![(rt1_va + 0x4_0000_0000, rt_bytes as u64)];
        let mut lookup_direct = super::ResidentTexLookupCtx {
            snapshots: &snapshots,
            active_write_ranges: &rt1_write_ranges,
            land_handle: sink.land_handle(),
            out_bindings: Vec::new(),
            out_guest_ranges: Vec::new(),
            as_tex_hits: &sink.resident_rt_as_tex_hits,
            feedback_copies: &sink.resident_rt_feedback_copies,
        };
        assert!(
            super::try_resolve_resident_tex_binding(
                &tic,
                ShaderStage::Fragment,
                0,
                Maxwell3dSamplerConfig::default(),
                &mut lookup_direct,
                &mut bus,
            )
            .unwrap()
        );
        assert_eq!(sink.resident_rt_as_tex_hits(), 1);
        assert_eq!(sink.resident_rt_feedback_copies(), 0);

        let rt0_write_ranges = vec![(rt0_va + 0x4_0000_0000, rt_bytes as u64)];
        let mut lookup_feedback = super::ResidentTexLookupCtx {
            snapshots: &snapshots,
            active_write_ranges: &rt0_write_ranges,
            land_handle: sink.land_handle(),
            out_bindings: Vec::new(),
            out_guest_ranges: Vec::new(),
            as_tex_hits: &sink.resident_rt_as_tex_hits,
            feedback_copies: &sink.resident_rt_feedback_copies,
        };
        assert!(
            super::try_resolve_resident_tex_binding(
                &tic,
                ShaderStage::Fragment,
                0,
                Maxwell3dSamplerConfig::default(),
                &mut lookup_feedback,
                &mut bus,
            )
            .unwrap()
        );
        assert_eq!(sink.resident_rt_feedback_copies(), 1);
        assert_eq!(bus.land_calls, 0);
        assert_eq!(sink.finish().unwrap().error_count, 0);
    }

    #[test]
    fn resident_stale_producer_gen_landing_rejected_cleanly() {
        let mut bus = ResidentTestBus::new(0x5_0000_0000);
        let payload = [0xABu8; 64];
        bus.inner.write_bytes(0x1000, &[0x11u8; 64]);
        let committed = bus
            .land_gpu_image_producer_ranges(42, &[(0x5_0000_1000, &payload)], false)
            .unwrap();
        assert!(!committed);
        assert_eq!(bus.rejected_land_calls, 1);
        let mut check = [0u8; 64];
        bus.read_gpu(GpuVAddr::new(0x1000), &mut check).unwrap();
        assert_eq!(check, [0x11u8; 64]);
    }

    #[test]
    fn resident_readonly_zeta_feedback_copy_passes_vl() {
        let mut bus = ResidentTestBus::new(0x6_0000_0000);
        let (w, h) = (16u32, 16u32);
        let (vb_len, _ib_len) = setup_texs_depth_blend_bus(&mut bus.inner, w, h);
        let (rt_va, zeta_va) = (0x0030_0000u64, 0x0031_0000u64);
        let (header_va, sampler_va) = (0x0023_0000u64, 0x0024_0000u64);
        let bytes = (w * h * 4) as usize;
        bus.inner.map_zero(rt_va, bytes);
        bus.inner.map_zero(zeta_va, bytes);

        // Point TIC 0 at `zeta_va` with Z32_FLOAT depth format (`0x2F`) and Float component types.
        let mut tic_zeta = make_tic_a8b8g8r8(zeta_va, w, h, false, w * 4, 1);
        let float_ct = viberden_hw_spec::maxwell::ComponentType::Float as u32;
        tic_zeta[0] = (tic_zeta[0] & !0x0007_FFFF)
            | 0x2F
            | (float_ct << 7)
            | (float_ct << 10)
            | (float_ct << 13)
            | (float_ct << 16);
        let tic_bytes: Vec<u8> = tic_zeta.iter().flat_map(|w| w.to_le_bytes()).collect();
        bus.inner.write_bytes(header_va, &tic_bytes);

        let mut sink = VkMaxwell3dSink::new(VkMaxwell3dSinkConfig {
            validation: true,
            residency_mode: viberden_policy::GpuResidencyMode::Resident,
            ..VkMaxwell3dSinkConfig::default()
        });
        let rt = Maxwell3dRenderTarget {
            slot: 0,
            address: GpuVAddr::new(rt_va),
            width: w * 4,
            height: h,
            depth: 1,
            format: 0xD5,
            layout: Maxwell3dSurfaceLayout::Linear,
            range: GpuVAddrRange::new(GpuVAddr::new(rt_va), ByteLen::new(bytes as u64)).unwrap(),
        };
        let zeta = Maxwell3dZetaTarget {
            address: GpuVAddr::new(zeta_va),
            width: w,
            height: h,
            depth: 1,
            format: 0x0A,
            layout: Maxwell3dSurfaceLayout::Linear,
            enabled: true,
            range: GpuVAddrRange::new(GpuVAddr::new(zeta_va), ByteLen::new(bytes as u64)).unwrap(),
        };
        let clear_cmd = Maxwell3dClearSnapshot {
            rt_index: 0,
            layer: 0,
            rt: Some(rt),
            zeta: Some(zeta),
            clear_color: [0.0, 0.0, 0.0, 1.0],
            clear_color_bits: [0; 4],
            clear_depth: 0.5,
            clear_stencil: 0,
            clear_r: true,
            clear_g: true,
            clear_b: true,
            clear_a: true,
            clear_z: true,
            clear_s: false,
            scissor: None,
            window_origin: Maxwell3dWindowOrigin::default(),
            surface_clip: Maxwell3dSurfaceClip::default(),
            framebuffer_srgb: false,
        };
        sink.clear(&clear_cmd, &mut bus).unwrap();

        let mut draw_cmd = sample_draw_snapshot(rt);
        draw_cmd.zeta = Some(zeta);
        draw_cmd.depth_state.test_enable = true;
        draw_cmd.depth_state.write_enable = false;
        draw_cmd.stencil_enable = false;
        draw_cmd.vertex_program.gpu_va = GpuVAddr::new(0x0010_0000);
        draw_cmd.fragment_program.gpu_va = GpuVAddr::new(0x0010_0400);
        draw_cmd.const_buffers[super::BIND_GROUP_STAGE_FRAGMENT][0] =
            Some(Maxwell3dConstBufferBinding {
                address: GpuVAddr::new(0x0022_0000),
                size: 16,
            });
        let vb_u64 = u64::try_from(vb_len).unwrap();
        draw_cmd.vertex_streams = vec![Maxwell3dVertexStream {
            index: 0,
            gpu_va: GpuVAddr::new(0x0020_0000),
            limit: GpuVAddr::new(0x0020_0000 + vb_u64 - 1),
            stride: 0x18,
            divisor: 0,
            instanced: false,
            range: GpuVAddrRange::new(GpuVAddr::new(0x0020_0000), ByteLen::new(vb_u64)).unwrap(),
        }];
        draw_cmd.vertex_attribs = vec![
            Maxwell3dVertexAttrib {
                location: 0,
                stream: 0,
                offset: 0,
                format: 7,
                size: 0x01,
                bgra: false,
                constant: false,
            },
            Maxwell3dVertexAttrib {
                location: 1,
                stream: 0,
                offset: 16,
                format: 7,
                size: 0x12,
                bgra: false,
                constant: false,
            },
        ];
        draw_cmd.viewport.clip.width = u16::try_from(w).unwrap();
        draw_cmd.viewport.clip.height = u16::try_from(h).unwrap();
        draw_cmd.scissor.max_x = u16::try_from(w).unwrap();
        draw_cmd.scissor.max_y = u16::try_from(h).unwrap();
        draw_cmd.tic_pool = Maxwell3dDescriptorPool {
            address: GpuVAddr::new(header_va),
            limit: 4,
        };
        draw_cmd.tsc_pool = Maxwell3dDescriptorPool {
            address: GpuVAddr::new(sampler_va),
            limit: 4,
        };
        if let Err(e) = sink.draw(&draw_cmd, &mut bus) {
            panic!(
                "draw failed: {e:?}, last_vk_error={:?}",
                sink.last_vk_error()
            );
        }

        assert!(
            sink.resident_rt_feedback_copies() > 0,
            "read-only ZETA sampled as texture during depth-tested draw must use FeedbackCopy"
        );
        assert_eq!(sink.finish().unwrap().error_count, 0);
    }

    #[test]
    #[expect(
        clippy::too_many_lines,
        reason = "end-to-end [B1] probe exercises initial read, red clear, and blue clear without helper fragmentation"
    )]
    fn probe_b1_texture_2d_no_mipmap_sees_updated_rt_after_clear() {
        let mut bus = ResidentTestBus::new(0x5_0000_0000);
        let (w, h) = (16u32, 16u32);
        let rt_va = 0x0030_0000u64;
        let header_va = 0x0023_0000u64;
        let sampler_va = 0x0024_0000u64;
        let cbuf_va = 0x0022_0000u64;
        let bytes = (w * h * 4) as usize;
        bus.inner.map_zero(rt_va, bytes);
        // `tex_type = 7` is `Texture2DNoMipmap`.
        let tic_nomip = make_tic_a8b8g8r8(rt_va, w, h, false, w * 4, 7);
        let decoded_tic = super::TicDescriptor::decode(tic_nomip).unwrap();
        assert_eq!(
            decoded_tic.texture_type,
            viberden_hw_spec::maxwell::TextureType::Texture2DNoMipmap
        );
        bus.inner.write_bytes(
            header_va,
            &tic_nomip
                .iter()
                .flat_map(|x| x.to_le_bytes())
                .collect::<Vec<_>>(),
        );
        bus.inner.write_bytes(
            sampler_va,
            &make_tsc(0, 0, 1, 1)
                .iter()
                .flat_map(|x| x.to_le_bytes())
                .collect::<Vec<_>>(),
        );
        bus.inner.write_bytes(cbuf_va, &0u32.to_le_bytes());

        let rt = Maxwell3dRenderTarget {
            slot: 0,
            address: GpuVAddr::new(rt_va),
            width: w * 4,
            height: h,
            depth: 1,
            format: 0xD5,
            layout: Maxwell3dSurfaceLayout::Linear,
            range: GpuVAddrRange::new(GpuVAddr::new(rt_va), ByteLen::new(bytes as u64)).unwrap(),
        };
        let mut clear_cmd = Maxwell3dClearSnapshot {
            rt_index: 0,
            layer: 0,
            rt: Some(rt),
            zeta: None,
            clear_color: [0.0, 0.0, 0.0, 1.0],
            clear_color_bits: [0; 4],
            clear_depth: 1.0,
            clear_stencil: 0,
            clear_r: true,
            clear_g: true,
            clear_b: true,
            clear_a: true,
            clear_z: false,
            clear_s: false,
            scissor: None,
            window_origin: Maxwell3dWindowOrigin::default(),
            surface_clip: Maxwell3dSurfaceClip::default(),
            framebuffer_srgb: false,
        };
        let mut sink = VkMaxwell3dSink::new(VkMaxwell3dSinkConfig {
            validation: true,
            residency_mode: viberden_policy::GpuResidencyMode::Resident,
            ..VkMaxwell3dSinkConfig::default()
        });
        sink.clear(&clear_cmd, &mut bus).unwrap();

        let bindings = [viberden_shader::Texture2dBinding {
            binding: super::texture_2d_descriptor_binding(ShaderStage::Fragment, 0),
            cbuf_binding: Some(0),
            cbuf_byte_offset: 0,
            target: viberden_shader::TexTarget::Color2D,
        }];
        let mut cbufs = [None; 16];
        cbufs[0] = Some(Maxwell3dConstBufferBinding {
            address: GpuVAddr::new(cbuf_va),
            size: 16,
        });
        let hdr_pool = Maxwell3dDescriptorPool {
            address: GpuVAddr::new(header_va),
            limit: 4,
        };
        let smp_pool = Maxwell3dDescriptorPool {
            address: GpuVAddr::new(sampler_va),
            limit: 4,
        };
        let session_key = super::ActiveSessionKey {
            width: w,
            height: h,
            formats: vec![MaxwellRtFormat::A8B8G8R8Unorm],
            depth_format: None,
            sample_count: super::Maxwell3dSampleCount::S1,
        };

        // 1. Sample while black -> populates TextureDecodeCache with black.
        let snaps1 = sink.query_resident_surfaces(&session_key).unwrap();
        let mut ctx1 = super::ResidentTexLookupCtx {
            snapshots: &snaps1,
            active_write_ranges: &[],
            land_handle: sink.land_handle(),
            out_bindings: Vec::new(),
            out_guest_ranges: Vec::new(),
            as_tex_hits: &sink.resident_rt_as_tex_hits,
            feedback_copies: &sink.resident_rt_feedback_copies,
        };
        let dec1 = super::fetch_maxwell_textures_2d_inner(
            ShaderStage::Fragment,
            &bindings,
            &cbufs,
            0,
            true,
            hdr_pool,
            smp_pool,
            &mut bus,
            Some(&mut sink.texture_cache),
            None,
            None,
            Some(&mut ctx1),
        )
        .unwrap();
        assert_eq!(dec1.len(), 1);
        assert_eq!(&dec1[0].pixels[..4], &[0, 0, 0, 255]);

        // 2. Clear RT to red on GPU (dirty_on_gpu = true) and sample again with Texture2DNoMipmap.
        clear_cmd.clear_color = [1.0, 0.0, 0.0, 1.0];
        sink.clear(&clear_cmd, &mut bus).unwrap();
        let snaps2 = sink.query_resident_surfaces(&session_key).unwrap();
        let mut ctx2 = super::ResidentTexLookupCtx {
            snapshots: &snaps2,
            active_write_ranges: &[],
            land_handle: sink.land_handle(),
            out_bindings: Vec::new(),
            out_guest_ranges: Vec::new(),
            as_tex_hits: &sink.resident_rt_as_tex_hits,
            feedback_copies: &sink.resident_rt_feedback_copies,
        };
        let dec2 = super::fetch_maxwell_textures_2d_inner(
            ShaderStage::Fragment,
            &bindings,
            &cbufs,
            0,
            true,
            hdr_pool,
            smp_pool,
            &mut bus,
            Some(&mut sink.texture_cache),
            None,
            None,
            Some(&mut ctx2),
        )
        .unwrap();
        assert_eq!(dec2.len(), 1);
        assert_eq!(
            &dec2[0].pixels[..4],
            &[255, 0, 0, 255],
            "[B1] Texture2DNoMipmap fallback must auto-land and bypass stale TextureDecodeCache epoch"
        );

        // 3. Clear RT to blue on GPU and sample again -> must see blue automatically.
        clear_cmd.clear_color = [0.0, 0.0, 1.0, 1.0];
        sink.clear(&clear_cmd, &mut bus).unwrap();
        let snaps3 = sink.query_resident_surfaces(&session_key).unwrap();
        let mut ctx3 = super::ResidentTexLookupCtx {
            snapshots: &snaps3,
            active_write_ranges: &[],
            land_handle: sink.land_handle(),
            out_bindings: Vec::new(),
            out_guest_ranges: Vec::new(),
            as_tex_hits: &sink.resident_rt_as_tex_hits,
            feedback_copies: &sink.resident_rt_feedback_copies,
        };
        let dec3 = super::fetch_maxwell_textures_2d_inner(
            ShaderStage::Fragment,
            &bindings,
            &cbufs,
            0,
            true,
            hdr_pool,
            smp_pool,
            &mut bus,
            Some(&mut sink.texture_cache),
            None,
            None,
            Some(&mut ctx3),
        )
        .unwrap();
        assert_eq!(dec3.len(), 1);
        assert_eq!(
            &dec3[0].pixels[..4],
            &[0, 0, 255, 255],
            "[B1] Texture2DNoMipmap fallback must see updated blue RT without manual landing"
        );
        assert_eq!(sink.finish().unwrap().error_count, 0);
    }

    #[test]
    #[expect(
        clippy::too_many_lines,
        reason = "end-to-end [B2] probe exercises both Direct color and Direct depth sampling with VL and exact comparison"
    )]
    fn probe_b2_direct_color_and_depth_sampling_passes_vl_and_matches_exact() {
        let (w, h) = (16u32, 16u32);
        let (rt0_va, rt1_va, zeta_va) = (0x0030_0000u64, 0x0032_0000u64, 0x0031_0000u64);
        let (header_va, sampler_va, cbuf_va) = (0x0023_0000u64, 0x0024_0000u64, 0x0022_0000u64);
        let bytes = (w * h * 4) as usize;

        let setup_bus = |bus: &mut ResidentTestBus| -> u64 {
            let (vb_len, _ib_len) = setup_texs_depth_blend_bus(&mut bus.inner, w, h);
            bus.inner.map_zero(rt0_va, bytes);
            bus.inner.map_zero(rt1_va, bytes);
            bus.inner.map_zero(zeta_va, bytes);
            bus.inner.write_bytes(
                sampler_va,
                &make_tsc(0, 0, 1, 1)
                    .iter()
                    .flat_map(|x| x.to_le_bytes())
                    .collect::<Vec<_>>(),
            );
            bus.inner.write_bytes(cbuf_va, &0u32.to_le_bytes());
            vb_len as u64
        };

        let rt0 = Maxwell3dRenderTarget {
            slot: 0,
            address: GpuVAddr::new(rt0_va),
            width: w * 4,
            height: h,
            depth: 1,
            format: 0xD5,
            layout: Maxwell3dSurfaceLayout::Linear,
            range: GpuVAddrRange::new(GpuVAddr::new(rt0_va), ByteLen::new(bytes as u64)).unwrap(),
        };
        let rt1 = Maxwell3dRenderTarget {
            slot: 0,
            address: GpuVAddr::new(rt1_va),
            width: w * 4,
            height: h,
            depth: 1,
            format: 0xD5,
            layout: Maxwell3dSurfaceLayout::Linear,
            range: GpuVAddrRange::new(GpuVAddr::new(rt1_va), ByteLen::new(bytes as u64)).unwrap(),
        };
        let zeta = viberden_gpu_core::Maxwell3dZetaTarget {
            address: GpuVAddr::new(zeta_va),
            width: w,
            height: h,
            depth: 1,
            format: 0x0A,
            layout: Maxwell3dSurfaceLayout::Linear,
            enabled: true,
            range: GpuVAddrRange::new(GpuVAddr::new(zeta_va), ByteLen::new(bytes as u64)).unwrap(),
        };

        let tic_color = make_tic_a8b8g8r8(rt0_va, w, h, false, w * 4, 1);
        let mut tic_z = make_tic_a8b8g8r8(zeta_va, w, h, false, w * 4, 1);
        let float_ct = viberden_hw_spec::maxwell::ComponentType::Float as u32;
        tic_z[0] = (tic_z[0] & !0x0007_FFFF)
            | 0x2F
            | (float_ct << 7)
            | (float_ct << 10)
            | (float_ct << 13)
            | (float_ct << 16);

        let make_draw = |vb_u64: u64| {
            let mut draw_cmd = sample_draw_snapshot(rt1);
            draw_cmd.zeta = None;
            draw_cmd.depth_state.test_enable = false;
            draw_cmd.depth_state.write_enable = false;
            draw_cmd.vertex_program.gpu_va = GpuVAddr::new(0x0010_0000);
            draw_cmd.fragment_program.gpu_va = GpuVAddr::new(0x0010_0400);
            draw_cmd.const_buffers[super::BIND_GROUP_STAGE_FRAGMENT][0] =
                Some(Maxwell3dConstBufferBinding {
                    address: GpuVAddr::new(cbuf_va),
                    size: 16,
                });
            draw_cmd.vertex_streams = vec![Maxwell3dVertexStream {
                index: 0,
                gpu_va: GpuVAddr::new(0x0020_0000),
                limit: GpuVAddr::new(0x0020_0000 + vb_u64 - 1),
                stride: 0x18,
                divisor: 0,
                instanced: false,
                range: GpuVAddrRange::new(GpuVAddr::new(0x0020_0000), ByteLen::new(vb_u64))
                    .unwrap(),
            }];
            draw_cmd.vertex_attribs = vec![
                Maxwell3dVertexAttrib {
                    location: 0,
                    stream: 0,
                    offset: 0,
                    format: 7,
                    size: 0x01,
                    bgra: false,
                    constant: false,
                },
                Maxwell3dVertexAttrib {
                    location: 1,
                    stream: 0,
                    offset: 16,
                    format: 7,
                    size: 0x12,
                    bgra: false,
                    constant: false,
                },
            ];
            draw_cmd.viewport.clip.width = u16::try_from(w).unwrap();
            draw_cmd.viewport.clip.height = u16::try_from(h).unwrap();
            draw_cmd.scissor.max_x = u16::try_from(w).unwrap();
            draw_cmd.scissor.max_y = u16::try_from(h).unwrap();
            draw_cmd.tic_pool = Maxwell3dDescriptorPool {
                address: GpuVAddr::new(header_va),
                limit: 4,
            };
            draw_cmd.tsc_pool = Maxwell3dDescriptorPool {
                address: GpuVAddr::new(sampler_va),
                limit: 4,
            };
            draw_cmd
        };

        let clear_rt0 = Maxwell3dClearSnapshot {
            rt_index: 0,
            layer: 0,
            rt: Some(rt0),
            zeta: None,
            clear_color: [0.5, 0.25, 0.75, 1.0],
            clear_color_bits: [0; 4],
            clear_depth: 1.0,
            clear_stencil: 0,
            clear_r: true,
            clear_g: true,
            clear_b: true,
            clear_a: true,
            clear_z: false,
            clear_s: false,
            scissor: None,
            window_origin: Maxwell3dWindowOrigin::default(),
            surface_clip: Maxwell3dSurfaceClip::default(),
            framebuffer_srgb: false,
        };
        let clear_rt1_zeta = Maxwell3dClearSnapshot {
            rt_index: 0,
            layer: 0,
            rt: Some(rt1),
            zeta: Some(zeta),
            clear_color: [0.0, 0.0, 0.0, 1.0],
            clear_color_bits: [0; 4],
            clear_depth: 0.25,
            clear_stencil: 0,
            clear_r: true,
            clear_g: true,
            clear_b: true,
            clear_a: true,
            clear_z: true,
            clear_s: false,
            scissor: None,
            window_origin: Maxwell3dWindowOrigin::default(),
            surface_clip: Maxwell3dSurfaceClip::default(),
            framebuffer_srgb: false,
        };

        // Run sequence on Exact vs Resident:
        // 1) Color RT0 direct sampling into RT1.
        // 2) ZETA direct sampling into RT1 (no depth attachment).
        let mut exact_bus = ResidentTestBus::new(0x6_0000_0000);
        let exact_vb = setup_bus(&mut exact_bus);
        let exact_draw = make_draw(exact_vb);
        let mut exact_sink = VkMaxwell3dSink::new(VkMaxwell3dSinkConfig {
            validation: true,
            residency_mode: viberden_policy::GpuResidencyMode::Exact,
            ..VkMaxwell3dSinkConfig::default()
        });
        exact_sink.clear(&clear_rt0, &mut exact_bus).unwrap();
        exact_sink.clear(&clear_rt1_zeta, &mut exact_bus).unwrap();
        exact_bus.inner.write_bytes(
            header_va,
            &tic_color
                .iter()
                .flat_map(|x| x.to_le_bytes())
                .collect::<Vec<_>>(),
        );
        exact_sink.draw(&exact_draw, &mut exact_bus).unwrap();
        let mut exact_color_px = vec![0u8; bytes];
        exact_bus
            .read_gpu(GpuVAddr::new(rt1_va), &mut exact_color_px)
            .unwrap();
        exact_bus.inner.write_bytes(
            header_va,
            &tic_z
                .iter()
                .flat_map(|x| x.to_le_bytes())
                .collect::<Vec<_>>(),
        );
        exact_sink.draw(&exact_draw, &mut exact_bus).unwrap();
        let mut exact_depth_px = vec![0u8; bytes];
        exact_bus
            .read_gpu(GpuVAddr::new(rt1_va), &mut exact_depth_px)
            .unwrap();
        assert_eq!(exact_sink.finish().unwrap().error_count, 0);

        let mut res_bus = ResidentTestBus::new(0x6_1000_0000);
        let res_vb = setup_bus(&mut res_bus);
        let res_draw = make_draw(res_vb);
        let mut sink = VkMaxwell3dSink::new(VkMaxwell3dSinkConfig {
            validation: true,
            residency_mode: viberden_policy::GpuResidencyMode::Resident,
            ..VkMaxwell3dSinkConfig::default()
        });
        sink.clear(&clear_rt0, &mut res_bus).unwrap();
        sink.clear(&clear_rt1_zeta, &mut res_bus).unwrap();
        res_bus.inner.write_bytes(
            header_va,
            &tic_color
                .iter()
                .flat_map(|x| x.to_le_bytes())
                .collect::<Vec<_>>(),
        );
        sink.draw(&res_draw, &mut res_bus).unwrap();
        let color_hits = sink.resident_rt_as_tex_hits();
        assert!(color_hits > 0, "Color RT direct sampling must hit");
        sink.land_handle()
            .land_all_dirty_surfaces(&mut res_bus)
            .unwrap();
        let mut res_color_px = vec![0u8; bytes];
        res_bus
            .read_gpu(GpuVAddr::new(rt1_va), &mut res_color_px)
            .unwrap();
        assert_eq!(res_color_px, exact_color_px);

        res_bus.inner.write_bytes(
            header_va,
            &tic_z
                .iter()
                .flat_map(|x| x.to_le_bytes())
                .collect::<Vec<_>>(),
        );
        sink.draw(&res_draw, &mut res_bus).unwrap();
        assert!(
            sink.resident_rt_as_tex_hits() > color_hits,
            "ZETA depth direct sampling must hit"
        );
        sink.land_handle()
            .land_all_dirty_surfaces(&mut res_bus)
            .unwrap();
        let mut res_depth_px = vec![0u8; bytes];
        res_bus
            .read_gpu(GpuVAddr::new(rt1_va), &mut res_depth_px)
            .unwrap();
        assert_eq!(res_depth_px, exact_depth_px);
        assert_eq!(sink.finish().unwrap().error_count, 0);
    }

    #[test]
    fn probe_b3_same_phys_incompatible_format_color_and_zeta() {
        let (w, h) = (16u32, 16u32);
        let va = 0x0030_0000u64;
        let bytes = (w * h * 4) as usize;
        let mut bus = ResidentTestBus::new(0x7_0000_0000);
        bus.inner.map_zero(va, bytes);

        let mut sink = VkMaxwell3dSink::new(VkMaxwell3dSinkConfig {
            validation: true,
            residency_mode: viberden_policy::GpuResidencyMode::Resident,
            ..VkMaxwell3dSinkConfig::default()
        });
        let mk_rt = |fmt: u32| Maxwell3dRenderTarget {
            slot: 0,
            address: GpuVAddr::new(va),
            width: w * 4,
            height: h,
            depth: 1,
            format: fmt,
            layout: Maxwell3dSurfaceLayout::Linear,
            range: GpuVAddrRange::new(GpuVAddr::new(va), ByteLen::new(bytes as u64)).unwrap(),
        };
        let mut clear_cmd = Maxwell3dClearSnapshot {
            rt_index: 0,
            layer: 0,
            rt: Some(mk_rt(MaxwellRtFormat::A8B8G8R8Unorm.raw())),
            zeta: None,
            clear_color: [0.5, 0.25, 0.75, 1.0],
            clear_color_bits: [0; 4],
            clear_depth: 1.0,
            clear_stencil: 0,
            clear_r: true,
            clear_g: true,
            clear_b: true,
            clear_a: true,
            clear_z: false,
            clear_s: false,
            scissor: None,
            window_origin: Maxwell3dWindowOrigin::default(),
            surface_clip: Maxwell3dSurfaceClip::default(),
            framebuffer_srgb: false,
        };
        sink.clear(&clear_cmd, &mut bus).unwrap();
        // Reuse same phys range with incompatible 4-bpp color format A2B10G10R10Unorm.
        clear_cmd.rt = Some(mk_rt(MaxwellRtFormat::A2B10G10R10Unorm.raw()));
        sink.clear(&clear_cmd, &mut bus).unwrap();
        assert!(
            bus.land_calls > 0,
            "incompatible color format reuse must pre-land"
        );
        assert_eq!(sink.finish().unwrap().error_count, 0);
    }

    #[test]
    fn probe_b4_mip_view_res_min_mip_level_1_returns_mip1_not_mip0() {
        let (w, h) = (16u32, 16u32);
        let rt_va = 0x0030_0000u64;
        let bytes = (w * h * 4) as usize;
        let mut bus = ResidentTestBus::new(0x8_0000_0000);
        bus.inner.map_zero(rt_va, bytes);
        let mut sink = VkMaxwell3dSink::new(VkMaxwell3dSinkConfig {
            validation: true,
            residency_mode: viberden_policy::GpuResidencyMode::Resident,
            ..VkMaxwell3dSinkConfig::default()
        });
        let rt = Maxwell3dRenderTarget {
            slot: 0,
            address: GpuVAddr::new(rt_va),
            width: w * 4,
            height: h,
            depth: 1,
            format: 0xD5,
            layout: Maxwell3dSurfaceLayout::Linear,
            range: GpuVAddrRange::new(GpuVAddr::new(rt_va), ByteLen::new(bytes as u64)).unwrap(),
        };
        let clear_cmd = Maxwell3dClearSnapshot {
            rt_index: 0,
            layer: 0,
            rt: Some(rt),
            zeta: None,
            clear_color: [1.0, 0.0, 0.0, 1.0],
            clear_color_bits: [0; 4],
            clear_depth: 1.0,
            clear_stencil: 0,
            clear_r: true,
            clear_g: true,
            clear_b: true,
            clear_a: true,
            clear_z: false,
            clear_s: false,
            scissor: None,
            window_origin: Maxwell3dWindowOrigin::default(),
            surface_clip: Maxwell3dSurfaceClip::default(),
            framebuffer_srgb: false,
        };
        sink.clear(&clear_cmd, &mut bus).unwrap();

        let snaps = sink
            .query_resident_surfaces(&super::ActiveSessionKey {
                width: w,
                height: h,
                formats: vec![MaxwellRtFormat::A8B8G8R8Unorm],
                depth_format: None,
                sample_count: super::Maxwell3dSampleCount::S1,
            })
            .unwrap();
        let mut tic_words = make_tic_a8b8g8r8(rt_va, w, h, false, w * 4, 1);
        // Set res_min_mip_level = 1 (`w7[0..4)`).
        tic_words[7] = 1;
        let tic = super::TicDescriptor::decode(tic_words).unwrap();
        assert_eq!(tic.res_min_mip_level, 1);
        let mut ctx = super::ResidentTexLookupCtx {
            snapshots: &snaps,
            active_write_ranges: &[],
            land_handle: sink.land_handle(),
            out_bindings: Vec::new(),
            out_guest_ranges: Vec::new(),
            as_tex_hits: &sink.resident_rt_as_tex_hits,
            feedback_copies: &sink.resident_rt_feedback_copies,
        };
        assert!(
            !super::try_resolve_resident_tex_binding(
                &tic,
                ShaderStage::Fragment,
                0,
                Maxwell3dSamplerConfig::default(),
                &mut ctx,
                &mut bus,
            )
            .unwrap(),
            "[B4] mip-1 view must NOT alias mip-0 resident surface"
        );
        assert_eq!(sink.finish().unwrap().error_count, 0);
    }

    #[test]
    fn probe_d1_high_watermark_122_surfaces_40_clears_evicts_to_75pct() {
        let (w, h) = (16u32, 16u32);
        let bytes = (w * h * 4) as usize;
        let mut bus = ResidentTestBus::new(0x9_0000_0000);
        let mut sink = VkMaxwell3dSink::new(VkMaxwell3dSinkConfig {
            validation: false,
            residency_mode: viberden_policy::GpuResidencyMode::Resident,
            ..VkMaxwell3dSinkConfig::default()
        });
        for i in 0u64..122 {
            let va = 0x0040_0000 + i * 0x1000;
            bus.inner.map_zero(va, bytes);
            let rt = Maxwell3dRenderTarget {
                slot: 0,
                address: GpuVAddr::new(va),
                width: w * 4,
                height: h,
                depth: 1,
                format: 0xD5,
                layout: Maxwell3dSurfaceLayout::Linear,
                range: GpuVAddrRange::new(GpuVAddr::new(va), ByteLen::new(bytes as u64)).unwrap(),
            };
            let clear_cmd = Maxwell3dClearSnapshot {
                rt_index: 0,
                layer: 0,
                rt: Some(rt),
                zeta: None,
                clear_color: [0.1, 0.2, 0.3, 1.0],
                clear_color_bits: [0; 4],
                clear_depth: 1.0,
                clear_stencil: 0,
                clear_r: true,
                clear_g: true,
                clear_b: true,
                clear_a: true,
                clear_z: false,
                clear_s: false,
                scissor: None,
                window_origin: Maxwell3dWindowOrigin::default(),
                surface_clip: Maxwell3dSurfaceClip::default(),
                framebuffer_srgb: false,
            };
            sink.clear(&clear_cmd, &mut bus).unwrap();
        }
        let snaps = sink
            .query_resident_surfaces(&super::ActiveSessionKey {
                width: w,
                height: h,
                formats: vec![MaxwellRtFormat::A8B8G8R8Unorm],
                depth_format: None,
                sample_count: super::Maxwell3dSampleCount::S1,
            })
            .unwrap();
        assert!(
            snaps.len() <= 98,
            "[D1] 75% watermark trim should keep resident count <= 98 after 122 clears, got {}",
            snaps.len()
        );
        assert_eq!(sink.finish().unwrap().error_count, 0);
    }
}
