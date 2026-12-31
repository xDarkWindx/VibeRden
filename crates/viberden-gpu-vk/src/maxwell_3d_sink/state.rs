//! Guest fixed-function state translated to host pipeline state.

use std::collections::BTreeMap;

use viberden_gpu_core::maxwell::{
    GpuExecError, GpuMemoryBus, Maxwell3dDrawSnapshot, Maxwell3dLogicOpState,
    Maxwell3dPolygonOffsetState, Maxwell3dStencilFaceState, Maxwell3dStencilState,
    Maxwell3dSurfaceClip, Maxwell3dVertexAttrib, Maxwell3dVertexStream, Maxwell3dViewportSnapshot,
    Maxwell3dWindowOrigin, Maxwell3dWindowOriginMode,
};
use viberden_hw_spec::maxwell::{MaxwellRtFormat, MaxwellZetaFormat};
use viberden_shader::{AttrId, ShaderIsa, ShaderStage};

use super::ranges::gpu_ranges_alias;
use super::surface_io::decode_supported_zeta_format;
use crate::maxwell_3d::{
    Maxwell3dScissor, Maxwell3dTopology, Maxwell3dVertexAttribute, Maxwell3dVertexFormat,
    Maxwell3dVertexInputRate, Maxwell3dVertexLayout, Maxwell3dVertexStreamLayout,
    Maxwell3dViewport,
};
use crate::maxwell_3d_state::{
    BlendFactor, BlendOp, BlendState, CompareOp, CullMode, DepthBiasMode, DepthBiasParams,
    DepthState, FrontFace, ListRestart, LogicOp, Maxwell3dSampleCount, PolygonMode,
    PrimitiveRestartMode, RasterizerState, SampleGrid, StencilFaceState, StencilOp, StencilState,
};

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

pub(super) fn map_draw_stencil_state(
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

pub(super) fn map_draw_rasterizer_state(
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

pub(super) fn resolve_draw_polygon_mode(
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

pub(super) fn map_maxwell_logic_op(
    state: Maxwell3dLogicOpState,
) -> Result<Option<LogicOp>, GpuExecError> {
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

pub(super) fn resolve_draw_depth_bias(
    topology: Maxwell3dTopology,
    polygon_mode: PolygonMode,
    offset: Maxwell3dPolygonOffsetState,
) -> (DepthBiasMode, DepthBiasParams) {
    let enabled = match topology {
        Maxwell3dTopology::PointList => offset.point_enable,
        Maxwell3dTopology::LineList | Maxwell3dTopology::LineStrip => offset.line_enable,
        Maxwell3dTopology::TriangleList
        | Maxwell3dTopology::TriangleStrip
        | Maxwell3dTopology::TriangleFan
        | Maxwell3dTopology::Patches
        | Maxwell3dTopology::MeshGroups { .. } => match polygon_mode {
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
    // Depth bias evaluates `m * slope + r * constant` (Vulkan §25.9); when both factors are
    // zero (including `-0.0`), the offset is identically zero regardless of depth format or clamp.
    if constant == 0.0 && slope == 0.0 {
        return (DepthBiasMode::Disabled, DepthBiasParams::default());
    }
    (
        DepthBiasMode::Enabled,
        DepthBiasParams {
            constant_factor_bits: constant.to_bits(),
            clamp_bits: clamp.to_bits(),
            slope_factor_bits: slope.to_bits(),
        },
    )
}

pub(super) fn resolve_draw_primitive_restart(
    cmd: &Maxwell3dDrawSnapshot,
    host: ListRestart,
) -> Result<PrimitiveRestartMode, GpuExecError> {
    if restart_marker(cmd).is_none() {
        return Ok(PrimitiveRestartMode::Disabled);
    }
    // The rewritten indices of a list hold whole primitives only; a strip still marks each run.
    let list = matches!(
        map_maxwell_topology(cmd.topology)?,
        Maxwell3dTopology::PointList
            | Maxwell3dTopology::LineList
            | Maxwell3dTopology::TriangleList
            | Maxwell3dTopology::Patches
    );
    if list && draw_rewrites_indices(cmd, host) {
        return Ok(PrimitiveRestartMode::Disabled);
    }
    Ok(PrimitiveRestartMode::Enabled)
}

/// Index that cuts a primitive of `cmd` short, or `None` when none can. The whole register is
/// compared with the fetched index: `0xFFFF_FFFF` never matches a 16-bit one.
pub(super) const fn restart_marker(cmd: &Maxwell3dDrawSnapshot) -> Option<u32> {
    let Some(ib) = cmd.index_buffer else {
        return None;
    };
    let index = cmd.primitive_restart.index;
    if cmd.primitive_restart.enable && index <= largest_index(ib.format_bytes) {
        Some(index)
    } else {
        None
    }
}

/// Largest index of a format, the only value a host restarts at.
const fn largest_index(format_bytes: u8) -> u32 {
    match format_bytes {
        1 => 0xFF,
        2 => 0xFFFF,
        _ => u32::MAX,
    }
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
///
/// Topologies without a direct core Vulkan 1.0 counterpart (`LineLoop` = `2`, `Quads` = `7`,
/// `QuadStrip` = `8`) map to their lowered Vulkan topology (`LineStrip` / `TriangleList`) and
/// expand their index stream in [`expand_emulated_topology_draw_kind`].
pub const fn map_maxwell_topology(raw: u32) -> Result<Maxwell3dTopology, GpuExecError> {
    match raw {
        0 => Ok(Maxwell3dTopology::PointList),
        1 => Ok(Maxwell3dTopology::LineList),
        2 | 3 => Ok(Maxwell3dTopology::LineStrip),
        4 | 7 | 8 => Ok(Maxwell3dTopology::TriangleList),
        5 => Ok(Maxwell3dTopology::TriangleStrip),
        6 | 9 => Ok(Maxwell3dTopology::TriangleFan),
        0xE => Ok(Maxwell3dTopology::Patches),
        _ => Err(GpuExecError::UnsupportedOp {
            op: "maxwell3d_topology",
        }),
    }
}

/// Topology of the pipeline that runs `cmd`: its mesh programs, or the primitive it assembles.
pub(super) const fn draw_topology(
    cmd: &Maxwell3dDrawSnapshot,
) -> Result<Maxwell3dTopology, GpuExecError> {
    if cmd.mesh.is_some() {
        // The tessellation slot holds the mesh program when a task program fills the vertex slot.
        return Ok(Maxwell3dTopology::MeshGroups {
            task: cmd.tes_program.enabled,
        });
    }
    map_maxwell_topology(cmd.topology)
}

/// Stage of the program in the vertex slot of `cmd`.
pub(super) const fn first_stage(cmd: &Maxwell3dDrawSnapshot) -> ShaderStage {
    match (cmd.mesh.is_some(), cmd.tes_program.enabled) {
        (false, _) => ShaderStage::Vertex,
        (true, true) => ShaderStage::Task,
        (true, false) => ShaderStage::Mesh,
    }
}

/// Updates `dst` in place as the mesh pipeline draw command for `cmd` (workgroups instead of
/// vertices, with nothing left of the guest vertex input state), reusing `dst`'s heap allocations
/// (`render_targets`, `Box<const_buffers>`, `Box<NativeRootTables>`) without cloning
/// `vertex_streams` or `vertex_attribs`.
pub(super) fn copy_mesh_draw_command_into(
    dst: &mut Maxwell3dDrawSnapshot,
    cmd: &Maxwell3dDrawSnapshot,
) {
    let groups = cmd.index_buffer.map_or(cmd.vertex_count, |ib| ib.count);
    dst.rt0 = cmd.rt0;
    dst.render_targets.clear();
    dst.render_targets.extend_from_slice(&cmd.render_targets);
    dst.zeta = cmd.zeta;
    dst.viewport = cmd.viewport;
    dst.viewport_swizzle_raw = cmd.viewport_swizzle_raw;
    dst.attribute_skip_mask = cmd.attribute_skip_mask;
    dst.viewport_scale_offset_enable = cmd.viewport_scale_offset_enable;
    dst.depth_mode_minus_one_to_one = cmd.depth_mode_minus_one_to_one;
    dst.scissor = cmd.scissor;
    dst.depth_state = cmd.depth_state;
    dst.alpha_test = cmd.alpha_test;
    dst.blend_state = cmd.blend_state;
    dst.blend_states = cmd.blend_states;
    dst.blend_color_bits = cmd.blend_color_bits;
    dst.vertex_program = cmd.vertex_program;
    dst.tcs_program = cmd.tcs_program;
    dst.tes_program = cmd.tes_program;
    dst.gs_program = cmd.gs_program;
    // The geometry slot holds the primitive header, already in `cmd.mesh`.
    dst.gs_program.enabled = false;
    dst.fragment_program = cmd.fragment_program;
    *dst.const_buffers = *cmd.const_buffers;
    dst.tic_pool = cmd.tic_pool;
    dst.tsc_pool = cmd.tsc_pool;
    dst.vertex_streams.clear();
    dst.vertex_attribs.clear();
    dst.index_buffer = None;
    dst.topology = 4;
    dst.vertex_first = 0;
    dst.vertex_count = groups;
    dst.instance_count = 1;
    dst.base_vertex = 0;
    dst.base_instance = 0;
    dst.draw_instance_offset = 0;
    dst.cull_test_enable = cmd.cull_test_enable;
    dst.front_face = cmd.front_face;
    dst.cull_face = cmd.cull_face;
    dst.stencil_enable = cmd.stencil_enable;
    dst.stencil_state = cmd.stencil_state;
    dst.color_mask_common = cmd.color_mask_common;
    dst.bindless_texture_cb_slot = cmd.bindless_texture_cb_slot;
    dst.sampler_binding = cmd.sampler_binding;
    dst.window_origin = cmd.window_origin;
    dst.surface_clip = cmd.surface_clip;
    dst.framebuffer_srgb = cmd.framebuffer_srgb;
    dst.point_size_bits = cmd.point_size_bits;
    dst.point_size_program_enable = cmd.point_size_program_enable;
    dst.point_sprite_enable = cmd.point_sprite_enable;
    dst.point_sprite_origin_top = cmd.point_sprite_origin_top;
    dst.rasterize_enable = cmd.rasterize_enable;
    dst.polygon_mode_front = cmd.polygon_mode_front;
    dst.polygon_mode_back = cmd.polygon_mode_back;
    dst.polygon_offset = cmd.polygon_offset;
    dst.primitive_restart = cmd.primitive_restart;
    dst.primitive_restart.enable = false;
    dst.patch_vertices = cmd.patch_vertices;
    dst.logic_op = cmd.logic_op;
    dst.mandated_early_z = cmd.mandated_early_z;
    dst.user_clip_enable = cmd.user_clip_enable;
    dst.user_clip_op = cmd.user_clip_op;
    dst.msaa_mode = cmd.msaa_mode;
    dst.alpha_to_coverage = cmd.alpha_to_coverage;
    dst.is_ampere_shader = cmd.is_ampere_shader;
    dst.mesh = cmd.mesh;
    match (&mut dst.native_root_tables, cmd.native_root_tables.as_deref()) {
        (Some(d), Some(s)) => d.sync_from(s),
        (d, Some(s)) => *d = Some(Box::new(s.clone())),
        (d, None) => *d = None,
    }
    dst.transform_feedback = None;
}

/// The draw a mesh pipeline runs for `cmd`: workgroups instead of vertices, with nothing left of
/// the vertex input state the guest keeps bound.
#[cfg_attr(not(test), expect(dead_code, reason = "used by unit tests"))]
pub(super) fn mesh_draw_command(cmd: &Maxwell3dDrawSnapshot) -> Maxwell3dDrawSnapshot {
    let groups = cmd.index_buffer.map_or(cmd.vertex_count, |ib| ib.count);
    let mut mesh = cmd.clone();
    mesh.topology = 4;
    mesh.vertex_streams.clear();
    mesh.vertex_attribs.clear();
    mesh.index_buffer = None;
    mesh.vertex_first = 0;
    mesh.vertex_count = groups;
    mesh.instance_count = 1;
    mesh.base_vertex = 0;
    mesh.base_instance = 0;
    mesh.draw_instance_offset = 0;
    mesh.primitive_restart.enable = false;
    // The geometry slot holds the primitive header, already in `mesh.mesh`.
    mesh.gs_program.enabled = false;
    mesh
}

#[inline]
pub(super) const fn is_emulated_topology(raw: u32) -> bool {
    matches!(raw, 2 | 7 | 8)
}

/// Whether `cmd` runs with an index stream rebuilt on the CPU: its topology has no host counterpart,
/// it restarts a list the host cannot restart, or it restarts at an index of its own choice.
pub(super) const fn draw_rewrites_indices(cmd: &Maxwell3dDrawSnapshot, host: ListRestart) -> bool {
    if is_emulated_topology(cmd.topology) {
        return true;
    }
    let (Some(marker), Some(ib)) = (restart_marker(cmd), cmd.index_buffer) else {
        return false;
    };
    if marker != largest_index(ib.format_bytes) {
        return true;
    }
    match map_maxwell_topology(cmd.topology) {
        Ok(topology) => !host.covers(topology),
        Err(_) => false,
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
        (2, 0x1D | 0x34, false) => Ok(Maxwell3dVertexFormat::Unorm8x1),
        (2, 0x18 | 0x32, false) => Ok(Maxwell3dVertexFormat::Unorm8x2),
        (2, 0x13, false) => Ok(Maxwell3dVertexFormat::Unorm8x3),
        (2, 0x0A | 0x33, false) => Ok(Maxwell3dVertexFormat::Unorm8x4),
        (2, 0x0A, true) => Ok(Maxwell3dVertexFormat::Bgra8Unorm),
        (2, 0x1B, false) => Ok(Maxwell3dVertexFormat::Unorm16x1),
        (2, 0x0F, false) => Ok(Maxwell3dVertexFormat::Unorm16x2),
        (2, 0x05, false) => Ok(Maxwell3dVertexFormat::Unorm16x3),
        (2, 0x03, false) => Ok(Maxwell3dVertexFormat::Unorm16x4),
        (2, 0x30, false) => Ok(Maxwell3dVertexFormat::Unorm1010102),
        // SNorm (type = 1)
        (1, 0x1D | 0x34, false) => Ok(Maxwell3dVertexFormat::Snorm8x1),
        (1, 0x18 | 0x32, false) => Ok(Maxwell3dVertexFormat::Snorm8x2),
        (1, 0x13, false) => Ok(Maxwell3dVertexFormat::Snorm8x3),
        (1, 0x0A | 0x33, false) => Ok(Maxwell3dVertexFormat::Snorm8x4),
        (1, 0x1B, false) => Ok(Maxwell3dVertexFormat::Snorm16x1),
        (1, 0x0F, false) => Ok(Maxwell3dVertexFormat::Snorm16x2),
        (1, 0x05, false) => Ok(Maxwell3dVertexFormat::Snorm16x3),
        (1, 0x03, false) => Ok(Maxwell3dVertexFormat::Snorm16x4),
        (1, 0x30, false) => Ok(Maxwell3dVertexFormat::Snorm1010102),
        // UInt (type = 4)
        (4, 0x1D | 0x34, false) => Ok(Maxwell3dVertexFormat::Uint8x1),
        (4, 0x18 | 0x32, false) => Ok(Maxwell3dVertexFormat::Uint8x2),
        (4, 0x13, false) => Ok(Maxwell3dVertexFormat::Uint8x3),
        (4, 0x0A | 0x33, false) => Ok(Maxwell3dVertexFormat::Uint8x4),
        (4, 0x1B, false) => Ok(Maxwell3dVertexFormat::Uint16x1),
        (4, 0x0F, false) => Ok(Maxwell3dVertexFormat::Uint16x2),
        (4, 0x05, false) => Ok(Maxwell3dVertexFormat::Uint16x3),
        (4, 0x03, false) => Ok(Maxwell3dVertexFormat::Uint16x4),
        (4, 0x12, false) => Ok(Maxwell3dVertexFormat::Uint32x1),
        (4, 0x04, false) => Ok(Maxwell3dVertexFormat::Uint32x2),
        (4, 0x02, false) => Ok(Maxwell3dVertexFormat::Uint32x3),
        (4, 0x01, false) => Ok(Maxwell3dVertexFormat::Uint32x4),
        (4, 0x30, false) => Ok(Maxwell3dVertexFormat::Uint1010102),
        // SInt (type = 3)
        (3, 0x1D | 0x34, false) => Ok(Maxwell3dVertexFormat::Sint8x1),
        (3, 0x18 | 0x32, false) => Ok(Maxwell3dVertexFormat::Sint8x2),
        (3, 0x13, false) => Ok(Maxwell3dVertexFormat::Sint8x3),
        (3, 0x0A | 0x33, false) => Ok(Maxwell3dVertexFormat::Sint8x4),
        (3, 0x1B, false) => Ok(Maxwell3dVertexFormat::Sint16x1),
        (3, 0x0F, false) => Ok(Maxwell3dVertexFormat::Sint16x2),
        (3, 0x05, false) => Ok(Maxwell3dVertexFormat::Sint16x3),
        (3, 0x03, false) => Ok(Maxwell3dVertexFormat::Sint16x4),
        (3, 0x12, false) => Ok(Maxwell3dVertexFormat::Sint32x1),
        (3, 0x04, false) => Ok(Maxwell3dVertexFormat::Sint32x2),
        (3, 0x02, false) => Ok(Maxwell3dVertexFormat::Sint32x3),
        (3, 0x01, false) => Ok(Maxwell3dVertexFormat::Sint32x4),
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
    let mut layout = Maxwell3dVertexLayout::default();
    map_maxwell_vertex_layout_for_inputs_into(
        vertex_streams,
        vertex_attribs,
        vs_inputs,
        &mut layout,
    )?;
    Ok(layout)
}

pub(super) fn map_maxwell_vertex_layout_for_inputs_into(
    vertex_streams: &[Maxwell3dVertexStream],
    vertex_attribs: &[Maxwell3dVertexAttrib],
    vs_inputs: Option<&[AttrId]>,
    out: &mut Maxwell3dVertexLayout,
) -> Result<(), GpuExecError> {
    out.streams.clear();
    out.attributes.clear();
    let mut stream_specs_stack: [Option<(u32, Maxwell3dVertexInputRate)>; 16] = [None; 16];
    let mut stream_specs_overflow: Option<BTreeMap<u32, (u32, Maxwell3dVertexInputRate)>> = None;
    for attr in vertex_attribs {
        if attr.constant
            || !vs_inputs.is_none_or(|inputs| {
                inputs
                    .iter()
                    .any(|id| matches!(id, AttrId::Generic(loc, _) if *loc == attr.location))
            })
        {
            continue;
        }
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
        if let Some(spec) = usize::try_from(binding)
            .ok()
            .and_then(|index| stream_specs_stack.get_mut(index))
        {
            *spec = Some((u32::from(stream.stride), input_rate));
        } else {
            stream_specs_overflow
                .get_or_insert_with(BTreeMap::new)
                .insert(binding, (u32::from(stream.stride), input_rate));
        }
        out.attributes.push(Maxwell3dVertexAttribute {
            location: u32::from(attr.location),
            binding,
            format,
            offset: u32::from(attr.offset),
        });
    }
    if out.attributes.is_empty() {
        return Ok(());
    }
    for (binding, spec_opt) in (0u32..).zip(stream_specs_stack) {
        if let Some((stride, input_rate)) = spec_opt {
            out.streams.push(Maxwell3dVertexStreamLayout {
                binding,
                stride,
                input_rate,
            });
        }
    }
    if let Some(overflow) = stream_specs_overflow {
        for (binding, (stride, input_rate)) in overflow {
            out.streams.push(Maxwell3dVertexStreamLayout {
                binding,
                stride,
                input_rate,
            });
        }
    }
    Ok(())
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
pub(super) fn map_maxwell_unscaled_viewport(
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

pub(super) fn resolve_draw_viewport(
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

pub(super) fn validate_zeta_capabilities(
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
pub(super) const DEPTH_ONLY_COLOR_FORMAT: u32 = 0xD5;

pub(super) fn validate_zeta_matches(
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

pub(super) fn map_draw_scissor(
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

pub(super) fn map_draw_blend_state(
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

pub(super) fn map_draw_alpha_test(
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

pub(super) fn map_draw_depth_state(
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

pub(super) fn resolve_fixed_point_size_bits(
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

#[expect(
    clippy::too_many_arguments,
    reason = "each argument is one independent fact about the draw"
)]
pub(super) fn resolve_draw_rasterizer_and_bias(
    cmd: &Maxwell3dDrawSnapshot,
    topology: Maxwell3dTopology,
    base: &RasterizerState,
    fixed_point_size_bits: Option<u32>,
    invert_point_coord_y: bool,
    alpha_test: Option<viberden_shader::AlphaTestConfig>,
    lower_left_frag_coord_height_bits: Option<u32>,
    host_restart: ListRestart,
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
    let primitive_restart_mode = resolve_draw_primitive_restart(cmd, host_restart)?;
    let viewport_swizzle =
        viberden_shader::ViewportSwizzle::from_maxwell_raw(cmd.viewport_swizzle_raw);
    let (across, down) = cmd.msaa_mode.scale_xy();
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
            // Other topologies ignore it, and the pipeline is keyed on it.
            patch_control_points: match topology {
                Maxwell3dTopology::Patches => cmd.patch_vertices,
                _ => 0,
            },
            logic_op,
            lower_left_frag_coord_height_bits,
            sample_grid: SampleGrid([
                u8::try_from(across).unwrap_or(1),
                u8::try_from(down).unwrap_or(1),
            ]),
            alpha_to_coverage: cmd.alpha_to_coverage && cmd.msaa_mode.sample_count() > 1,
            y_negate: cmd.window_origin.mode == Maxwell3dWindowOriginMode::LowerLeft,
            mandated_early_z: cmd.mandated_early_z,
            user_clip_enable: cmd.user_clip_enable,
            shader_isa: if cmd.is_ampere_shader {
                ShaderIsa::Ampere
            } else {
                ShaderIsa::Maxwell
            },
            ..*base
        },
        depth_bias,
    ))
}

pub(super) fn resolve_lower_left_frag_coord_height_bits(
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

pub(super) fn map_draw_blend_states_into(
    cmd: &Maxwell3dDrawSnapshot,
    count: usize,
    blend_states: &mut Vec<BlendState>,
) -> Result<(), GpuExecError> {
    blend_states.clear();
    for idx in 0..count {
        let b = cmd
            .blend_states
            .get(idx)
            .copied()
            .unwrap_or(cmd.blend_state);
        blend_states.push(map_draw_blend_state(b)?);
    }
    Ok(())
}
