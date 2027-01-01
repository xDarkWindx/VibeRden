//! Maxwell 3D depth/stencil state, alpha blending state, and 2D sampled texture contracts &
//! Vulkan resources (`unsafe-island`, `docs/architecture.md` §8.3, §8.4).
//!
//! Pure state/validation helpers sit alongside minimal `unsafe` `ash` FFI helpers with explicit
//! `// SAFETY:` invariants.

use crate::maxwell_3d::TexelWindow;
use std::collections::BTreeMap;
use std::ops::BitOr;

use ash::vk::{self, AccessFlags as Acc, ImageLayout as Lay, PipelineStageFlags as Stg};
use viberden_gpu_core::PixelFormat;
use viberden_shader::{ShaderIsa, ShaderStage, Texture2dBinding, texture_2d_descriptor_binding};

use crate::VkBackendError as E;
use crate::VkHeadlessContext;
use crate::context_probe::vk_err;
use crate::maxwell_3d::{Maxwell3dTopology, map_target_format};
use crate::resident_surfaces::FxHashMap;
use crate::resources::{create_2d_array_image_mutable_with_formats, dev_handles};

type Res<T> = Result<T, E>;

/// Maximum number of 2D sampled texture slots per shader stage (`0..MAX_TEXTURE_2D_SLOTS`,
/// `<= MAX_TEXTURES_PER_STAGE` so bindings `texture_2d_descriptor_binding(stage, slot)` never collide across stages).
pub const MAX_TEXTURE_2D_SLOTS: u32 = 128;

const DEPTH_STENCIL_RANGE: vk::ImageSubresourceRange = vk::ImageSubresourceRange {
    aspect_mask: vk::ImageAspectFlags::from_raw(
        vk::ImageAspectFlags::DEPTH
            .as_raw()
            .wrapping_add(vk::ImageAspectFlags::STENCIL.as_raw()),
    ),
    base_mip_level: 0,
    level_count: 1,
    base_array_layer: 0,
    layer_count: vk::REMAINING_ARRAY_LAYERS,
};

pub(crate) const DEPTH_LAYERS: vk::ImageSubresourceLayers = vk::ImageSubresourceLayers {
    aspect_mask: vk::ImageAspectFlags::DEPTH,
    mip_level: 0,
    base_array_layer: 0,
    layer_count: 1,
};

pub(crate) const STENCIL_LAYERS: vk::ImageSubresourceLayers = vk::ImageSubresourceLayers {
    aspect_mask: vk::ImageAspectFlags::STENCIL,
    mip_level: 0,
    base_array_layer: 0,
    layer_count: 1,
};

const COLOR_RANGE: vk::ImageSubresourceRange = vk::ImageSubresourceRange {
    aspect_mask: vk::ImageAspectFlags::COLOR,
    base_mip_level: 0,
    level_count: 1,
    base_array_layer: 0,
    layer_count: 1,
};

/// Polygon face culling mode for [`RasterizerState`].
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, Hash)]
pub enum CullMode {
    #[default]
    None,
    Front,
    Back,
    FrontAndBack,
}

impl CullMode {
    pub(crate) const fn to_vk(self) -> vk::CullModeFlags {
        match self {
            Self::None => vk::CullModeFlags::NONE,
            Self::Front => vk::CullModeFlags::FRONT,
            Self::Back => vk::CullModeFlags::BACK,
            Self::FrontAndBack => vk::CullModeFlags::FRONT_AND_BACK,
        }
    }
}

/// Front-facing triangle winding order for [`RasterizerState`].
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, Hash)]
pub enum FrontFace {
    #[default]
    CounterClockwise,
    Clockwise,
}

impl FrontFace {
    pub(crate) const fn to_vk(self) -> vk::FrontFace {
        match self {
            Self::CounterClockwise => vk::FrontFace::COUNTER_CLOCKWISE,
            Self::Clockwise => vk::FrontFace::CLOCKWISE,
        }
    }
}

/// Polygon rasterization mode (`POLYGON_MODE_FRONT`/`BACK`).
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, Hash)]
pub enum PolygonMode {
    #[default]
    Fill,
    Line,
    Point,
}

impl PolygonMode {
    pub(crate) const fn to_vk(self) -> vk::PolygonMode {
        match self {
            Self::Fill => vk::PolygonMode::FILL,
            Self::Line => vk::PolygonMode::LINE,
            Self::Point => vk::PolygonMode::POINT,
        }
    }
}

/// Whether polygon offset depth bias is enabled on the graphics pipeline.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, Hash)]
pub enum DepthBiasMode {
    #[default]
    Disabled,
    Enabled,
}

/// Dynamic depth bias parameters passed to `vkCmdSetDepthBias`.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, Hash)]
pub struct DepthBiasParams {
    /// Vulkan `depthBiasConstantFactor` IEEE-754 `f32` bits (Maxwell `DEPTH_BIAS * 0.5`).
    pub constant_factor_bits: u32,
    /// Vulkan `depthBiasClamp` IEEE-754 `f32` bits (`DEPTH_BIAS_CLAMP`).
    pub clamp_bits: u32,
    /// Vulkan `depthBiasSlopeFactor` IEEE-754 `f32` bits (`SLOPE_SCALE_DEPTH_BIAS`).
    pub slope_factor_bits: u32,
}

/// Whether Vulkan primitive restart (`0xFFFF` / `0xFFFF_FFFF`) is enabled on input assembly.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, Hash)]
pub enum PrimitiveRestartMode {
    #[default]
    Disabled,
    Enabled,
}

/// List topologies whose primitives the host can restart; strips and fans always can.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct ListRestart {
    /// Point, line and triangle lists.
    pub lists: bool,
    pub patches: bool,
}

impl ListRestart {
    /// The value as one byte, to publish it to another thread.
    #[must_use]
    pub(crate) const fn to_bits(self) -> u8 {
        (self.lists as u8) | ((self.patches as u8) << 1)
    }

    #[must_use]
    pub(crate) const fn from_bits(bits: u8) -> Self {
        Self {
            lists: bits & 1 != 0,
            patches: bits & 2 != 0,
        }
    }

    /// Whether the host restarts primitives of `topology`.
    #[must_use]
    pub const fn covers(self, topology: Maxwell3dTopology) -> bool {
        match topology {
            Maxwell3dTopology::PointList
            | Maxwell3dTopology::LineList
            | Maxwell3dTopology::TriangleList => self.lists,
            Maxwell3dTopology::Patches => self.patches,
            Maxwell3dTopology::LineStrip
            | Maxwell3dTopology::TriangleStrip
            | Maxwell3dTopology::TriangleFan => true,
            Maxwell3dTopology::MeshGroups { .. } => false,
        }
    }
}

/// Framebuffer logical operation (`LOGIC_OP.operation`, `0x1500..=0x150F`).
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, Hash)]
pub enum LogicOp {
    Clear,
    And,
    AndReverse,
    #[default]
    Copy,
    AndInverted,
    NoOp,
    Xor,
    Or,
    Nor,
    Equiv,
    Invert,
    OrReverse,
    CopyInverted,
    OrInverted,
    Nand,
    Set,
}

impl LogicOp {
    pub(crate) const fn to_vk(self) -> vk::LogicOp {
        match self {
            Self::Clear => vk::LogicOp::CLEAR,
            Self::And => vk::LogicOp::AND,
            Self::AndReverse => vk::LogicOp::AND_REVERSE,
            Self::Copy => vk::LogicOp::COPY,
            Self::AndInverted => vk::LogicOp::AND_INVERTED,
            Self::NoOp => vk::LogicOp::NO_OP,
            Self::Xor => vk::LogicOp::XOR,
            Self::Or => vk::LogicOp::OR,
            Self::Nor => vk::LogicOp::NOR,
            Self::Equiv => vk::LogicOp::EQUIVALENT,
            Self::Invert => vk::LogicOp::INVERT,
            Self::OrReverse => vk::LogicOp::OR_REVERSE,
            Self::CopyInverted => vk::LogicOp::COPY_INVERTED,
            Self::OrInverted => vk::LogicOp::OR_INVERTED,
            Self::Nand => vk::LogicOp::NAND,
            Self::Set => vk::LogicOp::SET,
        }
    }
}

/// Samples of a pixel across and down.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct SampleGrid(pub [u8; 2]);

impl Default for SampleGrid {
    fn default() -> Self {
        Self([1, 1])
    }
}

/// Rasterizer culling and front-face winding pipeline state (enters [`crate::Maxwell3dPipelineKey`]).
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, Hash)]
#[expect(
    clippy::struct_excessive_bools,
    reason = "Maxwell 3D rasterizer pipeline state carries independent hardware enable registers"
)]
pub struct RasterizerState {
    pub cull_mode: CullMode,
    pub front_face: FrontFace,
    /// Optional fixed-function Vertex `BuiltIn PointSize` override (IEEE-754 `f32` bits).
    pub fixed_point_size_bits: Option<u32>,
    /// When `true`, primitives are discarded before rasterization (`RASTERIZE_ENABLE == 0`).
    pub rasterizer_discard_enable: bool,
    /// When `true`, Fragment `AttrId::PointCoord(1)` emits `1.0 - gl_PointCoord.y` (`POINT_SPRITE.origin == Bottom`).
    pub invert_point_coord_y: bool,
    /// Optional fixed-function Fragment alpha-test (`ALPHA_TEST_ENABLED`/`FUNC`/`REF`).
    pub alpha_test: Option<viberden_shader::AlphaTestConfig>,
    /// Clip-space `gl_Position` swizzle (`VIEWPORT_TRANSFORM[0].swizzle`).
    pub viewport_swizzle: viberden_shader::ViewportSwizzle,
    /// When `true`, remaps OpenGL `[-w, w]` clip Z to Vulkan `[0, w]` (`DEPTH_MODE == MinusOneToOne`).
    pub convert_depth_mode_minus_one_to_one: bool,
    /// Polygon rasterization fill mode (`POLYGON_MODE_FRONT`/`BACK`).
    pub polygon_mode: PolygonMode,
    /// Whether polygon offset depth bias is active on the pipeline.
    pub depth_bias_mode: DepthBiasMode,
    /// Whether Vulkan primitive restart is enabled on input assembly.
    pub primitive_restart_mode: PrimitiveRestartMode,
    /// Optional framebuffer logical operation (`LOGIC_OP`).
    pub logic_op: Option<LogicOp>,
    /// Whether Vulkan `depthClampEnable` is enabled (`VIEWPORT_CLIP_CONTROL.geometry_clip`).
    pub depth_clamp_enable: bool,
    /// Optional `WINDOW_ORIGIN::LowerLeft` `FragCoord.y` inversion height (IEEE-754 `f32` bits).
    pub lower_left_frag_coord_height_bits: Option<u32>,
    /// Samples of a pixel across and down (`TranslateConfig::sample_grid`).
    pub sample_grid: SampleGrid,
    /// `TranslateConfig::tex_sample_grid`, the same for every stage of the draw.
    pub tex_sample_grid: SampleGrid,
    /// `TranslateConfig::alpha_to_coverage`.
    pub alpha_to_coverage: bool,
    /// Whether `WINDOW_ORIGIN.mode == LowerLeft` (`SR_Y_DIRECTION` = `-1.0` across graphics stages).
    pub y_negate: bool,
    /// Whether hardware early fragment tests are mandated (`MANDATED_EARLY_Z`, `0x0210`).
    pub mandated_early_z: bool,
    /// Bitmask of Vertex texture ranks (`0..128`) whose TIC has `normalized_coords == false`.
    pub vs_unnormalized_tex_mask: u128,
    /// Bitmask of `TessControl` texture ranks (`0..128`) whose TIC has `normalized_coords == false`.
    pub tcs_unnormalized_tex_mask: u128,
    /// Bitmask of `TessEval` texture ranks (`0..128`) whose TIC has `normalized_coords == false`.
    pub tes_unnormalized_tex_mask: u128,
    /// Bitmask of Geometry texture ranks (`0..128`) whose TIC has `normalized_coords == false`.
    pub gs_unnormalized_tex_mask: u128,
    /// Bitmask of Fragment texture ranks (`0..128`) whose TIC has `normalized_coords == false`.
    pub fs_unnormalized_tex_mask: u128,
    /// Bitmask of Vertex texture ranks (`0..128`) whose TIC has an unsigned integer format.
    pub vs_uint_tex_mask: u128,
    /// Bitmask of Vertex texture ranks (`0..128`) whose TIC has a signed integer format.
    pub vs_sint_tex_mask: u128,
    /// Bitmask of Fragment texture ranks (`0..128`) whose TIC has an unsigned integer format.
    pub fs_uint_tex_mask: u128,
    /// Bitmask of Fragment texture ranks (`0..128`) whose TIC has a signed integer format.
    pub fs_sint_tex_mask: u128,
    /// Bitmask of Vertex texture ranks (`0..128`) whose TIC is a 1D texel buffer (`OneDBuffer`).
    pub vs_sampled_buffer_tex_mask: u128,
    /// Bitmask of `TessControl` texture ranks (`0..128`) whose TIC is a 1D texel buffer.
    pub tcs_sampled_buffer_tex_mask: u128,
    /// Bitmask of `TessEval` texture ranks (`0..128`) whose TIC is a 1D texel buffer.
    pub tes_sampled_buffer_tex_mask: u128,
    /// Bitmask of Geometry texture ranks (`0..128`) whose TIC is a 1D texel buffer.
    pub gs_sampled_buffer_tex_mask: u128,
    /// Bitmask of Fragment texture ranks (`0..128`) whose TIC is a 1D texel buffer (`OneDBuffer`).
    pub fs_sampled_buffer_tex_mask: u128,
    /// Bitmask of enabled user clip planes (`0..8`, Maxwell `USER_CLIP_ENABLE`, `#292 [B3]`).
    pub user_clip_enable: u8,
    /// `TranslateConfig::geometry_passthrough`.
    pub geometry_passthrough: viberden_shader::AttributeWords,
    /// Tessellation patch control points (`PATCH_VERTICES`, `1..=32` when tessellation is active).
    pub patch_control_points: u32,
    /// Guest shader ISA (`Maxwell` on Switch 1, `Ampere` on Switch 2).
    pub shader_isa: ShaderIsa,
}

impl RasterizerState {
    /// Returns `true` when all 15 per-stage `u128` texture-attribute bitmasks are zero (the
    /// common case on ~99% of draws), letting pipeline lookup compare/hash in ~3 ns instead of
    /// scanning 240 bytes of zeros.
    #[inline(always)]
    #[must_use]
    pub(crate) const fn tex_masks_all_zero(&self) -> bool {
        (self.vs_unnormalized_tex_mask
            | self.tcs_unnormalized_tex_mask
            | self.tes_unnormalized_tex_mask
            | self.gs_unnormalized_tex_mask
            | self.fs_unnormalized_tex_mask
            | self.vs_uint_tex_mask
            | self.vs_sint_tex_mask
            | self.fs_uint_tex_mask
            | self.fs_sint_tex_mask
            | self.vs_sampled_buffer_tex_mask
            | self.tcs_sampled_buffer_tex_mask
            | self.tes_sampled_buffer_tex_mask
            | self.gs_sampled_buffer_tex_mask
            | self.fs_sampled_buffer_tex_mask)
            == 0
    }

    /// Compares `self` (with normalized `eff_poly` and `eff_alpha`) against an already-normalized
    /// cached `RasterizerState` without copying the ~320-byte struct onto the stack.
    #[inline(always)]
    #[must_use]
    pub(crate) fn eq_normalized(
        &self,
        cached_norm: &Self,
        cached_masks_zero: bool,
        eff_poly: PolygonMode,
        eff_alpha: Option<viberden_shader::AlphaTestConfig>,
    ) -> bool {
        if self.cull_mode != cached_norm.cull_mode
            || self.front_face != cached_norm.front_face
            || eff_poly != cached_norm.polygon_mode
            || self.depth_bias_mode != cached_norm.depth_bias_mode
            || self.primitive_restart_mode != cached_norm.primitive_restart_mode
            || self.depth_clamp_enable != cached_norm.depth_clamp_enable
            || self.rasterizer_discard_enable != cached_norm.rasterizer_discard_enable
            || self.sample_grid != cached_norm.sample_grid
            || self.tex_sample_grid != cached_norm.tex_sample_grid
            || self.alpha_to_coverage != cached_norm.alpha_to_coverage
            || self.y_negate != cached_norm.y_negate
            || self.mandated_early_z != cached_norm.mandated_early_z
            || self.invert_point_coord_y != cached_norm.invert_point_coord_y
            || self.convert_depth_mode_minus_one_to_one
                != cached_norm.convert_depth_mode_minus_one_to_one
            || self.user_clip_enable != cached_norm.user_clip_enable
            || self.shader_isa != cached_norm.shader_isa
            || eff_alpha != cached_norm.alpha_test
            || self.fixed_point_size_bits != cached_norm.fixed_point_size_bits
            || self.logic_op != cached_norm.logic_op
            || self.lower_left_frag_coord_height_bits
                != cached_norm.lower_left_frag_coord_height_bits
            || self.viewport_swizzle != cached_norm.viewport_swizzle
            || self.patch_control_points != cached_norm.patch_control_points
            || self.geometry_passthrough != cached_norm.geometry_passthrough
        {
            return false;
        }
        if cached_masks_zero {
            self.tex_masks_all_zero()
        } else {
            self.vs_unnormalized_tex_mask == cached_norm.vs_unnormalized_tex_mask
                && self.tcs_unnormalized_tex_mask == cached_norm.tcs_unnormalized_tex_mask
                && self.tes_unnormalized_tex_mask == cached_norm.tes_unnormalized_tex_mask
                && self.gs_unnormalized_tex_mask == cached_norm.gs_unnormalized_tex_mask
                && self.fs_unnormalized_tex_mask == cached_norm.fs_unnormalized_tex_mask
                && self.vs_uint_tex_mask == cached_norm.vs_uint_tex_mask
                && self.vs_sint_tex_mask == cached_norm.vs_sint_tex_mask
                && self.fs_uint_tex_mask == cached_norm.fs_uint_tex_mask
                && self.fs_sint_tex_mask == cached_norm.fs_sint_tex_mask
                && self.vs_sampled_buffer_tex_mask == cached_norm.vs_sampled_buffer_tex_mask
                && self.tcs_sampled_buffer_tex_mask == cached_norm.tcs_sampled_buffer_tex_mask
                && self.tes_sampled_buffer_tex_mask == cached_norm.tes_sampled_buffer_tex_mask
                && self.gs_sampled_buffer_tex_mask == cached_norm.gs_sampled_buffer_tex_mask
                && self.fs_sampled_buffer_tex_mask == cached_norm.fs_sampled_buffer_tex_mask
        }
    }

    /// Hashes `self` (with normalized `eff_poly` and `eff_alpha`) without copying the ~320-byte
    /// struct and collapsing all-zero `u128` texture bitmasks into a single zero tag byte.
    #[inline]
    pub(crate) fn hash_normalized<H: std::hash::Hasher>(
        &self,
        h: &mut H,
        eff_poly: PolygonMode,
        eff_alpha: Option<viberden_shader::AlphaTestConfig>,
    ) {
        use std::hash::Hash as _;
        self.cull_mode.hash(h);
        self.front_face.hash(h);
        self.fixed_point_size_bits.hash(h);
        self.rasterizer_discard_enable.hash(h);
        self.invert_point_coord_y.hash(h);
        eff_alpha.hash(h);
        self.viewport_swizzle.hash(h);
        self.convert_depth_mode_minus_one_to_one.hash(h);
        eff_poly.hash(h);
        self.depth_bias_mode.hash(h);
        self.primitive_restart_mode.hash(h);
        self.logic_op.hash(h);
        self.depth_clamp_enable.hash(h);
        self.lower_left_frag_coord_height_bits.hash(h);
        self.sample_grid.hash(h);
        self.tex_sample_grid.hash(h);
        self.alpha_to_coverage.hash(h);
        self.y_negate.hash(h);
        self.mandated_early_z.hash(h);
        self.user_clip_enable.hash(h);
        self.geometry_passthrough.hash(h);
        self.patch_control_points.hash(h);
        self.shader_isa.hash(h);
        if self.tex_masks_all_zero() {
            0_u8.hash(h);
        } else {
            1_u8.hash(h);
            self.vs_unnormalized_tex_mask.hash(h);
            self.tcs_unnormalized_tex_mask.hash(h);
            self.tes_unnormalized_tex_mask.hash(h);
            self.gs_unnormalized_tex_mask.hash(h);
            self.fs_unnormalized_tex_mask.hash(h);
            self.vs_uint_tex_mask.hash(h);
            self.vs_sint_tex_mask.hash(h);
            self.fs_uint_tex_mask.hash(h);
            self.fs_sint_tex_mask.hash(h);
            self.vs_sampled_buffer_tex_mask.hash(h);
            self.tcs_sampled_buffer_tex_mask.hash(h);
            self.tes_sampled_buffer_tex_mask.hash(h);
            self.gs_sampled_buffer_tex_mask.hash(h);
            self.fs_sampled_buffer_tex_mask.hash(h);
        }
    }
}

/// Depth comparison operator for [`DepthState`].
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, Hash)]
pub enum CompareOp {
    Never,
    #[default]
    Less,
    Equal,
    LessOrEqual,
    Greater,
    NotEqual,
    GreaterOrEqual,
    Always,
}

impl CompareOp {
    pub(crate) const fn to_vk(self) -> vk::CompareOp {
        match self {
            Self::Never => vk::CompareOp::NEVER,
            Self::Less => vk::CompareOp::LESS,
            Self::Equal => vk::CompareOp::EQUAL,
            Self::LessOrEqual => vk::CompareOp::LESS_OR_EQUAL,
            Self::Greater => vk::CompareOp::GREATER,
            Self::NotEqual => vk::CompareOp::NOT_EQUAL,
            Self::GreaterOrEqual => vk::CompareOp::GREATER_OR_EQUAL,
            Self::Always => vk::CompareOp::ALWAYS,
        }
    }
}

/// Stencil buffer update action for [`StencilFaceState`].
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, Hash)]
pub enum StencilOp {
    #[default]
    Keep,
    Zero,
    Replace,
    IncrementAndClamp,
    DecrementAndClamp,
    Invert,
    IncrementAndWrap,
    DecrementAndWrap,
}

impl StencilOp {
    pub(crate) const fn to_vk(self) -> vk::StencilOp {
        match self {
            Self::Keep => vk::StencilOp::KEEP,
            Self::Zero => vk::StencilOp::ZERO,
            Self::Replace => vk::StencilOp::REPLACE,
            Self::IncrementAndClamp => vk::StencilOp::INCREMENT_AND_CLAMP,
            Self::DecrementAndClamp => vk::StencilOp::DECREMENT_AND_CLAMP,
            Self::Invert => vk::StencilOp::INVERT,
            Self::IncrementAndWrap => vk::StencilOp::INCREMENT_AND_WRAP,
            Self::DecrementAndWrap => vk::StencilOp::DECREMENT_AND_WRAP,
        }
    }
}

/// Per-face stencil test and update state for [`StencilState`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct StencilFaceState {
    pub fail_op: StencilOp,
    pub pass_op: StencilOp,
    pub depth_fail_op: StencilOp,
    pub compare_op: CompareOp,
    pub compare_mask: u32,
    pub write_mask: u32,
    pub reference: u32,
}

impl Default for StencilFaceState {
    fn default() -> Self {
        Self {
            fail_op: StencilOp::Keep,
            pass_op: StencilOp::Keep,
            depth_fail_op: StencilOp::Keep,
            compare_op: CompareOp::Always,
            compare_mask: 0xFF,
            write_mask: 0xFF,
            reference: 0,
        }
    }
}

impl StencilFaceState {
    #[must_use]
    pub(crate) const fn normalized_for_key(self) -> Self {
        Self {
            compare_mask: self.compare_mask & 0xFF,
            write_mask: self.write_mask & 0xFF,
            reference: self.reference & 0xFF,
            ..self
        }
    }

    pub(crate) fn to_vk(self) -> vk::StencilOpState {
        vk::StencilOpState::default()
            .fail_op(self.fail_op.to_vk())
            .pass_op(self.pass_op.to_vk())
            .depth_fail_op(self.depth_fail_op.to_vk())
            .compare_op(self.compare_op.to_vk())
            .compare_mask(self.compare_mask & 0xFF)
            .write_mask(self.write_mask & 0xFF)
            .reference(self.reference & 0xFF)
    }
}

/// Front/back stencil test pipeline state (enters [`crate::Maxwell3dPipelineKey`]).
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, Hash)]
pub struct StencilState {
    pub enable: bool,
    pub front: StencilFaceState,
    pub back: StencilFaceState,
}

impl StencilState {
    /// Canonicalizes stencil state for pipeline cache hashing (zeroes disabled face fields and
    /// masks 8-bit compare/write/reference fields).
    #[must_use]
    pub(crate) const fn normalized_for_key(self) -> Self {
        if self.enable {
            Self {
                enable: true,
                front: self.front.normalized_for_key(),
                back: self.back.normalized_for_key(),
            }
        } else {
            Self {
                enable: false,
                front: StencilFaceState {
                    fail_op: StencilOp::Keep,
                    pass_op: StencilOp::Keep,
                    depth_fail_op: StencilOp::Keep,
                    compare_op: CompareOp::Always,
                    compare_mask: 0xFF,
                    write_mask: 0xFF,
                    reference: 0,
                },
                back: StencilFaceState {
                    fail_op: StencilOp::Keep,
                    pass_op: StencilOp::Keep,
                    depth_fail_op: StencilOp::Keep,
                    compare_op: CompareOp::Always,
                    compare_mask: 0xFF,
                    write_mask: 0xFF,
                    reference: 0,
                },
            }
        }
    }
}

/// Depth test, depth write, and depth bounds state. Everything but the two limits enters
/// [`crate::Maxwell3dPipelineKey`]; the limits are set while recording.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct DepthState {
    pub test_enable: bool,
    pub write_enable: bool,
    pub compare_op: CompareOp,
    pub bounds_test_enable: bool,
    pub min_depth_bounds_bits: u32,
    pub max_depth_bounds_bits: u32,
}

impl Default for DepthState {
    fn default() -> Self {
        Self {
            test_enable: false,
            write_enable: false,
            compare_op: CompareOp::Less,
            bounds_test_enable: false,
            min_depth_bounds_bits: 0.0_f32.to_bits(),
            max_depth_bounds_bits: 1.0_f32.to_bits(),
        }
    }
}

impl DepthState {
    /// The part of the state a pipeline is built from: programs move the limits on every draw (the
    /// reach of each light, for one), and they are dynamic state.
    #[must_use]
    pub(crate) const fn normalized_for_key(self) -> Self {
        Self {
            min_depth_bounds_bits: 0,
            max_depth_bounds_bits: 0,
            ..self
        }
    }

    /// The limits to set before a draw, when it tests them.
    #[must_use]
    pub(crate) const fn dynamic_bounds(self) -> Option<[u32; 2]> {
        if self.bounds_test_enable {
            Some([self.min_depth_bounds_bits, self.max_depth_bounds_bits])
        } else {
            None
        }
    }
}

/// Color/alpha blend factor for [`BlendState`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum BlendFactor {
    Zero,
    One,
    SrcColor,
    OneMinusSrcColor,
    DstColor,
    OneMinusDstColor,
    SrcAlpha,
    OneMinusSrcAlpha,
    DstAlpha,
    OneMinusDstAlpha,
    SrcAlphaSaturate,
    ConstantColor,
    OneMinusConstantColor,
    ConstantAlpha,
    OneMinusConstantAlpha,
    Src1Color,
    OneMinusSrc1Color,
    Src1Alpha,
    OneMinusSrc1Alpha,
}

impl BlendFactor {
    pub(crate) const fn to_vk(self) -> vk::BlendFactor {
        match self {
            Self::Zero => vk::BlendFactor::ZERO,
            Self::One => vk::BlendFactor::ONE,
            Self::SrcColor => vk::BlendFactor::SRC_COLOR,
            Self::OneMinusSrcColor => vk::BlendFactor::ONE_MINUS_SRC_COLOR,
            Self::DstColor => vk::BlendFactor::DST_COLOR,
            Self::OneMinusDstColor => vk::BlendFactor::ONE_MINUS_DST_COLOR,
            Self::SrcAlpha => vk::BlendFactor::SRC_ALPHA,
            Self::OneMinusSrcAlpha => vk::BlendFactor::ONE_MINUS_SRC_ALPHA,
            Self::DstAlpha => vk::BlendFactor::DST_ALPHA,
            Self::OneMinusDstAlpha => vk::BlendFactor::ONE_MINUS_DST_ALPHA,
            Self::SrcAlphaSaturate => vk::BlendFactor::SRC_ALPHA_SATURATE,
            Self::ConstantColor => vk::BlendFactor::CONSTANT_COLOR,
            Self::OneMinusConstantColor => vk::BlendFactor::ONE_MINUS_CONSTANT_COLOR,
            Self::ConstantAlpha => vk::BlendFactor::CONSTANT_ALPHA,
            Self::OneMinusConstantAlpha => vk::BlendFactor::ONE_MINUS_CONSTANT_ALPHA,
            Self::Src1Color => vk::BlendFactor::SRC1_COLOR,
            Self::OneMinusSrc1Color => vk::BlendFactor::ONE_MINUS_SRC1_COLOR,
            Self::Src1Alpha => vk::BlendFactor::SRC1_ALPHA,
            Self::OneMinusSrc1Alpha => vk::BlendFactor::ONE_MINUS_SRC1_ALPHA,
        }
    }
}

/// Color/alpha blend operator for [`BlendState`].
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, Hash)]
pub enum BlendOp {
    #[default]
    Add,
    Subtract,
    ReverseSubtract,
    Min,
    Max,
}

impl BlendOp {
    pub(crate) const fn to_vk(self) -> vk::BlendOp {
        match self {
            Self::Add => vk::BlendOp::ADD,
            Self::Subtract => vk::BlendOp::SUBTRACT,
            Self::ReverseSubtract => vk::BlendOp::REVERSE_SUBTRACT,
            Self::Min => vk::BlendOp::MIN,
            Self::Max => vk::BlendOp::MAX,
        }
    }
}

/// Color attachment blending and write-mask state (enters [`crate::Maxwell3dPipelineKey`]).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct BlendState {
    pub enable: bool,
    pub src_color: BlendFactor,
    pub dst_color: BlendFactor,
    pub color_op: BlendOp,
    pub src_alpha: BlendFactor,
    pub dst_alpha: BlendFactor,
    pub alpha_op: BlendOp,
    /// Bitmask of enabled color channels: bit 0 = R, bit 1 = G, bit 2 = B, bit 3 = A (`0x0F` = RGBA).
    pub color_write_mask: u8,
}

impl Default for BlendState {
    fn default() -> Self {
        Self {
            enable: false,
            src_color: BlendFactor::One,
            dst_color: BlendFactor::Zero,
            color_op: BlendOp::Add,
            src_alpha: BlendFactor::One,
            dst_alpha: BlendFactor::Zero,
            alpha_op: BlendOp::Add,
            color_write_mask: 0x0F,
        }
    }
}

impl BlendState {
    /// Standard non-premultiplied alpha blending (`SrcAlpha` / `OneMinusSrcAlpha`).
    #[must_use]
    pub const fn alpha_blend() -> Self {
        Self {
            enable: true,
            src_color: BlendFactor::SrcAlpha,
            dst_color: BlendFactor::OneMinusSrcAlpha,
            color_op: BlendOp::Add,
            src_alpha: BlendFactor::One,
            dst_alpha: BlendFactor::OneMinusSrcAlpha,
            alpha_op: BlendOp::Add,
            color_write_mask: 0x0F,
        }
    }

    pub(crate) const fn normalized_for_key(self) -> Self {
        Self {
            color_write_mask: self.color_write_mask & 0x0F,
            ..self
        }
    }

    pub(crate) fn to_vk_attachment(self) -> vk::PipelineColorBlendAttachmentState {
        vk::PipelineColorBlendAttachmentState::default()
            .blend_enable(self.enable)
            .src_color_blend_factor(self.src_color.to_vk())
            .dst_color_blend_factor(self.dst_color.to_vk())
            .color_blend_op(self.color_op.to_vk())
            .src_alpha_blend_factor(self.src_alpha.to_vk())
            .dst_alpha_blend_factor(self.dst_alpha.to_vk())
            .alpha_blend_op(self.alpha_op.to_vk())
            .color_write_mask(color_write_mask_to_vk(self.color_write_mask))
    }
}

/// Converts a 4-bit RGBA write mask (`bit0=R, bit1=G, bit2=B, bit3=A`) into `vk::ColorComponentFlags`.
pub(crate) fn color_write_mask_to_vk(mask: u8) -> vk::ColorComponentFlags {
    let mut flags = vk::ColorComponentFlags::empty();
    if (mask & 0x01) != 0 {
        flags = flags.bitor(vk::ColorComponentFlags::R);
    }
    if (mask & 0x02) != 0 {
        flags = flags.bitor(vk::ColorComponentFlags::G);
    }
    if (mask & 0x04) != 0 {
        flags = flags.bitor(vk::ColorComponentFlags::B);
    }
    if (mask & 0x08) != 0 {
        flags = flags.bitor(vk::ColorComponentFlags::A);
    }
    flags
}

/// Texture filtering mode for [`Maxwell3dSamplerConfig`].
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Maxwell3dFilter {
    #[default]
    Nearest,
    Linear,
}

impl Maxwell3dFilter {
    pub(crate) const fn to_vk(self) -> vk::Filter {
        match self {
            Self::Nearest => vk::Filter::NEAREST,
            Self::Linear => vk::Filter::LINEAR,
        }
    }
}

/// Mipmap filtering mode for [`Maxwell3dSamplerConfig`].
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Maxwell3dMipmapMode {
    #[default]
    Nearest,
    Linear,
}

impl Maxwell3dMipmapMode {
    pub(crate) const fn to_vk(self) -> vk::SamplerMipmapMode {
        match self {
            Self::Nearest => vk::SamplerMipmapMode::NEAREST,
            Self::Linear => vk::SamplerMipmapMode::LINEAR,
        }
    }
}

/// Texture coordinate wrap/address mode for [`Maxwell3dSamplerConfig`].
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Maxwell3dAddressMode {
    Repeat,
    #[default]
    ClampToEdge,
    MirroredRepeat,
    ClampToBorder,
    MirrorClampToEdge,
}

impl Maxwell3dAddressMode {
    pub(crate) const fn to_vk(self) -> vk::SamplerAddressMode {
        match self {
            Self::Repeat => vk::SamplerAddressMode::REPEAT,
            Self::ClampToEdge => vk::SamplerAddressMode::CLAMP_TO_EDGE,
            Self::MirroredRepeat => vk::SamplerAddressMode::MIRRORED_REPEAT,
            Self::ClampToBorder => vk::SamplerAddressMode::CLAMP_TO_BORDER,
            Self::MirrorClampToEdge => vk::SamplerAddressMode::MIRROR_CLAMP_TO_EDGE,
        }
    }
}

/// Standard Vulkan border color for [`Maxwell3dAddressMode::ClampToBorder`].
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Maxwell3dBorderColor {
    #[default]
    FloatTransparentBlack,
    IntTransparentBlack,
    FloatOpaqueBlack,
    IntOpaqueBlack,
    FloatOpaqueWhite,
    IntOpaqueWhite,
}

impl Maxwell3dBorderColor {
    pub(crate) const fn to_vk(self) -> vk::BorderColor {
        match self {
            Self::FloatTransparentBlack => vk::BorderColor::FLOAT_TRANSPARENT_BLACK,
            Self::IntTransparentBlack => vk::BorderColor::INT_TRANSPARENT_BLACK,
            Self::FloatOpaqueBlack => vk::BorderColor::FLOAT_OPAQUE_BLACK,
            Self::IntOpaqueBlack => vk::BorderColor::INT_OPAQUE_BLACK,
            Self::FloatOpaqueWhite => vk::BorderColor::FLOAT_OPAQUE_WHITE,
            Self::IntOpaqueWhite => vk::BorderColor::INT_OPAQUE_WHITE,
        }
    }
}

/// Sampler texel reduction mode (`VkSamplerReductionMode`, Vulkan 1.2 core).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum Maxwell3dSamplerReduction {
    #[default]
    WeightedAverage,
    Min,
    Max,
}

impl Maxwell3dSamplerReduction {
    pub(crate) const fn to_vk(self) -> vk::SamplerReductionMode {
        match self {
            Self::WeightedAverage => vk::SamplerReductionMode::WEIGHTED_AVERAGE,
            Self::Min => vk::SamplerReductionMode::MIN,
            Self::Max => vk::SamplerReductionMode::MAX,
        }
    }
}

/// Full sampler parameters for a combined image sampler bound to descriptor set 0.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct Maxwell3dSamplerConfig {
    pub min_filter: Maxwell3dFilter,
    pub mag_filter: Maxwell3dFilter,
    pub mipmap_mode: Maxwell3dMipmapMode,
    pub address_u: Maxwell3dAddressMode,
    pub address_v: Maxwell3dAddressMode,
    pub address_w: Maxwell3dAddressMode,
    pub mip_lod_bias_bits: u32,
    pub min_lod_bits: u32,
    pub max_lod_bits: u32,
    pub compare_op: Option<CompareOp>,
    pub max_anisotropy_bits: u32,
    pub border_color: Maxwell3dBorderColor,
    pub reduction: Maxwell3dSamplerReduction,
}

impl Maxwell3dSamplerConfig {
    /// The sampler actually applied to a view of `vk_format` and `aspect`. Integer formats and
    /// stencil-aspect depth-stencil views have no filtering: Tegra point-samples them whatever the
    /// TSC says, and Vulkan forbids LINEAR filtering, LINEAR mipmapping, anisotropy, min/max
    /// reduction, and depth compare on them (`VUID-vkCmdDraw-magFilter-04553`).
    #[must_use]
    pub const fn for_view_format_and_aspect(
        mut self,
        vk_format: vk::Format,
        aspect: vk::ImageAspectFlags,
    ) -> Self {
        let is_stencil_only = aspect.as_raw() == vk::ImageAspectFlags::STENCIL.as_raw();
        if is_stencil_only
            || crate::maxwell_3d_sink::is_uint_vk_format(vk_format)
            || crate::maxwell_3d_sink::is_sint_vk_format(vk_format)
        {
            self.min_filter = Maxwell3dFilter::Nearest;
            self.mag_filter = Maxwell3dFilter::Nearest;
            self.mipmap_mode = Maxwell3dMipmapMode::Nearest;
            self.max_anisotropy_bits = 1.0f32.to_bits();
            self.reduction = Maxwell3dSamplerReduction::WeightedAverage;
            if is_stencil_only {
                self.compare_op = None;
            }
        }
        self
    }

    /// Convenience wrapper over [`Self::for_view_format_and_aspect`] for non-stencil views.
    #[must_use]
    pub const fn for_view_format(self, vk_format: vk::Format) -> Self {
        self.for_view_format_and_aspect(vk_format, vk::ImageAspectFlags::COLOR)
    }

    /// Optional `VkSamplerReductionModeCreateInfo` to chain onto `VkSamplerCreateInfo::pNext`.
    /// Omitted when `reduction` is `WeightedAverage` or when depth comparison is active
    /// (`VUID-VkSamplerCreateInfo-pNext-06726` forbids `MIN`/`MAX` with `compareEnable = VK_TRUE`).
    #[must_use]
    pub(crate) fn reduction_mode_create_info(
        self,
    ) -> Option<vk::SamplerReductionModeCreateInfo<'static>> {
        if self.reduction == Maxwell3dSamplerReduction::WeightedAverage || self.compare_op.is_some()
        {
            return None;
        }
        Some(vk::SamplerReductionModeCreateInfo::default().reduction_mode(self.reduction.to_vk()))
    }
}

impl Default for Maxwell3dSamplerConfig {
    fn default() -> Self {
        Self {
            min_filter: Maxwell3dFilter::Nearest,
            mag_filter: Maxwell3dFilter::Nearest,
            mipmap_mode: Maxwell3dMipmapMode::Nearest,
            address_u: Maxwell3dAddressMode::ClampToEdge,
            address_v: Maxwell3dAddressMode::ClampToEdge,
            address_w: Maxwell3dAddressMode::ClampToEdge,
            mip_lod_bias_bits: 0.0_f32.to_bits(),
            min_lod_bits: 0.0_f32.to_bits(),
            max_lod_bits: 1000.0_f32.to_bits(),
            compare_op: None,
            max_anisotropy_bits: 1.0_f32.to_bits(),
            border_color: Maxwell3dBorderColor::FloatTransparentBlack,
            reduction: Maxwell3dSamplerReduction::WeightedAverage,
        }
    }
}

impl Maxwell3dSamplerConfig {
    pub(crate) fn to_vk_create_info(
        self,
        anisotropy_supported: bool,
        max_device_anisotropy: f32,
        max_sampler_lod_bias: f32,
    ) -> vk::SamplerCreateInfo<'static> {
        let req_aniso = f32::from_bits(self.max_anisotropy_bits);
        let enable_aniso = anisotropy_supported && req_aniso > 1.0 && max_device_anisotropy > 1.0;
        let clamped_aniso = if enable_aniso {
            req_aniso.clamp(1.0, max_device_anisotropy)
        } else {
            1.0
        };
        let bias_limit = max_sampler_lod_bias.max(0.0);
        let raw_bias = f32::from_bits(self.mip_lod_bias_bits);
        let clamped_bias = if raw_bias.is_finite() {
            raw_bias.clamp(-bias_limit, bias_limit)
        } else {
            0.0
        };
        let mut info = vk::SamplerCreateInfo::default()
            .mag_filter(self.mag_filter.to_vk())
            .min_filter(self.min_filter.to_vk())
            .mipmap_mode(self.mipmap_mode.to_vk())
            .address_mode_u(self.address_u.to_vk())
            .address_mode_v(self.address_v.to_vk())
            .address_mode_w(self.address_w.to_vk())
            .mip_lod_bias(clamped_bias)
            .anisotropy_enable(enable_aniso)
            .max_anisotropy(clamped_aniso)
            .min_lod(f32::from_bits(self.min_lod_bits))
            .max_lod(f32::from_bits(self.max_lod_bits))
            .border_color(self.border_color.to_vk());
        if let Some(op) = self.compare_op {
            info = info.compare_enable(true).compare_op(op.to_vk());
        }
        info
    }
}

/// One mip-level staging copy region for [`Maxwell3dTextureUpload`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Maxwell3dMipCopyRegion {
    pub mip_level: u32,
    pub width: u32,
    pub height: u32,
    pub depth: u32,
    pub buffer_offset: u64,
    pub buffer_row_length: u32,
    pub buffer_image_height: u32,
}

/// Generalized Maxwell texture upload descriptor (1D/2D/3D/Array/Cube, mipmaps, BC1–BC7, swizzle).
#[derive(Debug, Clone, Copy)]
pub struct Maxwell3dTextureUpload<'a> {
    pub vk_format: vk::Format,
    pub is_bc: bool,
    pub aspect: vk::ImageAspectFlags,
    pub target: viberden_shader::TexTarget,
    pub width: u32,
    pub height: u32,
    pub depth: u32,
    /// Layers of the image, all of which are in `data`.
    pub array_layers: u32,
    /// How many of them the program reads, from the first on.
    pub view_layers: u32,
    pub mip_levels: u32,
    pub swizzle: [vk::ComponentSwizzle; 4],
    pub mip_regions: &'a [Maxwell3dMipCopyRegion],
    pub data: &'a [u8],
    pub sampler: Maxwell3dSamplerConfig,
    /// When `Some((block_w, block_h))`, `data` holds linear deswizzled 16-byte ASTC blocks to be
    /// transcoded to `vk_format` (`BC3_UNORM_BLOCK` / `BC3_SRGB_BLOCK`) via Vulkan compute.
    pub astc_gpu_block_dims: Option<(u32, u32)>,
    /// True for `TextureType::Texture1DBuffer` (`TicHeaderVersion::OneDBuffer`), bound as
    /// `VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER` via `VkBufferView`.
    pub is_texel_buffer: bool,
    /// Where the texels of a buffer texture are when the GPU wrote them. `data` is empty then.
    pub(crate) texel_window: Option<TexelWindow>,
}

/// Borrowed 2D RGBA/BGRA texture upload descriptor for [`crate::Maxwell3dVkSession::upload_texture_2d`].
#[derive(Debug, Clone, Copy)]
pub struct Maxwell3dTexture2dUpload<'a> {
    pub width: u32,
    pub height: u32,
    pub format: PixelFormat,
    pub pixels: &'a [u8],
    pub sampler: Maxwell3dSamplerConfig,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct Tex2dBindingSpec {
    pub(crate) stage: ShaderStage,
    pub(crate) slot: u32,
    pub(crate) descriptor_binding: u32,
    pub(crate) stage_flags: vk::ShaderStageFlags,
    pub(crate) is_texel_buffer: bool,
}

/// Validates and merges per-stage 2D combined image sampler bindings across VS and FS into set 0 specs.
#[cfg(test)]
pub(crate) fn merge_tex2d_bindings(
    vs_tex: &[Texture2dBinding],
    fs_tex: &[Texture2dBinding],
    max_per_stage_textures: u32,
) -> Res<Vec<Tex2dBindingSpec>> {
    merge_tex2d_bindings_stages(
        &[
            (ShaderStage::Vertex, vk::ShaderStageFlags::VERTEX, vs_tex, 0),
            (
                ShaderStage::Fragment,
                vk::ShaderStageFlags::FRAGMENT,
                fs_tex,
                0,
            ),
        ],
        max_per_stage_textures,
    )
}

pub(crate) fn merge_tex2d_bindings_stages(
    stage_lists: &[(ShaderStage, vk::ShaderStageFlags, &[Texture2dBinding], u128)],
    max_per_stage_textures: u32,
) -> Res<Vec<Tex2dBindingSpec>> {
    let mut merged: BTreeMap<u32, Tex2dBindingSpec> = BTreeMap::new();
    for &(stage, stage_flags, texs, sampled_buf_mask) in stage_lists {
        let count = u32::try_from(texs.len())
            .map_err(|_| E::RecorderStateViolation("texture_2d_exceeds_device_limit"))?;
        if count > max_per_stage_textures {
            return Err(E::RecorderStateViolation("texture_2d_exceeds_device_limit"));
        }
        let base = texture_2d_descriptor_binding(stage, 0);
        for t in texs {
            let slot = t
                .binding
                .checked_sub(base)
                .ok_or(E::RecorderStateViolation("texture_2d_binding_below_base"))?;
            if slot >= MAX_TEXTURE_2D_SLOTS {
                return Err(E::RecorderStateViolation("texture_2d_slot_out_of_range"));
            }
            let is_texel_buffer = t.target == viberden_shader::TexTarget::Color1D
                && slot < 128
                && ((sampled_buf_mask >> slot) & 1) != 0;
            let spec = Tex2dBindingSpec {
                stage,
                slot,
                descriptor_binding: t.binding,
                stage_flags,
                is_texel_buffer,
            };
            if merged.insert(t.binding, spec).is_some() {
                return Err(E::RecorderStateViolation(
                    "texture_2d_descriptor_binding_collision",
                ));
            }
        }
    }
    Ok(merged.into_values().collect())
}

/// Validates guest 2D texture stage (`Vertex`/`Fragment`), slot, format, dimensions against
/// `max_dim`, and tight RGBA8 buffer length.
pub(crate) fn validate_texture_2d_upload(
    stage: ShaderStage,
    slot: u32,
    upload: &Maxwell3dTexture2dUpload<'_>,
    max_dim: u32,
) -> Res<(vk::Format, u64)> {
    if !matches!(
        stage,
        ShaderStage::Vertex
            | ShaderStage::TessControl
            | ShaderStage::TessEval
            | ShaderStage::Geometry
            | ShaderStage::Task
            | ShaderStage::Mesh
            | ShaderStage::Fragment
    ) {
        return Err(E::RecorderStateViolation("unsupported_texture_2d_stage"));
    }
    if slot >= MAX_TEXTURE_2D_SLOTS {
        return Err(E::RecorderStateViolation("texture_2d_slot_out_of_range"));
    }
    let vk_format = map_target_format(upload.format)?;
    if upload.width == 0 || upload.height == 0 || upload.width > max_dim || upload.height > max_dim
    {
        return Err(E::RecorderStateViolation("texture_2d_invalid_dimensions"));
    }
    let expected_u64 = u64::from(upload.width)
        .checked_mul(u64::from(upload.height))
        .and_then(|px| px.checked_mul(4))
        .ok_or(E::RecorderStateViolation("texture_2d_size_overflow"))?;
    let actual_u64 = u64::try_from(upload.pixels.len())
        .map_err(|_| E::RecorderStateViolation("texture_2d_size_overflow"))?;
    if actual_u64 != expected_u64 {
        return Err(E::RecorderStateViolation("texture_2d_pixel_size_mismatch"));
    }
    Ok((vk_format, expected_u64))
}

/// Validates a depth clear value satisfies `0.0..=1.0` (`VUID-VkClearDepthStencilValue-depth-00022`).
pub(crate) fn validate_clear_depth(depth: f32) -> Res<f32> {
    if !depth.is_finite() || !(0.0..=1.0).contains(&depth) {
        return Err(E::RecorderStateViolation("invalid_clear_depth"));
    }
    Ok(depth)
}

/// Host Vulkan depth-stencil attachment format for [`crate::Maxwell3dVkSession`].
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, Hash)]
pub enum MaxwellDepthFormat {
    /// `VK_FORMAT_D32_SFLOAT_S8_UINT` (used for `Z32_FLOAT`, `Z32_FLOAT_X24S8_UINT`, `S8_UINT`, or no ZETA).
    #[default]
    D32SfloatS8Uint,
    /// `VK_FORMAT_D24_UNORM_S8_UINT` (native 24-bit UNORM depth for `Z24_UNORM_S8_UINT` / `S8Z24_UNORM`).
    D24UnormS8Uint,
}

impl MaxwellDepthFormat {
    /// Returns the corresponding Vulkan 1.3 `VkFormat`.
    #[must_use]
    pub const fn to_vk(self) -> vk::Format {
        match self {
            Self::D32SfloatS8Uint => vk::Format::D32_SFLOAT_S8_UINT,
            Self::D24UnormS8Uint => vk::Format::D24_UNORM_S8_UINT,
        }
    }

    pub(crate) const fn unsupported_feature_tag(self) -> &'static str {
        match self {
            Self::D32SfloatS8Uint => "maxwell3d_depth_d32_format_unsupported",
            Self::D24UnormS8Uint => "maxwell3d_depth_d24_format_unsupported",
        }
    }
}

const Z24_MAX_U32: u32 = 0x00FF_FFFF;
const Z24_MAX_F32: f32 = 16_777_215.0;
const POW2_NEG24: f32 = f32::from_bits(0x3380_0000); // 2^-24 exact
const F32_ABS_MASK: u32 = 0x7FFF_FFFF;
const F32_INF_EXP_BITS: u32 = 0x7F80_0000;

/// Maps a 24-bit UNORM depth word (`0..=0x00FF_FFFF`, top byte masked) strictly monotonically into
/// IEEE-754 `f32` in `[0.0, 1.0]` using exact `2^-24` scaling (`t = n * 2^-24; t2 = t * 2^-24; t + t2`)
/// matching the SPIR-V UNORM24 `FragDepth` quantization formula.
#[must_use]
#[expect(
    clippy::cast_precision_loss,
    reason = "24-bit integer fits exactly in IEEE-754 f32 significand"
)]
pub(crate) fn z24_to_f32(word: u32) -> f32 {
    let n_f = (word & Z24_MAX_U32) as f32;
    let t = n_f * POW2_NEG24;
    let t2 = t * POW2_NEG24;
    t + t2
}

/// Quantizes an `f32` depth value into a 24-bit UNORM integer (`0..=0x00FF_FFFF`), sanitizing
/// non-finites (`NaN`, `+/-Inf`) to `0` and using ties-to-even rounding matching SPIR-V `RoundEven`.
#[must_use]
#[expect(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    reason = "non-finite inputs map to 0.0 and finite inputs are clamped to [0.0, 1.0] before multiplying by 16777215.0"
)]
pub(crate) fn f32_to_z24(depth: f32) -> u32 {
    let abs_bits = depth.to_bits() & F32_ABS_MASK;
    let finite = if abs_bits >= F32_INF_EXP_BITS {
        0.0
    } else {
        depth
    };
    let clamped = finite.clamp(0.0, 1.0);
    ((clamped * Z24_MAX_F32).round_ties_even() as u32).min(Z24_MAX_U32)
}

/// Resolves the physical host Vulkan depth-stencil `VkFormat` for `requested` and reports whether
/// `D24UnormS8Uint` is emulated via `VK_FORMAT_D32_SFLOAT_S8_UINT`.
pub(crate) fn resolve_host_depth_vk_format(
    requested: MaxwellDepthFormat,
    d24_supported: bool,
    d32_supported: bool,
) -> Res<(vk::Format, bool)> {
    match requested {
        MaxwellDepthFormat::D32SfloatS8Uint => {
            if d32_supported {
                Ok((vk::Format::D32_SFLOAT_S8_UINT, false))
            } else {
                Err(E::UnsupportedDeviceFeature(
                    requested.unsupported_feature_tag(),
                ))
            }
        }
        MaxwellDepthFormat::D24UnormS8Uint => {
            if d24_supported {
                Ok((vk::Format::D24_UNORM_S8_UINT, false))
            } else if d32_supported {
                Ok((vk::Format::D32_SFLOAT_S8_UINT, true))
            } else {
                Err(E::UnsupportedDeviceFeature(
                    requested.unsupported_feature_tag(),
                ))
            }
        }
    }
}

/// Supported MSAA sample counts for Maxwell 3D render targets (`1x`, `2x`, `4x`, `8x`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum Maxwell3dSampleCount {
    /// Single-sample (`1x`, no MSAA).
    #[default]
    S1,
    /// `2x` MSAA (`2x1` sample grid on Maxwell).
    S2,
    /// `4x` MSAA (`2x2` sample grid on Maxwell).
    S4,
    /// `8x` MSAA (`4x2` sample grid on Maxwell).
    S8,
}

impl Maxwell3dSampleCount {
    /// Converts to `VkSampleCountFlagBits`.
    #[must_use]
    pub const fn to_vk(self) -> vk::SampleCountFlags {
        match self {
            Self::S1 => vk::SampleCountFlags::TYPE_1,
            Self::S2 => vk::SampleCountFlags::TYPE_2,
            Self::S4 => vk::SampleCountFlags::TYPE_4,
            Self::S8 => vk::SampleCountFlags::TYPE_8,
        }
    }

    /// Numeric sample count (`1`, `2`, `4`, or `8`).
    #[must_use]
    pub const fn count(self) -> u32 {
        match self {
            Self::S1 => 1,
            Self::S2 => 2,
            Self::S4 => 4,
            Self::S8 => 8,
        }
    }

    /// Maxwell MSAA `(width_scale, height_scale)` surface multipliers.
    #[must_use]
    pub const fn scale_factors(self) -> (u32, u32) {
        match self {
            Self::S1 => (1, 1),
            Self::S2 => (2, 1),
            Self::S4 => (2, 2),
            Self::S8 => (4, 2),
        }
    }

    /// Returns `true` for multisampled targets (`2x`, `4x`, `8x`).
    #[must_use]
    pub const fn is_multisampled(self) -> bool {
        !matches!(self, Self::S1)
    }
}

/// Verifies per-format MSAA sample-count support (`VUID-VkImageCreateInfo-samples-02258`).
pub(crate) fn verify_msaa_image_format_sample_count(
    ctx: &VkHeadlessContext,
    vk_format: vk::Format,
    usage: vk::ImageUsageFlags,
    sample_count: Maxwell3dSampleCount,
) -> Res<()> {
    if !sample_count.is_multisampled() {
        return Ok(());
    }
    let (h, _) = dev_handles(ctx)?;
    // SAFETY: `h.instance` and `h.physical_device` are live Vulkan handles.
    let props = unsafe {
        h.instance.get_physical_device_image_format_properties(
            h.physical_device,
            vk_format,
            vk::ImageType::TYPE_2D,
            vk::ImageTiling::OPTIMAL,
            usage,
            vk::ImageCreateFlags::empty(),
        )
    }
    .map_err(|_| E::UnsupportedPacket("unsupported_maxwell_msaa_sample_count"))?;
    if !props.sample_counts.contains(sample_count.to_vk()) {
        return Err(E::UnsupportedPacket(
            "unsupported_maxwell_msaa_sample_count",
        ));
    }
    Ok(())
}

/// Offscreen depth/stencil attachment owned by [`crate::Maxwell3dVkSession`].
pub(crate) struct MaxwellDepthTarget {
    pub(crate) image: vk::Image,
    pub(crate) memory: vk::DeviceMemory,
    pub(crate) view: vk::ImageView,
    pub(crate) width: u32,
    pub(crate) height: u32,
    pub(crate) format: MaxwellDepthFormat,
    pub(crate) vk_format: vk::Format,
    pub(crate) emulated_d24_via_d32: bool,
    pub(crate) layout: Lay,
    pub(crate) initialized: bool,
    pub(crate) stencil_initialized: bool,
}

impl MaxwellDepthTarget {
    pub(crate) fn create(
        ctx: &VkHeadlessContext,
        width: u32,
        height: u32,
        format: MaxwellDepthFormat,
        sample_count: Maxwell3dSampleCount,
    ) -> Res<Self> {
        let (vk_format, emulated_d24_via_d32) = resolve_host_depth_vk_format(
            format,
            ctx.d24_unorm_s8_supported(),
            ctx.d32_sfloat_s8_supported(),
        )?;
        let usage = vk::ImageUsageFlags::DEPTH_STENCIL_ATTACHMENT
            .bitor(vk::ImageUsageFlags::TRANSFER_SRC)
            .bitor(vk::ImageUsageFlags::TRANSFER_DST);
        verify_msaa_image_format_sample_count(ctx, vk_format, usage, sample_count)?;
        let (image, memory) = create_2d_array_image_mutable_with_formats(
            ctx,
            width,
            height,
            1,
            vk_format,
            &[],
            sample_count.to_vk(),
            usage,
        )?;
        let (_, dev) = dev_handles(ctx)?;
        let view_info = vk::ImageViewCreateInfo::default()
            .image(image)
            .view_type(vk::ImageViewType::TYPE_2D)
            .format(vk_format)
            .subresource_range(DEPTH_STENCIL_RANGE);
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
        Ok(Self {
            image,
            memory,
            view,
            width,
            height,
            format,
            vk_format,
            emulated_d24_via_d32,
            layout: Lay::UNDEFINED,
            initialized: false,
            stencil_initialized: false,
        })
    }

    pub(crate) fn destroy(self, dev: &ash::Device) {
        // SAFETY: Caller ensures GPU work referencing `self.view` has completed.
        unsafe { dev.destroy_image_view(self.view, None) };
        // SAFETY: `self.view` is destroyed and no GPU work references `self.image`.
        unsafe { dev.destroy_image(self.image, None) };
        // SAFETY: `self.image` is destroyed and `self.memory` belongs to `dev`.
        unsafe { dev.free_memory(self.memory, None) };
    }
}

/// Returns `(src_stage, src_access)` for transitioning a depth image out of `old_layout`.
pub(crate) fn depth_barrier_src_sync(old_layout: Lay) -> (Stg, Acc) {
    let depth_stages = Stg::EARLY_FRAGMENT_TESTS.bitor(Stg::LATE_FRAGMENT_TESTS);
    match old_layout {
        Lay::UNDEFINED => (Stg::TOP_OF_PIPE, Acc::empty()),
        Lay::DEPTH_STENCIL_ATTACHMENT_OPTIMAL => {
            (depth_stages, Acc::DEPTH_STENCIL_ATTACHMENT_WRITE)
        }
        Lay::TRANSFER_DST_OPTIMAL => (Stg::TRANSFER, Acc::TRANSFER_WRITE),
        Lay::TRANSFER_SRC_OPTIMAL => (Stg::TRANSFER, Acc::TRANSFER_READ),
        _ => (Stg::ALL_COMMANDS, Acc::MEMORY_READ.bitor(Acc::MEMORY_WRITE)),
    }
}

/// Returns `(dst_stage, dst_access)` for transitioning a depth image into `new_layout`.
pub(crate) fn depth_barrier_dst_sync(new_layout: Lay) -> Res<(Stg, Acc)> {
    let depth_stages = Stg::EARLY_FRAGMENT_TESTS.bitor(Stg::LATE_FRAGMENT_TESTS);
    let depth_rw = Acc::DEPTH_STENCIL_ATTACHMENT_READ.bitor(Acc::DEPTH_STENCIL_ATTACHMENT_WRITE);
    match new_layout {
        Lay::DEPTH_STENCIL_ATTACHMENT_OPTIMAL => Ok((depth_stages, depth_rw)),
        Lay::TRANSFER_DST_OPTIMAL => Ok((Stg::TRANSFER, Acc::TRANSFER_WRITE)),
        Lay::TRANSFER_SRC_OPTIMAL => Ok((Stg::TRANSFER, Acc::TRANSFER_READ)),
        _ => Err(E::RecorderStateViolation(
            "unsupported_depth_layout_transition",
        )),
    }
}

/// Returns `(load_op, store_op)` for the offscreen D32 depth attachment during a draw pass.
pub(crate) const fn depth_attachment_ops(
    depth_initialized: bool,
) -> (vk::AttachmentLoadOp, vk::AttachmentStoreOp) {
    if depth_initialized {
        (vk::AttachmentLoadOp::LOAD, vk::AttachmentStoreOp::STORE)
    } else {
        (
            vk::AttachmentLoadOp::DONT_CARE,
            vk::AttachmentStoreOp::DONT_CARE,
        )
    }
}

/// Transitions a depth image from `old_layout` to `new_layout`.
pub(crate) fn cmd_depth_barrier(
    dev: &ash::Device,
    cb: vk::CommandBuffer,
    image: vk::Image,
    old_layout: Lay,
    new_layout: Lay,
) -> Res<()> {
    let (src_stage, src_access) = depth_barrier_src_sync(old_layout);
    let (dst_stage, dst_access) = depth_barrier_dst_sync(new_layout)?;
    let bar = [vk::ImageMemoryBarrier::default()
        .src_access_mask(src_access)
        .dst_access_mask(dst_access)
        .old_layout(old_layout)
        .new_layout(new_layout)
        .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
        .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
        .image(image)
        .subresource_range(DEPTH_STENCIL_RANGE)];
    // SAFETY: `cb` is recording outside a render pass and `image` belongs to `dev`.
    unsafe {
        dev.cmd_pipeline_barrier(
            cb,
            src_stage,
            dst_stage,
            vk::DependencyFlags::empty(),
            &[],
            &[],
            &bar,
        );
    }
    Ok(())
}

/// Transitions a depth image to `DEPTH_STENCIL_ATTACHMENT_OPTIMAL`.
pub(crate) fn cmd_depth_barrier_to_attachment(
    dev: &ash::Device,
    cb: vk::CommandBuffer,
    image: vk::Image,
    old_layout: Lay,
) {
    let _ = cmd_depth_barrier(
        dev,
        cb,
        image,
        old_layout,
        Lay::DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
    );
}

/// Lets the shaders, those of compute too, read an image that a copy has just filled.
pub(crate) fn cmd_tex_to_shader_read_range(
    dev: &ash::Device,
    cb: vk::CommandBuffer,
    image: vk::Image,
    range: vk::ImageSubresourceRange,
) {
    cmd_image_barrier_range(
        dev,
        cb,
        image,
        range,
        Lay::TRANSFER_DST_OPTIMAL,
        Lay::SHADER_READ_ONLY_OPTIMAL,
    );
}

/// Transitions a sampled 2D color texture from `TRANSFER_DST_OPTIMAL` to `SHADER_READ_ONLY_OPTIMAL`.
pub(crate) fn cmd_tex2d_barrier_transfer_to_shader_read(
    dev: &ash::Device,
    cb: vk::CommandBuffer,
    image: vk::Image,
) {
    cmd_tex_to_shader_read_range(dev, cb, image, COLOR_RANGE);
}

pub(crate) fn image_barrier_range_sync(old_layout: Lay, new_layout: Lay) -> (Stg, Acc, Stg, Acc) {
    let (src_stage, src_access) = match old_layout {
        Lay::UNDEFINED => (Stg::TOP_OF_PIPE, Acc::empty()),
        Lay::TRANSFER_DST_OPTIMAL => (Stg::TRANSFER, Acc::TRANSFER_WRITE),
        _ => (Stg::ALL_COMMANDS, Acc::MEMORY_READ.bitor(Acc::MEMORY_WRITE)),
    };
    let (dst_stage, dst_access) = match new_layout {
        Lay::TRANSFER_DST_OPTIMAL => (Stg::TRANSFER, Acc::TRANSFER_WRITE),
        Lay::SHADER_READ_ONLY_OPTIMAL => (
            Stg::ALL_GRAPHICS.bitor(Stg::COMPUTE_SHADER),
            Acc::SHADER_READ,
        ),
        _ => (Stg::ALL_COMMANDS, Acc::MEMORY_READ.bitor(Acc::MEMORY_WRITE)),
    };
    (src_stage, src_access, dst_stage, dst_access)
}

pub(crate) fn cmd_image_barrier_range(
    dev: &ash::Device,
    cb: vk::CommandBuffer,
    image: vk::Image,
    range: vk::ImageSubresourceRange,
    old_layout: Lay,
    new_layout: Lay,
) {
    let mut barriers = ImageBarriers::default();
    barriers.push(image, range, old_layout, new_layout);
    barriers.record(dev, cb);
}

/// Layout changes of several images that the card makes in one stop.
#[derive(Default)]
pub(crate) struct ImageBarriers {
    from: Stg,
    to: Stg,
    images: Vec<vk::ImageMemoryBarrier<'static>>,
}

impl ImageBarriers {
    pub(crate) fn push(
        &mut self,
        image: vk::Image,
        range: vk::ImageSubresourceRange,
        old_layout: Lay,
        new_layout: Lay,
    ) {
        let (src_stage, src_access, dst_stage, dst_access) =
            image_barrier_range_sync(old_layout, new_layout);
        self.from |= src_stage;
        self.to |= dst_stage;
        self.images.push(
            vk::ImageMemoryBarrier::default()
                .src_access_mask(src_access)
                .dst_access_mask(dst_access)
                .old_layout(old_layout)
                .new_layout(new_layout)
                .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                .image(image)
                .subresource_range(range),
        );
    }

    pub(crate) fn record(&self, dev: &ash::Device, cb: vk::CommandBuffer) {
        if self.images.is_empty() {
            return;
        }
        // SAFETY: `cb` is recording outside a render pass and the images belong to `dev`.
        unsafe {
            dev.cmd_pipeline_barrier(
                cb,
                self.from,
                self.to,
                vk::DependencyFlags::empty(),
                &[],
                &[],
                &self.images,
            );
        }
    }
}

/// What an image is made as. A texture and an array of it are views of the same image.
pub(crate) const fn image_kind_tag(target: viberden_shader::TexTarget) -> u8 {
    use viberden_shader::TexTarget;
    match target {
        TexTarget::Color1D | TexTarget::ColorArray1D => 0,
        TexTarget::Color2D | TexTarget::ColorArray2D => 2,
        TexTarget::Color3D => 4,
        TexTarget::ColorCube | TexTarget::ColorArrayCube => 5,
        TexTarget::Color2DMs | TexTarget::ColorArray2DMs => 7,
    }
}

pub(crate) const fn tex_target_to_vk_types(
    target: viberden_shader::TexTarget,
) -> (vk::ImageType, vk::ImageViewType, vk::ImageCreateFlags) {
    use viberden_shader::TexTarget;
    match target {
        TexTarget::Color1D => (
            vk::ImageType::TYPE_1D,
            vk::ImageViewType::TYPE_1D,
            vk::ImageCreateFlags::empty(),
        ),
        TexTarget::ColorArray1D => (
            vk::ImageType::TYPE_1D,
            vk::ImageViewType::TYPE_1D_ARRAY,
            vk::ImageCreateFlags::empty(),
        ),
        TexTarget::Color2D | TexTarget::Color2DMs => (
            vk::ImageType::TYPE_2D,
            vk::ImageViewType::TYPE_2D,
            vk::ImageCreateFlags::empty(),
        ),
        TexTarget::ColorArray2D | TexTarget::ColorArray2DMs => (
            vk::ImageType::TYPE_2D,
            vk::ImageViewType::TYPE_2D_ARRAY,
            vk::ImageCreateFlags::empty(),
        ),
        TexTarget::Color3D => (
            vk::ImageType::TYPE_3D,
            vk::ImageViewType::TYPE_3D,
            vk::ImageCreateFlags::empty(),
        ),
        TexTarget::ColorCube => (
            vk::ImageType::TYPE_2D,
            vk::ImageViewType::CUBE,
            vk::ImageCreateFlags::CUBE_COMPATIBLE,
        ),
        TexTarget::ColorArrayCube => (
            vk::ImageType::TYPE_2D,
            vk::ImageViewType::CUBE_ARRAY,
            vk::ImageCreateFlags::CUBE_COMPATIBLE,
        ),
    }
}

/// Surface-identity key for the resident RO texture LRU cache (`Lote 3B`, `#370 O3`).
///
/// Swizzle and sampler are intentionally excluded so `VkImageView` and `VkSampler` can be
/// varied independently while reusing the underlying `VkImage`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub(crate) struct ResidentTextureKey {
    pub(crate) address: u64,
    pub(crate) width: u32,
    pub(crate) height: u32,
    pub(crate) depth: u32,
    pub(crate) mip_levels: u32,
    pub(crate) array_layers: u32,
    pub(crate) sample_count: u32,
    pub(crate) format: u32,
    pub(crate) layout: u8,
    pub(crate) content_id: u64,
}

impl ResidentTextureKey {
    #[inline]
    #[expect(
        clippy::too_many_arguments,
        reason = "zero-copy field constructor avoids building a temporary Maxwell3dTextureUpload"
    )]
    pub(crate) fn from_fields(
        address: u64,
        sample_count: u32,
        content_id: u64,
        width: u32,
        height: u32,
        depth: u32,
        mip_levels: u32,
        array_layers: u32,
        vk_format: vk::Format,
        target: viberden_shader::TexTarget,
    ) -> Self {
        Self {
            address,
            width,
            height,
            depth,
            mip_levels,
            array_layers,
            sample_count,
            format: u32::from_ne_bytes(vk_format.as_raw().to_ne_bytes()),
            layout: image_kind_tag(target),
            content_id,
        }
    }

    pub(crate) fn from_upload(
        address: u64,
        sample_count: u32,
        content_id: u64,
        upload: &Maxwell3dTextureUpload<'_>,
    ) -> Self {
        Self::from_fields(
            address,
            sample_count,
            content_id,
            upload.width,
            upload.height,
            upload.depth,
            upload.mip_levels,
            upload.array_layers,
            upload.vk_format,
            upload.target,
        )
    }
}

/// Key for caching `VkImageView`s (including swizzle) per resident `VkImage`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub(crate) struct ResidentImageViewKey {
    pub(crate) view_type: vk::ImageViewType,
    pub(crate) vk_format: vk::Format,
    pub(crate) aspect: vk::ImageAspectFlags,
    pub(crate) mip_levels: u32,
    pub(crate) array_layers: u32,
    pub(crate) swizzle: [vk::ComponentSwizzle; 4],
}

/// Cache tag validating that a bound resident texture slot still matches the incoming draw binding
/// without re-validating upload metadata, probing sampler/texture maps, or hashing views.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct BoundTexFastHit {
    pub(crate) res_key: ResidentTextureKey,
    pub(crate) view_key: ResidentImageViewKey,
    pub(crate) sampler: Maxwell3dSamplerConfig,
    pub(crate) evict_gen: u64,
}

/// Non-owning descriptor binding handles for a bound `(stage, slot)` texture.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct BoundTextureSlot {
    pub(crate) image: vk::Image,
    pub(crate) view: vk::ImageView,
    pub(crate) buffer_view: vk::BufferView,
    pub(crate) sampler: vk::Sampler,
    pub(crate) layout: vk::ImageLayout,
    pub(crate) fast_hit: Option<BoundTexFastHit>,
}

/// Resident GPU texture image + pooled device memory + per-swizzle cached `VkImageView`s (`Lote 3B`).
pub(crate) struct ResidentTextureImage {
    pub(crate) image: vk::Image,
    alloc: crate::resources::VkMemAlloc,
    pub(crate) byte_size: usize,
    primary_view: Option<(ResidentImageViewKey, vk::ImageView)>,
    pub(crate) views: FxHashMap<ResidentImageViewKey, vk::ImageView>,
}

impl ResidentTextureImage {
    /// Iterates over every raw `VkImageView` handle currently owned by this texture image.
    pub(crate) fn all_view_raws(&self) -> impl Iterator<Item = u64> + '_ {
        self.primary_view
            .iter()
            .map(|&(_, v)| vk::Handle::as_raw(v))
            .chain(self.views.values().map(|&v| vk::Handle::as_raw(v)))
    }

    pub(crate) fn create_general(
        ctx: &VkHeadlessContext,
        upload: &Maxwell3dTextureUpload<'_>,
    ) -> Res<Self> {
        let (image_type, _view_type, flags) = tex_target_to_vk_types(upload.target);
        let (h, dev) = dev_handles(ctx)?;
        let usage = vk::ImageUsageFlags::TRANSFER_DST.bitor(vk::ImageUsageFlags::SAMPLED);
        let img_info = vk::ImageCreateInfo::default()
            .flags(flags)
            .image_type(image_type)
            .format(upload.vk_format)
            .extent(vk::Extent3D {
                width: upload.width,
                height: upload.height,
                depth: upload.depth,
            })
            .mip_levels(upload.mip_levels)
            .array_layers(upload.array_layers)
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
        let alloc = match crate::resources::alloc_pooled_mem(
            h,
            dev,
            reqs,
            vk::MemoryPropertyFlags::DEVICE_LOCAL,
            vk::MemoryPropertyFlags::DEVICE_LOCAL,
            true,
            true,
            false,
        ) {
            Ok(a) => a,
            Err(e) => {
                // SAFETY: Allocation failed; `image` is unreferenced.
                unsafe { dev.destroy_image(image, None) };
                return Err(e);
            }
        };
        // SAFETY: `image` and `alloc.memory` at `alloc.offset` satisfy `reqs` on `dev`.
        if let Err(e) = unsafe { dev.bind_image_memory(image, alloc.memory, alloc.offset) } {
            // SAFETY: Bind failed; destroy `image` then return `alloc`.
            unsafe { dev.destroy_image(image, None) };
            crate::resources::free_mem_alloc(h, dev, alloc);
            return Err(vk_err("vkBindImageMemory", e));
        }
        let byte_size = usize::try_from(reqs.size).unwrap_or(upload.data.len());
        Ok(Self {
            image,
            alloc,
            byte_size,
            primary_view: None,
            views: FxHashMap::default(),
        })
    }

    pub(crate) fn create_2d(
        ctx: &VkHeadlessContext,
        width: u32,
        height: u32,
        vk_format: vk::Format,
        data_len: usize,
    ) -> Res<Self> {
        let (h, dev) = dev_handles(ctx)?;
        let usage = vk::ImageUsageFlags::TRANSFER_DST.bitor(vk::ImageUsageFlags::SAMPLED);
        let img_info = vk::ImageCreateInfo::default()
            .image_type(vk::ImageType::TYPE_2D)
            .format(vk_format)
            .extent(vk::Extent3D {
                width,
                height,
                depth: 1,
            })
            .mip_levels(1)
            .array_layers(1)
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
        let alloc = match crate::resources::alloc_pooled_mem(
            h,
            dev,
            reqs,
            vk::MemoryPropertyFlags::DEVICE_LOCAL,
            vk::MemoryPropertyFlags::DEVICE_LOCAL,
            true,
            true,
            false,
        ) {
            Ok(a) => a,
            Err(e) => {
                // SAFETY: Allocation failed; `image` is unreferenced.
                unsafe { dev.destroy_image(image, None) };
                return Err(e);
            }
        };
        // SAFETY: `image` and `alloc.memory` at `alloc.offset` satisfy `reqs` on `dev`.
        if let Err(e) = unsafe { dev.bind_image_memory(image, alloc.memory, alloc.offset) } {
            // SAFETY: Bind failed; destroy `image` then return `alloc`.
            unsafe { dev.destroy_image(image, None) };
            crate::resources::free_mem_alloc(h, dev, alloc);
            return Err(vk_err("vkBindImageMemory", e));
        }
        let byte_size = usize::try_from(reqs.size).unwrap_or(data_len);
        Ok(Self {
            image,
            alloc,
            byte_size,
            primary_view: None,
            views: FxHashMap::default(),
        })
    }

    pub(crate) fn get_or_create_view(
        &mut self,
        dev: &ash::Device,
        key: ResidentImageViewKey,
    ) -> Res<vk::ImageView> {
        if let Some((prim_key, prim_view)) = self.primary_view
            && prim_key == key
        {
            return Ok(prim_view);
        }
        if let Some(&view) = self.views.get(&key) {
            return Ok(view);
        }
        let range = vk::ImageSubresourceRange {
            aspect_mask: key.aspect,
            base_mip_level: 0,
            level_count: key.mip_levels,
            base_array_layer: 0,
            layer_count: key.array_layers,
        };
        let components = vk::ComponentMapping {
            r: key.swizzle[0],
            g: key.swizzle[1],
            b: key.swizzle[2],
            a: key.swizzle[3],
        };
        let view_info = vk::ImageViewCreateInfo::default()
            .image(self.image)
            .view_type(key.view_type)
            .format(key.vk_format)
            .components(components)
            .subresource_range(range);
        // SAFETY: `self.image` is bound to valid device memory on `dev`.
        let view = unsafe { dev.create_image_view(&view_info, None) }
            .map_err(|e| vk_err("vkCreateImageView", e))?;
        if self.primary_view.is_none() {
            self.primary_view = Some((key, view));
        }
        self.views.insert(key, view);
        Ok(view)
    }

    pub(crate) fn destroy_raw(
        self,
        dev: &ash::Device,
        pool: &std::sync::Mutex<crate::resources::VkMemoryPool>,
    ) {
        for (_, view) in self.views {
            // SAFETY: Caller ensures GPU work referencing `view` has completed.
            unsafe { dev.destroy_image_view(view, None) };
        }
        // SAFETY: All views are destroyed and no GPU work references `self.image`.
        unsafe { dev.destroy_image(self.image, None) };
        crate::resources::free_mem_alloc_raw(dev, pool, self.alloc);
    }

    pub(crate) fn destroy(self, ctx: &VkHeadlessContext) {
        if let Ok((h, dev)) = dev_handles(ctx) {
            self.destroy_raw(dev, &h.memory_pool);
        }
    }
}

#[cfg(test)]
mod tests {
    use ash::vk;
    use viberden_gpu_core::PixelFormat;
    use viberden_shader::{
        ShaderIsa, ShaderStage, Texture2dBinding, texture_2d_descriptor_binding,
    };

    use super::{
        BlendFactor, BlendOp, BlendState, CompareOp, DepthState, MAX_TEXTURE_2D_SLOTS,
        Maxwell3dAddressMode, Maxwell3dFilter, Maxwell3dSamplerConfig, Maxwell3dTexture2dUpload,
        Tex2dBindingSpec, color_write_mask_to_vk, depth_attachment_ops, depth_barrier_dst_sync,
        depth_barrier_src_sync, merge_tex2d_bindings, validate_clear_depth,
        validate_texture_2d_upload,
    };
    use crate::VkBackendError;

    #[test]
    fn integer_views_get_point_sampling_and_float_views_keep_the_tsc_filter() {
        let linear = Maxwell3dSamplerConfig {
            min_filter: Maxwell3dFilter::Linear,
            mag_filter: Maxwell3dFilter::Linear,
            mipmap_mode: super::Maxwell3dMipmapMode::Linear,
            max_anisotropy_bits: 8.0f32.to_bits(),
            ..Maxwell3dSamplerConfig::default()
        };
        let int_view = linear.for_view_format(vk::Format::R32_UINT);
        assert_eq!(int_view.min_filter, Maxwell3dFilter::Nearest);
        assert_eq!(int_view.mag_filter, Maxwell3dFilter::Nearest);
        assert_eq!(int_view.mipmap_mode, super::Maxwell3dMipmapMode::Nearest);
        assert_eq!(f32::from_bits(int_view.max_anisotropy_bits), 1.0);
        assert_eq!(
            linear
                .for_view_format(vk::Format::R16G16B16A16_SINT)
                .mag_filter,
            Maxwell3dFilter::Nearest
        );
        assert_eq!(linear.for_view_format(vk::Format::R8G8B8A8_UNORM), linear);
    }

    #[test]
    fn compare_op_and_blend_enum_vk_mappings_cover_all_variants() {
        assert_eq!(CompareOp::Never.to_vk(), vk::CompareOp::NEVER);
        assert_eq!(CompareOp::Less.to_vk(), vk::CompareOp::LESS);
        assert_eq!(CompareOp::Equal.to_vk(), vk::CompareOp::EQUAL);
        assert_eq!(CompareOp::LessOrEqual.to_vk(), vk::CompareOp::LESS_OR_EQUAL);
        assert_eq!(CompareOp::Greater.to_vk(), vk::CompareOp::GREATER);
        assert_eq!(CompareOp::NotEqual.to_vk(), vk::CompareOp::NOT_EQUAL);
        assert_eq!(
            CompareOp::GreaterOrEqual.to_vk(),
            vk::CompareOp::GREATER_OR_EQUAL
        );
        assert_eq!(CompareOp::Always.to_vk(), vk::CompareOp::ALWAYS);

        assert_eq!(BlendFactor::Zero.to_vk(), vk::BlendFactor::ZERO);
        assert_eq!(BlendFactor::One.to_vk(), vk::BlendFactor::ONE);
        assert_eq!(BlendFactor::SrcColor.to_vk(), vk::BlendFactor::SRC_COLOR);
        assert_eq!(
            BlendFactor::OneMinusSrcColor.to_vk(),
            vk::BlendFactor::ONE_MINUS_SRC_COLOR
        );
        assert_eq!(BlendFactor::DstColor.to_vk(), vk::BlendFactor::DST_COLOR);
        assert_eq!(
            BlendFactor::OneMinusDstColor.to_vk(),
            vk::BlendFactor::ONE_MINUS_DST_COLOR
        );
        assert_eq!(BlendFactor::SrcAlpha.to_vk(), vk::BlendFactor::SRC_ALPHA);
        assert_eq!(
            BlendFactor::OneMinusSrcAlpha.to_vk(),
            vk::BlendFactor::ONE_MINUS_SRC_ALPHA
        );
        assert_eq!(BlendFactor::DstAlpha.to_vk(), vk::BlendFactor::DST_ALPHA);
        assert_eq!(
            BlendFactor::OneMinusDstAlpha.to_vk(),
            vk::BlendFactor::ONE_MINUS_DST_ALPHA
        );

        assert_eq!(
            BlendFactor::SrcAlphaSaturate.to_vk(),
            vk::BlendFactor::SRC_ALPHA_SATURATE
        );
        assert_eq!(
            BlendFactor::ConstantColor.to_vk(),
            vk::BlendFactor::CONSTANT_COLOR
        );
        assert_eq!(
            BlendFactor::OneMinusConstantColor.to_vk(),
            vk::BlendFactor::ONE_MINUS_CONSTANT_COLOR
        );
        assert_eq!(
            BlendFactor::ConstantAlpha.to_vk(),
            vk::BlendFactor::CONSTANT_ALPHA
        );
        assert_eq!(
            BlendFactor::OneMinusConstantAlpha.to_vk(),
            vk::BlendFactor::ONE_MINUS_CONSTANT_ALPHA
        );

        assert_eq!(BlendOp::Add.to_vk(), vk::BlendOp::ADD);
        assert_eq!(BlendOp::Subtract.to_vk(), vk::BlendOp::SUBTRACT);
        assert_eq!(
            BlendOp::ReverseSubtract.to_vk(),
            vk::BlendOp::REVERSE_SUBTRACT
        );
        assert_eq!(BlendOp::Min.to_vk(), vk::BlendOp::MIN);
        assert_eq!(BlendOp::Max.to_vk(), vk::BlendOp::MAX);

        assert_eq!(Maxwell3dFilter::Nearest.to_vk(), vk::Filter::NEAREST);
        assert_eq!(Maxwell3dFilter::Linear.to_vk(), vk::Filter::LINEAR);
        assert_eq!(
            Maxwell3dAddressMode::Repeat.to_vk(),
            vk::SamplerAddressMode::REPEAT
        );
        assert_eq!(
            Maxwell3dAddressMode::ClampToEdge.to_vk(),
            vk::SamplerAddressMode::CLAMP_TO_EDGE
        );
        assert_eq!(
            Maxwell3dAddressMode::MirroredRepeat.to_vk(),
            vk::SamplerAddressMode::MIRRORED_REPEAT
        );
    }

    #[test]
    fn defaults_alpha_blend_and_color_write_mask_mapping() {
        let d = DepthState::default();
        assert!(!d.test_enable);
        assert!(!d.write_enable);
        assert_eq!(d.compare_op, CompareOp::Less);

        let b = BlendState::default();
        assert!(!b.enable);
        assert_eq!(b.src_color, BlendFactor::One);
        assert_eq!(b.dst_color, BlendFactor::Zero);
        assert_eq!(b.color_op, BlendOp::Add);
        assert_eq!(b.src_alpha, BlendFactor::One);
        assert_eq!(b.dst_alpha, BlendFactor::Zero);
        assert_eq!(b.alpha_op, BlendOp::Add);
        assert_eq!(b.color_write_mask, 0x0F);

        let ab = BlendState::alpha_blend();
        let vk_att = ab.to_vk_attachment();
        assert_eq!(vk_att.blend_enable, vk::TRUE);
        assert_eq!(vk_att.src_color_blend_factor, vk::BlendFactor::SRC_ALPHA);
        assert_eq!(
            vk_att.dst_color_blend_factor,
            vk::BlendFactor::ONE_MINUS_SRC_ALPHA
        );
        assert_eq!(vk_att.color_blend_op, vk::BlendOp::ADD);
        assert_eq!(vk_att.src_alpha_blend_factor, vk::BlendFactor::ONE);
        assert_eq!(
            vk_att.dst_alpha_blend_factor,
            vk::BlendFactor::ONE_MINUS_SRC_ALPHA
        );
        assert_eq!(vk_att.alpha_blend_op, vk::BlendOp::ADD);
        assert_eq!(vk_att.color_write_mask, vk::ColorComponentFlags::RGBA);

        assert_eq!(
            color_write_mask_to_vk(0x00),
            vk::ColorComponentFlags::empty()
        );
        assert_eq!(color_write_mask_to_vk(0x01), vk::ColorComponentFlags::R);
        assert_eq!(color_write_mask_to_vk(0x02), vk::ColorComponentFlags::G);
        assert_eq!(color_write_mask_to_vk(0x04), vk::ColorComponentFlags::B);
        assert_eq!(color_write_mask_to_vk(0x08), vk::ColorComponentFlags::A);
        assert_eq!(color_write_mask_to_vk(0x0F), vk::ColorComponentFlags::RGBA);
    }

    #[test]
    fn texture_2d_upload_and_clear_depth_validators_fail_closed() {
        let pixels = vec![0u8; 16];
        let ok_upload = Maxwell3dTexture2dUpload {
            width: 2,
            height: 2,
            format: PixelFormat::Rgba8Unorm,
            pixels: &pixels,
            sampler: Maxwell3dSamplerConfig::default(),
        };
        assert_eq!(
            validate_texture_2d_upload(
                ShaderStage::Vertex,
                MAX_TEXTURE_2D_SLOTS - 1,
                &ok_upload,
                2
            ),
            Ok((vk::Format::R8G8B8A8_UNORM, 16))
        );
        assert_eq!(
            validate_texture_2d_upload(ShaderStage::Fragment, 0, &ok_upload, 2),
            Ok((vk::Format::R8G8B8A8_UNORM, 16))
        );
        assert_eq!(
            validate_texture_2d_upload(ShaderStage::Compute, 0, &ok_upload, 4),
            Err(VkBackendError::RecorderStateViolation(
                "unsupported_texture_2d_stage"
            ))
        );
        assert_eq!(
            validate_texture_2d_upload(ShaderStage::Fragment, MAX_TEXTURE_2D_SLOTS, &ok_upload, 4),
            Err(VkBackendError::RecorderStateViolation(
                "texture_2d_slot_out_of_range"
            ))
        );
        assert_eq!(
            validate_texture_2d_upload(
                ShaderStage::Fragment,
                0,
                &Maxwell3dTexture2dUpload {
                    width: 0,
                    ..ok_upload
                },
                4
            ),
            Err(VkBackendError::RecorderStateViolation(
                "texture_2d_invalid_dimensions"
            ))
        );
        assert_eq!(
            validate_texture_2d_upload(
                ShaderStage::Fragment,
                0,
                &Maxwell3dTexture2dUpload {
                    height: 0,
                    ..ok_upload
                },
                4
            ),
            Err(VkBackendError::RecorderStateViolation(
                "texture_2d_invalid_dimensions"
            ))
        );
        assert_eq!(
            validate_texture_2d_upload(ShaderStage::Fragment, 0, &ok_upload, 1),
            Err(VkBackendError::RecorderStateViolation(
                "texture_2d_invalid_dimensions"
            ))
        );
        assert_eq!(
            validate_texture_2d_upload(
                ShaderStage::Fragment,
                0,
                &Maxwell3dTexture2dUpload {
                    width: 1,
                    height: 2,
                    ..ok_upload
                },
                1
            ),
            Err(VkBackendError::RecorderStateViolation(
                "texture_2d_invalid_dimensions"
            ))
        );
        assert_eq!(
            validate_texture_2d_upload(
                ShaderStage::Fragment,
                0,
                &Maxwell3dTexture2dUpload {
                    pixels: &pixels[..12],
                    ..ok_upload
                },
                4
            ),
            Err(VkBackendError::RecorderStateViolation(
                "texture_2d_pixel_size_mismatch"
            ))
        );
        assert_eq!(
            validate_texture_2d_upload(
                ShaderStage::Fragment,
                0,
                &Maxwell3dTexture2dUpload {
                    format: PixelFormat::Rgb565Unorm,
                    ..ok_upload
                },
                4
            ),
            Err(VkBackendError::UnsupportedSwapchainFormat(
                PixelFormat::Rgb565Unorm
            ))
        );

        assert_eq!(validate_clear_depth(0.0), Ok(0.0));
        assert_eq!(validate_clear_depth(1.0), Ok(1.0));
        assert_eq!(
            validate_clear_depth(-0.01),
            Err(VkBackendError::RecorderStateViolation(
                "invalid_clear_depth"
            ))
        );
        assert_eq!(
            validate_clear_depth(1.01),
            Err(VkBackendError::RecorderStateViolation(
                "invalid_clear_depth"
            ))
        );
        assert_eq!(
            validate_clear_depth(f32::NAN),
            Err(VkBackendError::RecorderStateViolation(
                "invalid_clear_depth"
            ))
        );
        assert_eq!(
            validate_clear_depth(f32::INFINITY),
            Err(VkBackendError::RecorderStateViolation(
                "invalid_clear_depth"
            ))
        );
    }

    #[test]
    fn merge_tex2d_bindings_merges_stages_and_checks_bounds() {
        let vs_base = texture_2d_descriptor_binding(ShaderStage::Vertex, 0);
        let fs_base = texture_2d_descriptor_binding(ShaderStage::Fragment, 0);
        let vs = [Texture2dBinding {
            binding: vs_base,
            cbuf_binding: None,
            cbuf_byte_offset: 0,
            target: viberden_shader::TexTarget::Color2D,
            query_only: false,
        }];
        let fs = [
            Texture2dBinding {
                binding: fs_base,
                cbuf_binding: None,
                cbuf_byte_offset: 0,
                target: viberden_shader::TexTarget::Color2D,
                query_only: false,
            },
            Texture2dBinding {
                binding: fs_base + 1,
                cbuf_binding: None,
                cbuf_byte_offset: 4,
                target: viberden_shader::TexTarget::Color2D,
                query_only: false,
            },
        ];
        let merged = merge_tex2d_bindings(&vs, &fs, 2).unwrap();
        assert_eq!(
            merged,
            vec![
                Tex2dBindingSpec {
                    stage: ShaderStage::Vertex,
                    slot: 0,
                    descriptor_binding: vs_base,
                    stage_flags: vk::ShaderStageFlags::VERTEX,
                    is_texel_buffer: false,
                },
                Tex2dBindingSpec {
                    stage: ShaderStage::Fragment,
                    slot: 0,
                    descriptor_binding: fs_base,
                    stage_flags: vk::ShaderStageFlags::FRAGMENT,
                    is_texel_buffer: false,
                },
                Tex2dBindingSpec {
                    stage: ShaderStage::Fragment,
                    slot: 1,
                    descriptor_binding: fs_base + 1,
                    stage_flags: vk::ShaderStageFlags::FRAGMENT,
                    is_texel_buffer: false,
                },
            ]
        );
        assert_eq!(
            merge_tex2d_bindings(&vs, &fs, 1),
            Err(VkBackendError::RecorderStateViolation(
                "texture_2d_exceeds_device_limit"
            ))
        );
        assert_eq!(
            merge_tex2d_bindings(
                &[Texture2dBinding {
                    binding: vs_base - 1,
                    cbuf_binding: None,
                    cbuf_byte_offset: 0,
                    target: viberden_shader::TexTarget::Color2D,
                    query_only: false,
                }],
                &[],
                MAX_TEXTURE_2D_SLOTS
            ),
            Err(VkBackendError::RecorderStateViolation(
                "texture_2d_binding_below_base"
            ))
        );
        assert_eq!(
            merge_tex2d_bindings(
                &[],
                &[Texture2dBinding {
                    binding: fs_base + MAX_TEXTURE_2D_SLOTS,
                    cbuf_binding: None,
                    cbuf_byte_offset: 0,
                    target: viberden_shader::TexTarget::Color2D,
                    query_only: false,
                }],
                MAX_TEXTURE_2D_SLOTS
            ),
            Err(VkBackendError::RecorderStateViolation(
                "texture_2d_slot_out_of_range"
            ))
        );
        assert_eq!(
            merge_tex2d_bindings(
                &[
                    Texture2dBinding {
                        binding: vs_base,
                        cbuf_binding: None,
                        cbuf_byte_offset: 0,
                        target: viberden_shader::TexTarget::Color2D,
                        query_only: false,
                    },
                    Texture2dBinding {
                        binding: vs_base,
                        cbuf_binding: None,
                        cbuf_byte_offset: 4,
                        target: viberden_shader::TexTarget::Color2D,
                        query_only: false,
                    },
                ],
                &[],
                MAX_TEXTURE_2D_SLOTS
            ),
            Err(VkBackendError::RecorderStateViolation(
                "texture_2d_descriptor_binding_collision"
            ))
        );
    }

    #[test]
    fn depth_sync_and_attachment_ops_cover_all_states() {
        let depth_stages = vk::PipelineStageFlags::EARLY_FRAGMENT_TESTS
            | vk::PipelineStageFlags::LATE_FRAGMENT_TESTS;
        let depth_rw = vk::AccessFlags::DEPTH_STENCIL_ATTACHMENT_READ
            | vk::AccessFlags::DEPTH_STENCIL_ATTACHMENT_WRITE;
        assert_eq!(
            depth_barrier_src_sync(vk::ImageLayout::UNDEFINED),
            (
                vk::PipelineStageFlags::TOP_OF_PIPE,
                vk::AccessFlags::empty()
            )
        );
        assert_eq!(
            depth_barrier_src_sync(vk::ImageLayout::DEPTH_STENCIL_ATTACHMENT_OPTIMAL),
            (
                depth_stages,
                vk::AccessFlags::DEPTH_STENCIL_ATTACHMENT_WRITE
            )
        );
        assert_eq!(
            depth_barrier_src_sync(vk::ImageLayout::TRANSFER_DST_OPTIMAL),
            (
                vk::PipelineStageFlags::TRANSFER,
                vk::AccessFlags::TRANSFER_WRITE
            )
        );
        assert_eq!(
            depth_barrier_src_sync(vk::ImageLayout::TRANSFER_SRC_OPTIMAL),
            (
                vk::PipelineStageFlags::TRANSFER,
                vk::AccessFlags::TRANSFER_READ
            )
        );
        assert_eq!(
            depth_barrier_src_sync(vk::ImageLayout::GENERAL),
            (
                vk::PipelineStageFlags::ALL_COMMANDS,
                vk::AccessFlags::MEMORY_READ | vk::AccessFlags::MEMORY_WRITE
            )
        );

        assert_eq!(
            depth_barrier_dst_sync(vk::ImageLayout::DEPTH_STENCIL_ATTACHMENT_OPTIMAL),
            Ok((depth_stages, depth_rw))
        );
        assert_eq!(
            depth_barrier_dst_sync(vk::ImageLayout::TRANSFER_DST_OPTIMAL),
            Ok((
                vk::PipelineStageFlags::TRANSFER,
                vk::AccessFlags::TRANSFER_WRITE
            ))
        );
        assert_eq!(
            depth_barrier_dst_sync(vk::ImageLayout::TRANSFER_SRC_OPTIMAL),
            Ok((
                vk::PipelineStageFlags::TRANSFER,
                vk::AccessFlags::TRANSFER_READ
            ))
        );
        assert_eq!(
            depth_barrier_dst_sync(vk::ImageLayout::PRESENT_SRC_KHR),
            Err(VkBackendError::RecorderStateViolation(
                "unsupported_depth_layout_transition"
            ))
        );

        assert_eq!(
            depth_attachment_ops(false),
            (
                vk::AttachmentLoadOp::DONT_CARE,
                vk::AttachmentStoreOp::DONT_CARE
            )
        );
        assert_eq!(
            super::MaxwellDepthFormat::default(),
            super::MaxwellDepthFormat::D32SfloatS8Uint
        );
        assert_eq!(
            super::MaxwellDepthFormat::D32SfloatS8Uint.to_vk(),
            vk::Format::D32_SFLOAT_S8_UINT
        );
        assert_eq!(
            super::MaxwellDepthFormat::D24UnormS8Uint.to_vk(),
            vk::Format::D24_UNORM_S8_UINT
        );
        assert_eq!(
            super::MaxwellDepthFormat::D32SfloatS8Uint.unsupported_feature_tag(),
            "maxwell3d_depth_d32_format_unsupported"
        );
        assert_eq!(
            super::MaxwellDepthFormat::D24UnormS8Uint.unsupported_feature_tag(),
            "maxwell3d_depth_d24_format_unsupported"
        );
        assert_eq!(
            depth_attachment_ops(true),
            (vk::AttachmentLoadOp::LOAD, vk::AttachmentStoreOp::STORE)
        );
    }

    #[test]
    fn cull_mode_and_front_face_vk_mappings_cover_all_variants() {
        use super::{CullMode, FrontFace, RasterizerState};

        assert_eq!(CullMode::None.to_vk(), vk::CullModeFlags::NONE);
        assert_eq!(CullMode::Front.to_vk(), vk::CullModeFlags::FRONT);
        assert_eq!(CullMode::Back.to_vk(), vk::CullModeFlags::BACK);
        assert_eq!(
            CullMode::FrontAndBack.to_vk(),
            vk::CullModeFlags::FRONT_AND_BACK
        );
        assert_eq!(
            FrontFace::CounterClockwise.to_vk(),
            vk::FrontFace::COUNTER_CLOCKWISE
        );
        assert_eq!(FrontFace::Clockwise.to_vk(), vk::FrontFace::CLOCKWISE);
        assert_eq!(
            RasterizerState::default(),
            RasterizerState {
                cull_mode: CullMode::None,
                front_face: FrontFace::CounterClockwise,
                fixed_point_size_bits: None,
                rasterizer_discard_enable: false,
                invert_point_coord_y: false,
                alpha_test: None,
                viewport_swizzle: viberden_shader::ViewportSwizzle::IDENTITY,
                convert_depth_mode_minus_one_to_one: false,
                polygon_mode: super::PolygonMode::Fill,
                depth_bias_mode: super::DepthBiasMode::Disabled,
                primitive_restart_mode: super::PrimitiveRestartMode::Disabled,
                logic_op: None,
                depth_clamp_enable: false,
                lower_left_frag_coord_height_bits: None,
                sample_grid: super::SampleGrid([1, 1]),
                tex_sample_grid: super::SampleGrid([1, 1]),
                alpha_to_coverage: false,
                y_negate: false,
                mandated_early_z: false,
                vs_unnormalized_tex_mask: 0,
                tcs_unnormalized_tex_mask: 0,
                tes_unnormalized_tex_mask: 0,
                gs_unnormalized_tex_mask: 0,
                fs_unnormalized_tex_mask: 0,
                vs_uint_tex_mask: 0,
                vs_sint_tex_mask: 0,
                fs_uint_tex_mask: 0,
                fs_sint_tex_mask: 0,
                vs_sampled_buffer_tex_mask: 0,
                tcs_sampled_buffer_tex_mask: 0,
                tes_sampled_buffer_tex_mask: 0,
                gs_sampled_buffer_tex_mask: 0,
                fs_sampled_buffer_tex_mask: 0,
                user_clip_enable: 0,
                geometry_passthrough: viberden_shader::AttributeWords::default(),
                patch_control_points: 0,
                shader_isa: ShaderIsa::Maxwell,
            }
        );
        let d_off_a = super::DepthState {
            bounds_test_enable: false,
            min_depth_bounds_bits: 0.25_f32.to_bits(),
            max_depth_bounds_bits: 0.75_f32.to_bits(),
            ..super::DepthState::default()
        };
        let d_off_b = super::DepthState::default();
        assert_eq!(d_off_a.normalized_for_key(), d_off_b.normalized_for_key());
        let d_on = super::DepthState {
            bounds_test_enable: true,
            min_depth_bounds_bits: 0.25_f32.to_bits(),
            max_depth_bounds_bits: 0.75_f32.to_bits(),
            ..super::DepthState::default()
        };
        assert_ne!(d_on.normalized_for_key(), d_off_b.normalized_for_key());
        let d_moved = super::DepthState {
            min_depth_bounds_bits: 0.5_f32.to_bits(),
            ..d_on
        };
        assert_eq!(d_on.normalized_for_key(), d_moved.normalized_for_key());
        assert_eq!(
            d_moved.dynamic_bounds(),
            Some([0.5_f32.to_bits(), 0.75_f32.to_bits()])
        );
        assert_eq!(d_off_a.dynamic_bounds(), None);
    }

    #[test]
    fn stencil_op_face_and_key_normalization() {
        use super::{StencilFaceState, StencilOp, StencilState};
        for (op, vk_op) in [
            (StencilOp::Keep, vk::StencilOp::KEEP),
            (StencilOp::Zero, vk::StencilOp::ZERO),
            (StencilOp::Replace, vk::StencilOp::REPLACE),
            (
                StencilOp::IncrementAndClamp,
                vk::StencilOp::INCREMENT_AND_CLAMP,
            ),
            (
                StencilOp::DecrementAndClamp,
                vk::StencilOp::DECREMENT_AND_CLAMP,
            ),
            (StencilOp::Invert, vk::StencilOp::INVERT),
            (
                StencilOp::IncrementAndWrap,
                vk::StencilOp::INCREMENT_AND_WRAP,
            ),
            (
                StencilOp::DecrementAndWrap,
                vk::StencilOp::DECREMENT_AND_WRAP,
            ),
        ] {
            assert_eq!(op.to_vk(), vk_op);
        }
        let disabled_custom = StencilState {
            enable: false,
            front: StencilFaceState {
                fail_op: StencilOp::Replace,
                compare_mask: 0xFFFF,
                write_mask: 0x1234,
                reference: 0xABCD,
                ..StencilFaceState::default()
            },
            back: StencilFaceState::default(),
        };
        assert_eq!(
            disabled_custom.normalized_for_key(),
            StencilState::default()
        );
        let enabled = StencilState {
            enable: true,
            ..disabled_custom
        };
        let norm = enabled.normalized_for_key();
        assert_eq!(norm.front.compare_mask, 0xFF);
        assert_eq!(norm.front.write_mask, 0x34);
        assert_eq!(norm.front.reference, 0xCD);
        let vk_f = enabled.front.to_vk();
        assert_eq!(vk_f.compare_mask, 0xFF);
        assert_eq!(vk_f.write_mask, 0x34);
        assert_eq!(vk_f.reference, 0xCD);
    }

    #[test]
    fn resolve_host_depth_vk_format_covers_all_capability_pairs() {
        use super::{MaxwellDepthFormat, resolve_host_depth_vk_format};

        // D32SfloatS8Uint never emulates; succeeds iff d32_supported.
        assert_eq!(
            resolve_host_depth_vk_format(MaxwellDepthFormat::D32SfloatS8Uint, true, true),
            Ok((vk::Format::D32_SFLOAT_S8_UINT, false))
        );
        assert_eq!(
            resolve_host_depth_vk_format(MaxwellDepthFormat::D32SfloatS8Uint, false, true),
            Ok((vk::Format::D32_SFLOAT_S8_UINT, false))
        );
        assert_eq!(
            resolve_host_depth_vk_format(MaxwellDepthFormat::D32SfloatS8Uint, true, false),
            Err(VkBackendError::UnsupportedDeviceFeature(
                "maxwell3d_depth_d32_format_unsupported"
            ))
        );
        assert_eq!(
            resolve_host_depth_vk_format(MaxwellDepthFormat::D32SfloatS8Uint, false, false),
            Err(VkBackendError::UnsupportedDeviceFeature(
                "maxwell3d_depth_d32_format_unsupported"
            ))
        );

        // D24UnormS8Uint prefers native D24, falls back to emulated D32 when absent, else fails closed.
        assert_eq!(
            resolve_host_depth_vk_format(MaxwellDepthFormat::D24UnormS8Uint, true, true),
            Ok((vk::Format::D24_UNORM_S8_UINT, false))
        );
        assert_eq!(
            resolve_host_depth_vk_format(MaxwellDepthFormat::D24UnormS8Uint, true, false),
            Ok((vk::Format::D24_UNORM_S8_UINT, false))
        );
        assert_eq!(
            resolve_host_depth_vk_format(MaxwellDepthFormat::D24UnormS8Uint, false, true),
            Ok((vk::Format::D32_SFLOAT_S8_UINT, true))
        );
        assert_eq!(
            resolve_host_depth_vk_format(MaxwellDepthFormat::D24UnormS8Uint, false, false),
            Err(VkBackendError::UnsupportedDeviceFeature(
                "maxwell3d_depth_d24_format_unsupported"
            ))
        );
    }

    #[test]
    fn z24_f32_bijection_edges_non_finites_ties_to_even_and_full_sweep() {
        use super::{Z24_MAX_U32, f32_to_z24, z24_to_f32};

        // Exact anchor points and top-byte masking.
        assert_eq!(z24_to_f32(0).to_bits(), 0.0_f32.to_bits());
        assert_eq!(z24_to_f32(0x0080_0000).to_bits(), 0.5_f32.to_bits());
        assert_eq!(z24_to_f32(Z24_MAX_U32).to_bits(), 1.0_f32.to_bits());
        assert_eq!(z24_to_f32(0xFF00_0001).to_bits(), z24_to_f32(1).to_bits());
        assert_eq!(
            z24_to_f32(0xABFF_FFFF).to_bits(),
            z24_to_f32(Z24_MAX_U32).to_bits()
        );

        // Non-finites and out-of-range inputs.
        assert_eq!(f32_to_z24(f32::NAN), 0);
        assert_eq!(f32_to_z24(-f32::NAN), 0);
        assert_eq!(f32_to_z24(f32::INFINITY), 0);
        assert_eq!(f32_to_z24(f32::NEG_INFINITY), 0);
        assert_eq!(f32_to_z24(-0.0), 0);
        assert_eq!(f32_to_z24(-0.5), 0);
        assert_eq!(f32_to_z24(f32::MIN), 0);
        assert_eq!(f32_to_z24(1.0), Z24_MAX_U32);
        assert_eq!(f32_to_z24(1.5), Z24_MAX_U32);
        assert_eq!(f32_to_z24(f32::MAX), Z24_MAX_U32);

        // Exact ties-to-even (distinguishes round_ties_even from round):
        // (0.5 - 2^-24) * (2^24 - 1) == 8_388_606.5 exactly -> rounds to even 8_388_606.
        let tie_even = 0.5_f32 - f32::from_bits(0x3380_0000);
        assert_eq!(f32_to_z24(tie_even), 8_388_606);
        assert_eq!(f32_to_z24(0.5_f32), 0x0080_0000);
        // Non-power-of-2 round-trips: 0.3 and 1/3.
        for sample in [0.3_f32, 1.0_f32 / 3.0_f32] {
            let z = f32_to_z24(sample);
            assert!(z > 0 && z < Z24_MAX_U32);
            assert_eq!(f32_to_z24(z24_to_f32(z)), z);
        }

        // Exhaustive 2^24 sweep: strict monotonicity + exact round-trip across all 16,777,216 values.
        let mut prev = -1.0_f32;
        for n in 0u32..=Z24_MAX_U32 {
            let f = z24_to_f32(n);
            assert!(f > prev, "monotonicity broken at n={n}: {f} <= {prev}");
            assert_eq!(f32_to_z24(f), n, "round-trip mismatch at n={n} (f={f})");
            prev = f;
        }
        assert_eq!(prev.to_bits(), 1.0_f32.to_bits());
    }

    #[test]
    fn w22c_sampler_config_to_vk_create_info() {
        use super::Maxwell3dBorderColor;

        let def = Maxwell3dSamplerConfig::default();
        let def_ci = def.to_vk_create_info(true, 16.0, 15.0);
        assert_eq!(def_ci.mipmap_mode, vk::SamplerMipmapMode::NEAREST);
        assert_eq!(def_ci.address_mode_w, vk::SamplerAddressMode::CLAMP_TO_EDGE);
        assert_eq!(def_ci.anisotropy_enable, vk::FALSE);
        assert_eq!(def_ci.compare_enable, vk::FALSE);
        assert_eq!(
            def_ci.border_color,
            vk::BorderColor::FLOAT_TRANSPARENT_BLACK
        );
        // max_anisotropy == 1.0 keeps anisotropy_enable == FALSE even when supported.
        let one_aniso = Maxwell3dSamplerConfig {
            max_anisotropy_bits: 1.0_f32.to_bits(),
            ..Maxwell3dSamplerConfig::default()
        };
        assert_eq!(
            one_aniso
                .to_vk_create_info(true, 16.0, 15.0)
                .anisotropy_enable,
            vk::FALSE
        );
        // mip_lod_bias is clamped to [-max_sampler_lod_bias, max_sampler_lod_bias] and sanitizes NaN.
        let hi_bias = Maxwell3dSamplerConfig {
            mip_lod_bias_bits: 50.0_f32.to_bits(),
            ..Maxwell3dSamplerConfig::default()
        };
        assert_eq!(
            hi_bias
                .to_vk_create_info(true, 16.0, 15.0)
                .mip_lod_bias
                .to_bits(),
            15.0_f32.to_bits()
        );
        let lo_bias = Maxwell3dSamplerConfig {
            mip_lod_bias_bits: (-50.0_f32).to_bits(),
            ..Maxwell3dSamplerConfig::default()
        };
        assert_eq!(
            lo_bias
                .to_vk_create_info(true, 16.0, 15.0)
                .mip_lod_bias
                .to_bits(),
            (-15.0_f32).to_bits()
        );
        let nan_bias = Maxwell3dSamplerConfig {
            mip_lod_bias_bits: f32::NAN.to_bits(),
            ..Maxwell3dSamplerConfig::default()
        };
        assert_eq!(
            nan_bias
                .to_vk_create_info(true, 16.0, 15.0)
                .mip_lod_bias
                .to_bits(),
            0.0_f32.to_bits()
        );

        // image_barrier_range_sync covers all transition pairs.
        assert_eq!(
            super::image_barrier_range_sync(
                vk::ImageLayout::UNDEFINED,
                vk::ImageLayout::TRANSFER_DST_OPTIMAL
            ),
            (
                vk::PipelineStageFlags::TOP_OF_PIPE,
                vk::AccessFlags::empty(),
                vk::PipelineStageFlags::TRANSFER,
                vk::AccessFlags::TRANSFER_WRITE,
            )
        );
        assert_eq!(
            super::image_barrier_range_sync(
                vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL
            ),
            (
                vk::PipelineStageFlags::TRANSFER,
                vk::AccessFlags::TRANSFER_WRITE,
                vk::PipelineStageFlags::COMPUTE_SHADER | vk::PipelineStageFlags::ALL_GRAPHICS,
                vk::AccessFlags::SHADER_READ,
            )
        );
        assert_eq!(
            super::image_barrier_range_sync(vk::ImageLayout::GENERAL, vk::ImageLayout::GENERAL).0,
            vk::PipelineStageFlags::ALL_COMMANDS
        );

        let full = Maxwell3dSamplerConfig {
            min_filter: Maxwell3dFilter::Linear,
            mag_filter: Maxwell3dFilter::Linear,
            mipmap_mode: super::Maxwell3dMipmapMode::Linear,
            address_u: Maxwell3dAddressMode::ClampToBorder,
            address_v: Maxwell3dAddressMode::MirrorClampToEdge,
            address_w: Maxwell3dAddressMode::Repeat,
            mip_lod_bias_bits: 1.5_f32.to_bits(),
            min_lod_bits: 0.5_f32.to_bits(),
            max_lod_bits: 4.0_f32.to_bits(),
            compare_op: Some(CompareOp::LessOrEqual),
            max_anisotropy_bits: 8.0_f32.to_bits(),
            border_color: Maxwell3dBorderColor::IntOpaqueWhite,
            reduction: super::Maxwell3dSamplerReduction::WeightedAverage,
        };
        let full_ci = full.to_vk_create_info(true, 16.0, 15.0);
        assert_eq!(full_ci.mipmap_mode, vk::SamplerMipmapMode::LINEAR);
        assert_eq!(
            full_ci.address_mode_u,
            vk::SamplerAddressMode::CLAMP_TO_BORDER
        );
        assert_eq!(
            full_ci.address_mode_v,
            vk::SamplerAddressMode::MIRROR_CLAMP_TO_EDGE
        );
        assert_eq!(full_ci.address_mode_w, vk::SamplerAddressMode::REPEAT);
        assert_eq!(full_ci.mip_lod_bias.to_bits(), 1.5_f32.to_bits());
        assert_eq!(full_ci.min_lod.to_bits(), 0.5_f32.to_bits());
        assert_eq!(full_ci.max_lod.to_bits(), 4.0_f32.to_bits());
        assert_eq!(full_ci.compare_enable, vk::TRUE);
        assert_eq!(full_ci.compare_op, vk::CompareOp::LESS_OR_EQUAL);
        assert_eq!(full_ci.anisotropy_enable, vk::TRUE);
        assert_eq!(full_ci.max_anisotropy.to_bits(), 8.0_f32.to_bits());
        assert_eq!(full_ci.border_color, vk::BorderColor::INT_OPAQUE_WHITE);

        for (bc, exp) in [
            (
                Maxwell3dBorderColor::FloatTransparentBlack,
                vk::BorderColor::FLOAT_TRANSPARENT_BLACK,
            ),
            (
                Maxwell3dBorderColor::IntTransparentBlack,
                vk::BorderColor::INT_TRANSPARENT_BLACK,
            ),
            (
                Maxwell3dBorderColor::FloatOpaqueBlack,
                vk::BorderColor::FLOAT_OPAQUE_BLACK,
            ),
            (
                Maxwell3dBorderColor::IntOpaqueBlack,
                vk::BorderColor::INT_OPAQUE_BLACK,
            ),
            (
                Maxwell3dBorderColor::FloatOpaqueWhite,
                vk::BorderColor::FLOAT_OPAQUE_WHITE,
            ),
            (
                Maxwell3dBorderColor::IntOpaqueWhite,
                vk::BorderColor::INT_OPAQUE_WHITE,
            ),
        ] {
            assert_eq!(bc.to_vk(), exp);
        }
    }
}
