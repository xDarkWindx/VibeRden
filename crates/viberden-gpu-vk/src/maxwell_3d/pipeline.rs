//! Graphics pipeline keys, validation and creation.

use std::fmt;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Instant;

use ash::vk;
use viberden_hw_spec::maxwell::MaxwellRtFormat;
use viberden_policy::{DepthD24EarlyZMode, PolicyId, PolicySet};
use viberden_shader::mesh::{
    MeshProgramState, mesh_info, per_primitive_generics, split_mesh_state,
};
use viberden_shader::{
    AttrId, BINDING_PLAN_VERSION, BindingClass,
    MAXWELL_HEADER_BYTES, MaxwellHeader, ShaderBytecodeDigest, ShaderCacheKey, ShaderError,
    ShaderIsa, ShaderStage, SsboBinding, TranslateConfig, TranslateResult, XfbConfig,
    array_element_binding, resolve_descriptor_binding, split_array_binding, translate_to_spirv,
    validate_spirv_structure,
};

use super::descriptors::{
    CbufBindingSpec, MAX_DYNAMIC_UBOS, PipelineLayoutCache, SsboBindingSpec,
    StorageImageBindingSpec, merge_cbuf_bindings_stages, validate_graphics_subgroup_caps,
    validate_ssbo_feature_gates, validate_storage_image_feature_gates,
};
use super::formats::{color_output_type_for_rt, map_rt_format_to_vk};
use super::limits::Maxwell3dDeviceLimits;
use super::target_io::record_d24_early_z_unquantized_fallback;
use super::targets::{
    blend_reads_dst_alpha, validate_rt_blend_support, verify_color_target_format_supported,
};
use super::vertex::{Maxwell3dTopology, Maxwell3dVertexLayout};
use super::{
    LocalPipelineCacheEntry, MAX_COLOR_ATTACHMENTS, Maxwell3dVkSession, Res, finished_err,
};
use crate::VkBackendError as E;
use crate::context_probe::vk_err;
use crate::maxwell_3d_state::{
    BlendFactor, BlendOp, BlendState, DepthBiasMode, DepthBiasParams, DepthState,
    Maxwell3dSampleCount, MaxwellDepthFormat, PolygonMode, PrimitiveRestartMode, RasterizerState,
    StencilState, Tex2dBindingSpec, merge_tex2d_bindings_stages, resolve_host_depth_vk_format,
};
use crate::resources::dev_handles;
use crate::shader_disk_cache::ShaderDiskCache;
use crate::shaders::validate_spirv_words;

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
    /// `None` for a target that the draw leaves out.
    pub target_formats: Vec<Option<MaxwellRtFormat>>,
    /// `None` for a pass without a depth.
    pub depth_format: Option<MaxwellDepthFormat>,
    /// `true` when `depth_format` is `D24UnormS8Uint` and `VK_FORMAT_D32_SFLOAT_S8_UINT` emulates it.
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

/// Compiled Vulkan graphics pipeline + layouts + merged descriptor set 0 resource specs.
#[expect(
    clippy::struct_excessive_bools,
    reason = "each is a fact of its own about how the pipeline was made"
)]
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
    /// The driver had it in its cache and built nothing.
    pub(crate) from_cache: bool,
    /// Drawn with `vkCmdDrawMeshTasksEXT`: the vertex count is the number of workgroups.
    pub(crate) is_mesh: bool,
    /// True when at least one cbuf binding has `whole_buffer == true` (variable descriptor range
    /// per draw, tracked explicitly in `DescPrepScratch::pipe_set0_cache`).
    pub(crate) has_whole_buffer_cbuf: bool,
    /// True when set 0 has ONLY fixed-size dynamic UBO bindings (no `whole_buffer`, SSBO,
    /// sampled texture, or storage image bindings in set 0), so its persistent `VkDescriptorSet`
    /// is invariant across draws once cached on [`Self::fixed_ring_set_raw`].
    pub(crate) fixed_dynamic_ubo_only: bool,
    /// True when set 0 uses dynamic UBOs (`<= 4` `whole_buffer`), zero storage images, no texel
    /// buffers, `<= 8` SSBOs, and `<= 8` sampled textures — eligible for
    /// `DescPrepScratch::pipe_set0_cache`.
    pub(crate) fixed_dynamic_set0_fast: bool,
    /// Upper bound on UBO ring bytes staged by one draw of this pipeline (including alignment and
    /// worst-case ring wrap slop) when [`Self::fixed_dynamic_ubo_only`] is true.
    pub(crate) fixed_ring_max_stage_bytes: u64,
    /// Cached `(ubo_ring_buf_raw, persistent_desc_clear_gen, descriptor_set_raw)` for O(1)
    /// set-0 lookup without constructing `DescriptorBufferInfo` or hashing `DescSetCache`.
    pub(crate) fixed_ring_buf_raw: std::sync::atomic::AtomicU64,
    pub(crate) fixed_ring_gen: std::sync::atomic::AtomicU64,
    pub(crate) fixed_ring_set_raw: std::sync::atomic::AtomicU64,
    /// First and last shader, for the report of a lost device.
    pub(crate) shader_names: [u64; 2],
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
            // `pipeline_layout`, `descriptor_set_layout`, and `heap_set_layout` are interned in
            // `PipelineLayoutCache` and destroyed together on session teardown.
            unsafe { dev.destroy_pipeline(self.pipeline, None) };
        }
    }

    /// Whether a stage of this pipeline reads the bindless texture heap (set 1).
    pub(crate) fn uses_bindless_heap(&self) -> bool {
        self.heap_set_layout != vk::DescriptorSetLayout::null()
    }
}

pub(super) fn validate_vs_inputs_against_layout(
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

pub(crate) fn translate_config_for_rts(
    base: &TranslateConfig,
    target_formats: impl IntoIterator<Item = Option<MaxwellRtFormat>>,
) -> TranslateConfig {
    let mut cfg = base.clone();
    for (slot, format) in cfg.color_output_types.iter_mut().zip(target_formats) {
        if let Some(format) = format {
            *slot = color_output_type_for_rt(format);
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
    target_formats: &[Option<MaxwellRtFormat>],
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
        let Some(fmt) = fmt else {
            continue;
        };
        if blend.enable && fmt.numeric().is_integer() {
            return Err(E::UnsupportedPacket("blend_on_integer_rt"));
        }
        if blend.enable && fmt.has_ignored_alpha() && blend_reads_dst_alpha(blend) {
            return Err(E::UnsupportedPacket("blend_dst_alpha_on_ignored_alpha_rt"));
        }
    }
    Ok(())
}

pub(super) fn validate_fixed_point_size(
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

pub(super) fn validate_programmable_point_size(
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

/// What the tests of a pass do. Without a depth image all of them pass and write nothing, so the
/// state that a guest left behind makes no pipeline of its own.
pub(super) fn depth_tests_of(
    depth_format: Option<MaxwellDepthFormat>,
    depth_state: DepthState,
    stencil_state: StencilState,
) -> (DepthState, StencilState) {
    if depth_format.is_some() {
        (depth_state, stencil_state)
    } else {
        (DepthState::default(), StencilState::default())
    }
}

pub(super) fn validate_depth_bounds(
    depth_state: DepthState,
    limits: &Maxwell3dDeviceLimits,
) -> Res<()> {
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
    depth_format: Option<MaxwellDepthFormat>,
    limits: &Maxwell3dDeviceLimits,
    depth_state: DepthState,
    rasterizer_state: &RasterizerState,
    depth_d24_early_z: DepthD24EarlyZMode,
) -> Res<(vk::Format, bool, bool)> {
    let Some(depth_format) = depth_format else {
        return Ok((vk::Format::UNDEFINED, false, false));
    };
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
        | Maxwell3dTopology::Patches
        | Maxwell3dTopology::MeshGroups { .. } => mode,
    }
}

pub(super) fn validate_rasterizer_extras(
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
        && !limits.list_restart.covers(topology)
    {
        return Err(E::UnsupportedDeviceFeature(
            "maxwell3d_list_restart_unsupported",
        ));
    }
    Ok(())
}

pub(super) fn validate_depth_bias_params(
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

/// Sets the limits of the depth bounds test ([`DepthState::dynamic_bounds`]).
pub(super) fn cmd_set_depth_bounds(dev: &ash::Device, cb: vk::CommandBuffer, bounds: [u32; 2]) {
    let [min, max] = bounds.map(f32::from_bits);
    // SAFETY: `cb` is recording, pipelines enable `DynamicState::DEPTH_BOUNDS`, and
    // `validate_depth_bounds` kept both limits inside `0.0..=1.0` when the pipeline was looked up.
    unsafe { dev.cmd_set_depth_bounds(cb, min, max) };
}

pub(super) fn cmd_set_depth_bias_with_repr(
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
    target_formats: &[Option<MaxwellRtFormat>],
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

/// Resolves the last pre-rasterization geometry stage (`Mesh` in a mesh pipeline, else `GS` if
/// active, else `TES` if active, else `VS`) so clip-space adjustments (`convert_depth_mode_minus_one_to_one`, `viewport_swizzle`,
/// `fixed_state_point_size`, `user_clip_enable`) apply ONLY to the final geometry stage (`#304 [D2]`).
pub(crate) const fn resolve_last_geometry_stage(
    topology: Maxwell3dTopology,
    has_tes: bool,
    has_gs: bool,
) -> ShaderStage {
    if matches!(topology, Maxwell3dTopology::MeshGroups { .. }) {
        ShaderStage::Mesh
    } else if has_gs {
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
    let in_first_slot = stage == topology.first_stage();
    cfg.isa = rast.shader_isa;
    cfg.y_negate = rast.y_negate;
    cfg.tex_sample_grid = rast.tex_sample_grid.0;
    cfg.unnormalized_tex_mask = match stage {
        _ if in_first_slot => rast.vs_unnormalized_tex_mask,
        ShaderStage::TessControl => rast.tcs_unnormalized_tex_mask,
        ShaderStage::TessEval => rast.tes_unnormalized_tex_mask,
        ShaderStage::Geometry | ShaderStage::Mesh => rast.gs_unnormalized_tex_mask,
        _ => 0,
    };
    cfg.sampled_buffer_tex_mask = match stage {
        _ if in_first_slot => rast.vs_sampled_buffer_tex_mask,
        ShaderStage::TessControl => rast.tcs_sampled_buffer_tex_mask,
        ShaderStage::TessEval => rast.tes_sampled_buffer_tex_mask,
        ShaderStage::Geometry | ShaderStage::Mesh => rast.gs_sampled_buffer_tex_mask,
        _ => 0,
    };
    if in_first_slot {
        cfg.uint_tex_mask = rast.vs_uint_tex_mask;
        cfg.sint_tex_mask = rast.vs_sint_tex_mask;
    }
    if stage == ShaderStage::Geometry {
        cfg.geometry_input_topology = topology.to_geometry_input_topology();
        cfg.geometry_passthrough = rast.geometry_passthrough;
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

pub(super) fn validate_tessellation_pair(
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

/// Refuses the geometry or mesh slot when the device lacks the feature of its stage.
fn validate_last_slot_stage(
    topology: Maxwell3dTopology,
    gs_bytecode: Option<&[u8]>,
    device_limits: &Maxwell3dDeviceLimits,
) -> Res<()> {
    if let Maxwell3dTopology::MeshGroups { task } = topology {
        if !device_limits.mesh_shader {
            return Err(E::UnsupportedDeviceFeature("VK_EXT_mesh_shader"));
        }
        if task != gs_bytecode.is_some() {
            return Err(E::RecorderStateViolation(
                "mesh_pipeline_programs_do_not_match_topology",
            ));
        }
    } else if gs_bytecode.is_some() && !device_limits.geometry_shader {
        return Err(E::MissingBaselineFeature(
            "Vulkan 1.0 geometryShader required for Geometry stage",
        ));
    }
    Ok(())
}

/// Mesh registers stored in `mesh_bytecode`, or `None` outside a mesh pipeline.
fn mesh_state_of(
    topology: Maxwell3dTopology,
    mesh_bytecode: &[u8],
) -> Res<Option<MeshProgramState>> {
    if !matches!(topology, Maxwell3dTopology::MeshGroups { .. }) {
        return Ok(None);
    }
    let body = mesh_bytecode.get(MAXWELL_HEADER_BYTES..).unwrap_or(&[]);
    let (state, _) = split_mesh_state(ShaderStage::Mesh, body).map_err(E::Shader)?;
    Ok(Some(state))
}

/// Fragment inputs the mesh program writes per primitive, which the fragment stage has to declare
/// the same way.
pub(crate) fn mesh_per_primitive_generics(
    topology: Maxwell3dTopology,
    mesh_bytecode: &[u8],
) -> Res<u32> {
    Ok(mesh_state_of(topology, mesh_bytecode)?
        .map_or(0, |s| per_primitive_generics(&s.primitive_header)))
}

/// Checks the outputs of a mesh program and its input from the task program against the device.
fn validate_mesh_limits(
    topology: Maxwell3dTopology,
    mesh_bytecode: &[u8],
    limits: &Maxwell3dDeviceLimits,
) -> Res<()> {
    let Some(state) = mesh_state_of(topology, mesh_bytecode)? else {
        return Ok(());
    };
    let header = MaxwellHeader::parse(mesh_bytecode).map_err(E::Shader)?;
    let info = mesh_info(&header.raw, &state).map_err(E::Shader)?;
    if info.max_vertices > limits.max_mesh_output_vertices
        || info.max_primitives > limits.max_mesh_output_primitives
        || info.payload_words.saturating_mul(4) > limits.max_task_payload_bytes
    {
        return Err(E::UnsupportedDeviceFeature(
            "maxwell3d_mesh_output_exceeds_device_limits",
        ));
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
    target_formats: &[Option<MaxwellRtFormat>],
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
        None,
        eval_bytecode,
        None,
        gs_bytecode,
        None,
        fs_bytecode,
        None,
        target_formats,
        Some(depth_format),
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
#[expect(
    clippy::too_many_lines,
    reason = "one sequence of steps over the same state, in the order that they happen"
)]
pub(crate) fn compute_pipeline_key_with_depth_policy_and_digests(
    vs_bytecode: &[u8],
    vs_digest: Option<ShaderBytecodeDigest>,
    ctrl_bytecode: Option<&[u8]>,
    ctrl_digest: Option<ShaderBytecodeDigest>,
    eval_bytecode: Option<&[u8]>,
    eval_digest: Option<ShaderBytecodeDigest>,
    gs_bytecode: Option<&[u8]>,
    gs_digest: Option<ShaderBytecodeDigest>,
    fs_bytecode: &[u8],
    fs_digest: Option<ShaderBytecodeDigest>,
    target_formats: &[Option<MaxwellRtFormat>],
    depth_format: Option<MaxwellDepthFormat>,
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
    let (depth_state, stencil_state) = depth_tests_of(depth_format, depth_state, stencil_state);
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
    validate_last_slot_stage(topology, gs_bytecode, device_limits)?;
    let last_geo =
        resolve_last_geometry_stage(topology, eval_bytecode.is_some(), gs_bytecode.is_some());
    let first_stage = topology.first_stage();
    let last_slot_stage = topology.last_slot_stage();
    let mut vs_cfg = stage_translate_config_with_xfb(
        translate_config,
        first_stage,
        last_geo,
        rasterizer_state,
        topology,
        xfb,
    );
    vs_cfg.vertex_input_types = build_vertex_input_types_from_layout(vertex_layout);
    let vs_cache_key = match vs_digest {
        Some(d) if d.stage == first_stage => ShaderCacheKey::compute_from_digest(d, &vs_cfg),
        _ => compute_shader_cache_key(vs_bytecode, first_stage, &vs_cfg)?,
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
            Some(match ctrl_digest {
                Some(d) if d.stage == ShaderStage::TessControl => {
                    ShaderCacheKey::compute_from_digest(d, &ctrl_cfg)
                }
                _ => compute_shader_cache_key(ctrl_bytes, ShaderStage::TessControl, &ctrl_cfg)?,
            })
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
            Some(match eval_digest {
                Some(d) if d.stage == ShaderStage::TessEval => {
                    ShaderCacheKey::compute_from_digest(d, &eval_cfg)
                }
                _ => compute_shader_cache_key(eval_bytes, ShaderStage::TessEval, &eval_cfg)?,
            })
        }
        None => None,
    };
    let gs_cache_key = match gs_bytecode {
        Some(gs_bytes) => {
            let gs_cfg = stage_translate_config_with_xfb(
                translate_config,
                last_slot_stage,
                last_geo,
                rasterizer_state,
                topology,
                xfb,
            );
            Some(match gs_digest {
                Some(d) if d.stage == last_slot_stage => {
                    ShaderCacheKey::compute_from_digest(d, &gs_cfg)
                }
                _ => compute_shader_cache_key(gs_bytes, last_slot_stage, &gs_cfg)?,
            })
        }
        None => None,
    };
    let canonical_at = canonical_alpha_test(rasterizer_state.alpha_test);
    let mut fs_cfg = translate_config_for_rts(translate_config, target_formats.iter().copied());
    fs_cfg.isa = rasterizer_state.shader_isa;
    fs_cfg.invert_point_coord_y = rasterizer_state.invert_point_coord_y;
    fs_cfg.quantize_frag_depth_unorm24 = quantize_frag_depth_unorm24;
    fs_cfg.alpha_test = canonical_at;
    fs_cfg.lower_left_frag_coord_height_bits = rasterizer_state.lower_left_frag_coord_height_bits;
    fs_cfg.sample_grid = rasterizer_state.sample_grid.0;
    fs_cfg.tex_sample_grid = rasterizer_state.tex_sample_grid.0;
    fs_cfg.alpha_to_coverage = rasterizer_state.alpha_to_coverage;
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
    fs_cfg.per_primitive_generics =
        mesh_per_primitive_generics(topology, gs_bytecode.unwrap_or(vs_bytecode))?;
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
    let since = Instant::now();
    // SAFETY: `dev` is live and `words` is a validated aligned SPIR-V 1.3 slice.
    let made = unsafe { dev.create_shader_module(&info, None) };
    note_driver_time(DriverWork::Module, since);
    made.map_err(|e| vk_err("vkCreateShaderModule", e))
}

pub(crate) struct CompilePipelineInputs<'a> {
    pub(crate) vs_bytecode: &'a [u8],
    pub(crate) tcs_bytecode: Option<&'a [u8]>,
    pub(crate) tes_bytecode: Option<&'a [u8]>,
    pub(crate) gs_bytecode: Option<&'a [u8]>,
    pub(crate) fs_bytecode: &'a [u8],
    pub(crate) target_formats: &'a [Option<MaxwellRtFormat>],
    pub(crate) depth_format: Option<MaxwellDepthFormat>,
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
    pub(crate) kept_shaders: Option<&'a ShaderDiskCache>,
}

pub(super) fn stage_to_vk_flags(stage: ShaderStage) -> vk::ShaderStageFlags {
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

pub(super) fn merge_ssbo_bindings(
    stage_lists: &[(ShaderStage, &[SsboBinding])],
) -> Res<Vec<SsboBindingSpec>> {
    let mut out = Vec::new();
    for &(stage, list) in stage_lists {
        for (idx, ssbo) in list.iter().enumerate() {
            let last =
                u32::try_from(idx).map_err(|_| E::RecorderStateViolation("ssbo_slot_overflow"))?;
            resolve_descriptor_binding(stage, BindingClass::Ssbo, last).map_err(E::Shader)?;
            // Element `n` of an array comes `n` places after the first one, which has the slot.
            let (_, element) = split_array_binding(ssbo.binding);
            let slot = last
                .checked_sub(element)
                .ok_or(E::RecorderStateViolation("ssbo_slot_overflow"))?;
            let first =
                resolve_descriptor_binding(stage, BindingClass::Ssbo, slot).map_err(E::Shader)?;
            if ssbo.binding != array_element_binding(first, element) {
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

pub(super) fn merge_storage_image_bindings(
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

pub(super) struct StageSpirvSet<'a> {
    pub(super) vs: &'a [u32],
    pub(super) tcs: Option<&'a [u32]>,
    pub(super) tes: Option<&'a [u32]>,
    pub(super) gs: Option<&'a [u32]>,
    /// `None` when no fragment can come.
    pub(super) fs: Option<&'a [u32]>,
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
    Option<vk::ShaderModule>,
);

/// Whether the last program before the rasterizer is a geometry program that never writes a vertex.
///
/// Such a pipeline has to be built without its fragment program. The AMD driver (seen with
/// 32.0.32029 on an RX 9070 XT) compiles it to nothing, as no fragment can come, and then gives
/// that result to every later pipeline with the same fragment program, which draws nothing.
pub(super) fn nothing_is_emitted(
    topology: Maxwell3dTopology,
    last: Option<&viberden_shader::ResourceInfo>,
) -> bool {
    !matches!(topology, Maxwell3dTopology::MeshGroups { .. })
        && last.is_some_and(|resources| !resources.emits_vertices)
}

/// Start of the hash of `spirv`, to name a shader in a report.
fn shader_name(spirv: &[u32]) -> u64 {
    let hash = viberden_shader::hash_spirv_words(spirv, 0);
    hash.first_chunk()
        .map_or(0, |start| u64::from_be_bytes(*start))
}

#[expect(
    clippy::too_many_arguments,
    reason = "internal shader-module + pipeline creation helper with deterministic rollback"
)]
fn create_modules_and_build_pipeline(
    dev: &ash::Device,
    vk_pipeline_cache: vk::PipelineCache,
    pipeline_layout: vk::PipelineLayout,
    spirv: &StageSpirvSet<'_>,
    vk_formats: &[vk::Format],
    depth_vk_format: vk::Format,
    inputs: &CompilePipelineInputs<'_>,
) -> Res<(vk::Pipeline, bool)> {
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
        let frag_mod = match spirv.fs {
            Some(w) => Some(create_stage(w)?),
            None => None,
        };
        Ok((vert_mod, ctrl_mod, eval_mod, geom_mod, frag_mod))
    })();
    let (vert_mod, ctrl_mod, eval_mod, geom_mod, frag_mod) = match build_mods {
        Ok(m) => m,
        Err(e) => {
            destroy_shader_modules(dev, &created);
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
        inputs.device_limits.mesh_subgroup_size_32,
    );
    destroy_shader_modules(dev, &created);

    pipe_res
}

/// The translation of `bytecode`, from an earlier run where one kept it: this thread is the one that
/// draws, and a shader takes milliseconds.
fn translate_and_validate(
    bytecode: &[u8],
    stage: ShaderStage,
    cfg: &TranslateConfig,
    kept: Option<&ShaderDiskCache>,
) -> Res<TranslateResult> {
    let place = compute_shader_cache_key(bytecode, stage, cfg).ok().zip(kept);
    if let Some(shader) = place.and_then(|(key, kept)| kept.load(&key, bytecode)) {
        return Ok(shader);
    }
    let res = translate_to_spirv(bytecode, cfg).map_err(E::Shader)?;
    validate_spirv_structure(&res.spirv).map_err(E::Shader)?;
    if let Some((key, kept)) = place {
        kept.add(key, bytecode, &res);
    }
    Ok(res)
}

fn translate_optional_stage(
    bytecode: Option<&[u8]>,
    expected_stage: ShaderStage,
    cfg: &TranslateConfig,
    kept: Option<&ShaderDiskCache>,
) -> Res<Option<viberden_shader::TranslateResult>> {
    let Some(bytes) = bytecode else {
        return Ok(None);
    };
    let res = translate_and_validate(bytes, expected_stage, cfg, kept)?;
    if res.stage != expected_stage {
        return Err(E::Shader(ShaderError::UnsupportedStage(res.stage)));
    }
    Ok(Some(res))
}

pub(super) struct MergedStageBindings {
    pub(super) cbuf: Vec<CbufBindingSpec>,
    pub(super) ssbo: Vec<SsboBindingSpec>,
    pub(super) storage_img: Vec<StorageImageBindingSpec>,
    pub(super) tex2d: Vec<Tex2dBindingSpec>,
}

#[expect(
    clippy::too_many_arguments,
    reason = "one resource list per stage plus the state that adds bindings to them"
)]
fn merge_all_graphics_stage_bindings(
    vs_r: &viberden_shader::ResourceInfo,
    ctrl_r: Option<&viberden_shader::ResourceInfo>,
    eval_r: Option<&viberden_shader::ResourceInfo>,
    gs_r: Option<&viberden_shader::ResourceInfo>,
    fs_r: &viberden_shader::ResourceInfo,
    topology: Maxwell3dTopology,
    rast: &RasterizerState,
    limits: &Maxwell3dDeviceLimits,
) -> Res<MergedStageBindings> {
    let first = topology.first_stage();
    let last = topology.last_slot_stage();
    let cbuf = merge_cbuf_bindings_stages(&[
        (first, stage_to_vk_flags(first), &vs_r.cbufs),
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
            last,
            stage_to_vk_flags(last),
            gs_r.map_or(&[][..], |r| &r.cbufs),
        ),
        (
            ShaderStage::Fragment,
            vk::ShaderStageFlags::FRAGMENT,
            &fs_r.cbufs,
        ),
    ])?;
    let ssbo = merge_ssbo_bindings(&[
        (first, &vs_r.ssbos),
        (
            ShaderStage::TessControl,
            ctrl_r.map_or(&[][..], |r| &r.ssbos),
        ),
        (ShaderStage::TessEval, eval_r.map_or(&[][..], |r| &r.ssbos)),
        (last, gs_r.map_or(&[][..], |r| &r.ssbos)),
        (ShaderStage::Fragment, &fs_r.ssbos),
    ])?;
    validate_ssbo_feature_gates(&ssbo, limits)?;
    let storage_img = merge_storage_image_bindings(&[
        (first, &vs_r.storage_images),
        (
            ShaderStage::TessControl,
            ctrl_r.map_or(&[][..], |r| &r.storage_images),
        ),
        (
            ShaderStage::TessEval,
            eval_r.map_or(&[][..], |r| &r.storage_images),
        ),
        (last, gs_r.map_or(&[][..], |r| &r.storage_images)),
        (ShaderStage::Fragment, &fs_r.storage_images),
    ])?;
    validate_storage_image_feature_gates(&storage_img, limits)?;
    let tex2d = merge_tex2d_bindings_stages(
        &[
            (
                first,
                stage_to_vk_flags(first),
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
                last,
                stage_to_vk_flags(last),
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
    vs_cfg: TranslateConfig,
    ctrl: Option<viberden_shader::TranslateResult>,
    ctrl_cfg: TranslateConfig,
    eval: Option<viberden_shader::TranslateResult>,
    eval_cfg: TranslateConfig,
    gs: Option<viberden_shader::TranslateResult>,
    gs_cfg: TranslateConfig,
}

/// Selects the `output_attrs` slice of the last active pre-rasterization geometry stage
/// (`GS > TES > VS`) for programmable `PointSize` validation (`[B3]`).
pub(super) fn select_last_geo_output_attrs<'a, T>(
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

/// The stage as the draw came with it, whose SPIR-V was validated when it was translated.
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
            ShaderStage::Vertex | ShaderStage::Task | ShaderStage::Mesh => {
                vs_opt.as_ref().filter(|(k, _)| *k == key)
            }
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
    let first = inputs.topology.first_stage();
    let last_slot = inputs.topology.last_slot_stage();
    let mut vs_cfg = stage_translate_config_with_xfb(
        inputs.translate_config,
        first,
        last_geo,
        &inputs.rasterizer_state,
        inputs.topology,
        inputs.xfb,
    );
    vs_cfg.isa = inputs.isa;
    vs_cfg.vertex_input_types = build_vertex_input_types_from_layout(inputs.vertex_layout);
    let vs = match lookup_pretranslated_stage(inputs.vs_bytecode, first, &vs_cfg) {
        Some(tr) => tr,
        None => translate_and_validate(inputs.vs_bytecode, first, &vs_cfg, inputs.kept_shaders)?,
    };
    if vs.stage != first {
        return Err(E::Shader(ShaderError::UnsupportedStage(vs.stage)));
    }
    let mut ctrl_cfg = stage_translate_config_with_xfb(
        inputs.translate_config,
        ShaderStage::TessControl,
        last_geo,
        &inputs.rasterizer_state,
        inputs.topology,
        inputs.xfb,
    );
    ctrl_cfg.isa = inputs.isa;
    let ctrl = translate_optional_stage(inputs.tcs_bytecode, ShaderStage::TessControl, &ctrl_cfg, inputs.kept_shaders)?;
    let mut eval_cfg = stage_translate_config_with_xfb(
        inputs.translate_config,
        ShaderStage::TessEval,
        last_geo,
        &inputs.rasterizer_state,
        inputs.topology,
        inputs.xfb,
    );
    eval_cfg.isa = inputs.isa;
    let eval = translate_optional_stage(inputs.tes_bytecode, ShaderStage::TessEval, &eval_cfg, inputs.kept_shaders)?;
    let mut gs_cfg = stage_translate_config_with_xfb(
        inputs.translate_config,
        last_slot,
        last_geo,
        &inputs.rasterizer_state,
        inputs.topology,
        inputs.xfb,
    );
    gs_cfg.isa = inputs.isa;
    let gs = translate_optional_stage(inputs.gs_bytecode, last_slot, &gs_cfg, inputs.kept_shaders)?;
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
    Ok(TranslatedPreFragStages {
        vs,
        vs_cfg,
        ctrl,
        ctrl_cfg,
        eval,
        eval_cfg,
        gs,
        gs_cfg,
    })
}

/// Compiles Maxwell VS (+ optional TCS/TES/GS) + FS bytecode to SPIR-V 1.3 and builds a Vulkan
/// graphics pipeline completely outside any cache lock (`docs/architecture.md` §8.3, §8.6.1).
pub(super) fn validate_fs_clip_distance_inputs(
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
    layouts: &std::sync::Mutex<PipelineLayoutCache>,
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
    validate_last_slot_stage(inputs.topology, inputs.gs_bytecode, inputs.device_limits)?;
    let mesh_bytecode = inputs.gs_bytecode.unwrap_or(inputs.vs_bytecode);
    validate_mesh_limits(inputs.topology, mesh_bytecode, inputs.device_limits)?;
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
        .map(|&f| f.map_or(vk::Format::UNDEFINED, map_rt_format_to_vk))
        .collect();
    inputs
        .vertex_layout
        .validate_against(inputs.device_limits)?;

    let last_geo = resolve_last_geometry_stage(
        inputs.topology,
        inputs.tes_bytecode.is_some(),
        inputs.gs_bytecode.is_some(),
    );
    let mut pre = translate_pre_frag_stages(inputs, last_geo)?;

    let mut fs_cfg = translate_config_for_rts(
        inputs.translate_config,
        inputs.target_formats.iter().copied(),
    );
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
    fs_cfg.sample_grid = inputs.rasterizer_state.sample_grid.0;
    fs_cfg.tex_sample_grid = inputs.rasterizer_state.tex_sample_grid.0;
    fs_cfg.alpha_to_coverage = inputs.rasterizer_state.alpha_to_coverage;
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
    fs_cfg.per_primitive_generics = mesh_per_primitive_generics(inputs.topology, mesh_bytecode)?;
    let mut fs_res =
        match lookup_pretranslated_stage(inputs.fs_bytecode, ShaderStage::Fragment, &fs_cfg) {
            Some(tr) => tr,
            None => translate_and_validate(inputs.fs_bytecode, ShaderStage::Fragment, &fs_cfg, inputs.kept_shaders)?,
        };
    if fs_res.stage != ShaderStage::Fragment {
        return Err(E::Shader(ShaderError::UnsupportedStage(fs_res.stage)));
    }
    validate_fs_clip_distance_inputs(
        &fs_res.resources.input_attrs,
        inputs.rasterizer_state.user_clip_enable,
    )?;
    let is_mesh = matches!(inputs.topology, Maxwell3dTopology::MeshGroups { .. });
    if !is_mesh {
        validate_vs_inputs_against_layout(&pre.vs.resources.input_attrs, inputs.vertex_layout)?;
    }

    let mut merged = merge_all_graphics_stage_bindings(
        &pre.vs.resources,
        pre.ctrl.as_ref().map(|r| &r.resources),
        pre.eval.as_ref().map(|r| &r.resources),
        pre.gs.as_ref().map(|r| &r.resources),
        &fs_res.resources,
        inputs.topology,
        &inputs.rasterizer_state,
        inputs.device_limits,
    )?;
    let max_dyn_ubo = usize::try_from(
        inputs
            .device_limits
            .max_descriptor_set_uniform_buffers_dynamic,
    )
    .unwrap_or(usize::MAX);
    let max_dyn_ssbo = usize::try_from(
        inputs
            .device_limits
            .max_descriptor_set_storage_buffers_dynamic,
    )
    .unwrap_or(usize::MAX);
    let max_stage_ssbo = usize::try_from(
        inputs
            .device_limits
            .max_per_stage_descriptor_storage_buffers,
    )
    .unwrap_or(usize::MAX);
    let fs_emitted = !nothing_is_emitted(inputs.topology, pre.gs.as_ref().map(|r| &r.resources));
    let first_stage = inputs.topology.first_stage();
    let last_slot_stage = inputs.topology.last_slot_stage();
    let use_dynamic_ubos = if merged.cbuf.len() <= max_dyn_ubo
        && merged.cbuf.len() <= MAX_DYNAMIC_UBOS
    {
        !merged.cbuf.is_empty()
    } else if merged.cbuf.len() <= max_dyn_ubo.saturating_add(max_dyn_ssbo)
        && merged.cbuf.len() <= MAX_DYNAMIC_UBOS
    {
        let mut remaining = merged.cbuf.len().saturating_sub(max_dyn_ubo);
        let mut stage_masks: [(ShaderStage, u32); 5] = [
            (ShaderStage::Fragment, 0),
            (first_stage, 0),
            (last_slot_stage, 0),
            (ShaderStage::TessEval, 0),
            (ShaderStage::TessControl, 0),
        ];
        for (i, (stage, mask)) in stage_masks.iter_mut().enumerate() {
            if remaining == 0 {
                break;
            }
            if *stage == ShaderStage::Fragment && !fs_emitted {
                continue;
            }
            if i == 2 && last_slot_stage == first_stage {
                continue;
            }
            let res_opt = if *stage == ShaderStage::Fragment {
                Some(&fs_res.resources)
            } else if *stage == first_stage {
                Some(&pre.vs.resources)
            } else if *stage == last_slot_stage {
                pre.gs.as_ref().map(|r| &r.resources)
            } else if *stage == ShaderStage::TessEval {
                pre.eval.as_ref().map(|r| &r.resources)
            } else if *stage == ShaderStage::TessControl {
                pre.ctrl.as_ref().map(|r| &r.resources)
            } else {
                None
            };
            let Some(res) = res_opt else {
                continue;
            };
            let mut avail = max_stage_ssbo.saturating_sub(res.ssbos.len());
            for c in res.cbufs.iter().rev() {
                if remaining == 0 || avail == 0 {
                    break;
                }
                if c.binding < 32 && (*mask & (1u32 << c.binding)) == 0 {
                    *mask |= 1u32 << c.binding;
                    remaining = remaining.saturating_sub(1);
                    avail = avail.saturating_sub(1);
                }
            }
        }
        if remaining == 0 {
            for (stage, mask) in stage_masks {
                if mask == 0 {
                    continue;
                }
                if stage == ShaderStage::Fragment {
                    let mut cfg = fs_cfg.clone();
                    cfg.cbuf_as_ssbo_mask = mask;
                    fs_res = translate_and_validate(inputs.fs_bytecode, stage, &cfg, inputs.kept_shaders)?;
                } else if stage == first_stage {
                    let mut cfg = pre.vs_cfg.clone();
                    cfg.cbuf_as_ssbo_mask = mask;
                    pre.vs = translate_and_validate(inputs.vs_bytecode, stage, &cfg, inputs.kept_shaders)?;
                } else if stage == last_slot_stage {
                    if let Some(bc) = inputs.gs_bytecode {
                        let mut cfg = pre.gs_cfg.clone();
                        cfg.cbuf_as_ssbo_mask = mask;
                        pre.gs = Some(translate_and_validate(bc, stage, &cfg, inputs.kept_shaders)?);
                    }
                } else if stage == ShaderStage::TessEval {
                    if let Some(bc) = inputs.tes_bytecode {
                        let mut cfg = pre.eval_cfg.clone();
                        cfg.cbuf_as_ssbo_mask = mask;
                        pre.eval = Some(translate_and_validate(bc, stage, &cfg, inputs.kept_shaders)?);
                    }
                } else if stage == ShaderStage::TessControl {
                    if let Some(bc) = inputs.tcs_bytecode {
                        let mut cfg = pre.ctrl_cfg.clone();
                        cfg.cbuf_as_ssbo_mask = mask;
                        pre.ctrl = Some(translate_and_validate(bc, stage, &cfg, inputs.kept_shaders)?);
                    }
                }
                for spec in &mut merged.cbuf {
                    if spec.stage == stage && spec.slot < 32 && (mask & (1u32 << spec.slot)) != 0 {
                        spec.as_storage_buffer = true;
                    }
                }
            }
            true
        } else {
            false
        }
    } else {
        false
    };
    let spirv_set = StageSpirvSet {
        vs: &pre.vs.spirv,
        tcs: pre.ctrl.as_ref().map(|r| r.spirv.as_slice()),
        tes: pre.eval.as_ref().map(|r| r.spirv.as_slice()),
        gs: pre.gs.as_ref().map(|r| r.spirv.as_slice()),
        fs: fs_emitted.then_some(fs_res.spirv.as_slice()),
    };
    validate_graphics_subgroup_caps(&spirv_set, inputs.topology, inputs.device_limits)?;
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
    let reads_instance_id = !is_mesh
        && pre
            .vs
            .resources
            .sys_vals
            .contains(&viberden_shader::SysVal::InstanceIndex);
    let (desc_set_layout, heap_set_layout, pipeline_layout) = layouts
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .get_or_create_graphics(dev, &merged, use_dynamic_ubos, uses_heap, reads_instance_id)?;

    let (pipeline, from_cache) = create_modules_and_build_pipeline(
        dev,
        vk_pipeline_cache,
        pipeline_layout,
        &spirv_set,
        &vk_formats,
        depth_vk_format,
        inputs,
    )?;

    let whole_buffer_cbuf_count = merged.cbuf.iter().filter(|c| c.whole_buffer).count();
    let has_whole_buffer_cbuf = whole_buffer_cbuf_count > 0;
    let fixed_dynamic_set0_fast = use_dynamic_ubos
        && merged.cbuf.len() <= super::descriptors::DESC_CACHE_MAX_BUFS
        && whole_buffer_cbuf_count <= super::descriptors::PIPE_SET0_MAX_WHOLE_UBOS
        && merged.storage_img.is_empty()
        && merged.ssbo.len() <= super::descriptors::PIPE_SET0_MAX_SSBOS
        && merged.tex2d.len() <= super::descriptors::PIPE_SET0_MAX_IMGS
        && merged.tex2d.iter().all(|t| !t.is_texel_buffer);
    let fixed_dynamic_ubo_only = fixed_dynamic_set0_fast
        && !has_whole_buffer_cbuf
        && !merged.cbuf.is_empty()
        && merged.ssbo.is_empty()
        && merged.tex2d.is_empty();
    let fixed_ring_max_stage_bytes = if fixed_dynamic_set0_fast {
        merged
            .cbuf
            .iter()
            .fold(65_536_u64, |acc, c| {
                acc.saturating_add(c.min_bytes).saturating_add(1024)
            })
    } else {
        0
    };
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
        from_cache,
        is_mesh,
        has_whole_buffer_cbuf,
        fixed_dynamic_ubo_only,
        fixed_dynamic_set0_fast,
        fixed_ring_max_stage_bytes,
        fixed_ring_buf_raw: std::sync::atomic::AtomicU64::new(0),
        fixed_ring_gen: std::sync::atomic::AtomicU64::new(0),
        fixed_ring_set_raw: std::sync::atomic::AtomicU64::new(0),
        shader_names: [
            shader_name(spirv_set.vs),
            spirv_set.fs.map_or(0, shader_name),
        ],
    })
}

#[expect(
    clippy::too_many_arguments,
    clippy::too_many_lines,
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
        Option<vk::ShaderModule>,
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
    mesh_subgroup_size_32: bool,
) -> Res<(vk::Pipeline, bool)> {
    let (vert_mod, ctrl_mod, eval_mod, geom_mod, frag_mod) = mods;
    let is_mesh = matches!(topology, Maxwell3dTopology::MeshGroups { .. });
    // A mesh warp has 32 lanes and its lane exchanges name lanes by number, so the host subgroup has
    // to hold exactly those.
    let mut warp_size = [
        vk::PipelineShaderStageRequiredSubgroupSizeCreateInfo::default().required_subgroup_size(32),
        vk::PipelineShaderStageRequiredSubgroupSizeCreateInfo::default().required_subgroup_size(32),
    ];
    let [first_warp, last_warp] = &mut warp_size;
    let mut stages = Vec::with_capacity(5);
    let mut first_stage = vk::PipelineShaderStageCreateInfo::default()
        .stage(stage_to_vk_flags(topology.first_stage()))
        .module(vert_mod)
        .name(c"main");
    if is_mesh && mesh_subgroup_size_32 {
        first_stage = first_stage.push_next(first_warp);
    }
    stages.push(first_stage);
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
        let mut last_stage = vk::PipelineShaderStageCreateInfo::default()
            .stage(stage_to_vk_flags(topology.last_slot_stage()))
            .module(gm)
            .name(c"main");
        if is_mesh && mesh_subgroup_size_32 {
            last_stage = last_stage.push_next(last_warp);
        }
        stages.push(last_stage);
    }
    // VUID-VkGraphicsPipelineCreateInfo-pStages-06894: omit FRAGMENT stage when rasterizerDiscardEnable is true.
    if let Some(frag_mod) = frag_mod
        && !rasterizer_state.rasterizer_discard_enable
    {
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
        vk::DynamicState::DEPTH_BOUNDS,
    ];
    let ds = vk::PipelineDynamicStateCreateInfo::default().dynamic_states(&dyn_states);
    let mut rendering = vk::PipelineRenderingCreateInfo::default()
        .color_attachment_formats(color_vk_formats)
        .depth_attachment_format(depth_vk_format)
        .stencil_attachment_format(depth_vk_format);
    let tess_state = vk::PipelineTessellationStateCreateInfo::default()
        .patch_control_points(rasterizer_state.patch_control_points);
    let mut feedback = vk::PipelineCreationFeedback::default();
    let mut told =
        vk::PipelineCreationFeedbackCreateInfo::default().pipeline_creation_feedback(&mut feedback);
    let mut gp = vk::GraphicsPipelineCreateInfo::default()
        .stages(&stages)
        .viewport_state(&vp)
        .rasterization_state(&rs)
        .multisample_state(&ms)
        .depth_stencil_state(&depth_stencil)
        .color_blend_state(&cb)
        .dynamic_state(&ds)
        .layout(layout)
        .push_next(&mut rendering)
        .push_next(&mut told);
    if !is_mesh {
        gp = gp.vertex_input_state(&vi).input_assembly_state(&ia);
    }
    if eval_mod.is_some() {
        gp = gp.tessellation_state(&tess_state);
    }
    let since = Instant::now();
    // SAFETY: `dev` has `dynamicRendering` enabled, `vk_pipeline_cache` is internally synchronized
    // per Vulkan 1.3 spec, and all referenced slices/structs live across `vkCreateGraphicsPipelines`.
    let pipes = unsafe {
        dev.create_graphics_pipelines(vk_pipeline_cache, std::slice::from_ref(&gp), None)
    };
    note_driver_time(DriverWork::GraphicsPipeline, since);
    let pipes = pipes.map_err(|(_, e)| vk_err("vkCreateGraphicsPipelines", e))?;
    let pipe = pipes.first().copied().ok_or_else(|| {
        vk_err(
            "vkCreateGraphicsPipelines",
            vk::Result::ERROR_INITIALIZATION_FAILED,
        )
    })?;
    Ok((pipe, came_from_cache(feedback)))
}

/// What the driver is asked for on the way to a pipeline.
#[derive(Debug, Clone, Copy)]
pub(crate) enum DriverWork {
    Module,
    ComputePipeline,
    GraphicsPipeline,
}

/// `[count, microseconds, longest]` for each [`DriverWork`].
static DRIVER_TIMES: [[AtomicU64; 3]; 3] = [const { [const { AtomicU64::new(0) }; 3] }; 3];

pub(crate) fn note_driver_time(work: DriverWork, since: Instant) {
    let took = u64::try_from(since.elapsed().as_micros()).unwrap_or(u64::MAX);
    if let Some([count, sum, longest]) = DRIVER_TIMES.get(work as usize) {
        count.fetch_add(1, Ordering::Relaxed);
        sum.fetch_add(took, Ordering::Relaxed);
        longest.fetch_max(took, Ordering::Relaxed);
    }
}

/// `[count, microseconds, longest]` for shader modules, compute and graphics pipelines.
#[must_use]
pub fn global_driver_times() -> [[u64; 3]; 3] {
    DRIVER_TIMES
        .each_ref()
        .map(|work| work.each_ref().map(|n| n.load(Ordering::Relaxed)))
}

/// Whether the driver took a pipeline from the cache it was given. One that does not tell counts
/// as built.
pub(crate) fn came_from_cache(feedback: vk::PipelineCreationFeedback) -> bool {
    feedback.flags.contains(
        vk::PipelineCreationFeedbackFlags::VALID
            | vk::PipelineCreationFeedbackFlags::APPLICATION_PIPELINE_CACHE_HIT,
    )
}

pub(super) fn create_vk_pipeline_cache(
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

#[inline(always)]
fn pack_target_formats(target_formats: &[Option<(MaxwellRtFormat, bool)>]) -> u64 {
    let mut packed = 0_u64;
    for (idx, opt) in target_formats.iter().enumerate() {
        if let Some((fmt, _)) = opt {
            packed |= u64::from(*fmt as u8) << (idx * 8);
        }
    }
    packed
}

#[inline(always)]
const fn pack_pipe_misc(
    fmt_len: usize,
    topology: Maxwell3dTopology,
    emulated_d24: bool,
    depth_format: Option<MaxwellDepthFormat>,
    norm_depth: DepthState,
    norm_stencil: StencilState,
    rasterizer_state: &RasterizerState,
    eff_poly: PolygonMode,
    has_alpha_test: bool,
) -> u64 {
    let topo_code: u64 = match topology {
        Maxwell3dTopology::PointList => 0,
        Maxwell3dTopology::LineList => 1,
        Maxwell3dTopology::LineStrip => 2,
        Maxwell3dTopology::TriangleList => 3,
        Maxwell3dTopology::TriangleStrip => 4,
        Maxwell3dTopology::TriangleFan => 5,
        Maxwell3dTopology::Patches => 6,
        Maxwell3dTopology::MeshGroups { task: false } => 7,
        Maxwell3dTopology::MeshGroups { task: true } => 8,
    };
    let depth_code: u64 = match depth_format {
        None => 0,
        Some(MaxwellDepthFormat::D32SfloatS8Uint) => 1,
        Some(MaxwellDepthFormat::D24UnormS8Uint) => 2,
    };
    let depth_cmp: u64 = norm_depth.compare_op as u64;
    let cull: u64 = rasterizer_state.cull_mode as u64;
    let front: u64 = rasterizer_state.front_face as u64;
    let poly: u64 = eff_poly as u64;
    let dbias: u64 = rasterizer_state.depth_bias_mode as u64;
    let prestart: u64 = rasterizer_state.primitive_restart_mode as u64;
    let st_bits: u64 = if norm_stencil.enable {
        (norm_stencil.front.compare_op as u64)
            | ((norm_stencil.front.pass_op as u64) << 3)
            | ((norm_stencil.front.fail_op as u64) << 6)
            | ((norm_stencil.front.depth_fail_op as u64) << 9)
            | ((norm_stencil.back.compare_op as u64) << 12)
            | ((norm_stencil.back.pass_op as u64) << 15)
    } else {
        0
    };
    let flags: u64 = (emulated_d24 as u64)
        | ((norm_depth.test_enable as u64) << 1)
        | ((norm_depth.write_enable as u64) << 2)
        | ((norm_depth.bounds_test_enable as u64) << 3)
        | ((norm_stencil.enable as u64) << 4)
        | ((has_alpha_test as u64) << 5)
        | ((rasterizer_state.depth_clamp_enable as u64) << 6)
        | ((rasterizer_state.rasterizer_discard_enable as u64) << 7)
        | ((rasterizer_state.y_negate as u64) << 8)
        | ((rasterizer_state.alpha_to_coverage as u64) << 9);
    ((fmt_len as u64) & 0xFF)
        | (topo_code << 8)
        | (depth_code << 12)
        | (depth_cmp << 16)
        | (cull << 20)
        | (front << 22)
        | (poly << 24)
        | (dbias << 26)
        | (prestart << 27)
        | (flags << 32)
        | (st_bits << 42)
}

#[inline(always)]
const fn pipe_fast_slot_idx(preamble_id: u64, formats_packed: u64, misc_packed: u64) -> usize {
    let h = preamble_id
        .wrapping_mul(0x9E37_79B9_7F4A_7C15)
        ^ formats_packed.wrapping_mul(0x517C_C1B7_2722_0A95)
        ^ misc_packed.wrapping_mul(0xBF58_476D_1CE4_E5B9);
    ((h >> 54) as usize) & super::LOCAL_PIPE_FAST_MASK
}

impl Maxwell3dVkSession {
    #[inline(always)]
    pub(super) fn cached_rt_format_supports_blend(
        &mut self,
        rt_format: MaxwellRtFormat,
    ) -> Res<bool> {
        let idx = (rt_format as u32).wrapping_sub(0xC0) as usize;
        if let Some(&cached) = self.rt_format_blend_support.get(idx)
            && cached != 0
        {
            return Ok(cached == 2);
        }
        let vk_format = map_rt_format_to_vk(rt_format);
        let ctx = self.context.as_ref().ok_or_else(finished_err)?;
        let supports_blend = verify_color_target_format_supported(ctx, vk_format)?;
        if let Some(slot) = self.rt_format_blend_support.get_mut(idx) {
            *slot = if supports_blend { 2 } else { 1 };
        }
        Ok(supports_blend)
    }

    pub(super) fn cached_format_supports_storage(&mut self, vk_format: vk::Format) -> Res<bool> {
        Ok(self
            .cached_format_features(vk_format)?
            .contains(vk::FormatFeatureFlags::STORAGE_IMAGE))
    }

    /// What an image of `vk_format` can be used for.
    pub(super) fn cached_format_features(
        &mut self,
        vk_format: vk::Format,
    ) -> Res<vk::FormatFeatureFlags> {
        if let Some(&features) = self.format_features.get(&vk_format) {
            return Ok(features);
        }
        let ctx = self.context.as_ref().ok_or_else(finished_err)?;
        let (h, _) = dev_handles(ctx)?;
        // SAFETY: `h.instance` and `h.physical_device` are live Vulkan handles.
        let props = unsafe {
            h.instance
                .get_physical_device_format_properties(h.physical_device, vk_format)
        };
        let features = props.optimal_tiling_features;
        self.format_features.insert(vk_format, features);
        Ok(features)
    }

    pub(crate) fn query_standard_format_storage_support(
        &mut self,
    ) -> crate::resident_surfaces::FxHashMap<vk::Format, bool> {
        let mut out = crate::resident_surfaces::FxHashMap::default();
        for &fmt in super::formats::STANDARD_COLOR_RT_VK_FORMATS {
            let alias = crate::kepler_compute_sink::storage_image_linear_vk_format(fmt);
            if let Ok(supported) = self.cached_format_supports_storage(alias) {
                out.insert(alias, supported);
            }
        }
        out
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "internal pipeline lookup takes explicit attachment formats, shader stages, and rasterizer state"
    )]
    #[expect(
        clippy::too_many_lines,
        reason = "builds the pipeline key and handles the hit, pending and compile cases"
    )]
    #[expect(
        clippy::similar_names,
        reason = "the names that the hardware or the addresses have"
    )]
    pub(super) fn get_or_compile_pipeline_for_formats(
        &mut self,
        target_formats: &[Option<(MaxwellRtFormat, bool)>],
        depth_format: Option<MaxwellDepthFormat>,
        emulated_d24: bool,
        vs_bytecode: &[u8],
        vs_digest: Option<ShaderBytecodeDigest>,
        vs_pretranslated: Option<(&ShaderCacheKey, &Arc<TranslateResult>)>,
        tessellation: Option<Maxwell3dTessellationStages<'_>>,
        tcs_digest: Option<ShaderBytecodeDigest>,
        tes_digest: Option<ShaderBytecodeDigest>,
        gs_bytecode: Option<&[u8]>,
        gs_digest: Option<ShaderBytecodeDigest>,
        fs_bytecode: &[u8],
        fs_digest: Option<ShaderBytecodeDigest>,
        fs_pretranslated: Option<(&ShaderCacheKey, &Arc<TranslateResult>)>,
        topology: Maxwell3dTopology,
        vertex_layout: &Maxwell3dVertexLayout,
        depth_state: DepthState,
        stencil_state: StencilState,
        blend_states: &[BlendState],
        rasterizer_state: &RasterizerState,
        xfb: Option<&Arc<XfbConfig>>,
        preamble_id: u64,
    ) -> Res<super::ResolvedPipeline> {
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
        let (depth_state, stencil_state) = depth_tests_of(depth_format, depth_state, stencil_state);
        // The limits are not in the key, so a pipeline already built says nothing about them.
        validate_depth_bounds(depth_state, &self.device_limits)?;
        let fmt_len = target_formats.len();
        let norm_depth = depth_state.normalized_for_key();
        let norm_stencil = stencil_state.normalized_for_key();
        let eff_poly = effective_polygon_mode(topology, rasterizer_state.polygon_mode);
        let eff_alpha = canonical_alpha_test(rasterizer_state.alpha_test);

        // Ultra-fast direct-mapped L1 hit keyed by `preamble_id` (unique per immutable
        // `CachedDrawPreamblePayload` carrying `(vs_digest, fs_digest, vertex_layout, blend_states)`):
        // avoids blend normalization, 320-byte `RasterizerState` copies, 8-slot MRU scans, and
        // FxHashMap hashing on consecutive draws.
        let fast_eligible =
            preamble_id != 0 && tessellation.is_none() && gs_bytecode.is_none() && xfb.is_none();
        let (fast_formats_packed, fast_misc_packed, fast_idx) = if fast_eligible {
            let fp = pack_target_formats(target_formats);
            let mp = pack_pipe_misc(
                fmt_len,
                topology,
                emulated_d24,
                depth_format,
                norm_depth,
                norm_stencil,
                rasterizer_state,
                eff_poly,
                eff_alpha.is_some(),
            );
            let idx = pipe_fast_slot_idx(preamble_id, fp, mp);
            if self.pool.pipelines_evicted() == self.local_pipe_evicted_seen {
                let slot = self.local_pipe_fast[idx];
                if slot.preamble_id == preamble_id
                    && slot.formats_packed == fp
                    && slot.misc_packed == mp
                    && let Some(e) = self.local_pipeline_slab.get(slot.slab_idx as usize)
                    && e.depth_state == norm_depth
                    && e.stencil_state == norm_stencil
                    && rasterizer_state.eq_normalized(
                        &e.rasterizer_state,
                        e.rast_masks_zero,
                        eff_poly,
                        eff_alpha,
                    )
                {
                    let slab_idx = slot.slab_idx as usize;
                    self.local_pipe_hits = self.local_pipe_hits.saturating_add(1);
                    if emulated_d24 {
                        record_d24_early_z_unquantized_fallback(
                            emulated_d24,
                            depth_state,
                            rasterizer_state,
                            &mut self.d24_early_z_unquantized_fallback_count,
                            &mut self.depth_fallback_logs,
                        );
                    }
                    return Ok(super::ResolvedPipeline::Slab(slab_idx));
                }
            }
            (fp, mp, idx)
        } else {
            (0, 0, 0)
        };

        let mut formats_arr = [None; MAX_COLOR_ATTACHMENTS];
        let mut norm_blends_arr = [BlendState::default(); MAX_COLOR_ATTACHMENTS];
        for (idx, (&target, &blend)) in target_formats.iter().zip(blend_states.iter()).enumerate() {
            if let Some((rt_format, supports_blend)) = target {
                validate_rt_blend_support(blend.enable, rt_format, supports_blend)?;
            }
            if let Some(slot) = formats_arr.get_mut(idx) {
                *slot = target.map(|(rt_format, _)| rt_format);
            }
            if let Some(slot) = norm_blends_arr.get_mut(idx) {
                *slot = blend.normalized_for_key();
            }
        }
        let formats_only = formats_arr.get(..fmt_len).unwrap_or(&formats_arr);
        let norm_blends = norm_blends_arr.get(..fmt_len).unwrap_or(&norm_blends_arr);

        // Zero-alloc session-local pipeline lookup fast path for draws whose present shader stages
        // carry precomputed bytecode digests: avoids per-draw Vec allocations, TranslateConfig
        // builds, ShaderCacheKey hashing, and the shared pool mutex on hits.
        let tcs_d_eff = tessellation.and(tcs_digest);
        let tes_d_eff = tessellation.and(tes_digest);
        let gs_d_eff = gs_bytecode.and(gs_digest);
        let tess_ok = tessellation.is_none()
            || (tcs_d_eff.is_some_and(|d| d.stage == ShaderStage::TessControl)
                && tes_d_eff.is_some_and(|d| d.stage == ShaderStage::TessEval));
        let gs_ok = gs_bytecode.is_none()
            || gs_d_eff.is_some_and(|d| d.stage == topology.last_slot_stage());
        let xfb_matches = |cached: &Option<Arc<XfbConfig>>, cur: Option<&Arc<XfbConfig>>| match (
            cached.as_ref(),
            cur,
        ) {
            (None, None) => true,
            (Some(a), Some(b)) => Arc::ptr_eq(a, b) || a == b,
            _ => false,
        };
        let fast_lookup_meta = if tess_ok
            && gs_ok
            && let (Some(vs_d), Some(fs_d)) = (vs_digest, fs_digest)
            && vs_d.stage == topology.first_stage()
            && fs_d.stage == ShaderStage::Fragment
        {
            let cur_evicted = self.pool.pipelines_evicted();
            if cur_evicted != self.local_pipe_evicted_seen {
                self.local_pipeline_cache.clear();
                self.local_pipeline_slab.clear();
                self.local_pipe_fast.fill(super::LocalPipeFastSlot::EMPTY);
                self.last_draw_pipe_l0.fill(None);
                self.last_local_pipelines = [usize::MAX; 8];
                self.local_pipe_count = 0;
                self.local_pipe_evicted_seen = cur_evicted;
            }
            let mut mru_hit: Option<(usize, usize)> = None;
            for (pos, &cand_idx) in self.last_local_pipelines.iter().enumerate() {
                if cand_idx == usize::MAX {
                    break;
                }
                if let Some(e) = self.local_pipeline_slab.get(cand_idx)
                    && e.fs_digest == fs_d
                    && e.vs_digest == vs_d
                    && e.topology == topology
                    && e.depth_state == norm_depth
                    && e.stencil_state == norm_stencil
                    && e.gs_digest == gs_d_eff
                    && e.tcs_digest == tcs_d_eff
                    && e.tes_digest == tes_d_eff
                    && usize::from(e.target_format_len) == fmt_len
                    && e.target_formats.get(..fmt_len) == Some(formats_only)
                    && e.depth_format == depth_format
                    && e.emulated_d24 == emulated_d24
                    && usize::from(e.blend_state_len) == fmt_len
                    && e.blend_states.get(..fmt_len) == Some(norm_blends)
                    && rasterizer_state.eq_normalized(
                        &e.rasterizer_state,
                        e.rast_masks_zero,
                        eff_poly,
                        eff_alpha,
                    )
                    && e.vertex_layout == *vertex_layout
                    && xfb_matches(&e.xfb, xfb)
                {
                    mru_hit = Some((pos, cand_idx));
                    break;
                }
            }
            if let Some((pos, cand_idx)) = mru_hit {
                if pos > 0
                    && let Some(prefix) = self.last_local_pipelines.get_mut(..=pos)
                {
                    prefix.rotate_right(1);
                }
                if fast_eligible && let Ok(slab_u32) = u32::try_from(cand_idx) {
                    self.local_pipe_fast[fast_idx] = super::LocalPipeFastSlot {
                        preamble_id,
                        formats_packed: fast_formats_packed,
                        misc_packed: fast_misc_packed,
                        slab_idx: slab_u32,
                    };
                }
                self.local_pipe_hits = self.local_pipe_hits.saturating_add(1);
                if emulated_d24 {
                    record_d24_early_z_unquantized_fallback(
                        emulated_d24,
                        depth_state,
                        rasterizer_state,
                        &mut self.d24_early_z_unquantized_fallback_count,
                        &mut self.depth_fallback_logs,
                    );
                }
                return Ok(super::ResolvedPipeline::Slab(cand_idx));
            }
            let hash = {
                use std::hash::{Hash, Hasher};
                let mut h = crate::resident_surfaces::FxHasher::default();
                vs_d.hash(&mut h);
                tcs_d_eff.hash(&mut h);
                tes_d_eff.hash(&mut h);
                gs_d_eff.hash(&mut h);
                fs_d.hash(&mut h);
                formats_only.hash(&mut h);
                depth_format.hash(&mut h);
                emulated_d24.hash(&mut h);
                topology.hash(&mut h);
                vertex_layout.hash(&mut h);
                norm_depth.hash(&mut h);
                norm_stencil.hash(&mut h);
                norm_blends.hash(&mut h);
                rasterizer_state.hash_normalized(&mut h, eff_poly, eff_alpha);
                xfb.is_some().hash(&mut h);
                h.finish()
            };
            if let Some(bucket) = self.local_pipeline_cache.get(&hash)
                && let Some(hit_idx) = bucket.iter().find_map(|&idx| {
                    let e = self.local_pipeline_slab.get(idx)?;
                    (e.vs_digest == vs_d
                        && e.tcs_digest == tcs_d_eff
                        && e.tes_digest == tes_d_eff
                        && e.gs_digest == gs_d_eff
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
                        && rasterizer_state.eq_normalized(
                            &e.rasterizer_state,
                            e.rast_masks_zero,
                            eff_poly,
                            eff_alpha,
                        )
                        && e.vertex_layout == *vertex_layout
                        && xfb_matches(&e.xfb, xfb))
                    .then_some(idx)
                })
            {
                self.last_local_pipelines.rotate_right(1);
                self.last_local_pipelines[0] = hit_idx;
                if fast_eligible && let Ok(slab_u32) = u32::try_from(hit_idx) {
                    self.local_pipe_fast[fast_idx] = super::LocalPipeFastSlot {
                        preamble_id,
                        formats_packed: fast_formats_packed,
                        misc_packed: fast_misc_packed,
                        slab_idx: slab_u32,
                    };
                }
                self.local_pipe_hits = self.local_pipe_hits.saturating_add(1);
                if emulated_d24 {
                    record_d24_early_z_unquantized_fallback(
                        emulated_d24,
                        depth_state,
                        rasterizer_state,
                        &mut self.d24_early_z_unquantized_fallback_count,
                        &mut self.depth_fallback_logs,
                    );
                }
                return Ok(super::ResolvedPipeline::Slab(hit_idx));
            }
            let norm_rast = RasterizerState {
                polygon_mode: eff_poly,
                alpha_test: eff_alpha,
                ..*rasterizer_state
            };
            Some((
                hash,
                vs_d,
                tcs_d_eff,
                tes_d_eff,
                gs_d_eff,
                fs_d,
                norm_depth,
                norm_stencil,
                norm_rast,
            ))
        } else {
            None
        };

        let compile = || {
            self.pool.get_or_compile_with_digests(
                vs_bytecode,
                vs_digest,
                tessellation.map(|t| t.tcs_bytecode),
                tcs_d_eff,
                tessellation.map(|t| t.tes_bytecode),
                tes_d_eff,
                gs_bytecode,
                gs_d_eff,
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
            )
        };
        let pipe = if vs_pretranslated.is_some() || fs_pretranslated.is_some() {
            with_pretranslated_draw_stages(
                vs_pretranslated.map(|(k, tr)| (*k, Arc::clone(tr))),
                fs_pretranslated.map(|(k, tr)| (*k, Arc::clone(tr))),
                compile,
            )?
        } else {
            compile()?
        };
        let mut inserted_slab_idx = None;
        if let Some((hash, vs_d, tcs_d, tes_d, gs_d, fs_d, norm_depth, norm_stencil, norm_rast)) =
            fast_lookup_meta
        {
            const MAX_LOCAL_PIPE_CACHE_ENTRIES: usize = 4096;
            if self.local_pipe_count >= MAX_LOCAL_PIPE_CACHE_ENTRIES {
                self.local_pipeline_cache.clear();
                self.local_pipeline_slab.clear();
                self.local_pipe_fast.fill(super::LocalPipeFastSlot::EMPTY);
                self.last_draw_pipe_l0.fill(None);
                self.last_local_pipelines = [usize::MAX; 8];
                self.local_pipe_count = 0;
            }
            if let Ok(len_u8) = u8::try_from(fmt_len) {
                let slab_idx = self.local_pipeline_slab.len();
                let rast_masks_zero = norm_rast.tex_masks_all_zero();
                self.local_pipeline_slab.push(LocalPipelineCacheEntry {
                    vs_digest: vs_d,
                    tcs_digest: tcs_d,
                    tes_digest: tes_d,
                    gs_digest: gs_d,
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
                    rast_masks_zero,
                    xfb: xfb.cloned(),
                    pipe: Arc::clone(&pipe),
                });
                self.last_local_pipelines.rotate_right(1);
                self.last_local_pipelines[0] = slab_idx;
                if fast_eligible && let Ok(slab_u32) = u32::try_from(slab_idx) {
                    self.local_pipe_fast[fast_idx] = super::LocalPipeFastSlot {
                        preamble_id,
                        formats_packed: fast_formats_packed,
                        misc_packed: fast_misc_packed,
                        slab_idx: slab_u32,
                    };
                }
                self.local_pipeline_cache
                    .entry(hash)
                    .or_default()
                    .push(slab_idx);
                self.local_pipe_count = self.local_pipe_count.saturating_add(1);
                inserted_slab_idx = Some(slab_idx);
            }
        }
        if emulated_d24 {
            record_d24_early_z_unquantized_fallback(
                emulated_d24,
                depth_state,
                rasterizer_state,
                &mut self.d24_early_z_unquantized_fallback_count,
                &mut self.depth_fallback_logs,
            );
        }
        Ok(match inserted_slab_idx {
            Some(idx) => super::ResolvedPipeline::Slab(idx),
            None => super::ResolvedPipeline::Owned(pipe),
        })
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "internal pipeline lookup takes all optional shader stages and rasterizer state"
    )]
    pub(super) fn get_or_compile_pipeline(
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
    pub(super) fn get_or_compile_pipeline_with_xfb(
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
        let target_formats: Vec<Option<(MaxwellRtFormat, bool)>> = self
            .targets
            .iter()
            .map(|t| Some((t.rt_format, t.supports_blend)))
            .collect();
        let (depth_format, emulated_d24) = {
            let depth_ref = self.depth_target.as_ref().ok_or_else(finished_err)?;
            (depth_ref.format, depth_ref.emulated_d24_via_d32)
        };
        let resolved = self.get_or_compile_pipeline_for_formats(
            &target_formats,
            Some(depth_format),
            emulated_d24,
            vs_bytecode,
            None,
            None,
            tessellation,
            None,
            None,
            gs_bytecode,
            None,
            fs_bytecode,
            None,
            None,
            topology,
            vertex_layout,
            depth_state,
            stencil_state,
            blend_states,
            rasterizer_state,
            xfb,
            0,
        )?;
        resolved
            .into_arc(&self.local_pipeline_slab)
            .ok_or_else(finished_err)
    }
}
