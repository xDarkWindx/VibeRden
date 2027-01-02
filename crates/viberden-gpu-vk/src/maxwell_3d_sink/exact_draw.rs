//! Maxwell 3D sink entry points and the exact draw path.

use std::sync::atomic::Ordering;
use std::sync::{Arc, Mutex, mpsc};

use viberden_gpu_core::Maxwell3dReportWrite;
use viberden_gpu_core::maxwell::list_indirect::{ListDrawWords, placeholder};
use viberden_gpu_core::maxwell::{
    BlockLinearRuns, ConstantsAhead, GpuExecError, GpuMemoryBus, Maxwell3dClearSnapshot,
    Maxwell3dDrawSink, Maxwell3dDrawSnapshot, Maxwell3dRenderTarget, Maxwell3dSurfaceLayout,
    Maxwell3dVertexAttrib, Maxwell3dWindowOriginMode,
};
use viberden_hw_spec::maxwell::MaxwellRtFormat;
use viberden_policy::GpuResidencyMode;
use viberden_shader::{
    DeviceCaps as ShaderDeviceCaps, MAXWELL_HEADER_BYTES, MaxwellHeader, ShaderBytecodeDigest,
    ShaderStage, XfbConfig, XfbVarying,
};
use viberden_types::{ByteLen, ChannelHandle, GpuVAddr};

use super::VkMaxwell3dSink;
use super::bindless_heap::fetch_bindless_heap;
use super::captures::CaptureTarget;
use super::cbufs::{
    draw_stage_ssbo_cbuf_mask, fetch_all_draw_cbufs_cached, resolve_cpu_read_cbuf_mask,
    split_draw_stage_cpu_read_cbuf_mask, try_take_precomputed_draw_cbufs_ahead,
};
use super::clear::{
    clear_color_mask, clear_without_missing_aspects, slice_rt_for_clear_layer,
    slice_zeta_for_clear_layer,
};
use super::draw::LastDrawShadersCache;
use super::geometry::{fetch_draw_vertex_buffers, resolve_worker_draw_kind};
use super::image_stage::RecycledDrawScratch;
use super::mesh_programs::MeshDrawState;
use super::ranges::{PhysRangeCache, effective_mapping_epochs, gpu_ranges_alias};
use super::residency::{is_scattered_rt, is_scattered_zeta};
use super::shader_code::{empty_ampere_fragment_shader, empty_fragment_shader};
use super::ssbo_cache::record_ssbo_bind_range_cap_hit;
use super::ssbos::trim_greedy_draw_ssbos_against_non_ssbos;
use super::state::{
    DEPTH_ONLY_COLOR_FORMAT, draw_rewrites_indices, draw_topology, first_stage,
    is_emulated_topology, map_draw_alpha_test, map_draw_blend_states_into, map_draw_depth_state,
    map_draw_rasterizer_state, map_draw_scissor, map_draw_stencil_state, map_maxwell_rt_format,
    map_maxwell_vertex_format, map_maxwell_vertex_layout_for_inputs_into,
    copy_mesh_draw_command_into,
    resolve_draw_primitive_restart, resolve_draw_rasterizer_and_bias, resolve_draw_viewport,
    resolve_fixed_point_size_bits, resolve_lower_left_frag_coord_height_bits,
    validate_zeta_capabilities,
};
use super::storage_images::{
    check_cross_class_storage_image_aliases_with_extra_tex,
    fetch_all_draw_storage_images_with_gob_swap, write_storage_image_readbacks_to_bus_gob_swap,
};
use super::surface_io::{
    decode_supported_zeta_format, fetch_initial_zeta_for_draw, read_all_rt_pixels,
    rt_pixel_width_and_format, write_draw_readbacks_to_bus_gob_swap,
};
use super::target_layers::DrawnLayers;
use super::texture_cache::{ArmedRegionEpochs, WritesSeen};
use super::textures::{
    common_sample_grid, compute_integer_tex_masks, compute_sampled_buffer_tex_masks,
    compute_unnormalized_tex_masks, fetch_all_draw_textures_2d,
};
use super::worker::{
    ActiveSessionKey, CachedDrawPreamblePayload, LastDrawPreambleCache, OptionalDrawStages,
    ResidentDrawInputs, WorkerDrawReq, WorkerMsg, build_precomputed_draw_cbuf_plan,
    compute_stream_attr_ends,
};
use crate::cache_budget::CacheBudget;
use crate::maxwell_3d::{MAX_COLOR_ATTACHMENTS, Maxwell3dTopology, Vk3dPerfAtomics};
use crate::maxwell_3d_state::{BlendState, Maxwell3dSampleCount, RasterizerState, StencilState};
use crate::resident_surfaces::ranges_overlap;

/// Pairs of shaders kept with their translations. More than a scene uses: once they are too many
/// all go, and each draw looks its shaders up anew.
const MAX_DRAW_SHADERS: usize = 4096;

/// Transform feedback layout and its `(buffer, address, size)` targets.
type TransformFeedback = (Option<Arc<XfbConfig>>, Vec<CaptureTarget>);

#[derive(Debug, PartialEq, Eq)]
pub(super) struct ValidatedDrawContext {
    pub(super) rts: Vec<Option<Maxwell3dRenderTarget>>,
    pub(super) formats: Vec<MaxwellRtFormat>,
    pub(super) pixel_width: u32,
    pub(super) height: u32,
    pub(super) via_header_index: bool,
    pub(super) rasterizer_state: RasterizerState,
    pub(super) stencil_state: StencilState,
    /// The depth buffer, when the draw tests or writes it.
    pub(super) zeta: Option<viberden_gpu_core::Maxwell3dZetaTarget>,
}

/// Prepared resident draw ready for [`super::image_stage::ImageStage::resident_draw`].
/// Stored permanently inside [`super::data_image_split::ImageDrawSlot`] and mutated in place to
/// avoid per-draw ~1 KiB stack-to-heap copies and `drop_glue<Option<PreparedResidentDraw>>`.
pub(super) struct PreparedResidentDraw {
    pub(super) cmd: super::data_stage::PreparedDrawImageCmd,
    pub(super) ctx: Option<Arc<ValidatedDrawContext>>,
    pub(super) topology: Maxwell3dTopology,
    pub(super) viewport: crate::maxwell_3d::Maxwell3dViewport,
    pub(super) scissor: crate::maxwell_3d::Maxwell3dScissor,
    pub(super) depth_state: crate::maxwell_3d_state::DepthState,
    pub(super) stencil_state: crate::maxwell_3d_state::StencilState,
    pub(super) inputs: Option<ResidentDrawInputs>,
    pub(super) lower_left_frag_coord_height_bits: Option<u32>,
    pub(super) fixed_point_size_bits: Option<u32>,
    pub(super) invert_point_coord_y: bool,
    pub(super) alpha_test: Option<viberden_shader::AlphaTestConfig>,
    pub(super) cbufs: Vec<(ShaderStage, u32, super::worker::CbufData)>,
    pub(super) fetched_ssbos: super::ssbos::FetchedDrawSsbos,
    pub(super) geom: super::data_stage::PreparedDrawGeometry,
    pub(super) ext_si_formats: bool,
    pub(super) xfb_config: Option<Arc<XfbConfig>>,
    pub(super) xfb_targets: Vec<CaptureTarget>,
    pub(super) cond_seq: u64,
}

impl Default for PreparedResidentDraw {
    #[inline]
    fn default() -> Self {
        Self {
            cmd: super::data_stage::PreparedDrawImageCmd::default(),
            ctx: None,
            topology: Maxwell3dTopology::TriangleList,
            viewport: crate::maxwell_3d::Maxwell3dViewport {
                x: 0.0,
                y: 0.0,
                width: 0.0,
                height: 0.0,
                min_depth: 0.0,
                max_depth: 1.0,
            },
            scissor: crate::maxwell_3d::Maxwell3dScissor::full_target(0, 0),
            depth_state: crate::maxwell_3d_state::DepthState::default(),
            stencil_state: StencilState::default(),
            inputs: None,
            lower_left_frag_coord_height_bits: None,
            fixed_point_size_bits: None,
            invert_point_coord_y: false,
            alpha_test: None,
            cbufs: Vec::new(),
            fetched_ssbos: super::ssbos::FetchedDrawSsbos::default(),
            geom: super::data_stage::PreparedDrawGeometry::default(),
            ext_si_formats: false,
            xfb_config: None,
            xfb_targets: Vec::new(),
            cond_seq: 0,
        }
    }
}

impl PreparedResidentDraw {
    /// Drops only the lightweight `Arc`/metadata fields retained after `ImageStage::resident_draw`
    /// has moved out the data vectors, avoiding `drop_glue<Option<PreparedResidentDraw>>`.
    #[inline]
    pub(super) fn reset_after_image_draw(&mut self) {
        self.ctx = None;
        self.inputs = None;
        self.xfb_config = None;
        if !self.xfb_targets.is_empty() {
            self.xfb_targets.clear();
        }
        self.geom.op_seq = 0;
        self.cond_seq = 0;
    }
}

/// Prepared non-resident draw (used in `Exact` mode or rare scattered RT/ZETA draws).
pub(super) struct PreparedExactDraw {
    pub(super) cmd: Box<Maxwell3dDrawSnapshot>,
    pub(super) ctx: ValidatedDrawContext,
    pub(super) topology: Maxwell3dTopology,
    pub(super) viewport: crate::maxwell_3d::Maxwell3dViewport,
    pub(super) scissor: crate::maxwell_3d::Maxwell3dScissor,
    pub(super) depth_state: crate::maxwell_3d_state::DepthState,
    pub(super) blend_states: Vec<BlendState>,
    pub(super) vs: super::worker::CachedStageTranslation,
    pub(super) fs: super::worker::CachedStageTranslation,
    pub(super) opt_stages: Option<OptionalDrawStages>,
    pub(super) vertex_layout: crate::maxwell_3d::Maxwell3dVertexLayout,
    pub(super) lower_left_frag_coord_height_bits: Option<u32>,
    pub(super) fixed_point_size_bits: Option<u32>,
    pub(super) invert_point_coord_y: bool,
    pub(super) alpha_test: Option<viberden_shader::AlphaTestConfig>,
    pub(super) cbufs: Vec<(ShaderStage, u32, super::worker::CbufData)>,
    pub(super) fetched_ssbos: super::ssbos::FetchedDrawSsbos,
    pub(super) ext_si_formats: bool,
    pub(super) xfb_config: Option<Arc<XfbConfig>>,
    pub(super) xfb_targets: Vec<CaptureTarget>,
}

/// Result of [`super::data_stage::DataStage::prepare_draw_with_state_epoch`].
pub(super) enum PreparedDrawOutcome {
    Resident,
    Exact(Box<PreparedExactDraw>),
}

/// Shared read-only capabilities and sync callbacks passed into
/// [`super::data_stage::DataStage::prepare_draw_with_state_epoch`].
pub(super) struct DataDrawEnv<'a> {
    pub(super) device_local_bytes: u64,
    pub(super) demote_supported: bool,
    pub(super) dual_src_blend_supported: bool,
    pub(super) ext_si_formats: bool,
    pub(super) host_list_restart: crate::maxwell_3d_state::ListRestart,
    pub(super) synced_device_caps: &'a Mutex<Option<ShaderDeviceCaps>>,
    pub(super) sync_caps:
        &'a mut dyn FnMut(&ActiveSessionKey) -> Result<ShaderDeviceCaps, GpuExecError>,
    #[expect(
        clippy::type_complexity,
        reason = "spelled out where it is used, and nowhere else"
    )]
    pub(super) read_list_slots: &'a mut dyn FnMut(&[u32], &mut [u32]) -> Result<(), GpuExecError>,
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) struct RtAliasValidKey {
    gmmu_gen: u64,
    host_epoch: Option<u64>,
    rt_count: usize,
    rt_ranges: [Option<viberden_gpu_core::GpuVAddrRange>; MAX_COLOR_ATTACHMENTS],
    zeta_range: Option<viberden_gpu_core::GpuVAddrRange>,
}

#[cfg(test)]
pub(super) fn validate_draw_preconditions(
    cmd: &Maxwell3dDrawSnapshot,
    bus: &dyn GpuMemoryBus,
) -> Result<ValidatedDrawContext, GpuExecError> {
    let ctx = validate_draw_preconditions_into(cmd, Vec::new(), Vec::new())?;
    check_draw_target_alias(&ctx.rts, ctx.zeta, None, bus)?;
    Ok(ctx)
}

/// Rejects RTs and ZETA that share physical memory. Returns `false` without a verdict when `bus`
/// does not resolve physical ranges.
fn rt_zeta_alias_checked_by_phys(
    rts: &[Option<Maxwell3dRenderTarget>],
    zeta: Option<viberden_gpu_core::Maxwell3dZetaTarget>,
    phys_cache: &mut PhysRangeCache,
    bus: &dyn GpuMemoryBus,
) -> Result<bool, GpuExecError> {
    let mut rt_phys: Vec<Arc<[(u64, u64)]>> = Vec::with_capacity(rts.len());
    for rt in rts.iter().flatten() {
        let phys = match rt.layout {
            Maxwell3dSurfaceLayout::BlockLinear {
                block_height_log2,
                block_depth_log2: block_depth_log2 @ 1..,
            } if rt.depth <= 1 => {
                // The slices of a volume take turns in memory without sharing any.
                let (width, format) = rt_pixel_width_and_format(rt)?;
                let row_bytes = width.saturating_mul(format.bytes_per_pixel());
                let runs = BlockLinearRuns::new(
                    row_bytes,
                    rt.height,
                    1,
                    block_height_log2,
                    block_depth_log2,
                )?;
                phys_cache.resolve_runs(rt.address, runs, bus)?
            }
            _ => phys_cache.resolve(rt.range.gpu_va(), rt.range.len(), bus)?,
        };
        if phys.is_empty() {
            return Ok(false);
        }
        if rt_phys.iter().any(|prev| ranges_overlap(prev, &phys)) {
            return Err(GpuExecError::InvalidSurface("maxwell3d_mrt_rt_overlap"));
        }
        rt_phys.push(phys);
    }
    if let Some(z) = zeta {
        let z_phys = phys_cache.resolve(z.range.gpu_va(), z.range.len(), bus)?;
        if z_phys.is_empty() {
            return Ok(false);
        }
        if rt_phys.iter().any(|rt| ranges_overlap(rt, &z_phys)) {
            return Err(GpuExecError::InvalidSurface("maxwell3d_rt_zeta_overlap"));
        }
    }
    Ok(true)
}

fn check_rt_zeta_backing_alias(
    rts: &[Option<Maxwell3dRenderTarget>],
    zeta: Option<viberden_gpu_core::Maxwell3dZetaTarget>,
    bus: &dyn GpuMemoryBus,
) -> Result<(), GpuExecError> {
    for (i, rt) in rts.iter().enumerate() {
        let Some(rt) = rt else {
            continue;
        };
        for prev in rts.get(..i).unwrap_or(&[]).iter().flatten() {
            if gpu_ranges_alias(prev.range, rt.range, bus)? {
                return Err(GpuExecError::InvalidSurface("maxwell3d_mrt_rt_overlap"));
            }
        }
    }
    if let Some(z) = zeta {
        for rt in rts.iter().flatten() {
            if gpu_ranges_alias(rt.range, z.range, bus)? {
                return Err(GpuExecError::InvalidSurface("maxwell3d_rt_zeta_overlap"));
            }
        }
    }
    Ok(())
}

fn validate_draw_preconditions_into(
    cmd: &Maxwell3dDrawSnapshot,
    mut rts: Vec<Option<Maxwell3dRenderTarget>>,
    mut formats: Vec<MaxwellRtFormat>,
) -> Result<ValidatedDrawContext, GpuExecError> {
    rts.clear();
    formats.clear();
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
    // Hardware skips fragment execution (and writes no color outputs) when the pixel stage is
    // disabled, even if prior color targets remain configured in `RT_CONTROL` (e.g. Z-prepass or
    // shadow passes). Treat those draws as depth/targetless so stale RTs stay untouched.
    let has_color = cmd.fragment_program.enabled && cmd.render_targets.iter().any(Option::is_some);
    if cmd.render_targets.len() > MAX_COLOR_ATTACHMENTS || !cmd.vertex_program.enabled {
        return Err(GpuExecError::UnsupportedOp {
            op: "maxwell3d_draw_unsupported_mode",
        });
    }
    let mut target_dims: Option<(u32, u32)> = None;
    let color_slots = if has_color {
        cmd.render_targets.as_slice()
    } else {
        &[]
    };
    for opt_rt in color_slots {
        if let Some(rt) = *opt_rt {
            let (w, raw_format) = rt_pixel_width_and_format(&rt)?;
            let format = raw_format.effective_with_framebuffer_srgb(cmd.framebuffer_srgb);
            target_dims = Some(match target_dims {
                None => (w, rt.height),
                Some((w0, h0)) => (w0.min(w), h0.min(rt.height)),
            });
            rts.push(Some(rt));
            formats.push(format);
        } else {
            // Hardware ignores disabled/null RT slots inside RT_CONTROL; Vulkan dynamic rendering
            // binds VK_NULL_HANDLE with an empty color write mask at the same slot index.
            rts.push(None);
            formats.push(map_maxwell_rt_format(DEPTH_ONLY_COLOR_FORMAT)?);
        }
    }
    if !has_color {
        let dims = if let Some(zeta) = cmd.zeta {
            Some((zeta.width, zeta.height))
        } else {
            resolve_targetless_draw_dims(cmd).or_else(|| {
                let mut rt_dims: Option<(u32, u32)> = None;
                for rt in cmd.render_targets.iter().flatten() {
                    if let Ok((w, _)) = rt_pixel_width_and_format(rt) {
                        rt_dims = Some(match rt_dims {
                            None => (w, rt.height),
                            Some((w0, h0)) => (w0.min(w), h0.min(rt.height)),
                        });
                    }
                }
                rt_dims
            })
        };
        let Some((w, h)) = dims.or_else(|| {
            (!cmd.rasterize_enable && cmd.transform_feedback.is_some()).then_some((1, 1))
        }) else {
            return Err(GpuExecError::InvalidSurface(
                "maxwell3d_draw_without_targets",
            ));
        };
        target_dims = Some((w, h));
        // The pipeline keeps one color target, masked out by the blend state.
        formats.push(map_maxwell_rt_format(DEPTH_ONLY_COLOR_FORMAT)?);
    }
    let (mut pixel_width, mut height) =
        target_dims.ok_or(GpuExecError::InvalidSurface("maxwell3d_draw_missing_rt"))?;
    let need_depth = cmd.depth_state.test_enable
        || cmd.depth_state.write_enable
        || cmd.depth_state.bounds_test_enable;
    let need_stencil = stencil_state.enable;
    let zeta_checked = if need_depth || need_stencil {
        let z = cmd
            .zeta
            .ok_or(GpuExecError::InvalidSurface("maxwell3d_missing_zeta"))?;
        let _ = validate_zeta_capabilities(z.format, need_depth, need_stencil)?;
        if z.width == 0 || z.height == 0 {
            return Err(GpuExecError::InvalidSurface("maxwell3d_zeta_dims_mismatch"));
        }
        pixel_width = pixel_width.min(z.width);
        height = height.min(z.height);
        Some(z)
    } else {
        None
    };

    Ok(ValidatedDrawContext {
        rts,
        formats,
        pixel_width,
        height,
        via_header_index,
        rasterizer_state,
        stencil_state,
        zeta: zeta_checked,
    })
}

/// Rejects a draw whose targets share memory.
///
/// Only for the targets the draw uses: a game often leaves the ones of another pass bound next to
/// its own, over memory it has reused since, and hardware does not touch a target that the fragment
/// program has no output for.
fn check_draw_target_alias(
    rts: &[Option<Maxwell3dRenderTarget>],
    zeta_checked: Option<viberden_gpu_core::Maxwell3dZetaTarget>,
    mut alias_cache: Option<(&mut Vec<RtAliasValidKey>, &mut PhysRangeCache)>,
    bus: &dyn GpuMemoryBus,
) -> Result<(), GpuExecError> {
    // Check pairwise physical aliasing among active RTs and ZETA. When mapping epochs are
    // available, memoize validated `(rt_ranges, zeta_range)` tuples (8-entry LRU) and resolve
    // each unique range at most once through `PhysRangeCache` on a miss.
    let active_rt_count = rts.iter().flatten().count();
    let need_alias_check = active_rt_count > 1 || (active_rt_count > 0 && zeta_checked.is_some());
    if need_alias_check {
        let mut cache_hit = false;
        let cache_key = if let Some((ref mut cache, _)) = alias_cache
            && rts.len() <= MAX_COLOR_ATTACHMENTS
            && let (Some(gmmu_gen), host_epoch) = effective_mapping_epochs(bus)
        {
            let mut rt_ranges = [None; MAX_COLOR_ATTACHMENTS];
            for (dst, opt_rt) in rt_ranges.iter_mut().zip(rts.iter()) {
                *dst = opt_rt.map(|rt| rt.range);
            }
            let key = RtAliasValidKey {
                gmmu_gen,
                host_epoch,
                rt_count: rts.len(),
                rt_ranges,
                zeta_range: zeta_checked.map(|z| z.range),
            };
            if let Some(pos) = cache.iter().position(|k| *k == key) {
                if pos > 0 {
                    let entry = cache.remove(pos);
                    cache.insert(0, entry);
                }
                cache_hit = true;
            }
            Some(key)
        } else {
            None
        };
        if !cache_hit {
            let mut checked = false;
            if let Some((_, ref mut phys_cache)) = alias_cache {
                checked = rt_zeta_alias_checked_by_phys(rts, zeta_checked, phys_cache, bus)?;
            }
            // A bus without physical ranges (e.g. trace replay) resolves to nothing, and nothing
            // never overlaps: compare its backing ranges instead of passing by default.
            if !checked {
                check_rt_zeta_backing_alias(rts, zeta_checked, bus)?;
            }
            if let (Some((ref mut cache, _)), Some(key)) = (alias_cache, cache_key) {
                cache.insert(0, key);
                cache.truncate(8);
            }
        }
    }
    Ok(())
}

/// Derives offscreen render dimensions for a legal targetless 3D draw (no color RTs and no ZETA,
/// e.g. rasterizer discard or SSBO/storage-image-only VS/FS draws on Tegra/Switch hardware).
/// Returns `None` only when rasterization is enabled and all clip/viewport/scissor rects are empty.
fn resolve_targetless_draw_dims(cmd: &Maxwell3dDrawSnapshot) -> Option<(u32, u32)> {
    const MAX_TARGETLESS_DIM: u32 = 16_384;
    if cmd.surface_clip.width > 0 && cmd.surface_clip.height > 0 {
        let w = u32::from(cmd.surface_clip.x)
            .saturating_add(u32::from(cmd.surface_clip.width))
            .clamp(1, MAX_TARGETLESS_DIM);
        let h = u32::from(cmd.surface_clip.y)
            .saturating_add(u32::from(cmd.surface_clip.height))
            .clamp(1, MAX_TARGETLESS_DIM);
        return Some((w, h));
    }
    if cmd.viewport.clip.width > 0 && cmd.viewport.clip.height > 0 {
        let w = u32::from(cmd.viewport.clip.x)
            .saturating_add(u32::from(cmd.viewport.clip.width))
            .clamp(1, MAX_TARGETLESS_DIM);
        let h = u32::from(cmd.viewport.clip.y)
            .saturating_add(u32::from(cmd.viewport.clip.height))
            .clamp(1, MAX_TARGETLESS_DIM);
        return Some((w, h));
    }
    if cmd.scissor.enabled
        && cmd.scissor.max_x > cmd.scissor.min_x
        && cmd.scissor.max_y > cmd.scissor.min_y
    {
        let w = u32::from(cmd.scissor.max_x).clamp(1, MAX_TARGETLESS_DIM);
        let h = u32::from(cmd.scissor.max_y).clamp(1, MAX_TARGETLESS_DIM);
        return Some((w, h));
    }
    if !cmd.rasterize_enable {
        return Some((1, 1));
    }
    None
}

impl Maxwell3dDrawSink for VkMaxwell3dSink {
    fn clear(
        &mut self,
        cmd: &Maxwell3dClearSnapshot,
        bus: &mut dyn GpuMemoryBus,
    ) -> Result<(), GpuExecError> {
        self.image.step_rdc_capture();
        self.data.caches_used_since_sync = true;
        if usize::from(cmd.rt_index) >= MAX_COLOR_ATTACHMENTS {
            return Err(GpuExecError::UnsupportedOp {
                op: "maxwell3d_clear_unsupported_mode",
            });
        }
        let mut cmd = clear_without_missing_aspects(cmd)?;
        let req_mask = clear_color_mask(&cmd);
        let any_color = req_mask != 0;
        let any_ds = cmd.clear_z || cmd.clear_s;
        if !any_color && !any_ds {
            return Ok(());
        }
        let color_is_volume = any_color
            && cmd.rt.is_some_and(|rt| {
                rt.is_volume
                    && rt.depth > 1
                    && matches!(
                        rt.layout,
                        Maxwell3dSurfaceLayout::BlockLinear {
                            block_depth_log2, ..
                        } if block_depth_log2 > 0
                    )
            });
        let ds_is_volume = any_ds
            && cmd.zeta.is_some_and(|z| {
                z.is_volume
                    && z.depth > 1
                    && matches!(
                        z.layout,
                        Maxwell3dSurfaceLayout::BlockLinear {
                            block_depth_log2, ..
                        } if block_depth_log2 > 0
                    )
            });
        if color_is_volume || ds_is_volume {
            if any_color && cmd.rt.is_some_and(|rt| cmd.layer >= rt.depth.max(1)) {
                cmd.clear_r = false;
                cmd.clear_g = false;
                cmd.clear_b = false;
                cmd.clear_a = false;
            }
            if any_ds && cmd.zeta.is_some_and(|z| cmd.layer >= z.depth.max(1)) {
                cmd.clear_z = false;
                cmd.clear_s = false;
            }
            if clear_color_mask(&cmd) == 0 && !cmd.clear_z && !cmd.clear_s {
                return Ok(());
            }
            if self.image.config.residency_mode != GpuResidencyMode::Exact {
                let mut phys = Vec::new();
                if clear_color_mask(&cmd) != 0
                    && let Some(rt) = cmd.rt
                {
                    let r = self.image.phys_range_cache.resolve(
                        rt.range.gpu_va(),
                        rt.range.len(),
                        bus,
                    )?;
                    phys.extend_from_slice(&r);
                }
                if (cmd.clear_z || cmd.clear_s)
                    && let Some(z) = cmd.zeta
                {
                    let r = self.image.phys_range_cache.resolve(
                        z.range.gpu_va(),
                        z.range.len(),
                        bus,
                    )?;
                    phys.extend_from_slice(&r);
                }
                if !phys.is_empty() {
                    let _ = self
                        .land_handle()
                        .land_overlapping_phys_ranges(&phys, bus)?;
                }
            }
            return self
                .image
                .exact_clear_slice(&cmd, u32::from(cmd.layer), bus);
        }
        if cmd.layer != 0 {
            if any_color {
                let rt = cmd
                    .rt
                    .ok_or(GpuExecError::InvalidSurface("maxwell3d_clear_missing_rt"))?;
                if let Some(sliced_rt) = slice_rt_for_clear_layer(&rt, cmd.layer)? {
                    cmd.rt = Some(sliced_rt);
                } else {
                    cmd.clear_r = false;
                    cmd.clear_g = false;
                    cmd.clear_b = false;
                    cmd.clear_a = false;
                }
            }
            if any_ds {
                let zeta = cmd
                    .zeta
                    .ok_or(GpuExecError::InvalidSurface("maxwell3d_missing_zeta"))?;
                if let Some(sliced_zeta) = slice_zeta_for_clear_layer(&zeta, cmd.layer)? {
                    cmd.zeta = Some(sliced_zeta);
                } else {
                    cmd.clear_z = false;
                    cmd.clear_s = false;
                }
            }
            cmd.layer = 0;
            if clear_color_mask(&cmd) == 0 && !cmd.clear_z && !cmd.clear_s {
                return Ok(());
            }
        }
        if self.image.config.residency_mode != GpuResidencyMode::Exact {
            let scattered = (clear_color_mask(&cmd) != 0
                && cmd.rt.as_ref().is_some_and(is_scattered_rt))
                || ((cmd.clear_z || cmd.clear_s)
                    && cmd.zeta.as_ref().is_some_and(is_scattered_zeta));
            if !scattered {
                let work_seqs = self.data.alloc_image_work_seqs();
                return self.resident_clear(&cmd, work_seqs, bus);
            }
            self.land_handle().land_all_dirty_surfaces(bus)?;
        }
        self.image.exact_clear(&cmd, bus)
    }

    fn barrier(&mut self, method: u16) -> Result<(), GpuExecError> {
        let Some(kind) = super::data_image_split::classify_graphics_barrier(method) else {
            return Ok(());
        };
        if self.image.config.residency_mode != GpuResidencyMode::Exact
            && self.image.worker.is_some()
        {
            self.image
                .send_async_worker_msg(WorkerMsg::GraphicsBarrier(kind))?;
        }
        Ok(())
    }

    fn select_zpass_counter(&mut self, counter: Option<ChannelHandle>) -> Result<(), GpuExecError> {
        self.image.send_zpass_selection(counter)
    }

    fn clear_zpass_counter(&mut self, counter: ChannelHandle) -> Result<(), GpuExecError> {
        self.image.send_async_zpass_clear(counter)
    }

    fn write_report(
        &mut self,
        report: &Maxwell3dReportWrite,
        bus: &mut dyn GpuMemoryBus,
    ) -> Result<(), GpuExecError> {
        self.data.caches_used_since_sync = true;
        self.write_report_in_order(report, bus)
    }

    fn notify_inline_cbuf_writes(&mut self, writes: &[(u64, &[u8])]) {
        if self.image.perf.timing_enabled() {
            self.image
                .perf
                .d2i_inline_writes
                .fetch_add(writes.len() as u64, Ordering::Relaxed);
            for &(pa, bytes) in writes {
                let len = bytes.len() as u64;
                if len == 0 {
                    continue;
                }
                if self.image.texture_cache.overlaps_cached_phys_span(pa, len) {
                    self.image
                        .perf
                        .d2i_inline_on_tex
                        .fetch_add(1, Ordering::Relaxed);
                    self.image
                        .perf
                        .d2i_inline_on_tex_bytes
                        .fetch_add(len, Ordering::Relaxed);
                }
                if self
                    .image
                    .descriptor_pool_cache
                    .overlaps_cached_phys_span(pa, len)
                {
                    self.image
                        .perf
                        .d2i_inline_on_desc
                        .fetch_add(1, Ordering::Relaxed);
                    self.image
                        .perf
                        .d2i_inline_on_desc_bytes
                        .fetch_add(len, Ordering::Relaxed);
                }
            }
        }
        self.data.cbuf_read_cache.on_inline_cbuf_writes(writes);
        self.image.image_inline_page_epochs.record_writes(writes);
        self.data.ssbo_content_cache.on_inline_cbuf_writes(writes);
        self.data.geom_buffer_cache.on_inline_cbuf_writes(writes);
    }

    fn notify_i2m_writes(&mut self, writes: &[(u64, u64)]) {
        if !self.image.perf.timing_enabled() {
            return;
        }
        self.image
            .perf
            .d2i_i2m_writes
            .fetch_add(writes.len() as u64, Ordering::Relaxed);
        for &(pa, len) in writes {
            if len == 0 {
                continue;
            }
            if self.image.texture_cache.overlaps_cached_phys_span(pa, len) {
                self.image
                    .perf
                    .d2i_i2m_on_tex
                    .fetch_add(1, Ordering::Relaxed);
                self.image
                    .perf
                    .d2i_i2m_on_tex_bytes
                    .fetch_add(len, Ordering::Relaxed);
            }
            if self
                .image
                .descriptor_pool_cache
                .overlaps_cached_phys_span(pa, len)
            {
                self.image
                    .perf
                    .d2i_i2m_on_desc
                    .fetch_add(1, Ordering::Relaxed);
                self.image
                    .perf
                    .d2i_i2m_on_desc_bytes
                    .fetch_add(len, Ordering::Relaxed);
            }
        }
    }

    fn on_cpu_memory_sync(&mut self) {
        if !self.data.caches_used_since_sync {
            return;
        }
        self.data.caches_used_since_sync = false;
        let next_seq = self.data.submit_seq.wrapping_add(1).max(1);
        self.data.submit_seq = next_seq;
        self.image.submit_seq = next_seq;
        self.data.ssbo_content_cache.on_submit_boundary();
        self.data.cbuf_read_cache.on_submit_boundary();
        self.data.geom_buffer_cache.on_submit_boundary();
        self.image.descriptor_pool_cache.on_submit_boundary();
    }

    fn snapshot_list_words(
        &mut self,
        slot: u32,
        gpu_va: GpuVAddr,
        count: u8,
        draw_words: Option<ListDrawWords>,
        bus: &mut dyn GpuMemoryBus,
    ) -> Result<(), GpuExecError> {
        self.data.caches_used_since_sync = true;
        self.snapshot_list_words_inner(slot, gpu_va, count, draw_words, bus)
    }

    fn land_list_words(
        &mut self,
        dst_va: GpuVAddr,
        slot: u32,
        first_word: u8,
        count: u8,
        bus: &mut dyn GpuMemoryBus,
    ) -> Result<(), GpuExecError> {
        self.data.caches_used_since_sync = true;
        self.land_list_words_inner(dst_va, slot, first_word, count, bus)
    }

    fn read_list_slots(
        &mut self,
        slots: &[u32],
        out_words: &mut [u32],
    ) -> Result<(), GpuExecError> {
        self.read_list_slots_inner(slots, out_words)
    }

    fn draw(
        &mut self,
        cmd: &Maxwell3dDrawSnapshot,
        bus: &mut dyn GpuMemoryBus,
    ) -> Result<(), GpuExecError> {
        self.draw_with_state_epoch(cmd, 0, bus)
    }

    fn offer_constants(&mut self, ahead: &mut Option<Box<ConstantsAhead>>) {
        std::mem::swap(&mut self.data.constants, ahead);
    }

    #[expect(
        clippy::too_many_lines,
        reason = "orchestrates full Maxwell 3D draw validation, shader cache, resource fetch, and worker submit"
    )]
    fn draw_with_state_epoch(
        &mut self,
        cmd: &Maxwell3dDrawSnapshot,
        state_epoch: u64,
        bus: &mut dyn GpuMemoryBus,
    ) -> Result<(), GpuExecError> {
        let t_data_ph = self.image.perf.start_timer();
        self.image.step_rdc_capture();
        let device_local_bytes = self.image.sync_device_local_bytes();
        // Handle rare `sync_device_caps` before worker spawn cleanly (never spawn eagerly on
        // failing preconditions or before the first draw chooses its depth format).
        if cmd.transform_feedback.is_some() && !self.data.device_caps_synced {
            let target_key = ActiveSessionKey::from_slice(
                1,
                1,
                &[MaxwellRtFormat::A8B8G8R8Unorm],
                None,
                Maxwell3dSampleCount::S1,
            );
            self.sync_device_caps(&target_key)?;
        }
        let demote_supported = self.image.demote_supported.load(Ordering::Acquire);
        let dual_src_blend_supported = self.image.dual_src_blend_supported.load(Ordering::Acquire);
        let ext_si_formats = self
            .image
            .storage_image_extended_formats_supported
            .load(Ordering::Acquire);
        let host_list_restart = self.host_list_restart();
        let mut resident_slot = PreparedResidentDraw::default();
        let outcome = {
            let mut result = None;
            for attempt in 0..2 {
                let pending_caps_target = std::cell::Cell::new(None::<ActiveSessionKey>);
                let synced_caps = Arc::clone(&self.image.synced_device_caps);
                let worker_tx_shared = Arc::clone(&self.image.worker_tx_shared);
                let image_device_caps_synced = &mut self.image.device_caps_synced;
                let image_last_vk_error = &mut self.image.last_vk_error;
                let mut sync_caps =
                    |target: &ActiveSessionKey| -> Result<ShaderDeviceCaps, GpuExecError> {
                        if let Some(caps) = *synced_caps
                            .lock()
                            .unwrap_or_else(std::sync::PoisonError::into_inner)
                        {
                            *image_device_caps_synced = true;
                            return Ok(caps);
                        }
                        if let Some(tx) = worker_tx_shared
                            .lock()
                            .unwrap_or_else(std::sync::PoisonError::into_inner)
                            .clone()
                        {
                            let (reply_tx, reply_rx) = mpsc::sync_channel(1);
                            tx.send(WorkerMsg::QueryDeviceCaps(Box::new(
                                super::worker::QueryDeviceCapsMsg {
                                    target: *target,
                                    reply: reply_tx,
                                },
                            )))
                            .map_err(|_| GpuExecError::InvalidSurface("vk_worker_disconnected"))?;
                            let caps = reply_rx
                                .recv()
                                .map_err(|_| {
                                    GpuExecError::InvalidSurface("vk_worker_disconnected")
                                })?
                                .map_err(|e| super::vk_err_to_exec_err(&e))?;
                            *image_device_caps_synced = true;
                            return Ok(caps);
                        }
                        pending_caps_target.set(Some(*target));
                        Err(GpuExecError::InvalidSurface("vk_caps_need_worker_spawn"))
                    };
                let list_slots_for_read = self.image.worker.as_ref().map(|w| w.tx.clone());
                let pending_async_for_read = Arc::clone(&self.image.pending_async);
                let mut read_list_slots = |slots: &[u32],
                                           out_words: &mut [u32]|
                 -> Result<(), GpuExecError> {
                    let need = slots
                        .len()
                        .saturating_mul(viberden_gpu_core::maxwell::SLOT_WORDS as usize);
                    if out_words.len() < need {
                        return Err(GpuExecError::InvalidSurface(
                            "list_slot_readback_buffer_too_small",
                        ));
                    }
                    if slots.is_empty() {
                        return Ok(());
                    }
                    let Some(ref tx) = list_slots_for_read else {
                        return Err(GpuExecError::InvalidSurface("vk_worker_unavailable"));
                    };
                    pending_async_for_read.flush_with_tx(tx)?;
                    let (reply_tx, reply_rx) = mpsc::sync_channel(1);
                    tx.send(WorkerMsg::ReadListSlots(Box::new(
                        super::worker::ReadListSlotsMsg {
                            slots: slots.to_vec(),
                            reply: reply_tx,
                        },
                    )))
                    .map_err(|_| GpuExecError::InvalidSurface("vk_worker_disconnected"))?;
                    let words = reply_rx
                        .recv()
                        .map_err(|_| GpuExecError::InvalidSurface("vk_worker_disconnected"))?
                        .map_err(|e| super::vk_err_to_exec_err(&e))?;
                    let (Some(out), Some(words)) = (out_words.get_mut(..need), words.get(..need))
                    else {
                        return Err(GpuExecError::InvalidSurface("list_slot_readback_short"));
                    };
                    out.copy_from_slice(words);
                    Ok(())
                };
                let mut env = DataDrawEnv {
                    device_local_bytes,
                    demote_supported,
                    dual_src_blend_supported,
                    ext_si_formats,
                    host_list_restart,
                    synced_device_caps: &synced_caps,
                    sync_caps: &mut sync_caps,
                    read_list_slots: &mut read_list_slots,
                };
                match self.data.prepare_draw_with_state_epoch(
                    cmd,
                    state_epoch,
                    &mut env,
                    &mut resident_slot,
                    bus,
                ) {
                    Ok(o) => {
                        result = Some(o);
                        break;
                    }
                    Err(err) => {
                        if attempt == 0
                            && let Some(target_key) = pending_caps_target.get()
                        {
                            self.sync_device_caps(&target_key)?;
                            continue;
                        }
                        *image_last_vk_error = None;
                        return Err(err);
                    }
                }
            }
            match result {
                Some(o) => o,
                None => return Err(GpuExecError::InvalidSurface("vk_caps_need_worker_spawn")),
            }
        };
        Vk3dPerfAtomics::add_ns_opt(&self.data.perf.data_phase_ns, t_data_ph);
        let t_img_ph = self.image.perf.start_timer();
        let res = match outcome {
            PreparedDrawOutcome::Resident => {
                if resident_slot.ctx.is_none() {
                    return Err(GpuExecError::InvalidSurface("missing_prepared_resident_draw"));
                }
                let mut recycled = RecycledDrawScratch::default();
                let res = self.image.resident_draw(&mut resident_slot, &mut recycled, bus);
                self.data.recycle_draw_scratch(&mut recycled);
                res
            }
            PreparedDrawOutcome::Exact(op) => {
                if self.image.config.residency_mode != GpuResidencyMode::Exact {
                    self.image.cached_land_handle.land_all_dirty_surfaces(bus)?;
                }

                self.image.run_exact_draw(*op, bus)
            }
        };
        Vk3dPerfAtomics::add_ns_opt(&self.image.perf.image_phase_ns, t_img_ph);
        if res.is_ok() && self.image.last_vk_error.is_none() {
            self.data.last_vk_error = None;
        }
        res
    }
}

impl super::data_stage::DataStage {
    #[expect(
        clippy::too_many_lines,
        reason = "orchestrates full Maxwell 3D draw validation, shader cache, and Data-phase resource prep"
    )]
    #[expect(
        clippy::similar_names,
        reason = "stage prefixes vs, tcs, tes, gs and fs are the names used across the backend"
    )]
    pub(super) fn prepare_draw_with_state_epoch(
        &mut self,
        cmd: &Maxwell3dDrawSnapshot,
        state_epoch: u64,
        env: &mut DataDrawEnv<'_>,
        out_resident: &mut PreparedResidentDraw,
        bus: &mut dyn GpuMemoryBus,
    ) -> Result<PreparedDrawOutcome, GpuExecError> {
        let t_draw_entry = self.perf.start_timer();
        if !self.draw_scratch_pool.is_empty() {
            self.prime_draw_scratch();
        }
        self.caches_used_since_sync = true;
        if env.device_local_bytes != self.last_device_local_bytes {
            self.last_device_local_bytes = env.device_local_bytes;
            self.ssbo_content_cache.budget =
                CacheBudget::ssbos_from_device_local(env.device_local_bytes);
            self.geom_buffer_cache.budget =
                CacheBudget::geom_from_device_local(env.device_local_bytes);
        }
        if !self.device_caps_synced
            && let Some(caps) = *env
                .synced_device_caps
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
        {
            self.apply_device_caps(caps);
        }
        // SL-5: check indirect draw eligibility on the raw snapshot *before* `copy_mesh_draw_command_into`
        // zeroes `vertex_first`. If non-indexed draw parameters carry placeholders that cannot
        // draw indirectly (non-mesh instanced, quads/emulated topology, XFB, non-resident mode,
        // or mixed/unheld slot), read the slot(s) back once and substitute concrete values.
        let concretized_cmd: Option<Box<Maxwell3dDrawSnapshot>>;
        let mut indirect_indexed_slot: Option<u32> = None;
        let mut indirect_array_slot: Option<u32> = None;
        let cmd = if cmd.index_buffer.is_none()
            && let Some(slot) = self
                .list_slots
                .draw_slot(cmd.vertex_count, cmd.vertex_first)
        {
            let is_mesh = cmd.mesh.is_some();
            let can_indirect = self.config.residency_mode == GpuResidencyMode::Resident
                && self.list_slots.is_held(slot)
                && self.list_slots.draw_words(slot).is_some_and(|dw| {
                    cmd.vertex_count == placeholder(slot, u32::from(dw.count))
                        && cmd.vertex_first == placeholder(slot, u32::from(dw.first))
                })
                && cmd.transform_feedback.is_none()
                && (is_mesh
                    || (cmd.instance_count == 1
                        && cmd.base_instance == 0
                        && !draw_rewrites_indices(cmd, env.host_list_restart)));
            if can_indirect {
                indirect_array_slot = Some(slot);
                cmd
            } else {
                let mut patched = Box::new(cmd.clone());
                for parameter in [&mut patched.vertex_count, &mut patched.vertex_first] {
                    if viberden_gpu_core::maxwell::list_indirect::is_placeholder(*parameter) {
                        let mut words =
                            [0_u32; viberden_gpu_core::maxwell::list_indirect::SLOT_WORDS as usize];
                        (env.read_list_slots)(
                            &[viberden_gpu_core::maxwell::list_indirect::placeholder_slot(
                                *parameter,
                            )],
                            &mut words,
                        )?;
                        let word = words
                            .get(viberden_gpu_core::maxwell::list_indirect::placeholder_word(
                                *parameter,
                            ) as usize);
                        *parameter = *word.ok_or(GpuExecError::InvalidSurface("list_slot_word"))?;
                    }
                }
                self.list_slots
                    .readbacks_back
                    .fetch_add(1, Ordering::Relaxed);
                concretized_cmd = Some(patched);
                concretized_cmd.as_deref().unwrap_or(cmd)
            }
        } else if let Some(ib) = cmd.index_buffer
            && let Some(slot) = self.list_slots.indexed_draw_slot(
                ib.count,
                cmd.instance_count,
                ib.first,
                cmd.base_vertex,
                cmd.base_instance,
            )
        {
            let can_indirect = self.config.residency_mode == GpuResidencyMode::Resident
                && self.list_slots.is_held(slot)
                && ib.count == placeholder(slot, 0)
                && cmd.instance_count == placeholder(slot, 1)
                && ib.first == placeholder(slot, 2)
                && cmd.base_vertex.cast_unsigned() == placeholder(slot, 3)
                && cmd.base_instance == placeholder(slot, 4)
                && cmd.transform_feedback.is_none()
                && cmd.mesh.is_none()
                && (ib.format_bytes == 2 || ib.format_bytes == 4)
                && !draw_rewrites_indices(cmd, env.host_list_restart);
            if can_indirect {
                indirect_indexed_slot = Some(slot);
                cmd
            } else {
                let mut patched = Box::new(cmd.clone());
                let mut words =
                    [0_u32; viberden_gpu_core::maxwell::list_indirect::SLOT_WORDS as usize];
                let mut loaded_slot: Option<u32> = None;
                let mut resolve_param = |val: &mut u32| -> Result<(), GpuExecError> {
                    if viberden_gpu_core::maxwell::list_indirect::is_placeholder(*val) {
                        let s = viberden_gpu_core::maxwell::list_indirect::placeholder_slot(*val);
                        if loaded_slot != Some(s) {
                            (env.read_list_slots)(&[s], &mut words)?;
                            loaded_slot = Some(s);
                        }
                        let w = viberden_gpu_core::maxwell::list_indirect::placeholder_word(*val)
                            as usize;
                        *val = *words
                            .get(w)
                            .ok_or(GpuExecError::InvalidSurface("list_slot_word"))?;
                    }
                    Ok(())
                };
                if let Some(ref mut pib) = patched.index_buffer {
                    resolve_param(&mut pib.count)?;
                    resolve_param(&mut pib.first)?;
                }
                resolve_param(&mut patched.instance_count)?;
                let mut bv = patched.base_vertex.cast_unsigned();
                resolve_param(&mut bv)?;
                patched.base_vertex = bv.cast_signed();
                resolve_param(&mut patched.base_instance)?;
                self.list_slots
                    .readbacks_back
                    .fetch_add(1, Ordering::Relaxed);
                concretized_cmd = Some(patched);
                concretized_cmd.as_deref().unwrap_or(cmd)
            }
        } else {
            cmd
        };
        if cmd.mesh.is_some() {
            if cmd.transform_feedback.is_some() {
                return Err(GpuExecError::UnsupportedOp {
                    op: "maxwell3d_mesh_transform_feedback",
                });
            }
            if cmd.tcs_program.enabled {
                return Err(GpuExecError::UnsupportedOp {
                    op: "maxwell3d_mesh_with_tessellation_control",
                });
            }
            let mut mesh_box = match self.scratch_mesh_cmd.take() {
                Some(mut existing) => {
                    copy_mesh_draw_command_into(&mut existing, cmd);
                    existing
                }
                None => {
                    let mut fresh = Box::new(cmd.clone());
                    copy_mesh_draw_command_into(&mut fresh, cmd);
                    fresh
                }
            };
            if indirect_array_slot.is_some() {
                indirect_array_slot = self
                    .list_slots
                    .draw_slot(mesh_box.vertex_count, mesh_box.vertex_first);
            }
            let res = self.prepare_draw_with_state_epoch_body(
                &mesh_box,
                state_epoch,
                indirect_indexed_slot,
                indirect_array_slot,
                t_draw_entry,
                env,
                out_resident,
                bus,
            );
            mesh_box.vertex_streams.clear();
            mesh_box.vertex_attribs.clear();
            self.scratch_mesh_cmd = Some(mesh_box);
            return res;
        }
        self.prepare_draw_with_state_epoch_body(
            cmd,
            state_epoch,
            indirect_indexed_slot,
            indirect_array_slot,
            t_draw_entry,
            env,
            out_resident,
            bus,
        )
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "inner body separated from boxed mesh/concretized wrappers to keep stack frame small"
    )]
    #[expect(
        clippy::too_many_lines,
        reason = "preamble fast path and full draw setup share scratch recycling"
    )]
    fn prepare_draw_with_state_epoch_body(
        &mut self,
        cmd: &Maxwell3dDrawSnapshot,
        state_epoch: u64,
        indirect_indexed_slot: Option<u32>,
        indirect_array_slot: Option<u32>,
        t_draw_entry: Option<std::time::Instant>,
        env: &mut DataDrawEnv<'_>,
        out_resident: &mut PreparedResidentDraw,
        bus: &mut dyn GpuMemoryBus,
    ) -> Result<PreparedDrawOutcome, GpuExecError> {
        // Fast paths cover vertex+fragment and pure mesh+fragment draws (validating the 80-byte
        // mesh primitive header via `CbufReadCache`); optional stages (TCS/TES/GS/Task) take the
        // full path.
        let has_opt_stages = cmd.has_optional_shader_stages();
        let has_xfb = cmd.transform_feedback.is_some();
        if !has_opt_stages
            && !has_xfb
            && state_epoch != 0
            && self.config.residency_mode == GpuResidencyMode::Resident
            && let Some(mut cached) = self.draw_preambles.take(state_epoch)
        {
            let cur_demote = env.demote_supported;
            let cur_dual_src_sup = env.dual_src_blend_supported;
            let ep = bus.bus_epoch_snapshot(true);
            let mapping_ok = if ep.gmmu_raw.is_some()
                && ep.gmmu_raw == cached.last_raw_gmmu
                && ep.host_raw == cached.last_raw_host
            {
                true
            } else {
                let (cur_gmmu, cur_host) = effective_mapping_epochs(bus);
                let ok = cur_gmmu == Some(cached.gmmu_gen) && cur_host == cached.host_epoch;
                if ok {
                    cached.last_raw_gmmu = ep.gmmu_raw;
                    cached.last_raw_host = ep.host_raw;
                }
                ok
            };
            let mesh_ok = cached.mesh_registers == cmd.mesh
                && match cmd.mesh {
                    None => true,
                    Some(reg) => match reg.primitive_header {
                        None => cached.mesh_primitive_header == [0u8; MAXWELL_HEADER_BYTES],
                        Some(va) => {
                            if let Some(data) = self.cbuf_read_cache.read_span_slice_fast(
                                va,
                                MAXWELL_HEADER_BYTES,
                                bus,
                            ) {
                                data == cached.mesh_primitive_header
                            } else {
                                let mut hdr = [0u8; MAXWELL_HEADER_BYTES];
                                bus.read_gpu(va, &mut hdr).is_ok()
                                    && hdr == cached.mesh_primitive_header
                            }
                        }
                    },
                };
            let hit = mapping_ok
                && mesh_ok
                && cached.is_ampere == cmd.is_ampere_shader
                && cached.device_caps_synced == self.device_caps_synced
                && cached.demote == cur_demote
                && cached.dual_src_supported == cur_dual_src_sup;
            let mem_ok = if hit {
                let cur_global = ep.global;
                let cur_armed = ep.armed;
                let shaders_armed =
                    cached.armed_invalidation_epoch.is_some() || cur_armed.is_none();
                if !shaders_armed {
                    false
                } else if (cached.global_write_epoch.is_some()
                    && cached.global_write_epoch == cur_global)
                    || (cached.armed_invalidation_epoch.is_some()
                        && cur_armed == cached.armed_invalidation_epoch)
                {
                    cached.global_write_epoch = cur_global;
                    true
                } else if !cached.vs_region_epochs.is_empty()
                    && cached.vs_region_epochs.is_valid(bus)
                    && (!cached.fs_enabled
                        || (!cached.fs_region_epochs.is_empty()
                            && cached.fs_region_epochs.is_valid(bus)))
                {
                    cached.global_write_epoch = cur_global;
                    if cached.armed_invalidation_epoch.is_some() {
                        cached.armed_invalidation_epoch = cur_armed;
                    }
                    true
                } else {
                    let vs_ok = bus.region_write_epoch_for_gpu_range(
                        GpuVAddr::new(cached.vs_va),
                        ByteLen::new(cached.vs_len),
                    ) == Some(cached.vs_region_epoch);
                    let fs_ok = !cached.fs_enabled
                        || bus.region_write_epoch_for_gpu_range(
                            GpuVAddr::new(cached.fs_va),
                            ByteLen::new(cached.fs_len),
                        ) == Some(cached.fs_region_epoch);
                    if vs_ok && fs_ok {
                        cached.global_write_epoch = cur_global;
                        true
                    } else {
                        false
                    }
                }
            } else {
                false
            };
            if mem_ok
                && ((cached.with_tables[0].is_none() && cached.with_tables[1].is_none())
                    || self.has_jump_tables(cmd, &cached.with_tables, bus))
                && let Some(payload_arc) = cached.payload.as_ref().map(Arc::clone)
            {
                let mut blend_override: Option<Vec<BlendState>> = None;
                let mut blend_compatible = true;
                if cmd.blend_states != cached.base_guest_blends {
                    if cmd.blend_states == cached.last_guest_blends
                        && !cached.override_blends.is_empty()
                    {
                        let mut bo = std::mem::take(&mut self.scratch_blend_states);
                        bo.clear();
                        bo.extend_from_slice(&cached.override_blends);
                        blend_override = Some(bo);
                    } else {
                        // If any RT's color_write_mask flipped between 0 and non-zero, `ctx.rts`
                        // binding/unbinding may change; miss preamble to rebuild `ctx` soundly.
                        let write_mask_zero_same = cmd
                            .blend_states
                            .iter()
                            .zip(cached.base_guest_blends.iter())
                            .all(|(cur, base)| {
                                (cur.color_write_mask == 0) == (base.color_write_mask == 0)
                            });
                        if write_mask_zero_same {
                            let mut mapped = std::mem::take(&mut self.scratch_blend_states);
                            mapped.clear();
                            let map_res = if cached.ctx.rts.is_empty() {
                                mapped.push(BlendState {
                                    color_write_mask: 0,
                                    ..BlendState::default()
                                });
                                Ok(())
                            } else {
                                map_draw_blend_states_into(cmd, cached.ctx.rts.len(), &mut mapped)
                                    .map(|()| {
                                        for (opt_rt, blend) in
                                            cached.ctx.rts.iter().zip(mapped.iter_mut())
                                        {
                                            if opt_rt.is_none() {
                                                *blend = BlendState {
                                                    color_write_mask: 0,
                                                    ..BlendState::default()
                                                };
                                            }
                                        }
                                    })
                            };
                            match map_res {
                                Ok(()) => {
                                    let new_dual = mapped
                                        .iter()
                                        .copied()
                                        .any(crate::maxwell_3d::blend_state_uses_dual_source);
                                    if new_dual == cached.wants_dual_src {
                                        cached.last_guest_blends = cmd.blend_states;
                                        cached.override_blends.clear();
                                        cached.override_blends.extend_from_slice(&mapped);
                                        blend_override = Some(mapped);
                                    } else {
                                        self.scratch_blend_states = mapped;
                                        blend_compatible = false;
                                    }
                                }
                                Err(e) => {
                                    self.scratch_blend_states = mapped;
                                    self.keep_draw_preamble(cached);
                                    return Err(e);
                                }
                            }
                        } else {
                            blend_compatible = false;
                        }
                    }
                }
                let mut ds_compatible = true;
                if blend_compatible
                    && (cmd.depth_state != cached.last_guest_depth_state
                        || cmd.stencil_enable != cached.last_guest_stencil_enable
                        || cmd.stencil_state != cached.last_guest_stencil_state)
                {
                    let mut new_stencil =
                        match map_draw_stencil_state(cmd.stencil_enable, cmd.stencil_state) {
                            Ok(s) => s,
                            Err(e) => {
                                if let Some(bo) = blend_override {
                                    self.scratch_blend_states = bo;
                                }
                                self.keep_draw_preamble(cached);
                                return Err(e);
                            }
                        };
                    if new_stencil.enable
                        && let Some(zeta) = cmd.zeta
                    {
                        match decode_supported_zeta_format(zeta.format) {
                            Ok(fmt) => {
                                if !fmt.has_stencil() {
                                    new_stencil.enable = false;
                                }
                            }
                            Err(e) => {
                                if let Some(bo) = blend_override {
                                    self.scratch_blend_states = bo;
                                }
                                self.keep_draw_preamble(cached);
                                return Err(e);
                            }
                        }
                    }
                    let need_depth = cmd.depth_state.test_enable
                        || cmd.depth_state.write_enable
                        || cmd.depth_state.bounds_test_enable;
                    let need_zeta = need_depth || new_stencil.enable;
                    if need_zeta != cached.ctx.zeta.is_some() {
                        ds_compatible = false;
                    } else {
                        if need_zeta
                            && let Some(z) = cmd.zeta
                            && let Err(e) =
                                validate_zeta_capabilities(z.format, need_depth, new_stencil.enable)
                        {
                            if let Some(bo) = blend_override {
                                self.scratch_blend_states = bo;
                            }
                            self.keep_draw_preamble(cached);
                            return Err(e);
                        }
                        match map_draw_depth_state(cmd.depth_state) {
                            Ok(new_depth) => {
                                cached.depth_state = new_depth;
                                cached.stencil_state = new_stencil;
                                cached.last_guest_depth_state = cmd.depth_state;
                                cached.last_guest_stencil_enable = cmd.stencil_enable;
                                cached.last_guest_stencil_state = cmd.stencil_state;
                            }
                            Err(e) => {
                                if let Some(bo) = blend_override {
                                    self.scratch_blend_states = bo;
                                }
                                self.keep_draw_preamble(cached);
                                return Err(e);
                            }
                        }
                    }
                }
                if blend_compatible && ds_compatible {
                    if cmd.instance_count == 0 {
                        if let Some(bo) = blend_override {
                            self.scratch_blend_states = bo;
                        }
                        self.keep_draw_preamble(cached);
                        return Err(GpuExecError::InvalidSurface("maxwell3d_zero_instances"));
                    }
                    let topology = match draw_topology(cmd) {
                        Ok(t) => t,
                        Err(e) => {
                            if let Some(bo) = blend_override {
                                self.scratch_blend_states = bo;
                            }
                            self.keep_draw_preamble(cached);
                            return Err(e);
                        }
                    };
                    if cmd.viewport != cached.last_guest_viewport {
                        match resolve_draw_viewport(cmd, cached.ctx.pixel_width, cached.ctx.height)
                        {
                            Ok(vp) => {
                                cached.viewport = vp;
                                cached.last_guest_viewport = cmd.viewport;
                            }
                            Err(e) => {
                                if let Some(bo) = blend_override {
                                    self.scratch_blend_states = bo;
                                }
                                self.keep_draw_preamble(cached);
                                return Err(e);
                            }
                        }
                    }
                    if cmd.scissor != cached.last_guest_scissor {
                        match map_draw_scissor(
                            cmd.scissor,
                            cmd.window_origin,
                            cmd.surface_clip,
                            cached.ctx.pixel_width,
                            cached.ctx.height,
                        ) {
                            Ok(sc) => {
                                cached.scissor = sc;
                                cached.last_guest_scissor = cmd.scissor;
                            }
                            Err(e) => {
                                if let Some(bo) = blend_override {
                                    self.scratch_blend_states = bo;
                                }
                                self.keep_draw_preamble(cached);
                                return Err(e);
                            }
                        }
                    }
                    // The restart, cull/front-face, and polygon-offset bias follow the draw, not
                    // the register state the preamble is keyed on.
                    let host_restart = env.host_list_restart;
                    let cull_bias_changed = cmd.cull_test_enable != cached.last_cull_test_enable
                        || cmd.front_face != cached.last_front_face
                        || cmd.cull_face != cached.last_cull_face
                        || cmd.polygon_offset != cached.last_polygon_offset;
                    if cull_bias_changed
                        || topology != cached.last_topology
                        || resolve_draw_primitive_restart(cmd, host_restart)
                            != Ok(cached.base_rasterizer_state.primitive_restart_mode)
                    {
                        let fresh_base_rs = if cull_bias_changed {
                            match map_draw_rasterizer_state(
                                cmd.cull_test_enable,
                                cmd.cull_face,
                                cmd.front_face,
                                cmd.window_origin,
                                cmd.viewport.clip.clip_control,
                            ) {
                                Ok(rs) => rs,
                                Err(e) => {
                                    if let Some(bo) = blend_override {
                                        self.scratch_blend_states = bo;
                                    }
                                    self.keep_draw_preamble(cached);
                                    return Err(e);
                                }
                            }
                        } else {
                            cached.base_rasterizer_state
                        };
                        let fp = if topology != cached.last_topology {
                            resolve_fixed_point_size_bits(
                                topology,
                                cmd,
                                &payload_arc.vs_tr.resources.output_attrs,
                            )
                        } else {
                            cached.fixed_point_size_bits
                        };
                        match resolve_draw_rasterizer_and_bias(
                            cmd,
                            topology,
                            &fresh_base_rs,
                            fp,
                            cached.invert_point_coord_y,
                            cached.alpha_test,
                            cached.lower_left_frag_coord_height_bits,
                            host_restart,
                        ) {
                            Ok((rs, db)) => {
                                cached.last_topology = topology;
                                cached.fixed_point_size_bits = fp;
                                cached.base_rasterizer_state = rs;
                                cached.depth_bias = db;
                                cached.last_cull_test_enable = cmd.cull_test_enable;
                                cached.last_front_face = cmd.front_face;
                                cached.last_cull_face = cmd.cull_face;
                                cached.last_polygon_offset = cmd.polygon_offset;
                            }
                            Err(e) => {
                                if let Some(bo) = blend_override {
                                    self.scratch_blend_states = bo;
                                }
                                self.keep_draw_preamble(cached);
                                return Err(e);
                            }
                        }
                    }
                    self.local_shader_tr_hits = self.local_shader_tr_hits.wrapping_add(2);
                    if self.local_shader_tr_hits & 255 == 0 {
                        self.perf.shader_tr_hits.fetch_add(256, Ordering::Relaxed);
                    }
                    let t_cbuf = self.perf.start_timer();
                    self.ssbo_content_cache.sync_landed_ssbos(bus);
                    let mut cbufs = std::mem::take(&mut self.scratch_cbufs);
                    let mut cbuf_ids = std::mem::take(&mut self.scratch_cbuf_ids);
                    let mut resident_ubos = std::mem::take(&mut self.scratch_resident_ubos);
                    let vs_cpu_mask = resolve_cpu_read_cbuf_mask(
                        payload_arc.vs_cpu_read_cbuf_fixed,
                        payload_arc.vs_cpu_read_uses_bindless,
                        cmd.bindless_texture_cb_slot,
                    );
                    let fs_cpu_mask = resolve_cpu_read_cbuf_mask(
                        payload_arc.fs_cpu_read_cbuf_fixed,
                        payload_arc.fs_cpu_read_uses_bindless,
                        cmd.bindless_texture_cb_slot,
                    );
                    let fast_taken_res = if let Some((ahead, shared)) =
                        Self::constants_of_draw(&mut self.constants, &self.config.constants)
                    {
                        try_take_precomputed_draw_cbufs_ahead(
                            &payload_arc.cbuf_plan,
                            payload_arc.cbuf_plan_ahead_len,
                            &mut cached.matched_const_needs,
                            cmd,
                            (Some(cached.gmmu_gen), cached.host_epoch),
                            vs_cpu_mask,
                            fs_cpu_mask,
                            payload_arc.vs_ssbo_cbuf_mask,
                            payload_arc.fs_ssbo_cbuf_mask,
                            bus,
                            &mut self.cbuf_read_cache,
                            Some((
                                &mut self.ssbo_content_cache,
                                &self.dirty_surfaces,
                                &mut resident_ubos,
                            )),
                            &self.zero_cbuf_bindings,
                            &mut cbufs,
                            &mut cbuf_ids,
                            ahead,
                            shared,
                        )
                    } else {
                        Ok(super::cbufs::PrecomputedCbufTake::Fallback)
                    };
                    let (fast_taken, cbuf_res) = match fast_taken_res {
                        Ok(super::cbufs::PrecomputedCbufTake::AllFast) => (true, Ok(())),
                        Ok(super::cbufs::PrecomputedCbufTake::Rescued) => (false, Ok(())),
                        Ok(super::cbufs::PrecomputedCbufTake::Fallback) => (
                            false,
                            fetch_all_draw_cbufs_cached(
                                &payload_arc.vs_tr,
                                &payload_arc.fs_tr,
                                None,
                                cmd,
                                vs_cpu_mask,
                                fs_cpu_mask,
                                bus,
                                &mut self.cbuf_read_cache,
                                Some((
                                    &mut self.ssbo_content_cache,
                                    &self.dirty_surfaces,
                                    &mut resident_ubos,
                                )),
                                &self.zero_cbuf_bindings,
                                &mut cbufs,
                                &mut cbuf_ids,
                                Self::constants_of_draw(&mut self.constants, &self.config.constants),
                            ),
                        ),
                        Err(e) => (false, Err(e)),
                    };
                    Vk3dPerfAtomics::add_ns_opt(&self.perf.draw_cbuf_ns, t_cbuf);
                    if let Err(e) = cbuf_res {
                        self.scratch_cbuf_ids = cbuf_ids;
                        self.scratch_resident_ubos = resident_ubos;
                        self.scratch_cbufs = cbufs;
                        if let Some(bo) = blend_override {
                            self.scratch_blend_states = bo;
                        }
                        self.keep_draw_preamble(cached);
                        return Err(e);
                    }
                    let has_ro_plan = !payload_arc.ro_ssbo_plan.is_empty();
                    let memo_hit = if has_ro_plan {
                        self.try_fetch_draw_ro_ssbos_by_windows(
                            &payload_arc.ro_ssbo_plan,
                            &cbufs,
                            &cbuf_ids,
                            cmd.native_root_tables.as_deref(),
                            fast_taken.then_some(ep),
                            &mut cached.ro_ssbo_l0,
                            bus,
                        )
                    } else {
                        None
                    };
                    self.scratch_cbuf_ids = cbuf_ids;
                    self.scratch_resident_ubos = resident_ubos;
                    let memo_hit_ok = memo_hit.is_some();
                    let mut fetched_ssbos = if let Some(hit) = memo_hit {
                        self.local_draw_ssbo_memo_hits =
                            self.local_draw_ssbo_memo_hits.wrapping_add(1);
                        if self.local_draw_ssbo_memo_hits & 63 == 0 {
                            self.perf
                                .draw_ssbo_memo_hits
                                .fetch_add(64, Ordering::Relaxed);
                        }
                        hit
                    } else {
                        if has_ro_plan {
                            self.perf
                                .draw_ssbo_memo_misses
                                .fetch_add(1, Ordering::Relaxed);
                        }
                        let res = self.fetch_draw_ssbos_recorded(
                            payload_arc.vs_tr.stage,
                            &payload_arc.vs_tr.resources.ssbos,
                            &payload_arc.fs_tr.resources.ssbos,
                            None,
                            &cbufs,
                            cmd.native_root_tables.as_deref(),
                            true,
                            bus,
                        );
                        match res {
                            Ok(s) => {
                                if has_ro_plan {
                                    self.record_ro_ssbo_windows_from_fetched(&s);
                                }
                                s
                            }
                            Err(e) => {
                                self.scratch_cbufs = cbufs;
                                if let Some(bo) = blend_override {
                                    self.scratch_blend_states = bo;
                                }
                                self.keep_draw_preamble(cached);
                                return Err(e);
                            }
                        }
                    };
                    record_ssbo_bind_range_cap_hit(
                        fetched_ssbos.any_cap_hit,
                        &mut self.ssbo_bind_range_cap_hits,
                        &mut self.ssbo_cap_logs,
                    );
                    let ext_si_formats = env.ext_si_formats;
                    Vk3dPerfAtomics::add_ns_opt(&self.perf.draw_pre_ns, t_draw_entry);
                    let geom_shared_ep =
                        (fast_taken && (memo_hit_ok || !has_ro_plan)).then_some(ep);
                    if let Err(e) = self.prepare_resident_draw_geometry_into(
                        cmd,
                        &payload_arc.vertex_layout,
                        Some(&payload_arc.stream_attr_ends),
                        indirect_indexed_slot,
                        indirect_array_slot,
                        host_restart,
                        geom_shared_ep,
                        bus,
                        &mut out_resident.geom,
                    ) {
                        self.scratch_cbufs = cbufs;
                        self.recycle_fetched_ssbos(fetched_ssbos);
                        if let Some(bo) = blend_override {
                            self.scratch_blend_states = bo;
                        }
                        self.keep_draw_preamble(cached);
                        return Err(e);
                    }
                    if let Err(e) = self.prepare_resident_draw_tex_handles(
                        cmd,
                        cached.ctx.via_header_index,
                        &payload_arc.vs_tr.resources.textures_2d,
                        &payload_arc.fs_tr.resources.textures_2d,
                        &cbufs,
                        &mut out_resident.geom.tex_handles,
                        bus,
                    ) {
                        self.scratch_vertex_buffers =
                            std::mem::take(&mut out_resident.geom.vertex_buffers);
                        self.scratch_resident_vbs =
                            std::mem::take(&mut out_resident.geom.resident_vbs);
                        self.scratch_cbufs = cbufs;
                        self.recycle_fetched_ssbos(fetched_ssbos);
                        if let Some(bo) = blend_override {
                            self.scratch_blend_states = bo;
                        }
                        self.keep_draw_preamble(cached);
                        return Err(e);
                    }
                    if let Err(e) = self.finalize_resident_draw_data(
                        cmd,
                        &cached.ctx,
                        cached.depth_state,
                        cached.stencil_state,
                        &cbufs,
                        &mut fetched_ssbos,
                        &[],
                        &mut out_resident.geom,
                        bus,
                    ) {
                        self.scratch_tex_handles_vs =
                            std::mem::take(&mut out_resident.geom.tex_handles.vs);
                        self.scratch_tex_handles_fs =
                            std::mem::take(&mut out_resident.geom.tex_handles.fs);
                        self.scratch_vertex_buffers =
                            std::mem::take(&mut out_resident.geom.vertex_buffers);
                        self.scratch_resident_vbs =
                            std::mem::take(&mut out_resident.geom.resident_vbs);
                        self.scratch_cbufs = cbufs;
                        self.recycle_fetched_ssbos(fetched_ssbos);
                        if let Some(bo) = blend_override {
                            self.scratch_blend_states = bo;
                        }
                        self.keep_draw_preamble(cached);
                        return Err(e);
                    }
                    out_resident.cmd.fill_from_snapshot(
                        cmd,
                        !payload_arc.vs_tr.resources.storage_images.is_empty()
                            || !payload_arc.fs_tr.resources.storage_images.is_empty(),
                    );
                    out_resident.ctx = Some(Arc::clone(&cached.ctx));
                    out_resident.topology = topology;
                    out_resident.viewport = cached.viewport;
                    out_resident.scissor = cached.scissor;
                    out_resident.depth_state = cached.depth_state;
                    out_resident.stencil_state = cached.stencil_state;
                    out_resident.inputs = Some(ResidentDrawInputs::Cached {
                        payload: payload_arc,
                        blend_override,
                        base_rasterizer_state: cached.base_rasterizer_state,
                        depth_bias: cached.depth_bias,
                    });
                    out_resident.lower_left_frag_coord_height_bits =
                        cached.lower_left_frag_coord_height_bits;
                    out_resident.fixed_point_size_bits = cached.fixed_point_size_bits;
                    out_resident.invert_point_coord_y = cached.invert_point_coord_y;
                    out_resident.alpha_test = cached.alpha_test;
                    out_resident.cbufs = cbufs;
                    out_resident.fetched_ssbos = fetched_ssbos;
                    out_resident.ext_si_formats = ext_si_formats;
                    out_resident.xfb_config = None;
                    if !out_resident.xfb_targets.is_empty() {
                        out_resident.xfb_targets.clear();
                    }
                    out_resident.cond_seq = 0;
                    self.keep_draw_preamble(cached);
                    return Ok(PreparedDrawOutcome::Resident);
                }
                if let Some(bo) = blend_override {
                    self.scratch_blend_states = bo;
                }
            }
            self.recycle_missed_preamble(cached);
        }
        let mut ctx = validate_draw_preconditions_into(
            cmd,
            std::mem::take(&mut self.scratch_ctx_rts),
            std::mem::take(&mut self.scratch_ctx_formats),
        )?;

        let topology = draw_topology(cmd)?;
        let (xfb_config, mut xfb_targets) = decode_maxwell_transform_feedback(cmd, topology)?;
        let viewport = resolve_draw_viewport(cmd, ctx.pixel_width, ctx.height)?;
        let scissor = map_draw_scissor(
            cmd.scissor,
            cmd.window_origin,
            cmd.surface_clip,
            ctx.pixel_width,
            ctx.height,
        )?;
        let depth_state = map_draw_depth_state(cmd.depth_state)?;
        let mut blend_states = std::mem::take(&mut self.scratch_blend_states);
        blend_states.clear();
        if ctx.rts.is_empty() {
            blend_states.push(BlendState {
                color_write_mask: 0,
                ..BlendState::default()
            });
        } else {
            map_draw_blend_states_into(cmd, ctx.rts.len(), &mut blend_states)?;
            for (opt_rt, blend) in ctx.rts.iter().zip(blend_states.iter_mut()) {
                if opt_rt.is_none() {
                    *blend = BlendState {
                        color_write_mask: 0,
                        ..BlendState::default()
                    };
                }
            }
        }

        let t_sh = self.perf.start_timer();
        let invert_point_coord_y = !cmd.point_sprite_origin_top;
        let alpha_test = map_draw_alpha_test(cmd.alpha_test)?;
        let wants_dual_src = blend_states
            .iter()
            .copied()
            .any(crate::maxwell_3d::blend_state_uses_dual_source);
        if !self.device_caps_synced
            && let Some(caps) = *env
                .synced_device_caps
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
        {
            self.apply_device_caps(caps);
        }
        if xfb_config.is_some() && !self.device_caps_synced {
            let target_key = ActiveSessionKey::from_slice(
                ctx.pixel_width,
                ctx.height,
                &ctx.formats,
                None,
                Maxwell3dSampleCount::S1,
            );
            let caps = (env.sync_caps)(&target_key)?;
            self.apply_device_caps(caps);
        }
        let y_negate = cmd.window_origin.mode == Maxwell3dWindowOriginMode::LowerLeft;
        let cur_demote = env.demote_supported;
        let cur_dual_src_sup = env.dual_src_blend_supported;
        let (cur_sh_gmmu, cur_sh_host) = effective_mapping_epochs(bus);
        let sh_writes_seen = WritesSeen::now(bus);
        let cur_sh_global = bus.global_write_epoch();
        let cur_sh_armed = bus.armed_invalidation_epoch();
        let vertex_input_types = build_vertex_input_types_from_attribs(&cmd.vertex_attribs);
        let sh_pair_key = {
            use std::hash::{Hash, Hasher};
            let mut h = crate::resident_surfaces::FxHasher::default();
            ctx.formats.hash(&mut h);
            vertex_input_types.hash(&mut h);
            cmd.viewport_swizzle_raw.hash(&mut h);
            cmd.depth_mode_minus_one_to_one.hash(&mut h);
            y_negate.hash(&mut h);
            invert_point_coord_y.hash(&mut h);
            alpha_test.hash(&mut h);
            cmd.mandated_early_z.hash(&mut h);
            cmd.user_clip_enable.hash(&mut h);
            wants_dual_src.hash(&mut h);
            ctx.via_header_index.hash(&mut h);
            cmd.is_ampere_shader.hash(&mut h);
            cmd.mesh.hash(&mut h);
            xfb_config.hash(&mut h);
            (
                cmd.vertex_program.gpu_va.get(),
                if cmd.fragment_program.enabled {
                    cmd.fragment_program.gpu_va.get()
                } else {
                    0
                },
                h.finish(),
            )
        };
        let sh_mru_hit = if !has_opt_stages
            && let Some(gmmu_gen) = cur_sh_gmmu
            && let Some(m) = self.draw_shaders_cache.get_mut(&sh_pair_key)
            && m.vs_va == cmd.vertex_program.gpu_va.get()
            && m.fs_enabled == cmd.fragment_program.enabled
            && (!m.fs_enabled || m.fs_va == cmd.fragment_program.gpu_va.get())
            && m.is_ampere == cmd.is_ampere_shader
            && m.gmmu_gen == gmmu_gen
            && m.host_epoch == cur_sh_host
            && usize::from(m.fmt_len) == ctx.formats.len()
            && m.formats.get(..usize::from(m.fmt_len)) == Some(ctx.formats.as_slice())
            && m.viewport_swizzle_raw == cmd.viewport_swizzle_raw
            && m.depth_mode_minus_one_to_one == cmd.depth_mode_minus_one_to_one
            && m.y_negate == y_negate
            && m.invert_point_coord_y == invert_point_coord_y
            && m.alpha_test == alpha_test
            && m.mandated_early_z == cmd.mandated_early_z
            && m.user_clip_enable == cmd.user_clip_enable
            && m.wants_dual_src == wants_dual_src
            && m.linked_tsc == ctx.via_header_index
            && m.demote == cur_demote
            && m.dual_src_supported == cur_dual_src_sup
            && m.device_caps_synced == self.device_caps_synced
            && m.vertex_input_types == vertex_input_types
            && m.xfb_config == xfb_config
            && m.mesh_registers == cmd.mesh
            && match cmd.mesh {
                None => true,
                Some(reg) => match reg.primitive_header {
                    None => m.mesh_primitive_header == [0u8; MAXWELL_HEADER_BYTES],
                    Some(va) => {
                        if let Some(data) = self
                            .cbuf_read_cache
                            .read_span_slice_fast(va, MAXWELL_HEADER_BYTES, bus)
                        {
                            data == m.mesh_primitive_header
                        } else {
                            let mut hdr = [0u8; MAXWELL_HEADER_BYTES];
                            bus.read_gpu(va, &mut hdr).is_ok() && hdr == m.mesh_primitive_header
                        }
                    }
                },
            }
        {
            let shaders_armed = m.armed_invalidation_epoch.is_some() || cur_sh_armed.is_none();
            let mem_ok = if !shaders_armed {
                false
            } else if (m.global_write_epoch.is_some() && m.global_write_epoch == cur_sh_global)
                || (m.armed_invalidation_epoch.is_some()
                    && cur_sh_armed == m.armed_invalidation_epoch)
            {
                true
            } else if !m.vs_region_epochs.is_empty()
                && m.vs_region_epochs.is_valid(bus)
                && (!m.fs_enabled
                    || (!m.fs_region_epochs.is_empty() && m.fs_region_epochs.is_valid(bus)))
            {
                m.global_write_epoch = cur_sh_global;
                if m.armed_invalidation_epoch.is_some() {
                    m.armed_invalidation_epoch = cur_sh_armed;
                }
                true
            } else {
                let vs_ok = bus.region_write_epoch_for_gpu_range(
                    GpuVAddr::new(m.vs_va),
                    ByteLen::new(m.vs_len),
                ) == Some(m.vs_region_epoch);
                let fs_ok = !m.fs_enabled
                    || bus.region_write_epoch_for_gpu_range(
                        GpuVAddr::new(m.fs_va),
                        ByteLen::new(m.fs_len),
                    ) == Some(m.fs_region_epoch);
                if (vs_ok && fs_ok) || m.has_same_pages(bus) {
                    m.global_write_epoch = cur_sh_global;
                    if m.armed_invalidation_epoch.is_some() {
                        m.armed_invalidation_epoch = cur_sh_armed;
                    }
                    true
                } else {
                    false
                }
            };
            if mem_ok {
                let has_tables = m.with_tables[0].is_some() || m.with_tables[1].is_some();
                if !has_tables {
                    self.perf.shader_tr_hits.fetch_add(2, Ordering::Relaxed);
                    Some((
                        m.vs.clone(),
                        m.fs.clone(),
                        m.vs_cpu_read_cbuf,
                        m.fs_cpu_read_cbuf,
                    ))
                } else {
                    let (vs, fs, with_tables, vs_cpu_cbuf, fs_cpu_cbuf) = (
                        m.vs.clone(),
                        m.fs.clone(),
                        m.with_tables.clone(),
                        m.vs_cpu_read_cbuf,
                        m.fs_cpu_read_cbuf,
                    );
                    if self.has_jump_tables(cmd, &with_tables, bus) {
                        self.perf.shader_tr_hits.fetch_add(2, Ordering::Relaxed);
                        Some((vs, fs, vs_cpu_cbuf, fs_cpu_cbuf))
                    } else {
                        None
                    }
                }
            } else {
                None
            }
        } else {
            None
        };
        let mut mesh_state = None;
        let (
            (vs_key, vs_tr, vs_bytecode, vs_digest),
            (fs_key, fs_tr, fs_bytecode, fs_digest),
            (vs_cpu_read_cbuf_fixed, vs_cpu_read_uses_bindless),
            (fs_cpu_read_cbuf_fixed, fs_cpu_read_uses_bindless),
        ) = if let Some((vs, fs, vs_cb, fs_cb)) = sh_mru_hit {
            (vs, fs, vs_cb, fs_cb)
        } else {
                // The new shaders may not be kept, and nobody may take these for them.
                if !has_opt_stages {
                    self.draw_shaders_cache.remove(&sh_pair_key);
                }
                let (vs_bc, vs_d, fs_bc, fs_d) = {
                    let (vs, vs_d) = self.shader_bytecode_cache.fetch_graphics_with_jump_tables(
                        cmd.vertex_program.gpu_va,
                        ShaderStage::Vertex,
                        cmd.is_ampere_shader,
                        &cmd.const_buffers[0],
                        cmd.native_root_tables.as_deref(),
                        &self.dirty_ssbos,
                        bus,
                    )?;
                    let (fs, fs_d) = if cmd.fragment_program.enabled {
                        self.shader_bytecode_cache.fetch_graphics_with_jump_tables(
                            cmd.fragment_program.gpu_va,
                            ShaderStage::Fragment,
                            cmd.is_ampere_shader,
                            &cmd.const_buffers[4],
                            cmd.native_root_tables.as_deref(),
                            &self.dirty_ssbos,
                            bus,
                        )?
                    } else if cmd.is_ampere_shader {
                        static EMPTY_AMPERE_FS: std::sync::OnceLock<(
                            Arc<[u8]>,
                            Option<ShaderBytecodeDigest>,
                        )> = std::sync::OnceLock::new();
                        let (arc, dig) = EMPTY_AMPERE_FS.get_or_init(|| {
                            let raw = empty_ampere_fragment_shader();
                            let d = MaxwellHeader::parse(&raw).ok().and_then(|h| {
                                raw.get(MAXWELL_HEADER_BYTES..)
                                    .map(|c| ShaderBytecodeDigest::compute(c, h.stage, &h.raw))
                            });
                            (Arc::from(raw), d)
                        });
                        (Arc::clone(arc), *dig)
                    } else {
                        static EMPTY_MAXWELL_FS: std::sync::OnceLock<(
                            Arc<[u8]>,
                            Option<ShaderBytecodeDigest>,
                        )> = std::sync::OnceLock::new();
                        let (arc, dig) = EMPTY_MAXWELL_FS.get_or_init(|| {
                            let raw = empty_fragment_shader();
                            let d = MaxwellHeader::parse(&raw).ok().and_then(|h| {
                                raw.get(MAXWELL_HEADER_BYTES..)
                                    .map(|c| ShaderBytecodeDigest::compute(c, h.stage, &h.raw))
                            });
                            (Arc::from(raw), d)
                        });
                        (Arc::clone(arc), *dig)
                    };
                    mesh_state = MeshDrawState::read(cmd, &fs, bus)?;
                    let (vs, vs_d) = match mesh_state.as_ref() {
                        Some(state) => self.mesh_programs.attach(
                            cmd.vertex_program.gpu_va.get(),
                            &vs,
                            first_stage(cmd),
                            state,
                        )?,
                        None => (vs, vs_d),
                    };
                    (vs, vs_d, fs, fs_d)
                };
                let translated = self.translate_draw_shaders(
                    cmd,
                    &ctx,
                    &vs_bc,
                    vs_d,
                    &fs_bc,
                    fs_d,
                    alpha_test,
                    wants_dual_src,
                    xfb_config.as_ref(),
                    mesh_state.as_ref(),
                    env.demote_supported,
                    env.dual_src_blend_supported,
                    env.sync_caps,
                )?;
                if !has_opt_stages
                    && let Some(gmmu_gen) = cur_sh_gmmu
                    && ctx.formats.len() <= MAX_COLOR_ATTACHMENTS
                    && let Ok(fmt_len) = u8::try_from(ctx.formats.len())
                    && let Some((vs_len, vs_reg_ep, vs_has_tables)) =
                        self.shader_bytecode_cache.cached_meta(
                            cmd.vertex_program.gpu_va,
                            ShaderStage::Vertex,
                            cmd.is_ampere_shader,
                        )
                {
                    let fs_meta_ok = if cmd.fragment_program.enabled {
                        self.shader_bytecode_cache.cached_meta(
                            cmd.fragment_program.gpu_va,
                            ShaderStage::Fragment,
                            cmd.is_ampere_shader,
                        )
                    } else {
                        Some((0, 0, false))
                    };
                    if let Some((fs_len, fs_reg_ep, fs_has_tables)) = fs_meta_ok {
                        let vs_stamps = self.shader_bytecode_cache.watched_pages(
                            cmd.vertex_program.gpu_va,
                            ShaderStage::Vertex,
                            cmd.is_ampere_shader,
                            bus,
                        );
                        let fs_stamps = if cmd.fragment_program.enabled && fs_len > 0 {
                            self.shader_bytecode_cache.watched_pages(
                                cmd.fragment_program.gpu_va,
                                ShaderStage::Fragment,
                                cmd.is_ampere_shader,
                                bus,
                            )
                        } else {
                            Arc::from([])
                        };
                        let vs_region_epochs = ArmedRegionEpochs::capture(bus, &vs_stamps)
                            .read_since(sh_writes_seen, bus);
                        let fs_region_epochs = ArmedRegionEpochs::capture(bus, &fs_stamps)
                            .read_since(sh_writes_seen, bus);
                        let all_sh_armed = !vs_stamps.is_empty()
                            && (!cmd.fragment_program.enabled
                                || fs_len == 0
                                || !fs_stamps.is_empty());
                        let armed_invalidation_epoch =
                            all_sh_armed.then_some(cur_sh_armed).flatten();
                        let mut formats = [MaxwellRtFormat::A8B8G8R8Unorm; MAX_COLOR_ATTACHMENTS];
                        for (dst, &src) in formats.iter_mut().zip(ctx.formats.iter()) {
                            *dst = src;
                        }
                        if self.draw_shaders_cache.len() >= MAX_DRAW_SHADERS
                            && !self.draw_shaders_cache.contains_key(&sh_pair_key)
                        {
                            self.draw_shaders_cache.clear();
                        }
                        self.draw_shaders_cache.insert(
                            sh_pair_key,
                            LastDrawShadersCache {
                                vs_va: cmd.vertex_program.gpu_va.get(),
                                vs_len,
                                vs_region_epoch: vs_reg_ep,
                                vs_region_epochs,
                                vs_pages: vs_stamps,
                                fs_enabled: cmd.fragment_program.enabled,
                                fs_va: cmd.fragment_program.gpu_va.get(),
                                fs_len,
                                fs_region_epoch: fs_reg_ep,
                                fs_region_epochs,
                                fs_pages: fs_stamps,
                                armed_invalidation_epoch,
                                is_ampere: cmd.is_ampere_shader,
                                gmmu_gen,
                                host_epoch: cur_sh_host,
                                global_write_epoch: cur_sh_global,
                                formats,
                                fmt_len,
                                viewport_swizzle_raw: cmd.viewport_swizzle_raw,
                                depth_mode_minus_one_to_one: cmd.depth_mode_minus_one_to_one,
                                y_negate,
                                invert_point_coord_y,
                                alpha_test,
                                mandated_early_z: cmd.mandated_early_z,
                                user_clip_enable: cmd.user_clip_enable,
                                wants_dual_src,
                                linked_tsc: ctx.via_header_index,
                                demote: env.demote_supported,
                                dual_src_supported: env.dual_src_blend_supported,
                                device_caps_synced: self.device_caps_synced,
                                vertex_input_types,
                                xfb_config: xfb_config.clone(),
                                mesh_registers: cmd.mesh,
                                mesh_primitive_header: mesh_state
                                    .as_ref()
                                    .map_or([0u8; MAXWELL_HEADER_BYTES], |s| *s.primitive_header()),
                                with_tables: [
                                    vs_has_tables.then(|| Arc::clone(&vs_bc)),
                                    fs_has_tables.then(|| Arc::clone(&fs_bc)),
                                ],
                                vs: translated.0.clone(),
                                fs: translated.1.clone(),
                                vs_cpu_read_cbuf: split_draw_stage_cpu_read_cbuf_mask(
                                    &translated.0.1.resources,
                                ),
                                fs_cpu_read_cbuf: split_draw_stage_cpu_read_cbuf_mask(
                                    &translated.1.1.resources,
                                ),
                            },
                        );
                    }
                }
                let vs_cb = split_draw_stage_cpu_read_cbuf_mask(&translated.0.1.resources);
                let fs_cb = split_draw_stage_cpu_read_cbuf_mask(&translated.1.1.resources);
                (translated.0, translated.1, vs_cb, fs_cb)
            };
        let opt_stages = if cmd.has_optional_shader_stages() {
            Some(self.fetch_and_translate_optional_draw_stages(
                cmd,
                &ctx,
                topology,
                xfb_config.as_ref(),
                mesh_state.as_ref(),
                &vs_tr.resources.output_attrs,
                bus,
                env.sync_caps,
            )?)
        } else {
            None
        };
        Vk3dPerfAtomics::add_ns_opt(&self.perf.draw_sh_ns, t_sh);
        // On Maxwell hardware, an RT slot whose fragment shader emits no color output
        // (`SPH.omap.target[slot] == 0`) or whose `color_write_mask == 0` (or when rasterizer
        // discard is active) is never modified by the ROP (matching Vibeden's
        // `fragment_store_mask`). Zero its Vulkan blend mask (avoiding undefined writes) and
        // unbind it as `VK_NULL_HANDLE` whenever safe for pipeline output-type matching so
        // untouched RTs neither dirty resident VRAM nor falsely alias storage images/textures.
        if !ctx.rts.is_empty() {
            let mut fs_color_mask = 0u8;
            for attr in &fs_tr.resources.output_attrs {
                if let viberden_shader::ir::AttrId::ColorTarget(slot, _) = *attr
                    && slot < 8
                {
                    fs_color_mask |= 1u8 << slot;
                }
            }
            for (slot, opt_rt) in ctx.rts.iter_mut().enumerate() {
                if opt_rt.is_none() {
                    continue;
                }
                let fs_writes = slot < 8 && (fs_color_mask & (1u8 << slot)) != 0;
                let blend_writes = blend_states
                    .get(slot)
                    .is_some_and(|b| (b.color_write_mask & 0x0F) != 0);
                if !fs_writes || !cmd.rasterize_enable {
                    *opt_rt = None;
                    if let Some(blend) = blend_states.get_mut(slot) {
                        *blend = BlendState {
                            color_write_mask: 0,
                            ..BlendState::default()
                        };
                    }
                } else if !blend_writes {
                    let is_float_output = ctx.formats.get(slot).is_some_and(|&f| {
                        crate::maxwell_3d::color_output_type_for_rt(f)
                            == viberden_shader::ColorOutputType::Float
                    });
                    if is_float_output {
                        *opt_rt = None;
                    }
                }
            }
        }
        check_draw_target_alias(
            &ctx.rts,
            ctx.zeta,
            Some((&mut self.rt_alias_valid_cache, &mut self.phys_range_cache)),
            bus,
        )?;
        let mut vertex_layout = std::mem::take(&mut self.scratch_vertex_layout);
        map_maxwell_vertex_layout_for_inputs_into(
            &cmd.vertex_streams,
            &cmd.vertex_attribs,
            Some(&vs_tr.resources.input_attrs),
            &mut vertex_layout,
        )?;
        let lower_left_frag_coord_height_bits = resolve_lower_left_frag_coord_height_bits(
            cmd,
            ctx.height,
            &fs_tr.resources.input_attrs,
        )?;
        let last_geo_outputs = opt_stages
            .as_ref()
            .and_then(|o| o.gs.as_ref().or(o.tes.as_ref()))
            .map_or(vs_tr.resources.output_attrs.as_slice(), |(_, tr, _)| {
                tr.resources.output_attrs.as_slice()
            });
        let fixed_point_size_bits = resolve_fixed_point_size_bits(topology, cmd, last_geo_outputs);

        let uses_zeta = depth_state.test_enable
            || depth_state.write_enable
            || depth_state.bounds_test_enable
            || ctx.stencil_state.enable;
        let scattered = ctx.rts.iter().flatten().any(is_scattered_rt)
            || (uses_zeta && cmd.zeta.as_ref().is_some_and(is_scattered_zeta));
        let on_gpu = self.config.residency_mode != GpuResidencyMode::Exact && !scattered;
        // Scattered RT/ZETA falls back to PreparedDrawOutcome::Exact; caller lands dirty surfaces.
        let t_cbuf = self.perf.start_timer();
        let allow_res_ubos = on_gpu && self.config.residency_mode == GpuResidencyMode::Resident;
        if allow_res_ubos {
            self.ssbo_content_cache.sync_landed_ssbos(bus);
        }
        let mut cbufs = std::mem::take(&mut self.scratch_cbufs);
        let mut cbuf_ids = std::mem::take(&mut self.scratch_cbuf_ids);
        let mut resident_ubos = std::mem::take(&mut self.scratch_resident_ubos);
        resident_ubos.clear();
        let vs_cpu_mask = resolve_cpu_read_cbuf_mask(
            vs_cpu_read_cbuf_fixed,
            vs_cpu_read_uses_bindless,
            cmd.bindless_texture_cb_slot,
        );
        let fs_cpu_mask = resolve_cpu_read_cbuf_mask(
            fs_cpu_read_cbuf_fixed,
            fs_cpu_read_uses_bindless,
            cmd.bindless_texture_cb_slot,
        );
        let cbuf_res = fetch_all_draw_cbufs_cached(
            &vs_tr,
            &fs_tr,
            opt_stages.as_ref(),
            cmd,
            vs_cpu_mask,
            fs_cpu_mask,
            bus,
            &mut self.cbuf_read_cache,
            allow_res_ubos.then_some((
                &mut self.ssbo_content_cache,
                &self.dirty_surfaces,
                &mut resident_ubos,
            )),
            &self.zero_cbuf_bindings,
            &mut cbufs,
            &mut cbuf_ids,
            Self::constants_of_draw(&mut self.constants, &self.config.constants),
        );
        self.scratch_cbuf_ids = cbuf_ids;
        self.scratch_resident_ubos = resident_ubos;
        Vk3dPerfAtomics::add_ns_opt(&self.perf.draw_cbuf_ns, t_cbuf);
        cbuf_res?;
        if allow_res_ubos {
            self.keep_captures(&mut xfb_targets, bus);
        }
        let mut fetched_ssbos = match self.fetch_draw_ssbos_recorded(
            vs_tr.stage,
            &vs_tr.resources.ssbos,
            &fs_tr.resources.ssbos,
            opt_stages.as_ref(),
            &cbufs,
            cmd.native_root_tables.as_deref(),
            !scattered,
            bus,
        ) {
            Ok(s) => s,
            Err(e) => {
                return Err(e);
            }
        };
        self.check_captures(&mut xfb_targets);
        if self.config.residency_mode == GpuResidencyMode::Exact {
            // Every draw of this mode carries its bytes, so no buffer of the worker waits for these.
            drop(self.ssbo_content_cache.take_pending_updates());
        }
        record_ssbo_bind_range_cap_hit(
            fetched_ssbos.any_cap_hit,
            &mut self.ssbo_bind_range_cap_hits,
            &mut self.ssbo_cap_logs,
        );
        let ext_si_formats = env.ext_si_formats;
        if on_gpu {
            let host_restart = env.host_list_restart;
            if !has_opt_stages
                && !has_xfb
                && state_epoch != 0
                && self.config.residency_mode == GpuResidencyMode::Resident
                && let Some(sh_mru) = self.draw_shaders_cache.get(&sh_pair_key)
                && sh_mru.vs_va == cmd.vertex_program.gpu_va.get()
                && sh_mru.fs_enabled == cmd.fragment_program.enabled
                && (!sh_mru.fs_enabled || sh_mru.fs_va == cmd.fragment_program.gpu_va.get())
                && sh_mru.is_ampere == cmd.is_ampere_shader
                && let Ok((base_rasterizer_state, depth_bias)) = resolve_draw_rasterizer_and_bias(
                    cmd,
                    topology,
                    &ctx.rasterizer_state,
                    fixed_point_size_bits,
                    invert_point_coord_y,
                    alpha_test,
                    lower_left_frag_coord_height_bits,
                    host_restart,
                )
            {
                let sh_gmmu_gen = sh_mru.gmmu_gen;
                let sh_host_epoch = sh_mru.host_epoch;
                let sh_global_write_epoch = sh_mru.global_write_epoch;
                let sh_armed_invalidation_epoch = sh_mru.armed_invalidation_epoch;
                let sh_vs_va = sh_mru.vs_va;
                let sh_vs_len = sh_mru.vs_len;
                let sh_vs_region_epoch = sh_mru.vs_region_epoch;
                let sh_vs_region_epochs = sh_mru.vs_region_epochs.clone();
                let sh_fs_enabled = sh_mru.fs_enabled;
                let sh_fs_va = sh_mru.fs_va;
                let sh_fs_len = sh_mru.fs_len;
                let sh_fs_region_epoch = sh_mru.fs_region_epoch;
                let sh_fs_region_epochs = sh_mru.fs_region_epochs.clone();
                let sh_device_caps_synced = sh_mru.device_caps_synced;
                let sh_demote = sh_mru.demote;
                let sh_dual_src_supported = sh_mru.dual_src_supported;
                let sh_mesh_registers = sh_mru.mesh_registers;
                let sh_mesh_primitive_header = sh_mru.mesh_primitive_header;
                let with_tables = sh_mru.with_tables.clone();
                let stream_attr_ends = compute_stream_attr_ends(&vertex_layout)?;
                let preamble_id = super::worker::alloc_draw_preamble_id();
                let has_writable_si = vs_tr.resources.storage_images.iter().any(|si| si.writable)
                    || fs_tr.resources.storage_images.iter().any(|si| si.writable);
                let payload = if let Some(mut arc) = self.take_recycled_preamble_arc()
                    && let Some(p) = Arc::get_mut(&mut arc)
                {
                    p.cbuf_plan_ahead_len =
                        build_precomputed_draw_cbuf_plan(&vs_tr, &fs_tr, &mut p.cbuf_plan);
                    super::worker::build_precomputed_ro_ssbo_plan(
                        &vs_tr,
                        &fs_tr,
                        &p.cbuf_plan,
                        &mut p.ro_ssbo_plan,
                    );
                    p.preamble_id = preamble_id;
                    p.vs_key = vs_key;
                    p.vs_tr = vs_tr;
                    p.vs_bytecode = vs_bytecode;
                    p.vs_digest = vs_digest;
                    p.fs_key = fs_key;
                    p.fs_tr = fs_tr;
                    p.fs_bytecode = fs_bytecode;
                    p.fs_digest = fs_digest;
                    p.stream_attr_ends = stream_attr_ends;
                    p.vs_cpu_read_cbuf_fixed = vs_cpu_read_cbuf_fixed;
                    p.vs_cpu_read_uses_bindless = vs_cpu_read_uses_bindless;
                    p.vs_ssbo_cbuf_mask = draw_stage_ssbo_cbuf_mask(&p.vs_tr.resources);
                    p.fs_cpu_read_cbuf_fixed = fs_cpu_read_cbuf_fixed;
                    p.fs_cpu_read_uses_bindless = fs_cpu_read_uses_bindless;
                    p.fs_ssbo_cbuf_mask = draw_stage_ssbo_cbuf_mask(&p.fs_tr.resources);
                    p.has_writable_si = has_writable_si;
                    std::mem::swap(&mut p.vertex_layout, &mut vertex_layout);
                    self.scratch_vertex_layout = vertex_layout;
                    std::mem::swap(&mut p.blend_states, &mut blend_states);
                    self.scratch_blend_states = blend_states;
                    arc
                } else {
                    let mut cbuf_plan = Vec::new();
                    let cbuf_plan_ahead_len =
                        build_precomputed_draw_cbuf_plan(&vs_tr, &fs_tr, &mut cbuf_plan);
                    let mut ro_ssbo_plan = Vec::new();
                    super::worker::build_precomputed_ro_ssbo_plan(
                        &vs_tr,
                        &fs_tr,
                        &cbuf_plan,
                        &mut ro_ssbo_plan,
                    );
                    let vs_ssbo_cbuf_mask = draw_stage_ssbo_cbuf_mask(&vs_tr.resources);
                    let fs_ssbo_cbuf_mask = draw_stage_ssbo_cbuf_mask(&fs_tr.resources);
                    Arc::new(CachedDrawPreamblePayload {
                        preamble_id,
                        vs_key,
                        vs_tr,
                        vs_bytecode,
                        vs_digest,
                        fs_key,
                        fs_tr,
                        fs_bytecode,
                        fs_digest,
                        vertex_layout,
                        stream_attr_ends,
                        vs_cpu_read_cbuf_fixed,
                        vs_cpu_read_uses_bindless,
                        vs_ssbo_cbuf_mask,
                        fs_cpu_read_cbuf_fixed,
                        fs_cpu_read_uses_bindless,
                        fs_ssbo_cbuf_mask,
                        has_writable_si,
                        blend_states,
                        cbuf_plan,
                        cbuf_plan_ahead_len,
                        ro_ssbo_plan,
                    })
                };
                let payload_for_draw = Arc::clone(&payload);
                let new_cache = LastDrawPreambleCache {
                    state_epoch,
                    is_ampere: cmd.is_ampere_shader,
                    mesh_registers: sh_mesh_registers,
                    mesh_primitive_header: sh_mesh_primitive_header,
                    gmmu_gen: sh_gmmu_gen,
                    host_epoch: sh_host_epoch,
                    last_raw_gmmu: None,
                    last_raw_host: None,
                    global_write_epoch: sh_global_write_epoch,
                    armed_invalidation_epoch: sh_armed_invalidation_epoch,
                    vs_va: sh_vs_va,
                    vs_len: sh_vs_len,
                    vs_region_epoch: sh_vs_region_epoch,
                    vs_region_epochs: sh_vs_region_epochs,
                    fs_enabled: sh_fs_enabled,
                    fs_va: sh_fs_va,
                    fs_len: sh_fs_len,
                    fs_region_epoch: sh_fs_region_epoch,
                    fs_region_epochs: sh_fs_region_epochs,
                    device_caps_synced: sh_device_caps_synced,
                    demote: sh_demote,
                    dual_src_supported: sh_dual_src_supported,
                    with_tables,
                    wants_dual_src,
                    base_guest_blends: cmd.blend_states,
                    last_guest_blends: cmd.blend_states,
                    override_blends: Vec::new(),
                    last_cull_test_enable: cmd.cull_test_enable,
                    last_front_face: cmd.front_face,
                    last_cull_face: cmd.cull_face,
                    last_polygon_offset: cmd.polygon_offset,
                    last_guest_viewport: cmd.viewport,
                    last_guest_scissor: cmd.scissor,
                    last_guest_depth_state: cmd.depth_state,
                    last_guest_stencil_enable: cmd.stencil_enable,
                    last_guest_stencil_state: cmd.stencil_state,
                    stencil_state: ctx.stencil_state,
                    ctx: Arc::new(ctx),
                    viewport,
                    scissor,
                    depth_state,
                    invert_point_coord_y,
                    alpha_test,
                    lower_left_frag_coord_height_bits,
                    last_topology: topology,
                    fixed_point_size_bits,
                    base_rasterizer_state,
                    depth_bias,
                    payload: Some(payload),
                    matched_const_needs: None,
                    ro_ssbo_l0: None,
                };
                let cached = if let Some(mut slot) = self.recycled_preamble_boxes.pop() {
                    let prev_override = std::mem::take(&mut slot.override_blends);
                    *slot = new_cache;
                    slot.override_blends = prev_override;
                    slot.override_blends.clear();
                    slot
                } else {
                    Box::new(new_cache)
                };
                Vk3dPerfAtomics::add_ns_opt(&self.perf.draw_pre_ns, t_draw_entry);
                if let Err(e) = self.prepare_resident_draw_geometry_into(
                    cmd,
                    &payload_for_draw.vertex_layout,
                    Some(&payload_for_draw.stream_attr_ends),
                    indirect_indexed_slot,
                    indirect_array_slot,
                    host_restart,
                    None,
                    bus,
                    &mut out_resident.geom,
                ) {
                    self.scratch_cbufs = cbufs;
                    self.recycle_fetched_ssbos(fetched_ssbos);
                    self.keep_draw_preamble(cached);
                    return Err(e);
                }
                if let Err(e) = self.prepare_resident_draw_tex_handles(
                    cmd,
                    cached.ctx.via_header_index,
                    &payload_for_draw.vs_tr.resources.textures_2d,
                    &payload_for_draw.fs_tr.resources.textures_2d,
                    &cbufs,
                    &mut out_resident.geom.tex_handles,
                    bus,
                ) {
                    self.scratch_vertex_buffers =
                        std::mem::take(&mut out_resident.geom.vertex_buffers);
                    self.scratch_resident_vbs =
                        std::mem::take(&mut out_resident.geom.resident_vbs);
                    self.scratch_cbufs = cbufs;
                    self.recycle_fetched_ssbos(fetched_ssbos);
                    self.keep_draw_preamble(cached);
                    return Err(e);
                }
                if let Err(e) = self.finalize_resident_draw_data(
                    cmd,
                    &cached.ctx,
                    cached.depth_state,
                    cached.stencil_state,
                    &cbufs,
                    &mut fetched_ssbos,
                    &[],
                    &mut out_resident.geom,
                    bus,
                ) {
                    self.scratch_tex_handles_vs =
                        std::mem::take(&mut out_resident.geom.tex_handles.vs);
                    self.scratch_tex_handles_fs =
                        std::mem::take(&mut out_resident.geom.tex_handles.fs);
                    self.scratch_vertex_buffers =
                        std::mem::take(&mut out_resident.geom.vertex_buffers);
                    self.scratch_resident_vbs =
                        std::mem::take(&mut out_resident.geom.resident_vbs);
                    self.scratch_cbufs = cbufs;
                    self.recycle_fetched_ssbos(fetched_ssbos);
                    self.keep_draw_preamble(cached);
                    return Err(e);
                }
                out_resident.cmd.fill_from_snapshot(
                    cmd,
                    !payload_for_draw.vs_tr.resources.storage_images.is_empty()
                        || !payload_for_draw.fs_tr.resources.storage_images.is_empty(),
                );
                out_resident.ctx = Some(Arc::clone(&cached.ctx));
                out_resident.topology = topology;
                out_resident.viewport = cached.viewport;
                out_resident.scissor = cached.scissor;
                out_resident.depth_state = cached.depth_state;
                out_resident.stencil_state = cached.stencil_state;
                out_resident.inputs = Some(ResidentDrawInputs::Cached {
                    payload: payload_for_draw,
                    blend_override: None,
                    base_rasterizer_state: cached.base_rasterizer_state,
                    depth_bias: cached.depth_bias,
                });
                out_resident.lower_left_frag_coord_height_bits =
                    cached.lower_left_frag_coord_height_bits;
                out_resident.fixed_point_size_bits = cached.fixed_point_size_bits;
                out_resident.invert_point_coord_y = cached.invert_point_coord_y;
                out_resident.alpha_test = cached.alpha_test;
                out_resident.cbufs = cbufs;
                out_resident.fetched_ssbos = fetched_ssbos;
                out_resident.ext_si_formats = ext_si_formats;
                out_resident.xfb_config = None;
                if !out_resident.xfb_targets.is_empty() {
                    out_resident.xfb_targets.clear();
                }
                out_resident.cond_seq = 0;
                self.keep_draw_preamble(cached);
                return Ok(PreparedDrawOutcome::Resident);
            }
            Vk3dPerfAtomics::add_ns_opt(&self.perf.draw_pre_ns, t_draw_entry);
            if let Err(e) = self.prepare_resident_draw_geometry_into(
                cmd,
                &vertex_layout,
                None,
                indirect_indexed_slot,
                indirect_array_slot,
                host_restart,
                None,
                bus,
                &mut out_resident.geom,
            ) {
                self.scratch_cbufs = cbufs;
                self.recycle_fetched_ssbos(fetched_ssbos);
                self.scratch_vertex_layout = vertex_layout;
                self.scratch_blend_states = blend_states;
                self.scratch_ctx_rts = ctx.rts;
                self.scratch_ctx_formats = ctx.formats;
                return Err(e);
            }
            if let Err(e) = self.prepare_resident_draw_tex_handles(
                cmd,
                ctx.via_header_index,
                &vs_tr.resources.textures_2d,
                &fs_tr.resources.textures_2d,
                &cbufs,
                &mut out_resident.geom.tex_handles,
                bus,
            ) {
                self.scratch_vertex_buffers =
                    std::mem::take(&mut out_resident.geom.vertex_buffers);
                self.scratch_resident_vbs = std::mem::take(&mut out_resident.geom.resident_vbs);
                self.scratch_cbufs = cbufs;
                self.recycle_fetched_ssbos(fetched_ssbos);
                self.scratch_vertex_layout = vertex_layout;
                self.scratch_blend_states = blend_states;
                self.scratch_ctx_rts = ctx.rts;
                self.scratch_ctx_formats = ctx.formats;
                return Err(e);
            }
            let (base_rasterizer_state, depth_bias) = match resolve_draw_rasterizer_and_bias(
                cmd,
                topology,
                &ctx.rasterizer_state,
                fixed_point_size_bits,
                invert_point_coord_y,
                alpha_test,
                lower_left_frag_coord_height_bits,
                host_restart,
            ) {
                Ok(pair) => pair,
                Err(e) => {
                    self.scratch_tex_handles_vs =
                        std::mem::take(&mut out_resident.geom.tex_handles.vs);
                    self.scratch_tex_handles_fs =
                        std::mem::take(&mut out_resident.geom.tex_handles.fs);
                    self.scratch_vertex_buffers =
                        std::mem::take(&mut out_resident.geom.vertex_buffers);
                    self.scratch_resident_vbs =
                        std::mem::take(&mut out_resident.geom.resident_vbs);
                    self.scratch_cbufs = cbufs;
                    self.recycle_fetched_ssbos(fetched_ssbos);
                    self.scratch_vertex_layout = vertex_layout;
                    self.scratch_blend_states = blend_states;
                    self.scratch_ctx_rts = ctx.rts;
                    self.scratch_ctx_formats = ctx.formats;
                    return Err(e);
                }
            };
            if let Err(e) = self.finalize_resident_draw_data(
                cmd,
                &ctx,
                depth_state,
                ctx.stencil_state,
                &cbufs,
                &mut fetched_ssbos,
                &xfb_targets,
                &mut out_resident.geom,
                bus,
            ) {
                self.scratch_tex_handles_vs =
                    std::mem::take(&mut out_resident.geom.tex_handles.vs);
                self.scratch_tex_handles_fs =
                    std::mem::take(&mut out_resident.geom.tex_handles.fs);
                self.scratch_vertex_buffers =
                    std::mem::take(&mut out_resident.geom.vertex_buffers);
                self.scratch_resident_vbs = std::mem::take(&mut out_resident.geom.resident_vbs);
                self.scratch_cbufs = cbufs;
                self.recycle_fetched_ssbos(fetched_ssbos);
                self.scratch_vertex_layout = vertex_layout;
                self.scratch_blend_states = blend_states;
                self.scratch_ctx_rts = ctx.rts;
                self.scratch_ctx_formats = ctx.formats;
                return Err(e);
            }
            out_resident.cmd.fill_from_snapshot(
                cmd,
                opt_stages.is_some()
                    || !vs_tr.resources.storage_images.is_empty()
                    || !fs_tr.resources.storage_images.is_empty(),
            );
            let stencil_state = ctx.stencil_state;
            out_resident.ctx = Some(Arc::new(ctx));
            out_resident.topology = topology;
            out_resident.viewport = viewport;
            out_resident.scissor = scissor;
            out_resident.depth_state = depth_state;
            out_resident.stencil_state = stencil_state;
            out_resident.inputs = Some(ResidentDrawInputs::Owned(Box::new(
                super::worker::OwnedResidentDrawInputs {
                    blend_states,
                    vs: (vs_key, vs_tr, vs_bytecode, vs_digest),
                    fs: (fs_key, fs_tr, fs_bytecode, fs_digest),
                    opt_stages,
                    vertex_layout,
                    base_rasterizer_state,
                    depth_bias,
                },
            )));
            out_resident.lower_left_frag_coord_height_bits = lower_left_frag_coord_height_bits;
            out_resident.fixed_point_size_bits = fixed_point_size_bits;
            out_resident.invert_point_coord_y = invert_point_coord_y;
            out_resident.alpha_test = alpha_test;
            out_resident.cbufs = cbufs;
            out_resident.fetched_ssbos = fetched_ssbos;
            out_resident.ext_si_formats = ext_si_formats;
            out_resident.xfb_config = xfb_config;
            out_resident.xfb_targets = xfb_targets;
            out_resident.cond_seq = 0;
            return Ok(PreparedDrawOutcome::Resident);
        }
        Ok(PreparedDrawOutcome::Exact(Box::new(PreparedExactDraw {
            cmd: Box::new(cmd.clone()),
            ctx,
            topology,
            viewport,
            scissor,
            depth_state,
            blend_states,
            vs: (vs_key, vs_tr, vs_bytecode, vs_digest),
            fs: (fs_key, fs_tr, fs_bytecode, fs_digest),
            opt_stages,
            vertex_layout,
            lower_left_frag_coord_height_bits,
            fixed_point_size_bits,
            invert_point_coord_y,
            alpha_test,
            cbufs,
            fetched_ssbos,
            ext_si_formats,
            xfb_config,
            xfb_targets,
        })))
    }
}

impl super::image_stage::ImageStage {
    #[expect(
        clippy::too_many_lines,
        reason = "executes non-resident exact draw fallback from pre-prepared Data-phase payload"
    )]
    #[expect(
        clippy::similar_names,
        reason = "the names that the hardware or the addresses have"
    )]
    pub(super) fn run_exact_draw(
        &mut self,
        op: PreparedExactDraw,
        bus: &mut dyn GpuMemoryBus,
    ) -> Result<(), GpuExecError> {
        let PreparedExactDraw {
            cmd,
            ctx,
            topology,
            viewport,
            scissor,
            depth_state,
            blend_states,
            vs: (vs_key, vs_tr, vs_bytecode, vs_digest),
            fs: (fs_key, fs_tr, fs_bytecode, fs_digest),
            opt_stages,
            vertex_layout,
            lower_left_frag_coord_height_bits,
            fixed_point_size_bits,
            invert_point_coord_y,
            alpha_test,
            cbufs,
            mut fetched_ssbos,
            ext_si_formats,
            xfb_config,
            xfb_targets,
        } = op;
        let _ = (vs_digest, fs_digest);
        let cmd = cmd.as_ref();
        let t_draw_entry = self.perf.start_timer();
        let host_restart = crate::maxwell_3d_state::ListRestart::from_bits(
            self.list_restart.load(Ordering::Acquire),
        );
        let drawn = DrawnLayers::of(&vs_tr, opt_stages.as_ref());
        if ctx.rts.iter().flatten().any(|rt| drawn.in_rt(rt) > 1)
            || match &ctx.zeta {
                Some(zeta) => drawn.in_zeta(zeta)? > 1,
                None => false,
            }
        {
            return Err(GpuExecError::UnsupportedOp {
                op: "maxwell3d_layered_target_without_residency",
            });
        }
        let t_simg = self.perf.start_timer();
        let (storage_images, storage_img_writebacks, storage_img_ranges) =
            fetch_all_draw_storage_images_with_gob_swap(
                &vs_tr.resources.storage_images,
                &fs_tr.resources.storage_images,
                opt_stages.as_ref(),
                cmd,
                self.config.turing_gob_swap,
                ext_si_formats,
                bus,
                Some(&mut self.last_vk_error),
            )?;
        Vk3dPerfAtomics::add_ns_opt(&self.perf.draw_simg_ns, t_simg);
        Vk3dPerfAtomics::add_ns_opt(&self.perf.draw_pre_ns, t_draw_entry);
        let textures_2d = fetch_all_draw_textures_2d(
            &vs_tr.resources.textures_2d,
            &fs_tr.resources.textures_2d,
            opt_stages.as_ref(),
            cmd,
            ctx.via_header_index,
            self.config.turing_gob_swap,
            bus,
            &mut self.texture_cache,
            &self.null_texture_bindings,
            &mut self.scratch_buffers,
            Some(&mut self.last_vk_error),
        )?;
        let opt_heap_bindings = opt_stages
            .as_ref()
            .map_or(0, OptionalDrawStages::bindless_heap_bindings);
        let heap_fetch = if (vs_tr.resources.bindless_heap_bindings
            | fs_tr.resources.bindless_heap_bindings
            | opt_heap_bindings)
            != 0
        {
            // The heap gets the places of this fetch.
            self.cached_bindless_heap = None;
            let fetch = fetch_bindless_heap(
                cmd.tic_pool,
                cmd.tsc_pool,
                ctx.via_header_index,
                self.config.turing_gob_swap,
                bus,
                Some(&mut self.texture_cache),
                Some(&mut self.scratch_buffers),
                None,
                None,
                &[],
            )?;
            self.bindless_heap_null_slots
                .fetch_add(fetch.skipped, Ordering::Relaxed);
            self.bindless_heap_draws.fetch_add(1, Ordering::Relaxed);
            self.bindless_heap_textures.fetch_add(
                u64::try_from(fetch.textures.len().saturating_add(fetch.resident.len()))
                    .unwrap_or(u64::MAX),
                Ordering::Relaxed,
            );
            Some(fetch)
        } else {
            None
        };
        let (mut zeta_state, initial_depth_d32, initial_stencil_u8, depth_format) =
            fetch_initial_zeta_for_draw(
                cmd,
                depth_state,
                ctx.stencil_state.enable,
                ctx.pixel_width,
                ctx.height,
                self.config.turing_gob_swap,
                bus,
                &mut self.scratch_buffers,
            )?;
        if !fetched_ssbos.ranges.is_empty() {
            let mut non_ssbo_ranges = Vec::new();
            non_ssbo_ranges.extend(storage_img_ranges.iter().map(|&(r, _)| r));
            for tex in &textures_2d {
                if !tex.guest_ranges.is_empty() {
                    non_ssbo_ranges.extend(tex.guest_ranges.iter().copied());
                } else if let Some(r) = tex.guest_range {
                    non_ssbo_ranges.push(r);
                }
            }
            non_ssbo_ranges.extend(ctx.rts.iter().flatten().map(|rt| rt.range));
            if let Some((z, _, _, _)) = zeta_state.as_ref() {
                non_ssbo_ranges.push(z.range);
            }
            trim_greedy_draw_ssbos_against_non_ssbos(&mut fetched_ssbos, &non_ssbo_ranges);
        }
        {
            let mut alias_rejects = 0u64;
            let alias_res = check_cross_class_storage_image_aliases_with_extra_tex(
                &storage_img_ranges,
                &fetched_ssbos.ranges,
                &textures_2d,
                &[],
                &ctx.rts,
                zeta_state.as_ref().map(|(z, _, _, _)| *z),
                bus,
                &mut alias_rejects,
                Some(&mut self.last_vk_error),
            );
            if alias_rejects != 0 {
                self.ssbo_alias_rejects
                    .fetch_add(alias_rejects, Ordering::Relaxed);
            }
            alias_res?;
        }
        let (ssbos, shared_ssbo_groups, ssbo_writebacks) = (
            fetched_ssbos.slices,
            fetched_ssbos.shared_groups,
            fetched_ssbos.writebacks,
        );

        let exact_concretized_cmd;
        let cmd = if cmd.index_buffer.is_none()
            && self
                .list_slots
                .stands_in(&[cmd.vertex_count, cmd.vertex_first])
        {
            let mut patched = cmd.clone();
            for parameter in [&mut patched.vertex_count, &mut patched.vertex_first] {
                if viberden_gpu_core::maxwell::list_indirect::is_placeholder(*parameter) {
                    let mut words =
                        [0_u32; viberden_gpu_core::maxwell::list_indirect::SLOT_WORDS as usize];
                    let slot =
                        viberden_gpu_core::maxwell::list_indirect::placeholder_slot(*parameter);
                    let (reply_tx, reply_rx) = mpsc::sync_channel(1);
                    let send_res = self.ensure_worker_flushed()?.send(WorkerMsg::ReadListSlots(
                        Box::new(super::worker::ReadListSlotsMsg {
                            slots: vec![slot],
                            reply: reply_tx,
                        }),
                    ));
                    if send_res.is_err() {
                        self.last_vk_error = Some(String::from("vk_worker_disconnected"));
                        return Err(GpuExecError::InvalidSurface("vk_worker_disconnected"));
                    }
                    let got = self.finish_worker_reply(reply_rx.recv())?;
                    let n = got.len().min(words.len());
                    if let (Some(dst), Some(src)) = (words.get_mut(..n), got.get(..n)) {
                        dst.copy_from_slice(src);
                    }
                    let wi = viberden_gpu_core::maxwell::list_indirect::placeholder_word(*parameter)
                        as usize;
                    *parameter = *words
                        .get(wi)
                        .ok_or(GpuExecError::InvalidSurface("list_slot_word"))?;
                }
            }
            self.list_slots
                .readbacks_back
                .fetch_add(1, Ordering::Relaxed);
            exact_concretized_cmd = patched;
            &exact_concretized_cmd
        } else if let Some(ib) = cmd.index_buffer
            && let Some(slot) = self.list_slots.indexed_draw_slot(
                ib.count,
                cmd.instance_count,
                ib.first,
                cmd.base_vertex,
                cmd.base_instance,
            )
        {
            let mut patched = cmd.clone();
            let mut words =
                [0_u32; viberden_gpu_core::maxwell::list_indirect::SLOT_WORDS as usize];
            let (reply_tx, reply_rx) = mpsc::sync_channel(1);
            let send_res = self.ensure_worker_flushed()?.send(WorkerMsg::ReadListSlots(
                Box::new(super::worker::ReadListSlotsMsg {
                    slots: vec![slot],
                    reply: reply_tx,
                }),
            ));
            if send_res.is_err() {
                self.last_vk_error = Some(String::from("vk_worker_disconnected"));
                return Err(GpuExecError::InvalidSurface("vk_worker_disconnected"));
            }
            let received = self.finish_worker_reply(reply_rx.recv())?;
            let Some(src) = received.get(..words.len()) else {
                return Err(GpuExecError::InvalidSurface("list_slot_word"));
            };
            words.copy_from_slice(src);
            if let Some(ref mut pib) = patched.index_buffer {
                pib.count = words[0];
                pib.first = words[2];
            }
            patched.instance_count = words[1];
            patched.base_vertex = words[3].cast_signed();
            patched.base_instance = words[4];
            self.list_slots
                .readbacks_back
                .fetch_add(1, Ordering::Relaxed);
            exact_concretized_cmd = patched;
            &exact_concretized_cmd
        } else {
            cmd
        };
        let kind = resolve_worker_draw_kind(cmd, host_restart, bus)?;
        let vertex_buffers = fetch_draw_vertex_buffers(&vertex_layout, cmd, &kind, bus)?;
        let (mut full_rt_pixels, mut initial_rt_pixels, mut swizzled_rt_pixels) =
            read_all_rt_pixels(
                &ctx.rts,
                &ctx.formats,
                ctx.pixel_width,
                ctx.height,
                self.config.turing_gob_swap,
                bus,
                &mut self.scratch_buffers,
            )?;
        if initial_rt_pixels.is_empty() {
            let dummy_len = usize::try_from(ctx.pixel_width)
                .ok()
                .and_then(|w| w.checked_mul(usize::try_from(ctx.height).ok()?))
                .and_then(|px| px.checked_mul(4))
                .ok_or(GpuExecError::InvalidSurface(
                    "maxwell3d_draw_without_targets",
                ))?;
            initial_rt_pixels.push(vec![0u8; dummy_len]);
        }
        let target = ActiveSessionKey::from_slice(
            ctx.pixel_width,
            ctx.height,
            &ctx.formats,
            Some(depth_format),
            Maxwell3dSampleCount::S1,
        );
        let (mut rasterizer_state, depth_bias) = resolve_draw_rasterizer_and_bias(
            cmd,
            topology,
            &ctx.rasterizer_state,
            fixed_point_size_bits,
            invert_point_coord_y,
            alpha_test,
            lower_left_frag_coord_height_bits,
            host_restart,
        )?;
        let (vs_unnorm, fs_unnorm) = compute_unnormalized_tex_masks(&textures_2d, first_stage(cmd));
        let (vs_unsigned_tex, vs_signed_tex, fs_unsigned_tex, fs_signed_tex) =
            compute_integer_tex_masks(&textures_2d, first_stage(cmd));
        let (vs_sb, tcs_sb, tes_sb, gs_sb, fs_sb) =
            compute_sampled_buffer_tex_masks(&textures_2d, first_stage(cmd));
        rasterizer_state.tex_sample_grid =
            common_sample_grid(textures_2d.iter().map(|t| t.sample_grid))?.unwrap_or_default();
        rasterizer_state.geometry_passthrough = opt_stages
            .as_ref()
            .map_or_default(|stages| stages.passthrough);
        rasterizer_state.vs_unnormalized_tex_mask = vs_unnorm;
        rasterizer_state.fs_unnormalized_tex_mask = fs_unnorm;
        rasterizer_state.vs_uint_tex_mask = vs_unsigned_tex;
        rasterizer_state.vs_sint_tex_mask = vs_signed_tex;
        rasterizer_state.fs_uint_tex_mask = fs_unsigned_tex;
        rasterizer_state.fs_sint_tex_mask = fs_signed_tex;
        rasterizer_state.vs_sampled_buffer_tex_mask = vs_sb;
        rasterizer_state.tcs_sampled_buffer_tex_mask = tcs_sb;
        rasterizer_state.tes_sampled_buffer_tex_mask = tes_sb;
        rasterizer_state.gs_sampled_buffer_tex_mask = gs_sb;
        rasterizer_state.fs_sampled_buffer_tex_mask = fs_sb;
        let readback_rt_bufs = (0..usize::from(target.format_len))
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
        let (opt_tcs_bc, opt_tes_bc, opt_gs_bc) = opt_stages
            .as_ref()
            .map_or((None, None, None), OptionalDrawStages::bytecodes);
        let req = Box::new(WorkerDrawReq {
            heap: heap_fetch,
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
            tcs_bytecode: opt_tcs_bc,
            tes_bytecode: opt_tes_bc,
            gs_bytecode: opt_gs_bc,
            fs_bytecode,
            fs_pretranslated: fs_key.map(|k| (k, fs_tr)),
            topology,
            vertex_layout,
            vertex_buffers,
            cbufs: cbufs
                .into_iter()
                .map(|(s, b, d)| (s, b, d.to_vec()))
                .collect(),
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
            instance_id_offset: cmd.draw_instance_offset,
            xfb_config,
            xfb_buffers: xfb_targets.iter().map(CaptureTarget::bound).collect(),
            kind,
        });

        let (reply_tx, reply_rx) = mpsc::sync_channel(1);
        let send_res = self.ensure_worker_flushed()?.send(WorkerMsg::Draw {
            req,
            reply: reply_tx,
        });
        if send_res.is_err() {
            self.last_vk_error = Some(String::from("vk_worker_disconnected"));
            return Err(GpuExecError::InvalidSurface("vk_worker_disconnected"));
        }
        let (
            rt_pixels_out,
            depth_out,
            stencil_out,
            ssbo_readbacks,
            storage_img_readbacks,
            xfb_readbacks,
        ) = self.finish_worker_reply(reply_rx.recv())?;

        let has_target_overlap = {
            let mut spans: Vec<(u64, u64)> = Vec::with_capacity(ctx.rts.len().saturating_add(1));
            for (opt_rt, swiz_opt) in ctx.rts.iter().zip(swizzled_rt_pixels.iter()) {
                if let (Some(rt), Some(swiz)) = (opt_rt, swiz_opt.as_ref()) {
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
        write_draw_readbacks_to_bus_gob_swap(
            &ctx.rts,
            &mut full_rt_pixels,
            &mut swizzled_rt_pixels,
            ctx.pixel_width,
            ctx.height,
            zeta_state,
            &ssbo_writebacks,
            (rt_pixels_out, depth_out, stencil_out, ssbo_readbacks),
            self.config.turing_gob_swap,
            bus,
            &mut self.scratch_buffers,
        )?;
        write_storage_image_readbacks_to_bus_gob_swap(
            &storage_img_writebacks,
            &storage_img_readbacks,
            self.config.turing_gob_swap,
            bus,
        )?;
        for (slot, bytes) in xfb_readbacks {
            if let Some(target) = xfb_targets.iter().find(|target| target.slot == slot)
                && !bytes.is_empty()
            {
                bus.write_gpu(target.address, &bytes)?;
            }
        }
        Ok(())
    }
}

/// Decodes Maxwell 3D `TRANSFORM_FEEDBACK` + `STREAM_OUT_LAYOUT` registers into a SPIR-V
/// [`XfbConfig`] and bounded per-slot capture targets `(slot, effective_va, alloc_bytes)`.
fn decode_maxwell_transform_feedback(
    cmd: &Maxwell3dDrawSnapshot,
    topology: Maxwell3dTopology,
) -> Result<TransformFeedback, GpuExecError> {
    const MAX_XFB_BUFFER_BYTES: u64 = 64 * 1024 * 1024;
    let Some(tfb) = cmd.transform_feedback.as_deref() else {
        return Ok((None, Vec::new()));
    };
    let draw_vert_count = cmd
        .index_buffer
        .map_or(u64::from(cmd.vertex_count), |ib| u64::from(ib.count));
    let max_vert_mult: u64 = if is_emulated_topology(cmd.topology) {
        3
    } else {
        match topology {
            Maxwell3dTopology::PointList
            | Maxwell3dTopology::LineList
            | Maxwell3dTopology::TriangleList => 1,
            Maxwell3dTopology::LineStrip => 2,
            Maxwell3dTopology::TriangleStrip
            | Maxwell3dTopology::TriangleFan
            | Maxwell3dTopology::Patches
            | Maxwell3dTopology::MeshGroups { .. } => 3,
        }
    };
    let bounded_by_vs = !cmd.gs_program.enabled && !cmd.tes_program.enabled;
    let inst_count = u64::from(cmd.instance_count.max(1));
    let mut varyings = Vec::new();
    let mut targets = Vec::new();
    for buf_idx in 0..4usize {
        let Some(buf) = tfb.buffers.get(buf_idx) else {
            continue;
        };
        let Some(ctrl) = tfb.controls.get(buf_idx) else {
            continue;
        };
        let Some((dst_va, raw_size)) = buf.effective_va_and_size() else {
            continue;
        };
        let vc = usize::try_from(ctrl.varying_count).unwrap_or(0).min(128);
        if vc == 0 || ctrl.stride == 0 {
            continue;
        }
        let stride_u16 = u16::try_from(ctrl.stride)
            .map_err(|_| GpuExecError::InvalidSurface("maxwell3d_xfb_stride_overflow"))?;
        let stream_u8 = u8::try_from(ctrl.stream)
            .map_err(|_| GpuExecError::InvalidSurface("maxwell3d_xfb_stream_overflow"))?;
        let buf_u8 = u8::try_from(buf_idx).unwrap_or(0);
        let mut slot = 0usize;
        let mut slot_has_varying = false;
        while slot < vc {
            let Some(attr) = tfb.layout_attr(buf_idx, slot) else {
                break;
            };
            // Maxwell STREAM_OUT_LAYOUT padding/skip sentinels (`0x00`, `0xFC..=0xFF`).
            if attr == 0 || attr >= 0xFC {
                slot = slot.saturating_add(1);
                continue;
            }
            let offset_u16 = u16::try_from(slot)
                .ok()
                .and_then(|s| s.checked_mul(4))
                .ok_or(GpuExecError::InvalidSurface(
                    "maxwell3d_xfb_offset_overflow",
                ))?;
            let comps = match attr {
                28 => {
                    let mut c = 1usize;
                    while c < 4
                        && slot.saturating_add(c) < vc
                        && tfb.layout_attr(buf_idx, slot.saturating_add(c))
                            == Some(28u8.saturating_add(u8::try_from(c).unwrap_or(0)))
                    {
                        c = c.saturating_add(1);
                    }
                    c
                }
                32..=159 => {
                    let first_comp = usize::from(attr.saturating_sub(32) & 3);
                    let mut c = 1usize;
                    while first_comp.saturating_add(c) < 4
                        && slot.saturating_add(c) < vc
                        && tfb.layout_attr(buf_idx, slot.saturating_add(c))
                            == Some(attr.saturating_add(u8::try_from(c).unwrap_or(0)))
                    {
                        c = c.saturating_add(1);
                    }
                    c
                }
                _ => 1,
            };
            let comps_u8 = u8::try_from(comps).unwrap_or(1);
            varyings.push((
                attr,
                XfbVarying {
                    buffer: buf_u8,
                    stream: stream_u8,
                    components: comps_u8,
                    offset: offset_u16,
                    stride: stride_u16,
                },
            ));
            slot_has_varying = true;
            slot = slot.saturating_add(comps);
        }
        if !slot_has_varying {
            continue;
        }
        let alloc_u64 = if bounded_by_vs {
            let est = draw_vert_count
                .saturating_mul(max_vert_mult)
                .saturating_mul(inst_count)
                .saturating_mul(u64::from(ctrl.stride));
            u64::from(raw_size).min(est).clamp(4, MAX_XFB_BUFFER_BYTES)
        } else {
            u64::from(raw_size).clamp(4, MAX_XFB_BUFFER_BYTES)
        };
        let alloc_u32 = u32::try_from(alloc_u64).unwrap_or(u32::MAX);
        targets.push(CaptureTarget::new(buf_u8, dst_va, alloc_u32));
    }
    if varyings.is_empty() || targets.is_empty() {
        return Ok((None, Vec::new()));
    }
    Ok((Some(Arc::new(XfbConfig { varyings })), targets))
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

pub(super) fn build_vertex_input_types_from_attribs(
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
