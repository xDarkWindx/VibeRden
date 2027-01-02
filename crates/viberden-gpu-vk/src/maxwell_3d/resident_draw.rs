//! Draws on resident surfaces.

use std::ops::BitOr;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

static RP_BEGINS: AtomicU64 = AtomicU64::new(0);
static RP_REUSES: AtomicU64 = AtomicU64::new(0);
static RP_ZETA_RO_KEPT: AtomicU64 = AtomicU64::new(0);
static RP_ZETA_RO_FB_BREAK: AtomicU64 = AtomicU64::new(0);
static RP_ZETA_UPGRADE_BREAK: AtomicU64 = AtomicU64::new(0);
static RP_OUTSIDE_PASS_BREAK: AtomicU64 = AtomicU64::new(0);
static RP_OUTSIDE_CAUSES: [AtomicU64; 13] = [
    AtomicU64::new(0),
    AtomicU64::new(0),
    AtomicU64::new(0),
    AtomicU64::new(0),
    AtomicU64::new(0),
    AtomicU64::new(0),
    AtomicU64::new(0),
    AtomicU64::new(0),
    AtomicU64::new(0),
    AtomicU64::new(0),
    AtomicU64::new(0),
    AtomicU64::new(0),
    AtomicU64::new(0),
];
static FB_TOP_KEYS: [AtomicU64; 8] = [
    AtomicU64::new(0),
    AtomicU64::new(0),
    AtomicU64::new(0),
    AtomicU64::new(0),
    AtomicU64::new(0),
    AtomicU64::new(0),
    AtomicU64::new(0),
    AtomicU64::new(0),
];
static FB_TOP_COUNTS: [AtomicU64; 8] = [
    AtomicU64::new(0),
    AtomicU64::new(0),
    AtomicU64::new(0),
    AtomicU64::new(0),
    AtomicU64::new(0),
    AtomicU64::new(0),
    AtomicU64::new(0),
    AtomicU64::new(0),
];

#[inline]
fn record_fb_shape(src_w: u32, src_h: u32, dst_w: u32, dst_h: u32) {
    let key = u64::from(src_w & 0xFFFF)
        | (u64::from(src_h & 0xFFFF) << 16)
        | (u64::from(dst_w & 0xFFFF) << 32)
        | (u64::from(dst_h & 0xFFFF) << 48);
    if key == 0 {
        return;
    }
    let mut min_idx = 0_usize;
    let mut min_cnt = u64::MAX;
    for i in 0..8 {
        let cur = FB_TOP_KEYS[i].load(Ordering::Relaxed);
        if cur == key {
            FB_TOP_COUNTS[i].fetch_add(1, Ordering::Relaxed);
            return;
        }
        if cur == 0 {
            FB_TOP_KEYS[i].store(key, Ordering::Relaxed);
            FB_TOP_COUNTS[i].store(1, Ordering::Relaxed);
            return;
        }
        let c = FB_TOP_COUNTS[i].load(Ordering::Relaxed);
        if c < min_cnt {
            min_cnt = c;
            min_idx = i;
        }
    }
    // Space-saving / Misra-Gries replacement so steady-state gameplay shapes displace low-count
    // boot/UI shapes without unbounded allocation.
    if min_cnt <= 1 {
        FB_TOP_KEYS[min_idx].store(key, Ordering::Relaxed);
        FB_TOP_COUNTS[min_idx].store(1, Ordering::Relaxed);
    } else {
        FB_TOP_COUNTS[min_idx].store(min_cnt - 1, Ordering::Relaxed);
    }
}

/// Returns up to 8 `(src_w, src_h, dst_w, dst_h, count)` FeedbackCopy shapes observed.
#[must_use]
pub fn global_fb_top_shapes() -> [(u32, u32, u32, u32, u64); 8] {
    let mut out = [(0, 0, 0, 0, 0); 8];
    for i in 0..8 {
        let key = FB_TOP_KEYS[i].load(Ordering::Relaxed);
        let cnt = FB_TOP_COUNTS[i].load(Ordering::Relaxed);
        if key != 0 && cnt != 0 {
            out[i] = (
                (key & 0xFFFF) as u32,
                ((key >> 16) & 0xFFFF) as u32,
                ((key >> 32) & 0xFFFF) as u32,
                ((key >> 48) & 0xFFFF) as u32,
                cnt,
            );
        }
    }
    out
}
static RP_END_CAUSES: [AtomicU64; 7] = [
    AtomicU64::new(0),
    AtomicU64::new(0),
    AtomicU64::new(0),
    AtomicU64::new(0),
    AtomicU64::new(0),
    AtomicU64::new(0),
    AtomicU64::new(0),
];

#[inline]
pub(super) fn record_rp_end_cause(idx: usize) {
    if let Some(c) = RP_END_CAUSES.get(idx) {
        c.fetch_add(1, Ordering::Relaxed);
    }
}

#[inline]
pub(super) fn record_rp_batch_totals(begins: u32, reuses: u32) {
    if begins != 0 {
        RP_BEGINS.fetch_add(u64::from(begins), Ordering::Relaxed);
    }
    if reuses != 0 {
        RP_REUSES.fetch_add(u64::from(reuses), Ordering::Relaxed);
    }
}

/// Returns `[begins, reuses, zeta_ro_kept, zeta_ro_fb_break, zeta_upgrade_break, outside_pass_break,
/// end_bar, end_cp, end_list, end_swr, end_supd, end_rt, end_comp]`.
#[must_use]
pub fn global_render_pass_diag() -> [u64; 13] {
    [
        RP_BEGINS.load(Ordering::Relaxed),
        RP_REUSES.load(Ordering::Relaxed),
        RP_ZETA_RO_KEPT.load(Ordering::Relaxed),
        RP_ZETA_RO_FB_BREAK.load(Ordering::Relaxed),
        RP_ZETA_UPGRADE_BREAK.load(Ordering::Relaxed),
        RP_OUTSIDE_PASS_BREAK.load(Ordering::Relaxed),
        RP_END_CAUSES[0].load(Ordering::Relaxed),
        RP_END_CAUSES[1].load(Ordering::Relaxed),
        RP_END_CAUSES[2].load(Ordering::Relaxed),
        RP_END_CAUSES[3].load(Ordering::Relaxed),
        RP_END_CAUSES[4].load(Ordering::Relaxed),
        RP_END_CAUSES[5].load(Ordering::Relaxed),
        RP_END_CAUSES[6].load(Ordering::Relaxed),
    ]
}

/// Returns `[ubo, rt_up, zeta_up, rsi_up, rsi_bar, fb, mc, dtex, transient_simg, fb_corner,
/// fb_fmt, fb_hit_stale, fb_miss]` counts.
#[must_use]
pub fn global_outside_break_diag() -> [u64; 13] {
    [
        RP_OUTSIDE_CAUSES[0].load(Ordering::Relaxed),
        RP_OUTSIDE_CAUSES[1].load(Ordering::Relaxed),
        RP_OUTSIDE_CAUSES[2].load(Ordering::Relaxed),
        RP_OUTSIDE_CAUSES[3].load(Ordering::Relaxed),
        RP_OUTSIDE_CAUSES[4].load(Ordering::Relaxed),
        RP_OUTSIDE_CAUSES[5].load(Ordering::Relaxed),
        RP_OUTSIDE_CAUSES[6].load(Ordering::Relaxed),
        RP_OUTSIDE_CAUSES[7].load(Ordering::Relaxed),
        RP_OUTSIDE_CAUSES[8].load(Ordering::Relaxed),
        RP_OUTSIDE_CAUSES[9].load(Ordering::Relaxed),
        RP_OUTSIDE_CAUSES[10].load(Ordering::Relaxed),
        RP_OUTSIDE_CAUSES[11].load(Ordering::Relaxed),
        RP_OUTSIDE_CAUSES[12].load(Ordering::Relaxed),
    ]
}

use ash::vk;
use ash::vk::{
    AccessFlags as Acc, BufferUsageFlags as BufUse, ImageLayout as Lay, MemoryPropertyFlags as Mpf,
    PipelineStageFlags as Stg,
};
use viberden_shader::ShaderStage;
use viberden_types::ImageHandle;

use super::barriers::{
    cmd_resident_surface_barrier, cmd_resident_surface_barrier_layers, graphics_shader_stages,
};
use super::copy_images::{
    CopyImageKind, CopyImageShape, MipChainCopy, MipChainRequest, is_in_heap,
    record_mip_chain_copies,
};
use super::descriptors::{
    CbufSlices, GEOMETRY_UPLOAD_ALIGN, alloc_transient_buffer, bind_bindless_heap,
    cmd_ssbo_write_barrier_if_needed, prepare_descriptors, record_storage_images_readback,
    record_storage_images_upload,
};
use super::fused_draw::{
    DrawTransient, FusedTexUpload, MESH_DRAW_BYTES, check_mesh_groups,
    record_draw_invocation_cached, record_mesh_draw_if,
};
use super::perf::Vk3dPerfAtomics;
use super::pipeline::{
    cmd_set_depth_bias_with_repr, cmd_set_depth_bounds, validate_depth_bias_params,
};
use super::requests::{ResidentDrawOutput, ResidentDrawRequest, ResidentTexSource};
use super::ssbos::is_shared_geometry;
use super::surface_images::cube_flag;
use super::target_io::encode_u24_le_to_f32_le;
use super::targets::CachedFeedbackImage;
use super::vertex::{DUMMY_ZERO_VERTEX_INDEX_BYTES, find_vertex_buffer_bytes};
use super::viewport::{effective_vk_viewport_for_depth_clamp, resolve_draw_viewport_and_scissor};
use super::xfb::{XfbCapture, cmd_begin_xfb, cmd_end_xfb, cmd_xfb_host_barrier, prepare_xfb};
use super::zpass_counter::{
    GpuCondState, record_gpu_cond_draw_const_culled, record_gpu_cond_draw_predicated,
};
use super::{COLOR_LAYERS, MAX_COLOR_ATTACHMENTS, Maxwell3dVkSession, Res, finished_err};
use crate::Maxwell3dVkPipeline;
use crate::VkBackendError as E;
use crate::bindless_heap::HEAP_BIND_STAGE;
use crate::crash_trail::Step;
use crate::maxwell_3d::DrawKind;
use crate::maxwell_3d_state::{
    BlendState, BoundTextureSlot, DEPTH_LAYERS, DepthBiasMode, MaxwellDepthFormat, STENCIL_LAYERS,
    resolve_host_depth_vk_format,
};
use crate::resident_surfaces::{FxHashSet, IDENTITY_SWIZZLE, ResidentSurfaceKey};
use crate::resources::{VkBufferEntry, copy_format_for_view, dev_handles};

/// Resident depth surface, its depth and stencil upload buffers, and its extent.
type ZetaUpload = (
    ImageHandle,
    Option<vk::Buffer>,
    Option<vk::Buffer>,
    u32,
    u32,
);

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) struct ActiveRenderPassKey {
    render_area: vk::Rect2D,
    layers: u32,
    rasterizer_discard: bool,
    /// `(image_view, image_layout, store)` per color attachment (`[..color_view_count]`).
    color_views: [(vk::ImageView, vk::ImageLayout, bool); MAX_COLOR_ATTACHMENTS],
    color_view_count: usize,
    depth_view: Option<(vk::ImageView, vk::ImageLayout, bool)>,
    stencil_view: Option<(vk::ImageView, vk::ImageLayout, bool)>,
}

impl ActiveRenderPassKey {
    #[inline]
    fn matches_asymmetric(&self, want: &Self, allow_zeta_ro_in_writable: bool) -> bool {
        if self.render_area != want.render_area
            || self.layers != want.layers
            || self.rasterizer_discard != want.rasterizer_discard
            || self.color_view_count != want.color_view_count
            || self.color_views.get(..self.color_view_count)
                != want.color_views.get(..want.color_view_count)
        {
            return false;
        }
        let att_ok = |active: Option<(vk::ImageView, vk::ImageLayout, bool)>,
                      desired: Option<(vk::ImageView, vk::ImageLayout, bool)>| {
            match (active, desired) {
                (None, None) => true,
                (Some((av, al, aw)), Some((wv, wl, ww))) => {
                    av == wv && al == wl && (aw == ww || (allow_zeta_ro_in_writable && aw && !ww))
                }
                _ => false,
            }
        };
        att_ok(self.depth_view, want.depth_view) && att_ok(self.stencil_view, want.stencil_view)
    }

    #[inline]
    fn is_zeta_writable(&self) -> bool {
        self.depth_view.is_some_and(|(_, _, w)| w) || self.stencil_view.is_some_and(|(_, _, w)| w)
    }
}

/// Reusable per-draw scratch vectors owned by [`Maxwell3dVkSession`] so steady-state resident
/// draws avoid per-draw Windows process-heap alloc/free churn.
#[derive(Default)]
pub(super) struct ResidentDrawScratch {
    transient_bound_keys: Vec<(u8, u32)>,
    non_persistent_bound_keys: Vec<(u8, u32)>,
    protected_handles: Vec<ImageHandle>,
    rt_handles: Vec<Option<ImageHandle>>,
    rt_upload_bufs: Vec<Option<(ImageHandle, vk::Buffer, u32, u32)>>,
    feedback_copies: Vec<(
        ImageHandle,
        vk::Image,
        vk::ImageAspectFlags,
        CopyImageShape,
        vk::ImageLayout,
        vk::ImageLayout,
    )>,
    mip_chain_copies: Vec<MipChainCopy>,
    direct_tex_transitions: Vec<(ImageHandle, vk::ImageAspectFlags)>,
    rsi_handles: Vec<ImageHandle>,
    rsi_upload_bufs: Vec<(ImageHandle, vk::Buffer, u32, u32, u32, u32)>,
    resident_storage_views: Vec<(ShaderStage, u32, vk::ImageView)>,
    vbs: Vec<(u32, vk::Buffer, u64, u64)>,
    tex_uploads: Vec<FusedTexUpload>,
    ubo_gpu_copies: Vec<(vk::Buffer, u64, vk::Buffer, u64, u64)>,
    /// The buffers of guest memory that the draw reads (all bound SSBOs/UBOs/VB/IB/indirect/texels).
    read_buffers: Vec<u64>,
    /// Subset of `read_buffers` read via non-RW paths (excludes SSBOs written by this draw).
    non_rw_read_buffers: Vec<u64>,
    /// Reusable batch arrays for `vkCmdBindVertexBuffers2` coalescing (avoids 384-byte stack
    /// zero-initialization on every draw).
    vb_run_bufs: [vk::Buffer; 16],
    vb_run_offs: [u64; 16],
    vb_run_sizes: [u64; 16],
}

impl ResidentDrawScratch {
    fn clear(&mut self) {
        self.transient_bound_keys.clear();
        self.non_persistent_bound_keys.clear();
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
        self.tex_uploads.clear();
        self.ubo_gpu_copies.clear();
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) struct ActivePassFastKey {
    layers: u32,
    rt_count: u8,
    rts: [Option<(ImageHandle, vk::Format)>; MAX_COLOR_ATTACHMENTS],
    zeta: Option<(ImageHandle, bool)>,
    rasterizer_discard: bool,
}

impl ActivePassFastKey {
    #[inline]
    pub(super) fn contains_handle(&self, handle: ImageHandle) -> bool {
        if self.zeta.is_some_and(|(h, _)| h == handle) {
            return true;
        }
        self.rts
            .iter()
            .take(usize::from(self.rt_count))
            .flatten()
            .any(|&(h, _)| h == handle)
    }

    #[inline]
    fn matches_asymmetric(&self, want: &Self, allow_zeta_ro_in_writable: bool) -> bool {
        if self.layers != want.layers
            || self.rt_count != want.rt_count
            || self.rasterizer_discard != want.rasterizer_discard
            || self.rts != want.rts
        {
            return false;
        }
        match (self.zeta, want.zeta) {
            (None, None) => true,
            (Some((ah, aw)), Some((wh, ww))) => {
                ah == wh && (aw == ww || (allow_zeta_ro_in_writable && aw && !ww))
            }
            _ => false,
        }
    }
}

const fn step_of_draw(
    pipeline: &Maxwell3dVkPipeline,
    kind: DrawKind<'_>,
    is_predicated: bool,
) -> Step {
    let (count, is_indexed, is_indirect) = match kind {
        DrawKind::Arrays {
            vertex_count,
            instance_count,
            indirect_slot,
            ..
        } => (
            [vertex_count, instance_count],
            false,
            indirect_slot.is_some(),
        ),
        DrawKind::Indexed {
            index_count,
            instance_count,
            ..
        } => ([index_count, instance_count], true, false),
    };
    Step::Draw {
        shaders: pipeline.shader_names,
        count,
        is_mesh: pipeline.is_mesh,
        is_indexed,
        is_indirect,
        is_predicated,
    }
}

impl Maxwell3dVkSession {
    /// Runs a mesh draw that the card leaves out when it finds 0 at `count`.
    fn draw_mesh_if(
        &mut self,
        mesh_dev: &ash::ext::mesh_shader::Device,
        cb: vk::CommandBuffer,
        kind: DrawKind<'_>,
        count: (vk::Buffer, u64),
        transient: &mut DrawTransient,
    ) -> Res<()> {
        let DrawKind::Arrays {
            vertex_count: groups,
            indirect_slot,
            ..
        } = kind
        else {
            return Err(E::RecorderStateViolation("mesh_draw_with_index_buffer"));
        };
        let arguments = if let Some(slot) = indirect_slot {
            if let Some((gx, gy, gz)) = self.list_slots.inline_mesh_draw_args(slot) {
                let mut bytes = [0; MESH_DRAW_BYTES];
                for (four, word) in bytes.chunks_exact_mut(4).zip([gx, gy, gz]) {
                    four.copy_from_slice(&word.to_le_bytes());
                }
                let ctx = self.context.as_ref().ok_or_else(finished_err)?;
                let host = Mpf::HOST_VISIBLE.bitor(Mpf::HOST_COHERENT);
                let usage = BufUse::INDIRECT_BUFFER;
                alloc_transient_buffer(
                    ctx,
                    &mut self.upload_arena,
                    &bytes,
                    4,
                    usage,
                    host,
                    transient,
                )?
            } else {
                (self.list_slots.mesh_draw_arguments(slot))
                    .ok_or(E::RecorderStateViolation("missing_list_slot_buffer"))?
            }
        } else {
            let mut bytes = [0; MESH_DRAW_BYTES];
            for (four, word) in bytes.chunks_exact_mut(4).zip([groups, 1, 1]) {
                four.copy_from_slice(&word.to_le_bytes());
            }
            let ctx = self.context.as_ref().ok_or_else(finished_err)?;
            let host = Mpf::HOST_VISIBLE.bitor(Mpf::HOST_COHERENT);
            let usage = BufUse::INDIRECT_BUFFER;
            alloc_transient_buffer(
                ctx,
                &mut self.upload_arena,
                &bytes,
                4,
                usage,
                host,
                transient,
            )?
        };
        record_mesh_draw_if(mesh_dev, cb, arguments, count);
        Ok(())
    }

    /// Returns `true` when no render pass is open or `(rts, zeta, rasterizer_discard)` definitely
    /// switches render passes so ending the active pass or hoisting SSBO updates before this draw
    /// breaks zero active render passes.
    #[inline]
    pub(crate) fn attachments_switch_render_pass(
        &self,
        rts: &[Option<super::ResidentRtAttachmentReq>],
        zeta: Option<&super::ResidentZetaAttachmentReq>,
        rasterizer_discard: bool,
    ) -> bool {
        if self.active_render_pass.is_none() {
            return true;
        }
        let Some(fast) = self.active_pass_fast else {
            return false;
        };
        if fast.rasterizer_discard != rasterizer_discard || rts.len() != usize::from(fast.rt_count)
        {
            return true;
        }
        for (opt_rt, opt_fast) in rts.iter().zip(fast.rts.iter()) {
            match (opt_rt, opt_fast) {
                (None, None) => {}
                (Some(rt), Some((fh, ff))) => {
                    if rt.handle.is_some_and(|h| h != *fh) || rt.vk_format != *ff {
                        return true;
                    }
                }
                _ => return true,
            }
        }
        match (zeta, fast.zeta) {
            (None, None) => false,
            (Some(z), Some((zh, _))) => z.handle.is_some_and(|h| h != zh),
            _ => true,
        }
    }

    /// Returns `true` when no render pass is open or `req` definitely switches render targets so
    /// flushing `pending_cb` before recording `req` breaks zero active render passes.
    #[inline]
    fn draw_switches_render_pass(&self, req: &ResidentDrawRequest<'_>) -> bool {
        self.attachments_switch_render_pass(
            req.rts,
            req.zeta,
            req.desc.rasterizer_state.rasterizer_discard_enable,
        )
    }

    pub(crate) fn execute_resident_draw(
        &mut self,
        req: &ResidentDrawRequest<'_>,
        force_flush: bool,
    ) -> Res<ResidentDrawOutput> {
        let dev = {
            let ctx = self.context.as_ref().ok_or_else(finished_err)?;
            let (_, dev) = dev_handles(ctx)?;
            Arc::clone(dev)
        };
        self.execute_resident_draw_with_dev(&dev, req, force_flush)
    }

    pub(crate) fn execute_resident_draw_with_dev(
        &mut self,
        dev: &ash::Device,
        req: &ResidentDrawRequest<'_>,
        force_flush: bool,
    ) -> Res<ResidentDrawOutput> {
        let t_draw = self.perf.start_timer();
        const EAGER_PHASE_MIN_OPS: u32 = 160;
        const EAGER_PHASE_MIN_INTERVAL: std::time::Duration =
            std::time::Duration::from_micros(1500);
        if self.pending_cb.is_some() {
            if self.active_render_pass.is_none()
                && self.has_unsubmitted_eager_ssbo_readbacks()
                && (self.pending_ops >= EAGER_PHASE_MIN_OPS
                    || ((self.pending_ops & 15) == 0
                        && self
                            .last_submit_at
                            .is_none_or(|t| t.elapsed() >= EAGER_PHASE_MIN_INTERVAL)))
            {
                self.submit_if_eager_ssbo_pending(super::perf::SubmitCause::EagerPhase)?;
            } else if self.pending_ops >= super::batch::SOFT_BATCHED_RESIDENT_OPS
                && self.draw_switches_render_pass(req)
            {
                self.submit_pending_batch_async_with_cause(super::perf::SubmitCause::BatchCap)?;
            }
        }
        let mut transient = self
            .draw_transient_scratch
            .take()
            .unwrap_or_else(|| Box::new(DrawTransient::empty()));
        let mut scratch = self
            .resident_draw_scratch
            .take()
            .unwrap_or_else(|| Box::new(ResidentDrawScratch::default()));
        // `scratch` is always cleared on exit below (and fresh defaults are empty).
        let mut tex_uploads = std::mem::take(&mut scratch.tex_uploads);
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
        if !req.ssbo_updates.is_empty() {
            let t_ss_upd = self.perf.start_timer();
            let apply_res = self.upload_resident_ssbos(req.ssbo_updates);
            if let Err(e) = apply_res {
                let _ = self.flush_pending_batch();
                self.retire(std::mem::replace(&mut *transient, DrawTransient::empty()));
                self.batch_retained_pipelines.clear();
                scratch.tex_uploads = tex_uploads;
                self.resident_draw_scratch = Some(scratch);
                self.draw_transient_scratch = Some(transient);
                return Err(e);
            }
            Vk3dPerfAtomics::add_ns_opt(&self.perf.wk_ssbo_ns, t_ss_upd);
        }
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
            let pid = req.preamble_id;
            let pid_slot = (pid as usize) & (super::VALIDATED_PREAMBLE_SLOTS - 1);
            if pid == 0 || self.validated_preamble_ids[pid_slot] != pid {
                req.desc
                    .vertex_layout
                    .validate_against(&self.device_limits)?;
                if pid != 0 {
                    self.validated_preamble_ids[pid_slot] = pid;
                }
            }
            let (prepared_ib, zero_draw) = self.validate_resident_draw_kind(req)?;
            self.execute_resident_draw_inner(
                dev,
                req,
                prepared_ib.as_deref(),
                zero_draw,
                vk_vp,
                vk_sc,
                depth_bias,
                force_flush,
                &mut transient,
                &mut scratch,
                &mut tex_uploads,
                &mut tex_uploads_recorded,
            )
        })();
        if res.is_err() {
            // Commit first-time resident texture uploads before flushing so subsequent async draws
            // referencing those content IDs never observe missing resident resources.
            if !transient.pending_textures.is_empty() {
                if !tex_uploads_recorded && !tex_uploads.is_empty() {
                    let upload_ok = self
                        .record_draw_texture_uploads(dev, &tex_uploads, &mut transient)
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
            self.retire_persistent_desc_pool();
            self.retire(std::mem::replace(&mut *transient, DrawTransient::empty()));
            self.batch_retained_pipelines.clear();
            let t_ret = self.perf.start_timer();
            let live: FxHashSet<vk::Image> = self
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
        tex_uploads.clear();
        scratch.tex_uploads = tex_uploads;
        scratch.clear();
        self.resident_draw_scratch = Some(scratch);
        self.draw_transient_scratch = Some(transient);
        Vk3dPerfAtomics::add_ns_opt(&self.perf.wk_draw_ns, t_draw);
        res
    }

    fn record_draw_texture_uploads(
        &mut self,
        dev: &ash::Device,
        uploads: &[FusedTexUpload],
        transient: &mut DrawTransient,
    ) -> Res<()> {
        let cb = self.acquire_batched_command_buffer()?;
        self.end_active_render_pass(dev, cb);
        let ctx = self.context.as_ref().ok_or_else(finished_err)?;
        Self::record_fused_tex_uploads(&mut self.astc_gpu, ctx, dev, cb, uploads, transient)?;
        if uploads.iter().any(|u| u.astc_gpu_block_dims.is_some()) {
            self.reset_bound_compute_state();
        }
        Ok(())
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
        dev: &ash::Device,
        req: &ResidentDrawRequest<'_>,
        prepared_ib: Option<&[u8]>,
        zero_draw: bool,
        vk_vp: vk::Viewport,
        vk_sc: vk::Rect2D,
        depth_bias: (f32, f32, f32),
        force_flush: bool,
        transient: &mut DrawTransient,
        scratch: &mut ResidentDrawScratch,
        tex_uploads_out: &mut Vec<FusedTexUpload>,
        tex_uploads_recorded: &mut bool,
    ) -> Res<ResidentDrawOutput> {
        let host_flags = Mpf::HOST_VISIBLE.bitor(Mpf::HOST_COHERENT);
        let t_tex = self.perf.start_timer();
        let has_texel_window = self.prepare_resident_texture_uploads_into(
            req.decoded_tex_banks,
            req.decoded_textures,
            req.heap.as_ref(),
            transient,
            Some(&mut scratch.transient_bound_keys),
            true,
            tex_uploads_out,
        )?;
        if !scratch.transient_bound_keys.is_empty() {
            scratch
                .non_persistent_bound_keys
                .extend_from_slice(&scratch.transient_bound_keys);
        }
        // Like buffer uploads, the texels live in the arena of this batch: binding the heap below may
        // submit it, and the copies have to go with it.
        if !tex_uploads_out.is_empty() {
            self.record_draw_texture_uploads(dev, tex_uploads_out, transient)?;
            *tex_uploads_recorded = true;
        }
        Vk3dPerfAtomics::add_ns_opt(&self.perf.wk_tex_ns, t_tex);

        // Single-pass O(1) resolution of RT, ZETA, and storage-image handles via `find_with_id`.
        // When consecutive draws share an immutable `CachedRtZetaReqs` (`rt_zeta_memo_id != 0`)
        // with unchanged surface topology and no storage images / deferred leftovers, reuse the
        // resolved handles directly without per-draw `find_with_id` or `packing_meta` comparisons.
        let rt_handles = &mut scratch.rt_handles;
        let rt_upload_bufs = &mut scratch.rt_upload_bufs;
        let mut zeta_handle: Option<ImageHandle> = None;
        let mut zeta_upload_bufs: Option<ZetaUpload> = None;
        let rt_zeta_memo_fast = if req.rt_zeta_memo_id != 0
            && req.resident_storage_images.is_empty()
            && self.deferred_rests.is_empty()
            && let Some((m_id, m_rev, m_rts, m_len, m_zeta)) = self.last_rt_zeta_memo
            && m_id == req.rt_zeta_memo_id
            && m_rev == self.resident_surfaces.topology_revision()
        {
            if let Some(heap) = &req.heap {
                self.hold_heap_surfaces(heap);
            }
            if let Some(slice) = m_rts.get(..usize::from(m_len)) {
                rt_handles.extend_from_slice(slice);
            }
            zeta_handle = m_zeta;
            true
        } else {
            let mut resolved_rts: [Option<ImageHandle>; MAX_COLOR_ATTACHMENTS] =
                [None; MAX_COLOR_ATTACHMENTS];
            let mut makes_images = false;
            for (idx, opt_rt) in req.rts.iter().enumerate() {
                if let Some(rt) = opt_rt {
                    let found = self
                        .resident_surfaces
                        .find_with_id(&rt.key, rt.handle, rt.image_id);
                    if let Some(slot) = resolved_rts.get_mut(idx) {
                        *slot = found;
                    }
                    if found.is_none() {
                        makes_images = true;
                    }
                }
            }
            let resolved_zeta = req.zeta.and_then(|z| {
                let found = self
                    .resident_surfaces
                    .find_with_id(&z.key, z.handle, z.image_id);
                if found.is_none() {
                    makes_images = true;
                }
                found
            });
            if !makes_images && !req.resident_storage_images.is_empty() {
                makes_images = req.resident_storage_images.iter().any(|rsi| {
                    self.resident_surfaces
                        .find_with_id(&rsi.key, rsi.handle, None)
                        .is_none()
                });
            }
            if makes_images {
                let protected_handles = &mut scratch.protected_handles;
                for (idx, opt_rt) in req.rts.iter().enumerate() {
                    if let Some(rt) = opt_rt
                        && let Some(h) = resolved_rts.get(idx).copied().flatten().or_else(|| {
                            self.resident_surfaces
                                .find_with_id(&rt.key, rt.handle, rt.image_id)
                        })
                    {
                        protected_handles.push(h);
                    }
                }
                if let Some(h) = resolved_zeta {
                    protected_handles.push(h);
                }
                for rtex in req.all_resident_textures() {
                    match &rtex.source {
                        ResidentTexSource::Direct {
                            handle,
                            image_id,
                            surface_key,
                            ..
                        }
                        | ResidentTexSource::FeedbackCopy {
                            handle,
                            image_id,
                            surface_key,
                            ..
                        } => {
                            if let Some(h) = self
                                .resident_surfaces
                                .find_with_id(surface_key, *handle, *image_id)
                            {
                                protected_handles.push(h);
                            }
                        }
                        ResidentTexSource::MipChainAssemble { mips, .. } => {
                            for slice in mips.iter() {
                                protected_handles.extend(slice.images_in(&self.resident_surfaces));
                            }
                        }
                    }
                }
                for rsi in req.resident_storage_images {
                    if let Some(h) = self
                        .resident_surfaces
                        .find_with_id(&rsi.key, rsi.handle, None)
                    {
                        protected_handles.push(h);
                    }
                }
            }
            let protected_handles = &mut scratch.protected_handles;
            if let Some(heap) = &req.heap {
                self.hold_heap_surfaces(heap);
            }

            // Ensure all RT and ZETA resident entries exist and upload initial data for misses.
            for (idx, opt_rt) in req.rts.iter().enumerate() {
                let Some(rt) = opt_rt else {
                    rt_handles.push(None);
                    rt_upload_bufs.push(None);
                    continue;
                };
                let resolved_h = resolved_rts.get(idx).copied().flatten();
                let h = if !makes_images
                    && rt.initial_pixels.is_none()
                    && let Some(cand_h) = resolved_h
                    && (self.deferred_rests.is_empty()
                        || !self
                            .resident_surfaces
                            .get_by_handle(cand_h)
                            .is_some_and(|e| e.deferred_leftover))
                    && self
                        .resident_surfaces
                        .touch_and_sync_packing_meta(cand_h, &rt.packing_meta)
                {
                    cand_h
                } else {
                    let h_opt = self.ensure_resident_color_entry(
                        resolved_h.or(rt.handle),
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
                    let buf =
                        VkBufferEntry::create(ctx, len, BufUse::TRANSFER_SRC, host_flags, false)?;
                    buf.write_host(ctx, pixels)?;
                    let vk_buf = buf.buffer;
                    transient.owned_buffers.push(buf);
                    rt_upload_bufs.push(Some((h, vk_buf, rt.key.width, rt.key.height)));
                } else {
                    rt_upload_bufs.push(None);
                }
            }

            if let Some(z) = req.zeta {
                let h = if !makes_images
                    && z.initial_depth.is_none()
                    && z.initial_stencil.is_none()
                    && let Some(cand_h) = resolved_zeta
                    && (self.deferred_rests.is_empty()
                        || !self
                            .resident_surfaces
                            .get_by_handle(cand_h)
                            .is_some_and(|e| e.deferred_leftover))
                    && self
                        .resident_surfaces
                        .touch_and_sync_packing_meta(cand_h, &z.packing_meta)
                {
                    cand_h
                } else {
                    let h_opt = self.ensure_resident_zeta_entry(
                        resolved_zeta.or(z.handle),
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
                    let buf =
                        VkBufferEntry::create(ctx, len, BufUse::TRANSFER_SRC, host_flags, false)?;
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
                    let buf =
                        VkBufferEntry::create(ctx, len, BufUse::TRANSFER_SRC, host_flags, false)?;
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
            if req.rt_zeta_memo_id != 0
                && !makes_images
                && req.resident_storage_images.is_empty()
                && self.deferred_rests.is_empty()
                && rt_upload_bufs.iter().all(Option::is_none)
                && zeta_upload_bufs.is_none()
                && rt_handles.len() <= MAX_COLOR_ATTACHMENTS
                && req
                    .rts
                    .iter()
                    .flatten()
                    .all(|rt| rt.region_write_epoch.is_none() && rt.page_stamps.is_empty())
                && req
                    .zeta
                    .is_none_or(|z| z.region_write_epoch.is_none() && z.page_stamps.is_empty())
                && let Ok(rt_len_u8) = u8::try_from(rt_handles.len())
            {
                let mut arr = [None; MAX_COLOR_ATTACHMENTS];
                for (dst, &src) in arr.iter_mut().zip(rt_handles.iter()) {
                    *dst = src;
                }
                self.last_rt_zeta_memo = Some((
                    req.rt_zeta_memo_id,
                    self.resident_surfaces.topology_revision(),
                    arr,
                    rt_len_u8,
                    zeta_handle,
                ));
            }
            false
        };
        let protected_handles = &mut scratch.protected_handles;

        // Prepare resident RT-as-texture and feedback-copy bindings before descriptor creation.
        let feedback_copies = &mut scratch.feedback_copies;
        let mip_chain_copies = &mut scratch.mip_chain_copies;
        let direct_tex_transitions = &mut scratch.direct_tex_transitions;

        let heap_resident = req
            .heap
            .as_ref()
            .map_or(&[][..], |h| &h.resident_bindings[..]);
        if req.has_resident_textures() || !heap_resident.is_empty() {
            let t_fb = self.perf.start_timer();
            let resident_items = req
                .all_resident_textures()
                .map(|r| ((r.stage.as_u8(), r.slot), r))
                .chain(heap_resident.iter().map(|r| ((HEAP_BIND_STAGE, r.slot), r)));
            for (map_key, rtex) in resident_items {
            self.device_limits.check_view(rtex.view_type)?;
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
                    image_id,
                    surface_key,
                    vk_format,
                    aspect,
                    swizzle,
                } => {
                    let resolved_h = self
                        .resident_surfaces
                        .find_with_id(surface_key, *handle, *image_id)
                        .ok_or_else(finished_err)?;
                    if !self.deferred_rests.is_empty()
                        && self
                            .resident_surfaces
                            .get_by_handle(resolved_h)
                            .is_some_and(|e| e.deferred_leftover)
                    {
                        self.materialize_deferred_leftover(surface_key)?;
                    }
                    let ctx = self.context.as_ref().ok_or_else(finished_err)?;
                    let (_, dev) = dev_handles(ctx)?;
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
                    image_id,
                    surface_key,
                    vk_format,
                    aspect,
                    swizzle,
                    copy_extent,
                } => {
                    let resolved_h = self
                        .resident_surfaces
                        .find_with_id(surface_key, *handle, *image_id)
                        .ok_or_else(finished_err)?;
                    if !self.deferred_rests.is_empty()
                        && self
                            .resident_surfaces
                            .get_by_handle(resolved_h)
                            .is_some_and(|e| e.deferred_leftover)
                    {
                        self.materialize_deferred_leftover(surface_key)?;
                    }
                    let (first_phys, src_dims, shape, aspect_all, src_image_id, src_producer_gen) = {
                        let entry = self
                            .resident_surfaces
                            .get_by_handle(resolved_h)
                            .ok_or_else(finished_err)?;
                        let (w, h) = copy_extent.unwrap_or((entry.key.width, entry.key.height));
                        (
                            entry.key.phys_ranges.first().copied().unwrap_or((0, 0)),
                            (entry.key.width, entry.key.height),
                            CopyImageShape {
                                width: w.min(entry.key.width).max(1),
                                height: h.min(entry.key.height).max(1),
                                mip_levels: 1,
                                array_layers: entry.key.array_layers.max(1),
                                kind: CopyImageKind::flat_or_cube(
                                    !cube_flag(&entry.key).is_empty(),
                                ),
                                format: copy_format_for_view(entry.base_format, *vk_format),
                                sample_count: entry.key.sample_count.to_vk(),
                            },
                            entry.aspects(),
                            entry.image_id,
                            entry.content.producer_gen(),
                        )
                    };
                    let cache_key = (first_phys, shape.width, shape.height, shape.format);
                    let tex_layout = Lay::SHADER_READ_ONLY_OPTIMAL;
                    let (fb_img, fb_view) = if let Some(cached) =
                        self.feedback_copy_cache.use_of(&cache_key)
                        && cached.fb.shape.array_layers == shape.array_layers
                        && cached.fb.shape.sample_count == shape.sample_count
                        && cached.fb.shape.kind == shape.kind
                    {
                        let ctx = self.context.as_ref().ok_or_else(finished_err)?;
                        let (_, dev) = dev_handles(ctx)?;
                        let fb_view = cached.fb.get_or_create_view(
                            dev,
                            (*vk_format, *aspect, *swizzle, rtex.view_type),
                        )?;
                        let fb_img = cached.fb.image;
                        if cached.source_image_id != src_image_id
                            || cached.source_producer_gen != src_producer_gen
                        {
                            let old_fb_layout = cached.current_layout;
                            cached.source_image_id = src_image_id;
                            cached.source_producer_gen = src_producer_gen;
                            cached.current_layout = tex_layout;
                            self.perf.wk_fb_copies.fetch_add(1, Ordering::Relaxed);
                            RP_OUTSIDE_CAUSES[if copy_extent.is_some() { 9 } else { 10 }]
                                .fetch_add(1, Ordering::Relaxed);
                            RP_OUTSIDE_CAUSES[11].fetch_add(1, Ordering::Relaxed);
                            record_fb_shape(src_dims.0, src_dims.1, shape.width, shape.height);
                            feedback_copies.push((
                                resolved_h,
                                fb_img,
                                aspect_all,
                                shape,
                                old_fb_layout,
                                tex_layout,
                            ));
                        }
                        (fb_img, fb_view)
                    } else {
                        if let Some(old) = self.feedback_copy_cache.remove(&cache_key) {
                            let old_img = old.fb.image;
                            self.bound_textures.retain(|_, b| b.image != old_img);
                            transient.pooled_feedback_images.push(old.fb);
                        }
                        let copy = CachedFeedbackImage {
                            fb: self.take_copy_image(shape)?,
                            source_image_id: 0,
                            source_producer_gen: u64::MAX,
                            current_layout: Lay::UNDEFINED,
                        };
                        let heap = self.bindless_heap.as_ref();
                        let in_heap = |kept: &CachedFeedbackImage| is_in_heap(heap, &kept.fb);
                        let evicted = self.feedback_copy_cache.insert(cache_key, copy, in_heap);
                        if !evicted.is_empty() {
                            for old in &evicted {
                                let old_img = old.fb.image;
                                self.bound_textures.retain(|_, b| b.image != old_img);
                            }
                            (transient.pooled_feedback_images)
                                .extend(evicted.into_iter().map(|old| old.fb));
                        }
                        self.note_kept_copies();
                        let ctx = self.context.as_ref().ok_or_else(finished_err)?;
                        let (_, dev) = dev_handles(ctx)?;
                        let cached = (self.feedback_copy_cache)
                            .use_of(&cache_key)
                            .ok_or_else(finished_err)?;
                        let fb_view = cached.fb.get_or_create_view(
                            dev,
                            (*vk_format, *aspect, *swizzle, rtex.view_type),
                        )?;
                        let fb_img = cached.fb.image;
                        let old_fb_layout = cached.current_layout;
                        cached.source_image_id = src_image_id;
                        cached.source_producer_gen = src_producer_gen;
                        cached.current_layout = tex_layout;
                        self.perf.wk_fb_copies.fetch_add(1, Ordering::Relaxed);
                        RP_OUTSIDE_CAUSES[if copy_extent.is_some() { 9 } else { 10 }]
                            .fetch_add(1, Ordering::Relaxed);
                        RP_OUTSIDE_CAUSES[12].fetch_add(1, Ordering::Relaxed);
                        record_fb_shape(src_dims.0, src_dims.1, shape.width, shape.height);
                        feedback_copies.push((
                            resolved_h,
                            fb_img,
                            aspect_all,
                            shape,
                            old_fb_layout,
                            tex_layout,
                        ));
                        (fb_img, fb_view)
                    };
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
                    guest_levels,
                    mip_levels,
                    array_layers,
                    cube_compatible,
                    vk_format,
                    aspect,
                    swizzle,
                } => {
                    let (mc_img, mc_view) = self.prepare_mip_chain_assemble(
                        &MipChainRequest {
                            slices: mips,
                            guest_levels,
                            mip_levels: *mip_levels,
                            array_layers: *array_layers,
                            cube_compatible: *cube_compatible,
                            vk_format: *vk_format,
                            aspect: *aspect,
                            swizzle: *swizzle,
                            view_type: rtex.view_type,
                        },
                        transient,
                        &mut *mip_chain_copies,
                    )?;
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
        }

        // A pass has as many layers as the target with the fewest.
        let targets = req.rts.iter().flatten().map(|rt| &rt.key);
        let targets = targets.chain(req.zeta.map(|zeta| &zeta.key));
        let pass_layers = targets
            .map(ResidentSurfaceKey::target_layers)
            .min()
            .unwrap_or(1);

        let t_pipe = self.perf.start_timer();
        let (pipe, eff_vp, force_unorm_depth_bias) = if zero_draw {
            (None, vk_vp, false)
        } else {
            let l0_eligible = req.preamble_id != 0
                && req.tessellation.is_none()
                && req.desc.gs_bytecode.is_none()
                && req.xfb_config.is_none()
                && req.extra_blend_states.len().saturating_add(1) == req.rts.len().max(1);
            let req_rt_len = req.rts.len().max(1);
            let req_zeta_fmt = req.zeta.map(|z| z.depth_format);
            let pipe_l0_idx =
                usize::try_from(req.preamble_id.wrapping_mul(0x9E37_79B9_7F4A_7C15) >> 57)
                    .unwrap_or(0);
            if l0_eligible
                && self.pool.pipelines_evicted() == self.local_pipe_evicted_seen
                && let Some(l0) = self.last_draw_pipe_l0[pipe_l0_idx]
                && l0.preamble_id == req.preamble_id
                && l0.topology == req.desc.topology
                && l0.zeta_format == req_zeta_fmt
                && usize::from(l0.rt_len) == req_rt_len
                && l0.depth_state == req.desc.depth_state
                && l0.stencil_state == req.desc.stencil_state
                && (req.rts.is_empty() && l0.rt_formats[0].is_none()
                    || req
                        .rts
                        .iter()
                        .zip(l0.rt_formats.iter())
                        .all(|(r, &f)| r.as_ref().map(|rt| rt.rt_format) == f))
                && l0.rasterizer_state == req.desc.rasterizer_state
                && l0.slab_idx < self.local_pipeline_slab.len()
            {
                self.local_pipe_hits = self.local_pipe_hits.saturating_add(1);
                if l0.emulated_d24 {
                    super::target_io::record_d24_early_z_unquantized_fallback(
                        l0.emulated_d24,
                        req.desc.depth_state,
                        &req.desc.rasterizer_state,
                        &mut self.d24_early_z_unquantized_fallback_count,
                        &mut self.depth_fallback_logs,
                    );
                }
                let eff_vp = effective_vk_viewport_for_depth_clamp(
                    vk_vp,
                    l0.emulated_d24,
                    req.desc.rasterizer_state.depth_clamp_enable,
                );
                let force_unorm = l0.emulated_d24
                    && req.desc.rasterizer_state.depth_bias_mode == DepthBiasMode::Enabled;
                (Some(super::ResolvedPipeline::Slab(l0.slab_idx)), eff_vp, force_unorm)
            } else {
                // A pass without a color has one that is left out, for the blend state of the draw. No
                // image fills its place, nor that of a depth: it would be as large as the pass, and
                // passes that only write to buffers go up to 16384 by 16384.
                let mut target_formats = [None; MAX_COLOR_ATTACHMENTS];
                let mut raw_rt_formats = [None; MAX_COLOR_ATTACHMENTS];
                let targets = target_formats.get_mut(..req_rt_len).ok_or(
                    E::UnsupportedDeviceFeature("maxwell3d_max_color_attachments_exceeded"),
                )?;
                for ((slot, raw_slot), rt) in targets
                    .iter_mut()
                    .zip(raw_rt_formats.iter_mut())
                    .zip(req.rts)
                {
                    if let Some(rt) = rt {
                        let supports_blend = self.cached_rt_format_supports_blend(rt.rt_format)?;
                        *slot = Some((rt.rt_format, supports_blend));
                        *raw_slot = Some(rt.rt_format);
                    }
                }
                let target_formats: &[_] = targets;
                let (depth_format, emulated_d24) = if let Some(z) = req.zeta {
                    let (_, emu) = resolve_host_depth_vk_format(
                        z.depth_format,
                        self.device_limits.d24_unorm_s8_supported,
                        self.device_limits.d32_sfloat_s8_supported,
                    )?;
                    (Some(z.depth_format), emu)
                } else {
                    (None, false)
                };
                let blend_len = req.extra_blend_states.len().saturating_add(1);
                let mut blend_stack = [req.desc.blend_state; MAX_COLOR_ATTACHMENTS];
                let mut blend_heap: Vec<BlendState>;
                let blend_states: &[BlendState] = if blend_len <= MAX_COLOR_ATTACHMENTS {
                    for (slot, state) in blend_stack.iter_mut().skip(1).zip(req.extra_blend_states)
                    {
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
                    req.vs_pretranslated,
                    req.tessellation,
                    req.tcs_digest,
                    req.tes_digest,
                    req.desc.gs_bytecode,
                    req.gs_digest,
                    req.desc.fs_bytecode,
                    req.fs_digest,
                    req.fs_pretranslated,
                    req.desc.topology,
                    req.desc.vertex_layout,
                    req.desc.depth_state,
                    req.desc.stencil_state,
                    blend_states,
                    &req.desc.rasterizer_state,
                    req.xfb_config,
                    req.preamble_id,
                )?;
                if l0_eligible
                    && let super::ResolvedPipeline::Slab(slab_idx) = p
                    && let Ok(rt_len_u8) = u8::try_from(req_rt_len)
                {
                    self.last_draw_pipe_l0[pipe_l0_idx] = Some(super::LastDrawPipeL0 {
                        preamble_id: req.preamble_id,
                        rt_len: rt_len_u8,
                        rt_formats: raw_rt_formats,
                        zeta_format: req_zeta_fmt,
                        emulated_d24,
                        topology: req.desc.topology,
                        depth_state: req.desc.depth_state,
                        stencil_state: req.desc.stencil_state,
                        rasterizer_state: req.desc.rasterizer_state,
                        slab_idx,
                    });
                }
                let eff_vp = effective_vk_viewport_for_depth_clamp(
                    vk_vp,
                    emulated_d24,
                    req.desc.rasterizer_state.depth_clamp_enable,
                );
                let force_unorm = emulated_d24
                    && req.desc.rasterizer_state.depth_bias_mode == DepthBiasMode::Enabled;
                (Some(p), eff_vp, force_unorm)
            }
        };
        Vk3dPerfAtomics::add_ns_opt(&self.perf.wk_pipe_ns, t_pipe);

        let pipe_uses_bindless_heap =
            if let Some(p) = pipe.as_ref().and_then(|r| r.as_ref(&self.local_pipeline_slab)) {
                check_mesh_groups(p, req.kind, self.device_limits.max_mesh_draw_groups)?;
                p.uses_bindless_heap()
            } else {
                false
            };
        // The draws that follow count on the content, also when this one draws nothing.
        if req.heap.is_some() || pipe_uses_bindless_heap {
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
                None,
                crate::resident_surfaces::SurfaceOrigin::DrawStorage,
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
        scratch.ubo_gpu_copies.clear();
        scratch.read_buffers.clear();
        let has_written_ssbos = !req.written_ssbos.is_empty();
        let cur_read_gen = self.pending_reads.draw_read_gen();
        if has_written_ssbos {
            scratch.non_rw_read_buffers.clear();
            for cid in self.resident_ssbos.bound_ssbo_contents() {
                scratch.read_buffers.push(cid);
                if !req.written_ssbos.iter().any(|&(wcid, ..)| wcid == cid) {
                    scratch.non_rw_read_buffers.push(cid);
                }
            }
            for cid in self.resident_ssbos.bound_ubo_contents() {
                scratch.read_buffers.push(cid);
                scratch.non_rw_read_buffers.push(cid);
            }
            if let DrawKind::Indexed {
                indirect_slot: Some(slot),
                ..
            } = req.kind
                && let Some((cid, buf, off)) = self.list_slots.direct_indexed_buf_range(slot)
            {
                self.resident_ssbos
                    .note_main_buf_range(buf, off, off.saturating_add(20));
                scratch.read_buffers.push(cid);
                scratch.non_rw_read_buffers.push(cid);
            }
            if has_texel_window {
                let texels = req
                    .decoded_tex_banks
                    .iter()
                    .flatten()
                    .flat_map(|b| b.iter())
                    .chain(req.decoded_textures.iter())
                    .filter_map(|tex| tex.texel_window);
                for window in texels {
                    scratch.read_buffers.push(window.content_id);
                    scratch.non_rw_read_buffers.push(window.content_id);
                }
            }
        } else {
            let ssbo_gen = self.resident_ssbos.draw_ssbo_gen();
            if ssbo_gen == 0 || self.last_recorded_ssbo_reads != (cur_read_gen, ssbo_gen) {
                scratch
                    .read_buffers
                    .extend(self.resident_ssbos.bound_ssbo_contents());
                if ssbo_gen != 0 {
                    self.last_recorded_ssbo_reads = (cur_read_gen, ssbo_gen);
                }
            }
            if self.resident_ssbos.has_resident_ubos() {
                scratch
                    .read_buffers
                    .extend(self.resident_ssbos.bound_ubo_contents());
            }
            if let DrawKind::Indexed {
                indirect_slot: Some(slot),
                ..
            } = req.kind
                && let Some((cid, buf, off)) = self.list_slots.direct_indexed_buf_range(slot)
            {
                self.resident_ssbos
                    .note_main_buf_range(buf, off, off.saturating_add(20));
                scratch.read_buffers.push(cid);
            }
            if has_texel_window {
                let texels = req
                    .decoded_tex_banks
                    .iter()
                    .flatten()
                    .flat_map(|b| b.iter())
                    .chain(req.decoded_textures.iter())
                    .filter_map(|tex| tex.texel_window);
                for window in texels {
                    scratch.read_buffers.push(window.content_id);
                }
            }
        }
        let desc_set = if let Some(ref pipe_res) = pipe {
            let ubo_ring_safe_end = self.ensure_ubo_ring_headroom(1024 * 1024)?;
            let max_ubo_range = self.device_limits.max_uniform_buffer_range;
            let ubo_offset_align = self.device_limits.effective_ubo_offset_align();
            let min_ssbo_align = u64::from(self.device_limits.effective_ssbo_offset_align());
            // Before this draw takes a set: the pool is reset when the commands that are recorded
            // by now are done, and they do not include this draw.
            if self.persistent_desc_pool_allocs
                >= super::batch::MAX_PERSISTENT_DESC_POOL_ALLOCS_BEFORE_ROTATE
            {
                self.retire_persistent_desc_pool();
            }
            if !req.indirect_ubo_patches.is_empty()
                && let super::DrawKind::Indexed {
                    indirect_slot: Some(slot),
                    ..
                } = req.kind
                && self.list_slots.is_inline(slot)
            {
                self.materialize_inline_list_slot(slot)?;
            }
            let p = pipe_res
                .as_ref(&self.local_pipeline_slab)
                .ok_or_else(finished_err)?;
            let reusable_pool = self.reusable_desc_pool;
            let persistent_pool = self.persistent_desc_pool;
            let ctx = self.context.as_ref().ok_or_else(finished_err)?;
            let (_, dev) = dev_handles(ctx)?;
            let arena = &mut self.upload_arena;
            let t_vb = self.perf.start_timer();
            let geom_read_gen = if has_written_ssbos { 0 } else { cur_read_gen };
            let mut vb_ib_bytes = 0u64;
            if !req.desc.vertex_layout.attributes.is_empty() {
                for (stream_idx, stream) in req.desc.vertex_layout.streams.iter().enumerate() {
                    if let Some(&(_, cid, off, sz, bind_limit)) = req
                        .resident_vbs
                        .get(stream_idx)
                        .filter(|&&(b, ..)| b == stream.binding)
                        .or_else(|| {
                            req.resident_vbs
                                .iter()
                                .find(|&&(b, ..)| b == stream.binding)
                        })
                        && let Some((buf, b_off, b_sz, needs_rec)) = self
                            .resident_ssbos
                            .resident_geom_buffer_for_bind_tracked(
                                cid,
                                off,
                                sz,
                                bind_limit,
                                geom_read_gen,
                            )
                    {
                        if needs_rec && is_shared_geometry(cid) {
                            scratch.read_buffers.push(cid);
                            if has_written_ssbos {
                                scratch.non_rw_read_buffers.push(cid);
                            }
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
                        arena,
                        bytes,
                        GEOMETRY_UPLOAD_ALIGN,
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
                && let Some((buf, b_off, _, needs_rec)) = self
                    .resident_ssbos
                    .resident_geom_buffer_tracked(cid, off, sz, geom_read_gen)
            {
                if needs_rec && is_shared_geometry(cid) {
                    scratch.read_buffers.push(cid);
                    if has_written_ssbos {
                        scratch.non_rw_read_buffers.push(cid);
                    }
                }
                transient.ib = Some((buf, b_off));
            } else if let Some(ib_bytes) = prepared_ib {
                vb_ib_bytes = vb_ib_bytes.saturating_add(ib_bytes.len() as u64);
                let (buf, offset) = alloc_transient_buffer(
                    ctx,
                    arena,
                    ib_bytes,
                    GEOMETRY_UPLOAD_ALIGN,
                    BufUse::INDEX_BUFFER,
                    host_flags,
                    transient,
                )?;
                transient.ib = Some((buf, offset));
            }
            Vk3dPerfAtomics::add_ns_opt(&self.perf.wk_vb_ns, t_vb);
            if vb_ib_bytes != 0 {
                self.perf
                    .wk_vb_bytes
                    .fetch_add(vb_ib_bytes, Ordering::Relaxed);
            }
            let set0_uses_transient_tex = !scratch.non_persistent_bound_keys.is_empty()
                && p.tex2d_bindings.iter().any(|spec| {
                    scratch
                        .non_persistent_bound_keys
                        .contains(&(spec.stage.as_u8(), spec.slot))
                });
            let allow_persistent_desc =
                (p.storage_image_bindings.is_empty() || resident_storage_views.is_empty())
                    && !set0_uses_transient_tex;
            let indirect_ubo_patch = if !req.indirect_ubo_patches.is_empty()
                && let super::DrawKind::Indexed {
                    indirect_slot: Some(slot),
                    ..
                } = req.kind
                && let Some((buf, off)) = self.list_slots.indexed_draw_arguments(slot)
            {
                Some((buf, off.saturating_add(12), req.indirect_ubo_patches))
            } else {
                None
            };
            let cbuf_slices = req
                .owned_cbufs
                .map_or(CbufSlices::Raw(req.desc.cbufs), CbufSlices::Owned);
            let ps = prepare_descriptors(
                ctx,
                dev,
                p,
                cbuf_slices,
                req.cbuf_ids,
                req.ssbos,
                req.shared_ssbos,
                req.storage_images,
                resident_storage_views,
                &self.bound_textures,
                max_ubo_range,
                ubo_offset_align,
                min_ssbo_align,
                arena,
                Some((&mut self.ubo_ring, ubo_ring_safe_end)),
                reusable_pool,
                persistent_pool,
                allow_persistent_desc,
                transient,
                &mut self.resident_ssbos,
                Some(&mut self.uniform_keep_cache),
                Some(&mut self.desc_set_cache),
                Some(&mut self.persistent_desc_cache),
                Some(&self.perf),
                Some(&mut scratch.ubo_gpu_copies),
                indirect_ubo_patch,
                &mut self.desc_prep_scratch,
            )?;
            if ps.as_ref().is_some_and(|p| p.allocated_from_reusable) {
                self.reusable_desc_pool_allocs = self.reusable_desc_pool_allocs.saturating_add(1);
            }
            if ps.as_ref().is_some_and(|p| p.allocated_from_persistent) {
                self.persistent_desc_pool_allocs =
                    self.persistent_desc_pool_allocs.saturating_add(1);
            }
            self.resident_ssbos.clear_resident_ubos();
            if !req.xfb_buffers.is_empty() {
                if !self.device_limits.transform_feedback {
                    return Err(E::UnsupportedDeviceFeature("VK_EXT_transform_feedback"));
                }
                transient.xfb = prepare_xfb(ctx, req.xfb_buffers, &mut self.resident_ssbos)?;
            }
            if ps.as_ref().is_some_and(|p| p.persistent_pool_refused) {
                self.retire_full_persistent_desc_pool();
            }
            ps
        } else {
            self.resident_ssbos.clear_resident_ubos();
            None
        };
        let ubo_gpu_copies = &scratch.ubo_gpu_copies;
        let has_writable_resources = (!transient.ssbos.is_empty()
            && transient.ssbos.iter().any(|(_, w, ..)| *w))
            || (!transient.storage_images.is_empty()
                && transient.storage_images.iter().any(|s| s.writable))
            || transient.xfb.as_ref().is_some_and(XfbCapture::is_read_back);
        Vk3dPerfAtomics::add_ns_opt(&self.perf.wk_desc_ns, t_desc);

        let t_rec = self.perf.start_timer();
        let cb = self.acquire_batched_command_buffer()?;
        if self.deferred_fragment_barrier {
            let has_stores = self.gfx_wrote_general_surface || !self.gfx_dirty_ssbos.is_empty();
            let wrote_color = self.active_pass_wrote_color;
            let wrote_zeta = self.active_pass_wrote_zeta;
            let samples_active_att = !direct_tex_transitions.is_empty()
                && direct_tex_transitions.iter().any(|&(h, _)| {
                    (wrote_color && rt_handles.contains(&Some(h)))
                        || (wrote_zeta && zeta_handle == Some(h))
                });
            let heap_samples_active_att = !has_stores
                && !samples_active_att
                && (wrote_color || wrote_zeta)
                && pipe_uses_bindless_heap
                && self.bindless_heap.as_ref().is_some_and(|bh| {
                    let rt_iter = wrote_color
                        .then(|| rt_handles.iter().flatten())
                        .into_iter()
                        .flatten();
                    let zeta_iter = wrote_zeta.then(|| zeta_handle.iter()).into_iter().flatten();
                    rt_iter.chain(zeta_iter).any(|&h| {
                        self.resident_surfaces
                            .get_by_handle(h)
                            .is_some_and(|e| e.views.values().any(|v| bh.active_contains_view(*v)))
                    })
                });
            if has_stores || samples_active_att || heap_samples_active_att {
                if self.active_render_pass.is_some() {
                    record_rp_end_cause(0);
                    self.end_active_render_pass(&dev, cb);
                }
                if has_stores {
                    self.flush_pending_cp_barriers_all(&dev, cb);
                }
                self.deferred_fragment_barrier = false;
            }
        }
        self.flush_pending_cp_barriers_for_draw(&dev, cb, &scratch.non_rw_read_buffers);
        if !req.written_ssbos.is_empty() {
            if self.list_slots.has_direct_indexed() {
                let cur_slot = match req.kind {
                    DrawKind::Indexed { indirect_slot, .. } => indirect_slot,
                    _ => None,
                };
                for &(cid, _, _) in req.written_ssbos {
                    self.materialize_direct_list_slots_except(Some(cid), cur_slot)?;
                }
            }
            if self
                .pending_reads
                .has_non_rw_buffer_readers(req.written_ssbos.iter().map(|&(cid, ..)| cid))
            {
                if self.active_render_pass.is_some() {
                    record_rp_end_cause(3);
                }
                self.end_active_render_pass(&dev, cb);
                self.wait_for_ssbo_readers(&dev, cb);
                self.pending_reads.on_wait_for_ssbo_readers();
            }
            for &(cid, _, _) in req.written_ssbos {
                self.gfx_dirty_ssbos.insert(cid);
            }
        }
        if !has_written_ssbos {
            let geometry = (req.resident_vbs.iter().map(|&(_, cid, ..)| cid))
                .chain(req.resident_ib.map(|(cid, ..)| cid))
                .filter(|&cid| is_shared_geometry(cid));
            let all = self.resident_ssbos.bound_ssbo_contents().chain(geometry);
            self.pending_reads
                .draw_all_non_rw(&scratch.read_buffers, cur_read_gen, all);
        } else {
            (self.pending_reads).draw_split(
                scratch.read_buffers.iter().copied(),
                scratch.non_rw_read_buffers.iter().copied(),
            );
        }
        // Partition any pending deferred clears: fuse full-surface clears on this draw's
        // attachments directly into `vk::AttachmentLoadOp::CLEAR`; flush any cleared surface
        // read by this draw (or attached in a non-fusible way) before copies/barriers run.
        let mut fused_color_clears: [Option<vk::ClearColorValue>; MAX_COLOR_ATTACHMENTS] =
            [None; MAX_COLOR_ATTACHMENTS];
        let mut fused_zeta_clear: Option<(Option<f32>, Option<u8>)> = None;
        if !self.pending_surface_clears.is_empty() {
            let mut draw_w = u32::MAX;
            let mut draw_h = u32::MAX;
            for rt in req.rts.iter().flatten() {
                draw_w = draw_w.min(rt.key.width);
                draw_h = draw_h.min(rt.key.height);
            }
            if let Some(z) = req.zeta {
                draw_w = draw_w.min(z.key.width);
                draw_h = draw_h.min(z.key.height);
            }
            let rasterizer_discard = req.desc.rasterizer_state.rasterizer_discard_enable;
            let mut to_flush = Vec::new();
            let mut remaining = Vec::with_capacity(self.pending_surface_clears.len());
            for pc in std::mem::take(&mut self.pending_surface_clears) {
                let h = pc.handle;
                let read_by_draw = direct_tex_transitions.iter().any(|&(th, _)| th == h)
                    || feedback_copies.iter().any(|&(fh, ..)| fh == h)
                    || rsi_handles.contains(&h)
                    || mip_chain_copies.iter().any(|mc| {
                        mc.surfaces()
                            .any(|k| self.resident_surfaces.handle_for_key(k) == Some(h))
                    });
                let rt_match_count = rt_handles.iter().flatten().filter(|&&rh| rh == h).count();
                let is_rt = rt_match_count > 0;
                let is_zeta = zeta_handle == Some(h);
                let is_attachment = is_rt || is_zeta;
                let heap_reads_non_att = !is_attachment
                    && pipe_uses_bindless_heap
                    && self.bindless_heap.as_ref().is_some_and(|bh| {
                        self.resident_surfaces
                            .get_by_handle(h)
                            .is_some_and(|e| e.views.values().any(|v| bh.active_contains_view(*v)))
                    });
                if read_by_draw || heap_reads_non_att {
                    to_flush.push(pc);
                    continue;
                }
                if !is_attachment {
                    remaining.push(pc);
                    continue;
                }
                let mut fused = false;
                if !rasterizer_discard && pass_layers == 1 && pipe.is_some() {
                    match pc.kind {
                        super::PendingSurfaceClearKind::Color {
                            vk_format,
                            clear_color,
                        } if rt_match_count == 1 && !is_zeta => {
                            if let Some(i) = rt_handles.iter().position(|&rh| rh == Some(h))
                                && let Some(Some(rt)) = req.rts.get(i)
                                && rt_upload_bufs.get(i).copied().flatten().is_none()
                                && rt.key.width == draw_w
                                && rt.key.height == draw_h
                                && rt.key.array_layers.max(1) == 1
                                && rt.vk_format == vk_format
                            {
                                fused_color_clears[i] = Some(clear_color);
                                fused = true;
                            }
                        }
                        super::PendingSurfaceClearKind::Zeta {
                            clear_depth,
                            clear_stencil,
                        } if is_zeta && !is_rt => {
                            if let Some(z) = req.zeta
                                && zeta_upload_bufs.is_none()
                                && z.key.width == draw_w
                                && z.key.height == draw_h
                                && z.key.array_layers.max(1) == 1
                            {
                                fused_zeta_clear = Some((clear_depth, clear_stencil));
                                fused = true;
                            }
                        }
                        _ => {}
                    }
                }
                if !fused {
                    to_flush.push(pc);
                }
            }
            self.pending_surface_clears = remaining;
            if !to_flush.is_empty() {
                self.flush_pending_surface_clear_list(to_flush)?;
            }
        }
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
            let any_rsi_barrier = req
                .resident_storage_images
                .iter()
                .zip(rsi_handles.iter())
                .any(|(rsi, &h)| {
                    rsi.writable
                        || self.gfx_wrote_general_surface
                        || self
                            .resident_surfaces
                            .get_by_handle(h)
                            .is_some_and(|e| e.current_layout != Lay::GENERAL)
                });
            let needs_outside_pass = !ubo_gpu_copies.is_empty()
                || rt_upload_bufs.iter().any(Option::is_some)
                || zeta_upload_bufs.is_some()
                || !rsi_upload_bufs.is_empty()
                || any_rsi_barrier
                || !feedback_copies.is_empty()
                || !mip_chain_copies.is_empty()
                || any_direct_tex_barrier
                || !transient.storage_images.is_empty();
            if needs_outside_pass {
                if self.active_render_pass.is_some() {
                    RP_OUTSIDE_PASS_BREAK.fetch_add(1, Ordering::Relaxed);
                    if !ubo_gpu_copies.is_empty() {
                        RP_OUTSIDE_CAUSES[0].fetch_add(1, Ordering::Relaxed);
                    }
                    if rt_upload_bufs.iter().any(Option::is_some) {
                        RP_OUTSIDE_CAUSES[1].fetch_add(1, Ordering::Relaxed);
                    }
                    if zeta_upload_bufs.is_some() {
                        RP_OUTSIDE_CAUSES[2].fetch_add(1, Ordering::Relaxed);
                    }
                    if !rsi_upload_bufs.is_empty() {
                        RP_OUTSIDE_CAUSES[3].fetch_add(1, Ordering::Relaxed);
                    }
                    if any_rsi_barrier {
                        RP_OUTSIDE_CAUSES[4].fetch_add(1, Ordering::Relaxed);
                    }
                    if !feedback_copies.is_empty() {
                        RP_OUTSIDE_CAUSES[5].fetch_add(1, Ordering::Relaxed);
                    }
                    if !mip_chain_copies.is_empty() {
                        RP_OUTSIDE_CAUSES[6].fetch_add(1, Ordering::Relaxed);
                    }
                    if any_direct_tex_barrier {
                        RP_OUTSIDE_CAUSES[7].fetch_add(1, Ordering::Relaxed);
                    }
                    if !transient.storage_images.is_empty() {
                        RP_OUTSIDE_CAUSES[8].fetch_add(1, Ordering::Relaxed);
                    }
                }
                self.end_active_render_pass(&dev, cb);
            }

            if !ubo_gpu_copies.is_empty() {
                for (i, &(src_buf, src_off, dst_buf, dst_off, size)) in
                    ubo_gpu_copies.iter().enumerate()
                {
                    if i > 0
                        && ubo_gpu_copies[..i].iter().any(|&(_, _, prev_dst, prev_off, prev_sz)| {
                            prev_dst == dst_buf
                                && prev_off < dst_off.saturating_add(size)
                                && dst_off < prev_off.saturating_add(prev_sz)
                        })
                    {
                        let bar = vk::MemoryBarrier::default()
                            .src_access_mask(Acc::TRANSFER_WRITE)
                            .dst_access_mask(Acc::TRANSFER_WRITE);
                        // SAFETY: `cb` is recording outside any render pass; orders overlapping
                        // pre-staged UBO base copy before its 8-byte indirect patch copy.
                        unsafe {
                            dev.cmd_pipeline_barrier(
                                cb,
                                Stg::TRANSFER,
                                Stg::TRANSFER,
                                vk::DependencyFlags::empty(),
                                std::slice::from_ref(&bar),
                                &[],
                                &[],
                            );
                        }
                    }
                    let region = [vk::BufferCopy {
                        src_offset: src_off,
                        dst_offset: dst_off,
                        size,
                    }];
                    // SAFETY: `src_buf` and `dst_buf` are live and ranges are bounds-checked.
                    unsafe { dev.cmd_copy_buffer(cb, src_buf, dst_buf, &region) };
                }
                let ubo_bars: Vec<vk::BufferMemoryBarrier<'_>> = ubo_gpu_copies
                    .iter()
                    .map(|&(_, _, dst_buf, dst_off, size)| {
                        vk::BufferMemoryBarrier::default()
                            .src_access_mask(Acc::TRANSFER_WRITE)
                            .dst_access_mask(Acc::UNIFORM_READ)
                            .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                            .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                            .buffer(dst_buf)
                            .offset(dst_off)
                            .size(size)
                    })
                    .collect();
                // SAFETY: `cb` is recording outside any render pass; publishes UBO copies to 3D shaders.
                unsafe {
                    dev.cmd_pipeline_barrier(
                        cb,
                        Stg::TRANSFER,
                        graphics_shader_stages(&self.device_limits),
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
                    .image_subresource(COLOR_LAYERS.layer_count(entry.key.array_layers.max(1)))
                    .image_extent(vk::Extent3D {
                        width: w,
                        height: h_px,
                        depth: entry.key.depth.max(1),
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
                let layers = entry.key.target_layers();
                if let Some(buf) = d_buf {
                    let copy = [vk::BufferImageCopy::default()
                        .image_subresource(DEPTH_LAYERS.layer_count(layers))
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
                        .image_subresource(STENCIL_LAYERS.layer_count(layers))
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
            for (rsi, &h) in req.resident_storage_images.iter().zip(rsi_handles.iter()) {
                let entry = self
                    .resident_surfaces
                    .get_mut_by_handle(h)
                    .ok_or_else(finished_err)?;
                let need_bar =
                    rsi.writable || self.gfx_wrote_general_surface || entry.current_layout != Lay::GENERAL;
                if need_bar {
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
                }
                if rsi.writable {
                    self.gfx_wrote_general_surface = true;
                }
            }

            // 3. Feedback copies (GPU-to-GPU vkCmdCopyImage) and direct RT-as-texture transitions.
            for &(h, fb_img, aspect_all, shape, old_fb_layout, target_layout) in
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
                        cmd_resident_surface_barrier_layers(
                            &dev,
                            cb,
                            entry.image,
                            aspect_all,
                            shape.array_layers,
                            entry.current_layout,
                            dst_src_layout,
                        );
                        entry.current_layout = dst_src_layout;
                        (entry.image, dst_src_layout)
                    }
                };
                cmd_resident_surface_barrier_layers(
                    &dev,
                    cb,
                    fb_img,
                    aspect_all,
                    shape.array_layers,
                    old_fb_layout,
                    Lay::TRANSFER_DST_OPTIMAL,
                );
                let sub = vk::ImageSubresourceLayers {
                    aspect_mask: aspect_all,
                    mip_level: 0,
                    base_array_layer: 0,
                    layer_count: shape.array_layers,
                };
                let region = [vk::ImageCopy::default()
                    .src_subresource(sub)
                    .dst_subresource(sub)
                    .extent(vk::Extent3D {
                        width: shape.width,
                        height: shape.height,
                        depth: 1,
                    })];
                // SAFETY: `src_img` is `src_layout` (`GENERAL` or `TRANSFER_SRC_OPTIMAL`), `fb_img` is `TRANSFER_DST_OPTIMAL`, of texels of the same size.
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
                cmd_resident_surface_barrier_layers(
                    &dev,
                    cb,
                    fb_img,
                    aspect_all,
                    shape.array_layers,
                    Lay::TRANSFER_DST_OPTIMAL,
                    target_layout,
                );
            }
            if !mip_chain_copies.is_empty() {
                let ran_converted = MipChainCopy::has_converted(mip_chain_copies);
                record_mip_chain_copies(
                    &mut self.resident_surfaces,
                    &mut self.pending_reads,
                    &dev,
                    cb,
                    mip_chain_copies,
                )?;
                if ran_converted {
                    self.reset_bound_compute_state();
                }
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
            if let Some(ref pipe_res) = pipe {
                let any_fused_clear = fused_color_clears.iter().any(Option::is_some)
                    || fused_zeta_clear.is_some();
                let rasterizer_discard = req.desc.rasterizer_state.rasterizer_discard_enable;
                let zeta_writes_pass = fused_zeta_clear.is_some()
                    || req.desc.depth_state.write_enable
                    || (req.desc.stencil_state.enable
                        && ((req.desc.stencil_state.front.write_mask & 0xFF) != 0
                            || (req.desc.stencil_state.back.write_mask & 0xFF) != 0));
                // Asymmetric depth-write reuse under `feedback_barrier=general`: if the active
                // pass already opened with a writable depth/stencil attachment (`store_op=STORE`),
                // a subsequent read-only depth draw on the same attachments does not need to end
                // the render pass unless it samples that depth surface (two-way feedback barrier).
                // Passes that opened read-only (`store_op=NONE`) stay read-only and never pay an
                // unnecessary depth store.
                let mut zeta_ro_kept = false;
                let mut allow_zeta_ro_in_writable = false;
                let mut zeta_ro_fb_broke = false;
                if self.use_general_resident_layout
                    && !zeta_writes_pass
                    && let Some(zh) = zeta_handle
                    && self
                        .active_render_pass
                        .as_ref()
                        .is_some_and(ActiveRenderPassKey::is_zeta_writable)
                {
                    let samples_bound_zeta = self.active_pass_wrote_zeta
                        && (direct_tex_transitions.iter().any(|&(h, _)| h == zh)
                            || (pipe_uses_bindless_heap
                                && self.bindless_heap.as_ref().is_some_and(|bh| {
                                    self.resident_surfaces
                                        .get_by_handle(zh)
                                        .is_some_and(|e| {
                                            e.views.values().any(|v| bh.active_contains_view(*v))
                                        })
                                })));
                    if samples_bound_zeta {
                        zeta_ro_fb_broke = true;
                    } else {
                        allow_zeta_ro_in_writable = true;
                    }
                }
                // Ultra-fast O(1) render-pass reuse when consecutive draws share the exact same
                // immutable `rt_zeta_memo_id`: skips constructing `[Option<..>; 8]` `ActivePassFastKey`
                // and `matches_asymmetric` on 98% of draws.
                let memo_fast_hit = !any_fused_clear
                    && rt_zeta_memo_fast
                    && self.active_render_pass.is_some()
                    && self.active_pass_memo.is_some_and(
                        |(m_id, m_layers, m_discard, m_zw)| {
                            if m_id != req.rt_zeta_memo_id
                                || m_layers != pass_layers
                                || m_discard != rasterizer_discard
                            {
                                return false;
                            }
                            if m_zw == zeta_writes_pass {
                                true
                            } else if m_zw && !zeta_writes_pass && allow_zeta_ro_in_writable {
                                zeta_ro_kept = true;
                                true
                            } else {
                                false
                            }
                        },
                    );
                let mut fast_pass_key: Option<ActivePassFastKey> = None;
                // Invariant: any layout transition on any resident surface happens strictly outside
                // an active render pass (which clears `active_render_pass`, `active_pass_fast`,
                // and `active_pass_memo`).
                let fast_reuse_hit = if memo_fast_hit {
                    true
                } else {
                    fast_pass_key = if !req.rts.is_empty()
                        && req.rts.len() <= MAX_COLOR_ATTACHMENTS
                        && (req.rts.iter().any(Option::is_some) || req.zeta.is_some())
                    {
                        let mut rts_arr = [None; MAX_COLOR_ATTACHMENTS];
                        let mut ok = true;
                        for (slot, (i, opt_rt)) in
                            rts_arr.iter_mut().zip(req.rts.iter().enumerate())
                        {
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
                            layers: pass_layers,
                            rt_count: u8::try_from(req.rts.len()).unwrap_or(0),
                            rts: rts_arr,
                            zeta: zeta_handle.map(|h| (h, zeta_writes_pass)),
                            rasterizer_discard,
                        })
                    } else {
                        None
                    };
                    if !any_fused_clear
                        && let Some(fk) = fast_pass_key
                        && self.active_render_pass.is_some()
                        && let Some(active_fk) = self.active_pass_fast
                        && active_fk.matches_asymmetric(&fk, allow_zeta_ro_in_writable)
                    {
                        if active_fk.zeta != fk.zeta {
                            zeta_ro_kept = true;
                        } else if req.rt_zeta_memo_id != 0 {
                            self.active_pass_memo = Some((
                                req.rt_zeta_memo_id,
                                pass_layers,
                                rasterizer_discard,
                                zeta_writes_pass,
                            ));
                        }
                        true
                    } else {
                        false
                    }
                };
                if fast_reuse_hit {
                    if zeta_ro_kept {
                        RP_ZETA_RO_KEPT.fetch_add(1, Ordering::Relaxed);
                    }
                    self.gpu_prof_pass_reuses = self.gpu_prof_pass_reuses.saturating_add(1);
                    if let Some((_, draws, _)) = self.gpu_profiler.pass_span.as_mut() {
                        *draws = draws.saturating_add(1);
                    }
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
                                rt.key.target_view_type(),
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
                            let mut att_info = vk::RenderingAttachmentInfo::default()
                                .image_view(view)
                                .image_layout(rt_layout)
                                .store_op(vk::AttachmentStoreOp::STORE);
                            if let Some(vk_cc) = fused_color_clears.get(i).copied().flatten() {
                                att_info = att_info
                                    .load_op(vk::AttachmentLoadOp::CLEAR)
                                    .clear_value(vk::ClearValue { color: vk_cc });
                            } else {
                                att_info = att_info.load_op(vk::AttachmentLoadOp::LOAD);
                            }
                            *att = att_info;
                            color_att_count = color_att_count.saturating_add(1);
                        }
                    }

                    if req.rts.is_empty() {
                        // The pipeline still names one color target, which is left out.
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
                                    z.key.target_view_type(),
                                ),
                            )?;
                            let zeta_writes = fused_zeta_clear.is_some()
                                || req.desc.depth_state.write_enable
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
                            let (fused_d, fused_s) = fused_zeta_clear.unwrap_or((None, None));
                            let zeta_clear_val = vk::ClearValue {
                                depth_stencil: vk::ClearDepthStencilValue {
                                    depth: fused_d.unwrap_or(1.0),
                                    stencil: u32::from(fused_s.unwrap_or(0)),
                                },
                            };
                            let mut d_info = vk::RenderingAttachmentInfo::default()
                                .image_view(view)
                                .image_layout(zeta_layout)
                                .store_op(zeta_store_op);
                            if fused_d.is_some() {
                                d_info = d_info
                                    .load_op(vk::AttachmentLoadOp::CLEAR)
                                    .clear_value(zeta_clear_val);
                            } else {
                                d_info = d_info.load_op(vk::AttachmentLoadOp::LOAD);
                            }
                            let d_att = Some(d_info);
                            let s_att = if aspect.contains(vk::ImageAspectFlags::STENCIL) {
                                let mut s_info = vk::RenderingAttachmentInfo::default()
                                    .image_view(view)
                                    .image_layout(zeta_layout)
                                    .store_op(zeta_store_op);
                                if fused_s.is_some() {
                                    s_info = s_info
                                        .load_op(vk::AttachmentLoadOp::CLEAR)
                                        .clear_value(zeta_clear_val);
                                } else {
                                    s_info = s_info.load_op(vk::AttachmentLoadOp::LOAD);
                                }
                                Some(s_info)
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
                            (None, None, None, None)
                        };

                    if render_w == u32::MAX || render_h == u32::MAX {
                        // Guests have no limit here but the size of the largest target.
                        let (fw, fh) = req.fallback_render_extent;
                        let limits = &self.device_limits;
                        render_w = fw.clamp(1, limits.max_framebuffer_width.max(1));
                        render_h = fh.clamp(1, limits.max_framebuffer_height.max(1));
                    }
                    let area = vk::Rect2D::default().extent(vk::Extent2D {
                        width: render_w,
                        height: render_h,
                    });
                    let rasterizer_discard = req.desc.rasterizer_state.rasterizer_discard_enable;
                    let desired_pass_key = ActiveRenderPassKey {
                        render_area: area,
                        layers: if rasterizer_discard { 1 } else { pass_layers },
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
                    let reuse_pass = !any_fused_clear
                        && all_layouts_ready
                        && self.active_render_pass.as_ref().is_some_and(|active| {
                            active.matches_asymmetric(&desired_pass_key, allow_zeta_ro_in_writable)
                        });
                    if reuse_pass {
                        let kept_writable = self
                            .active_render_pass
                            .as_ref()
                            .is_some_and(|active| active != &desired_pass_key);
                        if kept_writable {
                            RP_ZETA_RO_KEPT.fetch_add(1, Ordering::Relaxed);
                        } else {
                            self.active_pass_fast = fast_pass_key;
                            self.active_pass_memo = (req.rt_zeta_memo_id != 0
                                && fast_pass_key.is_some())
                            .then_some((
                                req.rt_zeta_memo_id,
                                pass_layers,
                                rasterizer_discard,
                                zeta_writes_pass,
                            ));
                        }
                        self.gpu_prof_pass_reuses = self.gpu_prof_pass_reuses.saturating_add(1);
                        if let Some((_, draws, _)) = self.gpu_profiler.pass_span.as_mut() {
                            *draws = draws.saturating_add(1);
                        }
                    } else {
                        if let Some(active) = self.active_render_pass.as_ref() {
                            if zeta_ro_fb_broke
                                && active.matches_asymmetric(&desired_pass_key, true)
                            {
                                RP_ZETA_RO_FB_BREAK.fetch_add(1, Ordering::Relaxed);
                            } else if !active.is_zeta_writable()
                                && desired_pass_key.is_zeta_writable()
                                && desired_pass_key.matches_asymmetric(active, true)
                            {
                                RP_ZETA_UPGRADE_BREAK.fetch_add(1, Ordering::Relaxed);
                            }
                        }
                        if self.active_render_pass.is_some() {
                            record_rp_end_cause(5);
                        }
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
                        if let Some(h) = zeta_handle
                            && let Some((aspect, zeta_read_only, zeta_layout)) = zeta_barrier_info
                        {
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
                        let info = if rasterizer_discard {
                            vk::RenderingInfo::default()
                                .render_area(area)
                                .layer_count(1)
                        } else {
                            let mut ri = vk::RenderingInfo::default()
                                .render_area(area)
                                .layer_count(pass_layers)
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
                        let span = self.begin_operation_profile(cb)?;
                        self.gpu_profiler.pass_span = span.map(|(_, span)| (span, 1, area.extent));
                        if self.crash_trail.is_enabled()
                            && let Some(ctx) = self.context.as_ref()
                        {
                            let submit = self.perf.vk_submits.load(Ordering::Relaxed);
                            let size = [area.extent.width, area.extent.height];
                            self.pass_step = self.crash_trail.begin(
                                ctx,
                                cb,
                                submit,
                                Step::RenderPass { size },
                            )?;
                        }
                        // SAFETY: `dev` has `dynamicRendering` enabled and all attachment views are in attachment-optimal layout.
                        unsafe { dev.cmd_begin_rendering(cb, &info) };
                        self.active_render_pass = Some(desired_pass_key);
                        self.active_pass_fast = fast_pass_key;
                        self.active_pass_memo = (req.rt_zeta_memo_id != 0
                            && fast_pass_key.is_some())
                        .then_some((
                            req.rt_zeta_memo_id,
                            pass_layers,
                            rasterizer_discard,
                            zeta_writes_pass,
                        ));
                        let fused_color_count = fused_color_clears.iter().flatten().count() as u64;
                        let fused_zeta_count = u64::from(fused_zeta_clear.is_some());
                        self.active_pass_wrote_zeta = fused_zeta_count > 0;
                        self.active_pass_wrote_color = fused_color_count > 0;
                        super::surfaces::record_deferred_clear_fused(
                            fused_color_count.saturating_add(fused_zeta_count),
                        );
                        self.gpu_prof_pass_begins = self.gpu_prof_pass_begins.saturating_add(1);
                    }
                }
                if !rasterizer_discard {
                    if zeta_writes_pass {
                        self.active_pass_wrote_zeta = true;
                    }
                    if req.desc.blend_state.color_write_mask != 0
                        || req
                            .extra_blend_states
                            .iter()
                            .any(|b| b.color_write_mask != 0)
                    {
                        self.active_pass_wrote_color = true;
                    }
                }

                let p = pipe_res
                    .as_ref(&self.local_pipeline_slab)
                    .ok_or_else(finished_err)?;
                if self.bound_graphics_pipeline != p.pipeline {
                    // SAFETY: `cb` is inside dynamic rendering and `p.pipeline` belongs to `dev`.
                    unsafe {
                        dev.cmd_bind_pipeline(cb, vk::PipelineBindPoint::GRAPHICS, p.pipeline);
                    }
                    self.bound_graphics_pipeline = p.pipeline;
                    if self.batch_retained_pipelines.insert(p.pipeline)
                        && let Some(arc) = pipe_res.clone_arc(&self.local_pipeline_slab)
                    {
                        transient.retained_pipelines.push(arc);
                    }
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
                if self.blend_constants_dirty {
                    // SAFETY: `cb` is recording and pipeline enables `DynamicState::BLEND_CONSTANTS`.
                    unsafe { dev.cmd_set_blend_constants(cb, &self.blend_constants) };
                    self.blend_constants_dirty = false;
                }
                let db_bits = [
                    depth_bias.0.to_bits(),
                    depth_bias.1.to_bits(),
                    depth_bias.2.to_bits(),
                ];
                let is_zero_db =
                    (db_bits[0] | db_bits[1] | db_bits[2]) == 0 && !force_unorm_depth_bias;
                if !(is_zero_db && self.bound_depth_bias_zero) {
                    let db_state = (db_bits, force_unorm_depth_bias);
                    if self.bound_depth_bias != Some(db_state) {
                        let depth_bias_ctrl = self
                            .context
                            .as_ref()
                            .and_then(|ctx| dev_handles(ctx).ok())
                            .and_then(|(h, _)| h.depth_bias_control.as_ref());
                        cmd_set_depth_bias_with_repr(
                            depth_bias_ctrl,
                            &dev,
                            cb,
                            depth_bias,
                            force_unorm_depth_bias,
                        );
                        self.bound_depth_bias = Some(db_state);
                        self.bound_depth_bias_zero = is_zero_db;
                    }
                }
                if let Some(bounds) = req.desc.depth_state.dynamic_bounds()
                    && self.bound_depth_bounds != Some(bounds)
                {
                    cmd_set_depth_bounds(&dev, cb, bounds);
                    self.bound_depth_bounds = Some(bounds);
                }
                let mut heap_bound_with_set0 = false;
                if let Some(prep) = desc_set {
                    if self.bound_heap_set.0 != p.pipeline_layout {
                        self.bound_heap_set =
                            (vk::PipelineLayout::null(), vk::DescriptorSet::null());
                    }
                    let want_key = (p.pipeline_layout, prep.set, prep.dyn_offset_count);
                    let dyn_offs = prep.dynamic_offsets(&self.desc_prep_scratch);
                    let n = dyn_offs.len();
                    let same_set0 = self.bound_set0 == Some(want_key)
                        && self.bound_set0_dyn_offsets.get(..n) == Some(dyn_offs);
                    if !same_set0 {
                        // Fuse set 0 + bindless heap set 1 into one `vkCmdBindDescriptorSets` call
                        // when both need binding on this pipeline layout (set 1 has 0 dyn offsets).
                        if p.uses_bindless_heap()
                            && let Some(heap) = self.bindless_heap.as_ref()
                            && self.bound_heap_set != (p.pipeline_layout, heap.set)
                        {
                            let sets = [prep.set, heap.set];
                            // SAFETY: `prep.set` matches set 0 of `p.pipeline_layout` with
                            // `dyn_offs`, and `heap.set` matches set 1 (no dynamic descriptors).
                            unsafe {
                                dev.cmd_bind_descriptor_sets(
                                    cb,
                                    vk::PipelineBindPoint::GRAPHICS,
                                    p.pipeline_layout,
                                    0,
                                    &sets,
                                    dyn_offs,
                                );
                            }
                            self.bound_heap_set = (p.pipeline_layout, heap.set);
                            heap_bound_with_set0 = true;
                        } else {
                            // SAFETY: `prep.set` was allocated from `transient.desc_pool` / `reusable_desc_pool`
                            // matching `p.pipeline_layout`, and `dyn_offs` matches all dynamic UBO bindings.
                            unsafe {
                                dev.cmd_bind_descriptor_sets(
                                    cb,
                                    vk::PipelineBindPoint::GRAPHICS,
                                    p.pipeline_layout,
                                    0,
                                    &[prep.set],
                                    dyn_offs,
                                );
                            }
                        }
                        self.bound_set0 = Some(want_key);
                        if let Some(dst) = self.bound_set0_dyn_offsets.get_mut(..n) {
                            dst.copy_from_slice(dyn_offs);
                        }
                    }
                }
                if !heap_bound_with_set0
                    && p.uses_bindless_heap()
                    && let Some(heap) = self.bindless_heap.as_ref()
                {
                    let want = (p.pipeline_layout, heap.set);
                    if self.bound_heap_set != want {
                        if self
                            .bound_set0
                            .is_some_and(|(pl, ..)| pl != p.pipeline_layout)
                        {
                            self.bound_set0 = None;
                        }
                        bind_bindless_heap(&dev, cb, p, Some(heap));
                        self.bound_heap_set = want;
                    }
                }
                // Coalesce contiguous dirty vertex-buffer bindings into batched
                // `vkCmdBindVertexBuffers2` calls (typically 1 call per draw instead of 1 per VB),
                // reusing arrays in `scratch` so draws do not zero-init 384 bytes on the stack.
                let mut run_first: u32 = 0;
                let mut run_len: usize = 0;
                let flush_vb_run = |first: u32,
                                    len: usize,
                                    bufs: &[vk::Buffer; 16],
                                    offs: &[u64; 16],
                                    sizes: &[u64; 16]| {
                    if len > 0
                        && let (Some(b), Some(o), Some(s)) =
                            (bufs.get(..len), offs.get(..len), sizes.get(..len))
                    {
                        // SAFETY: Every buffer in `b` belongs to `dev` and covers `s[i]` bytes
                        // at `o[i]` for binding `first + i`.
                        unsafe {
                            dev.cmd_bind_vertex_buffers2(cb, first, b, o, Some(s), None);
                        }
                    }
                };
                for &(binding, buf, offset, size_bytes) in &scratch.vbs {
                    let b_idx = usize::try_from(binding).unwrap_or(usize::MAX);
                    if let Some(bound) = self.bound_vbs.get_mut(b_idx) {
                        let want_vb = Some((buf, offset, size_bytes));
                        if *bound == want_vb {
                            continue;
                        }
                        *bound = want_vb;
                    }
                    if run_len > 0
                        && (binding != run_first.saturating_add(u32::try_from(run_len).unwrap_or(u32::MAX))
                            || run_len >= 16)
                    {
                        flush_vb_run(
                            run_first,
                            run_len,
                            &scratch.vb_run_bufs,
                            &scratch.vb_run_offs,
                            &scratch.vb_run_sizes,
                        );
                        run_len = 0;
                    }
                    if run_len == 0 {
                        run_first = binding;
                    }
                    if let (Some(sb), Some(so), Some(ss)) = (
                        scratch.vb_run_bufs.get_mut(run_len),
                        scratch.vb_run_offs.get_mut(run_len),
                        scratch.vb_run_sizes.get_mut(run_len),
                    ) {
                        *sb = buf;
                        *so = offset;
                        *ss = size_bytes;
                        run_len = run_len.saturating_add(1);
                    }
                }
                flush_vb_run(
                    run_first,
                    run_len,
                    &scratch.vb_run_bufs,
                    &scratch.vb_run_offs,
                    &scratch.vb_run_sizes,
                );
                let cond_state = if req.cond_seq != 0 {
                    self.zpass.cond_state(req.cond_seq)
                } else {
                    None
                };
                if matches!(cond_state, Some(GpuCondState::Constant(false))) {
                    record_gpu_cond_draw_const_culled();
                } else {
                    self.count_zpass_of_next_draw(&dev, cb)?;
                    let p = pipe_res
                        .as_ref(&self.local_pipeline_slab)
                        .ok_or_else(finished_err)?;
                    if let Some(ref xfb) = transient.xfb {
                        let ctx = self.context.as_ref().ok_or_else(finished_err)?;
                        let tfb = dev_handles(ctx)?
                            .0
                            .transform_feedback
                            .as_ref()
                            .ok_or(E::UnsupportedDeviceFeature("VK_EXT_transform_feedback"))?;
                        cmd_begin_xfb(tfb, cb, xfb);
                    }
                    let mut mesh_draw_if = None;
                    let pred_active = if let Some(GpuCondState::GpuPredicate { buffer, offset }) =
                        cond_state
                    {
                        if p.is_mesh
                            && let Some(ctx) = self.context.as_ref()
                            && dev_handles(ctx)?.0.has_draw_indirect_count
                        {
                            mesh_draw_if = Some((buffer, offset));
                            record_gpu_cond_draw_predicated();
                            false
                        } else if let Some(cond) = self
                            .context
                            .as_ref()
                            .and_then(|ctx| dev_handles(ctx).ok())
                            .and_then(|(h, _)| h.conditional_rendering.as_ref())
                        {
                            let info = vk::ConditionalRenderingBeginInfoEXT::default()
                                .buffer(buffer)
                                .offset(offset);
                            // SAFETY: `cb` is inside the active render pass, `buffer` has
                            // `CONDITIONAL_RENDERING_EXT` usage, `offset` is 4-byte aligned,
                            // and `cmd_end_conditional_rendering_ext` runs right after the draw.
                            unsafe { (cond.fp().cmd_begin_conditional_rendering_ext)(cb, &info) };
                            record_gpu_cond_draw_predicated();
                            true
                        } else {
                            false
                        }
                    } else {
                        false
                    };
                    let step = if self.crash_trail.is_enabled()
                        && let Some(ctx) = self.context.as_ref()
                    {
                        let submit = self.perf.vk_submits.load(Ordering::Relaxed);
                        let is_predicated = pred_active || mesh_draw_if.is_some();
                        let step = step_of_draw(p, req.kind, is_predicated);
                        self.crash_trail.begin(ctx, cb, submit, step)?
                    } else {
                        None
                    };
                    let draw_inv_res = if let Some(count) = mesh_draw_if {
                        let mesh_dev = self
                            .context
                            .as_ref()
                            .and_then(|ctx| dev_handles(ctx).ok())
                            .and_then(|(h, _)| h.mesh_shader.clone())
                            .ok_or(E::UnsupportedDeviceFeature("VK_EXT_mesh_shader"))?;
                        self.draw_mesh_if(&mesh_dev, cb, req.kind, count, transient)
                    } else {
                        let mesh_dev = if p.is_mesh
                            && matches!(req.kind, super::DrawKind::Arrays { .. })
                        {
                            self.context
                                .as_ref()
                                .and_then(|ctx| dev_handles(ctx).ok())
                                .and_then(|(h, _)| h.mesh_shader.as_ref())
                        } else {
                            None
                        };
                        record_draw_invocation_cached(
                            &dev,
                            cb,
                            p,
                            req.kind,
                            transient,
                            Some(&mut self.bound_ib),
                            Some(&mut self.bound_instance_id_offset),
                            mesh_dev,
                            Some(&self.list_slots),
                        )
                    };
                    if step.is_some()
                        && let Some(ctx) = self.context.as_ref()
                    {
                        self.crash_trail.end(ctx, cb, step);
                    }
                    if pred_active
                        && let Some(cond) = self
                            .context
                            .as_ref()
                            .and_then(|ctx| dev_handles(ctx).ok())
                            .and_then(|(h, _)| h.conditional_rendering.as_ref())
                    {
                        // SAFETY: Paired with `cmd_begin_conditional_rendering_ext` in the same pass.
                        unsafe { (cond.fp().cmd_end_conditional_rendering_ext)(cb) };
                    }
                    if let Some(ref xfb) = transient.xfb {
                        let ctx = self.context.as_ref().ok_or_else(finished_err)?;
                        let tfb = dev_handles(ctx)?
                            .0
                            .transform_feedback
                            .as_ref()
                            .ok_or(E::UnsupportedDeviceFeature("VK_EXT_transform_feedback"))?;
                        cmd_end_xfb(tfb, cb, xfb);
                    }
                    draw_inv_res?;
                    if has_writable_resources {
                        self.end_active_render_pass(&dev, cb);
                        cmd_ssbo_write_barrier_if_needed(&dev, cb, &transient.ssbos);
                        record_storage_images_readback(&dev, cb, &transient.storage_images);
                        if let Some(ref xfb) = transient.xfb {
                            cmd_xfb_host_barrier(&dev, cb, xfb);
                        }
                    }
                }
            }
        }
        let pending_textures = std::mem::take(&mut transient.pending_textures);
        for (key, img) in pending_textures {
            self.insert_resident_texture(key, img, &mut transient.retired_textures);
        }
        if !rt_zeta_memo_fast {
            for (i, opt_rt) in req.rts.iter().enumerate() {
                let Some(rt) = opt_rt else {
                    continue;
                };
                if rt.region_write_epoch.is_none() && rt.page_stamps.is_empty() {
                    continue;
                }
                if let Some(h) = rt_handles.get(i).copied().flatten() {
                    self.apply_coherence_with_rollback_by_handle(
                        h,
                        rt.region_write_epoch,
                        &rt.page_stamps,
                    );
                } else {
                    self.apply_coherence_with_rollback(
                        &rt.key,
                        rt.region_write_epoch,
                        &rt.page_stamps,
                    );
                }
            }
            if let Some(z) = req.zeta
                && (z.region_write_epoch.is_some() || !z.page_stamps.is_empty())
            {
                if let Some(h) = zeta_handle {
                    self.apply_coherence_with_rollback_by_handle(
                        h,
                        z.region_write_epoch,
                        &z.page_stamps,
                    );
                } else {
                    self.apply_coherence_with_rollback(
                        &z.key,
                        z.region_write_epoch,
                        &z.page_stamps,
                    );
                }
            }
        }
        for (rsi, &h) in req.resident_storage_images.iter().zip(rsi_handles.iter()) {
            if rsi.region_write_epoch.is_none() && rsi.page_stamps.is_empty() {
                continue;
            }
            self.apply_coherence_with_rollback_by_handle(
                h,
                rsi.region_write_epoch,
                &rsi.page_stamps,
            );
        }

        if !zero_draw {
            for &(content_id, start, end) in req.written_ssbos {
                let len = usize::try_from(end.saturating_sub(start))
                    .map_err(|_| E::RecorderStateViolation("ssbo_range_overflow"))?;
                self.resident_ssbos
                    .mark_dirty_range(content_id, start, len)?;
            }
            self.resident_ssbos.ask_early_copies(req.early_copies);
        }
        let can_defer =
            self.can_defer_current_op(force_flush, has_writable_resources, transient.desc_pool);
        let (ssbo_readbacks, storage_image_readbacks, xfb_readbacks) = if can_defer {
            self.pending_transient.merge_from(transient);
            self.pending_ops = self.pending_ops.saturating_add(1);
            (Vec::new(), Vec::new(), Vec::new())
        } else if !has_writable_resources && !force_flush {
            self.pending_transient.merge_from(transient);
            self.pending_ops = self.pending_ops.saturating_add(1);
            self.submit_pending_batch_async_with_cause(super::perf::SubmitCause::BatchCap)?;
            (Vec::new(), Vec::new(), Vec::new())
        } else {
            let submit_res = if let Some(cb) = self.pending_cb.take() {
                self.resident_batch_flushes = self.resident_batch_flushes.saturating_add(1);
                self.submit_and_wait(cb)
            } else {
                Ok(())
            };
            if submit_res.is_ok() {
                self.clear_pending_coherence();
            } else {
                self.rollback_pending_coherence();
            }
            let done = submit_res.and_then(|()| self.wait_all_in_flight_batches());
            let is_done = done.is_ok();
            let readbacks = done.and_then(|()| {
                if zero_draw {
                    Ok((Vec::new(), Vec::new(), Vec::new()))
                } else {
                    let ssbos = self.readback_writable_ssbos(&transient.ssbos)?;
                    let imgs = self.readback_writable_storage_images(&transient.storage_images)?;
                    let xfb = self.readback_transient_xfb(transient.xfb.as_ref())?;
                    Ok((ssbos, imgs, xfb))
                }
            });
            let mut prev = std::mem::replace(&mut self.pending_transient, DrawTransient::empty());
            if is_done {
                self.recycle_transient(&mut prev);
                self.pending_transient = prev;
                self.recycle_transient(transient);
            } else {
                self.retire(prev);
                self.retire(std::mem::replace(transient, DrawTransient::empty()));
            }
            self.batch_retained_pipelines.clear();
            if is_done {
                self.reset_transient_draw_pools();
            } else {
                self.reset_all_draw_pools_on_error();
            }
            self.pending_ops = 0;
            readbacks?
        };
        let mut rt_ids = [(0u64, 0u64, false); MAX_COLOR_ATTACHMENTS];
        let mut rt_ids_len = 0u8;
        if !zero_draw && !req.desc.rasterizer_state.rasterizer_discard_enable {
            for &h in rt_handles.iter().flatten() {
                let written = self.resident_surfaces.note_drawn(h);
                if let Some(slot) = rt_ids.get_mut(usize::from(rt_ids_len)) {
                    *slot = written.ok_or_else(finished_err)?;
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
            let written = self.resident_surfaces.note_drawn(h);
            Some(written.ok_or_else(finished_err)?)
        } else {
            None
        };
        let mut storage_img_ids = Vec::with_capacity(req.resident_storage_images.len());
        if !zero_draw {
            for (rsi, &h) in req.resident_storage_images.iter().zip(rsi_handles.iter()) {
                if rsi.writable {
                    let written = self.resident_surfaces.note_drawn(h);
                    storage_img_ids.push(written.ok_or_else(finished_err)?);
                }
            }
        }
        if let DrawKind::Indexed {
            indirect_slot: Some(slot),
            ..
        } = req.kind
        {
            self.list_slots.clear_direct_indexed(slot);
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
}
