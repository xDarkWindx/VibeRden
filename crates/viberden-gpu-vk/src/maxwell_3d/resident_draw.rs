//! Draws on resident surfaces.

use std::collections::HashSet;
use std::ops::BitOr;
use std::sync::Arc;
use std::sync::atomic::Ordering;

use ash::vk;
use ash::vk::{
    AccessFlags as Acc, BufferUsageFlags as BufUse, ImageLayout as Lay, MemoryPropertyFlags as Mpf,
    PipelineStageFlags as Stg,
};
use viberden_hw_spec::maxwell::MaxwellRtFormat;
use viberden_shader::ShaderStage;
use viberden_types::ImageHandle;

use super::barriers::{
    cmd_resident_surface_barrier, cmd_resident_surface_barrier_layers,
    cmd_resident_surface_barrier_mip, graphics_shader_stages,
};
use super::descriptors::{
    VERTEX_INDEX_RING_ALIGN, alloc_transient_buffer, bind_bindless_heap,
    cmd_ssbo_write_barrier_if_needed, ensure_upload_ring, prepare_descriptors,
    record_storage_images_readback, record_storage_images_upload,
};
use super::fused_draw::{DrawTransient, FusedTexUpload, record_draw_invocation_cached};
use super::perf::Vk3dPerfAtomics;
use super::pipeline::{cmd_set_depth_bias_with_repr, validate_depth_bias_params};
use super::requests::{ResidentDrawOutput, ResidentDrawRequest, ResidentTexSource};
use super::ssbos::SsboPatchCopy;
use super::target_io::encode_u24_le_to_f32_le;
use super::targets::{CachedFeedbackImage, PooledFeedbackImage, reclaim_transient_pools};
use super::textures::MipChainCopy;
use super::vertex::{DUMMY_ZERO_VERTEX_INDEX_BYTES, find_vertex_buffer_bytes};
use super::viewport::{effective_vk_viewport_for_depth_clamp, resolve_draw_viewport_and_scissor};
use super::xfb::{allocate_transient_xfb, cmd_begin_xfb, cmd_end_xfb, cmd_xfb_host_barrier};
use super::{COLOR_LAYERS, MAX_COLOR_ATTACHMENTS, Maxwell3dVkSession, Res, finished_err};
use crate::VkBackendError as E;
use crate::bindless_heap::HEAP_BIND_STAGE;
use crate::cmd_ops::cmd_image_barrier;
use crate::maxwell_3d_state::{
    BlendState, BoundTextureSlot, DEPTH_LAYERS, DepthBiasMode, MaxwellDepthFormat, STENCIL_LAYERS,
    cmd_depth_barrier_to_attachment, resolve_host_depth_vk_format,
};
use crate::resident_surfaces::{FxHashMap, IDENTITY_SWIZZLE};
use crate::resources::{
    VkBufferEntry, compatible_formats_for, create_2d_image_mutable_with_formats, dev_handles,
};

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
pub(super) struct ResidentDrawScratch {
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
    ssbo_patch_copies: Vec<SsboPatchCopy>,
    tex_uploads: Vec<FusedTexUpload>,
    ubo_gpu_copies: Vec<(vk::Buffer, u64, vk::Buffer, u64)>,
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
        self.ssbo_patch_copies.clear();
        self.tex_uploads.clear();
        self.ubo_gpu_copies.clear();
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) struct ActivePassFastKey {
    rt_count: u8,
    rts: [Option<(ImageHandle, vk::Format)>; MAX_COLOR_ATTACHMENTS],
    zeta: Option<(ImageHandle, bool)>,
    rasterizer_discard: bool,
}

impl Maxwell3dVkSession {
    #[expect(
        clippy::too_many_lines,
        reason = "coordinates transient/scratch reuse, SSBO/tex updates, and error rollback around resident draw"
    )]
    pub(crate) fn execute_resident_draw(
        &mut self,
        req: &ResidentDrawRequest<'_>,
        force_flush: bool,
    ) -> Res<ResidentDrawOutput> {
        let t_draw = self.perf.start_timer();
        let mut transient =
            std::mem::replace(&mut self.draw_transient_scratch, DrawTransient::empty());
        let mut scratch = std::mem::take(&mut self.resident_draw_scratch);
        scratch.clear();
        let mut ssbo_patch_copies = std::mem::take(&mut scratch.ssbo_patch_copies);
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
            let host_flags = Mpf::HOST_VISIBLE.bitor(Mpf::HOST_COHERENT);
            let apply_res = (|| -> Res<()> {
                let ctx = self.context.as_ref().ok_or_else(finished_err)?;
                let ring = ensure_upload_ring(&mut self.upload_ring, ctx)?;
                self.resident_ssbos.apply_updates_into(
                    ctx,
                    ring,
                    host_flags,
                    req.ssbo_updates,
                    &mut transient,
                    &mut ssbo_patch_copies,
                )
            })();
            if let Err(e) = apply_res {
                let _ = self.flush_pending_batch();
                if let Some(ctx) = self.context.as_ref() {
                    transient.destroy_contents(ctx);
                }
                self.batch_retained_pipelines.clear();
                ssbo_patch_copies.clear();
                scratch.ssbo_patch_copies = ssbo_patch_copies;
                scratch.tex_uploads = tex_uploads;
                self.resident_draw_scratch = scratch;
                self.draw_transient_scratch = transient;
                return Err(e);
            }
            Vk3dPerfAtomics::add_ns_opt(&self.perf.wk_ssbo_ns, t_ss_upd);
        }
        let mut ssbo_patches_recorded = false;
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
            if let Some(ctx) = self.context.as_ref() {
                transient.destroy_contents(ctx);
            }
            self.batch_retained_pipelines.clear();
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
        ssbo_patch_copies.clear();
        tex_uploads.clear();
        scratch.ssbo_patch_copies = ssbo_patch_copies;
        scratch.tex_uploads = tex_uploads;
        scratch.clear();
        self.resident_draw_scratch = scratch;
        self.draw_transient_scratch = transient;
        Vk3dPerfAtomics::add_ns_opt(&self.perf.wk_draw_ns, t_draw);
        res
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
        self.prepare_fused_texture_uploads_into(
            req.normal_textures,
            req.heap.as_ref(),
            transient,
            Some(&mut scratch.transient_bound_keys),
            true,
            tex_uploads_out,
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
        scratch.ubo_gpu_copies.clear();
        let desc_set = if let Some(ref p) = pipe {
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
                Some(&self.perf),
                Some(&mut scratch.ubo_gpu_copies),
            )?;
            self.resident_ssbos.clear_resident_ubos();
            if !req.xfb_buffers.is_empty() {
                if !self.device_limits.transform_feedback {
                    return Err(E::UnsupportedDeviceFeature("VK_EXT_transform_feedback"));
                }
                transient.xfb = allocate_transient_xfb(ctx, req.xfb_buffers)?;
            }
            ps
        } else {
            self.resident_ssbos.clear_resident_ubos();
            None
        };
        let ubo_gpu_copies = &scratch.ubo_gpu_copies;
        Vk3dPerfAtomics::add_ns_opt(&self.perf.wk_desc_ns, t_desc);

        let t_rec = self.perf.start_timer();
        let cb = self.acquire_batched_command_buffer()?;
        let (dev, depth_bias_ctrl, tfb_dev, mesh_dev) = {
            let ctx = self.context.as_ref().ok_or_else(finished_err)?;
            let (h, dev) = dev_handles(ctx)?;
            (
                dev.clone(),
                h.depth_bias_control.clone(),
                h.transform_feedback.clone(),
                h.mesh_shader.clone(),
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
                for &(src_buf, src_off, dst_buf, size) in ubo_gpu_copies {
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
                    if self.batch_retained_pipelines.insert(p.pipeline) {
                        transient.retained_pipelines.push(Arc::clone(p));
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
                self.count_zpass_of_next_draw(&dev, cb)?;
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
                    mesh_dev.as_ref(),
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
        let (ssbo_readbacks, storage_image_readbacks, xfb_readbacks) = if can_defer {
            self.pending_transient.merge_from(transient);
            self.pending_ops = self.pending_ops.saturating_add(1);
            (Vec::new(), Vec::new(), Vec::new())
        } else if !has_writable_resources && !force_flush {
            self.pending_transient.merge_from(transient);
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
                    let ssbos = self.readback_writable_ssbos(&transient.ssbos)?;
                    let imgs = self.readback_writable_storage_images(&transient.storage_images)?;
                    let xfb = self.readback_transient_xfb(transient.xfb.as_ref())?;
                    Ok((ssbos, imgs, xfb))
                }
            });
            reclaim_transient_pools(
                &mut self.feedback_image_pool,
                &mut self.depth_to_r32_pool,
                &mut self.resident_surface_pool,
                &mut self.resident_surface_pool_bytes,
                &mut self.compute_state,
                &mut self.pending_transient,
            );
            reclaim_transient_pools(
                &mut self.feedback_image_pool,
                &mut self.depth_to_r32_pool,
                &mut self.resident_surface_pool,
                &mut self.resident_surface_pool_bytes,
                &mut self.compute_state,
                transient,
            );
            if let Some(ctx) = self.context.as_ref() {
                self.pending_transient.destroy_contents(ctx);
                transient.destroy_contents(ctx);
            }
            self.batch_retained_pipelines.clear();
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
}
