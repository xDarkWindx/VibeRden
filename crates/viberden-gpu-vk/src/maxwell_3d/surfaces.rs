//! Resident surface creation, clears and readback.

use std::ops::BitOr;
use std::sync::Arc;
use std::sync::atomic::Ordering;

use ash::vk;
use ash::vk::{
    BufferUsageFlags as BufUse, ImageLayout as Lay, MemoryPropertyFlags as Mpf,
    PipelineStageFlags as Stg,
};
use viberden_hw_spec::maxwell::MaxwellZetaFormat;
use viberden_types::{ContentEpoch, ImageHandle, PageIndex};

use super::barriers::{
    cmd_post_render_pass_general_barrier, cmd_resident_surface_barrier,
    cmd_resident_surface_barrier_layers, make_readback_host_barrier,
};
use super::formats::clear_color_to_vk;
use super::fused_draw::DrawTransient;
use super::perf::Vk3dPerfAtomics;
use super::requests::{
    DirtySurfaceReadback, ResidentClearColorReq, ResidentClearResult, ResidentClearZetaReq,
    ResidentSurfaceReadbackBytes, ResidentSurfaceSnapshot, SurfaceList,
};
use super::surface_images::{cube_flag, surface_bytes};
use super::surface_pool::SurfaceImageShape;
use super::target_io::{
    decode_f32_le_to_u24_le, encode_u24_le_to_f32_le, record_depth_fallback_if_emulated,
};
use super::{COLOR_LAYERS, Maxwell3dVkSession, Res, finished_err};
use crate::VkBackendError as E;
use crate::maxwell_3d_state::{
    DEPTH_LAYERS, MaxwellDepthFormat, STENCIL_LAYERS, resolve_host_depth_vk_format,
    validate_clear_depth,
};
use crate::resident_surfaces::{
    FxHashMap, IDENTITY_SWIZZLE, MarkCleanOutcome, ResidentSurfaceEntry, ResidentSurfaceKey,
    ResidentSurfacePackingMeta, ResidentSurfaceTable, SurfaceContent,
};
use crate::resources::{VkBufferEntry, create_2d_mip_array_image_mutable_with_flags, dev_handles};
use crate::surface_bytes::subtract_ranges;

/// Outcome of forgetting leftovers / trimmed partial surfaces overlapping a buffer range under
/// `image_to_buffer=forget`.
#[derive(Debug, Default, Clone, PartialEq, Eq)]
pub struct ForgottenLeftovers {
    /// Image IDs whose entire remaining producer ownership was cleared.
    pub discarded: Vec<u64>,
    /// `(image_id, cut_phys_ranges)` for partial surfaces trimmed further in place.
    pub trimmed: Vec<(u64, Vec<(u64, u64)>)>,
}

impl ForgottenLeftovers {
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.discarded.is_empty() && self.trimmed.is_empty()
    }

    #[must_use]
    pub const fn len(&self) -> usize {
        self.discarded.len().saturating_add(self.trimmed.len())
    }

    #[must_use]
    pub fn total_count(&self) -> u64 {
        u64::try_from(self.len()).unwrap_or(u64::MAX)
    }
}

impl Maxwell3dVkSession {
    pub(crate) fn resident_surface_snapshots(&self) -> SurfaceList {
        self.resident_surfaces
            .values()
            .map(|e| ResidentSurfaceSnapshot {
                handle: e.handle,
                key: e.key.clone(),
                owned_rows: e.owned_rows.clone(),
                image_id: e.image_id,
                base_format: e.base_format,
                supports_storage: e.supports_storage,
                dirty_on_gpu: e.content.is_drawn(),
                region_write_epoch: e.region_write_epoch,
                page_stamps: e.page_stamps.clone(),
                footprint_bytes: e.footprint_bytes,
                last_used_seq: e.last_used_seq,
            })
            .collect()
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
            .map(|e| e.content.producer_gen())
    }

    pub(crate) fn mark_resident_surface_clean(
        &mut self,
        image_id: u64,
        expected_producer_gen: u64,
        fresh_page_stamps: Arc<[(PageIndex, ContentEpoch)]>,
        fresh_region_write_epoch: Option<u64>,
    ) -> MarkCleanOutcome {
        self.resident_surfaces.mark_clean(
            image_id,
            expected_producer_gen,
            fresh_page_stamps,
            fresh_region_write_epoch,
        )
    }

    pub(crate) fn evict_resident_surfaces(&mut self, image_ids: &[u64]) -> u64 {
        let retired = self.resident_surfaces.evict_by_image_ids(image_ids);
        if !retired.is_empty() {
            let _ = self.flush_pending_batch();
            let _ = self.wait_swapchain_idle();
            let _ = self.retire_resident_surfaces(retired);
        }
        self.resident_surfaces.dirty_count()
    }

    /// Ends what the leftovers (or in-place trimmed partial surfaces) on `phys_ranges` owe to
    /// guest memory, as if they had landed, and tells which images were discarded or trimmed.
    /// They stay in VRAM because the Image stage may have planned already to take bytes from them.
    pub(crate) fn forget_leftovers(&mut self, phys_ranges: &[(u64, u64)]) -> ForgottenLeftovers {
        self.forget_leftovers_filtered(None, phys_ranges)
    }

    /// Like [`Self::forget_leftovers`], restricted to `target_ids` already computed by `gpu-back`.
    pub(crate) fn forget_leftovers_for_ids(
        &mut self,
        target_ids: &[u64],
        phys_ranges: &[(u64, u64)],
    ) -> ForgottenLeftovers {
        self.forget_leftovers_filtered(Some(target_ids), phys_ranges)
    }

    fn forget_leftovers_filtered(
        &mut self,
        target_ids: Option<&[u64]>,
        phys_ranges: &[(u64, u64)],
    ) -> ForgottenLeftovers {
        enum Action {
            Discard(u64, u64),
            Trim {
                image_id: u64,
                new_owned: Arc<[(u64, u64)]>,
                cut: Vec<(u64, u64)>,
            },
        }
        let actions: Vec<Action> = self
            .resident_surfaces
            .find_dirty_image_ids(Some(phys_ranges))
            .into_iter()
            .filter(|id| target_ids.is_none_or(|ids| ids.contains(id)))
            .filter_map(|image_id| {
                let entry = self.resident_surfaces.find_by_image_id(image_id)?;
                if entry.origin == crate::resident_surfaces::SurfaceOrigin::Leftover {
                    return Some(Action::Discard(image_id, entry.content.producer_gen()));
                }
                if entry.is_partial() {
                    let old_owned = entry.owned_rows();
                    let remaining = subtract_ranges(&old_owned, phys_ranges);
                    if remaining.is_empty() {
                        return Some(Action::Discard(image_id, entry.content.producer_gen()));
                    }
                    if remaining.as_slice() != old_owned.as_ref() {
                        let cut = subtract_ranges(&old_owned, &remaining);
                        return Some(Action::Trim {
                            image_id,
                            new_owned: Arc::from(remaining),
                            cut,
                        });
                    }
                }
                None
            })
            .collect();
        let mut out = ForgottenLeftovers::default();
        for action in actions {
            match action {
                Action::Discard(image_id, producer_gen) => {
                    // No page stamps: guest memory does not have what the image shows.
                    self.mark_resident_surface_clean(image_id, producer_gen, Arc::from([]), None);
                    out.discarded.push(image_id);
                }
                Action::Trim {
                    image_id,
                    new_owned,
                    cut,
                } => {
                    if self
                        .resident_surfaces
                        .trim_owned_rows(image_id, Arc::clone(&new_owned))
                    {
                        let _ = self.trim_deferred_rest(image_id, &new_owned);
                        out.trimmed.push((image_id, cut));
                    }
                }
            }
        }
        out
    }

    /// Removes and asynchronously retires surfaces whose bytes are completely overwritten (e.g.
    /// by a full-rect linear SSBO fill) without landing them back to guest RAM.
    pub(crate) fn discard_resident_surfaces(&mut self, image_ids: &[u64]) -> Res<()> {
        let mut retired = Vec::with_capacity(image_ids.len());
        for &image_id in image_ids {
            if let Some(entry) = self.resident_surfaces.take_out_by_image_id(image_id) {
                retired.push(entry);
            }
        }
        if !retired.is_empty() {
            self.retire_resident_surfaces(retired)?;
        }
        Ok(())
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "each argument is one property of the image it creates"
    )]
    pub(super) fn ensure_resident_color_entry(
        &mut self,
        handle: Option<ImageHandle>,
        key: &ResidentSurfaceKey,
        vk_format: vk::Format,
        packing_meta: ResidentSurfacePackingMeta,
        clear_coherence: bool,
        discard_covered_dirty: bool,
        protected_handles: &[ImageHandle],
    ) -> Res<Option<ImageHandle>> {
        self.ensure_resident_color_entry_with_id(
            handle,
            key,
            vk_format,
            packing_meta,
            clear_coherence,
            discard_covered_dirty,
            protected_handles,
            None,
            crate::resident_surfaces::SurfaceOrigin::DrawRt,
        )
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "each argument is one property of the image it creates"
    )]
    pub(super) fn ensure_resident_color_entry_with_id(
        &mut self,
        handle: Option<ImageHandle>,
        key: &ResidentSurfaceKey,
        vk_format: vk::Format,
        packing_meta: ResidentSurfacePackingMeta,
        clear_coherence: bool,
        discard_covered_dirty: bool,
        protected_handles: &[ImageHandle],
        pre_assigned_image_id: Option<u64>,
        origin: crate::resident_surfaces::SurfaceOrigin,
    ) -> Res<Option<ImageHandle>> {
        let existing_h = self.resident_surfaces.find(key, handle);
        if let Some(h) = existing_h {
            if discard_covered_dirty {
                let covered = self.resident_surfaces.remove_covered_dirty_overlapping(key);
                if !covered.is_empty() {
                    self.perf
                        .wk_overlap_evicts
                        .fetch_add(covered.len() as u64, Ordering::Relaxed);
                    self.retire_resident_surfaces(covered)?;
                }
            }
            if !self.deferred_rests.is_empty()
                && self
                    .resident_surfaces
                    .get_by_handle(h)
                    .is_some_and(|e| e.deferred_leftover)
            {
                self.materialize_deferred_leftover(key)?;
            }
            self.resident_surfaces
                .use_again(h, packing_meta, clear_coherence);
            return Ok(Some(h));
        }
        let t_surf = self.perf.start_timer();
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
        let footprint_bytes = surface_bytes(key);
        let supports_storage = self.surface_supports_storage(vk_format)?;
        let (image, memory, views) =
            self.take_color_surface_image(key, vk_format, supports_storage)?;
        let image_id =
            pre_assigned_image_id.unwrap_or_else(|| self.resident_surfaces.allocate_image_id());
        let entry = ResidentSurfaceEntry {
            handle: None,
            key: key.clone(),
            phys_bounds: (u64::MAX, 0),
            owned_rows: None,
            image,
            memory,
            base_format: vk_format,
            supports_storage,
            current_layout: Lay::UNDEFINED,
            last_view: None,
            views,
            content: SurfaceContent::default(),
            image_id,
            region_write_epoch: None,
            page_stamps: Arc::from([]),
            packing_meta,
            footprint_bytes,
            last_used_seq: 0,
            origin,
            deferred_leftover: false,
        };
        let (new_handle, retired) = self
            .resident_surfaces
            .insert_or_replace_with_handles(entry, protected_handles);
        if !retired.is_empty() {
            self.retire_resident_surfaces(retired)?;
        }
        Vk3dPerfAtomics::add_ns_opt(&self.perf.wk_surf_ns, t_surf);
        Ok(new_handle)
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "each argument is one property of the image it creates"
    )]
    pub(super) fn ensure_resident_storage_image_entry(
        &mut self,
        handle: Option<ImageHandle>,
        key: &ResidentSurfaceKey,
        vk_format: vk::Format,
        packing_meta: ResidentSurfacePackingMeta,
        clear_coherence: bool,
        protected_handles: &[ImageHandle],
        image_id: Option<u64>,
        origin: crate::resident_surfaces::SurfaceOrigin,
    ) -> Res<Option<ImageHandle>> {
        let existing_h = self.resident_surfaces.find(key, handle);
        if let Some(h) = existing_h {
            if !self.deferred_rests.is_empty()
                && self
                    .resident_surfaces
                    .get_by_handle(h)
                    .is_some_and(|e| e.deferred_leftover)
            {
                self.materialize_deferred_leftover(key)?;
            }
            if (self.resident_surfaces.get_by_handle(h)).is_some_and(|s| !s.supports_storage) {
                return Err(E::UnsupportedDeviceFeature("storage_image_format"));
            }
            self.resident_surfaces
                .use_again(h, packing_meta, clear_coherence);
            return Ok(Some(h));
        }
        if !self.surface_supports_storage(vk_format)? {
            return Err(E::UnsupportedDeviceFeature("storage_image_format"));
        }
        let t_surf = self.perf.start_timer();
        let overlap_retired = self.resident_surfaces.remove_clean_overlapping(key);
        if !overlap_retired.is_empty() {
            self.perf
                .wk_overlap_evicts
                .fetch_add(overlap_retired.len() as u64, Ordering::Relaxed);
            self.retire_resident_surfaces(overlap_retired)?;
        }
        let footprint_bytes = surface_bytes(key);
        let (image, memory, views) = self.take_color_surface_image(key, vk_format, true)?;
        let image_id = image_id.unwrap_or_else(|| self.resident_surfaces.allocate_image_id());
        let entry = ResidentSurfaceEntry {
            handle: None,
            key: key.clone(),
            phys_bounds: (u64::MAX, 0),
            owned_rows: None,
            image,
            memory,
            base_format: vk_format,
            supports_storage: true,
            current_layout: Lay::UNDEFINED,
            last_view: None,
            views,
            content: SurfaceContent::default(),
            image_id,
            region_write_epoch: None,
            page_stamps: Arc::from([]),
            packing_meta,
            footprint_bytes,
            last_used_seq: 0,
            origin,
            deferred_leftover: false,
        };
        let (new_handle, retired) = self
            .resident_surfaces
            .insert_or_replace_with_handles(entry, protected_handles);
        if !retired.is_empty() {
            self.retire_resident_surfaces(retired)?;
        }
        Vk3dPerfAtomics::add_ns_opt(&self.perf.wk_surf_ns, t_surf);
        Ok(new_handle)
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "each argument is one property of the image it creates"
    )]
    pub(super) fn ensure_resident_zeta_entry(
        &mut self,
        handle: Option<ImageHandle>,
        key: &ResidentSurfaceKey,
        depth_format: MaxwellDepthFormat,
        packing_meta: ResidentSurfacePackingMeta,
        clear_coherence: bool,
        discard_covered_dirty: bool,
        protected_handles: &[ImageHandle],
    ) -> Res<Option<ImageHandle>> {
        self.ensure_resident_zeta_entry_with_id(
            handle,
            key,
            depth_format,
            packing_meta,
            clear_coherence,
            discard_covered_dirty,
            protected_handles,
            None,
        )
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "each argument is one property of the image it creates"
    )]
    pub(super) fn ensure_resident_zeta_entry_with_id(
        &mut self,
        handle: Option<ImageHandle>,
        key: &ResidentSurfaceKey,
        depth_format: MaxwellDepthFormat,
        packing_meta: ResidentSurfacePackingMeta,
        clear_coherence: bool,
        discard_covered_dirty: bool,
        protected_handles: &[ImageHandle],
        pre_assigned_image_id: Option<u64>,
    ) -> Res<Option<ImageHandle>> {
        let existing_h = self.resident_surfaces.find(key, handle);
        if let Some(h) = existing_h {
            if discard_covered_dirty {
                let covered = self.resident_surfaces.remove_covered_dirty_overlapping(key);
                if !covered.is_empty() {
                    self.perf
                        .wk_overlap_evicts
                        .fetch_add(covered.len() as u64, Ordering::Relaxed);
                    self.retire_resident_surfaces(covered)?;
                }
            }
            if !self.deferred_rests.is_empty()
                && self
                    .resident_surfaces
                    .get_by_handle(h)
                    .is_some_and(|e| e.deferred_leftover)
            {
                self.materialize_deferred_leftover(key)?;
            }
            self.resident_surfaces
                .use_again(h, packing_meta, clear_coherence);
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
        let (footprint_bytes, layers) = (surface_bytes(key), key.array_layers.max(1));
        let shape = SurfaceImageShape {
            width: key.width,
            height: key.height,
            array_layers: layers,
            base_format: vk_format,
            sample_count: key.sample_count,
            supports_storage: false,
            is_depth_stencil: true,
        };
        let first_phys = key.phys_ranges.first().map_or(0, |&(p, _)| p);
        let (image, memory, views) =
            if let Some(pooled) = self.surface_image_pool.take_for_phys(&shape, first_phys) {
            (pooled.image, pooled.memory, pooled.views)
        } else {
            self.count_surface_image();
            let usage = vk::ImageUsageFlags::DEPTH_STENCIL_ATTACHMENT
                .bitor(vk::ImageUsageFlags::TRANSFER_SRC)
                .bitor(vk::ImageUsageFlags::TRANSFER_DST)
                .bitor(vk::ImageUsageFlags::SAMPLED);
            let ctx = self.context.as_ref().ok_or_else(finished_err)?;
            let (img, mem) = create_2d_mip_array_image_mutable_with_flags(
                ctx,
                key.width,
                key.height,
                1,
                layers,
                vk_format,
                &[],
                key.sample_count.to_vk(),
                usage,
                cube_flag(key),
            )?;
            (img, mem, FxHashMap::default())
        };
        let image_id =
            pre_assigned_image_id.unwrap_or_else(|| self.resident_surfaces.allocate_image_id());
        let entry = ResidentSurfaceEntry {
            handle: None,
            key: key.clone(),
            phys_bounds: (u64::MAX, 0),
            owned_rows: None,
            image,
            memory,
            base_format: vk_format,
            supports_storage: false,
            current_layout: Lay::UNDEFINED,
            last_view: None,
            views,
            content: SurfaceContent::default(),
            image_id,
            region_write_epoch: None,
            page_stamps: Arc::from([]),
            packing_meta,
            footprint_bytes,
            last_used_seq: 0,
            origin: crate::resident_surfaces::SurfaceOrigin::Zeta,
            deferred_leftover: false,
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
            self.ensure_resident_color_entry_with_id(
                None,
                &c.key,
                c.vk_format,
                c.packing_meta.clone(),
                c.initial_pixels.is_some(),
                c.clear_rect.is_none(),
                &protected_handles,
                c.pre_assigned_image_id,
                crate::resident_surfaces::SurfaceOrigin::Clear,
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
            let guest_has_stencil = z
                .key
                .zeta_guest_format
                .and_then(MaxwellZetaFormat::from_raw)
                .is_none_or(MaxwellZetaFormat::has_stencil);
            let full_zeta_clear = z.clear_rect.is_none()
                && z.clear_depth.is_some()
                && (!guest_has_stencil || z.clear_stencil.is_some());
            self.ensure_resident_zeta_entry_with_id(
                None,
                &z.key,
                z.depth_format,
                z.packing_meta.clone(),
                z.initial_depth.is_some() || z.initial_stencil.is_some(),
                full_zeta_clear,
                &protected_handles,
                z.pre_assigned_image_id,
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
            self.destroy_transient(&mut transient);
            return Err(e);
        }

        if let Some(c) = color_req {
            self.apply_coherence_with_rollback(&c.key, c.region_write_epoch, &c.page_stamps);
        }
        if let Some(z) = zeta_req {
            self.apply_coherence_with_rollback(&z.key, z.region_write_epoch, &z.page_stamps);
        }

        let can_defer = self.can_defer_current_op(force_flush, false, vk::DescriptorPool::null());
        self.pending_transient.merge_from(&mut transient);
        self.pending_ops = self.pending_ops.saturating_add(1);
        if !can_defer {
            if force_flush {
                self.flush_pending_batch()?;
            } else {
                self.submit_pending_batch_async_with_cause(super::perf::SubmitCause::BatchCap)?;
            }
        }

        let color_id = if let Some((ref key, _, _, _, _)) = color_info {
            let handle = self.resident_surfaces.handle_for_key(key);
            let written = handle.and_then(|handle| self.resident_surfaces.note_drawn(handle));
            Some(written.ok_or_else(finished_err)?)
        } else {
            None
        };
        let zeta_id = if let Some((ref key, _, _, _, _, _)) = zeta_info {
            let handle = self.resident_surfaces.handle_for_key(key);
            let written = handle.and_then(|handle| self.resident_surfaces.note_drawn(handle));
            Some(written.ok_or_else(finished_err)?)
        } else {
            None
        };
        let dirty_count = self.resident_surfaces.dirty_count();
        Ok((color_id, zeta_id, dirty_count))
    }

    pub(crate) fn readback_resident_surface_by_key(
        &mut self,
        key: &ResidentSurfaceKey,
    ) -> Res<Option<ResidentSurfaceReadbackBytes>> {
        let Some(image_id) = self.resident_surfaces.get(key).map(|e| e.image_id) else {
            return Ok(None);
        };
        self.readback_resident_surface_by_image_id(image_id)
    }

    #[expect(
        clippy::too_many_lines,
        reason = "reads back color or depth+stencil resident surface via HOST_CACHED staging"
    )]
    pub(crate) fn readback_resident_surface_by_image_id(
        &mut self,
        image_id: u64,
    ) -> Res<Option<ResidentSurfaceReadbackBytes>> {
        if !self.deferred_rests.is_empty()
            && self
                .resident_surfaces
                .find_by_image_id(image_id)
                .is_some_and(|e| e.deferred_leftover)
        {
            self.materialize_deferred_leftover_by_id(image_id)?;
        }
        let Some((
            key,
            image,
            old_layout,
            base_format,
            packing_meta,
            width,
            height,
            bpp,
            producer_gen,
            origin,
        )) = self.resident_surfaces.find_by_image_id(image_id).map(|e| {
            (
                e.key.clone(),
                e.image,
                e.current_layout,
                e.base_format,
                e.packing_meta.clone(),
                e.key.width,
                e.key.height,
                e.key.bpp_bytes,
                e.content.producer_gen(),
                e.origin,
            )
        })
        else {
            return Ok(None);
        };
        if !key.is_depth_stencil {
            if let Some(ready) = self.ready_rest_copies.remove(&image_id) {
                if ready.producer_gen == producer_gen {
                    match ready.fence {
                        None => {
                            self.perf
                                .rest_copy_hit_pending
                                .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                            if let Some(f) = self.submit_pending_batch_async_inner(
                                super::ssbos::EagerSkip::None,
                                super::perf::SubmitCause::SurfRb,
                            )? {
                                self.wait_for_early_copies(f.get())?;
                            }
                        }
                        Some(f) => {
                            let ctx = self.context.as_ref().ok_or_else(finished_err)?;
                            let (h, dev) = dev_handles(ctx)?;
                            // SAFETY: `h.timeline_semaphore` is live for the lifetime of `ctx`.
                            let completed =
                                unsafe { dev.get_semaphore_counter_value(h.timeline_semaphore) }
                                    .unwrap_or(0);
                            if completed >= f {
                                self.perf
                                    .rest_copy_hit_done
                                    .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                            } else {
                                self.perf
                                    .rest_copy_hit_wait
                                    .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                                self.wait_for_early_copies(f)?;
                            }
                        }
                    }
                    let ctx = self.context.as_ref().ok_or_else(finished_err)?;
                    let bytes = ready.staging.read_host(ctx, ready.byte_len)?;
                    if self.ready_rest_staging_pool.len()
                        < super::hand_over::MAX_READY_REST_STAGING_POOL
                    {
                        self.ready_rest_staging_pool.push(ready.staging);
                    } else {
                        ready.staging.destroy(ctx);
                    }
                    return Ok(Some((bytes, None)));
                }
                // Stale producer_gen: defer destruction safely behind the next batch fence.
                self.pending_transient.owned_buffers.push(ready.staging);
            } else if origin == crate::resident_surfaces::SurfaceOrigin::Leftover {
                self.perf
                    .rest_copy_miss
                    .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            }
        }

        let (primary, stencil) = if key.is_depth_stencil {
            let has_stencil = base_format != vk::Format::D32_SFLOAT;
            let aspect = if has_stencil {
                vk::ImageAspectFlags::DEPTH.bitor(vk::ImageAspectFlags::STENCIL)
            } else {
                vk::ImageAspectFlags::DEPTH
            };
            let layers = key.array_layers.max(1);
            let d_u64 = u64::from(width)
                .checked_mul(u64::from(height))
                .and_then(|px| px.checked_mul(u64::from(layers)))
                .and_then(|px| px.checked_mul(4))
                .ok_or_else(|| E::ReadbackError(String::from("depth_readback_size_overflow")))?;
            let d_usize = usize::try_from(d_u64)
                .map_err(|_| E::ReadbackError(String::from("depth_readback_size_overflow")))?;
            let d_staging = {
                let ctx = self.context.as_ref().ok_or_else(finished_err)?;
                VkBufferEntry::create_readback(ctx, d_u64, BufUse::TRANSFER_DST)?
            };
            let s_u64 = d_u64.wrapping_shr(2);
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
                    .image_subresource(DEPTH_LAYERS.layer_count(layers))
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
                        .image_subresource(STENCIL_LAYERS.layer_count(layers))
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
            let read_res = match copy_res.and_then(|()| {
                self.submit_and_wait_with_cause(cb, super::perf::SubmitCause::SurfRb)
            }) {
                Ok(()) => {
                    if let Some(entry) = self.resident_surfaces.find_by_image_id_mut(image_id) {
                        entry.current_layout = if self.use_general_resident_layout {
                            Lay::GENERAL
                        } else {
                            Lay::TRANSFER_SRC_OPTIMAL
                        };
                    }
                    let ctx = self.context.as_ref().ok_or_else(finished_err)?;
                    let mut depth_bytes = d_staging.read_host(ctx, d_usize)?;
                    if let ResidentSurfacePackingMeta::DepthStencil { zeta, .. } = packing_meta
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
            let read_res = match copy_res.and_then(|()| {
                self.submit_and_wait_with_cause(cb, super::perf::SubmitCause::SurfRb)
            }) {
                Ok(()) => {
                    if let Some(entry) = self.resident_surfaces.find_by_image_id_mut(image_id) {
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

    pub(crate) fn readback_dirty_resident_surfaces(
        &mut self,
        phys_ranges: Option<&[(u64, u64)]>,
    ) -> Res<Vec<DirtySurfaceReadback>> {
        let image_ids = self.resident_surfaces.find_dirty_image_ids(phys_ranges);
        let mut out = Vec::with_capacity(image_ids.len());
        for image_id in image_ids {
            let Some((key, owned_rows, producer_gen, packing_meta, origin)) =
                self.resident_surfaces.find_by_image_id(image_id).map(|e| {
                    (
                        e.key.clone(),
                        e.owned_rows.clone(),
                        e.content.producer_gen(),
                        e.packing_meta.clone(),
                        e.origin,
                    )
                })
            else {
                continue;
            };
            if origin == crate::resident_surfaces::SurfaceOrigin::Leftover {
                if let Some(&(first_phys, _)) = key.phys_ranges.first() {
                    super::hand_over::renew_rest_history(
                        &mut self.hand_over_rest_history,
                        self.hand_over_seq,
                        first_phys,
                    );
                }
                if let Some(created_batch) = self.hand_over_created_batch.remove(&image_id) {
                    if created_batch == self.resident_batch_flushes {
                        self.perf
                            .rest_land_same_batch
                            .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    } else {
                        self.perf
                            .rest_land_diff_batch
                            .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    }
                }
            }
            if let Some((color_or_depth_bytes, stencil_bytes)) =
                self.readback_resident_surface_by_image_id(image_id)?
            {
                out.push(DirtySurfaceReadback {
                    key,
                    owned_rows,
                    image_id,
                    producer_gen,
                    packing_meta,
                    color_or_depth_bytes,
                    stencil_bytes,
                    origin,
                });
            }
        }
        Ok(out)
    }
}

#[cfg(test)]
mod forgotten_leftovers_tests {
    use super::ForgottenLeftovers;

    #[test]
    fn forgotten_leftovers_counts_and_is_empty() {
        let empty = ForgottenLeftovers::default();
        assert!(empty.is_empty());
        assert_eq!(empty.len(), 0);
        assert_eq!(empty.total_count(), 0);

        let only_discarded = ForgottenLeftovers {
            discarded: vec![1],
            trimmed: Vec::new(),
        };
        assert!(!only_discarded.is_empty());
        assert_eq!(only_discarded.len(), 1);
        assert_eq!(only_discarded.total_count(), 1);

        let only_trimmed = ForgottenLeftovers {
            discarded: Vec::new(),
            trimmed: vec![(2, vec![(0x1000, 0x1000)])],
        };
        assert!(!only_trimmed.is_empty());
        assert_eq!(only_trimmed.len(), 1);
        assert_eq!(only_trimmed.total_count(), 1);

        let combined = ForgottenLeftovers {
            discarded: vec![1],
            trimmed: vec![(2, vec![(0x1000, 0x1000)]), (3, vec![(0x2000, 0x1000)])],
        };
        assert!(!combined.is_empty());
        assert_eq!(combined.len(), 3);
        assert_eq!(combined.total_count(), 3);
    }
}
