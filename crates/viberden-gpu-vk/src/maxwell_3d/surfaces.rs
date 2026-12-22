//! Resident surface creation, clears and readback.

use std::ops::BitOr;
use std::sync::Arc;
use std::sync::atomic::Ordering;
use std::time::Instant;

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
    DirtySurfaceReadback, MarkCleanOutcome, ResidentClearColorReq, ResidentClearResult,
    ResidentClearZetaReq, ResidentSurfaceReadbackBytes, ResidentSurfaceSnapshot,
};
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
    FxHashMap, IDENTITY_SWIZZLE, ResidentSurfaceEntry, ResidentSurfaceKey,
    ResidentSurfacePackingMeta, ResidentSurfaceTable,
};
use crate::resources::{
    VkBufferEntry, compatible_formats_for, create_2d_array_image_mutable_with_formats,
    create_2d_image_mutable_with_formats, dev_handles,
};

impl Maxwell3dVkSession {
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
        let layers = key.array_layers.max(1);
        let (image, memory, views) = if let Some(pos) =
            self.resident_surface_pool.iter().position(|p| {
                !p.is_depth_stencil
                    && p.width == key.width
                    && p.height == key.height
                    && p.array_layers == layers
                    && p.base_format == vk_format
                    && p.sample_count == key.sample_count
                    && p.supports_storage == supports_storage
            }) {
            let pooled = self.resident_surface_pool.swap_remove(pos);
            self.resident_surface_pool_bytes = self
                .resident_surface_pool_bytes
                .saturating_sub(pooled.footprint_bytes);
            (pooled.image, pooled.memory, pooled.views)
        } else {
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
            let ctx = self.context.as_ref().ok_or_else(finished_err)?;
            let (img, mem) = crate::resources::create_2d_mip_array_image_mutable_with_flags(
                ctx,
                key.width,
                key.height,
                1,
                layers,
                vk_format,
                compat,
                key.sample_count.to_vk(),
                usage,
                extra_flags,
            )?;
            (img, mem, FxHashMap::default())
        };
        let image_id =
            pre_assigned_image_id.unwrap_or_else(|| self.resident_surfaces.allocate_image_id());
        let entry = ResidentSurfaceEntry {
            handle: None,
            key: key.clone(),
            image,
            memory,
            base_format: vk_format,
            supports_storage,
            current_layout: Lay::UNDEFINED,
            views,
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

    pub(super) fn ensure_resident_storage_image_entry(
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
        let (image, memory, views) = if let Some(pos) =
            self.resident_surface_pool.iter().position(|p| {
                p.is_depth_stencil
                    && p.width == key.width
                    && p.height == key.height
                    && p.array_layers == 1
                    && p.base_format == vk_format
                    && p.sample_count == key.sample_count
            }) {
            let pooled = self.resident_surface_pool.swap_remove(pos);
            self.resident_surface_pool_bytes = self
                .resident_surface_pool_bytes
                .saturating_sub(pooled.footprint_bytes);
            (pooled.image, pooled.memory, pooled.views)
        } else {
            let usage = vk::ImageUsageFlags::DEPTH_STENCIL_ATTACHMENT
                .bitor(vk::ImageUsageFlags::TRANSFER_SRC)
                .bitor(vk::ImageUsageFlags::TRANSFER_DST)
                .bitor(vk::ImageUsageFlags::SAMPLED);
            let ctx = self.context.as_ref().ok_or_else(finished_err)?;
            let (img, mem) = create_2d_image_mutable_with_formats(
                ctx,
                key.width,
                key.height,
                vk_format,
                &[],
                key.sample_count.to_vk(),
                usage,
            )?;
            (img, mem, FxHashMap::default())
        };
        let image_id =
            pre_assigned_image_id.unwrap_or_else(|| self.resident_surfaces.allocate_image_id());
        let entry = ResidentSurfaceEntry {
            handle: None,
            key: key.clone(),
            image,
            memory,
            base_format: vk_format,
            supports_storage: false,
            current_layout: Lay::UNDEFINED,
            views,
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
            self.ensure_resident_color_entry_with_id(
                None,
                &c.key,
                c.vk_format,
                c.packing_meta.clone(),
                c.initial_pixels.is_some(),
                c.clear_rect.is_none(),
                &protected_handles,
                c.pre_assigned_image_id,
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
        self.pending_transient.merge_from(&mut transient);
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
}
