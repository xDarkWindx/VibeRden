//! Compute dispatches on resident resources.

use std::sync::atomic::Ordering;
use std::sync::{Arc, PoisonError, mpsc};
use std::time::Instant;

use ash::vk;
use viberden_gpu_core::GpuVAddrRange;
use viberden_gpu_core::maxwell::{GpuExecError, GpuMemoryBus};
use viberden_hw_spec::maxwell::{TicDescriptor, TicHeaderVersion};
use viberden_policy::GpuResidencyMode;
use viberden_shader::{ShaderStage, TexTarget};

use super::VkMaxwell3dSink;
use super::cbufs::fetch_compute_cbufs_cached_into;
use super::compute_ssbos::{DispatchSsbos, SsboLookup};
use super::hand_over::{HandedOver, NextSurface, drawn_snapshot};
use super::resident_textures::{try_bind_partly_drawn_texture, try_resolve_resident_tex_binding};
use super::ssbos::{StageSsboAcc, find_overlapping_writable_alias_pair_with_scratch};
use super::texel_windows::{WrittenBuffers, buffer_images, kept_bindings};
use super::texture_cache::{DrawScratchBuffers, TextureDecodeCache};
use super::texture_watch::watch_before_read;
use super::textures::{ResidentTexLookupCtx, tic_dirty_overlap_phys_ranges};
use super::tic::TicDecodedData;
use super::worker::{ActiveSessionKey, COMPUTE_REQ_BATCH_XFER, OptimisticSurfaceSync, WorkerMsg};
use super::written_ssbos::add_written_range_bounded;
use crate::kepler_compute_sink::{
    ComputeMipAssembleReq, ComputeStorageImageReq, ComputeTextureSource, DrawnTexture,
    DrawnTextureImage,
};
use crate::maxwell_3d::{
    EarlyCopy, MipChainSlice, ResidentComputeReq, ResidentComputeSsboSlice, ResidentComputeUbo,
    ResidentSurfaceSnapshot, ResidentTexBinding, ResidentTexSource, SCRATCH_SSBO_CONTENT_ID,
    SurfaceList, TargetFormat, TexelWindow,
};
use crate::maxwell_3d_state::{Maxwell3dSampleCount, Maxwell3dSamplerConfig};
use crate::resident_surfaces::{
    ResidentSurfaceKey, ResidentSurfaceLayout, ResidentSurfacePackingMeta,
    canonical_resident_color_format, join_phys_ranges, ranges_overlap,
};

/// The textures of a dispatch: the surfaces that the GPU drew, then guest memory.
struct DispatchTextures<'a> {
    lookup: ResidentTexLookupCtx<'a>,
    /// Memory of the images that the dispatch makes. Those that were there leave for them.
    made: Vec<ResidentSurfaceKey>,
    cache: &'a mut TextureDecodeCache,
    scratch: &'a mut DrawScratchBuffers,
}

impl DispatchTextures<'_> {
    /// Guest memory of `tic` where the GPU drew something that is not there yet.
    fn drawn_ranges(
        &mut self,
        tic: &TicDescriptor,
        bus: &mut dyn GpuMemoryBus,
    ) -> Option<Vec<(u64, u64)>> {
        tic_dirty_overlap_phys_ranges(tic, None, Some(&mut self.lookup), bus)
            .filter(|ranges| !ranges.is_empty())
    }

    /// Whether `image` is still there once the images of the dispatch are made.
    fn stays(&self, image: &DrawnTextureImage) -> bool {
        let leaves = |key: &ResidentSurfaceKey| {
            let mut others = self.made.iter().filter(|made| *made != key);
            others.any(|made| ranges_overlap(&made.phys_ranges, &key.phys_ranges))
        };
        match image {
            DrawnTextureImage::Surface(key) => !leaves(key),
            DrawnTextureImage::Assembled(req) => {
                !(req.slices.iter().flat_map(MipChainSlice::surfaces)).any(leaves)
            }
        }
    }
}

impl ComputeTextureSource for DispatchTextures<'_> {
    fn drawn(
        &mut self,
        tic: &TicDescriptor,
        tic_words: [u32; 8],
        target: TexTarget,
        sampler: Maxwell3dSamplerConfig,
        bus: &mut dyn GpuMemoryBus,
    ) -> Result<Option<DrawnTexture>, GpuExecError> {
        let stage = ShaderStage::Compute;
        let lookup = &mut self.lookup;
        let mut bound = match try_resolve_resident_tex_binding(
            tic, stage, 0, target, sampler, false, lookup, bus,
        ) {
            Ok((bound, _)) => bound,
            // Reading the texture tells which of its pages is missing.
            Err(GpuExecError::UnmappedGpuVa { .. }) => return Ok(None),
            Err(err) => return Err(err),
        };
        if !bound && self.drawn_ranges(tic, bus).is_some() {
            bound = try_bind_partly_drawn_texture(
                tic,
                tic_words,
                stage,
                0,
                target,
                sampler,
                &mut self.lookup,
                self.cache,
                self.scratch,
                bus,
            )?;
        }
        let ranges = std::mem::take(&mut self.lookup.out_guest_ranges);
        let binding = self.lookup.out_bindings.pop().filter(|_| bound);
        let drawn = binding.and_then(|(binding, _)| drawn_texture(binding, ranges));
        Ok(drawn.filter(|drawn| self.stays(&drawn.image)))
    }

    fn written_texels(
        &mut self,
        tic: &TicDescriptor,
        bus: &mut dyn GpuMemoryBus,
    ) -> Option<TexelWindow> {
        self.lookup.written.as_mut()?.texels(tic, bus)
    }

    fn decode(
        &mut self,
        tic: &TicDescriptor,
        tic_words: [u32; 8],
        bus: &mut dyn GpuMemoryBus,
    ) -> Result<TicDecodedData, GpuExecError> {
        let drawn = self.drawn_ranges(tic, bus);
        if let Some(ranges) = &drawn {
            let landed = self
                .lookup
                .land_handle
                .land_overlapping_phys_ranges(ranges, bus)?;
            if landed > 0 {
                self.lookup
                    .land_handle
                    .count_texture_landing(tic, &self.lookup, ranges);
            }
        }
        self.cache
            .get_or_decode_with_fast_path(tic, tic_words, bus, self.scratch, drawn.is_some())
    }
}

/// What a dispatch binds for `binding`, `None` when it has no copy of that kind.
fn drawn_texture(binding: ResidentTexBinding, ranges: Vec<GpuVAddrRange>) -> Option<DrawnTexture> {
    let (image, vk_format, aspect, swizzle) = match binding.source {
        ResidentTexSource::Direct {
            surface_key,
            vk_format,
            aspect,
            swizzle,
            ..
        } => (
            DrawnTextureImage::Surface(surface_key),
            vk_format,
            aspect,
            swizzle,
        ),
        ResidentTexSource::FeedbackCopy {
            handle,
            surface_key,
            vk_format,
            aspect,
            swizzle,
            copy_extent,
        } => {
            if surface_key.array_layers != 1 || surface_key.sample_count != Maxwell3dSampleCount::S1
            {
                return None;
            }
            let (width, height) = copy_extent.unwrap_or((surface_key.width, surface_key.height));
            let req = ComputeMipAssembleReq {
                slices: Arc::from([MipChainSlice {
                    surface: surface_key,
                    handle,
                    layer: 0,
                    mip: 0,
                    width,
                    height,
                    converted: None,
                }]),
                guest_levels: Arc::default(),
                mip_levels: 1,
                array_layers: 1,
                cube_compatible: false,
                view_type: binding.view_type,
            };
            (
                DrawnTextureImage::Assembled(req),
                vk_format,
                aspect,
                swizzle,
            )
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
            let req = ComputeMipAssembleReq {
                slices: mips,
                guest_levels,
                mip_levels,
                array_layers,
                cube_compatible,
                view_type: binding.view_type,
            };
            (
                DrawnTextureImage::Assembled(req),
                vk_format,
                aspect,
                swizzle,
            )
        }
    };
    Some(DrawnTexture {
        image,
        vk_format,
        aspect,
        swizzle,
        ranges,
    })
}

impl VkMaxwell3dSink {
    /// Whether the mirror can tell what a dispatch does to its `images` before the worker runs it.
    fn can_own_images(&self, images: &[ComputeStorageImageReq], snapshots: &SurfaceList) -> bool {
        let made = images.iter().filter_map(|image| image.promote.as_ref());
        self.device_caps_synced
            && self.worker.is_some()
            && self.cached_mirror_epoch != 0
            && self.mirror.surfaces(snapshots).are_current()
            && self.has_room_for(made.map(|promote| &promote.key))
    }

    /// Adds to the mirror what a dispatch does to its `images`, and makes those that it writes the
    /// owners of their bytes, so nobody waits until the worker has run it. Also returns those owners.
    ///
    /// Accesses of the guest wait until the commands have run (`SubmitGate`), so only this thread
    /// lands images meanwhile.
    fn own_images_of_dispatch(
        &mut self,
        images: &mut [ComputeStorageImageReq],
        snapshots: &SurfaceList,
        target: &ActiveSessionKey,
        bus: &mut dyn GpuMemoryBus,
    ) -> Result<Option<(OptimisticSurfaceSync, Vec<u64>)>, GpuExecError> {
        let mut changed: Vec<ResidentSurfaceSnapshot> = Vec::new();
        let mut removed = Vec::new();
        let mut drawn = Vec::new();
        // An image that was landed since the list was made owes its bytes to nobody any more.
        let is_landed = self.land_epoch.load(Ordering::Acquire) != self.listed.land;
        for image in images {
            let Some(key) = &image.resident_surface else {
                continue;
            };
            let surfaces = self.mirror.surfaces(snapshots);
            let at = changed.iter().position(|snap| snap.key == *key);
            let known = match at.and_then(|at| changed.get(at)) {
                Some(snap) => Some(snap.clone()),
                None => surfaces.get(key).cloned(),
            };
            let is_new = known.is_none();
            let mut snap = match (known, &mut image.promote) {
                (Some(snap), _) => snap,
                (None, Some(promote)) => {
                    removed.extend(surfaces.replaced_by(key));
                    let id = self.alloc_image_id();
                    promote.image_id = Some(id);
                    let mut snap = drawn_snapshot(key, id, promote.vk_format, true);
                    snap.dirty_on_gpu = false;
                    snap
                }
                (None, None) => return Err(GpuExecError::InvalidSurface("compute_image_is_gone")),
            };
            let from_memory = (image.promote.as_ref()).filter(|p| p.initial_pixels.is_some());
            if let Some(promote) = from_memory {
                snap.region_write_epoch = promote.region_write_epoch;
                snap.page_stamps = Arc::clone(&promote.page_stamps);
            }
            let is_drawn = image.writable && !snap.dirty_on_gpu;
            if is_drawn || (image.writable && is_landed) {
                drawn.push((snap.image_id, Arc::clone(&key.phys_ranges)));
            }
            if !is_drawn && !is_new && from_memory.is_none() {
                continue;
            }
            snap.dirty_on_gpu |= image.writable;
            match at.and_then(|at| changed.get_mut(at)) {
                Some(slot) => *slot = snap,
                None => changed.push(snap),
            }
        }
        if changed.is_empty() && drawn.is_empty() {
            return Ok(None);
        }
        let ranges = drawn.iter().flat_map(|(_, ranges)| ranges.iter().copied());
        let pre_mark_seq = self.next_pre_mark_seq();
        self.dirty_surfaces.pre_mark(pre_mark_seq, ranges.collect());
        let work_seq = self.next_work_seq();
        let owners: Vec<u64> = drawn.iter().map(|&(image_id, _)| image_id).collect();
        for (image_id, ranges) in &drawn {
            if let Err(err) = self.mark_written(*image_id, ranges, work_seq, bus) {
                self.disown_images(&owners, pre_mark_seq, target, bus);
                return Err(err);
            }
        }
        let (expected_surface_count, expected_dirty_count) =
            self.apply_optimistic_surface_updates(changed, &removed, false);
        let sync = OptimisticSurfaceSync {
            pre_mark_seq,
            expected_surface_count,
            expected_dirty_count,
        };
        Ok(Some((sync, owners)))
    }

    /// Takes back what [`Self::own_images_of_dispatch`] said of `owners`, as the dispatch does not
    /// run. Those that the GPU has drawn before still owe their bytes, and only the worker knows
    /// which they are. The error that led here goes to the caller.
    fn disown_images(
        &mut self,
        owners: &[u64],
        pre_mark_seq: u64,
        target: &ActiveSessionKey,
        bus: &mut dyn GpuMemoryBus,
    ) {
        self.dirty_surfaces.cancel_pre_mark(pre_mark_seq);
        self.cached_mirror_epoch = 0;
        let there = self.query_resident_surfaces(target).unwrap_or_default();
        for &image_id in owners {
            let mut drawn = there.iter().filter(|snap| snap.dirty_on_gpu);
            if !drawn.any(|snap| snap.image_id == image_id) {
                self.discard_written(image_id, bus);
            }
        }
    }

    /// Executes a compute dispatch directly on the 3D Vulkan device and queue so resident Color
    /// RTs (read/written as storage images) and cached SSBOs stay in VRAM with sparse diff readbacks.
    #[expect(
        clippy::too_many_lines,
        reason = "orchestrates resident compute resource binding, alias validation, and sparse GPU writeback"
    )]
    #[expect(
        clippy::similar_names,
        reason = "t_ prefixes name the timer of each phase"
    )]
    pub fn try_resident_compute_dispatch(
        &mut self,
        snapshot: &viberden_gpu_core::KeplerComputeDispatchSnapshot,
        compute_sink: &mut crate::kepler_compute_sink::VkKeplerComputeSink,
        bus: &mut dyn GpuMemoryBus,
    ) -> Result<bool, GpuExecError> {
        use crate::kepler_compute_sink::{
            ComputeTexTraits, compute_tex_traits, fetch_compute_storage_images_with_resident,
            trim_greedy_compute_ssbos_against_non_ssbos, write_compute_readbacks_to_bus,
        };
        if matches!(
            self.config.residency_mode,
            GpuResidencyMode::Exact | GpuResidencyMode::Verify
        ) {
            return Ok(false);
        }
        self.caches_used_since_sync = true;
        if !self.device_caps_synced {
            let sync_target = self.compute_dummy_target;
            self.sync_device_caps(&sync_target)?;
        }
        let synced_cl = if let Some(cl) = self.cached_compute_limits {
            cl
        } else {
            let cl_opt = *self
                .synced_compute_limits
                .lock()
                .unwrap_or_else(PoisonError::into_inner);
            if let Some(cl) = cl_opt {
                self.cached_compute_limits = Some(cl);
                cl
            } else {
                crate::kepler_compute_sink::ComputeDeviceLimits::default()
            }
        };
        compute_sink.sync_caps_from_3d(self.translate_config.device_caps, synced_cl);
        let target = self.compute_dummy_target;

        let timers_enabled = self.perf.timing_enabled();
        let (code, code_hash, isa, tr) =
            compute_sink.prepare_shader_for_resident(snapshot, bus, timers_enabled)?;
        self.ssbo_content_cache.sync_landed_ssbos(bus);
        let t_cb = timers_enabled.then(Instant::now);
        let mut cbufs = std::mem::take(&mut self.scratch_compute_cbufs);
        cbufs.clear();
        let mut cpu_read_cbuf_mask = 0u32;
        for ssbo in &tr.resources.ssbos {
            if let Some(bit) = 1u32.checked_shl(ssbo.cbuf_binding) {
                cpu_read_cbuf_mask |= bit;
            }
        }
        for tex in &tr.resources.textures_2d {
            let slot = tex.cbuf_binding.unwrap_or(snapshot.bindless_cb_slot);
            if let Some(bit) = 1u32.checked_shl(slot) {
                cpu_read_cbuf_mask |= bit;
            }
        }
        for img in &tr.resources.storage_images {
            let slot = img.handle.cbuf_binding.unwrap_or(snapshot.bindless_cb_slot);
            if let Some(bit) = 1u32.checked_shl(slot) {
                cpu_read_cbuf_mask |= bit;
            }
        }
        let mut resident_ubos: Vec<(u32, u64, u64, usize, u64)> = Vec::new();
        let mut cp_cb_read_bytes = 0u64;
        let mut cp_cb_hits = 0u64;
        let mut cp_cb_misses = 0u64;
        let mut cp_cb_dirty = 0u64;
        let cb_res = fetch_compute_cbufs_cached_into(
            &tr.resources,
            snapshot.bindless_cb_slot,
            &snapshot.qmd.constant_buffers,
            cpu_read_cbuf_mask,
            &mut self.ssbo_content_cache,
            Some(&self.dirty_surfaces),
            bus,
            &mut self.cbuf_read_cache,
            Some(compute_sink.zero_cbuf_counter_mut()),
            &mut cbufs,
            &mut resident_ubos,
            &mut cp_cb_read_bytes,
            &mut cp_cb_hits,
            &mut cp_cb_misses,
            &mut cp_cb_dirty,
        );
        if let Err(err) = cb_res {
            cbufs.clear();
            self.scratch_compute_cbufs = cbufs;
            return Err(err);
        }
        {
            let cp = compute_sink.perf_mut();
            cp.cbuf_read_bytes = cp.cbuf_read_bytes.saturating_add(cp_cb_read_bytes);
            cp.cbuf_hits = cp.cbuf_hits.saturating_add(cp_cb_hits);
            cp.cbuf_misses = cp.cbuf_misses.saturating_add(cp_cb_misses);
            cp.cbuf_dirty_bypasses = cp.cbuf_dirty_bypasses.saturating_add(cp_cb_dirty);
            if let Some(t) = t_cb {
                cp.cbuf_ns = cp
                    .cbuf_ns
                    .saturating_add(u64::try_from(t.elapsed().as_nanos()).unwrap_or(u64::MAX));
            }
        }

        // 1. Fetch SSBOs via the 3D sink's unified SsboContentCache (caching both RO and RW SSBOs!).
        let t_ssbo = timers_enabled.then(Instant::now);
        let ssbo_acc = std::mem::take(&mut self.scratch_compute_ssbo_acc);
        let mut resident_rw_meta = std::mem::take(&mut self.scratch_compute_rw_meta);
        let limits = *compute_sink.compute_limits();
        let texels = buffer_images(&tr.resources.storage_images, &cbufs, snapshot, &limits, bus);
        let mut dispatch = DispatchSsbos {
            bindings: &tr.resources.ssbos,
            texels: &texels,
            texel_align: limits.texel_buffer_offset_align,
            cbufs: &cbufs,
            cta_thread_dim: snapshot.qmd.cta_thread_dim.map(u32::from),
            cta_raster_dim: snapshot
                .indirect_list_slot
                .is_none()
                .then_some(snapshot.qmd.cta_raster_dim),
            align: self
                .translate_config
                .device_caps
                .effective_ssbo_offset_align(),
        };
        let mut lookup = SsboLookup {
            cache: &mut self.ssbo_content_cache,
            dirty_surfaces: &self.dirty_surfaces,
            perf: &self.perf,
            last_err: compute_sink.last_vk_error_mut(),
        };
        let mut resolved = dispatch.resolve(&mut lookup, bus, ssbo_acc, &mut resident_rw_meta);
        let mut in_buffers = match &resolved {
            Ok((fetched, _)) => kept_bindings(&texels, dispatch.texel_align, fetched),
            Err(_) if texels.is_empty() => Some(Vec::new()),
            Err(_) => None,
        };
        if in_buffers.is_none() {
            dispatch.texels = &[];
            let acc = StageSsboAcc::default();
            resolved = dispatch.resolve(&mut lookup, bus, acc, &mut resident_rw_meta);
        }
        let in_buffers = in_buffers.take().unwrap_or_default();
        let (mut fetched_ssbos, probed_bytes) = match resolved {
            Ok(v) => v,
            Err(err) => {
                if matches!(
                    err,
                    GpuExecError::UnsupportedOp {
                        op: "maxwell3d_ssbo_overlapping_writable_alias"
                    }
                ) {
                    compute_sink.note_resident_alias_reject(
                        compute_sink
                            .last_vk_error()
                            .unwrap_or("maxwell3d_ssbo_overlapping_writable_alias")
                            .to_owned(),
                    );
                }
                return Err(err);
            }
        };
        {
            let cp = compute_sink.perf_mut();
            for (_, b, wr) in &fetched_ssbos.ssbos {
                if *wr {
                    cp.ssbo_rw_bytes = cp.ssbo_rw_bytes.saturating_add(b.len() as u64);
                } else {
                    cp.ssbo_ro_bytes = cp.ssbo_ro_bytes.saturating_add(b.len() as u64);
                }
            }
            for g in &fetched_ssbos.shared_groups {
                if let Some(meta) = g.resident {
                    let g_dirty_len = meta.span_len.saturating_sub(meta.sub_offset);
                    if let Some(slot) = resident_rw_meta
                        .iter_mut()
                        .find(|m| m.0 == g.readback_binding)
                    {
                        *slot = (
                            g.readback_binding,
                            meta.entry_base,
                            meta.content_id,
                            meta.sub_offset,
                            g_dirty_len,
                            g.dirty_spans_known || !g.dirty_spans.is_empty(),
                        );
                    } else {
                        resident_rw_meta.push((
                            g.readback_binding,
                            meta.entry_base,
                            meta.content_id,
                            meta.sub_offset,
                            g_dirty_len,
                            g.dirty_spans_known || !g.dirty_spans.is_empty(),
                        ));
                    }
                }
                let g_len = g.resident.map_or(g.bytes.len(), |m| m.span_len) as u64;
                if g.writable {
                    cp.ssbo_rw_bytes = cp.ssbo_rw_bytes.saturating_add(g_len);
                } else {
                    cp.ssbo_ro_bytes = cp.ssbo_ro_bytes.saturating_add(g_len);
                }
            }
            if let Some(t) = t_ssbo {
                cp.ssbo_ns = cp
                    .ssbo_ns
                    .saturating_add(u64::try_from(t.elapsed().as_nanos()).unwrap_or(u64::MAX));
            }
        }

        // 2. Fetch storage images, binding live resident VRAM surfaces directly or promoting
        //    eligible 2D / 2DArray compute storage images into `ResidentSurfaceTable` (zero landing!).
        let need_simg = !tr.resources.storage_images.is_empty();
        let need_tex = !tr.resources.textures_2d.is_empty();
        if need_simg && self.has_optimistic_snapshots {
            self.cached_mirror_epoch = 0;
        }
        let mut snapshots = if need_simg || need_tex {
            self.query_resident_surfaces(&target)?
        } else {
            SurfaceList::default()
        };
        let (mut storage_images, image_writebacks, storage_img_ranges) = if need_simg {
            let t_simg = timers_enabled.then(Instant::now);
            let ext_formats = compute_sink.compute_limits().storage_image_extended_formats;
            let mut asked: Vec<ResidentSurfaceKey> = Vec::new();
            // Copies what the worker knows of the formats, if that was not done yet.
            let _ = self.lookup_color_supports_storage(vk::Format::R8G8B8A8_UNORM);
            let (storage_images, image_writebacks, storage_img_ranges) = loop {
                let mut phys_cache = std::mem::take(&mut self.phys_range_cache);
                let surfaces = self.mirror.surfaces(&snapshots);
                let can_hand_over = self.image_alias_on_gpu
                    && self.cached_mirror_epoch != 0
                    && surfaces.are_current();
                let formats = &self.local_format_storage_cache;
                let mut covered = None;
                let mut found: Vec<ResidentSurfaceKey> = Vec::new();
                let mut promoted: Vec<ResidentSurfaceKey> = Vec::new();
                let mut matcher =
                    |tic: &TicDescriptor,
                     layout: &crate::kepler_compute_sink::ResolvedStorageImageSlice,
                     bpp: u32,
                     storage_vk_format: vk::Format,
                     writable: bool,
                     bus: &mut dyn GpuMemoryBus|
                     -> Result<
                        Option<crate::kepler_compute_sink::ResidentStorageMatch>,
                        GpuExecError,
                    > {
                        let mut layer_phys_ranges: Vec<Vec<(u64, u64)>> =
                            Vec::with_capacity(layout.slice_ranges.len());
                        let mut all_phys: Vec<(u64, u64)> = Vec::new();
                        if layout.slice_ranges.is_empty()
                            || formats.get(&storage_vk_format) != Some(&true)
                        {
                            return Ok(None);
                        }
                        for &sr in &layout.slice_ranges {
                            match phys_cache.resolve(sr.gpu_va(), sr.len(), bus) {
                                Ok(pr) if !pr.is_empty() => {
                                    all_phys.extend_from_slice(&pr);
                                    layer_phys_ranges.push(pr.to_vec());
                                }
                                _ => return Ok(None),
                            }
                        }
                        if all_phys.is_empty() {
                            return Ok(None);
                        }
                        join_phys_ranges(&mut all_phys);
                        let is_snap_fresh =
                            |snap: &ResidentSurfaceSnapshot, bus: &mut dyn GpuMemoryBus| -> bool {
                                snap.dirty_on_gpu
                                    || (!snap.page_stamps.is_empty()
                                        && (matches!(layout.slice_ranges.as_slice(), [slice]
                                    if snap.region_write_epoch.is_some()
                                        && bus.region_write_epoch_for_gpu_range(
                                            slice.gpu_va(),
                                            slice.len(),
                                        ) == snap.region_write_epoch)
                                            || layout.slice_ranges.iter().all(|sr| {
                                                bus.validate_gpu_page_epochs_for_range(
                                                    sr.gpu_va(),
                                                    sr.len(),
                                                    &snap.page_stamps,
                                                )
                                            })))
                            };
                        let is_3d = layout.target == viberden_shader::TexTarget::Color3D;
                        let first_phys = all_phys.first().map_or(0, |&(start, _)| start);
                        for snap in surfaces.starting_at(first_phys) {
                            if !snap.supports_storage
                                || snap.key.is_depth_stencil
                                || snap.key.is_3d != is_3d
                                || snap.key.depth != layout.depth.max(1)
                                || snap.key.array_layers != layout.array_layers
                                || snap.key.height != layout.height
                            {
                                continue;
                            }
                            let width_ok = if snap.key.width == layout.width {
                                true
                            } else if layout.array_layers == 1
                                && layout.width < snap.key.width
                                && tic.header_version == TicHeaderVersion::BlockLinear
                                && matches!(
                                    snap.key.layout,
                                    ResidentSurfaceLayout::BlockLinear { .. }
                                )
                            {
                                // Block-linear render targets on Tegra pad width to a 64-byte GOB multiple
                                // while TIC descriptors carry the logical unpadded width (`width < snap.key.width`).
                                let tic_row = u64::from(layout.width)
                                    .saturating_mul(u64::from(snap.key.bpp_bytes));
                                let snap_row = u64::from(snap.key.width)
                                    .saturating_mul(u64::from(snap.key.bpp_bytes));
                                tic_row.div_ceil(64) == snap_row.div_ceil(64)
                            } else {
                                false
                            };
                            if !width_ok {
                                continue;
                            }
                            let fmt_ok = snap.base_format == storage_vk_format
                                || crate::resources::compatible_formats_for(snap.base_format)
                                    .contains(&storage_vk_format);
                            if !fmt_ok {
                                continue;
                            }
                            let phys_ok = snap.key.phys_ranges.as_ref() == all_phys.as_slice()
                                || (snap.key.phys_ranges.first().map(|&(s, _)| s)
                                    == all_phys.first().map(|&(s, _)| s)
                                    && crate::resident_surfaces::ranges_cover(
                                        &snap.key.phys_ranges,
                                        &all_phys,
                                    ));
                            if !phys_ok {
                                continue;
                            }
                            // Making another image of the dispatch takes this one away.
                            let leaves = promoted.iter().any(|other| {
                                *other != snap.key
                                    && ranges_overlap(&snap.key.phys_ranges, &other.phys_ranges)
                            });
                            if !leaves && is_snap_fresh(snap, bus) {
                                found.push(snap.key.clone());
                                return Ok(Some(
                                    crate::kepler_compute_sink::ResidentStorageMatch::Existing(
                                        snap.key.clone(),
                                    ),
                                ));
                            }
                        }

                        // No existing fresh resident match: promote this 2D / 2DArray storage image into
                        // `ResidentSurfaceTable` unless it overlaps another promoted storage image or a
                        // different dirty resident surface.
                        let surf_layout = if tic.header_version == TicHeaderVersion::Pitch {
                            ResidentSurfaceLayout::Linear {
                                pitch_bytes: tic.pitch_bytes,
                            }
                        } else {
                            ResidentSurfaceLayout::BlockLinear {
                                block_height_log2: layout.block_height_log2,
                                block_depth_log2: layout.block_depth_log2,
                            }
                        };
                        let key = ResidentSurfaceKey {
                            phys_ranges: Arc::from(all_phys),
                            width: layout.width,
                            height: layout.height,
                            depth: layout.depth.max(1),
                            is_3d,
                            array_layers: layout.array_layers,
                            bpp_bytes: bpp,
                            layout: surf_layout,
                            sample_count: Maxwell3dSampleCount::S1,
                            is_depth_stencil: false,
                            canonical_format: canonical_resident_color_format(storage_vk_format),
                            zeta_guest_format: None,
                        };
                        let overlaps_found = found
                            .iter()
                            .any(|other| ranges_overlap(&key.phys_ranges, &other.phys_ranges));
                        let overlaps_other_dirty =
                            surfaces.drawn_on(&key.phys_ranges).any(|s| s.key != key);
                        let packing_meta = ResidentSurfacePackingMeta::Layers {
                            width: layout.width,
                            height: layout.height,
                            depth: layout.depth.max(1),
                            array_layers: layout.array_layers,
                            bpp_bytes: bpp,
                            is_pitch: tic.header_version == TicHeaderVersion::Pitch,
                            pitch_bytes: tic.pitch_bytes,
                            block_height_log2: layout.block_height_log2,
                            block_depth_log2: layout.block_depth_log2,
                            layer_phys_ranges,
                        };
                        if overlaps_other_dirty
                            && !overlaps_found
                            && can_hand_over
                            && !asked.contains(&key)
                        {
                            covered = Some((key, packing_meta, storage_vk_format));
                            return Ok(Some(
                                crate::kepler_compute_sink::ResidentStorageMatch::AfterHandOver,
                            ));
                        }
                        let there = surfaces.get(&key);
                        if overlaps_found
                            || overlaps_other_dirty
                            || there.is_some_and(|s| !s.supports_storage)
                        {
                            return Ok(None);
                        }
                        let exact_fresh = there.is_some_and(|s| is_snap_fresh(s, bus));
                        let mut page_stamps = Arc::from([]);
                        let (need_initial_pixels, region_write_epoch) = if exact_fresh {
                            (false, None)
                        } else if writable {
                            // Writable storage images immediately become GPU producers (`dirty_on_gpu = true`)
                            // on this dispatch; skip `arm_ro_gpu_range` so sibling sub-page dirty surfaces
                            // sharing a 4 KiB page (e.g. cubemap mip 2 & mip 3) are not falsely landed!
                            (true, None)
                        } else {
                            let slices = layout.slice_ranges.iter();
                            let slices: Vec<_> = slices.map(|s| (s.gpu_va(), s.len())).collect();
                            let region_write_epoch;
                            (region_write_epoch, page_stamps) = watch_before_read(&slices, bus);
                            (true, region_write_epoch)
                        };
                        promoted.push(key.clone());
                        found.push(key.clone());
                        Ok(Some(
                            crate::kepler_compute_sink::ResidentStorageMatch::Promote {
                                key,
                                packing_meta,
                                need_initial_pixels,
                                region_write_epoch,
                                page_stamps,
                            },
                        ))
                    };
                let simg_res = fetch_compute_storage_images_with_resident(
                    &tr.resources.storage_images,
                    &cbufs,
                    snapshot,
                    ext_formats,
                    bus,
                    Some(compute_sink.last_vk_error_mut()),
                    None,
                    Some(&mut matcher),
                    &in_buffers,
                );
                self.phys_range_cache = phys_cache;
                if let Some(images) = simg_res? {
                    break images;
                }
                let Some((key, packing, format)) = covered else {
                    return Err(GpuExecError::InvalidSurface(
                        "compute_image_without_hand_over",
                    ));
                };
                // An image that has to go through guest memory all the same is not asked about twice.
                let next = NextSurface {
                    key: &key,
                    full_overwrite: false,
                    image: Some((TargetFormat::Color(format), &packing)),
                };
                let kept: Vec<NextSurface<'_>> = (found.iter())
                    .map(|key| NextSurface {
                        key,
                        full_overwrite: false,
                        image: None,
                    })
                    .collect();
                match self.try_hand_over(&next, &kept, &[], &target, &snapshots, bus)? {
                    HandedOver::Done => snapshots = self.mirror.list(),
                    HandedOver::Refused(why) => {
                        let surfaces = self.mirror.surfaces(&snapshots);
                        self.cached_land_handle
                            .count_target_landing(&key, surfaces, why);
                    }
                }
                asked.push(key);
            };
            {
                let cp = compute_sink.perf_mut();
                for si in &storage_images {
                    cp.simg_bytes = cp.simg_bytes.saturating_add(si.pixels.len() as u64);
                }
                if let Some(t) = t_simg {
                    cp.simg_ns = cp
                        .simg_ns
                        .saturating_add(u64::try_from(t.elapsed().as_nanos()).unwrap_or(u64::MAX));
                }
            }
            (storage_images, image_writebacks, storage_img_ranges)
        } else {
            (Vec::new(), Vec::new(), Vec::new())
        };

        // 3. Fetch sampled textures (matching live resident VRAM surfaces directly when possible)
        //    and retranslate if integer texture masks are non-zero.
        let (sampled_textures, sampled_tex_ranges) = if need_tex {
            let t_tex = timers_enabled.then(Instant::now);
            let compute_limits = *compute_sink.compute_limits();
            let mut null_tex_inc = 0u64;
            let mut phys_cache_tex = std::mem::take(&mut self.phys_range_cache);
            let mut scratch_for_cp = std::mem::take(&mut self.scratch_buffers);
            let mut textures = DispatchTextures {
                lookup: ResidentTexLookupCtx {
                    written: Some(WrittenBuffers {
                        cache: &mut self.ssbo_content_cache,
                        dirty_surfaces: &self.dirty_surfaces,
                        texel_align: compute_limits.texel_buffer_offset_align,
                    }),
                    surfaces: self.mirror.surfaces(&snapshots),
                    topology_epoch: 0,
                    land_epoch: 0,
                    active_write_ranges: &[],
                    land_handle: &self.cached_land_handle,
                    phys_range_cache: &mut phys_cache_tex,
                    out_bindings: Vec::new(),
                    out_guest_ranges: Vec::new(),
                    as_tex_hits: &self.resident_rt_as_tex_hits,
                    feedback_copies: &self.resident_rt_feedback_copies,
                    skipped_stale_resident: false,
                    any_clean_resident_hit: false,
                    converts_with_gob_swap: self
                        .image_alias_on_gpu
                        .then_some(self.config.turing_gob_swap),
                    completes_from_memory: true,
                    through_memory: "",
                    out_heap_candidates: Vec::new(),
                    out_heap_mip_candidates: Vec::new(),
                    out_covered: Vec::new(),
                    perf: Some(&self.perf),
                },
                made: (storage_images.iter())
                    .filter_map(|image| Some(image.promote.as_ref()?.key.clone()))
                    .collect(),
                cache: &mut self.texture_cache,
                scratch: &mut scratch_for_cp,
            };
            let tex_res = crate::kepler_compute_sink::fetch_compute_textures_2d_with_resident(
                &tr.resources.textures_2d,
                &cbufs,
                snapshot,
                &compute_limits,
                bus,
                Some(&mut null_tex_inc),
                Some(compute_sink.last_vk_error_mut()),
                None,
                Some(&mut textures),
            );
            self.scratch_buffers = scratch_for_cp;
            self.phys_range_cache = phys_cache_tex;
            let (sampled_textures, sampled_tex_ranges) = tex_res?;
            *compute_sink.null_tex_counter_mut() = compute_sink
                .null_tex_counter_mut()
                .saturating_add(null_tex_inc);
            {
                let cp = compute_sink.perf_mut();
                for st in &sampled_textures {
                    if st.resident_surface.is_none()
                        && st.resident_assemble.is_none()
                        && st.content_id == 0
                    {
                        cp.tex_bytes = cp.tex_bytes.saturating_add(st.pixels.len() as u64);
                    }
                }
                if let Some(t) = t_tex {
                    cp.tex_ns = cp
                        .tex_ns
                        .saturating_add(u64::try_from(t.elapsed().as_nanos()).unwrap_or(u64::MAX));
                }
            }
            (sampled_textures, sampled_tex_ranges)
        } else {
            (Vec::new(), Vec::new())
        };
        let t_alias = timers_enabled.then(Instant::now);
        let tex = compute_tex_traits(&sampled_textures)?;
        let tr = if tex == ComputeTexTraits::default() {
            tr
        } else {
            compute_sink.retranslate_for_resident(&snapshot.qmd, &code, code_hash, isa, tex)?
        };
        let alias_pair = if storage_img_ranges.is_empty() && sampled_tex_ranges.is_empty() {
            find_overlapping_writable_alias_pair_with_scratch(
                &fetched_ssbos.ranges,
                bus,
                &mut self.scratch_alias_resolved_ends,
                &mut self.scratch_alias_spans,
                &mut self.scratch_alias_raw,
            )?
        } else {
            if !fetched_ssbos.ranges.is_empty() {
                let non_ssbo_ranges = &mut self.scratch_alias_non_ssbo;
                non_ssbo_ranges.clear();
                non_ssbo_ranges.extend_from_slice(&storage_img_ranges);
                non_ssbo_ranges.extend_from_slice(&sampled_tex_ranges);
                trim_greedy_compute_ssbos_against_non_ssbos(&mut fetched_ssbos, non_ssbo_ranges);
            }
            let all_ranges = &mut self.scratch_alias_all;
            all_ranges.clear();
            all_ranges.extend_from_slice(&fetched_ssbos.ranges);
            all_ranges.extend_from_slice(&storage_img_ranges);
            all_ranges.extend_from_slice(&sampled_tex_ranges);
            find_overlapping_writable_alias_pair_with_scratch(
                all_ranges,
                bus,
                &mut self.scratch_alias_resolved_ends,
                &mut self.scratch_alias_spans,
                &mut self.scratch_alias_raw,
            )?
        };
        if let Some((a, b)) = alias_pair {
            let images = storage_img_ranges.len();
            let describe = |idx: usize| {
                fetched_ssbos.describe_range(idx).unwrap_or_else(|| {
                    let idx = idx.saturating_sub(fetched_ssbos.ranges.len());
                    let (kind, range) = storage_img_ranges.get(idx).map_or_else(
                        || {
                            (
                                "texture",
                                sampled_tex_ranges.get(idx.saturating_sub(images)),
                            )
                        },
                        |range| ("image", Some(range)),
                    );
                    range.map_or_else(String::new, |&(range, writable)| {
                        format!(
                            "{kind} 0x{:x}+0x{:x} (writable={writable})",
                            range.gpu_va().get(),
                            range.len().get()
                        )
                    })
                })
            };
            let detail = format!(
                "maxwell3d_ssbo_overlapping_writable_alias: {} aliases {}",
                describe(a),
                describe(b)
            );
            compute_sink.note_resident_alias_reject(detail);
            return Err(GpuExecError::UnsupportedOp {
                op: "maxwell3d_ssbo_overlapping_writable_alias",
            });
        }
        let mut req = if let Some(req) = self.local_compute_req_pool.pop() {
            req
        } else if let Ok(mut g) = self.compute_req_pool.lock() {
            let take = g.len().min(COMPUTE_REQ_BATCH_XFER);
            if take > 0 {
                let start = g.len().saturating_sub(take);
                self.local_compute_req_pool.extend(g.drain(start..));
            }
            self.local_compute_req_pool.pop().unwrap_or_else(|| {
                Box::new(ResidentComputeReq {
                    spirv: Arc::clone(&tr.spirv),
                    spirv_hash: tr.spirv_hash,
                    grid: snapshot.qmd.cta_raster_dim,
                    indirect_list_slot: None,
                    uses_bindless_heap: false,
                    ubos: Vec::new(),
                    ssbos: Vec::new(),
                    ssbo_updates: Vec::new(),
                    shared_ssbos: Vec::new(),
                    storage_images: Vec::new(),
                    sampled_textures: Vec::new(),
                    evict_texture_content_ids: Vec::new(),
                    early_copies: Vec::new(),
                })
            })
        } else {
            Box::new(ResidentComputeReq {
                spirv: Arc::clone(&tr.spirv),
                spirv_hash: tr.spirv_hash,
                grid: snapshot.qmd.cta_raster_dim,
                indirect_list_slot: None,
                uses_bindless_heap: false,
                ubos: Vec::new(),
                ssbos: Vec::new(),
                ssbo_updates: Vec::new(),
                shared_ssbos: Vec::new(),
                storage_images: Vec::new(),
                sampled_textures: Vec::new(),
                evict_texture_content_ids: Vec::new(),
                early_copies: Vec::new(),
            })
        };
        req.ubos.clear();
        for cb in &tr.resources.cbufs {
            let desc_binding =
                viberden_shader::cbuf_descriptor_binding(ShaderStage::Compute, cb.binding);
            if let Some(&(_, content_id, buf_offset, len, gpu_va)) =
                resident_ubos.iter().find(|r| r.0 == cb.binding)
            {
                let ubo_end = gpu_va.saturating_add(len as u64);
                let snapshot_copy = fetched_ssbos.ranges.iter().any(|&(r, w)| {
                    w && gpu_va < r.gpu_va().get().saturating_add(r.len().get())
                        && r.gpu_va().get() < ubo_end
                });
                req.ubos.push((
                    desc_binding,
                    ResidentComputeUbo::ResidentSsbo {
                        content_id,
                        buf_offset,
                        len,
                        snapshot_copy,
                    },
                ));
                continue;
            }
            if let Some((_, _, data)) = cbufs.iter().find(|(_, slot, _)| *slot == cb.binding) {
                req.ubos
                    .push((desc_binding, ResidentComputeUbo::Inline(data.clone())));
            }
        }
        req.ssbos.clear();
        for (binding, sb, writable) in fetched_ssbos.ssbos {
            // What goes through a null pointer is not writable here, as nobody reads it back.
            let slice = if sb.content_id != 0 && sb.content_id != SCRATCH_SSBO_CONTENT_ID {
                let (sub_offset, dirty_len) = resident_rw_meta
                    .iter()
                    .find(|m| m.0 == binding)
                    .map_or((0, sb.len()), |m| {
                        (m.3, m.4.min(sb.len().saturating_sub(m.3)))
                    });
                ResidentComputeSsboSlice::Resident {
                    content_id: sb.content_id,
                    buf_offset: sb.offset as u64,
                    len: sb.len(),
                    sub_offset,
                    dirty_len,
                }
            } else {
                ResidentComputeSsboSlice::Inline(sb.to_vec())
            };
            req.ssbos.push((binding, slice, writable));
        }
        {
            let cp = compute_sink.perf_mut();
            if let Some(t) = t_alias {
                cp.alias_ns = cp
                    .alias_ns
                    .saturating_add(u64::try_from(t.elapsed().as_nanos()).unwrap_or(u64::MAX));
            }
        }

        // Collect exact writable subranges `(entry_base, content_id, dirty_off, dirty_end)` so
        // fastmem only arms `PAGE_NOACCESS` on the actually writable bytes (bounded by proven
        // shader write extents when available) and never bridges clean gaps between disjoint writes.
        let mut dirty_rw_targets = std::mem::take(&mut self.scratch_written_ranges);
        dirty_rw_targets.clear();
        for &(binding, ref slice, writable) in &req.ssbos {
            if writable
                && let ResidentComputeSsboSlice::Resident {
                    content_id,
                    buf_offset,
                    sub_offset,
                    dirty_len,
                    ..
                } = *slice
                && let Some(&(_, entry_base, _, _, _, write_bounded)) =
                    resident_rw_meta.iter().find(|m| m.0 == binding)
            {
                add_written_range_bounded(
                    &mut dirty_rw_targets,
                    entry_base,
                    content_id,
                    buf_offset.saturating_add(sub_offset as u64),
                    dirty_len as u64,
                    write_bounded,
                );
            }
        }
        for g in &fetched_ssbos.shared_groups {
            if g.writable
                && let Some(meta) = g.resident
            {
                if g.dirty_spans.is_empty() && !g.dirty_spans_known {
                    let sub = u64::try_from(meta.sub_offset).unwrap_or(0);
                    let wr_off = meta.buf_offset.saturating_add(sub);
                    let wr_len = (meta.span_len as u64).saturating_sub(sub);
                    add_written_range_bounded(
                        &mut dirty_rw_targets,
                        meta.entry_base,
                        meta.content_id,
                        wr_off,
                        wr_len,
                        false,
                    );
                } else {
                    for &(rel_off, span_len) in &g.dirty_spans {
                        let wr_off = meta.buf_offset.saturating_add(rel_off as u64);
                        add_written_range_bounded(
                            &mut dirty_rw_targets,
                            meta.entry_base,
                            meta.content_id,
                            wr_off,
                            span_len as u64,
                            true,
                        );
                    }
                }
            }
        }
        let any_resident_write = storage_images
            .iter()
            .any(|img| img.writable && img.resident_surface.is_some());
        let has_inline_wr_ssbo = req
            .ssbos
            .iter()
            .any(|(_, s, w)| *w && matches!(s, ResidentComputeSsboSlice::Inline(_)))
            || fetched_ssbos
                .shared_groups
                .iter()
                .any(|g| g.writable && g.resident.is_none());
        let can_own_images = self.can_own_images(&storage_images, &snapshots);
        let can_async = image_writebacks.is_empty()
            && !has_inline_wr_ssbo
            && (can_own_images
                || storage_images.iter().all(|img| {
                    in_buffers.contains(&img.binding) || (img.promote.is_none() && !img.writable)
                }));
        if !self.clear_only_surface_ids.is_empty() {
            let surfaces = self.mirror.surfaces(&snapshots);
            for img in storage_images.iter().filter(|img| img.writable) {
                if let Some(key) = img.resident_surface.as_ref()
                    && let Some(snap) = surfaces.get(key)
                {
                    self.clear_only_surface_ids.remove(&snap.image_id);
                }
            }
        }
        self.mark_written_again(
            storage_images
                .iter()
                .filter(|img| img.writable)
                .filter_map(|img| img.resident_surface.as_ref()),
            &snapshots,
            bus,
        )?;
        let mut uploaded_cp_textures: Vec<u64> = Vec::new();
        for t in &sampled_textures {
            if t.content_id != 0 && !t.is_texel_buffer && !t.pixels.is_empty() {
                uploaded_cp_textures.push(t.content_id);
            }
        }
        let t_wb_pre = (can_async && timers_enabled).then(Instant::now);
        self.register_written_ssbos(&dirty_rw_targets, &mut req.early_copies, bus)?;
        if can_async && req.early_copies.iter().any(EarlyCopy::has_bytes) {
            self.eager_ssbo_written_in_submit = true;
        }
        if let Some(t) = t_wb_pre {
            let cp = compute_sink.perf_mut();
            cp.wb_ns = cp
                .wb_ns
                .saturating_add(u64::try_from(t.elapsed().as_nanos()).unwrap_or(u64::MAX));
        }
        req.spirv = tr.spirv;
        req.spirv_hash = tr.spirv_hash;
        req.grid = snapshot.qmd.cta_raster_dim;
        req.indirect_list_slot = snapshot.indirect_list_slot;
        if req.indirect_list_slot.is_some() {
            self.list_slots
                .indirect_dispatches
                .fetch_add(1, Ordering::Relaxed);
        }
        req.uses_bindless_heap = tr.resources.bindless_heap_bindings != 0;
        req.shared_ssbos = fetched_ssbos.shared_groups;
        let writable_simg_phys: Vec<Arc<[(u64, u64)]>> =
            if any_resident_write && self.cached_bindless_heap.is_some() {
                storage_images
                    .iter()
                    .filter(|img| img.writable)
                    .filter_map(|img| {
                        img.resident_surface
                            .as_ref()
                            .map(|k| Arc::clone(&k.phys_ranges))
                    })
                    .collect()
            } else {
                Vec::new()
            };
        let owned = if can_async && can_own_images {
            self.own_images_of_dispatch(&mut storage_images, &snapshots, &target, bus)?
        } else {
            None
        };
        req.storage_images = storage_images;
        req.sampled_textures = sampled_textures;

        let t_wk = timers_enabled.then(Instant::now);
        let out_opt = if can_async {
            // Send the prepared message (carrying drained SSBO updates and texture evictions)
            // before surfacing any prior async worker error so Puller/Worker caches stay in sync.
            self.load_dispatch_updates(&mut req);
            let sent = self.send_async_worker_msg(WorkerMsg::ResidentComputeAsync {
                target,
                req,
                optimistic_sync: owned.as_ref().map(|&(sync, _)| sync),
            });
            if let Err(err) = sent {
                if let Some((sync, owners)) = owned {
                    self.disown_images(&owners, sync.pre_mark_seq, &target, bus);
                }
                return Err(err);
            }
            for cid in uploaded_cp_textures {
                self.texture_cache.mark_uploaded(cid);
            }
            self.check_async_error()?;
            None
        } else {
            let (reply_tx, reply_rx) = mpsc::sync_channel(1);
            self.ensure_worker_flushed()?;
            self.load_dispatch_updates(&mut req);
            let send_res = self.ensure_worker()?.send(WorkerMsg::ResidentCompute {
                target,
                req,
                reply: reply_tx,
            });
            if send_res.is_err() {
                self.last_vk_error = Some(String::from("vk_worker_disconnected"));
                return Err(GpuExecError::InvalidSurface("vk_worker_disconnected"));
            }
            let out = self.finish_worker_reply(reply_rx.recv())?;
            for cid in uploaded_cp_textures {
                self.texture_cache.mark_uploaded(cid);
            }
            Some(out)
        };
        if let Some(t) = t_wk {
            let cp = compute_sink.perf_mut();
            cp.wk_ns = cp
                .wk_ns
                .saturating_add(u64::try_from(t.elapsed().as_nanos()).unwrap_or(u64::MAX));
        }
        if any_resident_write {
            self.resident_write_seq = self.resident_write_seq.wrapping_add(1);
            if let Some(ref mut heap) = self.cached_bindless_heap {
                for phys in &writable_simg_phys {
                    heap.mark_crop_dirty_for_ranges(phys);
                }
            }
        }
        if let Some(ref out) = out_opt
            && !out.newly_dirty_surfaces.is_empty()
        {
            for (img_id, phys) in &out.newly_dirty_surfaces {
                let work_seq = self.next_work_seq();
                self.mark_written(*img_id, phys, work_seq, bus)?;
            }
        }

        let t_wb = timers_enabled.then(Instant::now);
        let mut wb_ssbo_bytes = 0u64;
        let mut wb_img_bytes = 0u64;
        let defer_status = if let Some(out) = out_opt {
            for diff in &out.resident_ssbo_diffs {
                for (_, bytes) in &diff.spans {
                    wb_ssbo_bytes = wb_ssbo_bytes.saturating_add(bytes.len() as u64);
                }
                if let Some(&(_, aligned_base, content_id, _, _, _)) =
                    resident_rw_meta.iter().find(|m| m.0 == diff.binding)
                {
                    self.ssbo_content_cache.apply_gpu_writeback_spans(
                        (aligned_base, content_id),
                        &diff.spans,
                        bus,
                    )?;
                }
            }
            for (_, b) in &out.inline_ssbo_readbacks {
                wb_ssbo_bytes = wb_ssbo_bytes.saturating_add(b.len() as u64);
            }
            for (_, b) in &out.image_readbacks {
                wb_img_bytes = wb_img_bytes.saturating_add(b.len() as u64);
            }
            if !out.inline_ssbo_readbacks.is_empty() || !out.image_readbacks.is_empty() {
                write_compute_readbacks_to_bus(
                    &fetched_ssbos.writebacks,
                    &out.inline_ssbo_readbacks,
                    &image_writebacks,
                    &out.image_readbacks,
                    snapshot.is_ampere_shader,
                    bus,
                )?;
            }
            out.defer_status
        } else {
            0
        };
        {
            let cp = compute_sink.perf_mut();
            cp.wb_ssbo_bytes = cp.wb_ssbo_bytes.saturating_add(wb_ssbo_bytes);
            cp.wb_img_bytes = cp.wb_img_bytes.saturating_add(wb_img_bytes);
            if let Some(t) = t_wb {
                cp.wb_ns = cp
                    .wb_ns
                    .saturating_add(u64::try_from(t.elapsed().as_nanos()).unwrap_or(u64::MAX));
            }
            match defer_status {
                0 => cp.deferred_dispatches = cp.deferred_dispatches.saturating_add(1),
                1 => cp.sync_wr_ssbo_dispatches = cp.sync_wr_ssbo_dispatches.saturating_add(1),
                2 => cp.sync_wr_simg_dispatches = cp.sync_wr_simg_dispatches.saturating_add(1),
                _ => cp.sync_other_dispatches = cp.sync_other_dispatches.saturating_add(1),
            }
            cp.bus_ssbo_lands = self.dirty_ssbos.bus_lands();
            cp.host_ssbo_lands = self.dirty_ssbos.host_lands();
        }
        resident_rw_meta.clear();
        cbufs.clear();
        self.scratch_compute_cbufs = cbufs;
        self.scratch_compute_ssbo_acc.ranges = fetched_ssbos.ranges;
        self.scratch_compute_ssbo_acc.min_ends = fetched_ssbos.range_min_ends;
        self.scratch_compute_ssbo_acc.writebacks = fetched_ssbos.writebacks;
        self.scratch_compute_ssbo_acc.clear();
        self.scratch_written_ranges = dirty_rw_targets;
        self.scratch_compute_rw_meta = resident_rw_meta;
        compute_sink.record_resident_dispatch_ok(probed_bytes);
        Ok(true)
    }

    /// Puts in `req` what changed in the caches that the worker follows. They tell it only once, so
    /// nothing may fail between this and sending the message.
    fn load_dispatch_updates(&mut self, req: &mut ResidentComputeReq) {
        req.ssbo_updates = self.ssbo_content_cache.take_pending_updates();
        req.evict_texture_content_ids = self.texture_cache.take_evictions_for_draw();
    }
}
