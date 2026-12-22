//! Compute dispatches on resident resources.

use std::sync::atomic::Ordering;
use std::sync::{Arc, PoisonError, mpsc};
use std::time::Instant;

use ash::vk;
use viberden_gpu_core::maxwell::{GpuExecError, GpuMemoryBus};
use viberden_hw_spec::maxwell::{TicDescriptor, TicHeaderVersion};
use viberden_policy::GpuResidencyMode;
use viberden_shader::{ShaderStage, TexTarget};
use viberden_types::{ByteLen, GpuVAddr};

use super::VkMaxwell3dSink;
use super::cbufs::fetch_compute_cbufs_cached_into;
use super::dirty_ssbo::{ssbo_producer_id, subtract_dirty_spans};
use super::ssbo_cache::{JoinWatch, Joining};
use super::ssbos::{
    SsboBytes, SsboWritebackEntry, find_overlapping_writable_alias_pair_with_scratch,
};
use super::textures::candidate_snapshots;
use super::tic::{
    TicDecodedData, compute_tic_cache_footprint, tic_is_stencil_sampling,
    vk_formats_alias_compatible,
};
use super::worker::{COMPUTE_REQ_BATCH_XFER, WorkerMsg};
use crate::maxwell_3d::{
    ResidentComputeReq, ResidentComputeSsboSlice, ResidentComputeUbo, ResidentSurfaceSnapshot,
};
use crate::maxwell_3d_state::Maxwell3dSampleCount;
use crate::resident_surfaces::{
    ResidentSurfaceKey, ResidentSurfaceLayout, ResidentSurfacePackingMeta,
    canonical_resident_color_format, normalize_phys_ranges, ranges_overlap,
};

impl VkMaxwell3dSink {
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
            coalesce_overlapping_compute_ssbos_resident, compute_sampled_tex_type_masks,
            fetch_compute_storage_images_with_resident,
            trim_greedy_compute_ssbos_against_non_ssbos, write_compute_readbacks_to_bus,
        };
        if matches!(
            self.config.residency_mode,
            GpuResidencyMode::Exact | GpuResidencyMode::Verify
        ) {
            return Ok(false);
        }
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
        let mut ssbo_acc = std::mem::take(&mut self.scratch_compute_ssbo_acc);
        ssbo_acc.clear();
        let align = self
            .translate_config
            .device_caps
            .effective_ssbo_offset_align();
        let align_mask = u64::from(align).saturating_sub(1);
        let mut resident_rw_meta = std::mem::take(&mut self.scratch_compute_rw_meta);
        resident_rw_meta.clear();
        let mut join_watch = JoinWatch::new(&self.ssbo_content_cache, tr.resources.ssbos.len());
        let mut next_ssbo = 0usize;
        while let Some(ssbo) = tr.resources.ssbos.get(next_ssbo) {
            next_ssbo = next_ssbo.saturating_add(1);
            let cbuf_bytes = cbufs
                .iter()
                .find(|(st, slot, _)| *st == ShaderStage::Compute && *slot == ssbo.cbuf_binding)
                .map(|(_, _, data)| data.as_ref())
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
            if guest_va == 0 {
                static ZERO_CS_SSBO_4K: std::sync::OnceLock<Arc<Vec<u8>>> =
                    std::sync::OnceLock::new();
                let dummy_len =
                    usize::try_from(u64::from(ssbo.min_byte_range).clamp(4, 4096)).unwrap_or(64);
                let dummy_len = (dummy_len.saturating_add(3)) & !3;
                let zero_buf = ZERO_CS_SSBO_4K.get_or_init(|| Arc::new(vec![0u8; 4096]));
                let mut sb = SsboBytes::shared(
                    Arc::clone(zero_buf),
                    crate::maxwell_3d::NULL_SSBO_CONTENT_ID,
                );
                sb.truncate(dummy_len);
                ssbo_acc
                    .null_slices
                    .push((ShaderStage::Compute, ssbo.binding, sb));
                continue;
            }
            let aligned_base = guest_va & !align_mask;
            let sub_offset = guest_va & align_mask;
            let min_bytes = u64::from(ssbo.min_byte_range)
                .checked_add(sub_offset)
                .ok_or(GpuExecError::InvalidSurface("maxwell3d_ssbo_size_overflow"))?
                .max(4);
            let min_aligned = (min_bytes.saturating_add(3)) & !3;
            let (bytes, cap_hit) = self.ssbo_content_cache.get_or_probe_for_access(
                aligned_base,
                min_bytes,
                u64::from(align),
                ssbo.writable,
                Some(&self.dirty_surfaces),
                Some(&self.perf),
                bus,
            )?;
            if join_watch.joined(&self.ssbo_content_cache)? {
                ssbo_acc.clear();
                resident_rw_meta.clear();
                next_ssbo = 0;
                continue;
            }
            ssbo_acc.any_cap_hit |= cap_hit;
            let phys_len = u64::try_from(bytes.len())
                .map_err(|_| GpuExecError::InvalidSurface("maxwell3d_ssbo_size_overflow"))?;
            ssbo_acc.probed_bytes = ssbo_acc.probed_bytes.saturating_add(phys_len);
            let phys_range = viberden_gpu_core::GpuVAddrRange::new(
                GpuVAddr::new(aligned_base),
                ByteLen::new(phys_len),
            )
            .map_err(|_| GpuExecError::InvalidSurface("maxwell3d_ssbo_size_overflow"))?;
            ssbo_acc.ranges.push((phys_range, ssbo.writable));
            ssbo_acc
                .min_ends
                .push(aligned_base.saturating_add(min_aligned.min(phys_len)));
            if ssbo.writable {
                let sub_usize = usize::try_from(sub_offset)
                    .map_err(|_| GpuExecError::InvalidSurface("maxwell3d_ssbo_size_overflow"))?;
                let logical_avail = phys_len.saturating_sub(sub_offset);
                let cta_dim = [
                    u32::from(snapshot.qmd.cta_thread_dim[0]),
                    u32::from(snapshot.qmd.cta_thread_dim[1]),
                    u32::from(snapshot.qmd.cta_thread_dim[2]),
                ];
                let proven_len = ssbo
                    .write_extent
                    .resolve_bytes(cta_dim, Some(snapshot.qmd.cta_raster_dim))
                    .map_or(logical_avail, |reach| reach.min(logical_avail));
                let dirty_len_usize = usize::try_from(proven_len)
                    .map_err(|_| GpuExecError::InvalidSurface("maxwell3d_ssbo_size_overflow"))?;
                ssbo_acc
                    .dirty_spans
                    .push((guest_va, guest_va.saturating_add(proven_len)));
                if bytes.content_id != 0 {
                    let entry_base = aligned_base.saturating_sub(bytes.offset as u64);
                    if let Some(slot) = resident_rw_meta.iter_mut().find(|m| m.0 == ssbo.binding) {
                        *slot = (
                            ssbo.binding,
                            entry_base,
                            bytes.content_id,
                            sub_usize,
                            dirty_len_usize,
                        );
                    } else {
                        resident_rw_meta.push((
                            ssbo.binding,
                            entry_base,
                            bytes.content_id,
                            sub_usize,
                            dirty_len_usize,
                        ));
                    }
                    ssbo_acc.writebacks.push(SsboWritebackEntry {
                        binding: ssbo.binding,
                        guest_va: GpuVAddr::new(guest_va),
                        sub_offset: sub_usize,
                        upload_logical: Vec::new(),
                    });
                } else {
                    let upload_logical = bytes
                        .get(sub_usize..)
                        .ok_or(GpuExecError::InvalidSurface("maxwell3d_ssbo_size_overflow"))?
                        .to_vec();
                    ssbo_acc.writebacks.push(SsboWritebackEntry {
                        binding: ssbo.binding,
                        guest_va: GpuVAddr::new(guest_va),
                        sub_offset: sub_usize,
                        upload_logical,
                    });
                }
            } else {
                ssbo_acc.dirty_spans.push((0, 0));
            }
            ssbo_acc
                .slices
                .push((ShaderStage::Compute, ssbo.binding, bytes));
        }
        let probed_bytes = ssbo_acc.probed_bytes;
        // The dispatch's bindings are settled: a join from here on would replace their buffers.
        self.ssbo_content_cache.joining = Joining::Held;
        let coalesced = coalesce_overlapping_compute_ssbos_resident(
            ssbo_acc,
            bus,
            Some(&mut self.ssbo_content_cache),
            u64::from(align),
            Some(&self.dirty_surfaces),
            Some(&self.perf),
            Some(compute_sink.last_vk_error_mut()),
        );
        self.ssbo_content_cache.joining = Joining::Allowed;
        let mut fetched_ssbos = match coalesced {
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
                        );
                    } else {
                        resident_rw_meta.push((
                            g.readback_binding,
                            meta.entry_base,
                            meta.content_id,
                            meta.sub_offset,
                            g_dirty_len,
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
        let snapshots: Arc<[ResidentSurfaceSnapshot]> = if need_simg || need_tex {
            self.query_resident_surfaces(&target)?
        } else {
            Arc::from([])
        };
        let (storage_images, image_writebacks, storage_img_ranges) = if need_simg {
            let t_simg = timers_enabled.then(Instant::now);
            let ext_formats = compute_sink.compute_limits().storage_image_extended_formats;
            let mut phys_cache = std::mem::take(&mut self.phys_range_cache);
            let snap_first_phys_simg = (self.cached_mirror_epoch != 0
                && Arc::ptr_eq(&snapshots, &self.cached_snapshots))
            .then_some(&self.cached_snapshot_first_phys);
            let mut promoted_phys: Vec<Arc<[(u64, u64)]>> = Vec::new();
            let mut matcher = |tic: &TicDescriptor,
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
                if layout.slice_ranges.is_empty() {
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
                normalize_phys_ranges(&mut all_phys);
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
                let simg_cand_indices: Option<&[usize]> = if let Some(first_map) =
                    snap_first_phys_simg
                    && let Some(&(fp, _)) = all_phys.first()
                {
                    Some(first_map.get(&fp).map_or(&[][..], Vec::as_slice))
                } else {
                    None
                };
                for snap in candidate_snapshots(&snapshots, simg_cand_indices) {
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
                        && matches!(snap.key.layout, ResidentSurfaceLayout::BlockLinear { .. })
                    {
                        // Block-linear render targets on Tegra pad width to a 64-byte GOB multiple
                        // while TIC descriptors carry the logical unpadded width (`width < snap.key.width`).
                        let tic_row =
                            u64::from(layout.width).saturating_mul(u64::from(snap.key.bpp_bytes));
                        let snap_row =
                            u64::from(snap.key.width).saturating_mul(u64::from(snap.key.bpp_bytes));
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
                    if is_snap_fresh(snap, bus) {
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
                let overlaps_promoted = promoted_phys
                    .iter()
                    .any(|other| ranges_overlap(&key.phys_ranges, other));
                let overlaps_other_dirty = snapshots.iter().any(|s| {
                    s.dirty_on_gpu
                        && s.key != key
                        && ranges_overlap(&key.phys_ranges, &s.key.phys_ranges)
                });
                if overlaps_promoted || overlaps_other_dirty {
                    return Ok(None);
                }
                let exact_fresh = snapshots
                    .iter()
                    .find(|s| s.key == key)
                    .is_some_and(|s| is_snap_fresh(s, bus));
                let mut page_stamps_vec = Vec::new();
                let (need_initial_pixels, region_write_epoch) = if exact_fresh {
                    (false, None)
                } else if writable {
                    // Writable storage images immediately become GPU producers (`dirty_on_gpu = true`)
                    // on this dispatch; skip `arm_ro_gpu_range` so sibling sub-page dirty surfaces
                    // sharing a 4 KiB page (e.g. cubemap mip 2 & mip 3) are not falsely landed!
                    (true, None)
                } else {
                    for &sr in &layout.slice_ranges {
                        if let Ok(Some(stamps)) = bus.arm_ro_gpu_range(sr.gpu_va(), sr.len()) {
                            page_stamps_vec.extend_from_slice(&stamps);
                        }
                    }
                    let rwe = if let [slice] = layout.slice_ranges.as_slice() {
                        bus.region_write_epoch_for_gpu_range(slice.gpu_va(), slice.len())
                    } else {
                        None
                    };
                    (true, rwe)
                };
                let packing_meta = ResidentSurfacePackingMeta::StorageImage {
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
                promoted_phys.push(Arc::clone(&key.phys_ranges));
                Ok(Some(
                    crate::kepler_compute_sink::ResidentStorageMatch::Promote {
                        key,
                        packing_meta,
                        need_initial_pixels,
                        region_write_epoch,
                        page_stamps: Arc::from(page_stamps_vec),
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
            );
            self.phys_range_cache = phys_cache;
            let (storage_images, image_writebacks, storage_img_ranges) = simg_res?;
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
            let snap_first_phys_tex = (self.cached_mirror_epoch != 0
                && Arc::ptr_eq(&snapshots, &self.cached_snapshots))
            .then_some(&self.cached_snapshot_first_phys);
            let mut tex_phys_scratch = std::mem::take(&mut self.scratch_compute_tex_phys);
            tex_phys_scratch.clear();
            let mut tex_matcher = |tic: &TicDescriptor,
                                   slice_ranges: &[viberden_gpu_core::GpuVAddrRange],
                                   width: u32,
                                   height: u32,
                                   depth: u32,
                                   is_3d: bool,
                                   array_layers: u32,
                                   eff_block_height_log2: u8,
                                   eff_block_depth_log2: u8,
                                   vk_format: vk::Format,
                                   aspect: vk::ImageAspectFlags,
                                   has_compare_op: bool,
                                   bus: &mut dyn GpuMemoryBus|
             -> Result<
                Option<(ResidentSurfaceKey, vk::Format, vk::ImageAspectFlags)>,
                GpuExecError,
            > {
                if slice_ranges.is_empty() {
                    return Ok(None);
                }
                tex_phys_scratch.clear();
                for &sr in slice_ranges {
                    match phys_cache_tex.resolve(sr.gpu_va(), sr.len(), bus) {
                        Ok(pr) if !pr.is_empty() => tex_phys_scratch.extend_from_slice(&pr),
                        _ => return Ok(None),
                    }
                }
                if tex_phys_scratch.is_empty() {
                    return Ok(None);
                }
                normalize_phys_ranges(&mut tex_phys_scratch);
                let phys_ranges = &tex_phys_scratch;
                let tex_cand_indices: Option<&[usize]> = if let Some(first_map) =
                    snap_first_phys_tex
                    && let Some(&(fp, _)) = phys_ranges.first()
                {
                    let Some(indices) = first_map.get(&fp) else {
                        return Ok(None);
                    };
                    Some(indices.as_slice())
                } else {
                    None
                };
                for snap in candidate_snapshots(&snapshots, tex_cand_indices) {
                    if snap.key.is_3d != is_3d
                        || snap.key.depth != depth.max(1)
                        || snap.key.array_layers != array_layers
                        || snap.key.height != height
                    {
                        continue;
                    }
                    let width_ok = if snap.key.width == width {
                        true
                    } else if array_layers == 1
                        && width < snap.key.width
                        && tic.header_version == TicHeaderVersion::BlockLinear
                        && matches!(snap.key.layout, ResidentSurfaceLayout::BlockLinear { .. })
                    {
                        let tic_row =
                            u64::from(width).saturating_mul(u64::from(snap.key.bpp_bytes));
                        let snap_row =
                            u64::from(snap.key.width).saturating_mul(u64::from(snap.key.bpp_bytes));
                        tic_row.div_ceil(64) == snap_row.div_ceil(64)
                    } else {
                        false
                    };
                    if !width_ok {
                        continue;
                    }
                    let layout_matches = match (tic.header_version, snap.key.layout) {
                        (
                            TicHeaderVersion::Pitch,
                            ResidentSurfaceLayout::Linear { pitch_bytes },
                        ) => tic.pitch_bytes == pitch_bytes,
                        (
                            TicHeaderVersion::BlockLinear,
                            ResidentSurfaceLayout::BlockLinear {
                                block_height_log2,
                                block_depth_log2,
                            },
                        ) => {
                            eff_block_height_log2 == block_height_log2
                                && eff_block_depth_log2 == block_depth_log2
                        }
                        _ => false,
                    };
                    if !layout_matches {
                        continue;
                    }
                    let phys_ok = snap.key.phys_ranges.as_ref() == phys_ranges.as_slice()
                        || (snap.key.phys_ranges.first().map(|&(s, _)| s)
                            == phys_ranges.first().map(|&(s, _)| s)
                            && crate::resident_surfaces::ranges_cover(
                                &snap.key.phys_ranges,
                                phys_ranges,
                            ));
                    if !phys_ok {
                        continue;
                    }
                    let r32_as_d32_alias = !snap.key.is_depth_stencil
                        && snap.base_format == vk::Format::R32_SFLOAT
                        && vk_format == vk::Format::D32_SFLOAT
                        && !has_compare_op;
                    let stencil_sampling = tic_is_stencil_sampling(tic);
                    if snap.key.is_depth_stencil {
                        if stencil_sampling
                            && !matches!(
                                snap.base_format,
                                vk::Format::D24_UNORM_S8_UINT | vk::Format::D32_SFLOAT_S8_UINT
                            )
                        {
                            continue;
                        }
                        let depth_compatible = aspect == vk::ImageAspectFlags::DEPTH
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
                    } else if !r32_as_d32_alias
                        && !vk_formats_alias_compatible(snap.base_format, vk_format)
                    {
                        continue;
                    }
                    let fresh = snap.dirty_on_gpu
                        || (!snap.page_stamps.is_empty()
                            && (matches!(slice_ranges, [slice]
                                if snap.region_write_epoch.is_some()
                                    && bus.region_write_epoch_for_gpu_range(
                                        slice.gpu_va(),
                                        slice.len(),
                                    ) == snap.region_write_epoch)
                                || slice_ranges.iter().all(|sr| {
                                    bus.validate_gpu_page_epochs_for_range(
                                        sr.gpu_va(),
                                        sr.len(),
                                        &snap.page_stamps,
                                    )
                                })));
                    if !fresh {
                        continue;
                    }
                    let eff_aspect = if snap.key.is_depth_stencil {
                        if stencil_sampling {
                            vk::ImageAspectFlags::STENCIL
                        } else {
                            vk::ImageAspectFlags::DEPTH
                        }
                    } else if r32_as_d32_alias {
                        vk::ImageAspectFlags::COLOR
                    } else {
                        aspect
                    };
                    let eff_vk_format = if snap.key.is_depth_stencil || r32_as_d32_alias {
                        snap.base_format
                    } else {
                        vk_format
                    };
                    return Ok(Some((snap.key.clone(), eff_vk_format, eff_aspect)));
                }
                Ok(None)
            };
            let land_handle_tex = &self.cached_land_handle;
            let tex_cache_for_cp = &mut self.texture_cache;
            let mut scratch_for_cp = std::mem::take(&mut self.scratch_buffers);
            let mut static_pr_scratch = std::mem::take(&mut self.scratch_compute_static_pr);
            static_pr_scratch.clear();
            let mut static_tex_lookup = |tic: &TicDescriptor,
                                         tic_words: [u32; 8],
                                         bus: &mut dyn GpuMemoryBus|
             -> Result<TicDecodedData, GpuExecError> {
                let mut overlaps_dirty = false;
                if land_handle_tex.dirty_surface_count() > 0
                    && let Some(foot) = compute_tic_cache_footprint(tic)
                {
                    static_pr_scratch.clear();
                    if bus
                        .resolve_gpu_physical_ranges(
                            tic.address,
                            ByteLen::new(foot),
                            &mut static_pr_scratch,
                        )
                        .is_ok()
                        && land_handle_tex.overlaps_dirty_phys_ranges(&static_pr_scratch)
                    {
                        overlaps_dirty = true;
                        let landed = land_handle_tex
                            .land_overlapping_phys_ranges(&static_pr_scratch, bus)?;
                        if landed > 0 {
                            land_handle_tex
                                .perf
                                .land_tic_calls
                                .fetch_add(1, Ordering::Relaxed);
                        }
                    }
                }
                tex_cache_for_cp.get_or_decode_with_fast_path(
                    tic,
                    tic_words,
                    bus,
                    &mut scratch_for_cp,
                    overlaps_dirty,
                )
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
                Some(&mut tex_matcher),
                Some(&mut static_tex_lookup),
            );
            drop(tex_matcher);
            drop(static_tex_lookup);
            self.scratch_compute_tex_phys = tex_phys_scratch;
            self.scratch_compute_static_pr = static_pr_scratch;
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
        let (uint_tex_mask, sint_tex_mask, unnormalized_tex_mask, sampled_buffer_tex_mask) =
            if sampled_textures.is_empty() {
                (0, 0, 0, 0)
            } else {
                compute_sampled_tex_type_masks(&sampled_textures)
            };
        let tr = if uint_tex_mask != 0
            || sint_tex_mask != 0
            || unnormalized_tex_mask != 0
            || sampled_buffer_tex_mask != 0
        {
            compute_sink.retranslate_for_resident(
                &snapshot.qmd,
                &code,
                code_hash,
                isa,
                uint_tex_mask,
                sint_tex_mask,
                unnormalized_tex_mask,
                sampled_buffer_tex_mask,
            )?
        } else {
            tr
        };
        let alias_pair = if storage_img_ranges.is_empty() && sampled_tex_ranges.is_empty() {
            find_overlapping_writable_alias_pair_with_scratch(
                &fetched_ssbos.ranges,
                bus,
                &mut self.scratch_alias_resolved_ends,
                &mut self.scratch_alias_spans,
                &mut self.scratch_alias_raw,
            )?
            .map(|(i, j)| {
                (
                    fetched_ssbos.ranges.get(i).copied(),
                    fetched_ssbos.ranges.get(j).copied(),
                )
            })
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
            .map(|(i, j)| (all_ranges.get(i).copied(), all_ranges.get(j).copied()))
        };
        if let Some((a, b)) = alias_pair {
            let detail = if let (Some((range_i, writable_i)), Some((range_j, writable_j))) = (a, b)
            {
                format!(
                    "maxwell3d_ssbo_overlapping_writable_alias: range_a=0x{:x}+0x{:x} (writable={writable_i}) aliases range_b=0x{:x}+0x{:x} (writable={writable_j})",
                    range_i.gpu_va().get(),
                    range_i.len().get(),
                    range_j.gpu_va().get(),
                    range_j.len().get(),
                )
            } else {
                String::from("maxwell3d_ssbo_overlapping_writable_alias")
            };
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
                    uses_bindless_heap: false,
                    ubos: Vec::new(),
                    ssbos: Vec::new(),
                    ssbo_updates: Vec::new(),
                    shared_ssbos: Vec::new(),
                    storage_images: Vec::new(),
                    sampled_textures: Vec::new(),
                    evict_texture_content_ids: Vec::new(),
                    eager_readback_ids: Vec::new(),
                })
            })
        } else {
            Box::new(ResidentComputeReq {
                spirv: Arc::clone(&tr.spirv),
                spirv_hash: tr.spirv_hash,
                grid: snapshot.qmd.cta_raster_dim,
                uses_bindless_heap: false,
                ubos: Vec::new(),
                ssbos: Vec::new(),
                ssbo_updates: Vec::new(),
                shared_ssbos: Vec::new(),
                storage_images: Vec::new(),
                sampled_textures: Vec::new(),
                evict_texture_content_ids: Vec::new(),
                eager_readback_ids: Vec::new(),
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
            let slice = if sb.content_id != 0 {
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
        let mut dirty_rw_targets = std::mem::take(&mut self.scratch_compute_dirty_rw_targets);
        dirty_rw_targets.clear();
        let mut record_rw_target =
            |entry_base: u64, content_id: u64, buf_offset: u64, span_len: u64| {
                if span_len == 0 {
                    return;
                }
                let end = buf_offset.saturating_add(span_len.max(4));
                if let Some(existing) = dirty_rw_targets
                    .iter_mut()
                    .find(|t| t.1 == content_id && buf_offset <= t.3 && end >= t.2)
                {
                    existing.2 = existing.2.min(buf_offset);
                    existing.3 = existing.3.max(end);
                } else {
                    dirty_rw_targets.push((entry_base, content_id, buf_offset, end));
                }
            };
        for &(binding, ref slice, writable) in &req.ssbos {
            if writable
                && let ResidentComputeSsboSlice::Resident {
                    content_id,
                    buf_offset,
                    sub_offset,
                    dirty_len,
                    ..
                } = *slice
                && let Some(&(_, entry_base, _, _, _)) =
                    resident_rw_meta.iter().find(|m| m.0 == binding)
            {
                record_rw_target(
                    entry_base,
                    content_id,
                    buf_offset.saturating_add(sub_offset as u64),
                    dirty_len as u64,
                );
            }
        }
        for g in &fetched_ssbos.shared_groups {
            if g.writable
                && let Some(meta) = g.resident
            {
                if g.dirty_spans.is_empty() {
                    let sub = u64::try_from(meta.sub_offset).unwrap_or(0);
                    let wr_off = meta.buf_offset.saturating_add(sub);
                    let wr_len = (meta.span_len as u64).saturating_sub(sub);
                    record_rw_target(meta.entry_base, meta.content_id, wr_off, wr_len);
                } else {
                    for &(rel_off, span_len) in &g.dirty_spans {
                        let wr_off = meta.buf_offset.saturating_add(rel_off as u64);
                        record_rw_target(meta.entry_base, meta.content_id, wr_off, span_len as u64);
                    }
                }
            }
        }
        let ssbo_updates = self.ssbo_content_cache.take_pending_updates();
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
        let all_simgs_already_dirty = storage_images.iter().all(|img| {
            !img.writable
                || (img.promote.is_none()
                    && img
                        .resident_surface
                        .as_ref()
                        .is_some_and(|k| snapshots.iter().any(|s| s.key == *k && s.dirty_on_gpu)))
        });
        let can_async =
            image_writebacks.is_empty() && !has_inline_wr_ssbo && all_simgs_already_dirty;
        let mut uploaded_cp_textures: Vec<(u64, TexTarget)> = Vec::new();
        for t in &sampled_textures {
            if t.content_id != 0 && !t.is_texel_buffer && !t.pixels.is_empty() {
                uploaded_cp_textures.push((t.content_id, t.target));
            }
        }
        let evict_texture_content_ids = self.texture_cache.take_evictions_for_draw();
        req.eager_readback_ids.clear();
        let eager_history_enabled = self.config.policies.readback_eager_mode()
            == viberden_policy::ReadbackEagerMode::History;
        if eager_history_enabled {
            let cur_rh_gen = self.dirty_ssbos.read_history_gen();
            if self.local_read_history_gen != cur_rh_gen {
                self.local_read_history_gen = self
                    .dirty_ssbos
                    .snapshot_active_read_history(&mut self.local_read_history_bases);
            }
        }
        let t_wb_pre = (can_async && timers_enabled).then(Instant::now);
        let mut newly_dirty_ssbos = std::mem::take(&mut self.scratch_compute_newly_dirty_ssbos);
        newly_dirty_ssbos.clear();
        let mut pre_registered_dirty_ssbos = false;
        if can_async && !dirty_rw_targets.is_empty() {
            pre_registered_dirty_ssbos = true;
            // Register writable resident compute SSBOs in `DirtySsboIndex` and `HostMemory` BEFORE
            // queueing `ResidentComputeAsync` so `VulkanWorker` early-landing on fence retirement
            // always sees the exact `puller_write_seq` stamped in both structures.
            for (entry_base, content_id, raw_off, raw_end) in dirty_rw_targets.drain(..) {
                if let Some(entry_len) = self
                    .ssbo_content_cache
                    .mark_entry_gpu_dirty(entry_base, content_id)
                {
                    let exact_off = raw_off.min(entry_len);
                    let exact_end = raw_end.min(entry_len);
                    if exact_off >= exact_end {
                        continue;
                    }
                    let va_start = entry_base.saturating_add(exact_off);
                    let va_end = entry_base.saturating_add(exact_end);
                    let va_pg_start = (va_start & !0xFFF).max(entry_base);
                    let va_pg_end = (va_end.saturating_add(0xFFF) & !0xFFF)
                        .min(entry_base.saturating_add(entry_len));
                    let off_pg = va_pg_start.saturating_sub(entry_base);
                    let end_pg = va_pg_end.saturating_sub(entry_base);
                    if off_pg >= end_pg {
                        continue;
                    }
                    let is_eager = eager_history_enabled
                        && self.local_read_history_bases.contains(&entry_base);
                    let producer_id = ssbo_producer_id(content_id);
                    let cur_ssbo_gen = self.dirty_ssbos.mutation_gen();
                    if self.local_dirty_ssbo_gen != cur_ssbo_gen {
                        self.local_dirty_ssbo_spans.clear();
                        self.local_eager_submit_ws.clear();
                        self.local_dirty_ssbo_gen = cur_ssbo_gen;
                    }
                    let (page_covered, exact_covered) = self
                        .local_dirty_ssbo_spans
                        .get(&content_id)
                        .map_or((false, false), |(pg_spans, ex_spans)| {
                            (
                                pg_spans.iter().any(|&(s, e)| off_pg >= s && end_pg <= e),
                                ex_spans
                                    .iter()
                                    .any(|&(s, e)| exact_off >= s && exact_end <= e),
                            )
                        });
                    let mut fast_covered = page_covered && exact_covered;
                    if page_covered
                        && !exact_covered
                        && let Some((updated_exact, new_gen)) = self
                            .dirty_ssbos
                            .add_exact_dirty_span(content_id, (exact_off, exact_end))
                    {
                        if self.local_dirty_ssbo_gen == new_gen
                            || self.local_dirty_ssbo_gen.wrapping_add(1) == new_gen
                        {
                            self.local_dirty_ssbo_gen = new_gen;
                            if let Some((_, ex_slot)) =
                                self.local_dirty_ssbo_spans.get_mut(&content_id)
                            {
                                *ex_slot = updated_exact;
                            }
                        } else {
                            self.local_dirty_ssbo_spans.clear();
                            self.local_eager_submit_ws.clear();
                            self.local_dirty_ssbo_gen = new_gen;
                        }
                        fast_covered = true;
                    }
                    if fast_covered {
                        if is_eager {
                            // When no early landing is active and this submit already stamped a
                            // `write_seq` on `content_id` in `DirtySsboIndex`, reuse it lock-free:
                            // `EndSubmitEagerLand` only arms after all dispatches in this submit.
                            if !self.dirty_ssbos.early_landing_active()
                                && let Some(&(cached_sub, cached_ws)) =
                                    self.local_eager_submit_ws.get(&content_id)
                                && cached_sub == self.submit_seq
                            {
                                if let Some(slot) = req
                                    .eager_readback_ids
                                    .iter_mut()
                                    .find(|(cid, _)| *cid == content_id)
                                {
                                    slot.1 = slot.1.max(cached_ws);
                                } else {
                                    req.eager_readback_ids.push((content_id, cached_ws));
                                }
                                continue;
                            }
                            let ws = self.next_work_seq();
                            if let Some(status) = self
                                .dirty_ssbos
                                .set_write_seq_if_early_landing(content_id, ws.get())
                            {
                                match status {
                                    super::dirty_ssbo::EarlyLandWriteSeqStatus::EarlyLandingActive(
                                        existing_phys,
                                    ) => {
                                        bus.advance_gpu_image_producer_work_seq(
                                            producer_id,
                                            &existing_phys,
                                            ws,
                                        )?;
                                    }
                                    super::dirty_ssbo::EarlyLandWriteSeqStatus::Updated => {
                                        self.local_eager_submit_ws
                                            .insert(content_id, (self.submit_seq, ws.get()));
                                    }
                                }
                                if let Some(slot) = req
                                    .eager_readback_ids
                                    .iter_mut()
                                    .find(|(cid, _)| *cid == content_id)
                                {
                                    slot.1 = slot.1.max(ws.get());
                                } else {
                                    req.eager_readback_ids.push((content_id, ws.get()));
                                }
                                continue;
                            }
                        } else {
                            continue;
                        }
                    }
                    let (live_spans, mut live_exact) =
                        self.dirty_ssbos.clone_dirty_and_exact_spans(content_id);
                    let mut missing = subtract_dirty_spans(off_pg, end_pg, &live_spans);
                    if missing.is_empty() {
                        let mut exact_ready = live_exact
                            .iter()
                            .any(|&(s, e)| exact_off >= s && exact_end <= e);
                        if !exact_ready {
                            if let Some((updated_exact, new_gen)) = self
                                .dirty_ssbos
                                .add_exact_dirty_span(content_id, (exact_off, exact_end))
                            {
                                if self.local_dirty_ssbo_gen != new_gen
                                    && self.local_dirty_ssbo_gen.wrapping_add(1) != new_gen
                                {
                                    self.local_dirty_ssbo_spans.clear();
                                    self.local_eager_submit_ws.clear();
                                }
                                self.local_dirty_ssbo_gen = new_gen;
                                live_exact = updated_exact;
                                exact_ready = true;
                            } else {
                                // Concurrently landed between clone and update; re-register cleanly.
                                missing.push((off_pg, end_pg));
                            }
                        }
                        if exact_ready {
                            self.local_dirty_ssbo_spans
                                .insert(content_id, (live_spans, live_exact));
                            if is_eager {
                                let ws = self.next_work_seq();
                                if let Some(status) = self
                                    .dirty_ssbos
                                    .set_write_seq_if_early_landing(content_id, ws.get())
                                {
                                    match status {
                                        super::dirty_ssbo::EarlyLandWriteSeqStatus::EarlyLandingActive(
                                            existing_phys,
                                        ) => {
                                            bus.advance_gpu_image_producer_work_seq(
                                                producer_id,
                                                &existing_phys,
                                                ws,
                                            )?;
                                        }
                                        super::dirty_ssbo::EarlyLandWriteSeqStatus::Updated => {
                                            self.local_eager_submit_ws
                                                .insert(content_id, (self.submit_seq, ws.get()));
                                        }
                                    }
                                    if let Some(slot) = req
                                        .eager_readback_ids
                                        .iter_mut()
                                        .find(|(cid, _)| *cid == content_id)
                                    {
                                        slot.1 = slot.1.max(ws.get());
                                    } else {
                                        req.eager_readback_ids.push((content_id, ws.get()));
                                    }
                                }
                            }
                            continue;
                        }
                    }
                    let ws = self.next_work_seq();
                    let mut add_segments: Vec<(u64, u64, u64)> = Vec::new();
                    let mut arm_phys: Vec<Arc<[(u64, u64)]>> = Vec::new();
                    for &(ms, me) in &missing {
                        let span_len = me.saturating_sub(ms);
                        if span_len == 0 {
                            continue;
                        }
                        if let Ok(pr) = self.phys_range_cache.resolve(
                            GpuVAddr::new(entry_base.saturating_add(ms)),
                            ByteLen::new(span_len),
                            bus,
                        ) && !pr.is_empty()
                        {
                            let mut seg_va_off = ms;
                            for &(pa, seg_len) in pr.iter() {
                                add_segments.push((seg_va_off, pa, seg_len));
                                seg_va_off = seg_va_off.saturating_add(seg_len);
                            }
                            arm_phys.push(pr);
                        }
                    }
                    if !add_segments.is_empty() {
                        // Publish into `DirtySsboIndex` BEFORE arming `HostMemory` `Producer`
                        // protection so any concurrent CPU read faulting on the newly armed page
                        // always observes the exact dirty spans in `DirtySsboIndex`.
                        let (updated_spans, updated_exact, new_gen) =
                            self.dirty_ssbos.insert_dirty_spans(
                                entry_base,
                                content_id,
                                ws.get(),
                                &missing,
                                &[(exact_off, exact_end)],
                                &add_segments,
                            );
                        for pr in &arm_phys {
                            bus.mark_gpu_image_producer_ranges(producer_id, pr, ws)?;
                        }
                        if self.local_dirty_ssbo_gen.wrapping_add(1) == new_gen {
                            self.local_dirty_ssbo_gen = new_gen;
                            self.local_dirty_ssbo_spans
                                .insert(content_id, (updated_spans, updated_exact));
                        } else {
                            self.local_dirty_ssbo_spans.clear();
                            self.local_eager_submit_ws.clear();
                            self.local_dirty_ssbo_gen = new_gen;
                            self.local_dirty_ssbo_spans
                                .insert(content_id, (updated_spans, updated_exact));
                        }
                        if is_eager {
                            self.local_eager_submit_ws
                                .insert(content_id, (self.submit_seq, ws.get()));
                            if let Some(slot) = req
                                .eager_readback_ids
                                .iter_mut()
                                .find(|(cid, _)| *cid == content_id)
                            {
                                slot.1 = slot.1.max(ws.get());
                            } else {
                                req.eager_readback_ids.push((content_id, ws.get()));
                            }
                        }
                    }
                }
            }
        } else if eager_history_enabled {
            for &(entry_base, content_id, _, _) in &dirty_rw_targets {
                if self.local_read_history_bases.contains(&entry_base)
                    && !req.eager_readback_ids.iter().any(|&(c, _)| c == content_id)
                {
                    req.eager_readback_ids.push((content_id, 0));
                }
            }
        }
        if !req.eager_readback_ids.is_empty() && can_async {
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
        req.uses_bindless_heap = tr.resources.bindless_heap_bindings != 0;
        req.ssbo_updates = ssbo_updates;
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
        req.storage_images = storage_images;
        req.sampled_textures = sampled_textures;
        req.evict_texture_content_ids = evict_texture_content_ids;

        let t_wk = timers_enabled.then(Instant::now);
        let out_opt = if can_async {
            // Send the prepared message (carrying drained SSBO updates and texture evictions)
            // before surfacing any prior async worker error so Puller/Worker caches stay in sync.
            self.send_async_worker_msg(WorkerMsg::ResidentComputeAsync { target, req })?;
            for (cid, tgt) in uploaded_cp_textures {
                self.texture_cache.mark_uploaded(cid, tgt);
            }
            self.check_async_error()?;
            None
        } else {
            let (reply_tx, reply_rx) = mpsc::sync_channel(1);
            let send_res = self
                .ensure_worker_flushed()?
                .send(WorkerMsg::ResidentCompute {
                    target,
                    req,
                    reply: reply_tx,
                });
            if send_res.is_err() {
                self.last_vk_error = Some(String::from("vk_worker_disconnected"));
                return Err(GpuExecError::InvalidSurface("vk_worker_disconnected"));
            }
            let out = self.finish_worker_reply(reply_rx.recv())?;
            for (cid, tgt) in uploaded_cp_textures {
                self.texture_cache.mark_uploaded(cid, tgt);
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
                bus.mark_gpu_image_producer_ranges(*img_id, phys, work_seq)?;
            }
        }

        let t_wb = timers_enabled.then(Instant::now);
        let mut wb_ssbo_bytes = 0u64;
        // Mark writable resident compute SSBOs GPU-dirty and arm fastmem producer ownership ONLY
        // on the page-aligned writable subrange `[off_pg..end_pg)` so pure-GPU SSBOs stay in VRAM
        // without false-sharing faults on unrelated buffers in the read-only `[0..off_pg)` prefix.
        if !pre_registered_dirty_ssbos {
            for (entry_base, content_id, raw_off, raw_end) in dirty_rw_targets.drain(..) {
                if let Some(entry_len) = self
                    .ssbo_content_cache
                    .mark_entry_gpu_dirty(entry_base, content_id)
                {
                    let exact_off = raw_off.min(entry_len);
                    let exact_end = raw_end.min(entry_len);
                    if exact_off >= exact_end {
                        continue;
                    }
                    let va_start = entry_base.saturating_add(exact_off);
                    let va_end = entry_base.saturating_add(exact_end);
                    let va_pg_start = (va_start & !0xFFF).max(entry_base);
                    let va_pg_end = (va_end.saturating_add(0xFFF) & !0xFFF)
                        .min(entry_base.saturating_add(entry_len));
                    let off_pg = va_pg_start.saturating_sub(entry_base);
                    let end_pg = va_pg_end.saturating_sub(entry_base);
                    if off_pg >= end_pg {
                        continue;
                    }
                    let producer_id = ssbo_producer_id(content_id);
                    let cur_ssbo_gen = self.dirty_ssbos.mutation_gen();
                    if self.local_dirty_ssbo_gen != cur_ssbo_gen {
                        self.local_dirty_ssbo_spans.clear();
                        self.local_dirty_ssbo_gen = cur_ssbo_gen;
                    }
                    let (page_covered, exact_covered) = self
                        .local_dirty_ssbo_spans
                        .get(&content_id)
                        .map_or((false, false), |(pg_spans, ex_spans)| {
                            (
                                pg_spans.iter().any(|&(s, e)| off_pg >= s && end_pg <= e),
                                ex_spans
                                    .iter()
                                    .any(|&(s, e)| exact_off >= s && exact_end <= e),
                            )
                        });
                    if page_covered && exact_covered {
                        continue;
                    }
                    if page_covered
                        && !exact_covered
                        && let Some((updated_exact, new_gen)) = self
                            .dirty_ssbos
                            .add_exact_dirty_span(content_id, (exact_off, exact_end))
                    {
                        if self.local_dirty_ssbo_gen == new_gen
                            || self.local_dirty_ssbo_gen.wrapping_add(1) == new_gen
                        {
                            self.local_dirty_ssbo_gen = new_gen;
                            if let Some((_, ex_slot)) =
                                self.local_dirty_ssbo_spans.get_mut(&content_id)
                            {
                                *ex_slot = updated_exact;
                            }
                        } else {
                            self.local_dirty_ssbo_spans.clear();
                            self.local_dirty_ssbo_gen = new_gen;
                        }
                        continue;
                    }
                    let (live_spans, mut live_exact) =
                        self.dirty_ssbos.clone_dirty_and_exact_spans(content_id);
                    let mut missing = subtract_dirty_spans(off_pg, end_pg, &live_spans);
                    if missing.is_empty() {
                        let mut exact_ready = live_exact
                            .iter()
                            .any(|&(s, e)| exact_off >= s && exact_end <= e);
                        if !exact_ready {
                            if let Some((updated_exact, new_gen)) = self
                                .dirty_ssbos
                                .add_exact_dirty_span(content_id, (exact_off, exact_end))
                            {
                                if self.local_dirty_ssbo_gen != new_gen
                                    && self.local_dirty_ssbo_gen.wrapping_add(1) != new_gen
                                {
                                    self.local_dirty_ssbo_spans.clear();
                                }
                                self.local_dirty_ssbo_gen = new_gen;
                                live_exact = updated_exact;
                                exact_ready = true;
                            } else {
                                missing.push((off_pg, end_pg));
                            }
                        }
                        if exact_ready {
                            self.local_dirty_ssbo_spans
                                .insert(content_id, (live_spans, live_exact));
                            continue;
                        }
                    }
                    let mut add_segments: Vec<(u64, u64, u64)> = Vec::new();
                    for &(ms, me) in &missing {
                        let span_len = me.saturating_sub(ms);
                        if span_len == 0 {
                            continue;
                        }
                        if let Ok(pr) = self.phys_range_cache.resolve(
                            GpuVAddr::new(entry_base.saturating_add(ms)),
                            ByteLen::new(span_len),
                            bus,
                        ) && !pr.is_empty()
                        {
                            let mut seg_va_off = ms;
                            for &(pa, seg_len) in pr.iter() {
                                add_segments.push((seg_va_off, pa, seg_len));
                                seg_va_off = seg_va_off.saturating_add(seg_len);
                            }
                            newly_dirty_ssbos.push((producer_id, pr));
                        }
                    }
                    if !add_segments.is_empty() {
                        let ws = self.next_work_seq();
                        let (updated_spans, updated_exact, new_gen) =
                            self.dirty_ssbos.insert_dirty_spans(
                                entry_base,
                                content_id,
                                ws.get(),
                                &missing,
                                &[(exact_off, exact_end)],
                                &add_segments,
                            );
                        if self.local_dirty_ssbo_gen.wrapping_add(1) == new_gen {
                            self.local_dirty_ssbo_gen = new_gen;
                            self.local_dirty_ssbo_spans
                                .insert(content_id, (updated_spans, updated_exact));
                        } else {
                            self.local_dirty_ssbo_spans.clear();
                            self.local_dirty_ssbo_gen = new_gen;
                            self.local_dirty_ssbo_spans
                                .insert(content_id, (updated_spans, updated_exact));
                        }
                    }
                }
            }
            if !newly_dirty_ssbos.is_empty() {
                for (producer_id, phys) in &newly_dirty_ssbos {
                    let work_seq = self.next_work_seq();
                    bus.mark_gpu_image_producer_ranges(*producer_id, phys, work_seq)?;
                }
            }
        }
        let mut wb_img_bytes = 0u64;
        let defer_status = if let Some(out) = out_opt {
            for diff in &out.resident_ssbo_diffs {
                for (_, bytes) in &diff.spans {
                    wb_ssbo_bytes = wb_ssbo_bytes.saturating_add(bytes.len() as u64);
                }
                if let Some(&(_, aligned_base, _, _, _)) =
                    resident_rw_meta.iter().find(|m| m.0 == diff.binding)
                {
                    self.ssbo_content_cache.apply_gpu_writeback_spans(
                        aligned_base,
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
        newly_dirty_ssbos.clear();
        resident_rw_meta.clear();
        cbufs.clear();
        self.scratch_compute_cbufs = cbufs;
        self.scratch_compute_ssbo_acc.ranges = fetched_ssbos.ranges;
        self.scratch_compute_ssbo_acc.min_ends = fetched_ssbos.range_min_ends;
        self.scratch_compute_ssbo_acc.writebacks = fetched_ssbos.writebacks;
        self.scratch_compute_ssbo_acc.clear();
        self.scratch_compute_newly_dirty_ssbos = newly_dirty_ssbos;
        self.scratch_compute_dirty_rw_targets = dirty_rw_targets;
        self.scratch_compute_rw_meta = resident_rw_meta;
        compute_sink.record_resident_dispatch_ok(probed_bytes);
        Ok(true)
    }
}
