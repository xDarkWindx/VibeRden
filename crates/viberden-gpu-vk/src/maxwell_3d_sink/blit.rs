//! 2D blits between resident surfaces.

use std::sync::atomic::Ordering;
use std::sync::{Arc, mpsc};
use std::time::Instant;

use ash::vk;
use viberden_gpu_core::maxwell::{
    Fermi2dBlitSink, Fermi2dFilter, Fermi2dSurface, Fermi2dSurfaceLayout, GpuExecError,
    GpuMemoryBus, GpuMemoryReader, Maxwell2dBlitOp, Maxwell3dSurfaceLayout,
};
use viberden_hw_spec::maxwell::MaxwellRtFormat;
use viberden_policy::GpuResidencyMode;
use viberden_types::{ByteLen, GpuVAddr};

use super::VkMaxwell3dSink;
use super::hand_over::NextSurface;
use super::image_stage::ImageStage;
use super::residency::build_fermi2d_resident_key;
use super::ssbo_cache::BindingReach;
use super::texture_watch::watch_before_read;
use super::worker::{ActiveSessionKey, OptimisticSurfaceSync, WorkerMsg, WorkerResidentBlit2dReq};
use super::written_ssbos::WrittenRange;
use crate::fermi_2d_sink::{
    compute_fermi2d_blit_regions, map_fermi2d_format_to_vk, read_fermi2d_surface_layer,
    read_fermi2d_surface_layer_with_gob_swap, write_fermi2d_surface_layer,
};
use crate::maxwell_3d::{ResidentSurfaceSnapshot, TargetFormat, Vk3dPerfAtomics};
use crate::maxwell_3d_state::Maxwell3dSampleCount;
use crate::resident_surfaces::{
    ResidentSurfaceKey, ResidentSurfacePackingMeta, normalize_phys_ranges, ranges_cover,
    ranges_overlap,
};

/// The surfaces of a blit and how it reads between texels.
pub(super) struct SurfaceBlit<'a> {
    pub(super) src: Fermi2dSurface,
    pub(super) dst: Fermi2dSurface,
    pub(super) filter: Fermi2dFilter,
    /// What the 2D engine was asked, for the `verify` mode to do again. `None` for another engine.
    pub(super) exact: Option<&'a Maxwell2dBlitOp>,
}

impl<'a> SurfaceBlit<'a> {
    pub(super) const fn of(op: &'a Maxwell2dBlitOp) -> Self {
        Self {
            src: op.src,
            dst: op.dst,
            filter: op.filter,
            exact: Some(op),
        }
    }
}

/// Returns `(src_va, dst_va, copy_bytes)` when `op` is a forward 1:1 non-overlapping linear-to-
/// linear copy of a single contiguous byte run (e.g. a large linear buffer transfer encoded via
/// Fermi 2D `4096xH` + `Wx1` remainder).
fn linear_2d_buffer_copy_spec(
    src: &Fermi2dSurface,
    dst: &Fermi2dSurface,
    src_offsets: [vk::Offset3D; 2],
    dst_offsets: [vk::Offset3D; 2],
    src_vk_format: vk::Format,
    dst_vk_format: vk::Format,
    bpp: u32,
) -> Option<(GpuVAddr, GpuVAddr, u64)> {
    if src_vk_format != dst_vk_format || bpp == 0 {
        return None;
    }
    if src.depth != 1 || dst.depth != 1 || src.layer != 0 || dst.layer != 0 {
        return None;
    }
    let (
        Fermi2dSurfaceLayout::Linear { pitch: src_pitch },
        Fermi2dSurfaceLayout::Linear { pitch: dst_pitch },
    ) = (src.layout, dst.layout)
    else {
        return None;
    };
    if src_offsets[1].x <= src_offsets[0].x
        || src_offsets[1].y <= src_offsets[0].y
        || dst_offsets[1].x <= dst_offsets[0].x
        || dst_offsets[1].y <= dst_offsets[0].y
    {
        return None;
    }
    let src_x = u64::try_from(src_offsets[0].x).ok()?;
    let src_y = u64::try_from(src_offsets[0].y).ok()?;
    let dst_x = u64::try_from(dst_offsets[0].x).ok()?;
    let dst_y = u64::try_from(dst_offsets[0].y).ok()?;
    let copy_w = u64::try_from(src_offsets[1].x.checked_sub(src_offsets[0].x)?).ok()?;
    let copy_h = u64::try_from(src_offsets[1].y.checked_sub(src_offsets[0].y)?).ok()?;
    let dst_copy_w = u64::try_from(dst_offsets[1].x.checked_sub(dst_offsets[0].x)?).ok()?;
    let dst_copy_h = u64::try_from(dst_offsets[1].y.checked_sub(dst_offsets[0].y)?).ok()?;
    if copy_w != dst_copy_w || copy_h != dst_copy_h {
        return None;
    }
    let row_bytes = copy_w.checked_mul(u64::from(bpp))?;
    let (src_off, dst_off, copy_bytes) = if copy_h == 1 {
        let s_off = src_y
            .checked_mul(u64::from(src_pitch))?
            .checked_add(src_x.checked_mul(u64::from(bpp))?)?;
        let d_off = dst_y
            .checked_mul(u64::from(dst_pitch))?
            .checked_add(dst_x.checked_mul(u64::from(bpp))?)?;
        (s_off, d_off, row_bytes)
    } else {
        if src_x != 0 || dst_x != 0 || row_bytes != u64::from(src_pitch) || src_pitch != dst_pitch {
            return None;
        }
        let s_off = src_y.checked_mul(u64::from(src_pitch))?;
        let d_off = dst_y.checked_mul(u64::from(dst_pitch))?;
        let bytes = copy_h.checked_mul(u64::from(src_pitch))?;
        (s_off, d_off, bytes)
    };
    if copy_bytes == 0 || copy_bytes > viberden_shader::MAX_SSBO_BIND_RANGE {
        return None;
    }
    let src_va = src.address.get().checked_add(src_off)?;
    let dst_va = dst.address.get().checked_add(dst_off)?;
    if src_va < dst_va.saturating_add(copy_bytes) && dst_va < src_va.saturating_add(copy_bytes) {
        return None;
    }
    Some((GpuVAddr::new(src_va), GpuVAddr::new(dst_va), copy_bytes))
}

impl VkMaxwell3dSink {
    /// Executes `op` GPU-to-GPU over [`ResidentSurfaceTable`] when eligible, returning `Ok(true)`,
    /// or `Ok(false)` to fall back to the standalone 2D path.
    pub fn try_resident_blit_2d(
        &mut self,
        op: &Maxwell2dBlitOp,
        bus: &mut dyn GpuMemoryBus,
    ) -> Result<bool, GpuExecError> {
        let t_rblit = self.image.perf.start_timer();
        self.image.step_rdc_capture();
        if !self.can_execute_resident_2d_blit(op) {
            return Ok(false);
        }
        self.data.caches_used_since_sync = true;
        let work_seqs = self.data.alloc_image_work_seqs();
        let Some((src_offsets, dst_offsets)) = compute_fermi2d_blit_regions(op)? else {
            return Ok(true);
        };
        let (src_vk_format, src_bpp) = map_fermi2d_format_to_vk(op.src.format)?;
        let (dst_vk_format, dst_bpp) = map_fermi2d_format_to_vk(op.dst.format)?;
        let (src_key, src_footprint) = build_fermi2d_resident_key(
            &op.src,
            src_vk_format,
            src_bpp,
            &mut self.image.phys_range_cache,
            bus,
        )?;
        let (dst_key, dst_footprint) = build_fermi2d_resident_key(
            &op.dst,
            dst_vk_format,
            dst_bpp,
            &mut self.image.phys_range_cache,
            bus,
        )?;
        let target = ActiveSessionKey::single(
            dst_key.width.max(1),
            dst_key.height.max(1),
            MaxwellRtFormat::A8B8G8R8Unorm,
            None,
            Maxwell3dSampleCount::S1,
        );
        let snapshots = self.image.query_resident_surfaces(&target)?;
        let is_verify_blit = self.image.config.residency_mode == GpuResidencyMode::Verify;
        self.image.perf.record_rblit_shape(|| {
            let fmt_layout = |l: Fermi2dSurfaceLayout| match l {
                Fermi2dSurfaceLayout::Linear { pitch } => format!("lin({pitch})"),
                Fermi2dSurfaceLayout::BlockLinear {
                    block_height_log2,
                    block_depth_log2,
                } => format!("bl({block_height_log2},{block_depth_log2})"),
            };
            format!(
                "{} {}x{}({},{}-{},{}){:?}->{} {}x{}({},{}-{},{}){:?}",
                fmt_layout(op.src.layout),
                op.src.width,
                op.src.height,
                src_offsets[0].x,
                src_offsets[0].y,
                src_offsets[1].x,
                src_offsets[1].y,
                src_vk_format,
                fmt_layout(op.dst.layout),
                op.dst.width,
                op.dst.height,
                dst_offsets[0].x,
                dst_offsets[0].y,
                dst_offsets[1].x,
                dst_offsets[1].y,
                dst_vk_format,
            )
        });
        if !is_verify_blit
            && let Some((src_va, dst_va, copy_bytes)) = linear_2d_buffer_copy_spec(
                &op.src,
                &op.dst,
                src_offsets,
                dst_offsets,
                src_vk_format,
                dst_vk_format,
                src_bpp,
            )
            && self.try_resident_linear_buffer_copy_2d(
                src_va, dst_va, copy_bytes, &snapshots, &target, t_rblit, bus,
            )?
        {
            return Ok(true);
        }
        let res = self.image.try_resident_blit_2d_surfaces(
            &SurfaceBlit::of(op),
            src_offsets,
            dst_offsets,
            src_vk_format,
            src_bpp,
            src_key,
            src_footprint,
            dst_vk_format,
            dst_bpp,
            dst_key,
            dst_footprint,
            target,
            snapshots,
            work_seqs,
            t_rblit,
            bus,
        );
        if res.is_ok() && self.image.last_vk_error.is_none() {
            self.data.last_vk_error = None;
        }
        res
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "linear 2D buffer copy via resident SSBO vkCmdCopyBuffer"
    )]
    #[expect(
        clippy::too_many_lines,
        reason = "one sequence of steps over the same state, in the order that they happen"
    )]
    fn try_resident_linear_buffer_copy_2d(
        &mut self,
        src_va: GpuVAddr,
        dst_va: GpuVAddr,
        copy_bytes: u64,
        snapshots: &crate::maxwell_3d::SurfaceList,
        target: &ActiveSessionKey,
        t_rblit: Option<Instant>,
        bus: &mut dyn GpuMemoryBus,
    ) -> Result<bool, GpuExecError> {
        let src_phys =
            self.image
                .phys_range_cache
                .resolve(src_va, ByteLen::new(copy_bytes), bus)?;
        let dst_phys =
            self.image
                .phys_range_cache
                .resolve(dst_va, ByteLen::new(copy_bytes), bus)?;
        if ranges_overlap(&src_phys, &dst_phys) {
            self.image
                .perf
                .rblit_linear_ssbo_reject_overlap
                .fetch_add(1, Ordering::Relaxed);
            return Ok(false);
        }
        let mut discard_ids: Vec<u64> = Vec::new();
        let mut discard_surface_ids: Vec<u64> = Vec::new();
        {
            let surfaces = self.image.mirror.surfaces(snapshots);
            if surfaces.drawn_on(&src_phys).next().is_some() {
                self.image
                    .perf
                    .rblit_linear_ssbo_reject_surf
                    .fetch_add(1, Ordering::Relaxed);
                return Ok(false);
            }
            for snap in surfaces.on(&dst_phys) {
                if !ranges_cover(&dst_phys, &snap.owned_rows()) {
                    self.image
                        .perf
                        .rblit_linear_ssbo_reject_surf
                        .fetch_add(1, Ordering::Relaxed);
                    return Ok(false);
                }
                if snap.dirty_on_gpu && !discard_ids.contains(&snap.image_id) {
                    discard_ids.push(snap.image_id);
                }
                if !discard_surface_ids.contains(&snap.image_id) {
                    discard_surface_ids.push(snap.image_id);
                }
            }
        }
        if !self.data.device_caps_synced {
            self.sync_device_caps(target)?;
        }
        let align = u64::from(
            self.data
                .translate_config
                .device_caps
                .effective_ssbo_offset_align()
                .max(16),
        );
        let align_mask = align.saturating_sub(1);
        let src_aligned = src_va.get() & !align_mask;
        let src_needed = src_va
            .get()
            .saturating_sub(src_aligned)
            .saturating_add(copy_bytes);
        let dst_aligned = dst_va.get() & !align_mask;
        let dst_needed = dst_va
            .get()
            .saturating_sub(dst_aligned)
            .saturating_add(copy_bytes);
        if src_needed > viberden_shader::MAX_SSBO_BIND_RANGE
            || dst_needed > viberden_shader::MAX_SSBO_BIND_RANGE
        {
            self.image
                .perf
                .rblit_linear_ssbo_reject_probe
                .fetch_add(1, Ordering::Relaxed);
            return Ok(false);
        }
        self.data.ssbo_content_cache.sync_landed_ssbos(bus);
        let src_probed = self.data.ssbo_content_cache.get_or_probe_for_access(
            src_aligned,
            BindingReach::exactly(src_needed),
            align,
            true,
            Some(&self.data.dirty_surfaces),
            Some(&self.data.perf),
            bus,
        );
        let (src_bytes, _) = match src_probed {
            Ok(v) => v,
            Err(GpuExecError::UnmappedGpuVa { .. }) => {
                self.image
                    .perf
                    .rblit_linear_ssbo_reject_probe
                    .fetch_add(1, Ordering::Relaxed);
                return Ok(false);
            }
            Err(err) => return Err(err),
        };
        let src_needed_u = usize::try_from(src_needed).unwrap_or(usize::MAX);
        if src_bytes.content_id == 0 || src_bytes.len() < src_needed_u {
            self.image
                .perf
                .rblit_linear_ssbo_reject_probe
                .fetch_add(1, Ordering::Relaxed);
            return Ok(false);
        }
        let src_entry_base = src_aligned.saturating_sub(src_bytes.offset as u64);
        let src_rel_off = src_va.get().saturating_sub(src_entry_base);
        let src_cid = src_bytes.content_id;

        // Discard 100%-covered surfaces on `dst` BEFORE probing so `arm_ro_gpu_range` never forces
        // a landing of bytes this full copy is about to overwrite completely.
        for img_id in &discard_ids {
            bus.discard_gpu_image_producer(*img_id)?;
            self.image.clear_only_surface_ids.remove(img_id);
        }
        if !discard_surface_ids.is_empty() {
            self.image.cached_mirror_epoch = 0;
        }
        let dst_probed = self.data.ssbo_content_cache.get_or_probe_for_access(
            dst_aligned,
            BindingReach::exactly(dst_needed),
            align,
            true,
            Some(&self.data.dirty_surfaces),
            Some(&self.data.perf),
            bus,
        );
        let (dst_bytes, _) = match dst_probed {
            Ok(v) => v,
            Err(GpuExecError::UnmappedGpuVa { .. }) => {
                self.image
                    .perf
                    .rblit_linear_ssbo_reject_probe
                    .fetch_add(1, Ordering::Relaxed);
                return Ok(false);
            }
            Err(err) => return Err(err),
        };
        let dst_needed_u = usize::try_from(dst_needed).unwrap_or(usize::MAX);
        if dst_bytes.content_id == 0 || dst_bytes.len() < dst_needed_u {
            self.image
                .perf
                .rblit_linear_ssbo_reject_probe
                .fetch_add(1, Ordering::Relaxed);
            return Ok(false);
        }
        let dst_entry_base = dst_aligned.saturating_sub(dst_bytes.offset as u64);
        let dst_rel_off = dst_va.get().saturating_sub(dst_entry_base);
        let dst_cid = dst_bytes.content_id;

        if !self
            .data
            .ssbo_content_cache
            .contains_content_id(src_entry_base, src_cid)
        {
            self.image
                .perf
                .rblit_linear_ssbo_reject_probe
                .fetch_add(1, Ordering::Relaxed);
            return Ok(false);
        }
        if src_cid == dst_cid
            && src_rel_off < dst_rel_off.saturating_add(copy_bytes)
            && dst_rel_off < src_rel_off.saturating_add(copy_bytes)
        {
            self.image
                .perf
                .rblit_linear_ssbo_reject_overlap
                .fetch_add(1, Ordering::Relaxed);
            return Ok(false);
        }
        self.data
            .ssbo_content_cache
            .flush_pending_cpu_overlays_for(src_entry_base, src_cid);
        if dst_cid != src_cid {
            self.data
                .ssbo_content_cache
                .flush_pending_cpu_overlays_for(dst_entry_base, dst_cid);
        }
        let mut early_copies = Vec::new();
        let op_seq = self.data.next_op_seq();
        self.data.register_written_ssbos(
            &[WrittenRange {
                entry_base: dst_entry_base,
                content_id: dst_cid,
                start: dst_rel_off,
                end: dst_rel_off.saturating_add(copy_bytes),
                write_bounded: true,
            }],
            &mut early_copies,
            op_seq,
            bus,
        )?;
        let ssbo_updates = self.data.ssbo_content_cache.take_pending_updates();
        if early_copies
            .iter()
            .any(crate::maxwell_3d::EarlyCopy::has_bytes)
        {
            self.data
                .eager_ssbo_written_in_submit
                .store(true, Ordering::Release);
        }
        self.image.check_async_error()?;
        self.image
            .send_async_worker_msg(WorkerMsg::CopyResidentSsbo(Box::new(
                super::worker::CopyResidentSsboMsg {
                    target: *target,
                    src_content_id: src_cid,
                    src_offset: src_rel_off,
                    dst_content_id: dst_cid,
                    dst_offset: dst_rel_off,
                    len: copy_bytes,
                    ssbo_updates,
                    early_copies,
                    discard_surfaces: discard_surface_ids,
                },
            )))?;
        self.image.resident_2d_blits.fetch_add(1, Ordering::Relaxed);
        self.image.resident_write_seq = self.image.resident_write_seq.wrapping_add(1);
        self.image
            .perf
            .rblit_linear_ssbo_ok
            .fetch_add(1, Ordering::Relaxed);
        if let Some(ref mut heap) = self.image.cached_bindless_heap {
            heap.mark_crop_dirty_for_ranges(&dst_phys);
        }
        Vk3dPerfAtomics::add_ns_opt(&self.image.perf.rblit_ns, t_rblit);
        Ok(true)
    }
}

impl ImageStage {
    #[expect(
        clippy::too_many_arguments,
        clippy::too_many_lines,
        reason = "orchestrates resident 2D blit with alias pre-landing, RO arming, and Verify oracle"
    )]
    pub(super) fn try_resident_blit_2d_surfaces(
        &mut self,
        op: &SurfaceBlit<'_>,
        src_offsets: [vk::Offset3D; 2],
        dst_offsets: [vk::Offset3D; 2],
        mut src_vk_format: vk::Format,
        src_bpp: u32,
        mut src_key: ResidentSurfaceKey,
        src_footprint: u64,
        mut dst_vk_format: vk::Format,
        dst_bpp: u32,
        mut dst_key: ResidentSurfaceKey,
        dst_footprint: u64,
        target: ActiveSessionKey,
        mut snapshots: crate::maxwell_3d::SurfaceList,
        mut work_seqs: super::data_stage::ImageWorkSeqBudget,
        t_rblit: Option<Instant>,
        bus: &mut dyn GpuMemoryBus,
    ) -> Result<bool, GpuExecError> {
        let same_guest_format = src_vk_format == dst_vk_format;
        let is_verify_blit = self.config.residency_mode == GpuResidencyMode::Verify;
        if !self.clear_exact_pending.is_empty() {
            self.verify_clear_exact_surface(op.src.address.get(), op.src.width, op.src.height);
            self.verify_clear_exact_surface(op.dst.address.get(), op.dst.width, op.dst.height);
        }
        if !is_verify_blit && !self.learned_rt_extents.is_empty() {
            let src_max_x = u32::try_from(src_offsets[0].x.max(src_offsets[1].x)).unwrap_or(u32::MAX);
            let src_max_y = u32::try_from(src_offsets[0].y.max(src_offsets[1].y)).unwrap_or(u32::MAX);
            if let Some(&(fp, _)) = src_key.phys_ranges.first()
                && let Some(&(lw, lh)) =
                    self.learned_rt_extents.get(&(fp, src_key.width, src_key.height))
            {
                if src_max_x <= lw && src_max_y <= lh {
                    src_key.width = lw;
                    src_key.height = lh;
                } else {
                    self.mark_learned_rt_unsafe(fp, src_key.width, src_key.height);
                }
            }
            let dst_max_x = u32::try_from(dst_offsets[0].x.max(dst_offsets[1].x)).unwrap_or(u32::MAX);
            let dst_max_y = u32::try_from(dst_offsets[0].y.max(dst_offsets[1].y)).unwrap_or(u32::MAX);
            if let Some(&(fp, _)) = dst_key.phys_ranges.first()
                && let Some(&(lw, lh)) =
                    self.learned_rt_extents.get(&(fp, dst_key.width, dst_key.height))
            {
                if dst_max_x <= lw && dst_max_y <= lh {
                    dst_key.width = lw;
                    dst_key.height = lh;
                } else {
                    self.mark_learned_rt_unsafe(fp, dst_key.width, dst_key.height);
                }
            }
        }
        // From here on only the part of the surfaces that their images show counts.
        let src_surface = shown_by(op.src, &src_key);
        let dst_surface = shown_by(op.dst, &dst_key);
        self.perf.rblit_image_path.fetch_add(1, Ordering::Relaxed);
        let dst_full_overwrite = dst_offsets[0].x == 0
            && dst_offsets[0].y == 0
            && dst_offsets[1].x == i32::try_from(dst_key.width).unwrap_or(-1)
            && dst_offsets[1].y == i32::try_from(dst_key.height).unwrap_or(-1);
        let forward_1to1 = src_offsets[1].x > src_offsets[0].x
            && src_offsets[1].y > src_offsets[0].y
            && dst_offsets[1].x > dst_offsets[0].x
            && dst_offsets[1].y > dst_offsets[0].y
            && src_offsets[1].x.abs_diff(src_offsets[0].x)
                == dst_offsets[1].x.abs_diff(dst_offsets[0].x)
            && src_offsets[1].y.abs_diff(src_offsets[0].y)
                == dst_offsets[1].y.abs_diff(dst_offsets[0].y);
        // Keep Fermi 2D copies/blits of resident `Z32_FLOAT` (`0x0A`, 4 bpp) depth buffers read
        // as `R32_SFLOAT` entirely on GPU:
        // - For 1:1 full-overwrite `R32_SFLOAT -> R32_SFLOAT` where `dst` is not already color,
        //   keep `dst` as `D32_SFLOAT_S8_UINT` via `vkCmdCopyImage` on `DEPTH`.
        // - For 1:1 copies into color `R32_SFLOAT`, copy `DEPTH -> scratch buffer -> COLOR`.
        // - For scaled/partial/format-converting blits, copy `DEPTH -> scratch buffer -> pooled
        //   R32_SFLOAT image` and `vkCmdBlitImage` into `dst`.
        let mut src_is_depth_copy = false;
        let mut dst_is_depth_copy = false;
        let surfaces = self.mirror.surfaces(&snapshots);
        if !is_verify_blit
            && src_vk_format == vk::Format::R32_SFLOAT
            && !ranges_overlap(&src_key.phys_ranges, &dst_key.phys_ranges)
            && let Some(depth_snap) = surfaces.drawn_on(&src_key.rows()).find(|s| {
                !s.is_partial()
                    && s.key.is_depth_stencil
                    && s.key.bpp_bytes == 4
                    && s.key.zeta_guest_format == Some(0x0A)
                    && s.key.width == src_key.width
                    && s.key.height == src_key.height
                    && s.key.layout == src_key.layout
                    && s.key.phys_ranges == src_key.phys_ranges
            })
        {
            let can_keep_dst_depth = dst_full_overwrite
                && forward_1to1
                && dst_vk_format == vk::Format::R32_SFLOAT
                && surfaces
                    .get(&dst_key)
                    .is_none_or(|s| s.key.is_depth_stencil);
            src_key = depth_snap.key.clone();
            src_vk_format = depth_snap.base_format;
            src_is_depth_copy = true;
            if can_keep_dst_depth {
                dst_vk_format = depth_snap.base_format;
                dst_key.is_depth_stencil = true;
                dst_key.canonical_format = depth_snap.key.canonical_format;
                dst_key.zeta_guest_format = Some(0x0A);
                dst_is_depth_copy = true;
            }
        }
        // Keep 1:1 Fermi 2D raw color copies of same-bpp resident surfaces (e.g. `A2B10G10R10`
        // copied via Fermi2D `A8B8G8R8`) entirely on GPU without landing to RAM.
        if !is_verify_blit
            && forward_1to1
            && same_guest_format
            && !src_is_depth_copy
            && !ranges_overlap(&src_key.phys_ranges, &dst_key.phys_ranges)
            && surfaces.get(&src_key).is_none()
            && let Some(src_alias) = surfaces.drawn_on(&src_key.rows()).find(|s| {
                !s.is_partial()
                    && !s.key.is_depth_stencil
                    && s.key.bpp_bytes == src_key.bpp_bytes
                    && s.key.width == src_key.width
                    && s.key.height == src_key.height
                    && s.key.layout == src_key.layout
                    && s.key.phys_ranges == src_key.phys_ranges
            })
        {
            src_key = src_alias.key.clone();
            src_vk_format = src_alias.base_format;
            if dst_full_overwrite {
                let dst_other_fmt = surfaces
                    .get(&dst_key)
                    .is_some_and(|s| s.base_format != src_alias.base_format);
                if !dst_other_fmt {
                    dst_key.canonical_format = src_alias.key.canonical_format;
                    dst_vk_format = src_alias.base_format;
                }
            }
        }
        let distinct_overlap =
            src_key != dst_key && ranges_overlap(&src_key.phys_ranges, &dst_key.phys_ranges);
        let resident_format =
            |key: &ResidentSurfaceKey| surfaces.get(key).map(|surface| surface.base_format);
        let (src_resident, dst_resident) = (resident_format(&src_key), resident_format(&dst_key));
        // A 1:1 copy between sRGB/UNORM aliases stays resident as a raw image copy.
        let format_mismatch = (src_resident.is_some_and(|f| f != src_vk_format)
            || dst_resident.is_some_and(|f| f != dst_vk_format))
            && !(same_guest_format
                && crate::maxwell_3d::resident_blit_is_raw_alias_copy(
                    &src_offsets,
                    &dst_offsets,
                    [(src_vk_format, src_resident), (dst_vk_format, dst_resident)],
                ));
        if distinct_overlap || format_mismatch {
            let mut overlap_phys = Vec::with_capacity(
                src_key
                    .phys_ranges
                    .len()
                    .saturating_add(dst_key.phys_ranges.len()),
            );
            overlap_phys.extend_from_slice(&src_key.phys_ranges);
            overlap_phys.extend_from_slice(&dst_key.phys_ranges);
            normalize_phys_ranges(&mut overlap_phys);
            let landed = self
                .cached_land_handle
                .land_overlapping_phys_ranges(&overlap_phys, bus)?;
            if landed > 0 {
                self.perf.land_rblit_calls.fetch_add(1, Ordering::Relaxed);
            }
            return Ok(false);
        }
        let src_packing = ResidentSurfacePackingMeta::Fermi2d {
            surface: src_surface,
            bpp_bytes: src_bpp,
        };
        let dst_packing = ResidentSurfacePackingMeta::Fermi2d {
            surface: dst_surface,
            bpp_bytes: dst_bpp,
        };
        let target_keys = [
            NextSurface {
                key: &src_key,
                full_overwrite: false,
                image: (!src_is_depth_copy)
                    .then_some((TargetFormat::Color(src_vk_format), &src_packing)),
            },
            NextSurface {
                key: &dst_key,
                full_overwrite: dst_full_overwrite && !is_verify_blit,
                image: (!dst_is_depth_copy)
                    .then_some((TargetFormat::Color(dst_vk_format), &dst_packing)),
            },
        ];
        let superseded_image_ids = self
            .pre_land_for_resident_keys(&target_keys, &mut snapshots, &target, &mut work_seqs, bus)?
            .superseded;

        let src_snap = self.mirror.surfaces(&snapshots).get(&src_key);
        let src_hit = src_snap.is_some_and(|s| {
            s.dirty_on_gpu
                || (!s.page_stamps.is_empty()
                    && ((s.region_write_epoch.is_some()
                        && bus.region_write_epoch_for_gpu_range(
                            op.src.address,
                            ByteLen::new(src_footprint),
                        ) == s.region_write_epoch)
                        || bus.validate_gpu_page_epochs_for_range(
                            op.src.address,
                            ByteLen::new(src_footprint),
                            &s.page_stamps,
                        )))
        });
        let (mut src_region_write_epoch, mut src_page_stamps) = (None, super::worker::empty_page_stamps());
        let initial_src = if src_hit {
            self.resident_rt_hits.fetch_add(1, Ordering::Relaxed);
            None
        } else {
            self.resident_rt_misses.fetch_add(1, Ordering::Relaxed);
            (src_region_write_epoch, src_page_stamps) =
                watch_before_read(&[(op.src.address, ByteLen::new(src_footprint))], bus);
            Some(read_fermi2d_surface_layer_with_gob_swap(
                &src_surface,
                src_bpp,
                self.config.turing_gob_swap,
                bus,
            )?)
        };

        let dst_snap = self.mirror.surfaces(&snapshots).get(&dst_key);
        let dst_hit = dst_snap.is_some_and(|s| {
            s.dirty_on_gpu
                || (!s.page_stamps.is_empty()
                    && ((s.region_write_epoch.is_some()
                        && bus.region_write_epoch_for_gpu_range(
                            op.dst.address,
                            ByteLen::new(dst_footprint),
                        ) == s.region_write_epoch)
                        || bus.validate_gpu_page_epochs_for_range(
                            op.dst.address,
                            ByteLen::new(dst_footprint),
                            &s.page_stamps,
                        )))
        });
        let (mut dst_region_write_epoch, mut dst_page_stamps) = (None, super::worker::empty_page_stamps());
        let initial_dst = if dst_hit {
            self.resident_rt_hits.fetch_add(1, Ordering::Relaxed);
            None
        } else {
            self.resident_rt_misses.fetch_add(1, Ordering::Relaxed);
            if dst_full_overwrite && !is_verify_blit {
                // Full overwrite discards any previous content and immediately marks `dst` as a
                // GPU producer on the worker; skip `arm_ro_gpu_range` so overlapping dirty
                // surfaces covered by this blit are not needlessly landed to RAM.
                None
            } else {
                (dst_region_write_epoch, dst_page_stamps) =
                    watch_before_read(&[(op.dst.address, ByteLen::new(dst_footprint))], bus);
                Some(read_fermi2d_surface_layer_with_gob_swap(
                    &dst_surface,
                    dst_bpp,
                    self.config.turing_gob_swap,
                    bus,
                )?)
            }
        };

        let filter = match op.filter {
            Fermi2dFilter::Point => vk::Filter::NEAREST,
            Fermi2dFilter::Bilinear => vk::Filter::LINEAR,
        };
        let is_verify = self.config.residency_mode == GpuResidencyMode::Verify;
        let verify_pre = if is_verify {
            let s_px = match initial_src {
                Some(ref px) => px.clone(),
                None => self
                    .readback_resident_surface_for_verify(&src_key)?
                    .map_or_else(Vec::new, |(c, _)| c),
            };
            let d_px = match initial_dst {
                Some(ref px) => px.clone(),
                None => self
                    .readback_resident_surface_for_verify(&dst_key)?
                    .map_or_else(Vec::new, |(c, _)| c),
            };
            Some((s_px, d_px))
        } else {
            None
        };

        let src_phys = Arc::clone(&src_key.phys_ranges);
        let dst_phys = Arc::clone(&dst_key.phys_ranges);
        let dst_rows = dst_key.rows();
        let dst_key_verify = dst_key.clone();
        let fermi2d_to_z32_meta = |surf: &Fermi2dSurface,
                                   footprint: u64|
         -> Result<ResidentSurfacePackingMeta, GpuExecError> {
            let layout = match surf.layout {
                Fermi2dSurfaceLayout::Linear { .. } => Maxwell3dSurfaceLayout::Linear,
                Fermi2dSurfaceLayout::BlockLinear {
                    block_height_log2,
                    block_depth_log2,
                } => Maxwell3dSurfaceLayout::BlockLinear {
                    block_height_log2,
                    block_depth_log2,
                },
            };
            let range =
                viberden_gpu_core::GpuVAddrRange::new(surf.address, ByteLen::new(footprint.max(1)))
                    .map_err(|_| GpuExecError::InvalidSurface("fermi2d_surface_range_overflow"))?;
            Ok(ResidentSurfacePackingMeta::DepthStencil {
                zeta: viberden_gpu_core::Maxwell3dZetaTarget {
                    address: surf.address,
                    width: surf.width,
                    height: surf.height,
                    depth: 1,
                    layer_stride: 0,
                    is_volume: false,
                    format: 0x0A,
                    layout,
                    enabled: true,
                    range,
                },
                layer_phys_ranges: Vec::new(),
            })
        };
        let src_packing_meta = if src_is_depth_copy {
            fermi2d_to_z32_meta(&src_surface, src_footprint)?
        } else {
            src_packing
        };
        let dst_packing_meta = if dst_is_depth_copy {
            fermi2d_to_z32_meta(&dst_surface, dst_footprint)?
        } else {
            dst_packing
        };
        let mut req = Box::new(WorkerResidentBlit2dReq {
            target,
            src_key,
            src_vk_format,
            initial_src,
            src_packing_meta,
            src_region_write_epoch,
            src_page_stamps,
            dst_key,
            dst_vk_format,
            same_guest_format,
            initial_dst,
            dst_packing_meta,
            dst_region_write_epoch,
            dst_page_stamps,
            src_offsets,
            dst_offsets,
            filter,
            force_flush: is_verify,
            pre_assigned_src_image_id: None,
            pre_assigned_dst_image_id: None,
        });
        let dst_already_dirty = dst_snap.is_some_and(|s| s.dirty_on_gpu);
        let src_already_present = src_snap.is_some();
        if !self.partial_clean_watches.is_empty() {
            self.partial_clean_watches.remove(&req.dst_key);
        }
        self.mark_written_again([&req.dst_key], &snapshots, &mut work_seqs, bus)?;
        if !is_verify && dst_already_dirty && src_already_present && superseded_image_ids.is_empty()
        {
            if let Some(snap) = dst_snap {
                self.clear_only_surface_ids.remove(&snap.image_id);
            }
            self.check_async_error()?;
            self.send_async_worker_msg(WorkerMsg::ResidentBlit2dAsync {
                req,
                optimistic_sync: None,
            })?;
            self.resident_2d_blits.fetch_add(1, Ordering::Relaxed);
            self.resident_write_seq = self.resident_write_seq.wrapping_add(1);
            if let Some(ref mut heap) = self.cached_bindless_heap {
                heap.mark_crop_dirty_for_ranges(&dst_phys);
            }
            Vk3dPerfAtomics::add_ns_opt(&self.perf.rblit_ns, t_rblit);
            return Ok(true);
        }
        let self_overlap = ranges_overlap(&src_phys, &dst_phys);
        if !is_verify
            && !self_overlap
            && self.device_caps_synced
            && self.worker.is_some()
            && self.cached_mirror_epoch != 0
            && self.mirror.surfaces(&snapshots).are_current()
            && snapshots.len()
                < crate::resident_surfaces::RESIDENT_SURFACE_MAX_ENTRIES.saturating_sub(64)
        {
            self.check_async_error()?;
            let mut removed_ids = superseded_image_ids.clone();
            let mut added_snaps: Vec<ResidentSurfaceSnapshot> = Vec::with_capacity(2);
            let mut pre_mark_ranges: Vec<(u64, u64)> = Vec::new();
            let mut added_unknown_storage = false;

            let src_existing = self.mirror.surfaces(&snapshots).get(&req.src_key);
            let src_img_id = if let Some(s) = src_existing {
                if req.initial_src.is_some()
                    || req.src_region_write_epoch.is_some()
                    || !req.src_page_stamps.is_empty()
                {
                    let mut next = s.clone();
                    if req.initial_src.is_some() {
                        next.region_write_epoch = None;
                        next.page_stamps = super::worker::empty_page_stamps();
                    }
                    if req.src_region_write_epoch.is_some() || !req.src_page_stamps.is_empty() {
                        next.region_write_epoch = req.src_region_write_epoch;
                        next.page_stamps = Arc::clone(&req.src_page_stamps);
                    }
                    added_snaps.push(next);
                }
                s.image_id
            } else {
                removed_ids.extend(self.mirror.surfaces(&snapshots).replaced_by(&req.src_key));
                let new_id = self.alloc_image_id();
                req.pre_assigned_src_image_id = Some(new_id);
                let supports_storage = if src_is_depth_copy {
                    false
                } else if let Some(sup) = self.lookup_color_supports_storage(req.src_vk_format) {
                    sup
                } else {
                    added_unknown_storage = true;
                    false
                };
                let footprint_bytes = usize::try_from(
                    u64::from(req.src_key.width)
                        .saturating_mul(u64::from(req.src_key.height))
                        .saturating_mul(u64::from(req.src_key.bpp_bytes)),
                )
                .unwrap_or(usize::MAX);
                added_snaps.push(ResidentSurfaceSnapshot {
                    handle: None,
                    key: req.src_key.clone(),
                    owned_rows: None,
                    image_id: new_id,
                    base_format: req.src_vk_format,
                    supports_storage,
                    dirty_on_gpu: false,
                    region_write_epoch: req.src_region_write_epoch,
                    page_stamps: Arc::clone(&req.src_page_stamps),
                    footprint_bytes,
                    last_used_seq: 0,
                });
                new_id
            };

            let dst_existing = self.mirror.surfaces(&snapshots).get(&req.dst_key);
            let (dst_img_id, mut dst_snap_next) = if let Some(s) = dst_existing {
                let mut next = s.clone();
                if req.initial_dst.is_some() {
                    next.region_write_epoch = None;
                    next.page_stamps = super::worker::empty_page_stamps();
                }
                if req.dst_region_write_epoch.is_some() || !req.dst_page_stamps.is_empty() {
                    next.region_write_epoch = req.dst_region_write_epoch;
                    next.page_stamps = Arc::clone(&req.dst_page_stamps);
                }
                (s.image_id, next)
            } else {
                removed_ids.extend(self.mirror.surfaces(&snapshots).replaced_by(&req.dst_key));
                let new_id = self.alloc_image_id();
                req.pre_assigned_dst_image_id = Some(new_id);
                let supports_storage = if dst_is_depth_copy {
                    false
                } else if let Some(sup) = self.lookup_color_supports_storage(req.dst_vk_format) {
                    sup
                } else {
                    added_unknown_storage = true;
                    false
                };
                let footprint_bytes = usize::try_from(
                    u64::from(req.dst_key.width)
                        .saturating_mul(u64::from(req.dst_key.height))
                        .saturating_mul(u64::from(req.dst_key.bpp_bytes)),
                )
                .unwrap_or(usize::MAX);
                (
                    new_id,
                    ResidentSurfaceSnapshot {
                        handle: None,
                        key: req.dst_key.clone(),
                        owned_rows: None,
                        image_id: new_id,
                        base_format: req.dst_vk_format,
                        supports_storage,
                        dirty_on_gpu: false,
                        region_write_epoch: req.dst_region_write_epoch,
                        page_stamps: Arc::clone(&req.dst_page_stamps),
                        footprint_bytes,
                        last_used_seq: 0,
                    },
                )
            };
            let dst_newly_dirty = !dst_snap_next.dirty_on_gpu;
            if dst_newly_dirty {
                pre_mark_ranges.extend_from_slice(&dst_rows);
            }
            dst_snap_next.dirty_on_gpu = true;
            added_snaps.push(dst_snap_next);

            let pre_seq = self.next_pre_mark_seq();
            if !pre_mark_ranges.is_empty() {
                self.dirty_surfaces
                    .pre_mark(pre_seq, Arc::from(pre_mark_ranges));
            }
            if dst_newly_dirty
                && let Err(err) = work_seqs
                    .next()
                    .and_then(|work_seq| self.mark_written(dst_img_id, &dst_rows, work_seq, bus))
            {
                self.dirty_surfaces.cancel_pre_mark(pre_seq);
                self.cached_mirror_epoch = 0;
                return Err(err);
            }
            self.clear_only_surface_ids.remove(&dst_img_id);
            for old_id in &superseded_image_ids {
                if *old_id != dst_img_id && *old_id != src_img_id {
                    let _ = bus.discard_gpu_image_producer(*old_id);
                }
            }
            let (expected_surface_count, expected_dirty_count) = self
                .apply_optimistic_surface_updates(added_snaps, &removed_ids, added_unknown_storage);
            if let Err(err) = self.send_async_worker_msg(WorkerMsg::ResidentBlit2dAsync {
                req,
                optimistic_sync: Some(Box::new(OptimisticSurfaceSync {
                    pre_mark_seq: pre_seq,
                    expected_surface_count,
                    expected_dirty_count,
                })),
            }) {
                self.dirty_surfaces.cancel_pre_mark(pre_seq);
                self.cached_mirror_epoch = 0;
                return Err(err);
            }
            self.resident_2d_blits.fetch_add(1, Ordering::Relaxed);
            self.resident_write_seq = self.resident_write_seq.wrapping_add(1);
            if let Some(ref mut heap) = self.cached_bindless_heap {
                heap.mark_crop_dirty_for_ranges(&dst_phys);
            }
            Vk3dPerfAtomics::add_ns_opt(&self.perf.rblit_ns, t_rblit);
            return Ok(true);
        }
        if !superseded_image_ids.is_empty() {
            self.cached_mirror_epoch = 0;
        }
        let (reply_tx, reply_rx) = mpsc::sync_channel(1);
        let send_res = self
            .ensure_worker_flushed()?
            .send(WorkerMsg::ResidentBlit2d {
                req,
                reply: reply_tx,
            });
        if send_res.is_err() {
            self.last_vk_error = Some(String::from("vk_worker_disconnected"));
            return Err(GpuExecError::InvalidSurface("vk_worker_disconnected"));
        }
        let t_rblit_w = self.perf.start_timer();
        let Some((dst_img_id, _dst_gen, newly_dirty, _dirty_count)) =
            self.finish_worker_reply(reply_rx.recv())?
        else {
            Vk3dPerfAtomics::add_ns_opt(&self.perf.worker_wait_ns, t_rblit_w);
            let mut overlap_phys =
                Vec::with_capacity(src_phys.len().saturating_add(dst_phys.len()));
            overlap_phys.extend_from_slice(&src_phys);
            overlap_phys.extend_from_slice(&dst_phys);
            normalize_phys_ranges(&mut overlap_phys);
            let landed = self
                .cached_land_handle
                .land_overlapping_phys_ranges(&overlap_phys, bus)?;
            if landed > 0 {
                self.perf.land_rblit_calls.fetch_add(1, Ordering::Relaxed);
            }
            return Ok(false);
        };
        self.resident_2d_blits.fetch_add(1, Ordering::Relaxed);
        self.resident_write_seq = self.resident_write_seq.wrapping_add(1);
        if let Some(ref mut heap) = self.cached_bindless_heap {
            heap.mark_crop_dirty_for_ranges(&dst_phys);
        }
        Vk3dPerfAtomics::add_ns_opt(&self.perf.worker_wait_ns, t_rblit_w);
        Vk3dPerfAtomics::add_ns_opt(&self.perf.rblit_ns, t_rblit);
        if newly_dirty {
            let work_seq = work_seqs.next()?;
            self.mark_written(dst_img_id, &dst_rows, work_seq, bus)?;
        }
        self.clear_only_surface_ids.remove(&dst_img_id);
        for old_id in superseded_image_ids {
            if old_id != dst_img_id {
                bus.discard_gpu_image_producer(old_id)?;
            }
        }

        if let Some((pre_src, pre_dst)) = verify_pre {
            // Compare resident GPU blit result against exact standalone Fermi 2D GPU blit.
            struct VerifyBlitBus {
                spans: Vec<(u64, Vec<u8>)>,
            }
            impl GpuMemoryReader for VerifyBlitBus {
                fn read_gpu(
                    &mut self,
                    gpu_va: GpuVAddr,
                    dst: &mut [u8],
                ) -> Result<(), GpuExecError> {
                    let dst_start = gpu_va.get();
                    dst.fill(0);
                    for (span_start, span_bytes) in &self.spans {
                        let span_end = span_start
                            .saturating_add(u64::try_from(span_bytes.len()).unwrap_or(u64::MAX));
                        let dst_end =
                            dst_start.saturating_add(u64::try_from(dst.len()).unwrap_or(u64::MAX));
                        let ov_start = dst_start.max(*span_start);
                        let ov_end = dst_end.min(span_end);
                        if ov_start < ov_end {
                            let src_off =
                                usize::try_from(ov_start.saturating_sub(*span_start)).unwrap_or(0);
                            let dst_off =
                                usize::try_from(ov_start.saturating_sub(dst_start)).unwrap_or(0);
                            let len = usize::try_from(ov_end.saturating_sub(ov_start)).unwrap_or(0);
                            if let (Some(dst_slice), Some(src_slice)) = (
                                dst.get_mut(dst_off..dst_off.saturating_add(len)),
                                span_bytes.get(src_off..src_off.saturating_add(len)),
                            ) {
                                dst_slice.copy_from_slice(src_slice);
                            }
                        }
                    }
                    Ok(())
                }
            }
            impl GpuMemoryBus for VerifyBlitBus {
                fn write_gpu(&mut self, gpu_va: GpuVAddr, src: &[u8]) -> Result<(), GpuExecError> {
                    let start = gpu_va.get();
                    if let Some((_, existing)) = self
                        .spans
                        .iter_mut()
                        .find(|(s, b)| *s == start && b.len() == src.len())
                    {
                        existing.copy_from_slice(src);
                    } else {
                        self.spans.push((start, src.to_vec()));
                    }
                    Ok(())
                }
                fn increment_syncpoint(&mut self, _id: u32) -> Result<(), GpuExecError> {
                    Ok(())
                }
                fn gpu_ticks(&self) -> u64 {
                    0
                }
            }
            let mut vbus = VerifyBlitBus { spans: Vec::new() };
            write_fermi2d_surface_layer(&op.src, src_bpp, &pre_src, &mut vbus)?;
            write_fermi2d_surface_layer(&op.dst, dst_bpp, &pre_dst, &mut vbus)?;
            let validation = self.config.validation;
            let exact_sink = self.verify_blit_sink.get_or_insert_with(|| {
                Box::new(crate::fermi_2d_sink::VkFermi2dSink::new(
                    crate::fermi_2d_sink::VkFermi2dSinkConfig {
                        validation,
                        ..crate::fermi_2d_sink::VkFermi2dSinkConfig::default()
                    },
                ))
            });
            if op
                .exact
                .is_some_and(|op| exact_sink.blit_2d(op, &mut vbus).is_ok())
            {
                let exact_dst = read_fermi2d_surface_layer(&op.dst, dst_bpp, &mut vbus)?;
                if let Some((res_dst, _)) =
                    self.readback_resident_surface_for_verify(&dst_key_verify)?
                    && exact_dst != res_dst
                {
                    self.rt_verify_mismatches.fetch_add(1, Ordering::Relaxed);
                }
            } else {
                self.rt_verify_skipped.fetch_add(1, Ordering::Relaxed);
            }
        }
        Ok(true)
    }
}

/// The part of `surface` that the image of `key` shows. An image leaves out the columns that only
/// pad the surface, and its rows would go to the wrong places with the width of the whole.
const fn shown_by(mut surface: Fermi2dSurface, key: &ResidentSurfaceKey) -> Fermi2dSurface {
    surface.width = key.width;
    surface.height = key.height;
    surface
}

#[cfg(test)]
mod tests {
    use super::*;

    fn linear_surface(address: u64, width: u32, height: u32, pitch: u32) -> Fermi2dSurface {
        Fermi2dSurface {
            address: GpuVAddr::new(address),
            width,
            height,
            depth: 1,
            layer: 0,
            format: 0xD5,
            layout: Fermi2dSurfaceLayout::Linear { pitch },
        }
    }

    fn offsets(x0: i32, y0: i32, x1: i32, y1: i32) -> [vk::Offset3D; 2] {
        [
            vk::Offset3D { x: x0, y: y0, z: 0 },
            vk::Offset3D { x: x1, y: y1, z: 1 },
        ]
    }

    #[test]
    fn linear_2d_buffer_copy_spec_accepts_packed_and_single_row_and_rejects_invalid() {
        let fmt = vk::Format::R8G8B8A8_UNORM;
        // 4096x113 packed linear 4 bpp -> 1,851,392 bytes.
        let src_packed = linear_surface(0x100_0000, 4096, 113, 16384);
        let dst_packed = linear_surface(0x200_0000, 4096, 113, 16384);
        assert_eq!(
            linear_2d_buffer_copy_spec(
                &src_packed,
                &dst_packed,
                offsets(0, 0, 4096, 113),
                offsets(0, 0, 4096, 113),
                fmt,
                fmt,
                4,
            ),
            Some((
                GpuVAddr::new(0x100_0000),
                GpuVAddr::new(0x200_0000),
                4096 * 113 * 4,
            ))
        );

        // 2048x1 single-row linear with non-zero x/y offsets and unequal pitches.
        let src_row = linear_surface(0x100_0000, 2048, 4, 8192);
        let dst_row = linear_surface(0x200_0000, 2048, 4, 16384);
        assert_eq!(
            linear_2d_buffer_copy_spec(
                &src_row,
                &dst_row,
                offsets(16, 2, 1040, 3),
                offsets(8, 1, 1032, 2),
                fmt,
                fmt,
                4,
            ),
            Some((
                GpuVAddr::new(0x100_0000 + 2 * 8192 + 16 * 4),
                GpuVAddr::new(0x200_0000 + 16384 + 8 * 4),
                1024 * 4,
            ))
        );

        // Reject strided multi-row.
        assert!(
            linear_2d_buffer_copy_spec(
                &linear_surface(0x100_0000, 128, 4, 1024),
                &linear_surface(0x200_0000, 128, 4, 1024),
                offsets(0, 0, 128, 4),
                offsets(0, 0, 128, 4),
                fmt,
                fmt,
                4,
            )
            .is_none()
        );
        // Reject multi-row with non-zero src_x.
        assert!(
            linear_2d_buffer_copy_spec(
                &src_packed,
                &dst_packed,
                offsets(1, 0, 4096, 2),
                offsets(1, 0, 4096, 2),
                fmt,
                fmt,
                4,
            )
            .is_none()
        );
        // Reject BlockLinear.
        let mut bl = linear_surface(0x100_0000, 64, 64, 256);
        bl.layout = Fermi2dSurfaceLayout::BlockLinear {
            block_height_log2: 4,
            block_depth_log2: 0,
        };
        assert!(
            linear_2d_buffer_copy_spec(
                &bl,
                &linear_surface(0x200_0000, 64, 64, 256),
                offsets(0, 0, 64, 64),
                offsets(0, 0, 64, 64),
                fmt,
                fmt,
                4,
            )
            .is_none()
        );
        // Reject scaled/flipped.
        assert!(
            linear_2d_buffer_copy_spec(
                &src_packed,
                &dst_packed,
                offsets(0, 0, 2048, 113),
                offsets(0, 0, 4096, 113),
                fmt,
                fmt,
                4,
            )
            .is_none()
        );
        assert!(
            linear_2d_buffer_copy_spec(
                &src_packed,
                &dst_packed,
                offsets(4096, 0, 0, 1),
                offsets(0, 0, 4096, 1),
                fmt,
                fmt,
                4,
            )
            .is_none()
        );
        // Reject format mismatch.
        assert!(
            linear_2d_buffer_copy_spec(
                &src_packed,
                &dst_packed,
                offsets(0, 0, 4096, 113),
                offsets(0, 0, 4096, 113),
                fmt,
                vk::Format::R8G8B8A8_SRGB,
                4,
            )
            .is_none()
        );
        // Reject VA overlap.
        assert!(
            linear_2d_buffer_copy_spec(
                &linear_surface(0x100_0000, 1024, 2, 4096),
                &linear_surface(0x100_1000, 1024, 2, 4096),
                offsets(0, 0, 1024, 2),
                offsets(0, 0, 1024, 2),
                fmt,
                fmt,
                4,
            )
            .is_none()
        );
    }

    #[test]
    fn ssbo_cache_contains_content_id_checks_base_and_id() {
        struct FlatBus([u8; 4096]);
        impl GpuMemoryReader for FlatBus {
            fn read_gpu(&mut self, gpu_va: GpuVAddr, dst: &mut [u8]) -> Result<(), GpuExecError> {
                let Some(rel) = gpu_va.get().checked_sub(0x1000) else {
                    return Err(GpuExecError::UnmappedGpuVa {
                        gpu_va,
                        len: ByteLen::new(dst.len() as u64),
                    });
                };
                let off = usize::try_from(rel).unwrap_or(usize::MAX);
                let Some(src) = self.0.get(off..off.saturating_add(dst.len())) else {
                    return Err(GpuExecError::UnmappedGpuVa {
                        gpu_va,
                        len: ByteLen::new(dst.len() as u64),
                    });
                };
                dst.copy_from_slice(src);
                Ok(())
            }
        }
        impl GpuMemoryBus for FlatBus {
            fn write_gpu(&mut self, _gpu_va: GpuVAddr, _src: &[u8]) -> Result<(), GpuExecError> {
                Ok(())
            }
            fn increment_syncpoint(&mut self, _id: u32) -> Result<(), GpuExecError> {
                Ok(())
            }
            fn gpu_ticks(&self) -> u64 {
                0
            }
            fn gmmu_mapping_generation(&self) -> Option<u64> {
                Some(1)
            }
            fn host_mapping_epoch(&self) -> Option<u64> {
                Some(1)
            }
            fn global_write_epoch(&self) -> Option<u64> {
                Some(1)
            }
            fn arm_ro_gpu_range(
                &mut self,
                _gpu_va: GpuVAddr,
                _len: ByteLen,
            ) -> Result<
                Option<Vec<(viberden_types::PageIndex, viberden_types::ContentEpoch)>>,
                GpuExecError,
            > {
                Ok(Some(vec![(
                    viberden_types::PageIndex::new(1),
                    viberden_types::ContentEpoch::new(1),
                )]))
            }
        }
        let mut cache = super::super::ssbo_cache::SsboContentCache::default();
        assert!(!cache.contains_content_id(0x1000, 42));
        let mut bus = FlatBus([1u8; 4096]);
        let (bytes, _) = cache
            .get_or_probe_for_access(
                0x1000,
                BindingReach::exactly(64),
                16,
                true,
                None,
                None,
                &mut bus,
            )
            .unwrap();
        assert_ne!(bytes.content_id, 0);
        let entry_base = 0x1000_u64.saturating_sub(bytes.offset as u64);
        assert!(cache.contains_content_id(entry_base, bytes.content_id));
        assert!(!cache.contains_content_id(entry_base, bytes.content_id.wrapping_add(1)));
        assert!(!cache.contains_content_id(entry_base.saturating_add(0x1000), bytes.content_id));
    }

    /// Memory of a single surface at address zero.
    struct SurfaceBus(Vec<u8>);

    impl viberden_gpu_core::maxwell::GpuMemoryReader for SurfaceBus {
        fn read_gpu(&mut self, at: GpuVAddr, dst: &mut [u8]) -> Result<(), GpuExecError> {
            let at = usize::try_from(at.get()).unwrap();
            dst.copy_from_slice(&self.0[at..at + dst.len()]);
            Ok(())
        }
    }

    impl GpuMemoryBus for SurfaceBus {
        fn write_gpu(&mut self, _at: GpuVAddr, _src: &[u8]) -> Result<(), GpuExecError> {
            Ok(())
        }
        fn increment_syncpoint(&mut self, _id: u32) -> Result<(), GpuExecError> {
            Ok(())
        }
        fn gpu_ticks(&self) -> u64 {
            0
        }
    }

    #[test]
    fn an_image_without_the_padding_of_its_surface_keeps_every_row_in_place() {
        // Both widths fill two GOBs of 64 bytes, so the bytes of the surface lie the same.
        let (padded, shown, height) = (20_u32, 17_u32, 16_u32);
        let surface = Fermi2dSurface {
            layout: Fermi2dSurfaceLayout::BlockLinear {
                block_height_log2: 0,
                block_depth_log2: 0,
            },
            ..linear_surface(0, padded, height, 0)
        };
        let key = ResidentSurfaceKey {
            phys_ranges: Arc::from([(0, 2048)]),
            width: shown,
            height,
            depth: 1,
            is_3d: false,
            array_layers: 1,
            bpp_bytes: 4,
            layout: crate::resident_surfaces::ResidentSurfaceLayout::BlockLinear {
                block_height_log2: 0,
                block_depth_log2: 0,
            },
            sample_count: crate::maxwell_3d_state::Maxwell3dSampleCount::S1,
            is_depth_stencil: false,
            canonical_format: vk::Format::R8G8B8A8_UNORM,
            zeta_guest_format: None,
        };
        let mut bus = SurfaceBus((0..=250).cycle().take(2048).collect());
        let mut read = |surface: &Fermi2dSurface| {
            read_fermi2d_surface_layer_with_gob_swap(surface, 4, false, &mut bus).unwrap()
        };
        let whole = read(&surface);
        let of_image = read(&shown_by(surface, &key));
        for y in 0..height as usize {
            let (wide, narrow) = (padded as usize * 4, shown as usize * 4);
            assert_eq!(of_image[y * narrow..][..narrow], whole[y * wide..][..narrow], "row {y}");
        }
        assert_eq!(of_image.len(), (shown * height * 4) as usize);

        let back = crate::maxwell_3d::DirtySurfaceReadback {
            packing_meta: ResidentSurfacePackingMeta::Fermi2d {
                surface: shown_by(surface, &key),
                bpp_bytes: 4,
            },
            key,
            owned_rows: None,
            image_id: 1,
            producer_gen: 1,
            color_or_depth_bytes: of_image,
            stencil_bytes: None,
            origin: crate::resident_surfaces::SurfaceOrigin::Blit2d,
        };
        let packed = super::super::surface_io::pack_dirty_surface_for_guest(&back, false).unwrap();
        let mut bus = SurfaceBus(packed.into_owned());
        let again = read_fermi2d_surface_layer_with_gob_swap(
            &shown_by(surface, &back.key),
            4,
            false,
            &mut bus,
        );
        assert_eq!(again.unwrap(), back.color_or_depth_bytes);
    }
}
