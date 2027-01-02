//! Render target and depth clears.

use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, mpsc};

static CLEAR_DIAG_SSBO_DROP_NS: AtomicU64 = AtomicU64::new(0);
static CLEAR_DIAG_SSBO_LAND_NS: AtomicU64 = AtomicU64::new(0);
static CLEAR_DIAG_PLAND_NS: AtomicU64 = AtomicU64::new(0);
static CLEAR_DIAG_MARK_NS: AtomicU64 = AtomicU64::new(0);
static CLEAR_DIAG_SYNC_NS: AtomicU64 = AtomicU64::new(0);
static CLEAR_DIAG_ALREADY_DIRTY: AtomicU64 = AtomicU64::new(0);
static CLEAR_DIAG_OPT_ASYNC: AtomicU64 = AtomicU64::new(0);
static CLEAR_DIAG_SYNC_RT: AtomicU64 = AtomicU64::new(0);

/// Returns `[ssbo_drop_ns, ssbo_land_ns, pland_ns, mark_ns, sync_ns, already_dirty, opt_async, sync_rt]`.
#[must_use]
pub fn global_clear_diag() -> [u64; 8] {
    [
        CLEAR_DIAG_SSBO_DROP_NS.load(Ordering::Relaxed),
        CLEAR_DIAG_SSBO_LAND_NS.load(Ordering::Relaxed),
        CLEAR_DIAG_PLAND_NS.load(Ordering::Relaxed),
        CLEAR_DIAG_MARK_NS.load(Ordering::Relaxed),
        CLEAR_DIAG_SYNC_NS.load(Ordering::Relaxed),
        CLEAR_DIAG_ALREADY_DIRTY.load(Ordering::Relaxed),
        CLEAR_DIAG_OPT_ASYNC.load(Ordering::Relaxed),
        CLEAR_DIAG_SYNC_RT.load(Ordering::Relaxed),
    ]
}

use viberden_gpu_core::maxwell::{
    BlockLinearRuns, GpuExecError, GpuMemoryBus, Maxwell3dClearSnapshot, Maxwell3dRenderTarget,
    Maxwell3dSurfaceLayout,
};
use viberden_hw_spec::maxwell::{MaxwellRtFormat, RenderTargetNumericClass};
use viberden_policy::GpuResidencyMode;
use viberden_types::{ByteLen, GpuVAddr};

use super::VkMaxwell3dSink;
use super::image_stage::ImageStage;
use super::residency::{TargetSurface, build_rt_resident_key, build_zeta_resident_key};
use super::ssbo_cache::BindingReach;
use super::state::{validate_zeta_capabilities, validate_zeta_matches};
use super::surface_io::{
    decode_supported_zeta_format, is_full_target_rect, map_zeta_host_depth,
    merge_masked_color_rect, prepare_zeta_clear_raw_slice, read_rt_pixels_from_bus_gob_swap,
    read_rt_pixels_slice_from_bus_gob_swap, read_zeta_raw_with_swizzled_gob_swap,
    resolve_clear_rect, rt_pixel_width_and_format, supports_partial_clear_format,
    unpack_zeta_depth_stencil, validate_zeta_surface, write_rt_readback_slice_gob_swap,
    write_zeta_raw_slice_gob_swap,
};
use super::target_layers::DrawnLayers;
use super::texture_watch::watch_before_read;
use super::worker::{
    ActiveSessionKey, OptimisticSurfaceSync, WorkerMsg, WorkerResidentClearColorReq,
    WorkerResidentClearZetaReq,
};
use super::written_ssbos::WrittenRange;
use crate::maxwell_3d::{
    Maxwell3dClearColor, ResidentSurfaceSnapshot, SurfaceList, Vk3dPerfAtomics, map_rt_format_to_vk,
};
use crate::maxwell_3d_state::Maxwell3dSampleCount;
use crate::resident_surfaces::{ResidentSurfaceKey, ranges_cover, ranges_overlap};

/// Reason a 4-bpp linear clear cannot be packed into a 32-bit `vkCmdFillBuffer` word.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum LinearClearPackReject {
    Format,
    Value,
}

#[inline]
#[expect(clippy::float_cmp, reason = "only the exact value has an exact byte")]
fn exact_unorm_byte(v: f32) -> Option<u8> {
    if v == 0.0 {
        Some(0x00)
    } else if v == 1.0 {
        Some(0xFF)
    } else {
        None
    }
}

/// Packs a 4-bpp linear clear value into a 32-bit `vkCmdFillBuffer` word when exact.
#[expect(clippy::float_cmp, reason = "only the exact value has an exact byte")]
pub(super) fn pack_linear_4bpp_clear_word(
    fmt: MaxwellRtFormat,
    cmd: &Maxwell3dClearSnapshot,
) -> Result<u32, LinearClearPackReject> {
    match fmt {
        MaxwellRtFormat::R32Uint | MaxwellRtFormat::R32Sint => cmd
            .clear_color_bits
            .first()
            .copied()
            .ok_or(LinearClearPackReject::Value),
        MaxwellRtFormat::R32Float => cmd
            .clear_color
            .first()
            .copied()
            .map(f32::to_bits)
            .ok_or(LinearClearPackReject::Value),
        MaxwellRtFormat::A8B8G8R8Unorm | MaxwellRtFormat::A8B8G8R8Srgb => {
            let [r, g, b, a] = cmd.clear_color;
            let (Some(rb), Some(gb), Some(bb), Some(ab)) = (
                exact_unorm_byte(r),
                exact_unorm_byte(g),
                exact_unorm_byte(b),
                exact_unorm_byte(a),
            ) else {
                return Err(LinearClearPackReject::Value);
            };
            Ok(u32::from_le_bytes([rb, gb, bb, ab]))
        }
        MaxwellRtFormat::A8R8G8B8Unorm | MaxwellRtFormat::A8R8G8B8Srgb => {
            // `map_rt_format_to_vk` maps `A8R8G8B8*` to `VK_FORMAT_B8G8R8A8_*`.
            let [r, g, b, a] = cmd.clear_color;
            let (Some(rb), Some(gb), Some(bb), Some(ab)) = (
                exact_unorm_byte(r),
                exact_unorm_byte(g),
                exact_unorm_byte(b),
                exact_unorm_byte(a),
            ) else {
                return Err(LinearClearPackReject::Value);
            };
            Ok(u32::from_le_bytes([bb, gb, rb, ab]))
        }
        MaxwellRtFormat::X8B8G8R8Unorm
        | MaxwellRtFormat::X8B8G8R8Srgb
        | MaxwellRtFormat::X8R8G8B8Unorm
        | MaxwellRtFormat::X8R8G8B8Srgb => {
            if cmd.clear_color == [0.0; 4] {
                Ok(0)
            } else {
                Err(LinearClearPackReject::Value)
            }
        }
        MaxwellRtFormat::A8B8G8R8Uint => {
            let [r, g, b, a] = cmd.clear_color_bits;
            let (Ok(rb), Ok(gb), Ok(bb), Ok(ab)) = (
                u8::try_from(r),
                u8::try_from(g),
                u8::try_from(b),
                u8::try_from(a),
            ) else {
                return Err(LinearClearPackReject::Value);
            };
            Ok(u32::from_le_bytes([rb, gb, bb, ab]))
        }
        MaxwellRtFormat::A8B8G8R8Sint => {
            let [r, g, b, a] = cmd.clear_color_bits.map(u32::cast_signed);
            let (Ok(rb), Ok(gb), Ok(bb), Ok(ab)) = (
                i8::try_from(r),
                i8::try_from(g),
                i8::try_from(b),
                i8::try_from(a),
            ) else {
                return Err(LinearClearPackReject::Value);
            };
            Ok(u32::from_le_bytes([
                rb.cast_unsigned(),
                gb.cast_unsigned(),
                bb.cast_unsigned(),
                ab.cast_unsigned(),
            ]))
        }
        _ => Err(LinearClearPackReject::Format),
    }
}

/// Returns `true` only for contiguous linear 4-bpp clears whose address range already overlaps
/// an existing window in `SsboContentCache` (pure usage criterion; avoids creating new 16 MiB
/// speculative SSBO windows for ordinary render targets).
pub(super) fn is_linear_buffer_clear_candidate(
    rt: &Maxwell3dRenderTarget,
    pixel_width: u32,
    overlaps_ssbo_cache: bool,
) -> bool {
    rt.layout == Maxwell3dSurfaceLayout::Linear
        && u64::from(rt.width) == u64::from(pixel_width).saturating_mul(4)
        && overlaps_ssbo_cache
}

/// A clear only touches the aspects the bound depth buffer has (`Vibeden`
/// `vk_rasterizer.cpp` `RasterizerVulkan::Clear`).
pub(super) fn clear_without_missing_aspects(
    cmd: &Maxwell3dClearSnapshot,
) -> Result<Maxwell3dClearSnapshot, GpuExecError> {
    let mut cmd = cmd.clone();
    if (cmd.clear_z || cmd.clear_s)
        && let Some(zeta) = cmd.zeta
    {
        let format = decode_supported_zeta_format(zeta.format)?;
        cmd.clear_z &= format.has_depth();
        cmd.clear_s &= format.has_stencil();
    }
    Ok(cmd)
}

pub(super) const fn clear_color_mask(cmd: &Maxwell3dClearSnapshot) -> u8 {
    let mut mask = 0u8;
    if cmd.clear_r {
        mask = mask.wrapping_add(1);
    }
    if cmd.clear_g {
        mask = mask.wrapping_add(2);
    }
    if cmd.clear_b {
        mask = mask.wrapping_add(4);
    }
    if cmd.clear_a {
        mask = mask.wrapping_add(8);
    }
    mask
}

impl VkMaxwell3dSink {
    pub(super) fn resident_clear(
        &mut self,
        cmd: &Maxwell3dClearSnapshot,
        work_seqs: super::data_stage::ImageWorkSeqBudget,
        bus: &mut dyn GpuMemoryBus,
    ) -> Result<(), GpuExecError> {
        let t_rclear = self.image.perf.start_timer();
        let req_mask = clear_color_mask(cmd);
        let any_color = req_mask != 0;
        let any_ds = cmd.clear_z || cmd.clear_s;
        if !any_color && !any_ds {
            return Ok(());
        }
        let (rt_opt, pixel_width, height, format_opt) = if any_color {
            let rt = cmd
                .rt
                .ok_or(GpuExecError::InvalidSurface("maxwell3d_clear_missing_rt"))?;
            let (pw, raw_fmt) = rt_pixel_width_and_format(&rt)?;
            let fmt = raw_fmt.effective_with_framebuffer_srgb(cmd.framebuffer_srgb);
            if any_ds {
                validate_zeta_matches(
                    cmd.zeta,
                    pw,
                    rt.height,
                    Some(rt.range),
                    cmd.clear_z,
                    cmd.clear_s,
                    bus,
                )?;
            }
            (Some(rt), pw, rt.height, Some(fmt))
        } else {
            let zeta = cmd
                .zeta
                .ok_or(GpuExecError::InvalidSurface("maxwell3d_missing_zeta"))?;
            validate_zeta_capabilities(zeta.format, cmd.clear_z, cmd.clear_s)?;
            (None, zeta.width, zeta.height, None)
        };
        if cmd.clear_z && !(0.0..=1.0).contains(&cmd.clear_depth) {
            return Err(GpuExecError::InvalidSurface(
                "maxwell3d_invalid_clear_depth",
            ));
        }
        let Some(rect) = resolve_clear_rect(
            cmd.scissor,
            cmd.window_origin,
            cmd.surface_clip,
            pixel_width,
            height,
        ) else {
            return Ok(());
        };
        let is_full_rect = is_full_target_rect(rect, pixel_width, height);

        let session_fmt = format_opt.unwrap_or(MaxwellRtFormat::A8B8G8R8Unorm);
        let depth_fmt = cmd
            .zeta
            .map(|z| decode_supported_zeta_format(z.format).and_then(map_zeta_host_depth))
            .transpose()?;
        let target = ActiveSessionKey::single(
            pixel_width,
            height,
            session_fmt,
            depth_fmt,
            Maxwell3dSampleCount::S1,
        );
        let mut snapshots = self.image.query_resident_surfaces(&target)?;

        let pre_color_key = if let (Some(rt), Some(fmt)) = (rt_opt, format_opt) {
            let physical_mask = fmt.physical_channel_mask();
            let effective_mask = req_mask & physical_mask;
            if effective_mask != 0 {
                if effective_mask != physical_mask {
                    if self.data.linear_clear_fill_enabled
                        && rt.layout == Maxwell3dSurfaceLayout::Linear
                    {
                        self.image
                            .perf
                            .linear_clear_reject_partial_ds
                            .fetch_add(1, Ordering::Relaxed);
                    }
                    return self.image.exact_clear(cmd, bus);
                }
                let surface = build_rt_resident_key(
                    &rt,
                    fmt,
                    DrawnLayers::First,
                    &mut self.image.phys_range_cache,
                    bus,
                )?;
                if any_ds || !is_full_rect {
                    if self.data.linear_clear_fill_enabled
                        && rt.layout == Maxwell3dSurfaceLayout::Linear
                    {
                        self.image
                            .perf
                            .linear_clear_reject_partial_ds
                            .fetch_add(1, Ordering::Relaxed);
                    }
                } else if self.try_clear_linear_as_ssbo(
                    &rt,
                    pixel_width,
                    fmt,
                    cmd,
                    &surface.key,
                    &mut snapshots,
                    &target,
                    bus,
                )? {
                    Vk3dPerfAtomics::add_ns_opt(&self.image.perf.clear_ns, t_rclear);
                    return Ok(());
                }
                Some(surface)
            } else {
                None
            }
        } else {
            None
        };
        let res = self.image.resident_clear_surfaces(
            cmd,
            rt_opt,
            format_opt,
            pre_color_key,
            any_ds,
            rect,
            is_full_rect,
            target,
            snapshots,
            work_seqs,
            t_rclear,
            bus,
        );
        if res.is_ok() && self.image.last_vk_error.is_none() {
            self.data.last_vk_error = None;
        }
        res
    }

    #[expect(
        clippy::too_many_arguments,
        clippy::too_many_lines,
        reason = "checks linear buffer clear eligibility against resident surfaces and routes to SSBO fill"
    )]
    fn try_clear_linear_as_ssbo(
        &mut self,
        rt: &Maxwell3dRenderTarget,
        pixel_width: u32,
        fmt: MaxwellRtFormat,
        cmd: &Maxwell3dClearSnapshot,
        color_key: &ResidentSurfaceKey,
        snapshots: &mut SurfaceList,
        target: &ActiveSessionKey,
        bus: &mut dyn GpuMemoryBus,
    ) -> Result<bool, GpuExecError> {
        if !self.data.linear_clear_fill_enabled || rt.layout != Maxwell3dSurfaceLayout::Linear {
            return Ok(false);
        }
        let va = rt.address.get();
        let footprint = u64::from(rt.width).saturating_mul(u64::from(rt.height));
        if u64::from(rt.width) != u64::from(pixel_width).saturating_mul(4)
            || !(4..=viberden_shader::MAX_SSBO_BIND_RANGE).contains(&footprint)
            || (footprint & 3) != 0
            || (va & 3) != 0
        {
            self.image
                .perf
                .linear_clear_reject_size
                .fetch_add(1, Ordering::Relaxed);
            return Ok(false);
        }
        let fill_word = match pack_linear_4bpp_clear_word(fmt, cmd) {
            Ok(word) => word,
            Err(LinearClearPackReject::Format) => {
                self.image
                    .perf
                    .linear_clear_reject_fmt
                    .fetch_add(1, Ordering::Relaxed);
                return Ok(false);
            }
            Err(LinearClearPackReject::Value) => {
                self.image
                    .perf
                    .linear_clear_reject_val
                    .fetch_add(1, Ordering::Relaxed);
                return Ok(false);
            }
        };
        let overlaps_ssbo = self.data.ssbo_content_cache.overlaps_any_va(va, footprint);
        if !is_linear_buffer_clear_candidate(rt, pixel_width, overlaps_ssbo) {
            self.image
                .perf
                .linear_clear_reject_no_ssbo
                .fetch_add(1, Ordering::Relaxed);
            return Ok(false);
        }
        if let Some(existing) = self.image.mirror.surfaces(snapshots).get(color_key)
            && !self
                .image
                .clear_only_surface_ids
                .contains(&existing.image_id)
        {
            self.image
                .perf
                .linear_clear_reject_exists_drawn
                .fetch_add(1, Ordering::Relaxed);
            return Ok(false);
        }
        if !self.data.device_caps_synced {
            self.sync_device_caps(target)?;
        }
        let phys_ranges =
            self.image
                .phys_range_cache
                .resolve(rt.address, ByteLen::new(footprint), bus)?;
        let mut partial_phys: Vec<(u64, u64)> = Vec::new();
        for snap in self.image.mirror.surfaces(snapshots).drawn_on(&phys_ranges) {
            let rows = snap.owned_rows();
            if !ranges_cover(&phys_ranges, &rows) {
                partial_phys.extend_from_slice(&rows);
            }
        }
        if !partial_phys.is_empty() {
            let landed = self
                .image
                .cached_land_handle
                .land_overlapping_phys_ranges(&partial_phys, bus)?;
            if landed > 0 {
                *snapshots = self.image.query_resident_surfaces(target)?;
                if let Some(existing) = self.image.mirror.surfaces(snapshots).get(color_key)
                    && !self
                        .image
                        .clear_only_surface_ids
                        .contains(&existing.image_id)
                {
                    self.image
                        .perf
                        .linear_clear_reject_exists_drawn
                        .fetch_add(1, Ordering::Relaxed);
                    return Ok(false);
                }
            }
        }
        let align = u64::from(
            self.data
                .translate_config
                .device_caps
                .effective_ssbo_offset_align()
                .max(4),
        );
        let align_mask = align.saturating_sub(1);
        let aligned_base = va & !align_mask;
        let sub_off = va & align_mask;
        let needed = sub_off.saturating_add(footprint);
        if needed > viberden_shader::MAX_SSBO_BIND_RANGE {
            self.image
                .perf
                .linear_clear_reject_size
                .fetch_add(1, Ordering::Relaxed);
            return Ok(false);
        }
        // Discard 100%-covered dirty surfaces (and any clear-only surface at `color_key`) BEFORE
        // `get_or_probe_for_access` so `arm_ro_gpu_range` never triggers a `watch` landing on bytes
        // that this full-rect fill is about to overwrite completely.
        let mut discard_ids: Vec<u64> = Vec::new();
        for snap in self.image.mirror.surfaces(snapshots).drawn_on(&phys_ranges) {
            if ranges_cover(&phys_ranges, &snap.owned_rows())
                && !discard_ids.contains(&snap.image_id)
            {
                discard_ids.push(snap.image_id);
            }
        }
        if let Some(existing) = self.image.mirror.surfaces(snapshots).get(color_key)
            && self
                .image
                .clear_only_surface_ids
                .contains(&existing.image_id)
            && !discard_ids.contains(&existing.image_id)
        {
            discard_ids.push(existing.image_id);
        }
        for img_id in &discard_ids {
            bus.discard_gpu_image_producer(*img_id)?;
            self.image.clear_only_surface_ids.remove(img_id);
        }
        if !discard_ids.is_empty() {
            self.image.cached_mirror_epoch = 0;
        }
        self.data.ssbo_content_cache.sync_landed_ssbos(bus);
        let probed = self.data.ssbo_content_cache.get_or_probe_for_access(
            aligned_base,
            BindingReach::exactly(needed),
            align,
            true,
            Some(&self.data.dirty_surfaces),
            Some(&self.data.perf),
            bus,
        );
        let (bytes, _) = match probed {
            Ok(v) => v,
            Err(GpuExecError::UnmappedGpuVa { .. }) => {
                self.image
                    .perf
                    .linear_clear_reject_probe
                    .fetch_add(1, Ordering::Relaxed);
                return Ok(false);
            }
            Err(err) => return Err(err),
        };
        let needed_usize = usize::try_from(needed).unwrap_or(usize::MAX);
        if bytes.content_id == 0 || bytes.len() < needed_usize {
            self.image
                .perf
                .linear_clear_reject_probe
                .fetch_add(1, Ordering::Relaxed);
            return Ok(false);
        }
        let entry_base = aligned_base.saturating_sub(bytes.offset as u64);
        let rel_off = va.saturating_sub(entry_base);
        if (rel_off & 3) != 0 {
            self.image
                .perf
                .linear_clear_reject_probe
                .fetch_add(1, Ordering::Relaxed);
            return Ok(false);
        }
        let content_id = bytes.content_id;
        // Flush any pending CPU overlays on this window BEFORE recording `vkCmdFillBuffer` so
        // earlier CPU writes outside the filled range stay intact and overlapping ones lose.
        self.data
            .ssbo_content_cache
            .flush_pending_cpu_overlays_for(entry_base, content_id);
        let mut early_copies = Vec::new();
        let op_seq = self.data.next_op_seq();
        self.data.register_written_ssbos(
            &[WrittenRange {
                entry_base,
                content_id,
                start: rel_off,
                end: rel_off.saturating_add(footprint),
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
            .send_async_worker_msg(WorkerMsg::FillResidentSsbo(Box::new(
                super::worker::FillResidentSsboMsg {
                    target: *target,
                    content_id,
                    offset: rel_off,
                    len: footprint,
                    data: fill_word,
                    ssbo_updates,
                    early_copies,
                    discard_surfaces: discard_ids,
                    optimistic_sync: None,
                },
            )))?;
        self.image.resident_write_seq = self.image.resident_write_seq.wrapping_add(1);
        if self.image.ssbo_filled_ranges.len() >= 64 {
            self.image.ssbo_filled_ranges.clear();
        }
        self.image
            .ssbo_filled_ranges
            .extend_from_slice(&phys_ranges);
        self.image
            .perf
            .linear_clear_fill_ok
            .fetch_add(1, Ordering::Relaxed);
        if let Some(ref mut heap) = self.image.cached_bindless_heap {
            heap.mark_crop_dirty_for_ranges(&phys_ranges);
        }
        Ok(true)
    }
}

impl ImageStage {
    /// Writes buffers that leave the GPU to guest memory, where nobody owes them from then on.
    fn commit_landed_ssbos(
        &self,
        landed: super::handles::LandedSsbos,
        bus: &mut dyn GpuMemoryBus,
    ) -> Result<(), GpuExecError> {
        let batch_cb = self
            .cached_land_handle
            .has_early_ssbo_lander
            .load(Ordering::Acquire)
            .then(|| {
                self.cached_land_handle
                    .early_ssbo_lander
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner)
                    .clone()
            })
            .flatten();
        if let Some(cb) = batch_cb {
            if !landed.entries.is_empty() {
                let items: Vec<super::handles::EarlySsboLandItem<'_>> = landed
                    .entries
                    .iter()
                    .map(|entry| super::handles::EarlySsboLandItem {
                        producer_id: entry.producer_id,
                        phys_segments: entry.phys_segments.as_ref(),
                        spans: super::handles::EarlySsboLandSpans::Owned(entry.spans.as_slice()),
                        max_work_seq: u64::MAX,
                        keep_producer: entry.keep_producer,
                        rearm_ro: false,
                    })
                    .collect();
                // `commit_ssbo_producer_landing_batch` legitimately returns `false` when an
                // async early-land already cleared/superseded that producer's extent.
                let _ = cb(&items)?;
            }
            landed.commit::<GpuExecError>(|_| Ok(()))?;
        } else {
            landed.commit(|entry| {
                let mut paddr_writes: Vec<(u64, &[u8])> = Vec::with_capacity(entry.spans.len());
                for (span_off, data) in &entry.spans {
                    if data.is_empty() {
                        continue;
                    }
                    let mut cur_off = *span_off as u64;
                    let mut rem: &[u8] = data.as_slice();
                    for &(seg_start, seg_paddr, seg_len) in entry.phys_segments.iter() {
                        let seg_end = seg_start.saturating_add(seg_len);
                        if cur_off >= seg_start && cur_off < seg_end && !rem.is_empty() {
                            let in_seg = cur_off.saturating_sub(seg_start);
                            let avail = usize::try_from(seg_len.saturating_sub(in_seg))
                                .unwrap_or(usize::MAX);
                            let (head, tail) = rem.split_at(avail.min(rem.len()));
                            if !head.is_empty() {
                                paddr_writes.push((seg_paddr.saturating_add(in_seg), head));
                                cur_off = cur_off.saturating_add(head.len() as u64);
                                rem = tail;
                            }
                        }
                        if rem.is_empty() {
                            break;
                        }
                    }
                }
                let _ = bus.land_gpu_image_producer_ranges(
                    entry.producer_id,
                    &paddr_writes,
                    !entry.keep_producer,
                )?;
                Ok::<(), GpuExecError>(())
            })?;
        }
        Ok(())
    }

    #[expect(
        clippy::too_many_arguments,
        clippy::too_many_lines,
        reason = "resident clear path handles color RT and/or ZETA with optional Verify oracle check"
    )]
    pub(super) fn resident_clear_surfaces(
        &mut self,
        cmd: &Maxwell3dClearSnapshot,
        mut rt_opt: Option<Maxwell3dRenderTarget>,
        format_opt: Option<MaxwellRtFormat>,
        mut pre_color_key: Option<TargetSurface>,
        any_ds: bool,
        rect: crate::maxwell_3d::Maxwell3dScissor,
        mut is_full_rect: bool,
        mut target: ActiveSessionKey,
        mut snapshots: SurfaceList,
        mut work_seqs: super::data_stage::ImageWorkSeqBudget,
        t_rclear: Option<std::time::Instant>,
        bus: &mut dyn GpuMemoryBus,
    ) -> Result<(), GpuExecError> {
        let clear_depth = cmd.clear_z.then_some(cmd.clear_depth);
        let clear_stencil = cmd.clear_s.then_some(cmd.clear_stencil.to_le_bytes()[0]);
        let (mut pre_zeta_key, pre_zeta_has_stencil, mut zeta_opt) = if any_ds {
            let zeta = cmd
                .zeta
                .ok_or(GpuExecError::InvalidSurface("maxwell3d_missing_zeta"))?;
            let zfmt = decode_supported_zeta_format(zeta.format)?;
            let host_depth_fmt = map_zeta_host_depth(zfmt)?;
            (
                Some(build_zeta_resident_key(
                    &zeta,
                    host_depth_fmt,
                    DrawnLayers::First,
                    &mut self.phys_range_cache,
                    bus,
                )?),
                zfmt.has_stencil(),
                Some(zeta),
            )
        } else {
            (None, false, None)
        };

        // Apply learned GOB-identical logical extents observed from `is_corner_of` sampling so
        // clears create/reuse the exact logical-size surface without triggering `FeedbackCopy`.
        if self.config.residency_mode != GpuResidencyMode::Verify
            && !self.learned_rt_extents.is_empty()
        {
            let rect_end_x = u32::try_from(rect.x)
                .unwrap_or(0)
                .saturating_add(rect.width);
            let rect_end_y = u32::try_from(rect.y)
                .unwrap_or(0)
                .saturating_add(rect.height);
            let mut shrunk_dim: Option<(u32, u32)> = None;
            let mut color_conflict: Option<(u64, u32, u32, Option<(u32, u32)>)> = None;
            if let Some(csurf) = pre_color_key.as_ref()
                && let Some(&(fp, _)) = csurf.key.phys_ranges.first()
                && let Some(&(lw, lh)) = self
                    .learned_rt_extents
                    .get(&(fp, csurf.key.width, csurf.key.height))
                && !is_full_rect
                && (rect_end_x > lw || rect_end_y > lh)
            {
                let adapt = (rect.x == 0
                    && rect.y == 0
                    && rect.width <= csurf.key.width
                    && rect.height <= csurf.key.height
                    && super::resident_textures::is_same_block_linear_footprint(
                        &csurf.key,
                        rect.width,
                        rect.height,
                    ))
                .then_some((rect.width, rect.height));
                color_conflict = Some((fp, csurf.key.width, csurf.key.height, adapt));
            }
            if let Some((fp, ow, oh, adapt)) = color_conflict {
                if let Some((nw, nh)) = adapt {
                    self.record_learned_rt_extent(fp, ow, oh, nw, nh);
                    if let Some(csurf) = pre_color_key.as_mut()
                        && let Some((lw, lh)) =
                            self.apply_learned_rt_extent(csurf, rt_opt.as_mut(), None)
                    {
                        shrunk_dim = Some((lw, lh));
                    }
                } else {
                    self.mark_learned_rt_unsafe(fp, ow, oh);
                }
            } else if let Some(csurf) = pre_color_key.as_mut()
                && let Some((lw, lh)) =
                    self.apply_learned_rt_extent(csurf, rt_opt.as_mut(), None)
            {
                shrunk_dim = Some((lw, lh));
            }
            let mut zeta_conflict: Option<(u64, u32, u32, Option<(u32, u32)>)> = None;
            if let Some(zsurf) = pre_zeta_key.as_ref()
                && let Some(&(fp, _)) = zsurf.key.phys_ranges.first()
                && let Some(&(lw, lh)) = self
                    .learned_rt_extents
                    .get(&(fp, zsurf.key.width, zsurf.key.height))
                && !is_full_rect
                && (rect_end_x > lw || rect_end_y > lh)
            {
                let adapt = (rect.x == 0
                    && rect.y == 0
                    && rect.width <= zsurf.key.width
                    && rect.height <= zsurf.key.height
                    && super::resident_textures::is_same_block_linear_footprint(
                        &zsurf.key,
                        rect.width,
                        rect.height,
                    ))
                .then_some((rect.width, rect.height));
                zeta_conflict = Some((fp, zsurf.key.width, zsurf.key.height, adapt));
            }
            if let Some((fp, ow, oh, adapt)) = zeta_conflict {
                if let Some((nw, nh)) = adapt {
                    self.record_learned_rt_extent(fp, ow, oh, nw, nh);
                    if let Some(zsurf) = pre_zeta_key.as_mut()
                        && let Some((lw, lh)) =
                            self.apply_learned_rt_extent(zsurf, None, zeta_opt.as_mut())
                    {
                        shrunk_dim = match shrunk_dim {
                            Some((w, h)) => Some((w.min(lw), h.min(lh))),
                            None => Some((lw, lh)),
                        };
                    }
                } else {
                    self.mark_learned_rt_unsafe(fp, ow, oh);
                }
            } else if let Some(zsurf) = pre_zeta_key.as_mut()
                && let Some((lw, lh)) =
                    self.apply_learned_rt_extent(zsurf, None, zeta_opt.as_mut())
            {
                shrunk_dim = match shrunk_dim {
                    Some((w, h)) => Some((w.min(lw), h.min(lh))),
                    None => Some((lw, lh)),
                };
            }
            if let Some((lw, lh)) = shrunk_dim {
                target.width = target.width.min(lw);
                target.height = target.height.min(lh);
                if !is_full_rect && rect.x == 0 && rect.y == 0 && rect.width == lw && rect.height == lh
                {
                    is_full_rect = true;
                }
            }
        }

        // Self-verifying exact scissor width for BlockLinear clears whose register width is padded
        // to a 64-byte GOB pitch boundary while the clear scissor and subsequent draws use the
        // logical width. Identical GOB row pitch guarantees bit-identical physical ranges.
        if is_full_rect {
            if !self.clear_exact_pending.is_empty() {
                if let (Some(rt), Some(csurf)) = (rt_opt, pre_color_key.as_ref()) {
                    self.verify_clear_exact_surface(
                        rt.address.get(),
                        csurf.key.width,
                        csurf.key.height,
                    );
                }
                if let Some(zeta) = zeta_opt {
                    self.verify_clear_exact_surface(zeta.address.get(), zeta.width, zeta.height);
                }
            }
        } else if self.config.residency_mode != GpuResidencyMode::Verify
            && rect.x == 0
            && rect.y == 0
            && rect.width > 0
            && (pre_color_key.is_some() || pre_zeta_key.is_some())
        {
            let (orig_w, orig_h) = if let Some(csurf) = pre_color_key.as_ref() {
                (csurf.key.width, csurf.key.height)
            } else if let Some(zsurf) = pre_zeta_key.as_ref() {
                (zsurf.key.width, zsurf.key.height)
            } else {
                (0, 0)
            };
            if (rect.width < orig_w || rect.height < orig_h)
                && rect.width <= orig_w
                && rect.height <= orig_h
            {
                let color_elig = match (pre_color_key.as_ref(), rt_opt) {
                    (Some(csurf), Some(rt)) => {
                        let bpp = u64::from(csurf.key.bpp_bytes);
                        let (is_bl, bh_rows) = match rt.layout {
                            Maxwell3dSurfaceLayout::BlockLinear {
                                block_height_log2, ..
                            } => (
                                true,
                                8_u32
                                    .checked_shl(u32::from(block_height_log2))
                                    .unwrap_or(u32::MAX),
                            ),
                            Maxwell3dSurfaceLayout::Linear => (false, 1),
                        };
                        is_bl
                            && !rt.is_volume
                            && rt.depth <= 1
                            && cmd.layer == 0
                            && bpp > 0
                            && u64::from(rect.width).saturating_mul(bpp).div_ceil(64)
                                == u64::from(orig_w).saturating_mul(bpp).div_ceil(64)
                            && (rect.height == orig_h
                                || rect.height.div_ceil(bh_rows) == orig_h.div_ceil(bh_rows))
                            && !self.clear_exact_unsafe.contains(&rt.address.get())
                    }
                    (None, _) => true,
                    (Some(_), None) => false,
                };
                let zeta_elig = match (pre_zeta_key.as_ref(), zeta_opt) {
                    (Some(zsurf), Some(zeta)) => {
                        let zbpp = u64::from(zsurf.key.bpp_bytes);
                        let (is_bl, bh_rows) = match zeta.layout {
                            Maxwell3dSurfaceLayout::BlockLinear {
                                block_height_log2, ..
                            } => (
                                true,
                                8_u32
                                    .checked_shl(u32::from(block_height_log2))
                                    .unwrap_or(u32::MAX),
                            ),
                            Maxwell3dSurfaceLayout::Linear => (false, 1),
                        };
                        cmd.clear_z
                            && is_bl
                            && zeta.width == orig_w
                            && zeta.height == orig_h
                            && zeta.depth <= 1
                            && cmd.layer == 0
                            && zbpp > 0
                            && u64::from(rect.width).saturating_mul(zbpp).div_ceil(64)
                                == u64::from(zeta.width).saturating_mul(zbpp).div_ceil(64)
                            && (rect.height == orig_h
                                || rect.height.div_ceil(bh_rows) == orig_h.div_ceil(bh_rows))
                            && !self.clear_exact_unsafe.contains(&zeta.address.get())
                    }
                    (None, _) => true,
                    (Some(_), None) => false,
                };
                if color_elig && zeta_elig {
                    let surfaces = self.mirror.surfaces(&snapshots);
                    let color_unshrunk_exists = pre_color_key.as_ref().is_some_and(|csurf| {
                        surfaces
                            .get(&csurf.key)
                            .is_some_and(|s| !self.clear_only_surface_ids.contains(&s.image_id))
                    });
                    let zeta_unshrunk_exists = pre_zeta_key.as_ref().is_some_and(|zsurf| {
                        surfaces
                            .get(&zsurf.key)
                            .is_some_and(|s| !self.clear_only_surface_ids.contains(&s.image_id))
                    });
                    if color_unshrunk_exists || zeta_unshrunk_exists {
                        if color_unshrunk_exists && let Some(rt) = rt_opt {
                            self.mark_clear_exact_unsafe(rt.address.get());
                        }
                        if zeta_unshrunk_exists && let Some(zeta) = zeta_opt {
                            self.mark_clear_exact_unsafe(zeta.address.get());
                        }
                    } else {
                        if self.clear_exact_pending.len() >= 1024 {
                            self.clear_exact_pending.clear();
                        }
                        if let (Some(csurf), Some(rt)) = (pre_color_key.as_mut(), rt_opt.as_mut()) {
                            rt.width = rect.width;
                            rt.height = rect.height;
                            csurf.key.width = rect.width;
                            csurf.key.height = rect.height;
                            if let crate::resident_surfaces::ResidentSurfacePackingMeta::Color {
                                rt: ref mut pack_rt,
                                ..
                            } = csurf.packing
                            {
                                pack_rt.width = rect.width;
                                pack_rt.height = rect.height;
                            }
                            self.clear_exact_pending
                                .insert(rt.address.get(), (rect.width, rect.height));
                        }
                        if let (Some(zsurf), Some(zeta)) =
                            (pre_zeta_key.as_mut(), zeta_opt.as_mut())
                        {
                            zeta.width = rect.width;
                            zeta.height = rect.height;
                            zsurf.key.width = rect.width;
                            zsurf.key.height = rect.height;
                            if let crate::resident_surfaces::ResidentSurfacePackingMeta::DepthStencil {
                                zeta: ref mut pack_zeta,
                                ..
                            } = zsurf.packing
                            {
                                pack_zeta.width = rect.width;
                                pack_zeta.height = rect.height;
                            }
                            self.clear_exact_pending
                                .insert(zeta.address.get(), (rect.width, rect.height));
                        }
                        is_full_rect = true;
                        target.width = rect.width;
                        target.height = rect.height;
                    }
                }
            }
        }

        let full_zeta_clear = is_full_rect
            && clear_depth.is_some()
            && pre_zeta_key.is_some()
            && (!pre_zeta_has_stencil || clear_stencil.is_some());
        // Bringing a buffer to memory that is cleared as a whole would be for nobody, and make early
        // copies bring it after each later write.
        let t_drop = self.perf.start_timer();
        for (surface, is_overwritten) in [
            (&pre_color_key, is_full_rect),
            (&pre_zeta_key, full_zeta_clear),
        ] {
            if let Some(surface) = surface
                && is_overwritten
                && self.dirty_ssbos.may_overlap_phys(&surface.key.phys_ranges)
            {
                let dropped = self
                    .cached_land_handle
                    .drop_overwritten_ssbos(&surface.key.filled());
                self.commit_landed_ssbos(dropped, bus)?;
            }
        }
        Vk3dPerfAtomics::add_ns_opt(&CLEAR_DIAG_SSBO_DROP_NS, t_drop);
        let t_sland = self.perf.start_timer();
        let mut ssbo_overlap_ranges: Vec<(u64, u64)> = Vec::new();
        if self.dirty_ssbos.count() > 0 {
            if let Some(ref surface) = pre_color_key
                && self.dirty_ssbos.overlaps_phys(&surface.key.phys_ranges)
            {
                if self.perf.timing_enabled() {
                    self.perf
                        .d2i_img_on_dirty_ssbo_rt
                        .fetch_add(1, Ordering::Relaxed);
                }
                ssbo_overlap_ranges.extend_from_slice(&surface.key.phys_ranges);
            }
            if let Some(ref surface) = pre_zeta_key
                && self.dirty_ssbos.overlaps_phys(&surface.key.phys_ranges)
            {
                if self.perf.timing_enabled() {
                    self.perf
                        .d2i_img_on_dirty_ssbo_rt
                        .fetch_add(1, Ordering::Relaxed);
                }
                ssbo_overlap_ranges.extend_from_slice(&surface.key.phys_ranges);
            }
        }
        if !ssbo_overlap_ranges.is_empty() {
            let landed = self.cached_land_handle.readback_overlapping_dirty_ssbos(
                "target",
                &ssbo_overlap_ranges,
                false,
            )?;
            self.commit_landed_ssbos(landed, bus)?;
        }
        Vk3dPerfAtomics::add_ns_opt(&CLEAR_DIAG_SSBO_LAND_NS, t_sland);
        let force_flush = self.config.residency_mode == GpuResidencyMode::Verify;
        let t_pl = self.perf.start_timer();
        self.defer_clear_trims_active = !force_flush;
        let pl_res = match (pre_color_key.as_ref(), pre_zeta_key.as_ref()) {
            (Some(c), Some(z)) => self
                .pre_land_for_resident_keys(
                    &[c.next(is_full_rect), z.next(full_zeta_clear)],
                    &mut snapshots,
                    &target,
                    &mut work_seqs,
                    bus,
                )
                .map(|p| p.superseded),
            (Some(c), None) => self
                .pre_land_for_resident_keys(
                    &[c.next(is_full_rect)],
                    &mut snapshots,
                    &target,
                    &mut work_seqs,
                    bus,
                )
                .map(|p| p.superseded),
            (None, Some(z)) => self
                .pre_land_for_resident_keys(
                    &[z.next(full_zeta_clear)],
                    &mut snapshots,
                    &target,
                    &mut work_seqs,
                    bus,
                )
                .map(|p| p.superseded),
            (None, None) => self
                .pre_land_for_resident_keys(&[], &mut snapshots, &target, &mut work_seqs, bus)
                .map(|p| p.superseded),
        };
        self.defer_clear_trims_active = false;
        let superseded_image_ids = match pl_res {
            Ok(ids) => ids,
            Err(err) => {
                let _ = self.flush_deferred_clear_trims(bus);
                return Err(err);
            }
        };
        Vk3dPerfAtomics::add_ns_opt(&CLEAR_DIAG_PLAND_NS, t_pl);

        let mut color_req: Option<Box<WorkerResidentClearColorReq>> = None;
        let mut color_key_for_verify: Option<(ResidentSurfaceKey, Maxwell3dClearColor)> = None;

        if let (Some(rt), Some(fmt), Some(surface)) = (rt_opt, format_opt, pre_color_key) {
            let TargetSurface {
                key,
                footprint,
                packing,
                ..
            } = surface;
            {
                let clear_color = match fmt.numeric() {
                    RenderTargetNumericClass::Uint => {
                        Maxwell3dClearColor::Uint(cmd.clear_color_bits)
                    }
                    RenderTargetNumericClass::Sint => {
                        Maxwell3dClearColor::Sint(cmd.clear_color_bits.map(u32::cast_signed))
                    }
                    RenderTargetNumericClass::Float
                    | RenderTargetNumericClass::Unorm
                    | RenderTargetNumericClass::Snorm
                    | RenderTargetNumericClass::Srgb => Maxwell3dClearColor::Float(cmd.clear_color),
                };
                let snap = self.mirror.surfaces(&snapshots).get(&key);
                let is_hit = snap.is_some_and(|s| {
                    s.dirty_on_gpu
                        || (!s.page_stamps.is_empty()
                            && ((s.region_write_epoch.is_some()
                                && bus.region_write_epoch_for_gpu_range(
                                    rt.address,
                                    ByteLen::new(footprint),
                                ) == s.region_write_epoch)
                                || bus.validate_gpu_page_epochs_for_range(
                                    rt.address,
                                    ByteLen::new(footprint),
                                    &s.page_stamps,
                                )))
                });
                let (mut region_write_epoch, mut page_stamps) = (None, super::worker::empty_page_stamps());
                let initial_pixels = if is_hit {
                    self.resident_rt_hits.fetch_add(1, Ordering::Relaxed);
                    None
                } else {
                    self.resident_rt_misses.fetch_add(1, Ordering::Relaxed);
                    if is_full_rect {
                        // Full-rect clear overwrites 100% of the surface and marks it dirty on
                        // GPU; skip `arm_ro_gpu_range` so covered dirty aliases are not landed.
                        None
                    } else {
                        self.flush_deferred_clear_trims(bus)?;
                        (region_write_epoch, page_stamps) =
                            watch_before_read(&[(rt.address, ByteLen::new(footprint))], bus);
                        Some(read_rt_pixels_from_bus_gob_swap(
                            &rt,
                            self.config.turing_gob_swap,
                            bus,
                        )?)
                    }
                };
                let vk_format = map_rt_format_to_vk(fmt);
                if self.config.residency_mode == GpuResidencyMode::Verify && is_full_rect {
                    color_key_for_verify = Some((key.clone(), clear_color));
                }
                color_req = Some(Box::new(WorkerResidentClearColorReq {
                    key,
                    vk_format,
                    rt_format: fmt,
                    clear_color,
                    initial_pixels,
                    clear_rect: (!is_full_rect).then_some(rect),
                    packing_meta: packing,
                    region_write_epoch,
                    page_stamps,
                    pre_assigned_image_id: None,
                }));
            }
        }

        let mut zeta_req: Option<Box<WorkerResidentClearZetaReq>> = None;
        if let Some(surface) = pre_zeta_key {
            let TargetSurface {
                key,
                footprint,
                packing,
                ..
            } = surface;
            let zeta = zeta_opt
                .ok_or(GpuExecError::InvalidSurface("maxwell3d_missing_zeta"))?;
            let zfmt = decode_supported_zeta_format(zeta.format)?;
            let host_depth_fmt = map_zeta_host_depth(zfmt)?;
            let snap = self.mirror.surfaces(&snapshots).get(&key);
            let is_hit = snap.is_some_and(|s| {
                s.dirty_on_gpu
                    || (!s.page_stamps.is_empty()
                        && ((s.region_write_epoch.is_some()
                            && bus.region_write_epoch_for_gpu_range(
                                zeta.address,
                                ByteLen::new(footprint),
                            ) == s.region_write_epoch)
                            || bus.validate_gpu_page_epochs_for_range(
                                zeta.address,
                                ByteLen::new(footprint),
                                &s.page_stamps,
                            )))
            });
            let (mut region_write_epoch, mut page_stamps) = (None, super::worker::empty_page_stamps());
            let (initial_depth, initial_stencil) = if is_hit {
                self.resident_rt_hits.fetch_add(1, Ordering::Relaxed);
                (None, None)
            } else {
                self.resident_rt_misses.fetch_add(1, Ordering::Relaxed);
                if is_full_rect && cmd.clear_z && (cmd.clear_s || !zfmt.has_stencil()) {
                    // Full-rect depth(+stencil) clear overwrites 100% of the surface and marks it
                    // dirty on GPU; skip `arm_ro_gpu_range` so covered dirty aliases are not landed.
                    (None, None)
                } else {
                    self.flush_deferred_clear_trims(bus)?;
                    (region_write_epoch, page_stamps) =
                        watch_before_read(&[(zeta.address, ByteLen::new(footprint))], bus);
                    let (zeta_fmt, raw_zeta, _) = read_zeta_raw_with_swizzled_gob_swap(
                        &zeta,
                        bus,
                        Some(&mut self.scratch_buffers),
                        self.config.turing_gob_swap,
                    )?;
                    let (d, s) =
                        unpack_zeta_depth_stencil(zeta_fmt, &raw_zeta, true, zfmt.has_stencil())?;
                    self.scratch_buffers.return_zeta_linear(raw_zeta);
                    (d, s)
                }
            };
            zeta_req = Some(Box::new(WorkerResidentClearZetaReq {
                key,
                depth_format: host_depth_fmt,
                clear_depth,
                clear_stencil,
                initial_depth,
                initial_stencil,
                clear_rect: (!is_full_rect).then_some(rect),
                packing_meta: packing,
                region_write_epoch,
                page_stamps,
                pre_assigned_image_id: None,
            }));
        }

        let color_phys = color_req.as_ref().map(|c| c.key.phys_ranges.clone());
        let zeta_phys = zeta_req.as_ref().map(|z| z.key.phys_ranges.clone());
        let color_rows = color_req.as_ref().map(|c| c.key.rows());
        let zeta_rows = zeta_req.as_ref().map(|z| z.key.rows());

        let (color_already_dirty, zeta_already_dirty, color_re_mark, zeta_re_mark) = {
            let surfaces = self.mirror.surfaces(&snapshots);
            let has_copied = !self.drawn_for_cpu.copied.is_empty();
            let color_snap = color_req.as_ref().and_then(|c| surfaces.get(&c.key));
            let zeta_snap = zeta_req.as_ref().and_then(|z| surfaces.get(&z.key));
            let color_dirty = color_req.is_none() || color_snap.is_some_and(|s| s.dirty_on_gpu);
            let zeta_dirty = zeta_req.is_none() || zeta_snap.is_some_and(|s| s.dirty_on_gpu);
            let color_rm = if has_copied
                && let Some(s) = color_snap
                && s.dirty_on_gpu
                && self.drawn_for_cpu.copied.contains(&s.image_id)
            {
                Some((s.image_id, s.key.rows()))
            } else {
                None
            };
            let zeta_rm = if has_copied
                && let Some(s) = zeta_snap
                && s.dirty_on_gpu
                && self.drawn_for_cpu.copied.contains(&s.image_id)
            {
                Some((s.image_id, s.key.rows()))
            } else {
                None
            };
            (color_dirty, zeta_dirty, color_rm, zeta_rm)
        };
        if !self.partial_clean_watches.is_empty() {
            if let Some(c) = color_req.as_ref() {
                self.partial_clean_watches.remove(&c.key);
            }
            if let Some(z) = zeta_req.as_ref() {
                self.partial_clean_watches.remove(&z.key);
            }
        }
        if color_re_mark.is_some() || zeta_re_mark.is_some() {
            let t_mw = self.perf.start_timer();
            for (image_id, phys_ranges) in color_re_mark.into_iter().chain(zeta_re_mark) {
                let res = work_seqs
                    .next()
                    .and_then(|ws| self.advance_written(image_id, &phys_ranges, ws, bus));
                if let Err(err) = res {
                    let _ = self.flush_deferred_clear_trims(bus);
                    return Err(err);
                }
            }
            Vk3dPerfAtomics::add_ns_opt(&CLEAR_DIAG_MARK_NS, t_mw);
        }
        if !force_flush
            && color_already_dirty
            && zeta_already_dirty
            && superseded_image_ids.is_empty()
        {
            CLEAR_DIAG_ALREADY_DIRTY.fetch_add(1, Ordering::Relaxed);
            if let Err(err) = self.check_async_error() {
                let _ = self.flush_deferred_clear_trims(bus);
                return Err(err);
            }
            let fused_trims = std::mem::take(&mut self.deferred_clear_trims);
            let optimistic_sync = fused_trims.last().map(|t| t.sync);
            let mut trim_meta: Vec<(u64, u64, bool)> = Vec::with_capacity(fused_trims.len());
            let mut trim_reqs: Vec<Box<crate::maxwell_3d::TrimAndCreateSurfaceReq>> =
                Vec::with_capacity(fused_trims.len());
            for t in fused_trims {
                trim_meta.push((t.image_id, t.sync.pre_mark_seq, t.has_trimmed_pre_mark));
                trim_reqs.push(t.req);
            }
            if let Err(err) = self.send_async_worker_msg(WorkerMsg::ResidentClearAsync(Box::new(
                super::worker::ResidentClearAsyncMsg {
                    target,
                    color: color_req,
                    zeta: zeta_req,
                    trims: trim_reqs,
                    optimistic_sync,
                },
            ))) {
                for (img_id, pre_seq, _) in trim_meta {
                    self.give_up_hand_over(&[img_id], pre_seq, bus);
                }
                return Err(err);
            }
            for (_, pre_seq, has_trimmed) in trim_meta {
                if has_trimmed {
                    self.dirty_surfaces.mark_leftover_pre_mark_sent(pre_seq);
                }
            }
            self.resident_write_seq = self.resident_write_seq.wrapping_add(1);
            if let Some(ref mut heap) = self.cached_bindless_heap {
                if let Some(ref phys) = color_phys {
                    heap.mark_crop_dirty_for_ranges(phys);
                }
                if let Some(ref phys) = zeta_phys {
                    heap.mark_crop_dirty_for_ranges(phys);
                }
            }
            Vk3dPerfAtomics::add_ns_opt(&self.perf.clear_ns, t_rclear);
            return Ok(());
        }
        let color_zeta_self_overlap = match (color_phys.as_ref(), zeta_phys.as_ref()) {
            (Some(cp), Some(zp)) => ranges_overlap(cp, zp),
            _ => false,
        };
        if !force_flush
            && !color_zeta_self_overlap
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
            let mut newly_dirty_producers = Vec::with_capacity(2);
            let mut added_unknown_storage = false;
            let mut color_id_opt: Option<u64> = None;
            let mut zeta_id_opt: Option<u64> = None;

            if let Some(ref mut c) = color_req {
                let existing = self.mirror.surfaces(&snapshots).get(&c.key);
                let (img_id, mut snap) = if let Some(s) = existing {
                    let mut next = s.clone();
                    if c.initial_pixels.is_some() {
                        next.region_write_epoch = None;
                        next.page_stamps = super::worker::empty_page_stamps();
                    }
                    if c.region_write_epoch.is_some() || !c.page_stamps.is_empty() {
                        next.region_write_epoch = c.region_write_epoch;
                        next.page_stamps = Arc::clone(&c.page_stamps);
                    }
                    (s.image_id, next)
                } else {
                    removed_ids.extend(self.mirror.surfaces(&snapshots).replaced_by(&c.key));
                    let new_id = self.alloc_image_id();
                    c.pre_assigned_image_id = Some(new_id);
                    if is_full_rect {
                        if self.clear_only_surface_ids.len() > 1024 {
                            self.clear_only_surface_ids.clear();
                        }
                        self.clear_only_surface_ids.insert(new_id);
                    }
                    let supports_storage =
                        if let Some(sup) = self.lookup_color_supports_storage(c.vk_format) {
                            sup
                        } else {
                            added_unknown_storage = true;
                            false
                        };
                    let footprint_bytes = usize::try_from(
                        u64::from(c.key.width)
                            .saturating_mul(u64::from(c.key.height))
                            .saturating_mul(u64::from(c.key.bpp_bytes)),
                    )
                    .unwrap_or(usize::MAX);
                    (
                        new_id,
                        ResidentSurfaceSnapshot {
                            handle: None,
                            key: c.key.clone(),
                            owned_rows: None,
                            image_id: new_id,
                            base_format: c.vk_format,
                            supports_storage,
                            dirty_on_gpu: false,
                            region_write_epoch: c.region_write_epoch,
                            page_stamps: Arc::clone(&c.page_stamps),
                            footprint_bytes,
                            last_used_seq: 0,
                        },
                    )
                };
                color_id_opt = Some(img_id);
                if !snap.dirty_on_gpu {
                    let rows = c.key.rows();
                    pre_mark_ranges.extend_from_slice(&rows);
                    newly_dirty_producers.push((img_id, rows));
                }
                snap.dirty_on_gpu = true;
                added_snaps.push(snap);
            }

            if let Some(ref mut z) = zeta_req {
                let existing = self.mirror.surfaces(&snapshots).get(&z.key);
                let (img_id, mut snap) = if let Some(s) = existing {
                    let mut next = s.clone();
                    if z.initial_depth.is_some() || z.initial_stencil.is_some() {
                        next.region_write_epoch = None;
                        next.page_stamps = super::worker::empty_page_stamps();
                    }
                    if z.region_write_epoch.is_some() || !z.page_stamps.is_empty() {
                        next.region_write_epoch = z.region_write_epoch;
                        next.page_stamps = Arc::clone(&z.page_stamps);
                    }
                    (s.image_id, next)
                } else {
                    removed_ids.extend(self.mirror.surfaces(&snapshots).replaced_by(&z.key));
                    let new_id = self.alloc_image_id();
                    z.pre_assigned_image_id = Some(new_id);
                    let base_format = self.host_depth_format(z.depth_format);
                    let footprint_bytes = usize::try_from(
                        u64::from(z.key.width)
                            .saturating_mul(u64::from(z.key.height))
                            .saturating_mul(u64::from(z.key.bpp_bytes)),
                    )
                    .unwrap_or(usize::MAX);
                    (
                        new_id,
                        ResidentSurfaceSnapshot {
                            handle: None,
                            key: z.key.clone(),
                            owned_rows: None,
                            image_id: new_id,
                            base_format,
                            supports_storage: false,
                            dirty_on_gpu: false,
                            region_write_epoch: z.region_write_epoch,
                            page_stamps: Arc::clone(&z.page_stamps),
                            footprint_bytes,
                            last_used_seq: 0,
                        },
                    )
                };
                zeta_id_opt = Some(img_id);
                if !snap.dirty_on_gpu {
                    let rows = z.key.rows();
                    pre_mark_ranges.extend_from_slice(&rows);
                    newly_dirty_producers.push((img_id, rows));
                }
                snap.dirty_on_gpu = true;
                added_snaps.push(snap);
            }

            let pre_seq = self.next_pre_mark_seq();
            // Pre-mark dirty ranges BEFORE arming GPU image producer pages so any immediate CPU
            // fault on those pages observes them as dirty and flushes/lands through the worker.
            if !pre_mark_ranges.is_empty() {
                self.dirty_surfaces
                    .pre_mark(pre_seq, Arc::from(pre_mark_ranges));
            }
            let t_mw2 = self.perf.start_timer();
            let mut stack_discards = [0_u64; 16];
            let mut heap_discards: Vec<u64> = Vec::new();
            let mut discard_len = 0usize;
            for &old_id in &superseded_image_ids {
                if color_id_opt != Some(old_id) && zeta_id_opt != Some(old_id) {
                    if let Some(slot) = stack_discards.get_mut(discard_len) {
                        *slot = old_id;
                        discard_len += 1;
                    } else {
                        if heap_discards.is_empty() {
                            heap_discards.extend_from_slice(&stack_discards);
                        }
                        heap_discards.push(old_id);
                    }
                }
            }
            let discards: &[u64] = if heap_discards.is_empty() {
                stack_discards.get(..discard_len).unwrap_or(&[])
            } else {
                heap_discards.as_slice()
            };
            if let Err(err) = self.mark_and_discard_written_batch(
                &newly_dirty_producers,
                discards,
                &mut work_seqs,
                bus,
            ) {
                let _ = self.flush_deferred_clear_trims(bus);
                self.dirty_surfaces.cancel_pre_mark(pre_seq);
                self.cached_mirror_epoch = 0;
                return Err(err);
            }
            Vk3dPerfAtomics::add_ns_opt(&CLEAR_DIAG_MARK_NS, t_mw2);
            CLEAR_DIAG_OPT_ASYNC.fetch_add(1, Ordering::Relaxed);
            // Drop the local `SurfaceList` clone before mutating `self.mirror` so `SharedList`
            // updates chunks in-place (`Arc::strong_count == 1`) with zero CoW chunk clones.
            drop(snapshots);
            let (expected_surface_count, expected_dirty_count) = self
                .apply_optimistic_surface_updates(added_snaps, &removed_ids, added_unknown_storage);
            let fused_trims = std::mem::take(&mut self.deferred_clear_trims);
            let mut trim_meta: Vec<(u64, u64, bool)> = Vec::with_capacity(fused_trims.len());
            let mut trim_reqs: Vec<Box<crate::maxwell_3d::TrimAndCreateSurfaceReq>> =
                Vec::with_capacity(fused_trims.len());
            for t in fused_trims {
                trim_meta.push((t.image_id, t.sync.pre_mark_seq, t.has_trimmed_pre_mark));
                trim_reqs.push(t.req);
            }
            if let Err(err) = self.send_async_worker_msg(WorkerMsg::ResidentClearAsync(Box::new(
                super::worker::ResidentClearAsyncMsg {
                    target,
                    color: color_req,
                    zeta: zeta_req,
                    trims: trim_reqs,
                    optimistic_sync: Some(OptimisticSurfaceSync {
                        pre_mark_seq: pre_seq,
                        expected_surface_count,
                        expected_dirty_count,
                    }),
                },
            ))) {
                for (img_id, t_seq, _) in trim_meta {
                    self.give_up_hand_over(&[img_id], t_seq, bus);
                }
                self.dirty_surfaces.cancel_pre_mark(pre_seq);
                self.cached_mirror_epoch = 0;
                return Err(err);
            }
            for (_, t_seq, has_trimmed) in trim_meta {
                if has_trimmed {
                    self.dirty_surfaces.mark_leftover_pre_mark_sent(t_seq);
                }
            }
            self.resident_write_seq = self.resident_write_seq.wrapping_add(1);
            if let Some(ref mut heap) = self.cached_bindless_heap {
                if let Some(ref phys) = color_phys {
                    heap.mark_crop_dirty_for_ranges(phys);
                }
                if let Some(ref phys) = zeta_phys {
                    heap.mark_crop_dirty_for_ranges(phys);
                }
            }
            Vk3dPerfAtomics::add_ns_opt(&self.perf.clear_ns, t_rclear);
            return Ok(());
        }
        self.flush_deferred_clear_trims(bus)?;
        if !superseded_image_ids.is_empty() {
            self.cached_mirror_epoch = 0;
        }
        let (reply_tx, reply_rx) = mpsc::sync_channel(1);
        let send_res = self
            .ensure_worker_flushed()?
            .send(WorkerMsg::ResidentClear(Box::new(
                super::worker::ResidentClearMsg {
                    target,
                    color: color_req,
                    zeta: zeta_req,
                    force_flush,
                    reply: reply_tx,
                },
            )));
        if send_res.is_err() {
            self.last_vk_error = Some(String::from("vk_worker_disconnected"));
            return Err(GpuExecError::InvalidSurface("vk_worker_disconnected"));
        }
        CLEAR_DIAG_SYNC_RT.fetch_add(1, Ordering::Relaxed);
        let t_rclear_w = self.perf.start_timer();
        let (color_id, zeta_id, _) = self.finish_worker_reply(reply_rx.recv())?;
        Vk3dPerfAtomics::add_ns_opt(&CLEAR_DIAG_SYNC_NS, t_rclear_w);
        self.resident_write_seq = self.resident_write_seq.wrapping_add(1);
        if let Some(ref mut heap) = self.cached_bindless_heap {
            if let Some(ref phys) = color_phys {
                heap.mark_crop_dirty_for_ranges(phys);
            }
            if let Some(ref phys) = zeta_phys {
                heap.mark_crop_dirty_for_ranges(phys);
            }
        }
        Vk3dPerfAtomics::add_ns_opt(&self.perf.worker_wait_ns, t_rclear_w);
        Vk3dPerfAtomics::add_ns_opt(&self.perf.clear_ns, t_rclear);

        if let (Some((img_id, _, true)), Some(rows)) = (color_id, color_rows) {
            let work_seq = work_seqs.next()?;
            self.mark_written(img_id, &rows, work_seq, bus)?;
            if is_full_rect {
                if self.clear_only_surface_ids.len() > 1024 {
                    self.clear_only_surface_ids.clear();
                }
                self.clear_only_surface_ids.insert(img_id);
            }
        }
        if let (Some((img_id, _, true)), Some(rows)) = (zeta_id, zeta_rows) {
            let work_seq = work_seqs.next()?;
            self.mark_written(img_id, &rows, work_seq, bus)?;
        }
        for old_id in superseded_image_ids {
            if color_id.map(|(id, _, _)| id) != Some(old_id)
                && zeta_id.map(|(id, _, _)| id) != Some(old_id)
            {
                bus.discard_gpu_image_producer(old_id)?;
            }
        }

        if let Some((verify_key, verify_cc)) = color_key_for_verify {
            let exact_pixels = self.send_clear(target, verify_cc, None, None)?;
            if let Some((res_pixels, _)) = self.readback_resident_surface_for_verify(&verify_key)?
                && exact_pixels != res_pixels
            {
                self.rt_verify_mismatches.fetch_add(1, Ordering::Relaxed);
            }
        }
        Ok(())
    }

    pub(super) fn exact_clear(
        &mut self,
        cmd: &Maxwell3dClearSnapshot,
        bus: &mut dyn GpuMemoryBus,
    ) -> Result<(), GpuExecError> {
        self.exact_clear_slice(cmd, 0, bus)
    }

    #[expect(
        clippy::too_many_lines,
        reason = "exact clear handles depth-only, masked color, volume slice, and combined RT+ZETA clear paths"
    )]
    pub(super) fn exact_clear_slice(
        &mut self,
        cmd: &Maxwell3dClearSnapshot,
        origin_z: u32,
        bus: &mut dyn GpuMemoryBus,
    ) -> Result<(), GpuExecError> {
        let req_mask = clear_color_mask(cmd);
        let any_color = req_mask != 0;
        let any_ds = cmd.clear_z || cmd.clear_s;
        if !any_color && !any_ds {
            return Ok(());
        }
        let clear_depth = cmd.clear_z.then_some(cmd.clear_depth);
        let clear_stencil = cmd.clear_s.then_some(cmd.clear_stencil.to_le_bytes()[0]);
        if !any_color {
            let zeta = cmd
                .zeta
                .ok_or(GpuExecError::InvalidSurface("maxwell3d_missing_zeta"))?;
            validate_zeta_capabilities(zeta.format, cmd.clear_z, cmd.clear_s)?;
            if cmd.clear_z && !(0.0..=1.0).contains(&cmd.clear_depth) {
                return Err(GpuExecError::InvalidSurface(
                    "maxwell3d_invalid_clear_depth",
                ));
            }
            let Some(rect) = resolve_clear_rect(
                cmd.scissor,
                cmd.window_origin,
                cmd.surface_clip,
                zeta.width,
                zeta.height,
            ) else {
                return Ok(());
            };
            let raw = prepare_zeta_clear_raw_slice(
                &zeta,
                origin_z,
                rect,
                clear_depth,
                clear_stencil,
                self.config.turing_gob_swap,
                bus,
            )?;
            return write_zeta_raw_slice_gob_swap(
                &zeta,
                origin_z,
                &raw,
                None,
                self.config.turing_gob_swap,
                bus,
            );
        }
        let rt = cmd
            .rt
            .ok_or(GpuExecError::InvalidSurface("maxwell3d_clear_missing_rt"))?;
        let (pixel_width, raw_format) = rt_pixel_width_and_format(&rt)?;
        let format = raw_format.effective_with_framebuffer_srgb(cmd.framebuffer_srgb);
        if any_ds {
            validate_zeta_matches(
                cmd.zeta,
                pixel_width,
                rt.height,
                Some(rt.range),
                cmd.clear_z,
                cmd.clear_s,
                bus,
            )?;
            if cmd.clear_z && !(0.0..=1.0).contains(&cmd.clear_depth) {
                return Err(GpuExecError::InvalidSurface(
                    "maxwell3d_invalid_clear_depth",
                ));
            }
        }
        let Some(rect) = resolve_clear_rect(
            cmd.scissor,
            cmd.window_origin,
            cmd.surface_clip,
            pixel_width,
            rt.height,
        ) else {
            return Ok(());
        };
        let ds_clear = if any_ds {
            let zeta = cmd
                .zeta
                .ok_or(GpuExecError::InvalidSurface("maxwell3d_missing_zeta"))?;
            let raw = prepare_zeta_clear_raw_slice(
                &zeta,
                origin_z,
                rect,
                clear_depth,
                clear_stencil,
                self.config.turing_gob_swap,
                bus,
            )?;
            Some((zeta, raw))
        } else {
            None
        };
        let physical_mask = format.physical_channel_mask();
        let effective_mask = req_mask & physical_mask;
        if effective_mask != 0 {
            let clear_color = match format.numeric() {
                RenderTargetNumericClass::Uint => Maxwell3dClearColor::Uint(cmd.clear_color_bits),
                RenderTargetNumericClass::Sint => {
                    Maxwell3dClearColor::Sint(cmd.clear_color_bits.map(u32::cast_signed))
                }
                RenderTargetNumericClass::Float
                | RenderTargetNumericClass::Unorm
                | RenderTargetNumericClass::Snorm
                | RenderTargetNumericClass::Srgb => Maxwell3dClearColor::Float(cmd.clear_color),
            };
            let target = ActiveSessionKey::single(
                pixel_width,
                rt.height,
                format,
                None,
                Maxwell3dSampleCount::S1,
            );
            let all_channels = effective_mask == physical_mask;
            let native_pixels = if all_channels && is_full_target_rect(rect, pixel_width, rt.height)
            {
                self.send_clear(target, clear_color, None, None)?
            } else if all_channels {
                let initial = read_rt_pixels_slice_from_bus_gob_swap(
                    &rt,
                    origin_z,
                    self.config.turing_gob_swap,
                    bus,
                )?;
                self.send_clear(target, clear_color, Some(initial), Some(rect))?
            } else {
                if !supports_partial_clear_format(format) {
                    return Err(GpuExecError::UnsupportedOp {
                        op: "maxwell3d_partial_clear_format",
                    });
                }
                let bpp = usize::try_from(format.bytes_per_pixel())
                    .map_err(|_| GpuExecError::InvalidSurface("maxwell3d_invalid_clear_rect"))?;
                let existing = read_rt_pixels_slice_from_bus_gob_swap(
                    &rt,
                    origin_z,
                    self.config.turing_gob_swap,
                    bus,
                )?;
                let cleared = self.send_clear(target, clear_color, None, None)?;
                let clear_px = cleared
                    .get(..bpp)
                    .ok_or(GpuExecError::InvalidSurface("maxwell3d_vk_backend_error"))?;
                let mask = [cmd.clear_r, cmd.clear_g, cmd.clear_b, cmd.clear_a];
                merge_masked_color_rect(&existing, format, clear_px, pixel_width, rect, mask)?
            };
            write_rt_readback_slice_gob_swap(
                &rt,
                origin_z,
                &native_pixels,
                None,
                self.config.turing_gob_swap,
                bus,
            )?;
        }
        if let Some((zeta, raw)) = ds_clear {
            write_zeta_raw_slice_gob_swap(
                &zeta,
                origin_z,
                &raw,
                None,
                self.config.turing_gob_swap,
                bus,
            )?;
        }
        Ok(())
    }
}

pub(super) fn slice_rt_for_clear_layer(
    rt: &Maxwell3dRenderTarget,
    layer: u16,
) -> Result<Option<Maxwell3dRenderTarget>, GpuExecError> {
    if layer >= rt.depth.max(1) {
        return Ok(None);
    }
    let (pixel_width, format) = rt_pixel_width_and_format(rt)?;
    let row_bytes = pixel_width
        .checked_mul(format.bytes_per_pixel())
        .ok_or(GpuExecError::InvalidSurface("maxwell3d_rt_size_overflow"))?;
    let slice_footprint = match rt.layout {
        Maxwell3dSurfaceLayout::Linear => u64::from(rt.width)
            .checked_mul(u64::from(rt.height))
            .ok_or(GpuExecError::InvalidSurface("maxwell3d_rt_size_overflow"))?,
        Maxwell3dSurfaceLayout::BlockLinear {
            block_height_log2,
            block_depth_log2,
        } => BlockLinearRuns::new(row_bytes, rt.height, 1, block_height_log2, block_depth_log2)?
            .extent()
            .get(),
    };
    let stride = if rt.layer_stride > 0 {
        u64::from(rt.layer_stride)
    } else {
        slice_footprint
    };
    let slice_va = u64::from(layer)
        .checked_mul(stride)
        .and_then(|off| rt.address.get().checked_add(off))
        .ok_or(GpuExecError::InvalidSurface("maxwell3d_rt_size_overflow"))?;
    let slice_addr = GpuVAddr::new(slice_va);
    let range =
        viberden_gpu_core::GpuVAddrRange::new(slice_addr, ByteLen::new(slice_footprint.max(1)))
            .map_err(|_| GpuExecError::InvalidSurface("maxwell3d_rt_size_overflow"))?;
    Ok(Some(Maxwell3dRenderTarget {
        address: slice_addr,
        depth: 1,
        layer_stride: 0,
        is_volume: false,
        range,
        ..*rt
    }))
}

pub(super) fn slice_zeta_for_clear_layer(
    zeta: &viberden_gpu_core::Maxwell3dZetaTarget,
    layer: u16,
) -> Result<Option<viberden_gpu_core::Maxwell3dZetaTarget>, GpuExecError> {
    if layer >= zeta.depth.max(1) {
        return Ok(None);
    }
    let (_zfmt, row_bytes, total_usize) = validate_zeta_surface(zeta)?;
    let slice_footprint = match zeta.layout {
        Maxwell3dSurfaceLayout::Linear => u64::try_from(total_usize)
            .map_err(|_| GpuExecError::InvalidSurface("maxwell3d_zeta_size_overflow"))?,
        Maxwell3dSurfaceLayout::BlockLinear {
            block_height_log2,
            block_depth_log2,
        } => BlockLinearRuns::new(
            row_bytes,
            zeta.height,
            1,
            block_height_log2,
            block_depth_log2,
        )?
        .extent()
        .get(),
    };
    let stride = if zeta.layer_stride > 0 {
        u64::from(zeta.layer_stride)
    } else {
        slice_footprint
    };
    let slice_va = u64::from(layer)
        .checked_mul(stride)
        .and_then(|off| zeta.address.get().checked_add(off))
        .ok_or(GpuExecError::InvalidSurface("maxwell3d_zeta_size_overflow"))?;
    let slice_addr = GpuVAddr::new(slice_va);
    let range =
        viberden_gpu_core::GpuVAddrRange::new(slice_addr, ByteLen::new(slice_footprint.max(1)))
            .map_err(|_| GpuExecError::InvalidSurface("maxwell3d_zeta_size_overflow"))?;
    Ok(Some(viberden_gpu_core::Maxwell3dZetaTarget {
        address: slice_addr,
        depth: 1,
        layer_stride: 0,
        is_volume: false,
        range,
        ..*zeta
    }))
}

#[cfg(test)]
mod linear_buffer_clear_tests {
    use super::*;
    use viberden_gpu_core::GpuVAddrRange;

    fn linear_rt(
        addr: u64,
        pixel_width: u32,
        height: u32,
        fmt: MaxwellRtFormat,
    ) -> Maxwell3dRenderTarget {
        let row_bytes = pixel_width.saturating_mul(4);
        let len = u64::from(row_bytes)
            .saturating_mul(u64::from(height))
            .max(1);
        Maxwell3dRenderTarget {
            slot: 0,
            address: GpuVAddr::new(addr),
            width: row_bytes,
            height,
            depth: 1,
            layer_stride: 0,
            is_volume: false,
            format: fmt as u32,
            layout: Maxwell3dSurfaceLayout::Linear,
            range: GpuVAddrRange::new(GpuVAddr::new(addr), ByteLen::new(len)).unwrap(),
        }
    }

    #[test]
    fn linear_buffer_clear_candidate_and_word_packing() {
        let strip_4096 = linear_rt(0x10_0000, 4096, 113, MaxwellRtFormat::R32Uint);
        let strip_1d = linear_rt(0x20_0000, 2048, 1, MaxwellRtFormat::R32Uint);
        let rt_2d = linear_rt(0x30_0000, 1280, 720, MaxwellRtFormat::A8B8G8R8Unorm);

        // Pure usage criterion: requires an existing SSBO cache overlap (no width/height heuristic).
        assert!(!is_linear_buffer_clear_candidate(&strip_4096, 4096, false));
        assert!(is_linear_buffer_clear_candidate(&strip_4096, 4096, true));
        assert!(!is_linear_buffer_clear_candidate(&strip_1d, 2048, false));
        assert!(is_linear_buffer_clear_candidate(&strip_1d, 2048, true));
        assert!(!is_linear_buffer_clear_candidate(&rt_2d, 1280, false));
        assert!(is_linear_buffer_clear_candidate(&rt_2d, 1280, true));

        let mut cmd = Maxwell3dClearSnapshot {
            rt_index: 0,
            layer: 0,
            rt: None,
            zeta: None,
            clear_color: [0.0; 4],
            clear_color_bits: [0xDEAD_BEEF, 0, 0, 0],
            clear_depth: 1.0,
            clear_stencil: 0,
            clear_r: true,
            clear_g: true,
            clear_b: true,
            clear_a: true,
            clear_z: false,
            clear_s: false,
            scissor: None,
            window_origin: viberden_gpu_core::maxwell::Maxwell3dWindowOrigin::default(),
            surface_clip: viberden_gpu_core::maxwell::Maxwell3dSurfaceClip::default(),
            framebuffer_srgb: false,
        };
        assert_eq!(
            pack_linear_4bpp_clear_word(MaxwellRtFormat::R32Uint, &cmd),
            Ok(0xDEAD_BEEF)
        );
        assert_eq!(
            pack_linear_4bpp_clear_word(MaxwellRtFormat::A8B8G8R8Unorm, &cmd),
            Ok(0)
        );
        assert_eq!(
            pack_linear_4bpp_clear_word(MaxwellRtFormat::A8B8G8R8Srgb, &cmd),
            Ok(0)
        );
        assert_eq!(
            pack_linear_4bpp_clear_word(MaxwellRtFormat::A8R8G8B8Srgb, &cmd),
            Ok(0)
        );
        cmd.clear_color = [1.0, 0.0, 0.0, 1.0];
        assert_eq!(
            pack_linear_4bpp_clear_word(MaxwellRtFormat::A8B8G8R8Unorm, &cmd),
            Ok(0xFF00_00FF)
        );
        // `A8R8G8B8` maps to `B8G8R8A8` in memory (blue in byte 0, red in byte 2).
        assert_eq!(
            pack_linear_4bpp_clear_word(MaxwellRtFormat::A8R8G8B8Unorm, &cmd),
            Ok(0xFFFF_0000)
        );
        cmd.clear_color = [0.0; 4];
        assert_eq!(
            pack_linear_4bpp_clear_word(MaxwellRtFormat::A8B8G8R8Uint, &cmd),
            Err(LinearClearPackReject::Value)
        );
        cmd.clear_color_bits = [1, 2, 3, 255];
        assert_eq!(
            pack_linear_4bpp_clear_word(MaxwellRtFormat::A8B8G8R8Uint, &cmd),
            Ok(u32::from_le_bytes([1, 2, 3, 255]))
        );
        cmd.clear_color_bits = [(-1i32).cast_unsigned(), 0, 127, (-128i32).cast_unsigned()];
        assert_eq!(
            pack_linear_4bpp_clear_word(MaxwellRtFormat::A8B8G8R8Sint, &cmd),
            Ok(u32::from_le_bytes([0xFF, 0x00, 0x7F, 0x80]))
        );
        cmd.clear_color_bits = [0xDEAD_BEEF, 0, 0, 0];
        cmd.clear_color = [0.5, 0.0, 0.0, 1.0];
        assert_eq!(
            pack_linear_4bpp_clear_word(MaxwellRtFormat::A8B8G8R8Unorm, &cmd),
            Err(LinearClearPackReject::Value)
        );
        assert_eq!(
            pack_linear_4bpp_clear_word(MaxwellRtFormat::A8B8G8R8Srgb, &cmd),
            Err(LinearClearPackReject::Value)
        );
        assert_eq!(
            pack_linear_4bpp_clear_word(MaxwellRtFormat::R32Float, &cmd),
            Ok(0.5_f32.to_bits())
        );
        assert_eq!(
            pack_linear_4bpp_clear_word(MaxwellRtFormat::R16Float, &cmd),
            Err(LinearClearPackReject::Format)
        );
    }

    #[test]
    #[expect(clippy::too_many_lines, reason = "one scene, step by step")]
    fn linear_clear_overlay_write_and_draw_bounce_keep_exact_bytes() {
        use std::sync::Arc;
        use viberden_gpu_core::maxwell::GpuMemoryReader;
        use viberden_types::{ContentEpoch, PageIndex};

        struct MemBus {
            ram: Vec<u8>,
            base: u64,
            write_ep: u64,
            armed_ep: u64,
            page_ep: ContentEpoch,
        }
        impl GpuMemoryReader for MemBus {
            fn read_gpu(&mut self, gpu_va: GpuVAddr, dst: &mut [u8]) -> Result<(), GpuExecError> {
                let off = usize::try_from(gpu_va.get().saturating_sub(self.base)).unwrap();
                let src = self.ram.get(off..off.saturating_add(dst.len())).ok_or(
                    GpuExecError::UnmappedGpuVa {
                        gpu_va,
                        len: ByteLen::new(dst.len() as u64),
                    },
                )?;
                dst.copy_from_slice(src);
                Ok(())
            }
        }
        impl GpuMemoryBus for MemBus {
            fn write_gpu(&mut self, gpu_va: GpuVAddr, src: &[u8]) -> Result<(), GpuExecError> {
                let off = usize::try_from(gpu_va.get().saturating_sub(self.base)).unwrap();
                let dst = self.ram.get_mut(off..off.saturating_add(src.len())).ok_or(
                    GpuExecError::UnmappedGpuVa {
                        gpu_va,
                        len: ByteLen::new(src.len() as u64),
                    },
                )?;
                dst.copy_from_slice(src);
                self.write_ep = self.write_ep.saturating_add(1);
                Ok(())
            }
            fn increment_syncpoint(&mut self, _id: u32) -> Result<(), GpuExecError> {
                Ok(())
            }
            fn gpu_ticks(&self) -> u64 {
                0
            }
            fn global_write_epoch(&self) -> Option<u64> {
                Some(self.write_ep)
            }
            fn armed_invalidation_epoch(&self) -> Option<u64> {
                Some(self.armed_ep)
            }
            fn gmmu_mapping_generation(&self) -> Option<u64> {
                Some(1)
            }
            fn host_mapping_epoch(&self) -> Option<u64> {
                Some(1)
            }
            fn resolve_gpu_physical_ranges(
                &self,
                gpu_va: GpuVAddr,
                len: ByteLen,
                out: &mut Vec<(u64, u64)>,
            ) -> Result<(), GpuExecError> {
                let start = gpu_va.get();
                let end = start.saturating_add(len.get());
                let ram_end = self.base.saturating_add(self.ram.len() as u64);
                if start < self.base || end > ram_end {
                    return Err(GpuExecError::UnmappedGpuVa { gpu_va, len });
                }
                out.push((start, len.get()));
                Ok(())
            }
            fn arm_ro_gpu_range(
                &mut self,
                gpu_va: GpuVAddr,
                len: ByteLen,
            ) -> Result<Option<Vec<(PageIndex, ContentEpoch)>>, GpuExecError> {
                let first = gpu_va.get() >> 12;
                let last = gpu_va.get().saturating_add(len.get().saturating_sub(1)) >> 12;
                Ok(Some(
                    (first..=last)
                        .map(|p| (PageIndex::new(p), self.page_ep))
                        .collect(),
                ))
            }
            fn validate_gpu_page_epochs(&self, stamps: &[(PageIndex, ContentEpoch)]) -> bool {
                stamps.iter().all(|&(_, ep)| ep == self.page_ep)
            }
            fn validate_gpu_page_mapping(
                &self,
                _base: GpuVAddr,
                _len: ByteLen,
                _stamps: &[(PageIndex, ContentEpoch)],
            ) -> bool {
                true
            }
            fn discard_gpu_image_producer(&mut self, _image_id: u64) -> Result<(), GpuExecError> {
                Ok(())
            }
        }

        let base = 0x10_0000_u64;
        let mut bus = MemBus {
            ram: vec![0x11u8; 0x4000],
            base,
            write_ep: 1,
            armed_ep: 1,
            page_ep: ContentEpoch::new(1),
        };
        let dirty_ssbos = Arc::new(crate::maxwell_3d_sink::dirty_ssbo::DirtySsboIndex::default());
        let mut cache = crate::maxwell_3d_sink::ssbo_cache::SsboContentCache {
            dirty_ssbos: Arc::clone(&dirty_ssbos),
            retain_host_bytes: true,
            ..Default::default()
        };
        let (sb, _) = cache
            .get_or_probe_for_access(
                base,
                BindingReach::exactly(0x4000),
                16,
                true,
                None,
                None,
                &mut bus,
            )
            .unwrap();
        let cid = sb.content_id;
        assert!(cid != 0);
        // Simulate a linear SSBO fill over [0x1000..0x2000) followed by a CPU overlay write at 0x1200.
        let mut filled = vec![0xCCu8; 0x1000];
        dirty_ssbos.insert_dirty_spans(
            base,
            cid,
            1,
            &[(0x1000, 0x2000)],
            &[(0x1000, 0x2000)],
            &[(0, base, 0x4000)],
        );
        cache.mark_entry_gpu_dirty(base, cid);
        assert!(dirty_ssbos.try_record_overlays(&[(base + 0x1200, &[0x55, 0x66, 0x77, 0x88])]));
        // Flushing pending overlays before compute read / landing produces merged bytes.
        cache.flush_pending_cpu_overlays_for(base, cid);
        let updates = cache.take_pending_updates();
        let patch = updates
            .iter()
            .find_map(|u| match u {
                crate::maxwell_3d::ResidentSsboUpdate::Patch {
                    content_id,
                    patches,
                    ..
                } if *content_id == cid => Some(patches.as_slice()),
                _ => None,
            })
            .expect("expected CPU overlay patch for dirty SSBO");
        for (off, data) in patch {
            let rel = usize::try_from(*off).unwrap().saturating_sub(0x1000);
            if let Some(dst) = filled.get_mut(rel..rel.saturating_add(data.len())) {
                dst.copy_from_slice(data);
            }
        }
        assert_eq!(&filled[0..4], &[0xCC, 0xCC, 0xCC, 0xCC]);
        assert_eq!(&filled[0x200..0x204], &[0x55, 0x66, 0x77, 0x88]);
        assert_eq!(&filled[0x204..0x208], &[0xCC, 0xCC, 0xCC, 0xCC]);

        // Simulate subsequent draw bounce-back landing the dirty SSBO to guest RAM.
        let landed = dirty_ssbos.take_overlapping_phys(&[(base + 0x1000, 0x1000)]);
        assert!(!landed.records.is_empty());
        bus.write_gpu(GpuVAddr::new(base + 0x1000), &filled)
            .unwrap();
        let mut readback = [0u8; 4];
        bus.read_gpu(GpuVAddr::new(base + 0x1200), &mut readback)
            .unwrap();
        assert_eq!(readback, [0x55, 0x66, 0x77, 0x88]);
        bus.read_gpu(GpuVAddr::new(base + 0x1000), &mut readback)
            .unwrap();
        assert_eq!(readback, [0xCC, 0xCC, 0xCC, 0xCC]);
    }
}
