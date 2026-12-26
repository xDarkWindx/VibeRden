//! Render target and depth clears.

use std::sync::atomic::Ordering;
use std::sync::{Arc, mpsc};

use viberden_gpu_core::maxwell::{
    BlockLinearRuns, GpuExecError, GpuMemoryBus, Maxwell3dClearSnapshot, Maxwell3dRenderTarget,
    Maxwell3dSurfaceLayout,
};
use viberden_hw_spec::maxwell::{MaxwellRtFormat, RenderTargetNumericClass};
use viberden_policy::GpuResidencyMode;
use viberden_types::{ByteLen, GpuVAddr};

use super::VkMaxwell3dSink;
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
    Maxwell3dClearColor, ResidentSurfaceSnapshot, SurfaceList, Vk3dPerfAtomics,
    map_rt_format_to_vk,
};
use crate::maxwell_3d_state::Maxwell3dSampleCount;
use crate::resident_surfaces::{ResidentSurfaceKey, ranges_overlap};

/// Packs a 4-bpp linear clear value into a 32-bit `vkCmdFillBuffer` word when exact.
pub(super) fn pack_linear_4bpp_clear_word(
    fmt: MaxwellRtFormat,
    cmd: &Maxwell3dClearSnapshot,
) -> Option<u32> {
    match fmt {
        MaxwellRtFormat::R32Uint | MaxwellRtFormat::R32Sint => cmd.clear_color_bits.first().copied(),
        MaxwellRtFormat::R32Float => cmd.clear_color.first().copied().map(f32::to_bits),
        MaxwellRtFormat::A8B8G8R8Unorm
        | MaxwellRtFormat::A8B8G8R8Srgb
        | MaxwellRtFormat::X8B8G8R8Unorm
        | MaxwellRtFormat::X8B8G8R8Srgb
        | MaxwellRtFormat::A8R8G8B8Unorm
        | MaxwellRtFormat::A8R8G8B8Srgb
        | MaxwellRtFormat::X8R8G8B8Unorm
        | MaxwellRtFormat::X8R8G8B8Srgb => (cmd.clear_color == [0.0; 4]).then_some(0),
        MaxwellRtFormat::A8B8G8R8Uint | MaxwellRtFormat::A8B8G8R8Sint => {
            (cmd.clear_color_bits == [0; 4]).then_some(0)
        }
        _ => None,
    }
}

/// Returns `true` for contiguous linear 4-bpp strips that represent buffer clears (e.g.
/// `nvnCommandBufferClearBuffer` lowered to a 1D strip, 4096-texel tiled clear, or a range
/// already tracked inside `SsboContentCache`).
pub(super) fn is_linear_buffer_clear_candidate(
    rt: &Maxwell3dRenderTarget,
    pixel_width: u32,
    overlaps_ssbo_cache: bool,
) -> bool {
    rt.layout == Maxwell3dSurfaceLayout::Linear
        && u64::from(rt.width) == u64::from(pixel_width).saturating_mul(4)
        && (rt.height == 1 || pixel_width == 4096 || overlaps_ssbo_cache)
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
    #[expect(
        clippy::too_many_lines,
        reason = "resident clear path handles color RT and/or ZETA with optional Verify oracle check"
    )]
    pub(super) fn resident_clear(
        &mut self,
        cmd: &Maxwell3dClearSnapshot,
        bus: &mut dyn GpuMemoryBus,
    ) -> Result<(), GpuExecError> {
        let t_rclear = self.perf.start_timer();
        let req_mask = clear_color_mask(cmd);
        let any_color = req_mask != 0;
        let any_ds = cmd.clear_z || cmd.clear_s;
        if !any_color && !any_ds {
            return Ok(());
        }
        let clear_depth = cmd.clear_z.then_some(cmd.clear_depth);
        let clear_stencil = cmd.clear_s.then_some(cmd.clear_stencil.to_le_bytes()[0]);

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
        let mut snapshots = self.query_resident_surfaces(&target)?;

        let pre_color_key = if let (Some(rt), Some(fmt)) = (rt_opt, format_opt) {
            let physical_mask = fmt.physical_channel_mask();
            let effective_mask = req_mask & physical_mask;
            if effective_mask != 0 {
                if effective_mask != physical_mask {
                    return self.exact_clear(cmd, bus);
                }
                let surface = build_rt_resident_key(
                    &rt,
                    fmt,
                    DrawnLayers::First,
                    &mut self.phys_range_cache,
                    bus,
                )?;
                if !any_ds
                    && is_full_rect
                    && self.try_clear_linear_as_ssbo(
                        &rt,
                        pixel_width,
                        fmt,
                        cmd,
                        &surface.key,
                        &mut snapshots,
                        &target,
                        bus,
                    )?
                {
                    Vk3dPerfAtomics::add_ns_opt(&self.perf.clear_ns, t_rclear);
                    return Ok(());
                }
                Some(surface)
            } else {
                None
            }
        } else {
            None
        };
        let pre_zeta_key = if any_ds {
            let zeta = cmd
                .zeta
                .ok_or(GpuExecError::InvalidSurface("maxwell3d_missing_zeta"))?;
            let zfmt = decode_supported_zeta_format(zeta.format)?;
            let host_depth_fmt = map_zeta_host_depth(zfmt)?;
            Some(build_zeta_resident_key(
                &zeta,
                host_depth_fmt,
                DrawnLayers::First,
                &mut self.phys_range_cache,
                bus,
            )?)
        } else {
            None
        };
        let mut ssbo_overlap_ranges: Vec<(u64, u64)> = Vec::new();
        if self.dirty_ssbos.count() > 0 {
            if let Some(ref surface) = pre_color_key
                && self.dirty_ssbos.overlaps_phys(&surface.key.phys_ranges)
            {
                ssbo_overlap_ranges.extend_from_slice(&surface.key.phys_ranges);
            }
            if let Some(ref surface) = pre_zeta_key
                && self.dirty_ssbos.overlaps_phys(&surface.key.phys_ranges)
            {
                ssbo_overlap_ranges.extend_from_slice(&surface.key.phys_ranges);
            }
        }
        if !ssbo_overlap_ranges.is_empty() {
            let landed = self.cached_land_handle.readback_overlapping_dirty_ssbos(
                "target",
                &ssbo_overlap_ranges,
                false,
            )?;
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
                        .map(|(producer_id, _, phys_segments, spans)| {
                            super::handles::EarlySsboLandItem {
                                producer_id: *producer_id,
                                phys_segments: phys_segments.as_ref(),
                                spans: spans.as_slice(),
                                max_work_seq: u64::MAX,
                            }
                        })
                        .collect();
                    // `commit_ssbo_producer_landing_batch` legitimately returns `false` when an
                    // async early-land already cleared/superseded that producer's extent.
                    let _ = cb(&items)?;
                }
                landed.commit::<GpuExecError>(|_| Ok(()))?;
            } else {
                landed.commit(|(producer_id, _, phys_segments, spans)| {
                    let mut paddr_writes: Vec<(u64, &[u8])> = Vec::with_capacity(spans.len());
                    for (span_off, data) in spans {
                        if data.is_empty() {
                            continue;
                        }
                        let mut cur_off = *span_off as u64;
                        let mut rem: &[u8] = data.as_slice();
                        for &(seg_start, seg_paddr, seg_len) in phys_segments.iter() {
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
                    let _ = bus.land_gpu_image_producer_ranges(*producer_id, &paddr_writes, true)?;
                    Ok::<(), GpuExecError>(())
                })?;
            }
            self.ssbo_content_cache.sync_landed_ssbos(bus);
        }
        let superseded_image_ids = {
            let mut target_keys = Vec::new();
            if let Some(ref surface) = pre_color_key {
                target_keys.push(surface.next(is_full_rect));
            }
            if let Some(ref surface) = pre_zeta_key {
                let full_zeta_clear = is_full_rect
                    && clear_depth.is_some()
                    && (surface.key.zeta_guest_format == Some(0x0A) || clear_stencil.is_some());
                target_keys.push(surface.next(full_zeta_clear));
            }
            self.pre_land_for_resident_keys(&target_keys, &mut snapshots, &target, bus)?
                .superseded
        };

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
                let (mut region_write_epoch, mut page_stamps) = (None, Arc::from([]));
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
            let zeta = cmd
                .zeta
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
            let (mut region_write_epoch, mut page_stamps) = (None, Arc::from([]));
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

        let force_flush = self.config.residency_mode == GpuResidencyMode::Verify;
        let surfaces = self.mirror.surfaces(&snapshots);
        let color_already_dirty = color_req
            .as_ref()
            .is_none_or(|c| surfaces.get(&c.key).is_some_and(|s| s.dirty_on_gpu));
        let zeta_already_dirty = zeta_req
            .as_ref()
            .is_none_or(|z| surfaces.get(&z.key).is_some_and(|s| s.dirty_on_gpu));
        self.mark_written_again(
            color_req
                .iter()
                .map(|color| &color.key)
                .chain(zeta_req.iter().map(|zeta| &zeta.key)),
            &snapshots,
            bus,
        )?;
        if !force_flush && color_already_dirty && zeta_already_dirty {
            self.check_async_error()?;
            self.send_async_worker_msg(WorkerMsg::ResidentClearAsync {
                target,
                color: color_req,
                zeta: zeta_req,
                optimistic_sync: None,
            })?;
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
                        next.page_stamps = Arc::from([]);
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
                    newly_dirty_producers.push((img_id, Arc::clone(&c.key.phys_ranges)));
                    pre_mark_ranges.extend_from_slice(&c.key.phys_ranges);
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
                        next.page_stamps = Arc::from([]);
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
                    newly_dirty_producers.push((img_id, Arc::clone(&z.key.phys_ranges)));
                    pre_mark_ranges.extend_from_slice(&z.key.phys_ranges);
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
            let work_seq = self.next_work_seq();
            for (img_id, phys) in &newly_dirty_producers {
                if let Err(err) = self.mark_written(*img_id, phys, work_seq, bus) {
                    self.dirty_surfaces.cancel_pre_mark(pre_seq);
                    self.cached_mirror_epoch = 0;
                    return Err(err);
                }
            }
            for old_id in &superseded_image_ids {
                if color_id_opt != Some(*old_id) && zeta_id_opt != Some(*old_id) {
                    let _ = bus.discard_gpu_image_producer(*old_id);
                }
            }
            let (expected_surface_count, expected_dirty_count) = self
                .apply_optimistic_surface_updates(added_snaps, &removed_ids, added_unknown_storage);
            if let Err(err) = self.send_async_worker_msg(WorkerMsg::ResidentClearAsync {
                target,
                color: color_req,
                zeta: zeta_req,
                optimistic_sync: Some(OptimisticSurfaceSync {
                    pre_mark_seq: pre_seq,
                    expected_surface_count,
                    expected_dirty_count,
                }),
            }) {
                self.dirty_surfaces.cancel_pre_mark(pre_seq);
                self.cached_mirror_epoch = 0;
                return Err(err);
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
        if !superseded_image_ids.is_empty() {
            self.cached_mirror_epoch = 0;
        }
        let (reply_tx, reply_rx) = mpsc::sync_channel(1);
        let send_res = self
            .ensure_worker_flushed()?
            .send(WorkerMsg::ResidentClear {
                target,
                color: color_req,
                zeta: zeta_req,
                force_flush,
                reply: reply_tx,
            });
        if send_res.is_err() {
            self.last_vk_error = Some(String::from("vk_worker_disconnected"));
            return Err(GpuExecError::InvalidSurface("vk_worker_disconnected"));
        }
        let t_rclear_w = self.perf.start_timer();
        let (color_id, zeta_id, _) = self.finish_worker_reply(reply_rx.recv())?;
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

        let work_seq = self.next_work_seq();
        if let (Some((img_id, _, true)), Some(phys)) = (color_id, color_phys) {
            self.mark_written(img_id, &phys, work_seq, bus)?;
        }
        if let (Some((img_id, _, true)), Some(phys)) = (zeta_id, zeta_phys) {
            self.mark_written(img_id, &phys, work_seq, bus)?;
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

    #[expect(
        clippy::too_many_arguments,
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
        if self.config.residency_mode != GpuResidencyMode::Resident
            || rt.layout != Maxwell3dSurfaceLayout::Linear
        {
            return Ok(false);
        }
        let Some(fill_word) = pack_linear_4bpp_clear_word(fmt, cmd) else {
            return Ok(false);
        };
        let va = rt.address.get();
        let footprint = u64::from(rt.width).saturating_mul(u64::from(rt.height));
        if footprint < 4
            || footprint > viberden_shader::MAX_SSBO_BIND_RANGE
            || (footprint & 3) != 0
            || (va & 3) != 0
            || self.mirror.surfaces(snapshots).get(color_key).is_some()
        {
            return Ok(false);
        }
        let overlaps_ssbo = self.ssbo_content_cache.overlaps_any_va(va, footprint);
        if !is_linear_buffer_clear_candidate(rt, pixel_width, overlaps_ssbo) {
            return Ok(false);
        }
        if !self.device_caps_synced {
            self.sync_device_caps(target)?;
        }
        let phys_ranges =
            self.phys_range_cache
                .resolve(rt.address, ByteLen::new(footprint), bus)?;
        if self.dirty_surfaces.overlaps(&phys_ranges) {
            let landed = self
                .cached_land_handle
                .land_overlapping_phys_ranges(&phys_ranges, bus)?;
            if landed > 0 {
                *snapshots = self.query_resident_surfaces(target)?;
                if self.mirror.surfaces(snapshots).get(color_key).is_some() {
                    return Ok(false);
                }
            }
        }
        let align = u64::from(
            self.translate_config
                .device_caps
                .effective_ssbo_offset_align()
                .max(4),
        );
        let align_mask = align.saturating_sub(1);
        let aligned_base = va & !align_mask;
        let sub_off = va & align_mask;
        let needed = sub_off.saturating_add(footprint);
        if needed > viberden_shader::MAX_SSBO_BIND_RANGE {
            return Ok(false);
        }
        self.ssbo_content_cache.sync_landed_ssbos(bus);
        let probed = self.ssbo_content_cache.get_or_probe_for_access(
            aligned_base,
            BindingReach::exactly(needed),
            align,
            true,
            Some(&self.dirty_surfaces),
            Some(&self.perf),
            bus,
        );
        let (bytes, _) = match probed {
            Ok(v) => v,
            Err(GpuExecError::UnmappedGpuVa { .. }) => return Ok(false),
            Err(err) => return Err(err),
        };
        let needed_usize = usize::try_from(needed).unwrap_or(usize::MAX);
        if bytes.content_id == 0 || bytes.len() < needed_usize {
            return Ok(false);
        }
        let entry_base = aligned_base.saturating_sub(bytes.offset as u64);
        let rel_off = va.saturating_sub(entry_base);
        if (rel_off & 3) != 0 {
            return Ok(false);
        }
        let content_id = bytes.content_id;
        // Flush any pending CPU overlays on this window BEFORE recording `vkCmdFillBuffer` so
        // earlier CPU writes outside the filled range stay intact and overlapping ones lose.
        self.ssbo_content_cache
            .flush_pending_cpu_overlays_for(entry_base, content_id);
        let mut early_copies = Vec::new();
        self.register_written_ssbos(
            &[WrittenRange {
                entry_base,
                content_id,
                start: rel_off,
                end: rel_off.saturating_add(footprint),
            }],
            &mut early_copies,
            bus,
        )?;
        let ssbo_updates = self.ssbo_content_cache.take_pending_updates();
        if early_copies.iter().any(crate::maxwell_3d::EarlyCopy::has_bytes) {
            self.eager_ssbo_written_in_submit = true;
        }
        self.check_async_error()?;
        self.send_async_worker_msg(WorkerMsg::FillResidentSsbo {
            target: *target,
            content_id,
            offset: rel_off,
            len: footprint,
            data: fill_word,
            ssbo_updates,
            early_copies,
        })?;
        self.resident_write_seq = self.resident_write_seq.wrapping_add(1);
        if let Some(ref mut heap) = self.cached_bindless_heap {
            heap.mark_crop_dirty_for_ranges(&phys_ranges);
        }
        Ok(true)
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

    fn linear_rt(addr: u64, pixel_width: u32, height: u32, fmt: MaxwellRtFormat) -> Maxwell3dRenderTarget {
        let row_bytes = pixel_width.saturating_mul(4);
        let len = u64::from(row_bytes).saturating_mul(u64::from(height)).max(1);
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

        assert!(is_linear_buffer_clear_candidate(&strip_4096, 4096, false));
        assert!(is_linear_buffer_clear_candidate(&strip_1d, 2048, false));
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
            Some(0xDEAD_BEEF)
        );
        assert_eq!(
            pack_linear_4bpp_clear_word(MaxwellRtFormat::A8B8G8R8Unorm, &cmd),
            Some(0)
        );
        assert_eq!(
            pack_linear_4bpp_clear_word(MaxwellRtFormat::A8B8G8R8Srgb, &cmd),
            Some(0)
        );
        assert_eq!(
            pack_linear_4bpp_clear_word(MaxwellRtFormat::A8R8G8B8Srgb, &cmd),
            Some(0)
        );
        assert_eq!(
            pack_linear_4bpp_clear_word(MaxwellRtFormat::A8B8G8R8Uint, &cmd),
            None
        );
        cmd.clear_color_bits = [0; 4];
        assert_eq!(
            pack_linear_4bpp_clear_word(MaxwellRtFormat::A8B8G8R8Uint, &cmd),
            Some(0)
        );
        cmd.clear_color_bits = [0xDEAD_BEEF, 0, 0, 0];
        cmd.clear_color = [0.5, 0.0, 0.0, 1.0];
        assert_eq!(
            pack_linear_4bpp_clear_word(MaxwellRtFormat::A8B8G8R8Unorm, &cmd),
            None
        );
        assert_eq!(
            pack_linear_4bpp_clear_word(MaxwellRtFormat::A8B8G8R8Srgb, &cmd),
            None
        );
        assert_eq!(
            pack_linear_4bpp_clear_word(MaxwellRtFormat::R32Float, &cmd),
            Some(0.5_f32.to_bits())
        );
    }
}
