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
use super::worker::{
    ActiveSessionKey, OptimisticSurfaceSync, WorkerMsg, WorkerResidentClearColorReq,
    WorkerResidentClearZetaReq,
};
use crate::maxwell_3d::{
    Maxwell3dClearColor, ResidentSurfaceSnapshot, Vk3dPerfAtomics, map_rt_format_to_vk,
};
use crate::maxwell_3d_state::{Maxwell3dSampleCount, MaxwellDepthFormat};
use crate::resident_surfaces::{ResidentSurfaceKey, ranges_overlap};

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
                Some(build_rt_resident_key(
                    &rt,
                    fmt,
                    DrawnLayers::First,
                    &mut self.phys_range_cache,
                    bus,
                )?)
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
                host_depth_fmt.to_vk(),
                DrawnLayers::First,
                &mut self.phys_range_cache,
                bus,
            )?)
        } else {
            None
        };
        let superseded_image_ids = {
            let mut target_keys = Vec::new();
            if let Some(ref surface) = pre_color_key {
                target_keys.push((&surface.key, is_full_rect));
            }
            if let Some(TargetSurface { ref key, .. }) = pre_zeta_key {
                let full_zeta_clear = is_full_rect
                    && clear_depth.is_some()
                    && (key.zeta_guest_format == Some(0x0A) || clear_stencil.is_some());
                target_keys.push((key, full_zeta_clear));
            }
            self.pre_land_for_resident_keys(&target_keys, &mut snapshots, &target, bus)?
        };

        let mut color_req: Option<Box<WorkerResidentClearColorReq>> = None;
        let mut color_key_for_verify: Option<(ResidentSurfaceKey, Maxwell3dClearColor)> = None;

        if let (Some(rt), Some(fmt), Some(surface)) = (rt_opt, format_opt, pre_color_key) {
            let TargetSurface {
                key,
                footprint,
                packing,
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
                let snap = snapshots.iter().find(|s| s.key == key);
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
                let mut page_stamps = Vec::new();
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
                        if let Ok(Some(stamps)) =
                            bus.arm_ro_gpu_range(rt.address, ByteLen::new(footprint))
                        {
                            page_stamps = stamps;
                        }
                        Some(read_rt_pixels_from_bus_gob_swap(
                            &rt,
                            self.config.turing_gob_swap,
                            bus,
                        )?)
                    }
                };
                let vk_format = map_rt_format_to_vk(fmt);
                let region_write_epoch = if is_hit {
                    None
                } else {
                    bus.region_write_epoch_for_gpu_range(rt.address, ByteLen::new(footprint))
                };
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
                    page_stamps: Arc::from(page_stamps),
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
            } = surface;
            let zeta = cmd
                .zeta
                .ok_or(GpuExecError::InvalidSurface("maxwell3d_missing_zeta"))?;
            let zfmt = decode_supported_zeta_format(zeta.format)?;
            let host_depth_fmt = map_zeta_host_depth(zfmt)?;
            let snap = snapshots.iter().find(|s| s.key == key);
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
            let mut page_stamps = Vec::new();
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
                    if let Ok(Some(stamps)) =
                        bus.arm_ro_gpu_range(zeta.address, ByteLen::new(footprint))
                    {
                        page_stamps = stamps;
                    }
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
            let region_write_epoch = if is_hit {
                None
            } else {
                bus.region_write_epoch_for_gpu_range(zeta.address, ByteLen::new(footprint))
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
                page_stamps: Arc::from(page_stamps),
                pre_assigned_image_id: None,
            }));
        }

        let color_phys = color_req.as_ref().map(|c| c.key.phys_ranges.clone());
        let zeta_phys = zeta_req.as_ref().map(|z| z.key.phys_ranges.clone());

        let force_flush = self.config.residency_mode == GpuResidencyMode::Verify;
        let color_already_dirty = color_req
            .as_ref()
            .is_none_or(|c| snapshots.iter().any(|s| s.key == c.key && s.dirty_on_gpu));
        let zeta_already_dirty = zeta_req
            .as_ref()
            .is_none_or(|z| snapshots.iter().any(|s| s.key == z.key && s.dirty_on_gpu));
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
            && Arc::ptr_eq(&snapshots, &self.mirror.snapshots)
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
                let existing = self
                    .mirror
                    .by_key
                    .get(&c.key)
                    .and_then(|&idx| snapshots.get(idx));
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
                    for s in snapshots.iter() {
                        if !s.dirty_on_gpu
                            && s.key != c.key
                            && ranges_overlap(&s.key.phys_ranges, &c.key.phys_ranges)
                            && !removed_ids.contains(&s.image_id)
                        {
                            removed_ids.push(s.image_id);
                        }
                    }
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
                let existing = self
                    .mirror
                    .by_key
                    .get(&z.key)
                    .and_then(|&idx| snapshots.get(idx));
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
                    for s in snapshots.iter() {
                        if !s.dirty_on_gpu
                            && s.key != z.key
                            && ranges_overlap(&s.key.phys_ranges, &z.key.phys_ranges)
                            && !removed_ids.contains(&s.image_id)
                        {
                            removed_ids.push(s.image_id);
                        }
                    }
                    let new_id = self.alloc_image_id();
                    z.pre_assigned_image_id = Some(new_id);
                    let base_format = match z.depth_format {
                        MaxwellDepthFormat::D32SfloatS8Uint => ash::vk::Format::D32_SFLOAT_S8_UINT,
                        MaxwellDepthFormat::D24UnormS8Uint => {
                            if self.d24_unorm_s8_supported.load(Ordering::Acquire) {
                                ash::vk::Format::D24_UNORM_S8_UINT
                            } else {
                                ash::vk::Format::D32_SFLOAT_S8_UINT
                            }
                        }
                    };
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
                if let Err(err) = bus.mark_gpu_image_producer_ranges(*img_id, phys, work_seq) {
                    self.dirty_surfaces.retire_pre_marks(pre_seq);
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
                self.dirty_surfaces.retire_pre_marks(pre_seq);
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
            bus.mark_gpu_image_producer_ranges(img_id, &phys, work_seq)?;
        }
        if let (Some((img_id, _, true)), Some(phys)) = (zeta_id, zeta_phys) {
            bus.mark_gpu_image_producer_ranges(img_id, &phys, work_seq)?;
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
