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
use viberden_types::{ByteLen, ContentEpoch, GpuVAddr, PageIndex};

use super::VkMaxwell3dSink;
use super::residency::build_fermi2d_resident_key;
use super::worker::{ActiveSessionKey, WorkerMsg, WorkerResidentBlit2dReq};
use crate::fermi_2d_sink::{
    compute_fermi2d_blit_regions, map_fermi2d_format_to_vk, read_fermi2d_surface_layer,
    read_fermi2d_surface_layer_with_gob_swap, write_fermi2d_surface_layer,
};
use crate::maxwell_3d::Vk3dPerfAtomics;
use crate::maxwell_3d_state::Maxwell3dSampleCount;
use crate::resident_surfaces::{
    ResidentSurfaceKey, ResidentSurfacePackingMeta, normalize_phys_ranges, ranges_overlap,
};

impl VkMaxwell3dSink {
    /// Executes `op` GPU-to-GPU over [`ResidentSurfaceTable`] when eligible, returning `Ok(true)`,
    /// or `Ok(false)` to fall back to the standalone 2D path.
    #[expect(
        clippy::too_many_lines,
        reason = "orchestrates resident 2D blit with alias pre-landing, RO arming, and Verify oracle"
    )]
    pub fn try_resident_blit_2d(
        &mut self,
        op: &Maxwell2dBlitOp,
        bus: &mut dyn GpuMemoryBus,
    ) -> Result<bool, GpuExecError> {
        let t_rblit = Instant::now();
        self.step_rdc_capture();
        if !self.can_execute_resident_2d_blit(op) {
            return Ok(false);
        }
        let Some((src_offsets, dst_offsets)) = compute_fermi2d_blit_regions(op)? else {
            return Ok(true);
        };
        let (mut src_vk_format, src_bpp) = map_fermi2d_format_to_vk(op.src.format)?;
        let (mut dst_vk_format, dst_bpp) = map_fermi2d_format_to_vk(op.dst.format)?;
        let (mut src_key, src_footprint) = build_fermi2d_resident_key(
            &op.src,
            src_vk_format,
            src_bpp,
            &mut self.phys_range_cache,
            bus,
        )?;
        let (mut dst_key, dst_footprint) = build_fermi2d_resident_key(
            &op.dst,
            dst_vk_format,
            dst_bpp,
            &mut self.phys_range_cache,
            bus,
        )?;

        let target = ActiveSessionKey::single(
            dst_key.width.max(1),
            dst_key.height.max(1),
            MaxwellRtFormat::A8B8G8R8Unorm,
            None,
            Maxwell3dSampleCount::S1,
        );
        let mut snapshots = self.query_resident_surfaces(&target)?;
        let is_verify_blit = self.config.residency_mode == GpuResidencyMode::Verify;
        let dst_full_overwrite = dst_offsets[0].x == 0
            && dst_offsets[0].y == 0
            && dst_offsets[1].x == i32::try_from(op.dst.width).unwrap_or(-1)
            && dst_offsets[1].y == i32::try_from(op.dst.height).unwrap_or(-1);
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
        if !is_verify_blit
            && src_vk_format == vk::Format::R32_SFLOAT
            && !ranges_overlap(&src_key.phys_ranges, &dst_key.phys_ranges)
            && let Some(depth_snap) = snapshots.iter().find(|s| {
                s.dirty_on_gpu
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
                && !snapshots
                    .iter()
                    .any(|s| s.key == dst_key && !s.key.is_depth_stencil);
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
            && src_vk_format == dst_vk_format
            && !src_is_depth_copy
            && !ranges_overlap(&src_key.phys_ranges, &dst_key.phys_ranges)
            && !snapshots.iter().any(|s| s.key == src_key)
            && let Some(src_alias) = snapshots.iter().find(|s| {
                s.dirty_on_gpu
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
                let dst_other_fmt = snapshots
                    .iter()
                    .any(|s| s.key == dst_key && s.base_format != src_alias.base_format);
                if !dst_other_fmt {
                    dst_key.canonical_format = src_alias.key.canonical_format;
                    dst_vk_format = src_alias.base_format;
                }
            }
        }
        let distinct_overlap =
            src_key != dst_key && ranges_overlap(&src_key.phys_ranges, &dst_key.phys_ranges);
        let resident_format = |key: &ResidentSurfaceKey| {
            snapshots
                .iter()
                .find(|s| &s.key == key)
                .map(|s| s.base_format)
        };
        let (src_resident, dst_resident) = (resident_format(&src_key), resident_format(&dst_key));
        // A 1:1 copy between sRGB/UNORM aliases stays resident as a raw image copy.
        let format_mismatch = (src_resident.is_some_and(|f| f != src_vk_format)
            || dst_resident.is_some_and(|f| f != dst_vk_format))
            && !crate::maxwell_3d::resident_blit_is_raw_alias_copy(
                &src_offsets,
                &dst_offsets,
                [(src_vk_format, src_resident), (dst_vk_format, dst_resident)],
            );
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
                .land_handle()
                .land_overlapping_phys_ranges(&overlap_phys, bus)?;
            if landed > 0 {
                self.perf.land_rblit_calls.fetch_add(1, Ordering::Relaxed);
            }
            return Ok(false);
        }
        let target_keys = [
            (&src_key, false),
            (&dst_key, dst_full_overwrite && !is_verify_blit),
        ];
        let superseded_image_ids =
            self.pre_land_for_resident_keys(&target_keys, &mut snapshots, &target, bus)?;
        if !superseded_image_ids.is_empty() {
            self.cached_mirror_epoch = 0;
        }

        let src_snap = snapshots.iter().find(|s| s.key == src_key);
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
        let mut src_page_stamps: Arc<[(PageIndex, ContentEpoch)]> = Arc::from([]);
        let initial_src = if src_hit {
            self.resident_rt_hits.fetch_add(1, Ordering::Relaxed);
            None
        } else {
            self.resident_rt_misses.fetch_add(1, Ordering::Relaxed);
            if let Ok(Some(stamps)) =
                bus.arm_ro_gpu_range(op.src.address, ByteLen::new(src_footprint))
            {
                src_page_stamps = Arc::from(stamps);
            }
            Some(read_fermi2d_surface_layer_with_gob_swap(
                &op.src,
                src_bpp,
                self.config.turing_gob_swap,
                bus,
            )?)
        };
        let src_region_write_epoch = if src_hit {
            None
        } else {
            bus.region_write_epoch_for_gpu_range(op.src.address, ByteLen::new(src_footprint))
        };

        let dst_snap = snapshots.iter().find(|s| s.key == dst_key);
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
        let mut dst_page_stamps: Arc<[(PageIndex, ContentEpoch)]> = Arc::from([]);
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
                if let Ok(Some(stamps)) =
                    bus.arm_ro_gpu_range(op.dst.address, ByteLen::new(dst_footprint))
                {
                    dst_page_stamps = Arc::from(stamps);
                }
                Some(read_fermi2d_surface_layer_with_gob_swap(
                    &op.dst,
                    dst_bpp,
                    self.config.turing_gob_swap,
                    bus,
                )?)
            }
        };
        let dst_region_write_epoch = if dst_hit {
            None
        } else {
            bus.region_write_epoch_for_gpu_range(op.dst.address, ByteLen::new(dst_footprint))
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
            })
        };
        let src_packing_meta = if src_is_depth_copy {
            fermi2d_to_z32_meta(&op.src, src_footprint)?
        } else {
            ResidentSurfacePackingMeta::Fermi2d {
                surface: op.src,
                bpp_bytes: src_bpp,
            }
        };
        let dst_packing_meta = if dst_is_depth_copy {
            fermi2d_to_z32_meta(&op.dst, dst_footprint)?
        } else {
            ResidentSurfacePackingMeta::Fermi2d {
                surface: op.dst,
                bpp_bytes: dst_bpp,
            }
        };
        let req = Box::new(WorkerResidentBlit2dReq {
            target,
            src_key,
            src_vk_format,
            initial_src,
            src_packing_meta,
            src_region_write_epoch,
            src_page_stamps,
            dst_key,
            dst_vk_format,
            initial_dst,
            dst_packing_meta,
            dst_region_write_epoch,
            dst_page_stamps,
            src_offsets,
            dst_offsets,
            filter,
            force_flush: is_verify,
        });
        let dst_already_dirty = dst_snap.is_some_and(|s| s.dirty_on_gpu);
        if !is_verify && dst_already_dirty {
            self.check_async_error()?;
            self.send_async_worker_msg(WorkerMsg::ResidentBlit2dAsync { req })?;
            self.resident_2d_blits.fetch_add(1, Ordering::Relaxed);
            self.resident_write_seq = self.resident_write_seq.wrapping_add(1);
            if let Some(ref mut heap) = self.cached_bindless_heap {
                heap.mark_crop_dirty_for_ranges(&dst_phys);
            }
            Vk3dPerfAtomics::add_ns(&self.perf.rblit_ns, t_rblit);
            return Ok(true);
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
        let t_rblit_w = Instant::now();
        let Some((dst_img_id, _dst_gen, newly_dirty, _dirty_count)) =
            self.finish_worker_reply(reply_rx.recv())?
        else {
            Vk3dPerfAtomics::add_ns(&self.perf.worker_wait_ns, t_rblit_w);
            let mut overlap_phys =
                Vec::with_capacity(src_phys.len().saturating_add(dst_phys.len()));
            overlap_phys.extend_from_slice(&src_phys);
            overlap_phys.extend_from_slice(&dst_phys);
            normalize_phys_ranges(&mut overlap_phys);
            let landed = self
                .land_handle()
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
        Vk3dPerfAtomics::add_ns(&self.perf.worker_wait_ns, t_rblit_w);
        Vk3dPerfAtomics::add_ns(&self.perf.rblit_ns, t_rblit);
        if newly_dirty {
            let work_seq = self.next_work_seq();
            bus.mark_gpu_image_producer_ranges(dst_img_id, &dst_phys, work_seq)?;
        }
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
                fn timestamp_ns(&self) -> u64 {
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
            if exact_sink.blit_2d(op, &mut vbus).is_ok() {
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
