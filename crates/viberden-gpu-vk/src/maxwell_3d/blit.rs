//! 2D blits between resident surfaces.

use std::ops::BitOr;

use ash::vk;
use ash::vk::{BufferUsageFlags as BufUse, ImageLayout as Lay, MemoryPropertyFlags as Mpf};

use super::barriers::cmd_resident_surface_barrier;
use super::copy_images::{CopyImageKind, CopyImageShape};
use super::fused_draw::DrawTransient;
use super::perf::Vk3dPerfAtomics;
use super::requests::{ResidentBlit2dReq, ResidentBlit2dResult};
use super::{COLOR_LAYERS, Maxwell3dVkSession, Res, finished_err};
use crate::VkBackendError as E;
use crate::maxwell_3d_state::MaxwellDepthFormat;
use crate::resident_surfaces::ranges_overlap;
use crate::resources::{
    VkBufferEntry, compatible_formats_for, create_2d_image_mutable_with_formats, dev_handles,
};

impl Maxwell3dVkSession {
    pub(crate) fn resident_blit_2d(
        &mut self,
        req: &ResidentBlit2dReq<'_>,
        force_flush: bool,
    ) -> Res<Option<ResidentBlit2dResult>> {
        let t_blit = self.perf.start_timer();
        let res = self.resident_blit_2d_inner(req, force_flush);
        Vk3dPerfAtomics::add_ns_opt(&self.perf.wk_blit_ns, t_blit);
        res
    }

    #[expect(
        clippy::too_many_lines,
        reason = "records GPU-to-GPU vkCmdBlitImage over resident Color RT surfaces with self-overlap guard"
    )]
    fn resident_blit_2d_inner(
        &mut self,
        req: &ResidentBlit2dReq<'_>,
        force_flush: bool,
    ) -> Res<Option<ResidentBlit2dResult>> {
        if !self.pending_surface_clears.is_empty() {
            if force_flush {
                self.flush_all_pending_surface_clears()?;
            } else {
                if let Some(h) = self.resident_surfaces.handle_for_key(&req.src_key) {
                    self.flush_pending_surface_clears_for_handles(&[h])?;
                }
                if let Some(h) = self.resident_surfaces.handle_for_key(&req.dst_key) {
                    self.flush_pending_surface_clears_for_handles(&[h])?;
                }
            }
        }
        if req.src_key != req.dst_key
            && crate::resident_surfaces::ranges_overlap(
                &req.src_key.phys_ranges,
                &req.dst_key.phys_ranges,
            )
        {
            return Ok(None);
        }
        let src_resident = self
            .resident_surfaces
            .get(&req.src_key)
            .map(|e| e.base_format);
        let dst_resident = self
            .resident_surfaces
            .get(&req.dst_key)
            .map(|e| e.base_format);
        let mismatch = src_resident.is_some_and(|f| f != req.src_vk_format)
            || dst_resident.is_some_and(|f| f != req.dst_vk_format);
        let raw_copy = mismatch
            && req.same_guest_format
            && resident_blit_is_raw_alias_copy(
                &req.src_offsets,
                &req.dst_offsets,
                [
                    (req.src_vk_format, src_resident),
                    (req.dst_vk_format, dst_resident),
                ],
            );
        let self_overlap = ranges_overlap(&req.src_key.phys_ranges, &req.dst_key.phys_ranges);
        if mismatch && (!raw_copy || self_overlap) {
            return Ok(None);
        }
        // A raw copy keeps each resident image in the format it was created with.
        let is_depth_copy = req.src_key.is_depth_stencil && req.dst_key.is_depth_stencil;
        let is_depth_to_color = req.src_key.is_depth_stencil && !req.dst_key.is_depth_stencil;
        let src_format = src_resident.unwrap_or(req.src_vk_format);
        let dst_format = dst_resident.unwrap_or(req.dst_vk_format);
        let host_flags = Mpf::HOST_VISIBLE.bitor(Mpf::HOST_COHERENT);
        let mut transient = DrawTransient::empty();

        let dst_full_overwrite = !self_overlap
            && req.dst_offsets[0].x == 0
            && req.dst_offsets[0].y == 0
            && req.dst_offsets[1].x == i32::try_from(req.dst_key.width).unwrap_or(-1)
            && req.dst_offsets[1].y == i32::try_from(req.dst_key.height).unwrap_or(-1);
        let forward_1to1 = req.src_offsets[1].x > req.src_offsets[0].x
            && req.src_offsets[1].y > req.src_offsets[0].y
            && req.dst_offsets[1].x > req.dst_offsets[0].x
            && req.dst_offsets[1].y > req.dst_offsets[0].y
            && req.src_offsets[1].x.abs_diff(req.src_offsets[0].x)
                == req.dst_offsets[1].x.abs_diff(req.dst_offsets[0].x)
            && req.src_offsets[1].y.abs_diff(req.src_offsets[0].y)
                == req.dst_offsets[1].y.abs_diff(req.dst_offsets[0].y);
        if is_depth_copy && !forward_1to1 {
            return Ok(None);
        }
        let is_depth_to_r32_direct_copy =
            is_depth_to_color && forward_1to1 && dst_format == vk::Format::R32_SFLOAT;
        let is_depth_to_color_blit = is_depth_to_color && !is_depth_to_r32_direct_copy;
        let raw_same_bpp_copy = req.same_guest_format
            && !is_depth_copy
            && !is_depth_to_color
            && !self_overlap
            && forward_1to1
            && src_format != dst_format
            && req.src_key.bpp_bytes == req.dst_key.bpp_bytes;

        if is_depth_copy {
            let depth_fmt = MaxwellDepthFormat::D32SfloatS8Uint;
            let mut protected_handles = Vec::new();
            if let Some(h) = self.resident_surfaces.handle_for_key(&req.src_key) {
                protected_handles.push(h);
            }
            if let Some(h) = self.resident_surfaces.handle_for_key(&req.dst_key) {
                protected_handles.push(h);
            }
            self.ensure_resident_zeta_entry_with_id(
                None,
                &req.src_key,
                depth_fmt,
                req.src_packing_meta.clone(),
                req.initial_src.is_some(),
                false,
                &protected_handles,
                req.pre_assigned_src_image_id,
            )?;
            self.ensure_resident_zeta_entry_with_id(
                None,
                &req.dst_key,
                depth_fmt,
                req.dst_packing_meta.clone(),
                req.initial_dst.is_some(),
                dst_full_overwrite,
                &protected_handles,
                req.pre_assigned_dst_image_id,
            )?;
        } else if is_depth_to_color {
            let depth_fmt = MaxwellDepthFormat::D32SfloatS8Uint;
            let mut protected_handles = Vec::new();
            if let Some(h) = self.resident_surfaces.handle_for_key(&req.src_key) {
                protected_handles.push(h);
            }
            if let Some(h) = self.resident_surfaces.handle_for_key(&req.dst_key) {
                protected_handles.push(h);
            }
            self.ensure_resident_zeta_entry_with_id(
                None,
                &req.src_key,
                depth_fmt,
                req.src_packing_meta.clone(),
                req.initial_src.is_some(),
                false,
                &protected_handles,
                req.pre_assigned_src_image_id,
            )?;
            self.ensure_resident_color_entry_with_id(
                None,
                &req.dst_key,
                dst_format,
                req.dst_packing_meta.clone(),
                req.initial_dst.is_some(),
                dst_full_overwrite,
                &protected_handles,
                req.pre_assigned_dst_image_id,
                crate::resident_surfaces::SurfaceOrigin::Blit2d,
            )?;
        } else {
            let mut protected_handles = Vec::new();
            if let Some(h) = self.resident_surfaces.handle_for_key(&req.src_key) {
                protected_handles.push(h);
            }
            if let Some(h) = self.resident_surfaces.handle_for_key(&req.dst_key) {
                protected_handles.push(h);
            }
            self.ensure_resident_color_entry_with_id(
                None,
                &req.src_key,
                src_format,
                req.src_packing_meta.clone(),
                req.initial_src.is_some(),
                false,
                &protected_handles,
                req.pre_assigned_src_image_id,
                crate::resident_surfaces::SurfaceOrigin::Blit2d,
            )?;
            self.ensure_resident_color_entry_with_id(
                None,
                &req.dst_key,
                dst_format,
                req.dst_packing_meta.clone(),
                req.initial_dst.is_some(),
                dst_full_overwrite,
                &protected_handles,
                req.pre_assigned_dst_image_id,
                crate::resident_surfaces::SurfaceOrigin::Blit2d,
            )?;
        }

        let depth_to_r32_buf = if is_depth_to_color {
            let (copy_w, copy_h) = if is_depth_to_r32_direct_copy {
                let [s0, s1] = req.src_offsets;
                (s1.x.abs_diff(s0.x), s1.y.abs_diff(s0.y))
            } else {
                (req.src_key.width, req.src_key.height)
            };
            let buf_bytes = u64::from(copy_w)
                .saturating_mul(u64::from(copy_h))
                .saturating_mul(4)
                .max(4);
            let buf = if let Some(pos) = self
                .depth_to_r32_pool
                .iter()
                .position(|b| b.size_bytes >= buf_bytes)
            {
                self.depth_to_r32_pool.swap_remove(pos)
            } else {
                let ctx = self.context.as_ref().ok_or_else(finished_err)?;
                VkBufferEntry::create(
                    ctx,
                    buf_bytes,
                    BufUse::TRANSFER_DST.bitor(BufUse::TRANSFER_SRC),
                    Mpf::DEVICE_LOCAL,
                    false,
                )?
            };
            let vk_buf = buf.buffer;
            transient.pooled_depth_to_r32_bufs.push(buf);
            Some(vk_buf)
        } else {
            None
        };

        let depth_to_r32_blit_img = if is_depth_to_color_blit {
            let (w, h) = (req.src_key.width, req.src_key.height);
            let pooled = self.take_copy_image(CopyImageShape {
                width: w,
                height: h,
                mip_levels: 1,
                array_layers: 1,
                kind: CopyImageKind::Flat,
                format: vk::Format::R32_SFLOAT,
                sample_count: vk::SampleCountFlags::TYPE_1,
            })?;
            let vk_img = pooled.image;
            transient.pooled_feedback_images.push(pooled);
            Some(vk_img)
        } else {
            None
        };

        let src_upload_buf = if let Some(pixels) = req.initial_src {
            let ctx = self.context.as_ref().ok_or_else(finished_err)?;
            let len = u64::try_from(pixels.len())
                .map_err(|_| E::RecorderStateViolation("fermi2d_upload_size_mismatch"))?;
            let buf = VkBufferEntry::create(ctx, len, BufUse::TRANSFER_SRC, host_flags, false)?;
            buf.write_host(ctx, pixels)?;
            let vk_buf = buf.buffer;
            transient.owned_buffers.push(buf);
            Some(vk_buf)
        } else {
            None
        };

        let dst_upload_buf = if let Some(pixels) = req.initial_dst {
            let ctx = self.context.as_ref().ok_or_else(finished_err)?;
            let len = u64::try_from(pixels.len())
                .map_err(|_| E::RecorderStateViolation("fermi2d_upload_size_mismatch"))?;
            let buf = VkBufferEntry::create(ctx, len, BufUse::TRANSFER_SRC, host_flags, false)?;
            buf.write_host(ctx, pixels)?;
            let vk_buf = buf.buffer;
            transient.owned_buffers.push(buf);
            Some(vk_buf)
        } else {
            None
        };

        let overlap_copy_img = if self_overlap && !is_depth_copy && !is_depth_to_color {
            let ctx = self.context.as_ref().ok_or_else(finished_err)?;
            let compat = compatible_formats_for(req.src_vk_format);
            let (img, mem) = create_2d_image_mutable_with_formats(
                ctx,
                req.src_key.width,
                req.src_key.height,
                req.src_vk_format,
                compat,
                vk::SampleCountFlags::TYPE_1,
                vk::ImageUsageFlags::TRANSFER_DST.bitor(vk::ImageUsageFlags::TRANSFER_SRC),
            )?;
            transient
                .feedback_images
                .push((img, mem, vk::ImageView::null()));
            Some(img)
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

            if is_depth_copy {
                let src_aspect_all = if src_format == vk::Format::D32_SFLOAT {
                    vk::ImageAspectFlags::DEPTH
                } else {
                    vk::ImageAspectFlags::DEPTH.bitor(vk::ImageAspectFlags::STENCIL)
                };
                let src_img = {
                    let src_entry = self
                        .resident_surfaces
                        .get_mut(&req.src_key)
                        .ok_or_else(finished_err)?;
                    cmd_resident_surface_barrier(
                        dev,
                        cb,
                        src_entry.image,
                        src_aspect_all,
                        src_entry.current_layout,
                        Lay::TRANSFER_SRC_OPTIMAL,
                    );
                    src_entry.current_layout = Lay::TRANSFER_SRC_OPTIMAL;
                    src_entry.image
                };
                let dst_entry = self
                    .resident_surfaces
                    .get_mut(&req.dst_key)
                    .ok_or_else(finished_err)?;
                cmd_resident_surface_barrier(
                    dev,
                    cb,
                    dst_entry.image,
                    src_aspect_all,
                    dst_entry.current_layout,
                    Lay::TRANSFER_DST_OPTIMAL,
                );
                dst_entry.current_layout = Lay::TRANSFER_DST_OPTIMAL;
                let depth_layers = vk::ImageSubresourceLayers {
                    aspect_mask: vk::ImageAspectFlags::DEPTH,
                    mip_level: 0,
                    base_array_layer: 0,
                    layer_count: 1,
                };
                let [s0, s1] = req.src_offsets;
                let region = [vk::ImageCopy::default()
                    .src_subresource(depth_layers)
                    .src_offset(s0)
                    .dst_subresource(depth_layers)
                    .dst_offset(req.dst_offsets[0])
                    .extent(vk::Extent3D {
                        width: s1.x.abs_diff(s0.x),
                        height: s1.y.abs_diff(s0.y),
                        depth: 1,
                    })];
                // SAFETY: `src_img` is `TRANSFER_SRC_OPTIMAL`, `dst_entry.image` is
                // `TRANSFER_DST_OPTIMAL`, both share the same depth format and 1:1 extent.
                unsafe {
                    dev.cmd_copy_image(
                        cb,
                        src_img,
                        Lay::TRANSFER_SRC_OPTIMAL,
                        dst_entry.image,
                        Lay::TRANSFER_DST_OPTIMAL,
                        &region,
                    );
                }
                return Ok(());
            }

            if is_depth_to_r32_direct_copy && let Some(scratch_buf) = depth_to_r32_buf {
                let src_aspect_all = if src_format == vk::Format::D32_SFLOAT {
                    vk::ImageAspectFlags::DEPTH
                } else {
                    vk::ImageAspectFlags::DEPTH.bitor(vk::ImageAspectFlags::STENCIL)
                };
                let src_img = {
                    let src_entry = self
                        .resident_surfaces
                        .get_mut(&req.src_key)
                        .ok_or_else(finished_err)?;
                    cmd_resident_surface_barrier(
                        dev,
                        cb,
                        src_entry.image,
                        src_aspect_all,
                        src_entry.current_layout,
                        Lay::TRANSFER_SRC_OPTIMAL,
                    );
                    src_entry.current_layout = Lay::TRANSFER_SRC_OPTIMAL;
                    src_entry.image
                };
                let dst_entry = self
                    .resident_surfaces
                    .get_mut(&req.dst_key)
                    .ok_or_else(finished_err)?;
                cmd_resident_surface_barrier(
                    dev,
                    cb,
                    dst_entry.image,
                    vk::ImageAspectFlags::COLOR,
                    dst_entry.current_layout,
                    Lay::TRANSFER_DST_OPTIMAL,
                );
                dst_entry.current_layout = Lay::TRANSFER_DST_OPTIMAL;
                let [s0, s1] = req.src_offsets;
                let extent = vk::Extent3D {
                    width: s1.x.abs_diff(s0.x),
                    height: s1.y.abs_diff(s0.y),
                    depth: 1,
                };
                let depth_layers = vk::ImageSubresourceLayers {
                    aspect_mask: vk::ImageAspectFlags::DEPTH,
                    mip_level: 0,
                    base_array_layer: 0,
                    layer_count: 1,
                };
                let to_buf = [vk::BufferImageCopy::default()
                    .image_subresource(depth_layers)
                    .image_offset(s0)
                    .image_extent(extent)];
                let from_buf = [vk::BufferImageCopy::default()
                    .image_subresource(COLOR_LAYERS)
                    .image_offset(req.dst_offsets[0])
                    .image_extent(extent)];
                let xfer_barrier = vk::MemoryBarrier::default()
                    .src_access_mask(vk::AccessFlags::TRANSFER_WRITE)
                    .dst_access_mask(vk::AccessFlags::TRANSFER_READ);
                // SAFETY: `src_img` is `TRANSFER_SRC_OPTIMAL`, `dst_entry.image` is
                // `TRANSFER_DST_OPTIMAL`, and `scratch_buf` holds `width * height * 4` bytes.
                unsafe {
                    dev.cmd_copy_image_to_buffer(
                        cb,
                        src_img,
                        Lay::TRANSFER_SRC_OPTIMAL,
                        scratch_buf,
                        &to_buf,
                    );
                }
                // SAFETY: `cb` is recording outside any render pass.
                unsafe {
                    dev.cmd_pipeline_barrier(
                        cb,
                        vk::PipelineStageFlags::TRANSFER,
                        vk::PipelineStageFlags::TRANSFER,
                        vk::DependencyFlags::empty(),
                        std::slice::from_ref(&xfer_barrier),
                        &[],
                        &[],
                    );
                }
                // SAFETY: as for the copy above, and the barrier made its writes visible.
                unsafe {
                    dev.cmd_copy_buffer_to_image(
                        cb,
                        scratch_buf,
                        dst_entry.image,
                        Lay::TRANSFER_DST_OPTIMAL,
                        &from_buf,
                    );
                }
                return Ok(());
            }

            if let Some(buf) = src_upload_buf {
                let entry = self
                    .resident_surfaces
                    .get_mut(&req.src_key)
                    .ok_or_else(finished_err)?;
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
                        width: req.src_key.width,
                        height: req.src_key.height,
                        depth: 1,
                    })];
                // SAFETY: `buf` holds source bytes and `entry.image` is `TRANSFER_DST_OPTIMAL`.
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
            if let Some(buf) = dst_upload_buf {
                let entry = self
                    .resident_surfaces
                    .get_mut(&req.dst_key)
                    .ok_or_else(finished_err)?;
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
                        width: req.dst_key.width,
                        height: req.dst_key.height,
                        depth: 1,
                    })];
                // SAFETY: `buf` holds destination bytes and `entry.image` is `TRANSFER_DST_OPTIMAL`.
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

            let (blit_src, blit_src_layout) = if let (Some(scratch_buf), Some(r32_img)) =
                (depth_to_r32_buf, depth_to_r32_blit_img)
            {
                let src_aspect_all = if src_format == vk::Format::D32_SFLOAT {
                    vk::ImageAspectFlags::DEPTH
                } else {
                    vk::ImageAspectFlags::DEPTH.bitor(vk::ImageAspectFlags::STENCIL)
                };
                let (src_img, copy_src_layout) = {
                    let src_entry = self
                        .resident_surfaces
                        .get_mut(&req.src_key)
                        .ok_or_else(finished_err)?;
                    let want = if self.use_general_resident_layout {
                        Lay::GENERAL
                    } else {
                        Lay::TRANSFER_SRC_OPTIMAL
                    };
                    if src_entry.current_layout != want {
                        cmd_resident_surface_barrier(
                            dev,
                            cb,
                            src_entry.image,
                            src_aspect_all,
                            src_entry.current_layout,
                            want,
                        );
                        src_entry.current_layout = want;
                    }
                    (src_entry.image, want)
                };
                let extent = vk::Extent3D {
                    width: req.src_key.width,
                    height: req.src_key.height,
                    depth: 1,
                };
                let depth_layers = vk::ImageSubresourceLayers {
                    aspect_mask: vk::ImageAspectFlags::DEPTH,
                    mip_level: 0,
                    base_array_layer: 0,
                    layer_count: 1,
                };
                let to_buf = [vk::BufferImageCopy::default()
                    .image_subresource(depth_layers)
                    .image_extent(extent)];
                let from_buf = [vk::BufferImageCopy::default()
                    .image_subresource(COLOR_LAYERS)
                    .image_extent(extent)];
                let xfer_barrier = vk::MemoryBarrier::default()
                    .src_access_mask(vk::AccessFlags::TRANSFER_WRITE)
                    .dst_access_mask(vk::AccessFlags::TRANSFER_READ);
                cmd_resident_surface_barrier(
                    dev,
                    cb,
                    r32_img,
                    vk::ImageAspectFlags::COLOR,
                    Lay::UNDEFINED,
                    Lay::TRANSFER_DST_OPTIMAL,
                );
                // SAFETY: `src_img` is in `copy_src_layout`, `r32_img` is `TRANSFER_DST_OPTIMAL`,
                // and `scratch_buf` holds `src_key.width * src_key.height * 4` bytes.
                unsafe {
                    dev.cmd_copy_image_to_buffer(
                        cb,
                        src_img,
                        copy_src_layout,
                        scratch_buf,
                        &to_buf,
                    );
                }
                // SAFETY: `cb` is recording outside any render pass.
                unsafe {
                    dev.cmd_pipeline_barrier(
                        cb,
                        vk::PipelineStageFlags::TRANSFER,
                        vk::PipelineStageFlags::TRANSFER,
                        vk::DependencyFlags::empty(),
                        std::slice::from_ref(&xfer_barrier),
                        &[],
                        &[],
                    );
                }
                // SAFETY: as for the copy above, and the barrier made its writes visible.
                unsafe {
                    dev.cmd_copy_buffer_to_image(
                        cb,
                        scratch_buf,
                        r32_img,
                        Lay::TRANSFER_DST_OPTIMAL,
                        &from_buf,
                    );
                }
                cmd_resident_surface_barrier(
                    dev,
                    cb,
                    r32_img,
                    vk::ImageAspectFlags::COLOR,
                    Lay::TRANSFER_DST_OPTIMAL,
                    Lay::TRANSFER_SRC_OPTIMAL,
                );
                (r32_img, Lay::TRANSFER_SRC_OPTIMAL)
            } else if let Some(copy_img) = overlap_copy_img {
                let src_entry = self
                    .resident_surfaces
                    .get_mut(&req.src_key)
                    .ok_or_else(finished_err)?;
                let want_src = if self.use_general_resident_layout {
                    Lay::GENERAL
                } else {
                    Lay::TRANSFER_SRC_OPTIMAL
                };
                if src_entry.current_layout != want_src {
                    cmd_resident_surface_barrier(
                        dev,
                        cb,
                        src_entry.image,
                        vk::ImageAspectFlags::COLOR,
                        src_entry.current_layout,
                        want_src,
                    );
                    src_entry.current_layout = want_src;
                }
                cmd_resident_surface_barrier(
                    dev,
                    cb,
                    copy_img,
                    vk::ImageAspectFlags::COLOR,
                    Lay::UNDEFINED,
                    Lay::TRANSFER_DST_OPTIMAL,
                );
                let region = [vk::ImageCopy::default()
                    .src_subresource(COLOR_LAYERS)
                    .dst_subresource(COLOR_LAYERS)
                    .extent(vk::Extent3D {
                        width: req.src_key.width,
                        height: req.src_key.height,
                        depth: 1,
                    })];
                // SAFETY: `src_entry.image` is `want_src` and `copy_img` is `TRANSFER_DST_OPTIMAL`.
                unsafe {
                    dev.cmd_copy_image(
                        cb,
                        src_entry.image,
                        want_src,
                        copy_img,
                        Lay::TRANSFER_DST_OPTIMAL,
                        &region,
                    );
                }
                cmd_resident_surface_barrier(
                    dev,
                    cb,
                    copy_img,
                    vk::ImageAspectFlags::COLOR,
                    Lay::TRANSFER_DST_OPTIMAL,
                    Lay::TRANSFER_SRC_OPTIMAL,
                );
                (copy_img, Lay::TRANSFER_SRC_OPTIMAL)
            } else {
                let src_entry = self
                    .resident_surfaces
                    .get_mut(&req.src_key)
                    .ok_or_else(finished_err)?;
                let want_src = if self.use_general_resident_layout {
                    Lay::GENERAL
                } else {
                    Lay::TRANSFER_SRC_OPTIMAL
                };
                if src_entry.current_layout != want_src || !self.use_general_resident_layout {
                    cmd_resident_surface_barrier(
                        dev,
                        cb,
                        src_entry.image,
                        vk::ImageAspectFlags::COLOR,
                        src_entry.current_layout,
                        want_src,
                    );
                    src_entry.current_layout = want_src;
                }
                (src_entry.image, want_src)
            };

            let dst_layout = if self.use_general_resident_layout {
                Lay::GENERAL
            } else {
                Lay::TRANSFER_DST_OPTIMAL
            };
            let dst_entry = self
                .resident_surfaces
                .get_mut(&req.dst_key)
                .ok_or_else(finished_err)?;
            cmd_resident_surface_barrier(
                dev,
                cb,
                dst_entry.image,
                vk::ImageAspectFlags::COLOR,
                dst_entry.current_layout,
                dst_layout,
            );
            dst_entry.current_layout = dst_layout;

            if raw_copy || raw_same_bpp_copy {
                let [s0, s1] = req.src_offsets;
                let region = [vk::ImageCopy::default()
                    .src_subresource(COLOR_LAYERS)
                    .src_offset(s0)
                    .dst_subresource(COLOR_LAYERS)
                    .dst_offset(req.dst_offsets[0])
                    .extent(vk::Extent3D {
                        width: s1.x.abs_diff(s0.x),
                        height: s1.y.abs_diff(s0.y),
                        depth: 1,
                    })];
                // SAFETY: `blit_src` is `blit_src_layout`, `dst_entry.image` is
                // `dst_layout`, both formats share one texel size (sRGB/UNORM aliases)
                // and the region lies inside both images (same extent as the checked blit).
                unsafe {
                    dev.cmd_copy_image(
                        cb,
                        blit_src,
                        blit_src_layout,
                        dst_entry.image,
                        dst_layout,
                        &region,
                    );
                }
                if self.use_general_resident_layout {
                    cmd_resident_surface_barrier(
                        dev,
                        cb,
                        dst_entry.image,
                        vk::ImageAspectFlags::COLOR,
                        Lay::GENERAL,
                        Lay::GENERAL,
                    );
                }
                return Ok(());
            }
            let blit_region = [vk::ImageBlit::default()
                .src_subresource(COLOR_LAYERS)
                .src_offsets(req.src_offsets)
                .dst_subresource(COLOR_LAYERS)
                .dst_offsets(req.dst_offsets)];
            // SAFETY: `blit_src` is `blit_src_layout` and `dst_entry.image` is `dst_layout`.
            unsafe {
                dev.cmd_blit_image(
                    cb,
                    blit_src,
                    blit_src_layout,
                    dst_entry.image,
                    dst_layout,
                    &blit_region,
                    req.filter,
                );
            }
            if self.use_general_resident_layout {
                cmd_resident_surface_barrier(
                    dev,
                    cb,
                    dst_entry.image,
                    vk::ImageAspectFlags::COLOR,
                    Lay::GENERAL,
                    Lay::GENERAL,
                );
            }
            Ok(())
        })();

        if rec_res.is_ok() && self.use_general_resident_layout {
            let dev = {
                let ctx = self.context.as_ref().ok_or_else(finished_err)?;
                let (_, dev) = dev_handles(ctx)?;
                dev.clone()
            };
            self.restore_resident_to_general_if_needed(&dev, cb, &req.src_key);
            self.restore_resident_to_general_if_needed(&dev, cb, &req.dst_key);
        }

        if let Err(e) = rec_res {
            let _ = self.flush_pending_batch();
            self.destroy_transient(&mut transient);
            return Err(e);
        }

        self.apply_coherence_with_rollback(
            &req.src_key,
            req.src_region_write_epoch,
            &req.src_page_stamps,
        );
        self.apply_coherence_with_rollback(
            &req.dst_key,
            req.dst_region_write_epoch,
            &req.dst_page_stamps,
        );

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

        let (image_id, producer_gen, newly_dirty) = self
            .resident_surfaces
            .handle_for_key(&req.dst_key)
            .and_then(|handle| self.resident_surfaces.note_drawn(handle))
            .ok_or_else(finished_err)?;
        let dirty_count = self.resident_surfaces.dirty_count();
        Ok(Some((image_id, producer_gen, newly_dirty, dirty_count)))
    }
}

/// Whether a resident 2D blit whose resident images hold other formats of the same bit layout
/// (sRGB/UNORM aliases) can run as a raw image copy. The 2D engine moves the bytes of a 1:1,
/// unmirrored copy unchanged; a Vulkan blit would decode and re-encode sRGB instead.
pub(crate) fn resident_blit_is_raw_alias_copy(
    src_offsets: &[vk::Offset3D; 2],
    dst_offsets: &[vk::Offset3D; 2],
    formats: [(vk::Format, Option<vk::Format>); 2],
) -> bool {
    let [s0, s1] = src_offsets;
    let [d0, d1] = dst_offsets;
    let forward = s1.x > s0.x && s1.y > s0.y && d1.x > d0.x && d1.y > d0.y;
    let same_extent =
        s1.x.abs_diff(s0.x) == d1.x.abs_diff(d0.x) && s1.y.abs_diff(s0.y) == d1.y.abs_diff(d0.y);
    let aliases = formats.iter().all(|&(requested, resident)| {
        resident.is_none_or(|r| r == requested || compatible_formats_for(r).contains(&requested))
    });
    let (src_fmt, dst_fmt) = (
        formats[0].1.unwrap_or(formats[0].0),
        formats[1].1.unwrap_or(formats[1].0),
    );
    let one_texel_size = src_fmt == dst_fmt || compatible_formats_for(src_fmt).contains(&dst_fmt);
    forward && same_extent && aliases && one_texel_size
}
