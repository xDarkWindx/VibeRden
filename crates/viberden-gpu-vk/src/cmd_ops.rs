//! Vulkan 1.3+ pure frame/draw/present validators, barrier specs, command-buffer recording
//! primitives, and named timeline-semaphore waits (`unsafe-island`, `docs/architecture.md` §5.3, §8.4).
//!
//! All handles (`ash::vk::*`) remain `pub(crate)`; every `unsafe` block holds at most one
//! operation with an explicit `// SAFETY:` invariant.

use std::ops::BitOr;

use ash::vk::{self, AccessFlags as Acc, ImageLayout as Lay, PipelineStageFlags as Stg};
use viberden_gpu_core::{
    PixelFormat, PresentFilterMode, PresentPacket, PresentTransform, QUAD_VERTEX_STRIDE_BYTES,
    RenderPacket,
};
use viberden_types::GpuFenceSeq;

use crate::context_probe::vk_err;
use crate::resources::{VkBufferEntry, VkImageEntry};
use crate::{DrawBindMask, VkBackendError as E};

type Res<T> = Result<T, E>;

const DEP: vk::DependencyFlags = vk::DependencyFlags::empty();
const Q_IGN: u32 = vk::QUEUE_FAMILY_IGNORED;
const COLOR_RANGE: vk::ImageSubresourceRange = vk::ImageSubresourceRange {
    aspect_mask: vk::ImageAspectFlags::COLOR,
    base_mip_level: 0,
    level_count: 1,
    base_array_layer: 0,
    layer_count: vk::REMAINING_ARRAY_LAYERS,
};
const COLOR_LAYERS: vk::ImageSubresourceLayers = vk::ImageSubresourceLayers {
    aspect_mask: vk::ImageAspectFlags::COLOR,
    mip_level: 0,
    base_array_layer: 0,
    layer_count: 1,
};

const fn off3(x: i32, y: i32, z: i32) -> vk::Offset3D {
    vk::Offset3D { x, y, z }
}

const fn ext3(w: u32, h: u32) -> vk::Extent3D {
    vk::Extent3D {
        width: w,
        height: h,
        depth: 1,
    }
}

/// Validates that `packets` contains exactly one `Present` and that it is the final packet.
pub(crate) fn validate_frame_present_multiplicity(packets: &[RenderPacket]) -> Res<()> {
    let count = packets
        .iter()
        .filter(|p| matches!(p, RenderPacket::Present(_)))
        .count();
    if count == 0 {
        return Err(E::RecorderStateViolation("frame_missing_present"));
    }
    if count > 1 {
        return Err(E::RecorderStateViolation("frame_multiple_presents"));
    }
    if !matches!(packets.last(), Some(RenderPacket::Present(_))) {
        return Err(E::RecorderStateViolation("packet_after_present"));
    }
    Ok(())
}

/// Validates an upload byte range `[offset_bytes, offset_bytes + data_len)` against `buf_size`.
pub(crate) fn validate_upload_range(offset_bytes: u64, data_len: usize, buf_size: u64) -> Res<u64> {
    let oob = || E::RecorderStateViolation("upload_buffer_range_oob");
    let size = u64::try_from(data_len).map_err(|_| oob())?;
    if offset_bytes.checked_add(size).ok_or_else(oob)? > buf_size {
        return Err(oob());
    }
    Ok(size)
}

/// Validates vertex-buffer bounds for `DrawQuad` (`VUID-00626`: `offset + count * 24 <= vb_size`).
pub(crate) fn validate_draw_vb_range(offset: u64, vertex_count: u32, vb_size: u64) -> Res<()> {
    if vertex_count == 0 {
        return Err(E::RecorderStateViolation("draw_zero_vertices"));
    }
    let oob = || E::RecorderStateViolation("draw_vertex_buffer_oob");
    let span = u64::from(vertex_count)
        .checked_mul(u64::from(QUAD_VERTEX_STRIDE_BYTES))
        .ok_or_else(oob)?;
    if offset.checked_add(span).ok_or_else(oob)? > vb_size {
        return Err(oob());
    }
    Ok(())
}

/// Maps a typed [`PresentFilterMode`] to the Vulkan blit filter (`I1`), failing closed on unsupported modes.
pub(crate) const fn map_present_filter(filter: PresentFilterMode) -> Res<vk::Filter> {
    match filter {
        PresentFilterMode::Bilinear => Ok(vk::Filter::LINEAR),
        PresentFilterMode::Nearest => Ok(vk::Filter::NEAREST),
        PresentFilterMode::Bicubic
        | PresentFilterMode::Lanczos
        | PresentFilterMode::ScaleForce
        | PresentFilterMode::Fsr1 => Err(E::UnsupportedPacket("unsupported_present_filter")),
    }
}

/// Normalizes tight-row readback bytes from the negotiated intermediate `VkFormat` to canonical RGBA8 (`I2`/`I6`).
pub(crate) fn normalize_present_readback_rgba8(
    bytes: &mut [u8],
    src_vk_format: vk::Format,
) -> Res<()> {
    if !bytes.len().is_multiple_of(4) {
        return Err(E::ReadbackError(String::from("readback_unaligned_rgba8")));
    }
    match src_vk_format {
        vk::Format::R8G8B8A8_UNORM => Ok(()),
        vk::Format::B8G8R8A8_UNORM => {
            for px in bytes.as_chunks_mut::<4>().0 {
                px.swap(0, 2);
            }
            Ok(())
        }
        _ => Err(E::ReadbackError(String::from(
            "unsupported_readback_vk_format",
        ))),
    }
}

/// Pre-validated present copy/blit, crop isolation, and destination-sized readback plan (`I1`/`I2`/`I6`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct ValidatedPresentPlan {
    pub(crate) src_off: [i32; 2],
    pub(crate) src_end: [i32; 2],
    pub(crate) rect_extent: [u32; 2],
    pub(crate) swapchain_extent: [i32; 2],
    pub(crate) swapchain_dims: [u32; 2],
    pub(crate) vk_filter: vk::Filter,
    pub(crate) dst_vk_format: vk::Format,
    pub(crate) readback_bytes: usize,
    pub(crate) use_copy: bool,
    pub(crate) needs_crop_aux: bool,
}

/// Validates present transform, format, filter, swapchain extent, `guest_rect` bounds, and
/// destination readback size against `dst_vk_format` (`I1`/`I2`/`I6`).
pub(crate) fn validate_present_bounds(
    pkt: &PresentPacket,
    src_w: u32,
    src_h: u32,
    dst_vk_format: vk::Format,
) -> Res<ValidatedPresentPlan> {
    if pkt.transform != PresentTransform::Identity {
        return Err(E::UnsupportedPacket("present_non_identity_transform"));
    }
    if pkt.swapchain_format != PixelFormat::Rgba8Unorm {
        return Err(E::UnsupportedSwapchainFormat(pkt.swapchain_format));
    }
    if dst_vk_format != vk::Format::R8G8B8A8_UNORM && dst_vk_format != vk::Format::B8G8R8A8_UNORM {
        return Err(E::UnsupportedSwapchainFormat(pkt.swapchain_format));
    }
    let vk_filter = map_present_filter(pkt.filter)?;
    let (sw, sh) = (pkt.swapchain_width, pkt.swapchain_height);
    let ext_err = || E::InvalidSwapchainExtent {
        width: sw,
        height: sh,
    };
    if sw == 0 || sh == 0 {
        return Err(ext_err());
    }
    let swapchain_extent = [
        i32::try_from(sw).map_err(|_| ext_err())?,
        i32::try_from(sh).map_err(|_| ext_err())?,
    ];
    let r = pkt.guest_rect;
    if r.width == 0 || r.height == 0 {
        return Err(E::RecorderStateViolation("present_zero_guest_rect"));
    }
    let oob = || E::RecorderStateViolation("present_guest_rect_oob");
    let x_end = r.x.checked_add(r.width).ok_or_else(oob)?;
    let y_end = r.y.checked_add(r.height).ok_or_else(oob)?;
    if x_end > src_w || y_end > src_h {
        return Err(oob());
    }
    let to_i = |v| i32::try_from(v).map_err(|_| oob());
    let rb_err = || E::ReadbackError(String::from("readback_size_overflow"));
    let rb_u64 = u64::from(sw)
        .checked_mul(u64::from(sh))
        .and_then(|px| px.checked_mul(4))
        .ok_or_else(rb_err)?;
    let use_copy = dst_vk_format == vk::Format::R8G8B8A8_UNORM && r.width == sw && r.height == sh;
    // `r.x + r.width <= src_w` and `r.y + r.height <= src_h` already guarantee that any
    // non-zero origin implies strictly smaller width or height.
    let is_subrect = r.width != src_w || r.height != src_h;
    let needs_crop_aux = !use_copy && vk_filter == vk::Filter::LINEAR && is_subrect;
    Ok(ValidatedPresentPlan {
        src_off: [to_i(r.x)?, to_i(r.y)?],
        src_end: [to_i(x_end)?, to_i(y_end)?],
        rect_extent: [r.width, r.height],
        swapchain_extent,
        swapchain_dims: [sw, sh],
        vk_filter,
        dst_vk_format,
        readback_bytes: usize::try_from(rb_u64).map_err(|_| rb_err())?,
        use_copy,
        needs_crop_aux,
    })
}

/// Pipeline stages and access masks for a supported `VkImageLayout` transition.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct LayoutSyncSpec {
    pub(crate) src_stage: Stg,
    pub(crate) src_access: Acc,
    pub(crate) dst_stage: Stg,
    pub(crate) dst_access: Acc,
}

const fn sp(a: Stg, b: Acc, c: Stg, d: Acc) -> LayoutSyncSpec {
    LayoutSyncSpec {
        src_stage: a,
        src_access: b,
        dst_stage: c,
        dst_access: d,
    }
}

/// Pure synchronization table for all image layout transitions emitted by `VkHeadlessRenderer`.
pub(crate) fn layout_transition_sync(old: Lay, new: Lay) -> Res<LayoutSyncSpec> {
    let ca = Stg::COLOR_ATTACHMENT_OUTPUT;
    let rw = Acc::COLOR_ATTACHMENT_READ.bitor(Acc::COLOR_ATTACHMENT_WRITE);
    let (cw, tr, tw, rd) = (
        Acc::COLOR_ATTACHMENT_WRITE,
        Stg::TRANSFER,
        Acc::TRANSFER_WRITE,
        Acc::TRANSFER_READ,
    );
    let (top, bot, none) = (Stg::TOP_OF_PIPE, Stg::BOTTOM_OF_PIPE, Acc::empty());
    Ok(match (old, new) {
        (Lay::UNDEFINED, Lay::COLOR_ATTACHMENT_OPTIMAL) => sp(top, none, ca, rw),
        (Lay::COLOR_ATTACHMENT_OPTIMAL, Lay::COLOR_ATTACHMENT_OPTIMAL) => sp(ca, cw, ca, rw),
        (Lay::TRANSFER_SRC_OPTIMAL, Lay::COLOR_ATTACHMENT_OPTIMAL) => sp(tr, rd, ca, rw),
        (Lay::UNDEFINED, Lay::TRANSFER_SRC_OPTIMAL) => sp(top, none, tr, rd),
        (Lay::COLOR_ATTACHMENT_OPTIMAL, Lay::TRANSFER_SRC_OPTIMAL) => sp(ca, cw, tr, rd),
        (Lay::TRANSFER_SRC_OPTIMAL, Lay::TRANSFER_SRC_OPTIMAL) => sp(tr, rd, tr, rd),
        (Lay::UNDEFINED, Lay::TRANSFER_DST_OPTIMAL) => sp(top, none, tr, tw),
        (Lay::COLOR_ATTACHMENT_OPTIMAL, Lay::TRANSFER_DST_OPTIMAL) => sp(ca, cw, tr, tw),
        (Lay::TRANSFER_DST_OPTIMAL, Lay::COLOR_ATTACHMENT_OPTIMAL) => sp(tr, tw, ca, rw),
        (Lay::TRANSFER_DST_OPTIMAL, Lay::TRANSFER_SRC_OPTIMAL) => sp(tr, tw, tr, rd),
        (Lay::TRANSFER_SRC_OPTIMAL, Lay::TRANSFER_DST_OPTIMAL) => sp(tr, rd, tr, tw),
        (Lay::TRANSFER_DST_OPTIMAL, Lay::PRESENT_SRC_KHR) => sp(tr, tw, bot, none),
        _ => {
            return Err(E::RecorderStateViolation(
                "unsupported_image_layout_transition",
            ));
        }
    })
}

fn buf_bar(
    buffer: vk::Buffer,
    offset: u64,
    size: u64,
    src: Acc,
    dst: Acc,
) -> vk::BufferMemoryBarrier<'static> {
    vk::BufferMemoryBarrier {
        src_access_mask: src,
        dst_access_mask: dst,
        src_queue_family_index: Q_IGN,
        dst_queue_family_index: Q_IGN,
        buffer,
        offset,
        size,
        ..Default::default()
    }
}

/// Records an image layout transition barrier on recording command buffer `cb`.
pub(crate) fn cmd_image_barrier(
    dev: &ash::Device,
    cb: vk::CommandBuffer,
    image: vk::Image,
    old_layout: Lay,
    new_layout: Lay,
) -> Res<()> {
    let s = layout_transition_sync(old_layout, new_layout)?;
    let bar = [vk::ImageMemoryBarrier::default()
        .src_access_mask(s.src_access)
        .dst_access_mask(s.dst_access)
        .old_layout(old_layout)
        .new_layout(new_layout)
        .src_queue_family_index(Q_IGN)
        .dst_queue_family_index(Q_IGN)
        .image(image)
        .subresource_range(COLOR_RANGE)];
    // SAFETY: `cb` is recording outside a render pass and `image` belongs to `dev`.
    unsafe { dev.cmd_pipeline_barrier(cb, s.src_stage, s.dst_stage, DEP, &[], &[], &bar) };
    Ok(())
}

/// Records pre-copy barrier, `vkCmdCopyBuffer` (`size > 0`), and post-copy VB read barrier.
pub(crate) fn cmd_copy_buffer_with_barriers(
    dev: &ash::Device,
    cb: vk::CommandBuffer,
    src: &VkBufferEntry,
    dst: &VkBufferEntry,
    dst_offset: u64,
    size: u64,
) -> Res<()> {
    if size == 0 {
        return Err(E::RecorderStateViolation("copy_buffer_zero_size"));
    }
    let oob = || E::RecorderStateViolation("copy_buffer_range_oob");
    if size > src.size_bytes || dst_offset.checked_add(size).ok_or_else(oob)? > dst.size_bytes {
        return Err(oob());
    }
    let (tr, vi, sb, db) = (Stg::TRANSFER, Stg::VERTEX_INPUT, src.buffer, dst.buffer);
    let pre = [buf_bar(
        db,
        dst_offset,
        size,
        Acc::TRANSFER_WRITE,
        Acc::TRANSFER_WRITE,
    )];
    let pre_src = vi.bitor(tr);
    // SAFETY: `cb` is recording outside a render pass; `dst.buffer` belongs to `dev` with validated range.
    unsafe { dev.cmd_pipeline_barrier(cb, pre_src, tr, DEP, &[], &pre, &[]) };
    let copy = [vk::BufferCopy {
        src_offset: 0,
        dst_offset,
        size,
    }];
    // SAFETY: `cb` is recording outside a render pass; `src`/`dst` belong to `dev` with checked bounds.
    unsafe { dev.cmd_copy_buffer(cb, sb, db, &copy) };
    let post = [buf_bar(
        db,
        dst_offset,
        size,
        Acc::TRANSFER_WRITE,
        Acc::VERTEX_ATTRIBUTE_READ,
    )];
    // SAFETY: `cb` is recording outside a render pass; makes copied bytes visible to vertex input.
    unsafe { dev.cmd_pipeline_barrier(cb, tr, vi, DEP, &[], &post, &[]) };
    Ok(())
}

/// Validates render-area bounds and the first-use full-image clear invariant (`B2`, §8.4/§9).
///
/// Uninitialized images require a full-image `CLEAR` (`width == img_w && height == img_h`)
/// before any partial clear, `LOAD`, or `Present`.
pub(crate) fn validate_render_pass_init(
    initialized: bool,
    width: u32,
    height: u32,
    img_w: u32,
    img_h: u32,
    has_clear: bool,
) -> Res<()> {
    if width == 0 || height == 0 || width > img_w || height > img_h {
        return Err(E::RecorderStateViolation("render_area_exceeds_image"));
    }
    if !initialized {
        if !has_clear {
            return Err(E::RecorderStateViolation("load_uninitialized_image"));
        }
        if width != img_w || height != img_h {
            return Err(E::RecorderStateViolation(
                "partial_initial_clear_uninitialized_image",
            ));
        }
    }
    Ok(())
}

/// Begins a Vulkan 1.3 dynamic color rendering pass after checking `VUID-06067` extent bounds.
pub(crate) fn cmd_begin_color_rendering(
    dev: &ash::Device,
    cb: vk::CommandBuffer,
    img: &VkImageEntry,
    width: u32,
    height: u32,
    clear_color: Option<[f32; 4]>,
) -> Res<()> {
    if width == 0 || height == 0 || width > img.width || height > img.height {
        return Err(E::RecorderStateViolation("render_area_exceeds_image"));
    }
    let (load_op, float32) = match clear_color {
        Some(c) => (vk::AttachmentLoadOp::CLEAR, c),
        None => (vk::AttachmentLoadOp::LOAD, [0.0; 4]),
    };
    let att = [vk::RenderingAttachmentInfo::default()
        .image_view(img.view)
        .image_layout(Lay::COLOR_ATTACHMENT_OPTIMAL)
        .load_op(load_op)
        .store_op(vk::AttachmentStoreOp::STORE)
        .clear_value(vk::ClearValue {
            color: vk::ClearColorValue { float32 },
        })];
    let area = vk::Rect2D::default().extent(vk::Extent2D { width, height });
    let info = vk::RenderingInfo::default()
        .render_area(area)
        .layer_count(1)
        .color_attachments(&att);
    // SAFETY: `dev` has `dynamicRendering`, `cb` is recording, `img.view` is `COLOR_ATTACHMENT_OPTIMAL`,
    // and `width/height <= img.{width,height}` satisfies VUID-06067.
    unsafe { dev.cmd_begin_rendering(cb, &info) };
    Ok(())
}

/// Draw parameters for [`cmd_draw_quad`].
#[derive(Clone, Copy)]
pub(crate) struct QuadDrawArgs {
    pub(crate) pipeline: vk::Pipeline,
    pub(crate) vb: vk::Buffer,
    pub(crate) offset_bytes: u64,
    pub(crate) vertex_count: u32,
    pub(crate) binds: DrawBindMask,
    pub(crate) extent: [u32; 2],
}

/// Applies `DrawBindMask` (pipeline, vertex buffer, 5 dynamic states) and records `vkCmdDraw`.
pub(crate) fn cmd_draw_quad(
    dev: &ash::Device,
    cb: vk::CommandBuffer,
    args: QuadDrawArgs,
) -> Res<()> {
    let dyn_vp = if args.binds.emit_dynamic_state {
        let to_f = |v| {
            u16::try_from(v)
                .map(f32::from)
                .map_err(|_| E::RecorderStateViolation("viewport_exceeds_u16_max"))
        };
        let (w, h) = (to_f(args.extent[0])?, to_f(args.extent[1])?);
        Some(vk::Viewport::default().width(w).height(h).max_depth(1.0))
    } else {
        None
    };
    if args.binds.bind_pipeline {
        // SAFETY: `cb` is inside dynamic rendering and `args.pipeline` belongs to `dev`.
        unsafe { dev.cmd_bind_pipeline(cb, vk::PipelineBindPoint::GRAPHICS, args.pipeline) };
    }
    if args.binds.bind_vertex_buffer {
        // SAFETY: `cb` is recording and `args.vb` belongs to `dev` with validated `offset_bytes`.
        unsafe { dev.cmd_bind_vertex_buffers(cb, 0, &[args.vb], &[args.offset_bytes]) };
    }
    if let Some(vp) = dyn_vp {
        let [width, height] = args.extent;
        let sc = vk::Rect2D::default().extent(vk::Extent2D { width, height });
        // SAFETY: `cb` is recording and pipeline enables `VIEWPORT_WITH_COUNT`.
        unsafe { dev.cmd_set_viewport_with_count(cb, &[vp]) };
        // SAFETY: `cb` is recording and pipeline enables `SCISSOR_WITH_COUNT`.
        unsafe { dev.cmd_set_scissor_with_count(cb, &[sc]) };
        // SAFETY: `cb` is recording and pipeline enables `PRIMITIVE_TOPOLOGY` (triangle class).
        unsafe { dev.cmd_set_primitive_topology(cb, vk::PrimitiveTopology::TRIANGLE_LIST) };
        // SAFETY: `cb` is recording and pipeline enables `CULL_MODE`.
        unsafe { dev.cmd_set_cull_mode(cb, vk::CullModeFlags::NONE) };
        // SAFETY: `cb` is recording and pipeline enables `FRONT_FACE`.
        unsafe { dev.cmd_set_front_face(cb, vk::FrontFace::COUNTER_CLOCKWISE) };
    }
    // SAFETY: `cb` is inside dynamic rendering with bound quad pipeline, VB, and dynamic states.
    unsafe { dev.cmd_draw(cb, args.vertex_count, 1, 0, 0) };
    Ok(())
}

/// Parameters for [`cmd_present_via_intermediate`].
#[derive(Clone, Copy)]
pub(crate) struct PresentTransferArgs<'a> {
    pub(crate) src_img: vk::Image,
    pub(crate) aux_crop: Option<(vk::Image, Lay)>,
    pub(crate) inter_img: vk::Image,
    pub(crate) inter_old_layout: Lay,
    pub(crate) sc_img: vk::Image,
    pub(crate) rb_buf: &'a VkBufferEntry,
    pub(crate) plan: &'a ValidatedPresentPlan,
}

/// Executes present via an intermediate image (`I1`/`I2`/`I6`):
/// optional crop isolation (`src -> aux`) -> copy or filtered blit into `inter` ->
/// `TRANSFER_DST -> TRANSFER_SRC` barrier -> identical copy (`inter -> sc_img`) and tight-row
/// destination readback (`inter -> rb_buf`) with pre/post buffer synchronization.
pub(crate) fn cmd_present_via_intermediate(
    dev: &ash::Device,
    cb: vk::CommandBuffer,
    args: PresentTransferArgs<'_>,
) -> Res<()> {
    let plan = args.plan;
    let rb_u64 = u64::try_from(plan.readback_bytes)
        .map_err(|_| E::ReadbackError(String::from("readback_size_overflow")))?;
    if args.rb_buf.size_bytes < rb_u64 {
        return Err(E::ReadbackError(String::from("readback_buffer_too_small")));
    }
    if args.aux_crop.is_some() != plan.needs_crop_aux {
        return Err(E::RecorderStateViolation("present_crop_aux_mismatch"));
    }
    let (s_lay, d_lay) = (Lay::TRANSFER_SRC_OPTIMAL, Lay::TRANSFER_DST_OPTIMAL);
    let zero = off3(0, 0, 0);
    let rect_ext = ext3(plan.rect_extent[0], plan.rect_extent[1]);
    let sw_ext = ext3(plan.swapchain_dims[0], plan.swapchain_dims[1]);
    let (blit_src, blit_off, blit_end) = if let Some((aux_img, aux_old)) = args.aux_crop {
        cmd_image_barrier(dev, cb, aux_img, aux_old, d_lay)?;
        let crop_copy = [vk::ImageCopy {
            src_subresource: COLOR_LAYERS,
            src_offset: off3(plan.src_off[0], plan.src_off[1], 0),
            dst_subresource: COLOR_LAYERS,
            dst_offset: zero,
            extent: rect_ext,
        }];
        // SAFETY: `cb` is outside a render pass; `src_img` is `TRANSFER_SRC_OPTIMAL`, `aux_img` is
        // `TRANSFER_DST_OPTIMAL` with exact `rect_extent`, isolating `guest_rect` before linear blit.
        unsafe { dev.cmd_copy_image(cb, args.src_img, s_lay, aux_img, d_lay, &crop_copy) };
        cmd_image_barrier(dev, cb, aux_img, d_lay, s_lay)?;
        let aux_w = i32::try_from(plan.rect_extent[0])
            .map_err(|_| E::RecorderStateViolation("present_guest_rect_oob"))?;
        let aux_h = i32::try_from(plan.rect_extent[1])
            .map_err(|_| E::RecorderStateViolation("present_guest_rect_oob"))?;
        (aux_img, zero, off3(aux_w, aux_h, 1))
    } else {
        (
            args.src_img,
            off3(plan.src_off[0], plan.src_off[1], 0),
            off3(plan.src_end[0], plan.src_end[1], 1),
        )
    };

    cmd_image_barrier(dev, cb, args.inter_img, args.inter_old_layout, d_lay)?;
    if plan.use_copy {
        let r = [vk::ImageCopy {
            src_subresource: COLOR_LAYERS,
            src_offset: blit_off,
            dst_subresource: COLOR_LAYERS,
            dst_offset: zero,
            extent: rect_ext,
        }];
        // SAFETY: `cb` is outside a render pass; `blit_src` and `inter_img` share RGBA8 and `rect_ext`.
        unsafe { dev.cmd_copy_image(cb, blit_src, s_lay, args.inter_img, d_lay, &r) };
    } else {
        let r = [vk::ImageBlit {
            src_subresource: COLOR_LAYERS,
            src_offsets: [blit_off, blit_end],
            dst_subresource: COLOR_LAYERS,
            dst_offsets: [
                zero,
                off3(plan.swapchain_extent[0], plan.swapchain_extent[1], 1),
            ],
        }];
        // SAFETY: `cb` is outside a render pass; bounds, layouts, and format features were validated.
        unsafe {
            dev.cmd_blit_image(
                cb,
                blit_src,
                s_lay,
                args.inter_img,
                d_lay,
                &r,
                plan.vk_filter,
            );
        }
    }
    cmd_image_barrier(dev, cb, args.inter_img, d_lay, s_lay)?;
    cmd_present_output_copies(
        dev,
        cb,
        args.inter_img,
        args.sc_img,
        args.rb_buf,
        sw_ext,
        rb_u64,
    )
}

fn cmd_present_output_copies(
    dev: &ash::Device,
    cb: vk::CommandBuffer,
    inter_img: vk::Image,
    sc_img: vk::Image,
    rb_buf: &VkBufferEntry,
    sw_ext: vk::Extent3D,
    rb_u64: u64,
) -> Res<()> {
    let (s_lay, d_lay) = (Lay::TRANSFER_SRC_OPTIMAL, Lay::TRANSFER_DST_OPTIMAL);
    let zero = off3(0, 0, 0);
    cmd_image_barrier(dev, cb, sc_img, Lay::UNDEFINED, d_lay)?;
    let sc_copy = [vk::ImageCopy {
        src_subresource: COLOR_LAYERS,
        src_offset: zero,
        dst_subresource: COLOR_LAYERS,
        dst_offset: zero,
        extent: sw_ext,
    }];
    // SAFETY: `inter_img` (`TRANSFER_SRC_OPTIMAL`) and `sc_img` (`TRANSFER_DST_OPTIMAL`) share
    // the negotiated swapchain extent and `VkFormat`.
    unsafe { dev.cmd_copy_image(cb, inter_img, s_lay, sc_img, d_lay, &sc_copy) };
    cmd_image_barrier(dev, cb, sc_img, d_lay, Lay::PRESENT_SRC_KHR)?;

    let rb = rb_buf.buffer;
    let pre_rb = [buf_bar(
        rb,
        0,
        rb_u64,
        Acc::HOST_READ.bitor(Acc::TRANSFER_WRITE),
        Acc::TRANSFER_WRITE,
    )];
    // SAFETY: `cb` is outside a render pass; synchronizes prior host read and transfer write on `rb`.
    unsafe {
        dev.cmd_pipeline_barrier(
            cb,
            Stg::HOST.bitor(Stg::TRANSFER),
            Stg::TRANSFER,
            DEP,
            &[],
            &pre_rb,
            &[],
        );
    }
    let b_copy = [vk::BufferImageCopy {
        image_subresource: COLOR_LAYERS,
        image_extent: sw_ext,
        ..Default::default()
    }];
    // SAFETY: `inter_img` is `TRANSFER_SRC_OPTIMAL` and `rb_buf.size_bytes >= rb_u64` (tight rows).
    unsafe { dev.cmd_copy_image_to_buffer(cb, inter_img, s_lay, rb, &b_copy) };
    let post_rb = [buf_bar(rb, 0, rb_u64, Acc::TRANSFER_WRITE, Acc::HOST_READ)];
    // SAFETY: `cb` is outside a render pass; makes destination readback visible to host reads.
    unsafe { dev.cmd_pipeline_barrier(cb, Stg::TRANSFER, Stg::HOST, DEP, &[], &post_rb, &[]) };
    Ok(())
}

/// Classification of a Vulkan wait/idle result (`VUID-00922` / `VUID-00045` retention guard).
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum WaitOutcome {
    Completed,
    DeviceLost,
    StillInFlight(E),
}

/// Classifies a Vulkan wait/idle return code into completed, device-lost, or still-in-flight.
pub(crate) fn classify_wait_result(op: &'static str, res: Result<(), vk::Result>) -> WaitOutcome {
    match res {
        Ok(()) => WaitOutcome::Completed,
        Err(vk::Result::ERROR_DEVICE_LOST) => WaitOutcome::DeviceLost,
        Err(code) => WaitOutcome::StillInFlight(vk_err(op, code)),
    }
}

/// Performs a raw named timeline-semaphore wait (`vkWaitSemaphores`, zero `vkDeviceWaitIdle`).
pub(crate) fn wait_timeline_semaphore_raw(
    dev: &ash::Device,
    timeline: vk::Semaphore,
    value: GpuFenceSeq,
) -> Result<(), vk::Result> {
    let _traced = viberden_frame_trace::span(viberden_frame_trace::Kind::GpuWait, value.get());
    let (sems, vals) = ([timeline], [value.get()]);
    let info = vk::SemaphoreWaitInfo::default()
        .semaphores(&sems)
        .values(&vals);
    // SAFETY: `dev` has `timelineSemaphore` enabled and `timeline` is a live timeline semaphore.
    unsafe { dev.wait_semaphores(&info, u64::MAX) }
}

/// Performs a named timeline-semaphore wait (`vkWaitSemaphores`, zero `vkDeviceWaitIdle`).
#[cfg(test)]
pub(crate) fn wait_timeline_semaphore(
    dev: &ash::Device,
    timeline: vk::Semaphore,
    value: GpuFenceSeq,
) -> Res<()> {
    wait_timeline_semaphore_raw(dev, timeline, value).map_err(|e| vk_err("vkWaitSemaphores", e))
}

#[cfg(test)]
mod tests {
    use std::ops::BitOr;

    use ash::vk::{self, AccessFlags as Acc, ImageLayout as Lay, PipelineStageFlags as Stg};
    use viberden_gpu_core::{
        PixelFormat, PresentFilterMode, PresentPacket, PresentTransform, QuadVertex, RenderPacket,
        SurfaceRect, encode_quad_vertices_le,
    };
    use viberden_types::{FrameId, GpuFenceSeq, ImageHandle};

    use super::{
        LayoutSyncSpec, PresentTransferArgs, QuadDrawArgs, ValidatedPresentPlan, WaitOutcome,
        buf_bar, classify_wait_result, cmd_begin_color_rendering, cmd_copy_buffer_with_barriers,
        cmd_draw_quad, cmd_image_barrier, cmd_present_via_intermediate, layout_transition_sync,
        map_present_filter, normalize_present_readback_rgba8, validate_draw_vb_range,
        validate_frame_present_multiplicity, validate_present_bounds, validate_render_pass_init,
        validate_upload_range, wait_timeline_semaphore,
    };
    use crate::resources::{
        VkBufferEntry, VkImageEntry, VkTransferImage, create_quad_pipeline,
        create_quad_pipeline_layout,
    };
    use crate::swapchain::{HeadlessSwapchain, ensure_swapchain};
    use crate::{
        DrawBindMask, SwapchainHookState, VkBackendError, VkHeadlessConfig, VkHeadlessContext,
    };

    fn sample_present(
        rect: SurfaceRect,
        sw_w: u32,
        sw_h: u32,
        fmt: PixelFormat,
        transform: PresentTransform,
    ) -> PresentPacket {
        PresentPacket {
            frame_id: FrameId::new(1),
            target: ImageHandle::from_raw_parts(0, 1).unwrap(),
            has_temporal_inputs: false,
            reset: false,
            guest_rect: rect,
            transform,
            swapchain_width: sw_w,
            swapchain_height: sw_h,
            swapchain_format: fmt,
            filter: PresentFilterMode::Bilinear,
        }
    }

    #[test]
    fn pure_multiplicity_upload_draw_and_buffer_barrier_validators() {
        let p = RenderPacket::Present(Box::new(sample_present(
            SurfaceRect {
                x: 0,
                y: 0,
                width: 64,
                height: 64,
            },
            64,
            64,
            PixelFormat::Rgba8Unorm,
            PresentTransform::Identity,
        )));

        assert_eq!(
            validate_frame_present_multiplicity(&[]),
            Err(VkBackendError::RecorderStateViolation(
                "frame_missing_present"
            ))
        );
        assert_eq!(
            validate_frame_present_multiplicity(&[RenderPacket::EndRenderPass]),
            Err(VkBackendError::RecorderStateViolation(
                "frame_missing_present"
            ))
        );
        assert_eq!(
            validate_frame_present_multiplicity(&[p.clone(), p.clone()]),
            Err(VkBackendError::RecorderStateViolation(
                "frame_multiple_presents"
            ))
        );
        assert_eq!(
            validate_frame_present_multiplicity(&[p.clone(), RenderPacket::EndRenderPass]),
            Err(VkBackendError::RecorderStateViolation(
                "packet_after_present"
            ))
        );
        assert_eq!(
            validate_frame_present_multiplicity(&[RenderPacket::EndRenderPass, p]),
            Ok(())
        );

        assert_eq!(validate_upload_range(8, 4, 12), Ok(4));
        assert_eq!(
            validate_upload_range(8, 5, 12),
            Err(VkBackendError::RecorderStateViolation(
                "upload_buffer_range_oob"
            ))
        );
        assert_eq!(
            validate_upload_range(u64::MAX, 1, u64::MAX),
            Err(VkBackendError::RecorderStateViolation(
                "upload_buffer_range_oob"
            ))
        );

        assert_eq!(
            validate_draw_vb_range(0, 0, 144),
            Err(VkBackendError::RecorderStateViolation("draw_zero_vertices"))
        );
        assert_eq!(validate_draw_vb_range(24, 5, 144), Ok(()));
        assert_eq!(
            validate_draw_vb_range(24, 6, 144),
            Err(VkBackendError::RecorderStateViolation(
                "draw_vertex_buffer_oob"
            ))
        );
        assert_eq!(
            validate_draw_vb_range(u64::MAX, 1, u64::MAX),
            Err(VkBackendError::RecorderStateViolation(
                "draw_vertex_buffer_oob"
            ))
        );

        let bar = buf_bar(
            vk::Buffer::null(),
            16,
            64,
            Acc::TRANSFER_WRITE,
            Acc::HOST_READ,
        );
        assert_eq!(bar.offset, 16);
        assert_eq!(bar.size, 64);
        assert_eq!(bar.src_access_mask, Acc::TRANSFER_WRITE);
        assert_eq!(bar.dst_access_mask, Acc::HOST_READ);
        assert_eq!(bar.src_queue_family_index, vk::QUEUE_FAMILY_IGNORED);
        assert_eq!(bar.dst_queue_family_index, vk::QUEUE_FAMILY_IGNORED);
    }

    #[test]
    fn pure_present_bounds_accepts_copy_blit_filters_crop_aux_and_bgra() {
        let rgba_vk = vk::Format::R8G8B8A8_UNORM;
        let bgra_vk = vk::Format::B8G8R8A8_UNORM;
        let rect = SurfaceRect {
            x: 8,
            y: 4,
            width: 32,
            height: 16,
        };
        let copy = sample_present(
            rect,
            32,
            16,
            PixelFormat::Rgba8Unorm,
            PresentTransform::Identity,
        );
        assert_eq!(
            validate_present_bounds(&copy, 40, 20, rgba_vk),
            Ok(ValidatedPresentPlan {
                src_off: [8, 4],
                src_end: [40, 20],
                rect_extent: [32, 16],
                swapchain_extent: [32, 16],
                swapchain_dims: [32, 16],
                vk_filter: vk::Filter::LINEAR,
                dst_vk_format: rgba_vk,
                readback_bytes: 32 * 16 * 4,
                use_copy: true,
                needs_crop_aux: false,
            })
        );
        // BGRA8 swapchain at 1:1 size forces blit (channel swizzle) and isolates linear subrect.
        let bgra_plan = validate_present_bounds(&copy, 40, 20, bgra_vk).unwrap();
        assert!(!bgra_plan.use_copy);
        assert!(bgra_plan.needs_crop_aux);
        assert_eq!(bgra_plan.dst_vk_format, bgra_vk);

        // Scaling computes readback_bytes from destination swapchain extent (I2).
        let blit_w = sample_present(
            rect,
            64,
            16,
            PixelFormat::Rgba8Unorm,
            PresentTransform::Identity,
        );
        let plan_w = validate_present_bounds(&blit_w, 40, 20, rgba_vk).unwrap();
        assert!(!plan_w.use_copy);
        assert!(plan_w.needs_crop_aux);
        assert_eq!(plan_w.readback_bytes, 64 * 16 * 4);
        assert_eq!(plan_w.swapchain_dims, [64, 16]);

        // Full-frame linear blit does not need crop aux; subrect nearest blit does not need crop aux.
        let full = sample_present(
            SurfaceRect {
                x: 0,
                y: 0,
                width: 40,
                height: 20,
            },
            64,
            32,
            PixelFormat::Rgba8Unorm,
            PresentTransform::Identity,
        );
        let full_plan = validate_present_bounds(&full, 40, 20, rgba_vk).unwrap();
        assert!(!full_plan.use_copy && !full_plan.needs_crop_aux);

        let mut nearest = blit_w;
        nearest.filter = PresentFilterMode::Nearest;
        let near_plan = validate_present_bounds(&nearest, 40, 20, rgba_vk).unwrap();
        assert_eq!(near_plan.vk_filter, vk::Filter::NEAREST);
        assert!(!near_plan.needs_crop_aux);

        // Height-only scaling and every subrect boundary (x!=0, y!=0, w!=src_w, h!=src_h) trigger crop aux.
        let blit_h = sample_present(
            SurfaceRect {
                x: 0,
                y: 0,
                width: 40,
                height: 16,
            },
            40,
            32,
            PixelFormat::Rgba8Unorm,
            PresentTransform::Identity,
        );
        let plan_h = validate_present_bounds(&blit_h, 40, 20, rgba_vk).unwrap();
        assert!(!plan_h.use_copy && plan_h.needs_crop_aux);
        assert_eq!(plan_h.readback_bytes, 40 * 32 * 4);
    }

    #[test]
    fn pure_present_filter_and_bgra_readback_normalization() {
        assert_eq!(
            map_present_filter(PresentFilterMode::Bilinear),
            Ok(vk::Filter::LINEAR)
        );
        assert_eq!(
            map_present_filter(PresentFilterMode::Nearest),
            Ok(vk::Filter::NEAREST)
        );
        for unsupported in [
            PresentFilterMode::Bicubic,
            PresentFilterMode::Lanczos,
            PresentFilterMode::ScaleForce,
            PresentFilterMode::Fsr1,
        ] {
            assert_eq!(
                map_present_filter(unsupported),
                Err(VkBackendError::UnsupportedPacket(
                    "unsupported_present_filter"
                ))
            );
        }

        let mut rgba = vec![10, 20, 30, 255, 200, 100, 50, 128];
        normalize_present_readback_rgba8(&mut rgba, vk::Format::R8G8B8A8_UNORM).unwrap();
        assert_eq!(rgba, vec![10, 20, 30, 255, 200, 100, 50, 128]);

        let mut bgra = vec![30, 20, 10, 255, 50, 100, 200, 128];
        normalize_present_readback_rgba8(&mut bgra, vk::Format::B8G8R8A8_UNORM).unwrap();
        assert_eq!(bgra, vec![10, 20, 30, 255, 200, 100, 50, 128]);

        let mut unaligned = vec![1, 2, 3];
        assert_eq!(
            normalize_present_readback_rgba8(&mut unaligned, vk::Format::B8G8R8A8_UNORM),
            Err(VkBackendError::ReadbackError(String::from(
                "readback_unaligned_rgba8"
            )))
        );
        assert_eq!(
            normalize_present_readback_rgba8(&mut rgba, vk::Format::R8G8B8A8_SRGB),
            Err(VkBackendError::ReadbackError(String::from(
                "unsupported_readback_vk_format"
            )))
        );
    }

    #[test]
    fn pure_present_bounds_rejects_invalid_transform_format_filter_extents_and_rects() {
        let rgba_vk = vk::Format::R8G8B8A8_UNORM;
        let rect = SurfaceRect {
            x: 8,
            y: 4,
            width: 32,
            height: 16,
        };
        let id = PresentTransform::Identity;
        let rgba = PixelFormat::Rgba8Unorm;
        assert_eq!(
            validate_present_bounds(
                &sample_present(rect, 32, 16, rgba, PresentTransform::Rotate90),
                40,
                20,
                rgba_vk
            ),
            Err(VkBackendError::UnsupportedPacket(
                "present_non_identity_transform"
            ))
        );
        assert_eq!(
            validate_present_bounds(
                &sample_present(rect, 32, 16, PixelFormat::Bgra8Unorm, id),
                40,
                20,
                rgba_vk
            ),
            Err(VkBackendError::UnsupportedSwapchainFormat(
                PixelFormat::Bgra8Unorm
            ))
        );
        assert_eq!(
            validate_present_bounds(
                &sample_present(rect, 32, 16, rgba, id),
                40,
                20,
                vk::Format::R8G8B8A8_SRGB
            ),
            Err(VkBackendError::UnsupportedSwapchainFormat(rgba))
        );
        let mut bad_filter = sample_present(rect, 32, 16, rgba, id);
        bad_filter.filter = PresentFilterMode::Lanczos;
        assert_eq!(
            validate_present_bounds(&bad_filter, 40, 20, rgba_vk),
            Err(VkBackendError::UnsupportedPacket(
                "unsupported_present_filter"
            ))
        );
        for (sw, sh) in [(0, 16), (16, 0), (u32::MAX, 16), (16, u32::MAX)] {
            assert_eq!(
                validate_present_bounds(&sample_present(rect, sw, sh, rgba, id), 40, 20, rgba_vk),
                Err(VkBackendError::InvalidSwapchainExtent {
                    width: sw,
                    height: sh
                })
            );
        }
        for bad in [
            SurfaceRect {
                x: 0,
                y: 0,
                width: 0,
                height: 8,
            },
            SurfaceRect {
                x: 0,
                y: 0,
                width: 8,
                height: 0,
            },
        ] {
            assert_eq!(
                validate_present_bounds(&sample_present(bad, 32, 16, rgba, id), 40, 20, rgba_vk),
                Err(VkBackendError::RecorderStateViolation(
                    "present_zero_guest_rect"
                ))
            );
        }
        let ok = sample_present(rect, 32, 16, rgba, id);
        assert!(validate_present_bounds(&ok, 39, 20, rgba_vk).is_err());
        assert!(validate_present_bounds(&ok, 40, 19, rgba_vk).is_err());
        for bad_rect in [
            SurfaceRect {
                x: u32::MAX,
                y: 0,
                width: 1,
                height: 1,
            },
            SurfaceRect {
                x: i32::MAX.cast_unsigned(),
                y: 0,
                width: 2,
                height: 1,
            },
        ] {
            let p = sample_present(bad_rect, 2, 1, rgba, id);
            assert!(validate_present_bounds(&p, u32::MAX, u32::MAX, rgba_vk).is_err());
        }
    }

    #[test]
    fn pure_layout_transition_sync_covers_all_transitions() {
        let crw = Acc::COLOR_ATTACHMENT_READ.bitor(Acc::COLOR_ATTACHMENT_WRITE);
        let (cw, tr, tw, none) = (
            Acc::COLOR_ATTACHMENT_WRITE,
            Acc::TRANSFER_READ,
            Acc::TRANSFER_WRITE,
            Acc::empty(),
        );
        let (top, color, xfer, bot) = (
            Stg::TOP_OF_PIPE,
            Stg::COLOR_ATTACHMENT_OUTPUT,
            Stg::TRANSFER,
            Stg::BOTTOM_OF_PIPE,
        );
        let (undef, col, tsrc, tdst, pres) = (
            Lay::UNDEFINED,
            Lay::COLOR_ATTACHMENT_OPTIMAL,
            Lay::TRANSFER_SRC_OPTIMAL,
            Lay::TRANSFER_DST_OPTIMAL,
            Lay::PRESENT_SRC_KHR,
        );
        let table = [
            (undef, col, top, none, color, crw),
            (col, col, color, cw, color, crw),
            (tsrc, col, xfer, tr, color, crw),
            (undef, tsrc, top, none, xfer, tr),
            (col, tsrc, color, cw, xfer, tr),
            (tsrc, tsrc, xfer, tr, xfer, tr),
            (undef, tdst, top, none, xfer, tw),
            (col, tdst, color, cw, xfer, tw),
            (tdst, col, xfer, tw, color, crw),
            (tdst, tsrc, xfer, tw, xfer, tr),
            (tsrc, tdst, xfer, tr, xfer, tw),
            (tdst, pres, xfer, tw, bot, none),
        ];
        for (old, new, src_stage, src_access, dst_stage, dst_access) in table {
            assert_eq!(
                layout_transition_sync(old, new),
                Ok(LayoutSyncSpec {
                    src_stage,
                    src_access,
                    dst_stage,
                    dst_access,
                })
            );
        }
        assert_eq!(
            layout_transition_sync(pres, col),
            Err(VkBackendError::RecorderStateViolation(
                "unsupported_image_layout_transition"
            ))
        );
    }

    fn begin_cb(dev: &ash::Device, cb: vk::CommandBuffer) {
        let info = vk::CommandBufferBeginInfo::default()
            .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT);
        // SAFETY: `cb` is idle and allocated from a resettable pool on `dev`.
        unsafe { dev.reset_command_buffer(cb, vk::CommandBufferResetFlags::empty()) }.unwrap();
        // SAFETY: `cb` is in initial state after reset.
        unsafe { dev.begin_command_buffer(cb, &info) }.unwrap();
    }

    fn red_quad_bytes() -> Vec<u8> {
        let q = |pos_ndc| QuadVertex {
            pos_ndc,
            color_rgba: [1.0, 0.0, 0.0, 1.0],
        };
        encode_quad_vertices_le(&[
            q([-0.5, -0.5]),
            q([0.5, -0.5]),
            q([0.5, 0.5]),
            q([-0.5, -0.5]),
            q([0.5, 0.5]),
            q([-0.5, 0.5]),
        ])
    }

    struct TestScene {
        ctx: VkHeadlessContext,
        staging: VkBufferEntry,
        vb: VkBufferEntry,
        vb_sz: u64,
        img: VkImageEntry,
        inter: VkTransferImage,
        aux: VkTransferImage,
        layout: vk::PipelineLayout,
        pipeline: vk::Pipeline,
        rb_full: VkBufferEntry,
        rb_small: VkBufferEntry,
        sc_slot: Option<HeadlessSwapchain>,
    }

    impl TestScene {
        fn new() -> Self {
            let ctx = VkHeadlessContext::new(&VkHeadlessConfig {
                require_validation: true,
                extra_instance_extensions: Vec::new(),
                extra_device_extensions: Vec::new(),
                device_name_filter: None,
            })
            .unwrap();
            let host =
                vk::MemoryPropertyFlags::HOST_VISIBLE.bitor(vk::MemoryPropertyFlags::HOST_COHERENT);
            let verts = red_quad_bytes();
            let vb_sz = u64::try_from(verts.len()).unwrap();
            let staging =
                VkBufferEntry::create(&ctx, vb_sz, vk::BufferUsageFlags::TRANSFER_SRC, host, false)
                    .unwrap();
            staging.write_host(&ctx, &verts).unwrap();
            let vb_use =
                vk::BufferUsageFlags::VERTEX_BUFFER.bitor(vk::BufferUsageFlags::TRANSFER_DST);
            let vb = VkBufferEntry::create(
                &ctx,
                vb_sz.saturating_add(24),
                vb_use,
                vk::MemoryPropertyFlags::DEVICE_LOCAL,
                true,
            )
            .unwrap();
            let img = VkImageEntry::create_color(&ctx, 64, 64, PixelFormat::Rgba8Unorm).unwrap();
            let mut sc_slot: Option<HeadlessSwapchain> = None;
            let mut retired = std::collections::VecDeque::new();
            let mut hook = SwapchainHookState::new();
            ensure_swapchain(
                &ctx,
                &mut sc_slot,
                &mut retired,
                &mut hook,
                GpuFenceSeq::ZERO,
                64,
                64,
                PixelFormat::Rgba8Unorm,
            )
            .unwrap();
            let sc_vk_fmt = sc_slot.as_ref().unwrap().vk_format;
            let inter = VkTransferImage::create(&ctx, 64, 64, sc_vk_fmt).unwrap();
            let aux = VkTransferImage::create(&ctx, 32, 32, vk::Format::R8G8B8A8_UNORM).unwrap();
            let layout = create_quad_pipeline_layout(&ctx).unwrap();
            let pipeline = create_quad_pipeline(&ctx, layout).unwrap();
            let rb_full = VkBufferEntry::create(
                &ctx,
                64 * 64 * 4,
                vk::BufferUsageFlags::TRANSFER_DST,
                host,
                false,
            )
            .unwrap();
            let rb_small =
                VkBufferEntry::create(&ctx, 16, vk::BufferUsageFlags::TRANSFER_DST, host, false)
                    .unwrap();
            Self {
                ctx,
                staging,
                vb,
                vb_sz,
                img,
                inter,
                aux,
                layout,
                pipeline,
                rb_full,
                rb_small,
                sc_slot,
            }
        }

        fn acquire_image(&self) -> (u32, vk::Image) {
            let dev = self.ctx.handles().unwrap().device().unwrap();
            let sc = self.sc_slot.as_ref().unwrap();
            // SAFETY: `sc.swapchain` and `sc.acquire_fence` are live on `dev`.
            let (idx, _) = unsafe {
                sc.loader.acquire_next_image(
                    sc.swapchain,
                    u64::MAX,
                    vk::Semaphore::null(),
                    sc.acquire_fence,
                )
            }
            .unwrap();
            // SAFETY: `sc.acquire_fence` was submitted to `acquire_next_image` above.
            unsafe { dev.wait_for_fences(&[sc.acquire_fence], true, u64::MAX) }.unwrap();
            // SAFETY: `sc.acquire_fence` is signaled and idle after `wait_for_fences`.
            unsafe { dev.reset_fences(&[sc.acquire_fence]) }.unwrap();
            (idx, sc.images[usize::try_from(idx).unwrap()])
        }

        fn submit_present_and_wait(&self, img_idx: u32, fence: GpuFenceSeq) {
            let h = self.ctx.handles().unwrap();
            let (dev, cb) = (h.device().unwrap(), h.command_buffer);
            let sc = self.sc_slot.as_ref().unwrap();
            let render_done = sc.render_finished[usize::try_from(img_idx).unwrap()];
            // SAFETY: `cb` is recording outside any render pass.
            unsafe { dev.end_command_buffer(cb) }.unwrap();
            let (sig_vals, sig_sems, cbs) =
                ([fence.get(), 0], [h.timeline_semaphore, render_done], [cb]);
            let mut tl =
                vk::TimelineSemaphoreSubmitInfo::default().signal_semaphore_values(&sig_vals);
            let sub = vk::SubmitInfo::default()
                .command_buffers(&cbs)
                .signal_semaphores(&sig_sems)
                .push_next(&mut tl);
            // SAFETY: `h.queue`, `cb`, `timeline_semaphore`, and `render_done` belong to live `dev`.
            unsafe { dev.queue_submit(h.queue, &[sub], vk::Fence::null()) }.unwrap();
            let (wait_sems, scs, idxs) = ([render_done], [sc.swapchain], [img_idx]);
            let pres = vk::PresentInfoKHR::default()
                .wait_semaphores(&wait_sems)
                .swapchains(&scs)
                .image_indices(&idxs);
            // SAFETY: `img_idx` was acquired above and `render_done` is signaled by `queue_submit`.
            unsafe { sc.loader.queue_present(h.queue, &pres) }.unwrap();
            wait_timeline_semaphore(dev, h.timeline_semaphore, fence).unwrap();
        }

        fn record_copy_pass(&self, sc_img: vk::Image, plan: &ValidatedPresentPlan) {
            let h = self.ctx.handles().unwrap();
            let (dev, cb) = (h.device().unwrap(), h.command_buffer);
            begin_cb(dev, cb);
            // Partial copy (`size < staging`, `dst_offset + size == vb`) followed by full VB upload.
            cmd_copy_buffer_with_barriers(dev, cb, &self.staging, &self.vb, self.vb_sz, 24)
                .unwrap();
            cmd_copy_buffer_with_barriers(dev, cb, &self.staging, &self.vb, 0, self.vb_sz).unwrap();
            cmd_image_barrier(
                dev,
                cb,
                self.img.image,
                Lay::UNDEFINED,
                Lay::COLOR_ATTACHMENT_OPTIMAL,
            )
            .unwrap();
            cmd_begin_color_rendering(dev, cb, &self.img, 64, 64, Some([0.0, 0.0, 1.0, 1.0]))
                .unwrap();
            cmd_draw_quad(
                dev,
                cb,
                QuadDrawArgs {
                    pipeline: self.pipeline,
                    vb: self.vb.buffer,
                    offset_bytes: 0,
                    vertex_count: 6,
                    binds: DrawBindMask {
                        bind_pipeline: true,
                        bind_vertex_buffer: true,
                        emit_dynamic_state: true,
                    },
                    extent: [64, 64],
                },
            )
            .unwrap();
            // SAFETY: `cb` has an open dynamic rendering pass.
            unsafe { dev.cmd_end_rendering(cb) };
            cmd_image_barrier(
                dev,
                cb,
                self.img.image,
                Lay::COLOR_ATTACHMENT_OPTIMAL,
                Lay::COLOR_ATTACHMENT_OPTIMAL,
            )
            .unwrap();
            cmd_begin_color_rendering(dev, cb, &self.img, 64, 64, None).unwrap();
            // SAFETY: `cb` has an open dynamic rendering pass.
            unsafe { dev.cmd_end_rendering(cb) };
            cmd_image_barrier(
                dev,
                cb,
                self.img.image,
                Lay::COLOR_ATTACHMENT_OPTIMAL,
                Lay::TRANSFER_SRC_OPTIMAL,
            )
            .unwrap();
            cmd_present_via_intermediate(
                dev,
                cb,
                PresentTransferArgs {
                    src_img: self.img.image,
                    aux_crop: None,
                    inter_img: self.inter.image,
                    inter_old_layout: self.inter.layout,
                    sc_img,
                    rb_buf: &self.rb_full,
                    plan,
                },
            )
            .unwrap();
        }

        fn finish(mut self) {
            let dev = self.ctx.handles().unwrap().device().unwrap();
            // SAFETY: Test fixture shutdown drain before destroying swapchain and child handles.
            unsafe { dev.device_wait_idle() }.unwrap();
            self.sc_slot.take().unwrap().destroy_after_device_idle(dev);
            // SAFETY: Timeline fence completed; destroys test pipeline before layout.
            unsafe { dev.destroy_pipeline(self.pipeline, None) };
            // SAFETY: Pipeline destroyed; destroys test layout.
            unsafe { dev.destroy_pipeline_layout(self.layout, None) };
            for b in [self.rb_small, self.rb_full, self.vb, self.staging] {
                b.destroy(&self.ctx);
            }
            self.aux.destroy(&self.ctx);
            self.inter.destroy(&self.ctx);
            self.img.destroy(&self.ctx);
            assert_eq!(self.ctx.finish().unwrap().error_count, 0);
        }
        fn assert_recording_guards(&self) {
            let h = self.ctx.handles().unwrap();
            let (dev, cb) = (h.device().unwrap(), h.command_buffer);
            assert_eq!(
                cmd_copy_buffer_with_barriers(dev, cb, &self.staging, &self.vb, 0, 0),
                Err(VkBackendError::RecorderStateViolation(
                    "copy_buffer_zero_size"
                ))
            );
            for (off, sz) in [
                (0, self.vb_sz.saturating_add(1)),
                (25, self.vb_sz),
                (u64::MAX, 1),
            ] {
                assert_eq!(
                    cmd_copy_buffer_with_barriers(dev, cb, &self.staging, &self.vb, off, sz),
                    Err(VkBackendError::RecorderStateViolation(
                        "copy_buffer_range_oob"
                    ))
                );
            }
            let over_u16 = u32::from(u16::MAX) + 1;
            for extent in [[over_u16, 64], [64, over_u16]] {
                let args = QuadDrawArgs {
                    pipeline: self.pipeline,
                    vb: self.vb.buffer,
                    offset_bytes: 0,
                    vertex_count: 6,
                    binds: DrawBindMask {
                        bind_pipeline: false,
                        bind_vertex_buffer: false,
                        emit_dynamic_state: true,
                    },
                    extent,
                };
                assert_eq!(
                    cmd_draw_quad(dev, cb, args),
                    Err(VkBackendError::RecorderStateViolation(
                        "viewport_exceeds_u16_max"
                    ))
                );
            }
            for (w, h_px) in [(0, 64), (64, 0), (65, 64), (64, 65)] {
                assert_eq!(
                    cmd_begin_color_rendering(dev, cb, &self.img, w, h_px, None),
                    Err(VkBackendError::RecorderStateViolation(
                        "render_area_exceeds_image"
                    ))
                );
            }
        }
    }

    #[test]
    fn llvmpipe_upload_render_copy_blit_readback_and_timeline_wait() {
        let mut scene = TestScene::new();
        scene.assert_recording_guards();
        let h = scene.ctx.handles().unwrap();
        let (dev, cb) = (h.device().unwrap(), h.command_buffer);
        let sc_vk_fmt = scene.sc_slot.as_ref().unwrap().vk_format;
        let mk_plan = |x, y, w, h_px| {
            let p = sample_present(
                SurfaceRect {
                    x,
                    y,
                    width: w,
                    height: h_px,
                },
                64,
                64,
                PixelFormat::Rgba8Unorm,
                PresentTransform::Identity,
            );
            validate_present_bounds(&p, 64, 64, sc_vk_fmt).unwrap()
        };

        let (idx1, sc_img1) = scene.acquire_image();
        let copy_plan = mk_plan(0, 0, 64, 64);
        let err_small = cmd_present_via_intermediate(
            dev,
            cb,
            PresentTransferArgs {
                src_img: scene.img.image,
                aux_crop: None,
                inter_img: scene.inter.image,
                inter_old_layout: scene.inter.layout,
                sc_img: sc_img1,
                rb_buf: &scene.rb_small,
                plan: &copy_plan,
            },
        );
        assert_eq!(
            err_small,
            Err(VkBackendError::ReadbackError(String::from(
                "readback_buffer_too_small"
            )))
        );
        scene.record_copy_pass(sc_img1, &copy_plan);
        scene.submit_present_and_wait(idx1, GpuFenceSeq::new(1));
        scene.inter.layout = Lay::TRANSFER_SRC_OPTIMAL;
        let mut rgba = scene.rb_full.read_host(&scene.ctx, 64 * 64 * 4).unwrap();
        normalize_present_readback_rgba8(&mut rgba, sc_vk_fmt).unwrap();
        assert_eq!(&rgba[0..4], &[0, 0, 255, 255]);
        let center = (32 * 64 + 32) * 4;
        assert_eq!(&rgba[center..center + 4], &[255, 0, 0, 255]);

        let (idx2, sc_img2) = scene.acquire_image();
        let blit_plan = mk_plan(16, 16, 32, 32);
        assert!(blit_plan.needs_crop_aux);
        let mk_blit_args = |aux_crop| PresentTransferArgs {
            src_img: scene.img.image,
            aux_crop,
            inter_img: scene.inter.image,
            inter_old_layout: scene.inter.layout,
            sc_img: sc_img2,
            rb_buf: &scene.rb_full,
            plan: &blit_plan,
        };
        assert_eq!(
            cmd_present_via_intermediate(dev, cb, mk_blit_args(None)),
            Err(VkBackendError::RecorderStateViolation(
                "present_crop_aux_mismatch"
            ))
        );
        begin_cb(dev, cb);
        cmd_present_via_intermediate(
            dev,
            cb,
            mk_blit_args(Some((scene.aux.image, scene.aux.layout))),
        )
        .unwrap();
        scene.submit_present_and_wait(idx2, GpuFenceSeq::new(2));
        let mut scaled = scene.rb_full.read_host(&scene.ctx, 64 * 64 * 4).unwrap();
        normalize_present_readback_rgba8(&mut scaled, sc_vk_fmt).unwrap();
        assert_eq!(&scaled[0..4], &[255, 0, 0, 255]);
        assert_eq!(&scaled[center..center + 4], &[255, 0, 0, 255]);
        scene.finish();
    }

    #[test]
    fn llvmpipe_bgra8_intermediate_blit_swizzles_channels_and_cpu_normalizes_to_rgba8() {
        let ctx = VkHeadlessContext::new(&VkHeadlessConfig {
            require_validation: true,
            extra_instance_extensions: Vec::new(),
            extra_device_extensions: Vec::new(),
            device_name_filter: None,
        })
        .unwrap();
        let host =
            vk::MemoryPropertyFlags::HOST_VISIBLE.bitor(vk::MemoryPropertyFlags::HOST_COHERENT);
        let src = VkImageEntry::create_color(&ctx, 4, 4, PixelFormat::Rgba8Unorm).unwrap();
        let bgra_inter = VkTransferImage::create(&ctx, 4, 4, vk::Format::B8G8R8A8_UNORM).unwrap();
        let bgra_dst = VkTransferImage::create(&ctx, 4, 4, vk::Format::B8G8R8A8_UNORM).unwrap();
        let rb = VkBufferEntry::create(&ctx, 64, vk::BufferUsageFlags::TRANSFER_DST, host, false)
            .unwrap();
        let pkt = sample_present(
            SurfaceRect {
                x: 0,
                y: 0,
                width: 4,
                height: 4,
            },
            4,
            4,
            PixelFormat::Rgba8Unorm,
            PresentTransform::Identity,
        );
        let plan = validate_present_bounds(&pkt, 4, 4, vk::Format::B8G8R8A8_UNORM).unwrap();
        assert!(!plan.use_copy);

        {
            let h = ctx.handles().unwrap();
            let (dev, cb) = (h.device().unwrap(), h.command_buffer);
            begin_cb(dev, cb);
            cmd_image_barrier(
                dev,
                cb,
                src.image,
                Lay::UNDEFINED,
                Lay::COLOR_ATTACHMENT_OPTIMAL,
            )
            .unwrap();
            // Asymmetric R/B clear: R=240, G=120, B=30, A=255.
            cmd_begin_color_rendering(
                dev,
                cb,
                &src,
                4,
                4,
                Some([240.0 / 255.0, 120.0 / 255.0, 30.0 / 255.0, 1.0]),
            )
            .unwrap();
            // SAFETY: `cb` has an open dynamic rendering pass.
            unsafe { dev.cmd_end_rendering(cb) };
            cmd_image_barrier(
                dev,
                cb,
                src.image,
                Lay::COLOR_ATTACHMENT_OPTIMAL,
                Lay::TRANSFER_SRC_OPTIMAL,
            )
            .unwrap();
            cmd_present_via_intermediate(
                dev,
                cb,
                PresentTransferArgs {
                    src_img: src.image,
                    aux_crop: None,
                    inter_img: bgra_inter.image,
                    inter_old_layout: bgra_inter.layout,
                    sc_img: bgra_dst.image,
                    rb_buf: &rb,
                    plan: &plan,
                },
            )
            .unwrap();
            // SAFETY: `cb` is recording outside a render pass.
            unsafe { dev.end_command_buffer(cb) }.unwrap();
            let (sig_vals, sig_sems, cbs) = ([1_u64], [h.timeline_semaphore], [cb]);
            let mut tl =
                vk::TimelineSemaphoreSubmitInfo::default().signal_semaphore_values(&sig_vals);
            let sub = vk::SubmitInfo::default()
                .command_buffers(&cbs)
                .signal_semaphores(&sig_sems)
                .push_next(&mut tl);
            // SAFETY: `h.queue`, `cb`, and `timeline_semaphore` belong to live `dev`.
            unsafe { dev.queue_submit(h.queue, &[sub], vk::Fence::null()) }.unwrap();
            wait_timeline_semaphore(dev, h.timeline_semaphore, GpuFenceSeq::new(1)).unwrap();
        }
        let mut raw = rb.read_host(&ctx, 64).unwrap();
        // Raw BGRA8 bytes from GPU have B=30, G=120, R=240, A=255.
        assert_eq!(&raw[0..4], &[30, 120, 240, 255]);
        normalize_present_readback_rgba8(&mut raw, vk::Format::B8G8R8A8_UNORM).unwrap();
        // Normalized canonical RGBA8 bytes restore R=240, G=120, B=30, A=255.
        assert_eq!(&raw[0..4], &[240, 120, 30, 255]);

        rb.destroy(&ctx);
        bgra_dst.destroy(&ctx);
        bgra_inter.destroy(&ctx);
        src.destroy(&ctx);
        assert_eq!(ctx.finish().unwrap().error_count, 0);
    }

    #[test]
    fn wait_timeline_semaphore_blocks_until_host_signal() {
        use std::sync::atomic::{AtomicBool, Ordering};
        use std::time::Duration;

        let ctx = VkHeadlessContext::new(&VkHeadlessConfig {
            require_validation: true,
            extra_instance_extensions: Vec::new(),
            extra_device_extensions: Vec::new(),
            device_name_filter: None,
        })
        .unwrap();
        let h = ctx.handles().unwrap();
        let dev = h.device().unwrap();
        let sem = h.timeline_semaphore;
        let signaled = AtomicBool::new(false);
        let (wait_res, sig_res, was_signaled) = std::thread::scope(|s| {
            let tx = s.spawn(|| {
                std::thread::sleep(Duration::from_millis(30));
                signaled.store(true, Ordering::Release);
                let info = vk::SemaphoreSignalInfo::default().semaphore(sem).value(1);
                // SAFETY: `dev` has `timelineSemaphore` enabled and `sem` outlives this scope.
                unsafe { dev.signal_semaphore(&info) }
            });
            let w = wait_timeline_semaphore(dev, sem, GpuFenceSeq::new(1));
            let seen = signaled.load(Ordering::Acquire);
            (w, tx.join(), seen)
        });
        assert!(sig_res.unwrap().is_ok());
        assert!(wait_res.is_ok());
        assert!(was_signaled);
        assert_eq!(ctx.finish().unwrap().error_count, 0);
    }

    #[test]
    fn classify_wait_result_distinguishes_completed_device_lost_and_still_in_flight() {
        assert_eq!(
            classify_wait_result("vkWaitSemaphores", Ok(())),
            WaitOutcome::Completed
        );
        assert_eq!(
            classify_wait_result("vkWaitSemaphores", Err(vk::Result::ERROR_DEVICE_LOST)),
            WaitOutcome::DeviceLost
        );
        assert_eq!(
            classify_wait_result(
                "vkWaitSemaphores",
                Err(vk::Result::ERROR_OUT_OF_HOST_MEMORY)
            ),
            WaitOutcome::StillInFlight(VkBackendError::VulkanApi {
                op: "vkWaitSemaphores",
                code: vk::Result::ERROR_OUT_OF_HOST_MEMORY.as_raw(),
            })
        );
        assert_eq!(
            classify_wait_result(
                "vkDeviceWaitIdle",
                Err(vk::Result::ERROR_OUT_OF_DEVICE_MEMORY)
            ),
            WaitOutcome::StillInFlight(VkBackendError::VulkanApi {
                op: "vkDeviceWaitIdle",
                code: vk::Result::ERROR_OUT_OF_DEVICE_MEMORY.as_raw(),
            })
        );
    }

    #[test]
    fn pure_validate_render_pass_init_enforces_full_clear_and_allows_partial_after_init() {
        use VkBackendError::RecorderStateViolation as V;

        // Bounds errors fail closed regardless of initialization state.
        for initialized in [false, true] {
            for (w, h) in [(0, 16), (16, 0), (17, 16), (16, 17)] {
                assert_eq!(
                    validate_render_pass_init(initialized, w, h, 16, 16, true),
                    Err(V("render_area_exceeds_image"))
                );
            }
        }
        // Uninitialized image rejects LOAD and any partial clear (width or height < extent).
        assert_eq!(
            validate_render_pass_init(false, 16, 16, 16, 16, false),
            Err(V("load_uninitialized_image"))
        );
        for (w, h) in [(8, 8), (8, 16), (16, 8)] {
            assert_eq!(
                validate_render_pass_init(false, w, h, 16, 16, true),
                Err(V("partial_initial_clear_uninitialized_image"))
            );
        }
        // Full clear initializes an uninitialized image.
        assert_eq!(
            validate_render_pass_init(false, 16, 16, 16, 16, true),
            Ok(())
        );
        // Once initialized, partial clear and partial/full LOAD are all allowed.
        for (w, h, has_clear) in [(8, 8, true), (8, 16, true), (16, 8, false), (16, 16, false)] {
            assert_eq!(
                validate_render_pass_init(true, w, h, 16, 16, has_clear),
                Ok(())
            );
        }
    }
}
