//! Clears, uploads and readbacks of the exact render targets.

use std::ops::BitOr;

use ash::vk;
use ash::vk::{
    BufferUsageFlags as BufUse, ImageLayout as Lay, MemoryPropertyFlags as Mpf,
    PipelineStageFlags as Stg,
};

use super::barriers::make_readback_host_barrier;
use super::descriptors::host_readback_buffer_barrier;
use super::formats::{Maxwell3dClearColor, clear_color_to_vk};
use super::targets::{validate_readback_rgba_vk_format, validate_scaled_readback_blit_features};
use super::viewport::{Maxwell3dScissor, needs_scaled_readback, resolve_scaled_clear_rect};
use super::{COLOR_LAYERS, Maxwell3dVkSession, Res, finished_err};
use crate::cmd_ops::{cmd_image_barrier, normalize_present_readback_rgba8};
use crate::maxwell_3d_state::{
    DEPTH_LAYERS, DepthState, MaxwellDepthFormat, MaxwellDepthTarget, RasterizerState,
    STENCIL_LAYERS, cmd_depth_barrier, cmd_depth_barrier_to_attachment, f32_to_z24,
    validate_clear_depth, z24_to_f32,
};
use crate::resources::{VkBufferEntry, VkTransferImage, dev_handles};
use crate::{VkBackendError as E, VkHeadlessContext};

pub(super) fn ensure_staging_buffer<'a>(
    slot: &'a mut Option<VkBufferEntry>,
    ctx: &VkHeadlessContext,
    min_size: u64,
    usage: BufUse,
    readback: bool,
) -> Res<&'a VkBufferEntry> {
    let alloc_size = min_size.max(1);
    let needs_new = match slot.as_ref() {
        Some(buf) => buf.size_bytes < alloc_size,
        None => true,
    };
    if needs_new {
        if let Some(old) = slot.take() {
            old.destroy(ctx);
        }
        let buf = if readback {
            VkBufferEntry::create_readback(ctx, alloc_size, usage)?
        } else {
            let host_flags = Mpf::HOST_VISIBLE.bitor(Mpf::HOST_COHERENT);
            VkBufferEntry::create(ctx, alloc_size, usage, host_flags, false)?
        };
        *slot = Some(buf);
    }
    slot.as_ref().ok_or_else(finished_err)
}

pub(crate) const DEPTH_FALLBACK_D24_VIA_D32_LOG: &str = "[VkDepthFallback] logical=D24UnormS8Uint physical=D32_SFLOAT_S8_UINT reason=d24_unorm_s8_unsupported";
pub(crate) const DEPTH_FALLBACK_D24_EARLY_Z_UNQUANTIZED_LOG: &str = "[VkDepthFallback] logical=D24UnormS8Uint physical=D32_SFLOAT_S8_UINT reason=mandated_early_z_omits_frag_depth_quantization";

pub(super) fn record_depth_fallback_if_emulated(
    emulated_d24_via_d32: bool,
    count: &mut u64,
    logs: &mut Vec<String>,
) {
    if emulated_d24_via_d32 {
        *count = count.saturating_add(1);
        if logs.is_empty() {
            logs.push(String::from(DEPTH_FALLBACK_D24_VIA_D32_LOG));
        }
    }
}

pub(super) fn record_d24_early_z_unquantized_fallback(
    emulated_d24_via_d32: bool,
    depth_state: DepthState,
    rasterizer_state: &RasterizerState,
    count: &mut u64,
    logs: &mut Vec<String>,
) {
    if emulated_d24_via_d32
        && (depth_state.test_enable || depth_state.write_enable)
        && !rasterizer_state.rasterizer_discard_enable
        && rasterizer_state.mandated_early_z
    {
        *count = count.saturating_add(1);
        if !logs
            .iter()
            .any(|l| l == DEPTH_FALLBACK_D24_EARLY_Z_UNQUANTIZED_LOG)
        {
            logs.push(String::from(DEPTH_FALLBACK_D24_EARLY_Z_UNQUANTIZED_LOG));
        }
    }
}

pub(super) fn validate_depth_upload_bytes(
    d: &MaxwellDepthTarget,
    expected_format: MaxwellDepthFormat,
    bytes_len: usize,
) -> Res<u64> {
    if d.format != expected_format {
        return Err(E::RecorderStateViolation("depth_format_mismatch"));
    }
    let expected_u64 = u64::from(d.width)
        .checked_mul(u64::from(d.height))
        .and_then(|px| px.checked_mul(4))
        .ok_or(E::RecorderStateViolation("depth_upload_size_mismatch"))?;
    let actual_u64 = u64::try_from(bytes_len)
        .map_err(|_| E::RecorderStateViolation("depth_upload_size_mismatch"))?;
    if actual_u64 != expected_u64 {
        return Err(E::RecorderStateViolation("depth_upload_size_mismatch"));
    }
    Ok(expected_u64)
}

pub(super) fn encode_u24_le_to_f32_le(z24_words_le: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(z24_words_le.len());
    for chunk in z24_words_le.as_chunks::<4>().0 {
        let f = z24_to_f32(u32::from_le_bytes(*chunk));
        out.extend_from_slice(&f.to_le_bytes());
    }
    out
}

pub(crate) fn decode_f32_le_to_u24_le(bytes: &mut [u8]) {
    for chunk in bytes.as_chunks_mut::<4>().0 {
        let z = f32_to_z24(f32::from_le_bytes(*chunk));
        *chunk = z.to_le_bytes();
    }
}

impl Maxwell3dVkSession {
    /// Uploads raw tightly-packed target-format pixels (`width * height * bpp` bytes in native
    /// target byte order) into offscreen color target `0`.
    pub fn upload_color_target_raw(&mut self, pixels: &[u8]) -> Res<()> {
        self.upload_color_target_raw_at(0, pixels)
    }

    /// Uploads raw tightly-packed target-format pixels (`width * height * bpp` bytes in native
    /// target byte order) into offscreen color target `attachment_index` so guest CPU/I2M/DMA
    /// writes remain the source of truth before draws.
    pub fn upload_color_target_raw_at(
        &mut self,
        attachment_index: usize,
        pixels: &[u8],
    ) -> Res<()> {
        if self.sample_count.is_multisampled() {
            return Err(E::UnsupportedPacket("msaa_direct_transfer_unsupported"));
        }
        let (old_layout, image, width, height, bpp) = {
            let t = self
                .targets
                .get(attachment_index)
                .ok_or_else(finished_err)?;
            (
                t.layout,
                t.image,
                t.width,
                t.height,
                t.rt_format.bytes_per_pixel(),
            )
        };
        let expected_u64 = u64::from(width)
            .checked_mul(u64::from(height))
            .and_then(|px| px.checked_mul(u64::from(bpp)))
            .ok_or(E::RecorderStateViolation("color_upload_size_mismatch"))?;
        let actual_u64 = u64::try_from(pixels.len())
            .map_err(|_| E::RecorderStateViolation("color_upload_size_mismatch"))?;
        if actual_u64 != expected_u64 {
            return Err(E::RecorderStateViolation("color_upload_size_mismatch"));
        }
        let host_flags = Mpf::HOST_VISIBLE.bitor(Mpf::HOST_COHERENT);
        let staging = {
            let ctx = self.context.as_ref().ok_or_else(finished_err)?;
            let buf =
                VkBufferEntry::create(ctx, expected_u64, BufUse::TRANSFER_SRC, host_flags, false)?;
            if let Err(e) = buf.write_host(ctx, pixels) {
                buf.destroy(ctx);
                return Err(e);
            }
            buf
        };
        let copy_res =
            self.record_and_submit_color_upload(image, old_layout, &staging, width, height);
        if let Some(ctx) = self.context.as_ref() {
            staging.destroy(ctx);
        }
        copy_res?;
        if let Some(t) = self.targets.get_mut(attachment_index) {
            t.layout = Lay::COLOR_ATTACHMENT_OPTIMAL;
            t.initialized = true;
        }
        Ok(())
    }

    fn record_and_submit_color_upload(
        &mut self,
        image: vk::Image,
        old_layout: Lay,
        staging: &VkBufferEntry,
        width: u32,
        height: u32,
    ) -> Res<()> {
        let cb = self.begin_command_buffer()?;
        {
            let ctx = self.context.as_ref().ok_or_else(finished_err)?;
            let (_, dev) = dev_handles(ctx)?;
            cmd_image_barrier(dev, cb, image, old_layout, Lay::TRANSFER_DST_OPTIMAL)?;
            let copy = [vk::BufferImageCopy::default()
                .image_subresource(COLOR_LAYERS)
                .image_extent(vk::Extent3D {
                    width,
                    height,
                    depth: 1,
                })];
            // SAFETY: `staging.buffer` holds `width * height * 4` bytes and `image` is in `TRANSFER_DST_OPTIMAL`.
            unsafe {
                dev.cmd_copy_buffer_to_image(
                    cb,
                    staging.buffer,
                    image,
                    Lay::TRANSFER_DST_OPTIMAL,
                    &copy,
                );
            }
            cmd_image_barrier(
                dev,
                cb,
                image,
                Lay::TRANSFER_DST_OPTIMAL,
                Lay::COLOR_ATTACHMENT_OPTIMAL,
            )?;
        }
        self.submit_and_wait(cb)
    }

    /// Uploads raw tightly-packed `D32_SFLOAT` depth bytes (`width * height * 4` bytes) into the
    /// offscreen `D32_SFLOAT_S8_UINT` depth target so guest RAM remains the source of truth for `ZETA`.
    pub fn upload_depth_target_f32(&mut self, bytes: &[u8]) -> Res<()> {
        self.upload_depth_aspect_4b(MaxwellDepthFormat::D32SfloatS8Uint, bytes)
    }

    /// Uploads raw tightly-packed `X8_D24_UNORM_PACK32` depth words (`width * height * 4` bytes,
    /// little-endian, low 24 bits) into the offscreen `D24_UNORM_S8_UINT` depth target (converting
    /// `u24 -> f32` when emulated via `D32_SFLOAT_S8_UINT`).
    pub fn upload_depth_target_u24(&mut self, z24_words_le: &[u8]) -> Res<()> {
        let emulated = {
            let d = self.depth_target.as_ref().ok_or_else(finished_err)?;
            let _ = validate_depth_upload_bytes(
                d,
                MaxwellDepthFormat::D24UnormS8Uint,
                z24_words_le.len(),
            )?;
            d.emulated_d24_via_d32
        };
        let staging_bytes = if emulated {
            encode_u24_le_to_f32_le(z24_words_le)
        } else {
            let mut masked = z24_words_le.to_vec();
            for chunk in masked.as_chunks_mut::<4>().0 {
                chunk[3] = 0;
            }
            masked
        };
        self.upload_depth_aspect_4b(MaxwellDepthFormat::D24UnormS8Uint, &staging_bytes)
    }

    fn upload_depth_aspect_4b(
        &mut self,
        expected_format: MaxwellDepthFormat,
        bytes: &[u8],
    ) -> Res<()> {
        if self.sample_count.is_multisampled() {
            return Err(E::UnsupportedPacket("msaa_direct_transfer_unsupported"));
        }
        let (old_layout, image, width, height, expected_u64) = {
            let d = self.depth_target.as_ref().ok_or_else(finished_err)?;
            let expected_u64 = validate_depth_upload_bytes(d, expected_format, bytes.len())?;
            (d.layout, d.image, d.width, d.height, expected_u64)
        };
        let host_flags = Mpf::HOST_VISIBLE.bitor(Mpf::HOST_COHERENT);
        let staging = {
            let ctx = self.context.as_ref().ok_or_else(finished_err)?;
            let buf =
                VkBufferEntry::create(ctx, expected_u64, BufUse::TRANSFER_SRC, host_flags, false)?;
            if let Err(e) = buf.write_host(ctx, bytes) {
                buf.destroy(ctx);
                return Err(e);
            }
            buf
        };
        let copy_res = self.record_and_submit_depth_stencil_upload(
            image,
            old_layout,
            &staging,
            width,
            height,
            DEPTH_LAYERS,
        );
        if let Some(ctx) = self.context.as_ref() {
            staging.destroy(ctx);
        }
        copy_res?;
        if let Some(d) = self.depth_target.as_mut() {
            d.layout = Lay::DEPTH_STENCIL_ATTACHMENT_OPTIMAL;
            d.initialized = true;
        }
        Ok(())
    }

    /// Uploads raw tightly-packed `S8_UINT` stencil bytes (`width * height` bytes) into the
    /// offscreen depth/stencil target so guest RAM remains the source of truth for stencil.
    pub fn upload_stencil_target_u8(&mut self, bytes: &[u8]) -> Res<()> {
        if self.sample_count.is_multisampled() {
            return Err(E::UnsupportedPacket("msaa_direct_transfer_unsupported"));
        }
        let (old_layout, image, width, height) = {
            let d = self.depth_target.as_ref().ok_or_else(finished_err)?;
            (d.layout, d.image, d.width, d.height)
        };
        let expected_u64 = u64::from(width)
            .checked_mul(u64::from(height))
            .ok_or(E::RecorderStateViolation("stencil_upload_size_mismatch"))?;
        let actual_u64 = u64::try_from(bytes.len())
            .map_err(|_| E::RecorderStateViolation("stencil_upload_size_mismatch"))?;
        if actual_u64 != expected_u64 {
            return Err(E::RecorderStateViolation("stencil_upload_size_mismatch"));
        }
        let host_flags = Mpf::HOST_VISIBLE.bitor(Mpf::HOST_COHERENT);
        let staging = {
            let ctx = self.context.as_ref().ok_or_else(finished_err)?;
            let buf =
                VkBufferEntry::create(ctx, expected_u64, BufUse::TRANSFER_SRC, host_flags, false)?;
            if let Err(e) = buf.write_host(ctx, bytes) {
                buf.destroy(ctx);
                return Err(e);
            }
            buf
        };
        let copy_res = self.record_and_submit_depth_stencil_upload(
            image,
            old_layout,
            &staging,
            width,
            height,
            STENCIL_LAYERS,
        );
        if let Some(ctx) = self.context.as_ref() {
            staging.destroy(ctx);
        }
        copy_res?;
        if let Some(d) = self.depth_target.as_mut() {
            d.layout = Lay::DEPTH_STENCIL_ATTACHMENT_OPTIMAL;
            d.stencil_initialized = true;
        }
        Ok(())
    }

    fn record_and_submit_depth_stencil_upload(
        &mut self,
        image: vk::Image,
        old_layout: Lay,
        staging: &VkBufferEntry,
        width: u32,
        height: u32,
        layers: vk::ImageSubresourceLayers,
    ) -> Res<()> {
        let cb = self.begin_command_buffer()?;
        {
            let ctx = self.context.as_ref().ok_or_else(finished_err)?;
            let (_, dev) = dev_handles(ctx)?;
            cmd_depth_barrier(dev, cb, image, old_layout, Lay::TRANSFER_DST_OPTIMAL)?;
            let copy = [vk::BufferImageCopy::default()
                .image_subresource(layers)
                .image_extent(vk::Extent3D {
                    width,
                    height,
                    depth: 1,
                })];
            // SAFETY: `staging.buffer` holds the exact aspect byte size and `image` is in `TRANSFER_DST_OPTIMAL`.
            unsafe {
                dev.cmd_copy_buffer_to_image(
                    cb,
                    staging.buffer,
                    image,
                    Lay::TRANSFER_DST_OPTIMAL,
                    &copy,
                );
            }
            cmd_depth_barrier(
                dev,
                cb,
                image,
                Lay::TRANSFER_DST_OPTIMAL,
                Lay::DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
            )?;
        }
        self.submit_and_wait(cb)
    }

    /// Reads back the offscreen `D32_SFLOAT` depth aspect as tightly packed little-endian `f32`
    /// bytes (`width * height * 4`).
    pub fn readback_depth_f32(&mut self) -> Res<Vec<u8>> {
        self.readback_depth_aspect_4b(MaxwellDepthFormat::D32SfloatS8Uint)
    }

    /// Reads back the offscreen `D24_UNORM_S8_UINT` depth aspect as tightly packed little-endian
    /// `X8_D24_UNORM_PACK32` words (`width * height * 4`, top byte masked to `0`, converting
    /// `f32 -> u24` when emulated via `D32_SFLOAT_S8_UINT`).
    pub fn readback_depth_u24(&mut self) -> Res<Vec<u8>> {
        let emulated = self
            .depth_target
            .as_ref()
            .ok_or_else(finished_err)?
            .emulated_d24_via_d32;
        let mut out = self.readback_depth_aspect_4b(MaxwellDepthFormat::D24UnormS8Uint)?;
        if emulated {
            decode_f32_le_to_u24_le(&mut out);
        } else {
            for chunk in out.as_chunks_mut::<4>().0 {
                chunk[3] = 0;
            }
        }
        Ok(out)
    }

    fn readback_depth_aspect_4b(&mut self, expected_format: MaxwellDepthFormat) -> Res<Vec<u8>> {
        if self.sample_count.is_multisampled() {
            return Err(E::UnsupportedPacket("msaa_direct_transfer_unsupported"));
        }
        let (old_layout, initialized, image, width, height, format) = {
            let d = self.depth_target.as_ref().ok_or_else(finished_err)?;
            (
                d.layout,
                d.initialized,
                d.image,
                d.width,
                d.height,
                d.format,
            )
        };
        if format != expected_format {
            return Err(E::RecorderStateViolation("depth_format_mismatch"));
        }
        if !initialized {
            return Err(E::RecorderStateViolation("readback_uninitialized_depth"));
        }
        let rb_err = || E::ReadbackError(String::from("depth_readback_size_overflow"));
        let rb_u64 = u64::from(width)
            .checked_mul(u64::from(height))
            .and_then(|px| px.checked_mul(4))
            .ok_or_else(rb_err)?;
        let rb_usize = usize::try_from(rb_u64).map_err(|_| rb_err())?;

        let staging = {
            let ctx = self.context.as_ref().ok_or_else(finished_err)?;
            VkBufferEntry::create_readback(ctx, rb_u64, BufUse::TRANSFER_DST)?
        };
        let copy_res = self.record_and_submit_depth_stencil_readback(
            image,
            old_layout,
            width,
            height,
            &staging,
            rb_u64,
            DEPTH_LAYERS,
        );
        let read_res = match copy_res {
            Ok(()) => {
                if let Some(d) = self.depth_target.as_mut() {
                    d.layout = Lay::TRANSFER_SRC_OPTIMAL;
                }
                let ctx = self.context.as_ref().ok_or_else(finished_err)?;
                staging.read_host(ctx, rb_usize)
            }
            Err(e) => Err(e),
        };
        if let Some(ctx) = self.context.as_ref() {
            staging.destroy(ctx);
        }
        read_res
    }

    /// Reads back the offscreen `S8_UINT` stencil aspect as tightly packed `u8` bytes
    /// (`width * height`).
    pub fn readback_stencil_u8(&mut self) -> Res<Vec<u8>> {
        if self.sample_count.is_multisampled() {
            return Err(E::UnsupportedPacket("msaa_direct_transfer_unsupported"));
        }
        let (old_layout, initialized, image, width, height) = {
            let d = self.depth_target.as_ref().ok_or_else(finished_err)?;
            (d.layout, d.stencil_initialized, d.image, d.width, d.height)
        };
        if !initialized {
            return Err(E::RecorderStateViolation("readback_uninitialized_stencil"));
        }
        let rb_err = || E::ReadbackError(String::from("stencil_readback_size_overflow"));
        let rb_u64 = u64::from(width)
            .checked_mul(u64::from(height))
            .ok_or_else(rb_err)?;
        let rb_usize = usize::try_from(rb_u64).map_err(|_| rb_err())?;

        let staging = {
            let ctx = self.context.as_ref().ok_or_else(finished_err)?;
            VkBufferEntry::create_readback(ctx, rb_u64, BufUse::TRANSFER_DST)?
        };
        let copy_res = self.record_and_submit_depth_stencil_readback(
            image,
            old_layout,
            width,
            height,
            &staging,
            rb_u64,
            STENCIL_LAYERS,
        );
        let read_res = match copy_res {
            Ok(()) => {
                if let Some(d) = self.depth_target.as_mut() {
                    d.layout = Lay::TRANSFER_SRC_OPTIMAL;
                }
                let ctx = self.context.as_ref().ok_or_else(finished_err)?;
                staging.read_host(ctx, rb_usize)
            }
            Err(e) => Err(e),
        };
        if let Some(ctx) = self.context.as_ref() {
            staging.destroy(ctx);
        }
        read_res
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "internal helper groups validated Vulkan image-to-buffer copy parameters"
    )]
    fn record_and_submit_depth_stencil_readback(
        &mut self,
        image: vk::Image,
        old_layout: Lay,
        width: u32,
        height: u32,
        staging: &VkBufferEntry,
        rb_u64: u64,
        layers: vk::ImageSubresourceLayers,
    ) -> Res<()> {
        let cb = self.begin_command_buffer()?;
        {
            let ctx = self.context.as_ref().ok_or_else(finished_err)?;
            let (_, dev) = dev_handles(ctx)?;
            cmd_depth_barrier(dev, cb, image, old_layout, Lay::TRANSFER_SRC_OPTIMAL)?;
            let copy = [vk::BufferImageCopy {
                image_subresource: layers,
                image_extent: vk::Extent3D {
                    width,
                    height,
                    depth: 1,
                },
                ..Default::default()
            }];
            // SAFETY: `image` is in `TRANSFER_SRC_OPTIMAL` and `staging.size_bytes == rb_u64`.
            unsafe {
                dev.cmd_copy_image_to_buffer(
                    cb,
                    image,
                    Lay::TRANSFER_SRC_OPTIMAL,
                    staging.buffer,
                    &copy,
                );
            }
            let post_bar = [host_readback_buffer_barrier(staging.buffer, rb_u64)];
            // SAFETY: `cb` is outside a render pass; makes depth/stencil transfer write visible to host read.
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
        }
        self.submit_and_wait(cb)
    }

    /// Invalidates the offscreen depth/stencil attachment so a reused session bound to a different
    /// guest `ZETA` VA cannot read stale depth or stencil contents.
    pub fn invalidate_depth_target(&mut self) {
        if let Some(d) = self.depth_target.as_mut() {
            d.initialized = false;
            d.stencil_initialized = false;
            d.layout = Lay::UNDEFINED;
        }
    }

    /// Explicitly clears the offscreen color and/or D32 depth attachments before draws using a
    /// typed [`Maxwell3dClearColor`] matching the active target format's numeric class.
    pub fn clear_target_typed(
        &mut self,
        clear_color: Option<Maxwell3dClearColor>,
        clear_depth: Option<f32>,
    ) -> Res<()> {
        let validated_depth = match clear_depth {
            Some(d) => Some(validate_clear_depth(d)?),
            None => None,
        };
        if clear_color.is_none() && validated_depth.is_none() {
            let _ = self.context.as_ref().ok_or_else(finished_err)?;
            return Ok(());
        }
        let (old_color_layout, color_image, color_view, width, height, rt_format) = {
            let t = self.targets.first().ok_or_else(finished_err)?;
            (t.layout, t.image, t.view, t.width, t.height, t.rt_format)
        };
        let vk_clear_color = match clear_color {
            Some(cc) => Some(clear_color_to_vk(cc, rt_format)?),
            None => None,
        };
        let cb = self.begin_command_buffer()?;
        let (old_depth_layout, depth_image, depth_view, depth_emulated_d24) = {
            let d = self.depth_target.as_ref().ok_or_else(finished_err)?;
            (d.layout, d.image, d.view, d.emulated_d24_via_d32)
        };
        {
            let ctx = self.context.as_ref().ok_or_else(finished_err)?;
            let (_, dev) = dev_handles(ctx)?;
            let color_att = vk_clear_color.map(|color| {
                vk::RenderingAttachmentInfo::default()
                    .image_view(color_view)
                    .image_layout(Lay::COLOR_ATTACHMENT_OPTIMAL)
                    .load_op(vk::AttachmentLoadOp::CLEAR)
                    .store_op(vk::AttachmentStoreOp::STORE)
                    .clear_value(vk::ClearValue { color })
            });
            if color_att.is_some() {
                cmd_image_barrier(
                    dev,
                    cb,
                    color_image,
                    old_color_layout,
                    Lay::COLOR_ATTACHMENT_OPTIMAL,
                )?;
            }
            let depth_att = validated_depth.map(|d| {
                cmd_depth_barrier_to_attachment(dev, cb, depth_image, old_depth_layout);
                let effective_depth = if depth_emulated_d24 {
                    z24_to_f32(f32_to_z24(d))
                } else {
                    d
                };
                vk::RenderingAttachmentInfo::default()
                    .image_view(depth_view)
                    .image_layout(Lay::DEPTH_STENCIL_ATTACHMENT_OPTIMAL)
                    .load_op(vk::AttachmentLoadOp::CLEAR)
                    .store_op(vk::AttachmentStoreOp::STORE)
                    .clear_value(vk::ClearValue {
                        depth_stencil: vk::ClearDepthStencilValue {
                            depth: effective_depth,
                            stencil: 0,
                        },
                    })
            });
            let area = vk::Rect2D::default().extent(vk::Extent2D { width, height });
            let color_slice = color_att.as_slice();
            let mut info = vk::RenderingInfo::default()
                .render_area(area)
                .layer_count(1)
                .color_attachments(color_slice);
            if let Some(ref d_att) = depth_att {
                info = info.depth_attachment(d_att);
            }
            // SAFETY: `dev` has `dynamicRendering` enabled and all attached views are in attachment-optimal layout.
            unsafe { dev.cmd_begin_rendering(cb, &info) };
            // SAFETY: Dynamic rendering pass was opened immediately above.
            unsafe { dev.cmd_end_rendering(cb) };
        }
        self.submit_and_wait(cb)?;
        if clear_color.is_some()
            && let Some(t) = self.targets.first_mut()
        {
            t.layout = Lay::COLOR_ATTACHMENT_OPTIMAL;
            t.initialized = true;
        }
        if validated_depth.is_some()
            && let Some(d) = self.depth_target.as_mut()
        {
            d.layout = Lay::DEPTH_STENCIL_ATTACHMENT_OPTIMAL;
            d.initialized = true;
        }
        Ok(())
    }

    /// Explicitly clears the offscreen color and/or D32 depth attachments before draws.
    pub fn clear_target(
        &mut self,
        clear_color: Option<[f32; 4]>,
        clear_depth: Option<f32>,
    ) -> Res<()> {
        self.clear_target_typed(clear_color.map(Maxwell3dClearColor::Float), clear_depth)
    }

    /// Clears the offscreen color target to `rgba` (`[r, g, b, a]` in `0.0..=1.0`).
    pub fn clear_color(&mut self, rgba: [f32; 4]) -> Res<()> {
        self.clear_target(Some(rgba), None)
    }

    /// Clears a subrectangle `rect` of an already-initialized offscreen color target to a typed
    /// [`Maxwell3dClearColor`], preserving pixels outside `rect`.
    pub fn clear_color_rect_typed(
        &mut self,
        clear_color: Maxwell3dClearColor,
        rect: Maxwell3dScissor,
    ) -> Res<()> {
        let (old_layout, initialized, color_image, color_view, width, height, rt_format) = {
            let t = self.targets.first().ok_or_else(finished_err)?;
            (
                t.layout,
                t.initialized,
                t.image,
                t.view,
                t.width,
                t.height,
                t.rt_format,
            )
        };
        if !initialized {
            return Err(E::RecorderStateViolation("clear_rect_uninitialized_target"));
        }
        let vk_color = clear_color_to_vk(clear_color, rt_format)?;
        let Some(vk_rect) = resolve_scaled_clear_rect(
            rect,
            (self.native_width, self.native_height),
            (width, height),
            self.resolution_scale,
        )?
        else {
            return Ok(());
        };

        let cb = self.begin_command_buffer()?;
        {
            let ctx = self.context.as_ref().ok_or_else(finished_err)?;
            let (_, dev) = dev_handles(ctx)?;
            cmd_image_barrier(
                dev,
                cb,
                color_image,
                old_layout,
                Lay::COLOR_ATTACHMENT_OPTIMAL,
            )?;
            let color_att = [vk::RenderingAttachmentInfo::default()
                .image_view(color_view)
                .image_layout(Lay::COLOR_ATTACHMENT_OPTIMAL)
                .load_op(vk::AttachmentLoadOp::LOAD)
                .store_op(vk::AttachmentStoreOp::STORE)];
            let area = vk::Rect2D::default().extent(vk::Extent2D { width, height });
            let info = vk::RenderingInfo::default()
                .render_area(area)
                .layer_count(1)
                .color_attachments(&color_att);
            // SAFETY: `dev` has `dynamicRendering` enabled and `color_view` is in `COLOR_ATTACHMENT_OPTIMAL`.
            unsafe { dev.cmd_begin_rendering(cb, &info) };
            let clear_att = [vk::ClearAttachment {
                aspect_mask: vk::ImageAspectFlags::COLOR,
                color_attachment: 0,
                clear_value: vk::ClearValue { color: vk_color },
            }];
            let clear_rect = [vk::ClearRect {
                rect: vk_rect,
                base_array_layer: 0,
                layer_count: 1,
            }];
            // SAFETY: `cb` is inside dynamic rendering with color attachment 0 and `vk_rect` is within `render_area`.
            unsafe { dev.cmd_clear_attachments(cb, &clear_att, &clear_rect) };
            // SAFETY: Dynamic rendering pass was opened immediately above.
            unsafe { dev.cmd_end_rendering(cb) };
        }
        self.submit_and_wait(cb)?;
        if let Some(t) = self.targets.first_mut() {
            t.layout = Lay::COLOR_ATTACHMENT_OPTIMAL;
        }
        Ok(())
    }

    /// Clears a subrectangle `rect` of an already-initialized offscreen color target to `rgba`,
    /// preserving pixels outside `rect`.
    pub fn clear_color_rect(&mut self, rgba: [f32; 4], rect: Maxwell3dScissor) -> Res<()> {
        self.clear_color_rect_typed(Maxwell3dClearColor::Float(rgba), rect)
    }

    /// Reads back offscreen color target `0` in its native Vulkan format byte order
    /// (`width * height * bpp` bytes, no channel swizzling).
    pub fn readback_color_raw(&mut self) -> Res<Vec<u8>> {
        self.readback_color_raw_at(0)
    }

    /// Reads back offscreen color target `attachment_index` in its native Vulkan format byte order
    /// (`width * height * bpp` bytes, no channel swizzling).
    pub fn readback_color_raw_at(&mut self, attachment_index: usize) -> Res<Vec<u8>> {
        let (old_layout, initialized, image, resolve_image, width, height, bpp) = {
            let t = self
                .targets
                .get(attachment_index)
                .ok_or_else(finished_err)?;
            (
                t.layout,
                t.initialized,
                t.image,
                t.resolve_image.map(|(img, _)| img),
                t.width,
                t.height,
                t.rt_format.bytes_per_pixel(),
            )
        };
        if !initialized {
            return Err(E::RecorderStateViolation("readback_uninitialized_target"));
        }
        let rb_err = || E::ReadbackError(String::from("readback_size_overflow"));
        let rb_u64 = u64::from(width)
            .checked_mul(u64::from(height))
            .and_then(|px| px.checked_mul(u64::from(bpp)))
            .ok_or_else(rb_err)?;
        let rb_usize = usize::try_from(rb_u64).map_err(|_| rb_err())?;

        let staging = {
            let ctx = self.context.as_ref().ok_or_else(finished_err)?;
            VkBufferEntry::create_readback(ctx, rb_u64, BufUse::TRANSFER_DST)?
        };
        let copy_res = self.record_and_submit_readback(
            image,
            resolve_image,
            old_layout,
            width,
            height,
            &staging,
            rb_u64,
        );
        let read_res = match copy_res {
            Ok(()) => {
                if let Some(t) = self.targets.get_mut(attachment_index) {
                    t.layout = Lay::TRANSFER_SRC_OPTIMAL;
                }
                let ctx = self.context.as_ref().ok_or_else(finished_err)?;
                staging.read_host(ctx, rb_usize)
            }
            Err(e) => Err(e),
        };
        if let Some(ctx) = self.context.as_ref() {
            staging.destroy(ctx);
        }
        read_res
    }

    /// Reads back the offscreen color target as tightly packed RGBA8 pixels (`native_width * native_height * 4`).
    /// When [`ResolutionScale`] differs from `Native`, downsamples/upsamples via `vkCmdBlitImage` (`LINEAR`)
    /// to native guest dimensions before host copy.
    pub fn readback_rgba(&mut self) -> Res<Vec<u8>> {
        let (vk_format, render_w, render_h) = {
            let t = self.targets.first().ok_or_else(finished_err)?;
            (t.vk_format, t.width, t.height)
        };
        validate_readback_rgba_vk_format(vk_format)?;
        let mut bytes =
            if needs_scaled_readback(render_w, render_h, self.native_width, self.native_height) {
                self.readback_color_scaled_to_native(0)?
            } else {
                self.readback_color_raw()?
            };
        normalize_present_readback_rgba8(&mut bytes, vk_format)?;
        Ok(bytes)
    }

    fn readback_color_scaled_to_native(&mut self, attachment_index: usize) -> Res<Vec<u8>> {
        let (old_layout, initialized, image, resolve_image, render_w, render_h, vk_format, bpp) = {
            let t = self
                .targets
                .get(attachment_index)
                .ok_or_else(finished_err)?;
            (
                t.layout,
                t.initialized,
                t.image,
                t.resolve_image.map(|(img, _)| img),
                t.width,
                t.height,
                t.vk_format,
                t.rt_format.bytes_per_pixel(),
            )
        };
        if !initialized {
            return Err(E::RecorderStateViolation("readback_uninitialized_target"));
        }
        {
            let ctx = self.context.as_ref().ok_or_else(finished_err)?;
            let h = ctx.handles()?;
            // SAFETY: `h.instance` and `h.physical_device` are live Vulkan handles.
            let props = unsafe {
                h.instance
                    .get_physical_device_format_properties(h.physical_device, vk_format)
            };
            validate_scaled_readback_blit_features(props.optimal_tiling_features)?;
        }
        let (dst_w, dst_h) = (self.native_width, self.native_height);
        let rb_err = || E::ReadbackError(String::from("readback_size_overflow"));
        let rb_u64 = u64::from(dst_w)
            .checked_mul(u64::from(dst_h))
            .and_then(|px| px.checked_mul(u64::from(bpp)))
            .ok_or_else(rb_err)?;
        let rb_usize = usize::try_from(rb_u64).map_err(|_| rb_err())?;

        let (staging, native_img) = {
            let ctx = self.context.as_ref().ok_or_else(finished_err)?;
            let staging = VkBufferEntry::create_readback(ctx, rb_u64, BufUse::TRANSFER_DST)?;
            let native_img = match VkTransferImage::create(ctx, dst_w, dst_h, vk_format) {
                Ok(img) => img,
                Err(e) => {
                    staging.destroy(ctx);
                    return Err(e);
                }
            };
            (staging, native_img)
        };
        let copy_res = self.record_and_submit_scaled_readback(
            image,
            resolve_image,
            old_layout,
            (render_w, render_h),
            native_img.image,
            (dst_w, dst_h),
            &staging,
            rb_u64,
        );
        let read_res = match copy_res {
            Ok(()) => {
                if let Some(t) = self.targets.get_mut(attachment_index) {
                    t.layout = Lay::TRANSFER_SRC_OPTIMAL;
                }
                let ctx = self.context.as_ref().ok_or_else(finished_err)?;
                staging.read_host(ctx, rb_usize)
            }
            Err(e) => Err(e),
        };
        if let Some(ctx) = self.context.as_ref() {
            native_img.destroy(ctx);
            staging.destroy(ctx);
        }
        read_res
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "internal scaled readback helper groups source, optional MSAA resolve, native blit dst, and staging buffer"
    )]
    fn record_and_submit_scaled_readback(
        &mut self,
        image: vk::Image,
        resolve_image: Option<vk::Image>,
        old_layout: Lay,
        src_extent: (u32, u32),
        dst_image: vk::Image,
        dst_extent: (u32, u32),
        staging: &VkBufferEntry,
        rb_u64: u64,
    ) -> Res<()> {
        let (src_w, src_h) = src_extent;
        let (dst_w, dst_h) = dst_extent;
        let src_width_i32 =
            i32::try_from(src_w).map_err(|_| E::RecorderStateViolation("blit_extent_overflow"))?;
        let src_height_i32 =
            i32::try_from(src_h).map_err(|_| E::RecorderStateViolation("blit_extent_overflow"))?;
        let dst_width_i32 =
            i32::try_from(dst_w).map_err(|_| E::RecorderStateViolation("blit_extent_overflow"))?;
        let dst_height_i32 =
            i32::try_from(dst_h).map_err(|_| E::RecorderStateViolation("blit_extent_overflow"))?;
        let cb = self.begin_command_buffer()?;
        {
            let ctx = self.context.as_ref().ok_or_else(finished_err)?;
            let (_, dev) = dev_handles(ctx)?;
            cmd_image_barrier(dev, cb, image, old_layout, Lay::TRANSFER_SRC_OPTIMAL)?;
            let blit_src = if let Some(res_img) = resolve_image {
                cmd_image_barrier(dev, cb, res_img, Lay::UNDEFINED, Lay::TRANSFER_DST_OPTIMAL)?;
                let region = [vk::ImageResolve {
                    src_subresource: COLOR_LAYERS,
                    src_offset: vk::Offset3D::default(),
                    dst_subresource: COLOR_LAYERS,
                    dst_offset: vk::Offset3D::default(),
                    extent: vk::Extent3D {
                        width: src_w,
                        height: src_h,
                        depth: 1,
                    },
                }];
                // SAFETY: `image` is multisampled in `TRANSFER_SRC_OPTIMAL` and `res_img` is
                // single-sample with matching format and extent in `TRANSFER_DST_OPTIMAL`.
                unsafe {
                    dev.cmd_resolve_image(
                        cb,
                        image,
                        Lay::TRANSFER_SRC_OPTIMAL,
                        res_img,
                        Lay::TRANSFER_DST_OPTIMAL,
                        &region,
                    );
                }
                cmd_image_barrier(
                    dev,
                    cb,
                    res_img,
                    Lay::TRANSFER_DST_OPTIMAL,
                    Lay::TRANSFER_SRC_OPTIMAL,
                )?;
                res_img
            } else {
                image
            };
            cmd_image_barrier(
                dev,
                cb,
                dst_image,
                Lay::UNDEFINED,
                Lay::TRANSFER_DST_OPTIMAL,
            )?;
            let blit = [vk::ImageBlit {
                src_subresource: COLOR_LAYERS,
                src_offsets: [
                    vk::Offset3D { x: 0, y: 0, z: 0 },
                    vk::Offset3D {
                        x: src_width_i32,
                        y: src_height_i32,
                        z: 1,
                    },
                ],
                dst_subresource: COLOR_LAYERS,
                dst_offsets: [
                    vk::Offset3D { x: 0, y: 0, z: 0 },
                    vk::Offset3D {
                        x: dst_width_i32,
                        y: dst_height_i32,
                        z: 1,
                    },
                ],
            }];
            // SAFETY: Both images are single-sample in transfer layouts with validated in-bounds extents.
            unsafe {
                dev.cmd_blit_image(
                    cb,
                    blit_src,
                    Lay::TRANSFER_SRC_OPTIMAL,
                    dst_image,
                    Lay::TRANSFER_DST_OPTIMAL,
                    &blit,
                    vk::Filter::LINEAR,
                );
            }
            cmd_image_barrier(
                dev,
                cb,
                dst_image,
                Lay::TRANSFER_DST_OPTIMAL,
                Lay::TRANSFER_SRC_OPTIMAL,
            )?;
            let copy = [vk::BufferImageCopy::default()
                .image_subresource(COLOR_LAYERS)
                .image_extent(vk::Extent3D {
                    width: dst_w,
                    height: dst_h,
                    depth: 1,
                })];
            // SAFETY: `dst_image` is in `TRANSFER_SRC_OPTIMAL` and `staging.size_bytes == rb_u64`.
            unsafe {
                dev.cmd_copy_image_to_buffer(
                    cb,
                    dst_image,
                    Lay::TRANSFER_SRC_OPTIMAL,
                    staging.buffer,
                    &copy,
                );
            }
            let post_bar = [make_readback_host_barrier(staging.buffer, rb_u64)];
            // SAFETY: `cb` is outside a render pass; makes transfer write visible to host read.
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
        }
        self.submit_and_wait(cb)
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "internal readback helper groups source, optional MSAA resolve image, dimensions, and staging buffer"
    )]
    fn record_and_submit_readback(
        &mut self,
        image: vk::Image,
        resolve_image: Option<vk::Image>,
        old_layout: Lay,
        width: u32,
        height: u32,
        staging: &VkBufferEntry,
        rb_u64: u64,
    ) -> Res<()> {
        let cb = self.begin_command_buffer()?;
        {
            let ctx = self.context.as_ref().ok_or_else(finished_err)?;
            let (_, dev) = dev_handles(ctx)?;
            cmd_image_barrier(dev, cb, image, old_layout, Lay::TRANSFER_SRC_OPTIMAL)?;
            let copy_src = if let Some(res_img) = resolve_image {
                cmd_image_barrier(dev, cb, res_img, Lay::UNDEFINED, Lay::TRANSFER_DST_OPTIMAL)?;
                let region = [vk::ImageResolve {
                    src_subresource: COLOR_LAYERS,
                    src_offset: vk::Offset3D::default(),
                    dst_subresource: COLOR_LAYERS,
                    dst_offset: vk::Offset3D::default(),
                    extent: vk::Extent3D {
                        width,
                        height,
                        depth: 1,
                    },
                }];
                // SAFETY: `image` is multisampled in `TRANSFER_SRC_OPTIMAL` and `res_img` is
                // single-sample with identical format and extent in `TRANSFER_DST_OPTIMAL`.
                unsafe {
                    dev.cmd_resolve_image(
                        cb,
                        image,
                        Lay::TRANSFER_SRC_OPTIMAL,
                        res_img,
                        Lay::TRANSFER_DST_OPTIMAL,
                        &region,
                    );
                }
                cmd_image_barrier(
                    dev,
                    cb,
                    res_img,
                    Lay::TRANSFER_DST_OPTIMAL,
                    Lay::TRANSFER_SRC_OPTIMAL,
                )?;
                res_img
            } else {
                image
            };
            let copy = [vk::BufferImageCopy::default()
                .image_subresource(COLOR_LAYERS)
                .image_extent(vk::Extent3D {
                    width,
                    height,
                    depth: 1,
                })];
            // SAFETY: `copy_src` is single-sample in `TRANSFER_SRC_OPTIMAL` and `staging.size_bytes == rb_u64`.
            unsafe {
                dev.cmd_copy_image_to_buffer(
                    cb,
                    copy_src,
                    Lay::TRANSFER_SRC_OPTIMAL,
                    staging.buffer,
                    &copy,
                );
            }
            let post_bar = [make_readback_host_barrier(staging.buffer, rb_u64)];
            // SAFETY: `cb` is outside a render pass; makes transfer write visible to host read.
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
        }
        self.submit_and_wait(cb)
    }
}
