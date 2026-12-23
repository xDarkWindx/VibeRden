//! Render targets and transient images.

use std::ops::BitOr;

use ash::vk;
use ash::vk::ImageLayout as Lay;
use viberden_hw_spec::maxwell::MaxwellRtFormat;

use super::compute::ResidentComputeState;
use super::formats::map_rt_format_to_vk;
use super::fused_draw::DrawTransient;
use super::target_io::record_depth_fallback_if_emulated;
use super::viewport::scale_session_extent;
use super::{COLOR_RANGE, MAX_COLOR_ATTACHMENTS, Maxwell3dVkSession, Res, finished_err};
use crate::context_probe::vk_err;
use crate::maxwell_3d_state::{
    BlendFactor, BlendState, Maxwell3dSampleCount, MaxwellDepthFormat, MaxwellDepthTarget,
    target_view_type, verify_msaa_image_format_sample_count,
};
use crate::resident_surfaces::{FxHashMap, ResidentSurfacePackingMeta, ResidentSurfaceViewKey};
use crate::resources::{
    VkBufferEntry, create_2d_array_image_mutable_with_formats, create_2d_image_and_mem, dev_handles,
};
use crate::{VkBackendError as E, VkHeadlessContext};

/// Validates that `vk_format` is supported by `readback_rgba` before recording any GPU transfer (`[B2]`).
pub(super) fn validate_readback_rgba_vk_format(vk_format: vk::Format) -> Res<()> {
    match vk_format {
        vk::Format::R8G8B8A8_UNORM | vk::Format::B8G8R8A8_UNORM => Ok(()),
        _ => Err(E::ReadbackError(String::from(
            "unsupported_readback_vk_format",
        ))),
    }
}

/// Validates physical-device optimal-tiling format features required for `vkCmdBlitImage` (`LINEAR`)
/// during scaled readback (`[B2]`).
pub(super) fn validate_scaled_readback_blit_features(
    optimal_tiling_features: vk::FormatFeatureFlags,
) -> Res<()> {
    let required = vk::FormatFeatureFlags::BLIT_SRC
        .bitor(vk::FormatFeatureFlags::BLIT_DST)
        .bitor(vk::FormatFeatureFlags::SAMPLED_IMAGE_FILTER_LINEAR);
    if !optimal_tiling_features.contains(required) {
        return Err(E::ReadbackError(String::from(
            "unsupported_scaled_readback_blit_format",
        )));
    }
    Ok(())
}

/// Returns `(color_changed, depth_changed)` for `reconfigure_targets`.
pub(super) const fn target_reconfigure_flags(
    cur_w: u32,
    cur_h: u32,
    render_w: u32,
    render_h: u32,
    formats_match: bool,
    cur_depth_fmt: MaxwellDepthFormat,
    desired_depth_fmt: MaxwellDepthFormat,
) -> (bool, bool) {
    let dims_changed = cur_w != render_w || cur_h != render_h;
    (
        dims_changed || !formats_match,
        dims_changed || cur_depth_fmt as u8 != desired_depth_fmt as u8,
    )
}

pub(super) struct MaxwellColorTarget {
    pub(super) image: vk::Image,
    memory: vk::DeviceMemory,
    pub(super) view: vk::ImageView,
    pub(super) resolve_image: Option<(vk::Image, vk::DeviceMemory)>,
    pub(super) width: u32,
    pub(super) height: u32,
    pub(super) layers: u32,
    pub(super) rt_format: MaxwellRtFormat,
    pub(super) vk_format: vk::Format,
    pub(super) supports_blend: bool,
    pub(super) layout: Lay,
    pub(super) initialized: bool,
}

pub(super) fn verify_color_target_format_supported(
    ctx: &VkHeadlessContext,
    vk_format: vk::Format,
) -> Res<bool> {
    let (h, _) = dev_handles(ctx)?;
    // SAFETY: `h.instance` and `h.physical_device` are live Vulkan handles.
    let props = unsafe {
        h.instance
            .get_physical_device_format_properties(h.physical_device, vk_format)
    };
    let required = vk::FormatFeatureFlags::COLOR_ATTACHMENT
        .bitor(vk::FormatFeatureFlags::TRANSFER_SRC)
        .bitor(vk::FormatFeatureFlags::TRANSFER_DST);
    if !props.optimal_tiling_features.contains(required) {
        return Err(E::UnsupportedPacket("unsupported_maxwell_rt_vk_format"));
    }
    Ok(props
        .optimal_tiling_features
        .contains(vk::FormatFeatureFlags::COLOR_ATTACHMENT_BLEND))
}

pub(super) const fn validate_rt_blend_support(
    blend_enable: bool,
    format: MaxwellRtFormat,
    supports_blend: bool,
) -> Res<()> {
    if blend_enable && !format.numeric().is_integer() && !supports_blend {
        return Err(E::UnsupportedPacket(
            "unsupported_maxwell_rt_vk_blend_format",
        ));
    }
    Ok(())
}

const fn is_dst_alpha_factor(factor: BlendFactor) -> bool {
    matches!(
        factor,
        BlendFactor::DstAlpha | BlendFactor::OneMinusDstAlpha | BlendFactor::SrcAlphaSaturate
    )
}

/// Per Vulkan 1.3 §17.13 Blending, `DstColor` / `OneMinusDstColor` in the alpha blend equation
/// evaluate to `Ad` / `1 - Ad`, so they also read destination alpha.
const fn is_alpha_factor_reading_dst_alpha(factor: BlendFactor) -> bool {
    matches!(
        factor,
        BlendFactor::DstAlpha
            | BlendFactor::OneMinusDstAlpha
            | BlendFactor::DstColor
            | BlendFactor::OneMinusDstColor
    )
}

pub(super) const fn blend_reads_dst_alpha(blend_state: BlendState) -> bool {
    is_dst_alpha_factor(blend_state.src_color)
        || is_dst_alpha_factor(blend_state.dst_color)
        || is_alpha_factor_reading_dst_alpha(blend_state.src_alpha)
        || is_alpha_factor_reading_dst_alpha(blend_state.dst_alpha)
}

impl MaxwellColorTarget {
    pub(super) fn create(
        ctx: &VkHeadlessContext,
        width: u32,
        height: u32,
        rt_format: MaxwellRtFormat,
        sample_count: Maxwell3dSampleCount,
        layers: u32,
    ) -> Res<Self> {
        if sample_count.is_multisampled() && rt_format.numeric().is_integer() {
            return Err(E::UnsupportedPacket("unsupported_maxwell_msaa_integer_rt"));
        }
        let vk_format = map_rt_format_to_vk(rt_format);
        let supports_blend = verify_color_target_format_supported(ctx, vk_format)?;
        let usage = vk::ImageUsageFlags::COLOR_ATTACHMENT
            .bitor(vk::ImageUsageFlags::TRANSFER_SRC)
            .bitor(vk::ImageUsageFlags::TRANSFER_DST);
        verify_msaa_image_format_sample_count(ctx, vk_format, usage, sample_count)?;
        let (image, memory) = create_2d_array_image_mutable_with_formats(
            ctx,
            width,
            height,
            layers,
            vk_format,
            &[],
            sample_count.to_vk(),
            usage,
        )?;
        let (_, dev) = dev_handles(ctx)?;
        let view_info = vk::ImageViewCreateInfo::default()
            .image(image)
            .view_type(target_view_type(layers))
            .format(vk_format)
            .subresource_range(COLOR_RANGE.layer_count(layers.max(1)));
        // SAFETY: `image` is bound to valid device memory on `dev`.
        let view = match unsafe { dev.create_image_view(&view_info, None) } {
            Ok(v) => v,
            Err(e) => {
                // SAFETY: View creation failed; `image` is unreferenced.
                unsafe { dev.destroy_image(image, None) };
                // SAFETY: `image` is destroyed; `memory` belongs to `dev`.
                unsafe { dev.free_memory(memory, None) };
                return Err(vk_err("vkCreateImageView", e));
            }
        };
        let resolve_image = if sample_count.is_multisampled() {
            let resolve_usage =
                vk::ImageUsageFlags::TRANSFER_SRC.bitor(vk::ImageUsageFlags::TRANSFER_DST);
            match create_2d_image_and_mem(ctx, width, height, vk_format, resolve_usage) {
                Ok(pair) => Some(pair),
                Err(e) => {
                    // SAFETY: Resolve target creation failed; roll back `view`, `image`, `memory`.
                    unsafe { dev.destroy_image_view(view, None) };
                    // SAFETY: `view` is destroyed; `image` is unreferenced.
                    unsafe { dev.destroy_image(image, None) };
                    // SAFETY: `image` is destroyed; `memory` belongs to `dev`.
                    unsafe { dev.free_memory(memory, None) };
                    return Err(e);
                }
            }
        } else {
            None
        };
        Ok(Self {
            image,
            memory,
            view,
            resolve_image,
            width,
            height,
            layers,
            rt_format,
            vk_format,
            supports_blend,
            layout: Lay::UNDEFINED,
            initialized: false,
        })
    }

    pub(super) fn destroy(self, dev: &ash::Device) {
        if let Some((res_img, res_mem)) = self.resolve_image {
            // SAFETY: Caller ensures GPU work referencing `res_img` has completed.
            unsafe { dev.destroy_image(res_img, None) };
            // SAFETY: `res_img` is destroyed and `res_mem` belongs to `dev`.
            unsafe { dev.free_memory(res_mem, None) };
        }
        // SAFETY: Caller ensures GPU work referencing `self.view` has completed.
        unsafe { dev.destroy_image_view(self.view, None) };
        // SAFETY: `self.view` is destroyed and no GPU work references `self.image`.
        unsafe { dev.destroy_image(self.image, None) };
        // SAFETY: `self.image` is destroyed and `self.memory` belongs to `dev`.
        unsafe { dev.free_memory(self.memory, None) };
    }
}

pub(super) struct TransientGraphicsStorageImage {
    pub(super) binding: u32,
    pub(super) writable: bool,
    pub(super) width: u32,
    pub(super) height: u32,
    pub(super) depth: u32,
    pub(super) array_layers: u32,
    pub(super) byte_len: usize,
    pub(super) image: vk::Image,
    pub(super) memory: vk::DeviceMemory,
    pub(super) view: vk::ImageView,
    pub(super) staging: VkBufferEntry,
}

impl TransientGraphicsStorageImage {
    pub(super) fn destroy(self, ctx: &VkHeadlessContext) {
        if let Ok((_, dev)) = dev_handles(ctx) {
            // SAFETY: Caller ensures GPU work referencing `self.view` has completed.
            unsafe { dev.destroy_image_view(self.view, None) };
            // SAFETY: `self.view` is destroyed; `self.image` belongs to `dev`.
            unsafe { dev.destroy_image(self.image, None) };
            // SAFETY: `self.image` is destroyed; `self.memory` belongs to `dev`.
            unsafe { dev.free_memory(self.memory, None) };
        }
        self.staging.destroy(ctx);
    }
}

pub(super) struct PooledFeedbackImage {
    pub(super) width: u32,
    pub(super) height: u32,
    pub(super) mip_levels: u32,
    pub(super) array_layers: u32,
    pub(super) cube_compatible: bool,
    pub(super) base_format: vk::Format,
    pub(super) sample_count: vk::SampleCountFlags,
    pub(super) image: vk::Image,
    pub(super) memory: vk::DeviceMemory,
    pub(super) views: FxHashMap<ResidentSurfaceViewKey, vk::ImageView>,
}

/// Persistent cached `FeedbackCopy` / crop-copy image keyed by `(surface_key, copy_w, copy_h)`.
/// Reused with zero image allocation and zero `vkCmdCopyImage` across draws while the source
/// surface's `(image_id, producer_gen)` has not changed.
pub(super) struct CachedFeedbackImage {
    pub(super) fb: PooledFeedbackImage,
    pub(super) source_image_id: u64,
    pub(super) source_producer_gen: u64,
    pub(super) current_layout: vk::ImageLayout,
    pub(super) last_used: u64,
}

/// What a level of a [`CachedMipChainImage`] was copied from.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum LevelContent {
    Surface { image_id: u64, producer_gen: u64 },
    Guest(u64),
}

/// Persistent image of a texture whose levels were drawn one by one. Only the levels whose source
/// changed are copied per draw.
pub(super) struct CachedMipChainImage {
    pub(super) fb: PooledFeedbackImage,
    /// By layer and level. A level that is not here was never written.
    pub(super) levels: FxHashMap<(u32, u32), LevelContent>,
    pub(super) last_used: u64,
}

impl CachedMipChainImage {
    pub(super) fn holds(&self, layer: u32, mip: u32, content: LevelContent) -> bool {
        self.levels.get(&(layer, mip)) == Some(&content)
    }

    /// Notes that a level will hold `content`, and gives the layout that it is in.
    pub(super) fn replace_level(
        &mut self,
        layer: u32,
        mip: u32,
        content: LevelContent,
    ) -> vk::ImageLayout {
        match self.levels.insert((layer, mip), content) {
            Some(_) => vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
            None => vk::ImageLayout::UNDEFINED,
        }
    }
}

impl PooledFeedbackImage {
    pub(super) fn get_or_create_view(
        &mut self,
        dev: &ash::Device,
        view_key: ResidentSurfaceViewKey,
    ) -> Res<vk::ImageView> {
        if let Some(&view) = self.views.get(&view_key) {
            return Ok(view);
        }
        let (vk_format, aspect, swizzle, view_type) = view_key;
        let view_info = vk::ImageViewCreateInfo::default()
            .image(self.image)
            .view_type(view_type)
            .format(vk_format)
            .components(vk::ComponentMapping {
                r: swizzle[0],
                g: swizzle[1],
                b: swizzle[2],
                a: swizzle[3],
            })
            .subresource_range(vk::ImageSubresourceRange {
                aspect_mask: aspect,
                base_mip_level: 0,
                level_count: self.mip_levels.max(1),
                base_array_layer: 0,
                layer_count: self.array_layers.max(1),
            });
        // SAFETY: `dev` and `self.image` are live; `vk_format` is compatible with `self.base_format`.
        let view = unsafe { dev.create_image_view(&view_info, None) }
            .map_err(|e| vk_err("vkCreateImageView", e))?;
        self.views.insert(view_key, view);
        Ok(view)
    }

    pub(super) fn destroy(mut self, dev: &ash::Device) {
        for (_, view) in self.views.drain() {
            if view != vk::ImageView::null() {
                // SAFETY: GPU work referencing `view` has completed.
                unsafe { dev.destroy_image_view(view, None) };
            }
        }
        if self.image != vk::Image::null() {
            // SAFETY: GPU work referencing `self.image` has completed.
            unsafe { dev.destroy_image(self.image, None) };
        }
        if self.memory != vk::DeviceMemory::null() {
            // SAFETY: `self.memory` is no longer bound to any live image.
            unsafe { dev.free_memory(self.memory, None) };
        }
    }
}

/// Recycled resident Color RT or ZETA `VkImage` + `VkDeviceMemory` + warm `VkImageView`s kept
/// across aliased surface replacement so per-frame transient pool aliasing skips `vkCreateImage` /
/// `vkAllocateMemory`.
pub(super) struct PooledResidentSurface {
    pub(super) width: u32,
    pub(super) height: u32,
    pub(super) array_layers: u32,
    pub(super) base_format: vk::Format,
    pub(super) sample_count: Maxwell3dSampleCount,
    pub(super) supports_storage: bool,
    pub(super) is_depth_stencil: bool,
    pub(super) footprint_bytes: usize,
    pub(super) image: vk::Image,
    pub(super) memory: vk::DeviceMemory,
    pub(super) views: FxHashMap<ResidentSurfaceViewKey, vk::ImageView>,
}

impl PooledResidentSurface {
    pub(super) fn destroy(mut self, dev: &ash::Device) {
        for (_, view) in self.views.drain() {
            if view != vk::ImageView::null() {
                // SAFETY: GPU work referencing `view` has completed.
                unsafe { dev.destroy_image_view(view, None) };
            }
        }
        if self.image != vk::Image::null() {
            // SAFETY: GPU work referencing `self.image` has completed.
            unsafe { dev.destroy_image(self.image, None) };
        }
        if self.memory != vk::DeviceMemory::null() {
            // SAFETY: `self.memory` is no longer bound to any live image.
            unsafe { dev.free_memory(self.memory, None) };
        }
    }
}

pub(super) fn reclaim_transient_pools(
    feedback_image_pool: &mut Vec<PooledFeedbackImage>,
    depth_to_r32_pool: &mut Vec<VkBufferEntry>,
    resident_surface_pool: &mut Vec<PooledResidentSurface>,
    resident_surface_pool_bytes: &mut usize,
    compute_state: &mut ResidentComputeState,
    transient: &mut DrawTransient,
) {
    const MAX_POOLED_FEEDBACK_IMAGES: usize = 64;
    const MAX_POOLED_DEPTH_R32_BUFS: usize = 8;
    const MAX_POOLED_SURFACES: usize = 16;
    const MAX_POOLED_SURFACE_BYTES: usize = 128 * 1024 * 1024;
    const MAX_COMPUTE_BUF_POOL: usize = 512;
    const MAX_COMPUTE_IMG_POOL: usize = 256;
    let mut keep_surfs = Vec::new();
    for surf in transient.retired_surfaces.drain(..) {
        let poolable = !surf.key.is_3d
            && surf.key.depth <= 1
            && !matches!(surf.packing_meta, ResidentSurfacePackingMeta::Layers { .. });
        if poolable
            && resident_surface_pool.len() < MAX_POOLED_SURFACES
            && resident_surface_pool_bytes.saturating_add(surf.footprint_bytes)
                <= MAX_POOLED_SURFACE_BYTES
        {
            *resident_surface_pool_bytes =
                resident_surface_pool_bytes.saturating_add(surf.footprint_bytes);
            resident_surface_pool.push(PooledResidentSurface {
                width: surf.key.width,
                height: surf.key.height,
                array_layers: surf.key.array_layers.max(1),
                base_format: surf.base_format,
                sample_count: surf.key.sample_count,
                supports_storage: surf.supports_storage,
                is_depth_stencil: surf.key.is_depth_stencil,
                footprint_bytes: surf.footprint_bytes,
                image: surf.image,
                memory: surf.memory,
                views: surf.views,
            });
        } else {
            keep_surfs.push(surf);
        }
    }
    transient.retired_surfaces = keep_surfs;
    while let Some(fb) = transient.pooled_feedback_images.pop() {
        if feedback_image_pool.len() < MAX_POOLED_FEEDBACK_IMAGES {
            feedback_image_pool.push(fb);
        } else {
            transient.pooled_feedback_images.push(fb);
            break;
        }
    }
    while let Some(buf) = transient.pooled_depth_to_r32_bufs.pop() {
        if depth_to_r32_pool.len() < MAX_POOLED_DEPTH_R32_BUFS {
            depth_to_r32_pool.push(buf);
        } else {
            transient.pooled_depth_to_r32_bufs.push(buf);
            break;
        }
    }
    while let Some(buf) = transient.compute_ubo_bufs.pop() {
        if compute_state.ubo_pool.len() < MAX_COMPUTE_BUF_POOL {
            compute_state.ubo_pool.push(buf);
        } else {
            transient.compute_ubo_bufs.push(buf);
            break;
        }
    }
    while let Some(buf) = transient.compute_ssbo_bufs.pop() {
        if compute_state.ssbo_upload_pool.len() < MAX_COMPUTE_BUF_POOL {
            compute_state.ssbo_upload_pool.push(buf);
        } else {
            transient.compute_ssbo_bufs.push(buf);
            break;
        }
    }
    let mut keep_imgs = Vec::new();
    for mut img in transient.compute_transient_images.drain(..) {
        if let Some(staging) = img.staging.take() {
            let sp = if img.writable {
                &mut compute_state.img_readback_staging_pool
            } else {
                &mut compute_state.img_upload_staging_pool
            };
            if sp.len() < MAX_COMPUTE_BUF_POOL {
                sp.push(staging);
            } else {
                img.staging = Some(staging);
            }
        }
        if let Some(key) = img.pool_key.take()
            && compute_state.image_pool.len() < MAX_COMPUTE_IMG_POOL
        {
            compute_state.image_pool.push((
                key,
                crate::kepler_compute_sink::PooledComputeImage {
                    image: img.image,
                    memory: img.memory,
                    view: img.view,
                    sampler: img.sampler,
                },
            ));
            if let Some(staging) = img.staging.take() {
                transient.owned_buffers.push(staging);
            }
        } else {
            keep_imgs.push(img);
        }
    }
    transient.compute_transient_images = keep_imgs;
}

impl Maxwell3dVkSession {
    /// Reconfigures the offscreen color target (and depth target if dimensions changed) in-place
    /// while preserving the live [`VkHeadlessContext`], `VkPipelineCache`, textures, and compiled
    /// pipeline pool (`#130 D-Δ10-1`).
    pub fn reconfigure_target(
        &mut self,
        width: u32,
        height: u32,
        format: MaxwellRtFormat,
    ) -> Res<()> {
        self.reconfigure_targets(width, height, &[format], None)
    }

    /// Reconfigures the offscreen color and depth-stencil targets in-place while preserving the
    /// live [`VkHeadlessContext`], `VkPipelineCache`, textures, and compiled pipeline pool.
    pub fn reconfigure_target_with_depth(
        &mut self,
        width: u32,
        height: u32,
        format: MaxwellRtFormat,
        depth_format: MaxwellDepthFormat,
    ) -> Res<()> {
        self.reconfigure_targets(width, height, &[format], Some(depth_format))
    }

    /// Reconfigures 1..=8 offscreen color attachments (and optionally depth-stencil format) in-place
    /// while preserving the live [`VkHeadlessContext`], `VkPipelineCache`, textures, and compiled
    /// pipeline pool. When `depth_format` is `None`, preserves the current depth-stencil format.
    pub fn reconfigure_targets(
        &mut self,
        width: u32,
        height: u32,
        formats: &[MaxwellRtFormat],
        depth_format: Option<MaxwellDepthFormat>,
    ) -> Res<()> {
        if formats.is_empty() || formats.len() > MAX_COLOR_ATTACHMENTS {
            return Err(E::RecorderStateViolation("invalid_mrt_count"));
        }
        let max_att = usize::try_from(self.device_limits.max_color_attachments)
            .unwrap_or(MAX_COLOR_ATTACHMENTS)
            .min(MAX_COLOR_ATTACHMENTS);
        if formats.len() > max_att {
            return Err(E::UnsupportedDeviceFeature(
                "maxwell3d_max_color_attachments_exceeded",
            ));
        }
        let (cur_w, cur_h) = {
            let t0 = self.targets.first().ok_or_else(finished_err)?;
            (t0.width, t0.height)
        };
        let (cur_depth_w, cur_depth_h, cur_depth_fmt) = {
            let d = self.depth_target.as_ref().ok_or_else(finished_err)?;
            (d.width, d.height, d.format)
        };
        let desired_depth_fmt = depth_format.unwrap_or(cur_depth_fmt);
        let (render_w, render_h) =
            scale_session_extent(width, height, self.resolution_scale, &self.device_limits)?;
        let formats_match = self.targets.len() == formats.len()
            && self
                .targets
                .iter()
                .zip(formats.iter())
                .all(|(t, &f)| t.rt_format == f && t.width == render_w && t.height == render_h);
        let (color_changed, mut depth_changed) = target_reconfigure_flags(
            cur_w,
            cur_h,
            render_w,
            render_h,
            formats_match,
            cur_depth_fmt,
            desired_depth_fmt,
        );
        if cur_depth_w != render_w || cur_depth_h != render_h {
            depth_changed = true;
        }
        if !color_changed && !depth_changed {
            self.native_width = width;
            self.native_height = height;
            return Ok(());
        }
        self.flush_pending_batch()?;
        let ctx = self.context.as_ref().ok_or_else(finished_err)?;
        let (_, dev) = dev_handles(ctx)?;
        let mut new_targets: Option<Vec<MaxwellColorTarget>> = None;
        if color_changed {
            let mut created = Vec::with_capacity(formats.len());
            for &fmt in formats {
                match MaxwellColorTarget::create(ctx, render_w, render_h, fmt, self.sample_count, 1)
                {
                    Ok(t) => created.push(t),
                    Err(e) => {
                        for t in created {
                            t.destroy(dev);
                        }
                        return Err(e);
                    }
                }
            }
            new_targets = Some(created);
        }
        let new_depth = if depth_changed {
            match MaxwellDepthTarget::create(
                ctx,
                render_w,
                render_h,
                desired_depth_fmt,
                self.sample_count,
                1,
            ) {
                Ok(d) => Some(d),
                Err(e) => {
                    if let Some(targets) = new_targets {
                        for t in targets {
                            t.destroy(dev);
                        }
                    }
                    return Err(e);
                }
            }
        } else {
            None
        };
        // Commit new native dimensions atomically with the allocated targets (`[B4]`).
        self.native_width = width;
        self.native_height = height;
        if let Some(created) = new_targets {
            let old_targets = std::mem::replace(&mut self.targets, created);
            for old in old_targets {
                old.destroy(dev);
            }
        }
        if let Some(d) = new_depth {
            let emulated = d.emulated_d24_via_d32;
            if let Some(old_depth) = self.depth_target.replace(d) {
                old_depth.destroy(dev);
                self.depth_reconfigure_count = self.depth_reconfigure_count.saturating_add(1);
            }
            record_depth_fallback_if_emulated(
                emulated,
                &mut self.d24_emulated_via_d32_count,
                &mut self.depth_fallback_logs,
            );
        }
        Ok(())
    }

    /// Monotonically grows `self.targets[0]` so a depth-only resident draw has a dummy color
    /// attachment at least `(needed_w, needed_h)` without flushing when already large enough.
    pub(super) fn ensure_dummy_color_at_least(&mut self, needed_w: u32, needed_h: u32) -> Res<()> {
        let (cur_w, cur_h, rt_format) = {
            let t0 = self.targets.first().ok_or_else(finished_err)?;
            (t0.width, t0.height, t0.rt_format)
        };
        if cur_w >= needed_w && cur_h >= needed_h {
            return Ok(());
        }
        let new_w = cur_w.max(needed_w);
        let new_h = cur_h.max(needed_h);
        let max_dim = self.device_limits.max_image_dimension_2d;
        if new_w == 0 || new_h == 0 || new_w > max_dim || new_h > max_dim {
            return Err(E::RecorderStateViolation("invalid_maxwell_target_extent"));
        }
        self.flush_pending_batch()?;
        let ctx = self.context.as_ref().ok_or_else(finished_err)?;
        let (_, dev) = dev_handles(ctx)?;
        let new_target =
            MaxwellColorTarget::create(ctx, new_w, new_h, rt_format, self.sample_count, 1)?;
        if let Some(old) = self.targets.first_mut() {
            let prev = std::mem::replace(old, new_target);
            prev.destroy(dev);
        } else {
            new_target.destroy(dev);
            return Err(finished_err());
        }
        Ok(())
    }

    /// Monotonically grows `self.depth_target` so a resident draw with no ZETA has a dummy
    /// depth-stencil attachment at least `(needed_w, needed_h)` without flushing when already large enough.
    pub(super) fn ensure_dummy_depth_at_least(&mut self, needed_w: u32, needed_h: u32) -> Res<()> {
        let (cur_w, cur_h, depth_format) = {
            let d = self.depth_target.as_ref().ok_or_else(finished_err)?;
            (d.width, d.height, d.format)
        };
        if cur_w >= needed_w && cur_h >= needed_h {
            return Ok(());
        }
        let new_w = cur_w.max(needed_w);
        let new_h = cur_h.max(needed_h);
        let max_dim = self.device_limits.max_image_dimension_2d;
        if new_w == 0 || new_h == 0 || new_w > max_dim || new_h > max_dim {
            return Err(E::RecorderStateViolation("invalid_maxwell_target_extent"));
        }
        self.flush_pending_batch()?;
        let ctx = self.context.as_ref().ok_or_else(finished_err)?;
        let (_, dev) = dev_handles(ctx)?;
        let new_depth =
            MaxwellDepthTarget::create(ctx, new_w, new_h, depth_format, self.sample_count, 1)?;
        if let Some(old_depth) = self.depth_target.replace(new_depth) {
            old_depth.destroy(dev);
        }
        Ok(())
    }
}
