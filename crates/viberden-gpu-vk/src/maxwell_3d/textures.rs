//! Resident textures, samplers and the bindless heap.

use std::collections::HashSet;
use std::ops::BitOr;
use std::sync::Arc;
use std::sync::atomic::Ordering;
use std::time::Instant;

use ash::vk;
use ash::vk::{BufferUsageFlags as BufUse, ImageLayout as Lay, MemoryPropertyFlags as Mpf};
use viberden_shader::ShaderStage;

use super::descriptors::{UNKEYED_ID_BIT, ensure_upload_ring};
use super::fused_draw::{DrawTransient, FusedTexUpload};
use super::limits::Maxwell3dDeviceLimits;
use super::perf::Vk3dPerfAtomics;
use super::requests::HeapDrawInput;
use super::targets::{CachedMipChainImage, PooledFeedbackImage};
use super::{COLOR_LAYERS, Maxwell3dVkSession, MipChainSlice, Res, finished_err};
use crate::VkBackendError as E;
use crate::bindless_heap::{BindlessHeap, HEAP_BIND_STAGE, HeapImageSlot};
use crate::cache_budget::{CacheBudget, collect_lru};
use crate::cmd_ops::cmd_image_barrier;
use crate::context_probe::vk_err;
use crate::maxwell_3d_state::{
    MAX_TEXTURE_2D_SLOTS, Maxwell3dAddressMode, Maxwell3dMipCopyRegion, Maxwell3dSamplerConfig,
    Maxwell3dTexture2dUpload, Maxwell3dTextureUpload, ResidentImageViewKey, ResidentTextureImage,
    ResidentTextureKey, cmd_image_barrier_range, cmd_tex_to_shader_read_range,
    cmd_tex2d_barrier_transfer_to_shader_read, tex_target_to_vk_types, validate_texture_2d_upload,
};
use crate::resident_surfaces::{FxHashMap, ResidentSurfaceKey};
use crate::resources::{
    VkBufferEntry, compatible_formats_for, create_2d_mip_array_image_mutable_with_flags,
    dev_handles,
};

/// Source surface, destination image, aspect, level, layer, extent, and the layouts of one mip chain copy.
pub(super) type MipChainCopy = (
    ResidentSurfaceKey,
    vk::Image,
    vk::ImageAspectFlags,
    u32,
    u32,
    u32,
    u32,
    vk::ImageLayout,
    vk::ImageLayout,
);

pub(super) struct ResidentTextureEntry {
    pub(super) image: ResidentTextureImage,
    pub(super) last_used: u64,
}

pub(super) const MAX_RESIDENT_SAMPLERS: usize = 3500;

pub(super) struct SamplerCacheEntry {
    pub(super) sampler: vk::Sampler,
    last_used: u64,
}

/// Validates texture view geometry invariants (positive extents, square cubemap with 6N layers,
/// `VUID-VkImageCreateInfo-mipLevels-00958`, per-target extent invariants, and optional device limits).
#[expect(
    clippy::too_many_arguments,
    reason = "pure shared validator for TIC/Vulkan texture view geometry, BC 1D guard, and device image limits"
)]
pub(crate) fn validate_texture_view_geometry(
    target: viberden_shader::TexTarget,
    is_bc: bool,
    width: u32,
    height: u32,
    depth: u32,
    array_layers: u32,
    mip_levels: u32,
    limits: Option<&Maxwell3dDeviceLimits>,
) -> Result<(), &'static str> {
    if width == 0 || height == 0 || depth == 0 || array_layers == 0 || mip_levels == 0 {
        return Err("maxwell3d_tex_zero_extent");
    }
    let max_dim = width.max(height).max(depth);
    let max_mips = 32u32.saturating_sub(max_dim.leading_zeros());
    if mip_levels > max_mips {
        return Err("maxwell3d_tex_mip_levels_exceed_extent");
    }
    match target {
        viberden_shader::TexTarget::Color1D => {
            if is_bc {
                return Err("maxwell3d_tex_bc_on_1d_unsupported");
            }
            if height != 1 || depth != 1 || array_layers != 1 {
                return Err("maxwell3d_tex_1d_invalid_extent");
            }
        }
        viberden_shader::TexTarget::ColorArray1D => {
            if is_bc {
                return Err("maxwell3d_tex_bc_on_1d_unsupported");
            }
            if height != 1 || depth != 1 {
                return Err("maxwell3d_tex_1d_invalid_extent");
            }
        }
        viberden_shader::TexTarget::Color2D | viberden_shader::TexTarget::Color2DMs => {
            if depth != 1 || array_layers != 1 {
                return Err("maxwell3d_tex_2d_invalid_depth");
            }
        }
        viberden_shader::TexTarget::ColorArray2D | viberden_shader::TexTarget::ColorArray2DMs => {
            if depth != 1 {
                return Err("maxwell3d_tex_2d_invalid_depth");
            }
        }
        viberden_shader::TexTarget::ColorCube => {
            if width != height || depth != 1 || array_layers != 6 {
                return Err("maxwell3d_tex_cube_invalid_geometry");
            }
        }
        viberden_shader::TexTarget::ColorArrayCube => {
            if width != height || depth != 1 || !array_layers.is_multiple_of(6) {
                return Err("maxwell3d_tex_cube_invalid_geometry");
            }
        }
        viberden_shader::TexTarget::Color3D => {
            if array_layers != 1 {
                return Err("maxwell3d_tex_3d_invalid_layers");
            }
        }
    }
    if let Some(lim) = limits {
        if array_layers > lim.max_image_array_layers {
            return Err("maxwell3d_tex_layers_exceed_limit");
        }
        let dim_ok = match target {
            viberden_shader::TexTarget::Color1D | viberden_shader::TexTarget::ColorArray1D => {
                width <= lim.max_image_dimension_1d
            }
            viberden_shader::TexTarget::Color2D
            | viberden_shader::TexTarget::ColorArray2D
            | viberden_shader::TexTarget::Color2DMs
            | viberden_shader::TexTarget::ColorArray2DMs => {
                width <= lim.max_image_dimension_2d && height <= lim.max_image_dimension_2d
            }
            viberden_shader::TexTarget::ColorCube | viberden_shader::TexTarget::ColorArrayCube => {
                width <= lim.max_image_dimension_cube
            }
            viberden_shader::TexTarget::Color3D => {
                width <= lim.max_image_dimension_3d
                    && height <= lim.max_image_dimension_3d
                    && depth <= lim.max_image_dimension_3d
            }
        };
        if !dim_ok {
            return Err("maxwell3d_tex_extent_exceeds_limit");
        }
    }
    Ok(())
}

impl Maxwell3dVkSession {
    /// Uploads a generalized Maxwell texture (1D/2D/3D/Array/Cube, mipmaps, BC1–BC7, swizzle,
    /// full TSC sampler) via staging buffer into descriptor set 0 `(stage, slot)`.
    pub(crate) fn validate_texture_upload(
        stage: ShaderStage,
        slot: u32,
        upload: &Maxwell3dTextureUpload<'_>,
        limits: &Maxwell3dDeviceLimits,
    ) -> Res<()> {
        if !matches!(
            stage,
            ShaderStage::Vertex
                | ShaderStage::TessControl
                | ShaderStage::TessEval
                | ShaderStage::Geometry
                | ShaderStage::Task
                | ShaderStage::Mesh
                | ShaderStage::Fragment
        ) || slot >= MAX_TEXTURE_2D_SLOTS
        {
            return Err(E::RecorderStateViolation("invalid_maxwell_texture_upload"));
        }
        validate_texture_view_geometry(
            upload.target,
            upload.is_bc,
            upload.width,
            upload.height,
            upload.depth,
            upload.array_layers,
            upload.mip_levels,
            Some(limits),
        )
        .map_err(E::RecorderStateViolation)?;
        if upload.target.is_ms() {
            return Err(E::UnsupportedDeviceFeature("multisample_texture_upload"));
        }
        if upload.is_bc && !limits.texture_compression_bc() {
            return Err(E::UnsupportedDeviceFeature("texture_compression_bc"));
        }
        if upload.target == viberden_shader::TexTarget::ColorArrayCube && !limits.image_cube_array()
        {
            return Err(E::UnsupportedDeviceFeature("image_cube_array"));
        }
        let uses_mirror_clamp = matches!(
            upload.sampler.address_u,
            Maxwell3dAddressMode::MirrorClampToEdge
        ) || matches!(
            upload.sampler.address_v,
            Maxwell3dAddressMode::MirrorClampToEdge
        ) || matches!(
            upload.sampler.address_w,
            Maxwell3dAddressMode::MirrorClampToEdge
        );
        if uses_mirror_clamp && !limits.sampler_mirror_clamp_to_edge {
            return Err(E::UnsupportedDeviceFeature("sampler_mirror_clamp_to_edge"));
        }
        if upload.sampler.reduction_mode_create_info().is_some() && !limits.sampler_filter_minmax {
            return Err(E::UnsupportedDeviceFeature("sampler_filter_minmax"));
        }
        Ok(())
    }

    pub fn upload_texture(
        &mut self,
        stage: ShaderStage,
        slot: u32,
        upload: &Maxwell3dTextureUpload<'_>,
    ) -> Res<()> {
        self.upload_texture_with_content_id(stage, slot, upload, 0)
    }

    fn next_unkeyed_content_id(&mut self) -> u64 {
        self.unkeyed_texture_seq = self.unkeyed_texture_seq.wrapping_add(1).max(1);
        (1_u64 << 63) | self.unkeyed_texture_seq
    }

    pub(super) fn get_or_create_sampler(
        &mut self,
        cfg: Maxwell3dSamplerConfig,
    ) -> Res<vk::Sampler> {
        self.sampler_seq = self.sampler_seq.saturating_add(1);
        let seq = self.sampler_seq;
        if let Some(entry) = self.sampler_cache.get_mut(&cfg) {
            entry.last_used = seq;
            return Ok(entry.sampler);
        }
        let ctx = self.context.as_ref().ok_or_else(finished_err)?;
        let (_, dev) = dev_handles(ctx)?;
        while self.sampler_cache.len() >= MAX_RESIDENT_SAMPLERS
            && let Some(evict_key) = self
                .sampler_cache
                .iter()
                .filter(|(_, e)| {
                    !self.heap_sampler_pins.contains(&e.sampler)
                        && self.bound_textures.values().all(|b| b.sampler != e.sampler)
                })
                .min_by_key(|(_, e)| e.last_used)
                .map(|(k, _)| *k)
        {
            if let Some(removed) = self.sampler_cache.remove(&evict_key) {
                if self.pending_cb.is_some() {
                    self.pending_transient
                        .retired_samplers
                        .push(removed.sampler);
                } else {
                    // SAFETY: `removed.sampler` is not referenced by any pending command buffer and
                    // all prior draws have completed via `submit_and_wait`.
                    unsafe { dev.destroy_sampler(removed.sampler, None) };
                }
            }
        }
        let mut reduction_info = cfg.reduction_mode_create_info();
        if reduction_info.is_some() && !self.device_limits.sampler_filter_minmax {
            return Err(E::UnsupportedDeviceFeature("sampler_filter_minmax"));
        }
        let mut sampler_info = cfg.to_vk_create_info(
            self.device_limits.sampler_anisotropy(),
            self.device_limits.max_sampler_anisotropy,
            self.device_limits.max_sampler_lod_bias,
        );
        if let Some(ref mut ri) = reduction_info {
            sampler_info = sampler_info.push_next(ri);
        }
        // SAFETY: `dev` is live and `sampler_info` (plus optional `reduction_info`) stay alive across the call.
        let sampler = unsafe { dev.create_sampler(&sampler_info, None) }
            .map_err(|e| vk_err("vkCreateSampler", e))?;
        self.sampler_cache.insert(
            cfg,
            SamplerCacheEntry {
                sampler,
                last_used: seq,
            },
        );
        Ok(sampler)
    }

    fn evict_resident_textures_for(
        &mut self,
        incoming_bytes: usize,
        retired: &mut Vec<ResidentTextureImage>,
    ) {
        // Safety ceiling sits +1 GiB above main-thread `TextureDecodeCache` so explicit FIFO
        // evictions fire first and the worker never silently evicts a texture whose host pixels
        // were already dropped.
        let budget =
            CacheBudget::textures_worker_safety_from_device_local(self.device_local_bytes());
        let total = u64::try_from(self.resident_texture_bytes).unwrap_or(u64::MAX);
        let incoming = u64::try_from(incoming_bytes).unwrap_or(u64::MAX);
        if !budget.needs_collection(total, incoming) {
            return;
        }
        // Bound images (draw slots and bindless heap slots) and main-thread-managed cached textures
        // (`0 < content_id < (1 << 63)`, whose lifecycle is governed in exact FIFO order by
        // `TextureDecodeCache` via `evict_resident_textures_by_content_ids`) are never evicted
        // behind the main thread's back, so elided host-RAM pixels can never miss `resident_textures`.
        let bound: HashSet<vk::Image> = self.bound_textures.values().map(|b| b.image).collect();
        let victims = collect_lru(
            budget,
            total,
            incoming,
            self.resident_textures
                .iter()
                .filter(|(k, e)| {
                    (k.content_id == 0 || (k.content_id & UNKEYED_ID_BIT) != 0)
                        && !bound.contains(&e.image.image)
                })
                .map(|(k, e)| {
                    (
                        *k,
                        e.last_used,
                        u64::try_from(e.image.byte_size).unwrap_or(u64::MAX),
                    )
                }),
        );
        for evict_key in victims {
            if let Some(removed) = self.resident_textures.remove(&evict_key) {
                self.resident_texture_bytes = self
                    .resident_texture_bytes
                    .saturating_sub(removed.image.byte_size);
                self.resident_texture_evict_gen = self.resident_texture_evict_gen.wrapping_add(1);
                retired.push(removed.image);
            }
        }
    }

    pub(crate) fn evict_resident_textures_by_content_ids(
        &mut self,
        content_ids: &[u64],
        retired: &mut Vec<ResidentTextureImage>,
    ) {
        if content_ids.is_empty() || self.resident_textures.is_empty() {
            return;
        }
        let id_set: HashSet<u64> = content_ids.iter().copied().collect();
        let keys: Vec<ResidentTextureKey> = self
            .resident_textures
            .iter()
            .filter(|(k, _)| id_set.contains(&k.content_id))
            .map(|(k, _)| *k)
            .collect();
        if keys.is_empty() {
            return;
        }
        // Main-thread `TextureDecodeCache` has already dropped these content IDs and will not
        // re-send their eviction. Never skip currently bound slots (which commonly still hold the
        // previous frame's dynamic texture before the new draw rebinds the slot): move the image
        // into `retired` (alive until GPU fence completion), clear stale `bound_textures` entries,
        // and invalidate cached descriptor sets referencing retired views.
        let mut retired_images: HashSet<vk::Image> = HashSet::with_capacity(keys.len());
        for key in keys {
            if let Some(removed) = self.resident_textures.remove(&key) {
                self.resident_texture_bytes = self
                    .resident_texture_bytes
                    .saturating_sub(removed.image.byte_size);
                self.resident_texture_evict_gen = self.resident_texture_evict_gen.wrapping_add(1);
                retired_images.insert(removed.image.image);
                retired.push(removed.image);
            }
        }
        if !retired_images.is_empty() {
            let prev_bound_len = self.bound_textures.len();
            self.bound_textures
                .retain(|_, b| !retired_images.contains(&b.image));
            if self.bound_textures.len() != prev_bound_len {
                self.desc_set_cache.clear();
            }
        }
    }

    /// Streams newly-decoded resident textures directly into `self.resident_textures` via the
    /// upload ring and async batching without modifying `self.bound_textures`. Used to overlap
    /// bindless heap ASTC decoding on the main thread with GPU uploads while keeping host RAM flat.
    #[expect(
        clippy::too_many_lines,
        reason = "stages and records the upload of each surface kind"
    )]
    pub(crate) fn preload_resident_textures(
        &mut self,
        items: &[(Maxwell3dTextureUpload<'_>, u64)],
        evict_content_ids: &[u64],
        clear_heap_bindings: bool,
    ) -> Res<()> {
        const PRELOAD_RING_ALIGN: u64 = 256;
        const PRELOAD_CHUNK_MAX_BYTES: u64 = 48 * 1024 * 1024;
        let t_tex = Instant::now();
        let mut transient = DrawTransient::empty();
        if clear_heap_bindings {
            self.bound_textures
                .retain(|&(stage, _), _| stage != HEAP_BIND_STAGE);
        }
        if !evict_content_ids.is_empty() {
            self.evict_resident_textures_by_content_ids(
                evict_content_ids,
                &mut transient.retired_textures,
            );
        }
        let host_flags = Mpf::HOST_VISIBLE.bitor(Mpf::HOST_COHERENT);
        let mut uploads: Vec<FusedTexUpload> = Vec::new();
        let mut chunk_bytes: u64 = 0;

        let res: Res<()> = (|| {
            for (upload, content_id) in items {
                let content_id = *content_id;
                if content_id == 0 {
                    continue;
                }
                let res_key = ResidentTextureKey::from_upload(0, 1, content_id, upload);
                if self.resident_textures.contains_key(&res_key)
                    || transient
                        .pending_textures
                        .iter()
                        .any(|(k, _)| *k == res_key)
                {
                    continue;
                }
                let metadata_only = upload.data.is_empty() && upload.mip_regions.is_empty();
                if upload.data.is_empty() && !metadata_only {
                    continue;
                }
                let data_len = u64::try_from(upload.data.len())
                    .map_err(|_| E::RecorderStateViolation("invalid_maxwell_texture_upload"))?;
                let ring_low = !metadata_only
                    && data_len <= 16 * 1024 * 1024
                    && self.upload_ring.as_ref().is_some_and(|r| {
                        r.remaining_before_wrap() < data_len.saturating_add(PRELOAD_RING_ALIGN)
                    });
                if !uploads.is_empty()
                    && (chunk_bytes.saturating_add(data_len) > PRELOAD_CHUNK_MAX_BYTES || ring_low)
                {
                    let cb = self.acquire_batched_command_buffer()?;
                    {
                        let dev = {
                            let ctx = self.context.as_ref().ok_or_else(finished_err)?;
                            let (_, dev) = dev_handles(ctx)?;
                            dev.clone()
                        };
                        self.end_active_render_pass(&dev, cb);
                        let ctx = self.context.as_ref().ok_or_else(finished_err)?;
                        Self::record_fused_tex_uploads(
                            &mut self.astc_gpu,
                            ctx,
                            &dev,
                            cb,
                            &uploads,
                            &mut transient,
                        )?;
                    }
                    uploads.clear();
                    chunk_bytes = 0;
                    let pending_now = std::mem::take(&mut transient.pending_textures);
                    for (k, img) in pending_now {
                        self.insert_resident_texture(k, img, &mut transient.retired_textures);
                    }
                    self.pending_transient
                        .tex_stagings
                        .append(&mut transient.tex_stagings);
                    self.pending_transient
                        .retired_textures
                        .append(&mut transient.retired_textures);
                    self.pending_transient
                        .feedback_images
                        .append(&mut transient.feedback_images);
                    self.pending_transient
                        .extra_desc_pools
                        .append(&mut transient.extra_desc_pools);
                    self.submit_pending_batch_async()?;
                }
                let (tex, staging_pair, owned_staging) = {
                    let ctx = self.context.as_ref().ok_or_else(finished_err)?;
                    let tex = ResidentTextureImage::create_general(ctx, upload)?;
                    if metadata_only {
                        (tex, None, None)
                    } else {
                        let ring_alloc = if data_len <= 16 * 1024 * 1024 {
                            let ring = ensure_upload_ring(&mut self.upload_ring, ctx)?;
                            ring.try_alloc(upload.data, PRELOAD_RING_ALIGN, 1, 0)
                        } else {
                            None
                        };
                        if let Some((buf, off)) = ring_alloc {
                            (tex, Some((buf, off)), None)
                        } else {
                            let buf = match VkBufferEntry::create(
                                ctx,
                                data_len,
                                BufUse::TRANSFER_SRC.bitor(BufUse::STORAGE_BUFFER),
                                host_flags,
                                false,
                            ) {
                                Ok(b) => b,
                                Err(e) => {
                                    tex.destroy(ctx);
                                    return Err(e);
                                }
                            };
                            if let Err(e) = buf.write_host(ctx, upload.data) {
                                buf.destroy(ctx);
                                tex.destroy(ctx);
                                return Err(e);
                            }
                            let vk_buf = buf.buffer;
                            (tex, Some((vk_buf, 0)), Some(buf))
                        }
                    }
                };
                let image = tex.image;
                if let Some(buf) = owned_staging {
                    transient.tex_stagings.push(buf);
                }
                chunk_bytes = chunk_bytes.saturating_add(data_len);
                transient.pending_textures.push((res_key, tex));
                uploads.push(FusedTexUpload {
                    image,
                    staging: staging_pair,
                    aspect: upload.aspect,
                    mip_levels: upload.mip_levels,
                    array_layers: upload.array_layers,
                    mip_regions: upload.mip_regions.clone(),
                    astc_gpu_block_dims: upload.astc_gpu_block_dims,
                });
            }
            if !uploads.is_empty() {
                let cb = self.acquire_batched_command_buffer()?;
                {
                    let dev = {
                        let ctx = self.context.as_ref().ok_or_else(finished_err)?;
                        let (_, dev) = dev_handles(ctx)?;
                        dev.clone()
                    };
                    self.end_active_render_pass(&dev, cb);
                    let ctx = self.context.as_ref().ok_or_else(finished_err)?;
                    Self::record_fused_tex_uploads(
                        &mut self.astc_gpu,
                        ctx,
                        &dev,
                        cb,
                        &uploads,
                        &mut transient,
                    )?;
                }
                let pending_now = std::mem::take(&mut transient.pending_textures);
                for (k, img) in pending_now {
                    self.insert_resident_texture(k, img, &mut transient.retired_textures);
                }
                self.pending_transient
                    .tex_stagings
                    .append(&mut transient.tex_stagings);
                self.pending_transient
                    .retired_textures
                    .append(&mut transient.retired_textures);
                self.pending_transient
                    .feedback_images
                    .append(&mut transient.feedback_images);
                self.pending_transient
                    .extra_desc_pools
                    .append(&mut transient.extra_desc_pools);
                self.submit_pending_batch_async()?;
            } else if !transient.retired_textures.is_empty() {
                self.pending_transient
                    .retired_textures
                    .append(&mut transient.retired_textures);
            }
            Ok(())
        })();
        if res.is_err() {
            let _ = self.flush_pending_batch();
            self.uniform_keep_cache.clear();
            self.desc_set_cache.clear();
            if let Some(ctx) = self.context.as_ref() {
                transient.destroy(ctx);
            }
        }
        Vk3dPerfAtomics::add_ns(&self.perf.wk_tex_ns, t_tex);
        res
    }

    pub(super) fn insert_resident_texture(
        &mut self,
        key: ResidentTextureKey,
        image: ResidentTextureImage,
        retired: &mut Vec<ResidentTextureImage>,
    ) {
        if let Some(prev) = self.resident_textures.remove(&key) {
            self.resident_texture_bytes = self
                .resident_texture_bytes
                .saturating_sub(prev.image.byte_size);
            self.resident_texture_evict_gen = self.resident_texture_evict_gen.wrapping_add(1);
            retired.push(prev.image);
        }
        self.evict_resident_textures_for(image.byte_size, retired);
        self.resident_texture_seq = self.resident_texture_seq.saturating_add(1);
        let seq = self.resident_texture_seq;
        self.resident_texture_bytes = self.resident_texture_bytes.saturating_add(image.byte_size);
        self.resident_textures.insert(
            key,
            ResidentTextureEntry {
                image,
                last_used: seq,
            },
        );
    }

    pub(crate) fn upload_texture_with_content_id(
        &mut self,
        stage: ShaderStage,
        slot: u32,
        upload: &Maxwell3dTextureUpload<'_>,
        content_id: u64,
    ) -> Res<()> {
        Self::validate_texture_upload(stage, slot, upload, &self.device_limits)?;
        let map_key = (stage.as_u8(), slot);
        let effective_content_id = if content_id != 0 {
            content_id
        } else {
            self.next_unkeyed_content_id()
        };
        let res_key = ResidentTextureKey::from_upload(0, 1, effective_content_id, upload);
        let (_, view_type, _) = tex_target_to_vk_types(upload.target);
        let view_key = ResidentImageViewKey {
            view_type,
            vk_format: upload.vk_format,
            aspect: upload.aspect,
            mip_levels: upload.mip_levels,
            array_layers: upload.array_layers,
            swizzle: upload.swizzle,
        };
        let sampler = self.get_or_create_sampler(
            upload
                .sampler
                .for_view_format_and_aspect(upload.vk_format, upload.aspect),
        )?;
        if content_id != 0 && self.resident_textures.contains_key(&res_key) {
            self.resident_texture_seq = self.resident_texture_seq.saturating_add(1);
            let seq = self.resident_texture_seq;
            let ctx = self.context.as_ref().ok_or_else(finished_err)?;
            let (_, dev) = dev_handles(ctx)?;
            if let Some(entry) = self.resident_textures.get_mut(&res_key) {
                entry.last_used = seq;
                let view = entry.image.get_or_create_view(dev, view_key)?;
                let image = entry.image.image;
                self.bound_textures.insert(
                    map_key,
                    crate::maxwell_3d_state::BoundTextureSlot {
                        image,
                        view,
                        buffer_view: vk::BufferView::null(),
                        sampler,
                        layout: Lay::SHADER_READ_ONLY_OPTIMAL,
                        fast_hit: None,
                    },
                );
                return Ok(());
            }
        }

        if upload.data.is_empty() != upload.mip_regions.is_empty() {
            return Err(E::RecorderStateViolation("invalid_maxwell_texture_upload"));
        }
        let metadata_only = upload.data.is_empty() && upload.mip_regions.is_empty();
        let data_len = u64::try_from(upload.data.len())
            .map_err(|_| E::RecorderStateViolation("invalid_maxwell_texture_upload"))?;
        let host_flags = Mpf::HOST_VISIBLE.bitor(Mpf::HOST_COHERENT);
        let (tex, view, staging) = {
            let ctx = self.context.as_ref().ok_or_else(finished_err)?;
            let mut tex = ResidentTextureImage::create_general(ctx, upload)?;
            let (_, dev) = dev_handles(ctx)?;
            let view = match tex.get_or_create_view(dev, view_key) {
                Ok(v) => v,
                Err(e) => {
                    tex.destroy(ctx);
                    return Err(e);
                }
            };
            let staging = if metadata_only {
                None
            } else {
                let buf = match VkBufferEntry::create(
                    ctx,
                    data_len,
                    BufUse::TRANSFER_SRC,
                    host_flags,
                    false,
                ) {
                    Ok(buf) => buf,
                    Err(e) => {
                        tex.destroy(ctx);
                        return Err(e);
                    }
                };
                if let Err(e) = buf.write_host(ctx, upload.data) {
                    buf.destroy(ctx);
                    tex.destroy(ctx);
                    return Err(e);
                }
                Some(buf)
            };
            (tex, view, staging)
        };
        let copy_res = self.record_and_submit_tex_upload(
            tex.image,
            staging.as_ref(),
            upload.aspect,
            upload.mip_levels,
            upload.array_layers,
            &upload.mip_regions,
        );
        if let (Some(ctx), Some(staging)) = (self.context.as_ref(), staging) {
            staging.destroy(ctx);
        }
        if let Err(e) = copy_res {
            if let Some(ctx) = self.context.as_ref() {
                tex.destroy(ctx);
            }
            return Err(e);
        }
        let image = tex.image;
        let mut retired = Vec::new();
        self.insert_resident_texture(res_key, tex, &mut retired);
        self.bound_textures.insert(
            map_key,
            crate::maxwell_3d_state::BoundTextureSlot {
                image,
                view,
                buffer_view: vk::BufferView::null(),
                sampler,
                layout: Lay::SHADER_READ_ONLY_OPTIMAL,
                fast_hit: None,
            },
        );
        if !retired.is_empty()
            && let Some(ctx) = self.context.as_ref()
        {
            for old in retired {
                old.destroy(ctx);
            }
        }
        Ok(())
    }

    /// Creates the bindless heap on first use: one zero 1x1 texture per heap target (what the
    /// hardware reads from an empty or mismatched slot) and a default sampler fill every slot.
    fn ensure_bindless_heap(&mut self) -> Res<()> {
        if self.bindless_heap.is_some() {
            return Ok(());
        }
        if !self.device_limits.bindless_texture_heap {
            return Err(E::UnsupportedDeviceFeature("bindless_texture_heap"));
        }
        let host_flags = Mpf::HOST_VISIBLE.bitor(Mpf::HOST_COHERENT);
        let mut null_views = [vk::ImageView::null(); viberden_shader::BINDLESS_HEAP_TARGETS.len()];
        for (view_slot, target) in null_views
            .iter_mut()
            .zip(viberden_shader::BINDLESS_HEAP_TARGETS)
        {
            let array_layers = match target {
                viberden_shader::TexTarget::ColorCube
                | viberden_shader::TexTarget::ColorArrayCube => 6,
                _ => 1,
            };
            let data = vec![0u8; 4 * array_layers as usize];
            let upload = Maxwell3dTextureUpload {
                vk_format: vk::Format::R8G8B8A8_UNORM,
                is_bc: false,
                aspect: vk::ImageAspectFlags::COLOR,
                target,
                width: 1,
                height: 1,
                depth: 1,
                array_layers,
                mip_levels: 1,
                swizzle: [vk::ComponentSwizzle::IDENTITY; 4],
                mip_regions: Arc::from([Maxwell3dMipCopyRegion {
                    mip_level: 0,
                    width: 1,
                    height: 1,
                    depth: 1,
                    buffer_offset: 0,
                    buffer_row_length: 0,
                    buffer_image_height: 0,
                }]),
                data: &data,
                sampler: Maxwell3dSamplerConfig::default(),
                astc_gpu_block_dims: None,
                is_texel_buffer: false,
            };
            let (_, view_type, _) = tex_target_to_vk_types(target);
            let ctx = self.context.as_ref().ok_or_else(finished_err)?;
            let (_, dev) = dev_handles(ctx)?;
            let mut tex = ResidentTextureImage::create_general(ctx, &upload)?;
            let view = tex.get_or_create_view(
                dev,
                ResidentImageViewKey {
                    view_type,
                    vk_format: upload.vk_format,
                    aspect: upload.aspect,
                    mip_levels: 1,
                    array_layers,
                    swizzle: upload.swizzle,
                },
            );
            let image = tex.image;
            // Owned from here on, so an error below still frees it at shutdown.
            self.heap_null_textures.push(tex);
            *view_slot = view?;
            let len = u64::try_from(data.len())
                .map_err(|_| E::RecorderStateViolation("invalid_maxwell_texture_upload"))?;
            let staging = VkBufferEntry::create(ctx, len, BufUse::TRANSFER_SRC, host_flags, false)?;
            let res = staging.write_host(ctx, &data).and_then(|()| {
                self.record_and_submit_tex_upload(
                    image,
                    Some(&staging),
                    upload.aspect,
                    1,
                    array_layers,
                    &upload.mip_regions,
                )
            });
            if let Some(ctx) = self.context.as_ref() {
                staging.destroy(ctx);
            }
            res?;
        }
        let ctx = self.context.as_ref().ok_or_else(finished_err)?;
        let (_, dev) = dev_handles(ctx)?;
        if self.heap_null_sampler == vk::Sampler::null() {
            let info = Maxwell3dSamplerConfig::default().to_vk_create_info(
                self.device_limits.sampler_anisotropy(),
                self.device_limits.max_sampler_anisotropy,
                self.device_limits.max_sampler_lod_bias,
            );
            // SAFETY: `dev` is live and `info` is a valid default sampler.
            self.heap_null_sampler = unsafe { dev.create_sampler(&info, None) }
                .map_err(|e| vk_err("vkCreateSampler", e))?;
        }
        self.bindless_heap = Some(BindlessHeap::create(
            dev,
            null_views,
            self.heap_null_sampler,
        )?);
        Ok(())
    }

    /// Binds this draw's heap textures into `bound_textures` under `(HEAP_BIND_STAGE, tic)` and
    /// drops heap slots the draw no longer has, so they stop pinning their images.
    pub(super) fn retain_heap_bound_textures(&mut self, input: &HeapDrawInput<'_>) {
        let keep = input.tics();
        self.bound_textures.retain(|&(stage, tic), _| {
            stage != HEAP_BIND_STAGE || keep.binary_search(&tic).is_ok()
        });
    }

    /// Brings the heap to `input` (or keeps its content when `None`) and returns the set to bind
    /// at set 1. A changed slot first flushes the pending batch if recorded work bound the heap,
    /// because descriptor contents are read at submission.
    #[expect(
        clippy::too_many_lines,
        reason = "handles the unchanged, patched and rebuilt heap cases"
    )]
    pub(super) fn sync_bindless_heap(
        &mut self,
        input: Option<&HeapDrawInput<'_>>,
    ) -> Res<vk::DescriptorSet> {
        let t0 = Instant::now();
        self.ensure_bindless_heap()?;
        if let Some(input) = input {
            if input.resident_only {
                let mut updates = Vec::with_capacity(
                    input
                        .textures
                        .len()
                        .saturating_add(input.resident_bindings.len()),
                );
                for (tic, upload, _) in input.textures {
                    if let Some(binding) = upload.target.heap_binding()
                        && let Some(b) = self.bound_textures.get(&(HEAP_BIND_STAGE, *tic))
                    {
                        updates.push(HeapImageSlot {
                            tic: *tic,
                            binding,
                            view: b.view,
                            layout: b.layout,
                        });
                    }
                }
                for r in &input.resident_bindings {
                    if let Some(binding) =
                        crate::bindless_heap::heap_binding_for_view_type(r.view_type)
                        && let Some(b) = self.bound_textures.get(&(HEAP_BIND_STAGE, r.slot))
                    {
                        updates.push(HeapImageSlot {
                            tic: r.slot,
                            binding,
                            view: b.view,
                            layout: b.layout,
                        });
                    }
                }
                for &tic in input.cleared_tics {
                    self.bound_textures.remove(&(HEAP_BIND_STAGE, tic));
                }
                let mut samplers = Vec::with_capacity(input.samplers.len());
                for &(tsc, cfg) in input.samplers {
                    let sampler = self.get_or_create_sampler(cfg)?;
                    self.heap_sampler_pins.insert(sampler);
                    samplers.push((tsc, sampler));
                }
                let heap = self.bindless_heap.as_ref().ok_or_else(finished_err)?;
                let diff = heap.diff_patch(&updates, input.cleared_tics, &samplers);
                if !diff.is_empty() {
                    let active_idle = heap.active_is_idle();
                    if active_idle {
                        self.bindless_heap_writes = self
                            .bindless_heap_writes
                            .saturating_add(u64::try_from(diff.len()).unwrap_or(u64::MAX));
                        let ctx = self.context.as_ref().ok_or_else(finished_err)?;
                        let (_, dev) = dev_handles(ctx)?;
                        let heap = self.bindless_heap.as_mut().ok_or_else(finished_err)?;
                        heap.apply_patch(dev, &diff, &updates, input.cleared_tics, &samplers);
                    } else {
                        self.recycle_completed_in_flight_batches(false)?;
                        let mut idle_slot = self
                            .bindless_heap
                            .as_ref()
                            .and_then(BindlessHeap::find_idle_slot);
                        if idle_slot.is_none() && self.pending_ops > 0 {
                            // Prefer non-blocking async submission over stalling the GPU pipeline.
                            self.submit_pending_batch_async()?;
                            self.recycle_completed_in_flight_batches(false)?;
                            idle_slot = self
                                .bindless_heap
                                .as_ref()
                                .and_then(BindlessHeap::find_idle_slot);
                        }
                        if let Some(next_idx) = idle_slot {
                            let (target_images, target_samplers) = self
                                .bindless_heap
                                .as_ref()
                                .ok_or_else(finished_err)?
                                .build_patched_target(&updates, input.cleared_tics, &samplers);
                            let ctx = self.context.as_ref().ok_or_else(finished_err)?;
                            let (_, dev) = dev_handles(ctx)?;
                            let heap = self.bindless_heap.as_mut().ok_or_else(finished_err)?;
                            heap.switch_to_slot(next_idx);
                            let ring_diff = heap.diff(&target_images, &target_samplers);
                            self.bindless_heap_writes = self
                                .bindless_heap_writes
                                .saturating_add(u64::try_from(ring_diff.len()).unwrap_or(u64::MAX));
                            heap.apply(dev, &ring_diff, &target_images, &target_samplers);
                        } else {
                            self.flush_pending_batch()?;
                            self.bindless_heap_flushes =
                                self.bindless_heap_flushes.saturating_add(1);
                            self.perf
                                .vk_bindless_flushes
                                .fetch_add(1, Ordering::Relaxed);
                            self.bindless_heap_writes = self
                                .bindless_heap_writes
                                .saturating_add(u64::try_from(diff.len()).unwrap_or(u64::MAX));
                            let ctx = self.context.as_ref().ok_or_else(finished_err)?;
                            let (_, dev) = dev_handles(ctx)?;
                            let heap = self.bindless_heap.as_mut().ok_or_else(finished_err)?;
                            heap.apply_patch(dev, &diff, &updates, input.cleared_tics, &samplers);
                        }
                    }
                }
            } else {
                let mut images = Vec::with_capacity(
                    input
                        .textures
                        .len()
                        .saturating_add(input.resident_bindings.len()),
                );
                for &(tic, binding) in &input.bindings() {
                    if let Some(b) = self.bound_textures.get(&(HEAP_BIND_STAGE, tic)) {
                        images.push(HeapImageSlot {
                            tic,
                            binding,
                            view: b.view,
                            layout: b.layout,
                        });
                    }
                }
                let mut samplers = Vec::with_capacity(input.samplers.len());
                for &(tsc, cfg) in input.samplers {
                    let sampler = self.get_or_create_sampler(cfg)?;
                    self.heap_sampler_pins.insert(sampler);
                    samplers.push((tsc, sampler));
                }
                let heap = self.bindless_heap.as_ref().ok_or_else(finished_err)?;
                let diff = heap.diff(&images, &samplers);
                if !diff.is_empty() {
                    if !heap.active_is_idle() {
                        self.recycle_completed_in_flight_batches(false)?;
                        let mut idle_slot = self
                            .bindless_heap
                            .as_ref()
                            .and_then(BindlessHeap::find_idle_slot);
                        if idle_slot.is_none() && self.pending_ops > 0 {
                            self.submit_pending_batch_async()?;
                            self.recycle_completed_in_flight_batches(false)?;
                            idle_slot = self
                                .bindless_heap
                                .as_ref()
                                .and_then(BindlessHeap::find_idle_slot);
                        }
                        if let Some(next_idx) = idle_slot {
                            let heap = self.bindless_heap.as_mut().ok_or_else(finished_err)?;
                            heap.switch_to_slot(next_idx);
                        } else {
                            self.flush_pending_batch()?;
                            self.bindless_heap_flushes =
                                self.bindless_heap_flushes.saturating_add(1);
                            self.perf
                                .vk_bindless_flushes
                                .fetch_add(1, Ordering::Relaxed);
                        }
                    }
                    let ctx = self.context.as_ref().ok_or_else(finished_err)?;
                    let (_, dev) = dev_handles(ctx)?;
                    let heap = self.bindless_heap.as_mut().ok_or_else(finished_err)?;
                    let eff_diff = heap.diff(&images, &samplers);
                    self.bindless_heap_writes = self
                        .bindless_heap_writes
                        .saturating_add(u64::try_from(eff_diff.len()).unwrap_or(u64::MAX));
                    heap.apply(dev, &eff_diff, &images, &samplers);
                }
                self.heap_sampler_pins = samplers.iter().map(|&(_, s)| s).collect();
            }
        }
        let heap = self.bindless_heap.as_mut().ok_or_else(finished_err)?;
        heap.mark_pending_used();
        Vk3dPerfAtomics::add_ns(&self.perf.vk_bindless_ns, t0);
        Ok(heap.set)
    }

    fn record_and_submit_tex_upload(
        &mut self,
        image: vk::Image,
        staging: Option<&VkBufferEntry>,
        aspect: vk::ImageAspectFlags,
        mip_levels: u32,
        array_layers: u32,
        regions: &[Maxwell3dMipCopyRegion],
    ) -> Res<()> {
        let cb = self.begin_command_buffer()?;
        {
            let ctx = self.context.as_ref().ok_or_else(finished_err)?;
            let (_, dev) = dev_handles(ctx)?;
            let full_range = vk::ImageSubresourceRange {
                aspect_mask: aspect,
                base_mip_level: 0,
                level_count: mip_levels,
                base_array_layer: 0,
                layer_count: array_layers,
            };
            if let Some(staging) = staging {
                cmd_image_barrier_range(
                    dev,
                    cb,
                    image,
                    full_range,
                    Lay::UNDEFINED,
                    Lay::TRANSFER_DST_OPTIMAL,
                );
                let copies: Vec<vk::BufferImageCopy> = regions
                    .iter()
                    .map(|r| {
                        vk::BufferImageCopy::default()
                            .buffer_offset(r.buffer_offset)
                            .buffer_row_length(r.buffer_row_length)
                            .buffer_image_height(r.buffer_image_height)
                            .image_subresource(vk::ImageSubresourceLayers {
                                aspect_mask: aspect,
                                mip_level: r.mip_level,
                                base_array_layer: 0,
                                layer_count: array_layers,
                            })
                            .image_extent(vk::Extent3D {
                                width: r.width,
                                height: r.height,
                                depth: r.depth,
                            })
                    })
                    .collect();
                // SAFETY: `staging.buffer` holds all mip regions and `image` is in `TRANSFER_DST_OPTIMAL`.
                unsafe {
                    dev.cmd_copy_buffer_to_image(
                        cb,
                        staging.buffer,
                        image,
                        Lay::TRANSFER_DST_OPTIMAL,
                        &copies,
                    );
                }
                cmd_tex_to_shader_read_range(dev, cb, image, full_range);
            } else {
                // Metadata-only (`TXQ` query-only) image: transition directly without staging copy.
                cmd_image_barrier_range(
                    dev,
                    cb,
                    image,
                    full_range,
                    Lay::UNDEFINED,
                    Lay::SHADER_READ_ONLY_OPTIMAL,
                );
            }
        }
        self.submit_and_wait(cb)
    }

    /// Uploads a 2D RGBA/BGRA texture via staging buffer into descriptor set 0 `(stage, slot)`
    /// (binding `texture_2d_descriptor_binding(stage, slot)`), replacing any previous texture in that slot.
    pub fn upload_texture_2d(
        &mut self,
        stage: ShaderStage,
        slot: u32,
        upload: &Maxwell3dTexture2dUpload<'_>,
    ) -> Res<()> {
        let (vk_format, expected_bytes) = validate_texture_2d_upload(
            stage,
            slot,
            upload,
            self.device_limits.max_image_dimension_2d,
        )?;
        let host_flags = Mpf::HOST_VISIBLE.bitor(Mpf::HOST_COHERENT);
        let view_key = ResidentImageViewKey {
            view_type: vk::ImageViewType::TYPE_2D,
            vk_format,
            aspect: vk::ImageAspectFlags::COLOR,
            mip_levels: 1,
            array_layers: 1,
            swizzle: [vk::ComponentSwizzle::IDENTITY; 4],
        };
        let sampler = self.get_or_create_sampler(upload.sampler.for_view_format(vk_format))?;
        let (tex, view, staging) = {
            let ctx = self.context.as_ref().ok_or_else(finished_err)?;
            let mut tex = ResidentTextureImage::create_2d(
                ctx,
                upload.width,
                upload.height,
                vk_format,
                upload.pixels.len(),
            )?;
            let (_, dev) = dev_handles(ctx)?;
            let view = match tex.get_or_create_view(dev, view_key) {
                Ok(v) => v,
                Err(e) => {
                    tex.destroy(ctx);
                    return Err(e);
                }
            };
            let staging = match VkBufferEntry::create(
                ctx,
                expected_bytes,
                BufUse::TRANSFER_SRC,
                host_flags,
                false,
            ) {
                Ok(buf) => buf,
                Err(e) => {
                    tex.destroy(ctx);
                    return Err(e);
                }
            };
            if let Err(e) = staging.write_host(ctx, upload.pixels) {
                staging.destroy(ctx);
                tex.destroy(ctx);
                return Err(e);
            }
            (tex, view, staging)
        };

        let copy_res =
            self.record_and_submit_tex2d_upload(tex.image, &staging, upload.width, upload.height);
        if let Some(ctx) = self.context.as_ref() {
            staging.destroy(ctx);
        }
        if let Err(e) = copy_res {
            if let Some(ctx) = self.context.as_ref() {
                tex.destroy(ctx);
            }
            return Err(e);
        }

        let content_id = self.next_unkeyed_content_id();
        let res_key = ResidentTextureKey {
            address: 0,
            width: upload.width,
            height: upload.height,
            depth: 1,
            mip_levels: 1,
            array_layers: 1,
            sample_count: 1,
            format: u32::from_ne_bytes(vk_format.as_raw().to_ne_bytes()),
            layout: crate::maxwell_3d_state::tex_target_to_layout_tag(
                viberden_shader::TexTarget::Color2D,
            ),
            content_id,
        };
        let image = tex.image;
        let mut retired = Vec::new();
        self.insert_resident_texture(res_key, tex, &mut retired);
        self.bound_textures.insert(
            (stage.as_u8(), slot),
            crate::maxwell_3d_state::BoundTextureSlot {
                image,
                view,
                buffer_view: vk::BufferView::null(),
                sampler,
                layout: Lay::SHADER_READ_ONLY_OPTIMAL,
                fast_hit: None,
            },
        );
        if !retired.is_empty()
            && let Some(ctx) = self.context.as_ref()
        {
            for old in retired {
                old.destroy(ctx);
            }
        }
        Ok(())
    }

    fn record_and_submit_tex2d_upload(
        &mut self,
        image: vk::Image,
        staging: &VkBufferEntry,
        width: u32,
        height: u32,
    ) -> Res<()> {
        let cb = self.begin_command_buffer()?;
        {
            let ctx = self.context.as_ref().ok_or_else(finished_err)?;
            let (_, dev) = dev_handles(ctx)?;
            cmd_image_barrier(dev, cb, image, Lay::UNDEFINED, Lay::TRANSFER_DST_OPTIMAL)?;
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
            cmd_tex2d_barrier_transfer_to_shader_read(dev, cb, image);
        }
        self.submit_and_wait(cb)
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "prepares GPU-to-GPU multi-mip 2D or 6-face cubemap assembly from resident surfaces"
    )]
    #[expect(
        clippy::too_many_lines,
        reason = "plans the copies of every level and layer of the chain"
    )]
    pub(super) fn prepare_mip_chain_assemble(
        &mut self,
        slices: &[MipChainSlice],
        mip_levels: u32,
        array_layers: u32,
        cube_compatible: bool,
        vk_format: vk::Format,
        aspect: vk::ImageAspectFlags,
        swizzle: [vk::ComponentSwizzle; 4],
        view_type: vk::ImageViewType,
        transient: &mut DrawTransient,
        mip_chain_copies: &mut Vec<MipChainCopy>,
    ) -> Res<(vk::Image, vk::ImageView)> {
        let Some((mip0_key, _, _, mip0_w, mip0_h)) = slices.first() else {
            return Err(finished_err());
        };
        let mip_levels = mip_levels.max(1);
        let array_layers = array_layers.max(1);
        let (mip0_image_id, base_format, aspect_all) = {
            let entry = self
                .resident_surfaces
                .get(mip0_key)
                .ok_or_else(finished_err)?;
            let a = if entry.key.is_depth_stencil {
                if entry.base_format == vk::Format::D32_SFLOAT {
                    vk::ImageAspectFlags::DEPTH
                } else {
                    vk::ImageAspectFlags::DEPTH.bitor(vk::ImageAspectFlags::STENCIL)
                }
            } else {
                vk::ImageAspectFlags::COLOR
            };
            (entry.image_id, entry.base_format, a)
        };
        self.feedback_copy_seq = self.feedback_copy_seq.saturating_add(1);
        let fb_seq = self.feedback_copy_seq;
        let cache_key = (
            mip0_image_id,
            *mip0_w,
            *mip0_h,
            mip_levels,
            array_layers,
            cube_compatible,
            base_format,
        );
        let extent_mismatch = self.mip_chain_cache.get(&cache_key).is_some_and(|c| {
            c.fb.width != *mip0_w || c.fb.height != *mip0_h || c.mip_sources.len() != slices.len()
        });
        if extent_mismatch && let Some(old) = self.mip_chain_cache.remove(&cache_key) {
            transient.pooled_feedback_images.push(old.fb);
        }
        if !self.mip_chain_cache.contains_key(&cache_key) {
            const MAX_CACHED_MIP_CHAINS: usize = 256;
            self.perf.wk_mc_misses.fetch_add(1, Ordering::Relaxed);
            if self.mip_chain_cache.len() >= MAX_CACHED_MIP_CHAINS {
                let heap_ref = self.bindless_heap.as_ref();
                if let Some(victim_key) = self
                    .mip_chain_cache
                    .iter()
                    .filter(|(_, v)| {
                        v.last_used != fb_seq
                            && !heap_ref.is_some_and(|h| {
                                v.fb.views
                                    .values()
                                    .any(|&view| h.any_slot_contains_view(view))
                            })
                    })
                    .min_by_key(|(_, v)| v.last_used)
                    .map(|(&k, _)| k)
                    && let Some(evicted) = self.mip_chain_cache.remove(&victim_key)
                {
                    self.perf.wk_mc_evicts.fetch_add(1, Ordering::Relaxed);
                    transient.pooled_feedback_images.push(evicted.fb);
                }
            }
            let fb = if let Some(pos) = self.feedback_image_pool.iter().position(|p| {
                p.width == *mip0_w
                    && p.height == *mip0_h
                    && p.mip_levels == mip_levels
                    && p.array_layers == array_layers
                    && p.cube_compatible == cube_compatible
                    && p.base_format == base_format
                    && p.sample_count == vk::SampleCountFlags::TYPE_1
            }) {
                self.feedback_image_pool.swap_remove(pos)
            } else {
                let ctx = self.context.as_ref().ok_or_else(finished_err)?;
                let compat = compatible_formats_for(base_format);
                let extra_flags = if cube_compatible {
                    vk::ImageCreateFlags::CUBE_COMPATIBLE
                } else {
                    vk::ImageCreateFlags::empty()
                };
                let (mc_img, mc_mem) = create_2d_mip_array_image_mutable_with_flags(
                    ctx,
                    *mip0_w,
                    *mip0_h,
                    mip_levels,
                    array_layers,
                    base_format,
                    compat,
                    vk::SampleCountFlags::TYPE_1,
                    vk::ImageUsageFlags::TRANSFER_DST
                        .bitor(vk::ImageUsageFlags::TRANSFER_SRC)
                        .bitor(vk::ImageUsageFlags::SAMPLED),
                    extra_flags,
                )?;
                PooledFeedbackImage {
                    width: *mip0_w,
                    height: *mip0_h,
                    mip_levels,
                    array_layers,
                    cube_compatible,
                    base_format,
                    sample_count: vk::SampleCountFlags::TYPE_1,
                    image: mc_img,
                    memory: mc_mem,
                    views: FxHashMap::default(),
                }
            };
            self.mip_chain_cache.insert(
                cache_key,
                CachedMipChainImage {
                    fb,
                    mip_sources: vec![(0, u64::MAX); slices.len()],
                    mip_layouts: vec![Lay::UNDEFINED; slices.len()],
                    last_used: fb_seq,
                },
            );
        }
        let mut src_gens_stack = [(0u64, 0u64); 16];
        let mut src_gens_heap: Vec<(u64, u64)> = Vec::new();
        let src_gens: &[(u64, u64)] = if slices.len() <= src_gens_stack.len() {
            for (slot, (slice_key, _, _, _, _)) in src_gens_stack.iter_mut().zip(slices.iter()) {
                let entry = self
                    .resident_surfaces
                    .get(slice_key)
                    .ok_or_else(finished_err)?;
                *slot = (entry.image_id, entry.producer_gen);
            }
            src_gens_stack
                .get(..slices.len())
                .unwrap_or(&src_gens_stack)
        } else {
            src_gens_heap.reserve(slices.len());
            for (slice_key, _, _, _, _) in slices {
                let entry = self
                    .resident_surfaces
                    .get(slice_key)
                    .ok_or_else(finished_err)?;
                src_gens_heap.push((entry.image_id, entry.producer_gen));
            }
            &src_gens_heap
        };
        let ctx = self.context.as_ref().ok_or_else(finished_err)?;
        let (_, dev) = dev_handles(ctx)?;
        let cached = self
            .mip_chain_cache
            .get_mut(&cache_key)
            .ok_or_else(finished_err)?;
        cached.last_used = fb_seq;
        let mc_view = cached
            .fb
            .get_or_create_view(dev, (vk_format, aspect, swizzle, view_type))?;
        let mc_img = cached.fb.image;
        let tex_layout = Lay::SHADER_READ_ONLY_OPTIMAL;
        for (slice_idx, ((slice_key, dst_layer, dst_mip, mw, mh), &(src_id, src_gen))) in
            slices.iter().zip(src_gens.iter()).enumerate()
        {
            if cached.mip_sources.get(slice_idx) != Some(&(src_id, src_gen)) {
                let old_lay = cached
                    .mip_layouts
                    .get(slice_idx)
                    .copied()
                    .unwrap_or(Lay::UNDEFINED);
                if let Some(slot) = cached.mip_sources.get_mut(slice_idx) {
                    *slot = (src_id, src_gen);
                }
                if let Some(slot) = cached.mip_layouts.get_mut(slice_idx) {
                    *slot = tex_layout;
                }
                self.perf.wk_fb_copies.fetch_add(1, Ordering::Relaxed);
                self.perf.wk_mc_copies.fetch_add(1, Ordering::Relaxed);
                mip_chain_copies.push((
                    slice_key.clone(),
                    mc_img,
                    aspect_all,
                    *dst_layer,
                    *dst_mip,
                    *mw,
                    *mh,
                    old_lay,
                    tex_layout,
                ));
            }
        }
        Ok((mc_img, mc_view))
    }
}
