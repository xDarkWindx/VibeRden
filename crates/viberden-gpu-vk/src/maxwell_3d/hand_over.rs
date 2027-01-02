//! Moves what a game drew from the images that hold it to the one it draws to or samples next, when
//! both are on the same guest memory. [`HandOver`] says which bytes go where.

use std::sync::Arc;
use std::sync::atomic::Ordering;

use ash::vk;
use ash::vk::ImageLayout as Lay;
use ash::vk::MemoryPropertyFlags as Mpf;

use super::barriers::cmd_resident_surface_barrier;
use super::{DrawTransient, Maxwell3dVkSession, Res, finished_err};
use crate::VkBackendError as E;
use crate::astc_gpu::create_compute_pipeline;
use crate::context::VkHeadlessContext;
use crate::context_probe::vk_err;
use crate::maxwell_3d_state::{Maxwell3dSampleCount, MaxwellDepthFormat};
use crate::resident_surfaces::{
    FxHashMap, ResidentSurfaceEntry, ResidentSurfaceKey, ResidentSurfacePackingMeta,
    SurfaceContent, SurfaceOrigin, normalize_phys_ranges,
};
use crate::resources::{VkBufferEntry, dev_handles};
use crate::surface_bytes::{Conventions, HandOver, Job, Part, intersect_ranges};

/// Maximum number of original drawn images kept alive exclusively to back deferred leftovers.
const MAX_DEFERRED_ORIGINS: usize = 48;
/// Maximum total footprint (in bytes) of original drawn images backing deferred leftovers.
const MAX_DEFERRED_ORIGIN_BYTES: usize = 512 << 20;

/// Original drawn resident surface held alive until all deferred leftovers referencing it are
/// overwritten, retired, or materialized on demand.
pub(super) struct DeferredOriginSlot {
    pub(super) entry: ResidentSurfaceEntry,
    pub(super) refcount: u32,
}

/// Exact texel size in bytes for uncompressed color `VkFormat`s eligible for direct
/// `vkCmdCopyImage` format-reinterpretation aliases (`Vulkan 1.3` size-compatible copy).
const fn vk_format_uncompressed_color_bpp(fmt: vk::Format) -> Option<u32> {
    match fmt {
        vk::Format::R8_UNORM
        | vk::Format::R8_SNORM
        | vk::Format::R8_UINT
        | vk::Format::R8_SINT => Some(1),
        vk::Format::R16_UNORM
        | vk::Format::R16_SNORM
        | vk::Format::R16_UINT
        | vk::Format::R16_SINT
        | vk::Format::R16_SFLOAT
        | vk::Format::R8G8_UNORM
        | vk::Format::R8G8_SNORM
        | vk::Format::R8G8_UINT
        | vk::Format::R8G8_SINT
        | vk::Format::R5G6B5_UNORM_PACK16
        | vk::Format::R5G5B5A1_UNORM_PACK16
        | vk::Format::A1R5G5B5_UNORM_PACK16
        | vk::Format::R4G4B4A4_UNORM_PACK16 => Some(2),
        vk::Format::R32_UINT
        | vk::Format::R32_SINT
        | vk::Format::R32_SFLOAT
        | vk::Format::R16G16_UNORM
        | vk::Format::R16G16_SNORM
        | vk::Format::R16G16_UINT
        | vk::Format::R16G16_SINT
        | vk::Format::R16G16_SFLOAT
        | vk::Format::R8G8B8A8_UNORM
        | vk::Format::R8G8B8A8_SNORM
        | vk::Format::R8G8B8A8_UINT
        | vk::Format::R8G8B8A8_SINT
        | vk::Format::R8G8B8A8_SRGB
        | vk::Format::B8G8R8A8_UNORM
        | vk::Format::B8G8R8A8_SRGB
        | vk::Format::A2B10G10R10_UNORM_PACK32
        | vk::Format::A2B10G10R10_UINT_PACK32
        | vk::Format::B10G11R11_UFLOAT_PACK32
        | vk::Format::E5B9G9R9_UFLOAT_PACK32 => Some(4),
        vk::Format::R32G32_UINT
        | vk::Format::R32G32_SINT
        | vk::Format::R32G32_SFLOAT
        | vk::Format::R16G16B16A16_UNORM
        | vk::Format::R16G16B16A16_SNORM
        | vk::Format::R16G16B16A16_UINT
        | vk::Format::R16G16B16A16_SINT
        | vk::Format::R16G16B16A16_SFLOAT => Some(8),
        vk::Format::R32G32B32A32_UINT
        | vk::Format::R32G32B32A32_SINT
        | vk::Format::R32G32B32A32_SFLOAT => Some(16),
        _ => None,
    }
}

fn can_direct_copy_image(
    src: &ResidentSurfaceEntry,
    dst_key: &ResidentSurfaceKey,
    dst_fmt: vk::Format,
) -> bool {
    !src.key.is_depth_stencil
        && !dst_key.is_depth_stencil
        && !src.key.is_3d
        && !dst_key.is_3d
        && src.key.depth <= 1
        && dst_key.depth <= 1
        && src.key.sample_count == Maxwell3dSampleCount::S1
        && dst_key.sample_count == Maxwell3dSampleCount::S1
        && src.key.width == dst_key.width
        && src.key.height == dst_key.height
        && src.key.array_layers == dst_key.array_layers
        && src.key.bpp_bytes == dst_key.bpp_bytes
        && src.key.layout == dst_key.layout
        && src.key.phys_ranges == dst_key.phys_ranges
        && vk_format_uncompressed_color_bpp(src.base_format) == Some(src.key.bpp_bytes)
        && vk_format_uncompressed_color_bpp(dst_fmt) == Some(dst_key.bpp_bytes)
}

fn group_origin_ranges(
    pairs: &[(u64, Vec<(u64, u64)>)],
    clip_to: &[(u64, u64)],
) -> Vec<(u64, Vec<(u64, u64)>)> {
    let mut grouped: Vec<(u64, Vec<(u64, u64)>)> = Vec::new();
    for (oid, ranges) in pairs {
        let hit = intersect_ranges(ranges, clip_to);
        if hit.is_empty() {
            continue;
        }
        if let Some((_, existing)) = grouped.iter_mut().find(|(id, _)| *id == *oid) {
            existing.extend(hit);
        } else {
            grouped.push((*oid, hit));
        }
    }
    for (_, ranges) in &mut grouped {
        normalize_phys_ranges(ranges);
    }
    grouped
}

const SURFACE_BYTES_SPV: &[u8] = include_bytes!("../../shaders/surface_bytes.spv");
const PUSH_BYTES: u32 = 52;
const _: () = assert!(PUSH_BYTES as usize == Job::WORDS * 4);
/// Smallest buffer; it grows with the surfaces.
const MIN_BUFFER_BYTES: u64 = 4 << 20;
pub(super) const MAX_READY_REST_STAGING_POOL: usize = 6;
const MAX_READY_REST_COPY_BYTES: u64 = 16 << 20;
const READY_REST_LEASE_HAND_OVERS: u64 = 512;
const MAX_READY_REST_HISTORY: usize = 256;

/// Asynchronous readback copy of a `HandOver::rest` plain surface kept alive until landing or
/// overwrite. The image remains the sole owner under `submit_gate`.
pub(super) struct ReadyRestCopy {
    pub(super) producer_gen: u64,
    pub(super) byte_len: usize,
    pub(super) staging: VkBufferEntry,
    pub(super) fence: Option<u64>,
}

pub(super) fn should_stage_ready_rest_copy(
    history: &FxHashMap<u64, u64>,
    hand_over_seq: u64,
    key: &ResidentSurfaceKey,
) -> Option<(u64, u64)> {
    if key.is_depth_stencil || key.array_layers > 1 || key.depth > 1 {
        return None;
    }
    let &[(first_phys, first_len)] = key.phys_ranges.as_ref() else {
        return None;
    };
    let expected = u64::from(key.width)
        .checked_mul(u64::from(key.height))?
        .checked_mul(u64::from(key.bpp_bytes))?;
    if first_len == 0 || first_len > MAX_READY_REST_COPY_BYTES || first_len != expected {
        return None;
    }
    let &until = history.get(&first_phys)?;
    (hand_over_seq <= until).then_some((first_phys, first_len))
}

pub(super) fn renew_rest_history(
    history: &mut FxHashMap<u64, u64>,
    hand_over_seq: u64,
    first_phys: u64,
) {
    if history.len() >= MAX_READY_REST_HISTORY {
        history.retain(|_, &mut until| hand_over_seq <= until);
    }
    if history.len() < MAX_READY_REST_HISTORY || history.contains_key(&first_phys) {
        history.insert(
            first_phys,
            hand_over_seq.saturating_add(READY_REST_LEASE_HAND_OVERS),
        );
    }
}

/// What the image of the new surface is made of.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum TargetFormat {
    Color(vk::Format),
    Depth(MaxwellDepthFormat),
}

/// The new surface and those of plain bytes, each with the number that its image gets.
#[derive(Debug)]
pub(crate) struct HandOverReq {
    pub(crate) plan: HandOver,
    /// `image_id`s of [`HandOver::sources`] in matching order (works for both whole and detached
    /// partial surfaces).
    pub(crate) source_image_ids: Vec<u64>,
    pub(crate) format: TargetFormat,
    pub(crate) packing: ResidentSurfacePackingMeta,
    pub(crate) image_id: u64,
    /// In the order of [`HandOver::rest`].
    pub(crate) rest: Vec<(ResidentSurfacePackingMeta, u64)>,
    /// The bytes of [`HandOver::from_memory`], one after the other.
    pub(crate) from_memory: Vec<u8>,
    pub(crate) turing_gob_swap: bool,
    /// When `true`, the upcoming op overwrites 100% of `plan.target` (e.g. full clear), so skip
    /// unpacking guest bytes into `plan.target` and only populate `plan.rest`.
    pub(crate) skip_target_fill: bool,
}

/// Zero-copy ownership handoff for a `full_overwrite` target that partially overlaps existing
/// dirty surfaces: fully covered sources are retired and partially covered sources shrink their
/// `owned_rows` in place with zero GPU compute/copy work.
#[derive(Debug)]
pub(crate) struct TrimAndCreateSurfaceReq {
    pub(crate) target_key: ResidentSurfaceKey,
    pub(crate) format: TargetFormat,
    pub(crate) packing: ResidentSurfacePackingMeta,
    pub(crate) image_id: u64,
    /// Fully covered dirty sources to retire without GPU copy.
    pub(crate) removed_source_ids: Vec<u64>,
    /// Partially covered dirty sources to trim in place: `(image_id, new_owned_rows)`.
    pub(crate) trimmed_sources: Vec<crate::resident_surfaces::TrimmedSurface>,
}

/// A level of a texture that surfaces hold with another layout or format.
#[derive(Debug, PartialEq, Eq)]
pub(crate) struct ConvertedLevel {
    /// From the surfaces to the level. They keep their bytes.
    pub(crate) plan: HandOver,
    /// `image_id`s of [`HandOver::sources`] in matching order (works for both whole and detached
    /// partial surfaces).
    pub(crate) source_image_ids: Vec<u64>,
    /// The bytes of [`HandOver::from_memory`], one after the other.
    pub(crate) from_memory: Arc<[u8]>,
    pub(crate) texels: LevelTexels,
    pub(crate) turing_gob_swap: bool,
}

/// The texels that the image of a converted level gets.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum LevelTexels {
    /// The level is the whole image, which has only what the shader reads.
    Read { stencil: bool },
    /// Everything that the levels beside it have, which are those of drawn surfaces.
    All,
}

impl ConvertedLevel {
    /// The copies from the buffer to `level` of an image that holds `aspects`.
    pub(super) fn copies(
        &self,
        aspects: vk::ImageAspectFlags,
        (mip, layer): (u32, u32),
    ) -> Res<Vec<vk::BufferImageCopy>> {
        let mut copies = copies_of(&self.plan.target);
        match self.texels {
            LevelTexels::Read { stencil: false } => copies.truncate(1),
            LevelTexels::Read { stencil: true } => {
                copies = copies.into_iter().skip(1).collect();
                for copy in &mut copies {
                    copy.image_subresource.aspect_mask = vk::ImageAspectFlags::COLOR;
                }
            }
            LevelTexels::All => {
                copies.retain(|copy| aspects.contains(copy.image_subresource.aspect_mask));
            }
        }
        if copies.is_empty() {
            return Err(E::RecorderStateViolation("converted_level_has_no_texels"));
        }
        for copy in &mut copies {
            copy.image_subresource.mip_level = mip;
            copy.image_subresource.base_array_layer = layer;
        }
        Ok(copies)
    }
}

/// The shader that converts the bytes and the buffer that they go through.
pub(super) struct SurfaceBytesPass {
    set_layout: vk::DescriptorSetLayout,
    pipe_layout: vk::PipelineLayout,
    pipeline: vk::Pipeline,
    buffer: Option<(VkBufferEntry, vk::DescriptorPool, vk::DescriptorSet)>,
}

impl SurfaceBytesPass {
    fn new(dev: &ash::Device) -> Res<Self> {
        let bindings = [vk::DescriptorSetLayoutBinding::default()
            .binding(0)
            .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
            .descriptor_count(1)
            .stage_flags(vk::ShaderStageFlags::COMPUTE)];
        let info = vk::DescriptorSetLayoutCreateInfo::default().bindings(&bindings);
        // SAFETY: `dev` is live and `info` outlives the call.
        let set_layout = unsafe { dev.create_descriptor_set_layout(&info, None) }
            .map_err(|r| vk_err("vkCreateDescriptorSetLayout(surface_bytes)", r))?;
        match create_compute_pipeline(dev, SURFACE_BYTES_SPV, set_layout, PUSH_BYTES) {
            Ok((pipe_layout, pipeline)) => Ok(Self {
                set_layout,
                pipe_layout,
                pipeline,
                buffer: None,
            }),
            Err(err) => {
                // SAFETY: nothing uses the layout that was just made.
                unsafe { dev.destroy_descriptor_set_layout(set_layout, None) };
                Err(err)
            }
        }
    }

    /// The device must be idle.
    pub(super) fn destroy(self, ctx: &VkHeadlessContext, dev: &ash::Device) {
        if let Some((buffer, pool, _)) = self.buffer {
            buffer.destroy(ctx);
            // SAFETY: the device is idle.
            unsafe { dev.destroy_descriptor_pool(pool, None) };
        }
        // SAFETY: the device is idle.
        unsafe { dev.destroy_pipeline(self.pipeline, None) };
        // SAFETY: the device is idle.
        unsafe { dev.destroy_pipeline_layout(self.pipe_layout, None) };
        // SAFETY: the device is idle.
        unsafe { dev.destroy_descriptor_set_layout(self.set_layout, None) };
    }

    /// The buffer with room for `bytes` and the set that binds it.
    fn buffer_for(
        &mut self,
        ctx: &VkHeadlessContext,
        dev: &ash::Device,
        bytes: u64,
        transient: &mut DrawTransient,
    ) -> Res<(vk::Buffer, vk::DescriptorSet)> {
        if let Some((buffer, _, set)) = &self.buffer
            && buffer.size_bytes >= bytes
        {
            return Ok((buffer.buffer, *set));
        }
        let size = bytes.max(MIN_BUFFER_BYTES).next_power_of_two();
        let buffer = VkBufferEntry::create(
            ctx,
            size,
            vk::BufferUsageFlags::STORAGE_BUFFER
                | vk::BufferUsageFlags::TRANSFER_SRC
                | vk::BufferUsageFlags::TRANSFER_DST,
            Mpf::DEVICE_LOCAL,
            false,
        )?;
        let (pool, set) = match self.bind(dev, buffer.buffer) {
            Ok(bound) => bound,
            Err(err) => {
                buffer.destroy(ctx);
                return Err(err);
            }
        };
        let handle = buffer.buffer;
        if let Some((old, old_pool, _)) = self.buffer.replace((buffer, pool, set)) {
            transient.owned_buffers.push(old);
            transient.extra_desc_pools.push(old_pool);
        }
        Ok((handle, set))
    }

    fn bind(
        &self,
        dev: &ash::Device,
        buffer: vk::Buffer,
    ) -> Res<(vk::DescriptorPool, vk::DescriptorSet)> {
        let sizes = [vk::DescriptorPoolSize::default()
            .ty(vk::DescriptorType::STORAGE_BUFFER)
            .descriptor_count(1)];
        let info = vk::DescriptorPoolCreateInfo::default()
            .max_sets(1)
            .pool_sizes(&sizes);
        // SAFETY: `dev` is live and `info` outlives the call.
        let pool = unsafe { dev.create_descriptor_pool(&info, None) }
            .map_err(|r| vk_err("vkCreateDescriptorPool(surface_bytes)", r))?;
        let layouts = [self.set_layout];
        let info = vk::DescriptorSetAllocateInfo::default()
            .descriptor_pool(pool)
            .set_layouts(&layouts);
        // SAFETY: the pool has room for this one set.
        let set = match unsafe { dev.allocate_descriptor_sets(&info) }
            .map(|sets| sets.first().copied())
        {
            Ok(Some(set)) => set,
            res => {
                // SAFETY: nothing uses the pool that was just made.
                unsafe { dev.destroy_descriptor_pool(pool, None) };
                let res = res.err().unwrap_or(vk::Result::ERROR_UNKNOWN);
                return Err(vk_err("vkAllocateDescriptorSets(surface_bytes)", res));
            }
        };
        let whole = [vk::DescriptorBufferInfo::default()
            .buffer(buffer)
            .range(vk::WHOLE_SIZE)];
        let write = [vk::WriteDescriptorSet::default()
            .dst_set(set)
            .dst_binding(0)
            .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
            .buffer_info(&whole)];
        // SAFETY: no command buffer uses the new set yet and `buffer` is live.
        unsafe { dev.update_descriptor_sets(&write, &[]) };
        Ok((pool, set))
    }
}

/// The pass with its buffer, ready to be recorded.
#[derive(Debug, Clone, Copy)]
pub(super) struct BytesRun {
    pub(super) buffer: vk::Buffer,
    set: vk::DescriptorSet,
    pipe_layout: vk::PipelineLayout,
    pipeline: vk::Pipeline,
}

/// An image to read, with the layout that it is in.
#[derive(Debug, Clone, Copy)]
pub(super) struct SourceImage {
    pub(super) image: vk::Image,
    pub(super) layout: Lay,
    pub(super) format: vk::Format,
}

impl BytesRun {
    /// Records the way of the bytes of `plan` from the images of its sources to the buffer, where
    /// a copy finds the texels of the new surface and of the rest. `upload` has the bytes that come
    /// from memory. No render pass may be open.
    pub(super) fn record(
        &self,
        dev: &ash::Device,
        cb: vk::CommandBuffer,
        plan: &HandOver,
        upload: Option<vk::Buffer>,
        sources: &[SourceImage],
        target: Conventions,
    ) -> Res<()> {
        self.record_inner(dev, cb, plan, upload, sources, target, true)
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "Vulkan command recording helper passes device, command buffer, plan, optional upload, sources, conventions, and target-fill flag"
    )]
    pub(super) fn record_inner(
        &self,
        dev: &ash::Device,
        cb: vk::CommandBuffer,
        plan: &HandOver,
        upload: Option<vk::Buffer>,
        sources: &[SourceImage],
        target: Conventions,
        fill_target: bool,
    ) -> Res<()> {
        let buffer = self.buffer;
        // The bytes that no texel has are zero, as in a surface that goes to guest memory.
        cmd_buffer_step(dev, cb, ANY_STEP, COPY_WRITE);
        // SAFETY: the buffer has `plan.len` bytes, a multiple of four, and no pass is open.
        unsafe { dev.cmd_fill_buffer(cb, buffer, 0, plan.len, 0) };
        cmd_buffer_step(dev, cb, COPY_WRITE, COPY_WRITE);
        if let Some(upload) = upload {
            let mut at = 0_u64;
            let copies: Vec<vk::BufferCopy> = plan
                .from_memory
                .iter()
                .map(|&(start, len)| {
                    let copy = vk::BufferCopy {
                        src_offset: at,
                        dst_offset: plan.at(start),
                        size: len,
                    };
                    at = at.saturating_add(len);
                    copy
                })
                .collect();
            // SAFETY: the upload has the bytes of each piece, which are inside the buffer.
            unsafe { dev.cmd_copy_buffer(cb, upload, buffer, &copies) };
        }
        let mut to_guest = Vec::with_capacity(plan.sources.len());
        for (part, source) in plan.sources.iter().zip(sources) {
            for copy in copies_of(part) {
                // SAFETY: the image is in this layout and the plan has room for its texels.
                unsafe {
                    dev.cmd_copy_image_to_buffer(cb, source.image, source.layout, buffer, &[copy]);
                }
            }
            let conventions = Conventions {
                host_depth_is_24_bits: source.format == vk::Format::D24_UNORM_S8_UINT,
                ..target
            };
            for layer in &part.layers {
                let Some(texels) = &layer.texels else {
                    continue;
                };
                for &piece in &layer.pieces {
                    let at = plan.at(piece.physical);
                    let job = part.bytes.job_to_guest(texels, piece, at, conventions);
                    to_guest.push(job.ok_or(E::RecorderStateViolation("hand_over_job"))?);
                }
            }
        }
        let mut from_guest = Vec::with_capacity(if fill_target {
            plan.target.layers.len()
        } else {
            0
        });
        if fill_target {
            for layer in &plan.target.layers {
                let no_place = E::RecorderStateViolation("hand_over_target_has_no_place");
                let guest_at = layer.guest_at.ok_or(no_place)?;
                if let Some(texels) = &layer.texels {
                    let job = plan.target.bytes.job_from_guest(texels, guest_at, target);
                    from_guest.push(job.ok_or(E::RecorderStateViolation("hand_over_job"))?);
                }
            }
        }
        if !(to_guest.is_empty() && from_guest.is_empty()) {
            // SAFETY: `cb` is recording and the pipeline is live.
            unsafe { dev.cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, self.pipeline) };
            // SAFETY: the set was made for the only set of this layout.
            unsafe {
                dev.cmd_bind_descriptor_sets(
                    cb,
                    vk::PipelineBindPoint::COMPUTE,
                    self.pipe_layout,
                    0,
                    &[self.set],
                    &[],
                );
            }
        }
        let mut last = COPY_WRITE;
        if !to_guest.is_empty() {
            cmd_buffer_step(dev, cb, last, SHADER_READ_WRITE);
            // Each of them writes bytes of its own.
            for job in &to_guest {
                self.dispatch(dev, cb, job);
            }
            last = (last.0 | SHADER_WRITE.0, last.1 | SHADER_WRITE.1);
        }
        if fill_target {
            let gathered: Vec<vk::BufferCopy> = plan
                .gathered()
                .into_iter()
                .map(|(src_offset, dst_offset, size)| vk::BufferCopy {
                    src_offset,
                    dst_offset,
                    size,
                })
                .collect();
            if !gathered.is_empty() {
                cmd_buffer_step(dev, cb, last, COPY_READ_WRITE);
                // SAFETY: the plan puts the pieces after the bytes that they are copied from.
                unsafe { dev.cmd_copy_buffer(cb, buffer, buffer, &gathered) };
                last = (last.0 | COPY_WRITE.0, last.1 | COPY_WRITE.1);
            }
            if !from_guest.is_empty() {
                cmd_buffer_step(dev, cb, last, SHADER_READ_WRITE);
                // Each of them writes the texels of its own layer.
                for job in &from_guest {
                    self.dispatch(dev, cb, job);
                }
                last = (last.0 | SHADER_WRITE.0, last.1 | SHADER_WRITE.1);
            }
        }
        cmd_buffer_step(dev, cb, last, COPY_READ);
        Ok(())
    }

    fn dispatch(&self, dev: &ash::Device, cb: vk::CommandBuffer, job: &Job) {
        let mut bytes = [0_u8; Job::WORDS * 4];
        for (at, word) in bytes.as_chunks_mut::<4>().0.iter_mut().zip(job.constants) {
            *at = word.to_ne_bytes();
        }
        let stages = vk::ShaderStageFlags::COMPUTE;
        // SAFETY: the layout has these many bytes of push constants for compute.
        unsafe { dev.cmd_push_constants(cb, self.pipe_layout, stages, 0, &bytes) };
        // SAFETY: the pipeline and its set are bound, and no pass is open.
        unsafe { dev.cmd_dispatch(cb, job.groups.0, job.groups.1, 1) };
    }
}

/// Where an image has its texels in the buffer, for the copies between the two: for each layer the
/// color, or the depth and then the stencil.
fn copies_of(part: &Part) -> Vec<vk::BufferImageCopy> {
    let key = &part.key;
    let mut copies = Vec::with_capacity(part.layers.len());
    for layer in &part.layers {
        let copy = |offset, row_length, aspect| {
            vk::BufferImageCopy::default()
                .buffer_offset(offset)
                .buffer_row_length(row_length)
                .image_subresource(
                    vk::ImageSubresourceLayers::default()
                        .aspect_mask(aspect)
                        .base_array_layer(layer.index)
                        .layer_count(1),
                )
                .image_extent(vk::Extent3D {
                    width: key.width,
                    height: key.height,
                    depth: 1,
                })
        };
        let Some(texels) = layer.texels else {
            // The guest bytes are the texels only when they are together.
            let at = layer.guest_at.unwrap_or(0);
            copies.push(copy(at, 0, vk::ImageAspectFlags::COLOR));
            continue;
        };
        let (offset, row_length) = (texels.texels, texels.texels_row_len);
        if !key.is_depth_stencil {
            copies.push(copy(offset, row_length, vk::ImageAspectFlags::COLOR));
            continue;
        }
        copies.push(copy(offset, row_length, vk::ImageAspectFlags::DEPTH));
        if part.bytes.has_stencil() {
            copies.push(copy(
                texels.stencil,
                texels.stencil_row_len,
                vk::ImageAspectFlags::STENCIL,
            ));
        }
    }
    copies
}

/// Lets what one step wrote in the buffer be seen by the next one.
fn cmd_buffer_step(
    dev: &ash::Device,
    cb: vk::CommandBuffer,
    (src_stage, src_access): (vk::PipelineStageFlags2, vk::AccessFlags2),
    (dst_stage, dst_access): (vk::PipelineStageFlags2, vk::AccessFlags2),
) {
    let barrier = [vk::MemoryBarrier2::default()
        .src_stage_mask(src_stage)
        .src_access_mask(src_access)
        .dst_stage_mask(dst_stage)
        .dst_access_mask(dst_access)];
    let info = vk::DependencyInfo::default().memory_barriers(&barrier);
    // SAFETY: `dev` enables `synchronization2` and `cb` is recording outside a render pass.
    unsafe { dev.cmd_pipeline_barrier2(cb, &info) };
}

const COPY_WRITE: (vk::PipelineStageFlags2, vk::AccessFlags2) = (
    vk::PipelineStageFlags2::ALL_TRANSFER,
    vk::AccessFlags2::TRANSFER_WRITE,
);
const COPY_READ: (vk::PipelineStageFlags2, vk::AccessFlags2) = (
    vk::PipelineStageFlags2::ALL_TRANSFER,
    vk::AccessFlags2::TRANSFER_READ,
);
const COPY_READ_WRITE: (vk::PipelineStageFlags2, vk::AccessFlags2) = (
    vk::PipelineStageFlags2::ALL_TRANSFER,
    vk::AccessFlags2::from_raw(
        vk::AccessFlags2::TRANSFER_READ.as_raw() | vk::AccessFlags2::TRANSFER_WRITE.as_raw(),
    ),
);
const SHADER_READ_WRITE: (vk::PipelineStageFlags2, vk::AccessFlags2) = (
    vk::PipelineStageFlags2::COMPUTE_SHADER,
    vk::AccessFlags2::from_raw(
        vk::AccessFlags2::SHADER_STORAGE_READ.as_raw()
            | vk::AccessFlags2::SHADER_STORAGE_WRITE.as_raw(),
    ),
);
const SHADER_WRITE: (vk::PipelineStageFlags2, vk::AccessFlags2) = (
    vk::PipelineStageFlags2::COMPUTE_SHADER,
    vk::AccessFlags2::SHADER_STORAGE_WRITE,
);
/// Whoever used the buffer before in the same queue.
const ANY_STEP: (vk::PipelineStageFlags2, vk::AccessFlags2) = (
    vk::PipelineStageFlags2::from_raw(
        vk::PipelineStageFlags2::ALL_TRANSFER.as_raw()
            | vk::PipelineStageFlags2::COMPUTE_SHADER.as_raw(),
    ),
    vk::AccessFlags2::from_raw(
        vk::AccessFlags2::TRANSFER_WRITE.as_raw() | vk::AccessFlags2::SHADER_STORAGE_WRITE.as_raw(),
    ),
);

impl Maxwell3dVkSession {
    /// Decrements reference counts on original drawn images held by deferred leftover
    /// `rest_image_id`, pushing any origins reaching zero references into `dead_origins`.
    pub(super) fn release_deferred_rest(
        &mut self,
        rest_image_id: u64,
        dead_origins: &mut Vec<ResidentSurfaceEntry>,
    ) {
        let Some(slices) = self.deferred_rests.remove(&rest_image_id) else {
            return;
        };
        for (oid, _) in slices {
            let became_dead = if let Some(slot) = self.deferred_origins.get_mut(&oid) {
                slot.refcount = slot.refcount.saturating_sub(1);
                slot.refcount == 0
            } else {
                false
            };
            if became_dead && let Some(slot) = self.deferred_origins.remove(&oid) {
                self.deferred_origin_bytes = self
                    .deferred_origin_bytes
                    .saturating_sub(slot.entry.footprint_bytes);
                dead_origins.push(slot.entry);
            }
        }
    }

    /// Trims a deferred leftover's backing origin slices to `new_owned` (called whenever
    /// `resident_surfaces.trim_owned_rows` shrinks a surface in place), incrementing refcounts on
    /// kept origins BEFORE decrementing the old slice refs so shared origins never hit zero
    /// transiently.
    pub(super) fn trim_deferred_rest(
        &mut self,
        rest_image_id: u64,
        new_owned: &[(u64, u64)],
    ) -> Res<()> {
        let Some(old_slices) = self.deferred_rests.remove(&rest_image_id) else {
            return Ok(());
        };
        let kept_slices = if new_owned.is_empty() {
            Vec::new()
        } else {
            group_origin_ranges(&old_slices, new_owned)
        };
        for (oid, _) in &kept_slices {
            if let Some(slot) = self.deferred_origins.get_mut(oid) {
                slot.refcount = slot.refcount.saturating_add(1);
            }
        }
        let mut dead_origins = Vec::new();
        for (oid, _) in old_slices {
            let became_dead = if let Some(slot) = self.deferred_origins.get_mut(&oid) {
                slot.refcount = slot.refcount.saturating_sub(1);
                slot.refcount == 0
            } else {
                false
            };
            if became_dead && let Some(slot) = self.deferred_origins.remove(&oid) {
                self.deferred_origin_bytes = self
                    .deferred_origin_bytes
                    .saturating_sub(slot.entry.footprint_bytes);
                dead_origins.push(slot.entry);
            }
        }
        if !kept_slices.is_empty() {
            self.deferred_rests.insert(rest_image_id, kept_slices);
            self.deferred_rests_gen = self.deferred_rests_gen.wrapping_add(1);
        } else if let Some(entry) = self.resident_surfaces.find_by_image_id_mut(rest_image_id) {
            entry.deferred_leftover = false;
        }
        if !dead_origins.is_empty() {
            self.retire_resident_surfaces(dead_origins)?;
        }
        Ok(())
    }

    /// Materializes a deferred leftover surface into a real `VkImage` by key.
    pub(super) fn materialize_deferred_leftover(&mut self, key: &ResidentSurfaceKey) -> Res<()> {
        let Some(image_id) = self
            .resident_surfaces
            .get(key)
            .filter(|e| e.deferred_leftover)
            .map(|e| e.image_id)
        else {
            return Ok(());
        };
        self.materialize_deferred_leftover_by_id(image_id)
    }

    /// Materializes a deferred leftover surface (whole or detached partial) into a real `VkImage`
    /// by unpacking its exact physical byte slice from its backing `deferred_origins` via
    /// `surface_bytes.spv`.
    #[expect(
        clippy::too_many_lines,
        reason = "allocates real leftover VkImage, runs clipped unpack from origins, and releases refs"
    )]
    pub(super) fn materialize_deferred_leftover_by_id(&mut self, image_id: u64) -> Res<()> {
        if !self.pending_surface_clears.is_empty() {
            self.flush_all_pending_surface_clears()?;
        }
        let Some((key, base_format, supports_storage, owned_rows)) = self
            .resident_surfaces
            .find_by_image_id(image_id)
            .filter(|e| e.deferred_leftover)
            .map(|e| {
                (
                    e.key.clone(),
                    e.base_format,
                    e.supports_storage,
                    e.owned_rows.clone(),
                )
            })
        else {
            return Ok(());
        };
        let raw_slices = self
            .deferred_rests
            .remove(&image_id)
            .ok_or(E::RecorderStateViolation("deferred_rest_missing"))?;
        let slices = match &owned_rows {
            Some(owned) => group_origin_ranges(&raw_slices, owned),
            None => raw_slices.clone(),
        };
        let (image, memory, views) =
            self.take_color_surface_image(&key, base_format, supports_storage)?;
        if slices.is_empty() {
            if let Some(entry) = self.resident_surfaces.find_by_image_id_mut(image_id) {
                entry.image = image;
                entry.memory = memory;
                entry.last_view = None;
                entry.views = views;
                entry.current_layout = Lay::UNDEFINED;
                entry.deferred_leftover = false;
            }
        } else {
            let mut clipped_keys: Vec<(ResidentSurfaceKey, &[(u64, u64)])> =
                Vec::with_capacity(slices.len());
            for (oid, ranges) in &slices {
                let slot = self
                    .deferred_origins
                    .get(oid)
                    .ok_or(E::RecorderStateViolation("deferred_origin_missing"))?;
                clipped_keys.push((slot.entry.key.clone(), ranges.as_slice()));
            }
            let clipped_refs: Vec<(&ResidentSurfaceKey, &[(u64, u64)])> =
                clipped_keys.iter().map(|(k, r)| (k, *r)).collect();
            let plan = HandOver::plan_clipped(&key, &clipped_refs)
                .map_err(|_| E::RecorderStateViolation("deferred_materialize_plan_failed"))?;
            let mut transient = DrawTransient::empty();
            let cb = self.acquire_batched_command_buffer()?;
            let ctx = self.context.as_ref().ok_or_else(finished_err)?;
            let dev = dev_handles(ctx)?.1.clone();
            self.end_active_render_pass(&dev, cb);
            self.flush_pending_cp_barriers_all(&dev, cb);
            let run = self.bytes_run(plan.buffer_bytes, &mut transient)?;
            let mut src_images = Vec::with_capacity(slices.len());
            for (oid, _) in &slices {
                let slot = self
                    .deferred_origins
                    .get_mut(oid)
                    .ok_or(E::RecorderStateViolation("deferred_origin_missing"))?;
                let to = Lay::TRANSFER_SRC_OPTIMAL;
                let (src_img, aspects) = (slot.entry.image, slot.entry.aspects());
                cmd_resident_surface_barrier(
                    &dev,
                    cb,
                    src_img,
                    aspects,
                    slot.entry.current_layout,
                    to,
                );
                slot.entry.current_layout = to;
                src_images.push(SourceImage {
                    image: src_img,
                    layout: to,
                    format: slot.entry.base_format,
                });
            }
            let record_res = run.record_inner(
                &dev,
                cb,
                &plan,
                None,
                &src_images,
                Conventions {
                    turing_gob_swap: false,
                    host_depth_is_24_bits: false,
                },
                true,
            );
            self.reset_bound_compute_state();
            if let Err(err) = record_res {
                self.pending_transient.merge_from(&mut transient);
                // Put image into a temporary entry so it gets destroyed safely.
                let dummy = ResidentSurfaceEntry {
                    handle: None,
                    key: key.clone(),
                    phys_bounds: (u64::MAX, 0),
                    owned_rows: None,
                    image,
                    memory,
                    base_format,
                    supports_storage,
                    current_layout: Lay::UNDEFINED,
                    last_view: None,
                    views,
                    content: SurfaceContent::default(),
                    image_id: 0,
                    region_write_epoch: None,
                    page_stamps: Arc::from([]),
                    packing_meta: ResidentSurfacePackingMeta::Fermi2d {
                        surface: viberden_gpu_core::maxwell::Fermi2dSurface {
                            address: viberden_types::GpuVAddr::new(0),
                            format: 0xE4,
                            width: key.width,
                            height: key.height,
                            depth: 1,
                            layer: 0,
                            layout: viberden_gpu_core::maxwell::Fermi2dSurfaceLayout::Linear {
                                pitch: key.width.saturating_mul(key.bpp_bytes),
                            },
                        },
                        bpp_bytes: key.bpp_bytes,
                    },
                    footprint_bytes: 0,
                    last_used_seq: 0,
                    origin: SurfaceOrigin::Leftover,
                    deferred_leftover: false,
                };
                let _ = self.retire_resident_surfaces(vec![dummy]);
                return Err(err);
            }
            if let Some(entry) = self.resident_surfaces.find_by_image_id_mut(image_id) {
                entry.image = image;
                entry.memory = memory;
                entry.last_view = None;
                entry.views = views;
                entry.current_layout = Lay::UNDEFINED;
                entry.deferred_leftover = false;
            }
            let copies = copies_of(&plan.target);
            self.fill_hand_over_image_by_id(&dev, cb, run.buffer, image_id, &copies)?;
            self.pending_transient.merge_from(&mut transient);
            self.pending_ops = self.pending_ops.saturating_add(1);
        }

        let mut dead_origins = Vec::new();
        for (oid, _) in raw_slices {
            let became_dead = if let Some(slot) = self.deferred_origins.get_mut(&oid) {
                slot.refcount = slot.refcount.saturating_sub(1);
                slot.refcount == 0
            } else {
                false
            };
            if became_dead && let Some(slot) = self.deferred_origins.remove(&oid) {
                self.deferred_origin_bytes = self
                    .deferred_origin_bytes
                    .saturating_sub(slot.entry.footprint_bytes);
                dead_origins.push(slot.entry);
            }
        }
        if !dead_origins.is_empty() {
            self.retire_resident_surfaces(dead_origins)?;
        }
        Ok(())
    }

    fn evict_excess_deferred_origins(&mut self) -> Res<()> {
        while self.deferred_origins.len() > MAX_DEFERRED_ORIGINS
            || self.deferred_origin_bytes > MAX_DEFERRED_ORIGIN_BYTES
        {
            let Some(oid) = self.deferred_origin_order.pop_front() else {
                break;
            };
            if !self.deferred_origins.contains_key(&oid) {
                continue;
            }
            let rest_ids: Vec<u64> = self
                .deferred_rests
                .iter()
                .filter_map(|(&rest_id, slices)| {
                    slices.iter().any(|(id, _)| *id == oid).then_some(rest_id)
                })
                .collect();
            for rest_id in rest_ids {
                self.materialize_deferred_leftover_by_id(rest_id)?;
            }
            if let Some(slot) = self.deferred_origins.remove(&oid) {
                self.deferred_origin_bytes = self
                    .deferred_origin_bytes
                    .saturating_sub(slot.entry.footprint_bytes);
                self.retire_resident_surfaces(vec![slot.entry])?;
            }
        }
        Ok(())
    }

    /// Trims partially overwritten dirty surfaces in place, retires fully covered dirty sources,
    /// and creates the new `full_overwrite` target without recording any GPU copy/compute work.
    pub(crate) fn resident_trim_and_create_surface(
        &mut self,
        req: &TrimAndCreateSurfaceReq,
    ) -> Res<()> {
        if !self.pending_surface_clears.is_empty() {
            self.flush_all_pending_surface_clears()?;
        }
        let mut retired = Vec::with_capacity(req.removed_source_ids.len());
        for &source_id in &req.removed_source_ids {
            let Some(entry) = self.resident_surfaces.take_out_by_image_id(source_id) else {
                self.retire_resident_surfaces(retired)?;
                return Err(E::RecorderStateViolation("trim_source_is_gone"));
            };
            retired.push(entry);
        }
        if !retired.is_empty() {
            self.retire_resident_surfaces(retired)?;
        }
        for (source_id, new_owned) in &req.trimmed_sources {
            if !self
                .resident_surfaces
                .trim_owned_rows(*source_id, Arc::clone(new_owned))
            {
                return Err(E::RecorderStateViolation("trim_source_is_gone"));
            }
            self.trim_deferred_rest(*source_id, new_owned)?;
        }
        let target = &req.target_key;
        let id = Some(req.image_id);
        let packing = req.packing.clone();
        let handle = match req.format {
            TargetFormat::Color(format) => self.ensure_resident_color_entry_with_id(
                None,
                target,
                format,
                packing,
                true,
                false,
                &[],
                id,
                crate::resident_surfaces::SurfaceOrigin::HandOver,
            )?,
            TargetFormat::Depth(format) => self.ensure_resident_zeta_entry_with_id(
                None,
                target,
                format,
                packing,
                true,
                false,
                &[],
                id,
            )?,
        };
        handle
            .and_then(|h| self.resident_surfaces.note_drawn(h))
            .ok_or(E::RecorderStateViolation("trim_target_is_gone"))?;
        Ok(())
    }

    /// Makes the new surface and those of the rest, with the bytes that the old ones held.
    ///
    /// Leftover (`plan.rest`) surfaces are created lazily without GPU copies or `VkImage`
    /// allocations, referencing their original drawn images in `deferred_origins` until either
    /// overwritten for free (`0 ms` GPU) or materialized on demand if actually read. Same-shape
    /// color aliases (`fill=true, src=1, rest=0`) use direct `vkCmdCopyImage` instead of
    /// round-tripping through `surface_bytes.spv`.
    #[expect(
        clippy::too_many_lines,
        reason = "orchestrates deferred leftover propagation, direct image copy, and clipped target fill"
    )]
    pub(crate) fn resident_hand_over(&mut self, req: &HandOverReq) -> Res<()> {
        if !self.pending_surface_clears.is_empty() {
            self.flush_all_pending_surface_clears()?;
        }
        self.hand_over_seq = self.hand_over_seq.saturating_add(1);
        let mut transient = DrawTransient::empty();
        // Validate any deferred-leftover source expansion up front; if `plan_clipped` rejects
        // (e.g. `too_many_bytes`/`pieces` over huge deferred origins), materialize those sources
        // first and execute the already-validated `&req.plan` directly on real images.
        let mut prebuilt_clipped_plan: Option<(HandOver, Vec<(u64, Vec<(u64, u64)>)>)> = None;
        if !req.skip_target_fill {
            let target_key = &req.plan.target.key;
            let deferred_ids: Vec<u64> = req
                .source_image_ids
                .iter()
                .copied()
                .filter(|&id| {
                    self.resident_surfaces
                        .find_by_image_id(id)
                        .is_some_and(|e| e.deferred_leftover)
                })
                .collect();
            if !deferred_ids.is_empty() {
                let mut preview_origin_ranges: Vec<(u64, Vec<(u64, u64)>)> =
                    Vec::with_capacity(req.source_image_ids.len());
                let mut preview_ok = true;
                for &src_id in &req.source_image_ids {
                    let Some(src) = self.resident_surfaces.find_by_image_id(src_id) else {
                        preview_ok = false;
                        break;
                    };
                    if src.deferred_leftover {
                        let Some(raw_slices) = self.deferred_rests.get(&src_id) else {
                            preview_ok = false;
                            break;
                        };
                        let clipped = match &src.owned_rows {
                            Some(owned) => group_origin_ranges(raw_slices, owned),
                            None => raw_slices.clone(),
                        };
                        preview_origin_ranges.extend(clipped);
                    } else {
                        preview_origin_ranges.push((src_id, src.owned_rows().to_vec()));
                    }
                }
                if preview_ok {
                    let target_rows = target_key.rows();
                    let preview_slices = group_origin_ranges(&preview_origin_ranges, &target_rows);
                    let mut preview_keys: Vec<(ResidentSurfaceKey, &[(u64, u64)])> =
                        Vec::with_capacity(preview_slices.len());
                    for (oid, ranges) in &preview_slices {
                        let key_opt = self
                            .deferred_origins
                            .get(oid)
                            .map(|s| s.entry.key.clone())
                            .or_else(|| {
                                self.resident_surfaces
                                    .find_by_image_id(*oid)
                                    .map(|e| e.key.clone())
                            });
                        let Some(key) = key_opt else {
                            preview_ok = false;
                            break;
                        };
                        preview_keys.push((key, ranges.as_slice()));
                    }
                    if preview_ok {
                        let refs: Vec<(&ResidentSurfaceKey, &[(u64, u64)])> =
                            preview_keys.iter().map(|(k, r)| (k, *r)).collect();
                        if let Ok(plan) = HandOver::plan_clipped(target_key, &refs) {
                            prebuilt_clipped_plan = Some((plan, preview_slices));
                        }
                    }
                }
                if prebuilt_clipped_plan.is_none() {
                    for src_id in deferred_ids {
                        self.materialize_deferred_leftover_by_id(src_id)?;
                    }
                }
            }
        }

        // The table lets go of the old images first, so that making room cannot take one of them.
        let mut sources = Vec::with_capacity(req.source_image_ids.len());
        for &source_id in &req.source_image_ids {
            let Some(entry) = self.resident_surfaces.take_out_by_image_id(source_id) else {
                self.retire_resident_surfaces(sources)?;
                return Err(E::RecorderStateViolation("hand_over_source_is_gone"));
            };
            sources.push(entry);
        }

        // Expand taken sources (real images and already-deferred leftovers) into flat origin slices.
        let mut old_origin_refs: Vec<u64> = Vec::with_capacity(sources.len());
        let mut source_origin_ranges: Vec<(u64, Vec<(u64, u64)>)> =
            Vec::with_capacity(sources.len());
        for src in sources {
            if src.deferred_leftover {
                let raw_slices = self
                    .deferred_rests
                    .remove(&src.image_id)
                    .ok_or(E::RecorderStateViolation("deferred_rest_missing"))?;
                for (oid, _) in &raw_slices {
                    old_origin_refs.push(*oid);
                }
                let clipped_slices = match &src.owned_rows {
                    Some(owned) => group_origin_ranges(&raw_slices, owned),
                    None => raw_slices,
                };
                for (oid, ranges) in clipped_slices {
                    source_origin_ranges.push((oid, ranges));
                }
            } else {
                let oid = src.image_id;
                let rows = src
                    .owned_rows
                    .as_ref()
                    .map_or_else(|| src.key.rows().to_vec(), |r| r.to_vec());
                let bytes = src.footprint_bytes;
                let prev = self.deferred_origins.insert(
                    oid,
                    DeferredOriginSlot {
                        entry: src,
                        refcount: 1,
                    },
                );
                if let Some(old_slot) = prev {
                    self.deferred_origin_bytes = self
                        .deferred_origin_bytes
                        .saturating_sub(old_slot.entry.footprint_bytes);
                    self.retire_resident_surfaces(vec![old_slot.entry])?;
                }
                self.deferred_origin_bytes = self.deferred_origin_bytes.saturating_add(bytes);
                self.deferred_origin_order.push_back(oid);
                old_origin_refs.push(oid);
                source_origin_ranges.push((oid, rows));
            }
        }

        // Allocate the target surface VkImage.
        let mut protected = Vec::with_capacity(req.rest.len().saturating_add(1));
        let target_key = &req.plan.target.key;
        if let Some(existing_id) = self
            .resident_surfaces
            .get(target_key)
            .filter(|e| !e.content.is_drawn())
            .map(|e| e.image_id)
            && let Some(stale) = self.resident_surfaces.take_out_by_image_id(existing_id)
        {
            self.retire_resident_surfaces(vec![stale])?;
        }
        let target_handle = match req.format {
            TargetFormat::Color(format) => self.ensure_resident_color_entry_with_id(
                None,
                target_key,
                format,
                req.packing.clone(),
                false,
                false,
                &protected,
                Some(req.image_id),
                SurfaceOrigin::HandOver,
            )?,
            TargetFormat::Depth(format) => self.ensure_resident_zeta_entry_with_id(
                None,
                target_key,
                format,
                req.packing.clone(),
                false,
                false,
                &protected,
                Some(req.image_id),
            )?,
        };
        protected.extend(target_handle);

        let mut recorded_gpu_work = false;
        if !req.skip_target_fill {
            let target_rows = target_key.rows();
            let target_slices = group_origin_ranges(&source_origin_ranges, &target_rows);
            let target_format = self
                .resident_surfaces
                .get(target_key)
                .ok_or(E::RecorderStateViolation("hand_over_target_is_gone"))?
                .base_format;
            // Fast path: single size-compatible color image covering 100% of `target_rows`.
            let direct_oid = if req.from_memory.is_empty()
                && let &[(oid, ref ranges)] = target_slices.as_slice()
                && ranges.as_slice() == target_rows.as_ref()
                && self
                    .deferred_origins
                    .get(&oid)
                    .is_some_and(|s| can_direct_copy_image(&s.entry, target_key, target_format))
            {
                Some(oid)
            } else {
                None
            };
            if let Some(oid) = direct_oid {
                let cb = self.acquire_batched_command_buffer()?;
                let ctx = self.context.as_ref().ok_or_else(finished_err)?;
                let dev = dev_handles(ctx)?.1.clone();
                self.end_active_render_pass(&dev, cb);
                self.flush_pending_cp_barriers_all(&dev, cb);
                let prof_span = self.begin_operation_profile(cb)?;
                let (src_img, src_aspects, src_old_layout) = {
                    let slot = self
                        .deferred_origins
                        .get_mut(&oid)
                        .ok_or(E::RecorderStateViolation("deferred_origin_missing"))?;
                    let old = slot.entry.current_layout;
                    slot.entry.current_layout = Lay::TRANSFER_SRC_OPTIMAL;
                    (slot.entry.image, slot.entry.aspects(), old)
                };
                cmd_resident_surface_barrier(
                    &dev,
                    cb,
                    src_img,
                    src_aspects,
                    src_old_layout,
                    Lay::TRANSFER_SRC_OPTIMAL,
                );
                let general = self.use_general_resident_layout;
                let (dst_img, dst_aspects, dst_old_layout) = {
                    let entry = self
                        .resident_surfaces
                        .get_mut(target_key)
                        .ok_or(E::RecorderStateViolation("hand_over_target_is_gone"))?;
                    let old = entry.current_layout;
                    entry.current_layout = Lay::TRANSFER_DST_OPTIMAL;
                    (entry.image, entry.aspects(), old)
                };
                cmd_resident_surface_barrier(
                    &dev,
                    cb,
                    dst_img,
                    dst_aspects,
                    dst_old_layout,
                    Lay::TRANSFER_DST_OPTIMAL,
                );
                let layers = target_key.array_layers.max(1);
                let region = vk::ImageCopy::default()
                    .src_subresource(vk::ImageSubresourceLayers {
                        aspect_mask: vk::ImageAspectFlags::COLOR,
                        mip_level: 0,
                        base_array_layer: 0,
                        layer_count: layers,
                    })
                    .dst_subresource(vk::ImageSubresourceLayers {
                        aspect_mask: vk::ImageAspectFlags::COLOR,
                        mip_level: 0,
                        base_array_layer: 0,
                        layer_count: layers,
                    })
                    .extent(vk::Extent3D {
                        width: target_key.width.max(1),
                        height: target_key.height.max(1),
                        depth: 1,
                    });
                // SAFETY: Both color images have identical dimensions, layer count, and
                // uncompressed texel byte size, and are in TRANSFER_SRC/TRANSFER_DST layouts.
                unsafe {
                    dev.cmd_copy_image(
                        cb,
                        src_img,
                        Lay::TRANSFER_SRC_OPTIMAL,
                        dst_img,
                        Lay::TRANSFER_DST_OPTIMAL,
                        std::slice::from_ref(&region),
                    );
                }
                if general {
                    cmd_resident_surface_barrier(
                        &dev,
                        cb,
                        dst_img,
                        dst_aspects,
                        Lay::TRANSFER_DST_OPTIMAL,
                        Lay::GENERAL,
                    );
                    if let Some(entry) = self.resident_surfaces.get_mut(target_key) {
                        entry.current_layout = Lay::GENERAL;
                    }
                }
                if let Some((submit, span)) = prof_span {
                    self.gpu_profiler.end(&dev, cb, span);
                    let label = format!(
                        "HO_COPY target={}x{} bpp={}",
                        target_key.width, target_key.height, target_key.bpp_bytes
                    );
                    self.gpu_profiler.label(submit, span, label);
                }
                recorded_gpu_work = true;
            } else {
                let (use_plan, origin_ids): (&HandOver, Vec<u64>) = match &prebuilt_clipped_plan {
                    Some((plan, slices)) => (plan, slices.iter().map(|(oid, _)| *oid).collect()),
                    None => (&req.plan, req.source_image_ids.clone()),
                };
                let cb = self.acquire_batched_command_buffer()?;
                let ctx = self.context.as_ref().ok_or_else(finished_err)?;
                let dev = dev_handles(ctx)?.1.clone();
                self.end_active_render_pass(&dev, cb);
                self.flush_pending_cp_barriers_all(&dev, cb);
                let prof_span = self.begin_operation_profile(cb)?;
                let ctx = self.context.as_ref().ok_or_else(finished_err)?;
                let from_memory = if req.from_memory.is_empty() {
                    None
                } else {
                    let len = u64::try_from(req.from_memory.len())
                        .map_err(|_| E::RecorderStateViolation("hand_over_upload_size_mismatch"))?;
                    let host = Mpf::HOST_VISIBLE | Mpf::HOST_COHERENT;
                    let usage = vk::BufferUsageFlags::TRANSFER_SRC;
                    let buffer = VkBufferEntry::create(ctx, len, usage, host, false)?;
                    let written = buffer.write_host(ctx, &req.from_memory);
                    let handle = buffer.buffer;
                    transient.owned_buffers.push(buffer);
                    written?;
                    Some(handle)
                };
                let run = self.bytes_run(use_plan.buffer_bytes, &mut transient)?;
                let mut images = Vec::with_capacity(origin_ids.len());
                for oid in origin_ids {
                    let slot = self
                        .deferred_origins
                        .get_mut(&oid)
                        .ok_or(E::RecorderStateViolation("deferred_origin_missing"))?;
                    let to = Lay::TRANSFER_SRC_OPTIMAL;
                    let (image, aspects) = (slot.entry.image, slot.entry.aspects());
                    cmd_resident_surface_barrier(
                        &dev,
                        cb,
                        image,
                        aspects,
                        slot.entry.current_layout,
                        to,
                    );
                    slot.entry.current_layout = to;
                    images.push(SourceImage {
                        image,
                        layout: to,
                        format: slot.entry.base_format,
                    });
                }
                run.record_inner(
                    &dev,
                    cb,
                    use_plan,
                    from_memory,
                    &images,
                    Conventions {
                        turing_gob_swap: req.turing_gob_swap,
                        host_depth_is_24_bits: target_format == vk::Format::D24_UNORM_S8_UINT,
                    },
                    true,
                )?;
                self.reset_bound_compute_state();
                let copies = copies_of(&use_plan.target);
                self.fill_hand_over_image(&dev, cb, run.buffer, target_key, &copies)?;
                if let Some((submit, span)) = prof_span {
                    self.gpu_profiler.end(&dev, cb, span);
                    let named = |part: &Part| {
                        let key = &part.key;
                        let layers = key.array_layers;
                        let format = key.canonical_format;
                        format!("{}x{}x{layers} {format:?}", key.width, key.height)
                    };
                    let from: Vec<String> = use_plan.sources.iter().map(named).collect();
                    let label = format!(
                        "HO bytes={} target={} from={}",
                        use_plan.buffer_bytes,
                        named(&use_plan.target),
                        from.join("+"),
                    );
                    self.gpu_profiler.label(submit, span, label);
                }
                recorded_gpu_work = true;
            }
        }

        // Insert deferred leftovers (zero GPU work, zero VkImage allocation until actually read).
        let mut eager_rest_ids: Vec<u64> = Vec::new();
        for (rest_key, (rest_packing, rest_id)) in req.plan.rest.iter().zip(&req.rest) {
            let rest_rows = rest_key.rows();
            let rest_slices = group_origin_ranges(&source_origin_ranges, &rest_rows);
            let overlap_retired = self.resident_surfaces.remove_clean_overlapping(rest_key);
            if !overlap_retired.is_empty() {
                self.perf
                    .wk_overlap_evicts
                    .fetch_add(overlap_retired.len() as u64, Ordering::Relaxed);
                self.retire_resident_surfaces(overlap_retired)?;
            }
            let supports_storage = self.surface_supports_storage(rest_key.canonical_format)?;
            let entry = ResidentSurfaceEntry {
                handle: None,
                key: rest_key.clone(),
                phys_bounds: (u64::MAX, 0),
                owned_rows: None,
                image: vk::Image::null(),
                memory: None,
                base_format: rest_key.canonical_format,
                supports_storage,
                current_layout: Lay::UNDEFINED,
                last_view: None,
                views: FxHashMap::default(),
                content: SurfaceContent::default(),
                image_id: *rest_id,
                region_write_epoch: None,
                page_stamps: Arc::from([]),
                packing_meta: rest_packing.clone(),
                footprint_bytes: super::surface_bytes(rest_key),
                last_used_seq: 0,
                origin: SurfaceOrigin::Leftover,
                deferred_leftover: true,
            };
            let (new_handle, retired) = self
                .resident_surfaces
                .insert_or_replace_with_handles(entry, &protected);
            if !retired.is_empty() {
                self.retire_resident_surfaces(retired)?;
            }
            protected.extend(new_handle);
            for (oid, _) in &rest_slices {
                if let Some(slot) = self.deferred_origins.get_mut(oid) {
                    slot.refcount = slot.refcount.saturating_add(1);
                }
            }
            self.deferred_rests.insert(*rest_id, rest_slices);
            self.deferred_rests_gen = self.deferred_rests_gen.wrapping_add(1);
            if self.hand_over_created_batch.len() >= 512 {
                self.hand_over_created_batch.clear();
            }
            self.hand_over_created_batch
                .insert(*rest_id, self.resident_batch_flushes);
            if should_stage_ready_rest_copy(
                &self.hand_over_rest_history,
                self.hand_over_seq,
                rest_key,
            )
            .is_some()
            {
                eager_rest_ids.push(*rest_id);
            }
        }

        // Release references held by the taken source surfaces; retire origins no longer referenced.
        let mut dead_origins = Vec::new();
        for oid in old_origin_refs {
            let became_dead = if let Some(slot) = self.deferred_origins.get_mut(&oid) {
                slot.refcount = slot.refcount.saturating_sub(1);
                slot.refcount == 0
            } else {
                false
            };
            if became_dead && let Some(slot) = self.deferred_origins.remove(&oid) {
                self.deferred_origin_bytes = self
                    .deferred_origin_bytes
                    .saturating_sub(slot.entry.footprint_bytes);
                dead_origins.push(slot.entry);
            }
        }
        self.pending_transient.merge_from(&mut transient);
        if !dead_origins.is_empty() {
            self.retire_resident_surfaces(dead_origins)?;
        }

        let made = std::iter::once((&req.plan.target.key, req.image_id))
            .chain(req.plan.rest.iter().zip(req.rest.iter().map(|&(_, id)| id)));
        for (key, _) in made {
            self.resident_surfaces
                .handle_for_key(key)
                .and_then(|handle| self.resident_surfaces.note_drawn(handle))
                .ok_or(E::RecorderStateViolation("hand_over_target_is_gone"))?;
        }

        for rest_id in eager_rest_ids {
            self.materialize_deferred_leftover_by_id(rest_id)?;
        }
        self.evict_excess_deferred_origins()?;

        if recorded_gpu_work {
            let can_defer = self.can_defer_current_op(false, false, vk::DescriptorPool::null());
            self.pending_ops = self.pending_ops.saturating_add(1);
            if !can_defer {
                self.submit_pending_batch_async()?;
            }
        }
        Ok(())
    }

    /// The pass with room for `bytes` in its buffer.
    pub(super) fn bytes_run(&mut self, bytes: u64, transient: &mut DrawTransient) -> Res<BytesRun> {
        let ctx = self.context.as_ref().ok_or_else(finished_err)?;
        let (_, dev) = dev_handles(ctx)?;
        if self.surface_bytes.is_none() {
            self.surface_bytes = Some(SurfaceBytesPass::new(dev)?);
        }
        let pass = self.surface_bytes.as_mut().ok_or_else(finished_err)?;
        let (buffer, set) = pass.buffer_for(ctx, dev, bytes, transient)?;
        Ok(BytesRun {
            buffer,
            set,
            pipe_layout: pass.pipe_layout,
            pipeline: pass.pipeline,
        })
    }

    fn fill_hand_over_image_by_id(
        &mut self,
        dev: &ash::Device,
        cb: vk::CommandBuffer,
        buffer: vk::Buffer,
        image_id: u64,
        copies: &[vk::BufferImageCopy],
    ) -> Res<()> {
        let general = self.use_general_resident_layout;
        let entry = self
            .resident_surfaces
            .find_by_image_id_mut(image_id)
            .ok_or(E::RecorderStateViolation("hand_over_target_is_gone"))?;
        let (image, aspects) = (entry.image, entry.aspects());
        let to = Lay::TRANSFER_DST_OPTIMAL;
        cmd_resident_surface_barrier(dev, cb, image, aspects, entry.current_layout, to);
        entry.current_layout = to;
        for copy in copies {
            // SAFETY: the image is in this layout and the buffer holds the texels of each copy.
            unsafe { dev.cmd_copy_buffer_to_image(cb, buffer, image, to, &[*copy]) };
        }
        if general {
            cmd_resident_surface_barrier(dev, cb, image, aspects, to, Lay::GENERAL);
            entry.current_layout = Lay::GENERAL;
        }
        Ok(())
    }

    fn fill_hand_over_image(
        &mut self,
        dev: &ash::Device,
        cb: vk::CommandBuffer,
        buffer: vk::Buffer,
        key: &ResidentSurfaceKey,
        copies: &[vk::BufferImageCopy],
    ) -> Res<()> {
        let image_id = self
            .resident_surfaces
            .get(key)
            .ok_or(E::RecorderStateViolation("hand_over_target_is_gone"))?
            .image_id;
        self.fill_hand_over_image_by_id(dev, cb, buffer, image_id, copies)
    }
}

#[cfg(test)]
mod ready_rest_tests {
    use super::*;
    use crate::maxwell_3d_state::Maxwell3dSampleCount;
    use crate::resident_surfaces::ResidentSurfaceLayout;

    fn linear_key(phys: u64, width: u32, height: u32) -> ResidentSurfaceKey {
        let pitch_bytes = width.saturating_mul(4);
        let len = u64::from(pitch_bytes).saturating_mul(u64::from(height));
        ResidentSurfaceKey {
            phys_ranges: Arc::from([(phys, len)]),
            width,
            height,
            depth: 1,
            is_3d: false,
            array_layers: 1,
            bpp_bytes: 4,
            layout: ResidentSurfaceLayout::Linear { pitch_bytes },
            sample_count: Maxwell3dSampleCount::S1,
            is_depth_stencil: false,
            canonical_format: vk::Format::R32_UINT,
            zeta_guest_format: None,
        }
    }

    #[test]
    fn ready_rest_history_lease_gates_staging_and_expires() {
        let mut history = FxHashMap::default();
        let key = linear_key(0x50_0000, 64, 8);
        assert_eq!(should_stage_ready_rest_copy(&history, 1, &key), None);
        renew_rest_history(&mut history, 10, 0x50_0000);
        assert_eq!(
            should_stage_ready_rest_copy(&history, 10, &key),
            Some((0x50_0000, 64 * 8 * 4))
        );
        assert_eq!(
            should_stage_ready_rest_copy(&history, 10 + READY_REST_LEASE_HAND_OVERS, &key),
            Some((0x50_0000, 64 * 8 * 4))
        );
        assert_eq!(
            should_stage_ready_rest_copy(&history, 10 + READY_REST_LEASE_HAND_OVERS + 1, &key),
            None
        );
        let mut depth_key = linear_key(0x50_0000, 64, 8);
        depth_key.is_depth_stencil = true;
        assert_eq!(should_stage_ready_rest_copy(&history, 10, &depth_key), None);
    }
}
