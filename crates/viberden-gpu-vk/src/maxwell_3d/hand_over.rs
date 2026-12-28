//! Moves what a game drew from the images that hold it to the one it draws to or samples next, when
//! both are on the same guest memory. [`HandOver`] says which bytes go where.

use std::sync::Arc;
use std::sync::atomic::Ordering;

use ash::vk;
use ash::vk::ImageLayout as Lay;
use ash::vk::MemoryPropertyFlags as Mpf;

use super::barriers::{cmd_resident_surface_barrier, make_readback_host_barrier};
use super::{DrawTransient, Maxwell3dVkSession, Res, finished_err};
use crate::VkBackendError as E;
use crate::astc_gpu::create_compute_pipeline;
use crate::context::VkHeadlessContext;
use crate::context_probe::vk_err;
use crate::maxwell_3d_state::MaxwellDepthFormat;
use crate::resident_surfaces::{
    FxHashMap, ResidentSurfaceEntry, ResidentSurfaceKey, ResidentSurfacePackingMeta,
};
use crate::resources::{VkBufferEntry, dev_handles};
use crate::surface_bytes::{Conventions, HandOver, Job, Part};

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
/// What the GPU profile calls a hand-over that read `sources` images and staged `staged` copies.
fn profile_label(req: &HandOverReq, sources: usize, staged: usize) -> String {
    let plan = &req.plan;
    format!(
        "HO bytes={} target={}x{} fill={} sources={sources} rest={} staged={staged}",
        plan.buffer_bytes,
        plan.target.key.width,
        plan.target.key.height,
        !req.skip_target_fill,
        plan.rest.len(),
    )
}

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
    /// Trims partially overwritten dirty surfaces in place, retires fully covered dirty sources,
    /// and creates the new `full_overwrite` target without recording any GPU copy/compute work.
    pub(crate) fn resident_trim_and_create_surface(
        &mut self,
        req: &TrimAndCreateSurfaceReq,
    ) -> Res<()> {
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
                false,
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
                false,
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
    pub(crate) fn resident_hand_over(&mut self, req: &HandOverReq) -> Res<()> {
        let mut transient = DrawTransient::empty();
        // The table lets go of the old images first, so that making room cannot take one of them.
        let mut sources = Vec::with_capacity(req.source_image_ids.len());
        for &source_id in &req.source_image_ids {
            let Some(entry) = self.resident_surfaces.take_out_by_image_id(source_id) else {
                self.retire_resident_surfaces(sources)?;
                return Err(E::RecorderStateViolation("hand_over_source_is_gone"));
            };
            sources.push(entry);
        }
        let res = self.record_hand_over(req, &mut sources, &mut transient);
        self.pending_transient.merge_from(&mut transient);
        self.retire_resident_surfaces(sources)?;
        let staged_rest = res?;

        let made = std::iter::once((&req.plan.target.key, req.image_id))
            .chain(req.plan.rest.iter().zip(req.rest.iter().map(|&(_, id)| id)));
        for (key, _) in made {
            self.resident_surfaces
                .handle_for_key(key)
                .and_then(|handle| self.resident_surfaces.note_drawn(handle))
                .ok_or(E::RecorderStateViolation("hand_over_target_is_gone"))?;
        }
        for (rest_id, byte_len, staging) in staged_rest {
            if let Some(entry) = self.resident_surfaces.find_by_image_id(rest_id) {
                let copy = ReadyRestCopy {
                    producer_gen: entry.content.producer_gen(),
                    byte_len,
                    staging,
                    fence: None,
                };
                if let Some(old) = self.ready_rest_copies.insert(rest_id, copy) {
                    self.pending_transient.owned_buffers.push(old.staging);
                }
                self.perf.rest_copy_staged.fetch_add(1, Ordering::Relaxed);
            } else {
                self.pending_transient.owned_buffers.push(staging);
            }
        }

        let can_defer = self.can_defer_current_op(false, false, vk::DescriptorPool::null());
        self.pending_ops = self.pending_ops.saturating_add(1);
        if !can_defer {
            self.submit_pending_batch_async()?;
        }
        Ok(())
    }

    fn make_hand_over_images(&mut self, req: &HandOverReq) -> Res<()> {
        let mut protected = Vec::with_capacity(req.rest.len().saturating_add(1));
        let target = &req.plan.target.key;
        let id = Some(req.image_id);
        let packing = req.packing.clone();
        let handle = match req.format {
            TargetFormat::Color(format) => self.ensure_resident_color_entry_with_id(
                None,
                target,
                format,
                packing,
                false,
                false,
                &protected,
                id,
                crate::resident_surfaces::SurfaceOrigin::HandOver,
            )?,
            TargetFormat::Depth(format) => self.ensure_resident_zeta_entry_with_id(
                None, target, format, packing, false, false, &protected, id,
            )?,
        };
        protected.extend(handle);
        for (key, (packing, id)) in req.plan.rest.iter().zip(&req.rest) {
            let handle = self.ensure_resident_color_entry_with_id(
                None,
                key,
                key.canonical_format,
                packing.clone(),
                false,
                false,
                &protected,
                Some(*id),
                crate::resident_surfaces::SurfaceOrigin::Leftover,
            )?;
            protected.extend(handle);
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

    fn record_hand_over(
        &mut self,
        req: &HandOverReq,
        sources: &mut [ResidentSurfaceEntry],
        transient: &mut DrawTransient,
    ) -> Res<Vec<(u64, usize, VkBufferEntry)>> {
        let plan = &req.plan;
        self.hand_over_seq = self.hand_over_seq.saturating_add(1);
        self.make_hand_over_images(req)?;
        if req.skip_target_fill && plan.rest.is_empty() {
            return Ok(Vec::new());
        }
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
        let run = self.bytes_run(plan.buffer_bytes, transient)?;
        let mut images = Vec::with_capacity(sources.len());
        for entry in sources {
            let to = Lay::TRANSFER_SRC_OPTIMAL;
            let (image, aspects) = (entry.image, entry.aspects());
            cmd_resident_surface_barrier(&dev, cb, image, aspects, entry.current_layout, to);
            entry.current_layout = to;
            images.push(SourceImage {
                image,
                layout: to,
                format: entry.base_format,
            });
        }
        let target_format = self
            .resident_surfaces
            .get(&plan.target.key)
            .ok_or(E::RecorderStateViolation("hand_over_target_is_gone"))?
            .base_format;
        run.record_inner(
            &dev,
            cb,
            plan,
            from_memory,
            &images,
            Conventions {
                turing_gob_swap: req.turing_gob_swap,
                host_depth_is_24_bits: target_format == vk::Format::D24_UNORM_S8_UINT,
            },
            !req.skip_target_fill,
        )?;

        let target = (!req.skip_target_fill)
            .then(|| (&plan.target.key, copies_of(&plan.target)))
            .into_iter();
        let rest = plan.rest.iter().map(|key| {
            let start = key.phys_ranges.first().map_or(0, |&(start, _)| start);
            let copy = vk::BufferImageCopy::default()
                .buffer_offset(plan.at(start))
                .image_subresource(
                    vk::ImageSubresourceLayers::default()
                        .aspect_mask(vk::ImageAspectFlags::COLOR)
                        .layer_count(1),
                )
                .image_extent(vk::Extent3D {
                    width: key.width,
                    height: key.height,
                    depth: 1,
                });
            (key, vec![copy])
        });
        for (key, copies) in target.chain(rest) {
            self.fill_hand_over_image(&dev, cb, run.buffer, key, &copies)?;
        }
        let mut staged_rest: Vec<(u64, usize, VkBufferEntry)> = Vec::new();
        for (key, &(_, rest_id)) in plan.rest.iter().zip(&req.rest) {
            if self.hand_over_created_batch.len() >= 512 {
                self.hand_over_created_batch.clear();
            }
            self.hand_over_created_batch
                .insert(rest_id, self.resident_batch_flushes);
            let Some((first_phys, first_len)) =
                should_stage_ready_rest_copy(&self.hand_over_rest_history, self.hand_over_seq, key)
            else {
                continue;
            };
            let Ok(byte_len) = usize::try_from(first_len) else {
                continue;
            };
            let Some(ctx) = self.context.as_ref() else {
                transient
                    .owned_buffers
                    .extend(staged_rest.into_iter().map(|(_, _, b)| b));
                return Err(finished_err());
            };
            let pool_idx = self
                .ready_rest_staging_pool
                .iter()
                .position(|b| b.size_bytes >= first_len);
            let staging = if let Some(idx) = pool_idx {
                self.ready_rest_staging_pool.swap_remove(idx)
            } else {
                match VkBufferEntry::create_readback(
                    ctx,
                    first_len.next_power_of_two().max(4096),
                    vk::BufferUsageFlags::TRANSFER_DST,
                ) {
                    Ok(b) => b,
                    Err(_) => continue,
                }
            };
            let region = vk::BufferCopy {
                src_offset: plan.at(first_phys),
                dst_offset: 0,
                size: first_len,
            };
            // SAFETY: `run.buffer` holds unpacked guest bytes for `first_phys..first_phys+first_len`
            // (synchronized to `COPY_READ` at end of `record_inner`), `staging` is `TRANSFER_DST`
            // with capacity `>= first_len`, and `cb` is recording outside a render pass.
            unsafe {
                dev.cmd_copy_buffer(cb, run.buffer, staging.buffer, &[region]);
            }
            let host_bar = make_readback_host_barrier(staging.buffer, first_len);
            // SAFETY: Makes the preceding `cmd_copy_buffer` transfer write visible to host reads.
            unsafe {
                dev.cmd_pipeline_barrier(
                    cb,
                    vk::PipelineStageFlags::TRANSFER,
                    vk::PipelineStageFlags::HOST,
                    vk::DependencyFlags::empty(),
                    &[],
                    &[host_bar],
                    &[],
                );
            }
            staged_rest.push((rest_id, byte_len, staging));
        }
        if let Some((submit, span)) = prof_span {
            self.gpu_profiler.end(&dev, cb, span);
            let label = profile_label(req, images.len(), staged_rest.len());
            self.gpu_profiler.label(submit, span, label);
        }
        Ok(staged_rest)
    }

    fn fill_hand_over_image(
        &mut self,
        dev: &ash::Device,
        cb: vk::CommandBuffer,
        buffer: vk::Buffer,
        key: &ResidentSurfaceKey,
        copies: &[vk::BufferImageCopy],
    ) -> Res<()> {
        let general = self.use_general_resident_layout;
        let entry = self
            .resident_surfaces
            .get_mut(key)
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
