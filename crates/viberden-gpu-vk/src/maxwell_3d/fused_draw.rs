//! Exact draw path, one submission per draw.

use std::ops::BitOr;
use std::sync::{Arc, Mutex};

use ash::vk;
use ash::vk::{
    BufferUsageFlags as BufUse, ImageLayout as Lay, MemoryPropertyFlags as Mpf,
    PipelineStageFlags as Stg,
};
use viberden_session::ResolutionScale;
use viberden_shader::{DRAW_INSTANCE_OFFSET_PUSH_CONSTANT, ShaderStage};

use super::barriers::make_readback_host_barrier;
use super::descriptors::{
    CbufSlices, GEOMETRY_UPLOAD_ALIGN, Maxwell3dStorageImageInput, PreparedSet0,
    alloc_transient_buffer, bind_bindless_heap, cmd_ssbo_write_barrier_if_needed,
    prepare_descriptors, record_storage_images_readback, record_storage_images_upload,
    upload_transient_vertex_buffers,
};
use super::pipeline::{
    Maxwell3dTessellationStages, Maxwell3dVkPipeline, cmd_set_depth_bias_with_repr,
    cmd_set_depth_bounds, validate_depth_bias_params,
};
use super::requests::{
    DrawKind, FusedDrawOutput, FusedDrawRequest, HeapDrawInput, ResidentDrawRequest,
};
use super::surface_pool::PooledSurfaceImage;
use super::target_io::{
    decode_f32_le_to_u24_le, encode_u24_le_to_f32_le, ensure_staging_buffer,
    validate_depth_upload_bytes,
};
use super::targets::{PooledFeedbackImage, TransientGraphicsStorageImage};
use super::texel_buffers::TexelBufferUse;
use super::vertex::{
    Maxwell3dIndexType, Maxwell3dVertexInputRate, find_vertex_buffer_bytes,
    slice_indexed_draw_buffer, stream_max_attr_end, validate_indexed_vertex_bounds_with_restart,
    validate_vertex_bounds,
};
use super::viewport::{effective_vk_viewport_for_depth_clamp, resolve_draw_viewport_and_scissor};
use super::xfb::{XfbCapture, cmd_begin_xfb, cmd_end_xfb, cmd_xfb_host_barrier, prepare_xfb};
use super::zpass_counter::{LoneDrawQuery, record_counted};
use super::{
    COLOR_LAYERS, Maxwell3dDrawDesc, Maxwell3dResourceReadbacks, Maxwell3dSharedSsboGroup,
    Maxwell3dVkSession, Res, finished_err,
};
use crate::bindless_heap::HEAP_BIND_STAGE;
use crate::cmd_ops::cmd_image_barrier;
use crate::maxwell_3d_state::{
    BlendState, BoundTexFastHit, DEPTH_LAYERS, DepthBiasMode, ImageBarriers,
    Maxwell3dMipCopyRegion, Maxwell3dTextureUpload, MaxwellDepthFormat, ResidentImageViewKey,
    ResidentTextureImage, ResidentTextureKey, STENCIL_LAYERS, cmd_depth_barrier,
    cmd_depth_barrier_to_attachment, depth_attachment_ops, tex_target_to_vk_types,
};
use crate::resident_surfaces::{FxHashSet, ResidentSurfaceEntry};
use crate::resources::{VkBufferEntry, dev_handles};
use crate::{VkBackendError as E, VkHeadlessContext};

/// Retired Vulkan objects whose GPU timeline has completed, offloaded to `viberden-vk-drop` so
/// `vkDestroyImage` / `vkDestroyBuffer` / WDDM VA unmaps never stall `viberden-vk-maxwell3d`.
pub(crate) struct DeferredVkDestroyBatch {
    dev: Arc<ash::Device>,
    memory_pool: Arc<Mutex<crate::resources::VkMemoryPool>>,
    extra_desc_pools: Vec<vk::DescriptorPool>,
    retired_samplers: Vec<vk::Sampler>,
    buffer_views: Vec<vk::BufferView>,
    retired_textures: Vec<ResidentTextureImage>,
    pending_textures: Vec<(ResidentTextureKey, ResidentTextureImage)>,
    transient_textures: Vec<ResidentTextureImage>,
    pooled_feedback_images: Vec<PooledFeedbackImage>,
    dropped_images: Vec<PooledSurfaceImage>,
    retired_surfaces: Vec<ResidentSurfaceEntry>,
    feedback_images: Vec<(vk::Image, vk::DeviceMemory, vk::ImageView)>,
    tex_stagings: Vec<VkBufferEntry>,
    ssbos: Vec<(u32, bool, usize, VkBufferEntry)>,
    compute_ssbo_bufs: Vec<VkBufferEntry>,
    compute_ubo_bufs: Vec<VkBufferEntry>,
    pooled_depth_to_r32_bufs: Vec<VkBufferEntry>,
    owned_buffers: Vec<VkBufferEntry>,
}

impl DeferredVkDestroyBatch {
    pub(crate) fn destroy(self) {
        let dev = self.dev.as_ref();
        let pool = self.memory_pool.as_ref();
        for desc_pool in self.extra_desc_pools {
            if desc_pool != vk::DescriptorPool::null() {
                // SAFETY: Caller ensures GPU work referencing `desc_pool` has completed.
                unsafe { dev.destroy_descriptor_pool(desc_pool, None) };
            }
        }
        for sampler in self.retired_samplers {
            if sampler != vk::Sampler::null() {
                // SAFETY: Caller ensures GPU work referencing `sampler` has completed.
                unsafe { dev.destroy_sampler(sampler, None) };
            }
        }
        for view in self.buffer_views {
            // SAFETY: Caller ensures GPU work referencing `view` has completed.
            unsafe { dev.destroy_buffer_view(view, None) };
        }
        for tex in self.retired_textures {
            tex.destroy_raw(dev, pool);
        }
        for (_, tex) in self.pending_textures {
            tex.destroy_raw(dev, pool);
        }
        for tex in self.transient_textures {
            tex.destroy_raw(dev, pool);
        }
        for fb in self.pooled_feedback_images {
            fb.destroy_raw(dev, pool);
        }
        for image in self.dropped_images {
            image.destroy_raw(dev, pool);
        }
        for surf in self.retired_surfaces {
            surf.destroy_raw(dev, pool);
        }
        for (img, mem, view) in self.feedback_images {
            if view != vk::ImageView::null() {
                // SAFETY: GPU work referencing `view` has completed.
                unsafe { dev.destroy_image_view(view, None) };
            }
            if img != vk::Image::null() {
                // SAFETY: GPU work referencing `img` has completed.
                unsafe { dev.destroy_image(img, None) };
            }
            if mem != vk::DeviceMemory::null() {
                // SAFETY: `mem` is no longer bound to any live image.
                unsafe { dev.free_memory(mem, None) };
            }
        }
        for staging in self.tex_stagings {
            staging.destroy_raw(dev, pool);
        }
        for (_, _, _, ssbo) in self.ssbos {
            ssbo.destroy_raw(dev, pool);
        }
        for buf in self.compute_ssbo_bufs {
            buf.destroy_raw(dev, pool);
        }
        for buf in self.compute_ubo_bufs {
            buf.destroy_raw(dev, pool);
        }
        for buf in self.pooled_depth_to_r32_bufs {
            buf.destroy_raw(dev, pool);
        }
        for buf in self.owned_buffers {
            buf.destroy_raw(dev, pool);
        }
    }
}

pub(super) struct DrawTransient {
    pub(super) vbs: Vec<(u32, vk::Buffer, u64, u64)>,
    pub(super) ib: Option<(vk::Buffer, u64)>,
    pub(super) xfb: Option<XfbCapture>,
    pub(super) owned_buffers: Vec<VkBufferEntry>,
    pub(super) pooled_depth_to_r32_bufs: Vec<VkBufferEntry>,
    pub(super) compute_ubo_bufs: Vec<VkBufferEntry>,
    pub(super) compute_ssbo_bufs: Vec<VkBufferEntry>,
    pub(super) compute_transient_images: Vec<crate::kepler_compute_sink::TransientImage>,
    pub(super) compute_texel_buffers: Vec<crate::kepler_compute_sink::TransientTexelBuffer>,
    /// Views of the texels of buffers that live on.
    pub(super) buffer_views: Vec<vk::BufferView>,
    pub(super) ssbos: Vec<(u32, bool, usize, VkBufferEntry)>,
    pub(super) storage_images: Vec<TransientGraphicsStorageImage>,
    pub(super) tex_stagings: Vec<VkBufferEntry>,
    pub(super) retired_textures: Vec<ResidentTextureImage>,
    pub(super) pending_textures: Vec<(ResidentTextureKey, ResidentTextureImage)>,
    pub(super) transient_textures: Vec<ResidentTextureImage>,
    pub(super) feedback_images: Vec<(vk::Image, vk::DeviceMemory, vk::ImageView)>,
    pub(super) pooled_feedback_images: Vec<PooledFeedbackImage>,
    pub(super) retired_surfaces: Vec<ResidentSurfaceEntry>,
    /// Images that the pool has no room for.
    pub(super) dropped_images: Vec<PooledSurfaceImage>,
    pub(super) retained_pipelines: Vec<Arc<Maxwell3dVkPipeline>>,
    pub(super) retired_samplers: Vec<vk::Sampler>,
    pub(super) desc_pool: vk::DescriptorPool,
    pub(super) extra_desc_pools: Vec<vk::DescriptorPool>,
    /// Query that counts the samples of a draw submitted alone.
    pub(super) zpass_query: Option<LoneDrawQuery>,
}

impl DrawTransient {
    pub(super) const fn empty() -> Self {
        Self {
            vbs: Vec::new(),
            ib: None,
            xfb: None,
            owned_buffers: Vec::new(),
            pooled_depth_to_r32_bufs: Vec::new(),
            compute_ubo_bufs: Vec::new(),
            compute_ssbo_bufs: Vec::new(),
            compute_transient_images: Vec::new(),
            compute_texel_buffers: Vec::new(),
            buffer_views: Vec::new(),
            ssbos: Vec::new(),
            storage_images: Vec::new(),
            tex_stagings: Vec::new(),
            retired_textures: Vec::new(),
            pending_textures: Vec::new(),
            transient_textures: Vec::new(),
            feedback_images: Vec::new(),
            pooled_feedback_images: Vec::new(),
            retired_surfaces: Vec::new(),
            dropped_images: Vec::new(),
            retained_pipelines: Vec::new(),
            retired_samplers: Vec::new(),
            desc_pool: vk::DescriptorPool::null(),
            extra_desc_pools: Vec::new(),
            zpass_query: None,
        }
    }

    pub(super) fn merge_from(&mut self, other: &mut Self) {
        other.ib = None;
        // Fast path for the 97%+ of steady-state resident draws that produce zero per-draw
        // transient resources: one branchless OR across lengths replaces 21 `Vec::append` calls.
        let any_vec = other.vbs.len()
            | other.owned_buffers.len()
            | other.pooled_depth_to_r32_bufs.len()
            | other.compute_ubo_bufs.len()
            | other.compute_ssbo_bufs.len()
            | other.compute_transient_images.len()
            | other.compute_texel_buffers.len()
            | other.buffer_views.len()
            | other.ssbos.len()
            | other.storage_images.len()
            | other.tex_stagings.len()
            | other.retired_textures.len()
            | other.pending_textures.len()
            | other.transient_textures.len()
            | other.feedback_images.len()
            | other.pooled_feedback_images.len()
            | other.retired_surfaces.len()
            | other.dropped_images.len()
            | other.retained_pipelines.len()
            | other.retired_samplers.len()
            | other.extra_desc_pools.len();
        if any_vec == 0 && other.desc_pool == vk::DescriptorPool::null() && other.xfb.is_none() {
            return;
        }
        self.vbs.append(&mut other.vbs);
        self.owned_buffers.append(&mut other.owned_buffers);
        self.pooled_depth_to_r32_bufs
            .append(&mut other.pooled_depth_to_r32_bufs);
        self.compute_ubo_bufs.append(&mut other.compute_ubo_bufs);
        self.compute_ssbo_bufs.append(&mut other.compute_ssbo_bufs);
        self.compute_transient_images
            .append(&mut other.compute_transient_images);
        self.compute_texel_buffers
            .append(&mut other.compute_texel_buffers);
        self.buffer_views.append(&mut other.buffer_views);
        self.ssbos.append(&mut other.ssbos);
        self.storage_images.append(&mut other.storage_images);
        self.tex_stagings.append(&mut other.tex_stagings);
        self.retired_textures.append(&mut other.retired_textures);
        self.pending_textures.append(&mut other.pending_textures);
        self.transient_textures
            .append(&mut other.transient_textures);
        self.feedback_images.append(&mut other.feedback_images);
        self.pooled_feedback_images
            .append(&mut other.pooled_feedback_images);
        self.retired_surfaces.append(&mut other.retired_surfaces);
        self.dropped_images.append(&mut other.dropped_images);
        self.retained_pipelines
            .append(&mut other.retained_pipelines);
        self.retired_samplers.append(&mut other.retired_samplers);
        self.extra_desc_pools.append(&mut other.extra_desc_pools);
        if other.desc_pool != vk::DescriptorPool::null() {
            self.extra_desc_pools.push(other.desc_pool);
            other.desc_pool = vk::DescriptorPool::null();
        }
        if other.xfb.is_some() {
            self.xfb = other.xfb.take();
        }
    }

    #[inline]
    pub(super) fn has_offloadable_vk_destroys(&self) -> bool {
        let count = self.extra_desc_pools.len()
            | self.retired_samplers.len()
            | self.buffer_views.len()
            | self.retired_textures.len()
            | self.pending_textures.len()
            | self.transient_textures.len()
            | self.pooled_feedback_images.len()
            | self.dropped_images.len()
            | self.retired_surfaces.len()
            | self.feedback_images.len()
            | self.tex_stagings.len()
            | self.ssbos.len()
            | self.compute_ssbo_bufs.len()
            | self.compute_ubo_bufs.len()
            | self.pooled_depth_to_r32_bufs.len()
            | self.owned_buffers.len();
        count != 0 || self.desc_pool != vk::DescriptorPool::null()
    }

    pub(super) fn take_offloadable_vk_destroys(
        &mut self,
        ctx: &VkHeadlessContext,
    ) -> Option<Box<DeferredVkDestroyBatch>> {
        if !self.has_offloadable_vk_destroys() {
            return None;
        }
        let Ok((h, _)) = dev_handles(ctx) else {
            return None;
        };
        let dev = Arc::clone(h.device().ok()?);
        let memory_pool = Arc::clone(&h.memory_pool);
        let mut extra_desc_pools = std::mem::take(&mut self.extra_desc_pools);
        if self.desc_pool != vk::DescriptorPool::null() {
            extra_desc_pools.push(self.desc_pool);
            self.desc_pool = vk::DescriptorPool::null();
        }
        Some(Box::new(DeferredVkDestroyBatch {
            dev,
            memory_pool,
            extra_desc_pools,
            retired_samplers: std::mem::take(&mut self.retired_samplers),
            buffer_views: std::mem::take(&mut self.buffer_views),
            retired_textures: std::mem::take(&mut self.retired_textures),
            pending_textures: std::mem::take(&mut self.pending_textures),
            transient_textures: std::mem::take(&mut self.transient_textures),
            pooled_feedback_images: std::mem::take(&mut self.pooled_feedback_images),
            dropped_images: std::mem::take(&mut self.dropped_images),
            retired_surfaces: std::mem::take(&mut self.retired_surfaces),
            feedback_images: std::mem::take(&mut self.feedback_images),
            tex_stagings: std::mem::take(&mut self.tex_stagings),
            ssbos: std::mem::take(&mut self.ssbos),
            compute_ssbo_bufs: std::mem::take(&mut self.compute_ssbo_bufs),
            compute_ubo_bufs: std::mem::take(&mut self.compute_ubo_bufs),
            pooled_depth_to_r32_bufs: std::mem::take(&mut self.pooled_depth_to_r32_bufs),
            owned_buffers: std::mem::take(&mut self.owned_buffers),
        }))
    }

    pub(super) fn destroy_contents(&mut self, ctx: &VkHeadlessContext) {
        self.vbs.clear();
        self.ib = None;
        self.retained_pipelines.clear();
        if let Ok((_, dev)) = dev_handles(ctx) {
            if self.desc_pool != vk::DescriptorPool::null() {
                // SAFETY: Caller ensures GPU work referencing descriptor sets in `self.desc_pool` has completed.
                unsafe { dev.destroy_descriptor_pool(self.desc_pool, None) };
                self.desc_pool = vk::DescriptorPool::null();
            }
            for pool in self.extra_desc_pools.drain(..) {
                if pool != vk::DescriptorPool::null() {
                    // SAFETY: Caller ensures GPU work referencing descriptor sets in `pool` has completed.
                    unsafe { dev.destroy_descriptor_pool(pool, None) };
                }
            }
            for sampler in self.retired_samplers.drain(..) {
                if sampler != vk::Sampler::null() {
                    // SAFETY: Caller ensures GPU work referencing `sampler` has completed.
                    unsafe { dev.destroy_sampler(sampler, None) };
                }
            }
            for view in self.buffer_views.drain(..) {
                // SAFETY: Caller ensures GPU work referencing `view` has completed.
                unsafe { dev.destroy_buffer_view(view, None) };
            }
            for tex in self.retired_textures.drain(..) {
                tex.destroy(ctx);
            }
            for (_, tex) in self.pending_textures.drain(..) {
                tex.destroy(ctx);
            }
            for tex in self.transient_textures.drain(..) {
                tex.destroy(ctx);
            }
            for fb in self.pooled_feedback_images.drain(..) {
                fb.destroy(ctx);
            }
            for image in self.dropped_images.drain(..) {
                image.destroy(ctx);
            }
            for surf in self.retired_surfaces.drain(..) {
                surf.destroy(ctx);
            }
            for (img, mem, view) in self.feedback_images.drain(..) {
                if view != vk::ImageView::null() {
                    // SAFETY: GPU work referencing `view` has completed.
                    unsafe { dev.destroy_image_view(view, None) };
                }
                if img != vk::Image::null() {
                    // SAFETY: GPU work referencing `img` has completed.
                    unsafe { dev.destroy_image(img, None) };
                }
                if mem != vk::DeviceMemory::null() {
                    // SAFETY: `mem` is no longer bound to any live image.
                    unsafe { dev.free_memory(mem, None) };
                }
            }
        } else {
            self.desc_pool = vk::DescriptorPool::null();
            self.extra_desc_pools.clear();
            self.retired_samplers.clear();
            self.buffer_views.clear();
            self.retired_textures.clear();
            self.pending_textures.clear();
            self.transient_textures.clear();
            self.pooled_feedback_images.clear();
            self.retired_surfaces.clear();
            self.dropped_images.clear();
            self.feedback_images.clear();
        }
        for staging in self.tex_stagings.drain(..) {
            staging.destroy(ctx);
        }
        for si in self.storage_images.drain(..) {
            si.destroy(ctx);
        }
        for (_, _, _, ssbo) in self.ssbos.drain(..) {
            ssbo.destroy(ctx);
        }
        for img in self.compute_transient_images.drain(..) {
            img.destroy(ctx);
        }
        for tb in self.compute_texel_buffers.drain(..) {
            tb.destroy(ctx);
        }
        for buf in self.compute_ssbo_bufs.drain(..) {
            buf.destroy(ctx);
        }
        for buf in self.compute_ubo_bufs.drain(..) {
            buf.destroy(ctx);
        }
        for buf in self.pooled_depth_to_r32_bufs.drain(..) {
            buf.destroy(ctx);
        }
        if let Some(xfb) = self.xfb.take() {
            xfb.destroy(ctx);
        }
        for buf in self.owned_buffers.drain(..) {
            buf.destroy(ctx);
        }
    }

    pub(super) fn destroy(mut self, ctx: &VkHeadlessContext) {
        self.destroy_contents(ctx);
    }
}

/// Checks the workgroups of a mesh draw against what one draw may start on the device. Workgroups
/// find their primitives by their number, so a draw cannot be split.
pub(super) fn check_mesh_groups(
    pipe: &Maxwell3dVkPipeline,
    kind: DrawKind<'_>,
    max_groups: u32,
) -> Res<()> {
    let too_many = matches!(
        kind,
        DrawKind::Arrays {
            vertex_count,
            indirect_slot: None,
            ..
        } if vertex_count > max_groups
    );
    if pipe.is_mesh && too_many {
        return Err(E::UnsupportedDeviceFeature(
            "maxwell3d_mesh_draw_exceeds_device_groups",
        ));
    }
    Ok(())
}

fn record_draw_invocation(
    dev: &ash::Device,
    cb: vk::CommandBuffer,
    pipe: &Maxwell3dVkPipeline,
    kind: DrawKind<'_>,
    transient: &DrawTransient,
    mesh_dev: Option<&ash::ext::mesh_shader::Device>,
) -> Res<()> {
    record_counted(dev, cb, transient.zpass_query, || {
        record_draw_invocation_cached(dev, cb, pipe, kind, transient, None, None, mesh_dev, None)
    })
}

/// Bytes of `VkDrawMeshTasksIndirectCommandEXT`.
pub(super) const MESH_DRAW_BYTES: usize = 12;

/// Runs a mesh draw whose `count` the card finds at 0 or not. `arguments` and `count` are a buffer
/// that can hold indirect commands, and where in it.
///
/// `VK_EXT_conditional_rendering` says the same, but AMD's driver runs the task program on another
/// queue than the rest of the draw, and a draw that a condition leaves out can hang the next one
/// (Radeon RX 9070 XT, 26.11.2).
pub(super) fn record_mesh_draw_if(
    mesh_dev: &ash::ext::mesh_shader::Device,
    cb: vk::CommandBuffer,
    arguments: (vk::Buffer, u64),
    count: (vk::Buffer, u64),
) {
    // SAFETY: `drawIndirectCount` is enabled, `arguments` holds one command, `count` a word that a
    // barrier made visible to `DRAW_INDIRECT`, and pipeline and descriptors are bound.
    unsafe {
        mesh_dev.cmd_draw_mesh_tasks_indirect_count(
            cb,
            arguments.0,
            arguments.1,
            count.0,
            count.1,
            1,
            MESH_DRAW_BYTES as u32,
        );
    }
}

#[expect(
    clippy::too_many_arguments,
    reason = "draws direct, indexed, mesh, or SL-5 indirect from bound pipeline state"
)]
pub(super) fn record_draw_invocation_cached(
    dev: &ash::Device,
    cb: vk::CommandBuffer,
    pipe: &Maxwell3dVkPipeline,
    kind: DrawKind<'_>,
    transient: &DrawTransient,
    bound_ib: Option<&mut Option<(vk::Buffer, u64, vk::IndexType)>>,
    bound_instance_id_offset: Option<&mut Option<(vk::PipelineLayout, u32)>>,
    mesh_dev: Option<&ash::ext::mesh_shader::Device>,
    list_slots: Option<&super::list_slots::ListSlotBuffer>,
) -> Res<()> {
    if pipe.is_mesh {
        let mesh_dev = mesh_dev.ok_or(E::UnsupportedDeviceFeature("VK_EXT_mesh_shader"))?;
        let DrawKind::Arrays {
            vertex_count,
            indirect_slot,
            ..
        } = kind
        else {
            return Err(E::RecorderStateViolation("mesh_draw_with_index_buffer"));
        };
        if let Some(slot) = indirect_slot {
            if let Some((gx, gy, gz)) = list_slots.and_then(|ls| ls.inline_mesh_draw_args(slot)) {
                if gx > 0 && gy > 0 && gz > 0 {
                    // SAFETY: `VK_EXT_mesh_shader` is enabled and pipeline/descriptors are bound.
                    unsafe { mesh_dev.cmd_draw_mesh_tasks(cb, gx, gy, gz) };
                }
                return Ok(());
            }
            let (buf, off) = list_slots
                .and_then(|ls| ls.mesh_draw_arguments(slot))
                .ok_or(E::RecorderStateViolation("missing_list_slot_buffer"))?;
            // SAFETY: `VK_EXT_mesh_shader` is enabled, `buf` holds valid
            // `VkDrawMeshTasksIndirectCommandEXT` at `off`, and pipeline/descriptors are bound.
            unsafe { mesh_dev.cmd_draw_mesh_tasks_indirect(cb, buf, off, 1, 12) };
            return Ok(());
        }
        // SAFETY: `VK_EXT_mesh_shader` is enabled, the mesh pipeline, viewport, scissor and
        // descriptors are bound inside rendering, and `check_mesh_groups` accepted the group count.
        unsafe { mesh_dev.cmd_draw_mesh_tasks(cb, vertex_count, 1, 1) };
        return Ok(());
    }
    if pipe.reads_instance_id {
        let (DrawKind::Arrays {
            instance_id_offset, ..
        }
        | DrawKind::Indexed {
            instance_id_offset, ..
        }) = kind;
        let want = (pipe.pipeline_layout, instance_id_offset);
        let need_push = match bound_instance_id_offset {
            Some(slot) if *slot == Some(want) => false,
            Some(slot) => {
                *slot = Some(want);
                true
            }
            None => true,
        };
        if need_push {
            // SAFETY: `cb` is recording and `pipe.pipeline_layout` declares this vertex-stage range.
            unsafe {
                dev.cmd_push_constants(
                    cb,
                    pipe.pipeline_layout,
                    vk::ShaderStageFlags::VERTEX,
                    DRAW_INSTANCE_OFFSET_PUSH_CONSTANT.offset,
                    &instance_id_offset.to_ne_bytes(),
                );
            }
        }
    }
    match kind {
        DrawKind::Arrays {
            vertex_count,
            instance_count,
            first_vertex,
            first_instance,
            indirect_slot,
            ..
        } => {
            if let Some(slot) = indirect_slot {
                if let Some((vc, ic, fv, fi)) = list_slots.and_then(|ls| ls.inline_draw_args(slot))
                {
                    if vc > 0 && ic > 0 {
                        // SAFETY: Pipeline, viewport, scissor, descriptors, and VB are bound.
                        unsafe { dev.cmd_draw(cb, vc, ic, fv, fi) };
                    }
                } else {
                    let (buf, off) = list_slots
                        .and_then(|ls| ls.draw_arguments(slot))
                        .ok_or(E::RecorderStateViolation("missing_list_slot_buffer"))?;
                    // SAFETY: `buf` holds a valid `VkDrawIndirectCommand` at `off` synchronized by
                    // `barrier_after_write`, and pipeline/viewport/scissor/descriptors/VB are bound.
                    unsafe { dev.cmd_draw_indirect(cb, buf, off, 1, 16) };
                }
            } else {
                // SAFETY: Pipeline, viewport, scissor, descriptors, and VB are bound inside rendering.
                unsafe {
                    dev.cmd_draw(
                        cb,
                        vertex_count,
                        instance_count,
                        first_vertex,
                        first_instance,
                    );
                }
            }
        }
        DrawKind::Indexed {
            index_type,
            index_count,
            instance_count,
            vertex_offset,
            first_instance,
            indirect_slot,
            ..
        } => {
            let (ib_buf, ib_offset) = transient
                .ib
                .ok_or(E::RecorderStateViolation("missing_index_buffer"))?;
            let vk_idx_ty = index_type.to_vk();
            let idx_stride: u64 = match index_type {
                Maxwell3dIndexType::U16 => 2,
                Maxwell3dIndexType::U32 => 4,
            };
            let inline_indirect = indirect_slot
                .and_then(|slot| list_slots.and_then(|ls| ls.inline_indexed_draw_args(slot)));
            let is_gpu_indirect = indirect_slot.is_some() && inline_indirect.is_none();
            let (bind_off, base_first_index) = if !is_gpu_indirect && (ib_offset % idx_stride) == 0
            {
                let base_u64 = ib_offset / idx_stride;
                let extra_cnt = match inline_indirect {
                    Some((ic, _, fi, ..)) => u64::from(fi).saturating_add(u64::from(ic)),
                    None => u64::from(index_count),
                };
                if let Ok(base_u32) = u32::try_from(base_u64)
                    && base_u64.checked_add(extra_cnt).is_some_and(|e| e <= u64::from(u32::MAX))
                {
                    (0_u64, base_u32)
                } else {
                    (ib_offset, 0_u32)
                }
            } else {
                (ib_offset, 0_u32)
            };
            let want_ib = (ib_buf, bind_off, vk_idx_ty);
            let need_bind = match bound_ib {
                Some(slot) => {
                    if *slot == Some(want_ib) {
                        false
                    } else {
                        *slot = Some(want_ib);
                        true
                    }
                }
                None => true,
            };
            if need_bind {
                // SAFETY: `ib_buf` belongs to `dev` and covers the validated index range starting at
                // `bind_off + base_first_index * idx_stride == ib_offset`.
                unsafe { dev.cmd_bind_index_buffer(cb, ib_buf, bind_off, vk_idx_ty) };
            }
            if let Some(slot) = indirect_slot {
                if let Some((ic, inst_c, first_i, vtx_off, first_inst)) = inline_indirect {
                    if ic > 0 && inst_c > 0 {
                        // SAFETY: Pipeline, viewport, scissor, descriptors, VB, and IB are bound.
                        unsafe {
                            dev.cmd_draw_indexed(
                                cb,
                                ic,
                                inst_c,
                                base_first_index.wrapping_add(first_i),
                                vtx_off,
                                first_inst,
                            );
                        }
                    }
                } else {
                    let (arg_buf, arg_off) = list_slots
                        .and_then(|ls| ls.indexed_draw_arguments(slot))
                        .ok_or(E::RecorderStateViolation("missing_list_slot_buffer"))?;
                    // SAFETY: `arg_buf` holds a valid 20-byte `VkDrawIndexedIndirectCommand` at
                    // `arg_off` synchronized by `barrier_after_write`, and pipeline/VB/IB are bound.
                    unsafe { dev.cmd_draw_indexed_indirect(cb, arg_buf, arg_off, 1, 20) };
                }
            } else {
                // SAFETY: Pipeline, viewport, scissor, descriptors, VB, and IB are bound inside rendering.
                unsafe {
                    dev.cmd_draw_indexed(
                        cb,
                        index_count,
                        instance_count,
                        base_first_index,
                        vertex_offset,
                        first_instance,
                    );
                }
            }
        }
    }
    Ok(())
}

pub(super) struct FusedRtUpload {
    attachment_index: usize,
    image: vk::Image,
    old_layout: Lay,
    width: u32,
    height: u32,
}

pub(super) struct FusedDsUpload {
    depth_uploaded: bool,
    stencil_uploaded: bool,
    image: vk::Image,
    old_layout: Lay,
    width: u32,
    height: u32,
}

pub(super) struct FusedTexUpload {
    pub(super) image: vk::Image,
    pub(super) staging: Option<(vk::Buffer, u64)>,
    pub(super) aspect: vk::ImageAspectFlags,
    pub(super) mip_levels: u32,
    pub(super) array_layers: u32,
    pub(super) mip_regions: Arc<[Maxwell3dMipCopyRegion]>,
    pub(super) astc_gpu_block_dims: Option<(u32, u32)>,
}

pub(super) struct FusedReadbackPlan {
    color_targets: Vec<(usize, u64, usize)>,
    depth_rb: Option<(u64, usize)>,
    stencil_rb: Option<(u64, usize)>,
}

impl Maxwell3dVkSession {
    /// Executes a non-indexed Maxwell 3D draw (`vkCmdDraw`) into the offscreen color target.
    pub fn draw_arrays(
        &mut self,
        desc: &Maxwell3dDrawDesc<'_>,
        vertex_count: u32,
        first_vertex: u32,
    ) -> Res<()> {
        self.draw_arrays_instanced(desc, vertex_count, 1, first_vertex, 0)
    }

    /// Executes an instanced non-indexed Maxwell 3D draw (`vkCmdDraw`) into the offscreen color target.
    pub fn draw_arrays_instanced(
        &mut self,
        desc: &Maxwell3dDrawDesc<'_>,
        vertex_count: u32,
        instance_count: u32,
        first_vertex: u32,
        first_instance: u32,
    ) -> Res<()> {
        self.draw_arrays_instanced_mrt(
            desc,
            &[],
            vertex_count,
            instance_count,
            first_vertex,
            first_instance,
        )
    }

    /// Executes an instanced non-indexed Maxwell 3D draw (`vkCmdDraw`) into 1..=8 active offscreen
    /// color attachments, where `desc.blend_state` applies to RT0 and `extra_blend_states` applies
    /// to RT1..RTn.
    pub fn draw_arrays_instanced_mrt(
        &mut self,
        desc: &Maxwell3dDrawDesc<'_>,
        extra_blend_states: &[BlendState],
        vertex_count: u32,
        instance_count: u32,
        first_vertex: u32,
        first_instance: u32,
    ) -> Res<()> {
        self.draw_arrays_instanced_mrt_with_ssbos(
            desc,
            extra_blend_states,
            &[],
            vertex_count,
            instance_count,
            first_vertex,
            first_instance,
        )
        .map(|_| ())
    }

    /// Executes an instanced non-indexed Maxwell 3D draw with bound SSBOs, returning
    /// `(descriptor_binding, readback_bytes)` for every `ReadWrite` SSBO.
    #[expect(
        clippy::too_many_arguments,
        reason = "mirrors Vulkan vkCmdDraw parameters plus MRT blend states and SSBO slices"
    )]
    pub fn draw_arrays_instanced_mrt_with_ssbos(
        &mut self,
        desc: &Maxwell3dDrawDesc<'_>,
        extra_blend_states: &[BlendState],
        ssbos: &[(ShaderStage, u32, &[u8])],
        vertex_count: u32,
        instance_count: u32,
        first_vertex: u32,
        first_instance: u32,
    ) -> Res<Vec<(u32, Vec<u8>)>> {
        self.draw_arrays_instanced_mrt_with_resources(
            desc,
            extra_blend_states,
            ssbos,
            &[],
            vertex_count,
            instance_count,
            first_vertex,
            first_instance,
        )
        .map(|(ssbo_rb, _)| ssbo_rb)
    }

    /// Executes an instanced non-indexed Maxwell 3D draw with bound SSBOs and 2D storage images,
    /// returning `(ssbo_readbacks, storage_image_readbacks)` for every writable binding.
    #[expect(
        clippy::too_many_arguments,
        reason = "mirrors Vulkan vkCmdDraw parameters plus MRT blend states, SSBOs, and storage images"
    )]
    pub fn draw_arrays_instanced_mrt_with_resources(
        &mut self,
        desc: &Maxwell3dDrawDesc<'_>,
        extra_blend_states: &[BlendState],
        ssbos: &[(ShaderStage, u32, &[u8])],
        storage_images: &[Maxwell3dStorageImageInput<'_>],
        vertex_count: u32,
        instance_count: u32,
        first_vertex: u32,
        first_instance: u32,
    ) -> Res<Maxwell3dResourceReadbacks> {
        self.draw_arrays_instanced_mrt_with_shared_resources(
            desc,
            extra_blend_states,
            ssbos,
            &[],
            storage_images,
            vertex_count,
            instance_count,
            first_vertex,
            first_instance,
        )
    }

    /// Executes an instanced non-indexed Maxwell 3D draw with individual SSBOs, shared-backing
    /// coalesced SSBO groups (`#286(a)`), and 2D storage images.
    #[expect(
        clippy::too_many_arguments,
        reason = "mirrors Vulkan vkCmdDraw parameters plus MRT blend states, SSBOs, shared SSBOs, and storage images"
    )]
    pub fn draw_arrays_instanced_mrt_with_shared_resources(
        &mut self,
        desc: &Maxwell3dDrawDesc<'_>,
        extra_blend_states: &[BlendState],
        ssbos: &[(ShaderStage, u32, &[u8])],
        shared_ssbos: &[Maxwell3dSharedSsboGroup<'_>],
        storage_images: &[Maxwell3dStorageImageInput<'_>],
        vertex_count: u32,
        instance_count: u32,
        first_vertex: u32,
        first_instance: u32,
    ) -> Res<Maxwell3dResourceReadbacks> {
        self.draw_arrays_instanced_mrt_with_shared_and_tess(
            desc,
            None,
            extra_blend_states,
            ssbos,
            shared_ssbos,
            storage_images,
            vertex_count,
            instance_count,
            first_vertex,
            first_instance,
        )
    }

    /// Executes an instanced non-indexed Maxwell 3D draw with optional TCS/TES tessellation,
    /// individual/shared SSBOs, and 2D storage images.
    #[expect(
        clippy::too_many_arguments,
        reason = "mirrors Vulkan vkCmdDraw parameters plus tessellation, MRT blends, SSBOs, and storage images"
    )]
    pub fn draw_arrays_instanced_mrt_with_shared_and_tess(
        &mut self,
        desc: &Maxwell3dDrawDesc<'_>,
        tessellation: Option<Maxwell3dTessellationStages<'_>>,
        extra_blend_states: &[BlendState],
        ssbos: &[(ShaderStage, u32, &[u8])],
        shared_ssbos: &[Maxwell3dSharedSsboGroup<'_>],
        storage_images: &[Maxwell3dStorageImageInput<'_>],
        vertex_count: u32,
        instance_count: u32,
        first_vertex: u32,
        first_instance: u32,
    ) -> Res<Maxwell3dResourceReadbacks> {
        self.draw_common(
            desc,
            tessellation,
            extra_blend_states,
            ssbos,
            shared_ssbos,
            storage_images,
            DrawKind::Arrays {
                vertex_count,
                instance_count,
                first_vertex,
                first_instance,
                instance_id_offset: 0,
                indirect_slot: None,
            },
        )
    }

    /// Executes an indexed Maxwell 3D draw (`vkCmdDrawIndexed`) into the offscreen color target.
    pub fn draw_indexed(
        &mut self,
        desc: &Maxwell3dDrawDesc<'_>,
        indices: &[u8],
        index_type: Maxwell3dIndexType,
        index_count: u32,
        first_index: u32,
        vertex_offset: i32,
    ) -> Res<()> {
        self.draw_indexed_instanced(
            desc,
            indices,
            index_type,
            index_count,
            1,
            first_index,
            vertex_offset,
            0,
        )
    }

    /// Executes an instanced indexed Maxwell 3D draw (`vkCmdDrawIndexed`) into the offscreen color target.
    #[expect(
        clippy::too_many_arguments,
        reason = "mirrors Vulkan vkCmdDrawIndexed parameters directly"
    )]
    pub fn draw_indexed_instanced(
        &mut self,
        desc: &Maxwell3dDrawDesc<'_>,
        indices: &[u8],
        index_type: Maxwell3dIndexType,
        index_count: u32,
        instance_count: u32,
        first_index: u32,
        vertex_offset: i32,
        first_instance: u32,
    ) -> Res<()> {
        self.draw_indexed_instanced_mrt(
            desc,
            &[],
            indices,
            index_type,
            index_count,
            instance_count,
            first_index,
            vertex_offset,
            first_instance,
        )
    }

    /// Executes an instanced indexed Maxwell 3D draw (`vkCmdDrawIndexed`) into 1..=8 active
    /// offscreen color attachments, where `desc.blend_state` applies to RT0 and `extra_blend_states`
    /// applies to RT1..RTn.
    #[expect(
        clippy::too_many_arguments,
        reason = "mirrors Vulkan vkCmdDrawIndexed parameters plus per-RT blend states"
    )]
    pub fn draw_indexed_instanced_mrt(
        &mut self,
        desc: &Maxwell3dDrawDesc<'_>,
        extra_blend_states: &[BlendState],
        indices: &[u8],
        index_type: Maxwell3dIndexType,
        index_count: u32,
        instance_count: u32,
        first_index: u32,
        vertex_offset: i32,
        first_instance: u32,
    ) -> Res<()> {
        self.draw_indexed_instanced_mrt_with_ssbos(
            desc,
            extra_blend_states,
            &[],
            indices,
            index_type,
            index_count,
            instance_count,
            first_index,
            vertex_offset,
            first_instance,
        )
        .map(|_| ())
    }

    /// Executes an instanced indexed Maxwell 3D draw with bound SSBOs, returning
    /// `(descriptor_binding, readback_bytes)` for every `ReadWrite` SSBO.
    #[expect(
        clippy::too_many_arguments,
        reason = "mirrors Vulkan vkCmdDrawIndexed parameters plus MRT blend states and SSBO slices"
    )]
    pub fn draw_indexed_instanced_mrt_with_ssbos(
        &mut self,
        desc: &Maxwell3dDrawDesc<'_>,
        extra_blend_states: &[BlendState],
        ssbos: &[(ShaderStage, u32, &[u8])],
        indices: &[u8],
        index_type: Maxwell3dIndexType,
        index_count: u32,
        instance_count: u32,
        first_index: u32,
        vertex_offset: i32,
        first_instance: u32,
    ) -> Res<Vec<(u32, Vec<u8>)>> {
        self.draw_indexed_instanced_mrt_with_resources(
            desc,
            extra_blend_states,
            ssbos,
            &[],
            indices,
            index_type,
            index_count,
            instance_count,
            first_index,
            vertex_offset,
            first_instance,
        )
        .map(|(ssbo_rb, _)| ssbo_rb)
    }

    /// Executes an instanced indexed Maxwell 3D draw with bound SSBOs and 2D storage images,
    /// returning `(ssbo_readbacks, storage_image_readbacks)` for every writable binding.
    #[expect(
        clippy::too_many_arguments,
        reason = "mirrors Vulkan vkCmdDrawIndexed parameters plus MRT blend states, SSBOs, and storage images"
    )]
    pub fn draw_indexed_instanced_mrt_with_resources(
        &mut self,
        desc: &Maxwell3dDrawDesc<'_>,
        extra_blend_states: &[BlendState],
        ssbos: &[(ShaderStage, u32, &[u8])],
        storage_images: &[Maxwell3dStorageImageInput<'_>],
        indices: &[u8],
        index_type: Maxwell3dIndexType,
        index_count: u32,
        instance_count: u32,
        first_index: u32,
        vertex_offset: i32,
        first_instance: u32,
    ) -> Res<Maxwell3dResourceReadbacks> {
        self.draw_indexed_instanced_mrt_with_shared_resources(
            desc,
            extra_blend_states,
            ssbos,
            &[],
            storage_images,
            indices,
            index_type,
            index_count,
            instance_count,
            first_index,
            vertex_offset,
            first_instance,
        )
    }

    /// Executes an instanced indexed Maxwell 3D draw with individual SSBOs, shared-backing
    /// coalesced SSBO groups (`#286(a)`), and 2D storage images.
    #[expect(
        clippy::too_many_arguments,
        reason = "mirrors Vulkan vkCmdDrawIndexed parameters plus MRT blend states, SSBOs, shared SSBOs, and storage images"
    )]
    pub fn draw_indexed_instanced_mrt_with_shared_resources(
        &mut self,
        desc: &Maxwell3dDrawDesc<'_>,
        extra_blend_states: &[BlendState],
        ssbos: &[(ShaderStage, u32, &[u8])],
        shared_ssbos: &[Maxwell3dSharedSsboGroup<'_>],
        storage_images: &[Maxwell3dStorageImageInput<'_>],
        indices: &[u8],
        index_type: Maxwell3dIndexType,
        index_count: u32,
        instance_count: u32,
        first_index: u32,
        vertex_offset: i32,
        first_instance: u32,
    ) -> Res<Maxwell3dResourceReadbacks> {
        self.draw_indexed_instanced_mrt_with_shared_and_tess(
            desc,
            None,
            extra_blend_states,
            ssbos,
            shared_ssbos,
            storage_images,
            indices,
            index_type,
            index_count,
            instance_count,
            first_index,
            vertex_offset,
            first_instance,
        )
    }

    /// Executes an instanced indexed Maxwell 3D draw with optional TCS/TES tessellation,
    /// individual/shared SSBOs, and 2D storage images.
    #[expect(
        clippy::too_many_arguments,
        reason = "mirrors Vulkan vkCmdDrawIndexed parameters plus tessellation, MRT blends, SSBOs, and storage images"
    )]
    pub fn draw_indexed_instanced_mrt_with_shared_and_tess(
        &mut self,
        desc: &Maxwell3dDrawDesc<'_>,
        tessellation: Option<Maxwell3dTessellationStages<'_>>,
        extra_blend_states: &[BlendState],
        ssbos: &[(ShaderStage, u32, &[u8])],
        shared_ssbos: &[Maxwell3dSharedSsboGroup<'_>],
        storage_images: &[Maxwell3dStorageImageInput<'_>],
        indices: &[u8],
        index_type: Maxwell3dIndexType,
        index_count: u32,
        instance_count: u32,
        first_index: u32,
        vertex_offset: i32,
        first_instance: u32,
    ) -> Res<Maxwell3dResourceReadbacks> {
        self.draw_common(
            desc,
            tessellation,
            extra_blend_states,
            ssbos,
            shared_ssbos,
            storage_images,
            DrawKind::Indexed {
                indices,
                index_type,
                index_count,
                instance_count,
                first_index,
                vertex_offset,
                first_instance,
                instance_id_offset: 0,
                indirect_slot: None,
            },
        )
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "internal draw dispatch receives tessellation, MRT blends, SSBOs, and storage images"
    )]
    pub(super) fn draw_common(
        &mut self,
        desc: &Maxwell3dDrawDesc<'_>,
        tessellation: Option<Maxwell3dTessellationStages<'_>>,
        extra_blend_states: &[BlendState],
        ssbos: &[(ShaderStage, u32, &[u8])],
        shared_ssbos: &[Maxwell3dSharedSsboGroup<'_>],
        storage_images: &[Maxwell3dStorageImageInput<'_>],
        kind: DrawKind<'_>,
    ) -> Res<Maxwell3dResourceReadbacks> {
        let (vk_vp, vk_sc) = resolve_draw_viewport_and_scissor(
            desc.viewport,
            desc.scissor,
            self.resolution_scale,
            &self.device_limits,
        )?;
        let (bias_const, bias_clamp, bias_slope) = validate_depth_bias_params(
            desc.rasterizer_state.depth_bias_mode,
            self.depth_bias,
            &self.device_limits,
        )?;
        desc.vertex_layout.validate_against(&self.device_limits)?;
        let prepared_ib = match kind {
            DrawKind::Arrays {
                vertex_count,
                instance_count,
                first_vertex,
                first_instance,
                ..
            } => {
                if vertex_count == 0 || instance_count == 0 {
                    return Ok(Maxwell3dResourceReadbacks::default());
                }
                if !validate_vertex_bounds(
                    desc.vertex_layout,
                    desc.vertex_buffers,
                    first_vertex,
                    vertex_count,
                    first_instance,
                    instance_count,
                )? {
                    self.oob_vertex_index_draws = self.oob_vertex_index_draws.saturating_add(1);
                }
                None
            }
            DrawKind::Indexed {
                indices,
                index_type,
                index_count,
                instance_count,
                first_index,
                vertex_offset,
                first_instance,
                ..
            } => {
                if index_count == 0 || instance_count == 0 {
                    return Ok(Maxwell3dResourceReadbacks::default());
                }
                let (ib_slice, ib_ok) =
                    slice_indexed_draw_buffer(indices, index_type, first_index, index_count)?;
                let vb_ok = validate_indexed_vertex_bounds_with_restart(
                    desc.vertex_layout,
                    desc.vertex_buffers,
                    indices,
                    index_type,
                    first_index,
                    index_count,
                    vertex_offset,
                    first_instance,
                    instance_count,
                    desc.rasterizer_state.primitive_restart_mode,
                )?;
                if !ib_ok || !vb_ok {
                    self.oob_vertex_index_draws = self.oob_vertex_index_draws.saturating_add(1);
                }
                Some(ib_slice)
            }
        };

        let mut blend_states = Vec::with_capacity(extra_blend_states.len().saturating_add(1));
        blend_states.push(desc.blend_state);
        blend_states.extend_from_slice(extra_blend_states);
        let pipe = self.get_or_compile_pipeline(
            desc.vs_bytecode,
            tessellation,
            desc.gs_bytecode,
            desc.fs_bytecode,
            desc.topology,
            desc.vertex_layout,
            desc.depth_state,
            desc.stencil_state,
            &blend_states,
            &desc.rasterizer_state,
        )?;
        let emulated_d24 = self
            .depth_target
            .as_ref()
            .is_some_and(|d| d.emulated_d24_via_d32);
        let vk_vp = effective_vk_viewport_for_depth_clamp(
            vk_vp,
            emulated_d24,
            desc.rasterizer_state.depth_clamp_enable,
        );
        if pipe.uses_bindless_heap() {
            // The legacy path carries no heap content: the shader reads the heap as it stands.
            self.sync_bindless_heap(None)?;
        }
        let mut transient = DrawTransient::empty();
        let draw_res = self.execute_draw_with_transient(
            desc,
            ssbos,
            shared_ssbos,
            storage_images,
            kind,
            prepared_ib.as_deref(),
            &pipe,
            vk_vp,
            vk_sc,
            (bias_const, bias_clamp, bias_slope),
            emulated_d24 && desc.rasterizer_state.depth_bias_mode == DepthBiasMode::Enabled,
            &mut transient,
        );
        self.destroy_transient(&mut transient);
        draw_res
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "internal draw submission helper takes validated dynamic state alongside transient resources"
    )]
    pub(super) fn execute_draw_with_transient(
        &mut self,
        desc: &Maxwell3dDrawDesc<'_>,
        ssbos: &[(ShaderStage, u32, &[u8])],
        shared_ssbos: &[Maxwell3dSharedSsboGroup<'_>],
        storage_images: &[Maxwell3dStorageImageInput<'_>],
        kind: DrawKind<'_>,
        prepared_ib: Option<&[u8]>,
        pipe: &Maxwell3dVkPipeline,
        vk_vp: vk::Viewport,
        vk_sc: vk::Rect2D,
        depth_bias: (f32, f32, f32),
        force_unorm_depth_bias: bool,
        transient: &mut DrawTransient,
    ) -> Res<Maxwell3dResourceReadbacks> {
        // This draw goes out alone. What it takes from the arena and the descriptor pool must not
        // belong to a batch that is still open: sending that one recycles both.
        self.flush_pending_batch()?;
        let (width, height, color_targets): (u32, u32, Vec<(Lay, vk::Image, vk::ImageView)>) = {
            let t0 = self.targets.first().ok_or_else(finished_err)?;
            let mut list = Vec::with_capacity(self.targets.len());
            for t in &self.targets {
                if !t.initialized {
                    return Err(E::RecorderStateViolation("draw_uninitialized_target"));
                }
                list.push((t.layout, t.image, t.view));
            }
            (t0.width, t0.height, list)
        };
        let (depth_old_layout, depth_initialized, stencil_initialized, depth_image, depth_view) = {
            let d = self.depth_target.as_ref().ok_or_else(finished_err)?;
            (
                d.layout,
                d.initialized,
                d.stencil_initialized,
                d.image,
                d.view,
            )
        };
        if (desc.depth_state.test_enable || desc.depth_state.bounds_test_enable)
            && !depth_initialized
        {
            return Err(E::RecorderStateViolation("draw_uninitialized_depth"));
        }
        if desc.stencil_state.enable && !stencil_initialized {
            return Err(E::RecorderStateViolation("draw_uninitialized_stencil"));
        }
        let desc_set = self.prepare_transient_draw_bindings(
            desc,
            ssbos,
            shared_ssbos,
            storage_images,
            prepared_ib,
            pipe,
            transient,
        )?;

        let cb = self.begin_command_buffer()?;
        transient.zpass_query = self.zpass_query_of_lone_draw()?;
        {
            let ctx = self.context.as_ref().ok_or_else(finished_err)?;
            let (h, dev) = dev_handles(ctx)?;
            let mut color_atts = Vec::with_capacity(color_targets.len());
            for &(old_layout, image, view) in &color_targets {
                cmd_image_barrier(dev, cb, image, old_layout, Lay::COLOR_ATTACHMENT_OPTIMAL)?;
                color_atts.push(
                    vk::RenderingAttachmentInfo::default()
                        .image_view(view)
                        .image_layout(Lay::COLOR_ATTACHMENT_OPTIMAL)
                        .load_op(vk::AttachmentLoadOp::LOAD)
                        .store_op(vk::AttachmentStoreOp::STORE),
                );
            }
            cmd_depth_barrier_to_attachment(dev, cb, depth_image, depth_old_layout);
            record_storage_images_upload(dev, cb, &transient.storage_images);
            let (depth_load_op, depth_store_op) = depth_attachment_ops(depth_initialized);
            let depth_att = vk::RenderingAttachmentInfo::default()
                .image_view(depth_view)
                .image_layout(Lay::DEPTH_STENCIL_ATTACHMENT_OPTIMAL)
                .load_op(depth_load_op)
                .store_op(depth_store_op);
            let (stencil_load_op, stencil_store_op) = depth_attachment_ops(stencil_initialized);
            let stencil_att = vk::RenderingAttachmentInfo::default()
                .image_view(depth_view)
                .image_layout(Lay::DEPTH_STENCIL_ATTACHMENT_OPTIMAL)
                .load_op(stencil_load_op)
                .store_op(stencil_store_op);
            let area = vk::Rect2D::default().extent(vk::Extent2D { width, height });
            let info = if desc.rasterizer_state.rasterizer_discard_enable {
                // VUID-vkCmdDraw-colorAttachmentCount-06179: rasterizerDiscardEnable pipelines have
                // no fragment output interface, so begin dynamic rendering with 0 attachments.
                vk::RenderingInfo::default()
                    .render_area(area)
                    .layer_count(1)
            } else {
                vk::RenderingInfo::default()
                    .render_area(area)
                    .layer_count(1)
                    .color_attachments(&color_atts)
                    .depth_attachment(&depth_att)
                    .stencil_attachment(&stencil_att)
            };
            // SAFETY: `dev` has `dynamicRendering` enabled and all attachment views are in `COLOR_ATTACHMENT_OPTIMAL`.
            unsafe { dev.cmd_begin_rendering(cb, &info) };
            // SAFETY: `cb` is inside dynamic rendering and `pipe.pipeline` belongs to `dev`.
            unsafe { dev.cmd_bind_pipeline(cb, vk::PipelineBindPoint::GRAPHICS, pipe.pipeline) };
            // SAFETY: `cb` is recording and pipeline enables `DynamicState::VIEWPORT`.
            unsafe { dev.cmd_set_viewport(cb, 0, &[vk_vp]) };
            // SAFETY: `cb` is recording and pipeline enables `DynamicState::SCISSOR`.
            unsafe { dev.cmd_set_scissor(cb, 0, &[vk_sc]) };
            // SAFETY: `cb` is recording and pipeline enables `DynamicState::BLEND_CONSTANTS`.
            unsafe { dev.cmd_set_blend_constants(cb, &self.blend_constants) };
            cmd_set_depth_bias_with_repr(
                h.depth_bias_control.as_ref(),
                dev,
                cb,
                depth_bias,
                force_unorm_depth_bias,
            );
            if let Some(bounds) = desc.depth_state.dynamic_bounds() {
                cmd_set_depth_bounds(dev, cb, bounds);
            }
            if let Some(prep) = desc_set {
                // SAFETY: `prep.set` was allocated from `transient.desc_pool` matching `pipe.pipeline_layout`.
                unsafe {
                    dev.cmd_bind_descriptor_sets(
                        cb,
                        vk::PipelineBindPoint::GRAPHICS,
                        pipe.pipeline_layout,
                        0,
                        &[prep.set],
                        prep.dynamic_offsets(&self.desc_prep_scratch),
                    );
                }
            }
            bind_bindless_heap(dev, cb, pipe, self.bindless_heap.as_ref());
            for &(binding, buf, offset, size_bytes) in &transient.vbs {
                // SAFETY: `buf` belongs to `dev` and covers `size_bytes` at `offset` for `binding`.
                unsafe {
                    dev.cmd_bind_vertex_buffers2(
                        cb,
                        binding,
                        &[buf],
                        &[offset],
                        Some(&[size_bytes]),
                        None,
                    );
                }
            }
            record_draw_invocation(dev, cb, pipe, kind, transient, h.mesh_shader.as_ref())?;
            // SAFETY: Dynamic rendering pass was opened in this function.
            unsafe { dev.cmd_end_rendering(cb) };
            cmd_ssbo_write_barrier_if_needed(dev, cb, &transient.ssbos);
            record_storage_images_readback(dev, cb, &transient.storage_images);
        }
        self.submit_and_wait(cb)?;
        self.reset_transient_draw_pools();
        let ssbo_readbacks = self.readback_writable_ssbos(&transient.ssbos)?;
        let storage_image_readbacks =
            self.readback_writable_storage_images(&transient.storage_images)?;
        for t in &mut self.targets {
            t.layout = Lay::COLOR_ATTACHMENT_OPTIMAL;
        }
        if let Some(d) = self.depth_target.as_mut() {
            d.layout = Lay::DEPTH_STENCIL_ATTACHMENT_OPTIMAL;
        }
        Ok((ssbo_readbacks, storage_image_readbacks))
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "internal helper prepares transient VB, IB, and set 0 descriptors"
    )]
    pub(super) fn prepare_transient_draw_bindings(
        &mut self,
        desc: &Maxwell3dDrawDesc<'_>,
        ssbos: &[(ShaderStage, u32, &[u8])],
        shared_ssbos: &[Maxwell3dSharedSsboGroup<'_>],
        storage_images: &[Maxwell3dStorageImageInput<'_>],
        prepared_ib: Option<&[u8]>,
        pipe: &Maxwell3dVkPipeline,
        transient: &mut DrawTransient,
    ) -> Res<Option<PreparedSet0>> {
        let host_flags = Mpf::HOST_VISIBLE.bitor(Mpf::HOST_COHERENT);
        let max_ubo_range = self.device_limits.max_uniform_buffer_range;
        let ubo_offset_align = self.device_limits.effective_ubo_offset_align();
        let min_ssbo_align = u64::from(self.device_limits.effective_ssbo_offset_align());
        let reusable_pool = self.reusable_desc_pool;
        let ctx = self.context.as_ref().ok_or_else(finished_err)?;
        let (_, dev) = dev_handles(ctx)?;
        let arena = &mut self.upload_arena;
        upload_transient_vertex_buffers(
            ctx,
            desc.vertex_layout,
            desc.vertex_buffers,
            host_flags,
            arena,
            transient,
        )?;
        if let Some(ib_bytes) = prepared_ib {
            let (buf, offset) = alloc_transient_buffer(
                ctx,
                arena,
                ib_bytes,
                GEOMETRY_UPLOAD_ALIGN,
                BufUse::INDEX_BUFFER,
                host_flags,
                transient,
            )?;
            transient.ib = Some((buf, offset));
        }
        prepare_descriptors(
            ctx,
            dev,
            pipe,
            CbufSlices::Raw(desc.cbufs),
            &[],
            ssbos,
            shared_ssbos,
            storage_images,
            &[],
            &self.bound_textures,
            max_ubo_range,
            ubo_offset_align,
            min_ssbo_align,
            arena,
            None,
            reusable_pool,
            vk::DescriptorPool::null(),
            false,
            transient,
            &mut self.resident_ssbos,
            None,
            None,
            None,
            None,
            None,
            None,
            &mut self.desc_prep_scratch,
        )
    }

    pub(crate) fn execute_draw_fused(
        &mut self,
        mut req: FusedDrawRequest<'_>,
    ) -> Res<FusedDrawOutput> {
        self.invalidate_depth_target();
        let (vk_vp, vk_sc) = resolve_draw_viewport_and_scissor(
            req.desc.viewport,
            req.desc.scissor,
            self.resolution_scale,
            &self.device_limits,
        )?;
        let depth_bias = validate_depth_bias_params(
            req.desc.rasterizer_state.depth_bias_mode,
            self.depth_bias,
            &self.device_limits,
        )?;
        req.desc
            .vertex_layout
            .validate_against(&self.device_limits)?;
        let (prepared_ib, zero_draw) = self.validate_fused_draw_kind(req.desc, req.kind)?;

        let rt_uploads = self.prepare_fused_rt_uploads(req.initial_rt_pixels)?;
        let ds_upload = self.prepare_fused_depth_stencil_uploads(
            req.depth_format,
            req.initial_depth,
            req.depth_u24_high_byte_zeroed,
            req.initial_stencil,
        )?;
        let mut transient = DrawTransient::empty();
        let res = self.execute_draw_fused_inner(
            &mut req,
            &rt_uploads,
            &ds_upload,
            prepared_ib.as_deref(),
            zero_draw,
            vk_vp,
            vk_sc,
            depth_bias,
            &mut transient,
        );
        let had_transient_textures = !transient.transient_textures.is_empty();
        self.destroy_transient(&mut transient);
        if res.is_err() || had_transient_textures {
            let live: FxHashSet<vk::Image> = self
                .resident_textures
                .values()
                .map(|r| r.image.image)
                .collect();
            self.bound_textures.retain(|_, b| live.contains(&b.image));
        }
        res
    }

    pub(super) fn validate_fused_draw_kind<'a>(
        &mut self,
        desc: &Maxwell3dDrawDesc<'_>,
        kind: DrawKind<'a>,
    ) -> Res<(Option<std::borrow::Cow<'a, [u8]>>, bool)> {
        match kind {
            DrawKind::Arrays {
                vertex_count,
                instance_count,
                first_vertex,
                first_instance,
                ..
            } => {
                if vertex_count == 0 || instance_count == 0 {
                    return Ok((None, true));
                }
                if !validate_vertex_bounds(
                    desc.vertex_layout,
                    desc.vertex_buffers,
                    first_vertex,
                    vertex_count,
                    first_instance,
                    instance_count,
                )? {
                    self.oob_vertex_index_draws = self.oob_vertex_index_draws.saturating_add(1);
                }
                Ok((None, false))
            }
            DrawKind::Indexed {
                indices,
                index_type,
                index_count,
                instance_count,
                first_index,
                vertex_offset,
                first_instance,
                indirect_slot,
                ..
            } => {
                if indirect_slot.is_some() {
                    return Ok((Some(std::borrow::Cow::Borrowed(indices)), false));
                }
                if index_count == 0 || instance_count == 0 {
                    return Ok((None, true));
                }
                let (ib_slice, ib_ok) =
                    slice_indexed_draw_buffer(indices, index_type, first_index, index_count)?;
                let vb_ok = validate_indexed_vertex_bounds_with_restart(
                    desc.vertex_layout,
                    desc.vertex_buffers,
                    indices,
                    index_type,
                    first_index,
                    index_count,
                    vertex_offset,
                    first_instance,
                    instance_count,
                    desc.rasterizer_state.primitive_restart_mode,
                )?;
                if !ib_ok || !vb_ok {
                    self.oob_vertex_index_draws = self.oob_vertex_index_draws.saturating_add(1);
                }
                Ok((Some(ib_slice), false))
            }
        }
    }

    pub(super) fn validate_resident_draw_kind<'a>(
        &mut self,
        req: &ResidentDrawRequest<'a>,
    ) -> Res<(Option<std::borrow::Cow<'a, [u8]>>, bool)> {
        if req.resident_vbs.is_empty()
            && req.resident_ib.is_none()
            && req.cached_max_index.is_none()
        {
            return self.validate_fused_draw_kind(req.desc, req.kind);
        }
        let vb_len_for = |binding: u32| -> Option<u64> {
            if let Some(&(_, _, _, sz, _)) = req.resident_vbs.iter().find(|&&(b, ..)| b == binding) {
                return Some(sz);
            }
            find_vertex_buffer_bytes(req.desc.vertex_buffers, binding)
                .and_then(|b| u64::try_from(b.len()).ok())
        };
        let check_streams =
            |max_vertex_idx: Option<u64>, first_instance: u32, instance_count: u32| -> Res<bool> {
                let layout = req.desc.vertex_layout;
                if layout.attributes.is_empty() {
                    return Ok(true);
                }
                let oob = || E::RecorderStateViolation("draw_vertex_buffer_oob");
                let last_i = u64::from(first_instance)
                    .checked_add(u64::from(instance_count))
                    .ok_or_else(oob)?
                    .checked_sub(1);
                for (stream_idx, stream) in layout.streams.iter().enumerate() {
                    let max_idx_opt = match stream.input_rate {
                        Maxwell3dVertexInputRate::Vertex => max_vertex_idx,
                        Maxwell3dVertexInputRate::Instance => last_i,
                    };
                    let Some(max_idx) = max_idx_opt else {
                        // When no index bound is known (resident indexed draws without CPU IB
                        // scan), skip per-stream attribute/stride bounds math while preserving
                        // unbound vertex-buffer detection.
                        if req
                            .resident_vbs
                            .get(stream_idx)
                            .is_some_and(|&(b, ..)| b == stream.binding)
                            || vb_len_for(stream.binding).is_some()
                        {
                            continue;
                        }
                        return Ok(false);
                    };
                    let vb_len = if let Some(&(b, _, _, sz, _)) = req.resident_vbs.get(stream_idx)
                        && b == stream.binding
                    {
                        sz
                    } else if let Some(sz) = vb_len_for(stream.binding) {
                        sz
                    } else {
                        return Ok(false);
                    };
                    let max_attr_end = if let Some(ends) = req.stream_attr_ends
                        && let Some(&end) = ends.get(stream.binding as usize)
                    {
                        end
                    } else {
                        stream_max_attr_end(layout, stream.binding).ok_or_else(oob)?
                    };
                    if max_attr_end == 0 {
                        continue;
                    }
                    let stride = u64::from(stream.stride);
                    let Some(end) = max_idx
                        .checked_mul(stride)
                        .and_then(|o| o.checked_add(max_attr_end))
                    else {
                        return Ok(false);
                    };
                    if end > vb_len {
                        return Ok(false);
                    }
                }
                Ok(true)
            };
        match req.kind {
            DrawKind::Arrays {
                vertex_count,
                instance_count,
                first_vertex,
                first_instance,
                indirect_slot,
                ..
            } => {
                if indirect_slot.is_some() {
                    return Ok((None, false));
                }
                if vertex_count == 0 || instance_count == 0 {
                    return Ok((None, true));
                }
                let last_v = u64::from(first_vertex)
                    .checked_add(u64::from(vertex_count))
                    .and_then(|v| v.checked_sub(1));
                if !check_streams(last_v, first_instance, instance_count)? {
                    self.oob_vertex_index_draws = self.oob_vertex_index_draws.saturating_add(1);
                }
                Ok((None, false))
            }
            DrawKind::Indexed {
                indices,
                index_type,
                index_count,
                instance_count,
                first_index,
                vertex_offset,
                first_instance,
                indirect_slot,
                ..
            } => {
                if indirect_slot.is_some() {
                    let ib_slice_opt = if req.resident_ib.is_some() {
                        None
                    } else {
                        Some(std::borrow::Cow::Borrowed(indices))
                    };
                    return Ok((ib_slice_opt, false));
                }
                if index_count == 0 || instance_count == 0 {
                    return Ok((None, true));
                }
                let (ib_slice_opt, ib_ok) = if req.resident_ib.is_some() {
                    (None, true)
                } else {
                    let (slice, ok) =
                        slice_indexed_draw_buffer(indices, index_type, first_index, index_count)?;
                    (Some(slice), ok)
                };
                let max_vertex_idx = match req.cached_max_index {
                    Some(Some(max_idx)) => {
                        let shifted = i64::from(max_idx).saturating_add(i64::from(vertex_offset));
                        if shifted < 0 {
                            self.oob_vertex_index_draws =
                                self.oob_vertex_index_draws.saturating_add(1);
                            return Ok((ib_slice_opt, false));
                        }
                        u64::try_from(shifted).ok()
                    }
                    Some(None) | None => None,
                };
                let vb_ok = check_streams(max_vertex_idx, first_instance, instance_count)?;
                if !ib_ok || !vb_ok {
                    self.oob_vertex_index_draws = self.oob_vertex_index_draws.saturating_add(1);
                }
                Ok((ib_slice_opt, false))
            }
        }
    }

    #[expect(
        clippy::too_many_arguments,
        clippy::too_many_lines,
        reason = "internal fused draw orchestrator consumes prevalidated uploads and dynamic state"
    )]
    pub(super) fn execute_draw_fused_inner(
        &mut self,
        req: &mut FusedDrawRequest<'_>,
        rt_uploads: &[FusedRtUpload],
        ds_upload: &FusedDsUpload,
        prepared_ib: Option<&[u8]>,
        zero_draw: bool,
        vk_vp: vk::Viewport,
        vk_sc: vk::Rect2D,
        depth_bias: (f32, f32, f32),
        transient: &mut DrawTransient,
    ) -> Res<FusedDrawOutput> {
        // As in `execute_draw_with_transient`.
        self.flush_pending_batch()?;
        let mut transient_bound_keys: Vec<(u8, u32)> = Vec::new();
        let tex_uploads = self.prepare_fused_texture_uploads(
            req.textures,
            req.heap.as_ref(),
            transient,
            Some(&mut transient_bound_keys),
            false,
        )?;
        let depth_initialized = ds_upload.depth_uploaded;
        let stencil_initialized = ds_upload.stencil_uploaded;
        if !zero_draw {
            for (idx, t) in self.targets.iter().enumerate() {
                if !t.initialized && idx >= req.initial_rt_pixels.len() {
                    return Err(E::RecorderStateViolation("draw_uninitialized_target"));
                }
            }
            if (req.desc.depth_state.test_enable || req.desc.depth_state.bounds_test_enable)
                && !depth_initialized
            {
                return Err(E::RecorderStateViolation("draw_uninitialized_depth"));
            }
            if req.desc.stencil_state.enable && !stencil_initialized {
                return Err(E::RecorderStateViolation("draw_uninitialized_stencil"));
            }
        }
        let native_1x = self.resolution_scale == ResolutionScale::Native;
        let readback_plan = self.prepare_fused_readback_plan(
            req,
            native_1x,
            depth_initialized,
            stencil_initialized,
        )?;
        let pipe = if zero_draw {
            None
        } else {
            let mut blend_states =
                Vec::with_capacity(req.extra_blend_states.len().saturating_add(1));
            blend_states.push(req.desc.blend_state);
            blend_states.extend_from_slice(req.extra_blend_states);
            Some(self.get_or_compile_pipeline_with_xfb(
                req.desc.vs_bytecode,
                req.tessellation,
                req.desc.gs_bytecode,
                req.desc.fs_bytecode,
                req.desc.topology,
                req.desc.vertex_layout,
                req.desc.depth_state,
                req.desc.stencil_state,
                &blend_states,
                &req.desc.rasterizer_state,
                req.xfb_config.as_ref(),
            )?)
        };
        let emulated_d24 = self
            .depth_target
            .as_ref()
            .is_some_and(|d| d.emulated_d24_via_d32);
        let eff_vp = effective_vk_viewport_for_depth_clamp(
            vk_vp,
            emulated_d24,
            req.desc.rasterizer_state.depth_clamp_enable,
        );
        if let Some(p) = pipe.as_deref() {
            check_mesh_groups(p, req.kind, self.device_limits.max_mesh_draw_groups)?;
        }
        // The draws that follow count on the content, also when this one draws nothing.
        if req.heap.is_some() || pipe.as_ref().is_some_and(|p| p.uses_bindless_heap()) {
            self.sync_bindless_heap(req.heap.as_ref())?;
        }
        let desc_set =
            self.prepare_fused_descriptors(req, pipe.as_deref(), prepared_ib, transient)?;
        if !zero_draw && !req.xfb_buffers.is_empty() {
            if !self.device_limits.transform_feedback {
                return Err(E::UnsupportedDeviceFeature("VK_EXT_transform_feedback"));
            }
            let ctx = self.context.as_ref().ok_or_else(finished_err)?;
            transient.xfb = prepare_xfb(ctx, req.xfb_buffers, &mut self.resident_ssbos)?;
        }

        let cb = self.begin_command_buffer()?;
        transient.zpass_query = if pipe.is_some() {
            self.zpass_query_of_lone_draw()?
        } else {
            None
        };
        let final_depth_layout = {
            let ctx = self.context.as_ref().ok_or_else(finished_err)?;
            let (h, dev) = dev_handles(ctx)?;
            let mut cur_depth_layout =
                self.record_fused_rt_and_ds_uploads(dev, cb, rt_uploads, ds_upload)?;
            Self::record_fused_tex_uploads(
                &mut self.astc_gpu,
                ctx,
                dev,
                cb,
                &tex_uploads,
                transient,
            )?;
            if let Some(ref p) = pipe {
                self.record_fused_rendering_pass(
                    h.depth_bias_control.as_ref(),
                    h.transform_feedback.as_ref(),
                    h.mesh_shader.as_ref(),
                    dev,
                    cb,
                    req,
                    p,
                    desc_set,
                    transient,
                    eff_vp,
                    vk_sc,
                    depth_bias,
                    emulated_d24
                        && req.desc.rasterizer_state.depth_bias_mode == DepthBiasMode::Enabled,
                    cur_depth_layout,
                    depth_initialized,
                    stencil_initialized,
                )?;
                cur_depth_layout = Lay::DEPTH_STENCIL_ATTACHMENT_OPTIMAL;
            }
            if native_1x {
                self.record_fused_readbacks_in_cb(
                    dev,
                    cb,
                    &readback_plan,
                    cur_depth_layout,
                    !zero_draw,
                    req.initial_rt_pixels.len(),
                )?;
                if readback_plan.depth_rb.is_some() || readback_plan.stencil_rb.is_some() {
                    cur_depth_layout = Lay::TRANSFER_SRC_OPTIMAL;
                }
            }
            cur_depth_layout
        };
        let submit_res = self.submit_and_wait(cb);
        for key in transient_bound_keys {
            self.bound_textures.remove(&key);
        }
        submit_res?;
        let pending_textures = std::mem::take(&mut transient.pending_textures);
        for (key, img) in pending_textures {
            self.insert_resident_texture(key, img, &mut transient.retired_textures);
        }
        self.reset_transient_draw_pools();
        self.update_fused_target_layouts(
            req.initial_rt_pixels.len(),
            !zero_draw,
            native_1x,
            req.readback_color_count,
            depth_initialized,
            stencil_initialized,
            final_depth_layout,
        );
        self.collect_fused_readbacks(req, transient, &readback_plan, native_1x, zero_draw)
    }

    pub(super) fn reset_transient_draw_pools(&mut self) {
        if !self.in_flight_batches.is_empty() {
            let _ = self.wait_all_in_flight_batches();
        }
        self.desc_set_cache.clear();
        self.reusable_desc_pool_allocs = 0;
        if let Some(ctx) = self.context.as_ref() {
            self.upload_arena.reset(ctx);
        }
        if self.reusable_desc_pool != vk::DescriptorPool::null()
            && let Some(ctx) = self.context.as_ref()
            && let Ok((_, dev)) = dev_handles(ctx)
        {
            // SAFETY: `submit_and_wait` completed, so no GPU work references sets in `reusable_desc_pool`.
            let _ = unsafe {
                dev.reset_descriptor_pool(
                    self.reusable_desc_pool,
                    vk::DescriptorPoolResetFlags::empty(),
                )
            };
        }
    }

    /// Resets transient pools AND retires cross-frame UBO/descriptor caches after a submission error.
    pub(super) fn reset_all_draw_pools_on_error(&mut self) {
        self.pending_upload_cb = None;
        self.resident_ssbos.clear_batch_buf_usage();
        self.reset_transient_draw_pools();
        self.uniform_keep_cache.clear();
        self.retire_persistent_desc_pool();
    }

    pub(super) fn prepare_fused_rt_uploads(
        &mut self,
        initial_rt_pixels: &[Vec<u8>],
    ) -> Res<Vec<FusedRtUpload>> {
        if !initial_rt_pixels.is_empty() && self.sample_count.is_multisampled() {
            return Err(E::UnsupportedPacket("msaa_direct_transfer_unsupported"));
        }
        if self.rt_upload_staging.len() < initial_rt_pixels.len() {
            self.rt_upload_staging
                .resize_with(initial_rt_pixels.len(), || None);
        }
        let ctx = self.context.as_ref().ok_or_else(finished_err)?;
        let mut uploads = Vec::with_capacity(initial_rt_pixels.len());
        for (idx, pixels) in initial_rt_pixels.iter().enumerate() {
            let t = self.targets.get(idx).ok_or_else(finished_err)?;
            let expected_u64 = u64::from(t.width)
                .checked_mul(u64::from(t.height))
                .and_then(|px| px.checked_mul(u64::from(t.rt_format.bytes_per_pixel())))
                .ok_or(E::RecorderStateViolation("color_upload_size_mismatch"))?;
            let actual_u64 = u64::try_from(pixels.len())
                .map_err(|_| E::RecorderStateViolation("color_upload_size_mismatch"))?;
            if actual_u64 != expected_u64 {
                return Err(E::RecorderStateViolation("color_upload_size_mismatch"));
            }
            let slot = self
                .rt_upload_staging
                .get_mut(idx)
                .ok_or_else(finished_err)?;
            let buf = ensure_staging_buffer(slot, ctx, expected_u64, BufUse::TRANSFER_SRC, false)?;
            buf.write_host(ctx, pixels)?;
            uploads.push(FusedRtUpload {
                attachment_index: idx,
                image: t.image,
                old_layout: t.layout,
                width: t.width,
                height: t.height,
            });
        }
        Ok(uploads)
    }

    pub(super) fn prepare_fused_depth_stencil_uploads(
        &mut self,
        depth_format: MaxwellDepthFormat,
        initial_depth: Option<&[u8]>,
        depth_u24_high_byte_zeroed: bool,
        initial_stencil: Option<&[u8]>,
    ) -> Res<FusedDsUpload> {
        if (initial_depth.is_some() || initial_stencil.is_some())
            && self.sample_count.is_multisampled()
        {
            return Err(E::UnsupportedPacket("msaa_direct_transfer_unsupported"));
        }
        let (old_layout, image, width, height, emulated_d24) = {
            let d = self.depth_target.as_ref().ok_or_else(finished_err)?;
            (d.layout, d.image, d.width, d.height, d.emulated_d24_via_d32)
        };
        let mut depth_uploaded = false;
        let mut stencil_uploaded = false;
        if let Some(depth_bytes) = initial_depth {
            let d = self.depth_target.as_ref().ok_or_else(finished_err)?;
            let expected_u64 = validate_depth_upload_bytes(d, depth_format, depth_bytes.len())?;
            let host_bytes: std::borrow::Cow<'_, [u8]> = match depth_format {
                MaxwellDepthFormat::D32SfloatS8Uint => std::borrow::Cow::Borrowed(depth_bytes),
                MaxwellDepthFormat::D24UnormS8Uint => {
                    if emulated_d24 {
                        std::borrow::Cow::Owned(encode_u24_le_to_f32_le(depth_bytes))
                    } else if depth_u24_high_byte_zeroed {
                        std::borrow::Cow::Borrowed(depth_bytes)
                    } else {
                        let mut masked = depth_bytes.to_vec();
                        for chunk in masked.as_chunks_mut::<4>().0 {
                            chunk[3] = 0;
                        }
                        std::borrow::Cow::Owned(masked)
                    }
                }
            };
            let ctx = self.context.as_ref().ok_or_else(finished_err)?;
            let buf = ensure_staging_buffer(
                &mut self.depth_upload_staging,
                ctx,
                expected_u64,
                BufUse::TRANSFER_SRC,
                false,
            )?;
            buf.write_host(ctx, &host_bytes)?;
            depth_uploaded = true;
        }
        if let Some(stencil_bytes) = initial_stencil {
            let expected_u64 = u64::from(width)
                .checked_mul(u64::from(height))
                .ok_or(E::RecorderStateViolation("stencil_upload_size_mismatch"))?;
            let actual_u64 = u64::try_from(stencil_bytes.len())
                .map_err(|_| E::RecorderStateViolation("stencil_upload_size_mismatch"))?;
            if actual_u64 != expected_u64 {
                return Err(E::RecorderStateViolation("stencil_upload_size_mismatch"));
            }
            let ctx = self.context.as_ref().ok_or_else(finished_err)?;
            let buf = ensure_staging_buffer(
                &mut self.stencil_upload_staging,
                ctx,
                expected_u64,
                BufUse::TRANSFER_SRC,
                false,
            )?;
            buf.write_host(ctx, stencil_bytes)?;
            stencil_uploaded = true;
        }
        Ok(FusedDsUpload {
            depth_uploaded,
            stencil_uploaded,
            image,
            old_layout,
            width,
            height,
        })
    }

    pub(super) fn prepare_fused_texture_uploads(
        &mut self,
        textures: &[(ShaderStage, u32, Maxwell3dTextureUpload<'_>, u64)],
        heap: Option<&HeapDrawInput<'_>>,
        transient: &mut DrawTransient,
        transient_bound_keys: Option<&mut Vec<(u8, u32)>>,
        allow_chunked_flush: bool,
    ) -> Res<Vec<FusedTexUpload>> {
        let mut uploads = Vec::new();
        self.prepare_fused_texture_uploads_into(
            textures,
            heap,
            transient,
            transient_bound_keys,
            allow_chunked_flush,
            &mut uploads,
        )?;
        Ok(uploads)
    }

    #[expect(
        clippy::too_many_arguments,
        clippy::too_many_lines,
        reason = "plans all uploads of a draw directly from decoded texture banks with O(1) Arc bank skip"
    )]
    pub(super) fn prepare_resident_texture_uploads_into(
        &mut self,
        decoded_tex_banks: &[Option<Arc<[crate::maxwell_3d_sink::DecodedTexture2d]>>; 2],
        decoded_textures: &[crate::maxwell_3d_sink::DecodedTexture2d],
        heap: Option<&HeapDrawInput<'_>>,
        transient: &mut DrawTransient,
        mut transient_bound_keys: Option<&mut Vec<(u8, u32)>>,
        allow_chunked_flush: bool,
        uploads: &mut Vec<FusedTexUpload>,
    ) -> Res<bool> {
        uploads.clear();
        let mut chunk_bytes: u64 = 0;
        let mut has_texel_window = false;
        if let Some(heap) = heap
            && !heap.resident_only
        {
            self.retain_heap_bound_textures(heap);
        }
        for (bank_idx, opt_bank) in decoded_tex_banks.iter().enumerate() {
            let Some(bank) = opt_bank else {
                continue;
            };
            if bank.is_empty() {
                continue;
            }
            let bank_ptr_val = Arc::as_ptr(bank).cast::<()>() as usize;
            if let Some(cached) = self.last_norm_tex_banks[bank_idx]
                && cached.bank_ptr == bank_ptr_val
                && cached.evict_gen == self.resident_texture_evict_gen
                && (self.bound_textures.touched_since_bank(bank_idx) & cached.slot_mask) == 0
                && self
                    .resolved_norm_tex_banks
                    .get(cached.resolved_idx)
                    .and_then(Option::as_ref)
                    .is_some_and(|e| Arc::ptr_eq(&e.bank, bank))
            {
                continue;
            }
            // L2 direct-mapped resolved bank cache: skips ResidentTextureKey, resident_tex_l1,
            // and 100-byte sampler hashing when draws alternate between materials.
            let resolved_idx =
                (bank_ptr_val.wrapping_mul(0x9E37_79B9_7F4A_7C15_u64 as usize) >> 51)
                    & (super::RESOLVED_NORM_TEX_BANK_SLOTS - 1);
            if let Some(Some(entry)) = self.resolved_norm_tex_banks.get(resolved_idx)
                && Arc::ptr_eq(&entry.bank, bank)
                && entry.evict_gen == self.resident_texture_evict_gen
            {
                for &(st, sl, image, view, sampler) in entry.slots.iter() {
                    self.bound_textures
                        .set_resolved_fast(st, sl, image, view, sampler);
                }
                self.bound_textures.arm_bank_watch(bank_idx, entry.stage);
                self.last_norm_tex_banks[bank_idx] = Some(super::NormTexBankCacheEntry {
                    bank_ptr: bank_ptr_val,
                    resolved_idx,
                    slot_mask: entry.slot_mask,
                    evict_gen: entry.evict_gen,
                });
                continue;
            }
            let first_stage = bank[0].stage.as_u8();
            let mut same_stage = usize::from(first_stage) < 5;
            let mut slot_mask = 0u128;
            let mut bank_cacheable = true;
            let evict_before = self.resident_texture_evict_gen;
            for tex in bank.iter() {
                if tex.texel_window.is_some() {
                    has_texel_window = true;
                    bank_cacheable = false;
                }
                if tex.stage.as_u8() != first_stage
                    || tex.slot >= crate::maxwell_3d_state::MAX_TEXTURE_2D_SLOTS
                {
                    same_stage = false;
                } else {
                    slot_mask |= 1u128 << tex.slot;
                }
                let cached_ok = self.prepare_one_decoded_texture(
                    tex,
                    transient,
                    &mut transient_bound_keys,
                    allow_chunked_flush,
                    uploads,
                    &mut chunk_bytes,
                )?;
                bank_cacheable &= cached_ok;
            }
            if bank_cacheable && same_stage && evict_before == self.resident_texture_evict_gen {
                let mut resolved_slots = Vec::with_capacity(bank.len());
                let mut all_resolved = true;
                for tex in bank.iter() {
                    let st = tex.stage.as_u8();
                    let sl = tex.slot;
                    if let Some(bs) = self.bound_textures.get(&(st, sl))
                        && bs.buffer_view == vk::BufferView::null()
                        && bs.layout == Lay::SHADER_READ_ONLY_OPTIMAL
                    {
                        resolved_slots.push((st, sl, bs.image, bs.view, bs.sampler));
                    } else {
                        all_resolved = false;
                        break;
                    }
                }
                if all_resolved
                    && let Some(cache_slot) = self.resolved_norm_tex_banks.get_mut(resolved_idx)
                {
                    *cache_slot = Some(super::ResolvedNormTexBankEntry {
                        bank: Arc::clone(bank),
                        stage: first_stage,
                        slot_mask,
                        evict_gen: self.resident_texture_evict_gen,
                        slots: resolved_slots.into_boxed_slice(),
                    });
                    self.bound_textures.arm_bank_watch(bank_idx, first_stage);
                    self.last_norm_tex_banks[bank_idx] = Some(super::NormTexBankCacheEntry {
                        bank_ptr: bank_ptr_val,
                        resolved_idx,
                        slot_mask,
                        evict_gen: self.resident_texture_evict_gen,
                    });
                }
            }
        }
        for tex in decoded_textures {
            if tex.texel_window.is_some() {
                has_texel_window = true;
            }
            self.prepare_one_decoded_texture(
                tex,
                transient,
                &mut transient_bound_keys,
                allow_chunked_flush,
                uploads,
                &mut chunk_bytes,
            )?;
        }
        if let Some(heap) = heap {
            for (tic, upload, content_id) in heap.textures {
                self.prepare_one_texture_upload(
                    ShaderStage::Fragment,
                    0,
                    (HEAP_BIND_STAGE, *tic),
                    upload,
                    *content_id,
                    transient,
                    &mut transient_bound_keys,
                    allow_chunked_flush,
                    uploads,
                    &mut chunk_bytes,
                )?;
            }
        }
        Ok(has_texel_window)
    }

    #[inline]
    fn decoded_tex_to_upload(
        tex: &crate::maxwell_3d_sink::DecodedTexture2d,
    ) -> Maxwell3dTextureUpload<'_> {
        Maxwell3dTextureUpload {
            vk_format: tex.vk_format,
            is_bc: tex.is_bc,
            aspect: tex.aspect,
            target: tex.target,
            width: tex.width,
            height: tex.height,
            depth: tex.depth,
            array_layers: tex.array_layers,
            view_layers: tex.view_layers,
            mip_levels: tex.mip_levels,
            swizzle: tex.swizzle,
            mip_regions: &tex.mip_regions,
            data: &tex.pixels,
            astc_gpu_block_dims: tex.astc_gpu_block_dims,
            sampler: tex.sampler,
            is_texel_buffer: tex.is_texel_buffer,
            texel_window: tex.texel_window,
        }
    }

    /// Processes one [`DecodedTexture2d`], returning `true` when it resolved cleanly to a
    /// persistent resident `BoundTextureSlot` (`fast_hit: Some`) without uploading or adding
    /// transient keys.
    #[inline]
    fn prepare_one_decoded_texture(
        &mut self,
        tex: &crate::maxwell_3d_sink::DecodedTexture2d,
        transient: &mut DrawTransient,
        transient_bound_keys: &mut Option<&mut Vec<(u8, u32)>>,
        allow_chunked_flush: bool,
        uploads: &mut Vec<FusedTexUpload>,
        chunk_bytes: &mut u64,
    ) -> Res<bool> {
        let map_key = (tex.stage.as_u8(), tex.slot);
        if !tex.is_texel_buffer && tex.content_id != 0 {
            let res_key = ResidentTextureKey::from_fields(
                0,
                1,
                tex.content_id,
                tex.width,
                tex.height,
                tex.depth,
                tex.mip_levels,
                tex.array_layers,
                tex.vk_format,
                tex.target,
            );
            let (_, view_type, _) = tex_target_to_vk_types(tex.target);
            let view_key = ResidentImageViewKey {
                view_type,
                vk_format: tex.vk_format,
                aspect: tex.aspect,
                mip_levels: tex.mip_levels,
                array_layers: tex.view_layers,
                swizzle: tex.swizzle,
            };
            let want_fast = BoundTexFastHit {
                res_key,
                view_key,
                sampler: tex.sampler,
                evict_gen: self.resident_texture_evict_gen,
            };
            if let Some(bound_slot) = self.bound_textures.get(&map_key)
                && bound_slot.fast_hit == Some(want_fast)
            {
                return Ok(true);
            }
            let stage_slot_ok = matches!(
                tex.stage,
                ShaderStage::Vertex
                    | ShaderStage::TessControl
                    | ShaderStage::TessEval
                    | ShaderStage::Geometry
                    | ShaderStage::Task
                    | ShaderStage::Mesh
                    | ShaderStage::Fragment
            ) && tex.slot < crate::maxwell_3d_state::MAX_TEXTURE_2D_SLOTS;
            let sampler_ok = self.device_limits.sampler_mirror_clamp_to_edge
                || (!matches!(
                    tex.sampler.address_u,
                    crate::maxwell_3d_state::Maxwell3dAddressMode::MirrorClampToEdge
                ) && !matches!(
                    tex.sampler.address_v,
                    crate::maxwell_3d_state::Maxwell3dAddressMode::MirrorClampToEdge
                ) && !matches!(
                    tex.sampler.address_w,
                    crate::maxwell_3d_state::Maxwell3dAddressMode::MirrorClampToEdge
                ));
            let l1_idx = super::resident_tex_l1_idx(&res_key, &view_key);
            if stage_slot_ok
                && sampler_ok
                && let Some(Some(l1)) = self.resident_tex_l1.get(l1_idx)
                && l1.evict_gen == self.resident_texture_evict_gen
                && l1.res_key == res_key
                && l1.view_key == view_key
            {
                let image = l1.image;
                let view = l1.view;
                let sampler = self.get_or_create_sampler(tex.sampler)?;
                self.bound_textures.insert(
                    map_key,
                    crate::maxwell_3d_state::BoundTextureSlot {
                        image,
                        view,
                        buffer_view: vk::BufferView::null(),
                        sampler,
                        layout: Lay::SHADER_READ_ONLY_OPTIMAL,
                        fast_hit: Some(want_fast),
                    },
                );
                return Ok(true);
            }
        }
        let upload = Self::decoded_tex_to_upload(tex);
        self.prepare_one_texture_upload(
            tex.stage,
            tex.slot,
            map_key,
            &upload,
            tex.content_id,
            transient,
            transient_bound_keys,
            allow_chunked_flush,
            uploads,
            chunk_bytes,
        )
    }

    #[expect(
        clippy::too_many_lines,
        reason = "plans all uploads of a draw before recording any of them"
    )]
    pub(super) fn prepare_fused_texture_uploads_into(
        &mut self,
        textures: &[(ShaderStage, u32, Maxwell3dTextureUpload<'_>, u64)],
        heap: Option<&HeapDrawInput<'_>>,
        transient: &mut DrawTransient,
        mut transient_bound_keys: Option<&mut Vec<(u8, u32)>>,
        allow_chunked_flush: bool,
        uploads: &mut Vec<FusedTexUpload>,
    ) -> Res<()> {
        uploads.clear();
        let mut chunk_bytes: u64 = 0;
        if let Some(heap) = heap
            && !heap.resident_only
        {
            self.retain_heap_bound_textures(heap);
        }
        // Heap textures validate like a fragment slot and bind under `(HEAP_BIND_STAGE, tic)`.
        let heap_textures = heap.map_or(&[][..], |h| h.textures);
        let items = textures
            .iter()
            .map(|(stage, slot, upload, content_id)| {
                (*stage, *slot, (stage.as_u8(), *slot), upload, *content_id)
            })
            .chain(heap_textures.iter().map(|(tic, upload, content_id)| {
                (
                    ShaderStage::Fragment,
                    0,
                    (HEAP_BIND_STAGE, *tic),
                    upload,
                    *content_id,
                )
            }));
        for (stage, slot, map_key, upload, content_id) in items {
            self.prepare_one_texture_upload(
                stage,
                slot,
                map_key,
                upload,
                content_id,
                transient,
                &mut transient_bound_keys,
                allow_chunked_flush,
                uploads,
                &mut chunk_bytes,
            )?;
        }
        Ok(())
    }

    #[expect(
        clippy::too_many_arguments,
        clippy::too_many_lines,
        reason = "plans upload/cache binding for one texture slot"
    )]
    fn prepare_one_texture_upload(
        &mut self,
        stage: ShaderStage,
        slot: u32,
        map_key: (u8, u32),
        upload: &Maxwell3dTextureUpload<'_>,
        content_id: u64,
        transient: &mut DrawTransient,
        transient_bound_keys: &mut Option<&mut Vec<(u8, u32)>>,
        allow_chunked_flush: bool,
        uploads: &mut Vec<FusedTexUpload>,
        chunk_bytes: &mut u64,
    ) -> Res<bool> {
        const TEX_CHUNK_MAX_COUNT: usize = 128;
        const TEX_CHUNK_MAX_BYTES: u64 = 48 * 1024 * 1024;
        const TEX_UPLOAD_ALIGN: u64 = 256;
        let host_flags = Mpf::HOST_VISIBLE.bitor(Mpf::HOST_COHERENT);
        {
            if upload.is_texel_buffer {
                let ctx = self.context.as_ref().ok_or_else(finished_err)?;
                let buffer_view = if let Some(window) = upload.texel_window {
                    let view = window.view(ctx, &mut self.resident_ssbos, upload.vk_format)?;
                    transient.buffer_views.push(view);
                    view
                } else {
                    let metadata_only = upload.data.is_empty() && upload.mip_regions.is_empty();
                    self.texel_buffers.view(
                        ctx,
                        &TexelBufferUse {
                            binding: slot,
                            format: upload.vk_format,
                            texels: upload.data,
                            only_width: metadata_only.then_some(upload.width),
                            content_id,
                        },
                        &self.perf.texel_buffers,
                        &mut transient.compute_texel_buffers,
                    )?
                };
                if let Some(keys) = transient_bound_keys.as_deref_mut() {
                    keys.push(map_key);
                }
                self.bound_textures.insert(
                    map_key,
                    crate::maxwell_3d_state::BoundTextureSlot {
                        image: vk::Image::null(),
                        view: vk::ImageView::null(),
                        buffer_view,
                        sampler: vk::Sampler::null(),
                        layout: Lay::UNDEFINED,
                        fast_hit: None,
                    },
                );
                return Ok(false);
            }
            let res_key = ResidentTextureKey::from_upload(0, 1, content_id, upload);
            let (_, view_type, _) = tex_target_to_vk_types(upload.target);
            let view_key = ResidentImageViewKey {
                view_type,
                vk_format: upload.vk_format,
                aspect: upload.aspect,
                mip_levels: upload.mip_levels,
                array_layers: upload.view_layers,
                swizzle: upload.swizzle,
            };
            let want_fast = BoundTexFastHit {
                res_key,
                view_key,
                sampler: upload.sampler,
                evict_gen: self.resident_texture_evict_gen,
            };
            if content_id != 0
                && let Some(bound_slot) = self.bound_textures.get(&map_key)
                && bound_slot.fast_hit == Some(want_fast)
            {
                return Ok(true);
            }
            let stage_slot_ok = matches!(
                stage,
                ShaderStage::Vertex
                    | ShaderStage::TessControl
                    | ShaderStage::TessEval
                    | ShaderStage::Geometry
                    | ShaderStage::Task
                    | ShaderStage::Mesh
                    | ShaderStage::Fragment
            ) && slot < crate::maxwell_3d_state::MAX_TEXTURE_2D_SLOTS;
            let sampler_ok = self.device_limits.sampler_mirror_clamp_to_edge
                || (!matches!(
                    upload.sampler.address_u,
                    crate::maxwell_3d_state::Maxwell3dAddressMode::MirrorClampToEdge
                ) && !matches!(
                    upload.sampler.address_v,
                    crate::maxwell_3d_state::Maxwell3dAddressMode::MirrorClampToEdge
                ) && !matches!(
                    upload.sampler.address_w,
                    crate::maxwell_3d_state::Maxwell3dAddressMode::MirrorClampToEdge
                ));
            let l1_idx = super::resident_tex_l1_idx(&res_key, &view_key);
            if content_id != 0
                && stage_slot_ok
                && sampler_ok
                && let Some(Some(l1)) = self.resident_tex_l1.get(l1_idx)
                && l1.evict_gen == self.resident_texture_evict_gen
                && l1.res_key == res_key
                && l1.view_key == view_key
            {
                let image = l1.image;
                let view = l1.view;
                let sampler = self.get_or_create_sampler(upload.sampler)?;
                self.bound_textures.insert(
                    map_key,
                    crate::maxwell_3d_state::BoundTextureSlot {
                        image,
                        view,
                        buffer_view: vk::BufferView::null(),
                        sampler,
                        layout: Lay::SHADER_READ_ONLY_OPTIMAL,
                        fast_hit: Some(want_fast),
                    },
                );
                return Ok(true);
            }
            Self::validate_texture_upload(stage, slot, upload, &self.device_limits)?;
            let sampler = self.get_or_create_sampler(upload.sampler)?;
            if content_id != 0
                && let Some(entry) = self.resident_textures.get_mut(&res_key)
            {
                self.resident_texture_seq = self.resident_texture_seq.saturating_add(1);
                entry.last_used = self.resident_texture_seq;
                let ctx = self.context.as_ref().ok_or_else(finished_err)?;
                let (_, dev) = dev_handles(ctx)?;
                let view = entry.image.get_or_create_view(dev, view_key)?;
                let image = entry.image.image;
                if let Some(l1_slot) = self.resident_tex_l1.get_mut(l1_idx) {
                    *l1_slot = Some(super::ResidentTexL1Entry {
                        res_key,
                        view_key,
                        evict_gen: self.resident_texture_evict_gen,
                        image,
                        view,
                    });
                }
                self.bound_textures.insert(
                    map_key,
                    crate::maxwell_3d_state::BoundTextureSlot {
                        image,
                        view,
                        buffer_view: vk::BufferView::null(),
                        sampler,
                        layout: Lay::SHADER_READ_ONLY_OPTIMAL,
                        fast_hit: Some(want_fast),
                    },
                );
                return Ok(true);
            }
            if content_id != 0
                && let Some((_, pending_tex)) = transient
                    .pending_textures
                    .iter_mut()
                    .find(|(k, _)| *k == res_key)
            {
                let ctx = self.context.as_ref().ok_or_else(finished_err)?;
                let (_, dev) = dev_handles(ctx)?;
                let view = pending_tex.get_or_create_view(dev, view_key)?;
                let image = pending_tex.image;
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
                return Ok(false);
            }
            if upload.data.is_empty() != upload.mip_regions.is_empty() {
                return Err(E::ReadbackError(format!(
                    "invalid_maxwell_texture_upload: cid={content_id} data_len={} mips={} dims={}x{}x{} layers={} fmt={:?} target={:?} res_cnt={} res_mib={}",
                    upload.data.len(),
                    upload.mip_regions.len(),
                    upload.width,
                    upload.height,
                    upload.depth,
                    upload.array_layers,
                    upload.vk_format,
                    upload.target,
                    self.resident_textures.len(),
                    self.resident_texture_bytes / (1024 * 1024),
                )));
            }
            let metadata_only = upload.data.is_empty() && upload.mip_regions.is_empty();
            let data_len = u64::try_from(upload.data.len())
                .map_err(|_| E::RecorderStateViolation("invalid_maxwell_texture_upload"))?;
            let arena_full = allow_chunked_flush
                && !metadata_only
                && data_len <= 16 * 1024 * 1024
                && !self.upload_arena.has_room(data_len, TEX_UPLOAD_ALIGN);
            if allow_chunked_flush
                && !uploads.is_empty()
                && (uploads.len() >= TEX_CHUNK_MAX_COUNT
                    || (*chunk_bytes).saturating_add(data_len) > TEX_CHUNK_MAX_BYTES
                    || arena_full)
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
                        uploads,
                        transient,
                    )?;
                    if uploads.iter().any(|u| u.astc_gpu_block_dims.is_some()) {
                        self.reset_bound_compute_state();
                    }
                }
                uploads.clear();
                *chunk_bytes = 0;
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
            let (tex, view, staging_pair, owned_staging) = {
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
                if metadata_only {
                    (tex, view, None, None)
                } else {
                    let staged = if allow_chunked_flush && data_len <= 16 * 1024 * 1024 {
                        self.upload_arena.stage(ctx, upload.data, TEX_UPLOAD_ALIGN)
                    } else {
                        None
                    };
                    if let Some((buf, off)) = staged {
                        (tex, view, Some((buf, off)), None)
                    } else {
                        let buf = match VkBufferEntry::create(
                            ctx,
                            data_len,
                            BufUse::TRANSFER_SRC.bitor(BufUse::STORAGE_BUFFER),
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
                        let vk_buf = buf.buffer;
                        (tex, view, Some((vk_buf, 0)), Some(buf))
                    }
                }
            };
            let image = tex.image;
            if let Some(buf) = owned_staging {
                transient.tex_stagings.push(buf);
            }
            *chunk_bytes = (*chunk_bytes).saturating_add(data_len);
            if content_id != 0 {
                transient.pending_textures.push((res_key, tex));
            } else {
                transient.transient_textures.push(tex);
                if let Some(keys) = transient_bound_keys.as_deref_mut() {
                    keys.push(map_key);
                }
            }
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
            uploads.push(FusedTexUpload {
                image,
                staging: staging_pair,
                aspect: upload.aspect,
                mip_levels: upload.mip_levels,
                array_layers: upload.array_layers,
                mip_regions: Arc::from(upload.mip_regions),
                astc_gpu_block_dims: upload.astc_gpu_block_dims,
            });
        }
        Ok(false)
    }

    pub(super) fn prepare_fused_readback_plan(
        &mut self,
        req: &FusedDrawRequest<'_>,
        native_1x: bool,
        depth_initialized: bool,
        stencil_initialized: bool,
    ) -> Res<FusedReadbackPlan> {
        if !native_1x {
            return Ok(FusedReadbackPlan {
                color_targets: Vec::new(),
                depth_rb: None,
                stencil_rb: None,
            });
        }
        if (req.readback_color_count > 0 || req.readback_depth || req.readback_stencil)
            && self.sample_count.is_multisampled()
        {
            return Err(E::UnsupportedPacket("msaa_direct_transfer_unsupported"));
        }
        if self.rt_readback_staging.len() < req.readback_color_count {
            self.rt_readback_staging
                .resize_with(req.readback_color_count, || None);
        }
        let ctx = self.context.as_ref().ok_or_else(finished_err)?;
        let mut color_targets = Vec::with_capacity(req.readback_color_count);
        for idx in 0..req.readback_color_count {
            let t = self.targets.get(idx).ok_or_else(finished_err)?;
            let rb_err = || E::ReadbackError(String::from("readback_size_overflow"));
            let rb_u64 = u64::from(t.width)
                .checked_mul(u64::from(t.height))
                .and_then(|px| px.checked_mul(u64::from(t.rt_format.bytes_per_pixel())))
                .ok_or_else(rb_err)?;
            let rb_usize = usize::try_from(rb_u64).map_err(|_| rb_err())?;
            let slot = self
                .rt_readback_staging
                .get_mut(idx)
                .ok_or_else(finished_err)?;
            let _ = ensure_staging_buffer(slot, ctx, rb_u64, BufUse::TRANSFER_DST, true)?;
            color_targets.push((idx, rb_u64, rb_usize));
        }
        let depth_rb = if req.readback_depth {
            let d = self.depth_target.as_ref().ok_or_else(finished_err)?;
            if d.format != req.depth_format {
                return Err(E::RecorderStateViolation("depth_format_mismatch"));
            }
            if !depth_initialized {
                return Err(E::RecorderStateViolation("readback_uninitialized_depth"));
            }
            let rb_err = || E::ReadbackError(String::from("depth_readback_size_overflow"));
            let rb_u64 = u64::from(d.width)
                .checked_mul(u64::from(d.height))
                .and_then(|px| px.checked_mul(4))
                .ok_or_else(rb_err)?;
            let rb_usize = usize::try_from(rb_u64).map_err(|_| rb_err())?;
            let _ = ensure_staging_buffer(
                &mut self.depth_readback_staging,
                ctx,
                rb_u64,
                BufUse::TRANSFER_DST,
                true,
            )?;
            Some((rb_u64, rb_usize))
        } else {
            None
        };
        let stencil_rb = if req.readback_stencil {
            let d = self.depth_target.as_ref().ok_or_else(finished_err)?;
            if !stencil_initialized {
                return Err(E::RecorderStateViolation("readback_uninitialized_stencil"));
            }
            let rb_err = || E::ReadbackError(String::from("stencil_readback_size_overflow"));
            let rb_u64 = u64::from(d.width)
                .checked_mul(u64::from(d.height))
                .ok_or_else(rb_err)?;
            let rb_usize = usize::try_from(rb_u64).map_err(|_| rb_err())?;
            let _ = ensure_staging_buffer(
                &mut self.stencil_readback_staging,
                ctx,
                rb_u64,
                BufUse::TRANSFER_DST,
                true,
            )?;
            Some((rb_u64, rb_usize))
        } else {
            None
        };
        Ok(FusedReadbackPlan {
            color_targets,
            depth_rb,
            stencil_rb,
        })
    }

    pub(super) fn prepare_fused_descriptors(
        &mut self,
        req: &FusedDrawRequest<'_>,
        pipe: Option<&Maxwell3dVkPipeline>,
        prepared_ib: Option<&[u8]>,
        transient: &mut DrawTransient,
    ) -> Res<Option<PreparedSet0>> {
        let Some(p) = pipe else {
            return Ok(None);
        };
        let host_flags = Mpf::HOST_VISIBLE.bitor(Mpf::HOST_COHERENT);
        let max_ubo_range = self.device_limits.max_uniform_buffer_range;
        let ubo_offset_align = self.device_limits.effective_ubo_offset_align();
        let min_ssbo_align = u64::from(self.device_limits.effective_ssbo_offset_align());
        let reusable_pool = self.reusable_desc_pool;
        let ctx = self.context.as_ref().ok_or_else(finished_err)?;
        let (_, dev) = dev_handles(ctx)?;
        let arena = &mut self.upload_arena;
        upload_transient_vertex_buffers(
            ctx,
            req.desc.vertex_layout,
            req.desc.vertex_buffers,
            host_flags,
            arena,
            transient,
        )?;
        if let Some(ib_bytes) = prepared_ib {
            let (buf, offset) = alloc_transient_buffer(
                ctx,
                arena,
                ib_bytes,
                GEOMETRY_UPLOAD_ALIGN,
                BufUse::INDEX_BUFFER,
                host_flags,
                transient,
            )?;
            transient.ib = Some((buf, offset));
        }
        prepare_descriptors(
            ctx,
            dev,
            p,
            CbufSlices::Raw(req.desc.cbufs),
            &[],
            req.ssbos,
            req.shared_ssbos,
            req.storage_images,
            &[],
            &self.bound_textures,
            max_ubo_range,
            ubo_offset_align,
            min_ssbo_align,
            arena,
            None,
            reusable_pool,
            vk::DescriptorPool::null(),
            false,
            transient,
            &mut self.resident_ssbos,
            None,
            None,
            None,
            None,
            None,
            None,
            &mut self.desc_prep_scratch,
        )
    }

    pub(super) fn record_fused_rt_and_ds_uploads(
        &self,
        dev: &ash::Device,
        cb: vk::CommandBuffer,
        rt_uploads: &[FusedRtUpload],
        ds_upload: &FusedDsUpload,
    ) -> Res<Lay> {
        for up in rt_uploads {
            let staging = self
                .rt_upload_staging
                .get(up.attachment_index)
                .and_then(|s| s.as_ref())
                .ok_or_else(finished_err)?;
            cmd_image_barrier(dev, cb, up.image, up.old_layout, Lay::TRANSFER_DST_OPTIMAL)?;
            let copy = [vk::BufferImageCopy::default()
                .image_subresource(COLOR_LAYERS)
                .image_extent(vk::Extent3D {
                    width: up.width,
                    height: up.height,
                    depth: 1,
                })];
            // SAFETY: `staging.buffer` holds the exact color target byte size and `up.image` is in `TRANSFER_DST_OPTIMAL`.
            unsafe {
                dev.cmd_copy_buffer_to_image(
                    cb,
                    staging.buffer,
                    up.image,
                    Lay::TRANSFER_DST_OPTIMAL,
                    &copy,
                );
            }
            cmd_image_barrier(
                dev,
                cb,
                up.image,
                Lay::TRANSFER_DST_OPTIMAL,
                Lay::COLOR_ATTACHMENT_OPTIMAL,
            )?;
        }
        let mut cur_depth_layout = ds_upload.old_layout;
        if ds_upload.depth_uploaded {
            let staging = self
                .depth_upload_staging
                .as_ref()
                .ok_or_else(finished_err)?;
            cmd_depth_barrier(
                dev,
                cb,
                ds_upload.image,
                cur_depth_layout,
                Lay::TRANSFER_DST_OPTIMAL,
            )?;
            cur_depth_layout = Lay::TRANSFER_DST_OPTIMAL;
            let copy = [vk::BufferImageCopy::default()
                .image_subresource(DEPTH_LAYERS)
                .image_extent(vk::Extent3D {
                    width: ds_upload.width,
                    height: ds_upload.height,
                    depth: 1,
                })];
            // SAFETY: `staging.buffer` holds the exact depth aspect byte size and `ds_upload.image` is in `TRANSFER_DST_OPTIMAL`.
            unsafe {
                dev.cmd_copy_buffer_to_image(
                    cb,
                    staging.buffer,
                    ds_upload.image,
                    Lay::TRANSFER_DST_OPTIMAL,
                    &copy,
                );
            }
        }
        if ds_upload.stencil_uploaded {
            let staging = self
                .stencil_upload_staging
                .as_ref()
                .ok_or_else(finished_err)?;
            if cur_depth_layout != Lay::TRANSFER_DST_OPTIMAL {
                cmd_depth_barrier(
                    dev,
                    cb,
                    ds_upload.image,
                    cur_depth_layout,
                    Lay::TRANSFER_DST_OPTIMAL,
                )?;
                cur_depth_layout = Lay::TRANSFER_DST_OPTIMAL;
            }
            let copy = [vk::BufferImageCopy::default()
                .image_subresource(STENCIL_LAYERS)
                .image_extent(vk::Extent3D {
                    width: ds_upload.width,
                    height: ds_upload.height,
                    depth: 1,
                })];
            // SAFETY: `staging.buffer` holds the exact stencil aspect byte size and `ds_upload.image` is in `TRANSFER_DST_OPTIMAL`.
            unsafe {
                dev.cmd_copy_buffer_to_image(
                    cb,
                    staging.buffer,
                    ds_upload.image,
                    Lay::TRANSFER_DST_OPTIMAL,
                    &copy,
                );
            }
        }
        if cur_depth_layout == Lay::TRANSFER_DST_OPTIMAL {
            cmd_depth_barrier(
                dev,
                cb,
                ds_upload.image,
                Lay::TRANSFER_DST_OPTIMAL,
                Lay::DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
            )?;
            cur_depth_layout = Lay::DEPTH_STENCIL_ATTACHMENT_OPTIMAL;
        }
        Ok(cur_depth_layout)
    }

    pub(super) fn record_fused_tex_uploads(
        astc_gpu: &mut Option<crate::astc_gpu::AstcGpuTranscoder>,
        ctx: &VkHeadlessContext,
        dev: &ash::Device,
        cb: vk::CommandBuffer,
        tex_uploads: &[FusedTexUpload],
        transient: &mut DrawTransient,
    ) -> Res<()> {
        let mut astc_items: Vec<crate::astc_gpu::AstcGpuUploadItem<'_>> = Vec::new();
        let mut plain: Vec<(&FusedTexUpload, vk::Buffer, u64)> = Vec::new();
        // All images change layout together: the card stands still at every barrier, and a scene
        // that comes in brings thousands of textures.
        let mut before = ImageBarriers::default();
        let mut after = ImageBarriers::default();
        for up in tex_uploads {
            let full_range = vk::ImageSubresourceRange {
                aspect_mask: up.aspect,
                base_mip_level: 0,
                level_count: up.mip_levels,
                base_array_layer: 0,
                layer_count: up.array_layers,
            };
            let Some((staging_buf, staging_off)) = up.staging else {
                // Metadata-only (`TXQ` query-only) image: transition directly without staging copy.
                before.push(
                    up.image,
                    full_range,
                    Lay::UNDEFINED,
                    Lay::SHADER_READ_ONLY_OPTIMAL,
                );
                continue;
            };
            if let Some(block_dims) = up.astc_gpu_block_dims {
                astc_items.push(crate::astc_gpu::AstcGpuUploadItem {
                    dst_image: up.image,
                    staging_buf,
                    staging_off,
                    aspect: up.aspect,
                    mip_levels: up.mip_levels,
                    array_layers: up.array_layers,
                    block_dims,
                    mip_regions: &up.mip_regions,
                });
                continue;
            }
            before.push(
                up.image,
                full_range,
                Lay::UNDEFINED,
                Lay::TRANSFER_DST_OPTIMAL,
            );
            after.push(
                up.image,
                full_range,
                Lay::TRANSFER_DST_OPTIMAL,
                Lay::SHADER_READ_ONLY_OPTIMAL,
            );
            plain.push((up, staging_buf, staging_off));
        }
        before.record(dev, cb);
        for (up, staging_buf, staging_off) in plain {
            let copies: Vec<vk::BufferImageCopy> = up
                .mip_regions
                .iter()
                .map(|r| {
                    vk::BufferImageCopy::default()
                        .buffer_offset(staging_off.saturating_add(r.buffer_offset))
                        .buffer_row_length(r.buffer_row_length)
                        .buffer_image_height(r.buffer_image_height)
                        .image_subresource(vk::ImageSubresourceLayers {
                            aspect_mask: up.aspect,
                            mip_level: r.mip_level,
                            base_array_layer: 0,
                            layer_count: up.array_layers,
                        })
                        .image_extent(vk::Extent3D {
                            width: r.width,
                            height: r.height,
                            depth: r.depth,
                        })
                })
                .collect();
            // SAFETY: `staging_buf` holds all mip regions at `staging_off` and `up.image` is `TRANSFER_DST_OPTIMAL`.
            unsafe {
                dev.cmd_copy_buffer_to_image(
                    cb,
                    staging_buf,
                    up.image,
                    Lay::TRANSFER_DST_OPTIMAL,
                    &copies,
                );
            }
        }
        after.record(dev, cb);
        if !astc_items.is_empty() {
            let transcoder = match astc_gpu {
                Some(t) => t,
                None => astc_gpu.insert(crate::astc_gpu::AstcGpuTranscoder::new(ctx)?),
            };
            transcoder.record_batch(
                ctx,
                dev,
                cb,
                &astc_items,
                &mut transient.feedback_images,
                &mut transient.tex_stagings,
                &mut transient.extra_desc_pools,
            )?;
        }
        Ok(())
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "records dynamic rendering pass and draw commands in the fused command buffer"
    )]
    pub(super) fn record_fused_rendering_pass(
        &self,
        depth_bias_ctrl: Option<&ash::ext::depth_bias_control::Device>,
        tfb_dev: Option<&ash::ext::transform_feedback::Device>,
        mesh_dev: Option<&ash::ext::mesh_shader::Device>,
        dev: &ash::Device,
        cb: vk::CommandBuffer,
        req: &FusedDrawRequest<'_>,
        pipe: &Maxwell3dVkPipeline,
        desc_set: Option<PreparedSet0>,
        transient: &DrawTransient,
        vk_vp: vk::Viewport,
        vk_sc: vk::Rect2D,
        depth_bias: (f32, f32, f32),
        force_unorm_depth_bias: bool,
        depth_layout: Lay,
        depth_initialized: bool,
        stencil_initialized: bool,
    ) -> Res<()> {
        let t0 = self.targets.first().ok_or_else(finished_err)?;
        let (width, height) = (t0.width, t0.height);
        let mut color_atts = Vec::with_capacity(self.targets.len());
        for (idx, t) in self.targets.iter().enumerate() {
            if idx >= req.initial_rt_pixels.len() {
                cmd_image_barrier(dev, cb, t.image, t.layout, Lay::COLOR_ATTACHMENT_OPTIMAL)?;
            }
            color_atts.push(
                vk::RenderingAttachmentInfo::default()
                    .image_view(t.view)
                    .image_layout(Lay::COLOR_ATTACHMENT_OPTIMAL)
                    .load_op(vk::AttachmentLoadOp::LOAD)
                    .store_op(vk::AttachmentStoreOp::STORE),
            );
        }
        let d = self.depth_target.as_ref().ok_or_else(finished_err)?;
        if depth_layout != Lay::DEPTH_STENCIL_ATTACHMENT_OPTIMAL {
            cmd_depth_barrier_to_attachment(dev, cb, d.image, depth_layout);
        }
        record_storage_images_upload(dev, cb, &transient.storage_images);
        let (depth_load_op, depth_store_op) = depth_attachment_ops(depth_initialized);
        let depth_att = vk::RenderingAttachmentInfo::default()
            .image_view(d.view)
            .image_layout(Lay::DEPTH_STENCIL_ATTACHMENT_OPTIMAL)
            .load_op(depth_load_op)
            .store_op(depth_store_op);
        let (stencil_load_op, stencil_store_op) = depth_attachment_ops(stencil_initialized);
        let stencil_att = vk::RenderingAttachmentInfo::default()
            .image_view(d.view)
            .image_layout(Lay::DEPTH_STENCIL_ATTACHMENT_OPTIMAL)
            .load_op(stencil_load_op)
            .store_op(stencil_store_op);
        let area = vk::Rect2D::default().extent(vk::Extent2D { width, height });
        let info = if req.desc.rasterizer_state.rasterizer_discard_enable {
            vk::RenderingInfo::default()
                .render_area(area)
                .layer_count(1)
        } else {
            vk::RenderingInfo::default()
                .render_area(area)
                .layer_count(1)
                .color_attachments(&color_atts)
                .depth_attachment(&depth_att)
                .stencil_attachment(&stencil_att)
        };
        // SAFETY: `dev` has `dynamicRendering` enabled and all attachment views are in `COLOR_ATTACHMENT_OPTIMAL`.
        unsafe { dev.cmd_begin_rendering(cb, &info) };
        // SAFETY: `cb` is inside dynamic rendering and `pipe.pipeline` belongs to `dev`.
        unsafe { dev.cmd_bind_pipeline(cb, vk::PipelineBindPoint::GRAPHICS, pipe.pipeline) };
        // SAFETY: `cb` is recording and pipeline enables `DynamicState::VIEWPORT`.
        unsafe { dev.cmd_set_viewport(cb, 0, &[vk_vp]) };
        // SAFETY: `cb` is recording and pipeline enables `DynamicState::SCISSOR`.
        unsafe { dev.cmd_set_scissor(cb, 0, &[vk_sc]) };
        // SAFETY: `cb` is recording and pipeline enables `DynamicState::BLEND_CONSTANTS`.
        unsafe { dev.cmd_set_blend_constants(cb, &self.blend_constants) };
        cmd_set_depth_bias_with_repr(depth_bias_ctrl, dev, cb, depth_bias, force_unorm_depth_bias);
        if let Some(bounds) = req.desc.depth_state.dynamic_bounds() {
            cmd_set_depth_bounds(dev, cb, bounds);
        }
        if let Some(prep) = desc_set {
            // SAFETY: `prep.set` was allocated from `transient.desc_pool` matching `pipe.pipeline_layout`.
            unsafe {
                dev.cmd_bind_descriptor_sets(
                    cb,
                    vk::PipelineBindPoint::GRAPHICS,
                    pipe.pipeline_layout,
                    0,
                    &[prep.set],
                    prep.dynamic_offsets(&self.desc_prep_scratch),
                );
            }
        }
        bind_bindless_heap(dev, cb, pipe, self.bindless_heap.as_ref());
        for &(binding, buf, offset, size_bytes) in &transient.vbs {
            // SAFETY: `buf` belongs to `dev` and covers `size_bytes` at `offset` for `binding`.
            unsafe {
                dev.cmd_bind_vertex_buffers2(
                    cb,
                    binding,
                    &[buf],
                    &[offset],
                    Some(&[size_bytes]),
                    None,
                );
            }
        }
        if let Some(ref xfb) = transient.xfb {
            let tfb = tfb_dev.ok_or(E::UnsupportedDeviceFeature("VK_EXT_transform_feedback"))?;
            cmd_begin_xfb(tfb, cb, xfb);
        }
        let draw_res = record_draw_invocation(dev, cb, pipe, req.kind, transient, mesh_dev);
        if let Some(ref xfb) = transient.xfb {
            let tfb = tfb_dev.ok_or(E::UnsupportedDeviceFeature("VK_EXT_transform_feedback"))?;
            cmd_end_xfb(tfb, cb, xfb);
        }
        draw_res?;
        // SAFETY: Dynamic rendering pass was opened in this function.
        unsafe { dev.cmd_end_rendering(cb) };
        cmd_ssbo_write_barrier_if_needed(dev, cb, &transient.ssbos);
        record_storage_images_readback(dev, cb, &transient.storage_images);
        if let Some(ref xfb) = transient.xfb {
            cmd_xfb_host_barrier(dev, cb, xfb);
        }
        Ok(())
    }

    pub(super) fn record_fused_readbacks_in_cb(
        &self,
        dev: &ash::Device,
        cb: vk::CommandBuffer,
        plan: &FusedReadbackPlan,
        depth_layout: Lay,
        drew: bool,
        uploaded_rt_count: usize,
    ) -> Res<()> {
        for &(idx, rb_u64, _) in &plan.color_targets {
            let t = self.targets.get(idx).ok_or_else(finished_err)?;
            let staging = self
                .rt_readback_staging
                .get(idx)
                .and_then(|s| s.as_ref())
                .ok_or_else(finished_err)?;
            let cur_layout = if drew || idx < uploaded_rt_count {
                Lay::COLOR_ATTACHMENT_OPTIMAL
            } else {
                t.layout
            };
            cmd_image_barrier(dev, cb, t.image, cur_layout, Lay::TRANSFER_SRC_OPTIMAL)?;
            let copy = [vk::BufferImageCopy::default()
                .image_subresource(COLOR_LAYERS)
                .image_extent(vk::Extent3D {
                    width: t.width,
                    height: t.height,
                    depth: 1,
                })];
            // SAFETY: `t.image` is single-sample in `TRANSFER_SRC_OPTIMAL` and `staging.size_bytes >= rb_u64`.
            unsafe {
                dev.cmd_copy_image_to_buffer(
                    cb,
                    t.image,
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
        if plan.depth_rb.is_some() || plan.stencil_rb.is_some() {
            let d = self.depth_target.as_ref().ok_or_else(finished_err)?;
            cmd_depth_barrier(dev, cb, d.image, depth_layout, Lay::TRANSFER_SRC_OPTIMAL)?;
            if let Some((rb_u64, _)) = plan.depth_rb {
                let staging = self
                    .depth_readback_staging
                    .as_ref()
                    .ok_or_else(finished_err)?;
                let copy = [vk::BufferImageCopy::default()
                    .image_subresource(DEPTH_LAYERS)
                    .image_extent(vk::Extent3D {
                        width: d.width,
                        height: d.height,
                        depth: 1,
                    })];
                // SAFETY: `d.image` is single-sample in `TRANSFER_SRC_OPTIMAL` and `staging.size_bytes >= rb_u64`.
                unsafe {
                    dev.cmd_copy_image_to_buffer(
                        cb,
                        d.image,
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
            if let Some((rb_u64, _)) = plan.stencil_rb {
                let staging = self
                    .stencil_readback_staging
                    .as_ref()
                    .ok_or_else(finished_err)?;
                let copy = [vk::BufferImageCopy::default()
                    .image_subresource(STENCIL_LAYERS)
                    .image_extent(vk::Extent3D {
                        width: d.width,
                        height: d.height,
                        depth: 1,
                    })];
                // SAFETY: `d.image` is single-sample in `TRANSFER_SRC_OPTIMAL` and `staging.size_bytes >= rb_u64`.
                unsafe {
                    dev.cmd_copy_image_to_buffer(
                        cb,
                        d.image,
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
        }
        Ok(())
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "updates tracked target/depth layouts and initialization flags after fused submit"
    )]
    #[expect(
        clippy::fn_params_excessive_bools,
        reason = "post-submit target and depth/stencil layout state flags"
    )]
    pub(super) fn update_fused_target_layouts(
        &mut self,
        uploaded_rt_count: usize,
        drew: bool,
        native_1x: bool,
        readback_color_count: usize,
        depth_initialized: bool,
        stencil_initialized: bool,
        final_depth_layout: Lay,
    ) {
        for (idx, t) in self.targets.iter_mut().enumerate() {
            if idx < uploaded_rt_count {
                t.initialized = true;
            }
            if native_1x && idx < readback_color_count {
                t.layout = Lay::TRANSFER_SRC_OPTIMAL;
            } else if drew || idx < uploaded_rt_count {
                t.layout = Lay::COLOR_ATTACHMENT_OPTIMAL;
            }
        }
        if let Some(d) = self.depth_target.as_mut() {
            d.initialized = depth_initialized;
            d.stencil_initialized = stencil_initialized;
            d.layout = final_depth_layout;
        }
    }

    pub(super) fn collect_fused_readbacks(
        &mut self,
        req: &mut FusedDrawRequest<'_>,
        transient: &DrawTransient,
        plan: &FusedReadbackPlan,
        native_1x: bool,
        zero_draw: bool,
    ) -> Res<FusedDrawOutput> {
        let (ssbo_readbacks, storage_image_readbacks, xfb_readbacks) = if zero_draw {
            (Vec::new(), Vec::new(), Vec::new())
        } else {
            (
                self.readback_writable_ssbos(&transient.ssbos)?,
                self.readback_writable_storage_images(&transient.storage_images)?,
                self.readback_transient_xfb(transient.xfb.as_ref())?,
            )
        };
        if !native_1x {
            let mut color_raw = Vec::with_capacity(req.readback_color_count);
            for idx in 0..req.readback_color_count {
                color_raw.push(self.readback_color_raw_at(idx)?);
            }
            let depth = if req.readback_depth {
                Some(match req.depth_format {
                    MaxwellDepthFormat::D32SfloatS8Uint => self.readback_depth_f32()?,
                    MaxwellDepthFormat::D24UnormS8Uint => self.readback_depth_u24()?,
                })
            } else {
                None
            };
            let stencil = if req.readback_stencil {
                Some(self.readback_stencil_u8()?)
            } else {
                None
            };
            return Ok(FusedDrawOutput {
                color_raw,
                depth,
                stencil,
                ssbo_readbacks,
                storage_image_readbacks,
                xfb_readbacks,
            });
        }
        let _ctx = self.context.as_ref().ok_or_else(finished_err)?;
        let mut rt_bufs_iter = std::mem::take(&mut req.readback_rt_bufs).into_iter();
        let mut color_raw = Vec::with_capacity(plan.color_targets.len());
        for &(idx, _, rb_usize) in &plan.color_targets {
            let staging = self
                .rt_readback_staging
                .get(idx)
                .and_then(|s| s.as_ref())
                .ok_or_else(finished_err)?;
            let mut buf = rt_bufs_iter.next().unwrap_or_default();
            staging.read_host_into(rb_usize, &mut buf)?;
            color_raw.push(buf);
        }
        let depth = if let Some((_, rb_usize)) = plan.depth_rb {
            let staging = self
                .depth_readback_staging
                .as_ref()
                .ok_or_else(finished_err)?;
            let mut bytes = req.readback_depth_buf.take().unwrap_or_default();
            staging.read_host_into(rb_usize, &mut bytes)?;
            if req.depth_format == MaxwellDepthFormat::D24UnormS8Uint {
                let emulated = self
                    .depth_target
                    .as_ref()
                    .ok_or_else(finished_err)?
                    .emulated_d24_via_d32;
                if emulated {
                    decode_f32_le_to_u24_le(&mut bytes);
                } else {
                    for chunk in bytes.as_chunks_mut::<4>().0 {
                        chunk[3] = 0;
                    }
                }
            }
            Some(bytes)
        } else {
            None
        };
        let stencil = if let Some((_, rb_usize)) = plan.stencil_rb {
            let staging = self
                .stencil_readback_staging
                .as_ref()
                .ok_or_else(finished_err)?;
            let mut bytes = req.readback_stencil_buf.take().unwrap_or_default();
            staging.read_host_into(rb_usize, &mut bytes)?;
            Some(bytes)
        } else {
            None
        };
        Ok(FusedDrawOutput {
            color_raw,
            depth,
            stencil,
            ssbo_readbacks,
            storage_image_readbacks,
            xfb_readbacks,
        })
    }

    pub(super) fn readback_writable_storage_images(
        &self,
        storage_images: &[TransientGraphicsStorageImage],
    ) -> Res<Vec<(u32, Vec<u8>)>> {
        let mut out = Vec::new();
        if let Some(ctx) = self.context.as_ref() {
            for si in storage_images {
                if si.writable {
                    let bytes = si.staging.read_host(ctx, si.byte_len)?;
                    out.push((si.binding, bytes));
                }
            }
        }
        Ok(out)
    }

    pub(super) fn readback_writable_ssbos(
        &mut self,
        ssbos: &[(u32, bool, usize, VkBufferEntry)],
    ) -> Res<Vec<(u32, Vec<u8>)>> {
        let mut out = Vec::new();
        if let Some(ctx) = self.context.as_ref() {
            for (binding, writable, len, buf) in ssbos {
                if *writable {
                    let bytes = buf.read_host(ctx, *len)?;
                    self.ssbo_conservative_dirty_bytes = self
                        .ssbo_conservative_dirty_bytes
                        .saturating_add(u64::try_from(bytes.len()).unwrap_or(u64::MAX));
                    out.push((*binding, bytes));
                }
            }
        }
        Ok(out)
    }
}
