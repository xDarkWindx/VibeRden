//! Compute dispatches on resident resources.

use std::ops::BitOr;
use std::sync::Arc;
use std::sync::atomic::Ordering;

use ash::vk;
use ash::vk::{
    AccessFlags as Acc, BufferUsageFlags as BufUse, ImageLayout as Lay, MemoryPropertyFlags as Mpf,
    PipelineStageFlags as Stg,
};
use viberden_types::ImageHandle;

use super::barriers::{cmd_resident_surface_barrier_layers, graphics_shader_stages};
use super::batch::MAX_BATCHED_RESIDENT_OPS;
use super::copy_images::{MipChainCopy, MipChainRequest, record_mip_chain_copies};
use super::descriptors::{
    MAX_POOLED_BUFFERS, MAX_POOLED_IMAGES, alloc_transient_buffer, validate_shared_group_bounds,
    validate_shared_ssbo_group_bounds,
};
use super::formats::is_bc_vk_format;
use super::fused_draw::{DrawTransient, FusedTexUpload};
use super::requests::{
    ResidentComputeOutput, ResidentComputeReq, ResidentComputeSsboSlice, ResidentComputeUbo,
};
use super::texel_buffers::{TexelBufferUse, view_of_texels};
use super::{DirtySurfaceRanges, Maxwell3dVkSession, Res, finished_err};
use crate::context_probe::vk_err;
use crate::crash_trail::Step;
use crate::kepler_compute_sink::{TransientImage, TransientTexelBuffer};
use crate::maxwell_3d_state::{
    Maxwell3dMipCopyRegion, Maxwell3dTextureUpload, ResidentImageViewKey, ResidentTextureImage,
    ResidentTextureKey, tex_target_to_vk_types,
};
use crate::resident_surfaces::{FxHashMap, ResidentSurfaceKey};
use crate::resources::{VkBufferEntry, dev_handles};
use crate::{VkBackendError as E, VkHeadlessContext};

const COMPUTE_SET0_L0_SLOTS: usize = 64;
const COMPUTE_SET0_L0_MASK: usize = COMPUTE_SET0_L0_SLOTS - 1;
const COMPUTE_SET0_L0_WAYS: usize = 4;
const COMPUTE_SET0_L0_MAX_UBOS: usize = 8;
const COMPUTE_SET0_L0_MAX_SSBOS: usize = 8;
const COMPUTE_SET0_L0_MAX_IMGS: usize = 8;
const COMPUTE_SET0_L0_MAX_SIMGS: usize = 4;

#[derive(Clone, Copy)]
struct ComputeSet0L0Entry {
    set_layout_raw: u64,
    clear_gen: u64,
    ubo_len: u8,
    ssbo_len: u8,
    img_len: u8,
    simg_len: u8,
    ubos: [(u32, u64, u64, u64); COMPUTE_SET0_L0_MAX_UBOS],
    ssbos: [(u32, u64, u64, u64); COMPUTE_SET0_L0_MAX_SSBOS],
    imgs: [(u32, u64, u64, i32); COMPUTE_SET0_L0_MAX_IMGS],
    simgs: [(u32, u64); COMPUTE_SET0_L0_MAX_SIMGS],
    set: vk::DescriptorSet,
}

impl ComputeSet0L0Entry {
    const EMPTY: Self = Self {
        set_layout_raw: 0,
        clear_gen: 0,
        ubo_len: 0,
        ssbo_len: 0,
        img_len: 0,
        simg_len: 0,
        ubos: [(0, 0, 0, 0); COMPUTE_SET0_L0_MAX_UBOS],
        ssbos: [(0, 0, 0, 0); COMPUTE_SET0_L0_MAX_SSBOS],
        imgs: [(0, 0, 0, 0); COMPUTE_SET0_L0_MAX_IMGS],
        simgs: [(0, 0); COMPUTE_SET0_L0_MAX_SIMGS],
        set: vk::DescriptorSet::null(),
    };
}

struct ComputeSet0L0Cache {
    sets: Box<[[ComputeSet0L0Entry; COMPUTE_SET0_L0_WAYS]]>,
}

impl Default for ComputeSet0L0Cache {
    fn default() -> Self {
        Self {
            sets: vec![[ComputeSet0L0Entry::EMPTY; COMPUTE_SET0_L0_WAYS]; COMPUTE_SET0_L0_SLOTS]
                .into_boxed_slice(),
        }
    }
}

impl ComputeSet0L0Cache {
    #[inline]
    const fn slot(layout_raw: u64) -> usize {
        ((layout_raw.wrapping_mul(0x9E37_79B9_7F4A_7C15) >> 58) as usize) & COMPUTE_SET0_L0_MASK
    }

    #[inline]
    #[expect(
        clippy::too_many_arguments,
        reason = "compares raw compute descriptor handles directly without building Vulkan info structs"
    )]
    fn lookup(
        &mut self,
        layout_raw: u64,
        clear_gen: u64,
        use_dynamic_ubos: bool,
        ubo_descs: &[(u32, vk::Buffer, u64, u64)],
        ssbo_descs: &[(u32, vk::Buffer, u64, u64)],
        resident_sampled_views: &[(
            u32,
            ImageHandle,
            usize,
            vk::ImageView,
            vk::Sampler,
            vk::ImageLayout,
            vk::ImageAspectFlags,
        )],
        resident_static_sampled_views: &[(u32, vk::ImageView, vk::Sampler)],
        resident_storage_views: &[(u32, ImageHandle, usize, vk::ImageView, bool)],
    ) -> Option<vk::DescriptorSet> {
        let img_n = resident_sampled_views
            .len()
            .saturating_add(resident_static_sampled_views.len());
        if ubo_descs.len() > COMPUTE_SET0_L0_MAX_UBOS
            || ssbo_descs.len() > COMPUTE_SET0_L0_MAX_SSBOS
            || img_n > COMPUTE_SET0_L0_MAX_IMGS
            || resident_storage_views.len() > COMPUTE_SET0_L0_MAX_SIMGS
        {
            return None;
        }
        let ways = self.sets.get_mut(Self::slot(layout_raw))?;
        for w in 0..COMPUTE_SET0_L0_WAYS {
            let e = &ways[w];
            if e.set == vk::DescriptorSet::null()
                || e.set_layout_raw != layout_raw
                || e.clear_gen != clear_gen
                || usize::from(e.ubo_len) != ubo_descs.len()
                || usize::from(e.ssbo_len) != ssbo_descs.len()
                || usize::from(e.img_len) != img_n
                || usize::from(e.simg_len) != resident_storage_views.len()
            {
                continue;
            }
            let ubos_match = e.ubos[..ubo_descs.len()]
                .iter()
                .zip(ubo_descs.iter())
                .all(|(&(eb, ebuf, eoff, erng), &(b, buf, off, rng))| {
                    let doff = if use_dynamic_ubos { 0 } else { off };
                    eb == b && ebuf == vk::Handle::as_raw(buf) && eoff == doff && erng == rng
                });
            if !ubos_match {
                continue;
            }
            let ssbos_match = e.ssbos[..ssbo_descs.len()]
                .iter()
                .zip(ssbo_descs.iter())
                .all(|(&(eb, ebuf, eoff, erng), &(b, buf, off, rng))| {
                    eb == b && ebuf == vk::Handle::as_raw(buf) && eoff == off && erng == rng
                });
            if !ssbos_match {
                continue;
            }
            let mut img_ok = true;
            let mut idx = 0_usize;
            for &(b, _, _, view, sampler, layout, _) in resident_sampled_views {
                if e.imgs[idx]
                    != (
                        b,
                        vk::Handle::as_raw(view),
                        vk::Handle::as_raw(sampler),
                        layout.as_raw(),
                    )
                {
                    img_ok = false;
                    break;
                }
                idx += 1;
            }
            if img_ok {
                let sro = Lay::SHADER_READ_ONLY_OPTIMAL.as_raw();
                for &(b, view, sampler) in resident_static_sampled_views {
                    if e.imgs[idx]
                        != (b, vk::Handle::as_raw(view), vk::Handle::as_raw(sampler), sro)
                    {
                        img_ok = false;
                        break;
                    }
                    idx += 1;
                }
            }
            if !img_ok {
                continue;
            }
            let simgs_match = e.simgs[..resident_storage_views.len()]
                .iter()
                .zip(resident_storage_views.iter())
                .all(|(&(eb, ev), &(b, _, _, view, _))| eb == b && ev == vk::Handle::as_raw(view));
            if !simgs_match {
                continue;
            }
            let hit = e.set;
            if w > 0 {
                ways[..=w].rotate_right(1);
            }
            return Some(hit);
        }
        None
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "populates one 4-way MRU slot after persistent_desc_cache hit or insert"
    )]
    fn insert(
        &mut self,
        layout_raw: u64,
        clear_gen: u64,
        use_dynamic_ubos: bool,
        ubo_descs: &[(u32, vk::Buffer, u64, u64)],
        ssbo_descs: &[(u32, vk::Buffer, u64, u64)],
        resident_sampled_views: &[(
            u32,
            ImageHandle,
            usize,
            vk::ImageView,
            vk::Sampler,
            vk::ImageLayout,
            vk::ImageAspectFlags,
        )],
        resident_static_sampled_views: &[(u32, vk::ImageView, vk::Sampler)],
        resident_storage_views: &[(u32, ImageHandle, usize, vk::ImageView, bool)],
        set: vk::DescriptorSet,
    ) {
        let img_n = resident_sampled_views
            .len()
            .saturating_add(resident_static_sampled_views.len());
        if ubo_descs.len() > COMPUTE_SET0_L0_MAX_UBOS
            || ssbo_descs.len() > COMPUTE_SET0_L0_MAX_SSBOS
            || img_n > COMPUTE_SET0_L0_MAX_IMGS
            || resident_storage_views.len() > COMPUTE_SET0_L0_MAX_SIMGS
        {
            return;
        }
        let Some(ways) = self.sets.get_mut(Self::slot(layout_raw)) else {
            return;
        };
        let mut entry = ComputeSet0L0Entry {
            set_layout_raw: layout_raw,
            clear_gen,
            ubo_len: ubo_descs.len() as u8,
            ssbo_len: ssbo_descs.len() as u8,
            img_len: img_n as u8,
            simg_len: resident_storage_views.len() as u8,
            ubos: [(0, 0, 0, 0); COMPUTE_SET0_L0_MAX_UBOS],
            ssbos: [(0, 0, 0, 0); COMPUTE_SET0_L0_MAX_SSBOS],
            imgs: [(0, 0, 0, 0); COMPUTE_SET0_L0_MAX_IMGS],
            simgs: [(0, 0); COMPUTE_SET0_L0_MAX_SIMGS],
            set,
        };
        for (dst, &(b, buf, off, rng)) in entry.ubos.iter_mut().zip(ubo_descs.iter()) {
            let doff = if use_dynamic_ubos { 0 } else { off };
            *dst = (b, vk::Handle::as_raw(buf), doff, rng);
        }
        for (dst, &(b, buf, off, rng)) in entry.ssbos.iter_mut().zip(ssbo_descs.iter()) {
            *dst = (b, vk::Handle::as_raw(buf), off, rng);
        }
        let mut idx = 0_usize;
        for &(b, _, _, view, sampler, layout, _) in resident_sampled_views {
            entry.imgs[idx] = (
                b,
                vk::Handle::as_raw(view),
                vk::Handle::as_raw(sampler),
                layout.as_raw(),
            );
            idx += 1;
        }
        let sro = Lay::SHADER_READ_ONLY_OPTIMAL.as_raw();
        for &(b, view, sampler) in resident_static_sampled_views {
            entry.imgs[idx] = (b, vk::Handle::as_raw(view), vk::Handle::as_raw(sampler), sro);
            idx += 1;
        }
        for (dst, &(b, _, _, view, _)) in entry.simgs.iter_mut().zip(resident_storage_views.iter())
        {
            *dst = (b, vk::Handle::as_raw(view));
        }
        let mut victim = COMPUTE_SET0_L0_WAYS - 1;
        for (i, w) in ways.iter().enumerate() {
            if w.set == set || w.set == vk::DescriptorSet::null() || w.clear_gen != clear_gen {
                victim = i;
                break;
            }
        }
        ways[..=victim].rotate_right(1);
        ways[0] = entry;
    }
}

#[derive(Default)]
pub(super) struct ResidentComputeState {
    pipelines: FxHashMap<
        crate::kepler_compute_sink::ComputePipelineKey,
        crate::kepler_compute_sink::CachedComputePipeline,
    >,
    /// Fast hash index `(key_hash -> (spirv_hash, uses_bindless_heap, use_push_desc, bindings, layouts, pipeline))`
    /// avoiding per-dispatch `Vec` allocations when looking up cached compute pipelines.
    pipeline_fast: FxHashMap<
        u64,
        (
            [u8; 32],
            bool,
            bool,
            Box<[(u32, i32)]>,
            vk::DescriptorSetLayout,
            vk::PipelineLayout,
            vk::Pipeline,
        ),
    >,
    /// L0 last-hit compute pipeline skipping `FxHasher` + `HashMap` lookup on consecutive
    /// dispatches of the same compute shader and binding signature.
    last_pipe: Option<(
        [u8; 32],
        bool,
        bool,
        [(u32, i32); 16],
        u8,
        vk::DescriptorSetLayout,
        vk::PipelineLayout,
        vk::Pipeline,
    )>,
    /// 4-way per-layout L0 persistent descriptor-set cache avoiding stack Vulkan struct
    /// initialization and `DescSetCache` hashing on repeated resident compute dispatches.
    set0_l0: ComputeSet0L0Cache,
    pub(super) ubo_pool: Vec<VkBufferEntry>,
    pub(super) ssbo_upload_pool: Vec<VkBufferEntry>,
    ssbo_readback_pool: Vec<VkBufferEntry>,
    pub(super) image_pool: Vec<(
        crate::kepler_compute_sink::PooledComputeImageKey,
        crate::kepler_compute_sink::PooledComputeImage,
    )>,
    pub(super) img_upload_staging_pool: Vec<VkBufferEntry>,
    pub(super) img_readback_staging_pool: Vec<VkBufferEntry>,
}

/// Reusable per-dispatch scratch vectors owned by [`Maxwell3dVkSession`] so steady-state
/// resident compute dispatches avoid per-dispatch process-heap alloc/free churn.
#[derive(Default)]
pub(super) struct ResidentComputeScratch {
    ubo_descs: Vec<(u32, vk::Buffer, u64, u64)>,
    ssbo_descs: Vec<(u32, vk::Buffer, u64, u64)>,
    texels_in_buffers: Vec<(u32, vk::Buffer, u64, u64)>,
    storage_texel_views: Vec<(u32, vk::BufferView)>,
    resident_writable_ssbos: Vec<(u32, u64, u64, usize)>,
    storage_handles: Vec<Option<ImageHandle>>,
    sampled_handles: Vec<Option<ImageHandle>>,
    resident_storage_views: Vec<(u32, ImageHandle, usize, vk::ImageView, bool)>,
    resident_sampled_views: Vec<(
        u32,
        ImageHandle,
        usize,
        vk::ImageView,
        vk::Sampler,
        vk::ImageLayout,
        vk::ImageAspectFlags,
    )>,
    uniform_texel_views: Vec<(u32, vk::BufferView)>,
    resident_sampled_samplers: Vec<Option<vk::Sampler>>,
    protected: Vec<ImageHandle>,
    rsi_upload_bufs: Vec<(ResidentSurfaceKey, vk::Buffer, u32, u32, u32, u32)>,
    cp_mip_chain_copies: Vec<MipChainCopy>,
    cp_static_tex_uploads: Vec<FusedTexUpload>,
    resident_static_sampled_views: Vec<(u32, vk::ImageView, vk::Sampler)>,
    ubo_gpu_copies: Vec<(vk::Buffer, u64, vk::Buffer, u64)>,
    buf_infos: Vec<vk::DescriptorBufferInfo>,
    img_infos: Vec<vk::DescriptorImageInfo>,
}

impl ResidentComputeScratch {
    fn clear(&mut self) {
        self.ubo_descs.clear();
        self.ssbo_descs.clear();
        self.texels_in_buffers.clear();
        self.storage_texel_views.clear();
        self.resident_writable_ssbos.clear();
        self.storage_handles.clear();
        self.sampled_handles.clear();
        self.resident_storage_views.clear();
        self.resident_sampled_views.clear();
        self.uniform_texel_views.clear();
        self.resident_sampled_samplers.clear();
        self.protected.clear();
        self.rsi_upload_bufs.clear();
        self.cp_mip_chain_copies.clear();
        self.cp_static_tex_uploads.clear();
        self.resident_static_sampled_views.clear();
        self.ubo_gpu_copies.clear();
        self.buf_infos.clear();
        self.img_infos.clear();
    }
}

/// What a dispatch made for itself, until the batch or a pool takes it.
struct DispatchObjects {
    transient: DrawTransient,
    ssbos: Vec<(u32, VkBufferEntry, usize, bool)>,
    storage_images: Vec<TransientImage>,
    texel_buffers: Vec<TransientTexelBuffer>,
    sampled_images: Vec<TransientImage>,
    descriptors: vk::DescriptorPool,
    /// Textures in the cache whose texels are not in a command buffer yet.
    unsent_textures: Vec<ResidentTextureKey>,
}

impl DispatchObjects {
    const fn empty() -> Self {
        Self {
            transient: DrawTransient::empty(),
            ssbos: Vec::new(),
            storage_images: Vec::new(),
            texel_buffers: Vec::new(),
            sampled_images: Vec::new(),
            descriptors: vk::DescriptorPool::null(),
            unsent_textures: Vec::new(),
        }
    }

    /// Merges all tracked transient objects into `dst` without stack-moving `DrawTransient` on the
    /// dominant zero-transient resident compute dispatch path.
    fn merge_into(&mut self, dst: &mut DrawTransient) {
        dst.merge_from(&mut self.transient);
        if (self.ssbos.len()
            | self.storage_images.len()
            | self.sampled_images.len()
            | self.texel_buffers.len())
            == 0
            && self.descriptors == vk::DescriptorPool::null()
        {
            return;
        }
        dst.compute_ssbo_bufs
            .extend(self.ssbos.drain(..).map(|(_, buffer, ..)| buffer));
        dst.compute_transient_images
            .extend(self.storage_images.drain(..));
        dst.compute_transient_images
            .extend(self.sampled_images.drain(..));
        dst.compute_texel_buffers
            .extend(self.texel_buffers.drain(..));
        if self.descriptors != vk::DescriptorPool::null() {
            dst.extra_desc_pools
                .push(std::mem::replace(&mut self.descriptors, vk::DescriptorPool::null()));
        }
    }

    /// Everything, for the end of the batch.
    fn into_transient(self) -> DrawTransient {
        let mut transient = self.transient;
        let ssbos = self.ssbos.into_iter().map(|(_, buffer, ..)| buffer);
        transient.compute_ssbo_bufs.extend(ssbos);
        (transient.compute_transient_images).extend(self.storage_images);
        (transient.compute_transient_images).extend(self.sampled_images);
        (transient.compute_texel_buffers).extend(self.texel_buffers);
        if self.descriptors != vk::DescriptorPool::null() {
            transient.extra_desc_pools.push(self.descriptors);
        }
        transient
    }
}

impl ResidentComputeState {
    pub(super) fn destroy(&mut self, ctx: &VkHeadlessContext, dev: &ash::Device) {
        for b in self
            .ubo_pool
            .drain(..)
            .chain(self.ssbo_upload_pool.drain(..))
            .chain(self.ssbo_readback_pool.drain(..))
            .chain(self.img_upload_staging_pool.drain(..))
            .chain(self.img_readback_staging_pool.drain(..))
        {
            b.destroy(ctx);
        }
        for (_, img) in self.image_pool.drain(..) {
            img.destroy(ctx);
        }
        self.pipeline_fast.clear();
        for (_, pipe) in self.pipelines.drain() {
            pipe.destroy(dev);
        }
    }
}

impl Maxwell3dVkSession {
    /// Notes that the GPU wrote to the writable ones of `images`. Gives those whose bytes guest
    /// memory had until now.
    fn note_written_images(
        &mut self,
        req_storage_images: &[crate::kepler_compute_sink::ComputeStorageImageReq],
        images: &[(u32, ImageHandle, usize, vk::ImageView, bool)],
    ) -> Vec<DirtySurfaceRanges> {
        let mut newly_drawn = Vec::new();
        for &(_, handle, img_idx, _, writable) in images {
            if !writable {
                continue;
            }
            let written = self.resident_surfaces.note_drawn(handle);
            if let Some((image_id, _, true)) = written
                && let Some(key) = req_storage_images
                    .get(img_idx)
                    .and_then(|img| img.resident_surface.as_ref())
            {
                newly_drawn.push((image_id, Arc::clone(&key.phys_ranges)));
            }
        }
        newly_drawn
    }

    /// Executes a Kepler/Ampere compute dispatch directly on the 3D Vulkan device and queue so
    /// resident Color RTs and cached SSBOs stay in VRAM without CPU landings or unswizzle copies.
    pub(crate) fn execute_resident_compute_dispatch(
        &mut self,
        req: &ResidentComputeReq,
    ) -> Res<ResidentComputeOutput> {
        let dev = {
            let ctx = self.context.as_ref().ok_or_else(finished_err)?;
            let (_, dev) = dev_handles(ctx)?;
            Arc::clone(dev)
        };
        self.execute_resident_compute_dispatch_with_dev(&dev, req)
    }

    pub(crate) fn execute_resident_compute_dispatch_with_dev(
        &mut self,
        dev: &ash::Device,
        req: &ResidentComputeReq,
    ) -> Res<ResidentComputeOutput> {
        if !req.evict_texture_content_ids.is_empty() {
            let mut retired_textures = Vec::new();
            self.evict_resident_textures_by_content_ids(
                &req.evict_texture_content_ids,
                &mut retired_textures,
            );
            self.retire(DrawTransient {
                retired_textures,
                ..DrawTransient::empty()
            });
        }
        let mut scratch = std::mem::take(&mut self.resident_compute_scratch);
        let mut objects = DispatchObjects::empty();
        let output = self.run_resident_compute_dispatch(dev, req, &mut objects, &mut scratch);
        scratch.clear();
        self.resident_compute_scratch = scratch;
        if output.is_err() {
            // Commands that name them may be in the open batch already.
            let unsent = std::mem::take(&mut objects.unsent_textures);
            let retired = &mut objects.transient.retired_textures;
            self.evict_resident_textures(&unsent, retired);
            self.retire(objects.into_transient());
        }
        output
    }

    #[expect(
        clippy::too_many_lines,
        reason = "orchestrates resident compute pipeline, VRAM storage image & SSBO binding, and sparse readback"
    )]
    fn run_resident_compute_dispatch(
        &mut self,
        dev: &ash::Device,
        req: &ResidentComputeReq,
        objects: &mut DispatchObjects,
        scratch: &mut ResidentComputeScratch,
    ) -> Res<ResidentComputeOutput> {
        use crate::kepler_compute_sink::{
            ComputePipelineKey, HOST_VISIBLE_COHERENT, ImageBarrierSpec, SAMPLED_IMG_USAGE,
            SHADER_READ_WRITE_ACCESS, STORAGE_IMG_USAGE, TransientImageDesc,
            cmd_image_layout_barrier, create_compute_pipeline_with_push,
            create_transient_image_pooled, take_pooled_buffer,
        };

        let host_flags = Mpf::HOST_VISIBLE.bitor(Mpf::HOST_COHERENT);
        let DispatchObjects {
            transient,
            ssbos: inline_ssbo_bufs,
            storage_images: inline_storage_imgs,
            texel_buffers: inline_texel_bufs,
            sampled_images: inline_sampled_imgs,
            descriptors,
            unsent_textures,
        } = objects;

        // 1. Apply any pending SSBO uploads/patches/evictions before binding descriptors.
        self.upload_resident_ssbos(&req.ssbo_updates)?;

        // 2. Build descriptor layout bindings on stack & look up cached compute pipeline without
        //    per-dispatch heap allocations on cache hits.
        let mut buf_img_stack = [0u32; 16];
        let mut buf_img_len = 0_usize;
        let mut buf_img_heap: Vec<u32> = Vec::new();
        for img in &req.storage_images {
            if img.is_texel_buffer {
                if let Some(slot) = buf_img_stack.get_mut(buf_img_len) {
                    *slot = img.binding;
                    buf_img_len = buf_img_len.saturating_add(1);
                } else {
                    if buf_img_heap.is_empty() {
                        buf_img_heap.extend_from_slice(&buf_img_stack);
                    }
                    buf_img_heap.push(img.binding);
                }
            }
        }
        let buffer_images: &[u32] = if !buf_img_heap.is_empty() {
            &buf_img_heap
        } else {
            buf_img_stack.get(..buf_img_len).unwrap_or(&[])
        };
        let mut bind_stack = [(0u32, vk::DescriptorType::UNIFORM_BUFFER); 32];
        let mut bind_len = 0_usize;
        let mut bind_heap: Vec<(u32, vk::DescriptorType)> = Vec::new();
        let mut push_bind = |b: u32, ty: vk::DescriptorType| {
            if !bind_heap.is_empty() {
                bind_heap.push((b, ty));
            } else if let Some(slot) = bind_stack.get_mut(bind_len) {
                *slot = (b, ty);
                bind_len = bind_len.saturating_add(1);
            } else {
                bind_heap.reserve(bind_stack.len().saturating_add(8));
                bind_heap.extend_from_slice(&bind_stack);
                bind_heap.push((b, ty));
            }
        };
        let mut total_desc_bindings = req
            .ubos
            .len()
            .saturating_add(req.storage_images.len())
            .saturating_add(req.sampled_textures.len());
        for &(b, ..) in &req.ssbos {
            if !buffer_images.contains(&b) {
                total_desc_bindings = total_desc_bindings.saturating_add(1);
            }
        }
        for g in &req.shared_ssbos {
            for m in &g.members {
                if !buffer_images.contains(&m.1) {
                    total_desc_bindings = total_desc_bindings.saturating_add(1);
                }
            }
        }
        let max_push = self
            .context
            .as_ref()
            .map_or(0, |c| usize::try_from(c.max_push_descriptors()).unwrap_or(0))
            .min(32);
        let use_push_desc =
            max_push > 0 && total_desc_bindings > 0 && total_desc_bindings <= max_push;
        let max_dyn_ubos = usize::try_from(
            self.device_limits
                .max_descriptor_set_uniform_buffers_dynamic,
        )
        .unwrap_or(0)
        .min(super::descriptors::MAX_DYNAMIC_UBOS);
        let use_dynamic_ubos =
            !use_push_desc && !req.ubos.is_empty() && req.ubos.len() <= max_dyn_ubos;
        let ubo_desc_ty = if use_dynamic_ubos {
            vk::DescriptorType::UNIFORM_BUFFER_DYNAMIC
        } else {
            vk::DescriptorType::UNIFORM_BUFFER
        };
        for (b, _) in &req.ubos {
            push_bind(*b, ubo_desc_ty);
        }
        for &(b, ..) in &req.ssbos {
            if !buffer_images.contains(&b) {
                push_bind(b, vk::DescriptorType::STORAGE_BUFFER);
            }
        }
        for g in &req.shared_ssbos {
            for m in &g.members {
                if !buffer_images.contains(&m.1) {
                    push_bind(m.1, vk::DescriptorType::STORAGE_BUFFER);
                }
            }
        }
        for img in &req.storage_images {
            let desc_ty = if img.is_texel_buffer {
                vk::DescriptorType::STORAGE_TEXEL_BUFFER
            } else {
                vk::DescriptorType::STORAGE_IMAGE
            };
            push_bind(img.binding, desc_ty);
        }
        for tex in &req.sampled_textures {
            let desc_ty = if tex.is_texel_buffer {
                vk::DescriptorType::UNIFORM_TEXEL_BUFFER
            } else {
                vk::DescriptorType::COMBINED_IMAGE_SAMPLER
            };
            push_bind(tex.binding, desc_ty);
        }
        let bindings: &mut [(u32, vk::DescriptorType)] = if !bind_heap.is_empty() {
            &mut bind_heap
        } else {
            bind_stack.get_mut(..bind_len).unwrap_or(&mut [])
        };
        if bindings.len() > 1 && bindings.windows(2).any(|w| w[0].0 > w[1].0) {
            bindings.sort_unstable_by_key(|&(b, _)| b);
        }

        let pipe_hash_u64 = u64::from_le_bytes([
            req.spirv_hash[0],
            req.spirv_hash[1],
            req.spirv_hash[2],
            req.spirv_hash[3],
            req.spirv_hash[4],
            req.spirv_hash[5],
            req.spirv_hash[6],
            req.spirv_hash[7],
        ]);
        let (set_layout, pipeline_layout, pipeline) = if bindings.len() <= 16
            && let Some((sh, ubh, upd, ref lbinds, llen, sl, pl, pipe)) =
                self.compute_state.last_pipe
            && sh == req.spirv_hash
            && ubh == req.uses_bindless_heap
            && upd == use_push_desc
            && usize::from(llen) == bindings.len()
            && lbinds[..bindings.len()]
                .iter()
                .zip(bindings.iter())
                .all(|(&(cb, ct), &(b, ty))| cb == b && ct == ty.as_raw())
        {
            (sl, pl, pipe)
        } else {
            let fast_key_hash = {
                use std::hash::{Hash, Hasher};
                let mut h = crate::resident_surfaces::FxHasher::default();
                req.spirv_hash.hash(&mut h);
                req.uses_bindless_heap.hash(&mut h);
                use_push_desc.hash(&mut h);
                for &(b, ty) in bindings.iter() {
                    b.hash(&mut h);
                    ty.as_raw().hash(&mut h);
                }
                h.finish()
            };
            let resolved = if let Some((
                sh,
                ubh,
                upd,
                cached_binds,
                sl,
                pl,
                pipe,
            )) = self.compute_state.pipeline_fast.get(&fast_key_hash)
                && *sh == req.spirv_hash
                && *ubh == req.uses_bindless_heap
                && *upd == use_push_desc
                && cached_binds.len() == bindings.len()
                && cached_binds
                    .iter()
                    .zip(bindings.iter())
                    .all(|(&(cb, ct), &(b, ty))| cb == b && ct == ty.as_raw())
            {
                (*sl, *pl, *pipe)
            } else {
                let raw_binds: Vec<(u32, i32)> =
                    bindings.iter().map(|&(b, ty)| (b, ty.as_raw())).collect();
                let pipe_key = ComputePipelineKey {
                    spirv_hash: req.spirv_hash,
                    bindings: raw_binds.clone(),
                    uses_bindless_heap: req.uses_bindless_heap,
                    use_push_descriptors: use_push_desc,
                };
                let (sl, pl, pipe) =
                    if let Some(entry) = self.compute_state.pipelines.get(&pipe_key) {
                        (entry.set_layout, entry.pipeline_layout, entry.pipeline)
                    } else {
                        let ctx = self.context.as_ref().ok_or_else(finished_err)?;
                        let building = self.shader_builds.start();
                        let created = create_compute_pipeline_with_push(
                            ctx,
                            &req.spirv,
                            bindings,
                            req.uses_bindless_heap,
                            use_push_desc,
                            self.vk_pipeline_cache,
                        )?;
                        building.finish(created.from_cache);
                        let out = (
                            created.set_layout,
                            created.pipeline_layout,
                            created.pipeline,
                        );
                        self.compute_state.pipelines.insert(pipe_key, created);
                        out
                    };
                self.compute_state.pipeline_fast.insert(
                    fast_key_hash,
                    (
                        req.spirv_hash,
                        req.uses_bindless_heap,
                        use_push_desc,
                        raw_binds.into_boxed_slice(),
                        sl,
                        pl,
                        pipe,
                    ),
                );
                (sl, pl, pipe)
            };
            if bindings.len() <= 16 {
                let mut lbinds = [(0u32, 0i32); 16];
                for (dst, &(b, ty)) in lbinds.iter_mut().zip(bindings.iter()) {
                    *dst = (b, ty.as_raw());
                }
                self.compute_state.last_pipe = Some((
                    req.spirv_hash,
                    req.uses_bindless_heap,
                    use_push_desc,
                    lbinds,
                    bindings.len() as u8,
                    resolved.0,
                    resolved.1,
                    resolved.2,
                ));
            }
            resolved
        };
        let heap_set = if req.uses_bindless_heap {
            Some(self.sync_bindless_heap(None)?)
        } else {
            None
        };

        // 3. Populate buffers (UBOs via the upload arena), resident VRAM storage images, and inline fallback images.
        let ubo_descs = &mut scratch.ubo_descs;
        let ssbo_descs = &mut scratch.ssbo_descs;
        let texels_in_buffers = &mut scratch.texels_in_buffers;
        let storage_texel_views = &mut scratch.storage_texel_views;
        let resident_writable_ssbos = &mut scratch.resident_writable_ssbos;
        let resident_storage_views = &mut scratch.resident_storage_views;
        let resident_sampled_views = &mut scratch.resident_sampled_views;
        let uniform_texel_views = &mut scratch.uniform_texel_views;
        let resident_sampled_samplers = &mut scratch.resident_sampled_samplers;
        for tex in &req.sampled_textures {
            if !tex.is_texel_buffer
                && (tex.resident_surface.is_some()
                    || tex.resident_assemble.is_some()
                    || tex.content_id != 0
                    || tex.metadata_only)
            {
                let eff_sampler = tex
                    .sampler
                    .for_view_format_and_aspect(tex.vk_format, tex.aspect);
                resident_sampled_samplers.push(Some(self.get_or_create_sampler(eff_sampler)?));
            } else {
                resident_sampled_samplers.push(None);
            }
        }

        // Promote any eligible compute storage images into `ResidentSurfaceTable` before building
        // descriptor views (protecting all surfaces referenced by this dispatch from LRU eviction),
        // and cache resolved handles so the descriptor loop below never re-hashes `ResidentSurfaceKey`.
        let has_deferred_rests = !self.deferred_rests.is_empty();
        let protected = &mut scratch.protected;
        let storage_handles = &mut scratch.storage_handles;
        let sampled_handles = &mut scratch.sampled_handles;
        for img in &req.storage_images {
            let mut found = None;
            if let Some(ref k) = img.resident_surface {
                found = self
                    .resident_surfaces
                    .find_with_id(k, img.resident_handle, img.resident_image_id);
                if has_deferred_rests
                    && found.is_some_and(|h| {
                        self.resident_surfaces
                            .get_by_handle(h)
                            .is_some_and(|e| e.deferred_leftover)
                    })
                {
                    self.materialize_deferred_leftover(k)?;
                    found = self
                        .resident_surfaces
                        .find_with_id(k, img.resident_handle, img.resident_image_id);
                }
                if let Some(h) = found {
                    protected.push(h);
                }
            }
            storage_handles.push(found);
        }
        for tex in &req.sampled_textures {
            let mut found = None;
            if let Some(ref k) = tex.resident_surface {
                found = self
                    .resident_surfaces
                    .find_with_id(k, tex.resident_handle, tex.resident_image_id);
                if has_deferred_rests
                    && found.is_some_and(|h| {
                        self.resident_surfaces
                            .get_by_handle(h)
                            .is_some_and(|e| e.deferred_leftover)
                    })
                {
                    self.materialize_deferred_leftover(k)?;
                    found = self
                        .resident_surfaces
                        .find_with_id(k, tex.resident_handle, tex.resident_image_id);
                }
                if let Some(h) = found {
                    protected.push(h);
                }
            }
            sampled_handles.push(found);
            if let Some(ref asm) = tex.resident_assemble {
                for slice in asm.slices.iter() {
                    if let Some(ref conv) = slice.converted {
                        for part in &conv.plan.sources {
                            if has_deferred_rests
                                && self
                                    .resident_surfaces
                                    .get(&part.key)
                                    .is_some_and(|e| e.deferred_leftover)
                            {
                                self.materialize_deferred_leftover(&part.key)?;
                            }
                        }
                        for &id in &conv.source_image_ids {
                            if let Some(h) = self
                                .resident_surfaces
                                .find_by_image_id(id)
                                .and_then(|e| e.handle)
                            {
                                protected.push(h);
                            }
                        }
                    } else {
                        let mut h_opt = self.resident_surfaces.find_with_id(
                            &slice.surface,
                            slice.handle,
                            slice.image_id,
                        );
                        if has_deferred_rests
                            && h_opt.is_some_and(|h| {
                                self.resident_surfaces
                                    .get_by_handle(h)
                                    .is_some_and(|e| e.deferred_leftover)
                            })
                        {
                            self.materialize_deferred_leftover(&slice.surface)?;
                            h_opt = self.resident_surfaces.find_with_id(
                                &slice.surface,
                                slice.handle,
                                slice.image_id,
                            );
                        }
                        if let Some(h) = h_opt {
                            protected.push(h);
                        }
                    }
                }
            }
        }
        let rsi_upload_bufs = &mut scratch.rsi_upload_bufs;
        for (img_idx, img) in req.storage_images.iter().enumerate() {
            let Some(ref promo) = img.promote else {
                continue;
            };
            let made = self.ensure_resident_storage_image_entry(
                storage_handles.get(img_idx).copied().flatten(),
                &promo.key,
                promo.vk_format,
                promo.packing_meta.clone(),
                promo.initial_pixels.is_some(),
                protected,
                promo.image_id,
                crate::resident_surfaces::SurfaceOrigin::ComputeStorage,
            )?;
            if let Some(slot) = storage_handles.get_mut(img_idx) {
                *slot = made;
            }
            protected.extend(made);
            if let Some(ref pixels) = promo.initial_pixels {
                let ctx = self.context.as_ref().ok_or_else(finished_err)?;
                let len = u64::try_from(pixels.len())
                    .map_err(|_| E::RecorderStateViolation("storage_image_size_overflow"))?;
                let buf = VkBufferEntry::create(
                    ctx,
                    len.max(4),
                    BufUse::TRANSFER_SRC,
                    host_flags,
                    false,
                )?;
                if !pixels.is_empty() {
                    buf.write_host(ctx, pixels)?;
                }
                let vk_buf = buf.buffer;
                transient.owned_buffers.push(buf);
                rsi_upload_bufs.push((
                    promo.key.clone(),
                    vk_buf,
                    promo.key.width,
                    promo.key.height,
                    promo.key.depth.max(1),
                    promo.key.array_layers.max(1),
                ));
            }
            if promo.initial_pixels.is_some() {
                self.apply_coherence_with_rollback(
                    &promo.key,
                    promo.region_write_epoch,
                    &promo.page_stamps,
                );
            }
        }

        // Prepare GPU-to-GPU assembled cubemaps/mip-chains and cached static read-only textures
        // before building the descriptor pool so both stay 100% VRAM-resident & deferrable.
        let cp_mip_chain_copies = &mut scratch.cp_mip_chain_copies;
        let cp_static_tex_uploads = &mut scratch.cp_static_tex_uploads;
        let resident_static_sampled_views = &mut scratch.resident_static_sampled_views;
        for (tex_idx, tex) in req.sampled_textures.iter().enumerate() {
            if tex.is_texel_buffer {
                continue;
            }
            if let Some(ref asm) = tex.resident_assemble {
                let sampler = resident_sampled_samplers
                    .get(tex_idx)
                    .and_then(|s| *s)
                    .ok_or_else(finished_err)?;
                let (_, view) = self.prepare_mip_chain_assemble(
                    &MipChainRequest {
                        slices: &asm.slices,
                        guest_levels: &asm.guest_levels,
                        mip_levels: asm.mip_levels,
                        array_layers: asm.array_layers,
                        cube_compatible: asm.cube_compatible,
                        vk_format: tex.vk_format,
                        aspect: tex.aspect,
                        swizzle: tex.swizzle,
                        view_type: asm.view_type,
                    },
                    transient,
                    cp_mip_chain_copies,
                )?;
                resident_static_sampled_views.push((tex.binding, view, sampler));
            } else if tex.resident_surface.is_none() && (tex.content_id != 0 || tex.metadata_only) {
                let sampler = resident_sampled_samplers
                    .get(tex_idx)
                    .and_then(|s| *s)
                    .ok_or_else(finished_err)?;
                let upload = Maxwell3dTextureUpload {
                    target: tex.target,
                    width: tex.width,
                    height: tex.height,
                    depth: tex.depth,
                    array_layers: tex.array_layers,
                    view_layers: tex.view_layers,
                    mip_levels: tex.mip_levels,
                    vk_format: tex.vk_format,
                    is_bc: is_bc_vk_format(tex.vk_format),
                    aspect: tex.aspect,
                    swizzle: tex.swizzle,
                    mip_regions: &tex.mip_regions,
                    data: &tex.pixels,
                    sampler: tex.sampler,
                    astc_gpu_block_dims: None,
                    is_texel_buffer: false,
                    texel_window: None,
                };
                // Metadata-only (`TXQ`) images carry no texels (`content_id == 0`); key them under
                // sentinel `address = u64::MAX` so they never collide with real uploaded textures
                // and stay permanently resident in `SHADER_READ_ONLY_OPTIMAL` (zero per-dispatch
                // transient images or layout barriers).
                let (key_addr, key_cid) = if tex.metadata_only {
                    (u64::MAX, 0)
                } else {
                    (0, tex.content_id)
                };
                let res_key = ResidentTextureKey::from_upload(key_addr, 1, key_cid, &upload);
                let (_, view_type, _) = tex_target_to_vk_types(tex.target);
                let view_key = ResidentImageViewKey {
                    view_type,
                    vk_format: tex.vk_format,
                    aspect: tex.aspect,
                    mip_levels: tex.mip_levels,
                    array_layers: tex.view_layers,
                    swizzle: tex.swizzle,
                };
                if let Some(entry) = self.resident_textures.get_mut(&res_key) {
                    self.resident_texture_seq = self.resident_texture_seq.saturating_add(1);
                    entry.last_used = self.resident_texture_seq;
                    let ctx = self.context.as_ref().ok_or_else(finished_err)?;
                    let (_, dev) = dev_handles(ctx)?;
                    let view = entry.image.get_or_create_view(dev, view_key)?;
                    resident_static_sampled_views.push((tex.binding, view, sampler));
                    continue;
                }
                let data_len = u64::try_from(tex.pixels.len())
                    .map_err(|_| E::RecorderStateViolation("invalid_maxwell_texture_upload"))?;
                let (img, view, staging_opt) = {
                    let ctx = self.context.as_ref().ok_or_else(finished_err)?;
                    let mut img = ResidentTextureImage::create_general(ctx, &upload)?;
                    let (_, dev) = dev_handles(ctx)?;
                    let view = match img.get_or_create_view(dev, view_key) {
                        Ok(v) => v,
                        Err(e) => {
                            img.destroy(ctx);
                            return Err(e);
                        }
                    };
                    let staging_opt = if data_len > 0 {
                        let st = match VkBufferEntry::create(
                            ctx,
                            data_len,
                            BufUse::TRANSFER_SRC.bitor(BufUse::STORAGE_BUFFER),
                            host_flags,
                            false,
                        ) {
                            Ok(b) => b,
                            Err(e) => {
                                img.destroy(ctx);
                                return Err(e);
                            }
                        };
                        if let Err(e) = st.write_host(ctx, &tex.pixels) {
                            st.destroy(ctx);
                            img.destroy(ctx);
                            return Err(e);
                        }
                        Some(st)
                    } else {
                        None
                    };
                    (img, view, staging_opt)
                };
                let vk_img = img.image;
                let staging_pair = if let Some(st) = staging_opt {
                    let vk_buf = st.buffer;
                    transient.tex_stagings.push(st);
                    Some((vk_buf, 0))
                } else {
                    None
                };
                let mip_regions = if tex.mip_regions.is_empty() && staging_pair.is_some() {
                    Arc::from([Maxwell3dMipCopyRegion {
                        mip_level: 0,
                        width: tex.width,
                        height: tex.height,
                        depth: tex.depth,
                        buffer_offset: 0,
                        buffer_row_length: 0,
                        buffer_image_height: 0,
                    }])
                } else {
                    Arc::clone(&tex.mip_regions)
                };
                cp_static_tex_uploads.push(FusedTexUpload {
                    image: vk_img,
                    staging: staging_pair,
                    aspect: tex.aspect,
                    mip_levels: tex.mip_levels,
                    array_layers: tex.array_layers,
                    mip_regions,
                    astc_gpu_block_dims: None,
                });
                let _ = img.image;
                unsent_textures.push(res_key);
                self.insert_resident_texture(res_key, img, &mut transient.retired_textures);
                resident_static_sampled_views.push((tex.binding, view, sampler));
            }
        }

        let min_ssbo_align = u64::from(self.device_limits.effective_ssbo_offset_align());
        let min_ubo_align = self.device_limits.effective_ubo_offset_align();
        let ubo_ring_align = min_ubo_align.max(min_ssbo_align);
        let (ubo_ring_safe_end, ubo_static_safe_end) = if req.ubos.is_empty() {
            (u64::MAX, u64::MAX)
        } else {
            self.ensure_ubo_ring_headroom(1024 * 1024)?
        };
        let ubo_gpu_copies = &mut scratch.ubo_gpu_copies;
        let mut dyn_offsets = [0u32; super::descriptors::MAX_DYNAMIC_UBOS];
        let mut dyn_offset_count = 0u8;
        let mut desc_set_already_written = false;
        let mut retire_persistent_now = false;
        let mut persistent_pool_refused = false;
        let setup_res: Res<(vk::DescriptorPool, vk::DescriptorSet)> = (|| {
            let ctx = self.context.as_ref().ok_or_else(finished_err)?;
            let (_, dev) = dev_handles(ctx)?;
            let mut all_ubos_persistent = true;
            if !req.ubos.is_empty() {
                for (binding_idx, (binding, ubo)) in req.ubos.iter().enumerate() {
                    match ubo {
                        ResidentComputeUbo::Inline(data, cbuf_id) => {
                            if let Some((r_id, pos_abs, phys_off, pre_len)) = data.as_pre_staged() {
                                let buf = self.ubo_ring.vk_buffer();
                                if buf == vk::Buffer::null()
                                    || pre_len < 16
                                    || !self.ubo_ring.note_reuse_prestaged(
                                        r_id,
                                        pos_abs,
                                        u64::from(pre_len),
                                    )
                                {
                                    return Err(E::RecorderStateViolation(
                                        "stale_prestaged_compute_ubo_ring",
                                    ));
                                }
                                ubo_descs.push((
                                    *binding,
                                    buf,
                                    u64::from(phys_off),
                                    u64::from(pre_len),
                                ));
                                continue;
                            }
                            let padded;
                            let src: &[u8] = if data.len() >= 16 {
                                data.as_ref()
                            } else {
                                let mut p = data.to_vec();
                                p.resize(16, 0);
                                padded = p;
                                padded.as_slice()
                            };
                            let size = u64::try_from(src.len()).unwrap_or(16);
                            let size_u32 = u32::try_from(size).ok();
                            let miss_set = if *cbuf_id != 0
                                && let Some(slen) = size_u32
                            {
                                match self.uniform_keep_cache.get_or_set_idx_for_binding(
                                    binding_idx,
                                    *cbuf_id,
                                    slen,
                                    self.ubo_ring.head_abs(),
                                    self.ubo_ring.static_head_abs(),
                                ) {
                                    Ok((off, pos_abs)) => {
                                        let buf = self.ubo_ring.vk_buffer();
                                        if buf != vk::Buffer::null() {
                                            self.ubo_ring.note_reuse(pos_abs);
                                            ubo_descs.push((*binding, buf, off, size));
                                            continue;
                                        }
                                        None
                                    }
                                    Err((set_idx, promote_static)) => {
                                        Some((set_idx, slen, promote_static))
                                    }
                                }
                            } else {
                                None
                            };
                            let staged = if miss_set.is_some_and(|(_, _, promote)| promote) {
                                self.ubo_ring
                                    .stage_static_ubo(ctx, src, ubo_ring_align, ubo_static_safe_end)
                                    .or_else(|| {
                                        self.ubo_ring.stage_ubo(
                                            ctx,
                                            src,
                                            ubo_ring_align,
                                            ubo_ring_safe_end,
                                        )
                                    })
                            } else {
                                self.ubo_ring.stage_ubo(
                                    ctx,
                                    src,
                                    ubo_ring_align,
                                    ubo_ring_safe_end,
                                )
                            };
                            let (vk_buf, offset) = if let Some((buf, off, pos_abs)) = staged {
                                if let Some((set_idx, slen, _)) = miss_set {
                                    self.uniform_keep_cache
                                        .insert_at_set_after_miss_for_binding(
                                            binding_idx,
                                            set_idx,
                                            *cbuf_id,
                                            slen,
                                            pos_abs,
                                        );
                                }
                                (buf, off)
                            } else {
                                all_ubos_persistent = false;
                                let arena = &mut self.upload_arena;
                                alloc_transient_buffer(
                                    ctx,
                                    arena,
                                    src,
                                    ubo_ring_align,
                                    vk::BufferUsageFlags::UNIFORM_BUFFER,
                                    host_flags,
                                    transient,
                                )?
                            };
                            ubo_descs.push((*binding, vk_buf, offset, size));
                        }
                        ResidentComputeUbo::ResidentSsbo {
                            content_id,
                            buf_offset,
                            len,
                            snapshot_copy,
                        } => {
                            let size = u64::try_from((*len).max(16)).unwrap_or(16);
                            let req_end = buf_offset
                                .checked_add(size)
                                .ok_or(E::RecorderStateViolation("ubo_range_overflow"))?;
                            let src_buf = self
                                .resident_ssbos
                                .buffer_range_by_content_id(
                                    ctx,
                                    *content_id,
                                    *buf_offset,
                                    req_end,
                                    host_flags,
                                )?
                                .ok_or(E::RecorderStateViolation("missing_resident_compute_ubo"))?;
                            if !snapshot_copy
                                && buf_offset.is_multiple_of(min_ubo_align)
                                && (!use_dynamic_ubos || u32::try_from(*buf_offset).is_ok())
                            {
                                ubo_descs.push((*binding, src_buf, *buf_offset, size));
                            } else {
                                all_ubos_persistent = false;
                                let dst = match take_pooled_buffer(
                                    &mut self.compute_state.ubo_pool,
                                    size,
                                ) {
                                    Some(b) => b,
                                    None => VkBufferEntry::create(
                                        ctx,
                                        size,
                                        vk::BufferUsageFlags::UNIFORM_BUFFER
                                            .bitor(vk::BufferUsageFlags::TRANSFER_DST),
                                        Mpf::DEVICE_LOCAL,
                                        true,
                                    )?,
                                };
                                let dst_buf = dst.buffer;
                                transient.compute_ubo_bufs.push(dst);
                                ubo_gpu_copies.push((src_buf, *buf_offset, dst_buf, size));
                                ubo_descs.push((*binding, dst_buf, 0, size));
                            }
                        }
                    }
                }
            }
            if ubo_descs.len() > 1 && ubo_descs.windows(2).any(|w| w[0].0 > w[1].0) {
                ubo_descs.sort_unstable_by_key(|&(b, ..)| b);
            }
            if use_dynamic_ubos {
                for &(_, _, offset, _) in ubo_descs.iter() {
                    let off_u32 = u32::try_from(offset).map_err(|_| {
                        E::RecorderStateViolation("compute_ubo_dynamic_offset_overflow")
                    })?;
                    let idx = usize::from(dyn_offset_count);
                    let slot = dyn_offsets.get_mut(idx).ok_or(
                        E::RecorderStateViolation("compute_ubo_dynamic_offset_count_overflow"),
                    )?;
                    *slot = off_u32;
                    dyn_offset_count = dyn_offset_count.saturating_add(1);
                }
            }
            for (binding, slice, writable) in &req.ssbos {
                match slice {
                    ResidentComputeSsboSlice::Resident {
                        content_id,
                        buf_offset,
                        len,
                        sub_offset,
                        dirty_len,
                    } => {
                        let is_image = buffer_images.contains(binding);
                        let size = if is_image { *len } else { (*len).max(4) } as u64;
                        let req_end = buf_offset
                            .checked_add(size)
                            .ok_or(E::RecorderStateViolation("ssbo_range_overflow"))?;
                        let vk_buf = self
                            .resident_ssbos
                            .buffer_range_by_content_id(
                                ctx,
                                *content_id,
                                *buf_offset,
                                req_end,
                                host_flags,
                            )?
                            .ok_or(E::RecorderStateViolation("missing_resident_compute_ssbo"))?;
                        if is_image {
                            texels_in_buffers.push((*binding, vk_buf, *buf_offset, size));
                        } else {
                            ssbo_descs.push((*binding, vk_buf, *buf_offset, size));
                        }
                        if *writable {
                            let dirty_start = buf_offset.saturating_add(*sub_offset as u64);
                            let clamped_dirty = (*dirty_len).min(len.saturating_sub(*sub_offset));
                            if clamped_dirty > 0 {
                                resident_writable_ssbos.push((
                                    *binding,
                                    *content_id,
                                    dirty_start,
                                    clamped_dirty,
                                ));
                            }
                        }
                    }
                    ResidentComputeSsboSlice::Inline(data) => {
                        let size = u64::try_from(data.len().max(4)).unwrap_or(4);
                        let buf = if *writable {
                            match take_pooled_buffer(
                                &mut self.compute_state.ssbo_readback_pool,
                                size,
                            ) {
                                Some(b) => b,
                                None => VkBufferEntry::create_readback(
                                    ctx,
                                    size,
                                    vk::BufferUsageFlags::STORAGE_BUFFER,
                                )?,
                            }
                        } else {
                            match take_pooled_buffer(&mut self.compute_state.ssbo_upload_pool, size)
                            {
                                Some(b) => b,
                                None => VkBufferEntry::create(
                                    ctx,
                                    size,
                                    vk::BufferUsageFlags::STORAGE_BUFFER,
                                    HOST_VISIBLE_COHERENT,
                                    true,
                                )?,
                            }
                        };
                        let vk_buf = buf.buffer;
                        buf.write_host(ctx, data)?;
                        inline_ssbo_bufs.push((*binding, buf, data.len(), *writable));
                        ssbo_descs.push((*binding, vk_buf, 0, size));
                    }
                }
            }
            for group in &req.shared_ssbos {
                if let Some(meta) = group.resident {
                    let group_len = u64::try_from(meta.span_len)
                        .map_err(|_| E::RecorderStateViolation("ssbo_range_overflow"))?;
                    // Whoever joined an image to the buffers knows where a view of it can start.
                    let align = |binding| {
                        if buffer_images.contains(&binding) {
                            1
                        } else {
                            min_ssbo_align
                        }
                    };
                    validate_shared_group_bounds(group_len, &group.members, align)?;
                    let req_end = meta
                        .buf_offset
                        .checked_add(group_len)
                        .ok_or(E::RecorderStateViolation("ssbo_range_overflow"))?;
                    let vk_buf = self
                        .resident_ssbos
                        .buffer_range_by_content_id(
                            ctx,
                            meta.content_id,
                            meta.buf_offset,
                            req_end,
                            host_flags,
                        )?
                        .ok_or(E::RecorderStateViolation("missing_resident_compute_ssbo"))?;
                    for &(_, binding, offset, range) in &group.members {
                        let descs: &mut Vec<_> = if buffer_images.contains(&binding) {
                            texels_in_buffers
                        } else {
                            ssbo_descs
                        };
                        let offset = meta.buf_offset.saturating_add(offset);
                        descs.push((binding, vk_buf, offset, range));
                    }
                    if group.writable {
                        if group.dirty_spans.is_empty() {
                            let dirty_len = meta.span_len.saturating_sub(meta.sub_offset);
                            if dirty_len > 0 {
                                resident_writable_ssbos.push((
                                    group.readback_binding,
                                    meta.content_id,
                                    meta.buf_offset.saturating_add(meta.sub_offset as u64),
                                    dirty_len,
                                ));
                            }
                        } else {
                            for &(rel_off, span_len) in &group.dirty_spans {
                                let clamped = span_len.min(meta.span_len.saturating_sub(rel_off));
                                if clamped > 0 {
                                    resident_writable_ssbos.push((
                                        group.readback_binding,
                                        meta.content_id,
                                        meta.buf_offset.saturating_add(rel_off as u64),
                                        clamped,
                                    ));
                                }
                            }
                        }
                    }
                    continue;
                }
                let group_len = u64::try_from(group.bytes.len())
                    .map_err(|_| E::RecorderStateViolation("ssbo_range_overflow"))?;
                validate_shared_ssbo_group_bounds(group_len, &group.members, min_ssbo_align)?;
                let buf = if group.writable {
                    match take_pooled_buffer(&mut self.compute_state.ssbo_readback_pool, group_len)
                    {
                        Some(b) => b,
                        None => VkBufferEntry::create_readback(
                            ctx,
                            group_len,
                            vk::BufferUsageFlags::STORAGE_BUFFER,
                        )?,
                    }
                } else {
                    match take_pooled_buffer(&mut self.compute_state.ssbo_upload_pool, group_len) {
                        Some(b) => b,
                        None => VkBufferEntry::create(
                            ctx,
                            group_len,
                            vk::BufferUsageFlags::STORAGE_BUFFER,
                            HOST_VISIBLE_COHERENT,
                            true,
                        )?,
                    }
                };
                let vk_buf = buf.buffer;
                buf.write_host(ctx, &group.bytes)?;
                inline_ssbo_bufs.push((
                    group.readback_binding,
                    buf,
                    group.bytes.len(),
                    group.writable,
                ));
                for &(_, binding, offset, range) in &group.members {
                    ssbo_descs.push((binding, vk_buf, offset, range));
                }
            }
            let id_swiz = [
                vk::ComponentSwizzle::IDENTITY,
                vk::ComponentSwizzle::IDENTITY,
                vk::ComponentSwizzle::IDENTITY,
                vk::ComponentSwizzle::IDENTITY,
            ];
            for (img_idx, img) in req.storage_images.iter().enumerate() {
                let in_buffer = texels_in_buffers
                    .iter()
                    .find(|texels| texels.0 == img.binding);
                if let Some(&(binding, buffer, offset, len)) = in_buffer {
                    let view = view_of_texels(ctx, buffer, img.vk_format, (offset, len))?;
                    transient.buffer_views.push(view);
                    storage_texel_views.push((binding, view));
                    continue;
                }
                if img.is_texel_buffer {
                    let tb = crate::kepler_compute_sink::TransientTexelBuffer::create(
                        ctx,
                        img.binding,
                        img.vk_format,
                        &img.pixels,
                        img.writable,
                    )?;
                    inline_texel_bufs.push(tb);
                    continue;
                }
                if let Some(ref surface_key) = img.resident_surface {
                    let view_type = match img.target {
                        viberden_shader::TexTarget::Color3D => vk::ImageViewType::TYPE_3D,
                        viberden_shader::TexTarget::ColorArray2D => {
                            vk::ImageViewType::TYPE_2D_ARRAY
                        }
                        _ => vk::ImageViewType::TYPE_2D,
                    };
                    let handle = storage_handles
                        .get(img_idx)
                        .copied()
                        .flatten()
                        .or_else(|| {
                            self.resident_surfaces.find_with_id(
                                surface_key,
                                img.resident_handle,
                                img.resident_image_id,
                            )
                        })
                        .ok_or_else(finished_err)?;
                    let entry = self
                        .resident_surfaces
                        .get_mut_by_handle(handle)
                        .ok_or_else(finished_err)?;
                    let view = entry.get_or_create_view(
                        dev,
                        (
                            img.vk_format,
                            vk::ImageAspectFlags::COLOR,
                            id_swiz,
                            view_type,
                        ),
                    )?;
                    self.resident_surfaces.touch_handle(handle);
                    resident_storage_views.push((
                        img.binding,
                        handle,
                        img_idx,
                        view,
                        img.writable,
                    ));
                } else {
                    let ti = create_transient_image_pooled(
                        ctx,
                        &TransientImageDesc {
                            target: img.target,
                            vk_format: img.vk_format,
                            aspect: vk::ImageAspectFlags::COLOR,
                            width: img.width,
                            height: img.height,
                            depth: img.depth,
                            array_layers: img.array_layers,
                            view_layers: img.array_layers,
                            mip_levels: 1,
                            usage: STORAGE_IMG_USAGE,
                            swizzle: id_swiz,
                            sampler_cfg: None,
                            mip_regions: &[],
                            pixels: &img.pixels,
                            binding: img.binding,
                            writable: img.writable,
                            metadata_only: false,
                        },
                        Some(&mut self.compute_state.image_pool),
                        Some(&mut self.compute_state.img_upload_staging_pool),
                        Some(&mut self.compute_state.img_readback_staging_pool),
                    )?;
                    inline_storage_imgs.push(ti);
                }
            }
            for (tex_idx, tex) in req.sampled_textures.iter().enumerate() {
                if let Some(window) = tex.texel_window {
                    let view = window.view(ctx, &mut self.resident_ssbos, tex.vk_format)?;
                    transient.buffer_views.push(view);
                    uniform_texel_views.push((tex.binding, view));
                    continue;
                }
                if tex.is_texel_buffer {
                    let view = self.texel_buffers.view(
                        ctx,
                        &TexelBufferUse {
                            binding: tex.binding,
                            format: tex.vk_format,
                            texels: &tex.pixels,
                            only_width: tex.metadata_only.then_some(tex.width),
                            content_id: tex.content_id,
                        },
                        &self.perf.texel_buffers,
                        &mut self.pending_transient.compute_texel_buffers,
                    )?;
                    uniform_texel_views.push((tex.binding, view));
                    continue;
                }
                if tex.resident_assemble.is_some()
                    || (tex.resident_surface.is_none()
                        && (tex.content_id != 0 || tex.metadata_only))
                {
                    continue;
                }
                if let Some(ref surface_key) = tex.resident_surface {
                    let sampler = resident_sampled_samplers
                        .get(tex_idx)
                        .and_then(|s| *s)
                        .ok_or_else(finished_err)?;
                    let (_, view_type, _) = tex_target_to_vk_types(tex.target);
                    self.device_limits.check_view(view_type)?;
                    let handle = sampled_handles
                        .get(tex_idx)
                        .copied()
                        .flatten()
                        .or_else(|| {
                            self.resident_surfaces.find_with_id(
                                surface_key,
                                tex.resident_handle,
                                tex.resident_image_id,
                            )
                        })
                        .ok_or_else(finished_err)?;
                    let entry = self
                        .resident_surfaces
                        .get_mut_by_handle(handle)
                        .ok_or_else(finished_err)?;
                    let view = entry.get_or_create_view(
                        dev,
                        (tex.vk_format, tex.aspect, tex.swizzle, view_type),
                    )?;
                    let is_also_storage = resident_storage_views
                        .iter()
                        .any(|&(_, h, ..)| h == handle);
                    let layout = if is_also_storage || self.use_general_resident_layout {
                        Lay::GENERAL
                    } else if entry.key.is_depth_stencil {
                        Lay::DEPTH_STENCIL_READ_ONLY_OPTIMAL
                    } else {
                        Lay::SHADER_READ_ONLY_OPTIMAL
                    };
                    let aspect_all = if entry.key.is_depth_stencil {
                        if entry.base_format == vk::Format::D32_SFLOAT {
                            vk::ImageAspectFlags::DEPTH
                        } else {
                            vk::ImageAspectFlags::DEPTH.bitor(vk::ImageAspectFlags::STENCIL)
                        }
                    } else {
                        vk::ImageAspectFlags::COLOR
                    };
                    self.resident_surfaces.touch_handle(handle);
                    resident_sampled_views.push((
                        tex.binding,
                        handle,
                        tex_idx,
                        view,
                        sampler,
                        layout,
                        aspect_all,
                    ));
                    continue;
                }
                let ti = create_transient_image_pooled(
                    ctx,
                    &TransientImageDesc {
                        target: tex.target,
                        vk_format: tex.vk_format,
                        aspect: tex.aspect,
                        width: tex.width,
                        height: tex.height,
                        depth: tex.depth,
                        array_layers: tex.array_layers,
                        view_layers: tex.view_layers,
                        mip_levels: tex.mip_levels,
                        usage: SAMPLED_IMG_USAGE,
                        swizzle: tex.swizzle,
                        sampler_cfg: Some(tex.sampler),
                        mip_regions: &tex.mip_regions,
                        pixels: &tex.pixels,
                        binding: tex.binding,
                        writable: false,
                        metadata_only: tex.metadata_only,
                    },
                    Some(&mut self.compute_state.image_pool),
                    Some(&mut self.compute_state.img_upload_staging_pool),
                    Some(&mut self.compute_state.img_readback_staging_pool),
                )?;
                inline_sampled_imgs.push(ti);
            }

            let total_simgs = resident_storage_views
                .len()
                .saturating_add(inline_storage_imgs.len());
            let total_sampled = resident_sampled_views
                .len()
                .saturating_add(resident_static_sampled_views.len())
                .saturating_add(inline_sampled_imgs.len());
            let total_texel = inline_texel_bufs
                .len()
                .saturating_add(storage_texel_views.len())
                .saturating_add(uniform_texel_views.len());
            if use_push_desc
                || (ubo_descs.is_empty()
                    && ssbo_descs.is_empty()
                    && total_simgs == 0
                    && total_sampled == 0
                    && total_texel == 0)
            {
                return Ok((vk::DescriptorPool::null(), vk::DescriptorSet::null()));
            }
            // Fast path: reuse an already-written descriptor set from `persistent_desc_cache`
            // (using `UNIFORM_BUFFER_DYNAMIC` offsets) or `desc_set_cache`.
            let cacheable_shape = total_texel == 0
                && ubo_descs.len() <= 16
                && ssbo_descs.len() <= 16
                && ubo_descs.len().saturating_add(ssbo_descs.len()) <= 16
                && total_sampled <= 16
                && total_simgs <= 16
                && total_sampled.saturating_add(total_simgs) <= 16;
            let can_use_persistent = self.persistent_desc_pool != vk::DescriptorPool::null()
                && cacheable_shape
                && (use_dynamic_ubos || ubo_descs.is_empty())
                && all_ubos_persistent
                && ubo_gpu_copies.is_empty()
                && inline_ssbo_bufs.is_empty()
                && inline_storage_imgs.is_empty()
                && inline_sampled_imgs.is_empty();
            let cacheable_set =
                cacheable_shape && self.reusable_desc_pool != vk::DescriptorPool::null();
            if can_use_persistent {
                let layout_raw = vk::Handle::as_raw(set_layout);
                let clear_gen = self.persistent_desc_cache.clear_gen();
                if let Some(hit_set) = self.compute_state.set0_l0.lookup(
                    layout_raw,
                    clear_gen,
                    use_dynamic_ubos,
                    ubo_descs,
                    ssbo_descs,
                    resident_sampled_views,
                    resident_static_sampled_views,
                    resident_storage_views,
                ) {
                    self.persistent_desc_cache.bump_pers_hit();
                    desc_set_already_written = true;
                    return Ok((vk::DescriptorPool::null(), hit_set));
                }
            }
            if can_use_persistent || cacheable_set {
                let mut ubo_arr = [(0u32, vk::DescriptorBufferInfo::default()); 16];
                for (slot, &(binding, buffer, offset, range)) in
                    ubo_arr.iter_mut().zip(ubo_descs.iter())
                {
                    let desc_offset = if use_dynamic_ubos { 0 } else { offset };
                    *slot = (
                        binding,
                        vk::DescriptorBufferInfo::default()
                            .buffer(buffer)
                            .offset(desc_offset)
                            .range(range),
                    );
                }
                let mut ssbo_arr = [(0u32, vk::DescriptorBufferInfo::default()); 16];
                for (slot, &(binding, buffer, offset, range)) in
                    ssbo_arr.iter_mut().zip(ssbo_descs.iter())
                {
                    *slot = (
                        binding,
                        vk::DescriptorBufferInfo::default()
                            .buffer(buffer)
                            .offset(offset)
                            .range(range),
                    );
                }
                let mut img_arr = [(0u32, vk::DescriptorImageInfo::default()); 16];
                let mut img_n = 0_usize;
                for &(binding, _, _, view, sampler, layout, _) in resident_sampled_views.iter() {
                    if let Some(slot) = img_arr.get_mut(img_n) {
                        *slot = (
                            binding,
                            vk::DescriptorImageInfo::default()
                                .sampler(sampler)
                                .image_view(view)
                                .image_layout(layout),
                        );
                        img_n = img_n.saturating_add(1);
                    }
                }
                for &(binding, view, sampler) in resident_static_sampled_views.iter() {
                    if let Some(slot) = img_arr.get_mut(img_n) {
                        *slot = (
                            binding,
                            vk::DescriptorImageInfo::default()
                                .sampler(sampler)
                                .image_view(view)
                                .image_layout(Lay::SHADER_READ_ONLY_OPTIMAL),
                        );
                        img_n = img_n.saturating_add(1);
                    }
                }
                for img in &*inline_sampled_imgs {
                    if let Some(slot) = img_arr.get_mut(img_n) {
                        *slot = (
                            img.binding,
                            vk::DescriptorImageInfo::default()
                                .sampler(img.sampler.unwrap_or(vk::Sampler::null()))
                                .image_view(img.view)
                                .image_layout(Lay::SHADER_READ_ONLY_OPTIMAL),
                        );
                        img_n = img_n.saturating_add(1);
                    }
                }
                let mut simg_arr = [(0u32, vk::DescriptorImageInfo::default()); 16];
                let mut simg_n = 0_usize;
                for &(binding, _, _, view, _) in resident_storage_views.iter() {
                    if let Some(slot) = simg_arr.get_mut(simg_n) {
                        *slot = (
                            binding,
                            vk::DescriptorImageInfo::default()
                                .image_view(view)
                                .image_layout(Lay::GENERAL),
                        );
                        simg_n = simg_n.saturating_add(1);
                    }
                }
                for img in &*inline_storage_imgs {
                    if let Some(slot) = simg_arr.get_mut(simg_n) {
                        *slot = (
                            img.binding,
                            vk::DescriptorImageInfo::default()
                                .image_view(img.view)
                                .image_layout(Lay::GENERAL),
                        );
                        simg_n = simg_n.saturating_add(1);
                    }
                }
                let ubo_slice = ubo_arr.get(..ubo_descs.len()).unwrap_or(&[]);
                let ssbo_slice = ssbo_arr.get(..ssbo_descs.len()).unwrap_or(&[]);
                let img_slice = img_arr.get(..img_n).unwrap_or(&[]);
                let simg_slice = simg_arr.get(..simg_n).unwrap_or(&[]);
                let write_cached_set = |set: vk::DescriptorSet| {
                    let mut writes_stack = [vk::WriteDescriptorSet::default(); 32];
                    let mut w_n = 0_usize;
                    for (binding, info) in ubo_slice {
                        if let Some(slot) = writes_stack.get_mut(w_n) {
                            *slot = vk::WriteDescriptorSet::default()
                                .dst_set(set)
                                .dst_binding(*binding)
                                .descriptor_type(ubo_desc_ty)
                                .buffer_info(std::slice::from_ref(info));
                            w_n = w_n.saturating_add(1);
                        }
                    }
                    for (binding, info) in ssbo_slice {
                        let (b, elem) = viberden_shader::split_array_binding(*binding);
                        if let Some(slot) = writes_stack.get_mut(w_n) {
                            *slot = vk::WriteDescriptorSet::default()
                                .dst_set(set)
                                .dst_binding(b)
                                .dst_array_element(elem)
                                .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                                .buffer_info(std::slice::from_ref(info));
                            w_n = w_n.saturating_add(1);
                        }
                    }
                    for (binding, info) in img_slice {
                        if let Some(slot) = writes_stack.get_mut(w_n) {
                            *slot = vk::WriteDescriptorSet::default()
                                .dst_set(set)
                                .dst_binding(*binding)
                                .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
                                .image_info(std::slice::from_ref(info));
                            w_n = w_n.saturating_add(1);
                        }
                    }
                    for (binding, info) in simg_slice {
                        if let Some(slot) = writes_stack.get_mut(w_n) {
                            *slot = vk::WriteDescriptorSet::default()
                                .dst_set(set)
                                .dst_binding(*binding)
                                .descriptor_type(vk::DescriptorType::STORAGE_IMAGE)
                                .image_info(std::slice::from_ref(info));
                            w_n = w_n.saturating_add(1);
                        }
                    }
                    // SAFETY: `set` and stack descriptor info arrays live across the call.
                    unsafe {
                        dev.update_descriptor_sets(writes_stack.get(..w_n).unwrap_or(&[]), &[]);
                    }
                };
                if can_use_persistent {
                    let layout_raw = vk::Handle::as_raw(set_layout);
                    let clear_gen = self.persistent_desc_cache.clear_gen();
                    match self.persistent_desc_cache.get_hit_or_compute_hash(
                        set_layout,
                        ubo_slice,
                        ssbo_slice,
                        img_slice,
                        simg_slice,
                    ) {
                        Ok(cached_set) => {
                            self.persistent_desc_cache.bump_pers_hit();
                            self.compute_state.set0_l0.insert(
                                layout_raw,
                                clear_gen,
                                use_dynamic_ubos,
                                ubo_descs,
                                ssbo_descs,
                                resident_sampled_views,
                                resident_static_sampled_views,
                                resident_storage_views,
                                cached_set,
                            );
                            desc_set_already_written = true;
                            return Ok((vk::DescriptorPool::null(), cached_set));
                        }
                        Err(hash) => {
                            let alloc_info = vk::DescriptorSetAllocateInfo::default()
                                .descriptor_pool(self.persistent_desc_pool)
                                .set_layouts(std::slice::from_ref(&set_layout));
                            let mut set = vk::DescriptorSet::null();
                            // SAFETY: `dev`, `persistent_desc_pool`, and `set_layout` are valid handles
                            // and `descriptor_set_count == 1`.
                            let alloc_res = unsafe {
                                (dev.fp_v1_0().allocate_descriptor_sets)(
                                    dev.handle(),
                                    &raw const alloc_info,
                                    &raw mut set,
                                )
                            };
                            if alloc_res == vk::Result::SUCCESS && set != vk::DescriptorSet::null()
                            {
                                write_cached_set(set);
                                self.persistent_desc_cache.insert_from_infos_tracking(
                                    hash,
                                    set_layout,
                                    ubo_slice,
                                    ssbo_slice,
                                    img_slice,
                                    simg_slice,
                                    self.ubo_ring.vk_buffer(),
                                    set,
                                );
                                self.compute_state.set0_l0.insert(
                                    layout_raw,
                                    clear_gen,
                                    use_dynamic_ubos,
                                    ubo_descs,
                                    ssbo_descs,
                                    resident_sampled_views,
                                    resident_static_sampled_views,
                                    resident_storage_views,
                                    set,
                                );
                                self.persistent_desc_pool_allocs =
                                    self.persistent_desc_pool_allocs.saturating_add(1);
                                if self.persistent_desc_pool_allocs
                                    >= super::batch::MAX_PERSISTENT_DESC_POOL_ALLOCS_BEFORE_ROTATE
                                {
                                    retire_persistent_now = true;
                                }
                                desc_set_already_written = true;
                                return Ok((vk::DescriptorPool::null(), set));
                            }
                            persistent_pool_refused = true;
                        }
                    }
                }
                if cacheable_set {
                    match self.desc_set_cache.get_hit_or_compute_hash(
                        set_layout,
                        ubo_slice,
                        ssbo_slice,
                        img_slice,
                        simg_slice,
                    ) {
                        Ok(cached_set) => {
                            desc_set_already_written = true;
                            return Ok((vk::DescriptorPool::null(), cached_set));
                        }
                        Err(hash) => {
                            let alloc_info = vk::DescriptorSetAllocateInfo::default()
                                .descriptor_pool(self.reusable_desc_pool)
                                .set_layouts(std::slice::from_ref(&set_layout));
                            let mut set = vk::DescriptorSet::null();
                            // SAFETY: `dev`, `reusable_desc_pool`, and `set_layout` are valid handles
                            // and `descriptor_set_count == 1`.
                            let alloc_res = unsafe {
                                (dev.fp_v1_0().allocate_descriptor_sets)(
                                    dev.handle(),
                                    &raw const alloc_info,
                                    &raw mut set,
                                )
                            };
                            if alloc_res == vk::Result::SUCCESS && set != vk::DescriptorSet::null()
                            {
                                write_cached_set(set);
                                self.desc_set_cache.insert_from_infos(
                                    hash,
                                    set_layout,
                                    ubo_slice,
                                    ssbo_slice,
                                    img_slice,
                                    simg_slice,
                                    set,
                                );
                                self.reusable_desc_pool_allocs =
                                    self.reusable_desc_pool_allocs.saturating_add(1);
                                desc_set_already_written = true;
                                return Ok((vk::DescriptorPool::null(), set));
                            }
                        }
                    }
                }
            }
            // Non-cacheable path (texel buffers, >16 bindings, or reusable pool exhausted):
            // allocate from reusable pool or fallback 1-set pool and update below.
            let mut pool_sizes = Vec::with_capacity(6);
            for (ty, count) in [
                (ubo_desc_ty, ubo_descs.len()),
                (vk::DescriptorType::STORAGE_BUFFER, ssbo_descs.len()),
                (vk::DescriptorType::STORAGE_IMAGE, total_simgs),
                (
                    vk::DescriptorType::STORAGE_TEXEL_BUFFER,
                    inline_texel_bufs
                        .len()
                        .saturating_add(storage_texel_views.len()),
                ),
                (vk::DescriptorType::COMBINED_IMAGE_SAMPLER, total_sampled),
                (
                    vk::DescriptorType::UNIFORM_TEXEL_BUFFER,
                    uniform_texel_views.len(),
                ),
            ] {
                if count > 0 {
                    pool_sizes.push(vk::DescriptorPoolSize {
                        ty,
                        descriptor_count: u32::try_from(count).unwrap_or(1),
                    });
                }
            }
            if !cacheable_set && self.reusable_desc_pool != vk::DescriptorPool::null() {
                let alloc_info = vk::DescriptorSetAllocateInfo::default()
                    .descriptor_pool(self.reusable_desc_pool)
                    .set_layouts(std::slice::from_ref(&set_layout));
                let mut set = vk::DescriptorSet::null();
                // SAFETY: `self.reusable_desc_pool` and `set_layout` are live handles on `dev`.
                let alloc_res = unsafe {
                    (dev.fp_v1_0().allocate_descriptor_sets)(
                        dev.handle(),
                        &raw const alloc_info,
                        &raw mut set,
                    )
                };
                if alloc_res == vk::Result::SUCCESS && set != vk::DescriptorSet::null() {
                    return Ok((vk::DescriptorPool::null(), set));
                }
            }
            let pool_info = vk::DescriptorPoolCreateInfo::default()
                .max_sets(1)
                .pool_sizes(&pool_sizes);
            // SAFETY: `dev` is live and `pool_sizes` is non-empty.
            let desc_pool = unsafe { dev.create_descriptor_pool(&pool_info, None) }
                .map_err(|e| vk_err("vkCreateDescriptorPool", e))?;
            let alloc_info = vk::DescriptorSetAllocateInfo::default()
                .descriptor_pool(desc_pool)
                .set_layouts(std::slice::from_ref(&set_layout));
            // SAFETY: `desc_pool` and `set_layout` are live handles on `dev`.
            let sets = match unsafe { dev.allocate_descriptor_sets(&alloc_info) } {
                Ok(s) => s,
                Err(e) => {
                    // SAFETY: `desc_pool` was just created and is unreferenced.
                    unsafe { dev.destroy_descriptor_pool(desc_pool, None) };
                    return Err(vk_err("vkAllocateDescriptorSets", e));
                }
            };
            let Some(&set) = sets.first() else {
                // SAFETY: `desc_pool` was just created and is unreferenced.
                unsafe { dev.destroy_descriptor_pool(desc_pool, None) };
                return Err(vk_err(
                    "vkAllocateDescriptorSets",
                    vk::Result::ERROR_INITIALIZATION_FAILED,
                ));
            };
            Ok((desc_pool, set))
        })();

        let desc_set;
        (*descriptors, desc_set) = setup_res?;
        if *descriptors == vk::DescriptorPool::null()
            && desc_set != vk::DescriptorSet::null()
            && !desc_set_already_written
        {
            self.reusable_desc_pool_allocs = self.reusable_desc_pool_allocs.saturating_add(1);
        }

        // 4. Write descriptor set and record compute dispatch into the active 3D command buffer.
        if desc_set != vk::DescriptorSet::null() && !desc_set_already_written {
            let ctx = self.context.as_ref().ok_or_else(finished_err)?;
            let (_, dev) = dev_handles(ctx)?;
            let set = desc_set;
            let buf_infos = &mut scratch.buf_infos;
            buf_infos.clear();
            for &(_, buffer, offset, range) in ubo_descs.iter() {
                let desc_offset = if use_dynamic_ubos { 0 } else { offset };
                buf_infos.push(
                    vk::DescriptorBufferInfo::default()
                        .buffer(buffer)
                        .offset(desc_offset)
                        .range(range),
                );
            }
            for &(_, buffer, offset, range) in ssbo_descs.iter() {
                buf_infos.push(
                    vk::DescriptorBufferInfo::default()
                        .buffer(buffer)
                        .offset(offset)
                        .range(range),
                );
            }
            let img_infos = &mut scratch.img_infos;
            img_infos.clear();
            for &(_, _, _, view, _) in resident_storage_views.iter() {
                img_infos.push(
                    vk::DescriptorImageInfo::default()
                        .image_view(view)
                        .image_layout(Lay::GENERAL),
                );
            }
            for img in &*inline_storage_imgs {
                img_infos.push(
                    vk::DescriptorImageInfo::default()
                        .image_view(img.view)
                        .image_layout(Lay::GENERAL),
                );
            }
            for &(_, _, _, view, sampler, layout, _) in resident_sampled_views.iter() {
                img_infos.push(
                    vk::DescriptorImageInfo::default()
                        .sampler(sampler)
                        .image_view(view)
                        .image_layout(layout),
                );
            }
            for &(_, view, sampler) in resident_static_sampled_views.iter() {
                img_infos.push(
                    vk::DescriptorImageInfo::default()
                        .sampler(sampler)
                        .image_view(view)
                        .image_layout(Lay::SHADER_READ_ONLY_OPTIMAL),
                );
            }
            for img in &*inline_sampled_imgs {
                img_infos.push(
                    vk::DescriptorImageInfo::default()
                        .sampler(img.sampler.unwrap_or(vk::Sampler::null()))
                        .image_view(img.view)
                        .image_layout(Lay::SHADER_READ_ONLY_OPTIMAL),
                );
            }
            let mut writes = Vec::new();
            let mut next_buf_info = buf_infos.iter();
            for &(binding, _, _, _) in ubo_descs.iter() {
                if let Some(info) = next_buf_info.next() {
                    writes.push(
                        vk::WriteDescriptorSet::default()
                            .dst_set(set)
                            .dst_binding(binding)
                            .descriptor_type(ubo_desc_ty)
                            .buffer_info(std::slice::from_ref(info)),
                    );
                }
            }
            for &(binding, _, _, _) in ssbo_descs.iter() {
                let (binding, element) = viberden_shader::split_array_binding(binding);
                if let Some(info) = next_buf_info.next() {
                    writes.push(
                        vk::WriteDescriptorSet::default()
                            .dst_set(set)
                            .dst_binding(binding)
                            .dst_array_element(element)
                            .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                            .buffer_info(std::slice::from_ref(info)),
                    );
                }
            }
            let mut next_img_info = img_infos.iter();
            for &(binding, _, _, _, _) in resident_storage_views.iter() {
                if let Some(info) = next_img_info.next() {
                    writes.push(
                        vk::WriteDescriptorSet::default()
                            .dst_set(set)
                            .dst_binding(binding)
                            .descriptor_type(vk::DescriptorType::STORAGE_IMAGE)
                            .image_info(std::slice::from_ref(info)),
                    );
                }
            }
            for img in &*inline_storage_imgs {
                if let Some(info) = next_img_info.next() {
                    writes.push(
                        vk::WriteDescriptorSet::default()
                            .dst_set(set)
                            .dst_binding(img.binding)
                            .descriptor_type(vk::DescriptorType::STORAGE_IMAGE)
                            .image_info(std::slice::from_ref(info)),
                    );
                }
            }
            let views = inline_texel_bufs.iter().map(|tb| (tb.binding, &tb.view));
            for (binding, view) in
                views.chain(storage_texel_views.iter().map(|(b, view)| (*b, view)))
            {
                writes.push(
                    vk::WriteDescriptorSet::default()
                        .dst_set(set)
                        .dst_binding(binding)
                        .descriptor_type(vk::DescriptorType::STORAGE_TEXEL_BUFFER)
                        .texel_buffer_view(std::slice::from_ref(view)),
                );
            }
            for &(binding, _, _, _, _, _, _) in resident_sampled_views.iter() {
                if let Some(info) = next_img_info.next() {
                    writes.push(
                        vk::WriteDescriptorSet::default()
                            .dst_set(set)
                            .dst_binding(binding)
                            .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
                            .image_info(std::slice::from_ref(info)),
                    );
                }
            }
            for &(binding, _, _) in resident_static_sampled_views.iter() {
                if let Some(info) = next_img_info.next() {
                    writes.push(
                        vk::WriteDescriptorSet::default()
                            .dst_set(set)
                            .dst_binding(binding)
                            .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
                            .image_info(std::slice::from_ref(info)),
                    );
                }
            }
            for img in &*inline_sampled_imgs {
                if let Some(info) = next_img_info.next() {
                    writes.push(
                        vk::WriteDescriptorSet::default()
                            .dst_set(set)
                            .dst_binding(img.binding)
                            .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
                            .image_info(std::slice::from_ref(info)),
                    );
                }
            }
            for (binding, view) in uniform_texel_views.iter() {
                writes.push(
                    vk::WriteDescriptorSet::default()
                        .dst_set(set)
                        .dst_binding(*binding)
                        .descriptor_type(vk::DescriptorType::UNIFORM_TEXEL_BUFFER)
                        .texel_buffer_view(std::slice::from_ref(view)),
                );
            }
            // SAFETY: `set` and all descriptor info slices live across `vkUpdateDescriptorSets`.
            unsafe { dev.update_descriptor_sets(&writes, &[]) };
        }

        if !self.pending_surface_clears.is_empty() {
            let mut to_flush = Vec::new();
            let mut remaining = Vec::with_capacity(self.pending_surface_clears.len());
            for pc in std::mem::take(&mut self.pending_surface_clears) {
                let h = pc.handle;
                let touched = resident_storage_views.iter().any(|&(_, sh, ..)| sh == h)
                    || resident_sampled_views.iter().any(|&(_, sh, ..)| sh == h)
                    || cp_mip_chain_copies.iter().flat_map(MipChainCopy::surfaces).any(|k| {
                        self.resident_surfaces.handle_for_key(k) == Some(h)
                    })
                    || (heap_set.is_some()
                        && self.bindless_heap.as_ref().is_some_and(|bh| {
                            self.resident_surfaces
                                .get_by_handle(h)
                                .is_some_and(|e| e.views.values().any(|v| bh.active_contains_view(*v)))
                        }));
                if touched {
                    to_flush.push(pc);
                } else {
                    remaining.push(pc);
                }
            }
            self.pending_surface_clears = remaining;
            if !to_flush.is_empty() {
                self.flush_pending_surface_clear_list(to_flush)?;
            }
        }
        let cb = self.acquire_batched_command_buffer()?;
        if self.active_render_pass.is_some() {
            super::resident_draw::record_rp_end_cause(6);
            self.end_active_render_pass(dev, cb);
        }
        let prof_haz_mask: u32;
        {
            // Hazard-tracked compute barrier: emit COMPUTE->COMPUTE|TRANSFER only when this
            // dispatch reads or writes a surface/SSBO dirtied by an earlier compute dispatch
            // (or binds the bindless heap while a compute-written surface is pending).
            let haz_inline = self.cp_dirty_any_inline;
            let haz_gfx = self.gfx_wrote_general_surface || !self.gfx_dirty_ssbos.is_empty();
            let haz_heap = heap_set.is_some()
                && !self.cp_dirty_surfaces.is_empty()
                && self.bindless_heap.as_ref().is_some_and(|h| {
                    self.cp_dirty_surfaces.iter().any(|&handle| {
                        self.resident_surfaces
                            .get_by_handle(handle)
                            .is_some_and(|e| e.views.values().any(|v| h.active_contains_view(*v)))
                    })
                });
            let haz_rsimg = !self.cp_dirty_surfaces.is_empty()
                && resident_storage_views
                    .iter()
                    .any(|&(_, h, ..)| self.cp_dirty_surfaces.contains(&h));
            let haz_rsamp = !self.cp_dirty_surfaces.is_empty()
                && resident_sampled_views
                    .iter()
                    .any(|&(_, h, ..)| self.cp_dirty_surfaces.contains(&h));
            let haz_mip = !self.cp_dirty_surfaces.is_empty()
                && cp_mip_chain_copies
                    .iter()
                    .flat_map(MipChainCopy::surfaces)
                    .any(|k| {
                        self.resident_surfaces
                            .find(k, None)
                            .is_some_and(|h| self.cp_dirty_surfaces.contains(&h))
                    });
            let haz_ssbo = !self.cp_dirty_ssbos.is_empty()
                && (req.ssbos.iter().any(|(_, s, _)| {
                    matches!(
                        s,
                        ResidentComputeSsboSlice::Resident { content_id, .. }
                            if self.cp_dirty_ssbos.contains(content_id)
                    )
                }) || req.shared_ssbos.iter().any(|g| {
                    g.resident
                        .is_some_and(|m| self.cp_dirty_ssbos.contains(&m.content_id))
                }) || req.sampled_textures.iter().any(|tex| {
                    tex.texel_window
                        .is_some_and(|window| self.cp_dirty_ssbos.contains(&window.content_id))
                }) || req.ubos.iter().any(|(_, u)| {
                    matches!(
                        u,
                        ResidentComputeUbo::ResidentSsbo { content_id, .. }
                            if self.cp_dirty_ssbos.contains(content_id)
                    )
                }));
            prof_haz_mask = (u32::from(haz_inline))
                | (u32::from(haz_gfx) << 1)
                | (u32::from(haz_heap) << 2)
                | (u32::from(haz_rsimg) << 3)
                | (u32::from(haz_rsamp) << 4)
                | (u32::from(haz_mip) << 5)
                | (u32::from(haz_ssbo) << 6);
            let cp_hazard = prof_haz_mask != 0;
            if cp_hazard {
                self.flush_pending_cp_barriers(dev, cb);
            }
            if self.list_slots.has_direct_indexed() {
                for &(_, id, _, _) in resident_writable_ssbos.iter() {
                    self.materialize_direct_list_slots_except(Some(id), None)?;
                }
            }
            let graphics = Stg::VERTEX_INPUT
                .bitor(Stg::DRAW_INDIRECT)
                .bitor(graphics_shader_stages(&self.device_limits));
            let written = (resident_storage_views.iter()).filter(|(.., written)| *written);
            let readers = self.pending_reads.before_writes(
                resident_writable_ssbos.iter().map(|&(_, id, _, _)| id),
                written.map(|&(_, handle, ..)| handle),
                graphics,
            );
            if !readers.is_empty() {
                // SAFETY: `cb` is recording outside any render pass (`end_active_render_pass` ran
                // above). Order is enough here: nothing was written that the program has to see.
                unsafe {
                    dev.cmd_pipeline_barrier(
                        cb,
                        readers,
                        Stg::COMPUTE_SHADER,
                        vk::DependencyFlags::empty(),
                        &[],
                        &[],
                        &[],
                    );
                }
                self.pending_reads.barrier(readers, Stg::COMPUTE_SHADER);
            }
            let buffers = (req.ssbos.iter())
                .filter_map(|(_, slice, _)| match slice {
                    ResidentComputeSsboSlice::Resident { content_id, .. } => Some(*content_id),
                    ResidentComputeSsboSlice::Inline(_) => None,
                })
                .chain((req.shared_ssbos.iter()).filter_map(|g| Some(g.resident?.content_id)))
                .chain(req.ubos.iter().filter_map(|(_, ubo)| match ubo {
                    ResidentComputeUbo::ResidentSsbo { content_id, .. } => Some(*content_id),
                    ResidentComputeUbo::Inline(..) => None,
                }))
                .chain(
                    (req.sampled_textures.iter()).filter_map(|t| Some(t.texel_window?.content_id)),
                );
            let sampled = resident_sampled_views.iter().map(|&(_, handle, ..)| handle);
            let images = resident_storage_views.iter().map(|&(_, handle, ..)| handle);
            (self.pending_reads).dispatch(buffers, sampled.chain(images), heap_set.is_some());
        }
        {
            let ctx = self.context.as_ref().ok_or_else(finished_err)?;

            // Snapshot any unaligned or self-aliased resident-SSBO UBOs GPU-to-GPU before dispatch.
            if !ubo_gpu_copies.is_empty() {
                for &(src_buf, src_off, dst_buf, size) in ubo_gpu_copies.iter() {
                    let region = [vk::BufferCopy {
                        src_offset: src_off,
                        dst_offset: 0,
                        size,
                    }];
                    // SAFETY: `src_buf` and `dst_buf` are live and ranges are bounds-checked.
                    unsafe { dev.cmd_copy_buffer(cb, src_buf, dst_buf, &region) };
                }
                let ubo_bars: Vec<vk::BufferMemoryBarrier<'_>> = ubo_gpu_copies
                    .iter()
                    .map(|&(_, _, dst_buf, size)| {
                        vk::BufferMemoryBarrier::default()
                            .src_access_mask(Acc::TRANSFER_WRITE)
                            .dst_access_mask(Acc::UNIFORM_READ)
                            .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                            .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                            .buffer(dst_buf)
                            .offset(0)
                            .size(size)
                    })
                    .collect();
                // SAFETY: `cb` is recording outside any render pass; publishes UBO copy writes.
                unsafe {
                    dev.cmd_pipeline_barrier(
                        cb,
                        Stg::TRANSFER,
                        Stg::COMPUTE_SHADER,
                        vk::DependencyFlags::empty(),
                        &[],
                        &ubo_bars,
                        &[],
                    );
                }
            }

            // Upload initial pixels for any newly-promoted resident storage images.
            for (key, buf, w, h, d, layers) in rsi_upload_bufs.iter() {
                let entry = self
                    .resident_surfaces
                    .get_mut(key)
                    .ok_or_else(finished_err)?;
                cmd_resident_surface_barrier_layers(
                    dev,
                    cb,
                    entry.image,
                    vk::ImageAspectFlags::COLOR,
                    *layers,
                    entry.current_layout,
                    Lay::TRANSFER_DST_OPTIMAL,
                );
                let copy = [vk::BufferImageCopy::default()
                    .image_subresource(vk::ImageSubresourceLayers {
                        aspect_mask: vk::ImageAspectFlags::COLOR,
                        mip_level: 0,
                        base_array_layer: 0,
                        layer_count: *layers,
                    })
                    .image_extent(vk::Extent3D {
                        width: *w,
                        height: *h,
                        depth: *d,
                    })];
                // SAFETY: `cb` is recording outside a render pass; `buf` and `entry.image` are valid.
                unsafe {
                    dev.cmd_copy_buffer_to_image(
                        cb,
                        *buf,
                        entry.image,
                        Lay::TRANSFER_DST_OPTIMAL,
                        &copy,
                    );
                }
                entry.current_layout = Lay::TRANSFER_DST_OPTIMAL;
            }

            // Transition resident VRAM storage images into `GENERAL` only on layout change;
            // same-layout compute-to-compute hazards are handled by `cp_dirty_surfaces` above.
            for &(_, handle, ..) in resident_storage_views.iter() {
                let entry = self
                    .resident_surfaces
                    .get_mut_by_handle(handle)
                    .ok_or_else(finished_err)?;
                if entry.current_layout != Lay::GENERAL {
                    cmd_resident_surface_barrier_layers(
                        dev,
                        cb,
                        entry.image,
                        vk::ImageAspectFlags::COLOR,
                        entry.key.array_layers.max(1),
                        entry.current_layout,
                        Lay::GENERAL,
                    );
                    entry.current_layout = Lay::GENERAL;
                }
            }

            // Assemble any multi-mip 2D / 6-face cubemap resident sampled textures GPU-to-GPU.
            if !cp_mip_chain_copies.is_empty() {
                let ran_converted =
                    super::copy_images::MipChainCopy::has_converted(cp_mip_chain_copies);
                record_mip_chain_copies(
                    &mut self.resident_surfaces,
                    &mut self.pending_reads,
                    dev,
                    cb,
                    &cp_mip_chain_copies,
                )?;
                if ran_converted {
                    self.bound_compute_pipeline = vk::Pipeline::null();
                    self.bound_compute_set0 = None;
                    self.bound_compute_heap_set =
                        (vk::PipelineLayout::null(), vk::DescriptorSet::null());
                    self.bound_instance_id_offset = None;
                }
            }

            // Upload any newly-cached static read-only compute sampled textures.
            if !cp_static_tex_uploads.is_empty() {
                Self::record_fused_tex_uploads(
                    &mut self.astc_gpu,
                    ctx,
                    dev,
                    cb,
                    &cp_static_tex_uploads,
                    transient,
                )?;
                if cp_static_tex_uploads
                    .iter()
                    .any(|u| u.astc_gpu_block_dims.is_some())
                {
                    self.bound_compute_pipeline = vk::Pipeline::null();
                    self.bound_compute_set0 = None;
                    self.bound_compute_heap_set =
                        (vk::PipelineLayout::null(), vk::DescriptorSet::null());
                    self.bound_instance_id_offset = None;
                }
                unsent_textures.clear();
            }

            // Transition resident VRAM sampled textures into their sampled layout (zero landing!).
            for &(_, handle, _, _, _, target_layout, aspect_all) in resident_sampled_views.iter() {
                let entry = self
                    .resident_surfaces
                    .get_mut_by_handle(handle)
                    .ok_or_else(finished_err)?;
                if entry.current_layout != target_layout {
                    cmd_resident_surface_barrier_layers(
                        dev,
                        cb,
                        entry.image,
                        aspect_all,
                        entry.key.array_layers.max(1),
                        entry.current_layout,
                        target_layout,
                    );
                    entry.current_layout = target_layout;
                }
            }

            // Upload any inline storage images & sampled textures.
            for (img, final_layout, final_access) in inline_storage_imgs
                .iter()
                .map(|i| (i, Lay::GENERAL, SHADER_READ_WRITE_ACCESS))
                .chain(
                    inline_sampled_imgs
                        .iter()
                        .map(|i| (i, Lay::SHADER_READ_ONLY_OPTIMAL, Acc::SHADER_READ)),
                )
            {
                if img.metadata_only {
                    cmd_image_layout_barrier(
                        dev,
                        cb,
                        img.image,
                        ImageBarrierSpec {
                            old_layout: Lay::UNDEFINED,
                            new_layout: final_layout,
                            src_stage: Stg::TOP_OF_PIPE,
                            src_access: Acc::empty(),
                            dst_stage: Stg::COMPUTE_SHADER,
                            dst_access: final_access,
                            aspect: img.aspect,
                            mip_levels: img.mip_levels,
                            array_layers: img.array_layers,
                        },
                    );
                    continue;
                }
                let Some(staging) = img.staging.as_ref() else {
                    continue;
                };
                cmd_image_layout_barrier(
                    dev,
                    cb,
                    img.image,
                    ImageBarrierSpec {
                        old_layout: Lay::UNDEFINED,
                        new_layout: Lay::TRANSFER_DST_OPTIMAL,
                        src_stage: Stg::TOP_OF_PIPE,
                        src_access: Acc::empty(),
                        dst_stage: Stg::TRANSFER,
                        dst_access: Acc::TRANSFER_WRITE,
                        aspect: img.aspect,
                        mip_levels: img.mip_levels,
                        array_layers: img.array_layers,
                    },
                );
                let copies: Vec<vk::BufferImageCopy> = if img.mip_regions.is_empty() {
                    vec![
                        vk::BufferImageCopy::default()
                            .image_subresource(vk::ImageSubresourceLayers {
                                aspect_mask: img.aspect,
                                mip_level: 0,
                                base_array_layer: 0,
                                layer_count: img.array_layers.max(1),
                            })
                            .image_extent(vk::Extent3D {
                                width: img.width,
                                height: img.height,
                                depth: img.depth,
                            }),
                    ]
                } else {
                    img.mip_regions
                        .iter()
                        .map(|reg| {
                            vk::BufferImageCopy::default()
                                .buffer_offset(reg.buffer_offset)
                                .buffer_row_length(reg.buffer_row_length)
                                .buffer_image_height(reg.buffer_image_height)
                                .image_subresource(vk::ImageSubresourceLayers {
                                    aspect_mask: img.aspect,
                                    mip_level: reg.mip_level,
                                    base_array_layer: 0,
                                    layer_count: img.array_layers.max(1),
                                })
                                .image_extent(vk::Extent3D {
                                    width: reg.width.max(1),
                                    height: reg.height.max(1),
                                    depth: reg.depth.max(1),
                                })
                        })
                        .collect()
                };
                // SAFETY: `cb` is recording; `staging.buffer` and `img.image` are valid.
                unsafe {
                    dev.cmd_copy_buffer_to_image(
                        cb,
                        staging.buffer,
                        img.image,
                        Lay::TRANSFER_DST_OPTIMAL,
                        &copies,
                    );
                }
                cmd_image_layout_barrier(
                    dev,
                    cb,
                    img.image,
                    ImageBarrierSpec {
                        old_layout: Lay::TRANSFER_DST_OPTIMAL,
                        new_layout: final_layout,
                        src_stage: Stg::TRANSFER,
                        src_access: Acc::TRANSFER_WRITE,
                        dst_stage: Stg::COMPUTE_SHADER,
                        dst_access: final_access,
                        aspect: img.aspect,
                        mip_levels: img.mip_levels,
                        array_layers: img.array_layers,
                    },
                );
            }

            if self.bound_compute_pipeline != pipeline {
                // SAFETY: `cb` is recording outside any render pass and `pipeline` belongs to `dev`.
                unsafe { dev.cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, pipeline) };
                self.bound_compute_pipeline = pipeline;
            }
            let mut cp_heap_bound_with_set0 = false;
            if use_push_desc
                && let Some(push_dev) = ctx.push_descriptor()
            {
                let mut push_buf_infos = [vk::DescriptorBufferInfo::default(); 32];
                let mut buf_n = 0_usize;
                for &(_, buffer, offset, range) in ubo_descs.iter() {
                    if let Some(slot) = push_buf_infos.get_mut(buf_n) {
                        *slot = vk::DescriptorBufferInfo::default()
                            .buffer(buffer)
                            .offset(offset)
                            .range(range);
                        buf_n = buf_n.saturating_add(1);
                    }
                }
                for &(_, buffer, offset, range) in ssbo_descs.iter() {
                    if let Some(slot) = push_buf_infos.get_mut(buf_n) {
                        *slot = vk::DescriptorBufferInfo::default()
                            .buffer(buffer)
                            .offset(offset)
                            .range(range);
                        buf_n = buf_n.saturating_add(1);
                    }
                }
                let mut push_img_infos = [vk::DescriptorImageInfo::default(); 32];
                let mut img_n = 0_usize;
                for &(_, _, _, view, _) in resident_storage_views.iter() {
                    if let Some(slot) = push_img_infos.get_mut(img_n) {
                        *slot = vk::DescriptorImageInfo::default()
                            .image_view(view)
                            .image_layout(Lay::GENERAL);
                        img_n = img_n.saturating_add(1);
                    }
                }
                for img in &*inline_storage_imgs {
                    if let Some(slot) = push_img_infos.get_mut(img_n) {
                        *slot = vk::DescriptorImageInfo::default()
                            .image_view(img.view)
                            .image_layout(Lay::GENERAL);
                        img_n = img_n.saturating_add(1);
                    }
                }
                for &(_, _, _, view, sampler, layout, _) in resident_sampled_views.iter() {
                    if let Some(slot) = push_img_infos.get_mut(img_n) {
                        *slot = vk::DescriptorImageInfo::default()
                            .sampler(sampler)
                            .image_view(view)
                            .image_layout(layout);
                        img_n = img_n.saturating_add(1);
                    }
                }
                for &(_, view, sampler) in resident_static_sampled_views.iter() {
                    if let Some(slot) = push_img_infos.get_mut(img_n) {
                        *slot = vk::DescriptorImageInfo::default()
                            .sampler(sampler)
                            .image_view(view)
                            .image_layout(Lay::SHADER_READ_ONLY_OPTIMAL);
                        img_n = img_n.saturating_add(1);
                    }
                }
                for img in &*inline_sampled_imgs {
                    if let Some(slot) = push_img_infos.get_mut(img_n) {
                        *slot = vk::DescriptorImageInfo::default()
                            .sampler(img.sampler.unwrap_or(vk::Sampler::null()))
                            .image_view(img.view)
                            .image_layout(Lay::SHADER_READ_ONLY_OPTIMAL);
                        img_n = img_n.saturating_add(1);
                    }
                }
                let mut writes = [vk::WriteDescriptorSet::default(); 32];
                let mut w_n = 0_usize;
                let mut next_buf = push_buf_infos.get(..buf_n).unwrap_or(&[]).iter();
                for &(binding, ..) in ubo_descs.iter() {
                    if let (Some(info), Some(slot)) = (next_buf.next(), writes.get_mut(w_n)) {
                        *slot = vk::WriteDescriptorSet::default()
                            .dst_binding(binding)
                            .descriptor_type(vk::DescriptorType::UNIFORM_BUFFER)
                            .buffer_info(std::slice::from_ref(info));
                        w_n = w_n.saturating_add(1);
                    }
                }
                for &(binding, ..) in ssbo_descs.iter() {
                    let (b, elem) = viberden_shader::split_array_binding(binding);
                    if let (Some(info), Some(slot)) = (next_buf.next(), writes.get_mut(w_n)) {
                        *slot = vk::WriteDescriptorSet::default()
                            .dst_binding(b)
                            .dst_array_element(elem)
                            .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                            .buffer_info(std::slice::from_ref(info));
                        w_n = w_n.saturating_add(1);
                    }
                }
                let mut next_img = push_img_infos.get(..img_n).unwrap_or(&[]).iter();
                for &(binding, ..) in resident_storage_views.iter() {
                    if let (Some(info), Some(slot)) = (next_img.next(), writes.get_mut(w_n)) {
                        *slot = vk::WriteDescriptorSet::default()
                            .dst_binding(binding)
                            .descriptor_type(vk::DescriptorType::STORAGE_IMAGE)
                            .image_info(std::slice::from_ref(info));
                        w_n = w_n.saturating_add(1);
                    }
                }
                for img in &*inline_storage_imgs {
                    if let (Some(info), Some(slot)) = (next_img.next(), writes.get_mut(w_n)) {
                        *slot = vk::WriteDescriptorSet::default()
                            .dst_binding(img.binding)
                            .descriptor_type(vk::DescriptorType::STORAGE_IMAGE)
                            .image_info(std::slice::from_ref(info));
                        w_n = w_n.saturating_add(1);
                    }
                }
                for (binding, view) in inline_texel_bufs
                    .iter()
                    .map(|tb| (tb.binding, &tb.view))
                    .chain(storage_texel_views.iter().map(|(b, v)| (*b, v)))
                {
                    if let Some(slot) = writes.get_mut(w_n) {
                        *slot = vk::WriteDescriptorSet::default()
                            .dst_binding(binding)
                            .descriptor_type(vk::DescriptorType::STORAGE_TEXEL_BUFFER)
                            .texel_buffer_view(std::slice::from_ref(view));
                        w_n = w_n.saturating_add(1);
                    }
                }
                for &(binding, ..) in resident_sampled_views.iter() {
                    if let (Some(info), Some(slot)) = (next_img.next(), writes.get_mut(w_n)) {
                        *slot = vk::WriteDescriptorSet::default()
                            .dst_binding(binding)
                            .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
                            .image_info(std::slice::from_ref(info));
                        w_n = w_n.saturating_add(1);
                    }
                }
                for &(binding, ..) in resident_static_sampled_views.iter() {
                    if let (Some(info), Some(slot)) = (next_img.next(), writes.get_mut(w_n)) {
                        *slot = vk::WriteDescriptorSet::default()
                            .dst_binding(binding)
                            .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
                            .image_info(std::slice::from_ref(info));
                        w_n = w_n.saturating_add(1);
                    }
                }
                for img in &*inline_sampled_imgs {
                    if let (Some(info), Some(slot)) = (next_img.next(), writes.get_mut(w_n)) {
                        *slot = vk::WriteDescriptorSet::default()
                            .dst_binding(img.binding)
                            .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
                            .image_info(std::slice::from_ref(info));
                        w_n = w_n.saturating_add(1);
                    }
                }
                for (binding, view) in uniform_texel_views.iter() {
                    if let Some(slot) = writes.get_mut(w_n) {
                        *slot = vk::WriteDescriptorSet::default()
                            .dst_binding(*binding)
                            .descriptor_type(vk::DescriptorType::UNIFORM_TEXEL_BUFFER)
                            .texel_buffer_view(std::slice::from_ref(view));
                        w_n = w_n.saturating_add(1);
                    }
                }
                if w_n > 0 {
                    if self.bound_compute_heap_set.0 != pipeline_layout {
                        self.bound_compute_heap_set =
                            (vk::PipelineLayout::null(), vk::DescriptorSet::null());
                    }
                    // SAFETY: `pipeline_layout` set 0 uses `PUSH_DESCRIPTOR_KHR`, `w_n <=
                    // max_push_descriptors`, and all stack descriptor info slices live across the call.
                    unsafe {
                        push_dev.cmd_push_descriptor_set(
                            cb,
                            vk::PipelineBindPoint::COMPUTE,
                            pipeline_layout,
                            0,
                            writes.get(..w_n).unwrap_or(&[]),
                        );
                    }
                    self.bound_compute_set0 = None;
                }
            }
            if desc_set != vk::DescriptorSet::null() {
                if self.bound_compute_heap_set.0 != pipeline_layout {
                    self.bound_compute_heap_set =
                        (vk::PipelineLayout::null(), vk::DescriptorSet::null());
                }
                let want_key = (pipeline_layout, desc_set, dyn_offset_count);
                let n = usize::from(dyn_offset_count);
                let dyn_slice = dyn_offsets.get(..n).unwrap_or(&[]);
                let same_set0 = self.bound_compute_set0 == Some(want_key)
                    && self.bound_compute_set0_dyn_offsets.get(..n) == Some(dyn_slice);
                if !same_set0 {
                    if let Some(hset) = heap_set
                        && self.bound_compute_heap_set != (pipeline_layout, hset)
                    {
                        let sets = [desc_set, hset];
                        // SAFETY: `desc_set` matches set 0 with `dyn_slice`, and `hset` matches
                        // set 1 (bindless heap, zero dynamic offsets) of `pipeline_layout`.
                        unsafe {
                            dev.cmd_bind_descriptor_sets(
                                cb,
                                vk::PipelineBindPoint::COMPUTE,
                                pipeline_layout,
                                0,
                                &sets,
                                dyn_slice,
                            );
                        }
                        self.bound_compute_heap_set = (pipeline_layout, hset);
                        cp_heap_bound_with_set0 = true;
                    } else {
                        // SAFETY: `desc_set` matches `pipeline_layout` set 0 and `dyn_slice`
                        // supplies offsets for all `UNIFORM_BUFFER_DYNAMIC` bindings.
                        unsafe {
                            dev.cmd_bind_descriptor_sets(
                                cb,
                                vk::PipelineBindPoint::COMPUTE,
                                pipeline_layout,
                                0,
                                std::slice::from_ref(&desc_set),
                                dyn_slice,
                            );
                        }
                    }
                    self.bound_compute_set0 = Some(want_key);
                    if let Some(dst) = self.bound_compute_set0_dyn_offsets.get_mut(..n) {
                        dst.copy_from_slice(dyn_slice);
                    }
                }
            }
            if let Some(hset) = heap_set {
                if !cp_heap_bound_with_set0 {
                    let want = (pipeline_layout, hset);
                    if self.bound_compute_heap_set != want {
                        if self
                            .bound_compute_set0
                            .is_some_and(|(pl, ..)| pl != pipeline_layout)
                        {
                            self.bound_compute_set0 = None;
                        }
                        // SAFETY: `pipeline_layout` includes the bindless heap layout at set 1 and
                        // `hset` is owned by `self.bindless_heap` for the lifetime of this batch.
                        unsafe {
                            dev.cmd_bind_descriptor_sets(
                                cb,
                                vk::PipelineBindPoint::COMPUTE,
                                pipeline_layout,
                                viberden_shader::BINDLESS_HEAP_SET,
                                std::slice::from_ref(&hset),
                                &[],
                            );
                        }
                        self.bound_compute_heap_set = want;
                    }
                }
                if let Some(heap) = self.bindless_heap.as_mut() {
                    heap.mark_pending_used();
                }
            }
            // Optional hardware GPU timestamp profiling (`VIBERDEN_GPU_PROFILE=1`).
            let submit = self.perf.vk_submits.load(Ordering::Relaxed);
            let prof_span = if self.gpu_profiler.profiles_operations(submit) {
                self.gpu_profiler.begin(ctx, cb)?
            } else {
                None
            };
            if let Some(span) = prof_span {
                let simg_info = if let Some(im) = inline_storage_imgs.first() {
                    format!(
                        "inline_simg={}x{}x{}x{} bytes={} wr={}",
                        im.width, im.height, im.depth, im.array_layers, im.byte_len, im.writable
                    )
                } else {
                    String::new()
                };
                let rsimg_key0 = resident_storage_views
                    .first()
                    .and_then(|&(_, _, idx, ..)| req.storage_images.get(idx))
                    .and_then(|img| img.resident_surface.as_ref())
                    .map_or(0u64, |k| k.phys_ranges.first().map_or(0, |&(p, _)| p));
                self.gpu_profiler.label(
                        submit,
                        span,
                        format!(
                            "CP hash={pipe_hash_u64:#018x} grid={:?} spv_w={} ssbo={} rsimg={} haz={:#x} mip={} isamp={} rsamp={} heap={} key0={:#x} {simg_info}",
                            req.grid,
                            req.spirv.len(),
                            ssbo_descs.len(),
                            resident_storage_views.len(),
                            prof_haz_mask,
                            cp_mip_chain_copies.len(),
                            inline_sampled_imgs.len(),
                            resident_sampled_views.len(),
                            u8::from(heap_set.is_some()),
                            rsimg_key0,
                        ),
                    );
            }

            let step = if self.crash_trail.is_enabled() {
                self.crash_trail.begin(
                    ctx,
                    cb,
                    submit,
                    Step::Dispatch {
                        shader: pipe_hash_u64,
                        grid: req.grid,
                        is_indirect: req.indirect_list_slot.is_some(),
                    },
                )?
            } else {
                None
            };
            if let Some(slot) = req.indirect_list_slot {
                if let Some((gx, gy, gz)) = self.list_slots.inline_dispatch_args(slot) {
                    if gx > 0 && gy > 0 && gz > 0 {
                        // SAFETY: Grid dimensions come from CPU-known inline list words; compute
                        // pipeline and descriptors are bound outside any render pass.
                        unsafe { dev.cmd_dispatch(cb, gx, gy, gz) };
                    }
                } else {
                    let (buf, off) = self
                        .list_slots
                        .dispatch_arguments(slot)
                        .ok_or(E::RecorderStateViolation("missing_list_slot_buffer"))?;
                    // SAFETY: `buf` holds a valid `VkDispatchIndirectCommand` at `off` synchronized
                    // by `barrier_after_write`, and compute pipeline/descriptors are bound.
                    unsafe { dev.cmd_dispatch_indirect(cb, buf, off) };
                }
            } else {
                // SAFETY: Grid dimensions were validated against compute limits.
                unsafe { dev.cmd_dispatch(cb, req.grid[0], req.grid[1], req.grid[2]) };
            }

            if step.is_some() {
                self.crash_trail.end(ctx, cb, step);
            }
            if let Some(span) = prof_span {
                self.gpu_profiler.end(dev, cb, span);
            }

            // Record compute writes for hazard-tracked barriers instead of unconditionally
            // stalling every subsequent independent compute dispatch.
            for &(_, handle, _, _, writable) in resident_storage_views.iter() {
                if writable {
                    self.cp_dirty_surfaces.insert(handle);
                }
            }
            for &(_, content_id, _, _) in resident_writable_ssbos.iter() {
                self.cp_dirty_ssbos.insert(content_id);
            }
            if inline_ssbo_bufs.iter().any(|(_, _, _, w)| *w)
                || inline_texel_bufs.iter().any(|tb| tb.writable)
            {
                self.cp_dirty_any_inline = true;
            }
            if inline_texel_bufs.iter().any(|tb| tb.writable) {
                let host_bar = vk::MemoryBarrier::default()
                    .src_access_mask(Acc::SHADER_WRITE)
                    .dst_access_mask(Acc::HOST_READ);
                // SAFETY: `cb` is recording outside a render pass; publishes storage texel buffer
                // writes for host readback.
                unsafe {
                    dev.cmd_pipeline_barrier(
                        cb,
                        Stg::COMPUTE_SHADER,
                        Stg::HOST,
                        vk::DependencyFlags::empty(),
                        std::slice::from_ref(&host_bar),
                        &[],
                        &[],
                    );
                }
            }

            // Copy writable inline storage images to readback staging.
            for img in inline_storage_imgs.iter().filter(|i| i.writable) {
                let Some(staging) = img.staging.as_ref() else {
                    continue;
                };
                cmd_image_layout_barrier(
                    dev,
                    cb,
                    img.image,
                    ImageBarrierSpec {
                        old_layout: Lay::GENERAL,
                        new_layout: Lay::TRANSFER_SRC_OPTIMAL,
                        src_stage: Stg::COMPUTE_SHADER,
                        src_access: Acc::SHADER_WRITE,
                        dst_stage: Stg::TRANSFER,
                        dst_access: Acc::TRANSFER_READ,
                        aspect: img.aspect,
                        mip_levels: img.mip_levels,
                        array_layers: img.array_layers,
                    },
                );
                let region = vk::BufferImageCopy::default()
                    .image_subresource(vk::ImageSubresourceLayers {
                        aspect_mask: img.aspect,
                        mip_level: 0,
                        base_array_layer: 0,
                        layer_count: img.array_layers.max(1),
                    })
                    .image_extent(vk::Extent3D {
                        width: img.width,
                        height: img.height,
                        depth: img.depth,
                    });
                // SAFETY: `cb` is recording; `img.image` and `staging.buffer` are valid.
                unsafe {
                    dev.cmd_copy_image_to_buffer(
                        cb,
                        img.image,
                        Lay::TRANSFER_SRC_OPTIMAL,
                        staging.buffer,
                        std::slice::from_ref(&region),
                    );
                }
                let xfer_bar = vk::MemoryBarrier::default()
                    .src_access_mask(Acc::TRANSFER_WRITE)
                    .dst_access_mask(Acc::HOST_READ);
                // SAFETY: `cb` is recording; publishes transfer write to host read.
                unsafe {
                    dev.cmd_pipeline_barrier(
                        cb,
                        Stg::TRANSFER,
                        Stg::HOST,
                        vk::DependencyFlags::empty(),
                        std::slice::from_ref(&xfer_bar),
                        &[],
                        &[],
                    );
                }
            }
        }

        if retire_persistent_now {
            self.retire_persistent_desc_pool();
        } else if persistent_pool_refused {
            self.retire_full_persistent_desc_pool();
        }
        // 5. Defer into the active pending batch whenever no writable inline SSBOs or writable
        //    inline storage images exist: read-only inline sampled/storage images and buffers are
        //    owned by `pending_transient` and recycled on batch completion; writable resident SSBOs
        //    stay GPU-dirty in `self.resident_ssbos` and land on demand or at end of `submit_gpfifo`.
        let has_wr_inline_ssbo = inline_ssbo_bufs.iter().any(|(_, _, _, w)| *w);
        let has_wr_inline_simg = inline_storage_imgs.iter().any(|i| i.writable)
            || inline_texel_bufs.iter().any(|tb| tb.writable);
        let can_defer_compute =
            !has_wr_inline_ssbo && !has_wr_inline_simg && self.pending_cb.is_some();
        let sync_reason: u8 = if has_wr_inline_ssbo {
            1
        } else if has_wr_inline_simg {
            2
        } else {
            3
        };
        if can_defer_compute {
            for &(_, content_id, dirty_start, dirty_len) in resident_writable_ssbos.iter() {
                self.resident_ssbos
                    .mark_dirty_range(content_id, dirty_start, dirty_len)?;
            }
            let newly_dirty_surfaces =
                self.note_written_images(&req.storage_images, resident_storage_views);
            objects.merge_into(&mut self.pending_transient);
            self.pending_ops = self.pending_ops.saturating_add(1);
            self.resident_ssbos.ask_early_copies(&req.early_copies);
            if self.pending_ops >= MAX_BATCHED_RESIDENT_OPS {
                self.submit_pending_batch_async_with_cause(super::perf::SubmitCause::BatchCap)?;
            }
            return Ok(ResidentComputeOutput {
                newly_dirty_surfaces,
                defer_status: 0,
                ..ResidentComputeOutput::default()
            });
        }

        // Submit & wait so host readbacks and pooled compute resources are immediately reusable.
        let submit_res = if let Some(cb_done) = self.pending_cb.take() {
            self.resident_batch_flushes = self.resident_batch_flushes.saturating_add(1);
            self.submit_and_wait(cb_done)
        } else {
            Ok(())
        };
        if submit_res.is_ok() {
            self.clear_pending_coherence();
        } else {
            self.rollback_pending_coherence();
        }
        let done = submit_res.and_then(|()| self.wait_all_in_flight_batches());
        let mut prev = std::mem::replace(&mut self.pending_transient, DrawTransient::empty());
        self.pending_ops = 0;
        if let Err(err) = done {
            self.retire(prev);
            self.reset_all_draw_pools_on_error();
            return Err(err);
        }
        self.recycle_transient(&mut prev);
        self.recycle_transient(transient);
        self.reset_transient_draw_pools();

        // Collect readbacks before recycling pooled compute buffers/images.
        let output_res = (|| -> Res<ResidentComputeOutput> {
            for &(_, content_id, dirty_start, dirty_len) in resident_writable_ssbos.iter() {
                self.resident_ssbos
                    .mark_dirty_range(content_id, dirty_start, dirty_len)?;
            }
            let ctx = self.context.as_ref().ok_or_else(finished_err)?;
            let mut inline_ssbo_readbacks = Vec::new();
            for &(binding, ref buf, len, writable) in &*inline_ssbo_bufs {
                if writable {
                    inline_ssbo_readbacks.push((binding, buf.read_host(ctx, len)?));
                }
            }
            let mut image_readbacks = Vec::new();
            for img in &*inline_storage_imgs {
                if img.writable
                    && let Some(staging) = img.staging.as_ref()
                {
                    image_readbacks.push((img.binding, staging.read_host(ctx, img.byte_len)?));
                }
            }
            for tb in &*inline_texel_bufs {
                if tb.writable {
                    image_readbacks.push((tb.binding, tb.buffer.read_host(ctx, tb.byte_len)?));
                }
            }
            Ok(ResidentComputeOutput {
                inline_ssbo_readbacks,
                image_readbacks,
                newly_dirty_surfaces: Vec::new(),
                defer_status: sync_reason,
            })
        })();

        // Mark any writable resident storage images dirty on GPU.
        let newly_dirty_surfaces = if output_res.is_ok() {
            self.note_written_images(&req.storage_images, resident_storage_views)
        } else {
            Vec::new()
        };
        let output_res = output_res.map(|mut out| {
            out.newly_dirty_surfaces = newly_dirty_surfaces;
            out
        });

        // Recycle pooled compute resources & destroy temporary descriptor pool.
        if let Some(ctx) = self.context.as_ref() {
            if let Ok((_, dev)) = dev_handles(ctx)
                && *descriptors != vk::DescriptorPool::null()
            {
                // SAFETY: GPU work completed above, so nothing references the pool.
                unsafe { dev.destroy_descriptor_pool(*descriptors, None) };
                *descriptors = vk::DescriptorPool::null();
            }
            for (_, b, _, writable) in inline_ssbo_bufs.drain(..) {
                let pool = if writable {
                    &mut self.compute_state.ssbo_readback_pool
                } else {
                    &mut self.compute_state.ssbo_upload_pool
                };
                if pool.len() < MAX_POOLED_BUFFERS {
                    pool.push(b);
                } else {
                    b.destroy(ctx);
                }
            }
            for tb in inline_texel_bufs.drain(..) {
                tb.destroy(ctx);
            }
            let images = inline_storage_imgs.drain(..);
            for mut img in images.chain(inline_sampled_imgs.drain(..)) {
                if let Some(staging) = img.staging.take() {
                    let sp = if img.writable {
                        &mut self.compute_state.img_readback_staging_pool
                    } else {
                        &mut self.compute_state.img_upload_staging_pool
                    };
                    if sp.len() < MAX_POOLED_BUFFERS {
                        sp.push(staging);
                    } else {
                        staging.destroy(ctx);
                    }
                }
                if let Some(key) = img.pool_key.take()
                    && self.compute_state.image_pool.len() < MAX_POOLED_IMAGES
                {
                    self.compute_state.image_pool.push((
                        key,
                        crate::kepler_compute_sink::PooledComputeImage {
                            image: img.image,
                            memory: img.memory,
                            view: img.view,
                            sampler: img.sampler,
                        },
                    ));
                } else {
                    img.destroy(ctx);
                }
            }
        }
        output_res
    }
}
