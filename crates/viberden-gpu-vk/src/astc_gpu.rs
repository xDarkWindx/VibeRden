//! Vulkan 1.3 GPU compute ASTC -> BC3 texture transcoder (Layer 2 `unsafe` island).
//!
//! Decodes linear deswizzled 16-byte ASTC blocks from the staging upload ring into a reusable
//! `R8G8B8A8_UNORM` `image2DArray` scratch image (`astc_linear_decoder.comp`) and encodes each
//! mip level into a reusable `DEVICE_LOCAL` BC3 scratch buffer (`bc_encoder.comp`), then copies
//! directly into the target `BC3_UNORM_BLOCK` / `BC3_SRGB_BLOCK` resident texture.
//!
//! Shaders derived from GPL-3.0-or-later `Vibeden/src/video_core/host_shaders/{astc_decoder,bc_encoder}.comp`.
//! Every `unsafe` block performs at most one Vulkan FFI call with a `// SAFETY:` invariant.

use std::ops::BitOr;

use crate::resident_surfaces::FxHashMap;
use ash::vk;
use ash::vk::Handle as _;

use crate::VkBackendError as E;
use crate::context::VkHeadlessContext;
use crate::context_probe::vk_err;
use crate::maxwell_3d_state::Maxwell3dMipCopyRegion;
use crate::resources::{VkBufferEntry, create_2d_array_image_mutable_with_formats, dev_handles};

type Res<T> = Result<T, E>;

const ASTC_DECODER_SPV: &[u8] = include_bytes!("../shaders/astc_linear_decoder.spv");
const BC_ENCODER_SPV: &[u8] = include_bytes!("../shaders/bc_encoder.spv");

const ASTC_PUSH_BYTES: u32 = 36; // 9 x u32
const BC_PUSH_BYTES: u32 = 24; // 6 x u32

/// Most bytes the RGBA8 scratch image takes, unless a single layer already needs more. Arrays that
/// do not fit are transcoded a slice of layers at a time: sizing the image for the widest mip times
/// the most layers ever seen asked for several GiB once a game mixed a 6144x6144 texture with an
/// array of dozens of small layers.
const SCRATCH_IMAGE_MAX_BYTES: u64 = 128 * 1024 * 1024;

/// Extent and layer count of the scratch image that serves `need` (width, height, layers), grown
/// from `cur`. A result equal to `cur` means the current image already serves.
fn plan_scratch_image(cur: (u32, u32, u32), need: (u32, u32, u32)) -> (u32, u32, u32) {
    let w = cur.0.max(need.0).max(256);
    let h = cur.1.max(need.1).max(256);
    let layer_bytes = u64::from(w).saturating_mul(u64::from(h)).saturating_mul(4);
    let fit = SCRATCH_IMAGE_MAX_BYTES
        .checked_div(layer_bytes)
        .and_then(|n| u32::try_from(n).ok())
        .unwrap_or(1);
    (w, h, cur.2.max(need.2).min(fit).max(1))
}

/// Splits `layers` into `(first, count)` passes of at most `per_pass` layers.
fn layer_passes(layers: u32, per_pass: u32) -> impl Iterator<Item = (u32, u32)> {
    let step = per_pass.max(1);
    (0..layers.div_ceil(step)).map(move |i| {
        let first = i.saturating_mul(step);
        (first, layers.saturating_sub(first).min(step))
    })
}

fn bytes_to_spv_words(bytes: &[u8]) -> Res<Vec<u32>> {
    if bytes.is_empty() || !bytes.len().is_multiple_of(4) {
        return Err(E::RecorderStateViolation("invalid_astc_gpu_spirv_bytes"));
    }
    let mut words = Vec::with_capacity(bytes.len() / 4);
    for chunk in bytes.as_chunks::<4>().0 {
        words.push(u32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]));
    }
    Ok(words)
}

pub(crate) fn create_compute_pipeline(
    dev: &ash::Device,
    spv_bytes: &[u8],
    ds_layout: vk::DescriptorSetLayout,
    push_bytes: u32,
) -> Res<(vk::PipelineLayout, vk::Pipeline)> {
    let words = bytes_to_spv_words(spv_bytes)?;
    let sm_info = vk::ShaderModuleCreateInfo::default().code(&words);
    // SAFETY: `words` holds valid SPIR-V 1.3 code validated with `spirv-val`.
    let module = unsafe { dev.create_shader_module(&sm_info, None) }
        .map_err(|r| vk_err("vkCreateShaderModule(astc_gpu)", r))?;

    let push_range = vk::PushConstantRange {
        stage_flags: vk::ShaderStageFlags::COMPUTE,
        offset: 0,
        size: push_bytes,
    };
    let set_layouts = [ds_layout];
    let push_ranges = [push_range];
    let pl_info = vk::PipelineLayoutCreateInfo::default()
        .set_layouts(&set_layouts)
        .push_constant_ranges(&push_ranges);
    // SAFETY: `ds_layout` is live on `dev`; push constant range fits minimum 128-byte limit.
    let pipe_layout = match unsafe { dev.create_pipeline_layout(&pl_info, None) } {
        Ok(pl) => pl,
        Err(r) => {
            // SAFETY: `module` was just created on `dev` and is unused.
            unsafe { dev.destroy_shader_module(module, None) };
            return Err(vk_err("vkCreatePipelineLayout(astc_gpu)", r));
        }
    };

    let stage = vk::PipelineShaderStageCreateInfo::default()
        .stage(vk::ShaderStageFlags::COMPUTE)
        .module(module)
        .name(c"main");
    let cp_info = vk::ComputePipelineCreateInfo::default()
        .stage(stage)
        .layout(pipe_layout);
    // SAFETY: `module` has entry point `main` matching `pipe_layout` bindings and push constants.
    let pipe_res =
        unsafe { dev.create_compute_pipelines(vk::PipelineCache::null(), &[cp_info], None) };
    // SAFETY: Shader module may be destroyed immediately after pipeline creation.
    unsafe { dev.destroy_shader_module(module, None) };

    match pipe_res {
        Ok(pipes) => {
            if let Some(&pipe) = pipes.first() {
                Ok((pipe_layout, pipe))
            } else {
                // SAFETY: `pipe_layout` is unused on empty result.
                unsafe { dev.destroy_pipeline_layout(pipe_layout, None) };
                Err(E::RecorderStateViolation("empty_astc_gpu_compute_pipeline"))
            }
        }
        Err((_, r)) => {
            // SAFETY: `pipe_layout` is unused on creation error.
            unsafe { dev.destroy_pipeline_layout(pipe_layout, None) };
            Err(vk_err("vkCreateComputePipelines(astc_gpu)", r))
        }
    }
}

/// One queued GPU ASTC -> BC3 upload item inside a batched command buffer.
pub(crate) struct AstcGpuUploadItem<'a> {
    pub(crate) dst_image: vk::Image,
    pub(crate) staging_buf: vk::Buffer,
    pub(crate) staging_off: u64,
    pub(crate) aspect: vk::ImageAspectFlags,
    pub(crate) mip_levels: u32,
    pub(crate) array_layers: u32,
    pub(crate) block_dims: (u32, u32),
    pub(crate) mip_regions: &'a [Maxwell3dMipCopyRegion],
}

/// Reusable scratch resources and compute pipelines for GPU ASTC -> BC3 transcoding.
pub(crate) struct AstcGpuTranscoder {
    ds_layout_astc: vk::DescriptorSetLayout,
    pipe_layout_astc: vk::PipelineLayout,
    pipe_astc: vk::Pipeline,
    ds_layout_bc: vk::DescriptorSetLayout,
    pipe_layout_bc: vk::PipelineLayout,
    pipe_bc: vk::Pipeline,
    scratch_img: Option<(vk::Image, vk::DeviceMemory, vk::ImageView)>,
    scratch_img_dims: (u32, u32, u32),
    scratch_bc3: Option<VkBufferEntry>,
}

impl AstcGpuTranscoder {
    pub(crate) fn new(ctx: &VkHeadlessContext) -> Res<Self> {
        let (_, dev) = dev_handles(ctx)?;

        let astc_bindings = [
            vk::DescriptorSetLayoutBinding::default()
                .binding(0)
                .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                .descriptor_count(1)
                .stage_flags(vk::ShaderStageFlags::COMPUTE),
            vk::DescriptorSetLayoutBinding::default()
                .binding(1)
                .descriptor_type(vk::DescriptorType::STORAGE_IMAGE)
                .descriptor_count(1)
                .stage_flags(vk::ShaderStageFlags::COMPUTE),
        ];
        let astc_dsl_info = vk::DescriptorSetLayoutCreateInfo::default().bindings(&astc_bindings);
        // SAFETY: Valid descriptor set layout info on live `dev`.
        let ds_layout_astc = unsafe { dev.create_descriptor_set_layout(&astc_dsl_info, None) }
            .map_err(|r| vk_err("vkCreateDescriptorSetLayout(astc_gpu_decode)", r))?;

        let (pipe_layout_astc, pipe_astc) =
            match create_compute_pipeline(dev, ASTC_DECODER_SPV, ds_layout_astc, ASTC_PUSH_BYTES) {
                Ok(pair) => pair,
                Err(err) => {
                    // SAFETY: `ds_layout_astc` was just created and is unused.
                    unsafe { dev.destroy_descriptor_set_layout(ds_layout_astc, None) };
                    return Err(err);
                }
            };

        let bc_bindings = [
            vk::DescriptorSetLayoutBinding::default()
                .binding(0)
                .descriptor_type(vk::DescriptorType::STORAGE_IMAGE)
                .descriptor_count(1)
                .stage_flags(vk::ShaderStageFlags::COMPUTE),
            vk::DescriptorSetLayoutBinding::default()
                .binding(1)
                .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                .descriptor_count(1)
                .stage_flags(vk::ShaderStageFlags::COMPUTE),
        ];
        let bc_dsl_info = vk::DescriptorSetLayoutCreateInfo::default().bindings(&bc_bindings);
        // SAFETY: Valid descriptor set layout info on live `dev`.
        let ds_layout_bc = match unsafe { dev.create_descriptor_set_layout(&bc_dsl_info, None) } {
            Ok(dsl) => dsl,
            Err(r) => {
                // SAFETY: Destroy previously created ASTC handles on init error.
                unsafe { dev.destroy_pipeline(pipe_astc, None) };
                // SAFETY: Destroy previously created ASTC pipeline layout on init error.
                unsafe { dev.destroy_pipeline_layout(pipe_layout_astc, None) };
                // SAFETY: Destroy previously created ASTC descriptor set layout on init error.
                unsafe { dev.destroy_descriptor_set_layout(ds_layout_astc, None) };
                return Err(vk_err("vkCreateDescriptorSetLayout(astc_gpu_bc)", r));
            }
        };

        let (pipe_layout_bc, pipe_bc) =
            match create_compute_pipeline(dev, BC_ENCODER_SPV, ds_layout_bc, BC_PUSH_BYTES) {
                Ok(pair) => pair,
                Err(err) => {
                    // SAFETY: Destroy previously created descriptor set layout on init error.
                    unsafe { dev.destroy_descriptor_set_layout(ds_layout_bc, None) };
                    // SAFETY: Destroy previously created ASTC pipeline on init error.
                    unsafe { dev.destroy_pipeline(pipe_astc, None) };
                    // SAFETY: Destroy previously created ASTC pipeline layout on init error.
                    unsafe { dev.destroy_pipeline_layout(pipe_layout_astc, None) };
                    // SAFETY: Destroy previously created ASTC descriptor set layout on init error.
                    unsafe { dev.destroy_descriptor_set_layout(ds_layout_astc, None) };
                    return Err(err);
                }
            };

        Ok(Self {
            ds_layout_astc,
            pipe_layout_astc,
            pipe_astc,
            ds_layout_bc,
            pipe_layout_bc,
            pipe_bc,
            scratch_img: None,
            scratch_img_dims: (0, 0, 0),
            scratch_bc3: None,
        })
    }

    pub(crate) fn destroy(mut self, ctx: &VkHeadlessContext) {
        if let Some(buf) = self.scratch_bc3.take() {
            buf.destroy(ctx);
        }
        let Ok((_, dev)) = dev_handles(ctx) else {
            return;
        };
        if let Some((img, mem, view)) = self.scratch_img.take() {
            // SAFETY: Device is idle during session teardown.
            unsafe { dev.destroy_image_view(view, None) };
            // SAFETY: Device is idle during session teardown.
            unsafe { dev.destroy_image(img, None) };
            // SAFETY: Device is idle during session teardown.
            unsafe { dev.free_memory(mem, None) };
        }
        // SAFETY: Device is idle during session teardown.
        unsafe { dev.destroy_pipeline(self.pipe_bc, None) };
        // SAFETY: Device is idle during session teardown.
        unsafe { dev.destroy_pipeline_layout(self.pipe_layout_bc, None) };
        // SAFETY: Device is idle during session teardown.
        unsafe { dev.destroy_descriptor_set_layout(self.ds_layout_bc, None) };
        // SAFETY: Device is idle during session teardown.
        unsafe { dev.destroy_pipeline(self.pipe_astc, None) };
        // SAFETY: Device is idle during session teardown.
        unsafe { dev.destroy_pipeline_layout(self.pipe_layout_astc, None) };
        // SAFETY: Device is idle during session teardown.
        unsafe { dev.destroy_descriptor_set_layout(self.ds_layout_astc, None) };
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "each argument is one field of the Vulkan image it creates"
    )]
    fn ensure_scratch_image(
        &mut self,
        ctx: &VkHeadlessContext,
        dev: &ash::Device,
        cb: vk::CommandBuffer,
        req_w: u32,
        req_h: u32,
        req_layers: u32,
        retired_images: &mut Vec<(vk::Image, vk::DeviceMemory, vk::ImageView)>,
    ) -> Res<vk::ImageView> {
        let planned = plan_scratch_image(self.scratch_img_dims, (req_w, req_h, req_layers));
        if let Some((_, _, view)) = self.scratch_img
            && planned == self.scratch_img_dims
        {
            return Ok(view);
        }
        let (new_w, new_h, new_l) = planned;
        let (img, mem) = create_2d_array_image_mutable_with_formats(
            ctx,
            new_w,
            new_h,
            new_l,
            vk::Format::R8G8B8A8_UNORM,
            &[],
            vk::SampleCountFlags::TYPE_1,
            vk::ImageUsageFlags::STORAGE,
        )?;
        let view_info = vk::ImageViewCreateInfo::default()
            .image(img)
            .view_type(vk::ImageViewType::TYPE_2D_ARRAY)
            .format(vk::Format::R8G8B8A8_UNORM)
            .subresource_range(vk::ImageSubresourceRange {
                aspect_mask: vk::ImageAspectFlags::COLOR,
                base_mip_level: 0,
                level_count: 1,
                base_array_layer: 0,
                layer_count: new_l,
            });
        // SAFETY: `img` is a valid `R8G8B8A8_UNORM` 2D image with `new_l` array layers.
        let view = match unsafe { dev.create_image_view(&view_info, None) } {
            Ok(v) => v,
            Err(r) => {
                // SAFETY: Clean up newly allocated `img` before returning error.
                unsafe { dev.destroy_image(img, None) };
                // SAFETY: Clean up newly allocated `mem` before returning error.
                unsafe { dev.free_memory(mem, None) };
                return Err(vk_err("vkCreateImageView(astc_gpu_scratch)", r));
            }
        };
        if let Some(old) = self.scratch_img.replace((img, mem, view)) {
            retired_images.push(old);
        }
        self.scratch_img_dims = (new_w, new_h, new_l);
        let barrier = vk::ImageMemoryBarrier::default()
            .old_layout(vk::ImageLayout::UNDEFINED)
            .new_layout(vk::ImageLayout::GENERAL)
            .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
            .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
            .image(img)
            .subresource_range(vk::ImageSubresourceRange {
                aspect_mask: vk::ImageAspectFlags::COLOR,
                base_mip_level: 0,
                level_count: 1,
                base_array_layer: 0,
                layer_count: new_l,
            })
            .src_access_mask(vk::AccessFlags::empty())
            .dst_access_mask(vk::AccessFlags::SHADER_WRITE.bitor(vk::AccessFlags::SHADER_READ));
        // SAFETY: `cb` is recording outside any render pass and `img` is newly created in UNDEFINED.
        unsafe {
            dev.cmd_pipeline_barrier(
                cb,
                vk::PipelineStageFlags::TOP_OF_PIPE,
                vk::PipelineStageFlags::COMPUTE_SHADER,
                vk::DependencyFlags::empty(),
                &[],
                &[],
                &[barrier],
            );
        }
        Ok(view)
    }

    fn ensure_scratch_bc3(
        &mut self,
        ctx: &VkHeadlessContext,
        min_bytes: u64,
        retired_bufs: &mut Vec<VkBufferEntry>,
    ) -> Res<vk::Buffer> {
        let req = min_bytes.max(64 * 1024);
        if let Some(ref buf) = self.scratch_bc3
            && buf.size_bytes >= req
        {
            return Ok(buf.buffer);
        }
        let alloc_bytes = req.next_power_of_two().max(req);
        let buf = VkBufferEntry::create(
            ctx,
            alloc_bytes,
            vk::BufferUsageFlags::STORAGE_BUFFER.bitor(vk::BufferUsageFlags::TRANSFER_SRC),
            vk::MemoryPropertyFlags::DEVICE_LOCAL,
            false,
        )?;
        let vk_buf = buf.buffer;
        if let Some(old) = self.scratch_bc3.replace(buf) {
            retired_bufs.push(old);
        }
        Ok(vk_buf)
    }

    /// Records GPU compute ASTC -> BC3 transcode + buffer-to-image copies for every item in `items`.
    /// Must be called outside any active render pass.
    #[expect(
        clippy::too_many_arguments,
        reason = "records batched GPU ASTC->BC3 compute passes with transient resource retirement"
    )]
    #[expect(
        clippy::too_many_lines,
        clippy::similar_names,
        reason = "records upload, decode and BC3 encode of one batch in command order; x and y pairs of the same quantity"
    )]
    pub(crate) fn record_batch(
        &mut self,
        ctx: &VkHeadlessContext,
        dev: &ash::Device,
        cb: vk::CommandBuffer,
        items: &[AstcGpuUploadItem<'_>],
        retired_images: &mut Vec<(vk::Image, vk::DeviceMemory, vk::ImageView)>,
        retired_bufs: &mut Vec<VkBufferEntry>,
        retired_pools: &mut Vec<vk::DescriptorPool>,
    ) -> Res<()> {
        if items.is_empty() {
            return Ok(());
        }

        // Pre-compute peak scratch image dimensions, peak BC3 buffer bytes, and distinct input buffers.
        let mut max_w = 1_u32;
        let mut max_h = 1_u32;
        let mut max_layers = 1_u32;
        let mut unique_staging: Vec<vk::Buffer> = Vec::new();
        for item in items {
            if !unique_staging.contains(&item.staging_buf) {
                unique_staging.push(item.staging_buf);
            }
            for r in item.mip_regions {
                let layers = item.array_layers.saturating_mul(r.depth).max(1);
                max_w = max_w.max(r.width.max(1));
                max_h = max_h.max(r.height.max(1));
                max_layers = max_layers.max(layers);
            }
        }

        let scratch_view =
            self.ensure_scratch_image(ctx, dev, cb, max_w, max_h, max_layers, retired_images)?;
        let layers_per_pass = self.scratch_img_dims.2;
        let mut max_bc3_bytes = 0_u64;
        for item in items {
            for r in item.mip_regions {
                let layers = item
                    .array_layers
                    .saturating_mul(r.depth)
                    .clamp(1, layers_per_pass.max(1));
                let bc_bx = u64::from(r.width.div_ceil(4).max(1));
                let bc_by = u64::from(r.height.div_ceil(4).max(1));
                let mip_bc3 = bc_bx
                    .saturating_mul(bc_by)
                    .saturating_mul(16)
                    .saturating_mul(u64::from(layers));
                max_bc3_bytes = max_bc3_bytes.max(mip_bc3);
            }
        }

        let scratch_bc3 = self.ensure_scratch_bc3(ctx, max_bc3_bytes, retired_bufs)?;

        // Allocate one tiny descriptor pool for this batch: 1 ASTC set per distinct staging buffer + 1 BC set.
        let astc_set_count = u32::try_from(unique_staging.len()).unwrap_or(1).max(1);
        let total_sets = astc_set_count.saturating_add(1);
        let pool_sizes = [
            vk::DescriptorPoolSize {
                ty: vk::DescriptorType::STORAGE_BUFFER,
                descriptor_count: total_sets,
            },
            vk::DescriptorPoolSize {
                ty: vk::DescriptorType::STORAGE_IMAGE,
                descriptor_count: total_sets,
            },
        ];
        let pool_info = vk::DescriptorPoolCreateInfo::default()
            .max_sets(total_sets)
            .pool_sizes(&pool_sizes);
        // SAFETY: Valid descriptor pool sizes on live `dev`; retired into `retired_pools` after batch.
        let desc_pool = unsafe { dev.create_descriptor_pool(&pool_info, None) }
            .map_err(|r| vk_err("vkCreateDescriptorPool(astc_gpu)", r))?;
        retired_pools.push(desc_pool);

        let mut set_layouts = Vec::with_capacity(usize::try_from(total_sets).unwrap_or(2));
        for _ in 0..unique_staging.len() {
            set_layouts.push(self.ds_layout_astc);
        }
        set_layouts.push(self.ds_layout_bc);
        let alloc_info = vk::DescriptorSetAllocateInfo::default()
            .descriptor_pool(desc_pool)
            .set_layouts(&set_layouts);
        // SAFETY: `desc_pool` has capacity `total_sets` matching `set_layouts.len()`.
        let alloc_sets = unsafe { dev.allocate_descriptor_sets(&alloc_info) }
            .map_err(|r| vk_err("vkAllocateDescriptorSets(astc_gpu)", r))?;

        let Some(&ds_bc) = alloc_sets.last() else {
            return Err(E::RecorderStateViolation(
                "missing_astc_gpu_bc_descriptor_set",
            ));
        };
        let mut astc_sets: FxHashMap<u64, vk::DescriptorSet> = FxHashMap::default();
        let img_info = [vk::DescriptorImageInfo::default()
            .image_view(scratch_view)
            .image_layout(vk::ImageLayout::GENERAL)];
        for (idx, &staging_buf) in unique_staging.iter().enumerate() {
            let Some(&ds) = alloc_sets.get(idx) else {
                continue;
            };
            let buf_info = [vk::DescriptorBufferInfo::default()
                .buffer(staging_buf)
                .offset(0)
                .range(vk::WHOLE_SIZE)];
            let writes = [
                vk::WriteDescriptorSet::default()
                    .dst_set(ds)
                    .dst_binding(0)
                    .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                    .buffer_info(&buf_info),
                vk::WriteDescriptorSet::default()
                    .dst_set(ds)
                    .dst_binding(1)
                    .descriptor_type(vk::DescriptorType::STORAGE_IMAGE)
                    .image_info(&img_info),
            ];
            // SAFETY: `ds`, `staging_buf`, and `scratch_view` are live for the lifetime of `cb`.
            unsafe { dev.update_descriptor_sets(&writes, &[]) };
            astc_sets.insert(staging_buf.as_raw(), ds);
        }
        {
            let bc_buf_info = [vk::DescriptorBufferInfo::default()
                .buffer(scratch_bc3)
                .offset(0)
                .range(vk::WHOLE_SIZE)];
            let writes = [
                vk::WriteDescriptorSet::default()
                    .dst_set(ds_bc)
                    .dst_binding(0)
                    .descriptor_type(vk::DescriptorType::STORAGE_IMAGE)
                    .image_info(&img_info),
                vk::WriteDescriptorSet::default()
                    .dst_set(ds_bc)
                    .dst_binding(1)
                    .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                    .buffer_info(&bc_buf_info),
            ];
            // SAFETY: `ds_bc`, `scratch_view`, and `scratch_bc3` are live for the lifetime of `cb`.
            unsafe { dev.update_descriptor_sets(&writes, &[]) };
        }

        for item in items {
            let Some(&ds_astc) = astc_sets.get(&item.staging_buf.as_raw()) else {
                return Err(E::RecorderStateViolation(
                    "missing_astc_gpu_input_descriptor_set",
                ));
            };
            let full_range = vk::ImageSubresourceRange {
                aspect_mask: item.aspect,
                base_mip_level: 0,
                level_count: item.mip_levels,
                base_array_layer: 0,
                layer_count: item.array_layers,
            };
            let dst_to_transfer = vk::ImageMemoryBarrier::default()
                .old_layout(vk::ImageLayout::UNDEFINED)
                .new_layout(vk::ImageLayout::TRANSFER_DST_OPTIMAL)
                .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                .image(item.dst_image)
                .subresource_range(full_range)
                .src_access_mask(vk::AccessFlags::empty())
                .dst_access_mask(vk::AccessFlags::TRANSFER_WRITE);
            // SAFETY: Transition newly created `dst_image` to `TRANSFER_DST_OPTIMAL` outside render pass.
            unsafe {
                dev.cmd_pipeline_barrier(
                    cb,
                    vk::PipelineStageFlags::TOP_OF_PIPE,
                    vk::PipelineStageFlags::TRANSFER,
                    vk::DependencyFlags::empty(),
                    &[],
                    &[],
                    &[dst_to_transfer],
                );
            }

            let (block_w, block_h) = item.block_dims;
            for r in item.mip_regions {
                let all_layers = item.array_layers.saturating_mul(r.depth).max(1);
                let byte_off = item.staging_off.saturating_add(r.buffer_offset);
                if !byte_off.is_multiple_of(16) {
                    return Err(E::RecorderStateViolation(
                        "unaligned_astc_gpu_staging_offset",
                    ));
                }
                let first_block = u32::try_from(byte_off / 16)
                    .map_err(|_| E::RecorderStateViolation("astc_gpu_staging_offset_overflow"))?;
                let astc_bx = r.width.div_ceil(block_w).max(1);
                let astc_by = r.height.div_ceil(block_h).max(1);
                let layer_stride_blocks = astc_bx.saturating_mul(astc_by);

                for (first_layer, layers) in layer_passes(all_layers, layers_per_pass) {
                    let src_offset_blocks =
                        first_block.saturating_add(first_layer.saturating_mul(layer_stride_blocks));
                    // Ensure any prior BC3 compute read of `scratch_img` and transfer read of
                    // `scratch_bc3` (including from an earlier `record_batch` in the same command
                    // buffer) complete before overwriting them for this mip.
                    let reuse_barrier = vk::MemoryBarrier::default()
                        .src_access_mask(
                            vk::AccessFlags::SHADER_READ
                                .bitor(vk::AccessFlags::SHADER_WRITE)
                                .bitor(vk::AccessFlags::TRANSFER_READ),
                        )
                        .dst_access_mask(vk::AccessFlags::SHADER_WRITE);
                    // SAFETY: Synchronizes scratch image/buffer reuse across mips and batches.
                    unsafe {
                        dev.cmd_pipeline_barrier(
                            cb,
                            vk::PipelineStageFlags::COMPUTE_SHADER
                                .bitor(vk::PipelineStageFlags::TRANSFER),
                            vk::PipelineStageFlags::COMPUTE_SHADER,
                            vk::DependencyFlags::empty(),
                            &[reuse_barrier],
                            &[],
                            &[],
                        );
                    }

                    // Pass 1: ASTC linear decode -> scratch RGBA8 image2DArray.
                    // SAFETY: `self.pipe_astc` is a valid compute pipeline on `dev`.
                    unsafe {
                        dev.cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, self.pipe_astc);
                    }
                    // SAFETY: `ds_astc` matches `self.pipe_layout_astc` set 0.
                    unsafe {
                        dev.cmd_bind_descriptor_sets(
                            cb,
                            vk::PipelineBindPoint::COMPUTE,
                            self.pipe_layout_astc,
                            0,
                            &[ds_astc],
                            &[],
                        );
                    }
                    let astc_pc_words: [u32; 9] = [
                        block_w,
                        block_h,
                        astc_bx,
                        astc_by,
                        r.width,
                        r.height,
                        layers,
                        layer_stride_blocks,
                        src_offset_blocks,
                    ];
                    let mut astc_pc_bytes = [0_u8; 36];
                    for (i, w) in astc_pc_words.iter().enumerate() {
                        let base = i.saturating_mul(4);
                        if let Some(dst) = astc_pc_bytes.get_mut(base..base.saturating_add(4)) {
                            dst.copy_from_slice(&w.to_ne_bytes());
                        }
                    }
                    // SAFETY: Push constant range `[0..36)` matches `self.pipe_layout_astc`.
                    unsafe {
                        dev.cmd_push_constants(
                            cb,
                            self.pipe_layout_astc,
                            vk::ShaderStageFlags::COMPUTE,
                            0,
                            &astc_pc_bytes,
                        );
                    }
                    // SAFETY: Compute pipeline, set 0, and push constants are bound; workgroups >= 1.
                    unsafe {
                        dev.cmd_dispatch(cb, astc_bx.div_ceil(8), astc_by.div_ceil(8), layers);
                    }

                    // Barrier: Pass 1 imageStore -> Pass 2 imageLoad.
                    let mid_barrier = vk::MemoryBarrier::default()
                        .src_access_mask(vk::AccessFlags::SHADER_WRITE)
                        .dst_access_mask(vk::AccessFlags::SHADER_READ);
                    // SAFETY: Synchronizes ASTC decode writes to `scratch_img` before BC3 encode reads.
                    unsafe {
                        dev.cmd_pipeline_barrier(
                            cb,
                            vk::PipelineStageFlags::COMPUTE_SHADER,
                            vk::PipelineStageFlags::COMPUTE_SHADER,
                            vk::DependencyFlags::empty(),
                            &[mid_barrier],
                            &[],
                            &[],
                        );
                    }

                    // Pass 2: BC3 encode -> scratch BC3 buffer.
                    // SAFETY: `self.pipe_bc` is a valid compute pipeline on `dev`.
                    unsafe {
                        dev.cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, self.pipe_bc);
                    }
                    // SAFETY: `ds_bc` matches `self.pipe_layout_bc` set 0.
                    unsafe {
                        dev.cmd_bind_descriptor_sets(
                            cb,
                            vk::PipelineBindPoint::COMPUTE,
                            self.pipe_layout_bc,
                            0,
                            &[ds_bc],
                            &[],
                        );
                    }
                    let bc_bx = r.width.div_ceil(4).max(1);
                    let bc_by = r.height.div_ceil(4).max(1);
                    let bc_pc_words: [u32; 6] = [bc_bx, bc_by, r.width, r.height, 1, 0];
                    let mut bc_pc_bytes = [0_u8; 24];
                    for (i, w) in bc_pc_words.iter().enumerate() {
                        let base = i.saturating_mul(4);
                        if let Some(dst) = bc_pc_bytes.get_mut(base..base.saturating_add(4)) {
                            dst.copy_from_slice(&w.to_ne_bytes());
                        }
                    }
                    // SAFETY: Push constant range `[0..24)` matches `self.pipe_layout_bc`.
                    unsafe {
                        dev.cmd_push_constants(
                            cb,
                            self.pipe_layout_bc,
                            vk::ShaderStageFlags::COMPUTE,
                            0,
                            &bc_pc_bytes,
                        );
                    }
                    // SAFETY: Compute pipeline, set 0, and push constants are bound; workgroups >= 1.
                    unsafe {
                        dev.cmd_dispatch(cb, bc_bx.div_ceil(8), bc_by.div_ceil(8), layers);
                    }

                    // Barrier: Pass 2 BC3 SSBO write -> transfer read.
                    let copy_barrier = vk::MemoryBarrier::default()
                        .src_access_mask(vk::AccessFlags::SHADER_WRITE)
                        .dst_access_mask(vk::AccessFlags::TRANSFER_READ);
                    // SAFETY: Synchronizes BC3 compute output before `cmd_copy_buffer_to_image`.
                    unsafe {
                        dev.cmd_pipeline_barrier(
                            cb,
                            vk::PipelineStageFlags::COMPUTE_SHADER,
                            vk::PipelineStageFlags::TRANSFER,
                            vk::DependencyFlags::empty(),
                            &[copy_barrier],
                            &[],
                            &[],
                        );
                    }

                    // A volume holds its slices along z, an array along its layers.
                    let volume = r.depth > 1;
                    let copy = vk::BufferImageCopy::default()
                        .buffer_offset(0)
                        .buffer_row_length(0)
                        .buffer_image_height(0)
                        .image_subresource(vk::ImageSubresourceLayers {
                            aspect_mask: item.aspect,
                            mip_level: r.mip_level,
                            base_array_layer: if volume { 0 } else { first_layer },
                            layer_count: if volume { 1 } else { layers },
                        })
                        .image_offset(vk::Offset3D {
                            x: 0,
                            y: 0,
                            z: if volume {
                                i32::try_from(first_layer).unwrap_or(i32::MAX)
                            } else {
                                0
                            },
                        })
                        .image_extent(vk::Extent3D {
                            width: r.width,
                            height: r.height,
                            depth: if volume { layers } else { 1 },
                        });
                    // SAFETY: `scratch_bc3` holds `bc_bx * bc_by * 16 * layers` bytes and `dst_image` is `TRANSFER_DST_OPTIMAL`.
                    unsafe {
                        dev.cmd_copy_buffer_to_image(
                            cb,
                            scratch_bc3,
                            item.dst_image,
                            vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                            &[copy],
                        );
                    }
                }
            }

            let dst_to_read = vk::ImageMemoryBarrier::default()
                .old_layout(vk::ImageLayout::TRANSFER_DST_OPTIMAL)
                .new_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL)
                .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                .image(item.dst_image)
                .subresource_range(full_range)
                .src_access_mask(vk::AccessFlags::TRANSFER_WRITE)
                .dst_access_mask(vk::AccessFlags::SHADER_READ);
            // SAFETY: Transition `dst_image` to `SHADER_READ_ONLY_OPTIMAL` for sampling.
            unsafe {
                dev.cmd_pipeline_barrier(
                    cb,
                    vk::PipelineStageFlags::TRANSFER,
                    vk::PipelineStageFlags::FRAGMENT_SHADER
                        .bitor(vk::PipelineStageFlags::VERTEX_SHADER)
                        .bitor(vk::PipelineStageFlags::COMPUTE_SHADER),
                    vk::DependencyFlags::empty(),
                    &[],
                    &[],
                    &[dst_to_read],
                );
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::{SCRATCH_IMAGE_MAX_BYTES, layer_passes, plan_scratch_image};

    fn bytes((w, h, layers): (u32, u32, u32)) -> u64 {
        [h, layers, 4]
            .iter()
            .fold(u64::from(w), |n, &x| n.saturating_mul(u64::from(x)))
    }

    #[test]
    fn scratch_image_stays_small_when_wide_textures_meet_deep_arrays() {
        // Ocarina of Time: a 6144x6144 texture after an array of 96 layers asked for 13.5 GiB.
        let array = plan_scratch_image((0, 0, 0), (512, 512, 96));
        assert_eq!(array, (512, 512, 96));
        let wide = plan_scratch_image(array, (6144, 6144, 1));
        assert_eq!(wide, (6144, 6144, 1), "one layer is the least it can hold");
        assert_eq!(
            plan_scratch_image(wide, (512, 512, 96)),
            wide,
            "no regrowth"
        );

        let mid = plan_scratch_image((0, 0, 0), (2048, 1024, 64));
        assert_eq!(mid, (2048, 1024, 16));
        assert_eq!(bytes(mid), SCRATCH_IMAGE_MAX_BYTES);
        assert_eq!(plan_scratch_image((0, 0, 0), (1, 1, 0)), (256, 256, 1));
    }

    #[test]
    fn layer_passes_cover_each_layer_once() {
        let passes: Vec<_> = layer_passes(10, 4).collect();
        assert_eq!(passes, [(0, 4), (4, 4), (8, 2)]);
        assert_eq!(layer_passes(3, 16).collect::<Vec<_>>(), [(0, 3)]);
        assert_eq!(layer_passes(2, 0).collect::<Vec<_>>(), [(0, 1), (1, 1)]);
    }
}
