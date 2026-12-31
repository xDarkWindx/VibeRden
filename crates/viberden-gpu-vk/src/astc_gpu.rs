//! Vulkan 1.3 GPU compute ASTC -> BC3 texture transcoder (Layer 2 `unsafe` island).
//!
//! Decodes linear deswizzled 16-byte ASTC blocks from the staging upload arena into a reusable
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
use crate::maxwell_3d_state::{Maxwell3dMipCopyRegion, cmd_tex_to_shader_read_range};
use crate::resources::{VkBufferEntry, create_2d_array_image_mutable_with_formats, dev_handles};

type Res<T> = Result<T, E>;

const ASTC_DECODER_SPV: &[u8] = include_bytes!("../shaders/astc_linear_decoder.spv");
const BC_ENCODER_SPV: &[u8] = include_bytes!("../shaders/bc_encoder.spv");

const ASTC_PUSH_BYTES: u32 = 48; // 12 x u32
const BC_PUSH_BYTES: u32 = 36; // 9 x u32

/// Most bytes the RGBA8 scratch image takes, unless a single layer already needs more: sizing it for
/// the widest level times the most layers ever seen asked for several GiB once a game mixed a
/// 6144x6144 texture with an array of dozens of small layers.
const SCRATCH_IMAGE_MAX_BYTES: u64 = 128 * 1024 * 1024;
/// Room for the whole chain of most textures and of several small ones.
const SCRATCH_IMAGE_MIN: (u32, u32, u32) = (2048, 2048, 4);

/// Extent and layer count of the scratch image that has room for a level of `need` (width, height),
/// grown from `cur`. A result equal to `cur` means the current image already serves.
fn plan_scratch_image(cur: (u32, u32, u32), need: (u32, u32)) -> (u32, u32, u32) {
    let w = cur.0.max(need.0).max(SCRATCH_IMAGE_MIN.0);
    let h = cur.1.max(need.1).max(SCRATCH_IMAGE_MIN.1);
    let layer_bytes = u64::from(w).saturating_mul(u64::from(h)).saturating_mul(4);
    let fit = SCRATCH_IMAGE_MAX_BYTES
        .checked_div(layer_bytes)
        .and_then(|n| u32::try_from(n).ok())
        .unwrap_or(1);
    (w, h, SCRATCH_IMAGE_MIN.2.min(fit).max(1))
}

/// Puts images side by side in the layers of the scratch image.
struct Shelves {
    size: (u32, u32, u32),
    next: (u32, u32, u32),
    height: u32,
}

impl Shelves {
    const fn new(size: (u32, u32, u32)) -> Self {
        Self {
            size,
            next: (0, 0, 0),
            height: 0,
        }
    }

    /// Where an image goes. `None` when there is no room left.
    fn place(&mut self, width: u32, height: u32) -> Option<(u32, u32, u32)> {
        let (mut x, mut y, mut z) = self.next;
        let mut shelf = self.height;
        if x.saturating_add(width) > self.size.0 {
            (x, y, shelf) = (0, y.saturating_add(shelf), 0);
        }
        if y.saturating_add(height) > self.size.1 {
            (x, y, z, shelf) = (0, 0, z.saturating_add(1), 0);
        }
        if z >= self.size.2 || width > self.size.0 || height > self.size.1 {
            return None;
        }
        self.height = shelf.max(height);
        self.next = (x.saturating_add(width), y, z);
        Some((x, y, z))
    }
}

/// One layer of one level of a texture.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct Slice {
    item: usize,
    region: usize,
    layer: u32,
    /// In the scratch image.
    place: (u32, u32, u32),
    /// In the scratch buffer, in blocks.
    first_block: u32,
}

/// Slices that are in the scratch image at the same time.
#[derive(Debug, Default)]
struct Round {
    slices: Vec<Slice>,
    blocks: u32,
}

/// Splits the slices of all `items` into rounds. The card converts those of a round side by side: it
/// stands still between two steps that wait for each other, and a texture has a dozen levels, most
/// of them tiny.
fn plan_rounds(items: &[AstcGpuUploadItem<'_>], scratch: (u32, u32, u32)) -> Res<Vec<Round>> {
    let mut rounds = Vec::new();
    let mut round = Round::default();
    let mut shelves = Shelves::new(scratch);
    for (item, upload) in items.iter().enumerate() {
        for (region, r) in upload.mip_regions.iter().enumerate() {
            let size = (r.width.max(1), r.height.max(1));
            let blocks = size
                .0
                .div_ceil(4)
                .checked_mul(size.1.div_ceil(4))
                .ok_or(E::RecorderStateViolation("astc_gpu_slice_too_big"))?;
            for layer in 0..upload.array_layers.saturating_mul(r.depth).max(1) {
                let place = if let Some(place) = shelves.place(size.0, size.1) {
                    place
                } else {
                    rounds.push(std::mem::take(&mut round));
                    shelves = Shelves::new(scratch);
                    shelves
                        .place(size.0, size.1)
                        .ok_or(E::RecorderStateViolation("astc_gpu_slice_too_big"))?
                };
                round.slices.push(Slice {
                    item,
                    region,
                    layer,
                    place,
                    first_block: round.blocks,
                });
                round.blocks = round
                    .blocks
                    .checked_add(blocks)
                    .ok_or(E::RecorderStateViolation("astc_gpu_slice_too_big"))?;
            }
        }
    }
    if !round.slices.is_empty() {
        rounds.push(round);
    }
    Ok(rounds)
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

    fn ensure_scratch_image(
        &mut self,
        ctx: &VkHeadlessContext,
        dev: &ash::Device,
        cb: vk::CommandBuffer,
        (req_w, req_h): (u32, u32),
        retired_images: &mut Vec<(vk::Image, vk::DeviceMemory, vk::ImageView)>,
    ) -> Res<vk::ImageView> {
        let planned = plan_scratch_image(self.scratch_img_dims, (req_w, req_h));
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

        let mut widest = (1_u32, 1_u32);
        let mut unique_staging: Vec<vk::Buffer> = Vec::new();
        for item in items {
            if !unique_staging.contains(&item.staging_buf) {
                unique_staging.push(item.staging_buf);
            }
            for r in item.mip_regions {
                widest = (widest.0.max(r.width), widest.1.max(r.height));
            }
        }
        let scratch_view = self.ensure_scratch_image(ctx, dev, cb, widest, retired_images)?;
        let rounds = plan_rounds(items, self.scratch_img_dims)?;
        let most_blocks = rounds.iter().map(|round| round.blocks).max().unwrap_or(0);
        let scratch_bc3 =
            self.ensure_scratch_bc3(ctx, u64::from(most_blocks).saturating_mul(16), retired_bufs)?;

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

        let whole = |item: &AstcGpuUploadItem<'_>| vk::ImageSubresourceRange {
            aspect_mask: item.aspect,
            base_mip_level: 0,
            level_count: item.mip_levels,
            base_array_layer: 0,
            layer_count: item.array_layers,
        };
        let to_transfer: Vec<vk::ImageMemoryBarrier<'_>> = items
            .iter()
            .map(|item| {
                vk::ImageMemoryBarrier::default()
                    .old_layout(vk::ImageLayout::UNDEFINED)
                    .new_layout(vk::ImageLayout::TRANSFER_DST_OPTIMAL)
                    .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                    .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                    .image(item.dst_image)
                    .subresource_range(whole(item))
                    .src_access_mask(vk::AccessFlags::empty())
                    .dst_access_mask(vk::AccessFlags::TRANSFER_WRITE)
            })
            .collect();
        // SAFETY: the images are new, and `cb` is recording outside any render pass.
        unsafe {
            dev.cmd_pipeline_barrier(
                cb,
                vk::PipelineStageFlags::TOP_OF_PIPE,
                vk::PipelineStageFlags::TRANSFER,
                vk::DependencyFlags::empty(),
                &[],
                &[],
                &to_transfer,
            );
        }
        for round in &rounds {
            self.record_round(dev, cb, items, round, &astc_sets, ds_bc, scratch_bc3)?;
        }
        for item in items {
            cmd_tex_to_shader_read_range(dev, cb, item.dst_image, whole(item));
        }
        Ok(())
    }

    /// Decodes, encodes and copies the slices of one round, each step for all of them.
    #[expect(
        clippy::too_many_arguments,
        reason = "what the batch made for all of its rounds"
    )]
    fn record_round(
        &self,
        dev: &ash::Device,
        cb: vk::CommandBuffer,
        items: &[AstcGpuUploadItem<'_>],
        round: &Round,
        astc_sets: &FxHashMap<u64, vk::DescriptorSet>,
        ds_bc: vk::DescriptorSet,
        scratch_bc3: vk::Buffer,
    ) -> Res<()> {
        let barrier = |from, from_access, to, to_access| {
            let memory = vk::MemoryBarrier::default()
                .src_access_mask(from_access)
                .dst_access_mask(to_access);
            // SAFETY: `cb` is recording outside any render pass.
            unsafe {
                dev.cmd_pipeline_barrier(
                    cb,
                    from,
                    to,
                    vk::DependencyFlags::empty(),
                    &[memory],
                    &[],
                    &[],
                );
            }
        };
        let compute = vk::PipelineStageFlags::COMPUTE_SHADER;
        let transfer = vk::PipelineStageFlags::TRANSFER;
        let missing = || E::RecorderStateViolation("missing_astc_gpu_slice");
        let of = |slice: &Slice| {
            let item = items.get(slice.item).ok_or_else(missing)?;
            let region = item.mip_regions.get(slice.region).ok_or_else(missing)?;
            Ok::<_, E>((item, region))
        };

        // An earlier round, of this batch or of another one in `cb`, may still read both.
        barrier(
            compute.bitor(transfer),
            vk::AccessFlags::SHADER_READ
                .bitor(vk::AccessFlags::SHADER_WRITE)
                .bitor(vk::AccessFlags::TRANSFER_READ),
            compute,
            vk::AccessFlags::SHADER_WRITE,
        );
        // SAFETY: `self.pipe_astc` is a compute pipeline on `dev`.
        unsafe { dev.cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, self.pipe_astc) };
        let mut bound = vk::Buffer::null();
        for slice in &round.slices {
            let (item, r) = of(slice)?;
            if item.staging_buf != bound {
                let set = astc_sets
                    .get(&item.staging_buf.as_raw())
                    .ok_or_else(missing)?;
                // SAFETY: `set` matches set 0 of `self.pipe_layout_astc`.
                unsafe {
                    dev.cmd_bind_descriptor_sets(
                        cb,
                        vk::PipelineBindPoint::COMPUTE,
                        self.pipe_layout_astc,
                        0,
                        &[*set],
                        &[],
                    );
                }
                bound = item.staging_buf;
            }
            let start = item.staging_off.saturating_add(r.buffer_offset);
            if !start.is_multiple_of(16) {
                return Err(E::RecorderStateViolation(
                    "unaligned_astc_gpu_staging_offset",
                ));
            }
            let (block_w, block_h) = item.block_dims;
            let blocks_x = r.width.div_ceil(block_w).max(1);
            let blocks_y = r.height.div_ceil(block_h).max(1);
            let layer_blocks = blocks_x.saturating_mul(blocks_y);
            let first_block = u32::try_from(start / 16)
                .ok()
                .and_then(|first| first.checked_add(slice.layer.checked_mul(layer_blocks)?))
                .ok_or(E::RecorderStateViolation(
                    "astc_gpu_staging_offset_overflow",
                ))?;
            let (x, y, z) = slice.place;
            push_and_dispatch(
                dev,
                cb,
                self.pipe_layout_astc,
                &[
                    block_w,
                    block_h,
                    blocks_x,
                    blocks_y,
                    r.width,
                    r.height,
                    1,
                    layer_blocks,
                    first_block,
                    x,
                    y,
                    z,
                ],
                (blocks_x, blocks_y),
            );
        }

        barrier(
            compute,
            vk::AccessFlags::SHADER_WRITE,
            compute,
            vk::AccessFlags::SHADER_READ,
        );
        // SAFETY: `self.pipe_bc` is a compute pipeline on `dev`.
        unsafe { dev.cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, self.pipe_bc) };
        // SAFETY: `ds_bc` matches set 0 of `self.pipe_layout_bc`.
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
        for slice in &round.slices {
            let (_, r) = of(slice)?;
            let blocks_x = r.width.div_ceil(4).max(1);
            let blocks_y = r.height.div_ceil(4).max(1);
            let (x, y, z) = slice.place;
            push_and_dispatch(
                dev,
                cb,
                self.pipe_layout_bc,
                &[
                    blocks_x,
                    blocks_y,
                    r.width,
                    r.height,
                    1,
                    slice.first_block.saturating_mul(2),
                    x,
                    y,
                    z,
                ],
                (blocks_x, blocks_y),
            );
        }

        barrier(
            compute,
            vk::AccessFlags::SHADER_WRITE,
            transfer,
            vk::AccessFlags::TRANSFER_READ,
        );
        for slices in round.slices.chunk_by(|a, b| a.item == b.item) {
            let mut image = vk::Image::null();
            let mut copies = Vec::with_capacity(slices.len());
            for slice in slices {
                let (item, r) = of(slice)?;
                image = item.dst_image;
                // A volume holds its slices along z, an array along its layers.
                let (layer, z) = if r.depth > 1 {
                    (0, i32::try_from(slice.layer).unwrap_or(i32::MAX))
                } else {
                    (slice.layer, 0)
                };
                copies.push(
                    vk::BufferImageCopy::default()
                        .buffer_offset(u64::from(slice.first_block).saturating_mul(16))
                        .image_subresource(vk::ImageSubresourceLayers {
                            aspect_mask: item.aspect,
                            mip_level: r.mip_level,
                            base_array_layer: layer,
                            layer_count: 1,
                        })
                        .image_offset(vk::Offset3D { x: 0, y: 0, z })
                        .image_extent(vk::Extent3D {
                            width: r.width,
                            height: r.height,
                            depth: 1,
                        }),
                );
            }
            // SAFETY: `plan_rounds` gave every slice its own blocks of `scratch_bc3`, and `image`
            // is in `TRANSFER_DST_OPTIMAL`.
            unsafe {
                dev.cmd_copy_buffer_to_image(
                    cb,
                    scratch_bc3,
                    image,
                    vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                    &copies,
                );
            }
        }
        Ok(())
    }
}

/// Runs the bound pipeline over `blocks`, with 8x8 of them to a group.
fn push_and_dispatch(
    dev: &ash::Device,
    cb: vk::CommandBuffer,
    layout: vk::PipelineLayout,
    words: &[u32],
    blocks: (u32, u32),
) {
    let bytes: Vec<u8> = words.iter().flat_map(|word| word.to_ne_bytes()).collect();
    // SAFETY: `words` is the whole push constant range of `layout`.
    unsafe { dev.cmd_push_constants(cb, layout, vk::ShaderStageFlags::COMPUTE, 0, &bytes) };
    // SAFETY: pipeline, set 0 and push constants are bound, and `cb` is outside any render pass.
    unsafe { dev.cmd_dispatch(cb, blocks.0.div_ceil(8), blocks.1.div_ceil(8), 1) };
}

#[cfg(test)]
mod tests {
    use super::{
        AstcGpuUploadItem, SCRATCH_IMAGE_MAX_BYTES, Shelves, plan_rounds, plan_scratch_image, vk,
    };
    use crate::maxwell_3d_state::Maxwell3dMipCopyRegion;

    #[test]
    fn scratch_image_stays_small_when_wide_textures_come() {
        let first = plan_scratch_image((0, 0, 0), (512, 512));
        assert_eq!(first, (2048, 2048, 4));
        assert_eq!(plan_scratch_image(first, (2048, 1)), first, "no regrowth");
        let wide = plan_scratch_image(first, (6144, 6144));
        assert_eq!(wide, (6144, 6144, 1), "one layer is the least it can hold");
        assert_eq!(plan_scratch_image(wide, (512, 512)), wide);
        let (w, h, layers) = plan_scratch_image(first, (4096, 100));
        assert_eq!((w, h, layers), (4096, 2048, 4));
        assert!(u64::from(w * h * layers) * 4 <= SCRATCH_IMAGE_MAX_BYTES);
    }

    #[test]
    fn shelves_fill_a_row_then_the_next_and_then_a_layer() {
        let mut shelves = Shelves::new((8, 8, 2));
        let places =
            [(4, 4), (4, 2), (2, 4), (8, 4), (8, 8), (1, 1)].map(|(w, h)| shelves.place(w, h));
        assert_eq!(
            places,
            [
                Some((0, 0, 0)),
                Some((4, 0, 0)),
                Some((0, 4, 0)),
                Some((0, 0, 1)),
                None,
                Some((0, 4, 1)),
            ]
        );
        assert_eq!(Shelves::new((8, 8, 2)).place(9, 1), None);
    }

    #[test]
    fn no_two_slices_of_a_round_share_texels_or_blocks() {
        let level = |mip_level: u32, size: u32| Maxwell3dMipCopyRegion {
            mip_level,
            width: size,
            height: size,
            depth: 1,
            buffer_offset: 0,
            buffer_row_length: 0,
            buffer_image_height: 0,
        };
        let chain: Vec<_> = (0..11).map(|i| level(i, 1024 >> i)).collect();
        let item = |array_layers| AstcGpuUploadItem {
            dst_image: vk::Image::null(),
            staging_buf: vk::Buffer::null(),
            staging_off: 0,
            aspect: vk::ImageAspectFlags::COLOR,
            mip_levels: 11,
            array_layers,
            block_dims: (8, 8),
            mip_regions: &chain,
        };
        let items = [item(1), item(6), item(20)];
        let rounds = plan_rounds(&items, (2048, 2048, 4)).unwrap();
        assert_eq!(
            rounds.iter().map(|round| round.slices.len()).sum::<usize>(),
            27 * 11
        );
        assert!(rounds.len() > 1);
        for round in &rounds {
            let size = |region: usize| chain[region].width;
            let mut blocks = 0;
            for (i, a) in round.slices.iter().enumerate() {
                assert_eq!(a.first_block, blocks);
                blocks += size(a.region).div_ceil(4).pow(2);
                let end =
                    |s: &super::Slice| (s.place.0 + size(s.region), s.place.1 + size(s.region));
                assert!(end(a).0 <= 2048 && end(a).1 <= 2048 && a.place.2 < 4);
                for b in &round.slices[..i] {
                    let apart = a.place.2 != b.place.2
                        || end(a).0 <= b.place.0
                        || end(b).0 <= a.place.0
                        || end(a).1 <= b.place.1
                        || end(b).1 <= a.place.1;
                    assert!(apart, "{a:?} {b:?}");
                }
            }
            assert_eq!(round.blocks, blocks);
        }
    }
}
