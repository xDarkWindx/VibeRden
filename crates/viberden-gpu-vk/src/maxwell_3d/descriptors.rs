//! Descriptor set layouts, contents and binding checks.

use std::collections::BTreeMap;
use std::ops::BitOr;
use std::time::Instant;

use ash::vk;
use ash::vk::{
    AccessFlags as Acc, BufferUsageFlags as BufUse, ImageLayout as Lay, MemoryPropertyFlags as Mpf,
    PipelineStageFlags as Stg,
};
use viberden_shader::{
    BindingClass, BindingPlanEntry, CbufBinding, MAX_SSBO_BIND_RANGE, ResourceAccess, ShaderStage,
    build_binding_plan, resolve_descriptor_binding,
};

use super::fused_draw::DrawTransient;
use super::limits::Maxwell3dDeviceLimits;
use super::perf::Vk3dPerfAtomics;
use super::pipeline::{Maxwell3dVkPipeline, MergedStageBindings, StageSpirvSet, stage_to_vk_flags};
use super::ssbos::ResidentSsboBuffers;
use super::targets::TransientGraphicsStorageImage;
use super::vertex::{
    DUMMY_ZERO_VERTEX_INDEX_BYTES, Maxwell3dVertexLayout, find_vertex_buffer_bytes,
};
use super::{Maxwell3dSharedSsboGroup, Res};
use crate::bindless_heap::BindlessHeap;
use crate::context_probe::vk_err;
use crate::kepler_compute_sink::{
    storage_image_linear_vk_format, validate_storage_image_format_compat_with_caps,
};
use crate::maxwell_3d_state::{BoundTextureSlot, Tex2dBindingSpec, tex_target_to_vk_types};
use crate::resident_surfaces::FxHashMap;
use crate::resources::{VkBufferEntry, VkUploadStreamRing, dev_handles};
use crate::{VkBackendError as E, VkHeadlessContext};

/// Uploaded constant buffers by content id and size.
pub(super) type UniformKeepCache = FxHashMap<(u64, u64), (vk::Buffer, u64)>;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct CbufBindingSpec {
    pub(crate) stage: ShaderStage,
    pub(crate) slot: u32,
    pub(crate) descriptor_binding: u32,
    pub(crate) stage_flags: vk::ShaderStageFlags,
    pub(crate) min_bytes: u64,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct SsboBindingSpec {
    pub(crate) stage: ShaderStage,
    pub(crate) slot: u32,
    pub(crate) descriptor_binding: u32,
    pub(crate) writable: bool,
    pub(crate) min_bytes: u64,
}

/// Borrowed 2D storage image input for graphics draws (`SULD`/`SUST`/`SUATOM` in set 0).
#[derive(Debug, Clone, Copy)]
pub struct Maxwell3dStorageImageInput<'a> {
    pub stage: ShaderStage,
    pub descriptor_binding: u32,
    pub target: viberden_shader::TexTarget,
    pub vk_format: vk::Format,
    pub width: u32,
    pub height: u32,
    pub depth: u32,
    pub array_layers: u32,
    pub writable: bool,
    pub pixels: &'a [u8],
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct StorageImageBindingSpec {
    pub(crate) stage: ShaderStage,
    pub(crate) slot: u32,
    pub(crate) descriptor_binding: u32,
    pub(crate) format: viberden_shader::ir::StorageImageFormat,
    pub(crate) readable: bool,
    pub(crate) writable: bool,
}

fn cbuf_min_bytes(max_byte_offset: u32) -> u64 {
    let vec4_count = u64::from(max_byte_offset / 16).saturating_add(1);
    vec4_count.saturating_mul(16)
}

#[cfg(test)]
pub(crate) fn merge_cbuf_bindings(
    vs_cbufs: &[CbufBinding],
    fs_cbufs: &[CbufBinding],
) -> Res<Vec<CbufBindingSpec>> {
    merge_cbuf_bindings_stages(&[
        (ShaderStage::Vertex, vk::ShaderStageFlags::VERTEX, vs_cbufs),
        (
            ShaderStage::Fragment,
            vk::ShaderStageFlags::FRAGMENT,
            fs_cbufs,
        ),
    ])
}

pub(super) fn merge_cbuf_bindings_stages(
    stage_lists: &[(ShaderStage, vk::ShaderStageFlags, &[CbufBinding])],
) -> Res<Vec<CbufBindingSpec>> {
    let mut merged: BTreeMap<u32, CbufBindingSpec> = BTreeMap::new();
    for &(stage, stage_flags, cbufs) in stage_lists {
        for c in cbufs {
            let expected_binding = resolve_descriptor_binding(stage, BindingClass::Ubo, c.binding)
                .map_err(E::Shader)?;
            let spec = CbufBindingSpec {
                stage,
                slot: c.binding,
                descriptor_binding: c.descriptor_binding,
                stage_flags,
                min_bytes: cbuf_min_bytes(c.max_byte_offset),
            };
            if merged.insert(c.descriptor_binding, spec).is_some() {
                return Err(E::RecorderStateViolation(
                    "cbuf_descriptor_binding_collision",
                ));
            }
            if c.descriptor_binding != expected_binding {
                return Err(E::RecorderStateViolation(
                    "cbuf_descriptor_binding_mismatch",
                ));
            }
        }
    }
    Ok(merged.into_values().collect())
}

fn create_set0_descriptor_layout(
    dev: &ash::Device,
    cbuf_bindings: &[CbufBindingSpec],
    use_dynamic_ubos: bool,
    ssbo_bindings: &[SsboBindingSpec],
    tex2d_bindings: &[Tex2dBindingSpec],
    storage_image_bindings: &[StorageImageBindingSpec],
) -> Res<vk::DescriptorSetLayout> {
    if cbuf_bindings.is_empty()
        && ssbo_bindings.is_empty()
        && tex2d_bindings.is_empty()
        && storage_image_bindings.is_empty()
    {
        return Ok(vk::DescriptorSetLayout::null());
    }
    let mut plan_entries = Vec::with_capacity(
        cbuf_bindings
            .len()
            .saturating_add(ssbo_bindings.len())
            .saturating_add(tex2d_bindings.len())
            .saturating_add(storage_image_bindings.len()),
    );
    for spec in cbuf_bindings {
        plan_entries.push(BindingPlanEntry {
            binding: spec.descriptor_binding,
            class: BindingClass::Ubo,
            stage: spec.stage,
            logical_index: spec.slot,
            range_bytes: u32::try_from(spec.min_bytes).unwrap_or(u32::MAX),
            access: ResourceAccess::ReadOnly,
        });
    }
    for spec in ssbo_bindings {
        plan_entries.push(BindingPlanEntry {
            binding: spec.descriptor_binding,
            class: BindingClass::Ssbo,
            stage: spec.stage,
            logical_index: spec.slot,
            range_bytes: u32::try_from(spec.min_bytes).unwrap_or(u32::MAX),
            access: if spec.writable {
                ResourceAccess::ReadWrite
            } else {
                ResourceAccess::ReadOnly
            },
        });
    }
    for spec in tex2d_bindings {
        plan_entries.push(BindingPlanEntry {
            binding: spec.descriptor_binding,
            class: BindingClass::CombinedImageSampler,
            stage: spec.stage,
            logical_index: spec.slot,
            range_bytes: 0,
            access: ResourceAccess::ReadOnly,
        });
    }
    for spec in storage_image_bindings {
        plan_entries.push(BindingPlanEntry {
            binding: spec.descriptor_binding,
            class: BindingClass::StorageImage,
            stage: spec.stage,
            logical_index: spec.slot,
            range_bytes: 0,
            access: if spec.writable {
                ResourceAccess::ReadWrite
            } else {
                ResourceAccess::ReadOnly
            },
        });
    }
    let plan = build_binding_plan(plan_entries).map_err(E::Shader)?;
    let vk_bindings: Vec<vk::DescriptorSetLayoutBinding<'_>> = plan
        .entries
        .iter()
        .map(|entry| {
            let desc_ty = if use_dynamic_ubos && entry.class == BindingClass::Ubo {
                vk::DescriptorType::UNIFORM_BUFFER_DYNAMIC
            } else if entry.class == BindingClass::CombinedImageSampler
                && tex2d_bindings
                    .iter()
                    .any(|s| s.descriptor_binding == entry.binding && s.is_texel_buffer)
            {
                vk::DescriptorType::UNIFORM_TEXEL_BUFFER
            } else {
                vk::DescriptorType::from_raw(entry.class.vk_descriptor_type_raw())
            };
            vk::DescriptorSetLayoutBinding::default()
                .binding(entry.binding)
                .descriptor_type(desc_ty)
                .descriptor_count(1)
                .stage_flags(stage_to_vk_flags(entry.stage))
        })
        .collect();
    let dsl_info = vk::DescriptorSetLayoutCreateInfo::default().bindings(&vk_bindings);
    // SAFETY: `dev` is live and `vk_bindings` lives across `vkCreateDescriptorSetLayout`.
    unsafe { dev.create_descriptor_set_layout(&dsl_info, None) }
        .map_err(|e| vk_err("vkCreateDescriptorSetLayout", e))
}

/// Set 0 layout (resource bindings) and, when a stage reads the bindless heap, the set 1 heap
/// layout. Set 1 needs a set 0 entry in the pipeline layout, so set 0 is then created even empty.
pub(super) fn create_graphics_set_layouts(
    dev: &ash::Device,
    merged: &MergedStageBindings,
    use_dynamic_ubos: bool,
    uses_heap: bool,
) -> Res<(vk::DescriptorSetLayout, vk::DescriptorSetLayout)> {
    let mut set0 = create_set0_descriptor_layout(
        dev,
        &merged.cbuf,
        use_dynamic_ubos,
        &merged.ssbo,
        &merged.tex2d,
        &merged.storage_img,
    )?;
    if !uses_heap {
        return Ok((set0, vk::DescriptorSetLayout::null()));
    }
    if set0 == vk::DescriptorSetLayout::null() {
        let info = vk::DescriptorSetLayoutCreateInfo::default();
        // SAFETY: `dev` is live; an empty layout has no external references.
        set0 = unsafe { dev.create_descriptor_set_layout(&info, None) }
            .map_err(|e| vk_err("vkCreateDescriptorSetLayout", e))?;
    }
    match crate::bindless_heap::create_heap_set_layout(dev) {
        Ok(heap) => Ok((set0, heap)),
        Err(e) => {
            // SAFETY: `set0` was just created and is unreferenced.
            unsafe { dev.destroy_descriptor_set_layout(set0, None) };
            Err(e)
        }
    }
}

pub(super) fn validate_cbuf_upload_range(
    data_len: usize,
    min_bytes: u64,
    max_uniform_buffer_range: u32,
) -> Res<(u64, usize)> {
    if min_bytes > u64::from(max_uniform_buffer_range) {
        return Err(E::RecorderStateViolation(
            "cbuf_exceeds_max_uniform_buffer_range",
        ));
    }
    let data_len_u64 =
        u64::try_from(data_len).map_err(|_| E::RecorderStateViolation("cbuf_size_overflow"))?;
    if data_len_u64 < min_bytes {
        return Err(E::RecorderStateViolation("cbuf_buffer_too_small"));
    }
    let min_usize =
        usize::try_from(min_bytes).map_err(|_| E::RecorderStateViolation("cbuf_size_overflow"))?;
    Ok((min_bytes, min_usize))
}

fn validate_cbufs_small(cbufs: &[(ShaderStage, u32, &[u8])]) -> Res<()> {
    for (i, &(stage, slot, _)) in cbufs.iter().enumerate() {
        if matches!(stage, ShaderStage::Compute) {
            return Err(E::RecorderStateViolation("unsupported_cbuf_stage"));
        }
        let _ = usize::try_from(slot)
            .map_err(|_| E::RecorderStateViolation("unsupported_cbuf_slot"))?;
        if let Some(prev) = cbufs.get(..i) {
            for &(s2, sl2, _) in prev {
                if s2 == stage && sl2 == slot {
                    return Err(E::RecorderStateViolation("duplicate_cbuf_binding"));
                }
            }
        }
    }
    Ok(())
}

#[inline]
fn lookup_cbuf_small<'a>(
    cbufs: &[(ShaderStage, u32, &'a [u8])],
    cbuf_ids: &[u64],
    stage: ShaderStage,
    slot: u32,
) -> Option<(&'a [u8], u64)> {
    if matches!(stage, ShaderStage::Compute) {
        return None;
    }
    for (idx, &(s, sl, bytes)) in cbufs.iter().enumerate() {
        if s == stage && sl == slot {
            return Some((bytes, cbuf_ids.get(idx).copied().unwrap_or(0)));
        }
    }
    None
}

/// Constant buffer bytes and content ids by stage and slot, for the slots a game normally uses.
type CbufTable<'a> = [[Option<(&'a [u8], u64)>; 18]; 7];

fn validate_cbufs_into_stack<'a>(
    cbufs: &[(ShaderStage, u32, &'a [u8])],
    cbuf_ids: &[u64],
) -> Res<CbufTable<'a>> {
    let mut table = [[None; 18]; 7];
    for (idx, &(stage, slot, bytes)) in cbufs.iter().enumerate() {
        let cbuf_id = cbuf_ids.get(idx).copied().unwrap_or(0);
        let stage_idx = match stage {
            ShaderStage::Vertex => 0,
            ShaderStage::TessControl => 1,
            ShaderStage::TessEval => 2,
            ShaderStage::Geometry => 3,
            ShaderStage::Fragment => 4,
            ShaderStage::Task => 5,
            ShaderStage::Mesh => 6,
            ShaderStage::Compute => {
                return Err(E::RecorderStateViolation("unsupported_cbuf_stage"));
            }
        };
        let slot_idx = usize::try_from(slot)
            .map_err(|_| E::RecorderStateViolation("unsupported_cbuf_slot"))?;
        if let Some(entry) = table
            .get_mut(stage_idx)
            .and_then(|slots| slots.get_mut(slot_idx))
        {
            if entry.replace((bytes, cbuf_id)).is_some() {
                return Err(E::RecorderStateViolation("duplicate_cbuf_binding"));
            }
        } else {
            // Rare slot >= 18 fallback: verify uniqueness linearly over `cbufs`.
            let same_binding = cbufs
                .iter()
                .filter(|&&(s2, sl2, _)| s2 == stage && sl2 == slot);
            if same_binding.count() > 1 {
                return Err(E::RecorderStateViolation("duplicate_cbuf_binding"));
            }
        }
    }
    Ok(table)
}

#[inline]
fn lookup_validated_cbuf<'a>(
    table: &CbufTable<'a>,
    cbufs: &[(ShaderStage, u32, &'a [u8])],
    cbuf_ids: &[u64],
    stage: ShaderStage,
    slot: u32,
) -> Option<(&'a [u8], u64)> {
    let stage_idx = match stage {
        ShaderStage::Vertex => 0,
        ShaderStage::TessControl => 1,
        ShaderStage::TessEval => 2,
        ShaderStage::Geometry => 3,
        ShaderStage::Fragment => 4,
        ShaderStage::Task => 5,
        ShaderStage::Mesh => 6,
        ShaderStage::Compute => return None,
    };
    if let Some(entry) = usize::try_from(slot)
        .ok()
        .and_then(|slot_idx| table.get(stage_idx)?.get(slot_idx))
    {
        return *entry;
    }
    cbufs
        .iter()
        .enumerate()
        .find(|&(_, &(s, sl, _))| s == stage && sl == slot)
        .map(|(i, &(_, _, bytes))| (bytes, cbuf_ids.get(i).copied().unwrap_or(0)))
}

#[cfg(test)]
pub(super) fn validate_and_index_cbufs<'a>(
    cbufs: &[(ShaderStage, u32, &'a [u8])],
) -> Res<BTreeMap<(u8, u32), &'a [u8]>> {
    let mut provided = BTreeMap::new();
    for &(stage, slot, bytes) in cbufs {
        if !matches!(
            stage,
            ShaderStage::Vertex
                | ShaderStage::TessControl
                | ShaderStage::TessEval
                | ShaderStage::Geometry
                | ShaderStage::Fragment
        ) {
            return Err(E::RecorderStateViolation("unsupported_cbuf_stage"));
        }
        if provided.insert((stage.as_u8(), slot), bytes).is_some() {
            return Err(E::RecorderStateViolation("duplicate_cbuf_binding"));
        }
    }
    Ok(provided)
}

fn create_graphics_storage_image_and_mem(
    ctx: &VkHeadlessContext,
    input: &Maxwell3dStorageImageInput<'_>,
    vk_format: vk::Format,
    usage: vk::ImageUsageFlags,
) -> Res<(vk::Image, vk::DeviceMemory, vk::ImageViewType)> {
    let (image_type, view_type, flags) = tex_target_to_vk_types(input.target);
    let (h, dev) = dev_handles(ctx)?;
    let img_info = vk::ImageCreateInfo::default()
        .flags(flags)
        .image_type(image_type)
        .format(vk_format)
        .extent(vk::Extent3D {
            width: input.width,
            height: input.height,
            depth: input.depth,
        })
        .mip_levels(1)
        .array_layers(input.array_layers)
        .samples(vk::SampleCountFlags::TYPE_1)
        .tiling(vk::ImageTiling::OPTIMAL)
        .usage(usage)
        .sharing_mode(vk::SharingMode::EXCLUSIVE)
        .initial_layout(Lay::UNDEFINED);
    // SAFETY: `dev` is live and `img_info` uses validated dimensions/format.
    let image =
        unsafe { dev.create_image(&img_info, None) }.map_err(|e| vk_err("vkCreateImage", e))?;
    // SAFETY: `image` belongs to `dev`.
    let reqs = unsafe { dev.get_image_memory_requirements(image) };
    let (memory, _) = match crate::resources::alloc_mem_preferred(
        h,
        dev,
        reqs,
        Mpf::DEVICE_LOCAL,
        Mpf::DEVICE_LOCAL,
        true,
    ) {
        Ok(pair) => pair,
        Err(e) => {
            // SAFETY: Allocation failed; `image` is unreferenced.
            unsafe { dev.destroy_image(image, None) };
            return Err(e);
        }
    };
    // SAFETY: `image` and `memory` belong to `dev` with matching requirements.
    if let Err(e) = unsafe { dev.bind_image_memory(image, memory, 0) } {
        // SAFETY: Bind failed; destroy `image` before freeing `memory`.
        unsafe { dev.destroy_image(image, None) };
        // SAFETY: `image` was just destroyed.
        unsafe { dev.free_memory(memory, None) };
        return Err(vk_err("vkBindImageMemory", e));
    }
    Ok((image, memory, view_type))
}

fn prepare_graphics_storage_images(
    ctx: &VkHeadlessContext,
    dev: &ash::Device,
    specs: &[StorageImageBindingSpec],
    inputs: &[Maxwell3dStorageImageInput<'_>],
    resident_views: &[(ShaderStage, u32, vk::ImageView)],
    host_flags: Mpf,
    transient: &mut DrawTransient,
) -> Res<Vec<(u32, vk::DescriptorImageInfo)>> {
    // TRANSFER_SRC (0x1) | TRANSFER_DST (0x2) | STORAGE (0x8) = 0xB
    const IMG_USAGE: vk::ImageUsageFlags = vk::ImageUsageFlags::from_raw(0x0000_000B);
    // TRANSFER_SRC (0x1) | TRANSFER_DST (0x2) = 0x3
    const STAGING_USAGE: BufUse = BufUse::from_raw(0x0000_0003);
    let mut seen_inputs = std::collections::BTreeSet::new();
    for input in inputs {
        if !seen_inputs.insert((input.stage.as_u8(), input.descriptor_binding)) {
            return Err(E::RecorderStateViolation("duplicate_storage_image_binding"));
        }
    }
    let ext_fmts = ctx.shader_storage_image_extended_formats_enabled();
    let mut out = Vec::with_capacity(specs.len());
    for spec in specs {
        if let Some(&(_, _, res_view)) = resident_views
            .iter()
            .find(|&&(st, bind, _)| st == spec.stage && bind == spec.descriptor_binding)
        {
            let info = vk::DescriptorImageInfo::default()
                .image_view(res_view)
                .image_layout(Lay::GENERAL);
            out.push((spec.descriptor_binding, info));
            continue;
        }
        let input = inputs
            .iter()
            .find(|i| i.stage == spec.stage && i.descriptor_binding == spec.descriptor_binding)
            .ok_or(E::RecorderStateViolation("missing_storage_image_binding"))?;
        if input.width == 0 || input.height == 0 || input.depth == 0 || input.array_layers == 0 {
            return Err(E::RecorderStateViolation("storage_image_zero_extent"));
        }
        let linear_fmt = storage_image_linear_vk_format(input.vk_format);
        let bpp = validate_storage_image_format_compat_with_caps(spec.format, linear_fmt, ext_fmts)
            .map_err(|_| E::UnsupportedPacket("unsupported_graphics_storage_image_format"))?;
        let expected_bytes = usize::try_from(input.width)
            .ok()
            .and_then(|w| w.checked_mul(usize::try_from(input.height).ok()?))
            .and_then(|px| px.checked_mul(usize::try_from(input.depth).ok()?))
            .and_then(|px| px.checked_mul(usize::try_from(input.array_layers).ok()?))
            .and_then(|px| px.checked_mul(usize::try_from(bpp).ok()?))
            .ok_or(E::RecorderStateViolation("storage_image_size_overflow"))?;
        if input.pixels.len() != expected_bytes {
            return Err(E::RecorderStateViolation("storage_image_size_mismatch"));
        }
        let (image, memory, view_type) =
            create_graphics_storage_image_and_mem(ctx, input, linear_fmt, IMG_USAGE)?;
        let view_range = vk::ImageSubresourceRange {
            aspect_mask: vk::ImageAspectFlags::COLOR,
            base_mip_level: 0,
            level_count: 1,
            base_array_layer: 0,
            layer_count: input.array_layers,
        };
        let view_info = vk::ImageViewCreateInfo::default()
            .image(image)
            .view_type(view_type)
            .format(linear_fmt)
            .subresource_range(view_range);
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
        let writable = spec.writable && input.writable;
        let staging_len = u64::try_from(expected_bytes.max(4)).unwrap_or(4);
        let staging = match if writable {
            VkBufferEntry::create_readback(ctx, staging_len, STAGING_USAGE)
        } else {
            VkBufferEntry::create(ctx, staging_len, STAGING_USAGE, host_flags, true)
        } {
            Ok(s) => s,
            Err(e) => {
                // SAFETY: Staging creation failed; roll back `view`, `image`, `memory`.
                unsafe { dev.destroy_image_view(view, None) };
                // SAFETY: `view` is destroyed; `image` is unreferenced.
                unsafe { dev.destroy_image(image, None) };
                // SAFETY: `image` is destroyed; `memory` belongs to `dev`.
                unsafe { dev.free_memory(memory, None) };
                return Err(e);
            }
        };
        let idx = transient.storage_images.len();
        transient
            .storage_images
            .push(TransientGraphicsStorageImage {
                binding: spec.descriptor_binding,
                writable: spec.writable && input.writable,
                width: input.width,
                height: input.height,
                depth: input.depth,
                array_layers: input.array_layers,
                byte_len: expected_bytes,
                image,
                memory,
                view,
                staging,
            });
        if let Some(entry) = transient.storage_images.get(idx) {
            entry.staging.write_host(ctx, input.pixels)?;
            let info = vk::DescriptorImageInfo::default()
                .image_view(entry.view)
                .image_layout(Lay::GENERAL);
            out.push((spec.descriptor_binding, info));
        }
    }
    Ok(out)
}

pub(super) fn record_storage_images_upload(
    dev: &ash::Device,
    cb: vk::CommandBuffer,
    storage_images: &[TransientGraphicsStorageImage],
) {
    // SHADER_READ (0x20) | SHADER_WRITE (0x40) = 0x60
    const SHADER_RW: Acc = Acc::from_raw(0x0000_0060);
    for si in storage_images {
        let layers = si.array_layers.max(1);
        let range = vk::ImageSubresourceRange {
            aspect_mask: vk::ImageAspectFlags::COLOR,
            base_mip_level: 0,
            level_count: 1,
            base_array_layer: 0,
            layer_count: layers,
        };
        let to_dst = [vk::ImageMemoryBarrier::default()
            .src_access_mask(Acc::empty())
            .dst_access_mask(Acc::TRANSFER_WRITE)
            .old_layout(Lay::UNDEFINED)
            .new_layout(Lay::TRANSFER_DST_OPTIMAL)
            .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
            .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
            .image(si.image)
            .subresource_range(range)];
        // SAFETY: `cb` is outside a render pass; transitions storage image layers to `TRANSFER_DST_OPTIMAL`.
        unsafe {
            dev.cmd_pipeline_barrier(
                cb,
                Stg::TOP_OF_PIPE,
                Stg::TRANSFER,
                vk::DependencyFlags::empty(),
                &[],
                &[],
                &to_dst,
            );
        }
        let copy = [vk::BufferImageCopy::default()
            .image_subresource(vk::ImageSubresourceLayers {
                aspect_mask: vk::ImageAspectFlags::COLOR,
                mip_level: 0,
                base_array_layer: 0,
                layer_count: layers,
            })
            .image_extent(vk::Extent3D {
                width: si.width,
                height: si.height,
                depth: si.depth.max(1),
            })];
        // SAFETY: `si.image` is in `TRANSFER_DST_OPTIMAL` and `si.staging` holds `si.byte_len`.
        unsafe {
            dev.cmd_copy_buffer_to_image(
                cb,
                si.staging.buffer,
                si.image,
                Lay::TRANSFER_DST_OPTIMAL,
                &copy,
            );
        }
        let bar = [vk::ImageMemoryBarrier::default()
            .src_access_mask(Acc::TRANSFER_WRITE)
            .dst_access_mask(SHADER_RW)
            .old_layout(Lay::TRANSFER_DST_OPTIMAL)
            .new_layout(Lay::GENERAL)
            .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
            .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
            .image(si.image)
            .subresource_range(range)];
        // SAFETY: `cb` is outside a render pass; transitions storage image to `GENERAL`.
        unsafe {
            dev.cmd_pipeline_barrier(
                cb,
                Stg::TRANSFER,
                Stg::ALL_GRAPHICS,
                vk::DependencyFlags::empty(),
                &[],
                &[],
                &bar,
            );
        }
    }
}

pub(super) fn record_storage_images_readback(
    dev: &ash::Device,
    cb: vk::CommandBuffer,
    storage_images: &[TransientGraphicsStorageImage],
) {
    for si in storage_images {
        if !si.writable {
            continue;
        }
        let layers = si.array_layers.max(1);
        let range = vk::ImageSubresourceRange {
            aspect_mask: vk::ImageAspectFlags::COLOR,
            base_mip_level: 0,
            level_count: 1,
            base_array_layer: 0,
            layer_count: layers,
        };
        let to_src = [vk::ImageMemoryBarrier::default()
            .src_access_mask(Acc::SHADER_WRITE)
            .dst_access_mask(Acc::TRANSFER_READ)
            .old_layout(Lay::GENERAL)
            .new_layout(Lay::TRANSFER_SRC_OPTIMAL)
            .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
            .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
            .image(si.image)
            .subresource_range(range)];
        // SAFETY: `cb` is outside a render pass; makes graphics shader image writes visible to transfer.
        unsafe {
            dev.cmd_pipeline_barrier(
                cb,
                Stg::ALL_GRAPHICS,
                Stg::TRANSFER,
                vk::DependencyFlags::empty(),
                &[],
                &[],
                &to_src,
            );
        }
        let copy = [vk::BufferImageCopy::default()
            .image_subresource(vk::ImageSubresourceLayers {
                aspect_mask: vk::ImageAspectFlags::COLOR,
                mip_level: 0,
                base_array_layer: 0,
                layer_count: layers,
            })
            .image_extent(vk::Extent3D {
                width: si.width,
                height: si.height,
                depth: si.depth.max(1),
            })];
        // SAFETY: `si.image` is in `TRANSFER_SRC_OPTIMAL` and `si.staging` covers `si.byte_len`.
        unsafe {
            dev.cmd_copy_image_to_buffer(
                cb,
                si.image,
                Lay::TRANSFER_SRC_OPTIMAL,
                si.staging.buffer,
                &copy,
            );
        }
        let post_bar = [host_readback_buffer_barrier(
            si.staging.buffer,
            u64::try_from(si.byte_len).unwrap_or(u64::MAX),
        )];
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

pub(crate) fn validate_shared_ssbo_group_bounds(
    group_len: u64,
    members: &[(ShaderStage, u32, u64, u64)],
    min_ssbo_offset_align: u64,
) -> Res<()> {
    if group_len == 0 {
        return Err(E::RecorderStateViolation("shared_ssbo_group_empty"));
    }
    if members.is_empty() {
        return Err(E::RecorderStateViolation("shared_ssbo_group_no_members"));
    }
    if group_len > MAX_SSBO_BIND_RANGE {
        return Err(E::RecorderStateViolation("ssbo_range_overflow"));
    }
    let align = min_ssbo_offset_align.max(1);
    for &(_, _, offset, range) in members {
        if !offset.is_multiple_of(align) {
            return Err(E::RecorderStateViolation("shared_ssbo_offset_unaligned"));
        }
        let end = offset
            .checked_add(range)
            .ok_or(E::RecorderStateViolation("ssbo_range_overflow"))?;
        if range == 0 || end > group_len {
            return Err(E::RecorderStateViolation("shared_ssbo_member_oob"));
        }
    }
    Ok(())
}

#[expect(
    clippy::too_many_arguments,
    reason = "each argument is a separate pool or cache of the session"
)]
fn prepare_ssbo_descriptors_into(
    ctx: &VkHeadlessContext,
    specs: &[SsboBindingSpec],
    ssbos: &[(ShaderStage, u32, &[u8])],
    shared_ssbos: &[Maxwell3dSharedSsboGroup<'_>],
    min_ssbo_offset_align: u64,
    host_flags: Mpf,
    ring: &mut VkUploadStreamRing,
    transient: &mut DrawTransient,
    resident_ssbos: &mut ResidentSsboBuffers,
    stack: &mut [(u32, vk::DescriptorBufferInfo); 16],
    heap: &mut Vec<(u32, vk::DescriptorBufferInfo)>,
) -> Res<usize> {
    let mut shared_member_map: BTreeMap<(u8, u32), vk::DescriptorBufferInfo> = BTreeMap::new();
    for group in shared_ssbos {
        let group_len = u64::try_from(group.bytes.len())
            .map_err(|_| E::RecorderStateViolation("ssbo_range_overflow"))?;
        validate_shared_ssbo_group_bounds(group_len, group.members, min_ssbo_offset_align)?;
        let (vk_buf, base_offset) = if group.writable {
            let sb = VkBufferEntry::create_readback(ctx, group_len, BufUse::STORAGE_BUFFER)?;
            if let Err(e) = sb.write_host(ctx, group.bytes) {
                sb.destroy(ctx);
                return Err(e);
            }
            let vk_buf = sb.buffer;
            transient.ssbos.push((
                group.readback_binding,
                group.writable,
                group.bytes.len(),
                sb,
            ));
            (vk_buf, 0)
        } else {
            alloc_transient_buffer(
                ctx,
                ring,
                group.bytes,
                min_ssbo_offset_align,
                BufUse::STORAGE_BUFFER,
                host_flags,
                transient,
            )?
        };
        for &(stage, binding, offset, range) in group.members {
            let info = vk::DescriptorBufferInfo::default()
                .buffer(vk_buf)
                .offset(base_offset.saturating_add(offset))
                .range(range);
            if shared_member_map
                .insert((stage.as_u8(), binding), info)
                .is_some()
            {
                return Err(E::RecorderStateViolation("duplicate_shared_ssbo_member"));
            }
        }
    }

    let use_heap = specs.len() > stack.len();
    if use_heap {
        heap.reserve(specs.len());
    }
    let mut count = 0usize;
    macro_rules! push_ssbo {
        ($item:expr) => {
            if use_heap {
                heap.push($item);
            } else if let Some(slot) = stack.get_mut(count) {
                *slot = $item;
            }
            count = count.saturating_add(1);
        };
    }
    for spec in specs {
        if let Some(&info) = shared_member_map.get(&(spec.stage.as_u8(), spec.descriptor_binding)) {
            push_ssbo!((spec.descriptor_binding, info));
            continue;
        }
        if !spec.writable
            && let Some((buffer, offset_u64, len_u64)) = resident_ssbos.resident_for_binding(
                ctx,
                spec.stage,
                spec.descriptor_binding,
                host_flags,
            )?
        {
            let info = vk::DescriptorBufferInfo::default()
                .buffer(buffer)
                .offset(offset_u64)
                .range(len_u64);
            push_ssbo!((spec.descriptor_binding, info));
            continue;
        }
        let (data, len_u64) =
            validate_ssbo_upload_slice(ssbos, spec.stage, spec.descriptor_binding)?;
        if !spec.writable {
            if let Some(buffer) = resident_ssbos.buffer_for(ctx, data, host_flags, transient)? {
                let info = vk::DescriptorBufferInfo::default()
                    .buffer(buffer)
                    .offset(0)
                    .range(len_u64);
                push_ssbo!((spec.descriptor_binding, info));
                continue;
            }
            let (buf, offset) = alloc_transient_buffer(
                ctx,
                ring,
                data,
                min_ssbo_offset_align,
                BufUse::STORAGE_BUFFER,
                host_flags,
                transient,
            )?;
            let info = vk::DescriptorBufferInfo::default()
                .buffer(buf)
                .offset(offset)
                .range(len_u64);
            push_ssbo!((spec.descriptor_binding, info));
            continue;
        }
        let sb = VkBufferEntry::create_readback(ctx, len_u64, BufUse::STORAGE_BUFFER)?;
        if let Err(e) = sb.write_host(ctx, data) {
            sb.destroy(ctx);
            return Err(e);
        }
        let info = vk::DescriptorBufferInfo::default()
            .buffer(sb.buffer)
            .offset(0)
            .range(len_u64);
        transient
            .ssbos
            .push((spec.descriptor_binding, spec.writable, data.len(), sb));
        push_ssbo!((spec.descriptor_binding, info));
    }
    // The addresses name this draw's request only; a later allocation may reuse them.
    resident_ssbos.draw_contents.clear();
    resident_ssbos.draw_resident_bindings.clear();
    Ok(count)
}

const UPLOAD_RING_BYTES: u64 = 128 * 1024 * 1024;
pub(super) const UBO_RING_ALIGN: u64 = 256;
pub(super) const VERTEX_INDEX_RING_ALIGN: u64 = 16;

pub(super) fn ensure_upload_ring<'a>(
    ring_slot: &'a mut Option<VkUploadStreamRing>,
    ctx: &VkHeadlessContext,
) -> Res<&'a mut VkUploadStreamRing> {
    if ring_slot.is_none() {
        *ring_slot = Some(VkUploadStreamRing::new(ctx, UPLOAD_RING_BYTES)?);
    }
    ring_slot
        .as_mut()
        .ok_or(E::RecorderStateViolation("upload_ring_missing"))
}

pub(super) fn alloc_transient_buffer(
    ctx: &VkHeadlessContext,
    ring: &mut VkUploadStreamRing,
    bytes: &[u8],
    align: u64,
    fallback_usage: BufUse,
    host_flags: Mpf,
    transient: &mut DrawTransient,
) -> Res<(vk::Buffer, u64)> {
    if let Some((buf, offset)) = ring.try_alloc(bytes, align, 1, 0) {
        return Ok((buf, offset));
    }
    let len_u64 = u64::try_from(bytes.len())
        .map_err(|_| E::RecorderStateViolation("transient_buffer_size_overflow"))?;
    let entry = VkBufferEntry::create(ctx, len_u64, fallback_usage, host_flags, false)?;
    if let Err(e) = entry.write_host(ctx, bytes) {
        entry.destroy(ctx);
        return Err(e);
    }
    let buf = entry.buffer;
    transient.owned_buffers.push(entry);
    Ok((buf, 0))
}

pub(super) fn create_reusable_descriptor_pool(dev: &ash::Device) -> Res<vk::DescriptorPool> {
    let pool_sizes = [
        vk::DescriptorPoolSize::default()
            .ty(vk::DescriptorType::UNIFORM_BUFFER)
            .descriptor_count(32_768),
        vk::DescriptorPoolSize::default()
            .ty(vk::DescriptorType::UNIFORM_BUFFER_DYNAMIC)
            .descriptor_count(32_768),
        vk::DescriptorPoolSize::default()
            .ty(vk::DescriptorType::STORAGE_BUFFER)
            .descriptor_count(16_384),
        vk::DescriptorPoolSize::default()
            .ty(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
            .descriptor_count(32_768),
        vk::DescriptorPoolSize::default()
            .ty(vk::DescriptorType::STORAGE_IMAGE)
            .descriptor_count(4096),
        vk::DescriptorPoolSize::default()
            .ty(vk::DescriptorType::STORAGE_TEXEL_BUFFER)
            .descriptor_count(4096),
        vk::DescriptorPoolSize::default()
            .ty(vk::DescriptorType::UNIFORM_TEXEL_BUFFER)
            .descriptor_count(4096),
    ];
    let pool_info = vk::DescriptorPoolCreateInfo::default()
        .max_sets(8192)
        .pool_sizes(&pool_sizes);
    // SAFETY: `dev` is live and `pool_sizes` lives across `vkCreateDescriptorPool`.
    unsafe { dev.create_descriptor_pool(&pool_info, None) }
        .map_err(|e| vk_err("vkCreateDescriptorPool", e))
}

pub(super) const MAX_DYNAMIC_UBOS: usize = 16;
/// Marks content ids handed out to textures without a guest key.
pub(super) const UNKEYED_ID_BIT: u64 = 1_u64 << 63;
pub(super) const MAX_POOLED_BUFFERS: usize = 8;
pub(super) const MAX_POOLED_IMAGES: usize = 16;

#[derive(Clone, Copy, Eq)]
pub(super) struct PreparedSet0 {
    pub(super) set: vk::DescriptorSet,
    dyn_offset_count: u8,
    dyn_offsets: [u32; MAX_DYNAMIC_UBOS],
}

impl PartialEq for PreparedSet0 {
    #[inline]
    fn eq(&self, other: &Self) -> bool {
        let n = usize::from(self.dyn_offset_count);
        self.set == other.set
            && self.dyn_offset_count == other.dyn_offset_count
            && self.dyn_offsets.get(..n) == other.dyn_offsets.get(..n)
    }
}

impl PreparedSet0 {
    #[inline]
    pub(super) fn dynamic_offsets(&self) -> &[u32] {
        let n = usize::from(self.dyn_offset_count);
        self.dyn_offsets.get(..n).unwrap_or(&self.dyn_offsets)
    }
}

fn push_dynamic_offset(
    offsets: &mut [u32; MAX_DYNAMIC_UBOS],
    count: &mut u8,
    offset: u64,
) -> Res<()> {
    let slot = offsets
        .get_mut(usize::from(*count))
        .ok_or(E::RecorderStateViolation("dynamic_ubo_count_overflow"))?;
    *slot = u32::try_from(offset)
        .map_err(|_| E::RecorderStateViolation("dynamic_ubo_offset_overflow"))?;
    *count = count.saturating_add(1);
    Ok(())
}

type BufferKey = (u32, u64, u64, u64);
type ImageKey = (u32, u64, u64, i32);

fn buffer_key(&(binding, info): &(u32, vk::DescriptorBufferInfo)) -> BufferKey {
    (
        binding,
        vk::Handle::as_raw(info.buffer),
        info.offset,
        info.range,
    )
}

fn image_key(&(binding, info): &(u32, vk::DescriptorImageInfo)) -> ImageKey {
    (
        binding,
        vk::Handle::as_raw(info.image_view),
        vk::Handle::as_raw(info.sampler),
        info.image_layout.as_raw(),
    )
}

#[derive(Clone, Copy, Eq)]
pub(super) struct DescSetCacheKey {
    pipe_layout_raw: u64,
    buf_len: u8,
    img_len: u8,
    buf_slots: [BufferKey; 16],
    img_slots: [ImageKey; 16],
}

impl PartialEq for DescSetCacheKey {
    #[inline]
    fn eq(&self, other: &Self) -> bool {
        self.pipe_layout_raw == other.pipe_layout_raw
            && self.bufs() == other.bufs()
            && self.imgs() == other.imgs()
    }
}

impl std::hash::Hash for DescSetCacheKey {
    #[inline]
    fn hash<H: std::hash::Hasher>(&self, state: &mut H) {
        self.pipe_layout_raw.hash(state);
        self.bufs().hash(state);
        self.imgs().hash(state);
    }
}

impl DescSetCacheKey {
    #[inline]
    fn bufs(&self) -> &[BufferKey] {
        let len = usize::from(self.buf_len);
        self.buf_slots.get(..len).unwrap_or(&self.buf_slots)
    }

    #[inline]
    fn imgs(&self) -> &[ImageKey] {
        let len = usize::from(self.img_len);
        self.img_slots.get(..len).unwrap_or(&self.img_slots)
    }

    #[inline]
    fn matches_infos(
        &self,
        pipe_layout: vk::PipelineLayout,
        buffer_infos: &[(u32, vk::DescriptorBufferInfo)],
        ssbo_infos: &[(u32, vk::DescriptorBufferInfo)],
        image_infos: &[(u32, vk::DescriptorImageInfo)],
        storage_img_infos: &[(u32, vk::DescriptorImageInfo)],
    ) -> bool {
        self.pipe_layout_raw == vk::Handle::as_raw(pipe_layout)
            && self
                .bufs()
                .iter()
                .copied()
                .eq(buffer_infos.iter().chain(ssbo_infos).map(buffer_key))
            && self
                .imgs()
                .iter()
                .copied()
                .eq(image_infos.iter().chain(storage_img_infos).map(image_key))
    }

    fn from_infos(
        pipe_layout: vk::PipelineLayout,
        buffer_infos: &[(u32, vk::DescriptorBufferInfo)],
        ssbo_infos: &[(u32, vk::DescriptorBufferInfo)],
        image_infos: &[(u32, vk::DescriptorImageInfo)],
        storage_img_infos: &[(u32, vk::DescriptorImageInfo)],
    ) -> Option<Self> {
        let total_bufs = buffer_infos.len().saturating_add(ssbo_infos.len());
        let total_imgs = image_infos.len().saturating_add(storage_img_infos.len());
        if total_bufs > 16 || total_imgs > 16 {
            return None;
        }
        let mut buf_slots = [(0u32, 0u64, 0u64, 0u64); 16];
        for (slot, info) in buf_slots
            .iter_mut()
            .zip(buffer_infos.iter().chain(ssbo_infos))
        {
            *slot = buffer_key(info);
        }
        let mut img_slots = [(0u32, 0u64, 0u64, 0i32); 16];
        for (slot, info) in img_slots
            .iter_mut()
            .zip(image_infos.iter().chain(storage_img_infos))
        {
            *slot = image_key(info);
        }
        Some(Self {
            pipe_layout_raw: vk::Handle::as_raw(pipe_layout),
            buf_len: u8::try_from(total_bufs).ok()?,
            img_len: u8::try_from(total_imgs).ok()?,
            buf_slots,
            img_slots,
        })
    }
}

#[expect(
    clippy::too_many_arguments,
    reason = "internal descriptor-set preparation helper receives UBO, SSBO, shared-SSBO, texture, and storage image inputs"
)]
#[expect(
    clippy::too_many_lines,
    reason = "prepares each binding kind of descriptor set 0 in binding order"
)]
pub(super) fn prepare_descriptors(
    ctx: &VkHeadlessContext,
    dev: &ash::Device,
    pipe: &Maxwell3dVkPipeline,
    cbufs: &[(ShaderStage, u32, &[u8])],
    cbuf_ids: &[u64],
    ssbos: &[(ShaderStage, u32, &[u8])],
    shared_ssbos: &[Maxwell3dSharedSsboGroup<'_>],
    storage_images: &[Maxwell3dStorageImageInput<'_>],
    resident_storage_views: &[(ShaderStage, u32, vk::ImageView)],
    bound_textures: &FxHashMap<(u8, u32), BoundTextureSlot>,
    max_uniform_buffer_range: u32,
    ubo_offset_align: u64,
    min_ssbo_offset_align: u64,
    ring: &mut VkUploadStreamRing,
    reusable_pool: vk::DescriptorPool,
    transient: &mut DrawTransient,
    resident_ssbos: &mut ResidentSsboBuffers,
    mut uniform_keep_cache: Option<&mut UniformKeepCache>,
    desc_set_cache: Option<&mut FxHashMap<DescSetCacheKey, vk::DescriptorSet>>,
    mut last_desc_set: Option<&mut Option<(DescSetCacheKey, vk::DescriptorSet)>>,
    perf: Option<&Vk3dPerfAtomics>,
    mut ubo_gpu_copies: Option<&mut Vec<(vk::Buffer, u64, vk::Buffer, u64)>>,
) -> Res<Option<PreparedSet0>> {
    let timing_on = perf.is_some_and(Vk3dPerfAtomics::timing_enabled);
    let t_cb = timing_on.then(Instant::now);
    let provided_large = if cbufs.len() <= 8 {
        validate_cbufs_small(cbufs)?;
        None
    } else {
        Some(validate_cbufs_into_stack(cbufs, cbuf_ids)?)
    };
    if pipe.cbuf_bindings.is_empty()
        && pipe.ssbo_bindings.is_empty()
        && pipe.tex2d_bindings.is_empty()
        && pipe.storage_image_bindings.is_empty()
    {
        return Ok(None);
    }
    let host_flags = Mpf::HOST_VISIBLE.bitor(Mpf::HOST_COHERENT);
    let use_dynamic_ubos = pipe.use_dynamic_ubos;
    let mut dyn_offsets = [0u32; MAX_DYNAMIC_UBOS];
    let mut dyn_offset_count = 0u8;

    let mut alloc_or_keep_cbuf = |data: &[u8],
                                  cbuf_id: u64,
                                  upload_u64: u64,
                                  upload_usize: usize,
                                  transient: &mut DrawTransient|
     -> Res<(vk::Buffer, u64)> {
        if cbuf_id != 0
            && let Some(cache) = uniform_keep_cache.as_deref()
            && let Some(&cached) = cache.get(&(cbuf_id, upload_u64))
        {
            return Ok(cached);
        }
        let upload_slice = data
            .get(..upload_usize)
            .ok_or(E::RecorderStateViolation("cbuf_buffer_too_small"))?;
        let pair = alloc_transient_buffer(
            ctx,
            ring,
            upload_slice,
            ubo_offset_align,
            BufUse::UNIFORM_BUFFER,
            host_flags,
            transient,
        )?;
        if cbuf_id != 0
            && let Some(cache) = uniform_keep_cache.as_deref_mut()
            && cache.len() < 2048
        {
            cache.insert((cbuf_id, upload_u64), pair);
        }
        Ok(pair)
    };
    let mut resolve_cbuf_desc = |spec: &CbufBindingSpec,
                                 transient: &mut DrawTransient,
                                 resident_ssbos: &mut ResidentSsboBuffers,
                                 ubo_gpu_copies: &mut Option<
        &mut Vec<(vk::Buffer, u64, vk::Buffer, u64)>,
    >|
     -> Res<(vk::Buffer, u64, u64)> {
        if let Some((cid, buf_offset, len)) =
            resident_ssbos.resident_ubo_binding(spec.stage, spec.slot)
        {
            let (upload_u64, _) =
                validate_cbuf_upload_range(len, spec.min_bytes, max_uniform_buffer_range)?;
            let req_end = buf_offset
                .checked_add(upload_u64)
                .ok_or(E::RecorderStateViolation("ubo_range_overflow"))?;
            let src_buf = resident_ssbos
                .buffer_by_content_id(ctx, cid, req_end, host_flags)?
                .ok_or(E::RecorderStateViolation("missing_resident_3d_ubo"))?;
            let direct_ok = buf_offset.is_multiple_of(ubo_offset_align)
                && (!use_dynamic_ubos || u32::try_from(buf_offset).is_ok());
            if direct_ok {
                return Ok((src_buf, buf_offset, upload_u64));
            }
            if let Some(copies) = ubo_gpu_copies.as_deref_mut() {
                let dst = VkBufferEntry::create(
                    ctx,
                    upload_u64.max(16),
                    BufUse::UNIFORM_BUFFER.bitor(BufUse::TRANSFER_DST),
                    Mpf::DEVICE_LOCAL,
                    true,
                )?;
                let dst_buf = dst.buffer;
                transient.owned_buffers.push(dst);
                copies.push((src_buf, buf_offset, dst_buf, upload_u64));
                return Ok((dst_buf, 0, upload_u64));
            }
        }
        let (data, cbuf_id) = match provided_large.as_ref() {
            Some(table) => lookup_validated_cbuf(table, cbufs, cbuf_ids, spec.stage, spec.slot),
            None => lookup_cbuf_small(cbufs, cbuf_ids, spec.stage, spec.slot),
        }
        .ok_or(E::RecorderStateViolation("missing_cbuf_binding"))?;
        let (upload_u64, upload_usize) =
            validate_cbuf_upload_range(data.len(), spec.min_bytes, max_uniform_buffer_range)?;
        let (buf, offset) = alloc_or_keep_cbuf(data, cbuf_id, upload_u64, upload_usize, transient)?;
        Ok((buf, offset, upload_u64))
    };
    let mut buf_stack = [(0u32, vk::DescriptorBufferInfo::default()); 8];
    let mut buf_heap: Vec<(u32, vk::DescriptorBufferInfo)>;
    let buffer_infos: &[(u32, vk::DescriptorBufferInfo)] = if pipe.cbuf_bindings.len() <= 8 {
        for (slot, spec) in buf_stack.iter_mut().zip(&pipe.cbuf_bindings) {
            let (buf, offset, upload_u64) =
                resolve_cbuf_desc(spec, transient, resident_ssbos, &mut ubo_gpu_copies)?;
            let desc_offset = if use_dynamic_ubos {
                push_dynamic_offset(&mut dyn_offsets, &mut dyn_offset_count, offset)?;
                0
            } else {
                offset
            };
            let info = vk::DescriptorBufferInfo::default()
                .buffer(buf)
                .offset(desc_offset)
                .range(upload_u64);
            *slot = (spec.descriptor_binding, info);
        }
        buf_stack
            .get(..pipe.cbuf_bindings.len())
            .unwrap_or(&buf_stack)
    } else {
        buf_heap = Vec::with_capacity(pipe.cbuf_bindings.len());
        for spec in &pipe.cbuf_bindings {
            let (buf, offset, upload_u64) =
                resolve_cbuf_desc(spec, transient, resident_ssbos, &mut ubo_gpu_copies)?;
            let desc_offset = if use_dynamic_ubos {
                push_dynamic_offset(&mut dyn_offsets, &mut dyn_offset_count, offset)?;
                0
            } else {
                offset
            };
            let info = vk::DescriptorBufferInfo::default()
                .buffer(buf)
                .offset(desc_offset)
                .range(upload_u64);
            buf_heap.push((spec.descriptor_binding, info));
        }
        &buf_heap
    };
    if let (Some(p), Some(t)) = (perf, t_cb) {
        Vk3dPerfAtomics::add_ns(&p.wk_cb_ns, t);
    }

    let mut ssbo_stack = [(0u32, vk::DescriptorBufferInfo::default()); 16];
    let mut ssbo_heap: Vec<(u32, vk::DescriptorBufferInfo)> = Vec::new();
    let ssbo_infos: &[(u32, vk::DescriptorBufferInfo)] =
        if pipe.ssbo_bindings.is_empty() && shared_ssbos.is_empty() {
            if !resident_ssbos.draw_contents.is_empty() {
                resident_ssbos.draw_contents.clear();
            }
            if !resident_ssbos.draw_resident_bindings.is_empty() {
                resident_ssbos.draw_resident_bindings.clear();
            }
            &[]
        } else {
            let t_ssbo = timing_on.then(Instant::now);
            let n = prepare_ssbo_descriptors_into(
                ctx,
                &pipe.ssbo_bindings,
                ssbos,
                shared_ssbos,
                min_ssbo_offset_align,
                host_flags,
                ring,
                transient,
                resident_ssbos,
                &mut ssbo_stack,
                &mut ssbo_heap,
            )?;
            if let (Some(p), Some(t)) = (perf, t_ssbo) {
                Vk3dPerfAtomics::add_ns(&p.wk_ssbo_ns, t);
            }
            if pipe.ssbo_bindings.len() > ssbo_stack.len() {
                &ssbo_heap
            } else {
                ssbo_stack.get(..n).unwrap_or(&ssbo_stack)
            }
        };

    let mut img_stack = [(0u32, vk::DescriptorImageInfo::default()); 8];
    let mut img_heap: Vec<(u32, vk::DescriptorImageInfo)>;
    let mut texel_buf_infos: Vec<(u32, vk::BufferView)> = Vec::new();
    let image_infos: &[(u32, vk::DescriptorImageInfo)] = if pipe.tex2d_bindings.len() <= 8 {
        let mut n = 0usize;
        for spec in &pipe.tex2d_bindings {
            let tex = bound_textures
                .get(&(spec.stage.as_u8(), spec.slot))
                .ok_or(E::RecorderStateViolation("missing_texture_2d_binding"))?;
            if spec.is_texel_buffer {
                if tex.buffer_view == vk::BufferView::null() {
                    return Err(E::RecorderStateViolation("missing_texel_buffer_view"));
                }
                texel_buf_infos.push((spec.descriptor_binding, tex.buffer_view));
            } else {
                let info = vk::DescriptorImageInfo::default()
                    .sampler(tex.sampler)
                    .image_view(tex.view)
                    .image_layout(tex.layout);
                if let Some(slot) = img_stack.get_mut(n) {
                    *slot = (spec.descriptor_binding, info);
                    n = n.saturating_add(1);
                }
            }
        }
        img_stack.get(..n).unwrap_or(&img_stack)
    } else {
        img_heap = Vec::with_capacity(pipe.tex2d_bindings.len());
        for spec in &pipe.tex2d_bindings {
            let tex = bound_textures
                .get(&(spec.stage.as_u8(), spec.slot))
                .ok_or(E::RecorderStateViolation("missing_texture_2d_binding"))?;
            if spec.is_texel_buffer {
                if tex.buffer_view == vk::BufferView::null() {
                    return Err(E::RecorderStateViolation("missing_texel_buffer_view"));
                }
                texel_buf_infos.push((spec.descriptor_binding, tex.buffer_view));
            } else {
                let info = vk::DescriptorImageInfo::default()
                    .sampler(tex.sampler)
                    .image_view(tex.view)
                    .image_layout(tex.layout);
                img_heap.push((spec.descriptor_binding, info));
            }
        }
        &img_heap
    };
    let storage_img_infos = if pipe.storage_image_bindings.is_empty() && storage_images.is_empty() {
        Vec::new()
    } else {
        let t_simg = timing_on.then(Instant::now);
        let infos = prepare_graphics_storage_images(
            ctx,
            dev,
            &pipe.storage_image_bindings,
            storage_images,
            resident_storage_views,
            host_flags,
            transient,
        )?;
        if let (Some(p), Some(t)) = (perf, t_simg) {
            Vk3dPerfAtomics::add_ns(&p.wk_simg_ns, t);
        }
        infos
    };
    let t_dset = timing_on.then(Instant::now);
    let cacheable_set = reusable_pool != vk::DescriptorPool::null() && texel_buf_infos.is_empty();
    if cacheable_set
        && let Some(Some((last_key, last_set))) = last_desc_set.as_deref()
        && last_key.matches_infos(
            pipe.pipeline_layout,
            buffer_infos,
            ssbo_infos,
            image_infos,
            &storage_img_infos,
        )
    {
        if let (Some(p), Some(t)) = (perf, t_dset) {
            Vk3dPerfAtomics::add_ns(&p.wk_dset_ns, t);
        }
        return Ok(Some(PreparedSet0 {
            set: *last_set,
            dyn_offset_count,
            dyn_offsets,
        }));
    }
    let cache_key = if cacheable_set && desc_set_cache.is_some() {
        DescSetCacheKey::from_infos(
            pipe.pipeline_layout,
            buffer_infos,
            ssbo_infos,
            image_infos,
            &storage_img_infos,
        )
    } else {
        None
    };
    if let (Some(key), Some(cache)) = (cache_key, desc_set_cache.as_deref())
        && let Some(&cached_set) = cache.get(&key)
    {
        if let Some(last) = last_desc_set.as_deref_mut() {
            *last = Some((key, cached_set));
        }
        if let (Some(p), Some(t)) = (perf, t_dset) {
            Vk3dPerfAtomics::add_ns(&p.wk_dset_ns, t);
        }
        return Ok(Some(PreparedSet0 {
            set: cached_set,
            dyn_offset_count,
            dyn_offsets,
        }));
    }
    let res = allocate_and_write_set0_descriptor_set(
        dev,
        pipe,
        buffer_infos,
        ssbo_infos,
        image_infos,
        &texel_buf_infos,
        &storage_img_infos,
        reusable_pool,
        transient,
    );
    if let (Ok(set), Some(key), Some(cache)) = (&res, cache_key, desc_set_cache)
        && transient.desc_pool == vk::DescriptorPool::null()
    {
        cache.insert(key, *set);
        if let Some(last) = last_desc_set {
            *last = Some((key, *set));
        }
    }
    let res = res.map(|set| {
        Some(PreparedSet0 {
            set,
            dyn_offset_count,
            dyn_offsets,
        })
    });
    if let (Some(p), Some(t)) = (perf, t_dset) {
        Vk3dPerfAtomics::add_ns(&p.wk_dset_ns, t);
    }
    res
}

#[expect(
    clippy::too_many_arguments,
    reason = "internal descriptor-set helper accepts reusable pool alongside per-draw fallback pool"
)]
#[expect(
    clippy::too_many_lines,
    reason = "writes one descriptor per binding kind of the set"
)]
fn allocate_and_write_set0_descriptor_set(
    dev: &ash::Device,
    pipe: &Maxwell3dVkPipeline,
    buffer_infos: &[(u32, vk::DescriptorBufferInfo)],
    ssbo_infos: &[(u32, vk::DescriptorBufferInfo)],
    image_infos: &[(u32, vk::DescriptorImageInfo)],
    texel_buf_infos: &[(u32, vk::BufferView)],
    storage_img_infos: &[(u32, vk::DescriptorImageInfo)],
    reusable_pool: vk::DescriptorPool,
    transient: &mut DrawTransient,
) -> Res<vk::DescriptorSet> {
    let set_layouts = [pipe.descriptor_set_layout];
    let reusable_set = if reusable_pool == vk::DescriptorPool::null() {
        None
    } else {
        let alloc_info = vk::DescriptorSetAllocateInfo::default()
            .descriptor_pool(reusable_pool)
            .set_layouts(&set_layouts);
        let mut set = vk::DescriptorSet::null();
        // SAFETY: `dev`, `reusable_pool`, and `pipe.descriptor_set_layout` are valid handles and
        // `alloc_info.descriptor_set_count == 1`, so writing one handle into `set` is sound.
        let alloc_res = unsafe {
            (dev.fp_v1_0().allocate_descriptor_sets)(
                dev.handle(),
                &raw const alloc_info,
                &raw mut set,
            )
        };
        (alloc_res == vk::Result::SUCCESS).then_some(set)
    };

    let ubo_desc_type = if pipe.use_dynamic_ubos {
        vk::DescriptorType::UNIFORM_BUFFER_DYNAMIC
    } else {
        vk::DescriptorType::UNIFORM_BUFFER
    };
    let desc_set = if let Some(set) = reusable_set {
        set
    } else {
        let mut pool_sizes = Vec::with_capacity(5);
        let texel_buf_count = pipe
            .tex2d_bindings
            .iter()
            .filter(|s| s.is_texel_buffer)
            .count();
        let sampled_img_count = pipe.tex2d_bindings.len().saturating_sub(texel_buf_count);
        for (count, ty, err_tag) in [
            (
                pipe.cbuf_bindings.len(),
                ubo_desc_type,
                "cbuf_count_overflow",
            ),
            (
                pipe.ssbo_bindings.len(),
                vk::DescriptorType::STORAGE_BUFFER,
                "ssbo_count_overflow",
            ),
            (
                sampled_img_count,
                vk::DescriptorType::COMBINED_IMAGE_SAMPLER,
                "texture_2d_count_overflow",
            ),
            (
                texel_buf_count,
                vk::DescriptorType::UNIFORM_TEXEL_BUFFER,
                "texture_2d_count_overflow",
            ),
            (
                pipe.storage_image_bindings.len(),
                vk::DescriptorType::STORAGE_IMAGE,
                "storage_image_count_overflow",
            ),
        ] {
            if count > 0 {
                let n = u32::try_from(count).map_err(|_| E::RecorderStateViolation(err_tag))?;
                pool_sizes.push(vk::DescriptorPoolSize::default().ty(ty).descriptor_count(n));
            }
        }
        let pool_info = vk::DescriptorPoolCreateInfo::default()
            .max_sets(1)
            .pool_sizes(&pool_sizes);
        // SAFETY: `dev` is live and `pool_sizes` lives across `vkCreateDescriptorPool`.
        let pool = unsafe { dev.create_descriptor_pool(&pool_info, None) }
            .map_err(|e| vk_err("vkCreateDescriptorPool", e))?;
        transient.desc_pool = pool;

        let alloc_info = vk::DescriptorSetAllocateInfo::default()
            .descriptor_pool(pool)
            .set_layouts(&set_layouts);
        // SAFETY: `dev`, `pool`, and `pipe.descriptor_set_layout` are valid handles.
        let sets = unsafe { dev.allocate_descriptor_sets(&alloc_info) }
            .map_err(|e| vk_err("vkAllocateDescriptorSets", e))?;
        sets.first().copied().ok_or_else(|| {
            vk_err(
                "vkAllocateDescriptorSets",
                vk::Result::ERROR_INITIALIZATION_FAILED,
            )
        })?
    };

    let total_writes = buffer_infos
        .len()
        .saturating_add(ssbo_infos.len())
        .saturating_add(image_infos.len())
        .saturating_add(texel_buf_infos.len())
        .saturating_add(storage_img_infos.len());
    macro_rules! fill_writes {
        ($push:expr) => {
            for (binding, buf_info) in buffer_infos {
                $push(
                    vk::WriteDescriptorSet::default()
                        .dst_set(desc_set)
                        .dst_binding(*binding)
                        .descriptor_type(ubo_desc_type)
                        .buffer_info(std::slice::from_ref(buf_info)),
                );
            }
            for (binding, sb_info) in ssbo_infos {
                $push(
                    vk::WriteDescriptorSet::default()
                        .dst_set(desc_set)
                        .dst_binding(*binding)
                        .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                        .buffer_info(std::slice::from_ref(sb_info)),
                );
            }
            for (binding, img_info) in image_infos {
                $push(
                    vk::WriteDescriptorSet::default()
                        .dst_set(desc_set)
                        .dst_binding(*binding)
                        .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
                        .image_info(std::slice::from_ref(img_info)),
                );
            }
            for (binding, view) in texel_buf_infos {
                $push(
                    vk::WriteDescriptorSet::default()
                        .dst_set(desc_set)
                        .dst_binding(*binding)
                        .descriptor_type(vk::DescriptorType::UNIFORM_TEXEL_BUFFER)
                        .texel_buffer_view(std::slice::from_ref(view)),
                );
            }
            for (binding, si_info) in storage_img_infos {
                $push(
                    vk::WriteDescriptorSet::default()
                        .dst_set(desc_set)
                        .dst_binding(*binding)
                        .descriptor_type(vk::DescriptorType::STORAGE_IMAGE)
                        .image_info(std::slice::from_ref(si_info)),
                );
            }
        };
    }
    if total_writes <= 64 {
        let mut writes_arr = [vk::WriteDescriptorSet::default(); 64];
        let mut write_len = 0usize;
        fill_writes!(|w| {
            if let Some(slot) = writes_arr.get_mut(write_len) {
                *slot = w;
                write_len = write_len.saturating_add(1);
            }
        });
        let writes = writes_arr.get(..write_len).unwrap_or(&writes_arr);
        // SAFETY: `desc_set`, buffers, and image views/samplers are valid and idle.
        unsafe { dev.update_descriptor_sets(writes, &[]) };
    } else {
        let mut writes: Vec<vk::WriteDescriptorSet<'_>> = Vec::with_capacity(total_writes);
        fill_writes!(|w| writes.push(w));
        // SAFETY: `desc_set`, buffers, and image views/samplers are valid and idle.
        unsafe { dev.update_descriptor_sets(&writes, &[]) };
    }
    Ok(desc_set)
}

/// Binds the bindless heap at set 1 when `pipe` reads it.
pub(super) fn bind_bindless_heap(
    dev: &ash::Device,
    cb: vk::CommandBuffer,
    pipe: &Maxwell3dVkPipeline,
    heap: Option<&BindlessHeap>,
) {
    if let Some(heap) = heap
        && pipe.uses_bindless_heap()
    {
        // SAFETY: `cb` is recording; `heap.set` was allocated from a layout identically defined
        // to `pipe`'s set 1 layout, and the heap was synced before this draw was recorded.
        unsafe {
            dev.cmd_bind_descriptor_sets(
                cb,
                vk::PipelineBindPoint::GRAPHICS,
                pipe.pipeline_layout,
                viberden_shader::BINDLESS_HEAP_SET,
                &[heap.set],
                &[],
            );
        }
    }
}

pub(super) fn upload_transient_vertex_buffers(
    ctx: &VkHeadlessContext,
    layout: &Maxwell3dVertexLayout,
    vertex_buffers: &[(u32, &[u8])],
    host_flags: Mpf,
    ring: &mut VkUploadStreamRing,
    transient: &mut DrawTransient,
) -> Res<()> {
    if layout.attributes.is_empty() {
        return Ok(());
    }
    for stream in &layout.streams {
        let bytes = find_vertex_buffer_bytes(vertex_buffers, stream.binding)
            .filter(|b| !b.is_empty())
            .unwrap_or(&DUMMY_ZERO_VERTEX_INDEX_BYTES);
        let (buf, offset) = alloc_transient_buffer(
            ctx,
            ring,
            bytes,
            VERTEX_INDEX_RING_ALIGN,
            BufUse::VERTEX_BUFFER,
            host_flags,
            transient,
        )?;
        let size_bytes = u64::try_from(bytes.len())
            .map_err(|_| E::RecorderStateViolation("invalid_maxwell_vertex_buffer_size"))?;
        transient
            .vbs
            .push((stream.binding, buf, offset, size_bytes));
    }
    Ok(())
}

pub(super) fn host_readback_buffer_barrier(
    buffer: vk::Buffer,
    size: u64,
) -> vk::BufferMemoryBarrier<'static> {
    vk::BufferMemoryBarrier::default()
        .src_access_mask(Acc::TRANSFER_WRITE)
        .dst_access_mask(Acc::HOST_READ)
        .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
        .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
        .buffer(buffer)
        .size(size)
}

/// Validates that every SPIR-V `GroupNonUniform*` subgroup capability declared in `spirv` is
/// supported by the physical device's `VkPhysicalDeviceSubgroupProperties` for `stage`.
pub(crate) fn validate_spirv_subgroup_caps(
    spirv: &[u32],
    stage: ShaderStage,
    min_subgroup_size: u32,
    subgroup_size: u32,
    supported_ops: vk::SubgroupFeatureFlags,
    supported_stages: vk::ShaderStageFlags,
) -> Res<()> {
    const OP_CAPABILITY: u32 = 17;
    const CAP_GROUP_NON_UNIFORM: u32 = 61;
    const CAP_GROUP_NON_UNIFORM_VOTE: u32 = 62;
    const CAP_GROUP_NON_UNIFORM_ARITHMETIC: u32 = 63;
    const CAP_GROUP_NON_UNIFORM_BALLOT: u32 = 64;
    const CAP_GROUP_NON_UNIFORM_SHUFFLE: u32 = 65;
    const CAP_GROUP_NON_UNIFORM_SHUFFLE_RELATIVE: u32 = 66;
    const CAP_GROUP_NON_UNIFORM_CLUSTERED: u32 = 67;
    const CAP_GROUP_NON_UNIFORM_QUAD: u32 = 68;

    let mut required_ops = vk::SubgroupFeatureFlags::empty();
    let mut pos = 5usize;
    while let Some(&header) = spirv.get(pos) {
        let wc = usize::try_from(header >> 16).unwrap_or(0);
        if wc == 0 {
            break;
        }
        if (header & 0xFFFF) == OP_CAPABILITY
            && wc >= 2
            && let Some(&cap) = spirv.get(pos.saturating_add(1))
        {
            match cap {
                CAP_GROUP_NON_UNIFORM => required_ops |= vk::SubgroupFeatureFlags::BASIC,
                CAP_GROUP_NON_UNIFORM_VOTE => required_ops |= vk::SubgroupFeatureFlags::VOTE,
                CAP_GROUP_NON_UNIFORM_ARITHMETIC => {
                    required_ops |= vk::SubgroupFeatureFlags::ARITHMETIC;
                }
                CAP_GROUP_NON_UNIFORM_BALLOT => required_ops |= vk::SubgroupFeatureFlags::BALLOT,
                CAP_GROUP_NON_UNIFORM_SHUFFLE => required_ops |= vk::SubgroupFeatureFlags::SHUFFLE,
                CAP_GROUP_NON_UNIFORM_SHUFFLE_RELATIVE => {
                    required_ops |= vk::SubgroupFeatureFlags::SHUFFLE_RELATIVE;
                }
                CAP_GROUP_NON_UNIFORM_CLUSTERED => {
                    required_ops |= vk::SubgroupFeatureFlags::CLUSTERED;
                }
                CAP_GROUP_NON_UNIFORM_QUAD => required_ops |= vk::SubgroupFeatureFlags::QUAD,
                _ => {}
            }
        }
        pos = pos.saturating_add(wc);
    }
    if required_ops.is_empty() {
        return Ok(());
    }
    if min_subgroup_size < 32
        || !min_subgroup_size.is_power_of_two()
        || subgroup_size < min_subgroup_size
        || !subgroup_size.is_power_of_two()
    {
        return Err(E::MissingBaselineFeature(
            "VkPhysicalDeviceSubgroupSizeControlProperties::minSubgroupSize and subgroupSize must be powers of two >= 32",
        ));
    }
    let stage_flag = match stage {
        ShaderStage::Vertex => vk::ShaderStageFlags::VERTEX,
        ShaderStage::TessControl => vk::ShaderStageFlags::TESSELLATION_CONTROL,
        ShaderStage::TessEval => vk::ShaderStageFlags::TESSELLATION_EVALUATION,
        ShaderStage::Geometry => vk::ShaderStageFlags::GEOMETRY,
        ShaderStage::Fragment => vk::ShaderStageFlags::FRAGMENT,
        ShaderStage::Compute => vk::ShaderStageFlags::COMPUTE,
        _ => vk::ShaderStageFlags::empty(),
    };
    if stage_flag.is_empty() || !supported_stages.contains(stage_flag) {
        return Err(E::MissingBaselineFeature(
            "VkPhysicalDeviceSubgroupProperties::supportedStages lacks active shader stage",
        ));
    }
    if !supported_ops.contains(required_ops) {
        return Err(E::MissingBaselineFeature(
            "VkPhysicalDeviceSubgroupProperties::supportedOperations lacks required subgroup ops",
        ));
    }
    Ok(())
}

pub(super) fn validate_graphics_subgroup_caps(
    spirv: &StageSpirvSet<'_>,
    limits: &Maxwell3dDeviceLimits,
) -> Res<()> {
    for (stage, words_opt) in [
        (ShaderStage::Vertex, Some(spirv.vs)),
        (ShaderStage::TessControl, spirv.tcs),
        (ShaderStage::TessEval, spirv.tes),
        (ShaderStage::Geometry, spirv.gs),
        (ShaderStage::Fragment, Some(spirv.fs)),
    ] {
        if let Some(words) = words_opt {
            validate_spirv_subgroup_caps(
                words,
                stage,
                limits.min_subgroup_size,
                limits.subgroup_size,
                limits.subgroup_supported_operations,
                limits.subgroup_supported_stages,
            )?;
        }
    }
    Ok(())
}

pub(super) fn validate_storage_image_feature_gates(
    bindings: &[StorageImageBindingSpec],
    limits: &Maxwell3dDeviceLimits,
) -> Res<()> {
    if bindings.is_empty() {
        return Ok(());
    }
    if bindings
        .iter()
        .any(|s| s.writable && s.stage == ShaderStage::Fragment)
        && !limits.fragment_stores_and_atomics
    {
        return Err(E::MissingBaselineFeature(
            "Vulkan 1.0 fragmentStoresAndAtomics required for writable FS storage image",
        ));
    }
    if bindings.iter().any(|s| {
        s.writable
            && matches!(
                s.stage,
                ShaderStage::Vertex
                    | ShaderStage::TessControl
                    | ShaderStage::TessEval
                    | ShaderStage::Geometry
            )
    }) && !limits.vertex_pipeline_stores_and_atomics
    {
        return Err(E::MissingBaselineFeature(
            "Vulkan 1.0 vertexPipelineStoresAndAtomics required for writable pre-fragment storage image",
        ));
    }
    if bindings
        .iter()
        .any(|s| s.readable && s.format == viberden_shader::ir::StorageImageFormat::Unknown)
        && !limits.storage_image_read_without_format
    {
        return Err(E::MissingBaselineFeature(
            "Vulkan 1.0 shaderStorageImageReadWithoutFormat required for formatless storage image read",
        ));
    }
    if bindings
        .iter()
        .any(|s| s.writable && s.format == viberden_shader::ir::StorageImageFormat::Unknown)
        && !limits.storage_image_write_without_format
    {
        return Err(E::MissingBaselineFeature(
            "Vulkan 1.0 shaderStorageImageWriteWithoutFormat required for formatless storage image write",
        ));
    }
    if bindings.iter().any(|s| s.format.needs_extended_formats())
        && !limits.storage_image_extended_formats
    {
        return Err(E::MissingBaselineFeature(
            "Vulkan 1.0 shaderStorageImageExtendedFormats required for extended storage image format",
        ));
    }
    Ok(())
}

pub(super) fn validate_ssbo_feature_gates(
    ssbo_bindings: &[SsboBindingSpec],
    limits: &Maxwell3dDeviceLimits,
) -> Res<()> {
    if ssbo_bindings.is_empty() {
        return Ok(());
    }
    if !limits.robust_buffer_access2 {
        return Err(E::MissingBaselineFeature(
            "VK_EXT_robustness2::robustBufferAccess2 required for SSBO bindings",
        ));
    }
    if ssbo_bindings
        .iter()
        .any(|s| s.writable && s.stage == ShaderStage::Fragment)
        && !limits.fragment_stores_and_atomics
    {
        return Err(E::MissingBaselineFeature(
            "Vulkan 1.0 fragmentStoresAndAtomics required for writable FS SSBO",
        ));
    }
    if ssbo_bindings.iter().any(|s| {
        s.writable
            && matches!(
                s.stage,
                ShaderStage::Vertex
                    | ShaderStage::TessControl
                    | ShaderStage::TessEval
                    | ShaderStage::Geometry
            )
    }) && !limits.vertex_pipeline_stores_and_atomics
    {
        return Err(E::MissingBaselineFeature(
            "Vulkan 1.0 vertexPipelineStoresAndAtomics required for writable pre-fragment SSBO",
        ));
    }
    Ok(())
}

pub(super) fn validate_ssbo_upload_slice<'a>(
    ssbos: &'a [(ShaderStage, u32, &'a [u8])],
    stage: ShaderStage,
    descriptor_binding: u32,
) -> Res<(&'a [u8], u64)> {
    let data = ssbos
        .iter()
        .find(|(st, bnd, _)| *st == stage && *bnd == descriptor_binding)
        .map(|(_, _, bytes)| *bytes)
        .ok_or(E::RecorderStateViolation("missing_ssbo_binding"))?;
    let len_u64 = u64::try_from(data.len())
        .map_err(|_| E::RecorderStateViolation("ssbo_buffer_size_overflow"))?;
    if len_u64 == 0 || len_u64 > MAX_SSBO_BIND_RANGE {
        return Err(E::RecorderStateViolation("ssbo_buffer_range_invalid"));
    }
    Ok((data, len_u64))
}

pub(super) fn ssbo_write_memory_barrier() -> vk::MemoryBarrier2<'static> {
    vk::MemoryBarrier2::default()
        .src_stage_mask(vk::PipelineStageFlags2::ALL_GRAPHICS)
        .src_access_mask(vk::AccessFlags2::SHADER_STORAGE_WRITE)
        .dst_stage_mask(vk::PipelineStageFlags2::ALL_GRAPHICS | vk::PipelineStageFlags2::HOST)
        .dst_access_mask(
            vk::AccessFlags2::SHADER_STORAGE_READ
                | vk::AccessFlags2::SHADER_STORAGE_WRITE
                | vk::AccessFlags2::HOST_READ,
        )
}

pub(super) fn cmd_ssbo_write_barrier_if_needed(
    dev: &ash::Device,
    cb: vk::CommandBuffer,
    ssbos: &[(u32, bool, usize, VkBufferEntry)],
) {
    if !ssbos.iter().any(|(_, writable, _, _)| *writable) {
        return;
    }
    let mem_barrier = [ssbo_write_memory_barrier()];
    let dep_info = vk::DependencyInfo::default().memory_barriers(&mem_barrier);
    // SAFETY: `dev` enables Vulkan 1.3 `synchronization2` and `cb` is outside dynamic rendering.
    unsafe { dev.cmd_pipeline_barrier2(cb, &dep_info) };
}
