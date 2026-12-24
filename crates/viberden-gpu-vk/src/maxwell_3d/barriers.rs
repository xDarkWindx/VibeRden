//! Image and buffer barriers.

use ash::vk;
use ash::vk::{AccessFlags as Acc, ImageLayout as Lay};

use super::limits::Maxwell3dDeviceLimits;

pub(super) fn make_readback_host_barrier(
    buffer: vk::Buffer,
    size: u64,
) -> vk::BufferMemoryBarrier<'static> {
    vk::BufferMemoryBarrier {
        src_access_mask: Acc::TRANSFER_WRITE,
        dst_access_mask: Acc::HOST_READ,
        src_queue_family_index: vk::QUEUE_FAMILY_IGNORED,
        dst_queue_family_index: vk::QUEUE_FAMILY_IGNORED,
        buffer,
        size,
        ..Default::default()
    }
}

/// Every shader stage a graphics draw of this device can read resources from. Stages of a feature
/// that is off must not be named in a stage mask.
pub(super) fn graphics_shader_stages(limits: &Maxwell3dDeviceLimits) -> vk::PipelineStageFlags {
    let mut stages =
        vk::PipelineStageFlags::VERTEX_SHADER | vk::PipelineStageFlags::FRAGMENT_SHADER;
    if limits.tessellation_shader {
        stages |= vk::PipelineStageFlags::TESSELLATION_CONTROL_SHADER
            | vk::PipelineStageFlags::TESSELLATION_EVALUATION_SHADER;
    }
    if limits.geometry_shader {
        stages |= vk::PipelineStageFlags::GEOMETRY_SHADER;
    }
    if limits.mesh_shader {
        stages |= vk::PipelineStageFlags::TASK_SHADER_EXT | vk::PipelineStageFlags::MESH_SHADER_EXT;
    }
    stages
}

/// Every stage of this device that writes storage buffers, with how it does it.
pub(super) fn buffer_writers(
    limits: &Maxwell3dDeviceLimits,
) -> (vk::PipelineStageFlags, vk::AccessFlags) {
    let stages = graphics_shader_stages(limits) | vk::PipelineStageFlags::COMPUTE_SHADER;
    if limits.transform_feedback {
        (
            stages | vk::PipelineStageFlags::TRANSFORM_FEEDBACK_EXT,
            vk::AccessFlags::SHADER_WRITE | vk::AccessFlags::TRANSFORM_FEEDBACK_WRITE_EXT,
        )
    } else {
        (stages, vk::AccessFlags::SHADER_WRITE)
    }
}

fn resident_layout_sync(layout: Lay) -> (vk::PipelineStageFlags2, vk::AccessFlags2) {
    match layout {
        Lay::UNDEFINED => (vk::PipelineStageFlags2::TOP_OF_PIPE, vk::AccessFlags2::NONE),
        Lay::COLOR_ATTACHMENT_OPTIMAL => (
            vk::PipelineStageFlags2::COLOR_ATTACHMENT_OUTPUT,
            vk::AccessFlags2::COLOR_ATTACHMENT_READ | vk::AccessFlags2::COLOR_ATTACHMENT_WRITE,
        ),
        Lay::DEPTH_STENCIL_ATTACHMENT_OPTIMAL => (
            vk::PipelineStageFlags2::EARLY_FRAGMENT_TESTS
                | vk::PipelineStageFlags2::LATE_FRAGMENT_TESTS,
            vk::AccessFlags2::DEPTH_STENCIL_ATTACHMENT_READ
                | vk::AccessFlags2::DEPTH_STENCIL_ATTACHMENT_WRITE,
        ),
        Lay::SHADER_READ_ONLY_OPTIMAL => (
            vk::PipelineStageFlags2::PRE_RASTERIZATION_SHADERS
                | vk::PipelineStageFlags2::FRAGMENT_SHADER
                | vk::PipelineStageFlags2::COMPUTE_SHADER,
            vk::AccessFlags2::SHADER_SAMPLED_READ,
        ),
        Lay::DEPTH_STENCIL_READ_ONLY_OPTIMAL => (
            vk::PipelineStageFlags2::PRE_RASTERIZATION_SHADERS
                | vk::PipelineStageFlags2::FRAGMENT_SHADER
                | vk::PipelineStageFlags2::COMPUTE_SHADER
                | vk::PipelineStageFlags2::EARLY_FRAGMENT_TESTS
                | vk::PipelineStageFlags2::LATE_FRAGMENT_TESTS,
            vk::AccessFlags2::SHADER_SAMPLED_READ | vk::AccessFlags2::DEPTH_STENCIL_ATTACHMENT_READ,
        ),
        Lay::TRANSFER_SRC_OPTIMAL => (
            vk::PipelineStageFlags2::TRANSFER,
            vk::AccessFlags2::TRANSFER_READ,
        ),
        Lay::TRANSFER_DST_OPTIMAL => (
            vk::PipelineStageFlags2::TRANSFER,
            vk::AccessFlags2::TRANSFER_WRITE,
        ),
        Lay::GENERAL => (
            vk::PipelineStageFlags2::COMPUTE_SHADER
                | vk::PipelineStageFlags2::FRAGMENT_SHADER
                | vk::PipelineStageFlags2::PRE_RASTERIZATION_SHADERS
                | vk::PipelineStageFlags2::COLOR_ATTACHMENT_OUTPUT
                | vk::PipelineStageFlags2::EARLY_FRAGMENT_TESTS
                | vk::PipelineStageFlags2::LATE_FRAGMENT_TESTS
                | vk::PipelineStageFlags2::TRANSFER,
            vk::AccessFlags2::SHADER_STORAGE_READ
                | vk::AccessFlags2::SHADER_STORAGE_WRITE
                | vk::AccessFlags2::SHADER_SAMPLED_READ
                | vk::AccessFlags2::COLOR_ATTACHMENT_READ
                | vk::AccessFlags2::COLOR_ATTACHMENT_WRITE
                | vk::AccessFlags2::DEPTH_STENCIL_ATTACHMENT_READ
                | vk::AccessFlags2::DEPTH_STENCIL_ATTACHMENT_WRITE
                | vk::AccessFlags2::TRANSFER_READ
                | vk::AccessFlags2::TRANSFER_WRITE,
        ),
        _ => (
            vk::PipelineStageFlags2::ALL_COMMANDS,
            vk::AccessFlags2::MEMORY_READ | vk::AccessFlags2::MEMORY_WRITE,
        ),
    }
}

pub(super) fn cmd_post_render_pass_general_barrier(dev: &ash::Device, cb: vk::CommandBuffer) {
    let mem_barrier = [vk::MemoryBarrier2::default()
        .src_stage_mask(
            vk::PipelineStageFlags2::COLOR_ATTACHMENT_OUTPUT
                | vk::PipelineStageFlags2::EARLY_FRAGMENT_TESTS
                | vk::PipelineStageFlags2::LATE_FRAGMENT_TESTS,
        )
        .src_access_mask(
            vk::AccessFlags2::COLOR_ATTACHMENT_WRITE
                | vk::AccessFlags2::DEPTH_STENCIL_ATTACHMENT_WRITE,
        )
        .dst_stage_mask(
            vk::PipelineStageFlags2::PRE_RASTERIZATION_SHADERS
                | vk::PipelineStageFlags2::FRAGMENT_SHADER
                | vk::PipelineStageFlags2::COMPUTE_SHADER
                | vk::PipelineStageFlags2::COLOR_ATTACHMENT_OUTPUT
                | vk::PipelineStageFlags2::EARLY_FRAGMENT_TESTS
                | vk::PipelineStageFlags2::LATE_FRAGMENT_TESTS
                | vk::PipelineStageFlags2::TRANSFER,
        )
        .dst_access_mask(
            vk::AccessFlags2::SHADER_SAMPLED_READ
                | vk::AccessFlags2::SHADER_STORAGE_READ
                | vk::AccessFlags2::SHADER_STORAGE_WRITE
                | vk::AccessFlags2::COLOR_ATTACHMENT_READ
                | vk::AccessFlags2::COLOR_ATTACHMENT_WRITE
                | vk::AccessFlags2::DEPTH_STENCIL_ATTACHMENT_READ
                | vk::AccessFlags2::DEPTH_STENCIL_ATTACHMENT_WRITE
                | vk::AccessFlags2::TRANSFER_READ
                | vk::AccessFlags2::TRANSFER_WRITE,
        )];
    let dep_info = vk::DependencyInfo::default().memory_barriers(&mem_barrier);
    // SAFETY: `dev` enables Vulkan 1.3 `synchronization2` and `cb` is outside dynamic rendering.
    unsafe { dev.cmd_pipeline_barrier2(cb, &dep_info) };
}

/// Changes the layout of a whole surface.
pub(super) fn cmd_resident_surface_barrier(
    dev: &ash::Device,
    cb: vk::CommandBuffer,
    image: vk::Image,
    aspect_mask: vk::ImageAspectFlags,
    old_layout: Lay,
    new_layout: Lay,
) {
    cmd_resident_surface_barrier_layers(
        dev,
        cb,
        image,
        aspect_mask,
        vk::REMAINING_ARRAY_LAYERS,
        old_layout,
        new_layout,
    );
}

#[expect(
    clippy::too_many_arguments,
    reason = "each argument is one field of the image barrier"
)]
pub(super) fn cmd_resident_surface_barrier_mip(
    dev: &ash::Device,
    cb: vk::CommandBuffer,
    image: vk::Image,
    aspect_mask: vk::ImageAspectFlags,
    base_mip_level: u32,
    base_array_layer: u32,
    old_layout: Lay,
    new_layout: Lay,
) {
    let (src_stage, src_access) = resident_layout_sync(old_layout);
    let (dst_stage, dst_access) = resident_layout_sync(new_layout);
    let img_barrier = [vk::ImageMemoryBarrier2::default()
        .src_stage_mask(src_stage)
        .src_access_mask(src_access)
        .dst_stage_mask(dst_stage)
        .dst_access_mask(dst_access)
        .old_layout(old_layout)
        .new_layout(new_layout)
        .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
        .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
        .image(image)
        .subresource_range(vk::ImageSubresourceRange {
            aspect_mask,
            base_mip_level,
            level_count: 1,
            base_array_layer,
            layer_count: 1,
        })];
    let dep_info = vk::DependencyInfo::default().image_memory_barriers(&img_barrier);
    // SAFETY: `dev` enables Vulkan 1.3 `synchronization2` and `cb` is outside dynamic rendering.
    unsafe { dev.cmd_pipeline_barrier2(cb, &dep_info) };
}

pub(super) fn cmd_resident_surface_barrier_layers(
    dev: &ash::Device,
    cb: vk::CommandBuffer,
    image: vk::Image,
    aspect_mask: vk::ImageAspectFlags,
    layer_count: u32,
    old_layout: Lay,
    new_layout: Lay,
) {
    let (src_stage, src_access) = resident_layout_sync(old_layout);
    let (dst_stage, dst_access) = resident_layout_sync(new_layout);
    let img_barrier = [vk::ImageMemoryBarrier2::default()
        .src_stage_mask(src_stage)
        .src_access_mask(src_access)
        .dst_stage_mask(dst_stage)
        .dst_access_mask(dst_access)
        .old_layout(old_layout)
        .new_layout(new_layout)
        .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
        .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
        .image(image)
        .subresource_range(vk::ImageSubresourceRange {
            aspect_mask,
            base_mip_level: 0,
            level_count: 1,
            base_array_layer: 0,
            layer_count: layer_count.max(1),
        })];
    let dep_info = vk::DependencyInfo::default().image_memory_barriers(&img_barrier);
    // SAFETY: `dev` enables Vulkan 1.3 `synchronization2` and `cb` is outside dynamic rendering.
    unsafe { dev.cmd_pipeline_barrier2(cb, &dep_info) };
}
