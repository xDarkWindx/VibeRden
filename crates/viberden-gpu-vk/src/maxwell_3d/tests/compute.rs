//! Compute dispatches that the session refuses.

use std::sync::Arc;
use std::sync::atomic::Ordering;

use ash::vk;
use viberden_gpu_core::PixelFormat;
use viberden_shader::TexTarget;

use super::super::requests::{ResidentComputeReq, ResidentComputeUbo};
use super::new_session;
use crate::VkBackendError;
use crate::kepler_compute_sink::{
    ComputeMipAssembleReq, ComputeSampledTextureReq, ComputeStorageImageReq,
    ResidentStorageImagePromote,
};
use crate::maxwell_3d_state::{
    Maxwell3dMipCopyRegion, Maxwell3dSampleCount, Maxwell3dSamplerConfig,
};
use crate::resident_surfaces::{
    ResidentSurfaceKey, ResidentSurfaceLayout, ResidentSurfacePackingMeta, ResidentSurfaceTable,
};

/// `void main() {}` with one invocation in a group.
const EMPTY_PROGRAM: [u32; 35] = [
    0x0723_0203,
    0x0001_0300,
    0,
    5,
    0, // header
    0x0002_0011,
    1, // Shader
    0x0003_000e,
    0,
    1, // Logical GLSL450
    0x0005_000f,
    5,
    1,
    0x6e69_616d,
    0, // GLCompute %1 "main"
    0x0006_0010,
    1,
    17,
    1,
    1,
    1, // LocalSize
    0x0002_0013,
    2, // %2 = void
    0x0003_0021,
    3,
    2, // %3 = void()
    0x0005_0036,
    2,
    1,
    0,
    3, // %1
    0x0002_00f8,
    4,           // label
    0x0001_00fd, // return
    0x0001_0038, // end
];

fn dispatch(sampled_textures: Vec<ComputeSampledTextureReq>) -> ResidentComputeReq {
    ResidentComputeReq {
        indirect_list_slot: None,
        spirv: Arc::from(EMPTY_PROGRAM),
        spirv_hash: [1; 32],
        grid: [1; 3],
        uses_bindless_heap: false,
        ubos: Vec::new(),
        ssbos: Vec::new(),
        ssbo_updates: Vec::new(),
        shared_ssbos: Vec::new(),
        storage_images: Vec::new(),
        sampled_textures,
        evict_texture_content_ids: Vec::new(),
        early_copies: Vec::new(),
    }
}

fn texture(binding: u32, content_id: u64) -> ComputeSampledTextureReq {
    ComputeSampledTextureReq {
        binding,
        target: TexTarget::Color2D,
        is_texel_buffer: false,
        vk_format: vk::Format::R8G8B8A8_UNORM,
        aspect: vk::ImageAspectFlags::COLOR,
        width: 2,
        height: 2,
        depth: 1,
        array_layers: 1,
        view_layers: 1,
        mip_levels: 1,
        swizzle: [vk::ComponentSwizzle::IDENTITY; 4],
        mip_regions: Arc::from([Maxwell3dMipCopyRegion {
            mip_level: 0,
            width: 2,
            height: 2,
            depth: 1,
            buffer_offset: 0,
            buffer_row_length: 0,
            buffer_image_height: 0,
        }]),
        pixels: Arc::from([7u8; 16]),
        metadata_only: false,
        normalized_coords: true,
        sample_grid: None,
        sampler: Maxwell3dSamplerConfig::default(),
        resident_surface: None,
        resident_handle: None,
        resident_image_id: None,
        resident_assemble: None,
        content_id,
        texel_window: None,
    }
}

/// An image of 32 times 32 texels that the program reads, made from guest memory at `phys`.
fn image(binding: u32, phys: u64) -> ComputeStorageImageReq {
    const SIDE: u32 = 32;
    let key = ResidentSurfaceKey {
        phys_ranges: Arc::from([(phys, 0x1000)]),
        width: SIDE,
        height: SIDE,
        depth: 1,
        is_3d: false,
        array_layers: 1,
        bpp_bytes: 4,
        layout: ResidentSurfaceLayout::Linear {
            pitch_bytes: SIDE * 4,
        },
        sample_count: Maxwell3dSampleCount::S1,
        is_depth_stencil: false,
        canonical_format: vk::Format::R8G8B8A8_UNORM,
        zeta_guest_format: None,
    };
    let packing_meta = ResidentSurfacePackingMeta::Layers {
        width: SIDE,
        height: SIDE,
        depth: 1,
        array_layers: 1,
        bpp_bytes: 4,
        is_pitch: true,
        pitch_bytes: SIDE * 4,
        block_height_log2: 0,
        block_depth_log2: 0,
        layer_phys_ranges: vec![vec![(phys, 0x1000)]],
    };
    ComputeStorageImageReq {
        binding,
        target: TexTarget::Color2D,
        is_texel_buffer: false,
        vk_format: vk::Format::R8G8B8A8_UNORM,
        width: SIDE,
        height: SIDE,
        depth: 1,
        array_layers: 1,
        writable: false,
        pixels: Vec::new(),
        resident_surface: Some(key.clone()),
        resident_handle: None,
        resident_image_id: None,
        promote: Some(ResidentStorageImagePromote {
            key,
            image_id: None,
            vk_format: vk::Format::R8G8B8A8_UNORM,
            packing_meta,
            initial_pixels: Some(vec![7; 0x1000]),
            region_write_epoch: None,
            page_stamps: Arc::from([]),
        }),
    }
}

#[test]
fn the_images_of_a_dispatch_do_not_push_each_other_out() {
    let mut session = new_session(2, 2, PixelFormat::Rgba8Unorm);
    // There is room for one of them.
    session.resident_surfaces = ResidentSurfaceTable::with_limits(0x1000, 16);
    let mut both = dispatch(Vec::new());
    both.storage_images = vec![image(1, 0x1_0000), image(2, 0x2_0000)];
    session.execute_resident_compute_dispatch(&both).unwrap();
    assert_eq!(session.resident_surfaces.len(), 2);
    let report = session.finish().unwrap();
    assert_eq!(report.error_count, 0, "{:?}", report.messages);
}

#[test]
fn the_image_of_a_surface_that_is_gone_serves_the_next_one_of_a_dispatch() {
    let mut session = new_session(2, 2, PixelFormat::Rgba8Unorm);
    // There is room for one, so each dispatch lets go of the image of the one before.
    session.resident_surfaces = ResidentSurfaceTable::with_limits(0x1000, 16);
    for n in 1..=5 {
        let mut one = dispatch(Vec::new());
        one.storage_images = vec![image(1, n * 0x1_0000)];
        session.execute_resident_compute_dispatch(&one).unwrap();
        session.submit_pending_batch_async().unwrap();
        session.wait_all_in_flight_batches().unwrap();
        assert_eq!(session.resident_surfaces.len(), 1);
    }
    let made = session.perf.wk_surface_images_made.load(Ordering::Relaxed);
    assert_eq!(made, 2, "one in use while the next is made");
    let report = session.finish().unwrap();
    assert_eq!(report.error_count, 0, "{:?}", report.messages);
}

#[test]
fn an_image_that_programs_cannot_write_is_not_made_for_one() {
    let mut session = new_session(2, 2, PixelFormat::Rgba8Unorm);
    let format = vk::Format::R8G8B8A8_UNORM;
    let features = vk::FormatFeatureFlags::SAMPLED_IMAGE;
    session.format_features.insert(format, features);
    let mut refused = dispatch(Vec::new());
    refused.storage_images = vec![image(1, 0x1_0000)];
    let done = session.execute_resident_compute_dispatch(&refused);
    let why = VkBackendError::UnsupportedDeviceFeature("storage_image_format");
    assert_eq!(done.err(), Some(why));
    assert_eq!(session.resident_surfaces.len(), 0);
    session.finish().unwrap();
}

#[test]
fn a_refused_dispatch_leaves_no_objects_and_no_empty_textures() {
    let mut session = new_session(2, 2, PixelFormat::Rgba8Unorm);
    // Refused at the second texture, which is made of nothing.
    let mut nothing = texture(2, 0);
    nothing.resident_assemble = Some(ComputeMipAssembleReq {
        slices: Arc::from([]),
        guest_levels: Arc::from([]),
        mip_levels: 1,
        array_layers: 1,
        cube_compatible: false,
        view_type: vk::ImageViewType::TYPE_2D,
    });
    let at_a_texture = dispatch(vec![texture(1, 5), nothing]);
    // Refused at a buffer, which comes later.
    let mut at_a_buffer = dispatch(vec![texture(1, 5)]);
    let gone = ResidentComputeUbo::ResidentSsbo {
        content_id: 9,
        buf_offset: 0,
        len: 16,
        snapshot_copy: false,
    };
    at_a_buffer.ubos.push((0, gone));
    for refused in [at_a_texture, at_a_buffer] {
        assert!(session.execute_resident_compute_dispatch(&refused).is_err());
        assert!(session.resident_textures.is_empty());
    }

    let good = dispatch(vec![texture(1, 5)]);
    session.execute_resident_compute_dispatch(&good).unwrap();
    assert_eq!(session.resident_textures.len(), 1);
    let report = session.finish().unwrap();
    assert_eq!(report.error_count, 0, "{:?}", report.messages);
}
