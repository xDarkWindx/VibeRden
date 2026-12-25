//! Compute dispatches that the session refuses.

use std::sync::Arc;

use ash::vk;
use viberden_gpu_core::PixelFormat;
use viberden_shader::TexTarget;

use super::super::requests::{ResidentComputeReq, ResidentComputeUbo};
use super::new_session;
use crate::kepler_compute_sink::{ComputeMipAssembleReq, ComputeSampledTextureReq};
use crate::maxwell_3d_state::{Maxwell3dMipCopyRegion, Maxwell3dSamplerConfig};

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
        eager_readback_ids: Vec::new(),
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
        resident_assemble: None,
        content_id,
        texel_window: None,
    }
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
