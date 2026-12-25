//! Clears, uploads and readbacks of render targets.

use std::thread;
use std::time::{Duration, Instant};

use ash::vk;
use viberden_gpu_core::PixelFormat;
use viberden_hw_spec::maxwell::MaxwellRtFormat;
use viberden_policy::PolicySet;
use viberden_shader::{MaxwellHeader, ShaderStage};

use super::super::barriers::make_readback_host_barrier;
use super::super::descriptors::host_readback_buffer_barrier;
use super::super::formats::Maxwell3dClearColor;
use super::super::pipeline::{PipelineCompileRequest, compute_pipeline_key};
use super::super::target_io::{
    DEPTH_FALLBACK_D24_EARLY_Z_UNQUANTIZED_LOG, DEPTH_FALLBACK_D24_VIA_D32_LOG,
};
use super::super::targets::target_reconfigure_flags;
use super::super::vertex::{Maxwell3dTopology, Maxwell3dVertexLayout};
use super::super::viewport::{Maxwell3dScissor, Maxwell3dViewport, needs_scaled_readback};
use super::super::{Maxwell3dDrawDesc, Maxwell3dSessionConfig, Maxwell3dVkSession};
use super::{
    PRED_PT, build_stream, enc_exit, enc_mov32i, encode_f32s, fs_const_u32_r0,
    fs_sample_texs_slot0, fs_solid_color, fullscreen_triangle_verts, new_session, pixel_at,
    pos_only_layout, pos_uv_layout, test_device_limits, vs_passthrough_pos, vs_pos_uv,
    w22b_fullscreen_tri_at_z,
};
use crate::maxwell_3d_state::{
    BlendFactor, BlendOp, BlendState, CompareOp, DepthState, MAX_TEXTURE_2D_SLOTS,
    Maxwell3dSamplerConfig, Maxwell3dTexture2dUpload, MaxwellDepthFormat, RasterizerState,
    StencilFaceState, StencilState, f32_to_z24,
};
use crate::{VkBackendError, VkHeadlessConfig, VkHeadlessContext};

#[test]
fn rtx_clear_target_depth_occlusion_and_alpha_blending() {
    let mut session = new_session(32, 32, PixelFormat::Rgba8Unorm);
    session.clear_target(None, None).unwrap();
    session
        .clear_target(Some([0.0, 0.0, 0.0, 1.0]), Some(1.0))
        .unwrap();

    let vs = vs_passthrough_pos();
    let fs_red = fs_solid_color(1.0, 0.0, 0.0, 1.0);
    let fs_blue = fs_solid_color(0.0, 0.0, 1.0, 1.0);
    let fs_green_half = fs_solid_color(0.0, 1.0, 0.0, 0.5);
    let layout = pos_only_layout();

    let depth_less_write = DepthState {
        test_enable: true,
        write_enable: true,
        compare_op: CompareOp::Less,
        ..DepthState::default()
    };
    let depth_less_readonly = DepthState {
        test_enable: true,
        write_enable: false,
        compare_op: CompareOp::Less,
        ..DepthState::default()
    };

    // Draw 1: near red quad at z = 0.25 covering left 75% (x in [-1.0, 0.5]).
    let near_verts = encode_f32s(&[
        -1.0, -1.0, 0.25, 1.0, //
        0.5, -1.0, 0.25, 1.0, //
        0.5, 1.0, 0.25, 1.0, //
        -1.0, -1.0, 0.25, 1.0, //
        0.5, 1.0, 0.25, 1.0, //
        -1.0, 1.0, 0.25, 1.0, //
    ]);
    let desc_near = Maxwell3dDrawDesc {
        vs_bytecode: &vs,
        gs_bytecode: None,
        fs_bytecode: &fs_red,
        topology: Maxwell3dTopology::TriangleList,
        vertex_layout: &layout,
        vertex_buffers: &[(0, &near_verts)],
        cbufs: &[],
        viewport: Maxwell3dViewport::full_target(32, 32).unwrap(),
        scissor: Maxwell3dScissor::full_target(32, 32),
        depth_state: depth_less_write,
        stencil_state: StencilState::default(),
        blend_state: BlendState::default(),
        rasterizer_state: RasterizerState::default(),
    };
    session.draw_arrays(&desc_near, 6, 0).unwrap();

    // Draw 2: far blue fullscreen triangle at z = 0.75 (occluded on left by z=0.25, visible on right).
    let far_verts = encode_f32s(&[
        -1.0, -1.0, 0.75, 1.0, //
        3.0, -1.0, 0.75, 1.0, //
        -1.0, 3.0, 0.75, 1.0, //
    ]);
    let desc_far = Maxwell3dDrawDesc {
        fs_bytecode: &fs_blue,
        vertex_buffers: &[(0, &far_verts)],
        ..desc_near
    };
    session.draw_arrays(&desc_far, 3, 0).unwrap();

    let rgba_depth = session.readback_rgba().unwrap();
    assert_eq!(pixel_at(&rgba_depth, 32, 8, 16), [255, 0, 0, 255]);
    assert_eq!(pixel_at(&rgba_depth, 32, 28, 16), [0, 0, 255, 255]);

    // Draw 3: semi-transparent green overlay at z = 0.10 (passes Less over both 0.25 and 0.75).
    let blend_verts = encode_f32s(&[
        -1.0, -1.0, 0.10, 1.0, //
        3.0, -1.0, 0.10, 1.0, //
        -1.0, 3.0, 0.10, 1.0, //
    ]);
    let blend_state = BlendState {
        enable: true,
        src_color: BlendFactor::SrcAlpha,
        dst_color: BlendFactor::OneMinusSrcAlpha,
        color_op: BlendOp::Add,
        src_alpha: BlendFactor::One,
        dst_alpha: BlendFactor::OneMinusSrcAlpha,
        alpha_op: BlendOp::Add,
        color_write_mask: 0x0F,
    };
    let desc_blend = Maxwell3dDrawDesc {
        fs_bytecode: &fs_green_half,
        vertex_buffers: &[(0, &blend_verts)],
        depth_state: depth_less_readonly,
        blend_state,
        ..desc_near
    };
    session.draw_arrays(&desc_blend, 3, 0).unwrap();

    let rgba_blended = session.readback_rgba().unwrap();
    let left = pixel_at(&rgba_blended, 32, 8, 16);
    assert!(
        (126..=129).contains(&left[0])
            && (126..=129).contains(&left[1])
            && left[2] == 0
            && left[3] == 255,
        "expected 50% green over red, got {left:?}"
    );
    let right = pixel_at(&rgba_blended, 32, 28, 16);
    assert!(
        right[0] == 0
            && (126..=129).contains(&right[1])
            && (126..=129).contains(&right[2])
            && right[3] == 255,
        "expected 50% green over blue, got {right:?}"
    );

    let report = session.finish().unwrap();
    assert_eq!(report.error_count, 0);
}

#[test]
fn rtx_negative_vuid_guards_for_textures_depth_and_clear() {
    let mut session = new_session(16, 16, PixelFormat::Rgba8Unorm);

    let px16 = vec![0u8; 16];
    let base_upload = Maxwell3dTexture2dUpload {
        width: 2,
        height: 2,
        format: PixelFormat::Rgba8Unorm,
        pixels: &px16,
        sampler: Maxwell3dSamplerConfig::default(),
    };
    let bad_uploads = [
        (
            ShaderStage::Compute,
            0,
            base_upload,
            VkBackendError::RecorderStateViolation("unsupported_texture_2d_stage"),
        ),
        (
            ShaderStage::Fragment,
            0,
            Maxwell3dTexture2dUpload {
                width: 0,
                ..base_upload
            },
            VkBackendError::RecorderStateViolation("texture_2d_invalid_dimensions"),
        ),
        (
            ShaderStage::Fragment,
            0,
            Maxwell3dTexture2dUpload {
                width: u32::MAX,
                height: 1,
                ..base_upload
            },
            VkBackendError::RecorderStateViolation("texture_2d_invalid_dimensions"),
        ),
        (
            ShaderStage::Fragment,
            0,
            Maxwell3dTexture2dUpload {
                pixels: &px16[..12],
                ..base_upload
            },
            VkBackendError::RecorderStateViolation("texture_2d_pixel_size_mismatch"),
        ),
        (
            ShaderStage::Fragment,
            MAX_TEXTURE_2D_SLOTS,
            base_upload,
            VkBackendError::RecorderStateViolation("texture_2d_slot_out_of_range"),
        ),
        (
            ShaderStage::Fragment,
            0,
            Maxwell3dTexture2dUpload {
                format: PixelFormat::Rgb565Unorm,
                ..base_upload
            },
            VkBackendError::UnsupportedSwapchainFormat(PixelFormat::Rgb565Unorm),
        ),
    ];
    for (stage, slot, upload, expected) in bad_uploads {
        assert_eq!(
            session.upload_texture_2d(stage, slot, &upload),
            Err(expected)
        );
    }

    for bad_depth in [-0.1, 1.5, f32::NAN] {
        assert_eq!(
            session.clear_target(None, Some(bad_depth)),
            Err(VkBackendError::RecorderStateViolation(
                "invalid_clear_depth"
            ))
        );
    }

    session.clear_color([0.0, 0.0, 0.0, 1.0]).unwrap();
    let vs = vs_passthrough_pos();
    let fs = fs_solid_color(1.0, 1.0, 1.0, 1.0);
    let layout = pos_only_layout();
    let verts = encode_f32s(&[
        -1.0, -1.0, 0.5, 1.0, //
        3.0, -1.0, 0.5, 1.0, //
        -1.0, 3.0, 0.5, 1.0, //
    ]);
    let depth_desc = Maxwell3dDrawDesc {
        vs_bytecode: &vs,
        gs_bytecode: None,
        fs_bytecode: &fs,
        topology: Maxwell3dTopology::TriangleList,
        vertex_layout: &layout,
        vertex_buffers: &[(0, &verts)],
        cbufs: &[],
        viewport: Maxwell3dViewport::full_target(16, 16).unwrap(),
        scissor: Maxwell3dScissor::full_target(16, 16),
        depth_state: DepthState {
            test_enable: true,
            write_enable: true,
            compare_op: CompareOp::Less,
            ..DepthState::default()
        },
        stencil_state: StencilState::default(),
        blend_state: BlendState::default(),
        rasterizer_state: RasterizerState::default(),
    };
    assert_eq!(
        session.draw_arrays(&depth_desc, 3, 0),
        Err(VkBackendError::RecorderStateViolation(
            "draw_uninitialized_depth"
        ))
    );

    let vs_uv = vs_pos_uv();
    let fs_tex = fs_sample_texs_slot0();
    let uv_layout = pos_uv_layout();
    let uv_verts = encode_f32s(&[
        -1.0, -1.0, 0.0, 1.0, 0.0, 0.0, //
        3.0, -1.0, 0.0, 1.0, 2.0, 0.0, //
        -1.0, 3.0, 0.0, 1.0, 0.0, 2.0, //
    ]);
    let tex_desc = Maxwell3dDrawDesc {
        vs_bytecode: &vs_uv,
        gs_bytecode: None,
        fs_bytecode: &fs_tex,
        topology: Maxwell3dTopology::TriangleList,
        vertex_layout: &uv_layout,
        vertex_buffers: &[(0, &uv_verts)],
        cbufs: &[],
        viewport: Maxwell3dViewport::full_target(16, 16).unwrap(),
        scissor: Maxwell3dScissor::full_target(16, 16),
        depth_state: DepthState::default(),
        stencil_state: StencilState::default(),
        blend_state: BlendState::default(),
        rasterizer_state: RasterizerState::default(),
    };
    assert_eq!(
        session.draw_arrays(&tex_desc, 3, 0),
        Err(VkBackendError::RecorderStateViolation(
            "missing_texture_2d_binding"
        ))
    );

    let report = session.finish().unwrap();
    assert_eq!(report.error_count, 0);
}

#[test]
fn rtx_b1_depth_write_without_clear_does_not_initialize_depth() {
    let mut session = new_session(16, 16, PixelFormat::Rgba8Unorm);
    session.clear_color([0.0, 0.0, 0.0, 1.0]).unwrap();

    let vs = vs_passthrough_pos();
    let fs = fs_solid_color(0.0, 1.0, 0.0, 1.0);
    let layout = pos_only_layout();
    let verts = fullscreen_triangle_verts();
    let write_no_test = Maxwell3dDrawDesc {
        vs_bytecode: &vs,
        gs_bytecode: None,
        fs_bytecode: &fs,
        topology: Maxwell3dTopology::TriangleList,
        vertex_layout: &layout,
        vertex_buffers: &[(0, &verts)],
        cbufs: &[],
        viewport: Maxwell3dViewport::full_target(16, 16).unwrap(),
        scissor: Maxwell3dScissor::full_target(16, 16),
        depth_state: DepthState {
            test_enable: false,
            write_enable: true,
            compare_op: CompareOp::Less,
            ..DepthState::default()
        },
        stencil_state: StencilState::default(),
        blend_state: BlendState::default(),
        rasterizer_state: RasterizerState::default(),
    };
    session.draw_arrays(&write_no_test, 3, 0).unwrap();

    let test_after = Maxwell3dDrawDesc {
        depth_state: DepthState {
            test_enable: true,
            write_enable: false,
            compare_op: CompareOp::Less,
            ..DepthState::default()
        },
        ..write_no_test
    };
    assert_eq!(
        session.draw_arrays(&test_after, 3, 0),
        Err(VkBackendError::RecorderStateViolation(
            "draw_uninitialized_depth"
        ))
    );
    assert_eq!(session.finish().unwrap().error_count, 0);
}

#[test]
fn rtx_upload_color_target_raw_and_invalidate_depth_target() {
    let mut session = new_session(4, 4, PixelFormat::Rgba8Unorm);
    assert_eq!(
        session.upload_color_target_raw(&[0u8; 60]),
        Err(VkBackendError::RecorderStateViolation(
            "color_upload_size_mismatch"
        ))
    );
    let mut pixels = vec![0u8; 4 * 4 * 4];
    pixels[0..4].copy_from_slice(&[11, 22, 33, 255]);
    // Upload from UNDEFINED layout, then again from COLOR_ATTACHMENT_OPTIMAL layout.
    session.upload_color_target_raw(&pixels).unwrap();
    pixels[4..8].copy_from_slice(&[44, 55, 66, 255]);
    session.upload_color_target_raw(&pixels).unwrap();
    let rb = session.readback_rgba().unwrap();
    assert_eq!(&rb[0..8], &[11, 22, 33, 255, 44, 55, 66, 255]);

    // Clear depth, then invalidate_depth_target -> depth test must fail closed.
    session.clear_target(None, Some(1.0)).unwrap();
    session.invalidate_depth_target();
    let vs = vs_passthrough_pos();
    let fs = fs_solid_color(1.0, 0.0, 0.0, 1.0);
    let layout = pos_only_layout();
    let verts = encode_f32s(&[
        -1.0, -1.0, 0.0, 1.0, 3.0, -1.0, 0.0, 1.0, -1.0, 3.0, 0.0, 1.0,
    ]);
    let desc = Maxwell3dDrawDesc {
        vs_bytecode: &vs,
        gs_bytecode: None,
        fs_bytecode: &fs,
        topology: Maxwell3dTopology::TriangleList,
        vertex_layout: &layout,
        vertex_buffers: &[(0, &verts)],
        cbufs: &[],
        viewport: Maxwell3dViewport::full_target(4, 4).unwrap(),
        scissor: Maxwell3dScissor::full_target(4, 4),
        depth_state: DepthState {
            test_enable: true,
            write_enable: false,
            compare_op: CompareOp::Less,
            ..DepthState::default()
        },
        stencil_state: StencilState::default(),
        blend_state: BlendState::default(),
        rasterizer_state: RasterizerState::default(),
    };
    assert_eq!(
        session.draw_arrays(&desc, 3, 0),
        Err(VkBackendError::RecorderStateViolation(
            "draw_uninitialized_depth"
        ))
    );
    assert_eq!(session.finish().unwrap().error_count, 0);
}

#[test]
fn rtx_upload_and_readback_depth_target_f32_round_trip_and_guards() {
    let mut session = new_session(4, 4, PixelFormat::Rgba8Unorm);
    assert_eq!(
        session.readback_depth_f32(),
        Err(VkBackendError::RecorderStateViolation(
            "readback_uninitialized_depth"
        ))
    );
    assert_eq!(
        session.upload_depth_target_f32(&[0u8; 60]),
        Err(VkBackendError::RecorderStateViolation(
            "depth_upload_size_mismatch"
        ))
    );
    let depths: Vec<f32> = (0u16..16u16).map(|i| f32::from(i) / 15.0).collect();
    let depth_bytes = encode_f32s(&depths);
    session.upload_depth_target_f32(&depth_bytes).unwrap();
    let rb = session.readback_depth_f32().unwrap();
    assert_eq!(rb, depth_bytes);

    // Transition out of TRANSFER_SRC_OPTIMAL back into attachment for clear + readback.
    let bar = host_readback_buffer_barrier(ash::vk::Buffer::null(), 64);
    assert_eq!(bar.src_access_mask, ash::vk::AccessFlags::TRANSFER_WRITE);
    assert_eq!(bar.dst_access_mask, ash::vk::AccessFlags::HOST_READ);
    assert_eq!(bar.offset, 0);
    assert_eq!(bar.size, 64);

    session.clear_target(None, Some(0.25)).unwrap();
    let cleared = session.readback_depth_f32().unwrap();
    assert_eq!(&cleared[0..4], &0.25f32.to_le_bytes());
    assert_eq!(session.finish().unwrap().error_count, 0);
}

#[test]
fn rtx_clear_color_rect_clears_subrect_and_fails_closed() {
    let mut session = new_session(4, 4, PixelFormat::Rgba8Unorm);
    assert_eq!(
        session.clear_color_rect(
            [0.0, 1.0, 0.0, 1.0],
            Maxwell3dScissor {
                x: 0,
                y: 0,
                width: 2,
                height: 2,
            }
        ),
        Err(VkBackendError::RecorderStateViolation(
            "clear_rect_uninitialized_target"
        ))
    );
    session.clear_color([1.0, 0.0, 0.0, 1.0]).unwrap();
    // Disjoint clear rects are no-ops rather than invalid_clear_rect aborts.
    assert_eq!(
        session.clear_color_rect(
            [0.0, 1.0, 0.0, 1.0],
            Maxwell3dScissor {
                x: 4,
                y: 0,
                width: 4,
                height: 2,
            }
        ),
        Ok(())
    );
    assert_eq!(
        session.clear_color_rect(
            [0.0, 1.0, 0.0, 1.0],
            Maxwell3dScissor {
                x: 0,
                y: 4,
                width: 2,
                height: 4,
            }
        ),
        Ok(())
    );
    // Exact boundary subrect (2..4, 2..4) succeeds and preserves pixels outside.
    session
        .clear_color_rect(
            [0.0, 1.0, 0.0, 1.0],
            Maxwell3dScissor {
                x: 2,
                y: 2,
                width: 2,
                height: 2,
            },
        )
        .unwrap();
    let rb = session.readback_rgba().unwrap();
    assert_eq!(pixel_at(&rb, 4, 0, 0), [255, 0, 0, 255]);
    assert_eq!(pixel_at(&rb, 4, 1, 2), [255, 0, 0, 255]);
    assert_eq!(pixel_at(&rb, 4, 2, 2), [0, 255, 0, 255]);
    assert_eq!(pixel_at(&rb, 4, 3, 3), [0, 255, 0, 255]);
    assert_eq!(session.finish().unwrap().error_count, 0);
}

#[test]
fn rtx_negative_height_viewport_flips_y_to_top_half() {
    let mut session = new_session(16, 16, PixelFormat::Rgba8Unorm);
    session.clear_color([0.0, 0.0, 0.0, 1.0]).unwrap();
    let vs = vs_passthrough_pos();
    let fs = fs_solid_color(0.0, 1.0, 0.0, 1.0);
    let layout = pos_only_layout();
    // Quad covering x in [-1, 1], y_ndc in [0, 1].
    // With negative-height viewport (y = 16.0, height = -16.0), y_ndc in [0, 1] maps to
    // framebuffer y in [0, 8] (top half) rather than [8, 16] (bottom half).
    let verts = encode_f32s(&[
        -1.0, 0.0, 0.0, 1.0, //
        1.0, 0.0, 0.0, 1.0, //
        1.0, 1.0, 0.0, 1.0, //
        -1.0, 0.0, 0.0, 1.0, //
        1.0, 1.0, 0.0, 1.0, //
        -1.0, 1.0, 0.0, 1.0, //
    ]);
    let desc = Maxwell3dDrawDesc {
        vs_bytecode: &vs,
        gs_bytecode: None,
        fs_bytecode: &fs,
        topology: Maxwell3dTopology::TriangleList,
        vertex_layout: &layout,
        vertex_buffers: &[(0, &verts)],
        cbufs: &[],
        viewport: Maxwell3dViewport {
            x: 0.0,
            y: 16.0,
            width: 16.0,
            height: -16.0,
            min_depth: 0.0,
            max_depth: 1.0,
        },
        scissor: Maxwell3dScissor::full_target(16, 16),
        depth_state: DepthState::default(),
        stencil_state: StencilState::default(),
        blend_state: BlendState::default(),
        rasterizer_state: RasterizerState::default(),
    };
    session.draw_arrays(&desc, 6, 0).unwrap();
    let rb = session.readback_rgba().unwrap();
    assert_eq!(pixel_at(&rb, 16, 8, 2), [0, 255, 0, 255]);
    assert_eq!(pixel_at(&rb, 16, 8, 13), [0, 0, 0, 255]);
    assert_eq!(session.finish().unwrap().error_count, 0);
}

#[test]
fn rtx_typed_integer_rt_clear_draw_and_reconfigure_target() {
    use super::super::formats::Maxwell3dClearColor;

    let ctx = VkHeadlessContext::new(&VkHeadlessConfig {
        require_validation: true,
        extra_instance_extensions: Vec::new(),
        extra_device_extensions: Vec::new(),
        device_name_filter: None,
    })
    .unwrap();
    let policies = PolicySet::resolve(&[], None).effective;
    let cfg = Maxwell3dSessionConfig::from_policy_set_rt(8, 8, MaxwellRtFormat::R32Uint, &policies);
    let mut session = Maxwell3dVkSession::new(ctx, &cfg).unwrap();

    // 1) R32Uint: mismatched clear color types fail closed; Uint clear & FS draw produce exact bits.
    assert_eq!(
        session.clear_target_typed(Some(Maxwell3dClearColor::Float([1.0; 4])), None),
        Err(VkBackendError::RecorderStateViolation(
            "clear_color_type_mismatch"
        ))
    );
    assert_eq!(
        session.clear_target_typed(Some(Maxwell3dClearColor::Sint([-1; 4])), None),
        Err(VkBackendError::RecorderStateViolation(
            "clear_color_type_mismatch"
        ))
    );
    session
        .clear_target_typed(
            Some(Maxwell3dClearColor::Uint([0xDEAD_BEEF, 0, 0, 0])),
            None,
        )
        .unwrap();
    let u32_cleared = session.readback_color_raw().unwrap();
    assert_eq!(u32_cleared.len(), 8 * 8 * 4);
    assert_eq!(&u32_cleared[0..4], &0xDEAD_BEEFu32.to_le_bytes());

    let vs = vs_passthrough_pos();
    let fs_u = fs_const_u32_r0(0x1234_5678);
    let layout = pos_only_layout();
    let verts = fullscreen_triangle_verts();
    let desc_u = Maxwell3dDrawDesc {
        vs_bytecode: &vs,
        gs_bytecode: None,
        fs_bytecode: &fs_u,
        topology: Maxwell3dTopology::TriangleList,
        vertex_layout: &layout,
        vertex_buffers: &[(0, &verts)],
        cbufs: &[],
        viewport: Maxwell3dViewport::full_target(8, 8).unwrap(),
        scissor: Maxwell3dScissor::full_target(8, 8),
        depth_state: DepthState::default(),
        stencil_state: StencilState::default(),
        blend_state: BlendState::default(),
        rasterizer_state: RasterizerState::default(),
    };
    // Blending on integer RT fails closed.
    let mut bad_blend = desc_u;
    bad_blend.blend_state = BlendState::alpha_blend();
    assert_eq!(
        session.draw_arrays(&bad_blend, 3, 0),
        Err(VkBackendError::UnsupportedPacket("blend_on_integer_rt"))
    );
    session.draw_arrays(&desc_u, 3, 0).unwrap();
    let u32_drawn = session.readback_color_raw().unwrap();
    assert_eq!(&u32_drawn[0..4], &0x1234_5678u32.to_le_bytes());
    assert_eq!(session.pipeline_cache_len(), 1);

    // 2) Reconfigure same dims+format is no-op (preserves initialized color target);
    //    format-only reconfigure preserves depth target & pipeline cache;
    //    width-only and height-only resizes recreate depth target cleanly.
    session
        .reconfigure_target(8, 8, MaxwellRtFormat::R32Uint)
        .unwrap();
    assert_eq!(
        &session.readback_color_raw().unwrap()[0..4],
        &0x1234_5678u32.to_le_bytes()
    );
    session.clear_target_typed(None, Some(0.5)).unwrap();
    session
        .reconfigure_target(8, 8, MaxwellRtFormat::R32Sint)
        .unwrap();
    assert_eq!(
        &session.readback_depth_f32().unwrap()[0..4],
        &0.5f32.to_le_bytes()
    );
    assert_eq!(
        session.clear_target_typed(Some(Maxwell3dClearColor::Uint([1; 4])), None),
        Err(VkBackendError::RecorderStateViolation(
            "clear_color_type_mismatch"
        ))
    );
    session
        .clear_target_typed(Some(Maxwell3dClearColor::Sint([-42, 0, 0, 0])), None)
        .unwrap();
    let i32_cleared = session.readback_color_raw().unwrap();
    assert_eq!(&i32_cleared[0..4], &(-42i32).to_le_bytes());
    let fs_s = fs_const_u32_r0((-123_456i32).cast_unsigned());
    let desc_s = Maxwell3dDrawDesc {
        fs_bytecode: &fs_s,
        ..desc_u
    };
    session.draw_arrays(&desc_s, 3, 0).unwrap();
    let i32_drawn = session.readback_color_raw().unwrap();
    assert_eq!(&i32_drawn[0..4], &(-123_456i32).to_le_bytes());
    assert_eq!(session.pipeline_cache_len(), 2);

    // Width-only resize (8x8 -> 4x8) and height-only resize (4x8 -> 4x4) resize depth target.
    session
        .reconfigure_target(4, 8, MaxwellRtFormat::R32Sint)
        .unwrap();
    session.clear_target_typed(None, Some(0.25)).unwrap();
    assert_eq!(session.readback_depth_f32().unwrap().len(), 4 * 8 * 4);
    session
        .reconfigure_target(4, 4, MaxwellRtFormat::R32Sint)
        .unwrap();
    session.clear_target_typed(None, Some(0.75)).unwrap();
    assert_eq!(session.readback_depth_f32().unwrap().len(), 4 * 4 * 4);

    // 3) Reconfigure across 1B/2B/8B/16B formats + resize + upload/readback round-trip.
    for (fmt, expected_len) in [
        (MaxwellRtFormat::R8Unorm, 4 * 4),
        (MaxwellRtFormat::R5G6B5Unorm, 4 * 4 * 2),
        (MaxwellRtFormat::R16G16B16A16Float, 4 * 4 * 8),
        (MaxwellRtFormat::R32G32B32A32Float, 4 * 4 * 16),
    ] {
        session.reconfigure_target(4, 4, fmt).unwrap();
        session
            .clear_target_typed(Some(Maxwell3dClearColor::Float([1.0, 0.0, 0.0, 1.0])), None)
            .unwrap();
        let raw = session.readback_color_raw().unwrap();
        assert_eq!(raw.len(), expected_len);
        session.upload_color_target_raw(&raw).unwrap();
        assert_eq!(session.readback_color_raw().unwrap(), raw);
    }
    // Invalid resize fails closed and leaves live target intact.
    assert!(
        session
            .reconfigure_target(0, 4, MaxwellRtFormat::R8Unorm)
            .is_err()
    );
    assert_eq!(session.readback_color_raw().unwrap().len(), 4 * 4 * 16);
    assert_eq!(session.pipeline_cache_len(), 2);
    assert_eq!(session.finish().unwrap().error_count, 0);
}

#[test]
fn rtx_w14_upload_readback_stencil_u8_and_guards() {
    let mut session = new_session(4, 4, PixelFormat::Rgba8Unorm);
    assert_eq!(
        session.readback_stencil_u8(),
        Err(VkBackendError::RecorderStateViolation(
            "readback_uninitialized_stencil"
        ))
    );
    assert_eq!(
        session.upload_stencil_target_u8(&[0u8; 15]),
        Err(VkBackendError::RecorderStateViolation(
            "stencil_upload_size_mismatch"
        ))
    );

    session.clear_color([0.0, 0.0, 0.0, 1.0]).unwrap();
    let vs = vs_passthrough_pos();
    let fs = fs_solid_color(1.0, 0.0, 0.0, 1.0);
    let layout = pos_only_layout();
    let verts = fullscreen_triangle_verts();
    let stencil_desc = Maxwell3dDrawDesc {
        vs_bytecode: &vs,
        gs_bytecode: None,
        fs_bytecode: &fs,
        topology: Maxwell3dTopology::TriangleList,
        vertex_layout: &layout,
        vertex_buffers: &[(0, &verts)],
        cbufs: &[],
        viewport: Maxwell3dViewport::full_target(4, 4).unwrap(),
        scissor: Maxwell3dScissor::full_target(4, 4),
        depth_state: DepthState::default(),
        stencil_state: StencilState {
            enable: true,
            front: StencilFaceState {
                compare_op: CompareOp::Equal,
                reference: 0x2A,
                ..StencilFaceState::default()
            },
            back: StencilFaceState::default(),
        },
        blend_state: BlendState::default(),
        rasterizer_state: RasterizerState::default(),
    };
    assert_eq!(
        session.draw_arrays(&stencil_desc, 3, 0),
        Err(VkBackendError::RecorderStateViolation(
            "draw_uninitialized_stencil"
        ))
    );

    let stencil_in: Vec<u8> = (0u8..16).map(|i| i.wrapping_mul(11)).collect();
    session.upload_stencil_target_u8(&stencil_in).unwrap();
    assert_eq!(session.readback_stencil_u8().unwrap(), stencil_in);

    session.invalidate_depth_target();
    assert_eq!(
        session.readback_stencil_u8(),
        Err(VkBackendError::RecorderStateViolation(
            "readback_uninitialized_stencil"
        ))
    );

    let report = session.finish().unwrap();
    assert_eq!(report.error_count, 0);
    assert_eq!(report.warning_count, 0);
}

#[test]
fn rtx_w14_delta_depth_format_pipeline_key_and_upload_readback_guards() {
    let vs = vs_passthrough_pos();
    let fs = fs_solid_color(1.0, 0.0, 0.0, 1.0);
    let layout = pos_only_layout();
    let limits = test_device_limits();
    let tcfg = viberden_shader::TranslateConfig::default();
    let k32 = compute_pipeline_key(
        &vs,
        &fs,
        &[Some(MaxwellRtFormat::A8B8G8R8Unorm)],
        MaxwellDepthFormat::D32SfloatS8Uint,
        Maxwell3dTopology::TriangleList,
        &layout,
        DepthState::default(),
        StencilState::default(),
        &[BlendState::default()],
        &RasterizerState::default(),
        &limits,
        &tcfg,
    )
    .unwrap();
    let k24 = compute_pipeline_key(
        &vs,
        &fs,
        &[Some(MaxwellRtFormat::A8B8G8R8Unorm)],
        MaxwellDepthFormat::D24UnormS8Uint,
        Maxwell3dTopology::TriangleList,
        &layout,
        DepthState::default(),
        StencilState::default(),
        &[BlendState::default()],
        &RasterizerState::default(),
        &limits,
        &tcfg,
    )
    .unwrap();
    assert_ne!(k32, k24);

    // On D32 session, u24 upload/readback fail closed with depth_format_mismatch.
    let mut session = new_session(2, 2, PixelFormat::Rgba8Unorm);
    assert_eq!(
        session.upload_depth_target_u24(&[0u8; 16]),
        Err(VkBackendError::RecorderStateViolation(
            "depth_format_mismatch"
        ))
    );
    assert_eq!(
        session.readback_depth_u24(),
        Err(VkBackendError::RecorderStateViolation(
            "depth_format_mismatch"
        ))
    );

    // Reconfigure in-place to D24UnormS8Uint: f32 upload/readback fail closed, u24 masks top byte.
    session
        .reconfigure_target_with_depth(
            2,
            2,
            MaxwellRtFormat::A8B8G8R8Unorm,
            MaxwellDepthFormat::D24UnormS8Uint,
        )
        .unwrap();
    assert_eq!(session.depth_reconfigure_count(), 1);
    assert_eq!(
        session.upload_depth_target_f32(&[0u8; 16]),
        Err(VkBackendError::RecorderStateViolation(
            "depth_format_mismatch"
        ))
    );
    assert_eq!(
        session.readback_depth_f32(),
        Err(VkBackendError::RecorderStateViolation(
            "depth_format_mismatch"
        ))
    );
    let dirty_u24: Vec<u8> = [0xFF00_0000u32, 0xAB00_0001, 0xCD80_0000, 0xEEFF_FFFF]
        .iter()
        .flat_map(|w| w.to_le_bytes())
        .collect();
    session.upload_depth_target_u24(&dirty_u24).unwrap();
    let rb = session.readback_depth_u24().unwrap();
    let words: Vec<u32> = rb
        .as_chunks::<4>()
        .0
        .iter()
        .map(|c| u32::from_le_bytes(*c))
        .collect();
    assert_eq!(
        words,
        vec![0x0000_0000, 0x0000_0001, 0x0080_0000, 0x00FF_FFFF]
    );

    let report = session.finish().unwrap();
    assert_eq!(report.error_count, 0);
    assert_eq!(report.warning_count, 0);
}

#[test]
fn rtx_w15_mrt_reconfigure_and_pipeline_key_bounds() {
    let vs = vs_passthrough_pos();
    let fs = fs_solid_color(1.0, 0.0, 0.0, 1.0);
    let layout = pos_only_layout();
    let limits = test_device_limits();
    let cfg = viberden_shader::TranslateConfig::default();

    assert_eq!(
        compute_pipeline_key(
            &vs,
            &fs,
            &[],
            MaxwellDepthFormat::D32SfloatS8Uint,
            Maxwell3dTopology::TriangleList,
            &layout,
            DepthState::default(),
            StencilState::default(),
            &[],
            &RasterizerState::default(),
            &limits,
            &cfg,
        ),
        Err(VkBackendError::RecorderStateViolation(
            "invalid_color_attachment_count"
        ))
    );
    assert_eq!(
        compute_pipeline_key(
            &vs,
            &fs,
            &[Some(MaxwellRtFormat::A8B8G8R8Unorm); 9],
            MaxwellDepthFormat::D32SfloatS8Uint,
            Maxwell3dTopology::TriangleList,
            &layout,
            DepthState::default(),
            StencilState::default(),
            &[BlendState::default(); 9],
            &RasterizerState::default(),
            &limits,
            &cfg,
        ),
        Err(VkBackendError::RecorderStateViolation(
            "invalid_color_attachment_count"
        ))
    );
    assert_eq!(
        compute_pipeline_key(
            &vs,
            &fs,
            &[Some(MaxwellRtFormat::A8B8G8R8Unorm); 2],
            MaxwellDepthFormat::D32SfloatS8Uint,
            Maxwell3dTopology::TriangleList,
            &layout,
            DepthState::default(),
            StencilState::default(),
            &[BlendState::default(); 1],
            &RasterizerState::default(),
            &limits,
            &cfg,
        ),
        Err(VkBackendError::RecorderStateViolation(
            "invalid_color_attachment_count"
        ))
    );
    assert!(
        compute_pipeline_key(
            &vs,
            &fs,
            &[Some(MaxwellRtFormat::A8B8G8R8Unorm); 8],
            MaxwellDepthFormat::D32SfloatS8Uint,
            Maxwell3dTopology::TriangleList,
            &layout,
            DepthState::default(),
            StencilState::default(),
            &[BlendState::default(); 8],
            &RasterizerState::default(),
            &limits,
            &cfg,
        )
        .is_ok()
    );

    let mut session = new_session(2, 2, PixelFormat::Rgba8Unorm);
    assert_eq!(
        session.reconfigure_targets(2, 2, &[], None),
        Err(VkBackendError::RecorderStateViolation("invalid_mrt_count"))
    );
    assert_eq!(
        session.reconfigure_targets(2, 2, &[MaxwellRtFormat::A8B8G8R8Unorm; 9], None),
        Err(VkBackendError::RecorderStateViolation("invalid_mrt_count"))
    );
    assert!(
        session
            .reconfigure_targets(2, 2, &[MaxwellRtFormat::A8B8G8R8Unorm; 8], None)
            .is_ok()
    );
    session.device_limits.max_color_attachments = 2;
    assert!(
        session
            .reconfigure_targets(2, 2, &[MaxwellRtFormat::A8B8G8R8Unorm; 2], None)
            .is_ok()
    );
    assert_eq!(
        session.reconfigure_targets(2, 2, &[MaxwellRtFormat::A8B8G8R8Unorm; 3], None),
        Err(VkBackendError::UnsupportedDeviceFeature(
            "maxwell3d_max_color_attachments_exceeded"
        ))
    );
    let report = session.finish().unwrap();
    assert_eq!(report.error_count, 0);
    assert_eq!(report.warning_count, 0);
}

fn assert_emulated_d24_depth_sample(
    session: &mut Maxwell3dVkSession,
    vs: &[u8],
    fs: &[u8],
    layout: &Maxwell3dVertexLayout,
    depth_val: f32,
) {
    let expected_z24 = f32_to_z24(depth_val);
    let verts: Vec<u8> = [
        -1.0_f32, -1.0, depth_val, 1.0, //
        3.0, -1.0, depth_val, 1.0, //
        -1.0, 3.0, depth_val, 1.0, //
    ]
    .iter()
    .flat_map(|v| v.to_le_bytes())
    .collect();
    let vbs = [(0, verts.as_slice())];
    let make_desc = |ds: DepthState| Maxwell3dDrawDesc {
        vs_bytecode: vs,
        gs_bytecode: None,
        fs_bytecode: fs,
        topology: Maxwell3dTopology::TriangleList,
        vertex_layout: layout,
        vertex_buffers: &vbs,
        cbufs: &[],
        viewport: Maxwell3dViewport::full_target(4, 4).unwrap(),
        scissor: Maxwell3dScissor::full_target(4, 4),
        depth_state: ds,
        stencil_state: StencilState::default(),
        blend_state: BlendState::default(),
        rasterizer_state: RasterizerState::default(),
    };
    let ds_equal = DepthState {
        test_enable: true,
        write_enable: false,
        compare_op: CompareOp::Equal,
        ..DepthState::default()
    };
    let ds_less = DepthState {
        test_enable: true,
        write_enable: false,
        compare_op: CompareOp::Less,
        ..DepthState::default()
    };
    let ds_write = DepthState {
        test_enable: true,
        write_enable: true,
        compare_op: CompareOp::Always,
        ..DepthState::default()
    };

    // Clear to depth_val (quantized in clear_target_typed) -> EQUAL must pass all 16 px.
    session
        .clear_target_typed(
            Some(Maxwell3dClearColor::Float([0.0, 0.0, 0.0, 1.0])),
            Some(depth_val),
        )
        .unwrap();
    session.draw_arrays(&make_desc(ds_equal), 3, 0).unwrap();
    let eq_rgba = session.readback_rgba().unwrap();
    assert!(
        eq_rgba
            .as_chunks::<4>()
            .0
            .iter()
            .all(|px| *px == [255, 0, 0, 255]),
        "EQUAL failed at depth={depth_val}"
    );

    // Clear to depth_val -> LESS must reject all 16 px.
    session
        .clear_target_typed(
            Some(Maxwell3dClearColor::Float([0.0, 0.0, 0.0, 1.0])),
            Some(depth_val),
        )
        .unwrap();
    session.draw_arrays(&make_desc(ds_less), 3, 0).unwrap();
    let lt_rgba = session.readback_rgba().unwrap();
    assert!(
        lt_rgba
            .as_chunks::<4>()
            .0
            .iter()
            .all(|px| *px == [0, 0, 0, 255]),
        "LESS unexpectedly passed at depth={depth_val}"
    );

    // Write via fragment shader FragDepth quantization -> readback_depth_u24 bit-exact.
    session
        .clear_target_typed(
            Some(Maxwell3dClearColor::Float([0.0, 0.0, 0.0, 1.0])),
            Some(0.0),
        )
        .unwrap();
    session.draw_arrays(&make_desc(ds_write), 3, 0).unwrap();
    let rb = session.readback_depth_u24().unwrap();
    for (idx, chunk) in rb.as_chunks::<4>().0.iter().enumerate() {
        assert_eq!(
            u32::from_le_bytes(*chunk),
            expected_z24,
            "readback_depth_u24 mismatch at depth={depth_val} px={idx}"
        );
    }
}

#[test]
fn rtx_d14_1_emulated_d24_prefetch_clear_quantization_and_upload_guards() {
    let ctx = VkHeadlessContext::new_with_d24_unorm_s8(
        &VkHeadlessConfig {
            require_validation: true,
            extra_instance_extensions: Vec::new(),
            extra_device_extensions: Vec::new(),
            device_name_filter: None,
        },
        false,
    )
    .unwrap();
    assert!(!ctx.d24_unorm_s8_supported());
    assert!(ctx.d32_sfloat_s8_supported());

    let policies = PolicySet::resolve(&[], Some("async_pipeline_compile=graphics")).effective;
    let cfg =
        Maxwell3dSessionConfig::from_policy_set_rt(4, 4, MaxwellRtFormat::A8B8G8R8Unorm, &policies);
    let mut session = Maxwell3dVkSession::new(ctx, &cfg).unwrap();
    assert!(!session.is_d24_emulated_via_d32());
    assert_eq!(session.d24_emulated_via_d32_count(), 0);
    assert_eq!(session.depth_fallback_logs(), &[] as &[String]);

    let vs = vs_passthrough_pos();
    let fs = fs_solid_color(1.0, 0.0, 0.0, 1.0);
    let layout = pos_only_layout();
    let ds_equal = DepthState {
        test_enable: true,
        write_enable: false,
        compare_op: CompareOp::Equal,
        ..DepthState::default()
    };

    // 1) Prefetch a D24 pipeline BEFORE depth_target is reconfigured to D24 (exercises
    //    PipelineCompilePool::prefetch + worker_loop resolving emulated D24 contract).
    session
        .prefetch_pipeline(PipelineCompileRequest {
            vs_bytecode: vs.clone(),
            gs_bytecode: None,
            fs_bytecode: fs.clone(),
            target_format: MaxwellRtFormat::A8B8G8R8Unorm,
            depth_format: MaxwellDepthFormat::D24UnormS8Uint,
            topology: Maxwell3dTopology::TriangleList,
            vertex_layout: layout.clone(),
            depth_state: ds_equal,
            stencil_state: StencilState::default(),
            blend_state: BlendState::default(),
            rasterizer_state: RasterizerState::default(),
        })
        .unwrap();
    let deadline = Instant::now() + Duration::from_secs(5);
    while session.async_prefetches_completed() == 0 && Instant::now() < deadline {
        thread::sleep(Duration::from_millis(5));
    }
    assert_eq!(session.async_prefetches_completed(), 1);

    // 2) Reconfigure to D24UnormS8Uint -> emulated via D32_SFLOAT_S8_UINT + observability.
    session
        .reconfigure_target_with_depth(
            4,
            4,
            MaxwellRtFormat::A8B8G8R8Unorm,
            MaxwellDepthFormat::D24UnormS8Uint,
        )
        .unwrap();
    assert!(session.is_d24_emulated_via_d32());
    assert_eq!(session.d24_emulated_via_d32_count(), 1);
    assert_eq!(
        session.depth_fallback_logs(),
        &[String::from(DEPTH_FALLBACK_D24_VIA_D32_LOG)]
    );
    assert_eq!(
        session.depth_target.as_ref().unwrap().vk_format,
        vk::Format::D32_SFLOAT_S8_UINT
    );
    let session_dbg = format!("{session:?}");
    assert!(session_dbg.contains("d24_emulated_via_d32: true"));
    assert!(session_dbg.contains("D32_SFLOAT_S8_UINT"));

    // 3) Upload guard: expected + 1 and expected - 1 bytes MUST fail closed with
    //    depth_upload_size_mismatch (no silent trailing-byte truncation).
    assert_eq!(
        session.upload_depth_target_u24(&[0u8; 4 * 4 * 4 + 1]),
        Err(VkBackendError::RecorderStateViolation(
            "depth_upload_size_mismatch"
        ))
    );
    assert_eq!(
        session.upload_depth_target_u24(&[0u8; 4 * 4 * 4 - 1]),
        Err(VkBackendError::RecorderStateViolation(
            "depth_upload_size_mismatch"
        ))
    );

    // 4) Non-power-of-2 depths (0.3, 1/3, 1.0, 0.5): clear_target_typed + EQUAL (hits
    //    prefetched pipeline on first sample) + LESS + readback_depth_u24 exact round-trip.
    for depth_val in [0.3_f32, 1.0_f32 / 3.0_f32, 1.0_f32, 0.5_f32] {
        assert_emulated_d24_depth_sample(&mut session, &vs, &fs, &layout, depth_val);
    }
    assert!(session.pipeline_cache_hits() >= 4);

    // 5) Resize in D24 increments count while keeping fallback log deduplicated at 1 entry;
    //    switching back to D32 flips is_d24_emulated_via_d32 to false while retaining count/log.
    session
        .reconfigure_target_with_depth(
            2,
            2,
            MaxwellRtFormat::A8B8G8R8Unorm,
            MaxwellDepthFormat::D24UnormS8Uint,
        )
        .unwrap();
    assert!(session.is_d24_emulated_via_d32());
    assert_eq!(session.d24_emulated_via_d32_count(), 2);
    assert_eq!(session.depth_fallback_logs().len(), 1);

    session
        .reconfigure_target_with_depth(
            2,
            2,
            MaxwellRtFormat::A8B8G8R8Unorm,
            MaxwellDepthFormat::D32SfloatS8Uint,
        )
        .unwrap();
    assert!(!session.is_d24_emulated_via_d32());
    assert_eq!(session.d24_emulated_via_d32_count(), 2);
    assert_eq!(session.depth_fallback_logs().len(), 1);

    let report = session.finish().unwrap();
    assert_eq!(report.error_count, 0);
    assert_eq!(report.warning_count, 0);
}

#[test]
fn rtx_w22b_mandated_early_z_red_depth_pass_vs_fail() {
    let ctx = VkHeadlessContext::new(&VkHeadlessConfig {
        require_validation: true,
        extra_instance_extensions: Vec::new(),
        extra_device_extensions: Vec::new(),
        device_name_filter: None,
    })
    .unwrap();
    let policies = PolicySet::resolve(&[], None).effective;
    let cfg = Maxwell3dSessionConfig::from_policy_set(4, 4, PixelFormat::Rgba8Unorm, &policies);
    let mut session = Maxwell3dVkSession::new(ctx, &cfg).unwrap();
    session.clear_target(Some([0.0; 4]), Some(0.5)).unwrap();

    let ldc64_r0 = (0xEF90u64 << 48) | (5u64 << 48) | PRED_PT | (0x10u64 << 20) | (255u64 << 8);
    let fs_red = build_stream(
        MaxwellHeader::synthetic_fragment(&[], 0xF, false),
        &[
            ldc64_r0,
            enc_mov32i(2, 1),
            0xEBF9_0000_0007_0002u64, // @PT RED.E.ADD.U32 [R0], R2
            enc_mov32i(0, 1.0_f32.to_bits()),
            enc_mov32i(1, 0.0_f32.to_bits()),
            enc_mov32i(2, 0.0_f32.to_bits()),
            enc_mov32i(3, 1.0_f32.to_bits()),
            enc_exit(),
        ],
    );
    let vs = vs_passthrough_pos();
    let layout = pos_only_layout();
    let mut cbuf0 = vec![0u8; 32];
    cbuf0[16..24].copy_from_slice(&0x10000u64.to_le_bytes());
    let ssbo_binding = viberden_shader::ssbo_descriptor_binding(ShaderStage::Fragment, 0);
    let ssbo_zero = vec![0u8; 64];

    let depth_less = DepthState {
        test_enable: true,
        write_enable: false,
        compare_op: CompareOp::Less,
        ..DepthState::default()
    };
    let early_z_rast = RasterizerState {
        mandated_early_z: true,
        ..RasterizerState::default()
    };

    // Draw 1: z = 0.75 > 0.5 (depth test fails) -> early-Z MUST suppress RED (counter == 0).
    let verts_fail = w22b_fullscreen_tri_at_z(0.75);
    let desc_fail = Maxwell3dDrawDesc {
        vs_bytecode: &vs,
        gs_bytecode: None,
        fs_bytecode: &fs_red,
        topology: Maxwell3dTopology::TriangleList,
        vertex_layout: &layout,
        vertex_buffers: &[(0, &verts_fail)],
        cbufs: &[(ShaderStage::Fragment, 0, &cbuf0)],
        viewport: Maxwell3dViewport::full_target(4, 4).unwrap(),
        scissor: Maxwell3dScissor::full_target(4, 4),
        depth_state: depth_less,
        stencil_state: StencilState::default(),
        blend_state: BlendState::default(),
        rasterizer_state: early_z_rast,
    };
    let rb_fail = session
        .draw_arrays_instanced_mrt_with_ssbos(
            &desc_fail,
            &[],
            &[(ShaderStage::Fragment, ssbo_binding, &ssbo_zero)],
            3,
            1,
            0,
            0,
        )
        .unwrap();
    let count_fail = u32::from_le_bytes(rb_fail[0].1[0..4].try_into().unwrap());
    assert_eq!(count_fail, 0, "early-Z depth fail must suppress RED");

    // Draw 2: z = 0.25 < 0.5 (depth test passes) -> RED MUST execute for all 16 fragments.
    let verts_pass = w22b_fullscreen_tri_at_z(0.25);
    let desc_pass = Maxwell3dDrawDesc {
        vertex_buffers: &[(0, &verts_pass)],
        ..desc_fail
    };
    let rb_pass = session
        .draw_arrays_instanced_mrt_with_ssbos(
            &desc_pass,
            &[],
            &[(ShaderStage::Fragment, ssbo_binding, &rb_fail[0].1)],
            3,
            1,
            0,
            0,
        )
        .unwrap();
    let count_pass = u32::from_le_bytes(rb_pass[0].1[0..4].try_into().unwrap());
    assert_eq!(
        count_pass, 16,
        "early-Z depth pass must execute RED for all 16 fragments"
    );
    session.finish().unwrap();
}

#[test]
fn record_d24_early_z_unquantized_fallback_counts_and_dedups_log() {
    use super::super::target_io::{
        DEPTH_FALLBACK_D24_EARLY_Z_UNQUANTIZED_LOG, DEPTH_FALLBACK_D24_VIA_D32_LOG,
        record_d24_early_z_unquantized_fallback,
    };
    let ds_off = DepthState::default();
    let ds_test = DepthState {
        test_enable: true,
        ..ds_off
    };
    let ds_write = DepthState {
        write_enable: true,
        ..ds_off
    };
    let rs_default = RasterizerState::default();
    let rs_early_z = RasterizerState {
        mandated_early_z: true,
        ..rs_default
    };
    let rs_early_z_discard = RasterizerState {
        rasterizer_discard_enable: true,
        mandated_early_z: true,
        ..rs_default
    };

    let mut count = 0u64;
    let mut logs = vec![String::from(DEPTH_FALLBACK_D24_VIA_D32_LOG)];

    // Negative cases must not increment count or append log.
    record_d24_early_z_unquantized_fallback(false, ds_test, &rs_early_z, &mut count, &mut logs);
    record_d24_early_z_unquantized_fallback(true, ds_off, &rs_early_z, &mut count, &mut logs);
    record_d24_early_z_unquantized_fallback(
        true,
        ds_test,
        &rs_early_z_discard,
        &mut count,
        &mut logs,
    );
    record_d24_early_z_unquantized_fallback(true, ds_test, &rs_default, &mut count, &mut logs);
    assert_eq!(count, 0);
    assert_eq!(logs.len(), 1);

    // Positive cases increment count and append canonical log exactly once (deduplicated).
    record_d24_early_z_unquantized_fallback(true, ds_test, &rs_early_z, &mut count, &mut logs);
    assert_eq!(count, 1);
    assert_eq!(logs.len(), 2);
    assert_eq!(logs[1], DEPTH_FALLBACK_D24_EARLY_Z_UNQUANTIZED_LOG);

    record_d24_early_z_unquantized_fallback(true, ds_write, &rs_early_z, &mut count, &mut logs);
    assert_eq!(count, 2);
    assert_eq!(logs.len(), 2);

    // Exercise Maxwell3dVkSession::d24_early_z_unquantized_fallback_count getter (0 -> 2).
    let vk_cfg = VkHeadlessConfig {
        require_validation: true,
        extra_instance_extensions: Vec::new(),
        extra_device_extensions: Vec::new(),
        device_name_filter: None,
    };
    let ctx = VkHeadlessContext::new_with_d24_unorm_s8(&vk_cfg, false).unwrap();
    let policies = PolicySet::resolve(&[], None).effective;
    let mut scfg =
        Maxwell3dSessionConfig::from_policy_set(1, 1, PixelFormat::Rgba8Unorm, &policies);
    scfg.depth_format = MaxwellDepthFormat::D24UnormS8Uint;
    let mut session = Maxwell3dVkSession::new(ctx, &scfg).unwrap();
    assert_eq!(session.d24_early_z_unquantized_fallback_count(), 0);
    let vs = vs_passthrough_pos();
    let fs = fs_solid_color(1.0, 0.0, 0.0, 1.0);
    let layout = pos_only_layout();
    let _ = session
        .get_or_compile_pipeline(
            &vs,
            None,
            None,
            &fs,
            Maxwell3dTopology::TriangleList,
            &layout,
            ds_test,
            StencilState::default(),
            &[BlendState::default()],
            &rs_early_z,
        )
        .unwrap();
    let _ = session
        .get_or_compile_pipeline(
            &vs,
            None,
            None,
            &fs,
            Maxwell3dTopology::TriangleList,
            &layout,
            ds_write,
            StencilState::default(),
            &[BlendState::default()],
            &rs_early_z,
        )
        .unwrap();
    assert_eq!(session.d24_early_z_unquantized_fallback_count(), 2);
    assert!(
        session
            .depth_fallback_logs()
            .iter()
            .any(|l| l == DEPTH_FALLBACK_D24_EARLY_Z_UNQUANTIZED_LOG)
    );
    assert_eq!(session.finish().unwrap().error_count, 0);
}

#[test]
fn rtx_w22b_mandated_early_z_red_on_emulated_d24_via_d32() {
    let vk_cfg = VkHeadlessConfig {
        require_validation: true,
        extra_instance_extensions: Vec::new(),
        extra_device_extensions: Vec::new(),
        device_name_filter: None,
    };
    let ctx = VkHeadlessContext::new_with_d24_unorm_s8(&vk_cfg, false).unwrap();
    let policies = PolicySet::resolve(&[], None).effective;
    let mut cfg = Maxwell3dSessionConfig::from_policy_set(1, 1, PixelFormat::Rgba8Unorm, &policies);
    cfg.depth_format = MaxwellDepthFormat::D24UnormS8Uint;
    let mut session = Maxwell3dVkSession::new(ctx, &cfg).unwrap();
    assert!(session.is_d24_emulated_via_d32());
    assert_eq!(session.d24_early_z_unquantized_fallback_count(), 0);
    session.clear_target(Some([0.0; 4]), Some(0.5)).unwrap();

    let ldc64_r0 = (0xEF90u64 << 48) | (5u64 << 48) | PRED_PT | (0x10u64 << 20) | (255u64 << 8);
    let fs_red = build_stream(
        MaxwellHeader::synthetic_fragment(&[], 0xF, false),
        &[
            ldc64_r0,
            enc_mov32i(2, 1),
            0xEBF9_0000_0007_0002u64, // @PT RED.E.ADD.U32 [R0], R2
            enc_mov32i(0, 1.0_f32.to_bits()),
            enc_mov32i(1, 0.0_f32.to_bits()),
            enc_mov32i(2, 0.0_f32.to_bits()),
            enc_mov32i(3, 1.0_f32.to_bits()),
            enc_exit(),
        ],
    );
    let vs = vs_passthrough_pos();
    let layout = pos_only_layout();
    let mut cbuf0 = vec![0u8; 32];
    cbuf0[16..24].copy_from_slice(&0x10000u64.to_le_bytes());
    let ssbo_binding = viberden_shader::ssbo_descriptor_binding(ShaderStage::Fragment, 0);
    let ssbo_zero = vec![0u8; 64];

    let depth_less = DepthState {
        test_enable: true,
        write_enable: false,
        compare_op: CompareOp::Less,
        ..DepthState::default()
    };
    let early_z_rast = RasterizerState {
        mandated_early_z: true,
        ..RasterizerState::default()
    };

    // Draw 1: z = 0.75 > 0.5 (depth test fails) -> early-Z MUST suppress RED (counter == 0).
    let verts_fail = w22b_fullscreen_tri_at_z(0.75);
    let desc_fail = Maxwell3dDrawDesc {
        vs_bytecode: &vs,
        gs_bytecode: None,
        fs_bytecode: &fs_red,
        topology: Maxwell3dTopology::TriangleList,
        vertex_layout: &layout,
        vertex_buffers: &[(0, &verts_fail)],
        cbufs: &[(ShaderStage::Fragment, 0, &cbuf0)],
        viewport: Maxwell3dViewport::full_target(1, 1).unwrap(),
        scissor: Maxwell3dScissor::full_target(1, 1),
        depth_state: depth_less,
        stencil_state: StencilState::default(),
        blend_state: BlendState::default(),
        rasterizer_state: early_z_rast,
    };
    let rb_fail = session
        .draw_arrays_instanced_mrt_with_ssbos(
            &desc_fail,
            &[],
            &[(ShaderStage::Fragment, ssbo_binding, &ssbo_zero)],
            3,
            1,
            0,
            0,
        )
        .unwrap();
    assert_eq!(
        u32::from_le_bytes(rb_fail[0].1[0..4].try_into().unwrap()),
        0,
        "early-Z depth fail on emulated D24 must suppress RED"
    );

    // Draw 2: z = 0.25 < 0.5 (depth test passes) -> RED MUST execute once on 1x1 target (counter == 1).
    let verts_pass = w22b_fullscreen_tri_at_z(0.25);
    let desc_pass = Maxwell3dDrawDesc {
        vertex_buffers: &[(0, &verts_pass)],
        ..desc_fail
    };
    let rb_pass = session
        .draw_arrays_instanced_mrt_with_ssbos(
            &desc_pass,
            &[],
            &[(ShaderStage::Fragment, ssbo_binding, &rb_fail[0].1)],
            3,
            1,
            0,
            0,
        )
        .unwrap();
    assert_eq!(
        u32::from_le_bytes(rb_pass[0].1[0..4].try_into().unwrap()),
        1,
        "early-Z depth pass on emulated D24 must execute RED"
    );
    assert!(session.d24_early_z_unquantized_fallback_count() >= 1);
    assert!(
        session
            .depth_fallback_logs()
            .iter()
            .any(|l| l == DEPTH_FALLBACK_D24_EARLY_Z_UNQUANTIZED_LOG)
    );
    assert_eq!(session.finish().unwrap().error_count, 0);
}

#[test]
fn rtx_w25a_msaa_4x_draw_and_resolve() {
    use crate::Maxwell3dSampleCount;

    let ctx = VkHeadlessContext::new(&VkHeadlessConfig {
        require_validation: true,
        extra_instance_extensions: Vec::new(),
        extra_device_extensions: Vec::new(),
        device_name_filter: None,
    })
    .unwrap();
    // Per-format MSAA check skips 1x and rejects unsupported format for 4x ([B3]).
    assert!(
        crate::maxwell_3d_state::verify_msaa_image_format_sample_count(
            &ctx,
            vk::Format::UNDEFINED,
            vk::ImageUsageFlags::COLOR_ATTACHMENT,
            Maxwell3dSampleCount::S1,
        )
        .is_ok()
    );
    assert!(
        crate::maxwell_3d_state::verify_msaa_image_format_sample_count(
            &ctx,
            vk::Format::UNDEFINED,
            vk::ImageUsageFlags::COLOR_ATTACHMENT,
            Maxwell3dSampleCount::S4,
        )
        .is_err()
    );
    let policies = PolicySet::resolve(&[], None).effective;
    let cfg = Maxwell3dSessionConfig::from_policy_set(8, 8, PixelFormat::Rgba8Unorm, &policies)
        .with_sample_count(Maxwell3dSampleCount::S4);
    let mut session = Maxwell3dVkSession::new(ctx, &cfg).unwrap();
    assert_eq!(session.sample_count(), Maxwell3dSampleCount::S4);

    // Direct buffer-to-MSAA transfers fail closed per Vulkan VUID.
    assert_eq!(
        session.upload_color_target_raw(&[0u8; 8 * 8 * 4]),
        Err(VkBackendError::UnsupportedPacket(
            "msaa_direct_transfer_unsupported"
        ))
    );
    assert_eq!(
        session.upload_depth_target_f32(&[0u8; 8 * 8 * 4]),
        Err(VkBackendError::UnsupportedPacket(
            "msaa_direct_transfer_unsupported"
        ))
    );
    assert_eq!(
        session.upload_stencil_target_u8(&[0u8; 8 * 8]),
        Err(VkBackendError::UnsupportedPacket(
            "msaa_direct_transfer_unsupported"
        ))
    );
    assert_eq!(
        session.readback_depth_f32(),
        Err(VkBackendError::UnsupportedPacket(
            "msaa_direct_transfer_unsupported"
        ))
    );
    assert_eq!(
        session.readback_stencil_u8(),
        Err(VkBackendError::UnsupportedPacket(
            "msaa_direct_transfer_unsupported"
        ))
    );

    // Draw a diagonal half-screen white triangle onto a black 8x8 4x MSAA target:
    // (-1, -1) -> (1, 1) diagonal bisects every diagonal pixel (x == y) with partial coverage.
    let vs = vs_passthrough_pos();
    let fs = fs_solid_color(1.0, 1.0, 1.0, 1.0);
    let layout = pos_only_layout();
    let verts: Vec<u8> = [
        -1.0_f32, -1.0, 0.0, 1.0, // top-left
        1.0, 1.0, 0.0, 1.0, // bottom-right
        -1.0, 1.0, 0.0, 1.0, // bottom-left
    ]
    .iter()
    .flat_map(|f| f.to_le_bytes())
    .collect();
    let desc = Maxwell3dDrawDesc {
        vs_bytecode: &vs,
        gs_bytecode: None,
        fs_bytecode: &fs,
        topology: Maxwell3dTopology::TriangleList,
        vertex_layout: &layout,
        vertex_buffers: &[(0, &verts)],
        cbufs: &[],
        viewport: Maxwell3dViewport::full_target(8, 8).unwrap(),
        scissor: Maxwell3dScissor::full_target(8, 8),
        depth_state: DepthState::default(),
        stencil_state: StencilState::default(),
        blend_state: BlendState::default(),
        rasterizer_state: RasterizerState::default(),
    };
    session
        .clear_target(Some([0.0, 0.0, 0.0, 1.0]), None)
        .unwrap();
    session.draw_arrays(&desc, 3, 0).unwrap();

    let rgba = session.readback_rgba().unwrap();
    // Fully covered interior pixel (1, 6) = pure white; uncovered pixel (6, 1) = pure black.
    assert_eq!(pixel_at(&rgba, 8, 1, 6), [255, 255, 255, 255]);
    assert_eq!(pixel_at(&rgba, 8, 6, 1), [0, 0, 0, 255]);
    // Diagonal edge pixel (4, 4) has partial 4x MSAA coverage -> intermediate resolved value!
    let diag = pixel_at(&rgba, 8, 4, 4);
    assert!(
        diag[0] > 0 && diag[0] < 255,
        "expected anti-aliased intermediate MSAA value on diagonal (4, 4), got {diag:?}"
    );
    assert_eq!(diag[0], diag[1]);
    assert_eq!(diag[1], diag[2]);
    assert_eq!(session.finish().unwrap().error_count, 0);
}

#[test]
fn w27a_resolution_scale_helpers_and_limit_guards() {
    use super::super::viewport::{
        scale_scissor_for_resolution, scale_session_extent, scale_viewport_for_resolution,
    };
    use viberden_session::ResolutionScale;

    let mut lim = test_device_limits();
    lim.max_image_dimension_2d = 2048;
    lim.max_framebuffer_width = 2048;
    lim.max_framebuffer_height = 2048;

    assert_eq!(
        scale_session_extent(1280, 720, ResolutionScale::Native, &lim),
        Ok((1280, 720))
    );
    assert_eq!(
        scale_session_extent(1280, 720, ResolutionScale::Half, &lim),
        Ok((640, 360))
    );
    assert_eq!(
        scale_session_extent(1024, 512, ResolutionScale::Double, &lim),
        Ok((2048, 1024))
    );
    // Exceeding device limit fails closed.
    assert_eq!(
        scale_session_extent(1280, 720, ResolutionScale::Double, &lim),
        Err(VkBackendError::InvalidSwapchainExtent {
            width: 1280,
            height: 720
        })
    );

    let vp = Maxwell3dViewport {
        x: 10.0,
        y: 20.0,
        width: 100.0,
        height: 50.0,
        min_depth: 0.0,
        max_depth: 1.0,
    };
    assert_eq!(
        scale_viewport_for_resolution(vp, ResolutionScale::Native),
        vp
    );
    let vp2x = scale_viewport_for_resolution(vp, ResolutionScale::Double);
    assert_eq!(
        (vp2x.x, vp2x.y, vp2x.width, vp2x.height),
        (20.0, 40.0, 200.0, 100.0)
    );
    let vp_half = scale_viewport_for_resolution(vp, ResolutionScale::Half);
    assert_eq!(
        (vp_half.x, vp_half.y, vp_half.width, vp_half.height),
        (5.0, 10.0, 50.0, 25.0)
    );

    let sc = Maxwell3dScissor {
        x: 4,
        y: 6,
        width: 10,
        height: 12,
    };
    assert_eq!(
        scale_scissor_for_resolution(sc, ResolutionScale::Native),
        sc
    );
    assert_eq!(
        scale_scissor_for_resolution(sc, ResolutionScale::Double),
        Maxwell3dScissor {
            x: 8,
            y: 12,
            width: 20,
            height: 24,
        }
    );
    assert_eq!(
        scale_scissor_for_resolution(sc, ResolutionScale::Half),
        Maxwell3dScissor {
            x: 2,
            y: 3,
            width: 5,
            height: 6,
        }
    );

    // target_reconfigure_flags, needs_scaled_readback, and make_readback_host_barrier guards.
    assert_eq!(
        target_reconfigure_flags(
            8,
            8,
            8,
            8,
            true,
            MaxwellDepthFormat::D24UnormS8Uint,
            MaxwellDepthFormat::D24UnormS8Uint
        ),
        (false, false)
    );
    assert_eq!(
        target_reconfigure_flags(
            8,
            8,
            16,
            8,
            true,
            MaxwellDepthFormat::D24UnormS8Uint,
            MaxwellDepthFormat::D24UnormS8Uint
        ),
        (true, true)
    );
    assert_eq!(
        target_reconfigure_flags(
            8,
            8,
            8,
            16,
            true,
            MaxwellDepthFormat::D24UnormS8Uint,
            MaxwellDepthFormat::D24UnormS8Uint
        ),
        (true, true)
    );
    assert_eq!(
        target_reconfigure_flags(
            8,
            8,
            8,
            8,
            false,
            MaxwellDepthFormat::D24UnormS8Uint,
            MaxwellDepthFormat::D24UnormS8Uint
        ),
        (true, false)
    );
    assert_eq!(
        target_reconfigure_flags(
            8,
            8,
            8,
            8,
            true,
            MaxwellDepthFormat::D24UnormS8Uint,
            MaxwellDepthFormat::D32SfloatS8Uint
        ),
        (false, true)
    );
    assert!(!needs_scaled_readback(4, 4, 4, 4));
    assert!(needs_scaled_readback(8, 4, 4, 4));
    assert!(needs_scaled_readback(4, 8, 4, 4));
    let bar = make_readback_host_barrier(vk::Buffer::null(), 64);
    assert_eq!(bar.src_access_mask, vk::AccessFlags::TRANSFER_WRITE);
    assert_eq!(bar.dst_access_mask, vk::AccessFlags::HOST_READ);
    assert_eq!(bar.size, 64);
}

#[test]
fn rtx_w27a_resolution_scale_2x_and_half_x() {
    use viberden_session::ResolutionScale;

    let policies = PolicySet::resolve(&[], None).effective;
    let vs = vs_passthrough_pos();
    let layout = pos_only_layout();
    let verts = fullscreen_triangle_verts();

    // 1) 2x scale: native 4x4 -> internal 8x8 -> readback_rgba() downsamples to 4x4 RGBA8.
    let ctx_2x = VkHeadlessContext::new(&VkHeadlessConfig {
        require_validation: true,
        ..VkHeadlessConfig::default()
    })
    .unwrap();
    let cfg_2x = Maxwell3dSessionConfig::from_policy_set(4, 4, PixelFormat::Rgba8Unorm, &policies)
        .with_resolution_scale(ResolutionScale::Double);
    let mut s2x = Maxwell3dVkSession::new(ctx_2x, &cfg_2x).unwrap();
    assert_eq!(s2x.native_extent(), (4, 4));
    assert_eq!(s2x.render_extent(), (8, 8));
    assert_eq!(s2x.resolution_scale(), ResolutionScale::Double);

    let fs_green = fs_solid_color(0.0, 1.0, 0.0, 1.0);
    let desc_2x = Maxwell3dDrawDesc {
        vs_bytecode: &vs,
        gs_bytecode: None,
        fs_bytecode: &fs_green,
        topology: Maxwell3dTopology::TriangleList,
        vertex_layout: &layout,
        vertex_buffers: &[(0, &verts)],
        cbufs: &[],
        viewport: Maxwell3dViewport::full_target(4, 4).unwrap(),
        scissor: Maxwell3dScissor::full_target(4, 4),
        depth_state: DepthState::default(),
        stencil_state: StencilState::default(),
        blend_state: BlendState::default(),
        rasterizer_state: RasterizerState::default(),
    };
    s2x.clear_target(Some([0.0; 4]), None).unwrap();
    // Calling reconfigure_targets with identical native extent and format is a clean no-op
    // (preserves initialized 8x8 target; kills `t.rt_format == f` mutant).
    s2x.reconfigure_targets(4, 4, &[MaxwellRtFormat::A8B8G8R8Unorm], None)
        .unwrap();
    assert_eq!(s2x.render_extent(), (8, 8));
    s2x.draw_arrays(&desc_2x, 3, 0).unwrap();
    let rgba_2x = s2x.readback_rgba().unwrap();
    assert_eq!(rgba_2x.len(), 4 * 4 * 4);
    for y in 0..4 {
        for x in 0..4 {
            assert_eq!(pixel_at(&rgba_2x, 4, x, y), [0, 255, 0, 255]);
        }
    }
    assert_eq!(s2x.finish().unwrap().error_count, 0);

    // 2) 0.5x scale: native 4x4 -> internal 2x2 -> readback_rgba() upsamples to 4x4 RGBA8.
    let ctx_half = VkHeadlessContext::new(&VkHeadlessConfig {
        require_validation: true,
        ..VkHeadlessConfig::default()
    })
    .unwrap();
    let cfg_half =
        Maxwell3dSessionConfig::from_policy_set(4, 4, PixelFormat::Rgba8Unorm, &policies)
            .with_resolution_scale(ResolutionScale::Half);
    let mut s_half = Maxwell3dVkSession::new(ctx_half, &cfg_half).unwrap();
    assert_eq!(s_half.native_extent(), (4, 4));
    assert_eq!(s_half.render_extent(), (2, 2));
    assert_eq!(s_half.resolution_scale(), ResolutionScale::Half);

    let fs_blue = fs_solid_color(0.0, 0.0, 1.0, 1.0);
    let desc_half = Maxwell3dDrawDesc {
        fs_bytecode: &fs_blue,
        ..desc_2x
    };
    s_half.clear_target(Some([0.0; 4]), None).unwrap();
    s_half.draw_arrays(&desc_half, 3, 0).unwrap();
    let rgba_half = s_half.readback_rgba().unwrap();
    assert_eq!(rgba_half.len(), 4 * 4 * 4);
    for y in 0..4 {
        for x in 0..4 {
            assert_eq!(pixel_at(&rgba_half, 4, x, y), [0, 0, 255, 255]);
        }
    }
    assert_eq!(s_half.finish().unwrap().error_count, 0);
}

#[test]
fn w27a_b2_b5_b6_readback_format_native_scissor_and_clear_rect_guards() {
    use super::super::targets::{
        validate_readback_rgba_vk_format, validate_scaled_readback_blit_features,
    };
    use super::super::viewport::{resolve_draw_viewport_and_scissor, resolve_scaled_clear_rect};
    use viberden_session::ResolutionScale;

    // [B2] readback_rgba format & linear blit feature validators.
    assert!(validate_readback_rgba_vk_format(vk::Format::R8G8B8A8_UNORM).is_ok());
    assert!(validate_readback_rgba_vk_format(vk::Format::B8G8R8A8_UNORM).is_ok());
    assert_eq!(
        validate_readback_rgba_vk_format(vk::Format::R8G8B8A8_UINT),
        Err(VkBackendError::ReadbackError(String::from(
            "unsupported_readback_vk_format"
        )))
    );
    let full_blit = vk::FormatFeatureFlags::BLIT_SRC
        | vk::FormatFeatureFlags::BLIT_DST
        | vk::FormatFeatureFlags::SAMPLED_IMAGE_FILTER_LINEAR;
    assert!(validate_scaled_readback_blit_features(full_blit).is_ok());
    for missing in [
        vk::FormatFeatureFlags::BLIT_SRC,
        vk::FormatFeatureFlags::BLIT_DST,
        vk::FormatFeatureFlags::SAMPLED_IMAGE_FILTER_LINEAR,
    ] {
        let partial = full_blit & !missing;
        assert!(matches!(
            validate_scaled_readback_blit_features(partial),
            Err(VkBackendError::ReadbackError(_))
        ));
    }

    // [B5] Native viewport/scissor validation runs BEFORE scaling (catches -1 and overflow
    // under Half and ThreeQuarter!).
    let lim = test_device_limits();
    let ok_vp = Maxwell3dViewport::full_target(64, 64).unwrap();
    for scale in [ResolutionScale::Half, ResolutionScale::ThreeQuarter] {
        let neg_x = Maxwell3dScissor {
            x: -1,
            y: 0,
            width: 4,
            height: 4,
        };
        assert!(resolve_draw_viewport_and_scissor(ok_vp, neg_x, scale, &lim).is_err());
        let neg_y = Maxwell3dScissor {
            x: 0,
            y: -1,
            width: 4,
            height: 4,
        };
        assert!(resolve_draw_viewport_and_scissor(ok_vp, neg_y, scale, &lim).is_err());
        let oob_x = Maxwell3dScissor {
            x: i32::MAX,
            y: 0,
            width: 4,
            height: 4,
        };
        assert!(resolve_draw_viewport_and_scissor(ok_vp, oob_x, scale, &lim).is_err());
    }

    // [B6]/[D4] resolve_scaled_clear_rect clamps to native bounds and returns None on empty intersection.
    let clamped_x = resolve_scaled_clear_rect(
        Maxwell3dScissor {
            x: 0,
            y: 0,
            width: 5,
            height: 4,
        },
        (4, 4),
        (8, 8),
        ResolutionScale::Double,
    )
    .unwrap()
    .unwrap();
    assert_eq!(clamped_x.extent.width, 8);
    assert_eq!(clamped_x.extent.height, 8);
    assert_eq!(
        resolve_scaled_clear_rect(
            Maxwell3dScissor {
                x: 4,
                y: 0,
                width: 2,
                height: 4,
            },
            (4, 4),
            (8, 8),
            ResolutionScale::Double,
        )
        .unwrap(),
        None
    );
    // Odd edge under 0.5x: native [1..3] of 3x3 (render 2x2) scales to [0..2] (full right edge!).
    let odd = resolve_scaled_clear_rect(
        Maxwell3dScissor {
            x: 1,
            y: 1,
            width: 2,
            height: 2,
        },
        (3, 3),
        (2, 2),
        ResolutionScale::Half,
    )
    .unwrap()
    .unwrap();
    assert_eq!(odd.offset.x, 0);
    assert_eq!(odd.offset.y, 0);
    assert_eq!(odd.extent.width, 2);
    assert_eq!(odd.extent.height, 2);
}

#[test]
fn rtx_w27a_b2_b4_b6_uint_readback_reconfigure_rollback_and_clear_rect_scaled() {
    use viberden_session::ResolutionScale;

    let policies = PolicySet::resolve(&[], None).effective;

    // 1) [B2] 2x session with A8B8G8R8Uint rejects readback_rgba() cleanly with 0 VL errors.
    let ctx_u = VkHeadlessContext::new(&VkHeadlessConfig {
        require_validation: true,
        ..VkHeadlessConfig::default()
    })
    .unwrap();
    let cfg_u =
        Maxwell3dSessionConfig::from_policy_set_rt(4, 4, MaxwellRtFormat::A8B8G8R8Uint, &policies)
            .with_resolution_scale(ResolutionScale::Double);
    let mut s_u = Maxwell3dVkSession::new(ctx_u, &cfg_u).unwrap();
    s_u.clear_target_typed(Some(Maxwell3dClearColor::Uint([1, 2, 3, 4])), None)
        .unwrap();
    assert_eq!(
        s_u.readback_rgba(),
        Err(VkBackendError::ReadbackError(String::from(
            "unsupported_readback_vk_format"
        )))
    );
    assert_eq!(s_u.finish().unwrap().error_count, 0);

    // 2) [B4] Failing reconfigure_targets INSIDE MaxwellColorTarget::create (S4 + Uint RT
    // after scale_session_extent(8, 8) succeeds!) preserves native_extent() and render_extent().
    let ctx_r = VkHeadlessContext::new(&VkHeadlessConfig {
        require_validation: true,
        ..VkHeadlessConfig::default()
    })
    .unwrap();
    let cfg_r = Maxwell3dSessionConfig::from_policy_set(4, 4, PixelFormat::Rgba8Unorm, &policies)
        .with_sample_count(crate::Maxwell3dSampleCount::S4)
        .with_resolution_scale(ResolutionScale::Double);
    let mut s_r = Maxwell3dVkSession::new(ctx_r, &cfg_r).unwrap();
    assert!(
        s_r.reconfigure_targets(8, 8, &[MaxwellRtFormat::A8B8G8R8Uint], None)
            .is_err()
    );
    assert_eq!(s_r.native_extent(), (4, 4));
    assert_eq!(s_r.render_extent(), (8, 8));
    // Depth-only reconfigure (color_changed=false, depth_changed=true) updates depth only.
    s_r.reconfigure_targets(
        4,
        4,
        &[MaxwellRtFormat::A8B8G8R8Unorm],
        Some(MaxwellDepthFormat::D24UnormS8Uint),
    )
    .unwrap();
    assert_eq!(s_r.depth_reconfigure_count(), 1);
    // Color-only reconfigure (color_changed=true, depth_changed=false) recreates color target
    // (resetting initialized=false) without touching depth_reconfigure_count.
    s_r.clear_target(Some([1.0, 0.0, 0.0, 1.0]), None).unwrap();
    s_r.reconfigure_targets(
        4,
        4,
        &[MaxwellRtFormat::A8R8G8B8Unorm],
        Some(MaxwellDepthFormat::D24UnormS8Uint),
    )
    .unwrap();
    assert_eq!(s_r.depth_reconfigure_count(), 1);
    assert_eq!(
        s_r.readback_rgba(),
        Err(VkBackendError::RecorderStateViolation(
            "readback_uninitialized_target"
        ))
    );
    assert_eq!(s_r.finish().unwrap().error_count, 0);

    // 3) [B6] clear_color_rect under 2x and 0.5x clears only the scaled subrectangle.
    for scale in [ResolutionScale::Double, ResolutionScale::Half] {
        let ctx = VkHeadlessContext::new(&VkHeadlessConfig {
            require_validation: true,
            ..VkHeadlessConfig::default()
        })
        .unwrap();
        let cfg = Maxwell3dSessionConfig::from_policy_set(4, 4, PixelFormat::Rgba8Unorm, &policies)
            .with_resolution_scale(scale);
        let mut s = Maxwell3dVkSession::new(ctx, &cfg).unwrap();
        s.clear_target(Some([1.0, 0.0, 0.0, 1.0]), None).unwrap();
        s.clear_color_rect(
            [0.0, 1.0, 0.0, 1.0],
            Maxwell3dScissor {
                x: 2,
                y: 0,
                width: 2,
                height: 4,
            },
        )
        .unwrap();
        let rgba = s.readback_rgba().unwrap();
        // Leftmost column (x=0) stays red; rightmost column (x=3) is green.
        assert_eq!(pixel_at(&rgba, 4, 0, 1), [255, 0, 0, 255]);
        assert_eq!(pixel_at(&rgba, 4, 3, 1), [0, 255, 0, 255]);
        assert_eq!(s.finish().unwrap().error_count, 0);
    }
}
