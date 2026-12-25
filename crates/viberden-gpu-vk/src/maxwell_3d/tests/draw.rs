//! Draws and their pixels.

use std::sync::Arc;

use ash::vk;
use viberden_gpu_core::PixelFormat;
use viberden_hw_spec::maxwell::MaxwellRtFormat;
use viberden_policy::PolicySet;
use viberden_shader::{MaxwellHeader, ShaderError, ShaderStage};

use super::super::descriptors::validate_and_index_cbufs;
use super::super::formats::Maxwell3dClearColor;
use super::super::limits::Maxwell3dDeviceLimits;
use super::super::pipeline::{
    AsyncPipelineCompileMode, PipelineCompileRequest, validate_programmable_point_size,
};
use super::super::requests::{DrawKind, FusedDrawRequest, ResidentSsboUpdate};
use super::super::targets::verify_color_target_format_supported;
use super::super::vertex::{
    Maxwell3dIndexType, Maxwell3dTopology, Maxwell3dVertexAttribute, Maxwell3dVertexFormat,
    Maxwell3dVertexLayout, Maxwell3dVertexStreamLayout,
};
use super::super::viewport::{Maxwell3dScissor, Maxwell3dViewport};
use super::super::{Maxwell3dDrawDesc, Maxwell3dSessionConfig, Maxwell3dVkSession};
use super::{
    PRED_PT, build_stream, enc_ald, enc_ast, enc_bfe_reg, enc_bfi_reg, enc_exit, enc_f2i_reg,
    enc_ldc_b32, enc_mov32i, encode_f32s, encode_u32s, fs_const_u32_r0, fs_interpolated_color,
    fs_interpolated_kil_alpha, fs_pack_r4_to_rgba8, fs_sample_texs_slot0, fs_solid_color,
    fullscreen_triangle_verts, new_session, pixel_at, pos_color_layout, pos_only_layout,
    pos_uv_layout, test_device_limits, val_ctx, vs_cbuf_transform_and_color, vs_passthrough_pos,
    vs_pos_uv, w22c_open_2x2_rgba_session,
};
use crate::maxwell_3d_state::{
    BlendFactor, BlendState, CompareOp, CullMode, DepthState, FrontFace, Maxwell3dMipCopyRegion,
    Maxwell3dSamplerConfig, Maxwell3dTexture2dUpload, Maxwell3dTextureUpload, MaxwellDepthFormat,
    RasterizerState, ResidentTextureKey, StencilFaceState, StencilState,
};
use crate::{VkBackendError, VkHeadlessConfig, VkHeadlessContext};

#[test]
fn rtx_passthrough_vs_solid_fs_fullscreen_triangle_and_bgra_readback() {
    for format in [PixelFormat::Rgba8Unorm, PixelFormat::Bgra8Unorm] {
        let mut session = new_session(16, 16, format);
        session.clear_color([0.0, 0.0, 0.0, 1.0]).unwrap();

        let vs = vs_passthrough_pos();
        let fs = fs_solid_color(1.0, 0.0, 0.5, 1.0);
        let layout = pos_only_layout();
        // Fullscreen triangle covering [-1, 1]^2
        let verts = encode_f32s(&[
            -1.0, -1.0, 0.0, 1.0, //
            3.0, -1.0, 0.0, 1.0, //
            -1.0, 3.0, 0.0, 1.0, //
        ]);
        let desc = Maxwell3dDrawDesc {
            vs_bytecode: &vs,
            gs_bytecode: None,
            fs_bytecode: &fs,
            topology: Maxwell3dTopology::TriangleList,
            vertex_layout: &layout,
            vertex_buffers: &[(0, &verts)],
            cbufs: &[],
            viewport: Maxwell3dViewport::full_target(16, 16).unwrap(),
            scissor: Maxwell3dScissor::full_target(16, 16),
            depth_state: DepthState::default(),
            stencil_state: StencilState::default(),
            blend_state: BlendState::default(),
            rasterizer_state: RasterizerState::default(),
        };
        session.draw_arrays(&desc, 3, 0).unwrap();

        let rgba = session.readback_rgba().unwrap();
        assert_eq!(rgba.len(), 16 * 16 * 4);
        let center = pixel_at(&rgba, 16, 8, 8);
        assert_eq!(center[0], 255);
        assert_eq!(center[1], 0);
        assert!((127..=128).contains(&center[2]), "got B={}", center[2]);
        assert_eq!(center[3], 255);
        assert_eq!(session.pipeline_cache_misses(), 1);
        assert_eq!(session.pipeline_cache_hits(), 0);

        let report = session.finish().unwrap();
        assert_eq!(report.error_count, 0);
    }
}

#[test]
fn rtx_cbuf_transform_vs_interpolated_fs_and_pipeline_cache_hit() {
    let mut session = new_session(32, 32, PixelFormat::Rgba8Unorm);
    session.clear_color([0.0, 0.0, 0.0, 1.0]).unwrap();

    let vs = vs_cbuf_transform_and_color();
    let fs = fs_interpolated_color();
    let layout = pos_color_layout();

    // Fullscreen quad as 2 triangles: left side red (1,0,0,1), right side green (0,1,0,1)
    // Base x in [-1, 1]; cbuf will scale X by 0.5 and offset X by +0.5 -> right half [0, 1]!
    let verts = encode_f32s(&[
        -1.0, -1.0, 0.0, 1.0, 1.0, 0.0, 0.0, 1.0, //
        1.0, -1.0, 0.0, 1.0, 0.0, 1.0, 0.0, 1.0, //
        1.0, 1.0, 0.0, 1.0, 0.0, 1.0, 0.0, 1.0, //
        -1.0, -1.0, 0.0, 1.0, 1.0, 0.0, 0.0, 1.0, //
        1.0, 1.0, 0.0, 1.0, 0.0, 1.0, 0.0, 1.0, //
        -1.0, 1.0, 0.0, 1.0, 1.0, 0.0, 0.0, 1.0, //
    ]);

    // Draw 1: offset_x = +0.5, scale_x = 0.5, offset_y = 0.0 -> covers x in [0, 1] (right half)
    let cbuf_right = encode_f32s(&[0.5, 0.5, 0.0, 0.0]);
    let desc_right = Maxwell3dDrawDesc {
        vs_bytecode: &vs,
        gs_bytecode: None,
        fs_bytecode: &fs,
        topology: Maxwell3dTopology::TriangleList,
        vertex_layout: &layout,
        vertex_buffers: &[(0, &verts)],
        cbufs: &[(ShaderStage::Vertex, 0, &cbuf_right)],
        viewport: Maxwell3dViewport::full_target(32, 32).unwrap(),
        scissor: Maxwell3dScissor::full_target(32, 32),
        depth_state: DepthState::default(),
        stencil_state: StencilState::default(),
        blend_state: BlendState::default(),
        rasterizer_state: RasterizerState::default(),
    };
    session.draw_arrays(&desc_right, 6, 0).unwrap();
    assert_eq!(session.pipeline_cache_misses(), 1);
    assert_eq!(session.pipeline_cache_hits(), 0);

    let rgba1 = session.readback_rgba().unwrap();
    // Left half (x=4) must still be cleared black!
    assert_eq!(pixel_at(&rgba1, 32, 4, 16), [0, 0, 0, 255]);
    // Right half midpoint (x=24) must be interpolated ~50% red + ~50% green!
    let mid_right = pixel_at(&rgba1, 32, 24, 16);
    assert!(
        (110..=145).contains(&mid_right[0]) && (110..=145).contains(&mid_right[1]),
        "expected interpolated yellow-ish pixel, got {mid_right:?}"
    );
    assert_eq!(mid_right[2], 0);
    assert_eq!(mid_right[3], 255);

    // Draw 2: same shaders/layout/topology with offset_x = -0.5 -> covers left half [-1, 0], hits cache!
    let cbuf_left = encode_f32s(&[-0.5, 0.5, 0.0, 0.0]);
    let desc_left = Maxwell3dDrawDesc {
        cbufs: &[(ShaderStage::Vertex, 0, &cbuf_left)],
        ..desc_right
    };
    session.draw_arrays(&desc_left, 6, 0).unwrap();
    assert_eq!(session.pipeline_cache_misses(), 1);
    assert_eq!(session.pipeline_cache_hits(), 1);

    let rgba2 = session.readback_rgba().unwrap();
    let mid_left = pixel_at(&rgba2, 32, 8, 16);
    assert!(
        (110..=145).contains(&mid_left[0]) && (110..=145).contains(&mid_left[1]),
        "expected interpolated pixel on left half, got {mid_left:?}"
    );

    let report = session.finish().unwrap();
    assert_eq!(report.error_count, 0);
}

#[test]
fn rtx_predicated_kil_discard_preserves_clear_color() {
    let mut session = new_session(32, 32, PixelFormat::Rgba8Unorm);
    // Clear to pure blue (0, 0, 255, 255)
    session.clear_color([0.0, 0.0, 1.0, 1.0]).unwrap();

    let vs = vs_cbuf_transform_and_color();
    let fs = fs_interpolated_kil_alpha();
    let layout = pos_color_layout();

    // Fullscreen quad: left edge alpha = 0.0 (< 0.5 -> KIL!), right edge alpha = 1.0 (>= 0.5 -> keep green!)
    let verts = encode_f32s(&[
        -1.0, -1.0, 0.0, 1.0, 0.0, 1.0, 0.0, 0.0, //
        1.0, -1.0, 0.0, 1.0, 0.0, 1.0, 0.0, 1.0, //
        1.0, 1.0, 0.0, 1.0, 0.0, 1.0, 0.0, 1.0, //
        -1.0, -1.0, 0.0, 1.0, 0.0, 1.0, 0.0, 0.0, //
        1.0, 1.0, 0.0, 1.0, 0.0, 1.0, 0.0, 1.0, //
        -1.0, 1.0, 0.0, 1.0, 0.0, 1.0, 0.0, 0.0, //
    ]);
    // Identity transform: offset_x = 0.0, scale_x = 1.0, offset_y = 0.0
    let cbuf = encode_f32s(&[0.0, 1.0, 0.0, 0.0]);
    let desc = Maxwell3dDrawDesc {
        vs_bytecode: &vs,
        gs_bytecode: None,
        fs_bytecode: &fs,
        topology: Maxwell3dTopology::TriangleList,
        vertex_layout: &layout,
        vertex_buffers: &[(0, &verts)],
        cbufs: &[(ShaderStage::Vertex, 0, &cbuf)],
        viewport: Maxwell3dViewport::full_target(32, 32).unwrap(),
        scissor: Maxwell3dScissor::full_target(32, 32),
        depth_state: DepthState::default(),
        stencil_state: StencilState::default(),
        blend_state: BlendState::default(),
        rasterizer_state: RasterizerState::default(),
    };
    session.draw_arrays(&desc, 6, 0).unwrap();

    let rgba = session.readback_rgba().unwrap();
    // Left side (x=4, alpha ~= 0.14 < 0.5) was discarded -> preserved blue clear color!
    assert_eq!(pixel_at(&rgba, 32, 4, 16), [0, 0, 255, 255]);
    // Right side (x=28, alpha ~= 0.89 >= 0.5) survived -> green fragment color!
    let kept = pixel_at(&rgba, 32, 28, 16);
    assert_eq!(kept[0], 0);
    assert_eq!(kept[1], 255);
    assert_eq!(kept[2], 0);
    assert!(kept[3] >= 200, "expected high alpha, got {}", kept[3]);

    let report = session.finish().unwrap();
    assert_eq!(report.error_count, 0);
}

#[test]
fn rtx_indexed_draw_renders_exact_geometry() {
    let mut session = new_session(16, 16, PixelFormat::Rgba8Unorm);
    session.clear_color([0.0, 0.0, 0.0, 1.0]).unwrap();

    let vs = vs_passthrough_pos();
    let fs = fs_solid_color(0.0, 1.0, 0.0, 1.0);
    let layout = pos_only_layout();
    // 4 corners of a quad covering the right half x in [0, 1], y in [-1, 1]
    let verts = encode_f32s(&[
        0.0, -1.0, 0.0, 1.0, // 0
        1.0, -1.0, 0.0, 1.0, // 1
        1.0, 1.0, 0.0, 1.0, // 2
        0.0, 1.0, 0.0, 1.0, // 3
    ]);
    let idx_u16: [u16; 6] = [0, 1, 2, 0, 2, 3];
    let mut idx_bytes = Vec::with_capacity(12);
    for i in idx_u16 {
        idx_bytes.extend_from_slice(&i.to_le_bytes());
    }
    let desc = Maxwell3dDrawDesc {
        vs_bytecode: &vs,
        gs_bytecode: None,
        fs_bytecode: &fs,
        topology: Maxwell3dTopology::TriangleList,
        vertex_layout: &layout,
        vertex_buffers: &[(0, &verts)],
        cbufs: &[],
        viewport: Maxwell3dViewport::full_target(16, 16).unwrap(),
        scissor: Maxwell3dScissor::full_target(16, 16),
        depth_state: DepthState::default(),
        stencil_state: StencilState::default(),
        blend_state: BlendState::default(),
        rasterizer_state: RasterizerState::default(),
    };
    session
        .draw_indexed(&desc, &idx_bytes, Maxwell3dIndexType::U16, 6, 0, 0)
        .unwrap();

    let rgba = session.readback_rgba().unwrap();
    assert_eq!(pixel_at(&rgba, 16, 3, 8), [0, 0, 0, 255]);
    assert_eq!(pixel_at(&rgba, 16, 12, 8), [0, 255, 0, 255]);

    let report = session.finish().unwrap();
    assert_eq!(report.error_count, 0);
}

#[test]
fn rtx_fail_closed_unknown_opcode_does_not_leak_or_poison_session() {
    let mut session = new_session(16, 16, PixelFormat::Rgba8Unorm);
    session.clear_color([0.0, 0.0, 0.0, 1.0]).unwrap();

    let vs = vs_passthrough_pos();
    let bad_hdr = MaxwellHeader::synthetic_fragment(&[], 0x0000_000F, false);
    let bad_insn = 0xFFFF_0000_0007_0000u64;
    let bad_fs = build_stream(bad_hdr, &[bad_insn, enc_exit()]);
    let layout = pos_only_layout();
    let verts = encode_f32s(&[
        -1.0, -1.0, 0.0, 1.0, //
        3.0, -1.0, 0.0, 1.0, //
        -1.0, 3.0, 0.0, 1.0, //
    ]);
    let bad_desc = Maxwell3dDrawDesc {
        vs_bytecode: &vs,
        gs_bytecode: None,
        fs_bytecode: &bad_fs,
        topology: Maxwell3dTopology::TriangleList,
        vertex_layout: &layout,
        vertex_buffers: &[(0, &verts)],
        cbufs: &[],
        viewport: Maxwell3dViewport::full_target(16, 16).unwrap(),
        scissor: Maxwell3dScissor::full_target(16, 16),
        depth_state: DepthState::default(),
        stencil_state: StencilState::default(),
        blend_state: BlendState::default(),
        rasterizer_state: RasterizerState::default(),
    };
    let err = session.draw_arrays(&bad_desc, 3, 0).unwrap_err();
    assert_eq!(
        err,
        VkBackendError::Shader(ShaderError::UnknownOpcode {
            offset: 8,
            word: bad_insn,
        })
    );
    assert_eq!(session.pipeline_cache_len(), 0);
    assert_eq!(session.pipeline_cache_misses(), 0);

    // Session remains healthy and can draw a valid shader afterwards!
    let good_fs = fs_solid_color(1.0, 1.0, 0.0, 1.0);
    let good_desc = Maxwell3dDrawDesc {
        fs_bytecode: &good_fs,
        ..bad_desc
    };
    session.draw_arrays(&good_desc, 3, 0).unwrap();
    let rgba = session.readback_rgba().unwrap();
    assert_eq!(pixel_at(&rgba, 16, 8, 8), [255, 255, 0, 255]);

    let report = session.finish().unwrap();
    assert_eq!(report.error_count, 0);
}

#[test]
fn rtx_oversized_guest_cbuf_slice_clamps_to_min_bytes_without_vuid_error() {
    let mut session = new_session(16, 16, PixelFormat::Rgba8Unorm);
    session.clear_color([0.0, 0.0, 0.0, 1.0]).unwrap();

    let vs = vs_cbuf_transform_and_color();
    let fs = fs_interpolated_color();
    let layout = pos_color_layout();
    let verts = encode_f32s(&[
        -1.0, -1.0, 0.0, 1.0, 0.0, 1.0, 0.0, 1.0, //
        3.0, -1.0, 0.0, 1.0, 0.0, 1.0, 0.0, 1.0, //
        -1.0, 3.0, 0.0, 1.0, 0.0, 1.0, 0.0, 1.0, //
    ]);
    // Guest provides 128 KiB (> 65536 B maxUniformBufferRange) while shader only uses 16 B.
    let mut oversized_cbuf = vec![0u8; 131_072];
    let header = encode_f32s(&[0.0, 1.0, 0.0, 0.0]);
    oversized_cbuf[..header.len()].copy_from_slice(&header);

    let desc = Maxwell3dDrawDesc {
        vs_bytecode: &vs,
        gs_bytecode: None,
        fs_bytecode: &fs,
        topology: Maxwell3dTopology::TriangleList,
        vertex_layout: &layout,
        vertex_buffers: &[(0, &verts)],
        cbufs: &[(ShaderStage::Vertex, 0, &oversized_cbuf)],
        viewport: Maxwell3dViewport::full_target(16, 16).unwrap(),
        scissor: Maxwell3dScissor::full_target(16, 16),
        depth_state: DepthState::default(),
        stencil_state: StencilState::default(),
        blend_state: BlendState::default(),
        rasterizer_state: RasterizerState::default(),
    };
    session.draw_arrays(&desc, 3, 0).unwrap();

    let rgba = session.readback_rgba().unwrap();
    assert_eq!(pixel_at(&rgba, 16, 8, 8), [0, 255, 0, 255]);
    assert_eq!(session.finish().unwrap().error_count, 0);
}

#[test]
fn rtx_b2_distinct_vs_and_fs_cbuf_slot_zero_in_same_draw() {
    let mut session = new_session(32, 32, PixelFormat::Rgba8Unorm);
    session.clear_color([0.0, 0.0, 0.0, 1.0]).unwrap();

    let vs = vs_cbuf_transform_and_color();
    // FS reads its own distinct c[0][0x00..0x0C] RGBA color!
    let fs_hdr = MaxwellHeader::synthetic_fragment(&[], 0x0000_000F, false);
    let fs = build_stream(
        fs_hdr,
        &[
            enc_ldc_b32(0, 0, 0x00),
            enc_ldc_b32(1, 0, 0x04),
            enc_ldc_b32(2, 0, 0x08),
            enc_ldc_b32(3, 0, 0x0C),
            enc_exit(),
        ],
    );
    let layout = pos_color_layout();
    let verts = encode_f32s(&[
        -1.0, -1.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, //
        1.0, -1.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, //
        1.0, 1.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, //
        -1.0, -1.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, //
        1.0, 1.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, //
        -1.0, 1.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, //
    ]);
    // VS cbuf 0 shifts/scales quad into right half x in [0, 1].
    let vs_cbuf = encode_f32s(&[0.5, 0.5, 0.0, 0.0]);
    // FS cbuf 0 supplies completely different RGBA color [51/255, 153/255, 204/255, 1.0].
    let fs_cbuf = encode_f32s(&[51.0 / 255.0, 153.0 / 255.0, 204.0 / 255.0, 1.0]);

    let desc = Maxwell3dDrawDesc {
        vs_bytecode: &vs,
        gs_bytecode: None,
        fs_bytecode: &fs,
        topology: Maxwell3dTopology::TriangleList,
        vertex_layout: &layout,
        vertex_buffers: &[(0, &verts)],
        cbufs: &[
            (ShaderStage::Vertex, 0, &vs_cbuf),
            (ShaderStage::Fragment, 0, &fs_cbuf),
        ],
        viewport: Maxwell3dViewport::full_target(32, 32).unwrap(),
        scissor: Maxwell3dScissor::full_target(32, 32),
        depth_state: DepthState::default(),
        stencil_state: StencilState::default(),
        blend_state: BlendState::default(),
        rasterizer_state: RasterizerState::default(),
    };
    session.draw_arrays(&desc, 6, 0).unwrap();

    let rgba = session.readback_rgba().unwrap();
    assert_eq!(pixel_at(&rgba, 32, 4, 16), [0, 0, 0, 255]);
    assert_eq!(pixel_at(&rgba, 32, 24, 16), [51, 153, 204, 255]);

    // Duplicate stage/slot and unsupported stage fail closed even on an active session.
    let dup_desc = Maxwell3dDrawDesc {
        cbufs: &[
            (ShaderStage::Vertex, 0, &vs_cbuf),
            (ShaderStage::Vertex, 0, &fs_cbuf),
        ],
        ..desc
    };
    assert_eq!(
        session.draw_arrays(&dup_desc, 6, 0),
        Err(VkBackendError::RecorderStateViolation(
            "duplicate_cbuf_binding"
        ))
    );
    assert_eq!(session.finish().unwrap().error_count, 0);
}

#[test]
fn rtx_b5_rejects_missing_vs_input_and_oversized_target_before_vulkan() {
    let policies = PolicySet::resolve(&[], None).effective;
    let bad_cfg =
        Maxwell3dSessionConfig::from_policy_set(u32::MAX, 16, PixelFormat::Rgba8Unorm, &policies);
    assert_eq!(
        Maxwell3dVkSession::new(val_ctx(), &bad_cfg).unwrap_err(),
        VkBackendError::InvalidSwapchainExtent {
            width: u32::MAX,
            height: 16
        }
    );

    let mut session = new_session(16, 16, PixelFormat::Rgba8Unorm);
    session.clear_color([0.0, 0.0, 0.0, 1.0]).unwrap();
    // VS reads Generic0 AND Generic1, but vertex_layout only supplies location 0.
    let vs = vs_cbuf_transform_and_color();
    let fs = fs_interpolated_color();
    let layout = pos_only_layout();
    let verts = fullscreen_triangle_verts();
    let desc = Maxwell3dDrawDesc {
        vs_bytecode: &vs,
        gs_bytecode: None,
        fs_bytecode: &fs,
        topology: Maxwell3dTopology::TriangleList,
        vertex_layout: &layout,
        vertex_buffers: &[(0, &verts)],
        cbufs: &[],
        viewport: Maxwell3dViewport::full_target(16, 16).unwrap(),
        scissor: Maxwell3dScissor::full_target(16, 16),
        depth_state: DepthState::default(),
        stencil_state: StencilState::default(),
        blend_state: BlendState::default(),
        rasterizer_state: RasterizerState::default(),
    };
    // Missing VS input attribute defaults to (0, 0, 0, 1) rather than failing vertex layout;
    // empty cbufs still fail closed before Vulkan draw.
    assert_eq!(
        session.draw_arrays(&desc, 3, 0),
        Err(VkBackendError::RecorderStateViolation(
            "missing_cbuf_binding"
        ))
    );
    assert_eq!(session.pipeline_cache_len(), 1);
    assert_eq!(session.finish().unwrap().error_count, 0);
}

#[test]
fn rtx_b3_f2i_dynamic_cbuf_saturation_exact_readback() {
    let mut session = new_session(4, 4, PixelFormat::Rgba8Unorm);
    session.clear_color([0.0, 0.0, 0.0, 1.0]).unwrap();

    let vs = vs_passthrough_pos();
    let layout = pos_only_layout();
    let verts = fullscreen_triangle_verts();
    let fs_signed = fs_pack_r4_to_rgba8(&[enc_ldc_b32(5, 0, 0x00), enc_f2i_reg(4, 5, true)]);
    let fs_unsigned = fs_pack_r4_to_rgba8(&[enc_ldc_b32(5, 0, 0x00), enc_f2i_reg(4, 5, false)]);

    let s32_cases: [(u32, u32); 6] = [
        (0x4F00_0000, 0x7FFF_FFFF),                 // 2^31
        (0x4EFF_FFFF, 0x7FFF_FF80),                 // 2^31 - 128
        (0xCF00_0000, 0x8000_0000),                 // -2^31
        (f32::INFINITY.to_bits(), 0x7FFF_FFFF),     // +Inf
        (f32::NEG_INFINITY.to_bits(), 0x8000_0000), // -Inf
        (f32::NAN.to_bits(), 0x0000_0000),          // NaN
    ];
    for (in_bits, expected) in s32_cases {
        let cbuf = encode_u32s(&[in_bits, 0, 0, 0]);
        let desc = Maxwell3dDrawDesc {
            vs_bytecode: &vs,
            gs_bytecode: None,
            fs_bytecode: &fs_signed,
            topology: Maxwell3dTopology::TriangleList,
            vertex_layout: &layout,
            vertex_buffers: &[(0, &verts)],
            cbufs: &[(ShaderStage::Fragment, 0, &cbuf)],
            viewport: Maxwell3dViewport::full_target(4, 4).unwrap(),
            scissor: Maxwell3dScissor::full_target(4, 4),
            depth_state: DepthState::default(),
            stencil_state: StencilState::default(),
            blend_state: BlendState::default(),
            rasterizer_state: RasterizerState::default(),
        };
        session.draw_arrays(&desc, 3, 0).unwrap();
        let rgba = session.readback_rgba().unwrap();
        let got = u32::from_le_bytes(pixel_at(&rgba, 4, 2, 2));
        assert_eq!(
            got, expected,
            "F2I.S32(0x{in_bits:08X}) got 0x{got:08X}, expected 0x{expected:08X}"
        );
    }

    let u32_cases: [(u32, u32); 6] = [
        (0x4F80_0000, 0xFFFF_FFFF),                 // 2^32
        (0x4F7F_FFFF, 0xFFFF_FF00),                 // 2^32 - 256
        ((-1.0f32).to_bits(), 0x0000_0000),         // -1.0
        (f32::NEG_INFINITY.to_bits(), 0x0000_0000), // -Inf
        (f32::NAN.to_bits(), 0x0000_0000),          // NaN
        (f32::INFINITY.to_bits(), 0xFFFF_FFFF),     // +Inf
    ];
    for (in_bits, expected) in u32_cases {
        let cbuf = encode_u32s(&[in_bits, 0, 0, 0]);
        let desc = Maxwell3dDrawDesc {
            vs_bytecode: &vs,
            gs_bytecode: None,
            fs_bytecode: &fs_unsigned,
            topology: Maxwell3dTopology::TriangleList,
            vertex_layout: &layout,
            vertex_buffers: &[(0, &verts)],
            cbufs: &[(ShaderStage::Fragment, 0, &cbuf)],
            viewport: Maxwell3dViewport::full_target(4, 4).unwrap(),
            scissor: Maxwell3dScissor::full_target(4, 4),
            depth_state: DepthState::default(),
            stencil_state: StencilState::default(),
            blend_state: BlendState::default(),
            rasterizer_state: RasterizerState::default(),
        };
        session.draw_arrays(&desc, 3, 0).unwrap();
        let rgba = session.readback_rgba().unwrap();
        let got = u32::from_le_bytes(pixel_at(&rgba, 4, 2, 2));
        assert_eq!(
            got, expected,
            "F2I.U32(0x{in_bits:08X}) got 0x{got:08X}, expected 0x{expected:08X}"
        );
    }
    assert_eq!(session.finish().unwrap().error_count, 0);
}

#[test]
fn rtx_b4_bfe_bfi_dynamic_cbuf_edge_cases_exact_readback() {
    let mut session = new_session(4, 4, PixelFormat::Rgba8Unorm);
    session.clear_color([0.0, 0.0, 0.0, 1.0]).unwrap();

    let vs = vs_passthrough_pos();
    let layout = pos_only_layout();
    let verts = fullscreen_triangle_verts();
    let fs_bfe_s = fs_pack_r4_to_rgba8(&[
        enc_ldc_b32(5, 0, 0x00),
        enc_ldc_b32(6, 0, 0x04),
        enc_bfe_reg(4, 5, 6, true),
    ]);
    let fs_bfe_u = fs_pack_r4_to_rgba8(&[
        enc_ldc_b32(5, 0, 0x00),
        enc_ldc_b32(6, 0, 0x04),
        enc_bfe_reg(4, 5, 6, false),
    ]);
    let fs_bfi = fs_pack_r4_to_rgba8(&[
        enc_ldc_b32(5, 0, 0x00), // base
        enc_ldc_b32(6, 0, 0x04), // insert
        enc_ldc_b32(7, 0, 0x08), // pack = (count << 8) | offset
        enc_bfi_reg(4, 6, 7, 5),
    ]);

    let bfe_cases: [(u32, u32, u32, u32); 4] = [
        (32, 8, 0xFFFF_FFFF, 0x0000_0000),
        (31, 8, 0xFFFF_FFFF, 0x0000_0001),
        (32, 0, 0x0000_0000, 0x0000_0000),
        (24, 16, 0xFFFF_FF80, 0x0000_0080),
    ];
    for (offset, count, exp_s, exp_u) in bfe_cases {
        let pack = (count << 8) | offset;
        let cbuf = encode_u32s(&[0x8000_0000, pack, 0, 0]);
        for (fs, expected, label) in [(&fs_bfe_s, exp_s, "BFE.S32"), (&fs_bfe_u, exp_u, "BFE.U32")]
        {
            let desc = Maxwell3dDrawDesc {
                vs_bytecode: &vs,
                gs_bytecode: None,
                fs_bytecode: fs,
                topology: Maxwell3dTopology::TriangleList,
                vertex_layout: &layout,
                vertex_buffers: &[(0, &verts)],
                cbufs: &[(ShaderStage::Fragment, 0, &cbuf)],
                viewport: Maxwell3dViewport::full_target(4, 4).unwrap(),
                scissor: Maxwell3dScissor::full_target(4, 4),
                depth_state: DepthState::default(),
                stencil_state: StencilState::default(),
                blend_state: BlendState::default(),
                rasterizer_state: RasterizerState::default(),
            };
            session.draw_arrays(&desc, 3, 0).unwrap();
            let rgba = session.readback_rgba().unwrap();
            let got = u32::from_le_bytes(pixel_at(&rgba, 4, 2, 2));
            assert_eq!(
                got, expected,
                "{label}(off={offset}, cnt={count}) got 0x{got:08X}, expected 0x{expected:08X}"
            );
        }
    }

    let insert_cases: [(u32, u32, u32); 4] = [
        (33, 8, 0x1234_5678),
        (32, 8, 0x1234_5678),
        (31, 8, 0x9234_5678),
        (0, 32, 0xABCD_EF01),
    ];
    for (offset, count, expected) in insert_cases {
        let pack = (count << 8) | offset;
        let cbuf = encode_u32s(&[0x1234_5678, 0xABCD_EF01, pack, 0]);
        let desc = Maxwell3dDrawDesc {
            vs_bytecode: &vs,
            gs_bytecode: None,
            fs_bytecode: &fs_bfi,
            topology: Maxwell3dTopology::TriangleList,
            vertex_layout: &layout,
            vertex_buffers: &[(0, &verts)],
            cbufs: &[(ShaderStage::Fragment, 0, &cbuf)],
            viewport: Maxwell3dViewport::full_target(4, 4).unwrap(),
            scissor: Maxwell3dScissor::full_target(4, 4),
            depth_state: DepthState::default(),
            stencil_state: StencilState::default(),
            blend_state: BlendState::default(),
            rasterizer_state: RasterizerState::default(),
        };
        session.draw_arrays(&desc, 3, 0).unwrap();
        let rgba = session.readback_rgba().unwrap();
        let got = u32::from_le_bytes(pixel_at(&rgba, 4, 2, 2));
        assert_eq!(
            got, expected,
            "BFI(off={offset}, cnt={count}) got 0x{got:08X}, expected 0x{expected:08X}"
        );
    }
    assert_eq!(session.finish().unwrap().error_count, 0);
}

#[test]
fn rtx_blend_dst_alpha_ignored_alpha_and_format_blend_support() {
    let ctx = VkHeadlessContext::new(&VkHeadlessConfig {
        require_validation: true,
        extra_instance_extensions: Vec::new(),
        extra_device_extensions: Vec::new(),
        device_name_filter: None,
    })
    .unwrap();
    let policies = PolicySet::resolve(&[], None).effective;
    let cfg =
        Maxwell3dSessionConfig::from_policy_set_rt(4, 4, MaxwellRtFormat::X8B8G8R8Unorm, &policies);
    let mut session = Maxwell3dVkSession::new(ctx, &cfg).unwrap();
    let ctx = session.context.as_ref().unwrap();
    assert_eq!(
        verify_color_target_format_supported(ctx, vk::Format::R8G8B8A8_UNORM),
        Ok(true)
    );
    assert_eq!(
        verify_color_target_format_supported(ctx, vk::Format::R32_UINT),
        Ok(false)
    );
    assert_eq!(
        verify_color_target_format_supported(ctx, vk::Format::UNDEFINED),
        Err(VkBackendError::UnsupportedPacket(
            "unsupported_maxwell_rt_vk_format"
        ))
    );

    let vs = vs_passthrough_pos();
    let fs = fs_const_u32_r0(1.0f32.to_bits());
    let layout = pos_only_layout();
    let verts = fullscreen_triangle_verts();
    let vp = Maxwell3dViewport::full_target(4, 4).unwrap();
    let sc = Maxwell3dScissor::full_target(4, 4);
    session
        .clear_target_typed(Some(Maxwell3dClearColor::Float([0.0, 0.0, 1.0, 1.0])), None)
        .unwrap();

    // DstAlpha / OneMinusDstAlpha in any factor slot fails closed on X* RT.
    for bad_blend in [
        BlendState {
            enable: true,
            src_color: BlendFactor::DstAlpha,
            ..BlendState::default()
        },
        BlendState {
            enable: true,
            dst_color: BlendFactor::OneMinusDstAlpha,
            ..BlendState::default()
        },
        BlendState {
            enable: true,
            src_alpha: BlendFactor::DstAlpha,
            ..BlendState::default()
        },
        BlendState {
            enable: true,
            dst_alpha: BlendFactor::OneMinusDstAlpha,
            ..BlendState::default()
        },
    ] {
        let desc = Maxwell3dDrawDesc {
            vs_bytecode: &vs,
            gs_bytecode: None,
            fs_bytecode: &fs,
            topology: Maxwell3dTopology::TriangleList,
            vertex_layout: &layout,
            vertex_buffers: &[(0, &verts)],
            cbufs: &[],
            viewport: vp,
            scissor: sc,
            depth_state: DepthState::default(),
            stencil_state: StencilState::default(),
            blend_state: bad_blend,
            rasterizer_state: RasterizerState::default(),
        };
        assert_eq!(
            session.draw_arrays(&desc, 3, 0),
            Err(VkBackendError::UnsupportedPacket(
                "blend_dst_alpha_on_ignored_alpha_rt"
            ))
        );
    }

    // Non-DstAlpha blend succeeds on X8B8G8R8Unorm, and disabled blend with DstAlpha succeeds.
    for ok_blend in [
        BlendState::alpha_blend(),
        BlendState {
            enable: false,
            src_color: BlendFactor::DstAlpha,
            ..BlendState::default()
        },
    ] {
        let desc = Maxwell3dDrawDesc {
            vs_bytecode: &vs,
            gs_bytecode: None,
            fs_bytecode: &fs,
            topology: Maxwell3dTopology::TriangleList,
            vertex_layout: &layout,
            vertex_buffers: &[(0, &verts)],
            cbufs: &[],
            viewport: vp,
            scissor: sc,
            depth_state: DepthState::default(),
            stencil_state: StencilState::default(),
            blend_state: ok_blend,
            rasterizer_state: RasterizerState::default(),
        };
        session.draw_arrays(&desc, 3, 0).unwrap();
    }

    // Simulated non-blendable target rejects enabled blend and allows disabled blend.
    session.targets[0].supports_blend = false;
    let blend_on_desc = Maxwell3dDrawDesc {
        vs_bytecode: &vs,
        gs_bytecode: None,
        fs_bytecode: &fs,
        topology: Maxwell3dTopology::TriangleList,
        vertex_layout: &layout,
        vertex_buffers: &[(0, &verts)],
        cbufs: &[],
        viewport: vp,
        scissor: sc,
        depth_state: DepthState::default(),
        stencil_state: StencilState::default(),
        blend_state: BlendState::alpha_blend(),
        rasterizer_state: RasterizerState::default(),
    };
    assert_eq!(
        session.draw_arrays(&blend_on_desc, 3, 0),
        Err(VkBackendError::UnsupportedPacket(
            "unsupported_maxwell_rt_vk_blend_format"
        ))
    );
    let blend_off_desc = Maxwell3dDrawDesc {
        blend_state: BlendState::default(),
        rasterizer_state: RasterizerState::default(),
        ..blend_on_desc
    };
    session.draw_arrays(&blend_off_desc, 3, 0).unwrap();
    let report = session.finish().unwrap();
    assert_eq!(report.error_count, 0);
    assert_eq!(report.warning_count, 0);
}

#[test]
fn rtx_zero_instances_and_prefetch_dst_alpha_fail_closed() {
    let ctx = VkHeadlessContext::new(&VkHeadlessConfig {
        require_validation: true,
        extra_instance_extensions: Vec::new(),
        extra_device_extensions: Vec::new(),
        device_name_filter: None,
    })
    .unwrap();
    let policies = PolicySet::resolve(&[], None).effective;
    let cfg =
        Maxwell3dSessionConfig::from_policy_set_rt(4, 4, MaxwellRtFormat::X8B8G8R8Unorm, &policies);
    let mut session = Maxwell3dVkSession::new(ctx, &cfg).unwrap();
    let vs = vs_passthrough_pos();
    let fs = fs_const_u32_r0(1.0f32.to_bits());
    let layout = pos_only_layout();
    let verts = fullscreen_triangle_verts();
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
        depth_state: DepthState::default(),
        stencil_state: StencilState::default(),
        blend_state: BlendState::default(),
        rasterizer_state: RasterizerState::default(),
    };
    // [D4] instance_count == 0 is a no-op (matches Vibeden/Vulkan).
    assert_eq!(session.draw_arrays_instanced(&desc, 3, 0, 0, 0), Ok(()));
    assert_eq!(
        session.draw_indexed_instanced(
            &desc,
            &[0, 0, 1, 0, 2, 0],
            Maxwell3dIndexType::U16,
            3,
            0,
            0,
            0,
            0
        ),
        Ok(())
    );
    assert_eq!(
        session.prefetch_pipeline(PipelineCompileRequest {
            vs_bytecode: vs,
            gs_bytecode: None,
            fs_bytecode: fs,
            target_format: MaxwellRtFormat::X8B8G8R8Unorm,
            depth_format: MaxwellDepthFormat::D32SfloatS8Uint,
            topology: Maxwell3dTopology::TriangleList,
            vertex_layout: layout,
            depth_state: DepthState::default(),
            stencil_state: StencilState::default(),
            blend_state: BlendState {
                enable: true,
                src_color: BlendFactor::DstAlpha,
                ..BlendState::default()
            },
            rasterizer_state: RasterizerState {
                cull_mode: CullMode::Back,
                front_face: FrontFace::Clockwise,
                ..RasterizerState::default()
            },
        }),
        Err(VkBackendError::UnsupportedPacket(
            "blend_dst_alpha_on_ignored_alpha_rt"
        ))
    );
    let report = session.finish().unwrap();
    assert_eq!(report.error_count, 0);
    assert_eq!(report.warning_count, 0);
}

#[test]
fn rtx_w18_delta_large_points_disabled_rejects_fixed_half_and_programmable_vs() {
    let mut limits = test_device_limits();
    limits.large_points = false;
    let ps_attr = [viberden_shader::AttrId::PointSize];
    assert_eq!(
        validate_programmable_point_size(Maxwell3dTopology::PointList, None, &ps_attr, &limits),
        Err(VkBackendError::UnsupportedDeviceFeature(
            "maxwell3d_large_points_unsupported"
        ))
    );
    assert!(
        validate_programmable_point_size(Maxwell3dTopology::TriangleList, None, &ps_attr, &limits)
            .is_ok()
    );
    assert!(
        validate_programmable_point_size(
            Maxwell3dTopology::PointList,
            Some(1.0_f32.to_bits()),
            &ps_attr,
            &limits
        )
        .is_ok()
    );
    assert!(
        validate_programmable_point_size(Maxwell3dTopology::PointList, None, &[], &limits).is_ok()
    );

    let ctx = VkHeadlessContext::new_with_large_points(
        &VkHeadlessConfig {
            require_validation: true,
            extra_instance_extensions: Vec::new(),
            extra_device_extensions: Vec::new(),
            device_name_filter: None,
        },
        false,
    )
    .unwrap();
    assert!(!ctx.large_points_enabled());
    let cfg = Maxwell3dSessionConfig::from_policy_set_rt(
        8,
        8,
        MaxwellRtFormat::A8B8G8R8Unorm,
        &PolicySet::default(),
    );
    let mut session = Maxwell3dVkSession::new(ctx, &cfg).unwrap();
    let sentinel = [0x11_u8, 0x22, 0x33, 0xFF];
    let initial_rt: Vec<u8> = sentinel.repeat(64);
    session.upload_color_target_raw(&initial_rt).unwrap();

    // VS writing gl_Position from attr0 + programmable gl_PointSize = 4.0 (AST 0x6C).
    let vs_hdr = viberden_shader::MaxwellHeader::synthetic_vertex(&[(0, 0xF)], 0xF, &[]);
    let pred_pt: u64 = 7 << 16;
    let ald_pos_v4 =
        (0xEFD8_u64 << 48) | (3_u64 << 47) | (0x80_u64 << 20) | pred_pt | (255_u64 << 8);
    let mov_ps4 =
        (0x0100_u64 << 48) | (u64::from(4.0_f32.to_bits()) << 20) | pred_pt | (0x0F_u64 << 12) | 4;
    let ast_pos_v4 =
        (0xEFF0_u64 << 48) | (3_u64 << 47) | (0x70_u64 << 20) | pred_pt | (255_u64 << 8);
    let ast_ps = (0xEFF0_u64 << 48) | (0x6C_u64 << 20) | pred_pt | (255_u64 << 8) | 4;
    let exit = (0xE300_u64 << 48) | pred_pt | 0x0F;
    let mut vs_prog_ps = vs_hdr.to_vec();
    vs_prog_ps.extend_from_slice(&viberden_shader::frontend::maxwell::pack_bundles(&[
        ald_pos_v4, mov_ps4, ast_pos_v4, ast_ps, exit,
    ]));
    let fs = fs_solid_color(1.0, 0.0, 0.0, 1.0);
    let layout = pos_only_layout();
    let mut verts = Vec::with_capacity(16);
    for v in [0.0_f32, 0.0, 0.0, 1.0] {
        verts.extend_from_slice(&v.to_le_bytes());
    }

    // 1. Programmable VS AST 0x6C=4.0 on PointList with large_points=false -> rejected, RT untouched.
    let desc_prog = Maxwell3dDrawDesc {
        vs_bytecode: &vs_prog_ps,
        gs_bytecode: None,
        fs_bytecode: &fs,
        topology: Maxwell3dTopology::PointList,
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
    assert_eq!(
        session.draw_arrays(&desc_prog, 1, 0),
        Err(VkBackendError::UnsupportedDeviceFeature(
            "maxwell3d_large_points_unsupported"
        ))
    );
    assert_eq!(session.readback_rgba().unwrap(), initial_rt);

    // 2. Fixed POINT_SIZE = 0.5 on PointList with large_points=false -> rejected, RT untouched.
    let desc_half = Maxwell3dDrawDesc {
        rasterizer_state: RasterizerState {
            fixed_point_size_bits: Some(0.5_f32.to_bits()),
            ..RasterizerState::default()
        },
        ..desc_prog
    };
    assert_eq!(
        session.draw_arrays(&desc_half, 1, 0),
        Err(VkBackendError::UnsupportedDeviceFeature(
            "maxwell3d_large_points_unsupported"
        ))
    );
    assert_eq!(session.readback_rgba().unwrap(), initial_rt);

    // 3. Fixed POINT_SIZE = 1.0 on PointList with large_points=false -> succeeds.
    let desc_one = Maxwell3dDrawDesc {
        rasterizer_state: RasterizerState {
            fixed_point_size_bits: Some(1.0_f32.to_bits()),
            ..RasterizerState::default()
        },
        ..desc_prog
    };
    session.draw_arrays(&desc_one, 1, 0).unwrap();
    let after_one = session.readback_rgba().unwrap();
    assert_ne!(after_one, initial_rt);

    let report = session.finish().unwrap();
    assert_eq!(report.error_count, 0);
    assert_eq!(report.warning_count, 0);
}

#[test]
fn rtx_w25a_graphics_storage_image_sust_d() {
    // Live RX 9070 XT draw: fragment shader executes typed bound SUST.D.2D (R32ui) writing
    // 0xDEAD_BEEF to pixel (0, 0) of a 2x2 storage image in descriptor set 0, verifying
    // exact readback bytes and missing-binding fail-closed with 0 VL errors.
    use crate::Maxwell3dStorageImageInput;
    use viberden_shader::storage_image_descriptor_binding;

    let mut session = w22c_open_2x2_rgba_session();
    let vs = vs_passthrough_pos();
    // R0 = 0xDEAD_BEEF, R4 = 0 (x), R5 = 0 (y), SUST.D.2D [R4, R5], R0 (R32ui, bound off 0).
    let sust_d = (0xEB20u64 << 48)
        | (1u64 << 52)
        | (1u64 << 51)
        | (3u64 << 33)
        | (4u64 << 20)
        | PRED_PT
        | (4u64 << 8);
    let fs_sust = build_stream(
        MaxwellHeader::synthetic_fragment(&[], 0xF, false),
        &[
            enc_mov32i(0, 0xDEAD_BEEF),
            enc_mov32i(4, 0),
            enc_mov32i(5, 0),
            sust_d,
            enc_mov32i(0, 0.0_f32.to_bits()),
            enc_mov32i(1, 1.0_f32.to_bits()),
            enc_mov32i(2, 0.0_f32.to_bits()),
            enc_mov32i(3, 1.0_f32.to_bits()),
            enc_exit(),
        ],
    );
    let layout = pos_only_layout();
    let verts = fullscreen_triangle_verts();
    let desc = Maxwell3dDrawDesc {
        vs_bytecode: &vs,
        gs_bytecode: None,
        fs_bytecode: &fs_sust,
        topology: Maxwell3dTopology::TriangleList,
        vertex_layout: &layout,
        vertex_buffers: &[(0, &verts)],
        cbufs: &[],
        viewport: Maxwell3dViewport::full_target(2, 2).unwrap(),
        scissor: Maxwell3dScissor::full_target(2, 2),
        depth_state: DepthState::default(),
        stencil_state: StencilState::default(),
        blend_state: BlendState::default(),
        rasterizer_state: RasterizerState::default(),
    };
    session.clear_target(Some([0.0; 4]), None).unwrap();

    // Missing storage image binding fails closed before submission with 0 VL errors.
    assert_eq!(
        session.draw_arrays(&desc, 3, 0).unwrap_err(),
        VkBackendError::RecorderStateViolation("missing_storage_image_binding")
    );

    let initial_img = [0u8; 2 * 2 * 4];
    let binding = storage_image_descriptor_binding(ShaderStage::Fragment, 0);
    let si_input = Maxwell3dStorageImageInput {
        stage: ShaderStage::Fragment,
        descriptor_binding: binding,
        target: viberden_shader::TexTarget::Color2D,
        vk_format: vk::Format::R32_UINT,
        width: 2,
        height: 2,
        depth: 1,
        array_layers: 1,
        writable: true,
        pixels: &initial_img,
    };
    // Stage mismatch, zero width, and zero height fail closed before submission.
    let wrong_stage = Maxwell3dStorageImageInput {
        stage: ShaderStage::Vertex,
        ..si_input
    };
    assert_eq!(
        session
            .draw_arrays_instanced_mrt_with_resources(&desc, &[], &[], &[wrong_stage], 3, 1, 0, 0)
            .unwrap_err(),
        VkBackendError::RecorderStateViolation("missing_storage_image_binding")
    );
    let zero_w = Maxwell3dStorageImageInput {
        width: 0,
        ..si_input
    };
    assert_eq!(
        session
            .draw_arrays_instanced_mrt_with_resources(&desc, &[], &[], &[zero_w], 3, 1, 0, 0)
            .unwrap_err(),
        VkBackendError::RecorderStateViolation("storage_image_zero_extent")
    );
    let zero_h = Maxwell3dStorageImageInput {
        height: 0,
        ..si_input
    };
    assert_eq!(
        session
            .draw_arrays_instanced_mrt_with_resources(&desc, &[], &[], &[zero_h], 3, 1, 0, 0)
            .unwrap_err(),
        VkBackendError::RecorderStateViolation("storage_image_zero_extent")
    );
    // Non-writable input suppresses readback (kills `spec.writable && input.writable` -> `||`).
    let ro_input = Maxwell3dStorageImageInput {
        writable: false,
        ..si_input
    };
    let (_, ro_rb) = session
        .draw_arrays_instanced_mrt_with_resources(&desc, &[], &[], &[ro_input], 3, 1, 0, 0)
        .unwrap();
    assert_eq!(ro_rb.len(), 0);

    // Duplicate (stage, descriptor_binding) fails closed ([D2]).
    assert_eq!(
        session
            .draw_arrays_instanced_mrt_with_resources(
                &desc,
                &[],
                &[],
                &[si_input, si_input],
                3,
                1,
                0,
                0,
            )
            .unwrap_err(),
        VkBackendError::RecorderStateViolation("duplicate_storage_image_binding")
    );

    let (ssbo_rb, img_rb) = session
        .draw_arrays_instanced_mrt_with_resources(&desc, &[], &[], &[si_input], 3, 1, 0, 0)
        .unwrap();
    assert_eq!(ssbo_rb.len(), 0);
    assert_eq!(img_rb.len(), 1);
    assert_eq!(img_rb[0].0, binding);
    assert_eq!(&img_rb[0].1[0..4], &0xDEAD_BEEFu32.to_le_bytes());
    assert_eq!(&img_rb[0].1[4..16], &[0u8; 12]);
    assert_eq!(session.finish().unwrap().error_count, 0);
}

#[test]
fn rtx_w24a_vs_layer_viewport_index_and_clip_distance() {
    // Live draws whose VS writes Layer (0x064), ViewportIndex (0x068) and ClipDistance0 (0x2C0),
    // with 0 VL errors.
    let mut session = w22c_open_2x2_rgba_session();
    let limits = session.device_limits();
    let caps = limits.to_shader_device_caps();
    assert!(
        limits.shader_viewport_index_layer,
        "RX 9070 XT supports Vulkan 1.2 shaderOutputViewportIndex + shaderOutputLayer"
    );
    assert!(caps.supports_shader_viewport_index_layer);
    assert!(
        caps.supports_storage_image_read_without_format
            && caps.supports_storage_image_write_without_format,
        "RX 9070 XT supports storage image read/write without format"
    );
    assert!(limits.shader_clip_distance);
    assert!(limits.geometry_shader);
    assert!(limits.tessellation_shader);
    assert!(limits.multi_viewport);
    assert_eq!(
        caps.supports_shader_clip_distance,
        limits.shader_clip_distance
    );
    assert!(caps.supports_shader_clip_distance);
    assert!(caps.supports_tessellation_shader);

    let vs_layer = build_stream(
        MaxwellHeader::synthetic_vertex(&[(0, 0xF)], 0xF, &[]),
        &[
            enc_ald(0, 0x80, 3),
            enc_ast(0, 0x70, 3),
            enc_mov32i(4, 0),
            enc_ast(4, 0x64, 0), // Layer = 0, the only one the target has
            enc_exit(),
        ],
    );
    let vs_viewport = build_stream(
        MaxwellHeader::synthetic_vertex(&[(0, 0xF)], 0xF, &[]),
        &[
            enc_ald(0, 0x80, 3),
            enc_ast(0, 0x70, 3),
            enc_mov32i(4, 0),
            enc_ast(4, 0x68, 0), // ViewportIndex = 0
            enc_exit(),
        ],
    );
    let vs_clip = build_stream(
        MaxwellHeader::synthetic_vertex(&[(0, 0xF)], 0xF, &[]),
        &[
            enc_ald(0, 0x80, 3),
            enc_ast(0, 0x70, 3),
            enc_mov32i(5, (-1.0_f32).to_bits()),
            enc_ast(5, 0x2C0, 0), // ClipDistance[0] -> rejected fail-closed (#292 [B3])
            enc_exit(),
        ],
    );
    let fs_green = fs_solid_color(0.0, 1.0, 0.0, 1.0);
    let layout = pos_only_layout();
    let verts = fullscreen_triangle_verts();
    let base_desc = Maxwell3dDrawDesc {
        vs_bytecode: &vs_layer,
        gs_bytecode: None,
        fs_bytecode: &fs_green,
        topology: Maxwell3dTopology::TriangleList,
        vertex_layout: &layout,
        vertex_buffers: &[(0, &verts)],
        cbufs: &[],
        viewport: Maxwell3dViewport::full_target(2, 2).unwrap(),
        scissor: Maxwell3dScissor::full_target(2, 2),
        depth_state: DepthState::default(),
        stencil_state: StencilState::default(),
        blend_state: BlendState::default(),
        rasterizer_state: RasterizerState::default(),
    };
    for (label, vs) in [("Layer", &vs_layer), ("ViewportIndex", &vs_viewport)] {
        let desc = Maxwell3dDrawDesc {
            vs_bytecode: vs,
            ..base_desc
        };
        session.clear_target(Some([0.0; 4]), None).unwrap();
        session.draw_arrays(&desc, 3, 0).unwrap();
        for px in session.readback_rgba().unwrap().as_chunks::<4>().0 {
            assert_eq!(px, &[0, 255, 0, 255], "{label}");
        }
    }
    session.clear_target(Some([0.0; 4]), None).unwrap();
    // Wave 25 Delta-1 (#303 [B1]):
    // 1. user_clip_enable == 0: VS writes to ClipDistance[0] (-1.0) are discarded -> draws green.
    let clip_desc = Maxwell3dDrawDesc {
        vs_bytecode: &vs_clip,
        ..base_desc
    };
    session.draw_arrays(&clip_desc, 3, 0).unwrap();
    let rgba = session.readback_rgba().unwrap();
    for px in rgba.as_chunks::<4>().0 {
        assert_eq!(px, &[0, 255, 0, 255]);
    }
    // 2. user_clip_enable == 0x01 on real RX 9070 XT: hardware clips the triangle -> clear color.
    session.clear_target(Some([0.0; 4]), None).unwrap();
    let clip_on_desc = Maxwell3dDrawDesc {
        vs_bytecode: &vs_clip,
        rasterizer_state: RasterizerState {
            user_clip_enable: 0x01,
            ..RasterizerState::default()
        },
        ..base_desc
    };
    session.draw_arrays(&clip_on_desc, 3, 0).unwrap();
    let rgba_clipped = session.readback_rgba().unwrap();
    for px in rgba_clipped.as_chunks::<4>().0 {
        assert_eq!(px, &[0, 0, 0, 0]);
    }
    // 3. When supports_shader_clip_distance is true -> Ok; when false -> fail closed.
    let clip_enabled_cfg = viberden_shader::TranslateConfig {
        device_caps: caps,
        user_clip_enable: 0x01,
        ..viberden_shader::TranslateConfig::default()
    };
    assert!(viberden_shader::translate_maxwell_to_spirv(&vs_clip, &clip_enabled_cfg).is_ok());
    let mut caps_no_clip = caps;
    caps_no_clip.supports_shader_clip_distance = false;
    let clip_disabled_caps_cfg = viberden_shader::TranslateConfig {
        device_caps: caps_no_clip,
        user_clip_enable: 0x01,
        ..viberden_shader::TranslateConfig::default()
    };
    assert!(matches!(
        viberden_shader::translate_maxwell_to_spirv(&vs_clip, &clip_disabled_caps_cfg),
        Err(viberden_shader::ShaderError::UnsupportedFeature { .. })
    ));
    assert_eq!(session.finish().unwrap().error_count, 0);
}

#[test]
fn w25a_geometry_shader_topology_key_and_feature_gate() {
    use super::super::pipeline::compute_pipeline_key_with_depth_policy;
    use crate::Maxwell3dSampleCount;
    use viberden_policy::DepthD24EarlyZMode;
    use viberden_shader::{GeometryInputTopology, GeometryOutputTopology, TranslateConfig};

    assert_eq!(
        Maxwell3dTopology::PointList.to_geometry_input_topology(),
        GeometryInputTopology::Points
    );
    assert_eq!(
        Maxwell3dTopology::LineList.to_geometry_input_topology(),
        GeometryInputTopology::Lines
    );
    assert_eq!(
        Maxwell3dTopology::LineStrip.to_geometry_input_topology(),
        GeometryInputTopology::Lines
    );
    assert_eq!(
        Maxwell3dTopology::TriangleList.to_geometry_input_topology(),
        GeometryInputTopology::Triangles
    );
    assert_eq!(
        Maxwell3dTopology::TriangleStrip.to_geometry_input_topology(),
        GeometryInputTopology::Triangles
    );

    let vs = vs_passthrough_pos();
    let fs = fs_solid_color(0.0, 1.0, 1.0, 1.0);
    let gs = build_stream(
        MaxwellHeader::synthetic_geometry(GeometryOutputTopology::TriangleStrip, 3, 1, 0xF),
        &[enc_exit()],
    );
    let layout = pos_only_layout();
    let cfg = TranslateConfig::default();

    // Fail closed when device_limits.geometry_shader == false.
    let lim_no_gs = Maxwell3dDeviceLimits {
        geometry_shader: false,
        ..test_device_limits()
    };
    assert!(matches!(
        compute_pipeline_key_with_depth_policy(
            &vs,
            None,
            None,
            Some(&gs),
            &fs,
            &[Some(MaxwellRtFormat::A8B8G8R8Unorm)],
            MaxwellDepthFormat::D32SfloatS8Uint,
            Maxwell3dTopology::PointList,
            &layout,
            DepthState::default(),
            StencilState::default(),
            &[BlendState::default()],
            &RasterizerState::default(),
            &lim_no_gs,
            &cfg,
            DepthD24EarlyZMode::EarlyZPreserved,
            Maxwell3dSampleCount::S1,
        ),
        Err(VkBackendError::MissingBaselineFeature(_))
    ));

    // Pipeline key distinguishes None vs Some(gs) and PointList vs TriangleList input topology.
    let lim_gs = test_device_limits();
    let k_none = compute_pipeline_key_with_depth_policy(
        &vs,
        None,
        None,
        None,
        &fs,
        &[Some(MaxwellRtFormat::A8B8G8R8Unorm)],
        MaxwellDepthFormat::D32SfloatS8Uint,
        Maxwell3dTopology::PointList,
        &layout,
        DepthState::default(),
        StencilState::default(),
        &[BlendState::default()],
        &RasterizerState::default(),
        &lim_gs,
        &cfg,
        DepthD24EarlyZMode::EarlyZPreserved,
        Maxwell3dSampleCount::S1,
    )
    .unwrap();
    let k_pts = compute_pipeline_key_with_depth_policy(
        &vs,
        None,
        None,
        Some(&gs),
        &fs,
        &[Some(MaxwellRtFormat::A8B8G8R8Unorm)],
        MaxwellDepthFormat::D32SfloatS8Uint,
        Maxwell3dTopology::PointList,
        &layout,
        DepthState::default(),
        StencilState::default(),
        &[BlendState::default()],
        &RasterizerState::default(),
        &lim_gs,
        &cfg,
        DepthD24EarlyZMode::EarlyZPreserved,
        Maxwell3dSampleCount::S1,
    )
    .unwrap();
    let k_tris = compute_pipeline_key_with_depth_policy(
        &vs,
        None,
        None,
        Some(&gs),
        &fs,
        &[Some(MaxwellRtFormat::A8B8G8R8Unorm)],
        MaxwellDepthFormat::D32SfloatS8Uint,
        Maxwell3dTopology::TriangleList,
        &layout,
        DepthState::default(),
        StencilState::default(),
        &[BlendState::default()],
        &RasterizerState::default(),
        &lim_gs,
        &cfg,
        DepthD24EarlyZMode::EarlyZPreserved,
        Maxwell3dSampleCount::S1,
    )
    .unwrap();
    assert!(k_none.gs_cache_key.is_none());
    assert!(k_pts.gs_cache_key.is_some());
    assert_ne!(k_pts.gs_cache_key, k_tris.gs_cache_key);
}

#[test]
fn w25a_b1_geometry_stage_cbuf_texture_and_barrier() {
    let lim_gs = test_device_limits();
    assert!(validate_and_index_cbufs(&[(ShaderStage::Geometry, 0, &[0u8; 16])]).is_ok());
    let tex2d = Maxwell3dTexture2dUpload {
        width: 1,
        height: 1,
        format: PixelFormat::Rgba8Unorm,
        pixels: &[0u8; 4],
        sampler: Maxwell3dSamplerConfig::default(),
    };
    assert!(
        crate::maxwell_3d_state::validate_texture_2d_upload(
            ShaderStage::Geometry,
            0,
            &tex2d,
            4096,
        )
        .is_ok()
    );
    let tex_up = Maxwell3dTextureUpload {
        is_texel_buffer: false,
        texel_window: None,
        vk_format: vk::Format::R8G8B8A8_UNORM,
        is_bc: false,
        aspect: vk::ImageAspectFlags::COLOR,
        target: viberden_shader::TexTarget::Color2D,
        width: 1,
        height: 1,
        depth: 1,
        array_layers: 1,
        view_layers: 1,
        mip_levels: 1,
        swizzle: [vk::ComponentSwizzle::IDENTITY; 4],
        mip_regions: Arc::from([crate::maxwell_3d_state::Maxwell3dMipCopyRegion {
            mip_level: 0,
            width: 1,
            height: 1,
            depth: 1,
            buffer_offset: 0,
            buffer_row_length: 0,
            buffer_image_height: 0,
        }]),
        data: &[0u8; 4],
        astc_gpu_block_dims: None,
        sampler: Maxwell3dSamplerConfig::default(),
    };
    assert!(
        Maxwell3dVkSession::validate_texture_upload(ShaderStage::Geometry, 0, &tex_up, &lim_gs,)
            .is_ok()
    );
    assert!(
        Maxwell3dVkSession::validate_texture_upload(ShaderStage::Compute, 0, &tex_up, &lim_gs,)
            .is_err()
    );
    assert_eq!(
        crate::maxwell_3d_state::image_barrier_range_sync(
            vk::ImageLayout::UNDEFINED,
            vk::ImageLayout::TRANSFER_DST_OPTIMAL,
        )
        .2,
        vk::PipelineStageFlags::TRANSFER
    );
    assert_eq!(
        crate::maxwell_3d_state::image_barrier_range_sync(
            vk::ImageLayout::TRANSFER_DST_OPTIMAL,
            vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
        )
        .2,
        vk::PipelineStageFlags::COMPUTE_SHADER | vk::PipelineStageFlags::ALL_GRAPHICS
    );
}

#[test]
fn rtx_w25a_geometry_shader_triangle_strip() {
    // Live RX 9070 XT draw: VS passes a single point vertex; GS expands it via 3x OUT.EMIT +
    // OUT.CUT into a fullscreen TriangleStrip; FS outputs cyan [0, 255, 255, 255] with 0 VL errors.
    use viberden_shader::GeometryOutputTopology;

    let mut session = w22c_open_2x2_rgba_session();
    let vs = vs_passthrough_pos();
    let fs = fs_solid_color(0.0, 1.0, 1.0, 1.0);
    let enc_out = |emit: bool, cut: bool| -> u64 {
        (0xF6E0u64 << 48)
            | (u64::from(cut) << 40)
            | (u64::from(emit) << 39)
            | PRED_PT
            | (255u64 << 8)
            | 255
    };
    let gs = build_stream(
        MaxwellHeader::synthetic_geometry(GeometryOutputTopology::TriangleStrip, 3, 1, 0xF),
        &[
            // Vertex 0: (-1.0, -1.0, 0.0, 1.0)
            enc_mov32i(0, (-1.0_f32).to_bits()),
            enc_mov32i(1, (-1.0_f32).to_bits()),
            enc_mov32i(2, 0.0_f32.to_bits()),
            enc_mov32i(3, 1.0_f32.to_bits()),
            enc_ast(0, 0x70, 3),
            enc_out(true, false),
            // Vertex 1: (3.0, -1.0, 0.0, 1.0)
            enc_mov32i(0, 3.0_f32.to_bits()),
            enc_mov32i(1, (-1.0_f32).to_bits()),
            enc_ast(0, 0x70, 3),
            enc_out(true, false),
            // Vertex 2: (-1.0, 3.0, 0.0, 1.0) + EMIT + CUT
            enc_mov32i(0, (-1.0_f32).to_bits()),
            enc_mov32i(1, 3.0_f32.to_bits()),
            enc_ast(0, 0x70, 3),
            enc_out(true, true),
            enc_exit(),
        ],
    );
    let layout = pos_only_layout();
    // Single point vertex at origin; GS expands it into a fullscreen triangle.
    let one_pt: Vec<u8> = [0.0_f32, 0.0, 0.0, 1.0]
        .iter()
        .flat_map(|f| f.to_le_bytes())
        .collect();
    let desc = Maxwell3dDrawDesc {
        vs_bytecode: &vs,
        gs_bytecode: Some(&gs),
        fs_bytecode: &fs,
        topology: Maxwell3dTopology::PointList,
        vertex_layout: &layout,
        vertex_buffers: &[(0, &one_pt)],
        cbufs: &[],
        viewport: Maxwell3dViewport::full_target(2, 2).unwrap(),
        scissor: Maxwell3dScissor::full_target(2, 2),
        depth_state: DepthState::default(),
        stencil_state: StencilState::default(),
        blend_state: BlendState::default(),
        rasterizer_state: RasterizerState::default(),
    };
    session.clear_target(Some([0.0; 4]), None).unwrap();
    session.draw_arrays(&desc, 1, 0).unwrap();

    let rgba = session.readback_rgba().unwrap();
    for y in 0..2 {
        for x in 0..2 {
            assert_eq!(pixel_at(&rgba, 2, x, y), [0, 255, 255, 255]);
        }
    }
    assert_eq!(session.finish().unwrap().error_count, 0);

    // Also exercise PipelineCompilePool async worker_loop with gs_bytecode = Some(...).
    let ctx_async = VkHeadlessContext::new(&VkHeadlessConfig {
        require_validation: true,
        extra_instance_extensions: Vec::new(),
        extra_device_extensions: Vec::new(),
        device_name_filter: None,
    })
    .unwrap();
    let policies = PolicySet::resolve(&[], None).effective;
    let mut cfg_async =
        Maxwell3dSessionConfig::from_policy_set(2, 2, PixelFormat::Rgba8Unorm, &policies);
    cfg_async.async_compile = AsyncPipelineCompileMode::Graphics;
    let mut async_session = Maxwell3dVkSession::new(ctx_async, &cfg_async).unwrap();
    async_session
        .prefetch_pipeline(PipelineCompileRequest {
            vs_bytecode: vs.clone(),
            gs_bytecode: Some(gs.clone()),
            fs_bytecode: fs.clone(),
            target_format: MaxwellRtFormat::A8B8G8R8Unorm,
            depth_format: MaxwellDepthFormat::D32SfloatS8Uint,
            topology: Maxwell3dTopology::PointList,
            vertex_layout: layout.clone(),
            depth_state: DepthState::default(),
            stencil_state: StencilState::default(),
            blend_state: BlendState::default(),
            rasterizer_state: RasterizerState::default(),
        })
        .unwrap();
    async_session.clear_target(Some([0.0; 4]), None).unwrap();
    async_session.draw_arrays(&desc, 1, 0).unwrap();
    assert_eq!(async_session.finish().unwrap().error_count, 0);
}

#[test]
fn rtx_w26a1_tessellation_tcs_tes_and_clip_distance() {
    use super::super::pipeline::Maxwell3dTessellationStages;

    let ctx = VkHeadlessContext::new(&VkHeadlessConfig {
        require_validation: true,
        extra_instance_extensions: Vec::new(),
        extra_device_extensions: Vec::new(),
        device_name_filter: None,
    })
    .unwrap();
    let policies = PolicySet::resolve(&[], None).effective;
    let cfg = Maxwell3dSessionConfig::from_policy_set(4, 2, PixelFormat::Rgba8Unorm, &policies);
    let mut session = Maxwell3dVkSession::new(ctx, &cfg).unwrap();

    // Part A: Live ClipDistance[0] = pos.x with user_clip_enable = 0x01 clips left half (x < 0)
    // and renders right half (x > 0) green with 0 VL errors.
    let vs_clip = build_stream(
        MaxwellHeader::synthetic_vertex(&[(0, 0xF)], 0xF, &[]),
        &[
            enc_ald(0, 0x80, 3),  // R0..R3 = attr0 (x, y, z, w)
            enc_ast(0, 0x70, 3),  // Position = R0..R3
            enc_ast(0, 0x2C0, 0), // ClipDistance[0] = R0 (pos.x)
            enc_exit(),
        ],
    );
    let fs_green = fs_solid_color(0.0, 1.0, 0.0, 1.0);
    let layout = pos_only_layout();
    let verts = fullscreen_triangle_verts();
    let clip_desc = Maxwell3dDrawDesc {
        vs_bytecode: &vs_clip,
        gs_bytecode: None,
        fs_bytecode: &fs_green,
        topology: Maxwell3dTopology::TriangleList,
        vertex_layout: &layout,
        vertex_buffers: &[(0, &verts)],
        cbufs: &[],
        viewport: Maxwell3dViewport::full_target(4, 2).unwrap(),
        scissor: Maxwell3dScissor::full_target(4, 2),
        depth_state: DepthState::default(),
        stencil_state: StencilState::default(),
        blend_state: BlendState::default(),
        rasterizer_state: RasterizerState {
            user_clip_enable: 0x01,
            ..RasterizerState::default()
        },
    };
    session.clear_target(Some([0.0; 4]), None).unwrap();
    session.draw_arrays(&clip_desc, 3, 0).unwrap();
    let rgba_clip = session.readback_rgba().unwrap();
    // Left half (x=0,1) clipped -> black [0,0,0,0]; right half (x=2,3) -> green [0,255,0,255].
    assert_eq!(pixel_at(&rgba_clip, 4, 0, 0), [0, 0, 0, 0]);
    assert_eq!(pixel_at(&rgba_clip, 4, 1, 0), [0, 0, 0, 0]);
    assert_eq!(pixel_at(&rgba_clip, 4, 2, 0), [0, 255, 0, 255]);
    assert_eq!(pixel_at(&rgba_clip, 4, 3, 0), [0, 255, 0, 255]);

    // Part B: Live VS + TCS + TES + FS tessellation draw on Patches (patch_control_points = 3).
    // TCS sets Outer[0..3] = 1.0 and Inner[0] = 1.0 (patch offsets 0x000..0x010).
    // TES evaluates fullscreen triangle directly from TessCoord (u = 0x2F0, v = 0x2F4):
    // x = -1.0 + 4.0 * u, y = -1.0 + 4.0 * v, z = 0.0, w = 1.0.
    let enc_ast_patch = |reg: u8, off: u16| -> u64 { enc_ast(reg, off, 0) | (1u64 << 31) };
    let tcs = build_stream(
        MaxwellHeader::synthetic_tess_control(3),
        &[
            enc_mov32i(0, 1.0_f32.to_bits()),
            enc_ast_patch(0, 0x000), // TessLevelOuter[0]
            enc_ast_patch(0, 0x004), // TessLevelOuter[1]
            enc_ast_patch(0, 0x008), // TessLevelOuter[2]
            enc_ast_patch(0, 0x010), // TessLevelInner[0]
            enc_exit(),
        ],
    );
    let enc_ffma32i_or_fadd = |dest: u8, src: u8, scale: f32, bias: f32| -> [u64; 3] {
        let fm = (0x5C68u64 << 48)
            | PRED_PT
            | (u64::from(src) << 8)
            | (u64::from(10u8) << 20)
            | u64::from(dest);
        let fa = (0x5C58u64 << 48)
            | PRED_PT
            | (u64::from(dest) << 8)
            | (u64::from(11u8) << 20)
            | u64::from(dest);
        let _ = (scale, bias);
        [enc_mov32i(10, scale.to_bits()), fm, fa]
    };
    let [m_scale, mul_x, add_x] = enc_ffma32i_or_fadd(0, 0, 4.0, -1.0);
    let [_, mul_y, add_y] = enc_ffma32i_or_fadd(1, 1, 4.0, -1.0);
    let tes = build_stream(
        MaxwellHeader::synthetic_tess_eval(0xF),
        &[
            enc_ald(0, 0x2F0, 1),                 // R0 = TessCoord.x, R1 = TessCoord.y
            m_scale,                              // R10 = 4.0
            enc_mov32i(11, (-1.0_f32).to_bits()), // R11 = -1.0
            mul_x,                                // R0 = R0 * 4.0
            add_x,                                // R0 = R0 - 1.0
            mul_y,                                // R1 = R1 * 4.0
            add_y,                                // R1 = R1 - 1.0
            enc_mov32i(2, 0.0_f32.to_bits()),
            enc_mov32i(3, 1.0_f32.to_bits()),
            enc_ast(0, 0x70, 3), // Position = (R0, R1, 0, 1)
            enc_exit(),
        ],
    );
    let fs_blue = fs_solid_color(0.0, 0.0, 1.0, 1.0);
    let vs_pass = vs_passthrough_pos();
    let tess_desc = Maxwell3dDrawDesc {
        vs_bytecode: &vs_pass,
        gs_bytecode: None,
        fs_bytecode: &fs_blue,
        topology: Maxwell3dTopology::Patches,
        vertex_layout: &layout,
        vertex_buffers: &[(0, &verts)],
        cbufs: &[],
        viewport: Maxwell3dViewport::full_target(4, 2).unwrap(),
        scissor: Maxwell3dScissor::full_target(4, 2),
        depth_state: DepthState::default(),
        stencil_state: StencilState::default(),
        blend_state: BlendState::default(),
        rasterizer_state: RasterizerState {
            patch_control_points: 3,
            ..RasterizerState::default()
        },
    };
    session.clear_target(Some([0.0; 4]), None).unwrap();
    let _ = session
        .draw_arrays_instanced_mrt_with_shared_and_tess(
            &tess_desc,
            Some(Maxwell3dTessellationStages {
                tcs_bytecode: &tcs,
                tes_bytecode: &tes,
            }),
            &[],
            &[],
            &[],
            &[],
            3,
            1,
            0,
            0,
        )
        .unwrap();
    let rgba_tess = session.readback_rgba().unwrap();
    for y in 0..2 {
        for x in 0..4 {
            assert_eq!(pixel_at(&rgba_tess, 4, x, y), [0, 0, 255, 255]);
        }
    }
    assert_eq!(session.finish().unwrap().error_count, 0);
}

#[test]
fn execute_draw_fused_produces_exact_color_depth_stencil_readback() {
    let mut session = new_session(4, 4, PixelFormat::Rgba8Unorm);
    let vs = vs_passthrough_pos();
    let fs = fs_solid_color(0.0, 1.0, 0.0, 1.0);
    let verts = encode_f32s(&[
        -1.0, -1.0, 0.25, 1.0, //
        3.0, -1.0, 0.25, 1.0, //
        -1.0, 3.0, 0.25, 1.0,
    ]);
    let layout = Maxwell3dVertexLayout {
        streams: vec![Maxwell3dVertexStreamLayout::vertex(0, 16)],
        attributes: vec![Maxwell3dVertexAttribute {
            location: 0,
            binding: 0,
            offset: 0,
            format: Maxwell3dVertexFormat::Float4,
        }],
    };
    let depth_state = DepthState {
        test_enable: true,
        write_enable: true,
        compare_op: CompareOp::Less,
        ..DepthState::default()
    };
    let stencil_face = StencilFaceState {
        fail_op: crate::maxwell_3d_state::StencilOp::Keep,
        pass_op: crate::maxwell_3d_state::StencilOp::Replace,
        depth_fail_op: crate::maxwell_3d_state::StencilOp::Keep,
        compare_op: CompareOp::Always,
        compare_mask: 0xFF,
        write_mask: 0xFF,
        reference: 0x5A,
    };
    let stencil_state = StencilState {
        enable: true,
        front: stencil_face,
        back: stencil_face,
    };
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
            y: 0.0,
            width: 4.0,
            height: 4.0,
            min_depth: 0.0,
            max_depth: 1.0,
        },
        scissor: Maxwell3dScissor {
            x: 0,
            y: 0,
            width: 4,
            height: 4,
        },
        depth_state,
        stencil_state,
        blend_state: BlendState::default(),
        rasterizer_state: RasterizerState::default(),
    };
    let init_color = vec![0u8; 4 * 4 * 4];
    let init_depth = encode_f32s(&[1.0f32; 16]);
    let init_stencil = vec![0x11u8; 16];
    let out = session
        .execute_draw_fused(FusedDrawRequest {
            xfb_config: None,
            xfb_buffers: &[],
            initial_rt_pixels: &[init_color],
            depth_format: MaxwellDepthFormat::D32SfloatS8Uint,
            initial_depth: Some(&init_depth),
            depth_u24_high_byte_zeroed: false,
            initial_stencil: Some(&init_stencil),
            textures: &[],
            heap: None,
            desc: &desc,
            tessellation: None,
            extra_blend_states: &[],
            ssbos: &[],
            shared_ssbos: &[],
            storage_images: &[],
            kind: DrawKind::Arrays {
                indirect_slot: None,
                vertex_count: 3,
                instance_count: 1,
                first_vertex: 0,
                first_instance: 0,
                instance_id_offset: 0,
            },
            readback_color_count: 1,
            readback_depth: true,
            readback_stencil: true,
            readback_rt_bufs: Vec::new(),
            readback_depth_buf: None,
            readback_stencil_buf: None,
        })
        .unwrap();

    assert_eq!(out.color_raw.len(), 1);
    assert_eq!(pixel_at(&out.color_raw[0], 4, 1, 1), [0, 255, 0, 255]);
    let depth_bytes = out.depth.unwrap();
    let d0 = f32::from_le_bytes(depth_bytes[0..4].try_into().unwrap());
    assert!((d0 - 0.25).abs() < 1e-4, "expected depth 0.25, got {d0}");
    let stencil_bytes = out.stencil.unwrap();
    assert_eq!(stencil_bytes, vec![0x5Au8; 16]);
    session.finish().unwrap();
}

/// Draws a green triangle over the whole target in a submission of its own.
fn lone_green_draw(session: &mut Maxwell3dVkSession) -> Vec<u8> {
    let verts = encode_f32s(&[
        -1.0, -1.0, 0.25, 1.0, //
        3.0, -1.0, 0.25, 1.0, //
        -1.0, 3.0, 0.25, 1.0,
    ]);
    let layout = Maxwell3dVertexLayout {
        streams: vec![Maxwell3dVertexStreamLayout::vertex(0, 16)],
        attributes: vec![Maxwell3dVertexAttribute {
            location: 0,
            binding: 0,
            offset: 0,
            format: Maxwell3dVertexFormat::Float4,
        }],
    };
    let desc = Maxwell3dDrawDesc {
        vs_bytecode: &vs_passthrough_pos(),
        gs_bytecode: None,
        fs_bytecode: &fs_solid_color(0.0, 1.0, 0.0, 1.0),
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
    let mut out = session
        .execute_draw_fused(FusedDrawRequest {
            xfb_config: None,
            xfb_buffers: &[],
            initial_rt_pixels: &[vec![0u8; 4 * 4 * 4]],
            depth_format: MaxwellDepthFormat::D32SfloatS8Uint,
            initial_depth: None,
            depth_u24_high_byte_zeroed: false,
            initial_stencil: None,
            textures: &[],
            heap: None,
            desc: &desc,
            tessellation: None,
            extra_blend_states: &[],
            ssbos: &[],
            shared_ssbos: &[],
            storage_images: &[],
            kind: DrawKind::Arrays {
                indirect_slot: None,
                vertex_count: 3,
                instance_count: 1,
                first_vertex: 0,
                first_instance: 0,
                instance_id_offset: 0,
            },
            readback_color_count: 1,
            readback_depth: false,
            readback_stencil: false,
            readback_rt_bufs: Vec::new(),
            readback_depth_buf: None,
            readback_stencil_buf: None,
        })
        .unwrap();
    out.color_raw.remove(0)
}

#[test]
fn a_draw_that_goes_out_alone_keeps_its_resources_when_a_batch_was_open() {
    let mut session = new_session(4, 4, PixelFormat::Rgba8Unorm);
    for content_id in 1..4 {
        // The upload stays in an open batch, which goes out before the draw.
        session
            .upload_resident_ssbos(&[ResidentSsboUpdate::Upload {
                content_id,
                bytes: Arc::new(vec![0x5A; 4096]),
                host_cached: false,
            }])
            .unwrap();
        assert!(session.pending_cb.is_some());
        assert_eq!(lone_green_draw(&mut session), [0, 255, 0, 255].repeat(16));
    }
    assert_eq!(session.finish().unwrap().error_count, 0);
}

#[test]
fn a_draw_that_goes_out_alone_counts_its_samples_without_a_report() {
    let mut session = new_session(4, 4, PixelFormat::Rgba8Unorm);
    let counter = viberden_types::ChannelHandle::from_raw_parts(1, 1).unwrap();
    session.select_zpass_counter(Some(counter));
    for draws in 1..4 {
        let _ = lone_green_draw(&mut session);
        // Only a query that was added up can be used again.
        assert_eq!(session.zpass.ledger.total(counter), 16 * draws);
    }
    assert_eq!(session.finish().unwrap().error_count, 0);
}

#[test]
fn fused_draw_failure_does_not_mark_unsubmitted_texture_as_cached() {
    let mut session = new_session(2, 2, PixelFormat::Rgba8Unorm);
    let vs = vs_pos_uv();
    let fs = fs_sample_texs_slot0();
    let verts = encode_f32s(&[
        -1.0, -1.0, 0.0, 1.0, 0.5, 0.5, //
        3.0, -1.0, 0.0, 1.0, 0.5, 0.5, //
        -1.0, 3.0, 0.0, 1.0, 0.5, 0.5,
    ]);
    let layout = pos_uv_layout();
    let tex_pixels = [64u8, 192, 128, 255].repeat(4);
    let tex_upload = Maxwell3dTextureUpload {
        is_texel_buffer: false,
        texel_window: None,
        vk_format: vk::Format::R8G8B8A8_UNORM,
        is_bc: false,
        aspect: vk::ImageAspectFlags::COLOR,
        target: viberden_shader::TexTarget::Color2D,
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
        data: &tex_pixels,
        astc_gpu_block_dims: None,
        sampler: Maxwell3dSamplerConfig::default(),
    };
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
            y: 0.0,
            width: 2.0,
            height: 2.0,
            min_depth: 0.0,
            max_depth: 1.0,
        },
        scissor: Maxwell3dScissor {
            x: 0,
            y: 0,
            width: 2,
            height: 2,
        },
        depth_state: DepthState::default(),
        stencil_state: StencilState::default(),
        blend_state: BlendState::default(),
        rasterizer_state: RasterizerState::default(),
    };

    // Draw 1: `initial_rt_pixels` empty on uninitialized RT -> fails AFTER `prepare_fused_texture_uploads`
    // and BEFORE `submit_and_wait`. Texture with `content_id = 42` must NOT be marked cached.
    let err = session.execute_draw_fused(FusedDrawRequest {
        xfb_config: None,
        xfb_buffers: &[],
        initial_rt_pixels: &[],
        depth_format: MaxwellDepthFormat::D32SfloatS8Uint,
        initial_depth: None,
        depth_u24_high_byte_zeroed: false,
        initial_stencil: None,
        textures: &[(ShaderStage::Fragment, 0, tex_upload.clone(), 42)],
        heap: None,
        desc: &desc,
        tessellation: None,
        extra_blend_states: &[],
        ssbos: &[],
        shared_ssbos: &[],
        storage_images: &[],
        kind: DrawKind::Arrays {
            indirect_slot: None,
            vertex_count: 3,
            instance_count: 1,
            first_vertex: 0,
            first_instance: 0,
            instance_id_offset: 0,
        },
        readback_color_count: 0,
        readback_depth: false,
        readback_stencil: false,
        readback_rt_bufs: Vec::new(),
        readback_depth_buf: None,
        readback_stencil_buf: None,
    });
    assert!(err.is_err());

    // Draw 2: valid draw with same `content_id = 42` must upload and sample `[64, 192, 128, 255]`.
    let init_color = vec![0u8; 2 * 2 * 4];
    let out = session
        .execute_draw_fused(FusedDrawRequest {
            xfb_config: None,
            xfb_buffers: &[],
            initial_rt_pixels: &[init_color],
            depth_format: MaxwellDepthFormat::D32SfloatS8Uint,
            initial_depth: None,
            depth_u24_high_byte_zeroed: false,
            initial_stencil: None,
            textures: &[(ShaderStage::Fragment, 0, tex_upload, 42)],
            heap: None,
            desc: &desc,
            tessellation: None,
            extra_blend_states: &[],
            ssbos: &[],
            shared_ssbos: &[],
            storage_images: &[],
            kind: DrawKind::Arrays {
                indirect_slot: None,
                vertex_count: 3,
                instance_count: 1,
                first_vertex: 0,
                first_instance: 0,
                instance_id_offset: 0,
            },
            readback_color_count: 1,
            readback_depth: false,
            readback_stencil: false,
            readback_rt_bufs: Vec::new(),
            readback_depth_buf: None,
            readback_stencil_buf: None,
        })
        .unwrap();
    assert_eq!(pixel_at(&out.color_raw[0], 2, 0, 0), [64, 192, 128, 255]);
    session.finish().unwrap();
}

#[test]
fn vertex_buffer_size_clamp_prevents_stale_upload_reads() {
    let policies = PolicySet::resolve(&[], None).effective;
    let ctx = VkHeadlessContext::new(&VkHeadlessConfig {
        require_validation: true,
        extra_instance_extensions: Vec::new(),
        extra_device_extensions: Vec::new(),
        device_name_filter: None,
    })
    .unwrap();
    let robust2 = ctx.robust_buffer_access2_enabled();
    let cfg = Maxwell3dSessionConfig::from_policy_set(4, 4, PixelFormat::Rgba8Unorm, &policies);
    let mut session = Maxwell3dVkSession::new(ctx, &cfg).unwrap();

    let vs = vs_cbuf_transform_and_color();
    let fs = fs_interpolated_color();
    let layout = Maxwell3dVertexLayout {
        streams: vec![
            Maxwell3dVertexStreamLayout::vertex(0, 16),
            Maxwell3dVertexStreamLayout::vertex(1, 4),
        ],
        attributes: vec![
            Maxwell3dVertexAttribute {
                location: 0,
                binding: 0,
                format: Maxwell3dVertexFormat::Float4,
                offset: 0,
            },
            Maxwell3dVertexAttribute {
                location: 1,
                binding: 1,
                format: Maxwell3dVertexFormat::Unorm8x4,
                offset: 0,
            },
        ],
    };
    let positions = encode_f32s(&[
        -1.0, -1.0, 0.0, 1.0, // v0: bottom-left
        3.0, -1.0, 0.0, 1.0, // v1: far right
        -1.0, 3.0, 0.0, 1.0, // v2: far top
    ]);
    let colors_3 = [
        0u8, 255, 0, 255, //
        0, 255, 0, 255, //
        0, 255, 0, 255, //
    ];
    let vs_cbuf_bytes = encode_f32s(&[0.0, 1.0, 0.0, 0.0]);
    let cbufs = [(ShaderStage::Vertex, 0u32, vs_cbuf_bytes.as_slice())];
    let vbs_draw1 = [(0, positions.as_slice()), (1, colors_3.as_slice())];
    let desc1 = Maxwell3dDrawDesc {
        vs_bytecode: &vs,
        gs_bytecode: None,
        fs_bytecode: &fs,
        topology: Maxwell3dTopology::TriangleList,
        vertex_layout: &layout,
        vertex_buffers: &vbs_draw1,
        cbufs: &cbufs,
        viewport: Maxwell3dViewport::full_target(4, 4).unwrap(),
        scissor: Maxwell3dScissor::full_target(4, 4),
        depth_state: DepthState::default(),
        stencil_state: StencilState::default(),
        blend_state: BlendState::default(),
        rasterizer_state: RasterizerState::default(),
    };

    // Draw 1: populates the upload arena with 3 green vertices on binding 1.
    session.clear_color([0.0, 0.0, 0.0, 1.0]).unwrap();
    session.draw_arrays(&desc1, 3, 0).unwrap();
    let px1 = session.readback_color_raw().unwrap();
    assert_eq!(pixel_at(&px1, 4, 0, 0), [0, 255, 0, 255]);
    assert_eq!(pixel_at(&px1, 4, 3, 0), [0, 255, 0, 255]);

    // Draw 2: reuses the reset upload arena with only 1 vertex on binding 1, but draws 3 vertices.
    // `cmd_bind_vertex_buffers2` size clamping must prevent vertices 1 & 2 from reading draw 1 bytes.
    let colors_1 = [0u8, 255, 0, 255];
    let vbs_draw2 = [(0, positions.as_slice()), (1, colors_1.as_slice())];
    let desc2 = Maxwell3dDrawDesc {
        vertex_buffers: &vbs_draw2,
        ..desc1
    };
    session
        .clear_color([10.0 / 255.0, 20.0 / 255.0, 30.0 / 255.0, 40.0 / 255.0])
        .unwrap();
    session.draw_arrays(&desc2, 3, 0).unwrap();
    let px2 = session.readback_color_raw().unwrap();
    let corner_right = pixel_at(&px2, 4, 3, 0);
    assert_ne!(
        corner_right,
        [0, 255, 0, 255],
        "OOB vertices must not read stale green bytes from draw 1 in upload arena"
    );
    assert!(
        corner_right[1] < 180,
        "expected interpolated OOB vertex green < 180, got {corner_right:?}"
    );
    let _ = robust2;
    session.finish().unwrap();
}

#[test]
fn fused_draw_deduplicates_pending_textures_on_two_slots() {
    let mut session = new_session(2, 2, PixelFormat::Rgba8Unorm);
    let vs = vs_passthrough_pos();
    let fs = fs_solid_color(1.0, 1.0, 1.0, 1.0);
    let layout = pos_only_layout();
    let verts = fullscreen_triangle_verts();
    let desc = Maxwell3dDrawDesc {
        vs_bytecode: &vs,
        gs_bytecode: None,
        fs_bytecode: &fs,
        topology: Maxwell3dTopology::TriangleList,
        vertex_layout: &layout,
        vertex_buffers: &[(0, &verts)],
        cbufs: &[],
        viewport: Maxwell3dViewport::full_target(2, 2).unwrap(),
        scissor: Maxwell3dScissor::full_target(2, 2),
        depth_state: DepthState::default(),
        stencil_state: StencilState::default(),
        blend_state: BlendState::default(),
        rasterizer_state: RasterizerState::default(),
    };
    let tex_pixels = [11u8, 22, 33, 255].repeat(4);
    let tex_upload = Maxwell3dTextureUpload {
        is_texel_buffer: false,
        texel_window: None,
        width: 2,
        height: 2,
        depth: 1,
        array_layers: 1,
        view_layers: 1,
        mip_levels: 1,
        target: viberden_shader::TexTarget::Color2D,
        is_bc: false,
        vk_format: vk::Format::R8G8B8A8_UNORM,
        aspect: vk::ImageAspectFlags::COLOR,
        swizzle: [
            vk::ComponentSwizzle::R,
            vk::ComponentSwizzle::G,
            vk::ComponentSwizzle::B,
            vk::ComponentSwizzle::A,
        ],
        mip_regions: Arc::from([Maxwell3dMipCopyRegion {
            mip_level: 0,
            width: 2,
            height: 2,
            depth: 1,
            buffer_offset: 0,
            buffer_row_length: 0,
            buffer_image_height: 0,
        }]),
        data: &tex_pixels,
        astc_gpu_block_dims: None,
        sampler: Maxwell3dSamplerConfig::default(),
    };
    let init_color = vec![0u8; 2 * 2 * 4];
    session
        .execute_draw_fused(FusedDrawRequest {
            xfb_config: None,
            xfb_buffers: &[],
            initial_rt_pixels: &[init_color],
            depth_format: MaxwellDepthFormat::D32SfloatS8Uint,
            initial_depth: None,
            depth_u24_high_byte_zeroed: false,
            initial_stencil: None,
            textures: &[
                (ShaderStage::Fragment, 0, tex_upload.clone(), 0xD2D2_0001),
                (ShaderStage::Fragment, 1, tex_upload, 0xD2D2_0001),
            ],
            heap: None,
            desc: &desc,
            tessellation: None,
            extra_blend_states: &[],
            ssbos: &[],
            shared_ssbos: &[],
            storage_images: &[],
            kind: DrawKind::Arrays {
                indirect_slot: None,
                vertex_count: 3,
                instance_count: 1,
                first_vertex: 0,
                first_instance: 0,
                instance_id_offset: 0,
            },
            readback_color_count: 1,
            readback_depth: false,
            readback_stencil: false,
            readback_rt_bufs: Vec::new(),
            readback_depth_buf: None,
            readback_stencil_buf: None,
        })
        .unwrap();

    assert_eq!(session.resident_textures.len(), 1);
    let b0 = session
        .bound_textures
        .get(&(ShaderStage::Fragment.as_u8(), 0))
        .unwrap();
    let b1 = session
        .bound_textures
        .get(&(ShaderStage::Fragment.as_u8(), 1))
        .unwrap();
    assert_eq!(b0.image, b1.image);
    assert!(
        session
            .resident_textures
            .values()
            .any(|r| r.image.image == b0.image)
    );
    session.finish().unwrap();
}

#[test]
fn fused_draw_content_id_zero_uses_transient_without_evicting_lru() {
    let mut session = new_session(2, 2, PixelFormat::Rgba8Unorm);
    let vs = vs_passthrough_pos();
    let fs = fs_solid_color(1.0, 1.0, 1.0, 1.0);
    let layout = pos_only_layout();
    let verts = fullscreen_triangle_verts();
    let desc = Maxwell3dDrawDesc {
        vs_bytecode: &vs,
        gs_bytecode: None,
        fs_bytecode: &fs,
        topology: Maxwell3dTopology::TriangleList,
        vertex_layout: &layout,
        vertex_buffers: &[(0, &verts)],
        cbufs: &[],
        viewport: Maxwell3dViewport::full_target(2, 2).unwrap(),
        scissor: Maxwell3dScissor::full_target(2, 2),
        depth_state: DepthState::default(),
        stencil_state: StencilState::default(),
        blend_state: BlendState::default(),
        rasterizer_state: RasterizerState::default(),
    };
    let tex_pixels = [44u8, 55, 66, 255].repeat(4);
    let tex_upload = Maxwell3dTextureUpload {
        is_texel_buffer: false,
        texel_window: None,
        width: 2,
        height: 2,
        depth: 1,
        array_layers: 1,
        view_layers: 1,
        mip_levels: 1,
        target: viberden_shader::TexTarget::Color2D,
        is_bc: false,
        vk_format: vk::Format::R8G8B8A8_UNORM,
        aspect: vk::ImageAspectFlags::COLOR,
        swizzle: [
            vk::ComponentSwizzle::R,
            vk::ComponentSwizzle::G,
            vk::ComponentSwizzle::B,
            vk::ComponentSwizzle::A,
        ],
        mip_regions: Arc::from([Maxwell3dMipCopyRegion {
            mip_level: 0,
            width: 2,
            height: 2,
            depth: 1,
            buffer_offset: 0,
            buffer_row_length: 0,
            buffer_image_height: 0,
        }]),
        data: &tex_pixels,
        astc_gpu_block_dims: None,
        sampler: Maxwell3dSamplerConfig::default(),
    };

    // Seed resident LRU with one keyed texture.
    session
        .upload_texture_with_content_id(ShaderStage::Fragment, 0, &tex_upload, 0xD4D4_0001)
        .unwrap();
    assert_eq!(session.resident_textures.len(), 1);
    let keyed_res_key = ResidentTextureKey::from_upload(0, 1, 0xD4D4_0001, &tex_upload);

    // Draw with `content_id == 0`: must go into `transient_textures`, never `resident_textures`.
    let init_color = vec![0u8; 2 * 2 * 4];
    session
        .execute_draw_fused(FusedDrawRequest {
            xfb_config: None,
            xfb_buffers: &[],
            initial_rt_pixels: &[init_color],
            depth_format: MaxwellDepthFormat::D32SfloatS8Uint,
            initial_depth: None,
            depth_u24_high_byte_zeroed: false,
            initial_stencil: None,
            textures: &[(ShaderStage::Fragment, 0, tex_upload, 0)],
            heap: None,
            desc: &desc,
            tessellation: None,
            extra_blend_states: &[],
            ssbos: &[],
            shared_ssbos: &[],
            storage_images: &[],
            kind: DrawKind::Arrays {
                indirect_slot: None,
                vertex_count: 3,
                instance_count: 1,
                first_vertex: 0,
                first_instance: 0,
                instance_id_offset: 0,
            },
            readback_color_count: 1,
            readback_depth: false,
            readback_stencil: false,
            readback_rt_bufs: Vec::new(),
            readback_depth_buf: None,
            readback_stencil_buf: None,
        })
        .unwrap();

    assert_eq!(session.resident_textures.len(), 1);
    assert!(session.resident_textures.contains_key(&keyed_res_key));
    assert!(session.bound_textures.is_empty());
    session.finish().unwrap();
}
