//! Color, depth and stencil clears.

use viberden_gpu_core::maxwell::{
    GpuExecError, GpuExecLimits, Maxwell3dClearSnapshot, Maxwell3dDrawSink, Maxwell3dRenderTarget,
    Maxwell3dScissor as CoreScissor, Maxwell3dSurfaceClip, Maxwell3dSurfaceLayout,
    Maxwell3dWindowOrigin, Maxwell3dWindowOriginMode, Maxwell3dZetaTarget, MaxwellChannelExecutor,
    block_linear_footprint_bytes, maxwell3d_reg,
};
use viberden_gpu_core::pipeline::GpuVAddrRange;
use viberden_hw_spec::maxwell::{MaxwellRtFormat, MaxwellZetaFormat};
use viberden_shader::MaxwellHeader;
use viberden_types::{ByteLen, ChannelHandle, GpuVAddr, WorkSeq};

use super::super::surface_io::{
    apply_zeta_clear_rect_ds, is_full_target_rect, merge_masked_color_rect,
    read_rt_pixels_from_bus, resolve_clear_rect, supports_partial_clear_format,
};
use super::super::{VkMaxwell3dSink, VkMaxwell3dSinkConfig};
use super::draw::{push_bind_solid_cbuf_and_vb, setup_solid_cbuf_shaders_and_right_half_vb};
use super::{
    SparseBus, build_shader_stream, enc_ald, enc_ast, enc_exit, enc_ldc_b32, enc_mov32i,
    encode_f32s, encode_vertex_attrib, make_gpfifo_entry, push_bind_rt0, push_bind_viewport,
    push_inc, push_non_inc, push_one, push_programs_and_vb, va_lo,
};
use crate::maxwell_3d::Maxwell3dScissor;

#[test]
fn rtx_e2e_separate_color_and_depth_only_clears_with_occlusion() {
    let mut bus = SparseBus::default();
    let mut exec = MaxwellChannelExecutor::new(
        ChannelHandle::from_raw_parts(1, 4).unwrap(),
        GpuExecLimits::default(),
    )
    .unwrap();
    let mut sink = VkMaxwell3dSink::new(VkMaxwell3dSinkConfig {
        validation: true,
        ..VkMaxwell3dSinkConfig::default()
    });
    let (w, h) = (16u32, 16u32);
    let vs = build_shader_stream(
        MaxwellHeader::synthetic_vertex(&[(0, 0xF)], 0xF, &[]),
        &[enc_ald(0, 0x80, 3), enc_ast(0, 0x70, 3), enc_exit()],
    );
    let fs = build_shader_stream(
        MaxwellHeader::synthetic_fragment(&[], 0xF, false),
        &[
            enc_ldc_b32(0, 0, 0),
            enc_ldc_b32(1, 0, 4),
            enc_ldc_b32(2, 0, 8),
            enc_ldc_b32(3, 0, 12),
            enc_exit(),
        ],
    );
    bus.write_bytes(0x0010_0000, &vs);
    bus.write_bytes(0x0010_0400, &fs);
    // Tri 0 (0..3): z=0.2 (near, red); Tri 1 (3..6): z=0.8 (far, green -> occluded!)
    let verts = encode_f32s(&[
        -1.0, -1.0, 0.2, 1.0, 3.0, -1.0, 0.2, 1.0, -1.0, 3.0, 0.2, 1.0, // near
        -1.0, -1.0, 0.8, 1.0, 3.0, -1.0, 0.8, 1.0, -1.0, 3.0, 0.8, 1.0, // far
    ]);
    bus.write_bytes(0x0020_0000, &verts);
    bus.map_zero(0x0022_0000, 16);
    let rt_bytes = usize::try_from(w.wrapping_mul(h).wrapping_mul(4)).unwrap();
    bus.map_zero(0x0030_0000, rt_bytes);
    bus.map_zero(0x0031_0000, rt_bytes);

    let mut pb = Vec::new();
    push_one(&mut pb, 0x0000, 0xB197);
    push_bind_rt0(&mut pb, 0x0030_0000, w * 4, h, 0xD5, 1 << 12);
    push_inc(
        &mut pb,
        maxwell3d_reg::ZETA_BASE,
        &[0, 0x0031_0000, 0x0A, 1 << 12, 0],
    );
    push_inc(&mut pb, maxwell3d_reg::ZETA_SIZE_BASE, &[w, h, 1]);
    push_one(&mut pb, maxwell3d_reg::ZETA_ENABLE, 1);
    push_bind_viewport(&mut pb, w, h);

    // Two separate CLEAR_SURFACE ops (matching deko3d dkCmdBufClearColor + dkCmdBufClearDepthStencil):
    // 1) Color-only clear (0x3C)
    push_inc(
        &mut pb,
        maxwell3d_reg::CLEAR_COLOR_BASE,
        &[0, 0, 0, 1.0f32.to_bits()],
    );
    push_one(&mut pb, maxwell3d_reg::CLEAR_SURFACE, 0x3C);
    // 2) Depth-only clear (0x01 -> cmd.rt == None!)
    push_one(&mut pb, maxwell3d_reg::CLEAR_DEPTH, 1.0f32.to_bits());
    push_one(&mut pb, maxwell3d_reg::CLEAR_SURFACE, 0x01);

    push_one(&mut pb, maxwell3d_reg::CONST_BUFFER_SIZE, 16);
    push_one(&mut pb, maxwell3d_reg::CONST_BUFFER_ADDRESS_HIGH, 0);
    push_one(
        &mut pb,
        maxwell3d_reg::CONST_BUFFER_ADDRESS_LOW,
        0x0022_0000,
    );
    push_one(&mut pb, maxwell3d_reg::CONST_BUFFER_OFFSET, 0);
    push_non_inc(
        &mut pb,
        maxwell3d_reg::CONST_BUFFER_DATA_FIRST,
        &[1.0f32.to_bits(), 0, 0, 1.0f32.to_bits()],
    );
    let frag_bg = maxwell3d_reg::BIND_GROUPS_BASE + 4 * maxwell3d_reg::BIND_GROUP_STRIDE;
    push_one(&mut pb, frag_bg + maxwell3d_reg::BIND_GROUP_CB_OFFSET, 1);
    push_programs_and_vb(
        &mut pb,
        0x0010_0000,
        0,
        0x0400,
        0x0020_0000,
        verts.len(),
        0x10,
    );
    push_one(
        &mut pb,
        maxwell3d_reg::VERTEX_ATTRIB_FORMAT_BASE,
        encode_vertex_attrib(0, 0, 0, 0x01, 7),
    );
    push_one(&mut pb, maxwell3d_reg::COLOR_MASK_BASE, 0x1111);
    push_one(&mut pb, maxwell3d_reg::DEPTH_TEST_ENABLE, 1);
    push_one(&mut pb, maxwell3d_reg::DEPTH_WRITE_ENABLE, 1);
    push_one(&mut pb, maxwell3d_reg::DEPTH_TEST_FUNC, 2); // Less

    // Draw 1: near red triangle (z=0.2)
    push_one(&mut pb, maxwell3d_reg::DRAW_BEGIN, 4);
    push_one(&mut pb, maxwell3d_reg::VERTEX_BUFFER_FIRST, 0);
    push_one(&mut pb, maxwell3d_reg::VERTEX_BUFFER_COUNT, 3);
    push_one(&mut pb, maxwell3d_reg::DRAW_END, 0);

    // Draw 2: far green triangle (z=0.8) -> must be occluded by z=0.2!
    push_one(&mut pb, maxwell3d_reg::CONST_BUFFER_OFFSET, 0);
    push_non_inc(
        &mut pb,
        maxwell3d_reg::CONST_BUFFER_DATA_FIRST,
        &[0, 1.0f32.to_bits(), 0, 1.0f32.to_bits()],
    );
    push_one(&mut pb, maxwell3d_reg::DRAW_BEGIN, 4);
    push_one(&mut pb, maxwell3d_reg::VERTEX_BUFFER_FIRST, 3);
    push_one(&mut pb, maxwell3d_reg::VERTEX_BUFFER_COUNT, 3);
    push_one(&mut pb, maxwell3d_reg::DRAW_END, 0);

    bus.write_words(0x0050_0000, &pb);
    let stats = exec
        .submit_gpfifo_with_3d_sink(
            WorkSeq::new(1),
            &[make_gpfifo_entry(0x0050_0000, pb.len())],
            &mut bus,
            &mut sink,
        )
        .unwrap();
    assert_eq!((stats.clears_3d, stats.draws_3d), (2, 2));
    assert_eq!(
        bus.read_bytes(0x0030_0000 + u64::from((8 * w + 8) * 4), 4),
        vec![255, 0, 0, 255]
    );

    // Verify ZETA in guest RAM was updated to z=0.2 by Draw 1!
    let center_z = f32::from_le_bytes(
        bus.read_bytes(0x0031_0000 + u64::from((8 * w + 8) * 4), 4)
            .try_into()
            .unwrap(),
    );
    assert!(
        (center_z - 0.2).abs() < 1e-4,
        "expected Z~0.2 in guest RAM, got {center_z}"
    );
    assert_eq!(sink.finish().unwrap().error_count, 0);
}

#[test]
fn rtx_b2_and_d_w10_3_cull_stencil_fail_closed_and_full_target_clear_scissor() {
    // Pure unit checks for resolve_clear_rect & is_full_target_rect boundaries
    let full = CoreScissor {
        enabled: true,
        min_x: 0,
        max_x: 16,
        min_y: 0,
        max_y: 16,
    };
    let upper = Maxwell3dWindowOrigin::default();
    let clip16 = Maxwell3dSurfaceClip {
        x: 0,
        width: 16,
        y: 0,
        height: 16,
    };
    let resolved_full = resolve_clear_rect(Some(full), upper, clip16, 16, 16).unwrap();
    assert!(is_full_target_rect(resolved_full, 16, 16));
    for partial in [
        CoreScissor { min_x: 1, ..full },
        CoreScissor { min_y: 1, ..full },
        CoreScissor { max_x: 15, ..full },
        CoreScissor { max_y: 15, ..full },
    ] {
        let rect = resolve_clear_rect(Some(partial), upper, clip16, 16, 16).unwrap();
        assert!(!is_full_target_rect(rect, 16, 16));
    }

    let mut bus = SparseBus::default();
    let mut exec = MaxwellChannelExecutor::new(
        ChannelHandle::from_raw_parts(1, 7).unwrap(),
        GpuExecLimits::default(),
    )
    .unwrap();
    let mut sink = VkMaxwell3dSink::new(VkMaxwell3dSinkConfig {
        validation: true,
        ..VkMaxwell3dSinkConfig::default()
    });
    let (w, h) = (16u32, 16u32);
    let vb_len = setup_solid_cbuf_shaders_and_right_half_vb(&mut bus);
    let (cb_va, rt_va) = (0x0022_0000u64, 0x0030_0000u64);
    bus.map_zero(cb_va, 16);
    bus.map_zero(
        rt_va,
        usize::try_from(w.wrapping_mul(h).wrapping_mul(4)).unwrap(),
    );

    // 1) Full-target scissored CLEAR_SURFACE (D-W10-3) succeeds!
    let mut pb_clear = Vec::new();
    push_one(&mut pb_clear, 0x0000, 0xB197);
    push_bind_rt0(&mut pb_clear, rt_va, w * 4, h, 0xD5, 1 << 12);
    push_bind_viewport(&mut pb_clear, w, h);
    push_one(&mut pb_clear, maxwell3d_reg::CLEAR_CONTROL, 1 << 8); // use_scissor = 1
    push_inc(
        &mut pb_clear,
        maxwell3d_reg::SCISSOR_BASE,
        &[1, w << 16, h << 16],
    );
    push_inc(
        &mut pb_clear,
        maxwell3d_reg::CLEAR_COLOR_BASE,
        &[0, 0, 1.0f32.to_bits(), 1.0f32.to_bits()],
    );
    push_one(&mut pb_clear, maxwell3d_reg::CLEAR_SURFACE, 0x3C);
    push_bind_solid_cbuf_and_vb(&mut pb_clear, cb_va, vb_len, [1.0, 0.0, 0.0, 1.0]);
    bus.write_words(0x0050_0000, &pb_clear);
    exec.submit_gpfifo_with_3d_sink(
        WorkSeq::new(1),
        &[make_gpfifo_entry(0x0050_0000, pb_clear.len())],
        &mut bus,
        &mut sink,
    )
    .unwrap();
    assert_eq!(bus.read_bytes(rt_va, 4), vec![0, 0, 255, 255]);

    // 2) Unknown GL_CULL_FACE (0x0648 = 0x1234) with culling enabled fails closed!
    let mut pb_cull = Vec::new();
    push_one(&mut pb_cull, maxwell3d_reg::GL_CULL_TEST_ENABLED, 1);
    push_one(&mut pb_cull, maxwell3d_reg::GL_CULL_FACE, 0x1234);
    push_one(&mut pb_cull, maxwell3d_reg::DRAW_BEGIN, 4);
    push_one(&mut pb_cull, maxwell3d_reg::VERTEX_BUFFER_FIRST, 0);
    push_one(&mut pb_cull, maxwell3d_reg::VERTEX_BUFFER_COUNT, 6);
    push_one(&mut pb_cull, maxwell3d_reg::DRAW_END, 0);
    bus.write_words(0x0051_0000, &pb_cull);
    assert_eq!(
        exec.submit_gpfifo_with_3d_sink(
            WorkSeq::new(2),
            &[make_gpfifo_entry(0x0051_0000, pb_cull.len())],
            &mut bus,
            &mut sink,
        ),
        Err(GpuExecError::UnsupportedOp {
            op: "maxwell3d_cull_face"
        })
    );

    // 3) Disable cull, enable STENCIL_ENABLE (0x04E0 = 1) with no ZETA bound -> masks cleanly.
    let mut pb_stencil = Vec::new();
    push_one(&mut pb_stencil, 0x0646, 0);
    push_one(&mut pb_stencil, maxwell3d_reg::STENCIL_ENABLE, 1);
    push_one(&mut pb_stencil, maxwell3d_reg::DRAW_BEGIN, 4);
    push_one(&mut pb_stencil, maxwell3d_reg::VERTEX_BUFFER_FIRST, 0);
    push_one(&mut pb_stencil, maxwell3d_reg::VERTEX_BUFFER_COUNT, 6);
    push_one(&mut pb_stencil, maxwell3d_reg::DRAW_END, 0);
    bus.write_words(0x0052_0000, &pb_stencil);
    assert!(
        exec.submit_gpfifo_with_3d_sink(
            WorkSeq::new(3),
            &[make_gpfifo_entry(0x0052_0000, pb_stencil.len())],
            &mut bus,
            &mut sink,
        )
        .is_ok()
    );
    assert_eq!(sink.finish().unwrap().error_count, 0);
}

#[test]
fn clear_rect_mask_and_zeta_rect_helpers_cover_boundaries() {
    let upper = Maxwell3dWindowOrigin::default();
    let lower = Maxwell3dWindowOrigin {
        mode: Maxwell3dWindowOriginMode::LowerLeft,
        flip_y: false,
    };
    let clip6 = Maxwell3dSurfaceClip {
        x: 0,
        width: 8,
        y: 0,
        height: 6,
    };
    let clip8 = Maxwell3dSurfaceClip {
        x: 0,
        width: 8,
        y: 0,
        height: 8,
    };
    assert_eq!(resolve_clear_rect(None, upper, clip6, 0, 8), None);
    assert_eq!(resolve_clear_rect(None, upper, clip6, 8, 0), None);
    assert_eq!(
        resolve_clear_rect(None, upper, clip6, 8, 6),
        Some(Maxwell3dScissor::full_target(8, 6))
    );
    let sc = CoreScissor {
        enabled: true,
        min_x: 2,
        max_x: 12,
        min_y: 1,
        max_y: 10,
    };
    assert_eq!(
        resolve_clear_rect(Some(sc), upper, clip6, 8, 6),
        Some(Maxwell3dScissor {
            x: 2,
            y: 1,
            width: 6,
            height: 5,
        })
    );
    // Asymmetric LowerLeft scissor: clip_h=8, Y=[1,3) -> [5,7).
    let asym = CoreScissor {
        enabled: true,
        min_x: 0,
        max_x: 8,
        min_y: 1,
        max_y: 3,
    };
    assert_eq!(
        resolve_clear_rect(Some(asym), upper, clip8, 8, 8),
        Some(Maxwell3dScissor {
            x: 0,
            y: 1,
            width: 8,
            height: 2,
        })
    );
    assert_eq!(
        resolve_clear_rect(Some(asym), lower, clip8, 8, 8),
        Some(Maxwell3dScissor {
            x: 0,
            y: 5,
            width: 8,
            height: 2,
        })
    );
    // Out-of-range LowerLeft scissor (min_y >= clip_h) clamps to empty None.
    assert_eq!(
        resolve_clear_rect(
            Some(CoreScissor {
                enabled: true,
                min_x: 0,
                max_x: 8,
                min_y: 8,
                max_y: 10,
            }),
            lower,
            clip8,
            8,
            8,
        ),
        None
    );
    for empty in [
        CoreScissor {
            enabled: true,
            min_x: 4,
            max_x: 4,
            min_y: 0,
            max_y: 6,
        },
        CoreScissor {
            enabled: true,
            min_x: 0,
            max_x: 8,
            min_y: 3,
            max_y: 3,
        },
        CoreScissor {
            enabled: true,
            min_x: 8,
            max_x: 12,
            min_y: 0,
            max_y: 6,
        },
        CoreScissor {
            enabled: true,
            min_x: 0,
            max_x: 8,
            min_y: 6,
            max_y: 10,
        },
    ] {
        assert_eq!(resolve_clear_rect(Some(empty), upper, clip6, 8, 6), None);
    }
}

#[test]
fn merge_masked_color_rect_covers_rgba_bgra_and_errors() {
    // merge_masked_color_rect: RGBA8 & BGRA8 subrect + error boundaries.
    let mut rgba_in = vec![0u8; 4 * 4 * 4];
    for px in rgba_in.as_chunks_mut::<4>().0 {
        px.copy_from_slice(&[10, 20, 30, 40]);
    }
    let sub = Maxwell3dScissor {
        x: 1,
        y: 1,
        width: 2,
        height: 2,
    };
    let merged_rgba = merge_masked_color_rect(
        &rgba_in,
        MaxwellRtFormat::A8B8G8R8Unorm,
        &[200, 210, 220, 230],
        4,
        sub,
        [true, false, true, false],
    )
    .unwrap();
    assert_eq!(&merged_rgba[0..4], &[10, 20, 30, 40]);
    assert_eq!(&merged_rgba[(5 * 4)..(5 * 4 + 4)], &[200, 20, 220, 40]);
    assert_eq!(&merged_rgba[(10 * 4)..(10 * 4 + 4)], &[200, 20, 220, 40]);
    assert_eq!(&merged_rgba[(15 * 4)..(15 * 4 + 4)], &[10, 20, 30, 40]);

    let mut bgra_in = vec![0u8; 4 * 4 * 4];
    for px in bgra_in.as_chunks_mut::<4>().0 {
        // Native BGRA for RGBA [10, 20, 30, 40] is [30, 20, 10, 40].
        px.copy_from_slice(&[30, 20, 10, 40]);
    }
    // Native BGRA for clear RGBA [200, 210, 220, 230] is [220, 210, 200, 230].
    // Masking G+A ([false, true, false, true]) updates native bytes 1 and 3 -> [30, 210, 10, 230].
    let merged_bgra = merge_masked_color_rect(
        &bgra_in,
        MaxwellRtFormat::A8R8G8B8Unorm,
        &[220, 210, 200, 230],
        4,
        sub,
        [false, true, false, true],
    )
    .unwrap();
    assert_eq!(&merged_bgra[0..4], &[30, 20, 10, 40]);
    assert_eq!(&merged_bgra[(5 * 4)..(5 * 4 + 4)], &[30, 210, 10, 230]);
    // Masking R only ([true, false, false, false]) on BGRA updates native byte 2 (R).
    let merged_bgra_r = merge_masked_color_rect(
        &bgra_in,
        MaxwellRtFormat::A8R8G8B8Unorm,
        &[220, 210, 200, 230],
        4,
        sub,
        [true, false, false, false],
    )
    .unwrap();
    assert_eq!(&merged_bgra_r[(5 * 4)..(5 * 4 + 4)], &[30, 20, 200, 40]);

    // Unsupported format for partial channel merge fails closed.
    assert_eq!(
        merge_masked_color_rect(
            &rgba_in,
            MaxwellRtFormat::R32G32B32A32Float,
            &[0; 16],
            4,
            sub,
            [true, false, false, false],
        ),
        Err(GpuExecError::UnsupportedOp {
            op: "maxwell3d_partial_clear_format"
        })
    );

    // Wrong clear_pixel_native byte length fails closed.
    assert_eq!(
        merge_masked_color_rect(
            &rgba_in,
            MaxwellRtFormat::A8B8G8R8Unorm,
            &[0; 2],
            4,
            sub,
            [true; 4],
        ),
        Err(GpuExecError::InvalidSurface("maxwell3d_invalid_clear_rect"))
    );

    for bad_rect in [
        Maxwell3dScissor {
            x: -1,
            y: 0,
            width: 2,
            height: 2,
        },
        Maxwell3dScissor {
            x: 0,
            y: -1,
            width: 2,
            height: 2,
        },
        Maxwell3dScissor {
            x: 3,
            y: 0,
            width: 2,
            height: 1,
        },
        Maxwell3dScissor {
            x: 0,
            y: 3,
            width: 1,
            height: 2,
        },
    ] {
        assert_eq!(
            merge_masked_color_rect(
                &rgba_in,
                MaxwellRtFormat::A8B8G8R8Unorm,
                &[0; 4],
                4,
                bad_rect,
                [true; 4],
            ),
            Err(GpuExecError::InvalidSurface("maxwell3d_invalid_clear_rect"))
        );
    }

    // apply_zeta_clear_rect: valid subrect + invalid depth / OOB rect boundaries.
}

#[test]
fn zeta_clear_rect_and_empty_scissor_depth_validation() {
    let sub = Maxwell3dScissor {
        x: 1,
        y: 1,
        width: 2,
        height: 2,
    };
    let mut zbuf: Vec<u8> = [1.0f32; 16].iter().flat_map(|v| v.to_le_bytes()).collect();
    let z32 = MaxwellZetaFormat::Z32Float;
    apply_zeta_clear_rect_ds(z32, &mut zbuf, 4, sub, Some(0.25), None).unwrap();
    assert_eq!(&zbuf[0..4], &1.0f32.to_le_bytes());
    assert_eq!(&zbuf[(5 * 4)..(5 * 4 + 4)], &0.25f32.to_le_bytes());
    assert_eq!(&zbuf[(10 * 4)..(10 * 4 + 4)], &0.25f32.to_le_bytes());
    assert_eq!(&zbuf[(15 * 4)..(15 * 4 + 4)], &1.0f32.to_le_bytes());
    let right_edge = Maxwell3dScissor {
        x: 2,
        y: 2,
        width: 2,
        height: 2,
    };
    apply_zeta_clear_rect_ds(z32, &mut zbuf, 4, right_edge, Some(0.75), None).unwrap();
    assert_eq!(&zbuf[(15 * 4)..(15 * 4 + 4)], &0.75f32.to_le_bytes());
    for bad_d in [-0.01f32, 1.01, f32::NAN] {
        assert_eq!(
            apply_zeta_clear_rect_ds(z32, &mut zbuf, 4, sub, Some(bad_d), None),
            Err(GpuExecError::InvalidSurface(
                "maxwell3d_invalid_clear_depth"
            ))
        );
    }
    for bad_rect in [
        Maxwell3dScissor {
            x: -1,
            y: 0,
            width: 1,
            height: 1,
        },
        Maxwell3dScissor {
            x: 3,
            y: 0,
            width: 2,
            height: 1,
        },
        Maxwell3dScissor {
            x: 0,
            y: 3,
            width: 1,
            height: 2,
        },
    ] {
        assert_eq!(
            apply_zeta_clear_rect_ds(z32, &mut zbuf, 4, bad_rect, Some(0.5), None),
            Err(GpuExecError::InvalidSurface("maxwell3d_invalid_clear_rect"))
        );
    }

    // Invalid clear_depth with empty clipped-out scissor still fails closed before no-op!
    let mut bus = SparseBus::default();
    let mut sink = VkMaxwell3dSink::new(VkMaxwell3dSinkConfig::default());
    let rt = Maxwell3dRenderTarget {
        layer_stride: 0,
        is_volume: false,
        slot: 0,
        address: GpuVAddr::new(0x1000),
        width: 16,
        height: 4,
        depth: 1,
        format: 0xD5,
        layout: Maxwell3dSurfaceLayout::Linear,
        range: GpuVAddrRange::new(GpuVAddr::new(0x1000), ByteLen::new(64)).unwrap(),
    };
    let zeta = Maxwell3dZetaTarget {
        layer_stride: 0,
        is_volume: false,
        address: GpuVAddr::new(0x2000),
        width: 4,
        height: 4,
        depth: 1,
        format: 0x0A,
        layout: Maxwell3dSurfaceLayout::Linear,
        enabled: true,
        range: GpuVAddrRange::new(GpuVAddr::new(0x2000), ByteLen::new(64)).unwrap(),
    };
    let empty_sc = Some(CoreScissor {
        enabled: true,
        min_x: 4,
        max_x: 8,
        min_y: 0,
        max_y: 4,
    });
    let bad_z_only = Maxwell3dClearSnapshot {
        rt_index: 0,
        layer: 0,
        rt: None,
        zeta: Some(zeta),
        clear_color: [0.0; 4],
        clear_color_bits: [0; 4],
        clear_depth: 1.5,
        clear_stencil: 0,
        clear_r: false,
        clear_g: false,
        clear_b: false,
        clear_a: false,
        clear_z: true,
        clear_s: false,
        scissor: empty_sc,
        window_origin: Maxwell3dWindowOrigin::default(),
        surface_clip: Maxwell3dSurfaceClip::default(),
        framebuffer_srgb: true,
    };
    assert_eq!(
        sink.clear(&bad_z_only, &mut bus),
        Err(GpuExecError::InvalidSurface(
            "maxwell3d_invalid_clear_depth"
        ))
    );
    let mut bad_cz = bad_z_only;
    bad_cz.rt = Some(rt);
    bad_cz.clear_r = true;
    bad_cz.clear_g = true;
    bad_cz.clear_b = true;
    bad_cz.clear_a = true;
    assert_eq!(
        sink.clear(&bad_cz, &mut bus),
        Err(GpuExecError::InvalidSurface(
            "maxwell3d_invalid_clear_depth"
        ))
    );
    assert!(!sink.has_spawned_worker());
}

#[test]
fn rtx_scissored_color_clear_linear_and_block_linear() {
    let mut bus = SparseBus::default();
    let mut exec = MaxwellChannelExecutor::new(
        ChannelHandle::from_raw_parts(1, 20).unwrap(),
        GpuExecLimits::default(),
    )
    .unwrap();
    let mut sink = VkMaxwell3dSink::new(VkMaxwell3dSinkConfig {
        validation: true,
        ..VkMaxwell3dSinkConfig::default()
    });
    let (w, h) = (16u32, 16u32);
    let lin_va = 0x0040_0000u64;
    let bl_va = 0x0041_0000u64;
    bus.map_zero(lin_va, 16 * 16 * 4);
    let bl_bytes = block_linear_footprint_bytes(w * 4, h, 1, 0, 0).unwrap();
    bus.map_zero(bl_va, usize::try_from(bl_bytes.get()).unwrap());

    let mut pb = Vec::new();
    push_one(&mut pb, 0x0000, 0xB197);
    // 1) Linear 0xD5: full clear red -> scissored clear (4..12, 2..10) blue -> clipped-out no-op.
    push_bind_rt0(&mut pb, lin_va, w * 4, h, 0xD5, 1 << 12);
    push_one(&mut pb, maxwell3d_reg::CLEAR_CONTROL, 0);
    push_inc(
        &mut pb,
        maxwell3d_reg::CLEAR_COLOR_BASE,
        &[1.0f32.to_bits(), 0, 0, 1.0f32.to_bits()],
    );
    push_one(&mut pb, maxwell3d_reg::CLEAR_SURFACE, 0x3C);
    push_one(&mut pb, maxwell3d_reg::CLEAR_CONTROL, 1 << 8);
    push_inc(
        &mut pb,
        maxwell3d_reg::SCISSOR_BASE,
        &[1, (12 << 16) | 4, (10 << 16) | 2],
    );
    push_inc(
        &mut pb,
        maxwell3d_reg::CLEAR_COLOR_BASE,
        &[0, 0, 1.0f32.to_bits(), 1.0f32.to_bits()],
    );
    push_one(&mut pb, maxwell3d_reg::CLEAR_SURFACE, 0x3C);
    // Clipped-out scissor (16..20, 0..16) -> no-op.
    push_inc(
        &mut pb,
        maxwell3d_reg::SCISSOR_BASE,
        &[1, (20 << 16) | 16, 16 << 16],
    );
    push_inc(
        &mut pb,
        maxwell3d_reg::CLEAR_COLOR_BASE,
        &[0, 1.0f32.to_bits(), 0, 1.0f32.to_bits()],
    );
    push_one(&mut pb, maxwell3d_reg::CLEAR_SURFACE, 0x3C);

    // 2) BlockLinear 0xCF: full clear red -> scissored clear (4..12, 2..10) blue.
    push_bind_rt0(&mut pb, bl_va, w, h, 0xCF, 0);
    push_one(&mut pb, maxwell3d_reg::CLEAR_CONTROL, 0);
    push_inc(
        &mut pb,
        maxwell3d_reg::CLEAR_COLOR_BASE,
        &[1.0f32.to_bits(), 0, 0, 1.0f32.to_bits()],
    );
    push_one(&mut pb, maxwell3d_reg::CLEAR_SURFACE, 0x3C);
    push_one(&mut pb, maxwell3d_reg::CLEAR_CONTROL, 1 << 8);
    push_inc(
        &mut pb,
        maxwell3d_reg::SCISSOR_BASE,
        &[1, (12 << 16) | 4, (10 << 16) | 2],
    );
    push_inc(
        &mut pb,
        maxwell3d_reg::CLEAR_COLOR_BASE,
        &[0, 0, 1.0f32.to_bits(), 1.0f32.to_bits()],
    );
    push_one(&mut pb, maxwell3d_reg::CLEAR_SURFACE, 0x3C);

    bus.write_words(0x0050_0000, &pb);
    exec.submit_gpfifo_with_3d_sink(
        WorkSeq::new(1),
        &[make_gpfifo_entry(0x0050_0000, pb.len())],
        &mut bus,
        &mut sink,
    )
    .unwrap();

    let lin_bytes = bus.read_bytes(lin_va, 16 * 16 * 4);
    let bl_rt = Maxwell3dRenderTarget {
        layer_stride: 0,
        is_volume: false,
        slot: 0,
        address: GpuVAddr::new(bl_va),
        width: w,
        height: h,
        depth: 1,
        format: 0xCF,
        layout: Maxwell3dSurfaceLayout::BlockLinear {
            block_height_log2: 0,
            block_depth_log2: 0,
        },
        range: GpuVAddrRange::new(GpuVAddr::new(bl_va), bl_bytes).unwrap(),
    };
    let bl_native = read_rt_pixels_from_bus(&bl_rt, &mut bus).unwrap();

    for y in 0..h {
        for x in 0..w {
            let off = usize::try_from((y * w + x) * 4).unwrap();
            let inside = (4..12).contains(&x) && (2..10).contains(&y);
            let expected_rgba = if inside {
                [0u8, 0, 255, 255]
            } else {
                [255u8, 0, 0, 255]
            };
            let expected_bgra = if inside {
                [255u8, 0, 0, 255]
            } else {
                [0u8, 0, 255, 255]
            };
            assert_eq!(&lin_bytes[off..off + 4], &expected_rgba);
            assert_eq!(&bl_native[off..off + 4], &expected_bgra);
        }
    }
    assert_eq!(sink.finish().unwrap().error_count, 0);
}

#[test]
fn rtx_partial_channel_mask_clear_full_and_scissored() {
    let mut bus = SparseBus::default();
    let mut exec = MaxwellChannelExecutor::new(
        ChannelHandle::from_raw_parts(1, 21).unwrap(),
        GpuExecLimits::default(),
    )
    .unwrap();
    let mut sink = VkMaxwell3dSink::new(VkMaxwell3dSinkConfig {
        validation: true,
        ..VkMaxwell3dSinkConfig::default()
    });
    let (w, h) = (8u32, 8u32);
    let rt_va = 0x0042_0000u64;
    bus.map_zero(rt_va, 8 * 8 * 4);

    let mut pb = Vec::new();
    push_one(&mut pb, 0x0000, 0xB197);
    push_bind_rt0(&mut pb, rt_va, w * 4, h, 0xD5, 1 << 12);
    // 1) Full clear to [0.0, 1.0, 1.0, 1.0] -> [0, 255, 255, 255].
    push_one(&mut pb, maxwell3d_reg::CLEAR_CONTROL, 0);
    push_inc(
        &mut pb,
        maxwell3d_reg::CLEAR_COLOR_BASE,
        &[0, 1.0f32.to_bits(), 1.0f32.to_bits(), 1.0f32.to_bits()],
    );
    push_one(&mut pb, maxwell3d_reg::CLEAR_SURFACE, 0x3C);
    // 2) Full-target partial clear R+B only (0x04 | 0x10 = 0x14) to [1.0, 0.0, 0.0, 0.0]
    //    -> result everywhere: [255, 255, 0, 255].
    push_inc(
        &mut pb,
        maxwell3d_reg::CLEAR_COLOR_BASE,
        &[1.0f32.to_bits(), 0, 0, 0],
    );
    push_one(&mut pb, maxwell3d_reg::CLEAR_SURFACE, 0x14);
    // 3) Scissored partial clear G+A only (0x08 | 0x20 = 0x28) on (2..6, 2..6) to [0, 0, 1, 0]
    //    -> inside: [255, 0, 0, 0], outside: [255, 255, 0, 255].
    push_one(&mut pb, maxwell3d_reg::CLEAR_CONTROL, 1 << 8);
    push_inc(
        &mut pb,
        maxwell3d_reg::SCISSOR_BASE,
        &[1, (6 << 16) | 2, (6 << 16) | 2],
    );
    push_inc(
        &mut pb,
        maxwell3d_reg::CLEAR_COLOR_BASE,
        &[0, 0, 1.0f32.to_bits(), 0],
    );
    push_one(&mut pb, maxwell3d_reg::CLEAR_SURFACE, 0x28);

    bus.write_words(0x0051_0000, &pb);
    exec.submit_gpfifo_with_3d_sink(
        WorkSeq::new(1),
        &[make_gpfifo_entry(0x0051_0000, pb.len())],
        &mut bus,
        &mut sink,
    )
    .unwrap();

    let pixels = bus.read_bytes(rt_va, 8 * 8 * 4);
    for y in 0..h {
        for x in 0..w {
            let off = usize::try_from((y * w + x) * 4).unwrap();
            let inside = (2..6).contains(&x) && (2..6).contains(&y);
            let expected = if inside {
                [255u8, 0, 0, 0]
            } else {
                [255u8, 255, 0, 255]
            };
            assert_eq!(&pixels[off..off + 4], &expected);
        }
    }
    assert_eq!(sink.finish().unwrap().error_count, 0);
}

#[test]
fn rtx_scissored_depth_clear_only_and_combined_with_color() {
    let mut bus = SparseBus::default();
    let mut exec = MaxwellChannelExecutor::new(
        ChannelHandle::from_raw_parts(1, 22).unwrap(),
        GpuExecLimits::default(),
    )
    .unwrap();
    let mut sink = VkMaxwell3dSink::new(VkMaxwell3dSinkConfig {
        validation: true,
        ..VkMaxwell3dSinkConfig::default()
    });
    let (w, h) = (8u32, 8u32);
    let rt_va = 0x0043_0000u64;
    let zeta_va = 0x0044_0000u64;
    bus.map_zero(rt_va, 8 * 8 * 4);
    bus.map_zero(zeta_va, 8 * 8 * 4);

    // 1) Depth-only full clear (1.0) -> depth-only scissored clear (2..6, 1..5) to 0.25
    //    -> clipped-out depth-only no-op.
    let mut pb_z = Vec::new();
    push_one(&mut pb_z, 0x0000, 0xB197);
    push_inc(
        &mut pb_z,
        maxwell3d_reg::ZETA_BASE,
        &[0, va_lo(zeta_va), 0x0A, 1 << 12, 0],
    );
    push_inc(&mut pb_z, maxwell3d_reg::ZETA_SIZE_BASE, &[w, h, 1]);
    push_one(&mut pb_z, maxwell3d_reg::ZETA_ENABLE, 1);
    push_one(&mut pb_z, maxwell3d_reg::CLEAR_CONTROL, 0);
    push_one(&mut pb_z, maxwell3d_reg::CLEAR_DEPTH, 1.0f32.to_bits());
    push_one(&mut pb_z, maxwell3d_reg::CLEAR_SURFACE, 0x01);
    push_one(&mut pb_z, maxwell3d_reg::CLEAR_CONTROL, 1 << 8);
    push_inc(
        &mut pb_z,
        maxwell3d_reg::SCISSOR_BASE,
        &[1, (6 << 16) | 2, (5 << 16) | 1],
    );
    push_one(&mut pb_z, maxwell3d_reg::CLEAR_DEPTH, 0.25f32.to_bits());
    push_one(&mut pb_z, maxwell3d_reg::CLEAR_SURFACE, 0x01);
    push_inc(
        &mut pb_z,
        maxwell3d_reg::SCISSOR_BASE,
        &[1, (10 << 16) | 8, 8 << 16],
    );
    push_one(&mut pb_z, maxwell3d_reg::CLEAR_DEPTH, 0.75f32.to_bits());
    push_one(&mut pb_z, maxwell3d_reg::CLEAR_SURFACE, 0x01);

    bus.write_words(0x0052_0000, &pb_z);
    exec.submit_gpfifo_with_3d_sink(
        WorkSeq::new(1),
        &[make_gpfifo_entry(0x0052_0000, pb_z.len())],
        &mut bus,
        &mut sink,
    )
    .unwrap();
    assert!(!sink.has_spawned_worker());

    let z_after_only = bus.read_bytes(zeta_va, 8 * 8 * 4);
    for y in 0..h {
        for x in 0..w {
            let off = usize::try_from((y * w + x) * 4).unwrap();
            let expected = if (2..6).contains(&x) && (1..5).contains(&y) {
                0.25f32.to_le_bytes()
            } else {
                1.0f32.to_le_bytes()
            };
            assert_eq!(&z_after_only[off..off + 4], &expected);
        }
    }

    // 2) Combined color+depth clear: full red+1.0 -> scissored (0..4, 0..4) blue+0.5.
    let mut pb_combined = Vec::new();
    push_bind_rt0(&mut pb_combined, rt_va, w * 4, h, 0xD5, 1 << 12);
    push_one(&mut pb_combined, maxwell3d_reg::CLEAR_CONTROL, 0);
    push_inc(
        &mut pb_combined,
        maxwell3d_reg::CLEAR_COLOR_BASE,
        &[1.0f32.to_bits(), 0, 0, 1.0f32.to_bits()],
    );
    push_one(
        &mut pb_combined,
        maxwell3d_reg::CLEAR_DEPTH,
        1.0f32.to_bits(),
    );
    push_one(&mut pb_combined, maxwell3d_reg::CLEAR_SURFACE, 0x3D);
    push_one(&mut pb_combined, maxwell3d_reg::CLEAR_CONTROL, 1 << 8);
    push_inc(
        &mut pb_combined,
        maxwell3d_reg::SCISSOR_BASE,
        &[1, 4 << 16, 4 << 16],
    );
    push_inc(
        &mut pb_combined,
        maxwell3d_reg::CLEAR_COLOR_BASE,
        &[0, 0, 1.0f32.to_bits(), 1.0f32.to_bits()],
    );
    push_one(
        &mut pb_combined,
        maxwell3d_reg::CLEAR_DEPTH,
        0.5f32.to_bits(),
    );
    push_one(&mut pb_combined, maxwell3d_reg::CLEAR_SURFACE, 0x3D);

    bus.write_words(0x0053_0000, &pb_combined);
    exec.submit_gpfifo_with_3d_sink(
        WorkSeq::new(2),
        &[make_gpfifo_entry(0x0053_0000, pb_combined.len())],
        &mut bus,
        &mut sink,
    )
    .unwrap();

    let rt_bytes = bus.read_bytes(rt_va, 8 * 8 * 4);
    let z_bytes = bus.read_bytes(zeta_va, 8 * 8 * 4);
    for y in 0..h {
        for x in 0..w {
            let off = usize::try_from((y * w + x) * 4).unwrap();
            let inside = x < 4 && y < 4;
            let exp_c = if inside {
                [0u8, 0, 255, 255]
            } else {
                [255u8, 0, 0, 255]
            };
            let exp_z = if inside {
                0.5f32.to_le_bytes()
            } else {
                1.0f32.to_le_bytes()
            };
            assert_eq!(&rt_bytes[off..off + 4], &exp_c);
            assert_eq!(&z_bytes[off..off + 4], &exp_z);
        }
    }
    assert_eq!(sink.finish().unwrap().error_count, 0);
}

#[test]
fn b1_window_origin_lower_left_flips_zeta_and_rtx_color_clear_scissor() {
    let mut bus = SparseBus::default();
    let mut exec = MaxwellChannelExecutor::new(
        ChannelHandle::from_raw_parts(1, 30).unwrap(),
        GpuExecLimits::default(),
    )
    .unwrap();
    let mut sink = VkMaxwell3dSink::new(VkMaxwell3dSinkConfig {
        validation: true,
        ..VkMaxwell3dSinkConfig::default()
    });

    // 1) Exact #137 [B1] reproduction: ZETA-only D32 linear 4x4 zeroed, SURFACE_CLIP 4x4,
    //    CLEAR_CONTROL=0x100, scissor X=[0,4), Y=[0,1), clear Z=1.0.
    let zeta_va = 0x0045_0000u64;
    bus.map_zero(zeta_va, 4 * 4 * 4);
    let mut pb_upper = Vec::new();
    push_one(&mut pb_upper, 0x0000, 0xB197);
    push_inc(
        &mut pb_upper,
        maxwell3d_reg::ZETA_BASE,
        &[0, va_lo(zeta_va), 0x0A, 1 << 12, 0],
    );
    push_inc(&mut pb_upper, maxwell3d_reg::ZETA_SIZE_BASE, &[4, 4, 1]);
    push_one(&mut pb_upper, maxwell3d_reg::ZETA_ENABLE, 1);
    push_one(
        &mut pb_upper,
        maxwell3d_reg::SURFACE_CLIP_HORIZONTAL,
        4 << 16,
    );
    push_one(&mut pb_upper, maxwell3d_reg::SURFACE_CLIP_VERTICAL, 4 << 16);
    push_one(&mut pb_upper, maxwell3d_reg::WINDOW_ORIGIN, 0);
    push_one(&mut pb_upper, maxwell3d_reg::CLEAR_CONTROL, 1 << 8);
    push_inc(
        &mut pb_upper,
        maxwell3d_reg::SCISSOR_BASE,
        &[1, 4 << 16, 1 << 16],
    );
    push_one(&mut pb_upper, maxwell3d_reg::CLEAR_DEPTH, 1.0f32.to_bits());
    push_one(&mut pb_upper, maxwell3d_reg::CLEAR_SURFACE, 0x01);
    bus.write_words(0x0054_0000, &pb_upper);
    exec.submit_gpfifo_with_3d_sink(
        WorkSeq::new(1),
        &[make_gpfifo_entry(0x0054_0000, pb_upper.len())],
        &mut bus,
        &mut sink,
    )
    .unwrap();
    let read_col0 = |b: &SparseBus| -> [f32; 4] {
        let bytes = b.read_bytes(zeta_va, 4 * 4 * 4);
        let mut col = [0.0f32; 4];
        for (y, slot) in col.iter_mut().enumerate() {
            let off = y * 4 * 4;
            *slot =
                f32::from_le_bytes([bytes[off], bytes[off + 1], bytes[off + 2], bytes[off + 3]]);
        }
        col
    };
    assert_eq!(read_col0(&bus), [1.0, 0.0, 0.0, 0.0]);

    // Zero ZETA and repeat with WINDOW_ORIGIN = 1 (LowerLeft) -> row 3 cleared, rows 0..3 stay 0.
    bus.map_zero(zeta_va, 4 * 4 * 4);
    let mut pb_lower = Vec::new();
    push_one(&mut pb_lower, maxwell3d_reg::WINDOW_ORIGIN, 1);
    push_one(&mut pb_lower, maxwell3d_reg::CLEAR_SURFACE, 0x01);
    bus.write_words(0x0055_0000, &pb_lower);
    exec.submit_gpfifo_with_3d_sink(
        WorkSeq::new(2),
        &[make_gpfifo_entry(0x0055_0000, pb_lower.len())],
        &mut bus,
        &mut sink,
    )
    .unwrap();
    assert_eq!(read_col0(&bus), [0.0, 0.0, 0.0, 1.0]);
    assert!(!sink.has_spawned_worker());

    // 2) Live RTX 5060 Ti color clear with LowerLeft asymmetric scissor (8x8, Y=[1,3) -> rows 5..7).
    let rt_va = 0x0046_0000u64;
    bus.map_zero(rt_va, 8 * 8 * 4);
    let mut pb_color = Vec::new();
    push_bind_rt0(&mut pb_color, rt_va, 8 * 4, 8, 0xD5, 1 << 12);
    push_one(
        &mut pb_color,
        maxwell3d_reg::SURFACE_CLIP_HORIZONTAL,
        8 << 16,
    );
    push_one(&mut pb_color, maxwell3d_reg::SURFACE_CLIP_VERTICAL, 8 << 16);
    push_one(&mut pb_color, maxwell3d_reg::WINDOW_ORIGIN, 1);
    push_one(&mut pb_color, maxwell3d_reg::CLEAR_CONTROL, 0);
    push_inc(
        &mut pb_color,
        maxwell3d_reg::CLEAR_COLOR_BASE,
        &[1.0f32.to_bits(), 0, 0, 1.0f32.to_bits()],
    );
    push_one(&mut pb_color, maxwell3d_reg::CLEAR_SURFACE, 0x3C);
    push_one(&mut pb_color, maxwell3d_reg::CLEAR_CONTROL, 1 << 8);
    push_inc(
        &mut pb_color,
        maxwell3d_reg::SCISSOR_BASE,
        &[1, 8 << 16, (3 << 16) | 1],
    );
    push_inc(
        &mut pb_color,
        maxwell3d_reg::CLEAR_COLOR_BASE,
        &[0, 1.0f32.to_bits(), 0, 1.0f32.to_bits()],
    );
    push_one(&mut pb_color, maxwell3d_reg::CLEAR_SURFACE, 0x3C);
    bus.write_words(0x0056_0000, &pb_color);
    exec.submit_gpfifo_with_3d_sink(
        WorkSeq::new(3),
        &[make_gpfifo_entry(0x0056_0000, pb_color.len())],
        &mut bus,
        &mut sink,
    )
    .unwrap();

    let pixels = bus.read_bytes(rt_va, 8 * 8 * 4);
    for y in 0..8u32 {
        let off = usize::try_from(y * 8 * 4).unwrap();
        let expected = if (5..7).contains(&y) {
            [0u8, 255, 0, 255]
        } else {
            [255u8, 0, 0, 255]
        };
        assert_eq!(&pixels[off..off + 4], &expected, "row y={y}");
    }
    assert_eq!(sink.finish().unwrap().error_count, 0);
}

#[test]
fn rtx_w12_c4_integer_rt_multi_bpp_and_partial_clear_fail_closed() {
    let mut bus = SparseBus::default();
    let mut exec = MaxwellChannelExecutor::new(
        ChannelHandle::from_raw_parts(1, 35).unwrap(),
        GpuExecLimits::default(),
    )
    .unwrap();
    let mut sink = VkMaxwell3dSink::new(VkMaxwell3dSinkConfig {
        validation: true,
        ..VkMaxwell3dSinkConfig::default()
    });

    let (prog_va, vb_va, rt_va) = (0x0010_0000u64, 0x0020_0000u64, 0x0030_0000u64);
    let vs = build_shader_stream(
        MaxwellHeader::synthetic_vertex(&[(0, 0xF)], 0xF, &[]),
        &[enc_ald(0, 0x80, 3), enc_ast(0, 0x70, 3), enc_exit()],
    );
    let fs_u = build_shader_stream(
        MaxwellHeader::synthetic_fragment(&[], 0xF, false),
        &[enc_mov32i(0, 0xCAFE_BABE), enc_exit()],
    );
    let fs_s = build_shader_stream(
        MaxwellHeader::synthetic_fragment(&[], 0xF, false),
        &[enc_mov32i(0, (-777i32).cast_unsigned()), enc_exit()],
    );
    bus.write_bytes(prog_va, &vs);
    bus.write_bytes(prog_va + 0x400, &fs_u);
    bus.write_bytes(prog_va + 0x800, &fs_s);
    let mut verts = Vec::new();
    for f in [
        -1.0f32, -1.0, 0.0, 1.0, //
        3.0, -1.0, 0.0, 1.0, //
        -1.0, 3.0, 0.0, 1.0,
    ] {
        verts.extend_from_slice(&f.to_le_bytes());
    }
    bus.write_bytes(vb_va, &verts);
    bus.map_zero(rt_va, 4 * 4 * 8);

    // 1) R32Uint (0xE4): clear 0xDEAD_BEEF -> verify -> draw FS writing 0xCAFE_BABE.
    let mut pb1 = Vec::new();
    push_one(&mut pb1, 0x0000, 0xB197);
    push_bind_rt0(&mut pb1, rt_va, 4 * 4, 4, 0xE4, 1 << 12);
    push_bind_viewport(&mut pb1, 4, 4);
    push_inc(
        &mut pb1,
        maxwell3d_reg::CLEAR_COLOR_BASE,
        &[0xDEAD_BEEF, 0, 0, 0],
    );
    push_one(&mut pb1, maxwell3d_reg::CLEAR_SURFACE, 0x04); // R only == channel_mask(0x1)
    bus.write_words(0x0050_0000, &pb1);
    exec.submit_gpfifo_with_3d_sink(
        WorkSeq::new(1),
        &[make_gpfifo_entry(0x0050_0000, pb1.len())],
        &mut bus,
        &mut sink,
    )
    .unwrap();
    assert_eq!(
        bus.read_bytes(rt_va, 4),
        0xDEAD_BEEFu32.to_le_bytes().to_vec()
    );

    let mut pb2 = Vec::new();
    push_programs_and_vb(&mut pb2, prog_va, 0, 0x400, vb_va, verts.len(), 16);
    push_one(&mut pb2, maxwell3d_reg::COLOR_MASK_BASE, 0x1111);
    push_one(
        &mut pb2,
        maxwell3d_reg::VERTEX_ATTRIB_FORMAT_BASE,
        (7 << 27) | (0x01 << 21),
    );
    push_one(&mut pb2, maxwell3d_reg::DRAW_BEGIN, 4);
    push_one(&mut pb2, maxwell3d_reg::VERTEX_BUFFER_FIRST, 0);
    push_one(&mut pb2, maxwell3d_reg::VERTEX_BUFFER_COUNT, 3);
    push_one(&mut pb2, maxwell3d_reg::DRAW_END, 0);
    bus.write_words(0x0051_0000, &pb2);
    exec.submit_gpfifo_with_3d_sink(
        WorkSeq::new(2),
        &[make_gpfifo_entry(0x0051_0000, pb2.len())],
        &mut bus,
        &mut sink,
    )
    .unwrap();
    assert_eq!(
        bus.read_bytes(rt_va, 4),
        0xCAFE_BABEu32.to_le_bytes().to_vec()
    );

    // 2) R32Sint (0xE3): clear -42 -> draw FS writing -777.
    let mut pb3 = Vec::new();
    push_bind_rt0(&mut pb3, rt_va, 4 * 4, 4, 0xE3, 1 << 12);
    push_inc(
        &mut pb3,
        maxwell3d_reg::CLEAR_COLOR_BASE,
        &[(-42i32).cast_unsigned(), 0, 0, 0],
    );
    push_one(&mut pb3, maxwell3d_reg::CLEAR_SURFACE, 0x3C);
    bus.write_words(0x0052_0000, &pb3);
    exec.submit_gpfifo_with_3d_sink(
        WorkSeq::new(3),
        &[make_gpfifo_entry(0x0052_0000, pb3.len())],
        &mut bus,
        &mut sink,
    )
    .unwrap();
    assert_eq!(bus.read_bytes(rt_va, 4), (-42i32).to_le_bytes().to_vec());

    let mut pb4 = Vec::new();
    push_inc(&mut pb4, maxwell3d_reg::PIPELINES_BASE + 0x50, &[1, 0x800]);
    push_one(&mut pb4, maxwell3d_reg::DRAW_BEGIN, 4);
    push_one(&mut pb4, maxwell3d_reg::VERTEX_BUFFER_FIRST, 0);
    push_one(&mut pb4, maxwell3d_reg::VERTEX_BUFFER_COUNT, 3);
    push_one(&mut pb4, maxwell3d_reg::DRAW_END, 0);
    bus.write_words(0x0053_0000, &pb4);
    exec.submit_gpfifo_with_3d_sink(
        WorkSeq::new(4),
        &[make_gpfifo_entry(0x0053_0000, pb4.len())],
        &mut bus,
        &mut sink,
    )
    .unwrap();
    assert_eq!(bus.read_bytes(rt_va, 4), (-777i32).to_le_bytes().to_vec());
    assert_eq!(sink.finish().unwrap().error_count, 0);
}

#[test]
fn rtx_w12_c4_multi_bpp_and_partial_clear_fail_closed() {
    let mut bus = SparseBus::default();
    let mut exec = MaxwellChannelExecutor::new(
        ChannelHandle::from_raw_parts(1, 36).unwrap(),
        GpuExecLimits::default(),
    )
    .unwrap();
    let mut sink = VkMaxwell3dSink::new(VkMaxwell3dSinkConfig {
        validation: true,
        ..VkMaxwell3dSinkConfig::default()
    });
    let rt_va = 0x0030_0000u64;
    bus.map_zero(rt_va, 4 * 4 * 8);

    // 1) R8Unorm (0xF3, 1B/px): clear_g only (effective_mask == 0) skips color clear;
    //    clear_r (0x04) clears to 0xFF.
    bus.write_bytes(rt_va, &[0x5Au8; 16]);
    let mut pb5 = Vec::new();
    push_one(&mut pb5, 0x0000, 0xB197);
    push_bind_rt0(&mut pb5, rt_va, 4, 4, 0xF3, 1 << 12);
    push_inc(
        &mut pb5,
        maxwell3d_reg::CLEAR_COLOR_BASE,
        &[1.0f32.to_bits(), 1.0f32.to_bits(), 0, 1.0f32.to_bits()],
    );
    push_one(&mut pb5, maxwell3d_reg::CLEAR_SURFACE, 0x08); // G only -> effective_mask == 0
    bus.write_words(0x0054_0000, &pb5);
    exec.submit_gpfifo_with_3d_sink(
        WorkSeq::new(5),
        &[make_gpfifo_entry(0x0054_0000, pb5.len())],
        &mut bus,
        &mut sink,
    )
    .unwrap();
    assert_eq!(bus.read_bytes(rt_va, 16), vec![0x5Au8; 16]);

    let mut pb6 = Vec::new();
    push_one(&mut pb6, maxwell3d_reg::CLEAR_SURFACE, 0x04); // R only -> full R8Unorm clear
    bus.write_words(0x0055_0000, &pb6);
    exec.submit_gpfifo_with_3d_sink(
        WorkSeq::new(6),
        &[make_gpfifo_entry(0x0055_0000, pb6.len())],
        &mut bus,
        &mut sink,
    )
    .unwrap();
    assert_eq!(bus.read_bytes(rt_va, 16), vec![0xFFu8; 16]);

    // 4) R16G16B16A16Float (0xCA, 8B/px): full clear succeeds; partial clear_r fails closed!
    let mut pb7 = Vec::new();
    push_bind_rt0(&mut pb7, rt_va, 4 * 8, 4, 0xCA, 1 << 12);
    push_inc(
        &mut pb7,
        maxwell3d_reg::CLEAR_COLOR_BASE,
        &[1.0f32.to_bits(), 0, 0, 1.0f32.to_bits()],
    );
    push_one(&mut pb7, maxwell3d_reg::CLEAR_SURFACE, 0x3C);
    bus.write_words(0x0056_0000, &pb7);
    exec.submit_gpfifo_with_3d_sink(
        WorkSeq::new(7),
        &[make_gpfifo_entry(0x0056_0000, pb7.len())],
        &mut bus,
        &mut sink,
    )
    .unwrap();
    // f16(1.0) = 0x3C00 -> [0x00, 0x3C, 0, 0, 0, 0, 0x00, 0x3C]
    assert_eq!(
        bus.read_bytes(rt_va, 8),
        vec![0x00, 0x3C, 0x00, 0x00, 0x00, 0x00, 0x00, 0x3C]
    );

    let mut pb8 = Vec::new();
    push_one(&mut pb8, maxwell3d_reg::CLEAR_SURFACE, 0x04); // R only on 4-channel RGBA16F
    bus.write_words(0x0057_0000, &pb8);
    assert_eq!(
        exec.submit_gpfifo_with_3d_sink(
            WorkSeq::new(8),
            &[make_gpfifo_entry(0x0057_0000, pb8.len())],
            &mut bus,
            &mut sink,
        ),
        Err(GpuExecError::UnsupportedOp {
            op: "maxwell3d_partial_clear_format"
        })
    );
    assert_eq!(sink.finish().unwrap().error_count, 0);
}

#[test]
fn merge_masked_color_rect_covers_all_9_ignored_alpha_formats() {
    let sub = Maxwell3dScissor {
        x: 1,
        y: 0,
        width: 1,
        height: 1,
    };
    let rgb_only = [true, true, true, false];

    // 4B RGBA-order X* formats preserve byte 3 sentinel.
    for fmt in [
        MaxwellRtFormat::X8B8G8R8Unorm,
        MaxwellRtFormat::X8B8G8R8Srgb,
    ] {
        let existing = vec![0xA5u8; 2 * 4];
        let merged =
            merge_masked_color_rect(&existing, fmt, &[128, 10, 20, 0xFF], 2, sub, rgb_only)
                .unwrap();
        assert_eq!(&merged[0..4], &[0xA5; 4]);
        assert_eq!(&merged[4..8], &[128, 10, 20, 0xA5]);
    }

    // 4B BGRA-order X* formats swap R/B mask and preserve byte 3 sentinel.
    for fmt in [
        MaxwellRtFormat::X8R8G8B8Unorm,
        MaxwellRtFormat::X8R8G8B8Srgb,
    ] {
        let existing = vec![0xA5u8; 2 * 4];
        let merged = merge_masked_color_rect(
            &existing,
            fmt,
            &[20, 10, 128, 0xFF],
            2,
            sub,
            [true, false, false, false],
        )
        .unwrap();
        assert_eq!(&merged[0..4], &[0xA5; 4]);
        assert_eq!(&merged[4..8], &[0xA5, 0xA5, 128, 0xA5]);
    }

    // 2B X1R5G5B5Unorm: bit 15 = A/X, 14..10 = R, 9..5 = G, 4..0 = B.
    let mut x1_existing = Vec::new();
    x1_existing.extend_from_slice(&0x8000u16.to_le_bytes());
    x1_existing.extend_from_slice(&0x8000u16.to_le_bytes());
    let x1_new = 0x7FFFu16.to_le_bytes();
    let x1_rgb = merge_masked_color_rect(
        &x1_existing,
        MaxwellRtFormat::X1R5G5B5Unorm,
        &x1_new,
        2,
        sub,
        rgb_only,
    )
    .unwrap();
    assert_eq!(&x1_rgb[0..2], &0x8000u16.to_le_bytes());
    assert_eq!(&x1_rgb[2..4], &0xFFFFu16.to_le_bytes());
    // Overlapping 1-bits in old & new must remain 1 when masked (kills `^` -> `|` mutant).
    let x1_same = merge_masked_color_rect(
        &[0xFF, 0xFF, 0xFF, 0xFF],
        MaxwellRtFormat::X1R5G5B5Unorm,
        &[0xFF, 0xFF],
        2,
        sub,
        rgb_only,
    )
    .unwrap();
    assert_eq!(&x1_same[2..4], &0xFFFFu16.to_le_bytes());
    for (mask, expected) in [
        ([true, false, false, false], 0xFC00u16),
        ([false, true, false, false], 0x83E0u16),
        ([false, false, true, false], 0x801Fu16),
        ([false, false, false, true], 0x0000u16),
    ] {
        let out = merge_masked_color_rect(
            &x1_existing,
            MaxwellRtFormat::X1R5G5B5Unorm,
            &x1_new,
            2,
            sub,
            mask,
        )
        .unwrap();
        assert_eq!(&out[2..4], &expected.to_le_bytes());
    }

    // 8B R16G16B16X16Float preserves bytes 6..8.
    let existing_8 = vec![0xA5u8; 2 * 8];
    let clear_8 = [1, 2, 3, 4, 5, 6, 0xFF, 0xFF];
    let merged_8 = merge_masked_color_rect(
        &existing_8,
        MaxwellRtFormat::R16G16B16X16Float,
        &clear_8,
        2,
        sub,
        rgb_only,
    )
    .unwrap();
    assert_eq!(&merged_8[0..8], &[0xA5; 8]);
    assert_eq!(&merged_8[8..16], &[1, 2, 3, 4, 5, 6, 0xA5, 0xA5]);

    // 16B R32G32B32X32{Float,Sint,Uint} preserve bytes 12..16.
    let existing_16 = vec![0xA5u8; 2 * 16];
    let clear_16 = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 0, 0, 0, 0];
    for fmt in [
        MaxwellRtFormat::R32G32B32X32Float,
        MaxwellRtFormat::R32G32B32X32Sint,
        MaxwellRtFormat::R32G32B32X32Uint,
    ] {
        let merged_16 =
            merge_masked_color_rect(&existing_16, fmt, &clear_16, 2, sub, rgb_only).unwrap();
        assert_eq!(&merged_16[0..16], &[0xA5; 16]);
        assert_eq!(
            &merged_16[16..32],
            &[
                1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 0xA5, 0xA5, 0xA5, 0xA5
            ]
        );
    }

    // Non-X non-8888Unorm formats stay fail-closed.
    for unsupported in [
        MaxwellRtFormat::A8B8G8R8Srgb,
        MaxwellRtFormat::R16G16B16A16Float,
        MaxwellRtFormat::R32G32B32A32Float,
    ] {
        assert!(!supports_partial_clear_format(unsupported));
        assert_eq!(
            merge_masked_color_rect(
                &existing_16,
                unsupported,
                &[0u8; 16][..usize::try_from(unsupported.bytes_per_pixel()).unwrap()],
                2,
                sub,
                rgb_only,
            ),
            Err(GpuExecError::UnsupportedOp {
                op: "maxwell3d_partial_clear_format"
            })
        );
    }
}

#[test]
fn rtx_w12_b1_clear_preserves_unmasked_x_channel_across_ignored_alpha_formats() {
    let mut bus = SparseBus::default();
    let rt_va = 0x0010_0000u64;
    let cmd_va = 0x0020_0000u64;
    bus.map_zero(rt_va, 4 * 4 * 16);

    let mut sink = VkMaxwell3dSink::new(VkMaxwell3dSinkConfig {
        validation: true,
        ..VkMaxwell3dSinkConfig::default()
    });
    let mut exec = MaxwellChannelExecutor::new(
        ChannelHandle::from_raw_parts(1, 41).unwrap(),
        GpuExecLimits::default(),
    )
    .unwrap();
    let mut seq = 1u64;
    let mut submit_pb = |pb: &[u32], bus: &mut SparseBus, sink: &mut VkMaxwell3dSink| {
        bus.write_words(cmd_va, pb);
        exec.submit_gpfifo_with_3d_sink(
            WorkSeq::new(seq),
            &[make_gpfifo_entry(cmd_va, pb.len())],
            bus,
            sink,
        )
        .unwrap();
        seq += 1;
    };

    // 1) Exact #142 [B1] repro: 0xF9 X8B8G8R8Unorm, CLEAR_SURFACE = 0x1C (RGB only),
    //    R = 0.5, varying CLEAR_COLOR_A between 0.0 and 1.0 -> both preserve byte 3 == 0xA5.
    for alpha_f in [0.0f32, 1.0f32] {
        bus.write_bytes(rt_va, &[0xA5u8; 4 * 4 * 4]);
        let mut pb = Vec::new();
        push_one(&mut pb, 0x0000, 0xB197);
        push_bind_rt0(&mut pb, rt_va, 4 * 4, 4, 0xF9, 1 << 12);
        push_inc(
            &mut pb,
            maxwell3d_reg::CLEAR_COLOR_BASE,
            &[0.5f32.to_bits(), 0, 0, alpha_f.to_bits()],
        );
        push_one(&mut pb, maxwell3d_reg::CLEAR_CONTROL, 0);
        push_one(&mut pb, maxwell3d_reg::CLEAR_SURFACE, 0x1C);
        submit_pb(&pb, &mut bus, &mut sink);
        let out = bus.read_bytes(rt_va, 4 * 4 * 4);
        for px in out.as_chunks::<4>().0 {
            assert!((127..=128).contains(&px[0]), "px={px:?}");
            assert_eq!(px[1], 0);
            assert_eq!(px[2], 0);
            assert_eq!(px[3], 0xA5, "unmasked X byte clobbered for alpha={alpha_f}");
        }
    }

    // Scissored RGB-only clear on 0xF9 preserves outside pixels AND inside X byte.
    bus.write_bytes(rt_va, &[0xA5u8; 4 * 4 * 4]);
    let mut pb_sc = Vec::new();
    push_bind_rt0(&mut pb_sc, rt_va, 4 * 4, 4, 0xF9, 1 << 12);
    push_inc(
        &mut pb_sc,
        maxwell3d_reg::CLEAR_COLOR_BASE,
        &[0.5f32.to_bits(), 0, 0, 1.0f32.to_bits()],
    );
    push_inc(
        &mut pb_sc,
        maxwell3d_reg::SCISSOR_BASE,
        &[1, (3u32 << 16) | 1, (3u32 << 16) | 1],
    );
    push_one(&mut pb_sc, maxwell3d_reg::CLEAR_CONTROL, 0x100);
    push_one(&mut pb_sc, maxwell3d_reg::CLEAR_SURFACE, 0x1C);
    submit_pb(&pb_sc, &mut bus, &mut sink);
    let sc_out = bus.read_bytes(rt_va, 4 * 4 * 4);
    assert_eq!(&sc_out[0..4], &[0xA5; 4]);
    let inside = &sc_out[(5 * 4)..(5 * 4 + 4)];
    assert!((127..=128).contains(&inside[0]));
    assert_eq!(&inside[1..4], &[0, 0, 0xA5]);

    // 2) 0xE6 X8R8G8B8Unorm, 0xF8 X1R5G5B5Unorm, 0xCE R16G16B16X16Float, 0xC5 R32G32B32X32Uint.
    bus.write_bytes(rt_va, &[0xA5u8; 4 * 4 * 4]);
    let mut pb_bgra = Vec::new();
    push_bind_rt0(&mut pb_bgra, rt_va, 4 * 4, 4, 0xE6, 1 << 12);
    push_inc(
        &mut pb_bgra,
        maxwell3d_reg::CLEAR_COLOR_BASE,
        &[1.0f32.to_bits(), 0, 0, 0],
    );
    push_one(&mut pb_bgra, maxwell3d_reg::CLEAR_CONTROL, 0);
    push_one(&mut pb_bgra, maxwell3d_reg::CLEAR_SURFACE, 0x1C);
    submit_pb(&pb_bgra, &mut bus, &mut sink);
    assert_eq!(bus.read_bytes(rt_va, 4), vec![0, 0, 255, 0xA5]);

    let x1_init: Vec<u8> = (0..16).flat_map(|_| 0x8000u16.to_le_bytes()).collect();
    bus.write_bytes(rt_va, &x1_init);
    let mut pb_x1 = Vec::new();
    push_bind_rt0(&mut pb_x1, rt_va, 4 * 2, 4, 0xF8, 1 << 12);
    push_inc(
        &mut pb_x1,
        maxwell3d_reg::CLEAR_COLOR_BASE,
        &[1.0f32.to_bits(), 0, 0, 0],
    );
    push_one(&mut pb_x1, maxwell3d_reg::CLEAR_SURFACE, 0x1C);
    submit_pb(&pb_x1, &mut bus, &mut sink);
    assert_eq!(bus.read_bytes(rt_va, 2), 0xFC00u16.to_le_bytes().to_vec());

    bus.write_bytes(rt_va, &[0xA5u8; 4 * 4 * 8]);
    let mut pb_f16 = Vec::new();
    push_bind_rt0(&mut pb_f16, rt_va, 4 * 8, 4, 0xCE, 1 << 12);
    push_inc(
        &mut pb_f16,
        maxwell3d_reg::CLEAR_COLOR_BASE,
        &[1.0f32.to_bits(), 0, 0, 0],
    );
    push_one(&mut pb_f16, maxwell3d_reg::CLEAR_SURFACE, 0x1C);
    submit_pb(&pb_f16, &mut bus, &mut sink);
    let f16_out = bus.read_bytes(rt_va, 8);
    assert_eq!(&f16_out[0..2], &0x3C00u16.to_le_bytes());
    assert_eq!(&f16_out[6..8], &[0xA5, 0xA5]);

    bus.write_bytes(rt_va, &[0xA5u8; 4 * 4 * 16]);
    let mut pb_uint = Vec::new();
    push_bind_rt0(&mut pb_uint, rt_va, 4 * 16, 4, 0xC5, 1 << 12);
    push_inc(
        &mut pb_uint,
        maxwell3d_reg::CLEAR_COLOR_BASE,
        &[0xDEAD_BEEF, 0x1122_3344, 0x5566_7788, 0],
    );
    push_one(&mut pb_uint, maxwell3d_reg::CLEAR_SURFACE, 0x1C);
    submit_pb(&pb_uint, &mut bus, &mut sink);
    let u32_out = bus.read_bytes(rt_va, 16);
    assert_eq!(&u32_out[0..4], &0xDEAD_BEEFu32.to_le_bytes());
    assert_eq!(&u32_out[12..16], &[0xA5; 4]);

    let report = sink.finish().unwrap();
    assert_eq!(report.error_count, 0);
    assert_eq!(report.warning_count, 0);
}

#[test]
fn rtx_w12_b2_framebuffer_srgb_toggle_on_clear_and_draw_same_gpu_va() {
    let mut bus = SparseBus::default();
    let (prog_va, vb_va, rt_va, cmd_va) = (
        0x0010_0000u64,
        0x0020_0000u64,
        0x0030_0000u64,
        0x0040_0000u64,
    );
    let vs = build_shader_stream(
        MaxwellHeader::synthetic_vertex(&[(0, 0xF)], 0xF, &[]),
        &[enc_ald(0, 0x80, 3), enc_ast(0, 0x70, 3), enc_exit()],
    );
    let fs_half_red = build_shader_stream(
        MaxwellHeader::synthetic_fragment(&[], 0xF, false),
        &[
            enc_mov32i(0, 0.5f32.to_bits()),
            enc_mov32i(1, 0),
            enc_mov32i(2, 0),
            enc_mov32i(3, 1.0f32.to_bits()),
            enc_exit(),
        ],
    );
    bus.write_bytes(prog_va, &vs);
    bus.write_bytes(prog_va + 0x400, &fs_half_red);
    let mut verts = Vec::new();
    for f in [
        -1.0f32, -1.0, 0.0, 1.0, 3.0, -1.0, 0.0, 1.0, -1.0, 3.0, 0.0, 1.0,
    ] {
        verts.extend_from_slice(&f.to_le_bytes());
    }
    bus.write_bytes(vb_va, &verts);
    bus.map_zero(rt_va, 4 * 4 * 4);

    let mut exec = MaxwellChannelExecutor::new(
        ChannelHandle::from_raw_parts(1, 42).unwrap(),
        GpuExecLimits::default(),
    )
    .unwrap();
    let mut sink = VkMaxwell3dSink::new(VkMaxwell3dSinkConfig {
        validation: true,
        ..VkMaxwell3dSinkConfig::default()
    });
    let mut seq = 1u64;
    let mut submit = |pb: &[u32], bus: &mut SparseBus, sink: &mut VkMaxwell3dSink| {
        bus.write_words(cmd_va, pb);
        exec.submit_gpfifo_with_3d_sink(
            WorkSeq::new(seq),
            &[make_gpfifo_entry(cmd_va, pb.len())],
            bus,
            sink,
        )
        .unwrap();
        seq += 1;
    };

    // 0.5 linear is 187.52 in sRGB; hosts may round either way, like 127.5 on the UNORM path.
    let assert_srgb = |px: &[u8]| {
        assert!((187..=188).contains(&px[0]), "px={px:?}");
        assert_eq!(&px[1..4], &[0, 0, 255]);
    };

    // 1) Clear toggle 1 (boot default) -> 0 -> 1 on 0xD6 A8B8G8R8Srgb at same GPU VA.
    let mut pb_init = Vec::new();
    push_one(&mut pb_init, 0x0000, 0xB197);
    push_bind_rt0(&mut pb_init, rt_va, 4 * 4, 4, 0xD6, 1 << 12);
    push_bind_viewport(&mut pb_init, 4, 4);
    push_programs_and_vb(&mut pb_init, prog_va, 0, 0x400, vb_va, verts.len(), 16);
    push_one(&mut pb_init, maxwell3d_reg::COLOR_MASK_BASE, 0x1111);
    push_one(
        &mut pb_init,
        maxwell3d_reg::VERTEX_ATTRIB_FORMAT_BASE,
        (7 << 27) | (0x01 << 21),
    );
    push_inc(
        &mut pb_init,
        maxwell3d_reg::CLEAR_COLOR_BASE,
        &[0.5f32.to_bits(), 0, 0, 1.0f32.to_bits()],
    );
    push_one(&mut pb_init, maxwell3d_reg::CLEAR_SURFACE, 0x3C);
    submit(&pb_init, &mut bus, &mut sink);
    let px_c1 = bus.read_bytes(rt_va, 4);
    assert_srgb(&px_c1);

    for (srgb_reg, expect_srgb) in [(0u32, false), (1u32, true)] {
        let mut pb = Vec::new();
        push_one(&mut pb, maxwell3d_reg::FRAMEBUFFER_SRGB, srgb_reg);
        push_one(&mut pb, maxwell3d_reg::CLEAR_SURFACE, 0x3C);
        submit(&pb, &mut bus, &mut sink);
        let px = bus.read_bytes(rt_va, 4);
        if expect_srgb {
            assert_srgb(&px);
        } else {
            assert!((127..=128).contains(&px[0]), "px={px:?}");
            assert_eq!(&px[1..4], &[0, 0, 255]);
        }
    }

    // 2) Draw toggle 1 -> 0 -> 1 on the same 0xD6 GPU VA (distinct pipeline keys + in-place reconfigure).
    for (srgb_reg, expect_srgb) in [(1u32, true), (0u32, false), (1u32, true)] {
        bus.write_bytes(rt_va, &[0u8; 4 * 4 * 4]);
        let mut pb = Vec::new();
        push_one(&mut pb, maxwell3d_reg::FRAMEBUFFER_SRGB, srgb_reg);
        push_one(&mut pb, maxwell3d_reg::DRAW_BEGIN, 4);
        push_one(&mut pb, maxwell3d_reg::VERTEX_BUFFER_FIRST, 0);
        push_one(&mut pb, maxwell3d_reg::VERTEX_BUFFER_COUNT, 3);
        push_one(&mut pb, maxwell3d_reg::DRAW_END, 0);
        submit(&pb, &mut bus, &mut sink);
        let px = bus.read_bytes(rt_va, 4);
        if expect_srgb {
            assert_srgb(&px);
        } else {
            assert!((127..=128).contains(&px[0]), "px={px:?}");
            assert_eq!(&px[1..4], &[0, 0, 255]);
        }
    }

    // 3) 0xFA X8B8G8R8Srgb with FRAMEBUFFER_SRGB=0 + RGB-only clear (0x1C):
    //    linear 127..=128 AND preserves byte 3 sentinel 0xA5.
    bus.write_bytes(rt_va, &[0xA5u8; 4 * 4 * 4]);
    let mut pb_x_srgb = Vec::new();
    push_bind_rt0(&mut pb_x_srgb, rt_va, 4 * 4, 4, 0xFA, 1 << 12);
    push_one(&mut pb_x_srgb, maxwell3d_reg::FRAMEBUFFER_SRGB, 0);
    push_one(&mut pb_x_srgb, maxwell3d_reg::CLEAR_SURFACE, 0x1C);
    submit(&pb_x_srgb, &mut bus, &mut sink);
    let px_x = bus.read_bytes(rt_va, 4);
    assert!((127..=128).contains(&px_x[0]), "px_x={px_x:?}");
    assert_eq!(&px_x[1..4], &[0, 0, 0xA5]);

    let report = sink.finish().unwrap();
    assert_eq!(report.error_count, 0);
    assert_eq!(report.warning_count, 0);
}

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "live RTX 5060 Ti E2E test verifies Z24S8 two-sided stencil + Z32F_X24S8 sequence in one session"
)]
fn rtx_w14_stencil_clear_two_sided_ops_masks_and_formats() {
    let mut bus = SparseBus::default();
    let mut exec = MaxwellChannelExecutor::new(
        ChannelHandle::from_raw_parts(1, 8).unwrap(),
        GpuExecLimits::default(),
    )
    .unwrap();
    let mut sink = VkMaxwell3dSink::new(VkMaxwell3dSinkConfig {
        validation: true,
        ..VkMaxwell3dSinkConfig::default()
    });

    let rt_va = 0x0010_0000u64;
    let zeta_va = 0x0020_0000u64;
    let prog_va = 0x0030_0000u64;
    let vb_front_va = 0x0040_0000u64;
    let vb_back_va = 0x0041_0000u64;
    bus.map_zero(rt_va, 8 * 4 * 4);
    bus.map_zero(zeta_va, 8 * 4 * 8);

    let vs = build_shader_stream(
        MaxwellHeader::synthetic_vertex(&[(0, 0xF)], 0xF, &[]),
        &[enc_ald(0, 0x80, 3), enc_ast(0, 0x70, 3), enc_exit()],
    );
    let mk_fs = |r: f32, g: f32, b: f32, a: f32| {
        build_shader_stream(
            MaxwellHeader::synthetic_fragment(&[], 0xF, false),
            &[
                enc_mov32i(0, r.to_bits()),
                enc_mov32i(1, g.to_bits()),
                enc_mov32i(2, b.to_bits()),
                enc_mov32i(3, a.to_bits()),
                enc_exit(),
            ],
        )
    };
    let fs_red = mk_fs(1.0, 0.0, 0.0, 1.0);
    let fs_green = mk_fs(0.0, 1.0, 0.0, 1.0);
    let fs_blue = mk_fs(0.0, 0.0, 1.0, 1.0);
    bus.write_bytes(prog_va, &vs);
    bus.write_bytes(prog_va + 0x400, &fs_red);
    bus.write_bytes(prog_va + 0x800, &fs_green);
    bus.write_bytes(prog_va + 0xC00, &fs_blue);

    let enc_floats =
        |vals: &[f32]| -> Vec<u8> { vals.iter().flat_map(|v| v.to_le_bytes()).collect() };
    // Fullscreen CCW triangle (front-facing in UpperLeft + CCW) and CW triangle (back-facing).
    let front_verts = enc_floats(&[
        -1.0, -1.0, 0.5, 1.0, //
        -1.0, 3.0, 0.5, 1.0, //
        3.0, -1.0, 0.5, 1.0, //
    ]);
    let back_verts = enc_floats(&[
        -1.0, -1.0, 0.5, 1.0, //
        3.0, -1.0, 0.5, 1.0, //
        -1.0, 3.0, 0.5, 1.0, //
    ]);
    bus.write_bytes(vb_front_va, &front_verts);
    bus.write_bytes(vb_back_va, &back_verts);

    // Part A: Z24_UNORM_S8_UINT (0x14), 8x4 linear.
    // 1) Clear RT0 to opaque black, ZETA depth=1.0, stencil=0x02.
    let mut pb1 = Vec::new();
    push_one(&mut pb1, 0x0000, 0xB197);
    push_bind_rt0(&mut pb1, rt_va, 8 * 4, 4, 0xD5, 1 << 12);
    push_inc(
        &mut pb1,
        maxwell3d_reg::ZETA_BASE,
        &[0, u32::try_from(zeta_va).unwrap(), 0x14, 1 << 12],
    );
    push_inc(&mut pb1, maxwell3d_reg::ZETA_SIZE_BASE, &[8, 4, 1]);
    push_one(&mut pb1, maxwell3d_reg::ZETA_ENABLE, 1);
    push_one(&mut pb1, maxwell3d_reg::CLEAR_COLOR_BASE, 0.0f32.to_bits());
    push_one(
        &mut pb1,
        maxwell3d_reg::CLEAR_COLOR_BASE + 1,
        0.0f32.to_bits(),
    );
    push_one(
        &mut pb1,
        maxwell3d_reg::CLEAR_COLOR_BASE + 2,
        0.0f32.to_bits(),
    );
    push_one(
        &mut pb1,
        maxwell3d_reg::CLEAR_COLOR_BASE + 3,
        1.0f32.to_bits(),
    );
    push_one(&mut pb1, maxwell3d_reg::CLEAR_DEPTH, 1.0f32.to_bits());
    push_one(&mut pb1, maxwell3d_reg::CLEAR_STENCIL, 0x02);
    push_one(&mut pb1, maxwell3d_reg::CLEAR_SURFACE, 0x3F);
    // 2) Scissored stencil-only clear on left half [0..4, 0..4) to 0x05.
    push_one(&mut pb1, maxwell3d_reg::CLEAR_CONTROL, 1 << 8);
    push_one(&mut pb1, maxwell3d_reg::SCISSOR_BASE, 1);
    push_one(&mut pb1, maxwell3d_reg::SCISSOR_BASE + 1, 4 << 16);
    push_one(&mut pb1, maxwell3d_reg::SCISSOR_BASE + 2, 4 << 16);
    push_one(&mut pb1, maxwell3d_reg::CLEAR_STENCIL, 0x05);
    push_one(&mut pb1, maxwell3d_reg::CLEAR_SURFACE, 0x02);
    push_one(&mut pb1, maxwell3d_reg::SCISSOR_BASE, 0);
    bus.write_words(0x0050_0000, &pb1);
    exec.submit_gpfifo_with_3d_sink(
        WorkSeq::new(1),
        &[make_gpfifo_entry(0x0050_0000, pb1.len())],
        &mut bus,
        &mut sink,
    )
    .unwrap();
    assert_eq!(bus.read_bytes(zeta_va, 4), vec![0x05, 0xFF, 0xFF, 0xFF]);
    assert_eq!(
        bus.read_bytes(zeta_va + 5 * 4, 4),
        vec![0x02, 0xFF, 0xFF, 0xFF]
    );

    // 3) Front-facing (CCW) red draw: front func=Equal(0x202), ref=0x05, func_mask=0x0F,
    //    write_mask=0xFF, op_zpass=IncrementAndClamp(4). Left passes (5->6), right fails (2).
    let mut pb2 = Vec::new();
    push_bind_viewport(&mut pb2, 8, 4);
    push_programs_and_vb(
        &mut pb2,
        prog_va,
        0,
        0x400,
        vb_front_va,
        front_verts.len(),
        16,
    );
    push_one(&mut pb2, maxwell3d_reg::COLOR_MASK_BASE, 0x1111);
    push_one(
        &mut pb2,
        maxwell3d_reg::VERTEX_ATTRIB_FORMAT_BASE,
        (7 << 27) | (0x01 << 21),
    );
    push_one(&mut pb2, maxwell3d_reg::GL_FRONT_FACE, 0x0901);
    push_one(&mut pb2, maxwell3d_reg::GL_CULL_TEST_ENABLED, 0);
    push_one(&mut pb2, maxwell3d_reg::STENCIL_ENABLE, 1);
    push_one(&mut pb2, maxwell3d_reg::STENCIL_TWO_SIDE_ENABLE, 1);
    push_one(&mut pb2, maxwell3d_reg::STENCIL_FRONT_OP_FAIL, 1);
    push_one(&mut pb2, maxwell3d_reg::STENCIL_FRONT_OP_ZFAIL, 1);
    push_one(&mut pb2, maxwell3d_reg::STENCIL_FRONT_OP_ZPASS, 4);
    push_one(&mut pb2, maxwell3d_reg::STENCIL_FRONT_OP_FUNC, 0x202);
    push_one(&mut pb2, maxwell3d_reg::STENCIL_FRONT_REF, 0x05);
    push_one(&mut pb2, maxwell3d_reg::STENCIL_FRONT_FUNC_MASK, 0x0F);
    push_one(&mut pb2, maxwell3d_reg::STENCIL_FRONT_MASK, 0xFF);
    push_one(&mut pb2, maxwell3d_reg::DRAW_BEGIN, 4);
    push_one(&mut pb2, maxwell3d_reg::VERTEX_BUFFER_FIRST, 0);
    push_one(&mut pb2, maxwell3d_reg::VERTEX_BUFFER_COUNT, 3);
    push_one(&mut pb2, maxwell3d_reg::DRAW_END, 0);
    bus.write_words(0x0051_0000, &pb2);
    exec.submit_gpfifo_with_3d_sink(
        WorkSeq::new(2),
        &[make_gpfifo_entry(0x0051_0000, pb2.len())],
        &mut bus,
        &mut sink,
    )
    .unwrap();
    assert_eq!(bus.read_bytes(rt_va + (8 + 1) * 4, 4), vec![255, 0, 0, 255]);
    assert_eq!(bus.read_bytes(rt_va + (8 + 6) * 4, 4), vec![0, 0, 0, 255]);
    assert_eq!(
        bus.read_bytes(zeta_va + (8 + 1) * 4, 4),
        vec![0x06, 0xFF, 0xFF, 0xFF]
    );
    assert_eq!(
        bus.read_bytes(zeta_va + (8 + 6) * 4, 4),
        vec![0x02, 0xFF, 0xFF, 0xFF]
    );

    // 4) Back-facing (CW) green draw: two-sided back func=Equal(0x202), ref=0x02,
    //    op_zpass=DecrementAndWrap(8). Right passes (2->1) and turns green; left stays red/6.
    let mut pb3 = Vec::new();
    push_programs_and_vb(
        &mut pb3,
        prog_va,
        0,
        0x800,
        vb_back_va,
        back_verts.len(),
        16,
    );
    push_one(&mut pb3, maxwell3d_reg::STENCIL_FRONT_OP_FUNC, 0x200);
    push_one(&mut pb3, maxwell3d_reg::STENCIL_BACK_OP_FAIL, 1);
    push_one(&mut pb3, maxwell3d_reg::STENCIL_BACK_OP_ZFAIL, 1);
    push_one(&mut pb3, maxwell3d_reg::STENCIL_BACK_OP_ZPASS, 8);
    push_one(&mut pb3, maxwell3d_reg::STENCIL_BACK_OP_FUNC, 0x202);
    push_one(&mut pb3, maxwell3d_reg::STENCIL_BACK_REF, 0x02);
    push_one(&mut pb3, maxwell3d_reg::STENCIL_BACK_FUNC_MASK, 0xFF);
    push_one(&mut pb3, maxwell3d_reg::STENCIL_BACK_MASK, 0xFF);
    push_one(&mut pb3, maxwell3d_reg::DRAW_BEGIN, 4);
    push_one(&mut pb3, maxwell3d_reg::VERTEX_BUFFER_FIRST, 0);
    push_one(&mut pb3, maxwell3d_reg::VERTEX_BUFFER_COUNT, 3);
    push_one(&mut pb3, maxwell3d_reg::DRAW_END, 0);
    bus.write_words(0x0052_0000, &pb3);
    exec.submit_gpfifo_with_3d_sink(
        WorkSeq::new(3),
        &[make_gpfifo_entry(0x0052_0000, pb3.len())],
        &mut bus,
        &mut sink,
    )
    .unwrap();
    assert_eq!(bus.read_bytes(rt_va + (8 + 1) * 4, 4), vec![255, 0, 0, 255]);
    assert_eq!(bus.read_bytes(rt_va + (8 + 6) * 4, 4), vec![0, 255, 0, 255]);
    assert_eq!(
        bus.read_bytes(zeta_va + (8 + 1) * 4, 4),
        vec![0x06, 0xFF, 0xFF, 0xFF]
    );
    assert_eq!(
        bus.read_bytes(zeta_va + (8 + 6) * 4, 4),
        vec![0x01, 0xFF, 0xFF, 0xFF]
    );

    // Part B: Z32_FLOAT_X24S8_UINT (0x19) preserves [5..8] padding and updates stencil via Replace + write_mask.
    let mut z19_init = vec![0u8; 8 * 4 * 8];
    for px in z19_init.as_chunks_mut::<8>().0 {
        px[4] = 0x50;
        px[5..8].copy_from_slice(&[0xCC, 0xDD, 0xEE]);
    }
    bus.write_bytes(zeta_va, &z19_init);
    let mut pb4 = Vec::new();
    push_one(&mut pb4, maxwell3d_reg::ZETA_BASE + 2, 0x19);
    push_programs_and_vb(
        &mut pb4,
        prog_va,
        0,
        0xC00,
        vb_front_va,
        front_verts.len(),
        16,
    );
    push_one(&mut pb4, maxwell3d_reg::STENCIL_FRONT_OP_FUNC, 0x207);
    push_one(&mut pb4, maxwell3d_reg::STENCIL_FRONT_OP_ZPASS, 3);
    push_one(&mut pb4, maxwell3d_reg::STENCIL_FRONT_REF, 0xAB);
    push_one(&mut pb4, maxwell3d_reg::STENCIL_FRONT_MASK, 0x0F);
    push_one(&mut pb4, maxwell3d_reg::DRAW_BEGIN, 4);
    push_one(&mut pb4, maxwell3d_reg::VERTEX_BUFFER_FIRST, 0);
    push_one(&mut pb4, maxwell3d_reg::VERTEX_BUFFER_COUNT, 3);
    push_one(&mut pb4, maxwell3d_reg::DRAW_END, 0);
    bus.write_words(0x0053_0000, &pb4);
    exec.submit_gpfifo_with_3d_sink(
        WorkSeq::new(4),
        &[make_gpfifo_entry(0x0053_0000, pb4.len())],
        &mut bus,
        &mut sink,
    )
    .unwrap();
    assert_eq!(bus.read_bytes(rt_va + (8 + 2) * 4, 4), vec![0, 0, 255, 255]);
    // Existing 0x50 with write_mask 0x0F and Replace ref 0xAB -> 0x5B; padding [0xCC, 0xDD, 0xEE] intact.
    let z19_px = bus.read_bytes(zeta_va + (8 + 2) * 8, 8);
    assert_eq!(z19_px[4], 0x5B);
    assert_eq!(&z19_px[5..8], &[0xCC, 0xDD, 0xEE]);

    let report = sink.finish().unwrap();
    assert_eq!(report.error_count, 0);
    assert_eq!(report.warning_count, 0);
}

#[test]
fn rtx_w15_c1_color_clear_preserves_active_d24_depth_target() {
    let mut bus = SparseBus::default();
    let mut exec = MaxwellChannelExecutor::new(
        ChannelHandle::from_raw_parts(1, 12).unwrap(),
        GpuExecLimits::default(),
    )
    .unwrap();
    let mut sink = VkMaxwell3dSink::new(VkMaxwell3dSinkConfig {
        validation: true,
        ..VkMaxwell3dSinkConfig::default()
    });

    let rt_va = 0x0010_0000u64;
    let zeta_va = 0x0020_0000u64;
    let prog_va = 0x0030_0000u64;
    let vb_va = 0x0040_0000u64;
    bus.map_zero(rt_va, 4 * 4 * 4);
    bus.map_zero(zeta_va, 4 * 4 * 4);

    let vs = build_shader_stream(
        MaxwellHeader::synthetic_vertex(&[(0, 0xF)], 0xF, &[]),
        &[enc_ald(0, 0x80, 3), enc_ast(0, 0x70, 3), enc_exit()],
    );
    let fs = build_shader_stream(
        MaxwellHeader::synthetic_fragment(&[], 0xF, false),
        &[
            enc_mov32i(0, 0.0f32.to_bits()),
            enc_mov32i(1, 1.0f32.to_bits()),
            enc_mov32i(2, 0.0f32.to_bits()),
            enc_mov32i(3, 1.0f32.to_bits()),
            enc_exit(),
        ],
    );
    bus.write_bytes(prog_va, &vs);
    bus.write_bytes(prog_va + 0x400, &fs);
    let verts: Vec<u8> = [
        -1.0f32, -1.0, 0.5, 1.0, //
        3.0, -1.0, 0.5, 1.0, //
        -1.0, 3.0, 0.5, 1.0, //
    ]
    .iter()
    .flat_map(|v| v.to_le_bytes())
    .collect();
    bus.write_bytes(vb_va, &verts);

    // 1) First op is D24 draw (0x14): opens session directly in D24UnormS8Uint.
    let mut pb = Vec::new();
    push_one(&mut pb, 0x0000, 0xB197);
    push_bind_rt0(&mut pb, rt_va, 4 * 4, 4, 0xD5, 1 << 12);
    push_inc(
        &mut pb,
        maxwell3d_reg::ZETA_BASE,
        &[0, u32::try_from(zeta_va).unwrap(), 0x14, 1 << 12],
    );
    push_inc(&mut pb, maxwell3d_reg::ZETA_SIZE_BASE, &[4, 4, 1]);
    push_one(&mut pb, maxwell3d_reg::ZETA_ENABLE, 1);
    push_bind_viewport(&mut pb, 4, 4);
    push_programs_and_vb(&mut pb, prog_va, 0, 0x400, vb_va, verts.len(), 16);
    push_one(&mut pb, maxwell3d_reg::COLOR_MASK_BASE, 0x1111);
    push_one(
        &mut pb,
        maxwell3d_reg::VERTEX_ATTRIB_FORMAT_BASE,
        (7 << 27) | (0x01 << 21),
    );
    push_one(&mut pb, maxwell3d_reg::DEPTH_TEST_ENABLE, 1);
    push_one(&mut pb, maxwell3d_reg::DEPTH_WRITE_ENABLE, 1);
    push_one(&mut pb, maxwell3d_reg::DEPTH_TEST_FUNC, 0x207); // Always
    push_one(&mut pb, maxwell3d_reg::DRAW_BEGIN, 4);
    push_one(&mut pb, maxwell3d_reg::VERTEX_BUFFER_FIRST, 0);
    push_one(&mut pb, maxwell3d_reg::VERTEX_BUFFER_COUNT, 3);
    push_one(&mut pb, maxwell3d_reg::DRAW_END, 0);
    // 2) Color-only clear (0x3C) MUST preserve active D24 depth target without reconfiguring.
    push_one(&mut pb, maxwell3d_reg::CLEAR_COLOR_BASE, 0.0f32.to_bits());
    push_one(
        &mut pb,
        maxwell3d_reg::CLEAR_COLOR_BASE + 1,
        0.0f32.to_bits(),
    );
    push_one(
        &mut pb,
        maxwell3d_reg::CLEAR_COLOR_BASE + 2,
        0.0f32.to_bits(),
    );
    push_one(
        &mut pb,
        maxwell3d_reg::CLEAR_COLOR_BASE + 3,
        1.0f32.to_bits(),
    );
    push_one(&mut pb, maxwell3d_reg::CLEAR_SURFACE, 0x3C);
    // 3) Second D24 draw (EQUAL): still D24 with 0 depth target recreations!
    push_one(&mut pb, maxwell3d_reg::DEPTH_WRITE_ENABLE, 0);
    push_one(&mut pb, maxwell3d_reg::DEPTH_TEST_FUNC, 0x202); // Equal
    push_one(&mut pb, maxwell3d_reg::DRAW_BEGIN, 4);
    push_one(&mut pb, maxwell3d_reg::VERTEX_BUFFER_FIRST, 0);
    push_one(&mut pb, maxwell3d_reg::VERTEX_BUFFER_COUNT, 3);
    push_one(&mut pb, maxwell3d_reg::DRAW_END, 0);

    bus.write_words(0x0050_0000, &pb);
    exec.submit_gpfifo_with_3d_sink(
        WorkSeq::new(1),
        &[make_gpfifo_entry(0x0050_0000, pb.len())],
        &mut bus,
        &mut sink,
    )
    .unwrap();
    assert_eq!(sink.depth_reconfigure_count(), 0);
    assert_eq!(bus.read_bytes(rt_va, 4), vec![0, 255, 0, 255]);

    // 4) Switching to D32 (0x0A) increments depth_reconfigure_count to 1.
    let mut pb_d32 = Vec::new();
    push_one(&mut pb_d32, maxwell3d_reg::ZETA_BASE + 2, 0x0A);
    push_one(&mut pb_d32, maxwell3d_reg::DEPTH_TEST_FUNC, 0x207);
    push_one(&mut pb_d32, maxwell3d_reg::DRAW_BEGIN, 4);
    push_one(&mut pb_d32, maxwell3d_reg::VERTEX_BUFFER_FIRST, 0);
    push_one(&mut pb_d32, maxwell3d_reg::VERTEX_BUFFER_COUNT, 3);
    push_one(&mut pb_d32, maxwell3d_reg::DRAW_END, 0);
    bus.write_words(0x0051_0000, &pb_d32);
    exec.submit_gpfifo_with_3d_sink(
        WorkSeq::new(2),
        &[make_gpfifo_entry(0x0051_0000, pb_d32.len())],
        &mut bus,
        &mut sink,
    )
    .unwrap();
    assert_eq!(sink.depth_reconfigure_count(), 1);

    let report = sink.finish().unwrap();
    assert_eq!(report.error_count, 0);
    assert_eq!(report.warning_count, 0);
}
