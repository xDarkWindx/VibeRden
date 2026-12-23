//! Fixed-function state mapping.

use viberden_gpu_core::maxwell::{
    GpuExecError, Maxwell3dRenderTarget, Maxwell3dSurfaceClip, Maxwell3dSurfaceLayout,
    Maxwell3dVertexAttrib, Maxwell3dVertexStream, Maxwell3dViewport as CoreViewport,
    Maxwell3dViewportSnapshot, Maxwell3dWindowOrigin, Maxwell3dWindowOriginMode,
};
use viberden_gpu_core::pipeline::GpuVAddrRange;
use viberden_hw_spec::maxwell::MaxwellRtFormat;
use viberden_types::{ByteLen, GpuVAddr};

use super::super::state::{
    map_draw_depth_state, map_draw_rasterizer_state, map_maxwell_blend_factor,
    map_maxwell_blend_op, map_maxwell_compare_op, map_maxwell_cull_face, map_maxwell_front_face,
    map_maxwell_rt_format, map_maxwell_topology, map_maxwell_vertex_format,
    map_maxwell_vertex_layout, map_maxwell_vertex_layout_for_inputs, map_maxwell_viewport,
    resolve_draw_rasterizer_and_bias, resolve_fixed_point_size_bits,
    resolve_lower_left_frag_coord_height_bits,
};
use super::sample_draw_snapshot;
use crate::maxwell_3d::{
    Maxwell3dTopology, Maxwell3dVertexAttribute, Maxwell3dVertexFormat, Maxwell3dVertexLayout,
    Maxwell3dVertexStreamLayout, Maxwell3dViewport,
};
use crate::maxwell_3d_state::{
    BlendFactor, BlendOp, CompareOp, CullMode, FrontFace, ListRestart, RasterizerState,
};

#[test]
fn mapping_helpers_cover_all_valid_and_fail_closed_codes() {
    assert_eq!(
        map_maxwell_rt_format(0xD5),
        Ok(MaxwellRtFormat::A8B8G8R8Unorm)
    );
    assert_eq!(
        map_maxwell_rt_format(0xCF),
        Ok(MaxwellRtFormat::A8R8G8B8Unorm)
    );
    assert_eq!(map_maxwell_rt_format(0xE4), Ok(MaxwellRtFormat::R32Uint));
    assert_eq!(
        map_maxwell_rt_format(0x00),
        Err(GpuExecError::UnsupportedOp {
            op: "maxwell3d_rt_format"
        })
    );

    assert_eq!(map_maxwell_topology(0), Ok(Maxwell3dTopology::PointList));
    assert_eq!(map_maxwell_topology(1), Ok(Maxwell3dTopology::LineList));
    assert_eq!(map_maxwell_topology(2), Ok(Maxwell3dTopology::LineStrip));
    assert_eq!(map_maxwell_topology(3), Ok(Maxwell3dTopology::LineStrip));
    assert_eq!(map_maxwell_topology(4), Ok(Maxwell3dTopology::TriangleList));
    assert_eq!(
        map_maxwell_topology(5),
        Ok(Maxwell3dTopology::TriangleStrip)
    );
    assert_eq!(map_maxwell_topology(6), Ok(Maxwell3dTopology::TriangleFan));
    assert_eq!(map_maxwell_topology(7), Ok(Maxwell3dTopology::TriangleList));
    assert_eq!(map_maxwell_topology(8), Ok(Maxwell3dTopology::TriangleList));
    assert_eq!(map_maxwell_topology(9), Ok(Maxwell3dTopology::TriangleFan));
    assert_eq!(
        map_maxwell_topology(0xF),
        Err(GpuExecError::UnsupportedOp {
            op: "maxwell3d_topology"
        })
    );

    let cmp_cases = [
        (1, 0x200, CompareOp::Never),
        (2, 0x201, CompareOp::Less),
        (3, 0x202, CompareOp::Equal),
        (4, 0x203, CompareOp::LessOrEqual),
        (5, 0x204, CompareOp::Greater),
        (6, 0x205, CompareOp::NotEqual),
        (7, 0x206, CompareOp::GreaterOrEqual),
        (8, 0x207, CompareOp::Always),
    ];
    for (d3d, gl, expected) in cmp_cases {
        assert_eq!(map_maxwell_compare_op(d3d), Ok(expected));
        assert_eq!(map_maxwell_compare_op(gl), Ok(expected));
    }
    assert!(map_maxwell_compare_op(0).is_err());
    assert!(map_maxwell_compare_op(9).is_err());

    let bop_cases = [
        (1, 0x8006, BlendOp::Add),
        (2, 0x800A, BlendOp::Subtract),
        (3, 0x800B, BlendOp::ReverseSubtract),
        (4, 0x8007, BlendOp::Min),
        (5, 0x8008, BlendOp::Max),
    ];
    for (d3d, gl, expected) in bop_cases {
        assert_eq!(map_maxwell_blend_op(d3d), Ok(expected));
        assert_eq!(map_maxwell_blend_op(gl), Ok(expected));
    }
    assert!(map_maxwell_blend_op(0).is_err());
    assert!(map_maxwell_blend_op(0x8009).is_err());

    let bf_cases = [
        (0x1, 0x4000, BlendFactor::Zero),
        (0x2, 0x4001, BlendFactor::One),
        (0x3, 0x4300, BlendFactor::SrcColor),
        (0x4, 0x4301, BlendFactor::OneMinusSrcColor),
        (0x5, 0x4302, BlendFactor::SrcAlpha),
        (0x6, 0x4303, BlendFactor::OneMinusSrcAlpha),
        (0x7, 0x4304, BlendFactor::DstAlpha),
        (0x8, 0x4305, BlendFactor::OneMinusDstAlpha),
        (0x9, 0x4306, BlendFactor::DstColor),
        (0xA, 0x4307, BlendFactor::OneMinusDstColor),
    ];
    for (d3d, gl, expected) in bf_cases {
        assert_eq!(map_maxwell_blend_factor(d3d), Ok(expected));
        assert_eq!(map_maxwell_blend_factor(gl), Ok(expected));
    }
    assert!(map_maxwell_blend_factor(0).is_err());
    assert!(map_maxwell_blend_factor(0x4309).is_err());
}

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "covers vertex layout and viewport mapping parity cases"
)]
fn vertex_layout_and_viewport_mapping_validate_and_fail_closed() {
    assert_eq!(
        map_maxwell_vertex_layout(&[], &[]),
        Ok(Maxwell3dVertexLayout::default())
    );

    let stream0 = Maxwell3dVertexStream {
        index: 0,
        gpu_va: GpuVAddr::new(0x1000),
        limit: GpuVAddr::new(0x1FFF),
        stride: 40,
        instanced: false,
        divisor: 0,
        range: GpuVAddrRange::new(GpuVAddr::new(0x1000), ByteLen::new(0x1000)).unwrap(),
    };
    let attribs = vec![
        Maxwell3dVertexAttrib {
            location: 0,
            stream: 0,
            offset: 0,
            size: 0x12,
            format: 7,
            constant: false,
            bgra: false,
        },
        Maxwell3dVertexAttrib {
            location: 1,
            stream: 0,
            offset: 4,
            size: 0x04,
            format: 7,
            constant: false,
            bgra: false,
        },
        Maxwell3dVertexAttrib {
            location: 2,
            stream: 0,
            offset: 12,
            size: 0x02,
            format: 7,
            constant: false,
            bgra: false,
        },
        Maxwell3dVertexAttrib {
            location: 3,
            stream: 0,
            offset: 24,
            size: 0x01,
            format: 7,
            constant: false,
            bgra: false,
        },
    ];
    let layout = map_maxwell_vertex_layout(&[stream0], &attribs).unwrap();
    assert_eq!(
        layout.streams,
        vec![Maxwell3dVertexStreamLayout::vertex(0, 40)]
    );
    assert_eq!(
        layout.attributes,
        vec![
            Maxwell3dVertexAttribute {
                location: 0,
                binding: 0,
                format: Maxwell3dVertexFormat::Float1,
                offset: 0
            },
            Maxwell3dVertexAttribute {
                location: 1,
                binding: 0,
                format: Maxwell3dVertexFormat::Float2,
                offset: 4
            },
            Maxwell3dVertexAttribute {
                location: 2,
                binding: 0,
                format: Maxwell3dVertexFormat::Float3,
                offset: 12
            },
            Maxwell3dVertexAttribute {
                location: 3,
                binding: 0,
                format: Maxwell3dVertexFormat::Float4,
                offset: 24
            },
        ]
    );

    // Disabled (constant / is_fixed) slots are ignored, even with no bound streams or
    // arbitrary stream/bgra/format bits; active attributes keep strict fail-closed checks.
    let disabled = Maxwell3dVertexAttrib {
        location: 15,
        stream: 3,
        offset: 0,
        size: 0x1F,
        format: 1,
        constant: true,
        bgra: true,
    };
    assert_eq!(
        map_maxwell_vertex_layout(&[], &[disabled]),
        Ok(Maxwell3dVertexLayout::default())
    );
    let mixed = [attribs[0], disabled];
    let mixed_layout = map_maxwell_vertex_layout(&[stream0], &mixed).unwrap();
    assert_eq!(
        mixed_layout.streams,
        vec![Maxwell3dVertexStreamLayout::vertex(0, 40)]
    );
    assert_eq!(
        mixed_layout.attributes,
        vec![Maxwell3dVertexAttribute {
            location: 0,
            binding: 0,
            format: Maxwell3dVertexFormat::Float1,
            offset: 0,
        }]
    );
    // Residual attribute at location 1 on missing stream 5 is ignored when VS only reads location 0.
    let residual = Maxwell3dVertexAttrib {
        location: 1,
        stream: 5,
        offset: 0,
        size: 0x04,
        format: 2,
        bgra: false,
        constant: false,
    };
    let filtered = map_maxwell_vertex_layout_for_inputs(
        &[stream0],
        &[attribs[0], residual],
        Some(&[viberden_shader::AttrId::Generic(0, 0)]),
    )
    .unwrap();
    assert_eq!(filtered.attributes.len(), 1);
    assert_eq!(filtered.attributes[0].location, 0);

    // Missing stream, instanced with divisor != 1 (including 0 and 2), bgra on float, and
    // unsupported format/size all fail closed; instanced + divisor == 1 maps to Instance.
    assert!(map_maxwell_vertex_layout(&[], &attribs).is_err());
    let mut inst_stream = stream0;
    inst_stream.instanced = true;
    inst_stream.divisor = 1;
    let inst_layout = map_maxwell_vertex_layout(&[inst_stream], &attribs[..1]).unwrap();
    assert_eq!(
        inst_layout.streams,
        vec![Maxwell3dVertexStreamLayout::instance(0, 40)]
    );
    for bad_div in [0u32, 2] {
        let mut bad_stream = stream0;
        bad_stream.instanced = true;
        bad_stream.divisor = bad_div;
        assert_eq!(
            map_maxwell_vertex_layout(&[bad_stream], &attribs),
            Err(GpuExecError::UnsupportedOp {
                op: "maxwell3d_vertex_divisor"
            })
        );
    }
    let mut bad = attribs[0];
    bad.stream = 1;
    assert!(map_maxwell_vertex_layout(&[stream0], &[bad]).is_err());
    bad.stream = 0;
    bad.bgra = true;
    assert!(map_maxwell_vertex_layout(&[stream0], &[bad]).is_err());
    bad.bgra = false;
    bad.format = 1;
    assert!(map_maxwell_vertex_layout(&[stream0], &[bad]).is_err());
}

#[test]
fn map_maxwell_vertex_format_covers_float_compatible_and_rejects_integers() {
    use Maxwell3dVertexFormat as V;
    for (fmt, sz, bgra, expected) in [
        (7, 0x12, false, V::Float1),
        (7, 0x04, false, V::Float2),
        (7, 0x02, false, V::Float3),
        (7, 0x01, false, V::Float4),
        (7, 0x0F, false, V::Half2),
        (7, 0x03, false, V::Half4),
        (2, 0x1D, false, V::Unorm8x1),
        (2, 0x18, false, V::Unorm8x2),
        (2, 0x0A, false, V::Unorm8x4),
        (2, 0x0A, true, V::Bgra8Unorm),
        (2, 0x1B, false, V::Unorm16x1),
        (2, 0x0F, false, V::Unorm16x2),
        (2, 0x03, false, V::Unorm16x4),
        (1, 0x0A, false, V::Snorm8x4),
        (1, 0x0F, false, V::Snorm16x2),
        (1, 0x03, false, V::Snorm16x4),
    ] {
        assert_eq!(
            map_maxwell_vertex_format(fmt, sz, bgra),
            Ok(expected),
            "({fmt}, 0x{sz:x}, {bgra})"
        );
    }
    // Integer attribute formats (UInt = 4, SInt = 3) map to Uint/Sint vertex formats.
    for (fmt, sz, expected) in [
        (4, 0x12, V::Uint32x1),
        (4, 0x0A, V::Uint8x4),
        (3, 0x12, V::Sint32x1),
        (3, 0x03, V::Sint16x4),
    ] {
        assert_eq!(
            map_maxwell_vertex_format(fmt, sz, false),
            Ok(expected),
            "({fmt}, 0x{sz:x})"
        );
    }
}

#[test]
fn viewport_mapping_validates_and_fails_closed() {
    let upper = Maxwell3dWindowOrigin::default();
    let lower = Maxwell3dWindowOrigin {
        mode: Maxwell3dWindowOriginMode::LowerLeft,
        flip_y: false,
    };
    let clip_12 = Maxwell3dSurfaceClip {
        x: 0,
        width: 16,
        y: 0,
        height: 12,
    };
    let vp = Maxwell3dViewportSnapshot {
        scale: [8.0, 4.0, 1.0],
        translate: [10.0, 6.0, 0.0],
        clip: CoreViewport {
            x: 0,
            width: 16,
            y: 0,
            height: 8,
            depth_near_bits: 0.0f32.to_bits(),
            depth_far_bits: 1.0f32.to_bits(),
            clip_control: viberden_gpu_core::Maxwell3dViewportClipControl::default(),
        },
    };
    assert_eq!(
        map_maxwell_viewport(&vp, upper, clip_12),
        Ok(Maxwell3dViewport {
            x: 2.0,
            y: 2.0,
            width: 16.0,
            height: 8.0,
            min_depth: 0.0,
            max_depth: 1.0,
        })
    );
    // Asymmetric sub-viewport in LowerLeft mode: raw_y = 2.0, raw_h = 8.0, clip_h = 12.0
    // => y = 12.0 - 2.0 = 10.0, height = -8.0.
    assert_eq!(
        map_maxwell_viewport(&vp, lower, clip_12),
        Ok(Maxwell3dViewport {
            x: 2.0,
            y: 10.0,
            width: 16.0,
            height: -8.0,
            min_depth: 0.0,
            max_depth: 1.0,
        })
    );
    // Negative scale_y (Y-flipped viewport, standard for deko3d / GL):
    // UpperLeft -> negative height; LowerLeft -> flips back to positive height.
    let mut flipped_vp = vp;
    flipped_vp.scale[1] = -4.0;
    flipped_vp.translate[1] = 4.0;
    assert_eq!(
        map_maxwell_viewport(&flipped_vp, upper, clip_12),
        Ok(Maxwell3dViewport {
            x: 2.0,
            y: 8.0,
            width: 16.0,
            height: -8.0,
            min_depth: 0.0,
            max_depth: 1.0,
        })
    );
    assert_eq!(
        map_maxwell_viewport(&flipped_vp, lower, clip_12),
        Ok(Maxwell3dViewport {
            x: 2.0,
            y: 4.0,
            width: 16.0,
            height: 8.0,
            min_depth: 0.0,
            max_depth: 1.0,
        })
    );
    let mut vp_zero = vp;
    vp_zero.scale[0] = 0.0;
    assert_eq!(
        map_maxwell_viewport(&vp_zero, upper, clip_12)
            .unwrap()
            .width,
        1.0
    );
    vp_zero = vp;
    vp_zero.scale[1] = 0.0;
    assert_eq!(
        map_maxwell_viewport(&vp_zero, upper, clip_12)
            .unwrap()
            .height,
        1.0
    );
    let mut nan_vp = vp;
    nan_vp.scale[1] = f32::NAN;
    assert!(map_maxwell_viewport(&nan_vp, upper, clip_12).is_err());
    nan_vp = vp;
    nan_vp.scale[0] = f32::NAN;
    assert!(map_maxwell_viewport(&nan_vp, upper, clip_12).is_err());
    nan_vp = vp;
    nan_vp.clip.depth_near_bits = f32::NAN.to_bits();
    assert!(map_maxwell_viewport(&nan_vp, upper, clip_12).is_err());
    nan_vp = vp;
    nan_vp.clip.depth_far_bits = f32::NAN.to_bits();
    assert!(map_maxwell_viewport(&nan_vp, upper, clip_12).is_err());

    let mut clamped_vp = vp;
    clamped_vp.clip.depth_near_bits = (-0.1f32).to_bits();
    clamped_vp.clip.depth_far_bits = 1.5f32.to_bits();
    let mapped_clamped = map_maxwell_viewport(&clamped_vp, upper, clip_12).unwrap();
    assert_eq!(mapped_clamped.min_depth, 0.0);
    assert_eq!(mapped_clamped.max_depth, 1.0);
    clamped_vp.clip.depth_near_bits = (-f32::INFINITY).to_bits();
    clamped_vp.clip.depth_far_bits = f32::INFINITY.to_bits();
    let mapped_inf = map_maxwell_viewport(&clamped_vp, upper, clip_12).unwrap();
    assert_eq!(mapped_inf.min_depth, 0.0);
    assert_eq!(mapped_inf.max_depth, 1.0);
}

#[test]
fn map_maxwell_cull_and_front_face_covers_all_codes() {
    assert_eq!(map_maxwell_cull_face(0x0404), Ok(CullMode::Front));
    assert_eq!(map_maxwell_cull_face(0x0405), Ok(CullMode::Back));
    assert_eq!(map_maxwell_cull_face(0x0408), Ok(CullMode::FrontAndBack));
    assert!(map_maxwell_cull_face(0).is_err());
    assert_eq!(map_maxwell_front_face(0x0900), Ok(FrontFace::Clockwise));
    assert_eq!(
        map_maxwell_front_face(0x0901),
        Ok(FrontFace::CounterClockwise)
    );
    assert!(map_maxwell_front_face(0).is_err());
    let default_origin = Maxwell3dWindowOrigin::default();
    let default_cc = viberden_gpu_core::Maxwell3dViewportClipControl::default();
    assert_eq!(
        map_draw_rasterizer_state(false, 0xDEAD, 0x0900, default_origin, default_cc),
        Ok(RasterizerState {
            cull_mode: CullMode::None,
            front_face: FrontFace::Clockwise,
            ..RasterizerState::default()
        })
    );
    assert_eq!(
        map_draw_rasterizer_state(true, 0x0404, 0x0901, default_origin, default_cc),
        Ok(RasterizerState {
            cull_mode: CullMode::Front,
            front_face: FrontFace::CounterClockwise,
            ..RasterizerState::default()
        })
    );
}

#[test]
fn blend_factor_mapping_covers_constant_and_saturate_encodings() {
    for (d3d, gl, expected) in [
        (0x0B, 0x4308, BlendFactor::SrcAlphaSaturate),
        (0x0C, 0xC003, BlendFactor::ConstantAlpha),
        (0x0D, 0xC004, BlendFactor::OneMinusConstantAlpha),
        (0x0E, 0xC001, BlendFactor::ConstantColor),
        (0x0F, 0xC002, BlendFactor::OneMinusConstantColor),
        (0x10, 0xC900, BlendFactor::Src1Color),
        (0x11, 0xC901, BlendFactor::OneMinusSrc1Color),
        (0x12, 0xC902, BlendFactor::Src1Alpha),
        (0x13, 0xC903, BlendFactor::OneMinusSrc1Alpha),
    ] {
        assert_eq!(map_maxwell_blend_factor(d3d), Ok(expected));
        assert_eq!(map_maxwell_blend_factor(gl), Ok(expected));
    }
    // Unknown codes remain fail-closed.
    for bad in [0x00, 0x14, 0xC904, 0xFFFF] {
        assert_eq!(
            map_maxwell_blend_factor(bad),
            Err(GpuExecError::UnsupportedOp {
                op: "maxwell3d_blend_factor"
            })
        );
    }
}

#[test]
fn resolve_fixed_point_size_bits_covers_topology_and_program_override() {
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
    let mut cmd = sample_draw_snapshot(rt);
    cmd.point_size_bits = 4.0_f32.to_bits();
    cmd.point_size_program_enable = false;
    assert_eq!(
        resolve_fixed_point_size_bits(Maxwell3dTopology::TriangleList, &cmd, &[]),
        None
    );
    assert_eq!(
        resolve_fixed_point_size_bits(
            Maxwell3dTopology::PointList,
            &cmd,
            &[viberden_shader::AttrId::PointSize]
        ),
        Some(4.0_f32.to_bits())
    );
    cmd.point_size_program_enable = true;
    assert_eq!(
        resolve_fixed_point_size_bits(
            Maxwell3dTopology::PointList,
            &cmd,
            &[viberden_shader::AttrId::PointSize]
        ),
        None
    );
    assert_eq!(
        resolve_fixed_point_size_bits(Maxwell3dTopology::PointList, &cmd, &[]),
        Some(4.0_f32.to_bits())
    );
}

#[test]
fn w19_polygon_mode_logic_op_depth_bias_and_restart_mappers() {
    use super::super::state::{
        map_maxwell_logic_op, resolve_draw_depth_bias, resolve_draw_polygon_mode,
    };
    use crate::maxwell_3d_state::{DepthBiasMode, PolygonMode};
    use viberden_gpu_core::maxwell::{Maxwell3dLogicOpState, Maxwell3dPolygonOffsetState};
    assert_eq!(
        resolve_draw_polygon_mode(
            Maxwell3dTopology::TriangleList,
            0x1B02,
            0x1B02,
            CullMode::None
        ),
        Ok(PolygonMode::Fill)
    );
    assert_eq!(
        resolve_draw_polygon_mode(
            Maxwell3dTopology::TriangleList,
            0x1B01,
            0x1B00,
            CullMode::Back
        ),
        Ok(PolygonMode::Line)
    );
    assert_eq!(
        resolve_draw_polygon_mode(
            Maxwell3dTopology::TriangleList,
            0x1B01,
            0x1B00,
            CullMode::Front
        ),
        Ok(PolygonMode::Point)
    );
    assert!(matches!(
        resolve_draw_polygon_mode(
            Maxwell3dTopology::TriangleList,
            0x1B01,
            0x1B02,
            CullMode::None
        ),
        Err(GpuExecError::UnsupportedOp {
            op: "maxwell3d_polygon_mode_mismatch"
        })
    ));
    assert!(matches!(
        resolve_draw_polygon_mode(
            Maxwell3dTopology::TriangleList,
            0x9999,
            0x1B02,
            CullMode::None
        ),
        Err(GpuExecError::UnsupportedOp {
            op: "maxwell3d_polygon_mode"
        })
    ));
    // Non-polygon topologies always canonicalize to Fill even when FRONT != BACK or invalid.
    for non_poly in [
        Maxwell3dTopology::PointList,
        Maxwell3dTopology::LineList,
        Maxwell3dTopology::LineStrip,
    ] {
        assert_eq!(
            resolve_draw_polygon_mode(non_poly, 0x1B01, 0x1B02, CullMode::None),
            Ok(PolygonMode::Fill)
        );
    }

    // All 16 LogicOp codes map cleanly; disabled ignores invalid raw op; enabled invalid fails.
    assert_eq!(
        map_maxwell_logic_op(Maxwell3dLogicOpState {
            enable: false,
            op: 0xDEAD
        }),
        Ok(None)
    );
    for raw in 0x1500u32..=0x150Fu32 {
        assert!(
            map_maxwell_logic_op(Maxwell3dLogicOpState {
                enable: true,
                op: raw
            })
            .unwrap()
            .is_some()
        );
    }
    assert!(matches!(
        map_maxwell_logic_op(Maxwell3dLogicOpState {
            enable: true,
            op: 0x1510
        }),
        Err(GpuExecError::UnsupportedOp {
            op: "maxwell3d_logic_op"
        })
    ));

    // Polygon offset selects per-mode enable and halves Maxwell DEPTH_BIAS.
    let off = Maxwell3dPolygonOffsetState {
        point_enable: false,
        line_enable: false,
        fill_enable: true,
        slope_factor_bits: 1.5_f32.to_bits(),
        depth_bias_bits: 6.0_f32.to_bits(),
        clamp_bits: 0.25_f32.to_bits(),
    };
    let (mode, params) =
        resolve_draw_depth_bias(Maxwell3dTopology::TriangleList, PolygonMode::Fill, off);
    assert_eq!(mode, DepthBiasMode::Enabled);
    assert_eq!(params.constant_factor_bits, 3.0_f32.to_bits());
    assert_eq!(params.slope_factor_bits, 1.5_f32.to_bits());
    assert_eq!(params.clamp_bits, 0.25_f32.to_bits());
    assert_eq!(
        resolve_draw_depth_bias(Maxwell3dTopology::TriangleList, PolygonMode::Line, off).0,
        DepthBiasMode::Disabled
    );
}

#[test]
fn resolve_draw_depth_bias_zero_factors_and_nan_sanitization() {
    use super::super::state::resolve_draw_depth_bias;
    use crate::maxwell_3d_state::{DepthBiasMode, PolygonMode};
    use viberden_gpu_core::maxwell::Maxwell3dPolygonOffsetState;

    // Zero-factor bias (including `-0.0` and non-zero clamp) is a hardware no-op -> Disabled.
    for zero_off in [
        Maxwell3dPolygonOffsetState {
            fill_enable: true,
            depth_bias_bits: (-0.0_f32).to_bits(),
            slope_factor_bits: (-0.0_f32).to_bits(),
            clamp_bits: 0.0_f32.to_bits(),
            ..Maxwell3dPolygonOffsetState::default()
        },
        Maxwell3dPolygonOffsetState {
            fill_enable: true,
            depth_bias_bits: 0.0_f32.to_bits(),
            slope_factor_bits: 0.0_f32.to_bits(),
            clamp_bits: 0.5_f32.to_bits(),
            ..Maxwell3dPolygonOffsetState::default()
        },
    ] {
        assert_eq!(
            resolve_draw_depth_bias(Maxwell3dTopology::TriangleList, PolygonMode::Fill, zero_off),
            (DepthBiasMode::Disabled, crate::DepthBiasParams::default())
        );
    }
    // Single non-zero factor (constant-only or slope-only) remains Enabled.
    let const_only = Maxwell3dPolygonOffsetState {
        fill_enable: true,
        depth_bias_bits: 4.0_f32.to_bits(),
        slope_factor_bits: 0.0_f32.to_bits(),
        clamp_bits: 0.0_f32.to_bits(),
        ..Maxwell3dPolygonOffsetState::default()
    };
    assert_eq!(
        resolve_draw_depth_bias(
            Maxwell3dTopology::TriangleList,
            PolygonMode::Fill,
            const_only
        ),
        (
            DepthBiasMode::Enabled,
            crate::DepthBiasParams {
                constant_factor_bits: 2.0_f32.to_bits(),
                clamp_bits: 0.0_f32.to_bits(),
                slope_factor_bits: 0.0_f32.to_bits(),
            }
        )
    );
    let slope_only = Maxwell3dPolygonOffsetState {
        fill_enable: true,
        depth_bias_bits: 0.0_f32.to_bits(),
        slope_factor_bits: 2.0_f32.to_bits(),
        clamp_bits: 0.0_f32.to_bits(),
        ..Maxwell3dPolygonOffsetState::default()
    };
    assert_eq!(
        resolve_draw_depth_bias(
            Maxwell3dTopology::TriangleList,
            PolygonMode::Fill,
            slope_only
        ),
        (
            DepthBiasMode::Enabled,
            crate::DepthBiasParams {
                constant_factor_bits: 0.0_f32.to_bits(),
                clamp_bits: 0.0_f32.to_bits(),
                slope_factor_bits: 2.0_f32.to_bits(),
            }
        )
    );
    // Non-finite parameters sanitize to 0.0 (collapsing to Disabled when both factors become 0).
    for (nan_off, expected) in [
        (
            Maxwell3dPolygonOffsetState {
                point_enable: true,
                depth_bias_bits: f32::NAN.to_bits(),
                slope_factor_bits: 1.0_f32.to_bits(),
                ..Maxwell3dPolygonOffsetState::default()
            },
            (
                DepthBiasMode::Enabled,
                crate::DepthBiasParams {
                    constant_factor_bits: 0.0_f32.to_bits(),
                    clamp_bits: 0.0_f32.to_bits(),
                    slope_factor_bits: 1.0_f32.to_bits(),
                },
            ),
        ),
        (
            Maxwell3dPolygonOffsetState {
                point_enable: true,
                depth_bias_bits: 2.0_f32.to_bits(),
                clamp_bits: f32::NAN.to_bits(),
                ..Maxwell3dPolygonOffsetState::default()
            },
            (
                DepthBiasMode::Enabled,
                crate::DepthBiasParams {
                    constant_factor_bits: 1.0_f32.to_bits(),
                    clamp_bits: 0.0_f32.to_bits(),
                    slope_factor_bits: 0.0_f32.to_bits(),
                },
            ),
        ),
        (
            Maxwell3dPolygonOffsetState {
                point_enable: true,
                depth_bias_bits: 2.0_f32.to_bits(),
                slope_factor_bits: f32::NAN.to_bits(),
                ..Maxwell3dPolygonOffsetState::default()
            },
            (
                DepthBiasMode::Enabled,
                crate::DepthBiasParams {
                    constant_factor_bits: 1.0_f32.to_bits(),
                    clamp_bits: 0.0_f32.to_bits(),
                    slope_factor_bits: 0.0_f32.to_bits(),
                },
            ),
        ),
        (
            Maxwell3dPolygonOffsetState {
                point_enable: true,
                depth_bias_bits: f32::NAN.to_bits(),
                slope_factor_bits: f32::NAN.to_bits(),
                ..Maxwell3dPolygonOffsetState::default()
            },
            (DepthBiasMode::Disabled, crate::DepthBiasParams::default()),
        ),
    ] {
        assert_eq!(
            resolve_draw_depth_bias(Maxwell3dTopology::PointList, PolygonMode::Fill, nan_off),
            expected
        );
    }
}

#[test]
fn w19_primitive_restart_and_rasterizer_bias_resolver() {
    use super::super::state::resolve_draw_primitive_restart;
    use crate::maxwell_3d_state::PolygonMode;
    use crate::maxwell_3d_state::PrimitiveRestartMode::{Disabled, Enabled};
    use viberden_gpu_core::maxwell::{
        Maxwell3dIndexBufferSnapshot, Maxwell3dPrimitiveRestartState,
    };
    let host = |lists, patches| ListRestart { lists, patches };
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
    let restarting = |topology: u32, format_bytes: Option<u8>, index: u32| {
        let mut cmd = sample_draw_snapshot(rt);
        cmd.topology = topology;
        cmd.primitive_restart = Maxwell3dPrimitiveRestartState {
            enable: true,
            index,
        };
        cmd.index_buffer = format_bytes.map(|format_bytes| Maxwell3dIndexBufferSnapshot {
            range: GpuVAddrRange::new(GpuVAddr::new(0x1000), ByteLen::new(16)).unwrap(),
            gpu_va: GpuVAddr::new(0x1000),
            limit: GpuVAddr::new(0x100F),
            format_bytes,
            first: 0,
            count: 7,
        });
        cmd
    };
    // Strips always restart on the host; a list does where the host can, and otherwise runs on
    // indices rebuilt without the marks. A draw without indices has nothing to restart, and neither
    // has one whose indices cannot reach the restart index.
    for (topology, format_bytes, index, host, expected) in [
        (5, None, 0xFFFF, host(false, false), Disabled),
        (5, Some(2), 0xFFFF, host(false, false), Enabled),
        (3, Some(4), u32::MAX, host(false, false), Enabled),
        (2, Some(2), 0xFFFF, host(true, true), Enabled),
        (4, Some(2), 0xFFFF, host(true, false), Enabled),
        (4, Some(2), 0xFFFF, host(false, true), Disabled),
        (0xE, Some(2), 0xFFFF, host(false, true), Enabled),
        (0xE, Some(2), 0xFFFF, host(true, false), Disabled),
        (7, Some(2), 0xFFFF, host(true, true), Disabled),
        (5, Some(2), u32::MAX, host(true, true), Disabled),
        (5, Some(1), 0x100, host(true, true), Disabled),
        (5, Some(2), 0x1234, host(true, true), Enabled),
        (4, Some(4), 0xFFFF, host(true, true), Disabled),
    ] {
        assert_eq!(
            resolve_draw_primitive_restart(&restarting(topology, format_bytes, index), host),
            Ok(expected),
            "{topology} {format_bytes:?}"
        );
    }
    // Verify resolve_draw_rasterizer_and_bias propagates all fields cleanly.
    let mut snap = sample_draw_snapshot(rt);
    snap.rasterize_enable = false;
    snap.polygon_mode_front = 0x1B01;
    snap.polygon_mode_back = 0x1B01;
    let (rs_out, _) = resolve_draw_rasterizer_and_bias(
        &snap,
        Maxwell3dTopology::TriangleList,
        &RasterizerState::default(),
        Some(3.0_f32.to_bits()),
        true,
        None,
        None,
        ListRestart::default(),
    )
    .unwrap();
    assert_eq!(rs_out.fixed_point_size_bits, Some(3.0_f32.to_bits()));
    assert!(rs_out.rasterizer_discard_enable);
    assert!(rs_out.invert_point_coord_y);
    assert_eq!(rs_out.polygon_mode, PolygonMode::Line);
    assert_eq!(rs_out.patch_control_points, 0);

    // The patch size counts only where there are patches.
    snap.patch_vertices = 4;
    for (topology, points) in [
        (Maxwell3dTopology::TriangleList, 0),
        (Maxwell3dTopology::Patches, 4),
    ] {
        let base = RasterizerState::default();
        let restart = ListRestart::default();
        let (rs, _) = resolve_draw_rasterizer_and_bias(
            &snap, topology, &base, None, false, None, None, restart,
        )
        .unwrap();
        assert_eq!(rs.patch_control_points, points, "{topology:?}");
    }
}

#[test]
fn w19_unscaled_viewport_respects_surface_clip_and_lower_left_origin() {
    use super::super::state::map_maxwell_unscaled_viewport;
    let upper = Maxwell3dWindowOrigin {
        mode: Maxwell3dWindowOriginMode::UpperLeft,
        flip_y: false,
    };
    let lower = Maxwell3dWindowOrigin {
        mode: Maxwell3dWindowOriginMode::LowerLeft,
        flip_y: false,
    };
    let clip_sub = Maxwell3dSurfaceClip {
        x: 2,
        y: 1,
        width: 4,
        height: 3,
    };
    let vp_u = map_maxwell_unscaled_viewport(upper, clip_sub, 8, 8).unwrap();
    assert_eq!(
        (vp_u.x, vp_u.y, vp_u.width, vp_u.height),
        (2.0, 1.0, 4.0, 3.0)
    );
    let vp_l = map_maxwell_unscaled_viewport(lower, clip_sub, 8, 8).unwrap();
    assert_eq!(
        (vp_l.x, vp_l.y, vp_l.width, vp_l.height),
        (2.0, 4.0, 4.0, -3.0)
    );
    // Zero clip (either width==0 or height==0) falls back to target dimensions and applies LowerLeft Y-flip.
    for clip_zero in [
        Maxwell3dSurfaceClip {
            x: 0,
            y: 0,
            width: 0,
            height: 0,
        },
        Maxwell3dSurfaceClip {
            x: 2,
            y: 1,
            width: 0,
            height: 4,
        },
        Maxwell3dSurfaceClip {
            x: 2,
            y: 1,
            width: 4,
            height: 0,
        },
    ] {
        let vp_fb = map_maxwell_unscaled_viewport(lower, clip_zero, 8, 6).unwrap();
        assert_eq!(
            (vp_fb.x, vp_fb.y, vp_fb.width, vp_fb.height),
            (0.0, 6.0, 8.0, -6.0)
        );
    }
    // Zero target dimension with zero clip fails closed.
    let clip_zero = Maxwell3dSurfaceClip {
        x: 0,
        y: 0,
        width: 0,
        height: 0,
    };
    assert!(map_maxwell_unscaled_viewport(upper, clip_zero, 0, 6).is_err());
}

#[test]
fn w20a_unit_rasterizer_flip_y_viewport_clip_control_frag_coord_and_depth_bounds_norm() {
    use viberden_gpu_core::{Maxwell3dDepthState, Maxwell3dViewportClipControl};
    use viberden_shader::AttrId;

    let upper = Maxwell3dWindowOrigin {
        mode: Maxwell3dWindowOriginMode::UpperLeft,
        flip_y: false,
    };
    let upper_flip = Maxwell3dWindowOrigin {
        mode: Maxwell3dWindowOriginMode::UpperLeft,
        flip_y: true,
    };
    let clamp_on = Maxwell3dViewportClipControl::from_raw(2 << 11); // FrustumXY
    let clamp_off = Maxwell3dViewportClipControl::default(); // FrustumXYZ
    let clamp_bad = Maxwell3dViewportClipControl::from_raw(7 << 11);

    // flip_y inverts FrontFace CW <-> CCW; geometry_clip maps to depth_clamp_enable.
    let rs_ccw = map_draw_rasterizer_state(true, 0x0405, 0x0901, upper, clamp_off).unwrap();
    assert_eq!(rs_ccw.front_face, FrontFace::CounterClockwise);
    assert!(!rs_ccw.depth_clamp_enable);
    let rs_ccw_flip =
        map_draw_rasterizer_state(true, 0x0405, 0x0901, upper_flip, clamp_on).unwrap();
    assert_eq!(rs_ccw_flip.front_face, FrontFace::Clockwise);
    assert!(rs_ccw_flip.depth_clamp_enable);
    let rs_clockwise_flipped =
        map_draw_rasterizer_state(true, 0x0405, 0x0900, upper_flip, clamp_off).unwrap();
    assert_eq!(rs_clockwise_flipped.front_face, FrontFace::CounterClockwise);
    assert!(!rs_clockwise_flipped.depth_clamp_enable);
    assert_eq!(
        map_draw_rasterizer_state(false, 0x0405, 0x0901, upper, clamp_bad),
        Err(GpuExecError::UnsupportedOp {
            op: "maxwell3d_viewport_clip_control"
        })
    );

    // map_maxwell_viewport uses clip range (NOT transform scale_z/translate_z) and honors min_z_zero_max_z_one.
    let mut vp = Maxwell3dViewportSnapshot {
        scale: [4.0, 4.0, 0.5],
        translate: [4.0, 4.0, 0.5],
        clip: CoreViewport {
            x: 0,
            width: 8,
            y: 0,
            height: 8,
            depth_near_bits: 0.25_f32.to_bits(),
            depth_far_bits: 0.75_f32.to_bits(),
            clip_control: clamp_on,
        },
    };
    let clip_8 = Maxwell3dSurfaceClip {
        x: 0,
        width: 8,
        y: 0,
        height: 8,
    };
    let mapped = map_maxwell_viewport(&vp, upper, clip_8).unwrap();
    assert_eq!(mapped.min_depth, 0.25);
    assert_eq!(mapped.max_depth, 0.75);
    vp.clip.clip_control.min_z_zero_max_z_one = true;
    let mapped_01 = map_maxwell_viewport(&vp, upper, clip_8).unwrap();
    assert_eq!(mapped_01.min_depth, 0.0);
    assert_eq!(mapped_01.max_depth, 1.0);
    // When depth clamp is disabled (FrustumXYZ), min_z_zero_max_z_one must NOT overwrite
    // the viewport Z transform range [depth_near, depth_far].
    vp.clip.depth_near_bits = 0.25_f32.to_bits();
    vp.clip.depth_far_bits = 0.50_f32.to_bits();
    vp.clip.clip_control = clamp_off;
    vp.clip.clip_control.min_z_zero_max_z_one = true;
    let mapped_clamp_off = map_maxwell_viewport(&vp, upper, clip_8).unwrap();
    assert_eq!(mapped_clamp_off.min_depth, 0.25);
    assert_eq!(mapped_clamp_off.max_depth, 0.50);

    // D-W18-3: map_draw_depth_state zeroes bounds bits when bounds_test_enable is false.
    let ds_off = map_draw_depth_state(Maxwell3dDepthState {
        test_enable: true,
        write_enable: true,
        compare_func: 0x201,
        bounds_test_enable: false,
        bounds_min_bits: f32::NAN.to_bits(),
        bounds_max_bits: 2.0_f32.to_bits(),
    })
    .unwrap();
    assert_eq!(ds_off.min_depth_bounds_bits, 0);
    assert_eq!(ds_off.max_depth_bounds_bits, 0);
    let ds_on = map_draw_depth_state(Maxwell3dDepthState {
        test_enable: true,
        write_enable: true,
        compare_func: 0x201,
        bounds_test_enable: true,
        bounds_min_bits: 0.25_f32.to_bits(),
        bounds_max_bits: 0.75_f32.to_bits(),
    })
    .unwrap();
    assert_eq!(ds_on.min_depth_bounds_bits, 0.25_f32.to_bits());
    assert_eq!(ds_on.max_depth_bounds_bits, 0.75_f32.to_bits());

    // resolve_lower_left_frag_coord_height_bits covers UpperLeft, Position(0)-only, scaled, and unscaled.
    let mut cmd = sample_draw_snapshot(Maxwell3dRenderTarget {
        layer_stride: 0,
        is_volume: false,
        slot: 0,
        address: GpuVAddr::new(0x1000),
        width: 16,
        height: 4,
        depth: 1,
        format: 0xD5,
        layout: Maxwell3dSurfaceLayout::Linear,
        range: viberden_gpu_core::pipeline::GpuVAddrRange::new(
            GpuVAddr::new(0x1000),
            ByteLen::new(64),
        )
        .unwrap(),
    });
    assert_eq!(
        resolve_lower_left_frag_coord_height_bits(&cmd, 12, &[AttrId::Position(1)]),
        Ok(None)
    );
    cmd.window_origin.mode = Maxwell3dWindowOriginMode::LowerLeft;
    assert_eq!(
        resolve_lower_left_frag_coord_height_bits(&cmd, 12, &[AttrId::Position(0)]),
        Ok(None)
    );
    cmd.surface_clip = Maxwell3dSurfaceClip {
        x: 0,
        width: 8,
        y: 0,
        height: 10,
    };
    assert_eq!(
        resolve_lower_left_frag_coord_height_bits(&cmd, 12, &[AttrId::Position(1)]),
        Ok(Some(10.0_f32.to_bits()))
    );
    cmd.surface_clip.height = 0;
    assert_eq!(
        resolve_lower_left_frag_coord_height_bits(&cmd, 12, &[AttrId::Position(1)]),
        Ok(Some(12.0_f32.to_bits()))
    );
    cmd.viewport_scale_offset_enable = false;
    assert_eq!(
        resolve_lower_left_frag_coord_height_bits(&cmd, 12, &[AttrId::Position(1)]),
        Ok(Some(12.0_f32.to_bits()))
    );
    cmd.surface_clip = Maxwell3dSurfaceClip {
        x: 2,
        width: 4,
        y: 3,
        height: 4,
    };
    assert_eq!(
        resolve_lower_left_frag_coord_height_bits(&cmd, 12, &[AttrId::Position(1)]),
        Ok(Some(10.0_f32.to_bits())) // 2 * 3 + 4
    );
}
