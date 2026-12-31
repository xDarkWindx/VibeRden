//! Limits and feature gates checked before recording.

use ash::vk;
use viberden_hw_spec::maxwell::MaxwellRtFormat;
use viberden_policy::PolicySet;
use viberden_shader::{AttrId, CbufBinding, MAX_SSBO_BIND_RANGE, MaxwellHeader, ShaderStage};

use super::super::Maxwell3dDrawDesc;
use super::super::descriptors::{
    SsboBindingSpec, StorageImageBindingSpec, merge_cbuf_bindings, validate_and_index_cbufs,
    validate_cbuf_upload_range, validate_shared_ssbo_group_bounds, validate_spirv_subgroup_caps,
    validate_ssbo_feature_gates, validate_storage_image_feature_gates,
};
use super::super::fused_draw::check_mesh_groups;
use super::super::limits::{DepthFormatSupport, Maxwell3dDeviceLimits};
use super::super::pipeline::{
    AsyncPipelineCompileMode, Maxwell3dVkPipeline, compute_pipeline_key,
    select_last_geo_output_attrs, validate_depth_bounds, validate_fixed_point_size,
    validate_fs_clip_distance_inputs, validate_vs_inputs_against_layout,
};
use super::super::requests::DrawKind;
use super::super::vertex::{
    Maxwell3dIndexType, Maxwell3dTopology, Maxwell3dVertexAttribute, Maxwell3dVertexFormat,
    Maxwell3dVertexLayout, Maxwell3dVertexStreamLayout, slice_indexed_draw_buffer,
    validate_indexed_vertex_bounds, validate_vertex_bounds,
};
use super::super::viewport::{Maxwell3dScissor, Maxwell3dViewport};
use super::{
    build_stream, enc_ald, enc_ast, enc_exit, enc_mov32i, fs_solid_color,
    fullscreen_triangle_verts, pos_color_layout, pos_only_layout, test_device_limits,
    vs_passthrough_pos, w22c_open_2x2_rgba_session,
};
use crate::maxwell_3d_state::{
    BlendState, DepthState, MaxwellDepthFormat, RasterizerState, StencilState,
};
use crate::{VkBackendError, VkHeadlessConfig, VkHeadlessContext};

#[test]
fn pure_validators_reject_invalid_format_topology_layout_and_policy_resolution() {
    assert_eq!(
        Maxwell3dTopology::from_maxwell_raw(0x4),
        Ok(Maxwell3dTopology::TriangleList)
    );
    assert_eq!(
        Maxwell3dTopology::from_maxwell_raw(0x99),
        Err(VkBackendError::UnsupportedPacket(
            "unsupported_maxwell_topology"
        ))
    );

    let ends_at = |stride: u32, offset: u32| {
        Maxwell3dVertexLayout::single_stream(
            stride,
            vec![Maxwell3dVertexAttribute {
                location: 0,
                binding: 0,
                format: Maxwell3dVertexFormat::Float4,
                offset,
            }],
        )
    };
    // Vertices that overlap are the guest's choice; an offset that cannot be added is not.
    assert_eq!(ends_at(8, 0).validate(), Ok(()));
    assert_eq!(ends_at(0, 0).validate(), Ok(()));
    assert_eq!(
        ends_at(8, u32::MAX).validate(),
        Err(VkBackendError::RecorderStateViolation(
            "vertex_attr_offset_overflow"
        ))
    );

    let exact = PolicySet::resolve(&[], None).effective;
    assert_eq!(
        AsyncPipelineCompileMode::from_policy_set(&exact),
        AsyncPipelineCompileMode::Off
    );
    let async_gfx = PolicySet::resolve(&[], Some("async_pipeline_compile=graphics")).effective;
    assert_eq!(
        AsyncPipelineCompileMode::from_policy_set(&async_gfx),
        AsyncPipelineCompileMode::Graphics
    );
}

#[test]
fn b1_b2_b3_guest_vuid_bounds_validators() {
    // [B1] Indexed vertex bounds: negative effective index, OOB index, and vb < stride.
    let layout = pos_only_layout(); // stride = 16
    let u16_bytes =
        |vals: &[u16]| -> Vec<u8> { vals.iter().flat_map(|v| v.to_le_bytes()).collect() };
    let u32_bytes =
        |vals: &[u32]| -> Vec<u8> { vals.iter().flat_map(|v| v.to_le_bytes()).collect() };
    // Valid U16 with negative vertex_offset keeping effective indices in [0..=2].
    let vb48 = vec![0u8; 48];
    let short_vb = vec![0u8; 8];
    let chk = |vb: &[u8], idx: &[u8], ty, cnt, off| {
        validate_indexed_vertex_bounds(&layout, &[(0, vb)], idx, ty, 0, cnt, off, 0, 1)
    };
    assert_eq!(
        chk(
            &vb48,
            &u16_bytes(&[1, 2, 3]),
            Maxwell3dIndexType::U16,
            3,
            -1
        ),
        Ok(true)
    );
    // index + vertex_offset < 0 (U16 and U32).
    for (idx, ty, off) in [
        (u16_bytes(&[0, 1, 2]), Maxwell3dIndexType::U16, -1),
        (u32_bytes(&[1, 2, 3]), Maxwell3dIndexType::U32, -2),
        (u16_bytes(&[0, 1, 3]), Maxwell3dIndexType::U16, 0),
        (u32_bytes(&[0, 1, 3]), Maxwell3dIndexType::U32, 0),
    ] {
        assert_eq!(chk(&vb48, &idx, ty, 3, off), Ok(false));
    }
    // vertex_data.len() < stride (8 < 16) -> Ok(false) (OOB tolerated via robustBufferAccess).
    assert_eq!(
        chk(&short_vb, &u16_bytes(&[0]), Maxwell3dIndexType::U16, 1, 0),
        Ok(false)
    );

    // [B2] Viewport depth bounds (VUID 01234/01235) and scissor i32::MAX sum bounds (VUID 00596/00597).
    let limits = test_device_limits();
    for (min_d, max_d) in [(-0.1, 1.0), (1.1, 1.0), (0.0, -0.1), (0.0, 1.1)] {
        let vp = Maxwell3dViewport {
            x: 0.0,
            y: 0.0,
            width: 16.0,
            height: 16.0,
            min_depth: min_d,
            max_depth: max_d,
        };
        assert_eq!(
            vp.to_vk_against(&limits).err(),
            Some(VkBackendError::RecorderStateViolation("invalid_viewport"))
        );
    }
    assert!(
        Maxwell3dScissor {
            x: i32::MAX - 10,
            y: 0,
            width: 10,
            height: 16,
        }
        .to_vk()
        .is_ok()
    );
    assert_eq!(
        Maxwell3dScissor {
            x: i32::MAX - 10,
            y: 0,
            width: 11,
            height: 16,
        }
        .to_vk(),
        Err(VkBackendError::RecorderStateViolation("invalid_scissor"))
    );
    assert_eq!(
        Maxwell3dScissor {
            x: 0,
            y: i32::MAX - 10,
            width: 16,
            height: 11,
        }
        .to_vk(),
        Err(VkBackendError::RecorderStateViolation("invalid_scissor"))
    );

    // [B3] cbuf upload range: oversized guest slice clamps to min_bytes; min_bytes > max_uniform_buffer_range fails closed.
    assert_eq!(
        validate_cbuf_upload_range(131_072, 16, 65_536),
        Ok((16, 16))
    );
    assert_eq!(
        validate_cbuf_upload_range(131_072, 65_552, 65_536),
        Err(VkBackendError::RecorderStateViolation(
            "cbuf_exceeds_max_uniform_buffer_range"
        ))
    );
    assert_eq!(
        validate_cbuf_upload_range(8, 16, 65_536),
        Err(VkBackendError::RecorderStateViolation(
            "cbuf_buffer_too_small"
        ))
    );
}

#[test]
fn a_device_that_cannot_bind_a_whole_guest_constant_buffer_is_refused() {
    let mut limits = test_device_limits();
    assert_eq!(limits.require_guest_cbufs(), Ok(()));
    limits.max_uniform_buffer_range -= 1;
    assert!(limits.require_guest_cbufs().is_err());
}

#[test]
fn a_mesh_draw_with_more_workgroups_than_the_device_starts_is_refused() {
    let mut pipe = Maxwell3dVkPipeline {
        pipeline: vk::Pipeline::null(),
        is_mesh: true,
        pipeline_layout: vk::PipelineLayout::null(),
        descriptor_set_layout: vk::DescriptorSetLayout::null(),
        heap_set_layout: vk::DescriptorSetLayout::null(),
        cbuf_bindings: Vec::new(),
        use_dynamic_ubos: false,
        ssbo_bindings: Vec::new(),
        tex2d_bindings: Vec::new(),
        storage_image_bindings: Vec::new(),
        reads_instance_id: false,
        from_cache: false,
    };
    let draw = |vertex_count| DrawKind::Arrays {
        indirect_slot: None,
        vertex_count,
        instance_count: 1,
        first_vertex: 0,
        first_instance: 0,
        instance_id_offset: 0,
    };
    assert_eq!(check_mesh_groups(&pipe, draw(64), 64), Ok(()));
    assert!(check_mesh_groups(&pipe, draw(65), 64).is_err());
    // The count of any other draw is one of vertices.
    pipe.is_mesh = false;
    assert_eq!(check_mesh_groups(&pipe, draw(65), 64), Ok(()));
}

#[test]
fn b2_per_stage_cbuf_merge_and_validation() {
    let vs_cbufs = [CbufBinding {
        binding: 0,
        descriptor_binding: 0,
        max_byte_offset: 12,
    }];
    let fs_cbufs = [CbufBinding {
        binding: 0,
        descriptor_binding: 1024,
        max_byte_offset: 28,
    }];
    let merged = merge_cbuf_bindings(&vs_cbufs, &fs_cbufs).unwrap();
    assert_eq!(merged.len(), 2);
    assert_eq!(merged[0].stage, ShaderStage::Vertex);
    assert_eq!(merged[0].slot, 0);
    assert_eq!(merged[0].descriptor_binding, 0);
    assert_eq!(merged[0].stage_flags, ash::vk::ShaderStageFlags::VERTEX);
    assert_eq!(merged[0].min_bytes, 16);
    assert_eq!(merged[1].stage, ShaderStage::Fragment);
    assert_eq!(merged[1].slot, 0);
    assert_eq!(merged[1].descriptor_binding, 1024);
    assert_eq!(merged[1].stage_flags, ash::vk::ShaderStageFlags::FRAGMENT);
    assert_eq!(merged[1].min_bytes, 32);

    // Collision on descriptor_binding fails closed.
    let colliding_fs = [CbufBinding {
        binding: 0,
        descriptor_binding: 0,
        max_byte_offset: 12,
    }];
    assert_eq!(
        merge_cbuf_bindings(&vs_cbufs, &colliding_fs),
        Err(VkBackendError::RecorderStateViolation(
            "cbuf_descriptor_binding_collision"
        ))
    );

    let a = [1u8; 16];
    let b = [2u8; 16];
    let indexed =
        validate_and_index_cbufs(&[(ShaderStage::Vertex, 0, &a), (ShaderStage::Fragment, 0, &b)])
            .unwrap();
    assert_eq!(indexed.len(), 2);
    assert_eq!(indexed[&(ShaderStage::Vertex.as_u8(), 0)], &a[..]);
    assert_eq!(indexed[&(ShaderStage::Fragment.as_u8(), 0)], &b[..]);

    assert_eq!(
        validate_and_index_cbufs(&[(ShaderStage::Compute, 0, &a)]),
        Err(VkBackendError::RecorderStateViolation(
            "unsupported_cbuf_stage"
        ))
    );
    assert_eq!(
        validate_and_index_cbufs(&[(ShaderStage::Vertex, 0, &a), (ShaderStage::Vertex, 0, &b),]),
        Err(VkBackendError::RecorderStateViolation(
            "duplicate_cbuf_binding"
        ))
    );
}

#[test]
fn b5_injected_device_limits_and_vs_input_compatibility() {
    let mut lim = test_device_limits();
    lim.max_vertex_input_attributes = 2;
    lim.max_vertex_input_bindings = 1;
    lim.max_vertex_input_attribute_offset = 16;
    lim.max_vertex_input_binding_stride = 32;
    lim.max_framebuffer_width = 100;
    lim.max_framebuffer_height = 80;
    lim.max_image_dimension_2d = 90;
    lim.max_viewport_dimensions = [64, 48];
    lim.viewport_bounds_range = [-128.0, 127.0];

    // Vertex layout at exact max limits -> Ok.
    let ok_layout = pos_color_layout(); // 2 attrs, locations 0 & 1 (<2), offsets 0 & 16 (<=16), stride 32 (<=32)
    assert_eq!(ok_layout.validate_against(&lim), Ok(()));

    // Attr count = max + 1 (3 > 2) -> Err.
    let mut too_many_attrs = lim;
    too_many_attrs.max_vertex_input_attributes = 1;
    assert_eq!(
        ok_layout.validate_against(&too_many_attrs),
        Err(VkBackendError::RecorderStateViolation(
            "vertex_attr_count_exceeds_limit"
        ))
    );

    // Location == max (location 2 >= 2) -> Err.
    let bad_loc = Maxwell3dVertexLayout::single_stream(
        16,
        vec![Maxwell3dVertexAttribute {
            location: 2,
            binding: 0,
            format: Maxwell3dVertexFormat::Float4,
            offset: 0,
        }],
    );
    assert_eq!(
        bad_loc.validate_against(&lim),
        Err(VkBackendError::RecorderStateViolation(
            "vertex_attr_location_exceeds_limit"
        ))
    );

    // Offset == max + 1 (17 > 16) -> Err.
    let mut lim_big_stride = lim;
    lim_big_stride.max_vertex_input_binding_stride = 64;
    let bad_off = Maxwell3dVertexLayout::single_stream(
        40,
        vec![Maxwell3dVertexAttribute {
            location: 0,
            binding: 0,
            format: Maxwell3dVertexFormat::Float4,
            offset: 17,
        }],
    );
    assert_eq!(
        bad_off.validate_against(&lim_big_stride),
        Err(VkBackendError::RecorderStateViolation(
            "vertex_attr_offset_exceeds_limit"
        ))
    );

    // Stride == max + 1 (33 > 32) -> Err.
    let bad_stride = Maxwell3dVertexLayout::single_stream(
        33,
        vec![Maxwell3dVertexAttribute {
            location: 0,
            binding: 0,
            format: Maxwell3dVertexFormat::Float4,
            offset: 0,
        }],
    );
    assert_eq!(
        bad_stride.validate_against(&lim),
        Err(VkBackendError::RecorderStateViolation(
            "vertex_stride_exceeds_limit"
        ))
    );

    // max_vertex_input_bindings == 0: empty attrs ok, non-empty attrs err.
    let mut zero_bind = lim;
    zero_bind.max_vertex_input_bindings = 0;
    let empty_layout = Maxwell3dVertexLayout::default();
    assert_eq!(empty_layout.validate_against(&zero_bind), Ok(()));
    assert_eq!(
        pos_only_layout().validate_against(&zero_bind),
        Err(VkBackendError::RecorderStateViolation(
            "vertex_binding_count_exceeds_limit"
        ))
    );

    // VS input compatibility.
    assert_eq!(
        validate_vs_inputs_against_layout(
            &[AttrId::Position(0), AttrId::Generic(0, 0)],
            &pos_only_layout()
        ),
        Ok(())
    );
    assert_eq!(
        validate_vs_inputs_against_layout(&[AttrId::Generic(1, 0)], &pos_only_layout()),
        Err(VkBackendError::RecorderStateViolation(
            "vs_input_missing_from_vertex_layout"
        ))
    );
}

#[test]
fn b5_injected_target_and_viewport_limits() {
    let mut lim = test_device_limits();
    lim.max_framebuffer_width = 100;
    lim.max_framebuffer_height = 80;
    lim.max_image_dimension_2d = 90;
    lim.max_viewport_dimensions = [64, 48];
    lim.viewport_bounds_range = [-128.0, 127.0];

    // Target dimensions: min(fb_w=100, img2d=90)=90, min(fb_h=80, img2d=90)=80.
    assert_eq!(lim.validate_target_dimensions(90, 80), Ok(()));
    assert_eq!(
        lim.validate_target_dimensions(0, 80),
        Err(VkBackendError::InvalidSwapchainExtent {
            width: 0,
            height: 80
        })
    );
    assert_eq!(
        lim.validate_target_dimensions(90, 0),
        Err(VkBackendError::InvalidSwapchainExtent {
            width: 90,
            height: 0
        })
    );
    assert_eq!(
        lim.validate_target_dimensions(91, 80),
        Err(VkBackendError::InvalidSwapchainExtent {
            width: 91,
            height: 80
        })
    );
    assert_eq!(
        lim.validate_target_dimensions(90, 81),
        Err(VkBackendError::InvalidSwapchainExtent {
            width: 90,
            height: 81
        })
    );

    // Viewport dims and bounds: exact boundaries accepted, +1 / -1 / f32::MAX / NaN rejected.
    let vp_ok = Maxwell3dViewport {
        x: -128.0,
        y: -128.0,
        width: 64.0,
        height: 48.0,
        min_depth: 0.0,
        max_depth: 1.0,
    };
    assert!(vp_ok.to_vk_against(&lim).is_ok());
    let vp_right_edge = Maxwell3dViewport {
        x: 63.0,
        y: 79.0,
        width: 64.0,
        height: 48.0,
        min_depth: 0.0,
        max_depth: 1.0,
    };
    assert!(vp_right_edge.to_vk_against(&lim).is_ok());
    // Negative-height Y-flipped viewports at exact bounds: y = max_b, y + h = min_b.
    let vp_neg_top = Maxwell3dViewport {
        x: -128.0,
        y: 127.0,
        width: 64.0,
        height: -48.0,
        min_depth: 0.0,
        max_depth: 1.0,
    };
    assert!(vp_neg_top.to_vk_against(&lim).is_ok());
    let vp_neg_bottom = Maxwell3dViewport {
        x: -128.0,
        y: -80.0,
        width: 64.0,
        height: -48.0,
        min_depth: 0.0,
        max_depth: 1.0,
    };
    assert!(vp_neg_bottom.to_vk_against(&lim).is_ok());
    // Oversized width/height clamp to max_viewport_dimensions ([D3]).
    let clamped_w = Maxwell3dViewport {
        width: 65.0,
        ..vp_ok
    }
    .to_vk_against(&lim)
    .unwrap();
    assert_eq!(clamped_w.width, 64.0);
    let clamped_h = Maxwell3dViewport {
        height: 49.0,
        ..vp_ok
    }
    .to_vk_against(&lim)
    .unwrap();
    assert_eq!(clamped_h.height, 48.0);
    let clamped_neg_h = Maxwell3dViewport {
        height: -49.0,
        ..vp_neg_top
    }
    .to_vk_against(&lim)
    .unwrap();
    assert_eq!(clamped_neg_h.height, -48.0);

    for bad_vp in [
        Maxwell3dViewport {
            width: 0.0,
            ..vp_ok
        },
        Maxwell3dViewport {
            height: 0.0,
            ..vp_ok
        },
        Maxwell3dViewport {
            height: f32::NAN,
            ..vp_ok
        },
        Maxwell3dViewport { x: -129.0, ..vp_ok },
        Maxwell3dViewport { y: -129.0, ..vp_ok },
        Maxwell3dViewport {
            y: 128.0,
            ..vp_neg_top
        },
        Maxwell3dViewport {
            y: -81.0,
            ..vp_neg_bottom
        },
        Maxwell3dViewport {
            x: 64.0,
            ..vp_right_edge
        },
        Maxwell3dViewport {
            y: 80.0,
            ..vp_right_edge
        },
        Maxwell3dViewport {
            x: f32::MAX,
            ..vp_ok
        },
        Maxwell3dViewport {
            x: f32::NAN,
            ..vp_ok
        },
    ] {
        assert_eq!(
            bad_vp.to_vk_against(&lim).err(),
            Some(VkBackendError::RecorderStateViolation("invalid_viewport"))
        );
    }
}

#[test]
fn vertex_format_table_and_multi_stream_layout_validation() {
    use Maxwell3dVertexFormat as V;
    let expected: [(V, u32, vk::Format); 16] = [
        (V::Float1, 4, vk::Format::R32_SFLOAT),
        (V::Float2, 8, vk::Format::R32G32_SFLOAT),
        (V::Float3, 12, vk::Format::R32G32B32_SFLOAT),
        (V::Float4, 16, vk::Format::R32G32B32A32_SFLOAT),
        (V::Half2, 4, vk::Format::R16G16_SFLOAT),
        (V::Half4, 8, vk::Format::R16G16B16A16_SFLOAT),
        (V::Unorm8x1, 1, vk::Format::R8_UNORM),
        (V::Unorm8x2, 2, vk::Format::R8G8_UNORM),
        (V::Unorm8x4, 4, vk::Format::R8G8B8A8_UNORM),
        (V::Bgra8Unorm, 4, vk::Format::B8G8R8A8_UNORM),
        (V::Unorm16x1, 2, vk::Format::R16_UNORM),
        (V::Unorm16x2, 4, vk::Format::R16G16_UNORM),
        (V::Unorm16x4, 8, vk::Format::R16G16B16A16_UNORM),
        (V::Snorm8x4, 4, vk::Format::R8G8B8A8_SNORM),
        (V::Snorm16x2, 4, vk::Format::R16G16_SNORM),
        (V::Snorm16x4, 8, vk::Format::R16G16B16A16_SNORM),
    ];
    for (fmt, sz, vk_fmt) in expected {
        assert_eq!(fmt.byte_size(), sz, "{fmt:?}");
        assert_eq!(fmt.to_vk(), vk_fmt, "{fmt:?}");
    }

    // single_stream(0, []) produces empty streams; single_stream(16, []) keeps binding 0.
    assert_eq!(
        Maxwell3dVertexLayout::single_stream(0, Vec::new()),
        Maxwell3dVertexLayout::default()
    );
    assert_eq!(
        Maxwell3dVertexLayout::single_stream(16, Vec::new()).streams,
        vec![Maxwell3dVertexStreamLayout::vertex(0, 16)]
    );

    // Duplicate stream binding fails closed.
    let dup_stream = Maxwell3dVertexLayout {
        streams: vec![
            Maxwell3dVertexStreamLayout::vertex(0, 8),
            Maxwell3dVertexStreamLayout::vertex(0, 8),
        ],
        attributes: Vec::new(),
    };
    assert_eq!(
        dup_stream.validate(),
        Err(VkBackendError::RecorderStateViolation(
            "duplicate_vertex_stream_binding"
        ))
    );

    // Attribute referencing missing stream fails closed.
    let missing_stream = Maxwell3dVertexLayout {
        streams: vec![Maxwell3dVertexStreamLayout::vertex(0, 8)],
        attributes: vec![Maxwell3dVertexAttribute {
            location: 0,
            binding: 1,
            format: V::Half2,
            offset: 0,
        }],
    };
    assert_eq!(
        missing_stream.validate(),
        Err(VkBackendError::RecorderStateViolation(
            "vertex_attr_missing_stream"
        ))
    );

    // Zero-stride stream (constant/repeating vertex attribute) is valid in Tegra Maxwell & Vulkan 1.3.
    let zero_stride = Maxwell3dVertexLayout::single_stream(
        0,
        vec![Maxwell3dVertexAttribute {
            location: 0,
            binding: 0,
            format: V::Half2,
            offset: 0,
        }],
    );
    assert_eq!(zero_stride.validate(), Ok(()));
    assert_eq!(
        validate_vertex_bounds(&zero_stride, &[(0, &[0u8; 4][..])], 0, 12, 0, 1),
        Ok(true)
    );
    assert_eq!(
        validate_vertex_bounds(&zero_stride, &[(0, &[0u8; 3][..])], 0, 12, 0, 1),
        Ok(false)
    );

    // Binding index >= max_vertex_input_bindings fails closed.
    let mut lim = test_device_limits();
    lim.max_vertex_input_bindings = 2;
    let oob_binding = Maxwell3dVertexLayout {
        streams: vec![Maxwell3dVertexStreamLayout::vertex(2, 4)],
        attributes: vec![Maxwell3dVertexAttribute {
            location: 0,
            binding: 2,
            format: V::Half2,
            offset: 0,
        }],
    };
    assert_eq!(
        oob_binding.validate_against(&lim),
        Err(VkBackendError::RecorderStateViolation(
            "vertex_binding_count_exceeds_limit"
        ))
    );

    // Exact 1-vertex VB (vb_len == stride == 16) is valid for index 0.
    let pos_layout = pos_only_layout();
    assert_eq!(
        validate_indexed_vertex_bounds(
            &pos_layout,
            &[(0, &[0u8; 16])],
            &0u16.to_le_bytes(),
            Maxwell3dIndexType::U16,
            0,
            1,
            0,
            0,
            1,
        ),
        Ok(true)
    );
}

#[test]
fn unit_w14_vertex_input_rate_and_instance_stream_bounds() {
    use super::super::vertex::{Maxwell3dVertexInputRate, validate_vertex_bounds};
    assert_eq!(
        Maxwell3dVertexInputRate::Vertex.to_vk(),
        vk::VertexInputRate::VERTEX
    );
    assert_eq!(
        Maxwell3dVertexInputRate::Instance.to_vk(),
        vk::VertexInputRate::INSTANCE
    );

    let mixed_layout = Maxwell3dVertexLayout {
        streams: vec![
            Maxwell3dVertexStreamLayout::vertex(0, 16),
            Maxwell3dVertexStreamLayout::instance(1, 4),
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
    let vb_3verts = [0u8; 48];
    let vb_2insts = [0u8; 8];
    // 3 vertices + 2 instances (first_instance=0, instance_count=2) fits exactly.
    assert_eq!(
        validate_vertex_bounds(
            &mixed_layout,
            &[(0, &vb_3verts), (1, &vb_2insts)],
            0,
            3,
            0,
            2,
        ),
        Ok(true)
    );
    // first_instance=1, instance_count=2 requires 3 instances (12B > 8B) -> OOB (Ok(false)).
    assert_eq!(
        validate_vertex_bounds(
            &mixed_layout,
            &[(0, &vb_3verts), (1, &vb_2insts)],
            0,
            3,
            1,
            2,
        ),
        Ok(false)
    );
    // Indexed draw with 3 indices [0,1,2] and 2 instances fits (instance stream checked against end_i, not indices).
    let idx: Vec<u8> = [0u16, 1, 2].iter().flat_map(|v| v.to_le_bytes()).collect();
    assert_eq!(
        validate_indexed_vertex_bounds(
            &mixed_layout,
            &[(0, &vb_3verts), (1, &vb_2insts)],
            &idx,
            Maxwell3dIndexType::U16,
            0,
            3,
            0,
            0,
            2,
        ),
        Ok(true)
    );
    assert_eq!(
        validate_indexed_vertex_bounds(
            &mixed_layout,
            &[(0, &vb_3verts), (1, &vb_2insts)],
            &idx,
            Maxwell3dIndexType::U16,
            0,
            3,
            0,
            1,
            2,
        ),
        Ok(false)
    );
    // Instance-only layout in indexed draw succeeds when instance range fits.
    let inst_only = Maxwell3dVertexLayout {
        streams: vec![Maxwell3dVertexStreamLayout::instance(0, 4)],
        attributes: vec![Maxwell3dVertexAttribute {
            location: 0,
            binding: 0,
            format: Maxwell3dVertexFormat::Unorm8x4,
            offset: 0,
        }],
    };
    assert_eq!(
        validate_indexed_vertex_bounds(
            &inst_only,
            &[(0, &vb_2insts)],
            &idx,
            Maxwell3dIndexType::U16,
            0,
            3,
            0,
            0,
            2,
        ),
        Ok(true)
    );
}

#[test]
fn validate_fixed_point_size_checks_range_and_large_points_feature() {
    let mut limits = test_device_limits();
    limits.large_points = true;
    assert!(validate_fixed_point_size(None, &limits).is_ok());
    assert!(validate_fixed_point_size(Some(1.0_f32.to_bits()), &limits).is_ok());
    assert!(validate_fixed_point_size(Some(8.0_f32.to_bits()), &limits).is_ok());
    for bad in [0.0_f32, -1.0, f32::NAN, f32::INFINITY] {
        assert_eq!(
            validate_fixed_point_size(Some(bad.to_bits()), &limits),
            Err(VkBackendError::RecorderStateViolation("invalid_point_size"))
        );
    }
    limits.large_points = false;
    assert!(validate_fixed_point_size(Some(1.0_f32.to_bits()), &limits).is_ok());
    for non_unit in [0.5_f32, 3.0_f32] {
        assert_eq!(
            validate_fixed_point_size(Some(non_unit.to_bits()), &limits),
            Err(VkBackendError::UnsupportedDeviceFeature(
                "maxwell3d_large_points_unsupported"
            ))
        );
    }
    // compute_pipeline_key must propagate fixed_point_size_bits into vs_cache_key.
    limits.large_points = true;
    let vs = vs_passthrough_pos();
    let fs = fs_solid_color(1.0, 0.0, 0.0, 1.0);
    let layout = pos_only_layout();
    let cfg = viberden_shader::TranslateConfig::default();
    let k_none = compute_pipeline_key(
        &vs,
        &fs,
        &[Some(MaxwellRtFormat::A8B8G8R8Unorm)],
        MaxwellDepthFormat::D32SfloatS8Uint,
        Maxwell3dTopology::PointList,
        &layout,
        DepthState::default(),
        StencilState::default(),
        &[BlendState::default()],
        &RasterizerState::default(),
        &limits,
        &cfg,
    )
    .unwrap();
    let k_ps3 = compute_pipeline_key(
        &vs,
        &fs,
        &[Some(MaxwellRtFormat::A8B8G8R8Unorm)],
        MaxwellDepthFormat::D32SfloatS8Uint,
        Maxwell3dTopology::PointList,
        &layout,
        DepthState::default(),
        StencilState::default(),
        &[BlendState::default()],
        &RasterizerState {
            fixed_point_size_bits: Some(3.0_f32.to_bits()),
            ..RasterizerState::default()
        },
        &limits,
        &cfg,
    )
    .unwrap();
    assert_ne!(k_none.vs_cache_key, k_ps3.vs_cache_key);
    let k_at = compute_pipeline_key(
        &vs,
        &fs,
        &[Some(MaxwellRtFormat::A8B8G8R8Unorm)],
        MaxwellDepthFormat::D32SfloatS8Uint,
        Maxwell3dTopology::PointList,
        &layout,
        DepthState::default(),
        StencilState::default(),
        &[BlendState::default()],
        &RasterizerState {
            alpha_test: Some(viberden_shader::AlphaTestConfig {
                func: viberden_shader::AlphaTestFunc::Greater,
                ref_bits: 0.5_f32.to_bits(),
            }),
            ..RasterizerState::default()
        },
        &limits,
        &cfg,
    )
    .unwrap();
    assert_ne!(k_none.fs_cache_key, k_at.fs_cache_key);

    // VkHeadlessContext with large_points disabled reports large_points_enabled() == false.
    let ctx_no_lp = VkHeadlessContext::new_with_large_points(
        &VkHeadlessConfig {
            require_validation: true,
            extra_instance_extensions: Vec::new(),
            extra_device_extensions: Vec::new(),
            device_name_filter: None,
        },
        false,
    )
    .unwrap();
    assert!(!ctx_no_lp.large_points_enabled());
    let report = ctx_no_lp.finish().unwrap();
    assert_eq!(report.error_count, 0);
    assert_eq!(report.warning_count, 0);

    // validate_depth_bounds + VkHeadlessContext::new_with_depth_bounds
    let mut db_limits = test_device_limits();
    assert!(validate_depth_bounds(DepthState::default(), &db_limits).is_ok());
    let valid_db = DepthState {
        bounds_test_enable: true,
        min_depth_bounds_bits: 0.25_f32.to_bits(),
        max_depth_bounds_bits: 0.75_f32.to_bits(),
        ..DepthState::default()
    };
    assert!(validate_depth_bounds(valid_db, &db_limits).is_ok());
    for (lo, hi) in [
        (-0.1_f32, 0.5),
        (0.0, 1.1),
        (f32::NAN, 0.5),
        (0.5, f32::INFINITY),
    ] {
        let bad = DepthState {
            bounds_test_enable: true,
            min_depth_bounds_bits: lo.to_bits(),
            max_depth_bounds_bits: hi.to_bits(),
            ..DepthState::default()
        };
        assert_eq!(
            validate_depth_bounds(bad, &db_limits),
            Err(VkBackendError::RecorderStateViolation(
                "invalid_depth_bounds"
            ))
        );
    }
    db_limits.depth_bounds = false;
    assert_eq!(
        validate_depth_bounds(valid_db, &db_limits),
        Err(VkBackendError::UnsupportedDeviceFeature(
            "maxwell3d_depth_bounds_unsupported"
        ))
    );
    let ctx_no_db = VkHeadlessContext::new_with_depth_bounds(
        &VkHeadlessConfig {
            require_validation: true,
            extra_instance_extensions: Vec::new(),
            extra_device_extensions: Vec::new(),
            device_name_filter: None,
        },
        false,
    )
    .unwrap();
    assert!(!ctx_no_db.depth_bounds_enabled());
    let db_report = ctx_no_db.finish().unwrap();
    assert_eq!(db_report.error_count, 0);
    assert_eq!(db_report.warning_count, 0);
}

#[test]
fn w22c_device_limits_texture_caps() {
    let vk_lim = vk::PhysicalDeviceLimits {
        max_sampler_anisotropy: 16.0,
        max_sampler_lod_bias: 15.0,
        min_texel_gather_offset: -32,
        max_texel_gather_offset: 31,
        ..vk::PhysicalDeviceLimits::default()
    };
    let mut lim = Maxwell3dDeviceLimits::from_vk_limits(
        &vk_lim,
        true,
        true,
        true,
        DepthFormatSupport {
            d24_unorm_s8: true,
            d32_sfloat_s8: true,
        },
        0,
    );
    assert!(!lim.texture_compression_bc());
    assert!(!lim.sampler_anisotropy());
    assert!(!lim.image_cube_array());
    assert!(!lim.shader_image_gather_extended());
    assert!(!lim.sampler_mirror_clamp_to_edge);
    assert_eq!(lim.max_sampler_anisotropy.to_bits(), 16.0_f32.to_bits());
    assert_eq!(lim.max_sampler_lod_bias.to_bits(), 15.0_f32.to_bits());
    assert_eq!(lim.min_texel_gather_offset, -32);
    assert_eq!(lim.max_texel_gather_offset, 31);

    lim.extra_features |= Maxwell3dDeviceLimits::FEAT_TEXTURE_COMPRESSION_BC
        | Maxwell3dDeviceLimits::FEAT_SAMPLER_ANISOTROPY
        | Maxwell3dDeviceLimits::FEAT_IMAGE_CUBE_ARRAY
        | Maxwell3dDeviceLimits::FEAT_SHADER_IMAGE_GATHER_EXTENDED;
    assert!(lim.texture_compression_bc());
    assert!(lim.sampler_anisotropy());
    assert!(lim.image_cube_array());
    assert!(lim.shader_image_gather_extended());
    let caps = lim.to_shader_device_caps();
    assert!(caps.supports_image_cube_array);
    assert!(caps.supports_image_gather_extended);
    assert_eq!(caps.supports_shader_clip_distance, lim.shader_clip_distance);
    assert!(!caps.supports_shader_clip_distance);
    assert!(!caps.supports_geometry_shader);
    assert!(!caps.supports_multi_viewport);
    lim.shader_clip_distance = true;
    assert!(lim.to_shader_device_caps().supports_shader_clip_distance);
}

#[test]
fn w22b_device_limits_ssbo_caps_merge_and_pipeline_key() {
    use super::super::limits::DepthFormatSupport;
    use super::super::pipeline::merge_ssbo_bindings;
    use viberden_shader::SsboBinding;

    let mut vk_lim = vk::PhysicalDeviceLimits::default();
    for (raw, expected) in [(4u64, 16u32), (16, 16), (64, 64), (256, 256), (512, 256)] {
        vk_lim.min_storage_buffer_offset_alignment = raw;
        let mut lim = Maxwell3dDeviceLimits::from_vk_limits(
            &vk_lim,
            true,
            true,
            true,
            DepthFormatSupport {
                d24_unorm_s8: true,
                d32_sfloat_s8: true,
            },
            Maxwell3dDeviceLimits::FEAT_ALL_EXTRA,
        );
        lim.shader_buffer_f32_atomic_add = true;
        lim.shader_buffer_i64_atomics = true;
        assert_eq!(lim.effective_ssbo_offset_align(), expected);
        let caps = lim.to_shader_device_caps();
        assert_eq!(caps.min_storage_buffer_offset_align, expected);
        assert!(caps.supports_robust_buffer_access2);
        assert!(caps.supports_buffer_f32_atomic_add);
        assert!(caps.supports_buffer_i64_atomics);
    }

    // merge_ssbo_bindings validates deterministic binding plan for VS and FS.
    let vs_s = SsboBinding {
        binding: viberden_shader::ssbo_descriptor_binding(ShaderStage::Vertex, 0),
        cbuf_binding: 0,
        cbuf_byte_offset: 0,
        writable: false,
        min_byte_range: 16,
        write_extent: viberden_shader::SsboWriteExtent::default(),
        array: None,
        size_follows: false,
    };
    let fs_s = SsboBinding {
        binding: viberden_shader::ssbo_descriptor_binding(ShaderStage::Fragment, 0),
        cbuf_binding: 0,
        cbuf_byte_offset: 16,
        writable: true,
        min_byte_range: 8,
        write_extent: viberden_shader::SsboWriteExtent::default(),
        array: None,
        size_follows: false,
    };
    let merged = merge_ssbo_bindings(&[
        (ShaderStage::Vertex, &[vs_s]),
        (ShaderStage::Fragment, &[fs_s]),
    ])
    .unwrap();
    assert_eq!(merged.len(), 2);
    assert_eq!(merged[0].stage, ShaderStage::Vertex);
    assert!(!merged[0].writable);
    assert_eq!(merged[1].stage, ShaderStage::Fragment);
    assert!(merged[1].writable);
    let bad_s = SsboBinding {
        binding: fs_s.binding + 1,
        ..fs_s
    };
    assert!(merge_ssbo_bindings(&[(ShaderStage::Fragment, &[bad_s])]).is_err());
}

#[test]
fn w22b_ssbo_feature_gates_upload_validation_and_barrier_masks() {
    use super::super::descriptors::{
        SsboBindingSpec, ssbo_write_memory_barrier, validate_ssbo_feature_gates,
        validate_ssbo_upload_slice,
    };
    use super::super::limits::DepthFormatSupport;
    use crate::VkBackendError as E;
    use viberden_shader::MAX_SSBO_BIND_RANGE;
    let base_limits = Maxwell3dDeviceLimits::from_vk_limits(
        &vk::PhysicalDeviceLimits::default(),
        true,
        true,
        true,
        DepthFormatSupport {
            d24_unorm_s8: true,
            d32_sfloat_s8: true,
        },
        Maxwell3dDeviceLimits::FEAT_ALL_EXTRA,
    );
    let frag_rw = SsboBindingSpec {
        stage: ShaderStage::Fragment,
        slot: 0,
        descriptor_binding: viberden_shader::ssbo_descriptor_binding(ShaderStage::Fragment, 0),
        writable: true,
        min_bytes: 16,
    };
    let vert_rw = SsboBindingSpec {
        stage: ShaderStage::Vertex,
        slot: 0,
        descriptor_binding: viberden_shader::ssbo_descriptor_binding(ShaderStage::Vertex, 0),
        writable: true,
        min_bytes: 16,
    };
    let frag_readonly = SsboBindingSpec {
        writable: false,
        ..frag_rw
    };
    assert!(validate_ssbo_feature_gates(&[], &base_limits).is_ok());
    assert!(validate_ssbo_feature_gates(&[frag_rw, vert_rw], &base_limits).is_ok());

    let mut no_r2 = base_limits;
    no_r2.robust_buffer_access2 = false;
    assert!(matches!(
        validate_ssbo_feature_gates(&[frag_readonly], &no_r2),
        Err(E::MissingBaselineFeature(msg)) if msg.contains("robustBufferAccess2")
    ));

    let mut no_frag_atom = base_limits;
    no_frag_atom.fragment_stores_and_atomics = false;
    assert!(validate_ssbo_feature_gates(&[frag_readonly], &no_frag_atom).is_ok());
    assert!(matches!(
        validate_ssbo_feature_gates(&[frag_rw], &no_frag_atom),
        Err(E::MissingBaselineFeature(msg)) if msg.contains("fragmentStoresAndAtomics")
    ));

    let mut no_vert_atom = base_limits;
    no_vert_atom.vertex_pipeline_stores_and_atomics = false;
    assert!(validate_ssbo_feature_gates(&[frag_rw], &no_vert_atom).is_ok());
    assert!(matches!(
        validate_ssbo_feature_gates(&[vert_rw], &no_vert_atom),
        Err(E::MissingBaselineFeature(msg)) if msg.contains("vertexPipelineStoresAndAtomics")
    ));

    // validate_ssbo_upload_slice error and happy paths.
    let valid_bytes = [0xAAu8; 16];
    let empty_bytes: [u8; 0] = [];
    assert!(matches!(
        validate_ssbo_upload_slice(&[], ShaderStage::Fragment, frag_rw.descriptor_binding),
        Err(E::RecorderStateViolation("missing_ssbo_binding"))
    ));
    assert!(matches!(
        validate_ssbo_upload_slice(
            &[(
                ShaderStage::Vertex,
                frag_rw.descriptor_binding,
                &valid_bytes
            )],
            ShaderStage::Fragment,
            frag_rw.descriptor_binding
        ),
        Err(E::RecorderStateViolation("missing_ssbo_binding"))
    ));
    assert!(matches!(
        validate_ssbo_upload_slice(
            &[(
                ShaderStage::Fragment,
                frag_rw.descriptor_binding,
                &empty_bytes
            )],
            ShaderStage::Fragment,
            frag_rw.descriptor_binding
        ),
        Err(E::RecorderStateViolation("ssbo_buffer_range_invalid"))
    ));
    let max_bytes = vec![0u8; usize::try_from(MAX_SSBO_BIND_RANGE).unwrap()];
    assert_eq!(
        validate_ssbo_upload_slice(
            &[(
                ShaderStage::Fragment,
                frag_rw.descriptor_binding,
                &max_bytes
            )],
            ShaderStage::Fragment,
            frag_rw.descriptor_binding
        )
        .unwrap()
        .1,
        MAX_SSBO_BIND_RANGE
    );
    let over_max = vec![0u8; usize::try_from(MAX_SSBO_BIND_RANGE).unwrap() + 1];
    assert!(matches!(
        validate_ssbo_upload_slice(
            &[(ShaderStage::Fragment, frag_rw.descriptor_binding, &over_max)],
            ShaderStage::Fragment,
            frag_rw.descriptor_binding
        ),
        Err(E::RecorderStateViolation("ssbo_buffer_range_invalid"))
    ));
    assert_eq!(
        validate_ssbo_upload_slice(
            &[(
                ShaderStage::Fragment,
                frag_rw.descriptor_binding,
                &valid_bytes
            )],
            ShaderStage::Fragment,
            frag_rw.descriptor_binding
        )
        .unwrap(),
        (&valid_bytes[..], 16)
    );

    // Verify exact VkMemoryBarrier2 stage and access masks.
    let bar = ssbo_write_memory_barrier();
    assert_eq!(bar.src_stage_mask, vk::PipelineStageFlags2::ALL_GRAPHICS);
    assert_eq!(bar.src_access_mask, vk::AccessFlags2::SHADER_STORAGE_WRITE);
    assert_eq!(
        bar.dst_stage_mask,
        vk::PipelineStageFlags2::ALL_GRAPHICS | vk::PipelineStageFlags2::HOST
    );
    assert_eq!(
        bar.dst_access_mask,
        vk::AccessFlags2::SHADER_STORAGE_READ
            | vk::AccessFlags2::SHADER_STORAGE_WRITE
            | vk::AccessFlags2::HOST_READ
    );
}

#[test]
fn w25a_graphics_storage_image_binding_and_feature_gates() {
    use super::super::descriptors::{
        SsboBindingSpec, validate_ssbo_feature_gates, validate_storage_image_feature_gates,
    };
    use super::super::pipeline::merge_storage_image_bindings;
    use viberden_shader::ir::{
        StorageImageBinding, StorageImageDim, StorageImageFormat, StorageImageHandle,
    };
    use viberden_shader::{ssbo_descriptor_binding, storage_image_descriptor_binding};

    let fs_b = StorageImageBinding {
        binding: storage_image_descriptor_binding(ShaderStage::Fragment, 0),
        handle: StorageImageHandle {
            cbuf_binding: None,
            cbuf_byte_offset: 0,
        },
        dim: StorageImageDim::Dim2D,
        format: StorageImageFormat::R32ui,
        writable: true,
        readable: false,
    };
    let specs = merge_storage_image_bindings(&[(ShaderStage::Fragment, &[fs_b])]).unwrap();
    assert_eq!(specs.len(), 1);
    assert_eq!(specs[0].descriptor_binding, fs_b.binding);

    // Unsupported Buffer1D dim, extended format without feature gate, and binding mismatch all fail closed.
    let mut bad_dim = fs_b;
    bad_dim.dim = StorageImageDim::Buffer1D;
    assert!(merge_storage_image_bindings(&[(ShaderStage::Fragment, &[bad_dim])]).is_err());

    let mut ext_fmt = fs_b;
    ext_fmt.format = StorageImageFormat::R8ui;
    let ext_specs = merge_storage_image_bindings(&[(ShaderStage::Fragment, &[ext_fmt])]).unwrap();
    let mut lim_no_ext = test_device_limits();
    lim_no_ext.storage_image_extended_formats = false;
    assert!(validate_storage_image_feature_gates(&ext_specs, &lim_no_ext).is_err());

    let mut bad_bind = fs_b;
    bad_bind.binding = 999;
    assert!(merge_storage_image_bindings(&[(ShaderStage::Fragment, &[bad_bind])]).is_err());

    // Feature gates with positive + non-matching control cases (kills && -> || mutants).
    let mut lim = test_device_limits();
    assert!(validate_storage_image_feature_gates(&[], &lim).is_ok());
    assert!(validate_storage_image_feature_gates(&specs, &lim).is_ok());
    // Read-only FS typed R32ui passes even when all 4 feature flags are false.
    let fs_ro_typed = StorageImageBinding {
        writable: false,
        readable: true,
        ..fs_b
    };
    let fs_ro_specs =
        merge_storage_image_bindings(&[(ShaderStage::Fragment, &[fs_ro_typed])]).unwrap();
    let lim_all_off = Maxwell3dDeviceLimits {
        fragment_stores_and_atomics: false,
        vertex_pipeline_stores_and_atomics: false,
        storage_image_read_without_format: false,
        storage_image_write_without_format: false,
        storage_image_extended_formats: false,
        ..test_device_limits()
    };
    assert!(validate_storage_image_feature_gates(&fs_ro_specs, &lim_all_off).is_ok());
    // Writable FS typed R32ui fails ONLY on fragment_stores_and_atomics == false.
    lim.fragment_stores_and_atomics = false;
    assert!(validate_storage_image_feature_gates(&specs, &lim).is_err());
    lim = test_device_limits();
    lim.vertex_pipeline_stores_and_atomics = false;
    lim.storage_image_read_without_format = false;
    lim.storage_image_write_without_format = false;
    assert!(validate_storage_image_feature_gates(&specs, &lim).is_ok());

    // Formatless Unknown VS image: read-only vs write-only isolates each gate independently.
    let vs_readonly_unk = StorageImageBinding {
        binding: storage_image_descriptor_binding(ShaderStage::Vertex, 0),
        format: StorageImageFormat::Unknown,
        readable: true,
        writable: false,
        ..fs_b
    };
    let vs_writeonly_unk = StorageImageBinding {
        readable: false,
        writable: true,
        ..vs_readonly_unk
    };
    let vs_readonly_specs =
        merge_storage_image_bindings(&[(ShaderStage::Vertex, &[vs_readonly_unk])]).unwrap();
    let vs_writeonly_specs =
        merge_storage_image_bindings(&[(ShaderStage::Vertex, &[vs_writeonly_unk])]).unwrap();
    lim = test_device_limits();
    lim.vertex_pipeline_stores_and_atomics = false;
    assert!(validate_storage_image_feature_gates(&vs_readonly_specs, &lim).is_ok());
    assert!(validate_storage_image_feature_gates(&vs_writeonly_specs, &lim).is_err());
    lim = test_device_limits();
    lim.storage_image_read_without_format = false;
    assert!(validate_storage_image_feature_gates(&vs_readonly_specs, &lim).is_err());
    assert!(validate_storage_image_feature_gates(&vs_writeonly_specs, &lim).is_ok());
    lim = test_device_limits();
    lim.storage_image_write_without_format = false;
    assert!(validate_storage_image_feature_gates(&vs_readonly_specs, &lim).is_ok());
    assert!(validate_storage_image_feature_gates(&vs_writeonly_specs, &lim).is_err());

    // SSBO vertex/geometry feature gate: RO passes without vertex_pipeline_stores_and_atomics,
    // RW GS SSBO fails without it.
    let gs_readonly_ssbo = SsboBindingSpec {
        stage: ShaderStage::Geometry,
        slot: 0,
        descriptor_binding: ssbo_descriptor_binding(ShaderStage::Geometry, 0),
        writable: false,
        min_bytes: 16,
    };
    let gs_writable_ssbo = SsboBindingSpec {
        writable: true,
        ..gs_readonly_ssbo
    };
    lim = test_device_limits();
    lim.vertex_pipeline_stores_and_atomics = false;
    assert!(validate_ssbo_feature_gates(&[gs_readonly_ssbo], &lim).is_ok());
    assert!(validate_ssbo_feature_gates(&[gs_writable_ssbo], &lim).is_err());
}

#[test]
fn w24a_device_caps_feature_propagation() {
    let mut lim = test_device_limits();
    lim.shader_viewport_index_layer = true;
    lim.storage_image_read_without_format = true;
    lim.storage_image_write_without_format = true;
    lim.shader_clip_distance = true;
    lim.geometry_shader = true;
    lim.tessellation_shader = true;
    lim.multi_viewport = true;
    lim.shader_clip_distance = true;
    let caps = lim.to_shader_device_caps();
    assert!(caps.supports_shader_viewport_index_layer);
    assert!(caps.supports_storage_image_read_without_format);
    assert!(caps.supports_storage_image_write_without_format);
    assert!(caps.supports_geometry_shader);
    assert!(caps.supports_tessellation_shader);
    assert!(caps.supports_multi_viewport);
    assert!(caps.supports_shader_clip_distance);

    lim.shader_viewport_index_layer = false;
    lim.storage_image_read_without_format = false;
    lim.storage_image_write_without_format = false;
    lim.shader_clip_distance = false;
    lim.geometry_shader = false;
    lim.tessellation_shader = false;
    lim.multi_viewport = false;
    lim.shader_clip_distance = false;
    let caps_off = lim.to_shader_device_caps();
    assert!(!caps_off.supports_shader_viewport_index_layer);
    assert!(!caps_off.supports_storage_image_read_without_format);
    assert!(!caps_off.supports_storage_image_write_without_format);
    assert!(!caps_off.supports_geometry_shader);
    assert!(!caps_off.supports_tessellation_shader);
    assert!(!caps_off.supports_multi_viewport);
    assert!(!caps_off.supports_shader_clip_distance);
}

#[test]
fn w24_delta1_b1_subgroup_caps_propagation_and_validation() {
    use super::super::descriptors::validate_spirv_subgroup_caps;

    // 1. Real subgroup_size propagates into ShaderDeviceCaps (Wave64 vs Wave32), and
    //    effective_device_subgroup_size takes max(subgroup_size, max_subgroup_size) (#298 [B2]).
    assert_eq!(
        Maxwell3dDeviceLimits::effective_device_subgroup_size(32, 64),
        64
    );
    assert_eq!(
        Maxwell3dDeviceLimits::effective_device_subgroup_size(64, 32),
        64
    );
    assert_eq!(
        Maxwell3dDeviceLimits::effective_device_subgroup_size(32, 0),
        32
    );
    assert_eq!(
        Maxwell3dDeviceLimits::effective_device_subgroup_size(32, 32),
        32
    );
    let mut lim = test_device_limits();
    assert_eq!(lim.to_shader_device_caps().subgroup_size, 32);
    let raw_lim = Maxwell3dDeviceLimits::from_vk_limits(
        &vk::PhysicalDeviceLimits::default(),
        false,
        false,
        false,
        DepthFormatSupport {
            d24_unorm_s8: false,
            d32_sfloat_s8: true,
        },
        0,
    );
    assert!(raw_lim.subgroup_supported_operations.is_empty());
    assert!(raw_lim.subgroup_supported_stages.is_empty());
    lim.subgroup_size = 64;
    assert_eq!(lim.to_shader_device_caps().subgroup_size, 64);

    // An Adreno 6xx has subgroup operations in compute only.
    assert!(lim.to_shader_device_caps().supports_fragment_subgroups);
    let with_fragment = lim.subgroup_supported_stages;
    lim.subgroup_supported_stages = vk::ShaderStageFlags::COMPUTE;
    assert!(!lim.to_shader_device_caps().supports_fragment_subgroups);
    lim.subgroup_supported_stages = with_fragment;
    lim.subgroup_supported_operations = vk::SubgroupFeatureFlags::VOTE;
    assert!(!lim.to_shader_device_caps().supports_fragment_subgroups);

    let all_ops = vk::SubgroupFeatureFlags::BASIC
        | vk::SubgroupFeatureFlags::VOTE
        | vk::SubgroupFeatureFlags::ARITHMETIC
        | vk::SubgroupFeatureFlags::BALLOT
        | vk::SubgroupFeatureFlags::SHUFFLE
        | vk::SubgroupFeatureFlags::SHUFFLE_RELATIVE
        | vk::SubgroupFeatureFlags::CLUSTERED
        | vk::SubgroupFeatureFlags::QUAD;
    let all_stages = vk::ShaderStageFlags::VERTEX
        | vk::ShaderStageFlags::FRAGMENT
        | vk::ShaderStageFlags::COMPUTE;
    let make_cap_spv = |caps: &[u32]| -> Vec<u32> {
        // Include leading `OpCapability Shader` so instruction word-count stepping (`>> 16`)
        // is exercised before reaching the subgroup capability word(s).
        let mut words = vec![0x0723_0203, 0x0001_0300, 0, 1, 0, (2 << 16) | 0x0011, 1];
        for &cap in caps {
            words.push((2u32 << 16) | 0x0011_u32);
            words.push(cap);
        }
        words
    };

    // 2. Shader without subgroup capabilities passes even with empty ops/stages/size 16.
    let no_sg = make_cap_spv(&[1]); // Shader capability only
    assert!(
        validate_spirv_subgroup_caps(
            &no_sg,
            ShaderStage::Compute,
            16,
            16,
            vk::SubgroupFeatureFlags::empty(),
            vk::ShaderStageFlags::empty(),
        )
        .is_ok()
    );

    // 3. Invalid subgroup_size (< 32 or non-power-of-two) fails closed.
    let sg_basic = make_cap_spv(&[61]);
    assert!(
        validate_spirv_subgroup_caps(&sg_basic, ShaderStage::Compute, 16, 16, all_ops, all_stages)
            .is_err()
    );
    assert!(
        validate_spirv_subgroup_caps(&sg_basic, ShaderStage::Compute, 32, 48, all_ops, all_stages)
            .is_err()
    );
    assert!(
        validate_spirv_subgroup_caps(&sg_basic, ShaderStage::Compute, 32, 64, all_ops, all_stages)
            .is_ok()
    );

    // 4. Missing stage flag fails closed for Vertex, Fragment, Compute, and unsupported stage.
    for (stage, flag) in [
        (ShaderStage::Vertex, vk::ShaderStageFlags::VERTEX),
        (ShaderStage::Fragment, vk::ShaderStageFlags::FRAGMENT),
        (ShaderStage::Compute, vk::ShaderStageFlags::COMPUTE),
    ] {
        assert!(
            validate_spirv_subgroup_caps(&sg_basic, stage, 32, 32, all_ops, all_stages & !flag)
                .is_err()
        );
        assert!(validate_spirv_subgroup_caps(&sg_basic, stage, 32, 32, all_ops, flag).is_ok());
    }
    assert!(
        validate_spirv_subgroup_caps(&sg_basic, ShaderStage::Mesh, 32, 32, all_ops, all_stages)
            .is_err()
    );

    // 5. Missing any required subgroup operation flag fails closed individually.
    for (cap, flag) in [
        (61u32, vk::SubgroupFeatureFlags::BASIC),
        (62, vk::SubgroupFeatureFlags::VOTE),
        (63, vk::SubgroupFeatureFlags::ARITHMETIC),
        (64, vk::SubgroupFeatureFlags::BALLOT),
        (65, vk::SubgroupFeatureFlags::SHUFFLE),
        (66, vk::SubgroupFeatureFlags::SHUFFLE_RELATIVE),
        (67, vk::SubgroupFeatureFlags::CLUSTERED),
        (68, vk::SubgroupFeatureFlags::QUAD),
    ] {
        let spv = make_cap_spv(&[cap]);
        assert!(
            validate_spirv_subgroup_caps(
                &spv,
                ShaderStage::Compute,
                32,
                64,
                all_ops & !flag,
                all_stages,
            )
            .is_err(),
            "cap {cap} must fail without {flag:?}"
        );
        assert!(
            validate_spirv_subgroup_caps(&spv, ShaderStage::Compute, 32, 64, flag, all_stages)
                .is_ok(),
            "cap {cap} must pass with {flag:?}"
        );
    }
}

#[test]
fn w26a1_min_subgroup_size_validation_enforces_ge_32() {
    use super::super::descriptors::validate_spirv_subgroup_caps;

    assert_eq!(
        Maxwell3dDeviceLimits::effective_min_subgroup_size(32, 16),
        16
    );
    assert_eq!(
        Maxwell3dDeviceLimits::effective_min_subgroup_size(32, 0),
        32
    );
    assert_eq!(
        Maxwell3dDeviceLimits::effective_min_subgroup_size(64, 32),
        32
    );

    let all_ops = vk::SubgroupFeatureFlags::BASIC;
    let all_stages = vk::ShaderStageFlags::COMPUTE;
    let sg_basic = vec![
        0x0723_0203,
        0x0001_0300,
        0,
        1,
        0,
        (2 << 16) | 0x0011,
        1,
        (2 << 16) | 0x0011,
        61,
    ];
    // min=16, max=32 must fail closed even though max >= 32 (#300 [D], #301 [D1]).
    assert!(
        validate_spirv_subgroup_caps(&sg_basic, ShaderStage::Compute, 16, 32, all_ops, all_stages)
            .is_err()
    );
    // Non-power-of-two min or min > max fails closed.
    assert!(
        validate_spirv_subgroup_caps(&sg_basic, ShaderStage::Compute, 48, 64, all_ops, all_stages)
            .is_err()
    );
    assert!(
        validate_spirv_subgroup_caps(&sg_basic, ShaderStage::Compute, 64, 32, all_ops, all_stages)
            .is_err()
    );
    assert!(
        validate_spirv_subgroup_caps(&sg_basic, ShaderStage::Compute, 32, 64, all_ops, all_stages)
            .is_ok()
    );
}

#[test]
fn w25a_msaa_sample_count_limits_and_zeta_scale_guards() {
    use crate::Maxwell3dSampleCount;
    use crate::maxwell_3d_sink::classify_zeta_msaa_scale;

    assert_eq!(
        Maxwell3dSampleCount::S1.to_vk(),
        vk::SampleCountFlags::TYPE_1
    );
    assert_eq!(
        Maxwell3dSampleCount::S2.to_vk(),
        vk::SampleCountFlags::TYPE_2
    );
    assert_eq!(
        Maxwell3dSampleCount::S4.to_vk(),
        vk::SampleCountFlags::TYPE_4
    );
    assert_eq!(
        Maxwell3dSampleCount::S8.to_vk(),
        vk::SampleCountFlags::TYPE_8
    );
    assert_eq!(Maxwell3dSampleCount::S1.count(), 1);
    assert_eq!(Maxwell3dSampleCount::S2.count(), 2);
    assert_eq!(Maxwell3dSampleCount::S4.count(), 4);
    assert_eq!(Maxwell3dSampleCount::S8.count(), 8);
    assert!(!Maxwell3dSampleCount::S1.is_multisampled());
    assert!(Maxwell3dSampleCount::S2.is_multisampled());
    assert!(Maxwell3dSampleCount::S4.is_multisampled());
    assert!(Maxwell3dSampleCount::S8.is_multisampled());
    assert_eq!(Maxwell3dSampleCount::S1.scale_factors(), (1, 1));
    assert_eq!(Maxwell3dSampleCount::S2.scale_factors(), (2, 1));
    assert_eq!(Maxwell3dSampleCount::S4.scale_factors(), (2, 2));
    assert_eq!(Maxwell3dSampleCount::S8.scale_factors(), (4, 2));

    let lim = Maxwell3dDeviceLimits {
        framebuffer_color_sample_counts: 0x05,   // 1x | 4x
        framebuffer_depth_sample_counts: 0x05,   // 1x | 4x
        framebuffer_stencil_sample_counts: 0x01, // 1x only
        ..test_device_limits()
    };
    assert!(lim.supports_sample_count(Maxwell3dSampleCount::S1, true));
    assert!(lim.supports_sample_count(Maxwell3dSampleCount::S4, false));
    assert!(!lim.supports_sample_count(Maxwell3dSampleCount::S4, true));
    assert!(!lim.supports_sample_count(Maxwell3dSampleCount::S2, false));
    let lim_no_depth = Maxwell3dDeviceLimits {
        framebuffer_depth_sample_counts: 0x01,
        framebuffer_stencil_sample_counts: 0x05,
        ..lim
    };
    assert!(!lim_no_depth.supports_sample_count(Maxwell3dSampleCount::S4, true));

    assert_eq!(
        classify_zeta_msaa_scale(16, 16, 16, 16),
        Some(Maxwell3dSampleCount::S1)
    );
    assert_eq!(
        classify_zeta_msaa_scale(32, 16, 16, 16),
        Some(Maxwell3dSampleCount::S2)
    );
    assert_eq!(
        classify_zeta_msaa_scale(32, 32, 16, 16),
        Some(Maxwell3dSampleCount::S4)
    );
    assert_eq!(
        classify_zeta_msaa_scale(64, 32, 16, 16),
        Some(Maxwell3dSampleCount::S8)
    );
    assert_eq!(classify_zeta_msaa_scale(24, 16, 16, 16), None);
    assert_eq!(classify_zeta_msaa_scale(16, 32, 16, 16), None);
}

#[test]
fn w26a1_d2_last_geo_stage_and_tess_validation() {
    use super::super::pipeline::{resolve_last_geometry_stage, stage_translate_config};
    use viberden_shader::{GeometryInputTopology, TranslateConfig};

    // 1) Last active pre-rasterization geometry stage selection (#304 [D2]).
    assert_eq!(
        resolve_last_geometry_stage(Maxwell3dTopology::TriangleList, false, false),
        ShaderStage::Vertex
    );
    assert_eq!(
        resolve_last_geometry_stage(Maxwell3dTopology::TriangleList, true, false),
        ShaderStage::TessEval
    );
    assert_eq!(
        resolve_last_geometry_stage(Maxwell3dTopology::TriangleList, false, true),
        ShaderStage::Geometry
    );
    assert_eq!(
        resolve_last_geometry_stage(Maxwell3dTopology::TriangleList, true, true),
        ShaderStage::Geometry
    );
    // A mesh program closes a mesh pipeline, alone or after a task program.
    for (task, has_second_program) in [(false, false), (true, true)] {
        assert_eq!(
            resolve_last_geometry_stage(
                Maxwell3dTopology::MeshGroups { task },
                false,
                has_second_program
            ),
            ShaderStage::Mesh
        );
    }

    // 2) Clip-space adjustments + user_clip_enable route ONLY to last_geo_stage, while
    //    per-stage unnormalized_tex_mask stays isolated per stage.
    let base = TranslateConfig::default();
    let rast = RasterizerState {
        fixed_point_size_bits: Some(4.0_f32.to_bits()),
        convert_depth_mode_minus_one_to_one: true,
        user_clip_enable: 0x05,
        vs_unnormalized_tex_mask: 0x01,
        tcs_unnormalized_tex_mask: 0x02,
        tes_unnormalized_tex_mask: 0x04,
        gs_unnormalized_tex_mask: 0x08,
        ..RasterizerState::default()
    };
    let vs_with_gs = stage_translate_config(
        &base,
        ShaderStage::Vertex,
        ShaderStage::Geometry,
        &rast,
        Maxwell3dTopology::PointList,
    );
    assert_eq!(vs_with_gs.unnormalized_tex_mask, 0x01);
    assert_eq!(vs_with_gs.fixed_state_point_size, None);
    assert!(!vs_with_gs.convert_depth_mode_minus_one_to_one);
    assert_eq!(vs_with_gs.user_clip_enable, 0);

    let gs_last = stage_translate_config(
        &base,
        ShaderStage::Geometry,
        ShaderStage::Geometry,
        &rast,
        Maxwell3dTopology::PointList,
    );
    assert_eq!(gs_last.unnormalized_tex_mask, 0x08);
    assert_eq!(gs_last.fixed_state_point_size, Some(4.0_f32.to_bits()));
    assert!(gs_last.convert_depth_mode_minus_one_to_one);
    assert_eq!(gs_last.user_clip_enable, 0x05);
    assert_eq!(
        gs_last.geometry_input_topology,
        GeometryInputTopology::Points
    );

    let tes_last = stage_translate_config(
        &base,
        ShaderStage::TessEval,
        ShaderStage::TessEval,
        &rast,
        Maxwell3dTopology::Patches,
    );
    assert_eq!(tes_last.unnormalized_tex_mask, 0x04);
    assert_eq!(tes_last.user_clip_enable, 0x05);
    assert!(tes_last.convert_depth_mode_minus_one_to_one);

    let tcs_mid = stage_translate_config(
        &base,
        ShaderStage::TessControl,
        ShaderStage::TessEval,
        &rast,
        Maxwell3dTopology::Patches,
    );
    assert_eq!(tcs_mid.unnormalized_tex_mask, 0x02);
    assert_eq!(tcs_mid.user_clip_enable, 0);
    assert!(!tcs_mid.convert_depth_mode_minus_one_to_one);
}

#[test]
fn w26a1_d2_tess_and_subgroup_stage_validation() {
    use super::super::pipeline::validate_tessellation_pair;

    // 3) Tessellation pair + topology + control points + device feature fail-closed gates.
    assert_eq!(
        Maxwell3dTopology::from_maxwell_raw(0xE),
        Ok(Maxwell3dTopology::Patches)
    );
    let mut lim = test_device_limits();
    let dummy = &[0u8; 80];
    assert!(
        validate_tessellation_pair(None, None, Maxwell3dTopology::TriangleList, 0, &lim).is_ok()
    );
    assert!(validate_tessellation_pair(None, None, Maxwell3dTopology::Patches, 3, &lim).is_err());
    assert!(
        validate_tessellation_pair(Some(dummy), None, Maxwell3dTopology::Patches, 3, &lim).is_err()
    );
    assert!(
        validate_tessellation_pair(Some(dummy), None, Maxwell3dTopology::TriangleList, 3, &lim)
            .is_err()
    );
    assert!(
        validate_tessellation_pair(None, Some(dummy), Maxwell3dTopology::Patches, 3, &lim).is_err()
    );
    assert!(
        validate_tessellation_pair(
            Some(dummy),
            Some(dummy),
            Maxwell3dTopology::TriangleList,
            3,
            &lim
        )
        .is_err()
    );
    assert!(
        validate_tessellation_pair(
            Some(dummy),
            Some(dummy),
            Maxwell3dTopology::Patches,
            0,
            &lim
        )
        .is_err()
    );
    assert!(
        validate_tessellation_pair(
            Some(dummy),
            Some(dummy),
            Maxwell3dTopology::Patches,
            32,
            &lim
        )
        .is_ok()
    );
    assert!(
        validate_tessellation_pair(
            Some(dummy),
            Some(dummy),
            Maxwell3dTopology::Patches,
            33,
            &lim
        )
        .is_err()
    );
    assert!(
        validate_tessellation_pair(
            Some(dummy),
            Some(dummy),
            Maxwell3dTopology::Patches,
            3,
            &lim
        )
        .is_ok()
    );
    lim.tessellation_shader = false;
    assert!(
        validate_tessellation_pair(
            Some(dummy),
            Some(dummy),
            Maxwell3dTopology::Patches,
            3,
            &lim
        )
        .is_err()
    );

    // 4) TCS/TES/GS subgroup stage validation (#304 [D2]).
    let sg_basic = [0x0723_0203u32, 0x0001_0300, 0, 1, 0, (2 << 16) | 0x0011, 61];
    for (stage, flag) in [
        (
            ShaderStage::TessControl,
            vk::ShaderStageFlags::TESSELLATION_CONTROL,
        ),
        (
            ShaderStage::TessEval,
            vk::ShaderStageFlags::TESSELLATION_EVALUATION,
        ),
        (ShaderStage::Geometry, vk::ShaderStageFlags::GEOMETRY),
    ] {
        assert!(
            validate_spirv_subgroup_caps(
                &sg_basic,
                stage,
                32,
                32,
                vk::SubgroupFeatureFlags::BASIC,
                vk::ShaderStageFlags::VERTEX,
            )
            .is_err()
        );
        assert!(
            validate_spirv_subgroup_caps(
                &sg_basic,
                stage,
                32,
                32,
                vk::SubgroupFeatureFlags::BASIC,
                flag,
            )
            .is_ok()
        );
    }
}

#[test]
fn w26a1_b3_b4_shared_ssbo_alignment_and_tess_vpsa_gates() {
    // [B4] Shared SSBO group bounds + VUID-VkDescriptorBufferInfo-offset-00340 + non-empty members.
    assert_eq!(
        validate_shared_ssbo_group_bounds(0, &[], 16),
        Err(VkBackendError::RecorderStateViolation(
            "shared_ssbo_group_empty"
        ))
    );
    assert_eq!(
        validate_shared_ssbo_group_bounds(64, &[], 16),
        Err(VkBackendError::RecorderStateViolation(
            "shared_ssbo_group_no_members"
        ))
    );
    assert_eq!(
        validate_shared_ssbo_group_bounds(64, &[(ShaderStage::Fragment, 0, 4, 16)], 16),
        Err(VkBackendError::RecorderStateViolation(
            "shared_ssbo_offset_unaligned"
        ))
    );
    assert!(
        validate_shared_ssbo_group_bounds(
            MAX_SSBO_BIND_RANGE,
            &[(ShaderStage::Fragment, 0, 0, MAX_SSBO_BIND_RANGE)],
            16,
        )
        .is_ok()
    );
    assert!(
        validate_shared_ssbo_group_bounds(
            MAX_SSBO_BIND_RANGE + 1,
            &[(ShaderStage::Fragment, 0, 0, 16)],
            16,
        )
        .is_err()
    );
    assert!(
        validate_shared_ssbo_group_bounds(64, &[(ShaderStage::Fragment, 0, 0, 0)], 16).is_err()
    );
    assert!(
        validate_shared_ssbo_group_bounds(64, &[(ShaderStage::Fragment, 0, 32, 33)], 16,).is_err()
    );
    assert!(
        validate_shared_ssbo_group_bounds(64, &[(ShaderStage::Fragment, 0, 32, 32)], 16,).is_ok()
    );

    // [B3] TCS & TES writable SSBOs and storage images require vertexPipelineStoresAndAtomics.
    let mut no_vpsa = test_device_limits();
    no_vpsa.vertex_pipeline_stores_and_atomics = false;
    for stage in [ShaderStage::TessControl, ShaderStage::TessEval] {
        let ssbo = [SsboBindingSpec {
            stage,
            slot: 0,
            descriptor_binding: 64,
            writable: true,
            min_bytes: 4,
        }];
        assert!(matches!(
            validate_ssbo_feature_gates(&ssbo, &no_vpsa),
            Err(VkBackendError::MissingBaselineFeature(_))
        ));
        let si = [StorageImageBindingSpec {
            stage,
            slot: 0,
            descriptor_binding: 224,
            readable: false,
            writable: true,
            format: viberden_shader::ir::StorageImageFormat::Rgba8,
        }];
        assert!(matches!(
            validate_storage_image_feature_gates(&si, &no_vpsa),
            Err(VkBackendError::MissingBaselineFeature(_))
        ));
    }

    // [B3] PointSize output attribute selection routes to last_geo stage (GS > TES > VS).
    let vs_o = [0x06Cu32];
    let tes_o = [0x070u32];
    let gs_o = [0x080u32];
    assert_eq!(
        select_last_geo_output_attrs(ShaderStage::Vertex, &vs_o, Some(&tes_o), Some(&gs_o)),
        &vs_o
    );
    assert_eq!(
        select_last_geo_output_attrs(ShaderStage::TessEval, &vs_o, Some(&tes_o), Some(&gs_o)),
        &tes_o
    );
    assert_eq!(
        select_last_geo_output_attrs(ShaderStage::Geometry, &vs_o, Some(&tes_o), Some(&gs_o)),
        &gs_o
    );
}

#[test]
fn w26e_d1_fs_clip_distance_disabled_plane_fails_closed() {
    use viberden_shader::ir::AttrId;

    // Pure helper checks: enabled plane passes, disabled or out-of-range plane fails closed.
    assert!(validate_fs_clip_distance_inputs(&[AttrId::ClipDistance(0)], 0x01).is_ok());
    assert!(validate_fs_clip_distance_inputs(&[AttrId::ClipDistance(7)], 0x80).is_ok());
    assert!(validate_fs_clip_distance_inputs(&[AttrId::Generic(0, 0)], 0x00).is_ok());
    for (idx, mask) in [
        (0_u8, 0x00_u8),
        (0_u8, 0x02_u8),
        (2_u8, 0x01_u8),
        (8_u8, 0xFF),
    ] {
        assert!(matches!(
            validate_fs_clip_distance_inputs(&[AttrId::ClipDistance(idx)], mask),
            Err(VkBackendError::Shader(
                viberden_shader::ShaderError::UnsupportedFeature {
                    detail: "fragment shader reads disabled ClipDistance plane",
                    ..
                }
            ))
        ));
    }

    // End-to-end compile_maxwell_pipeline_unlocked guard via live RX 9070 XT session:
    // FS reads ClipDistance[0] (0x2C0) -> rejected when user_clip_enable == 0x02 (plane 0 off),
    // accepted when user_clip_enable == 0x01 (plane 0 on).
    let vs_clip = build_stream(
        MaxwellHeader::synthetic_vertex(&[(0, 0xF)], 0xF, &[]),
        &[
            enc_ald(0, 0x80, 3),
            enc_ast(0, 0x70, 3),
            enc_mov32i(5, 1.0_f32.to_bits()),
            enc_ast(5, 0x2C0, 0),
            enc_exit(),
        ],
    );
    let fs_read_clip0 = build_stream(
        MaxwellHeader::synthetic_fragment(&[], 0xF, false),
        &[
            enc_ald(0, 0x2C0, 0),
            enc_mov32i(1, 1.0_f32.to_bits()),
            enc_mov32i(2, 0),
            enc_mov32i(3, 1.0_f32.to_bits()),
            enc_exit(),
        ],
    );
    let mut session = w22c_open_2x2_rgba_session();
    let layout = pos_only_layout();
    let verts = fullscreen_triangle_verts();
    let base_desc = Maxwell3dDrawDesc {
        vs_bytecode: &vs_clip,
        gs_bytecode: None,
        fs_bytecode: &fs_read_clip0,
        topology: Maxwell3dTopology::TriangleList,
        vertex_layout: &layout,
        vertex_buffers: &[(0, &verts)],
        cbufs: &[],
        viewport: Maxwell3dViewport::full_target(2, 2).unwrap(),
        scissor: Maxwell3dScissor::full_target(2, 2),
        depth_state: DepthState::default(),
        stencil_state: StencilState::default(),
        blend_state: BlendState::default(),
        rasterizer_state: RasterizerState {
            user_clip_enable: 0x02,
            ..RasterizerState::default()
        },
    };
    session.clear_target(Some([0.0; 4]), None).unwrap();
    let err = session.draw_arrays(&base_desc, 3, 0).unwrap_err();
    assert!(
        matches!(
            err,
            VkBackendError::Shader(viberden_shader::ShaderError::UnsupportedFeature {
                detail: "fragment shader reads disabled ClipDistance plane",
                ..
            })
        ),
        "expected disabled ClipDistance guard error, got {err:?}"
    );
    let ok_desc = Maxwell3dDrawDesc {
        rasterizer_state: RasterizerState {
            user_clip_enable: 0x01,
            ..RasterizerState::default()
        },
        ..base_desc
    };
    session.draw_arrays(&ok_desc, 3, 0).unwrap();
    assert_eq!(session.finish().unwrap().error_count, 0);
}

#[test]
fn slice_indexed_draw_buffer_handles_offset_oob_and_oversized() {
    use std::borrow::Cow;

    // Four u32 indices: [10, 20, 30, 40].
    let indices: Vec<u8> = [10_u32, 20, 30, 40]
        .into_iter()
        .flat_map(u32::to_le_bytes)
        .collect();

    // 1) In-bounds offset slice (`first_index > 0`): borrows exact range without prefix bytes.
    let (sliced, ok) = slice_indexed_draw_buffer(&indices, Maxwell3dIndexType::U32, 1, 2).unwrap();
    assert!(ok);
    assert!(matches!(sliced, Cow::Borrowed(_)));
    assert_eq!(sliced.as_ref(), &indices[4..12]);

    // 2) Partial OOB tail zero-pad: `first_index = 2, index_count = 4` -> [30, 40, 0, 0].
    let (padded, ok) = slice_indexed_draw_buffer(&indices, Maxwell3dIndexType::U32, 2, 4).unwrap();
    assert!(!ok);
    assert!(matches!(padded, Cow::Owned(_)));
    let expected_partial: Vec<u8> = [30_u32, 40, 0, 0]
        .into_iter()
        .flat_map(u32::to_le_bytes)
        .collect();
    assert_eq!(padded.as_ref(), expected_partial.as_slice());

    // 3) Completely OOB zero-pad: `first_index = 6, index_count = 2` -> [0, 0].
    let (zeros, ok) = slice_indexed_draw_buffer(&indices, Maxwell3dIndexType::U32, 6, 2).unwrap();
    assert!(!ok);
    assert!(matches!(zeros, Cow::Owned(_)));
    assert_eq!(zeros.as_ref(), &[0_u8; 8]);

    // 4) Oversized `index_count` exceeding DEFAULT_MAX_SURFACE_BYTES is rejected.
    let err = slice_indexed_draw_buffer(&indices, Maxwell3dIndexType::U32, 0, u32::MAX);
    assert_eq!(
        err,
        Err(VkBackendError::RecorderStateViolation(
            "draw_index_buffer_oob"
        ))
    );
}
