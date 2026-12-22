use std::sync::Arc;
use std::thread;
use std::time::{Duration, Instant};

use ash::vk;
use viberden_gpu_core::PixelFormat;
use viberden_hw_spec::maxwell::MaxwellRtFormat;
use viberden_policy::PolicySet;
use viberden_shader::frontend::maxwell::pack_bundles;
use viberden_shader::{
    AttrId, CbufBinding, MAX_SSBO_BIND_RANGE, MaxwellHeader, PixelImap, ShaderError, ShaderStage,
};

use super::barriers::make_readback_host_barrier;
use super::descriptors::{
    SsboBindingSpec, StorageImageBindingSpec, host_readback_buffer_barrier, merge_cbuf_bindings,
    validate_and_index_cbufs, validate_cbuf_upload_range, validate_shared_ssbo_group_bounds,
    validate_spirv_subgroup_caps, validate_ssbo_feature_gates,
    validate_storage_image_feature_gates,
};
use super::formats::{
    Maxwell3dClearColor, is_astc_2d_tic_format, is_bc_vk_format, tic_format_aspect,
};
use super::limits::{DepthFormatSupport, Maxwell3dDeviceLimits};
use super::pipeline::{
    AsyncPipelineCompileMode, PipelineCompileRequest, compute_pipeline_key,
    resolve_pipeline_depth_contract, select_last_geo_output_attrs, validate_depth_bias_params,
    validate_depth_bounds, validate_fixed_point_size, validate_fs_clip_distance_inputs,
    validate_programmable_point_size, validate_rasterizer_extras,
    validate_vs_inputs_against_layout,
};
use super::pipeline_disk_cache::{
    MAX_PIPELINE_CACHE_BYTES, fnv1a_128_fast, load_pipeline_cache_from_disk_with_limit,
    reject_reparse_or_symlink_entry, save_pipeline_cache_to_disk_with_limit,
};
use super::requests::{DrawKind, FusedDrawRequest};
use super::target_io::{
    DEPTH_FALLBACK_D24_EARLY_Z_UNQUANTIZED_LOG, DEPTH_FALLBACK_D24_VIA_D32_LOG,
    record_depth_fallback_if_emulated,
};
use super::targets::{
    blend_reads_dst_alpha, target_reconfigure_flags, validate_rt_blend_support,
    verify_color_target_format_supported,
};
use super::textures::{MAX_RESIDENT_SAMPLERS, validate_texture_view_geometry};
use super::vertex::{
    Maxwell3dIndexType, Maxwell3dTopology, Maxwell3dVertexAttribute, Maxwell3dVertexFormat,
    Maxwell3dVertexInputRate, Maxwell3dVertexLayout, Maxwell3dVertexStreamLayout,
    slice_indexed_draw_buffer, validate_indexed_vertex_bounds,
    validate_indexed_vertex_bounds_with_restart, validate_vertex_bounds,
};
use super::viewport::{
    Maxwell3dScissor, Maxwell3dViewport, effective_vk_viewport_for_depth_clamp,
    needs_scaled_readback,
};
use super::{Maxwell3dDrawDesc, Maxwell3dSessionConfig, Maxwell3dVkSession};
use crate::maxwell_3d_state::{
    BlendFactor, BlendOp, BlendState, CompareOp, CullMode, DepthState, FrontFace,
    MAX_TEXTURE_2D_SLOTS, Maxwell3dAddressMode, Maxwell3dFilter, Maxwell3dMipCopyRegion,
    Maxwell3dSamplerConfig, Maxwell3dTexture2dUpload, Maxwell3dTextureUpload, MaxwellDepthFormat,
    RasterizerState, ResidentTextureKey, StencilFaceState, StencilState, f32_to_z24,
};
use crate::{VkBackendError, VkHeadlessConfig, VkHeadlessContext};

const PRED_PT: u64 = 7 << 16;

fn with_pred(word: u64, pred_idx: u8, negated: bool) -> u64 {
    let field = u64::from(pred_idx & 7) | (u64::from(negated) << 3);
    (word & !(0x0Fu64 << 16)) | (field << 16)
}

fn enc_exit() -> u64 {
    (0xE300u64 << 48) | PRED_PT | 0x0F
}

fn enc_kil(pred_idx: u8, negated: bool) -> u64 {
    with_pred((0xE330u64 << 48) | 0x0F, pred_idx, negated)
}

fn enc_mov32i(dest: u8, imm: u32) -> u64 {
    (0x0100u64 << 48) | (u64::from(imm) << 20) | PRED_PT | (0x0Fu64 << 12) | u64::from(dest)
}

fn enc_ldc_b32(dest: u8, binding: u8, byte_off: u16) -> u64 {
    (0xEF90u64 << 48)
        | (4u64 << 48)
        | (u64::from(binding & 0x1F) << 36)
        | (u64::from(byte_off) << 20)
        | PRED_PT
        | (255u64 << 8)
        | u64::from(dest)
}

fn enc_ald(dest: u8, byte_off: u16, size_code: u8) -> u64 {
    (0xEFD8u64 << 48)
        | (u64::from(size_code & 3) << 47)
        | (u64::from(byte_off & 0x3FF) << 20)
        | PRED_PT
        | (255u64 << 8)
        | u64::from(dest)
}

fn enc_ast(src: u8, byte_off: u16, size_code: u8) -> u64 {
    (0xEFF0u64 << 48)
        | (u64::from(size_code & 3) << 47)
        | (u64::from(byte_off & 0x3FF) << 20)
        | PRED_PT
        | (255u64 << 8)
        | u64::from(src)
}

fn enc_ipa(dest: u8, attr_word: u8) -> u64 {
    (0xE000u64 << 48) | (u64::from(attr_word) << 30) | PRED_PT | (255u64 << 8) | u64::from(dest)
}

fn enc_ffma_cr(dest: u8, src_a: u8, binding: u8, word_off: u16, src_c: u8) -> u64 {
    (0x4980u64 << 48)
        | (u64::from(src_c) << 39)
        | (u64::from(binding & 0x1F) << 34)
        | (u64::from(word_off & 0x3FFF) << 20)
        | PRED_PT
        | (u64::from(src_a) << 8)
        | u64::from(dest)
}

fn enc_fadd_cbuf(dest: u8, src_a: u8, binding: u8, word_off: u16) -> u64 {
    (0x4C58u64 << 48)
        | (u64::from(binding & 0x1F) << 34)
        | (u64::from(word_off & 0x3FFF) << 20)
        | PRED_PT
        | (u64::from(src_a) << 8)
        | u64::from(dest)
}

fn enc_fsetp_imm(pred_true: u8, pred_false: u8, src_a: u8, cmp_op: u8, val: f32) -> u64 {
    let bits = val.to_bits();
    let sign = u64::from((bits >> 31) & 1);
    let low19 = u64::from((bits >> 12) & 0x7_FFFF);
    (0x36B0u64 << 48)
        | (sign << 56)
        | (u64::from(cmp_op & 0x0F) << 48)
        | (7u64 << 39)
        | (low19 << 20)
        | PRED_PT
        | (u64::from(src_a) << 8)
        | (u64::from(pred_true & 7) << 3)
        | u64::from(pred_false & 7)
}

fn build_stream(header: [u8; 80], insns: &[u64]) -> Vec<u8> {
    let mut out = Vec::from(header);
    out.extend_from_slice(&pack_bundles(insns));
    out
}

fn val_ctx() -> VkHeadlessContext {
    VkHeadlessContext::new(&VkHeadlessConfig {
        require_validation: true,
        extra_instance_extensions: Vec::new(),
        extra_device_extensions: Vec::new(),
        device_name_filter: None,
    })
    .unwrap()
}

fn new_session(width: u32, height: u32, format: PixelFormat) -> Maxwell3dVkSession {
    let policies = PolicySet::resolve(&[], None).effective;
    let cfg = Maxwell3dSessionConfig::from_policy_set(width, height, format, &policies);
    Maxwell3dVkSession::new(val_ctx(), &cfg).unwrap()
}

fn encode_f32s(vals: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(vals.len().saturating_mul(4));
    for &v in vals {
        out.extend_from_slice(&v.to_le_bytes());
    }
    out
}

fn pixel_at(rgba: &[u8], width: u32, x: u32, y: u32) -> [u8; 4] {
    let idx = usize::try_from(y.saturating_mul(width).saturating_add(x).saturating_mul(4)).unwrap();
    rgba[idx..idx.saturating_add(4)].try_into().unwrap()
}

fn vs_passthrough_pos() -> Vec<u8> {
    let hdr = MaxwellHeader::synthetic_vertex(&[(0, 0xF)], 0xF, &[]);
    build_stream(
        hdr,
        &[
            enc_ald(0, 0x80, 3), // R0..R3 = Generic0.xyzw
            enc_ast(0, 0x70, 3), // Position.xyzw = R0..R3
            enc_exit(),
        ],
    )
}

fn fs_solid_color(r: f32, g: f32, b: f32, a: f32) -> Vec<u8> {
    let hdr = MaxwellHeader::synthetic_fragment(&[], 0x0000_000F, false);
    build_stream(
        hdr,
        &[
            enc_mov32i(0, r.to_bits()),
            enc_mov32i(1, g.to_bits()),
            enc_mov32i(2, b.to_bits()),
            enc_mov32i(3, a.to_bits()),
            enc_exit(),
        ],
    )
}

/// Vertex shader reading Generic0 (position) and Generic1 (color), scaling+offsetting X via
/// cbuf[0][0x00] (offset) and cbuf[0][0x04] (scale), offsetting Y via cbuf[0][0x08], and
/// forwarding Generic1 -> output Generic0 for fragment IPA interpolation.
fn vs_cbuf_transform_and_color() -> Vec<u8> {
    let hdr = MaxwellHeader::synthetic_vertex(&[(0, 0xF), (1, 0xF)], 0xF, &[(0, 0xF)]);
    build_stream(
        hdr,
        &[
            enc_ald(0, 0x80, 3),        // R0..R3 = Generic0 (pos)
            enc_ald(8, 0x90, 3),        // R8..R11 = Generic1 (color)
            enc_ldc_b32(4, 0, 0x00),    // R4 = c[0][0x00] (offset_x)
            enc_ffma_cr(0, 0, 0, 1, 4), // R0 = R0 * c[0][0x04] + R4
            enc_fadd_cbuf(1, 1, 0, 2),  // R1 = R1 + c[0][0x08] (offset_y)
            enc_ast(0, 0x70, 3),        // Position = R0..R3
            enc_ast(8, 0x80, 3),        // Generic0 = R8..R11 (interpolated color)
            enc_exit(),
        ],
    )
}

fn fs_interpolated_color() -> Vec<u8> {
    let hdr =
        MaxwellHeader::synthetic_fragment(&[(0, [PixelImap::Perspective; 4])], 0x0000_000F, false);
    build_stream(
        hdr,
        &[
            enc_ipa(0, 32), // Generic0.x
            enc_ipa(1, 33), // Generic0.y
            enc_ipa(2, 34), // Generic0.z
            enc_ipa(3, 35), // Generic0.w
            enc_exit(),
        ],
    )
}

fn fs_interpolated_kil_alpha() -> Vec<u8> {
    let hdr =
        MaxwellHeader::synthetic_fragment(&[(0, [PixelImap::Perspective; 4])], 0x0000_000F, true);
    build_stream(
        hdr,
        &[
            enc_ipa(0, 32),                 // R0 = Generic0.x (R)
            enc_ipa(1, 33),                 // R1 = Generic0.y (G)
            enc_ipa(2, 34),                 // R2 = Generic0.z (B)
            enc_ipa(3, 35),                 // R3 = Generic0.w (A)
            enc_fsetp_imm(0, 7, 3, 1, 0.5), // P0 = (R3 < 0.5)
            enc_kil(0, false),              // @P0 KIL
            enc_exit(),
        ],
    )
}

fn pos_only_layout() -> Maxwell3dVertexLayout {
    Maxwell3dVertexLayout::single_stream(
        16,
        vec![Maxwell3dVertexAttribute {
            location: 0,
            binding: 0,
            format: Maxwell3dVertexFormat::Float4,
            offset: 0,
        }],
    )
}

fn pos_color_layout() -> Maxwell3dVertexLayout {
    Maxwell3dVertexLayout::single_stream(
        32,
        vec![
            Maxwell3dVertexAttribute {
                location: 0,
                binding: 0,
                format: Maxwell3dVertexFormat::Float4,
                offset: 0,
            },
            Maxwell3dVertexAttribute {
                location: 1,
                binding: 0,
                format: Maxwell3dVertexFormat::Float4,
                offset: 16,
            },
        ],
    )
}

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
fn rtx_pipeline_cache_bytes_export_and_round_trip() {
    let mut session1 = new_session(16, 16, PixelFormat::Rgba8Unorm);
    session1.clear_color([0.0, 0.0, 0.0, 1.0]).unwrap();
    let vs = vs_passthrough_pos();
    let fs = fs_solid_color(0.0, 0.5, 1.0, 1.0);
    let layout = pos_only_layout();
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
    session1.draw_arrays(&desc, 3, 0).unwrap();
    let cache_bytes = session1.export_pipeline_cache_bytes().unwrap();
    assert!(
        !cache_bytes.is_empty(),
        "driver VkPipelineCache export should return non-empty bytes"
    );
    assert_eq!(session1.finish().unwrap().error_count, 0);

    // Seed a brand-new session with the exported driver pipeline cache blob!
    let policies = PolicySet::resolve(&[], None).effective;
    let mut cfg =
        Maxwell3dSessionConfig::from_policy_set(16, 16, PixelFormat::Rgba8Unorm, &policies);
    cfg.initial_pipeline_cache = Some(cache_bytes);
    let mut session2 = Maxwell3dVkSession::new(val_ctx(), &cfg).unwrap();
    session2.clear_color([0.0, 0.0, 0.0, 1.0]).unwrap();
    session2.draw_arrays(&desc, 3, 0).unwrap();
    let rgba = session2.readback_rgba().unwrap();
    let center = pixel_at(&rgba, 16, 8, 8);
    assert_eq!(center[0], 0);
    assert!((127..=128).contains(&center[1]));
    assert_eq!(center[2], 255);
    assert_eq!(center[3], 255);
    assert_eq!(session2.finish().unwrap().error_count, 0);
}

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

    let bad_layout = Maxwell3dVertexLayout::single_stream(
        8,
        vec![Maxwell3dVertexAttribute {
            location: 0,
            binding: 0,
            format: Maxwell3dVertexFormat::Float4,
            offset: 0,
        }],
    );
    assert_eq!(
        bad_layout.validate(),
        Err(VkBackendError::RecorderStateViolation(
            "vertex_attr_exceeds_stride"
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

fn new_async_session(width: u32, height: u32) -> Maxwell3dVkSession {
    let policies = PolicySet::resolve(&[], Some("async_pipeline_compile=graphics")).effective;
    let cfg =
        Maxwell3dSessionConfig::from_policy_set(width, height, PixelFormat::Rgba8Unorm, &policies);
    Maxwell3dVkSession::new(val_ctx(), &cfg).unwrap()
}

#[test]
fn rtx_async_prefetch_pipeline_hits_cache_and_renders_exact_pixels() {
    let mut session = new_async_session(16, 16);
    assert_eq!(
        session.async_compile_mode(),
        AsyncPipelineCompileMode::Graphics
    );
    session.clear_color([0.0, 0.0, 0.0, 1.0]).unwrap();

    let vs = vs_passthrough_pos();
    let fs = fs_solid_color(0.0, 1.0, 1.0, 1.0);
    let layout = pos_only_layout();
    session
        .prefetch_pipeline(PipelineCompileRequest {
            vs_bytecode: vs.clone(),
            gs_bytecode: None,
            fs_bytecode: fs.clone(),
            target_format: MaxwellRtFormat::A8B8G8R8Unorm,
            depth_format: MaxwellDepthFormat::D32SfloatS8Uint,
            topology: Maxwell3dTopology::TriangleList,
            vertex_layout: layout.clone(),
            depth_state: DepthState::default(),
            stencil_state: StencilState::default(),
            blend_state: BlendState::default(),
            rasterizer_state: RasterizerState::default(),
        })
        .unwrap();

    let deadline = Instant::now() + Duration::from_secs(5);
    while session.async_prefetches_completed() < 1 && Instant::now() < deadline {
        thread::sleep(Duration::from_millis(2));
    }
    assert!(
        session.async_prefetches_completed() >= 1,
        "background worker must complete prefetched Maxwell pipeline"
    );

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
    assert!(session.pipeline_cache_hits() >= 1);
    assert_eq!(session.pipeline_cache_misses(), 0);

    let rgba = session.readback_rgba().unwrap();
    assert_eq!(pixel_at(&rgba, 16, 8, 8), [0, 255, 255, 255]);
    assert_eq!(session.finish().unwrap().error_count, 0);
}

#[test]
fn rtx_async_prefetch_deduplicates_inflight_and_never_drops_draw() {
    let mut session = new_async_session(16, 16);
    session.clear_color([0.0, 0.0, 0.0, 1.0]).unwrap();

    let vs = vs_passthrough_pos();
    let fs = fs_solid_color(1.0, 0.0, 1.0, 1.0);
    let layout = pos_only_layout();
    let req = PipelineCompileRequest {
        vs_bytecode: vs.clone(),
        gs_bytecode: None,
        fs_bytecode: fs.clone(),
        target_format: MaxwellRtFormat::A8B8G8R8Unorm,
        depth_format: MaxwellDepthFormat::D32SfloatS8Uint,
        topology: Maxwell3dTopology::TriangleList,
        vertex_layout: layout.clone(),
        depth_state: DepthState::default(),
        stencil_state: StencilState::default(),
        blend_state: BlendState::default(),
        rasterizer_state: RasterizerState::default(),
    };
    // Duplicate prefetches + immediate draw on the same key must compile once and never drop.
    session.prefetch_pipeline(req.clone()).unwrap();
    session.prefetch_pipeline(req).unwrap();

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
    assert_eq!(session.pipeline_cache_len(), 1);
    assert!(session.async_prefetches_completed() <= 1);
    assert!(
        session.pipeline_cache_hits() + session.async_waits_on_inflight() >= 1,
        "draw must either hit prefetched pipeline or wait on its in-flight condvar"
    );

    let rgba = session.readback_rgba().unwrap();
    assert_eq!(pixel_at(&rgba, 16, 8, 8), [255, 0, 255, 255]);
    assert_eq!(session.finish().unwrap().error_count, 0);
}

#[test]
fn rtx_async_clean_drop_and_finish_while_prefetches_in_flight_zero_leaks() {
    let vs = vs_passthrough_pos();
    let layout = pos_only_layout();

    // 1. Implicit Drop while 6 distinct prefetches are in flight.
    {
        let session = new_async_session(16, 16);
        for i in 0..6u8 {
            let r = f32::from(i) / 6.0;
            session
                .prefetch_pipeline(PipelineCompileRequest {
                    vs_bytecode: vs.clone(),
                    gs_bytecode: None,
                    fs_bytecode: fs_solid_color(r, 0.25, 0.75, 1.0),
                    target_format: MaxwellRtFormat::A8B8G8R8Unorm,
                    depth_format: MaxwellDepthFormat::D32SfloatS8Uint,
                    topology: Maxwell3dTopology::TriangleList,
                    vertex_layout: layout.clone(),
                    depth_state: DepthState::default(),
                    stencil_state: StencilState::default(),
                    blend_state: BlendState::default(),
                    rasterizer_state: RasterizerState::default(),
                })
                .unwrap();
        }
    }

    // 2. Explicit finish() while 6 distinct prefetches are in flight -> 0 validation errors/leaks.
    let session = new_async_session(16, 16);
    for i in 0..6u8 {
        let g = f32::from(i) / 6.0;
        session
            .prefetch_pipeline(PipelineCompileRequest {
                vs_bytecode: vs.clone(),
                gs_bytecode: None,
                fs_bytecode: fs_solid_color(0.5, g, 0.25, 1.0),
                target_format: MaxwellRtFormat::A8B8G8R8Unorm,
                depth_format: MaxwellDepthFormat::D32SfloatS8Uint,
                topology: Maxwell3dTopology::TriangleList,
                vertex_layout: layout.clone(),
                depth_state: DepthState::default(),
                stencil_state: StencilState::default(),
                blend_state: BlendState::default(),
                rasterizer_state: RasterizerState::default(),
            })
            .unwrap();
    }
    let report = session.finish().unwrap();
    assert_eq!(report.error_count, 0);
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

fn test_device_limits() -> Maxwell3dDeviceLimits {
    Maxwell3dDeviceLimits {
        shader_float16: true,
        shader_fp32_denorm_flush: true,
        max_vertex_input_attributes: 16,
        max_vertex_input_bindings: 16,
        max_vertex_input_attribute_offset: 2047,
        max_vertex_input_binding_stride: 2048,
        max_uniform_buffer_range: 65_536,
        max_descriptor_set_uniform_buffers_dynamic: 8,
        min_uniform_buffer_offset_alignment: 256,
        max_framebuffer_width: 4096,
        max_framebuffer_height: 4096,
        max_image_dimension_1d: 4096,
        max_image_dimension_2d: 4096,
        max_image_dimension_3d: 256,
        max_image_dimension_cube: 4096,
        max_image_array_layers: 256,
        max_per_stage_descriptor_samplers: 16,
        max_per_stage_descriptor_sampled_images: 16,
        max_color_attachments: 8,
        independent_blend: true,
        large_points: true,
        depth_bounds: true,
        d24_unorm_s8_supported: true,
        d32_sfloat_s8_supported: true,
        min_storage_buffer_offset_alignment: 16,
        robust_buffer_access2: true,
        shader_buffer_f32_atomic_add: false,
        shader_buffer_i64_atomics: false,
        fragment_stores_and_atomics: true,
        vertex_pipeline_stores_and_atomics: true,
        max_sampler_anisotropy: 16.0,
        max_sampler_lod_bias: 15.0,
        min_texel_gather_offset: -32,
        max_texel_gather_offset: 31,
        framebuffer_color_sample_counts: 0x0F,
        framebuffer_depth_sample_counts: 0x0F,
        framebuffer_stencil_sample_counts: 0x0F,
        sampler_mirror_clamp_to_edge: true,
        sampler_filter_minmax: true,
        shader_viewport_index_layer: true,
        storage_image_read_without_format: true,
        storage_image_write_without_format: true,
        storage_image_extended_formats: true,
        shader_clip_distance: true,
        geometry_shader: true,
        tessellation_shader: true,
        multi_viewport: true,
        dual_src_blend: true,
        max_fragment_dual_src_attachments: 1,
        shader_demote_to_helper_invocation: true,
        bindless_texture_heap: false,
        depth_bias_force_unorm: false,
        transform_feedback: true,
        extra_features: Maxwell3dDeviceLimits::FEAT_ALL_EXTRA,
        max_viewport_dimensions: [4096, 4096],
        viewport_bounds_range: [-8192.0, 8191.0],
        min_subgroup_size: 32,
        subgroup_size: 32,
        subgroup_supported_operations: vk::SubgroupFeatureFlags::BASIC
            | vk::SubgroupFeatureFlags::VOTE
            | vk::SubgroupFeatureFlags::BALLOT
            | vk::SubgroupFeatureFlags::SHUFFLE
            | vk::SubgroupFeatureFlags::SHUFFLE_RELATIVE,
        subgroup_supported_stages: vk::ShaderStageFlags::VERTEX
            | vk::ShaderStageFlags::FRAGMENT
            | vk::ShaderStageFlags::COMPUTE,
    }
}

fn enc_shr_u32_imm(dest: u8, src_a: u8, shift: u32) -> u64 {
    (0x3828u64 << 48)
        | (u64::from(shift & 0x7_FFFF) << 20)
        | PRED_PT
        | (u64::from(src_a) << 8)
        | u64::from(dest)
}

fn enc_lop_and_reg(dest: u8, src_a: u8, src_b: u8) -> u64 {
    (0x5C40u64 << 48)
        | (7u64 << 48)
        | (u64::from(src_b) << 20)
        | PRED_PT
        | (u64::from(src_a) << 8)
        | u64::from(dest)
}

fn enc_i2f_u32(dest: u8, src: u8) -> u64 {
    (0x5CB8u64 << 48)
        | (2u64 << 10)
        | (2u64 << 8)
        | PRED_PT
        | (u64::from(src) << 20)
        | u64::from(dest)
}

fn enc_fmul_reg(dest: u8, src_a: u8, src_b: u8) -> u64 {
    (0x5C68u64 << 48)
        | (u64::from(src_b) << 20)
        | PRED_PT
        | (u64::from(src_a) << 8)
        | u64::from(dest)
}

fn enc_f2i_reg(dest: u8, src: u8, signed: bool) -> u64 {
    (0x5CB0u64 << 48)
        | (u64::from(signed) << 12)
        | (2u64 << 10)
        | (2u64 << 8)
        | PRED_PT
        | (u64::from(src) << 20)
        | u64::from(dest)
}

fn enc_bfe_reg(dest: u8, base: u8, pack: u8, signed: bool) -> u64 {
    (0x5C00u64 << 48)
        | (u64::from(signed) << 48)
        | PRED_PT
        | (u64::from(base) << 8)
        | (u64::from(pack) << 20)
        | u64::from(dest)
}

fn enc_bfi_reg(dest: u8, insert: u8, pack: u8, base: u8) -> u64 {
    (0x5BF0u64 << 48)
        | PRED_PT
        | (u64::from(insert) << 8)
        | (u64::from(pack) << 20)
        | (u64::from(base) << 39)
        | u64::from(dest)
}

/// Emits a fragment shader that runs `body` (leaving a 32-bit result in `R4`) and packs `R4`
/// little-endian into RGBA8 (`R0..R3 = byte_i / 255.0`) for exact bit-for-bit GPU readback.
fn fs_pack_r4_to_rgba8(body: &[u64]) -> Vec<u8> {
    let hdr = MaxwellHeader::synthetic_fragment(&[], 0x0000_000F, false);
    let mut insns = Vec::from(body);
    insns.push(enc_mov32i(10, 0xFF));
    insns.push(enc_mov32i(11, (1.0f32 / 255.0f32).to_bits()));
    for ch in 0u8..4 {
        let shift = u32::from(ch) * 8;
        insns.push(enc_shr_u32_imm(12, 4, shift));
        insns.push(enc_lop_and_reg(12, 12, 10));
        insns.push(enc_i2f_u32(ch, 12));
        insns.push(enc_fmul_reg(ch, ch, 11));
    }
    insns.push(enc_exit());
    build_stream(hdr, &insns)
}

fn encode_u32s(vals: &[u32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(vals.len().saturating_mul(4));
    for &v in vals {
        out.extend_from_slice(&v.to_le_bytes());
    }
    out
}

fn fullscreen_triangle_verts() -> Vec<u8> {
    encode_f32s(&[
        -1.0, -1.0, 0.0, 1.0, //
        3.0, -1.0, 0.0, 1.0, //
        -1.0, 3.0, 0.0, 1.0, //
    ])
}

#[test]
fn rtx_b1_textures_fail_closed_when_unbound_and_sample_when_bound() {
    let vs_plain = vs_passthrough_pos();
    let fs_plain = fs_solid_color(1.0, 0.0, 0.0, 1.0);
    let fs_hdr = MaxwellHeader::synthetic_fragment(&[], 0x0000_000F, false);
    let vs_hdr = MaxwellHeader::synthetic_vertex(&[(0, 0xF)], 0xF, &[]);

    // TEX.2D R0..R3, R4..R5, cbuf_offset=12, mask=0xF, sparse=PT(7)
    let tex_insn = (0xC000u64 << 48)
        | (7u64 << 51)
        | (12u64 << 36)
        | (0xFu64 << 31)
        | (2u64 << 28)
        | PRED_PT
        | (4u64 << 8);
    // TEXS.2D.F32.RGBA R0..R1, R2..R3, R4, R5, cbuf_offset=8
    let sampled_texs = (0xD000u64 << 48)
        | (1u64 << 59)
        | (1u64 << 53)
        | (4u64 << 50)
        | (8u64 << 36)
        | (2u64 << 28)
        | (5u64 << 20)
        | PRED_PT
        | (4u64 << 8);
    // TLD.2D R0..R3, R4..R5, cbuf_offset=16, mask=0xF, sparse=PT(7)
    let tld_insn = (0xDC00u64 << 48)
        | (7u64 << 51)
        | (16u64 << 36)
        | (0xFu64 << 31)
        | (2u64 << 28)
        | PRED_PT
        | (4u64 << 8);

    let fs_tex = build_stream(fs_hdr, &[tex_insn, enc_exit()]);
    let fs_texs = build_stream(fs_hdr, &[sampled_texs, enc_exit()]);
    let fs_tld = build_stream(fs_hdr, &[tld_insn, enc_exit()]);
    let vs_tld = build_stream(
        vs_hdr,
        &[
            enc_ald(0, 0x80, 3),
            tld_insn,
            enc_ast(0, 0x70, 3),
            enc_exit(),
        ],
    );

    let layout = pos_only_layout();
    let verts = fullscreen_triangle_verts();
    let pairs: [(&[u8], &[u8]); 4] = [
        (&vs_plain, &fs_tex),
        (&vs_plain, &fs_texs),
        (&vs_plain, &fs_tld),
        (&vs_tld, &fs_plain),
    ];

    // 1. Drawing with any TEX/TEXS/TLD pair when (stage, slot 0) is unbound fails closed cleanly.
    let mut sync_session = new_session(16, 16, PixelFormat::Rgba8Unorm);
    sync_session.clear_color([0.0, 0.0, 0.0, 1.0]).unwrap();
    for (vs, fs) in pairs {
        let desc = Maxwell3dDrawDesc {
            vs_bytecode: vs,
            gs_bytecode: None,
            fs_bytecode: fs,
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
        assert_eq!(
            sync_session.draw_arrays(&desc, 3, 0),
            Err(VkBackendError::RecorderStateViolation(
                "missing_texture_2d_binding"
            ))
        );
    }

    // 2. Uploading (Fragment, 0) satisfies FS TEXS and TLD while leaving (Vertex, 0) unbound!
    let tex_px: [u8; 4] = [64, 192, 128, 255];
    sync_session
        .upload_texture_2d(
            ShaderStage::Fragment,
            0,
            &Maxwell3dTexture2dUpload {
                width: 1,
                height: 1,
                format: PixelFormat::Rgba8Unorm,
                pixels: &tex_px,
                sampler: Maxwell3dSamplerConfig::default(),
            },
        )
        .unwrap();
    let texs_desc = Maxwell3dDrawDesc {
        vs_bytecode: &vs_plain,
        gs_bytecode: None,
        fs_bytecode: &fs_texs,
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
    sync_session.draw_arrays(&texs_desc, 3, 0).unwrap();
    let rgba_texs = sync_session.readback_rgba().unwrap();
    assert_eq!(pixel_at(&rgba_texs, 16, 8, 8), [64, 192, 128, 255]);

    let tld_desc = Maxwell3dDrawDesc {
        fs_bytecode: &fs_tld,
        ..texs_desc
    };
    sync_session.clear_color([0.0, 0.0, 0.0, 1.0]).unwrap();
    sync_session.draw_arrays(&tld_desc, 3, 0).unwrap();
    let rgba_tld = sync_session.readback_rgba().unwrap();
    assert_eq!(pixel_at(&rgba_tld, 16, 8, 8), [64, 192, 128, 255]);

    // Vertex slot 0 is still unbound even though Fragment slot 0 is bound (per-stage isolation!).
    let vs_tld_desc = Maxwell3dDrawDesc {
        vs_bytecode: &vs_tld,
        gs_bytecode: None,
        fs_bytecode: &fs_plain,
        ..texs_desc
    };
    assert_eq!(
        sync_session.draw_arrays(&vs_tld_desc, 3, 0),
        Err(VkBackendError::RecorderStateViolation(
            "missing_texture_2d_binding"
        ))
    );
    assert_eq!(sync_session.finish().unwrap().error_count, 0);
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
fn rtx_d_w8b_3_bounded_prefetch_queue_drops_cleanly_without_poison() {
    let policies = PolicySet::resolve(&[], Some("async_pipeline_compile=graphics")).effective;
    let mut cfg =
        Maxwell3dSessionConfig::from_policy_set(16, 16, PixelFormat::Rgba8Unorm, &policies);
    cfg.max_prefetch_queue_depth = 0;
    let mut session = Maxwell3dVkSession::new(val_ctx(), &cfg).unwrap();
    session.clear_color([0.0, 0.0, 0.0, 1.0]).unwrap();

    let vs = vs_passthrough_pos();
    let fs = fs_solid_color(0.0, 1.0, 0.0, 1.0);
    let layout = pos_only_layout();
    assert_eq!(session.prefetch_queue_full_drops(), 0);
    session
        .prefetch_pipeline(PipelineCompileRequest {
            vs_bytecode: vs.clone(),
            gs_bytecode: None,
            fs_bytecode: fs.clone(),
            target_format: MaxwellRtFormat::A8B8G8R8Unorm,
            depth_format: MaxwellDepthFormat::D32SfloatS8Uint,
            topology: Maxwell3dTopology::TriangleList,
            vertex_layout: layout.clone(),
            depth_state: DepthState::default(),
            stencil_state: StencilState::default(),
            blend_state: BlendState::default(),
            rasterizer_state: RasterizerState::default(),
        })
        .unwrap();
    assert_eq!(session.prefetch_queue_full_drops(), 1);
    session
        .prefetch_pipeline(PipelineCompileRequest {
            vs_bytecode: vs.clone(),
            gs_bytecode: None,
            fs_bytecode: fs.clone(),
            target_format: MaxwellRtFormat::A8B8G8R8Unorm,
            depth_format: MaxwellDepthFormat::D32SfloatS8Uint,
            topology: Maxwell3dTopology::TriangleList,
            vertex_layout: layout.clone(),
            depth_state: DepthState::default(),
            stencil_state: StencilState::default(),
            blend_state: BlendState::default(),
            rasterizer_state: RasterizerState::default(),
        })
        .unwrap();
    assert_eq!(session.prefetch_queue_full_drops(), 2);
    assert_eq!(session.pipeline_cache_len(), 0);

    // Dropping the prefetch did not poison the cache: subsequent draw compiles and renders cleanly.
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
    session.draw_arrays(&desc, 3, 0).unwrap();
    let rgba = session.readback_rgba().unwrap();
    assert_eq!(pixel_at(&rgba, 16, 8, 8), [0, 255, 0, 255]);
    assert_eq!(session.finish().unwrap().error_count, 0);
}

fn enc_texs_rgba_2d(dest_a: u8, dest_b: u8, reg_u: u8, reg_v: u8, cbuf_word_off: u16) -> u64 {
    (0xD000u64 << 48)
        | (1u64 << 59)
        | (1u64 << 53)
        | (4u64 << 50)
        | (u64::from(cbuf_word_off & 0x1FFF) << 36)
        | (u64::from(dest_b) << 28)
        | (u64::from(reg_v) << 20)
        | PRED_PT
        | (u64::from(reg_u) << 8)
        | u64::from(dest_a)
}

fn vs_pos_uv() -> Vec<u8> {
    let hdr = MaxwellHeader::synthetic_vertex(&[(0, 0xF), (1, 0x3)], 0xF, &[(0, 0x3)]);
    build_stream(
        hdr,
        &[
            enc_ald(0, 0x80, 3), // R0..R3 = Generic0 (pos)
            enc_ald(4, 0x90, 1), // R4..R5 = Generic1.xy (uv)
            enc_ast(0, 0x70, 3), // Position = R0..R3
            enc_ast(4, 0x80, 1), // Generic0.xy = R4..R5
            enc_exit(),
        ],
    )
}

fn fs_sample_texs_slot0() -> Vec<u8> {
    let hdr =
        MaxwellHeader::synthetic_fragment(&[(0, [PixelImap::Perspective; 4])], 0x0000_000F, false);
    build_stream(
        hdr,
        &[
            enc_ipa(4, 32),                  // R4 = Generic0.x (u)
            enc_ipa(5, 33),                  // R5 = Generic0.y (v)
            enc_texs_rgba_2d(0, 2, 4, 5, 0), // R0..R3 = TEXS.2D(R4, R5, slot 0)
            enc_exit(),
        ],
    )
}

fn pos_uv_layout() -> Maxwell3dVertexLayout {
    Maxwell3dVertexLayout::single_stream(
        24,
        vec![
            Maxwell3dVertexAttribute {
                location: 0,
                binding: 0,
                format: Maxwell3dVertexFormat::Float4,
                offset: 0,
            },
            Maxwell3dVertexAttribute {
                location: 1,
                binding: 0,
                format: Maxwell3dVertexFormat::Float2,
                offset: 16,
            },
        ],
    )
}

#[test]
fn rtx_stage2_texs_2d_checkerboard_sampling_and_slot_replacement() {
    let mut session = new_session(16, 16, PixelFormat::Rgba8Unorm);
    session
        .clear_target(Some([0.0, 0.0, 0.0, 1.0]), Some(1.0))
        .unwrap();

    // 2x2 RGBA8 checkerboard: TL=Red, TR=Green, BL=Blue, BR=Yellow.
    let checker: [u8; 16] = [
        255, 0, 0, 255, 0, 255, 0, 255, // row 0 (v in [0, 0.5))
        0, 0, 255, 255, 255, 255, 0, 255, // row 1 (v in [0.5, 1])
    ];
    session
        .upload_texture_2d(
            ShaderStage::Fragment,
            0,
            &Maxwell3dTexture2dUpload {
                width: 2,
                height: 2,
                format: PixelFormat::Rgba8Unorm,
                pixels: &checker,
                sampler: Maxwell3dSamplerConfig {
                    min_filter: Maxwell3dFilter::Nearest,
                    mag_filter: Maxwell3dFilter::Nearest,
                    address_u: Maxwell3dAddressMode::ClampToEdge,
                    address_v: Maxwell3dAddressMode::ClampToEdge,
                    ..Maxwell3dSamplerConfig::default()
                },
            },
        )
        .unwrap();

    let vs = vs_pos_uv();
    let fs = fs_sample_texs_slot0();
    let layout = pos_uv_layout();
    let verts = encode_f32s(&[
        -1.0, -1.0, 0.0, 1.0, 0.0, 0.0, //
        1.0, -1.0, 0.0, 1.0, 1.0, 0.0, //
        1.0, 1.0, 0.0, 1.0, 1.0, 1.0, //
        -1.0, -1.0, 0.0, 1.0, 0.0, 0.0, //
        1.0, 1.0, 0.0, 1.0, 1.0, 1.0, //
        -1.0, 1.0, 0.0, 1.0, 0.0, 1.0, //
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
    session.draw_arrays(&desc, 6, 0).unwrap();

    let rgba = session.readback_rgba().unwrap();
    assert_eq!(pixel_at(&rgba, 16, 4, 4), [255, 0, 0, 255]);
    assert_eq!(pixel_at(&rgba, 16, 12, 4), [0, 255, 0, 255]);
    assert_eq!(pixel_at(&rgba, 16, 4, 12), [0, 0, 255, 255]);
    assert_eq!(pixel_at(&rgba, 16, 12, 12), [255, 255, 0, 255]);

    // Replace Fragment slot 0 with a 1x1 BGRA8 cyan texture -> RGBA [0, 255, 255, 255].
    let bgra_cyan: [u8; 4] = [255, 255, 0, 255];
    session
        .upload_texture_2d(
            ShaderStage::Fragment,
            0,
            &Maxwell3dTexture2dUpload {
                width: 1,
                height: 1,
                format: PixelFormat::Bgra8Unorm,
                pixels: &bgra_cyan,
                sampler: Maxwell3dSamplerConfig {
                    min_filter: Maxwell3dFilter::Linear,
                    mag_filter: Maxwell3dFilter::Linear,
                    address_u: Maxwell3dAddressMode::Repeat,
                    address_v: Maxwell3dAddressMode::MirroredRepeat,
                    ..Maxwell3dSamplerConfig::default()
                },
            },
        )
        .unwrap();
    session.draw_arrays(&desc, 6, 0).unwrap();
    assert_eq!(session.pipeline_cache_hits(), 1);
    let rgba2 = session.readback_rgba().unwrap();
    assert_eq!(pixel_at(&rgba2, 16, 8, 8), [0, 255, 255, 255]);

    let pipe = session
        .get_or_compile_pipeline(
            &vs,
            None,
            None,
            &fs,
            Maxwell3dTopology::TriangleList,
            &layout,
            DepthState::default(),
            StencilState::default(),
            &[BlendState::default()],
            &RasterizerState::default(),
        )
        .unwrap();
    let dbg = format!("{pipe:?}");
    assert!(
        dbg.contains("Maxwell3dVkPipeline")
            && dbg.contains("cbuf_count")
            && dbg.contains("tex2d_count: 1"),
        "unexpected pipeline debug format: {dbg}"
    );

    let report = session.finish().unwrap();
    assert_eq!(report.error_count, 0);
}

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
fn d1_d2_pipeline_key_normalizes_color_mask_and_device_limits_cap_textures() {
    let vs = vs_passthrough_pos();
    let fs = fs_solid_color(1.0, 0.0, 0.0, 1.0);
    let layout = pos_only_layout();
    let limits = test_device_limits();
    let cfg = viberden_shader::TranslateConfig::default();

    let key_rgba = compute_pipeline_key(
        &vs,
        &fs,
        &[MaxwellRtFormat::A8B8G8R8Unorm],
        MaxwellDepthFormat::D32SfloatS8Uint,
        Maxwell3dTopology::TriangleList,
        &layout,
        DepthState::default(),
        StencilState::default(),
        &[BlendState {
            color_write_mask: 0x0F,
            ..BlendState::default()
        }],
        &RasterizerState::default(),
        &limits,
        &cfg,
    )
    .unwrap();
    let key_all_bits = compute_pipeline_key(
        &vs,
        &fs,
        &[MaxwellRtFormat::A8B8G8R8Unorm],
        MaxwellDepthFormat::D32SfloatS8Uint,
        Maxwell3dTopology::TriangleList,
        &layout,
        DepthState::default(),
        StencilState::default(),
        &[BlendState {
            color_write_mask: 0xFF,
            ..BlendState::default()
        }],
        &RasterizerState::default(),
        &limits,
        &cfg,
    )
    .unwrap();
    let key_rgb_only = compute_pipeline_key(
        &vs,
        &fs,
        &[MaxwellRtFormat::A8B8G8R8Unorm],
        MaxwellDepthFormat::D32SfloatS8Uint,
        Maxwell3dTopology::TriangleList,
        &layout,
        DepthState::default(),
        StencilState::default(),
        &[BlendState {
            color_write_mask: 0x07,
            ..BlendState::default()
        }],
        &RasterizerState::default(),
        &limits,
        &cfg,
    )
    .unwrap();
    assert_eq!(key_rgba, key_all_bits);
    assert_eq!(key_all_bits.blend_states[0].color_write_mask, 0x0F);
    assert_ne!(key_rgba, key_rgb_only);

    let mut lim_a = test_device_limits();
    lim_a.max_per_stage_descriptor_samplers = 4;
    lim_a.max_per_stage_descriptor_sampled_images = 12;
    assert_eq!(lim_a.max_per_stage_combined_image_samplers(), 4);

    let mut lim_b = test_device_limits();
    lim_b.max_per_stage_descriptor_samplers = 12;
    lim_b.max_per_stage_descriptor_sampled_images = 6;
    assert_eq!(lim_b.max_per_stage_combined_image_samplers(), 6);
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
fn rt_format_vk_mapping_color_output_type_and_pixel_format_conversions() {
    use viberden_hw_spec::maxwell::{ALL_MAXWELL_RT_FORMATS, RenderTargetNumericClass};
    use viberden_shader::ColorOutputType;

    use super::formats::{
        color_output_type_for_rt, map_rt_format_to_vk, pixel_format_to_maxwell_rt,
    };

    for fmt in ALL_MAXWELL_RT_FORMATS {
        let vk_fmt = map_rt_format_to_vk(fmt);
        assert_ne!(vk_fmt, vk::Format::UNDEFINED, "unmapped {fmt:?}");
        let expected_out = match fmt.numeric() {
            RenderTargetNumericClass::Uint => ColorOutputType::Uint,
            RenderTargetNumericClass::Sint => ColorOutputType::Sint,
            _ => ColorOutputType::Float,
        };
        assert_eq!(color_output_type_for_rt(fmt), expected_out);
    }
    // Exact spot checks across all 54 variants / numeric & bit-width classes.
    assert_eq!(
        map_rt_format_to_vk(MaxwellRtFormat::R32G32B32A32Float),
        vk::Format::R32G32B32A32_SFLOAT
    );
    assert_eq!(
        map_rt_format_to_vk(MaxwellRtFormat::R32G32B32X32Uint),
        vk::Format::R32G32B32A32_UINT
    );
    assert_eq!(
        map_rt_format_to_vk(MaxwellRtFormat::R32G32B32X32Sint),
        vk::Format::R32G32B32A32_SINT
    );
    assert_eq!(
        map_rt_format_to_vk(MaxwellRtFormat::R16G16B16A16Float),
        vk::Format::R16G16B16A16_SFLOAT
    );
    assert_eq!(
        map_rt_format_to_vk(MaxwellRtFormat::A8R8G8B8Srgb),
        vk::Format::B8G8R8A8_SRGB
    );
    assert_eq!(
        map_rt_format_to_vk(MaxwellRtFormat::A8B8G8R8Uint),
        vk::Format::R8G8B8A8_UINT
    );
    assert_eq!(
        map_rt_format_to_vk(MaxwellRtFormat::B10G11R11Float),
        vk::Format::B10G11R11_UFLOAT_PACK32
    );
    assert_eq!(
        map_rt_format_to_vk(MaxwellRtFormat::R32Uint),
        vk::Format::R32_UINT
    );
    assert_eq!(
        map_rt_format_to_vk(MaxwellRtFormat::R32Sint),
        vk::Format::R32_SINT
    );
    assert_eq!(
        map_rt_format_to_vk(MaxwellRtFormat::R5G6B5Unorm),
        vk::Format::R5G6B5_UNORM_PACK16
    );
    assert_eq!(
        map_rt_format_to_vk(MaxwellRtFormat::R8Unorm),
        vk::Format::R8_UNORM
    );

    assert_eq!(
        pixel_format_to_maxwell_rt(PixelFormat::Rgba8Unorm),
        Ok(MaxwellRtFormat::A8B8G8R8Unorm)
    );
    assert_eq!(
        pixel_format_to_maxwell_rt(PixelFormat::Bgra8Unorm),
        Ok(MaxwellRtFormat::A8R8G8B8Unorm)
    );
    assert_eq!(
        pixel_format_to_maxwell_rt(PixelFormat::Rgb565Unorm),
        Err(VkBackendError::UnsupportedSwapchainFormat(
            PixelFormat::Rgb565Unorm
        ))
    );

    // Pipeline key distinguishes Float/Uint/Sint FS output types and rejects blend on integer RT.
    let vs = vs_passthrough_pos();
    let fs = fs_solid_color(1.0, 0.0, 0.0, 1.0);
    let layout = pos_only_layout();
    let limits = test_device_limits();
    let cfg = viberden_shader::TranslateConfig::default();
    let k_f = compute_pipeline_key(
        &vs,
        &fs,
        &[MaxwellRtFormat::A8B8G8R8Unorm],
        MaxwellDepthFormat::D32SfloatS8Uint,
        Maxwell3dTopology::TriangleList,
        &layout,
        DepthState::default(),
        StencilState::default(),
        &[BlendState::default()],
        &RasterizerState::default(),
        &limits,
        &cfg,
    )
    .unwrap();
    let k_u = compute_pipeline_key(
        &vs,
        &fs,
        &[MaxwellRtFormat::R32Uint],
        MaxwellDepthFormat::D32SfloatS8Uint,
        Maxwell3dTopology::TriangleList,
        &layout,
        DepthState::default(),
        StencilState::default(),
        &[BlendState::default()],
        &RasterizerState::default(),
        &limits,
        &cfg,
    )
    .unwrap();
    let k_s = compute_pipeline_key(
        &vs,
        &fs,
        &[MaxwellRtFormat::R32Sint],
        MaxwellDepthFormat::D32SfloatS8Uint,
        Maxwell3dTopology::TriangleList,
        &layout,
        DepthState::default(),
        StencilState::default(),
        &[BlendState::default()],
        &RasterizerState::default(),
        &limits,
        &cfg,
    )
    .unwrap();
    assert_ne!(k_f.fs_cache_key, k_u.fs_cache_key);
    assert_ne!(k_u.fs_cache_key, k_s.fs_cache_key);
    assert_eq!(
        compute_pipeline_key(
            &vs,
            &fs,
            &[MaxwellRtFormat::R32Uint],
            MaxwellDepthFormat::D32SfloatS8Uint,
            Maxwell3dTopology::TriangleList,
            &layout,
            DepthState::default(),
            StencilState::default(),
            &[BlendState::alpha_blend()],
            &RasterizerState::default(),
            &limits,
            &cfg,
        ),
        Err(VkBackendError::UnsupportedPacket("blend_on_integer_rt"))
    );
}

#[test]
fn compute_pipeline_key_rejects_dst_alpha_on_ignored_alpha_rt() {
    let vs = vs_passthrough_pos();
    let fs = fs_solid_color(1.0, 0.0, 0.0, 1.0);
    let layout = pos_only_layout();
    let limits = test_device_limits();
    let cfg = viberden_shader::TranslateConfig::default();
    for bad_blend in [
        BlendState {
            enable: true,
            src_color: BlendFactor::DstAlpha,
            ..BlendState::default()
        },
        BlendState {
            enable: true,
            src_color: BlendFactor::SrcAlphaSaturate,
            ..BlendState::default()
        },
        BlendState {
            enable: true,
            src_alpha: BlendFactor::DstColor,
            ..BlendState::default()
        },
        BlendState {
            enable: true,
            dst_alpha: BlendFactor::OneMinusDstColor,
            ..BlendState::default()
        },
    ] {
        assert_eq!(
            compute_pipeline_key(
                &vs,
                &fs,
                &[MaxwellRtFormat::X8B8G8R8Unorm],
                MaxwellDepthFormat::D32SfloatS8Uint,
                Maxwell3dTopology::TriangleList,
                &layout,
                DepthState::default(),
                StencilState::default(),
                &[bad_blend],
                &RasterizerState::default(),
                &limits,
                &cfg,
            ),
            Err(VkBackendError::UnsupportedPacket(
                "blend_dst_alpha_on_ignored_alpha_rt"
            ))
        );
    }
    // Color-equation DstColor/OneMinusDstColor reads RGB (not X alpha) and is allowed.
    assert!(
        compute_pipeline_key(
            &vs,
            &fs,
            &[MaxwellRtFormat::X8B8G8R8Unorm],
            MaxwellDepthFormat::D32SfloatS8Uint,
            Maxwell3dTopology::TriangleList,
            &layout,
            DepthState::default(),
            StencilState::default(),
            &[BlendState {
                enable: true,
                src_color: BlendFactor::DstColor,
                dst_color: BlendFactor::OneMinusDstColor,
                ..BlendState::default()
            }],
            &RasterizerState::default(),
            &limits,
            &cfg,
        )
        .is_ok()
    );
}

fn fs_const_u32_r0(val: u32) -> Vec<u8> {
    let mut out = Vec::from(MaxwellHeader::synthetic_fragment(&[], 0xF, false));
    out.extend_from_slice(&pack_bundles(&[
        enc_mov32i(0, val),
        enc_mov32i(1, 0),
        enc_mov32i(2, 0),
        enc_mov32i(3, 0),
        enc_exit(),
    ]));
    out
}

#[test]
fn rtx_typed_integer_rt_clear_draw_and_reconfigure_target() {
    use super::formats::Maxwell3dClearColor;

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
fn validate_rt_blend_support_and_dst_alpha_helpers() {
    assert_eq!(
        validate_rt_blend_support(false, MaxwellRtFormat::A8B8G8R8Unorm, false),
        Ok(())
    );
    assert_eq!(
        validate_rt_blend_support(true, MaxwellRtFormat::A8B8G8R8Unorm, true),
        Ok(())
    );
    assert_eq!(
        validate_rt_blend_support(true, MaxwellRtFormat::R32Uint, false),
        Ok(())
    );
    assert_eq!(
        validate_rt_blend_support(true, MaxwellRtFormat::A8B8G8R8Unorm, false),
        Err(VkBackendError::UnsupportedPacket(
            "unsupported_maxwell_rt_vk_blend_format"
        ))
    );

    let base = BlendState {
        enable: true,
        ..BlendState::default()
    };
    assert!(!blend_reads_dst_alpha(base));
    for factor in [BlendFactor::DstAlpha, BlendFactor::OneMinusDstAlpha] {
        assert!(blend_reads_dst_alpha(BlendState {
            src_color: factor,
            ..base
        }));
        assert!(blend_reads_dst_alpha(BlendState {
            dst_color: factor,
            ..base
        }));
        assert!(blend_reads_dst_alpha(BlendState {
            src_alpha: factor,
            ..base
        }));
        assert!(blend_reads_dst_alpha(BlendState {
            dst_alpha: factor,
            ..base
        }));
    }
    // Vulkan 1.3 §17.13: DstColor/OneMinusDstColor read Ad only in the alpha equation.
    for factor in [BlendFactor::DstColor, BlendFactor::OneMinusDstColor] {
        assert!(!blend_reads_dst_alpha(BlendState {
            src_color: factor,
            ..base
        }));
        assert!(!blend_reads_dst_alpha(BlendState {
            dst_color: factor,
            ..base
        }));
        assert!(blend_reads_dst_alpha(BlendState {
            src_alpha: factor,
            ..base
        }));
        assert!(blend_reads_dst_alpha(BlendState {
            dst_alpha: factor,
            ..base
        }));
    }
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
fn unit_w14_vertex_input_rate_and_instance_stream_bounds() {
    use super::vertex::{Maxwell3dVertexInputRate, validate_vertex_bounds};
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
fn rtx_w14_bounded_pipeline_pool_eviction_and_recompile() {
    let policies = PolicySet::resolve(&[], None).effective;
    let ctx_zero = VkHeadlessContext::new(&VkHeadlessConfig {
        require_validation: true,
        extra_instance_extensions: Vec::new(),
        extra_device_extensions: Vec::new(),
        device_name_filter: None,
    })
    .unwrap();
    let mut bad_cfg =
        Maxwell3dSessionConfig::from_policy_set(4, 4, PixelFormat::Rgba8Unorm, &policies);
    bad_cfg.max_compiled_pipelines = 0;
    assert!(matches!(
        Maxwell3dVkSession::new(ctx_zero, &bad_cfg),
        Err(VkBackendError::RecorderStateViolation(
            "zero_max_compiled_pipelines"
        ))
    ));

    let ctx = VkHeadlessContext::new(&VkHeadlessConfig {
        require_validation: true,
        extra_instance_extensions: Vec::new(),
        extra_device_extensions: Vec::new(),
        device_name_filter: None,
    })
    .unwrap();
    let mut cfg = Maxwell3dSessionConfig::from_policy_set(4, 4, PixelFormat::Rgba8Unorm, &policies);
    cfg.max_compiled_pipelines = 2;
    let mut session = Maxwell3dVkSession::new(ctx, &cfg).unwrap();
    session.clear_color([0.0, 0.0, 0.0, 1.0]).unwrap();

    let vs = vs_passthrough_pos();
    let fs_red = fs_solid_color(1.0, 0.0, 0.0, 1.0);
    let fs_green = fs_solid_color(0.0, 1.0, 0.0, 1.0);
    let fs_blue = fs_solid_color(0.0, 0.0, 1.0, 1.0);
    let layout = pos_only_layout();
    let verts = fullscreen_triangle_verts();
    let vbs = [(0, verts.as_slice())];
    let base_desc = Maxwell3dDrawDesc {
        vs_bytecode: &vs,
        gs_bytecode: None,
        fs_bytecode: &fs_red,
        topology: Maxwell3dTopology::TriangleList,
        vertex_layout: &layout,
        vertex_buffers: &vbs,
        cbufs: &[],
        viewport: Maxwell3dViewport::full_target(4, 4).unwrap(),
        scissor: Maxwell3dScissor::full_target(4, 4),
        depth_state: DepthState::default(),
        stencil_state: StencilState::default(),
        blend_state: BlendState::default(),
        rasterizer_state: RasterizerState::default(),
    };
    let desc_green = Maxwell3dDrawDesc {
        fs_bytecode: &fs_green,
        ..base_desc
    };
    let desc_blue = Maxwell3dDrawDesc {
        fs_bytecode: &fs_blue,
        ..base_desc
    };

    // 1) Compile red & green (cap = 2 -> no eviction yet).
    session.draw_arrays(&base_desc, 3, 0).unwrap();
    assert_eq!(session.pool.ready_pipeline_count(), 1);
    assert_eq!(session.pipelines_evicted(), 0);
    session.draw_arrays(&desc_green, 3, 0).unwrap();
    assert_eq!(session.pool.ready_pipeline_count(), 2);
    assert_eq!(session.pipelines_evicted(), 0);

    // 2) Touch red (LRU hit -> green is now oldest).
    session.draw_arrays(&base_desc, 3, 0).unwrap();
    assert_eq!(session.pipeline_cache_hits(), 1);
    assert_eq!(session.pipelines_evicted(), 0);

    // 3) Compile blue -> evicts green, retains red + blue.
    session.draw_arrays(&desc_blue, 3, 0).unwrap();
    assert_eq!(session.pool.ready_pipeline_count(), 2);
    assert_eq!(session.pipelines_evicted(), 1);

    // 4) Red is still cached (hit); green must recompile and evict blue.
    session.draw_arrays(&base_desc, 3, 0).unwrap();
    assert_eq!(session.pipeline_cache_hits(), 2);
    assert_eq!(session.pipelines_evicted(), 1);

    session.draw_arrays(&desc_green, 3, 0).unwrap();
    assert_eq!(session.pool.ready_pipeline_count(), 2);
    assert_eq!(session.pipelines_evicted(), 2);
    let rgba = session.readback_rgba().unwrap();
    assert_eq!(pixel_at(&rgba, 4, 2, 2), [0, 255, 0, 255]);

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
        &[MaxwellRtFormat::A8B8G8R8Unorm],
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
        &[MaxwellRtFormat::A8B8G8R8Unorm],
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
            &[MaxwellRtFormat::A8B8G8R8Unorm; 9],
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
            &[MaxwellRtFormat::A8B8G8R8Unorm; 2],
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
            &[MaxwellRtFormat::A8B8G8R8Unorm; 8],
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

#[test]
fn independent_blend_gating_enforces_identical_mrt_blends_when_disabled() {
    let vs = vs_passthrough_pos();
    let fs = fs_solid_color(1.0, 0.0, 0.0, 1.0);
    let layout = pos_only_layout();
    let cfg = viberden_shader::TranslateConfig::default();
    let mut limits_no_indep = test_device_limits();
    limits_no_indep.independent_blend = false;
    let limits_indep = test_device_limits();

    let fmts = [
        MaxwellRtFormat::A8B8G8R8Unorm,
        MaxwellRtFormat::A8B8G8R8Unorm,
    ];
    // 1) independent_blend = false ACCEPTS identical normalized blends, including disabled blends
    //    whose disabled-only fields differ (canonicalized identically).
    let disabled_a = BlendState {
        enable: false,
        src_color: BlendFactor::SrcAlpha,
        dst_color: BlendFactor::OneMinusSrcAlpha,
        color_op: BlendOp::Subtract,
        src_alpha: BlendFactor::DstAlpha,
        dst_alpha: BlendFactor::Zero,
        alpha_op: BlendOp::Max,
        color_write_mask: 0xFF, // upper bits masked to 0x0F
    };
    let disabled_b = BlendState {
        enable: false,
        src_color: BlendFactor::One,
        dst_color: BlendFactor::Zero,
        color_op: BlendOp::Add,
        src_alpha: BlendFactor::One,
        dst_alpha: BlendFactor::Zero,
        alpha_op: BlendOp::Add,
        color_write_mask: 0x0F,
    };
    assert!(
        compute_pipeline_key(
            &vs,
            &fs,
            &fmts,
            MaxwellDepthFormat::D32SfloatS8Uint,
            Maxwell3dTopology::TriangleList,
            &layout,
            DepthState::default(),
            StencilState::default(),
            &[disabled_a, disabled_b],
            &RasterizerState::default(),
            &limits_no_indep,
            &cfg,
        )
        .is_ok()
    );
    let alpha_a = BlendState::alpha_blend();
    let alpha_a_upper_bits = BlendState {
        color_write_mask: 0xFF,
        ..alpha_a
    };
    assert!(
        compute_pipeline_key(
            &vs,
            &fs,
            &fmts,
            MaxwellDepthFormat::D32SfloatS8Uint,
            Maxwell3dTopology::TriangleList,
            &layout,
            DepthState::default(),
            StencilState::default(),
            &[alpha_a, alpha_a_upper_bits],
            &RasterizerState::default(),
            &limits_no_indep,
            &cfg,
        )
        .is_ok()
    );

    // 2) independent_blend = false REJECTS distinct color_write_mask or distinct enabled blend ops/factors.
    let mask_b = BlendState {
        color_write_mask: 0x07,
        ..BlendState::default()
    };
    let alpha_diff_op = BlendState {
        color_op: BlendOp::Subtract,
        ..BlendState::alpha_blend()
    };
    for pair in [[BlendState::default(), mask_b], [alpha_a, alpha_diff_op]] {
        assert_eq!(
            compute_pipeline_key(
                &vs,
                &fs,
                &fmts,
                MaxwellDepthFormat::D32SfloatS8Uint,
                Maxwell3dTopology::TriangleList,
                &layout,
                DepthState::default(),
                StencilState::default(),
                &pair,
                &RasterizerState::default(),
                &limits_no_indep,
                &cfg,
            ),
            Err(VkBackendError::UnsupportedDeviceFeature(
                "maxwell3d_independent_blend_unsupported"
            ))
        );
        // 3) independent_blend = true ACCEPTS both identical and distinct per-RT blend states.
        assert!(
            compute_pipeline_key(
                &vs,
                &fs,
                &fmts,
                MaxwellDepthFormat::D32SfloatS8Uint,
                Maxwell3dTopology::TriangleList,
                &layout,
                DepthState::default(),
                StencilState::default(),
                &pair,
                &RasterizerState::default(),
                &limits_indep,
                &cfg,
            )
            .is_ok()
        );
    }
}

#[test]
fn rtx_w15_b2_no_independent_blend_canonicalizes_disabled_and_rejects_distinct() {
    let ctx = VkHeadlessContext::new_with_independent_blend(
        &VkHeadlessConfig {
            require_validation: true,
            extra_instance_extensions: Vec::new(),
            extra_device_extensions: Vec::new(),
            device_name_filter: None,
        },
        false,
    )
    .unwrap();
    assert!(!ctx.independent_blend_enabled());
    let cfg = Maxwell3dSessionConfig::from_policy_set(
        4,
        4,
        PixelFormat::Rgba8Unorm,
        &PolicySet::resolve(&[], None).effective,
    );
    let mut session = Maxwell3dVkSession::new(ctx, &cfg).unwrap();
    assert!(!session.device_limits.independent_blend);
    session
        .reconfigure_targets(
            4,
            4,
            &[
                MaxwellRtFormat::A8B8G8R8Unorm,
                MaxwellRtFormat::A8B8G8R8Unorm,
            ],
            None,
        )
        .unwrap();
    session.upload_color_target_raw_at(0, &[0u8; 64]).unwrap();
    session.upload_color_target_raw_at(1, &[0u8; 64]).unwrap();

    let vs = vs_passthrough_pos();
    let fs = fs_solid_color(1.0, 0.0, 0.0, 1.0);
    let layout = pos_only_layout();
    let verts = fullscreen_triangle_verts();
    let disabled_other = BlendState {
        enable: false,
        src_color: BlendFactor::SrcAlpha,
        dst_color: BlendFactor::OneMinusSrcAlpha,
        color_op: BlendOp::Subtract,
        ..BlendState::default()
    };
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
    // Canonicalized disabled blend states pass Vulkan validation (VUID-00605) even without independentBlend.
    session
        .draw_arrays_instanced_mrt(&desc, &[disabled_other], 3, 1, 0, 0)
        .unwrap();
    // Distinct color_write_mask fails closed before Vulkan pipeline creation.
    let distinct_mask = BlendState {
        color_write_mask: 0x07,
        ..BlendState::default()
    };
    assert_eq!(
        session.draw_arrays_instanced_mrt(&desc, &[distinct_mask], 3, 1, 0, 0),
        Err(VkBackendError::UnsupportedDeviceFeature(
            "maxwell3d_independent_blend_unsupported"
        ))
    );
    let report = session.finish().unwrap();
    assert_eq!(report.error_count, 0);
    assert_eq!(report.warning_count, 0);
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
        &[MaxwellRtFormat::A8B8G8R8Unorm],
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
        &[MaxwellRtFormat::A8B8G8R8Unorm],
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
        &[MaxwellRtFormat::A8B8G8R8Unorm],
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
fn resolve_pipeline_depth_contract_covers_emulation_and_discard() {
    let limits_native = test_device_limits();
    let limits_emulated = Maxwell3dDeviceLimits {
        d24_unorm_s8_supported: false,
        d32_sfloat_s8_supported: true,
        ..limits_native
    };
    let limits_none = Maxwell3dDeviceLimits {
        d24_unorm_s8_supported: false,
        d32_sfloat_s8_supported: false,
        ..limits_native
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
    let rs_discard = RasterizerState {
        rasterizer_discard_enable: true,
        ..rs_default
    };
    let rs_early_z = RasterizerState {
        mandated_early_z: true,
        ..rs_default
    };

    let preserved = viberden_policy::DepthD24EarlyZMode::EarlyZPreserved;
    assert_eq!(
        resolve_pipeline_depth_contract(
            MaxwellDepthFormat::D32SfloatS8Uint,
            &limits_native,
            ds_test,
            &rs_default,
            preserved,
        ),
        Ok((vk::Format::D32_SFLOAT_S8_UINT, false, false))
    );
    assert_eq!(
        resolve_pipeline_depth_contract(
            MaxwellDepthFormat::D24UnormS8Uint,
            &limits_native,
            ds_test,
            &rs_default,
            preserved,
        ),
        Ok((vk::Format::D24_UNORM_S8_UINT, false, false))
    );
    assert_eq!(
        resolve_pipeline_depth_contract(
            MaxwellDepthFormat::D24UnormS8Uint,
            &limits_emulated,
            ds_off,
            &rs_default,
            preserved,
        ),
        Ok((vk::Format::D32_SFLOAT_S8_UINT, true, false))
    );
    assert_eq!(
        resolve_pipeline_depth_contract(
            MaxwellDepthFormat::D24UnormS8Uint,
            &limits_emulated,
            ds_test,
            &rs_default,
            preserved,
        ),
        Ok((vk::Format::D32_SFLOAT_S8_UINT, true, true))
    );
    assert_eq!(
        resolve_pipeline_depth_contract(
            MaxwellDepthFormat::D24UnormS8Uint,
            &limits_emulated,
            ds_write,
            &rs_default,
            preserved,
        ),
        Ok((vk::Format::D32_SFLOAT_S8_UINT, true, true))
    );
    assert_eq!(
        resolve_pipeline_depth_contract(
            MaxwellDepthFormat::D24UnormS8Uint,
            &limits_emulated,
            ds_test,
            &rs_discard,
            preserved,
        ),
        Ok((vk::Format::D32_SFLOAT_S8_UINT, true, false))
    );
    assert_eq!(
        resolve_pipeline_depth_contract(
            MaxwellDepthFormat::D24UnormS8Uint,
            &limits_emulated,
            ds_test,
            &rs_early_z,
            preserved,
        ),
        Ok((vk::Format::D32_SFLOAT_S8_UINT, true, false))
    );
    assert_eq!(
        resolve_pipeline_depth_contract(
            MaxwellDepthFormat::D24UnormS8Uint,
            &limits_emulated,
            ds_write,
            &rs_early_z,
            preserved,
        ),
        Ok((vk::Format::D32_SFLOAT_S8_UINT, true, false))
    );
    assert_eq!(
        resolve_pipeline_depth_contract(
            MaxwellDepthFormat::D24UnormS8Uint,
            &limits_none,
            ds_test,
            &rs_default,
            preserved,
        ),
        Err(VkBackendError::UnsupportedDeviceFeature(
            "maxwell3d_depth_d24_format_unsupported"
        ))
    );
}

#[test]
fn resolve_pipeline_depth_contract_honors_depth_d24_early_z_policy() {
    use viberden_policy::DepthD24EarlyZMode;

    let limits_native = test_device_limits();
    let limits_emulated = Maxwell3dDeviceLimits {
        d24_unorm_s8_supported: false,
        d32_sfloat_s8_supported: true,
        ..limits_native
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
    let rs_discard = RasterizerState {
        rasterizer_discard_enable: true,
        mandated_early_z: true,
        ..rs_default
    };
    let rs_early_z = RasterizerState {
        mandated_early_z: true,
        ..rs_default
    };
    let fail_conflict = DepthD24EarlyZMode::FailOnConflict;

    // Native D24, depth off, rasterizer discard, or non-early-Z never conflict.
    assert_eq!(
        resolve_pipeline_depth_contract(
            MaxwellDepthFormat::D24UnormS8Uint,
            &limits_native,
            ds_test,
            &rs_early_z,
            fail_conflict,
        ),
        Ok((vk::Format::D24_UNORM_S8_UINT, false, false))
    );
    assert_eq!(
        resolve_pipeline_depth_contract(
            MaxwellDepthFormat::D24UnormS8Uint,
            &limits_emulated,
            ds_off,
            &rs_early_z,
            fail_conflict,
        ),
        Ok((vk::Format::D32_SFLOAT_S8_UINT, true, false))
    );
    assert_eq!(
        resolve_pipeline_depth_contract(
            MaxwellDepthFormat::D24UnormS8Uint,
            &limits_emulated,
            ds_test,
            &rs_default,
            fail_conflict,
        ),
        Ok((vk::Format::D32_SFLOAT_S8_UINT, true, true))
    );
    assert_eq!(
        resolve_pipeline_depth_contract(
            MaxwellDepthFormat::D24UnormS8Uint,
            &limits_emulated,
            ds_test,
            &rs_discard,
            fail_conflict,
        ),
        Ok((vk::Format::D32_SFLOAT_S8_UINT, true, false))
    );
    // Active emulated D24 + mandated_early_z fails closed under FailOnConflict.
    for ds in [ds_test, ds_write] {
        assert_eq!(
            resolve_pipeline_depth_contract(
                MaxwellDepthFormat::D24UnormS8Uint,
                &limits_emulated,
                ds,
                &rs_early_z,
                fail_conflict,
            ),
            Err(VkBackendError::UnsupportedDeviceFeature(
                "maxwell3d_mandated_early_z_conflict_on_emulated_d24"
            ))
        );
    }

    // Policy coherence: PolicySet::format_effective_log() matches Maxwell3dSessionConfig.
    let p_def = PolicySet::resolve(&[], None).effective;
    let cfg_def = Maxwell3dSessionConfig::from_policy_set(4, 4, PixelFormat::Rgba8Unorm, &p_def);
    assert_eq!(
        cfg_def.depth_d24_early_z,
        DepthD24EarlyZMode::EarlyZPreserved
    );
    assert!(
        p_def
            .format_effective_log()
            .contains("depth_d24_early_z=early_z_preserved")
    );
    let p_fail = PolicySet::resolve(&[], Some("depth_d24_early_z=fail_on_conflict")).effective;
    let cfg_fail = Maxwell3dSessionConfig::from_policy_set(4, 4, PixelFormat::Rgba8Unorm, &p_fail);
    assert_eq!(
        cfg_fail.depth_d24_early_z,
        DepthD24EarlyZMode::FailOnConflict
    );
    assert!(
        p_fail
            .format_effective_log()
            .contains("depth_d24_early_z=fail_on_conflict")
    );
}

#[test]
fn compute_pipeline_key_distinguishes_emulated_d24_and_fallback_log_dedups() {
    let vs = vs_passthrough_pos();
    let fs = fs_solid_color(1.0, 0.0, 0.0, 1.0);
    let layout = pos_only_layout();
    let tcfg = viberden_shader::TranslateConfig::default();

    let limits_native = test_device_limits();
    let limits_emulated = Maxwell3dDeviceLimits {
        d24_unorm_s8_supported: false,
        d32_sfloat_s8_supported: true,
        ..limits_native
    };
    let ds_off = DepthState::default();
    let ds_test = DepthState {
        test_enable: true,
        ..ds_off
    };
    let rs_default = RasterizerState::default();
    let rs_discard = RasterizerState {
        rasterizer_discard_enable: true,
        ..rs_default
    };

    // Stencil-only (test_enable=false, write_enable=false) STILL separates D32, D24-native,
    // and D24-emulated via `depth_emulated_via_d32`.
    let key_for = |fmt: MaxwellDepthFormat,
                   lim: &Maxwell3dDeviceLimits,
                   ds: DepthState,
                   rs: RasterizerState| {
        compute_pipeline_key(
            &vs,
            &fs,
            &[MaxwellRtFormat::A8B8G8R8Unorm],
            fmt,
            Maxwell3dTopology::TriangleList,
            &layout,
            ds,
            StencilState::default(),
            &[BlendState::default()],
            &rs,
            lim,
            &tcfg,
        )
        .unwrap()
    };
    let k32 = key_for(
        MaxwellDepthFormat::D32SfloatS8Uint,
        &limits_native,
        ds_off,
        rs_default,
    );
    let k24_native = key_for(
        MaxwellDepthFormat::D24UnormS8Uint,
        &limits_native,
        ds_off,
        rs_default,
    );
    let k24_emulated = key_for(
        MaxwellDepthFormat::D24UnormS8Uint,
        &limits_emulated,
        ds_off,
        rs_default,
    );
    assert!(!k32.depth_emulated_via_d32);
    assert!(!k24_native.depth_emulated_via_d32);
    assert!(k24_emulated.depth_emulated_via_d32);
    assert_ne!(k32, k24_native);
    assert_ne!(k32, k24_emulated);
    assert_ne!(k24_native, k24_emulated);
    // Stencil-only emulated does not quantize FragDepth, whereas active depth test/write does;
    // rasterizer discard suppresses quantization again.
    let k24_emul_depth = key_for(
        MaxwellDepthFormat::D24UnormS8Uint,
        &limits_emulated,
        ds_test,
        rs_default,
    );
    let k24_emul_discard = key_for(
        MaxwellDepthFormat::D24UnormS8Uint,
        &limits_emulated,
        ds_test,
        rs_discard,
    );
    assert_eq!(k24_emulated.fs_cache_key, k24_native.fs_cache_key);
    assert_ne!(k24_emul_depth.fs_cache_key, k24_native.fs_cache_key);
    assert_eq!(k24_emul_discard.fs_cache_key, k24_native.fs_cache_key);

    // Fallback log helper counts every emulated target creation while deduplicating log entries.
    let mut count = 0u64;
    let mut logs = Vec::new();
    record_depth_fallback_if_emulated(false, &mut count, &mut logs);
    assert_eq!(count, 0);
    assert_eq!(logs, Vec::<String>::new());
    record_depth_fallback_if_emulated(true, &mut count, &mut logs);
    record_depth_fallback_if_emulated(true, &mut count, &mut logs);
    assert_eq!(count, 2);
    assert_eq!(logs, vec![String::from(DEPTH_FALLBACK_D24_VIA_D32_LOG)]);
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
fn w19_rasterizer_extras_and_depth_bias_validators_gate_features() {
    use crate::maxwell_3d_state::{
        DepthBiasMode, DepthBiasParams, LogicOp, PolygonMode, PrimitiveRestartMode,
    };
    use viberden_policy::DepthD24EarlyZMode::{EarlyZPreserved, FailOnConflict};
    let mut limits = test_device_limits();
    let line_rs = RasterizerState {
        polygon_mode: PolygonMode::Line,
        ..RasterizerState::default()
    };
    assert!(validate_rasterizer_extras(Maxwell3dTopology::TriangleList, &line_rs, &limits).is_ok());
    let logic_rs = RasterizerState {
        logic_op: Some(LogicOp::Xor),
        ..RasterizerState::default()
    };
    assert!(
        validate_rasterizer_extras(Maxwell3dTopology::TriangleList, &logic_rs, &limits).is_ok()
    );
    let restart_rs = RasterizerState {
        primitive_restart_mode: PrimitiveRestartMode::Enabled,
        ..RasterizerState::default()
    };
    assert!(
        validate_rasterizer_extras(Maxwell3dTopology::TriangleStrip, &restart_rs, &limits).is_ok()
    );
    assert_eq!(
        validate_rasterizer_extras(Maxwell3dTopology::TriangleList, &restart_rs, &limits),
        Err(VkBackendError::RecorderStateViolation(
            "primitive_restart_non_strip_topology"
        ))
    );
    limits.extra_features = 0;
    assert_eq!(
        validate_rasterizer_extras(Maxwell3dTopology::TriangleList, &line_rs, &limits),
        Err(VkBackendError::UnsupportedDeviceFeature(
            "maxwell3d_fill_mode_non_solid_unsupported"
        ))
    );
    // Non-polygon topologies canonicalize polygon_mode to Fill, so they never require fillModeNonSolid.
    for non_poly in [
        Maxwell3dTopology::PointList,
        Maxwell3dTopology::LineList,
        Maxwell3dTopology::LineStrip,
    ] {
        assert!(
            validate_rasterizer_extras(non_poly, &line_rs, &limits).is_ok(),
            "non-polygon topology {non_poly:?} must ignore PolygonMode::Line"
        );
    }
    assert_eq!(
        validate_rasterizer_extras(Maxwell3dTopology::TriangleList, &logic_rs, &limits),
        Err(VkBackendError::UnsupportedDeviceFeature(
            "maxwell3d_logic_op_unsupported"
        ))
    );
    let bias = DepthBiasParams {
        constant_factor_bits: 2.0_f32.to_bits(),
        clamp_bits: 0.1_f32.to_bits(),
        slope_factor_bits: 1.0_f32.to_bits(),
    };
    assert_eq!(
        validate_depth_bias_params(DepthBiasMode::Enabled, bias, &limits),
        Err(VkBackendError::UnsupportedDeviceFeature(
            "maxwell3d_depth_bias_clamp_unsupported"
        ))
    );
    for nan_bias in [
        DepthBiasParams {
            constant_factor_bits: f32::NAN.to_bits(),
            clamp_bits: 0,
            slope_factor_bits: 0,
        },
        DepthBiasParams {
            constant_factor_bits: 0,
            clamp_bits: f32::NAN.to_bits(),
            slope_factor_bits: 0,
        },
        DepthBiasParams {
            constant_factor_bits: 0,
            clamp_bits: 0,
            slope_factor_bits: f32::NAN.to_bits(),
        },
    ] {
        assert_eq!(
            validate_depth_bias_params(DepthBiasMode::Enabled, nan_bias, &limits),
            Err(VkBackendError::RecorderStateViolation("invalid_depth_bias"))
        );
    }
    limits.extra_features = Maxwell3dDeviceLimits::FEAT_ALL_EXTRA;
    assert_eq!(
        validate_depth_bias_params(DepthBiasMode::Enabled, bias, &limits),
        Ok((2.0, 0.1, 1.0))
    );
    assert_eq!(
        validate_depth_bias_params(DepthBiasMode::Disabled, bias, &limits),
        Ok((0.0, 0.0, 0.0))
    );
    // D-Δ14-1 [D3]: depth bias on emulated D24 follows the DepthD24EarlyZ policy, and is always
    // allowed on native D24 and D32.
    let bias_rs = RasterizerState {
        depth_bias_mode: DepthBiasMode::Enabled,
        ..RasterizerState::default()
    };
    let mut emu_limits = test_device_limits();
    emu_limits.d24_unorm_s8_supported = false;
    emu_limits.depth_bias_force_unorm = false;
    let chk_bias = |fmt, lim, d24_mode| {
        resolve_pipeline_depth_contract(fmt, lim, DepthState::default(), &bias_rs, d24_mode)
    };
    assert_eq!(
        chk_bias(
            MaxwellDepthFormat::D24UnormS8Uint,
            &emu_limits,
            FailOnConflict
        ),
        Err(VkBackendError::UnsupportedDeviceFeature(
            "maxwell3d_depth_bias_unsupported_on_emulated_d24"
        ))
    );
    let native = test_device_limits();
    for (fmt, lim, mode) in [
        (
            MaxwellDepthFormat::D24UnormS8Uint,
            &emu_limits,
            EarlyZPreserved,
        ),
        (
            MaxwellDepthFormat::D32SfloatS8Uint,
            &emu_limits,
            FailOnConflict,
        ),
        (MaxwellDepthFormat::D24UnormS8Uint, &native, FailOnConflict),
    ] {
        assert!(chk_bias(fmt, lim, mode).is_ok(), "{fmt:?} {mode:?}");
    }

    // Live Maxwell3dDeviceLimits::from_context enables all 3 extra features on RTX.
    let ctx = VkHeadlessContext::new(&VkHeadlessConfig {
        require_validation: true,
        extra_instance_extensions: Vec::new(),
        extra_device_extensions: Vec::new(),
        device_name_filter: None,
    })
    .unwrap();
    let live_limits = Maxwell3dDeviceLimits::from_context(&ctx).unwrap();
    assert!(live_limits.fill_mode_non_solid());
    assert!(live_limits.depth_bias_clamp());
    assert!(live_limits.logic_op());
    assert_eq!(ctx.finish().unwrap().error_count, 0);
}

#[test]
fn w19_restart_bounds_and_swizzle_pipeline_key() {
    use crate::maxwell_3d_state::PrimitiveRestartMode;
    let limits = test_device_limits();
    // validate_indexed_vertex_bounds_with_restart handles U16 (0xFFFF) and U32 (u32::MAX) sentinels.
    let layout = Maxwell3dVertexLayout::single_stream(
        16,
        vec![Maxwell3dVertexAttribute {
            location: 0,
            binding: 0,
            format: Maxwell3dVertexFormat::Float4,
            offset: 0,
        }],
    );
    let vb = vec![0u8; 48]; // 3 vertices
    let u16_idx: Vec<u8> = [0u16, 1, 2, u16::MAX]
        .iter()
        .flat_map(|v| v.to_le_bytes())
        .collect();
    assert_eq!(
        validate_indexed_vertex_bounds_with_restart(
            &layout,
            &[(0, &vb)],
            &u16_idx,
            Maxwell3dIndexType::U16,
            0,
            4,
            0,
            0,
            1,
            PrimitiveRestartMode::Enabled,
        ),
        Ok(true)
    );
    assert_eq!(
        validate_indexed_vertex_bounds_with_restart(
            &layout,
            &[(0, &vb)],
            &u16_idx,
            Maxwell3dIndexType::U16,
            0,
            4,
            0,
            0,
            1,
            PrimitiveRestartMode::Disabled,
        ),
        Ok(false)
    );
    let u32_idx: Vec<u8> = [0u32, 1, 2, u32::MAX]
        .iter()
        .flat_map(|v| v.to_le_bytes())
        .collect();
    assert_eq!(
        validate_indexed_vertex_bounds_with_restart(
            &layout,
            &[(0, &vb)],
            &u32_idx,
            Maxwell3dIndexType::U32,
            0,
            4,
            0,
            0,
            1,
            PrimitiveRestartMode::Enabled,
        ),
        Ok(true)
    );
    assert_eq!(
        validate_indexed_vertex_bounds_with_restart(
            &layout,
            &[(0, &vb)],
            &u32_idx,
            Maxwell3dIndexType::U32,
            0,
            4,
            0,
            0,
            1,
            PrimitiveRestartMode::Disabled,
        ),
        Ok(false)
    );

    // compute_pipeline_key distinguishes viewport_swizzle and convert_depth_mode_minus_one_to_one.
    let vs = build_stream(
        MaxwellHeader::synthetic_vertex(&[(0, 0xF)], 0xF, &[]),
        &[enc_exit()],
    );
    let fs = build_stream(
        MaxwellHeader::synthetic_fragment(&[], 0xF, false),
        &[enc_exit()],
    );
    let tcfg = viberden_shader::TranslateConfig::default();
    let k_base = compute_pipeline_key(
        &vs,
        &fs,
        &[MaxwellRtFormat::A8B8G8R8Unorm],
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
    let k_swiz = compute_pipeline_key(
        &vs,
        &fs,
        &[MaxwellRtFormat::A8B8G8R8Unorm],
        MaxwellDepthFormat::D32SfloatS8Uint,
        Maxwell3dTopology::TriangleList,
        &layout,
        DepthState::default(),
        StencilState::default(),
        &[BlendState::default()],
        &RasterizerState {
            viewport_swizzle: viberden_shader::ViewportSwizzle::from_maxwell_raw(0x6430),
            ..RasterizerState::default()
        },
        &limits,
        &tcfg,
    )
    .unwrap();
    let k_depth = compute_pipeline_key(
        &vs,
        &fs,
        &[MaxwellRtFormat::A8B8G8R8Unorm],
        MaxwellDepthFormat::D32SfloatS8Uint,
        Maxwell3dTopology::TriangleList,
        &layout,
        DepthState::default(),
        StencilState::default(),
        &[BlendState::default()],
        &RasterizerState {
            convert_depth_mode_minus_one_to_one: true,
            ..RasterizerState::default()
        },
        &limits,
        &tcfg,
    )
    .unwrap();
    assert_ne!(k_base.vs_cache_key, k_swiz.vs_cache_key);
    assert_ne!(k_base.vs_cache_key, k_depth.vs_cache_key);
    assert_ne!(k_swiz.vs_cache_key, k_depth.vs_cache_key);
}

#[test]
fn w19_non_polygon_topology_canonicalizes_polygon_mode_in_pipeline_key() {
    let vs = build_stream(
        MaxwellHeader::synthetic_vertex(&[(0, 0xF)], 0xF, &[]),
        &[enc_exit()],
    );
    let fs = build_stream(
        MaxwellHeader::synthetic_fragment(&[], 0xF, false),
        &[enc_exit()],
    );
    let layout = Maxwell3dVertexLayout::default();
    let limits = test_device_limits();
    let tcfg = viberden_shader::TranslateConfig::default();
    // Non-polygon topologies canonicalize polygon_mode to Fill in Maxwell3dPipelineKey.
    let k_pt_fill = compute_pipeline_key(
        &vs,
        &fs,
        &[MaxwellRtFormat::A8B8G8R8Unorm],
        MaxwellDepthFormat::D32SfloatS8Uint,
        Maxwell3dTopology::PointList,
        &layout,
        DepthState::default(),
        StencilState::default(),
        &[BlendState::default()],
        &RasterizerState::default(),
        &limits,
        &tcfg,
    )
    .unwrap();
    let k_pt_line = compute_pipeline_key(
        &vs,
        &fs,
        &[MaxwellRtFormat::A8B8G8R8Unorm],
        MaxwellDepthFormat::D32SfloatS8Uint,
        Maxwell3dTopology::PointList,
        &layout,
        DepthState::default(),
        StencilState::default(),
        &[BlendState::default()],
        &RasterizerState {
            polygon_mode: crate::maxwell_3d_state::PolygonMode::Line,
            ..RasterizerState::default()
        },
        &limits,
        &tcfg,
    )
    .unwrap();
    assert_eq!(k_pt_fill, k_pt_line);
}

#[test]
fn w20a_depth_clamp_feature_gate_lower_left_key_and_depth_bounds_normalization() {
    let vs = build_stream(
        MaxwellHeader::synthetic_vertex(&[(0, 0xF)], 0xF, &[]),
        &[enc_exit()],
    );
    let fs = build_stream(
        MaxwellHeader::synthetic_fragment(&[], 0xF, false),
        &[enc_exit()],
    );
    let layout = Maxwell3dVertexLayout::default();
    let limits = test_device_limits();
    let mut limits_no_clamp = limits;
    limits_no_clamp.extra_features &= !Maxwell3dDeviceLimits::FEAT_DEPTH_CLAMP;
    assert!(limits.depth_clamp());
    assert!(!limits_no_clamp.depth_clamp());
    let tcfg = viberden_shader::TranslateConfig::default();

    // 1) depth_clamp_enable fails closed when device lacks features.depthClamp.
    let rs_clamp = RasterizerState {
        depth_clamp_enable: true,
        ..RasterizerState::default()
    };
    assert_eq!(
        compute_pipeline_key(
            &vs,
            &fs,
            &[MaxwellRtFormat::A8B8G8R8Unorm],
            MaxwellDepthFormat::D32SfloatS8Uint,
            Maxwell3dTopology::TriangleList,
            &layout,
            DepthState::default(),
            StencilState::default(),
            &[BlendState::default()],
            &rs_clamp,
            &limits_no_clamp,
            &tcfg,
        ),
        Err(VkBackendError::UnsupportedDeviceFeature(
            "maxwell3d_depth_clamp_unsupported"
        ))
    );

    let k_base = compute_pipeline_key(
        &vs,
        &fs,
        &[MaxwellRtFormat::A8B8G8R8Unorm],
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
    let k_clamp = compute_pipeline_key(
        &vs,
        &fs,
        &[MaxwellRtFormat::A8B8G8R8Unorm],
        MaxwellDepthFormat::D32SfloatS8Uint,
        Maxwell3dTopology::TriangleList,
        &layout,
        DepthState::default(),
        StencilState::default(),
        &[BlendState::default()],
        &rs_clamp,
        &limits,
        &tcfg,
    )
    .unwrap();
    assert_ne!(k_base, k_clamp);

    // 2) lower_left_frag_coord_height_bits enters fs_cache_key.
    let k_ll = compute_pipeline_key(
        &vs,
        &fs,
        &[MaxwellRtFormat::A8B8G8R8Unorm],
        MaxwellDepthFormat::D32SfloatS8Uint,
        Maxwell3dTopology::TriangleList,
        &layout,
        DepthState::default(),
        StencilState::default(),
        &[BlendState::default()],
        &RasterizerState {
            lower_left_frag_coord_height_bits: Some(480.0_f32.to_bits()),
            ..RasterizerState::default()
        },
        &limits,
        &tcfg,
    )
    .unwrap();
    assert_ne!(k_base.fs_cache_key, k_ll.fs_cache_key);

    // 3) D-W18-3: DepthState with !bounds_test_enable normalizes min/max bounds bits in key.
    let ds_stale = DepthState {
        bounds_test_enable: false,
        min_depth_bounds_bits: f32::NAN.to_bits(),
        max_depth_bounds_bits: 0.75_f32.to_bits(),
        ..DepthState::default()
    };
    let k_stale = compute_pipeline_key(
        &vs,
        &fs,
        &[MaxwellRtFormat::A8B8G8R8Unorm],
        MaxwellDepthFormat::D32SfloatS8Uint,
        Maxwell3dTopology::TriangleList,
        &layout,
        ds_stale,
        StencilState::default(),
        &[BlendState::default()],
        &RasterizerState::default(),
        &limits,
        &tcfg,
    )
    .unwrap();
    assert_eq!(k_base, k_stale);

    // 4) [B1] D-Δ14-1 emulated D24 + depthClampEnable quantizes vk_vp.min_depth/max_depth.
    let raw_vp = vk::Viewport {
        x: 1.0,
        y: 2.0,
        width: 4.0,
        height: 8.0,
        min_depth: 0.3125_f32, // 0x3EA0_0000 -> quantizes to 0x3EA0_0001
        max_depth: 0.4375_f32, // 0x3EE0_0000 -> quantizes to 0x3EE0_0001
    };
    let q_vp = effective_vk_viewport_for_depth_clamp(raw_vp, true, true);
    assert_eq!(q_vp.x, 1.0);
    assert_eq!(q_vp.y, 2.0);
    assert_eq!(q_vp.width, 4.0);
    assert_eq!(q_vp.height, 8.0);
    assert_eq!(q_vp.min_depth.to_bits(), 0x3EA0_0001);
    assert_eq!(q_vp.max_depth.to_bits(), 0x3EE0_0001);
    for (emu, clamp) in [(false, true), (true, false), (false, false)] {
        let unq = effective_vk_viewport_for_depth_clamp(raw_vp, emu, clamp);
        assert_eq!(unq.min_depth.to_bits(), 0.3125_f32.to_bits());
        assert_eq!(unq.max_depth.to_bits(), 0.4375_f32.to_bits());
    }
}

#[test]
fn w22_all_hw_spec_formats_map_deterministically_to_vk_or_unsupported() {
    use viberden_hw_spec::maxwell::{
        ALL_KNOWN_TEXTURE_FORMATS, ALL_MAXWELL_RT_FORMATS, ALL_MAXWELL_ZETA_FORMATS, ComponentType,
        MaxwellFormatAspect, MaxwellZetaFormat, TextureFormat,
    };

    use super::formats::{
        UnsupportedHostFormatReason, map_rt_format_to_vk, map_tic_format_to_vk,
        map_zeta_format_to_host_depth,
    };
    use crate::maxwell_3d_state::resolve_host_depth_vk_format;

    // 1) Every Maxwell RT format in viberden-hw-spec maps to a concrete non-UNDEFINED VkFormat.
    for fmt in ALL_MAXWELL_RT_FORMATS {
        let vk_fmt = map_rt_format_to_vk(fmt);
        assert_ne!(vk_fmt, vk::Format::UNDEFINED, "unmapped RT {fmt:?}");
        let info = fmt.format_info();
        assert_eq!(info.aspect, MaxwellFormatAspect::Color);
        assert_eq!(info.bytes_per_block, fmt.bytes_per_pixel());
        assert!(!info.is_compressed);
    }

    // 2) Every Maxwell Zeta format in viberden-hw-spec maps to either a concrete VkFormat
    //    (via MaxwellDepthFormat) or an explicit UnsupportedHostFormatReason.
    let mut supported_zeta = 0usize;
    let mut unsupported_zeta = 0usize;
    for fmt in ALL_MAXWELL_ZETA_FORMATS {
        let info = fmt.format_info();
        assert_eq!(info.bytes_per_block, fmt.bytes_per_pixel());
        match map_zeta_format_to_host_depth(fmt) {
            Ok(host_depth) => {
                let (vk_fmt, emulated) =
                    resolve_host_depth_vk_format(host_depth, true, true).unwrap();
                assert_ne!(vk_fmt, vk::Format::UNDEFINED, "unmapped Zeta {fmt:?}");
                assert!(!emulated);
                supported_zeta += 1;
            }
            Err(UnsupportedHostFormatReason::ZetaFormatNotImplemented) => {
                assert!(matches!(
                    fmt,
                    MaxwellZetaFormat::Z16Unorm
                        | MaxwellZetaFormat::X8Z24Unorm
                        | MaxwellZetaFormat::V8Z24Unorm
                ));
                unsupported_zeta += 1;
            }
            Err(other) => panic!("unexpected reason for Zeta {fmt:?}: {other:?}"),
        }
    }
    assert_eq!(supported_zeta, 8);
    assert_eq!(unsupported_zeta, 0);

    // 3) Every catalogued TIC TextureFormat in viberden-hw-spec carries format_info and maps
    //    deterministically to either a concrete VkFormat or TicFormatNotImplemented.
    let mut supported_tic = 0usize;
    let mut unsupported_tic = 0usize;
    for fmt in ALL_KNOWN_TEXTURE_FORMATS {
        assert!(
            fmt.format_info().is_some(),
            "missing format_info for {fmt:?}"
        );
        match map_tic_format_to_vk(fmt, [ComponentType::Unorm; 4], false) {
            Ok(vk_fmt) => {
                assert_ne!(vk_fmt, vk::Format::UNDEFINED);
                supported_tic += 1;
            }
            Err(UnsupportedHostFormatReason::TicFormatNotImplemented) => {
                assert_ne!(fmt, TextureFormat::A8B8G8R8);
                unsupported_tic += 1;
            }
            Err(other) => panic!("unexpected reason for TIC {fmt:?}: {other:?}"),
        }
        // Invalid format/component combos fail closed deterministically.
        assert_eq!(
            map_tic_format_to_vk(fmt, [ComponentType::Unorm; 4], true),
            match fmt {
                TextureFormat::A8B8G8R8 => Ok(vk::Format::R8G8B8A8_SRGB),
                f if is_astc_2d_tic_format(f) => Ok(vk::Format::R8G8B8A8_SRGB),
                TextureFormat::DXT1 => Ok(vk::Format::BC1_RGBA_SRGB_BLOCK),
                TextureFormat::DXT23 => Ok(vk::Format::BC2_SRGB_BLOCK),
                TextureFormat::DXT45 => Ok(vk::Format::BC3_SRGB_BLOCK),
                TextureFormat::BC7U => Ok(vk::Format::BC7_SRGB_BLOCK),
                _ => Err(UnsupportedHostFormatReason::TicFormatNotImplemented),
            }
        );
    }
    assert!(
        supported_tic >= 14,
        "expected >=14 UNORM/BC/depth TIC formats"
    );
    assert!(unsupported_tic > 0);
    // Spot-check BC1-BC7, SNORM/FLOAT, depth, and fail-closed integer/packed formats.
    assert_eq!(
        map_tic_format_to_vk(TextureFormat::DXT1, [ComponentType::Unorm; 4], false),
        Ok(vk::Format::BC1_RGBA_UNORM_BLOCK)
    );
    assert_eq!(
        map_tic_format_to_vk(TextureFormat::DXT23, [ComponentType::Unorm; 4], false),
        Ok(vk::Format::BC2_UNORM_BLOCK)
    );
    assert_eq!(
        map_tic_format_to_vk(TextureFormat::DXT45, [ComponentType::Unorm; 4], false),
        Ok(vk::Format::BC3_UNORM_BLOCK)
    );
    assert_eq!(
        map_tic_format_to_vk(TextureFormat::DXN1, [ComponentType::Snorm; 4], false),
        Ok(vk::Format::BC4_SNORM_BLOCK)
    );
    assert_eq!(
        map_tic_format_to_vk(TextureFormat::DXN2, [ComponentType::Snorm; 4], false),
        Ok(vk::Format::BC5_SNORM_BLOCK)
    );
    assert_eq!(
        map_tic_format_to_vk(TextureFormat::BC6H_SF16, [ComponentType::Float; 4], false),
        Ok(vk::Format::BC6H_SFLOAT_BLOCK)
    );
    assert_eq!(
        map_tic_format_to_vk(TextureFormat::BC6H_UF16, [ComponentType::Float; 4], false),
        Ok(vk::Format::BC6H_UFLOAT_BLOCK)
    );
    assert_eq!(
        map_tic_format_to_vk(TextureFormat::BC7U, [ComponentType::Unorm; 4], false),
        Ok(vk::Format::BC7_UNORM_BLOCK)
    );
    assert_eq!(
        map_tic_format_to_vk(
            TextureFormat::R32G32B32A32,
            [ComponentType::Float; 4],
            false
        ),
        Ok(vk::Format::R32G32B32A32_SFLOAT)
    );
    assert_eq!(
        map_tic_format_to_vk(TextureFormat::B10G11R11, [ComponentType::Float; 4], false),
        Ok(vk::Format::B10G11R11_UFLOAT_PACK32)
    );
    assert_eq!(
        map_tic_format_to_vk(TextureFormat::E5B9G9R9, [ComponentType::Float; 4], false),
        Ok(vk::Format::E5B9G9R9_UFLOAT_PACK32)
    );
    assert_eq!(
        map_tic_format_to_vk(TextureFormat::A8B8G8R8, [ComponentType::Float; 4], false),
        Err(UnsupportedHostFormatReason::TicFormatNotImplemented)
    );
    assert!(is_bc_vk_format(vk::Format::BC1_RGBA_UNORM_BLOCK));
    assert!(is_bc_vk_format(vk::Format::BC7_SRGB_BLOCK));
    assert!(!is_bc_vk_format(vk::Format::R8G8B8A8_UNORM));
    assert_eq!(
        tic_format_aspect(TextureFormat::R32),
        vk::ImageAspectFlags::COLOR
    );
    assert_eq!(
        tic_format_aspect(TextureFormat::Z32),
        vk::ImageAspectFlags::DEPTH
    );
    assert_eq!(
        tic_format_aspect(TextureFormat::Z16),
        vk::ImageAspectFlags::DEPTH
    );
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
fn w22c_map_tic_format_exhaustive_and_validate_upload() {
    use super::formats::map_tic_format_to_vk;
    use viberden_hw_spec::maxwell::{ComponentType, TextureFormat};

    let u = ComponentType::Unorm;
    let s = ComponentType::Snorm;
    let f = ComponentType::Float;
    let ui = ComponentType::Uint;
    let si = ComponentType::Sint;
    // Exhaustive table-driven check of supported map_tic_format_to_vk arms
    // (UNORM/SNORM/UINT/SINT/FLOAT/sRGB/depth/BC).
    let tic_cases: [(u8, [ComponentType; 4], bool, vk::Format); 48] = [
        (0x08, [s, s, s, s], false, vk::Format::R8G8B8A8_SNORM),
        (0x08, [ui, ui, ui, ui], false, vk::Format::R8G8B8A8_UINT),
        (0x08, [si, si, si, si], false, vk::Format::R8G8B8A8_SINT),
        (0x07, [u, u, u, u], false, vk::Format::R8G8B8A8_UNORM),
        (0x07, [u, u, u, u], true, vk::Format::R8G8B8A8_SRGB),
        (0x07, [s, s, s, s], false, vk::Format::R8G8B8A8_SNORM),
        (0x07, [ui, ui, ui, ui], false, vk::Format::R8G8B8A8_UINT),
        (0x07, [si, si, si, si], false, vk::Format::R8G8B8A8_SINT),
        (0x1D, [u, u, u, u], false, vk::Format::R8_UNORM),
        (0x1D, [s, s, s, s], false, vk::Format::R8_SNORM),
        (0x1D, [ui, ui, ui, ui], false, vk::Format::R8_UINT),
        (0x1D, [si, si, si, si], false, vk::Format::R8_SINT),
        (0x18, [u, u, u, u], false, vk::Format::R8G8_UNORM),
        (0x18, [s, s, s, s], false, vk::Format::R8G8_SNORM),
        (0x18, [ui, ui, ui, ui], false, vk::Format::R8G8_UINT),
        (0x18, [si, si, si, si], false, vk::Format::R8G8_SINT),
        (0x15, [u, u, u, u], false, vk::Format::B5G6R5_UNORM_PACK16),
        (0x1B, [u, u, u, u], false, vk::Format::R16_UNORM),
        (0x1B, [s, s, s, s], false, vk::Format::R16_SNORM),
        (0x1B, [ui, ui, ui, ui], false, vk::Format::R16_UINT),
        (0x1B, [si, si, si, si], false, vk::Format::R16_SINT),
        (0x1B, [f, f, f, f], false, vk::Format::R16_SFLOAT),
        (0x0C, [u, u, u, u], false, vk::Format::R16G16_UNORM),
        (0x0C, [s, s, s, s], false, vk::Format::R16G16_SNORM),
        (0x0C, [ui, ui, ui, ui], false, vk::Format::R16G16_UINT),
        (0x0C, [si, si, si, si], false, vk::Format::R16G16_SINT),
        (0x0C, [f, f, f, f], false, vk::Format::R16G16_SFLOAT),
        (0x03, [u, u, u, u], false, vk::Format::R16G16B16A16_UNORM),
        (0x03, [s, s, s, s], false, vk::Format::R16G16B16A16_SNORM),
        (0x03, [ui, ui, ui, ui], false, vk::Format::R16G16B16A16_UINT),
        (0x03, [si, si, si, si], false, vk::Format::R16G16B16A16_SINT),
        (0x03, [f, f, f, f], false, vk::Format::R16G16B16A16_SFLOAT),
        (0x0F, [f, f, f, f], false, vk::Format::R32_SFLOAT),
        (0x0F, [ui, ui, ui, ui], false, vk::Format::R32_UINT),
        (0x0F, [si, si, si, si], false, vk::Format::R32_SINT),
        (0x04, [f, f, f, f], false, vk::Format::R32G32_SFLOAT),
        (0x04, [ui, ui, ui, ui], false, vk::Format::R32G32_UINT),
        (0x04, [si, si, si, si], false, vk::Format::R32G32_SINT),
        (0x01, [ui, ui, ui, ui], false, vk::Format::R32G32B32A32_UINT),
        (0x01, [si, si, si, si], false, vk::Format::R32G32B32A32_SINT),
        (
            0x09,
            [u, u, u, u],
            false,
            vk::Format::A2B10G10R10_UNORM_PACK32,
        ),
        (
            0x09,
            [ui, ui, ui, ui],
            false,
            vk::Format::A2B10G10R10_UINT_PACK32,
        ),
        (0x2F, [f, f, f, f], false, vk::Format::D32_SFLOAT),
        (0x2F, [f, ui, ui, ui], false, vk::Format::D32_SFLOAT),
        (0x05, [f, ui, u, u], false, vk::Format::D32_SFLOAT),
        (0x30, [f, ui, u, u], false, vk::Format::D32_SFLOAT),
        (0x0D, [u, ui, u, u], false, vk::Format::D32_SFLOAT),
        (0x0E, [ui, u, u, u], false, vk::Format::D32_SFLOAT),
    ];
    for (raw, ct, srgb, exp) in tic_cases {
        let tf = TextureFormat::from_raw(u32::from(raw)).unwrap();
        assert_eq!(map_tic_format_to_vk(tf, ct, srgb), Ok(exp));
        if !(srgb || raw == 0x07 && matches!(ct[0], ComponentType::Unorm)) {
            assert!(map_tic_format_to_vk(tf, ct, true).is_err());
        }
    }
    assert_eq!(
        map_tic_format_to_vk(TextureFormat::Z16, [u, u, u, u], false),
        Ok(vk::Format::D16_UNORM)
    );
    assert_eq!(
        map_tic_format_to_vk(TextureFormat::Z16, [u, ui, ui, ui], false),
        Ok(vk::Format::D16_UNORM)
    );
    // Fail closed on mixed component_types, unverified 16-bit packed formats (0x14, 0x12),
    // and invalid component type pairings.
    for (tf, ct) in [
        (TextureFormat::A8B8G8R8, [u, s, u, u]),
        (TextureFormat::G8R8, [u, s, u, u]),
        (TextureFormat::R16G16, [f, u, f, f]),
        (TextureFormat::R16G16B16A16, [u, u, u, s]),
        (TextureFormat::R32, [u, u, u, u]),
        (TextureFormat::R32G32, [s, s, s, s]),
        (TextureFormat::A2B10G10R10, [si, si, si, si]),
        (TextureFormat::B5G6R5, [u, u, s, u]),
        (TextureFormat::A1B5G5R5, [u, u, u, u]),
        (TextureFormat::A4B4G4R4, [u, u, u, u]),
        (TextureFormat::DXT1, [u, u, u, s]),
        (TextureFormat::DXT23, [u, s, u, u]),
        (TextureFormat::DXT23, [s, s, s, s]),
        (TextureFormat::DXT45, [u, s, u, u]),
        (TextureFormat::DXT45, [s, s, s, s]),
        (TextureFormat::DXN1, [u, s, u, u]),
        (TextureFormat::DXN2, [u, s, u, u]),
        (TextureFormat::BC6H_SF16, [f, f, u, f]),
        (TextureFormat::BC6H_UF16, [f, u, f, f]),
        (TextureFormat::BC7U, [u, s, u, u]),
        (TextureFormat::Z24S8, [u, ui, ui, ui]),
        (TextureFormat::S8Z24, [ui, u, ui, ui]),
        (TextureFormat::ZF32_X24S8, [ui, ui, ui, ui]),
        (TextureFormat::Z32, [f, s, ui, ui]),
        (TextureFormat::Z16, [u, s, ui, ui]),
        (TextureFormat::B10G11R11, [f, f, u, f]),
        (TextureFormat::E5B9G9R9, [f, f, u, f]),
    ] {
        assert!(
            map_tic_format_to_vk(tf, ct, false).is_err(),
            "{tf:?} {ct:?} must fail closed"
        );
    }
    assert!(map_tic_format_to_vk(TextureFormat::B10G11R11, [f; 4], true).is_err());
    assert!(map_tic_format_to_vk(TextureFormat::E5B9G9R9, [f; 4], true).is_err());
    assert_eq!(
        map_tic_format_to_vk(TextureFormat::DXN1, [u; 4], false),
        Ok(vk::Format::BC4_UNORM_BLOCK)
    );
    assert_eq!(
        map_tic_format_to_vk(TextureFormat::DXN2, [u; 4], false),
        Ok(vk::Format::BC5_UNORM_BLOCK)
    );
}

#[test]
fn w22c_validate_texture_upload_preconditions_and_caps() {
    let mut lim = Maxwell3dDeviceLimits::from_vk_limits(
        &vk::PhysicalDeviceLimits {
            max_image_dimension1_d: 4096,
            max_image_dimension2_d: 4096,
            max_image_dimension3_d: 256,
            max_image_dimension_cube: 4096,
            max_image_array_layers: 256,
            ..vk::PhysicalDeviceLimits::default()
        },
        true,
        true,
        true,
        DepthFormatSupport {
            d24_unorm_s8: true,
            d32_sfloat_s8: true,
        },
        Maxwell3dDeviceLimits::FEAT_TEXTURE_COMPRESSION_BC
            | Maxwell3dDeviceLimits::FEAT_SAMPLER_ANISOTROPY
            | Maxwell3dDeviceLimits::FEAT_IMAGE_CUBE_ARRAY
            | Maxwell3dDeviceLimits::FEAT_SHADER_IMAGE_GATHER_EXTENDED,
    );
    lim.sampler_mirror_clamp_to_edge = true;
    // validate_texture_upload checks every precondition and BC / CubeArray / MirrorClampToEdge / 2DMs gates.
    let px = [0u8; 4];
    let reg: Arc<[Maxwell3dMipCopyRegion]> = Arc::from([Maxwell3dMipCopyRegion {
        mip_level: 0,
        width: 1,
        height: 1,
        depth: 1,
        buffer_offset: 0,
        buffer_row_length: 0,
        buffer_image_height: 0,
    }]);
    let base_up = Maxwell3dTextureUpload {
        is_texel_buffer: false,
        vk_format: vk::Format::R8G8B8A8_UNORM,
        is_bc: false,
        aspect: vk::ImageAspectFlags::COLOR,
        target: viberden_shader::TexTarget::Color2D,
        width: 1,
        height: 1,
        depth: 1,
        array_layers: 1,
        mip_levels: 1,
        swizzle: [vk::ComponentSwizzle::IDENTITY; 4],
        mip_regions: reg,
        sampler: Maxwell3dSamplerConfig::default(),
        data: &px,
        astc_gpu_block_dims: None,
    };
    let val = Maxwell3dVkSession::validate_texture_upload;
    assert!(val(ShaderStage::Fragment, 0, &base_up, &lim).is_ok());
    assert!(val(ShaderStage::Compute, 0, &base_up, &lim).is_err());
    assert!(val(ShaderStage::Fragment, MAX_TEXTURE_2D_SLOTS, &base_up, &lim).is_err());
    let bad_muts: [fn(&mut Maxwell3dTextureUpload<'_>); 5] = [
        |u| u.width = 0,
        |u| u.height = 0,
        |u| u.depth = 0,
        |u| u.array_layers = 0,
        |u| u.mip_levels = 0,
    ];
    for mutate in bad_muts {
        let mut u = Maxwell3dTextureUpload {
            mip_regions: base_up.mip_regions.clone(),
            ..base_up
        };
        mutate(&mut u);
        assert!(val(ShaderStage::Fragment, 0, &u, &lim).is_err());
    }
    // [B6] Color2DMs / ColorArray2DMs must fail closed until MSAA image upload is supported.
    for ms_target in [
        viberden_shader::TexTarget::Color2DMs,
        viberden_shader::TexTarget::ColorArray2DMs,
    ] {
        let ms_up = Maxwell3dTextureUpload {
            target: ms_target,
            mip_regions: base_up.mip_regions.clone(),
            ..base_up
        };
        assert!(val(ShaderStage::Fragment, 0, &ms_up, &lim).is_err());
    }

    let mut no_caps = lim;
    no_caps.extra_features = 0;
    no_caps.sampler_mirror_clamp_to_edge = false;
    let bc_up = Maxwell3dTextureUpload {
        is_bc: true,
        mip_regions: base_up.mip_regions.clone(),
        ..base_up
    };
    assert!(val(ShaderStage::Fragment, 0, &bc_up, &no_caps).is_err());
    assert!(val(ShaderStage::Fragment, 0, &bc_up, &lim).is_ok());
    let cube_arr = Maxwell3dTextureUpload {
        target: viberden_shader::TexTarget::ColorArrayCube,
        array_layers: 6,
        mip_regions: base_up.mip_regions.clone(),
        ..base_up
    };
    assert!(val(ShaderStage::Fragment, 0, &cube_arr, &no_caps).is_err());
    assert!(val(ShaderStage::Fragment, 0, &cube_arr, &lim).is_ok());

    // [B4] MirrorClampToEdge on U, V, or W must fail closed when feature is unavailable.
    for (u, v, w) in [
        (
            Maxwell3dAddressMode::MirrorClampToEdge,
            Maxwell3dAddressMode::Repeat,
            Maxwell3dAddressMode::Repeat,
        ),
        (
            Maxwell3dAddressMode::Repeat,
            Maxwell3dAddressMode::MirrorClampToEdge,
            Maxwell3dAddressMode::Repeat,
        ),
        (
            Maxwell3dAddressMode::Repeat,
            Maxwell3dAddressMode::Repeat,
            Maxwell3dAddressMode::MirrorClampToEdge,
        ),
    ] {
        let mirror_up = Maxwell3dTextureUpload {
            sampler: Maxwell3dSamplerConfig {
                address_u: u,
                address_v: v,
                address_w: w,
                ..Maxwell3dSamplerConfig::default()
            },
            mip_regions: base_up.mip_regions.clone(),
            ..base_up
        };
        assert!(val(ShaderStage::Fragment, 0, &mirror_up, &no_caps).is_err());
        assert!(val(ShaderStage::Fragment, 0, &mirror_up, &lim).is_ok());
    }
}

#[test]
fn w22c_b7_pipeline_key_unnormalized_masks() {
    // [B7] compute_pipeline_key must distinguish vs_unnormalized_tex_mask and fs_unnormalized_tex_mask.
    let layout = pos_only_layout();
    let vs = vs_passthrough_pos();
    let fs = build_stream(
        MaxwellHeader::synthetic_fragment(&[], 0xF, false),
        &[enc_exit()],
    );
    let tcfg = viberden_shader::TranslateConfig::default();
    let key_lim = test_device_limits();
    let base_key = compute_pipeline_key(
        &vs,
        &fs,
        &[MaxwellRtFormat::A8B8G8R8Unorm],
        MaxwellDepthFormat::default(),
        Maxwell3dTopology::TriangleList,
        &layout,
        DepthState::default(),
        StencilState::default(),
        &[BlendState::default()],
        &RasterizerState::default(),
        &key_lim,
        &tcfg,
    )
    .unwrap();
    let vs_unnorm_key = compute_pipeline_key(
        &vs,
        &fs,
        &[MaxwellRtFormat::A8B8G8R8Unorm],
        MaxwellDepthFormat::default(),
        Maxwell3dTopology::TriangleList,
        &layout,
        DepthState::default(),
        StencilState::default(),
        &[BlendState::default()],
        &RasterizerState {
            vs_unnormalized_tex_mask: 1,
            ..RasterizerState::default()
        },
        &key_lim,
        &tcfg,
    )
    .unwrap();
    let fs_unnorm_key = compute_pipeline_key(
        &vs,
        &fs,
        &[MaxwellRtFormat::A8B8G8R8Unorm],
        MaxwellDepthFormat::default(),
        Maxwell3dTopology::TriangleList,
        &layout,
        DepthState::default(),
        StencilState::default(),
        &[BlendState::default()],
        &RasterizerState {
            fs_unnormalized_tex_mask: 1,
            ..RasterizerState::default()
        },
        &key_lim,
        &tcfg,
    )
    .unwrap();
    assert_ne!(base_key, vs_unnorm_key);
    assert_ne!(base_key, fs_unnorm_key);
    assert_ne!(vs_unnorm_key, fs_unnorm_key);
    assert_ne!(base_key.vs_cache_key, vs_unnorm_key.vs_cache_key);
    assert_eq!(base_key.fs_cache_key, vs_unnorm_key.fs_cache_key);
    assert_ne!(base_key.fs_cache_key, fs_unnorm_key.fs_cache_key);
    assert_eq!(base_key.vs_cache_key, fs_unnorm_key.vs_cache_key);
}

#[test]
fn w22c_delta1_b2_validate_texture_view_geometry_positive_and_limits() {
    use viberden_shader::TexTarget as T;

    let vk_lim = vk::PhysicalDeviceLimits {
        max_image_dimension1_d: 4096,
        max_image_dimension2_d: 4096,
        max_image_dimension3_d: 256,
        max_image_dimension_cube: 4096,
        max_image_array_layers: 256,
        ..vk::PhysicalDeviceLimits::default()
    };
    let lim = Maxwell3dDeviceLimits::from_vk_limits(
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
    assert_eq!(
        (
            lim.max_image_dimension_1d,
            lim.max_image_dimension_2d,
            lim.max_image_dimension_3d,
            lim.max_image_dimension_cube,
            lim.max_image_array_layers
        ),
        (4096, 4096, 256, 4096, 256)
    );
    let ok = |t, bc, dims: [u32; 5]| {
        validate_texture_view_geometry(
            t,
            bc,
            dims[0],
            dims[1],
            dims[2],
            dims[3],
            dims[4],
            Some(&lim),
        )
    };
    assert_eq!(ok(T::Color1D, false, [4096, 1, 1, 1, 13]), Ok(()));
    assert_eq!(ok(T::ColorArray1D, false, [1, 1, 1, 256, 1]), Ok(()));
    assert_eq!(ok(T::Color2D, true, [1, 1, 1, 1, 1]), Ok(()));
    assert_eq!(ok(T::Color2D, false, [2, 2, 1, 1, 2]), Ok(()));
    assert_eq!(ok(T::ColorArray2D, false, [4096, 4096, 1, 256, 13]), Ok(()));
    assert_eq!(
        ok(T::ColorArray2DMs, false, [4096, 4096, 1, 256, 1]),
        Ok(())
    );
    assert_eq!(ok(T::ColorCube, true, [4, 4, 1, 6, 3]), Ok(()));
    assert_eq!(
        ok(T::ColorArrayCube, false, [4096, 4096, 1, 12, 13]),
        Ok(())
    );
    assert_eq!(ok(T::Color3D, false, [4, 4, 4, 1, 3]), Ok(()));
    assert_eq!(ok(T::Color3D, false, [256, 256, 256, 1, 9]), Ok(()));
    let lim_err = Err("maxwell3d_tex_extent_exceeds_limit");
    assert_eq!(ok(T::Color1D, false, [4097, 1, 1, 1, 1]), lim_err);
    assert_eq!(ok(T::Color2D, false, [4097, 1, 1, 1, 1]), lim_err);
    assert_eq!(ok(T::Color2D, false, [1, 4097, 1, 1, 1]), lim_err);
    assert_eq!(ok(T::ColorCube, false, [4097, 4097, 1, 6, 1]), lim_err);
    assert_eq!(ok(T::Color3D, false, [257, 1, 1, 1, 1]), lim_err);
    assert_eq!(ok(T::Color3D, false, [1, 257, 1, 1, 1]), lim_err);
    assert_eq!(ok(T::Color3D, false, [1, 1, 257, 1, 1]), lim_err);
    assert_eq!(
        ok(T::ColorArray2D, false, [4, 4, 1, 257, 1]),
        Err("maxwell3d_tex_layers_exceed_limit")
    );
}

#[test]
fn w22c_delta1_b2_validate_texture_view_geometry_invariants() {
    use viberden_shader::TexTarget as T;

    let chk = |t, bc, dims: [u32; 5]| {
        validate_texture_view_geometry(t, bc, dims[0], dims[1], dims[2], dims[3], dims[4], None)
    };
    let bc1d = Err("maxwell3d_tex_bc_on_1d_unsupported");
    assert_eq!(chk(T::Color1D, true, [4, 1, 1, 1, 1]), bc1d);
    assert_eq!(chk(T::ColorArray1D, true, [4, 1, 1, 2, 1]), bc1d);
    let zero = Err("maxwell3d_tex_zero_extent");
    assert_eq!(chk(T::Color2D, false, [0, 1, 1, 1, 1]), zero);
    assert_eq!(chk(T::Color2D, false, [1, 0, 1, 1, 1]), zero);
    assert_eq!(chk(T::Color2D, false, [1, 1, 0, 1, 1]), zero);
    assert_eq!(chk(T::Color2D, false, [1, 1, 1, 0, 1]), zero);
    assert_eq!(chk(T::Color2D, false, [1, 1, 1, 1, 0]), zero);
    let mips = Err("maxwell3d_tex_mip_levels_exceed_extent");
    assert_eq!(chk(T::Color2D, false, [1, 1, 1, 1, 2]), mips);
    assert_eq!(chk(T::Color3D, false, [4, 4, 4, 1, 4]), mips);
    let d1 = Err("maxwell3d_tex_1d_invalid_extent");
    assert_eq!(chk(T::Color1D, false, [4, 2, 1, 1, 1]), d1);
    assert_eq!(chk(T::Color1D, false, [4, 1, 2, 1, 1]), d1);
    assert_eq!(chk(T::Color1D, false, [4, 1, 1, 2, 1]), d1);
    assert_eq!(chk(T::ColorArray1D, false, [4, 2, 1, 2, 1]), d1);
    assert_eq!(chk(T::ColorArray1D, false, [4, 1, 2, 2, 1]), d1);
    let d2 = Err("maxwell3d_tex_2d_invalid_depth");
    assert_eq!(chk(T::Color2D, false, [4, 4, 2, 1, 1]), d2);
    assert_eq!(chk(T::Color2D, false, [4, 4, 1, 2, 1]), d2);
    assert_eq!(chk(T::ColorArray2D, false, [4, 4, 2, 2, 1]), d2);
    assert_eq!(chk(T::ColorArray2DMs, false, [4, 4, 2, 2, 1]), d2);
    let cube = Err("maxwell3d_tex_cube_invalid_geometry");
    assert_eq!(chk(T::ColorCube, false, [4, 2, 1, 6, 1]), cube);
    assert_eq!(chk(T::ColorCube, false, [4, 4, 2, 6, 1]), cube);
    assert_eq!(chk(T::ColorCube, false, [4, 4, 1, 5, 1]), cube);
    assert_eq!(chk(T::ColorCube, false, [4, 4, 1, 12, 1]), cube);
    assert_eq!(chk(T::ColorArrayCube, false, [4, 2, 1, 12, 1]), cube);
    assert_eq!(chk(T::ColorArrayCube, false, [4, 4, 2, 12, 1]), cube);
    assert_eq!(chk(T::ColorArrayCube, false, [4, 4, 1, 7, 1]), cube);
    assert_eq!(
        chk(T::Color3D, false, [4, 4, 4, 2, 1]),
        Err("maxwell3d_tex_3d_invalid_layers")
    );
}

#[test]
fn w22b_device_limits_ssbo_caps_merge_and_pipeline_key() {
    use super::limits::DepthFormatSupport;
    use super::pipeline::merge_ssbo_bindings;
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
    };
    let fs_s = SsboBinding {
        binding: viberden_shader::ssbo_descriptor_binding(ShaderStage::Fragment, 0),
        cbuf_binding: 0,
        cbuf_byte_offset: 16,
        writable: true,
        min_byte_range: 8,
        write_extent: viberden_shader::SsboWriteExtent::default(),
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

fn w22b_fullscreen_tri_at_z(z: f32) -> Vec<u8> {
    let verts: [[f32; 4]; 3] = [
        [-1.0, -1.0, z, 1.0],
        [3.0, -1.0, z, 1.0],
        [-1.0, 3.0, z, 1.0],
    ];
    let mut out = Vec::with_capacity(verts.len().saturating_mul(16));
    for v in verts {
        for f in v {
            out.extend_from_slice(&f.to_le_bytes());
        }
    }
    out
}

#[test]
fn rtx_w22b_robust_buffer_access2_absent_fails_closed() {
    let ctx = VkHeadlessContext::new_with_robust_buffer_access2(
        &VkHeadlessConfig {
            require_validation: true,
            extra_instance_extensions: Vec::new(),
            extra_device_extensions: Vec::new(),
            device_name_filter: None,
        },
        false,
    )
    .unwrap();
    assert!(!ctx.robust_buffer_access2_enabled());
    let policies = PolicySet::resolve(&[], None).effective;
    let cfg = Maxwell3dSessionConfig::from_policy_set(4, 4, PixelFormat::Rgba8Unorm, &policies);
    let mut session = Maxwell3dVkSession::new(ctx, &cfg).unwrap();
    assert!(!session.device_limits().robust_buffer_access2);
    session.clear_target(Some([0.0; 4]), None).unwrap();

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
    let verts = fullscreen_triangle_verts();
    let mut cbuf0 = vec![0u8; 32];
    cbuf0[16..24].copy_from_slice(&0x10000u64.to_le_bytes());
    let desc = Maxwell3dDrawDesc {
        vs_bytecode: &vs,
        gs_bytecode: None,
        fs_bytecode: &fs_red,
        topology: Maxwell3dTopology::TriangleList,
        vertex_layout: &layout,
        vertex_buffers: &[(0, &verts)],
        cbufs: &[(ShaderStage::Fragment, 0, &cbuf0)],
        viewport: Maxwell3dViewport::full_target(4, 4).unwrap(),
        scissor: Maxwell3dScissor::full_target(4, 4),
        depth_state: DepthState::default(),
        stencil_state: StencilState::default(),
        blend_state: BlendState::default(),
        rasterizer_state: RasterizerState::default(),
    };
    let ssbo_binding = viberden_shader::ssbo_descriptor_binding(ShaderStage::Fragment, 0);
    let ssbo_buf = [0u8; 64];
    let err = session
        .draw_arrays_instanced_mrt_with_ssbos(
            &desc,
            &[],
            &[(ShaderStage::Fragment, ssbo_binding, &ssbo_buf)],
            3,
            1,
            0,
            0,
        )
        .unwrap_err();
    assert_eq!(
        err,
        VkBackendError::MissingBaselineFeature(
            "VK_EXT_robustness2::robustBufferAccess2 required for SSBO bindings"
        )
    );
    session.finish().unwrap();
}

#[test]
fn rtx_w22b_d_w21_3_imad_hi_neg_ab_gpu_numerical() {
    use super::formats::Maxwell3dClearColor;

    let ctx = VkHeadlessContext::new(&VkHeadlessConfig {
        require_validation: true,
        extra_instance_extensions: Vec::new(),
        extra_device_extensions: Vec::new(),
        device_name_filter: None,
    })
    .unwrap();
    let policies = PolicySet::resolve(&[], None).effective;
    let cfg = Maxwell3dSessionConfig::from_policy_set_rt(
        4,
        4,
        MaxwellRtFormat::R32G32B32A32Uint,
        &policies,
    );
    let mut session = Maxwell3dVkSession::new(ctx, &cfg).unwrap();
    session
        .clear_target_typed(Some(Maxwell3dClearColor::Uint([0, 0, 0, 0])), None)
        .unwrap();

    let enc_imad_hi_neg_ab = |dst: u64, src_a: u64, src_b: u64| -> u64 {
        (0x5A00u64 << 48)
            | (1u64 << 54) // hi
            | (1u64 << 52) // neg_ab
            | PRED_PT
            | (255u64 << 39) // src_c = RZ
            | (src_b << 20)
            | (src_a << 8)
            | dst
    };
    let fs = build_stream(
        MaxwellHeader::synthetic_fragment(&[], 0xF, false),
        &[
            enc_mov32i(4, 1),
            enc_mov32i(5, 0x0001_0000),
            enc_mov32i(6, 0x0001_0001),
            enc_mov32i(7, 0),
            enc_imad_hi_neg_ab(0, 4, 4), // -(1 * 1) >> 32 = 0xFFFF_FFFF (borrow=1)
            enc_imad_hi_neg_ab(1, 5, 5), // -(0x10000 * 0x10000) >> 32 = 0xFFFF_FFFF (lo==0, borrow=0)
            enc_imad_hi_neg_ab(2, 5, 6), // -(0x10000 * 0x10001) >> 32 = 0xFFFF_FFFE (borrow=1)
            enc_imad_hi_neg_ab(3, 7, 7), // -(0 * 0) >> 32 = 0x0000_0000 (lo==0, borrow=0)
            enc_exit(),
        ],
    );
    let vs = vs_passthrough_pos();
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
    session.draw_arrays(&desc, 3, 0).unwrap();
    let raw = session.readback_color_raw().unwrap();
    let r0 = u32::from_le_bytes(raw[0..4].try_into().unwrap());
    let r1 = u32::from_le_bytes(raw[4..8].try_into().unwrap());
    let r2 = u32::from_le_bytes(raw[8..12].try_into().unwrap());
    let r3 = u32::from_le_bytes(raw[12..16].try_into().unwrap());
    assert_eq!(r0, 0xFFFF_FFFF, "IMAD.HI neg_ab (1*1) must borrow");
    assert_eq!(
        r1, 0xFFFF_FFFF,
        "IMAD.HI neg_ab (0x10000^2, lo==0) must not borrow"
    );
    assert_eq!(
        r2, 0xFFFF_FFFE,
        "IMAD.HI neg_ab (0x10000*0x10001) must borrow"
    );
    assert_eq!(r3, 0x0000_0000, "IMAD.HI neg_ab (0*0) must be 0");
    session.finish().unwrap();
}

#[test]
fn rtx_w22b_ssbo_stg_ldg_atom_red_coherence_and_oob_robustness2() {
    use super::formats::Maxwell3dClearColor;

    let ctx = VkHeadlessContext::new(&VkHeadlessConfig {
        require_validation: true,
        extra_instance_extensions: Vec::new(),
        extra_device_extensions: Vec::new(),
        device_name_filter: None,
    })
    .unwrap();
    assert!(ctx.robust_buffer_access2_enabled());
    let policies = PolicySet::resolve(&[], None).effective;
    let cfg = Maxwell3dSessionConfig::from_policy_set_rt(
        4,
        4,
        MaxwellRtFormat::R32G32B32A32Uint,
        &policies,
    );
    let mut session = Maxwell3dVkSession::new(ctx, &cfg).unwrap();
    session
        .clear_target_typed(Some(Maxwell3dClearColor::Uint([0; 4])), None)
        .unwrap();

    let ldc64_r0 = (0xEF90u64 << 48) | (5u64 << 48) | PRED_PT | (0x10u64 << 20) | (255u64 << 8);
    let stg_off8_r4 = (0xEED8u64 << 48) | (4u64 << 48) | (1u64 << 45) | PRED_PT | (8u64 << 20) | 4;
    // Predicated RED under @!PT (pred = 15 = !PT -> always false) at offset 0xC.
    let pred_false_red =
        (0xEBF9_0000_0007_0002u64 & !(0xFu64 << 16)) | (0xFu64 << 16) | (0xCu64 << 28);
    let fs_write = build_stream(
        MaxwellHeader::synthetic_fragment(&[], 0xF, false),
        &[
            ldc64_r0,
            enc_mov32i(2, 1),
            enc_mov32i(4, 0xCAFE_BABE),
            0xEBF9_0000_0007_0002u64, // @PT RED.E.ADD.U32 [R0], R2
            0xEBF9_0000_4007_0002u64, // @PT RED.E.ADD.U32 [R0 + 0x4], R2
            stg_off8_r4,              // @PT STG.E.U32 [R0 + 0x8], R4
            pred_false_red,           // @!PT RED.E.ADD.U32 [R0 + 0xC], R2 (must NOT execute)
            enc_mov32i(0, 1),
            enc_mov32i(1, 0),
            enc_mov32i(2, 0),
            enc_mov32i(3, 1),
            enc_exit(),
        ],
    );

    let vs = vs_passthrough_pos();
    let layout = pos_only_layout();
    let verts = fullscreen_triangle_verts();
    // Guest VA = 0x10004 -> sub_offset = 4 inside 16B-aligned SSBO!
    let mut cbuf0 = vec![0u8; 32];
    cbuf0[16..24].copy_from_slice(&0x10004u64.to_le_bytes());
    let ssbo_binding = viberden_shader::ssbo_descriptor_binding(ShaderStage::Fragment, 0);
    let mut ssbo_init = vec![0u8; 64];
    ssbo_init[0..4].copy_from_slice(&0x1111_2222u32.to_le_bytes());

    let desc_write = Maxwell3dDrawDesc {
        vs_bytecode: &vs,
        gs_bytecode: None,
        fs_bytecode: &fs_write,
        topology: Maxwell3dTopology::TriangleList,
        vertex_layout: &layout,
        vertex_buffers: &[(0, &verts)],
        cbufs: &[(ShaderStage::Fragment, 0, &cbuf0)],
        viewport: Maxwell3dViewport::full_target(4, 4).unwrap(),
        scissor: Maxwell3dScissor::full_target(4, 4),
        depth_state: DepthState::default(),
        stencil_state: StencilState::default(),
        blend_state: BlendState::default(),
        rasterizer_state: RasterizerState::default(),
    };
    let readbacks = session
        .draw_arrays_instanced_mrt_with_ssbos(
            &desc_write,
            &[],
            &[(ShaderStage::Fragment, ssbo_binding, &ssbo_init)],
            3,
            1,
            0,
            0,
        )
        .unwrap();
    assert_eq!(readbacks.len(), 1);
    assert_eq!(readbacks[0].0, ssbo_binding);
    assert_eq!(session.ssbo_conservative_dirty_bytes(), 64);
    let after_write = &readbacks[0].1;
    let w = |i: usize| u32::from_le_bytes(after_write[i * 4..(i + 1) * 4].try_into().unwrap());
    assert_eq!(w(0), 0x1111_2222, "prefix before sub_offset=4 untouched");
    assert_eq!(w(1), 16, "RED [R0] incremented once per 4x4 fragment");
    assert_eq!(w(2), 16, "RED [R0+4] incremented once per 4x4 fragment");
    assert_eq!(w(3), 0xCAFE_BABE, "STG [R0+8] wrote exact u32");
    assert_eq!(w(4), 0, "false-predicated RED [R0+12] must not modify SSBO");

    // Draw 2: GPU LDG coherence + OOB robustness2 (offset 0x200 > 64B -> reads 0, OOB STG dropped).
    let ldc64_r6 = (0xEF90u64 << 48) | (5u64 << 48) | PRED_PT | (0x10u64 << 20) | (255u64 << 8) | 6;
    let ldg_r0_r6_8 =
        (0xEED0u64 << 48) | (4u64 << 48) | (1u64 << 45) | PRED_PT | (8u64 << 20) | (6u64 << 8);
    let ldg_r1_r6_oob = (0xEED0u64 << 48)
        | (4u64 << 48)
        | (1u64 << 45)
        | PRED_PT
        | (0x200u64 << 20)
        | (6u64 << 8)
        | 1;
    let stg_r6_oob_r0 =
        (0xEED8u64 << 48) | (4u64 << 48) | (1u64 << 45) | PRED_PT | (0x200u64 << 20) | (6u64 << 8);
    let fs_read = build_stream(
        MaxwellHeader::synthetic_fragment(&[], 0xF, false),
        &[
            ldc64_r6,
            ldg_r0_r6_8,
            ldg_r1_r6_oob,
            stg_r6_oob_r0,
            enc_mov32i(2, 0),
            enc_mov32i(3, 0),
            enc_exit(),
        ],
    );
    let desc_read = Maxwell3dDrawDesc {
        fs_bytecode: &fs_read,
        ..desc_write
    };
    let readbacks2 = session
        .draw_arrays_instanced_mrt_with_ssbos(
            &desc_read,
            &[],
            &[(ShaderStage::Fragment, ssbo_binding, after_write)],
            3,
            1,
            0,
            0,
        )
        .unwrap();
    assert_eq!(
        readbacks2[0].1, *after_write,
        "OOB STG must not corrupt SSBO"
    );
    let rt_raw = session.readback_color_raw().unwrap();
    let out_r0 = u32::from_le_bytes(rt_raw[0..4].try_into().unwrap());
    let out_r1 = u32::from_le_bytes(rt_raw[4..8].try_into().unwrap());
    assert_eq!(out_r0, 0xCAFE_BABE, "GPU LDG must observe Draw 1 STG");
    assert_eq!(out_r1, 0, "OOB LDG with robustBufferAccess2 must read 0");
    session.finish().unwrap();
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
fn w22b_ssbo_feature_gates_upload_validation_and_barrier_masks() {
    use super::descriptors::{
        SsboBindingSpec, ssbo_write_memory_barrier, validate_ssbo_feature_gates,
        validate_ssbo_upload_slice,
    };
    use super::limits::DepthFormatSupport;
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
fn rtx_w22b_subword_ldg_unaligned_guest_va() {
    use super::formats::Maxwell3dClearColor;

    let ctx = VkHeadlessContext::new(&VkHeadlessConfig {
        require_validation: true,
        extra_instance_extensions: Vec::new(),
        extra_device_extensions: Vec::new(),
        device_name_filter: None,
    })
    .unwrap();
    let policies = PolicySet::resolve(&[], None).effective;
    let cfg = Maxwell3dSessionConfig::from_policy_set_rt(
        4,
        4,
        MaxwellRtFormat::R32G32B32A32Uint,
        &policies,
    );
    let mut session = Maxwell3dVkSession::new(ctx, &cfg).unwrap();
    session
        .clear_target_typed(Some(Maxwell3dClearColor::Uint([0; 4])), None)
        .unwrap();

    let ldc64_r6 = (0xEF90u64 << 48) | (5u64 << 48) | PRED_PT | (0x10u64 << 20) | (255u64 << 8) | 6;
    // LDG.E.U16 R0, [R6 + 0] (guest_va = 0x10002 -> bytes [2..4] = 0xBEEF)
    let ldg_u16_0 = (0xEED0u64 << 48) | (2u64 << 48) | (1u64 << 45) | PRED_PT | (6u64 << 8);
    // LDG.E.U8 R1, [R6 + 1] (guest_va = 0x10003 -> byte [3] = 0xBE)
    let ldg_u8_1 = (0xEED0u64 << 48) | (1u64 << 45) | PRED_PT | (1u64 << 20) | (6u64 << 8) | 1;
    // LDG.E.U8 R2, [R6 + 2] (guest_va = 0x10004 -> byte [4] = 0x5A)
    let ldg_u8_2 = (0xEED0u64 << 48) | (1u64 << 45) | PRED_PT | (2u64 << 20) | (6u64 << 8) | 2;
    let fs = build_stream(
        MaxwellHeader::synthetic_fragment(&[], 0xF, false),
        &[
            ldc64_r6,
            ldg_u16_0,
            ldg_u8_1,
            ldg_u8_2,
            enc_mov32i(3, 0),
            enc_exit(),
        ],
    );
    let vs = vs_passthrough_pos();
    let layout = pos_only_layout();
    let verts = fullscreen_triangle_verts();
    let mut cbuf0 = vec![0u8; 32];
    cbuf0[16..24].copy_from_slice(&0x10002u64.to_le_bytes());
    let ssbo_binding = viberden_shader::ssbo_descriptor_binding(ShaderStage::Fragment, 0);
    let mut ssbo_bytes = vec![0u8; 32];
    ssbo_bytes[0..4].copy_from_slice(&0xBEEF_CAFEu32.to_le_bytes());
    ssbo_bytes[4..8].copy_from_slice(&0x1234_565Au32.to_le_bytes());

    let desc = Maxwell3dDrawDesc {
        vs_bytecode: &vs,
        gs_bytecode: None,
        fs_bytecode: &fs,
        topology: Maxwell3dTopology::TriangleList,
        vertex_layout: &layout,
        vertex_buffers: &[(0, &verts)],
        cbufs: &[(ShaderStage::Fragment, 0, &cbuf0)],
        viewport: Maxwell3dViewport::full_target(4, 4).unwrap(),
        scissor: Maxwell3dScissor::full_target(4, 4),
        depth_state: DepthState::default(),
        stencil_state: StencilState::default(),
        blend_state: BlendState::default(),
        rasterizer_state: RasterizerState::default(),
    };
    let _ = session
        .draw_arrays_instanced_mrt_with_ssbos(
            &desc,
            &[],
            &[(ShaderStage::Fragment, ssbo_binding, &ssbo_bytes)],
            3,
            1,
            0,
            0,
        )
        .unwrap();
    let raw = session.readback_color_raw().unwrap();
    assert_eq!(u32::from_le_bytes(raw[0..4].try_into().unwrap()), 0xBEEF);
    assert_eq!(u32::from_le_bytes(raw[4..8].try_into().unwrap()), 0xBE);
    assert_eq!(u32::from_le_bytes(raw[8..12].try_into().unwrap()), 0x5A);
    session.finish().unwrap();
}

#[test]
fn record_d24_early_z_unquantized_fallback_counts_and_dedups_log() {
    use super::target_io::{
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
fn rtx_w22b_ssbo_logical_bounds_and_prefix_sentinels() {
    use super::formats::Maxwell3dClearColor;

    let ctx = VkHeadlessContext::new(&VkHeadlessConfig {
        require_validation: true,
        extra_instance_extensions: Vec::new(),
        extra_device_extensions: Vec::new(),
        device_name_filter: None,
    })
    .unwrap();
    let policies = PolicySet::resolve(&[], None).effective;
    let cfg = Maxwell3dSessionConfig::from_policy_set_rt(
        1,
        1,
        MaxwellRtFormat::R32G32B32A32Uint,
        &policies,
    );
    let mut session = Maxwell3dVkSession::new(ctx, &cfg).unwrap();
    session
        .clear_target_typed(Some(Maxwell3dClearColor::Uint([0; 4])), None)
        .unwrap();

    // Exact #249 [B1] + #253 scenario:
    // guest_va = 0x1000C, logical_size = 8, align = 16 -> aligned_base = 0x10000, sub_offset = 12,
    // physical_range = 20 bytes:
    //   [0..4]   = 0xDEAD_0000 (prefix sentinel)
    //   [4..8]   = 0xDEAD_0004 (prefix sentinel)
    //   [8..12]  = 0xDEAD_0008 (prefix sentinel at relative -4!)
    //   [12..16] = 0x0000_0100 (logical +0)
    //   [16..20] = 0x0000_0200 (logical +4, last valid u32)
    let ldc64_r6 = (0xEF90u64 << 48) | (5u64 << 48) | PRED_PT | (0x10u64 << 20) | (255u64 << 8) | 6;
    let mov_reg =
        |dst: u64, src: u64| (0x5C98u64 << 48) | PRED_PT | (0xFu64 << 39) | (src << 20) | dst;
    let neg4_24 = 0xFF_FFFCu64;
    let neg4_20 = 0xF_FFFCu64;
    let ldg_sz = |sz: u64, dst: u64, addr: u64, off: u64| {
        (0xEED0u64 << 48) | (sz << 48) | (1u64 << 45) | PRED_PT | (off << 20) | (addr << 8) | dst
    };
    let stg_sz = |sz: u64, data: u64, addr: u64, off: u64| {
        (0xEED8u64 << 48) | (sz << 48) | (1u64 << 45) | PRED_PT | (off << 20) | (addr << 8) | data
    };
    let red_add = |addr: u64, off20: u64, val: u64| {
        (0xEBF8u64 << 48) | (1u64 << 48) | (off20 << 28) | PRED_PT | (addr << 8) | val
    };
    let atom_add = |dst: u64, addr: u64, off20: u64, val: u64| {
        (0xED00u64 << 48) | (1u64 << 48) | (off20 << 28) | (val << 20) | PRED_PT | (addr << 8) | dst
    };
    // Dynamic base R8:R9 = R6:R7 + (-4) via IADD R8, R6, R10; MOV R9, R7.
    let iadd_r8_r6_r10 = (0x5C10u64 << 48) | PRED_PT | (10u64 << 20) | (6u64 << 8) | 8;

    let fs = build_stream(
        MaxwellHeader::synthetic_fragment(&[], 0xF, false),
        &[
            ldc64_r6,
            enc_mov32i(10, (-4i32).cast_unsigned()),
            enc_mov32i(12, 0xBAD0_1111),
            enc_mov32i(13, 0xBAD0_2222),
            enc_mov32i(14, 1),
            iadd_r8_r6_r10,
            mov_reg(9, 7),
            // Static & dynamic prefix (-4 -> physical +8): must ALL be dropped / return 0!
            stg_sz(4, 12, 6, neg4_24),    // static STG.32 [R6 - 4]
            stg_sz(4, 12, 8, 0),          // dynamic STG.32 [R8 + 0]
            stg_sz(5, 12, 6, neg4_24),    // static STG.64 [R6 - 4] (must NOT wrap lane 1 to +0!)
            red_add(6, neg4_20, 14),      // static RED [R6 - 4]
            red_add(8, 0, 14),            // dynamic RED [R8 + 0]
            atom_add(15, 6, neg4_20, 14), // static ATOM [R6 - 4] -> R15 must be 0
            // Upper-bound straddle (#253): STG.64 at +4 (bytes 16..24 > 20) must leave +4 intact!
            stg_sz(5, 12, 6, 4),
            // Upper OOB (+8 -> physical +20): must be dropped!
            stg_sz(4, 12, 6, 8),
            red_add(6, 8, 14),
            // Valid +0: RED adds 1 (0x100 -> 0x101).
            red_add(6, 0, 14),
            // Outputs:
            // R0 = LDG.32 [R6 - 4] | R15 (ATOM [R6 - 4] return; both must be 0, [D2])
            // R1 = LDG.32 [R6 + 8] (must be 0)
            // R2:R3 = LDG.64 [R6 + 4] (upper-bound straddle -> BOTH lanes must be 0!)
            ldg_sz(4, 0, 6, neg4_24),
            (0x5C47u64 << 48) | (1u64 << 41) | PRED_PT | (15u64 << 20), // LOP.OR PT, R0, R0, R15
            ldg_sz(4, 1, 6, 8),
            ldg_sz(5, 2, 6, 4),
            enc_exit(),
        ],
    );
    let vs = vs_passthrough_pos();
    let layout = pos_only_layout();
    let verts = fullscreen_triangle_verts();
    let mut cbuf0 = vec![0u8; 32];
    cbuf0[16..24].copy_from_slice(&0x1000Cu64.to_le_bytes());
    let ssbo_binding = viberden_shader::ssbo_descriptor_binding(ShaderStage::Fragment, 0);
    let ssbo_init: Vec<u8> = [0xDEAD_0000u32, 0xDEAD_0004, 0xDEAD_0008, 0x100, 0x200]
        .into_iter()
        .flat_map(u32::to_le_bytes)
        .collect();

    let desc = Maxwell3dDrawDesc {
        vs_bytecode: &vs,
        gs_bytecode: None,
        fs_bytecode: &fs,
        topology: Maxwell3dTopology::TriangleList,
        vertex_layout: &layout,
        vertex_buffers: &[(0, &verts)],
        cbufs: &[(ShaderStage::Fragment, 0, &cbuf0)],
        viewport: Maxwell3dViewport::full_target(1, 1).unwrap(),
        scissor: Maxwell3dScissor::full_target(1, 1),
        depth_state: DepthState::default(),
        stencil_state: StencilState::default(),
        blend_state: BlendState::default(),
        rasterizer_state: RasterizerState::default(),
    };
    let rb = session
        .draw_arrays_instanced_mrt_with_ssbos(
            &desc,
            &[],
            &[(ShaderStage::Fragment, ssbo_binding, &ssbo_init)],
            3,
            1,
            0,
            0,
        )
        .unwrap();
    let out_words: Vec<u32> = rb[0]
        .1
        .as_chunks::<4>()
        .0
        .iter()
        .map(|c| u32::from_le_bytes(*c))
        .collect();
    assert_eq!(
        out_words,
        vec![
            0xDEAD_0000,
            0xDEAD_0004,
            0xDEAD_0008,
            0x0000_0101,
            0x0000_0200
        ],
        "prefix sentinels + straddling STG.64 +4 untouched; only valid RED +0 applied"
    );
    let rt_raw = session.readback_color_raw().unwrap();
    let rt_words: Vec<u32> = rt_raw
        .as_chunks::<4>()
        .0
        .iter()
        .map(|c| u32::from_le_bytes(*c))
        .collect();
    assert_eq!(
        rt_words,
        vec![0, 0, 0, 0],
        "LDG -4, ATOM -4, LDG +8, LDG.64 +4 all 0"
    );
    assert_eq!(session.finish().unwrap().error_count, 0);
}

#[test]
fn rtx_w22b_b1_ssbo_subword_ldg_u8_u16_tail_and_oob() {
    use super::formats::Maxwell3dClearColor;

    let ctx = VkHeadlessContext::new(&VkHeadlessConfig {
        require_validation: true,
        extra_instance_extensions: Vec::new(),
        extra_device_extensions: Vec::new(),
        device_name_filter: None,
    })
    .unwrap();
    let policies = PolicySet::resolve(&[], None).effective;
    let cfg = Maxwell3dSessionConfig::from_policy_set_rt(
        1,
        1,
        MaxwellRtFormat::R32G32B32A32Uint,
        &policies,
    );
    let mut session = Maxwell3dVkSession::new(ctx, &cfg).unwrap();
    session
        .clear_target_typed(Some(Maxwell3dClearColor::Uint([0; 4])), None)
        .unwrap();
    let ldc64_r6 = (0xEF90u64 << 48) | (5u64 << 48) | PRED_PT | (255u64 << 8) | 6;
    let ldg_sz = |sz: u64, dst: u64, addr: u64, off: u64| {
        (0xEED0u64 << 48) | (sz << 48) | (1u64 << 45) | PRED_PT | (off << 20) | (addr << 8) | dst
    };
    let neg1_24 = 0xFF_FFFFu64;
    // Tight 8-byte SSBO (sub_off = 0, phys_bytes = 8):
    // R0 = LDG.E.U8  [R6 + 7] -> 0x88 (last byte, must NOT be dropped!)
    // R1 = LDG.E.U16 [R6 + 6] -> 0x8877 (last halfword, must NOT be dropped!)
    // R2 = LDG.E.U16 [R6 + 7] -> 0 (straddling halfword at phys_bytes - 1 -> 0!)
    // R3 = LDG.E.U8  [R6 + 8] | LDG.E.U8 [R6 - 1] -> 0 (both OOB!)
    let fs = build_stream(
        MaxwellHeader::synthetic_fragment(&[], 0xF, false),
        &[
            ldc64_r6,
            ldg_sz(0, 0, 6, 7),
            ldg_sz(2, 1, 6, 6),
            ldg_sz(2, 2, 6, 7),
            ldg_sz(0, 3, 6, 8),
            ldg_sz(0, 4, 6, neg1_24),
            (0x5C47u64 << 48) | (1u64 << 41) | PRED_PT | (4u64 << 20) | (3u64 << 8) | 3, // LOP.OR PT, R3, R3, R4
            enc_exit(),
        ],
    );
    let vs = vs_passthrough_pos();
    let layout = pos_only_layout();
    let verts = fullscreen_triangle_verts();
    let mut cbuf0 = vec![0u8; 16];
    cbuf0[0..8].copy_from_slice(&0x10000u64.to_le_bytes());
    let ssbo_binding = viberden_shader::ssbo_descriptor_binding(ShaderStage::Fragment, 0);
    let ssbo_init = [0x11u8, 0x22, 0x33, 0x44, 0x55, 0x66, 0x77, 0x88];
    let desc = Maxwell3dDrawDesc {
        vs_bytecode: &vs,
        gs_bytecode: None,
        fs_bytecode: &fs,
        topology: Maxwell3dTopology::TriangleList,
        vertex_layout: &layout,
        vertex_buffers: &[(0, &verts)],
        cbufs: &[(ShaderStage::Fragment, 0, &cbuf0)],
        viewport: Maxwell3dViewport::full_target(1, 1).unwrap(),
        scissor: Maxwell3dScissor::full_target(1, 1),
        depth_state: DepthState::default(),
        stencil_state: StencilState::default(),
        blend_state: BlendState::default(),
        rasterizer_state: RasterizerState::default(),
    };
    session
        .draw_arrays_instanced_mrt_with_ssbos(
            &desc,
            &[],
            &[(ShaderStage::Fragment, ssbo_binding, &ssbo_init)],
            3,
            1,
            0,
            0,
        )
        .unwrap();
    let rt_raw = session.readback_color_raw().unwrap();
    let rt_words: Vec<u32> = rt_raw
        .as_chunks::<4>()
        .0
        .iter()
        .map(|c| u32::from_le_bytes(*c))
        .collect();
    assert_eq!(rt_words, vec![0x88, 0x8877, 0, 0]);
    assert_eq!(session.finish().unwrap().error_count, 0);
}

#[expect(
    clippy::too_many_arguments,
    reason = "test helper for 2D texture uploads"
)]
fn w22c_make_2d_upload(
    vk_format: vk::Format,
    is_bc: bool,
    aspect: vk::ImageAspectFlags,
    width: u32,
    height: u32,
    mip_levels: u32,
    swizzle: [vk::ComponentSwizzle; 4],
    sampler: Maxwell3dSamplerConfig,
    mip_regions: Vec<Maxwell3dMipCopyRegion>,
    data: &[u8],
) -> Maxwell3dTextureUpload<'_> {
    Maxwell3dTextureUpload {
        is_texel_buffer: false,
        vk_format,
        is_bc,
        aspect,
        target: viberden_shader::TexTarget::Color2D,
        width,
        height,
        depth: 1,
        array_layers: 1,
        mip_levels,
        swizzle,
        mip_regions: Arc::from(mip_regions),
        sampler,
        data,
        astc_gpu_block_dims: None,
    }
}

fn w22c_open_2x2_rgba_session() -> Maxwell3dVkSession {
    let ctx = VkHeadlessContext::new(&VkHeadlessConfig {
        require_validation: true,
        extra_instance_extensions: Vec::new(),
        extra_device_extensions: Vec::new(),
        device_name_filter: None,
    })
    .unwrap();
    let policies = PolicySet::resolve(&[], None).effective;
    let cfg =
        Maxwell3dSessionConfig::from_policy_set_rt(2, 2, MaxwellRtFormat::A8B8G8R8Unorm, &policies);
    Maxwell3dVkSession::new(ctx, &cfg).unwrap()
}

fn w22c_draw_fs_2x2(
    sess: &mut Maxwell3dVkSession,
    fs_bc: &[u8],
    cb_val: f32,
    unnorm_mask: u128,
) -> [u8; 4] {
    sess.clear_target(Some([0.0; 4]), None).unwrap();
    let mut cb = [0u8; 16];
    cb[4..8].copy_from_slice(&cb_val.to_bits().to_le_bytes());
    let vs = vs_passthrough_pos();
    let layout = pos_only_layout();
    let verts = fullscreen_triangle_verts();
    let desc = Maxwell3dDrawDesc {
        vs_bytecode: &vs,
        gs_bytecode: None,
        fs_bytecode: fs_bc,
        topology: Maxwell3dTopology::TriangleList,
        vertex_layout: &layout,
        vertex_buffers: &[(0, &verts)],
        cbufs: &[(ShaderStage::Fragment, 0, &cb)],
        viewport: Maxwell3dViewport::full_target(2, 2).unwrap(),
        scissor: Maxwell3dScissor::full_target(2, 2),
        depth_state: DepthState::default(),
        stencil_state: StencilState::default(),
        blend_state: BlendState::default(),
        rasterizer_state: RasterizerState {
            fs_unnormalized_tex_mask: unnorm_mask,
            ..RasterizerState::default()
        },
    };
    sess.draw_arrays(&desc, 3, 0).unwrap();
    let px = sess.readback_rgba().unwrap();
    [px[0], px[1], px[2], px[3]]
}

#[test]
fn rtx_w22c_mipmap_lod_bias_clamp_and_bc1_swizzle() {
    let mut session = w22c_open_2x2_rgba_session();
    let id_swiz = [
        vk::ComponentSwizzle::R,
        vk::ComponentSwizzle::G,
        vk::ComponentSwizzle::B,
        vk::ComponentSwizzle::A,
    ];

    // 1. Mipmapped 2D texture (4x4 mip0 = red, 2x2 mip1 = green):
    let mut mip_bytes = Vec::new();
    for _ in 0..16 {
        mip_bytes.extend_from_slice(&[255u8, 0, 0, 255]);
    }
    let mip1_off = u64::try_from(mip_bytes.len()).unwrap();
    for _ in 0..4 {
        mip_bytes.extend_from_slice(&[0u8, 255, 0, 255]);
    }
    let mip_regions = vec![
        Maxwell3dMipCopyRegion {
            mip_level: 0,
            width: 4,
            height: 4,
            depth: 1,
            buffer_offset: 0,
            buffer_row_length: 0,
            buffer_image_height: 0,
        },
        Maxwell3dMipCopyRegion {
            mip_level: 1,
            width: 2,
            height: 2,
            depth: 1,
            buffer_offset: mip1_off,
            buffer_row_length: 0,
            buffer_image_height: 0,
        },
    ];
    let mut sampler = Maxwell3dSamplerConfig {
        mipmap_mode: crate::maxwell_3d_state::Maxwell3dMipmapMode::Nearest,
        min_lod_bits: 0.0_f32.to_bits(),
        max_lod_bits: 10.0_f32.to_bits(),
        ..Maxwell3dSamplerConfig::default()
    };
    let upload_mip = w22c_make_2d_upload(
        vk::Format::R8G8B8A8_UNORM,
        false,
        vk::ImageAspectFlags::COLOR,
        4,
        4,
        2,
        id_swiz,
        sampler,
        mip_regions.clone(),
        &mip_bytes,
    );
    // Pixels without copy regions, or regions without pixels, never reach Vulkan.
    for (data, regions) in [
        (&[][..], &upload_mip.mip_regions[..]),
        (&mip_bytes[..], &[]),
    ] {
        let half = Maxwell3dTextureUpload {
            data,
            mip_regions: Arc::from(regions),
            ..upload_mip
        };
        assert!(matches!(
            session.upload_texture(ShaderStage::Fragment, 0, &half),
            Err(VkBackendError::RecorderStateViolation(
                "invalid_maxwell_texture_upload"
            ))
        ));
    }
    session
        .upload_texture(ShaderStage::Fragment, 0, &upload_mip)
        .unwrap();

    let ldc_r6_off4 = (0xEF90u64 << 48) | (4u64 << 48) | (4u64 << 20) | PRED_PT | (255u64 << 8) | 6;
    let texs_2d_ll = (0xD000u64 << 48)
        | (1u64 << 59)
        | (3u64 << 53)
        | (4u64 << 50)
        | (2u64 << 28)
        | (6u64 << 20)
        | PRED_PT
        | (4u64 << 8);
    let fs_ll = build_stream(
        MaxwellHeader::synthetic_fragment(&[], 0xF, false),
        &[
            enc_mov32i(4, 0.5_f32.to_bits()),
            enc_mov32i(5, 0.5_f32.to_bits()),
            ldc_r6_off4,
            texs_2d_ll,
            enc_exit(),
        ],
    );
    assert_eq!(
        w22c_draw_fs_2x2(&mut session, &fs_ll, 0.0, 0),
        [255, 0, 0, 255]
    );
    assert_eq!(
        w22c_draw_fs_2x2(&mut session, &fs_ll, 1.0, 0),
        [0, 255, 0, 255]
    );

    // Clamp min_lod = 1.0, max_lod = 1.0 -> lod = 0.0 must clamp to mip1 (green)!
    sampler.min_lod_bits = 1.0_f32.to_bits();
    sampler.max_lod_bits = 1.0_f32.to_bits();
    let upload_clamped = Maxwell3dTextureUpload {
        mip_regions: Arc::from(mip_regions),
        sampler,
        ..upload_mip
    };
    session
        .upload_texture(ShaderStage::Fragment, 0, &upload_clamped)
        .unwrap();
    assert_eq!(
        w22c_draw_fs_2x2(&mut session, &fs_ll, 0.0, 0),
        [0, 255, 0, 255]
    );

    // 2. BC1 (DXT1) 4x4 pure-blue block + swizzle [B, G, R, A] -> pure red (255, 0, 0, 255)!
    let bc1_blue_block: [u8; 8] = [0x1F, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00];
    let bc1_regions = vec![Maxwell3dMipCopyRegion {
        mip_level: 0,
        width: 4,
        height: 4,
        depth: 1,
        buffer_offset: 0,
        buffer_row_length: 0,
        buffer_image_height: 0,
    }];
    let upload_bc1 = w22c_make_2d_upload(
        vk::Format::BC1_RGBA_UNORM_BLOCK,
        true,
        vk::ImageAspectFlags::COLOR,
        4,
        4,
        1,
        [
            vk::ComponentSwizzle::B,
            vk::ComponentSwizzle::G,
            vk::ComponentSwizzle::R,
            vk::ComponentSwizzle::A,
        ],
        Maxwell3dSamplerConfig::default(),
        bc1_regions,
        &bc1_blue_block,
    );
    session
        .upload_texture(ShaderStage::Fragment, 0, &upload_bc1)
        .unwrap();
    assert_eq!(
        w22c_draw_fs_2x2(&mut session, &fs_ll, 0.0, 0),
        [255, 0, 0, 255]
    );
    assert_eq!(session.finish().unwrap().error_count, 0);
}

#[test]
fn rtx_w22c_shadow_dref_gather_and_unnormalized_coords() {
    let mut session = w22c_open_2x2_rgba_session();
    let id_swiz = [
        vk::ComponentSwizzle::R,
        vk::ComponentSwizzle::G,
        vk::ComponentSwizzle::B,
        vk::ComponentSwizzle::A,
    ];
    let reg_2x2 = vec![Maxwell3dMipCopyRegion {
        mip_level: 0,
        width: 2,
        height: 2,
        depth: 1,
        buffer_offset: 0,
        buffer_row_length: 0,
        buffer_image_height: 0,
    }];

    // 1. Shadow TEXS.2D.LZ.DC on 2x2 D32_SFLOAT depth texture (all 0.5) with compare_op = Less:
    let mut depth_px = Vec::new();
    for _ in 0..4 {
        depth_px.extend_from_slice(&0.5_f32.to_le_bytes());
    }
    let upload_shadow = w22c_make_2d_upload(
        vk::Format::D32_SFLOAT,
        false,
        vk::ImageAspectFlags::DEPTH,
        2,
        2,
        1,
        id_swiz,
        Maxwell3dSamplerConfig {
            compare_op: Some(CompareOp::Less),
            ..Maxwell3dSamplerConfig::default()
        },
        reg_2x2.clone(),
        &depth_px,
    );
    session
        .upload_texture(ShaderStage::Fragment, 0, &upload_shadow)
        .unwrap();
    let ldc_r6_off4 = (0xEF90u64 << 48) | (4u64 << 48) | (4u64 << 20) | PRED_PT | (255u64 << 8) | 6;
    let texs_dc = (0xD000u64 << 48)
        | (1u64 << 59)
        | (6u64 << 53)
        | (4u64 << 50)
        | (2u64 << 28)
        | (6u64 << 20)
        | PRED_PT
        | (4u64 << 8);
    let fs_dc = build_stream(
        MaxwellHeader::synthetic_fragment(&[], 0xF, false),
        &[
            enc_mov32i(4, 0.5_f32.to_bits()),
            enc_mov32i(5, 0.5_f32.to_bits()),
            ldc_r6_off4,
            texs_dc,
            enc_exit(),
        ],
    );
    assert_eq!(
        w22c_draw_fs_2x2(&mut session, &fs_dc, 0.25, 0),
        [255, 255, 255, 255]
    );
    assert_eq!(
        w22c_draw_fs_2x2(&mut session, &fs_dc, 0.75, 0),
        [0, 0, 0, 255]
    );

    // 2. TLD4S gather + unnormalized TEXS.2D.LZ on 2x2 RGBA8 texture:
    let tex_2x2: [u8; 16] = [
        64, 0, 0, 255, // (0,0)
        128, 10, 20, 255, // (1,0)
        192, 0, 0, 255, // (0,1)
        255, 0, 0, 255, // (1,1)
    ];
    let upload_rgba = w22c_make_2d_upload(
        vk::Format::R8G8B8A8_UNORM,
        false,
        vk::ImageAspectFlags::COLOR,
        2,
        2,
        1,
        id_swiz,
        Maxwell3dSamplerConfig::default(),
        reg_2x2,
        &tex_2x2,
    );
    session
        .upload_texture(ShaderStage::Fragment, 0, &upload_rgba)
        .unwrap();
    let tld4s_r = (0xDF00u64 << 48) | (2u64 << 28) | (5u64 << 20) | PRED_PT | (4u64 << 8);
    let fs_gather = build_stream(
        MaxwellHeader::synthetic_fragment(&[], 0xF, false),
        &[
            enc_mov32i(4, 0.5_f32.to_bits()),
            enc_mov32i(5, 0.5_f32.to_bits()),
            tld4s_r,
            enc_exit(),
        ],
    );
    assert_eq!(
        w22c_draw_fs_2x2(&mut session, &fs_gather, 0.0, 0),
        [192, 255, 128, 64]
    );

    let texs_2d_lz = (0xD000u64 << 48)
        | (1u64 << 59)
        | (2u64 << 53)
        | (4u64 << 50)
        | (2u64 << 28)
        | (5u64 << 20)
        | PRED_PT
        | (4u64 << 8);
    let fs_unnorm = build_stream(
        MaxwellHeader::synthetic_fragment(&[], 0xF, false),
        &[
            enc_mov32i(4, 1.5_f32.to_bits()),
            enc_mov32i(5, 0.5_f32.to_bits()),
            texs_2d_lz,
            enc_exit(),
        ],
    );
    assert_eq!(
        w22c_draw_fs_2x2(&mut session, &fs_unnorm, 0.0, 1),
        [128, 10, 20, 255]
    );
    assert_eq!(session.finish().unwrap().error_count, 0);
}

#[test]
fn rtx_w22c_b4_mirror_clamp_mipmap_none_and_vs_unnorm() {
    let mut session = w22c_open_2x2_rgba_session();
    let id_swiz = [
        vk::ComponentSwizzle::R,
        vk::ComponentSwizzle::G,
        vk::ComponentSwizzle::B,
        vk::ComponentSwizzle::A,
    ];
    // 2x2 RGBA8 texture: (0,0)=red, (1,0)=green, (0,1)=blue, (1,1)=white.
    let tex_2x2: [u8; 16] = [
        255, 0, 0, 255, // (0,0)
        0, 255, 0, 255, // (1,0)
        0, 0, 255, 255, // (0,1)
        255, 255, 255, 255, // (1,1)
    ];
    let reg_2x2 = vec![Maxwell3dMipCopyRegion {
        mip_level: 0,
        width: 2,
        height: 2,
        depth: 1,
        buffer_offset: 0,
        buffer_row_length: 0,
        buffer_image_height: 0,
    }];
    // [B4] Live RX 9070 XT check: MirrorClampToEdge + MipmapFilter::None ([0.0, 0.25]) +
    // excessive mip_lod_bias (clamped to maxSamplerLodBias) -> 0 Validation Layer errors!
    let sampler = Maxwell3dSamplerConfig {
        address_u: Maxwell3dAddressMode::MirrorClampToEdge,
        address_v: Maxwell3dAddressMode::MirrorClampToEdge,
        address_w: Maxwell3dAddressMode::MirrorClampToEdge,
        min_lod_bits: 0.0_f32.to_bits(),
        max_lod_bits: 0.25_f32.to_bits(),
        mip_lod_bias_bits: 999.0_f32.to_bits(),
        ..Maxwell3dSamplerConfig::default()
    };
    let upload = w22c_make_2d_upload(
        vk::Format::R8G8B8A8_UNORM,
        false,
        vk::ImageAspectFlags::COLOR,
        2,
        2,
        1,
        id_swiz,
        sampler,
        reg_2x2,
        &tex_2x2,
    );
    session
        .upload_texture(ShaderStage::Fragment, 0, &upload)
        .unwrap();
    // Sample at (-0.75, 0.25): MirrorClampToEdge mirrors -0.75 -> +0.75 (texel x=1, y=0 = green!).
    let texs_2d_lz = (0xD000u64 << 48)
        | (1u64 << 59)
        | (2u64 << 53)
        | (4u64 << 50)
        | (2u64 << 28)
        | (5u64 << 20)
        | PRED_PT
        | (4u64 << 8);
    let fs_mc = build_stream(
        MaxwellHeader::synthetic_fragment(&[], 0xF, false),
        &[
            enc_mov32i(4, (-0.75_f32).to_bits()),
            enc_mov32i(5, 0.25_f32.to_bits()),
            texs_2d_lz,
            enc_exit(),
        ],
    );
    assert_eq!(
        w22c_draw_fs_2x2(&mut session, &fs_mc, 0.0, 0),
        [0, 255, 0, 255]
    );

    // [B7] Exercise compile/draw with vs_unnormalized_tex_mask != 0 (distinct pipeline key).
    let vs = vs_passthrough_pos();
    let layout = pos_only_layout();
    let verts = fullscreen_triangle_verts();
    let desc_vs_unnorm = Maxwell3dDrawDesc {
        vs_bytecode: &vs,
        gs_bytecode: None,
        fs_bytecode: &fs_mc,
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
            vs_unnormalized_tex_mask: 1,
            ..RasterizerState::default()
        },
    };
    session.clear_target(Some([0.0; 4]), None).unwrap();
    session.draw_arrays(&desc_vs_unnorm, 3, 0).unwrap();
    let px_vs = session.readback_rgba().unwrap();
    assert_eq!([px_vs[0], px_vs[1], px_vs[2], px_vs[3]], [0, 255, 0, 255]);
    assert_eq!(session.finish().unwrap().error_count, 0);
}

#[test]
fn rtx_w23a_astc_4x4_and_8x8_sample() {
    use crate::astc::decode_astc_2d_surface;

    let mut session = w22c_open_2x2_rgba_session();
    let id_swiz = [
        vk::ComponentSwizzle::R,
        vk::ComponentSwizzle::G,
        vk::ComponentSwizzle::B,
        vk::ComponentSwizzle::A,
    ];
    // Build ASTC 2D LDR void-extent constant color blocks:
    // 1) 4x4 pure-green block: bits[11:0] = 0xDFC, coords all-ones (0x1FFF x4), RGBA16 = (0, 0xFFFF, 0, 0xFFFF).
    let make_void_extent = |r: u16, g: u16, b: u16, a: u16| -> [u8; 16] {
        let lo: u64 = 0xFFFF_FFFF_FFFF_FDFCu64;
        let hi: u64 =
            u64::from(r) | (u64::from(g) << 16) | (u64::from(b) << 32) | (u64::from(a) << 48);
        let mut out = [0u8; 16];
        out[0..8].copy_from_slice(&lo.to_le_bytes());
        out[8..16].copy_from_slice(&hi.to_le_bytes());
        out
    };
    let astc_4x4_green = make_void_extent(0, 0xFFFF, 0, 0xFFFF);
    let rgba_4x4 = decode_astc_2d_surface(&astc_4x4_green, 4, 4, 4, 4, false).unwrap();
    let reg_4x4 = vec![Maxwell3dMipCopyRegion {
        mip_level: 0,
        width: 4,
        height: 4,
        depth: 1,
        buffer_offset: 0,
        buffer_row_length: 0,
        buffer_image_height: 0,
    }];
    let up_4x4 = w22c_make_2d_upload(
        vk::Format::R8G8B8A8_UNORM,
        false,
        vk::ImageAspectFlags::COLOR,
        4,
        4,
        1,
        id_swiz,
        Maxwell3dSamplerConfig::default(),
        reg_4x4,
        &rgba_4x4,
    );
    session
        .upload_texture(ShaderStage::Fragment, 0, &up_4x4)
        .unwrap();
    let texs_2d_lz = (0xD000u64 << 48)
        | (1u64 << 59)
        | (2u64 << 53)
        | (4u64 << 50)
        | (2u64 << 28)
        | (5u64 << 20)
        | PRED_PT
        | (4u64 << 8);
    let fs_sample = build_stream(
        MaxwellHeader::synthetic_fragment(&[], 0xF, false),
        &[
            enc_mov32i(4, 0.5_f32.to_bits()),
            enc_mov32i(5, 0.5_f32.to_bits()),
            texs_2d_lz,
            enc_exit(),
        ],
    );
    assert_eq!(
        w22c_draw_fs_2x2(&mut session, &fs_sample, 0.0, 0),
        [0, 255, 0, 255]
    );

    // 2) 8x8 pure-blue block sampled live on RX 9070 XT.
    let astc_8x8_blue = make_void_extent(0, 0, 0xFFFF, 0xFFFF);
    let rgba_8x8 = decode_astc_2d_surface(&astc_8x8_blue, 8, 8, 8, 8, false).unwrap();
    let reg_8x8 = vec![Maxwell3dMipCopyRegion {
        mip_level: 0,
        width: 8,
        height: 8,
        depth: 1,
        buffer_offset: 0,
        buffer_row_length: 0,
        buffer_image_height: 0,
    }];
    let up_8x8 = w22c_make_2d_upload(
        vk::Format::R8G8B8A8_UNORM,
        false,
        vk::ImageAspectFlags::COLOR,
        8,
        8,
        1,
        id_swiz,
        Maxwell3dSamplerConfig::default(),
        reg_8x8,
        &rgba_8x8,
    );
    session
        .upload_texture(ShaderStage::Fragment, 0, &up_8x8)
        .unwrap();
    assert_eq!(
        w22c_draw_fs_2x2(&mut session, &fs_sample, 0.0, 0),
        [0, 0, 255, 255]
    );
    assert_eq!(session.finish().unwrap().error_count, 0);
}

#[test]
fn rtx_w22c_d6_vs_texs_unnormalized_tex_mask() {
    // Wave 22C [D6]: Live RX 9070 XT draw with TEXS in Vertex Shader directly exercising
    // `vs_cfg.unnormalized_tex_mask` (1 = divide by textureSize, 0 = normalized coords).
    let mut session = w22c_open_2x2_rgba_session();
    let id_swiz = [
        vk::ComponentSwizzle::R,
        vk::ComponentSwizzle::G,
        vk::ComponentSwizzle::B,
        vk::ComponentSwizzle::A,
    ];
    // 2x2 RGBA8 texture: (0,0)=red, (1,0)=green, (0,1)=blue, (1,1)=white.
    let tex_2x2: [u8; 16] = [
        255, 0, 0, 255, // (0,0)
        0, 255, 0, 255, // (1,0)
        0, 0, 255, 255, // (0,1)
        255, 255, 255, 255, // (1,1)
    ];
    let reg_2x2 = vec![Maxwell3dMipCopyRegion {
        mip_level: 0,
        width: 2,
        height: 2,
        depth: 1,
        buffer_offset: 0,
        buffer_row_length: 0,
        buffer_image_height: 0,
    }];
    let sampler = Maxwell3dSamplerConfig {
        address_u: Maxwell3dAddressMode::ClampToEdge,
        address_v: Maxwell3dAddressMode::ClampToEdge,
        address_w: Maxwell3dAddressMode::ClampToEdge,
        ..Maxwell3dSamplerConfig::default()
    };
    let upload = w22c_make_2d_upload(
        vk::Format::R8G8B8A8_UNORM,
        false,
        vk::ImageAspectFlags::COLOR,
        2,
        2,
        1,
        id_swiz,
        sampler,
        reg_2x2,
        &tex_2x2,
    );
    session
        .upload_texture(ShaderStage::Vertex, 0, &upload)
        .unwrap();

    // VS: read position, sample VS texture slot 0 at (0.75, 1.5), pass sampled RGBA in Generic0.
    // - Unnormalized (mask = 1): (0.75, 1.5) / (2.0, 2.0) = (0.375, 0.75) -> texel (0,1) = blue.
    // - Normalized (mask = 0): ClampToEdge((0.75, 1.5)) = (0.75, 1.0) -> texel (1,1) = white.
    let texs_2d_lz = (0xD000u64 << 48)
        | (1u64 << 59)
        | (2u64 << 53)
        | (4u64 << 50)
        | (2u64 << 28)
        | (5u64 << 20)
        | PRED_PT
        | (4u64 << 8);
    let vs_texs = build_stream(
        MaxwellHeader::synthetic_vertex(&[(0, 0xF)], 0xF, &[(0, 0xF)]),
        &[
            enc_ald(0, 0x80, 3),
            enc_ast(0, 0x70, 3),
            enc_mov32i(4, 0.75_f32.to_bits()),
            enc_mov32i(5, 1.5_f32.to_bits()),
            texs_2d_lz,
            enc_ast(0, 0x80, 3),
            enc_exit(),
        ],
    );
    let fs_pass_color = build_stream(
        MaxwellHeader::synthetic_fragment(
            &[(0, [viberden_shader::PixelImap::Perspective; 4])],
            0xF,
            false,
        ),
        &[
            enc_ipa(0, 0x20),
            enc_ipa(1, 0x21),
            enc_ipa(2, 0x22),
            enc_ipa(3, 0x23),
            enc_exit(),
        ],
    );
    let layout = pos_only_layout();
    let verts = fullscreen_triangle_verts();
    let draw_with_vs_mask = |session: &mut Maxwell3dVkSession, mask: u128| -> [u8; 4] {
        let desc = Maxwell3dDrawDesc {
            vs_bytecode: &vs_texs,
            gs_bytecode: None,
            fs_bytecode: &fs_pass_color,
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
                vs_unnormalized_tex_mask: mask,
                ..RasterizerState::default()
            },
        };
        session.clear_target(Some([0.0; 4]), None).unwrap();
        session.draw_arrays(&desc, 3, 0).unwrap();
        let px = session.readback_rgba().unwrap();
        [px[0], px[1], px[2], px[3]]
    };

    assert_eq!(draw_with_vs_mask(&mut session, 1), [0, 0, 255, 255]);
    assert_eq!(draw_with_vs_mask(&mut session, 0), [255, 255, 255, 255]);
    assert_eq!(session.finish().unwrap().error_count, 0);
}

#[test]
fn w23a_compressed_format_component_and_srgb_guards() {
    use super::formats::{UnsupportedHostFormatReason, map_tic_format_to_vk};
    use viberden_hw_spec::maxwell::descriptors::{ComponentType, TextureFormat};
    for bad_fmt in [
        TextureFormat::DXT1,
        TextureFormat::BC7U,
        TextureFormat::ASTC_2D_4X4,
    ] {
        assert_eq!(
            map_tic_format_to_vk(bad_fmt, [ComponentType::Snorm; 4], false),
            Err(UnsupportedHostFormatReason::TicFormatNotImplemented)
        );
    }
    for bc6h in [TextureFormat::BC6H_SF16, TextureFormat::BC6H_UF16] {
        assert_eq!(
            map_tic_format_to_vk(bc6h, [ComponentType::Float; 4], true),
            Err(UnsupportedHostFormatReason::TicFormatNotImplemented)
        );
        assert_eq!(
            map_tic_format_to_vk(bc6h, [ComponentType::Unorm; 4], false),
            Err(UnsupportedHostFormatReason::TicFormatNotImplemented)
        );
    }
}

#[test]
fn w25a_graphics_storage_image_binding_and_feature_gates() {
    use super::descriptors::{
        SsboBindingSpec, validate_ssbo_feature_gates, validate_storage_image_feature_gates,
    };
    use super::pipeline::merge_storage_image_bindings;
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
fn w25_delta1_pipeline_key_vs_cache_key_tracks_user_clip_enable() {
    let mut lim = test_device_limits();
    lim.shader_clip_distance = true;
    let tcfg = viberden_shader::TranslateConfig {
        device_caps: lim.to_shader_device_caps(),
        ..viberden_shader::TranslateConfig::default()
    };
    let vs = build_stream(
        MaxwellHeader::synthetic_vertex(&[(0, 0xF)], 0xF, &[]),
        &[enc_ald(0, 0x80, 3), enc_ast(0, 0x70, 3), enc_exit()],
    );
    let fs = fs_solid_color(0.0, 1.0, 0.0, 1.0);
    let layout = pos_only_layout();
    let make_key = |mask: u8| {
        compute_pipeline_key(
            &vs,
            &fs,
            &[MaxwellRtFormat::A8B8G8R8Unorm],
            MaxwellDepthFormat::D32SfloatS8Uint,
            Maxwell3dTopology::TriangleList,
            &layout,
            DepthState::default(),
            StencilState::default(),
            &[BlendState::default()],
            &RasterizerState {
                user_clip_enable: mask,
                ..RasterizerState::default()
            },
            &lim,
            &tcfg,
        )
        .unwrap()
    };
    let k0 = make_key(0x00);
    let k1 = make_key(0x01);
    let k5 = make_key(0x05);
    assert_ne!(k0.vs_cache_key, k1.vs_cache_key);
    assert_ne!(k1.vs_cache_key, k5.vs_cache_key);
}

#[test]
fn w24_delta1_b1_subgroup_caps_propagation_and_validation() {
    use super::descriptors::validate_spirv_subgroup_caps;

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
    use super::descriptors::validate_spirv_subgroup_caps;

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
fn w25a_geometry_shader_topology_key_and_feature_gate() {
    use super::pipeline::compute_pipeline_key_with_depth_policy;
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
            &[MaxwellRtFormat::A8B8G8R8Unorm],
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
        &[MaxwellRtFormat::A8B8G8R8Unorm],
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
        &[MaxwellRtFormat::A8B8G8R8Unorm],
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
        &[MaxwellRtFormat::A8B8G8R8Unorm],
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
        vk_format: vk::Format::R8G8B8A8_UNORM,
        is_bc: false,
        aspect: vk::ImageAspectFlags::COLOR,
        target: viberden_shader::TexTarget::Color2D,
        width: 1,
        height: 1,
        depth: 1,
        array_layers: 1,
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
fn w26a1_pipeline_cache_disk_roundtrip_and_corruption_fail_closed() {
    use super::pipeline_disk_cache::{
        PipelineCacheIdentity, decode_pipeline_cache_blob, encode_pipeline_cache_blob,
        load_pipeline_cache_from_disk, save_pipeline_cache_to_disk,
    };

    let id = PipelineCacheIdentity {
        vendor_id: 0x1002,
        device_id: 0x7550,
        pipeline_cache_uuid: [0xA5; 16],
    };
    let payload = b"vk-driver-cache-blob-v1";
    let encoded = encode_pipeline_cache_blob(&id, payload);
    assert_eq!(decode_pipeline_cache_blob(&id, &encoded), Ok(&payload[..]));

    // Truncated header, bad magic, wrong vendor/device/UUID, length mismatch, checksum mismatch.
    assert_eq!(
        decode_pipeline_cache_blob(&id, &encoded[..16]),
        Err("pipeline_cache_truncated_header")
    );
    let mut bad_magic = encoded.clone();
    bad_magic[0] ^= 0xFF;
    assert_eq!(
        decode_pipeline_cache_blob(&id, &bad_magic),
        Err("pipeline_cache_bad_magic")
    );
    let other_vendor = PipelineCacheIdentity {
        vendor_id: 0x10DE,
        ..id
    };
    assert_eq!(
        decode_pipeline_cache_blob(&other_vendor, &encoded),
        Err("pipeline_cache_device_identity_mismatch")
    );
    let mut bad_len = encoded.clone();
    bad_len.push(0x99);
    assert_eq!(
        decode_pipeline_cache_blob(&id, &bad_len),
        Err("pipeline_cache_length_mismatch")
    );
    let mut bad_crc = encoded.clone();
    *bad_crc.last_mut().unwrap() ^= 0x01;
    assert_eq!(
        decode_pipeline_cache_blob(&id, &bad_crc),
        Err("pipeline_cache_checksum_mismatch")
    );

    // Disk save/load roundtrip (including nested dir creation) + absent file + dir read error
    // + corrupted file + per-field device identity mismatches fail-closed with diagnostic.
    let mut bad_vendor = id;
    bad_vendor.vendor_id ^= 1;
    assert_eq!(
        decode_pipeline_cache_blob(&bad_vendor, &encoded),
        Err("pipeline_cache_device_identity_mismatch")
    );
    let mut bad_dev = id;
    bad_dev.device_id ^= 1;
    assert_eq!(
        decode_pipeline_cache_blob(&bad_dev, &encoded),
        Err("pipeline_cache_device_identity_mismatch")
    );
    let mut bad_uuid = id;
    bad_uuid.pipeline_cache_uuid[0] ^= 0xFF;
    assert_eq!(
        decode_pipeline_cache_blob(&bad_uuid, &encoded),
        Err("pipeline_cache_device_identity_mismatch")
    );

    let dir =
        std::env::temp_dir().join(format!("viberden-w26a1-pcache-dir-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    let path = dir.join("nested").join("cache.vbpca");
    assert_eq!(load_pipeline_cache_from_disk(&path, &id), (None, None));

    save_pipeline_cache_to_disk(&path, &id, payload).unwrap();
    let (loaded, diag) = load_pipeline_cache_from_disk(&path, &id);
    assert_eq!(loaded.as_deref(), Some(&payload[..]));
    assert!(diag.is_none());

    // Non-NotFound IO error (reading a directory) returns diagnostic, NOT silent (None, None).
    let (loaded_dir, diag_dir) = load_pipeline_cache_from_disk(&dir, &id);
    assert!(loaded_dir.is_none());
    assert!(
        diag_dir
            .as_deref()
            .is_some_and(|s| s.contains("read error"))
    );

    std::fs::write(&path, &bad_crc).unwrap();
    let (loaded_bad, diag_bad) = load_pipeline_cache_from_disk(&path, &id);
    assert!(loaded_bad.is_none());
    assert!(
        diag_bad
            .as_deref()
            .is_some_and(|s| s.contains("pipeline_cache_checksum_mismatch"))
    );

    // Bounded read cap (#322 [B2]): exact limit passes; limit + 1 fails closed before full alloc.
    let exact_payload = vec![0x5Au8; 64];
    save_pipeline_cache_to_disk(&path, &id, &exact_payload).unwrap();
    let (ok_lim, ok_diag) = load_pipeline_cache_from_disk_with_limit(&path, &id, 64);
    assert_eq!(ok_lim.as_deref(), Some(exact_payload.as_slice()));
    assert!(ok_diag.is_none());
    let over_payload = vec![0x5Au8; 65];
    // save_pipeline_cache_to_disk_with_limit rejects oversize blobs before writing (#322 [D1]).
    assert!(save_pipeline_cache_to_disk_with_limit(&path, &id, &exact_payload, 64).is_ok());
    assert!(save_pipeline_cache_to_disk_with_limit(&path, &id, &over_payload, 64).is_err());
    save_pipeline_cache_to_disk(&path, &id, &over_payload).unwrap();
    let (over_lim, over_diag) = load_pipeline_cache_from_disk_with_limit(&path, &id, 64);
    assert!(over_lim.is_none());
    assert!(
        over_diag
            .as_deref()
            .is_some_and(|s| s.contains("pipeline_cache_exceeds_max_size"))
    );
    // Header payload_len > MAX_PIPELINE_CACHE_BYTES is rejected; exact cap reaches length check.
    assert_eq!(MAX_PIPELINE_CACHE_BYTES, 256 * 1024 * 1024);
    let mut exact_cap_hdr = encode_pipeline_cache_blob(&id, &[]);
    let cap_len = u64::try_from(MAX_PIPELINE_CACHE_BYTES).unwrap();
    exact_cap_hdr[32..40].copy_from_slice(&cap_len.to_le_bytes());
    assert_eq!(
        decode_pipeline_cache_blob(&id, &exact_cap_hdr),
        Err("pipeline_cache_length_mismatch")
    );
    let mut huge_hdr = encode_pipeline_cache_blob(&id, &[]);
    let huge_len = cap_len + 1;
    huge_hdr[32..40].copy_from_slice(&huge_len.to_le_bytes());
    assert_eq!(
        decode_pipeline_cache_blob(&id, &huge_hdr),
        Err("pipeline_cache_exceeds_max_size")
    );

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn w27_d2_pipeline_cache_rejects_reparse_point_or_symlink() {
    use super::pipeline_disk_cache::{
        PipelineCacheIdentity, is_symlink_or_reparse_point, load_pipeline_cache_from_disk,
        save_pipeline_cache_to_disk,
    };

    let id = PipelineCacheIdentity {
        vendor_id: 0x1002,
        device_id: 0x7550,
        pipeline_cache_uuid: [0x5A; 16],
    };
    let root = std::env::temp_dir().join(format!(
        "viberden-w27-d2-reparse-guard-{}",
        std::process::id()
    ));
    let _ = std::fs::remove_dir_all(&root);
    let real_dir = root.join("real_target");
    let missing_dir = root.join("missing_target");
    let parent_link = root.join("parent_link");
    let dangling_parent = root.join("dangling_parent");
    let target_link = root.join("target_link");
    std::fs::create_dir_all(&real_dir).unwrap();

    let make_link = |link: &std::path::Path, target: &std::path::Path| -> bool {
        #[cfg(windows)]
        {
            std::process::Command::new("cmd")
                .args([
                    "/C",
                    "mklink",
                    "/J",
                    &link.to_string_lossy(),
                    &target.to_string_lossy(),
                ])
                .status()
                .is_ok_and(|s| s.success())
        }
        #[cfg(not(windows))]
        {
            std::os::unix::fs::symlink(target, link).is_ok()
        }
    };
    assert!(make_link(&parent_link, &real_dir));
    assert!(make_link(&dangling_parent, &missing_dir));
    assert!(make_link(&target_link, &real_dir));

    assert!(!is_symlink_or_reparse_point(&real_dir).unwrap());
    assert!(is_symlink_or_reparse_point(&parent_link).unwrap());
    assert!(is_symlink_or_reparse_point(&dangling_parent).unwrap());
    assert!(is_symlink_or_reparse_point(&target_link).unwrap());

    // Save/load through a junction/symlink parent MUST fail closed before touching target_dir.
    let via_parent = parent_link.join("maxwell3d.vkcache");
    let err_save_parent = save_pipeline_cache_to_disk(&via_parent, &id, b"blob").unwrap_err();
    assert!(format!("{err_save_parent:?}").contains("pipeline_cache_reparse_or_symlink_rejected"));
    assert!(!real_dir.join("maxwell3d.vkcache").exists());
    let (loaded_p, diag_p) = load_pipeline_cache_from_disk(&via_parent, &id);
    assert!(loaded_p.is_none());
    assert!(
        diag_p
            .as_deref()
            .is_some_and(|s| s.contains("pipeline_cache_reparse_or_symlink_rejected"))
    );

    // Save/load through a dangling junction/symlink parent MUST fail closed.
    let via_dangling = dangling_parent.join("maxwell3d.vkcache");
    let err_save_dangling = save_pipeline_cache_to_disk(&via_dangling, &id, b"blob").unwrap_err();
    assert!(
        format!("{err_save_dangling:?}").contains("pipeline_cache_reparse_or_symlink_rejected")
    );
    let (loaded_d, diag_d) = load_pipeline_cache_from_disk(&via_dangling, &id);
    assert!(loaded_d.is_none());
    assert!(
        diag_d
            .as_deref()
            .is_some_and(|s| s.contains("pipeline_cache_reparse_or_symlink_rejected"))
    );

    // Save/load when the target path itself is a junction/symlink MUST fail closed.
    let err_save_target = save_pipeline_cache_to_disk(&target_link, &id, b"blob").unwrap_err();
    assert!(format!("{err_save_target:?}").contains("pipeline_cache_reparse_or_symlink_rejected"));
    let (loaded_t, diag_t) = load_pipeline_cache_from_disk(&target_link, &id);
    assert!(loaded_t.is_none());
    assert!(
        diag_t
            .as_deref()
            .is_some_and(|s| s.contains("pipeline_cache_reparse_or_symlink_rejected"))
    );

    // Legitimate path inside real_dir continues to round-trip cleanly.
    let legit = real_dir.join("maxwell3d.vkcache");
    save_pipeline_cache_to_disk(&legit, &id, b"legit-blob").unwrap();
    let (loaded_ok, diag_ok) = load_pipeline_cache_from_disk(&legit, &id);
    assert_eq!(loaded_ok.as_deref(), Some(&b"legit-blob"[..]));
    assert!(diag_ok.is_none());

    // Non-NotFound metadata error (e.g., NUL byte -> InvalidInput) MUST fail closed.
    let bad_nul = std::path::Path::new("invalid\0cache_path");
    assert!(
        reject_reparse_or_symlink_entry(bad_nul)
            .unwrap_err()
            .contains("pipeline_cache_metadata_error")
    );

    let _ = std::fs::remove_dir_all(&root);
}

#[test]
fn rtx_w26a1_shared_backing_ssbo_aliasing() {
    use super::Maxwell3dSharedSsboGroup;
    use super::pipeline_disk_cache::{load_pipeline_cache_from_disk, save_pipeline_cache_to_disk};

    let ctx = VkHeadlessContext::new(&VkHeadlessConfig {
        require_validation: true,
        extra_instance_extensions: Vec::new(),
        extra_device_extensions: Vec::new(),
        device_name_filter: None,
    })
    .unwrap();
    let policies = PolicySet::resolve(&[], None).effective;
    let cfg = Maxwell3dSessionConfig::from_policy_set(1, 1, PixelFormat::Rgba8Unorm, &policies);
    let mut session = Maxwell3dVkSession::new(ctx, &cfg).unwrap();

    // FS with TWO RW SSBO bindings (c[0][0..8] and c[0][8..16]) pointing to the SAME shared
    // VkBuffer: writes 0x1234_5678 through SSBO 0, reads it back through SSBO 1, ORs 0x0000_0001
    // (via LOP32I/IADD32I -> 0x1234_5679), and stores back through SSBO 1.
    let enc_ldc64 = |dest: u8, cb: u8, off: u16| -> u64 {
        (0xEF90_u64 << 48)
            | (5u64 << 48)
            | (u64::from(cb & 0x1F) << 36)
            | (u64::from(off) << 20)
            | PRED_PT
            | (0xFFu64 << 8)
            | u64::from(dest)
    };
    let ldg_u32 = |dest: u8, addr: u8, off: u32| -> u64 {
        (0xEED4_u64 << 48)
            | (1u64 << 45)
            | (u64::from(off & 0x00FF_FFFF) << 20)
            | PRED_PT
            | (u64::from(addr) << 8)
            | u64::from(dest)
    };
    let stg_u32 = |addr: u8, val: u8, off: u32| -> u64 {
        (0xEEDC_u64 << 48)
            | (1u64 << 45)
            | (u64::from(off & 0x00FF_FFFF) << 20)
            | PRED_PT
            | (u64::from(addr) << 8)
            | u64::from(val)
    };
    let iadd32i = |dest: u8, src: u8, imm: u32| -> u64 {
        (0x1C00_u64 << 48)
            | (u64::from(imm) << 20)
            | PRED_PT
            | (u64::from(src) << 8)
            | u64::from(dest)
    };

    let vs = vs_passthrough_pos();
    let fs = build_stream(
        MaxwellHeader::synthetic_fragment(&[], 0xF, false),
        &[
            enc_ldc64(2, 0, 0),         // R2..R3 = SSBO 0 ptr
            enc_ldc64(4, 0, 8),         // R4..R5 = SSBO 1 ptr (same shared VkBuffer!)
            enc_mov32i(6, 0x1234_5678), // R6 = 0x1234_5678
            stg_u32(2, 6, 0),           // SSBO0[0] = 0x1234_5678
            ldg_u32(7, 4, 0),           // R7 = SSBO1[0] (reads 0x1234_5678 coherently!)
            iadd32i(7, 7, 1),           // R7 = 0x1234_5679
            stg_u32(4, 7, 4),           // SSBO1[1] = 0x1234_5679
            enc_mov32i(0, 1.0_f32.to_bits()),
            enc_mov32i(1, 0.0_f32.to_bits()),
            enc_mov32i(2, 0.0_f32.to_bits()),
            enc_mov32i(3, 1.0_f32.to_bits()),
            enc_exit(),
        ],
    );

    let layout = Maxwell3dVertexLayout {
        streams: vec![Maxwell3dVertexStreamLayout {
            binding: 0,
            stride: 8,
            input_rate: Maxwell3dVertexInputRate::Vertex,
        }],
        attributes: vec![Maxwell3dVertexAttribute {
            location: 0,
            binding: 0,
            format: Maxwell3dVertexFormat::Float2,
            offset: 0,
        }],
    };
    let tri: Vec<u8> = [-1.0_f32, -1.0, 3.0, -1.0, -1.0, 3.0]
        .iter()
        .flat_map(|f| f.to_le_bytes())
        .collect();
    let cb0 = vec![0u8; 32];
    let desc = Maxwell3dDrawDesc {
        vs_bytecode: &vs,
        gs_bytecode: None,
        fs_bytecode: &fs,
        topology: Maxwell3dTopology::TriangleList,
        vertex_layout: &layout,
        vertex_buffers: &[(0, &tri)],
        cbufs: &[(ShaderStage::Fragment, 0, &cb0)],
        viewport: Maxwell3dViewport::full_target(1, 1).unwrap(),
        scissor: Maxwell3dScissor::full_target(1, 1),
        depth_state: DepthState::default(),
        stencil_state: StencilState::default(),
        blend_state: BlendState::default(),
        rasterizer_state: RasterizerState::default(),
    };
    let b0 = viberden_shader::ssbo_descriptor_binding(ShaderStage::Fragment, 0);
    let b1 = viberden_shader::ssbo_descriptor_binding(ShaderStage::Fragment, 1);
    let shared_bytes = vec![0u8; 64];
    let members = [
        (ShaderStage::Fragment, b0, 0u64, 64u64),
        (ShaderStage::Fragment, b1, 0u64, 64u64),
    ];
    let shared_groups = [Maxwell3dSharedSsboGroup {
        readback_binding: b0,
        writable: true,
        bytes: &shared_bytes,
        members: &members,
    }];
    session.clear_target(Some([0.0; 4]), None).unwrap();
    let (ssbo_rb, _) = session
        .draw_arrays_instanced_mrt_with_shared_resources(
            &desc,
            &[],
            &[],
            &shared_groups,
            &[],
            3,
            1,
            0,
            0,
        )
        .unwrap();
    assert_eq!(ssbo_rb.len(), 1);
    assert_eq!(ssbo_rb[0].0, b0);
    let w0 = u32::from_le_bytes(ssbo_rb[0].1[0..4].try_into().unwrap());
    let w1 = u32::from_le_bytes(ssbo_rb[0].1[4..8].try_into().unwrap());
    assert_eq!(w0, 0x1234_5678);
    assert_eq!(w1, 0x1234_5679);

    // Also verify pipeline_cache_identity + export + disk round-trip on live RX 9070 XT.
    let ident = session.pipeline_cache_identity().unwrap();
    let driver_blob = session.export_pipeline_cache_bytes().unwrap();
    let cache_path = std::env::temp_dir().join(format!(
        "viberden-w26a1-live-pcache-{}.vbpca",
        std::process::id()
    ));
    save_pipeline_cache_to_disk(&cache_path, &ident, &driver_blob).unwrap();
    let (reloaded, diag) = load_pipeline_cache_from_disk(&cache_path, &ident);
    assert_eq!(reloaded.as_deref(), Some(driver_blob.as_slice()));
    assert!(diag.is_none());
    let _ = std::fs::remove_file(&cache_path);

    assert_eq!(session.finish().unwrap().error_count, 0);
}

#[test]
fn w26a1_d2_last_geo_stage_and_tess_validation() {
    use super::pipeline::{resolve_last_geometry_stage, stage_translate_config};
    use viberden_shader::{GeometryInputTopology, TranslateConfig};

    // 1) Last active pre-rasterization geometry stage selection (#304 [D2]).
    assert_eq!(
        resolve_last_geometry_stage(false, false),
        ShaderStage::Vertex
    );
    assert_eq!(
        resolve_last_geometry_stage(true, false),
        ShaderStage::TessEval
    );
    assert_eq!(
        resolve_last_geometry_stage(false, true),
        ShaderStage::Geometry
    );
    assert_eq!(
        resolve_last_geometry_stage(true, true),
        ShaderStage::Geometry
    );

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
    use super::pipeline::validate_tessellation_pair;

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
fn rtx_w26a1_tessellation_tcs_tes_and_clip_distance() {
    use super::pipeline::Maxwell3dTessellationStages;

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
fn w27a_resolution_scale_helpers_and_limit_guards() {
    use super::viewport::{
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
    use super::targets::{
        validate_readback_rgba_vk_format, validate_scaled_readback_blit_features,
    };
    use super::viewport::{resolve_draw_viewport_and_scissor, resolve_scaled_clear_rect};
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

#[test]
fn fnv1a_128_fast_detects_single_byte_changes_head_mid_tail() {
    let mut data = [0u8; 37];
    for (i, b) in data.iter_mut().enumerate() {
        *b = u8::try_from(i.wrapping_mul(13).wrapping_add(7) & 0xFF).unwrap();
    }
    let base = fnv1a_128_fast(&data);
    for idx in [0usize, 19, 31, 36] {
        let mut mutated = data;
        mutated[idx] ^= 0x01;
        let got = fnv1a_128_fast(&mutated);
        assert_ne!(
            got.0, base.0,
            "single-byte flip at offset {idx} must change h1"
        );
        assert_ne!(
            got.1, base.1,
            "single-byte flip at offset {idx} must change h2"
        );
    }
}

#[test]
fn gpu_texture_content_id_hit_skips_reupload_and_miss_reuploads() {
    let mut session = new_session(4, 4, PixelFormat::Rgba8Unorm);
    let pixels = [0xFFu8; 16];
    let mut upload = Maxwell3dTextureUpload {
        is_texel_buffer: false,
        vk_format: vk::Format::R8G8B8A8_UNORM,
        is_bc: false,
        aspect: vk::ImageAspectFlags::COLOR,
        target: viberden_shader::TexTarget::Color2D,
        width: 2,
        height: 2,
        depth: 1,
        array_layers: 1,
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
        data: &pixels,
        astc_gpu_block_dims: None,
        sampler: Maxwell3dSamplerConfig::default(),
    };

    session
        .upload_texture_with_content_id(ShaderStage::Fragment, 0, &upload, 42)
        .unwrap();
    let bound0 = *session
        .bound_textures
        .get(&(ShaderStage::Fragment.as_u8(), 0))
        .unwrap();

    // Identical content_id + metadata + sampler: must reuse VkImage, VkImageView, and VkSampler.
    session
        .upload_texture_with_content_id(ShaderStage::Fragment, 0, &upload, 42)
        .unwrap();
    let bound_hit = *session
        .bound_textures
        .get(&(ShaderStage::Fragment.as_u8(), 0))
        .unwrap();
    assert_eq!(
        bound_hit.image, bound0.image,
        "content_id cache hit must reuse VkImage"
    );
    assert_eq!(
        bound_hit.view, bound0.view,
        "identical swizzle must reuse VkImageView"
    );
    assert_eq!(
        bound_hit.sampler, bound0.sampler,
        "identical sampler must reuse VkSampler"
    );

    // Sampler change with same content_id: must reuse VkImage & VkImageView, only changing VkSampler.
    upload.sampler.min_filter = Maxwell3dFilter::Linear;
    session
        .upload_texture_with_content_id(ShaderStage::Fragment, 0, &upload, 42)
        .unwrap();
    let bound_sampler_change = *session
        .bound_textures
        .get(&(ShaderStage::Fragment.as_u8(), 0))
        .unwrap();
    assert_eq!(
        bound_sampler_change.image, bound0.image,
        "sampler change must reuse underlying VkImage"
    );
    assert_ne!(
        bound_sampler_change.sampler, bound0.sampler,
        "sampler change must select a different VkSampler"
    );

    // Cross-slot/stage + swizzle change with same content_id: must still reuse underlying VkImage!
    upload.swizzle[0] = vk::ComponentSwizzle::B;
    session
        .upload_texture_with_content_id(ShaderStage::Vertex, 1, &upload, 42)
        .unwrap();
    let bound_cross_slot = *session
        .bound_textures
        .get(&(ShaderStage::Vertex.as_u8(), 1))
        .unwrap();
    assert_eq!(
        bound_cross_slot.image, bound0.image,
        "cross-stage/slot/swizzle bind must reuse underlying VkImage"
    );
    assert_ne!(
        bound_cross_slot.view, bound0.view,
        "swizzle change must create a distinct VkImageView"
    );

    // New content_id: must create a new VkImage.
    session
        .upload_texture_with_content_id(ShaderStage::Fragment, 0, &upload, 43)
        .unwrap();
    let bound_id_miss = *session
        .bound_textures
        .get(&(ShaderStage::Fragment.as_u8(), 0))
        .unwrap();
    assert_ne!(
        bound_id_miss.image, bound0.image,
        "new content_id must trigger re-upload"
    );
    session.finish().unwrap();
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
        vk_format: vk::Format::R8G8B8A8_UNORM,
        is_bc: false,
        aspect: vk::ImageAspectFlags::COLOR,
        target: viberden_shader::TexTarget::Color2D,
        width: 2,
        height: 2,
        depth: 1,
        array_layers: 1,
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
fn vertex_buffer_size_clamp_prevents_stale_upload_ring_reads() {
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

    // Draw 1: populates the upload ring with 3 green vertices on binding 1.
    session.clear_color([0.0, 0.0, 0.0, 1.0]).unwrap();
    session.draw_arrays(&desc1, 3, 0).unwrap();
    let px1 = session.readback_color_raw().unwrap();
    assert_eq!(pixel_at(&px1, 4, 0, 0), [0, 255, 0, 255]);
    assert_eq!(pixel_at(&px1, 4, 3, 0), [0, 255, 0, 255]);

    // Draw 2: reuses the reset upload ring with only 1 vertex on binding 1, but draws 3 vertices.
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
        "OOB vertices must not read stale green bytes from draw 1 in upload ring"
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
        width: 2,
        height: 2,
        depth: 1,
        array_layers: 1,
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
        width: 2,
        height: 2,
        depth: 1,
        array_layers: 1,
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

#[test]
fn evict_resident_textures_by_content_ids_evicts_currently_bound_slot() {
    let mut session = new_session(2, 2, PixelFormat::Rgba8Unorm);
    let tex_pixels = [10u8, 20, 30, 255].repeat(4);
    let tex_upload = Maxwell3dTextureUpload {
        is_texel_buffer: false,
        width: 2,
        height: 2,
        depth: 1,
        array_layers: 1,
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
        mip_regions: std::sync::Arc::from([Maxwell3dMipCopyRegion {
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
    let cid = 0x5555_0001u64;
    session
        .upload_texture_with_content_id(ShaderStage::Fragment, 0, &tex_upload, cid)
        .unwrap();
    assert_eq!(session.resident_textures.len(), 1);
    assert_eq!(session.bound_textures.len(), 1);
    assert!(session.resident_texture_bytes > 0);

    let mut retired = Vec::new();
    session.evict_resident_textures_by_content_ids(&[cid], &mut retired);
    assert_eq!(retired.len(), 1);
    assert!(session.resident_textures.is_empty());
    assert!(session.bound_textures.is_empty());
    assert_eq!(session.resident_texture_bytes, 0);
    if let Some(ctx) = session.context.as_ref() {
        for tex in retired {
            tex.destroy(ctx);
        }
    }
    session.finish().unwrap();
}

#[test]
fn sampler_cache_evicts_lru_beyond_max_resident_samplers() {
    let mut session = new_session(2, 2, PixelFormat::Rgba8Unorm);
    let bound_cfg = Maxwell3dSamplerConfig {
        mip_lod_bias_bits: 0.0_f32.to_bits(),
        ..Default::default()
    };
    let bound_sampler = session.get_or_create_sampler(bound_cfg).unwrap();
    session.bound_textures.insert(
        (ShaderStage::Fragment.as_u8(), 0),
        crate::maxwell_3d_state::BoundTextureSlot {
            buffer_view: vk::BufferView::null(),
            image: vk::Image::null(),
            view: vk::ImageView::null(),
            sampler: bound_sampler,
            layout: vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
            fast_hit: None,
        },
    );

    for i in 1..=MAX_RESIDENT_SAMPLERS {
        let cfg = Maxwell3dSamplerConfig {
            mip_lod_bias_bits: (f32::from(u16::try_from(i).unwrap()) * 0.001).to_bits(),
            ..Default::default()
        };
        let _ = session.get_or_create_sampler(cfg).unwrap();
    }

    assert_eq!(session.sampler_cache.len(), MAX_RESIDENT_SAMPLERS);
    assert!(
        session.sampler_cache.contains_key(&bound_cfg),
        "currently bound sampler must not be evicted"
    );
    session.finish().unwrap();
}

#[test]
fn switch2_pipeline_key_distinguishes_shader_isa_and_normalizes_alpha_test_ref() {
    use viberden_shader::{AlphaTestConfig, AlphaTestFunc, ShaderIsa};

    let vs = vs_passthrough_pos();
    let fs = fs_solid_color(1.0, 0.0, 0.0, 1.0);
    let lim = test_device_limits();
    let tc = viberden_shader::TranslateConfig::default();
    let vl = pos_only_layout();
    let fmts = [MaxwellRtFormat::A8B8G8R8Unorm];
    let blends = [BlendState::default()];

    // 1. ShaderIsa::Maxwell vs ShaderIsa::Ampere must never collide in Maxwell3dPipelineKey.
    let k_maxwell = compute_pipeline_key(
        &vs,
        &fs,
        &fmts,
        MaxwellDepthFormat::D32SfloatS8Uint,
        Maxwell3dTopology::TriangleList,
        &vl,
        DepthState::default(),
        StencilState::default(),
        &blends,
        &RasterizerState {
            shader_isa: ShaderIsa::Maxwell,
            ..RasterizerState::default()
        },
        &lim,
        &tc,
    )
    .unwrap();
    let k_ampere = compute_pipeline_key(
        &vs,
        &fs,
        &fmts,
        MaxwellDepthFormat::D32SfloatS8Uint,
        Maxwell3dTopology::TriangleList,
        &vl,
        DepthState::default(),
        StencilState::default(),
        &blends,
        &RasterizerState {
            shader_isa: ShaderIsa::Ampere,
            ..RasterizerState::default()
        },
        &lim,
        &tc,
    )
    .unwrap();
    assert_eq!(k_maxwell.isa, ShaderIsa::Maxwell);
    assert_eq!(k_ampere.isa, ShaderIsa::Ampere);
    assert_ne!(k_maxwell, k_ampere);
    assert_ne!(k_maxwell.vs_cache_key, k_ampere.vs_cache_key);
    assert_ne!(k_maxwell.fs_cache_key, k_ampere.fs_cache_key);

    // 2. alpha_test_ref must be normalized/zeroed when alpha test is disabled (Always/Never)
    //    to prevent shader rebuild storms on Switch 2 (Vibeden commit 0b1ba0db).
    let k_at_always_a = compute_pipeline_key(
        &vs,
        &fs,
        &fmts,
        MaxwellDepthFormat::D32SfloatS8Uint,
        Maxwell3dTopology::TriangleList,
        &vl,
        DepthState::default(),
        StencilState::default(),
        &blends,
        &RasterizerState {
            alpha_test: Some(AlphaTestConfig {
                func: AlphaTestFunc::Always,
                ref_bits: 0.25_f32.to_bits(),
            }),
            ..RasterizerState::default()
        },
        &lim,
        &tc,
    )
    .unwrap();
    let k_at_always_b = compute_pipeline_key(
        &vs,
        &fs,
        &fmts,
        MaxwellDepthFormat::D32SfloatS8Uint,
        Maxwell3dTopology::TriangleList,
        &vl,
        DepthState::default(),
        StencilState::default(),
        &blends,
        &RasterizerState {
            alpha_test: Some(AlphaTestConfig {
                func: AlphaTestFunc::Always,
                ref_bits: 0.75_f32.to_bits(),
            }),
            ..RasterizerState::default()
        },
        &lim,
        &tc,
    )
    .unwrap();
    assert_eq!(k_at_always_a, k_maxwell);
    assert_eq!(k_at_always_b, k_maxwell);
    assert_eq!(k_at_always_a.rasterizer_state.alpha_test, None);

    let k_at_never_a = compute_pipeline_key(
        &vs,
        &fs,
        &fmts,
        MaxwellDepthFormat::D32SfloatS8Uint,
        Maxwell3dTopology::TriangleList,
        &vl,
        DepthState::default(),
        StencilState::default(),
        &blends,
        &RasterizerState {
            alpha_test: Some(AlphaTestConfig {
                func: AlphaTestFunc::Never,
                ref_bits: 0.25_f32.to_bits(),
            }),
            ..RasterizerState::default()
        },
        &lim,
        &tc,
    )
    .unwrap();
    let k_at_never_b = compute_pipeline_key(
        &vs,
        &fs,
        &fmts,
        MaxwellDepthFormat::D32SfloatS8Uint,
        Maxwell3dTopology::TriangleList,
        &vl,
        DepthState::default(),
        StencilState::default(),
        &blends,
        &RasterizerState {
            alpha_test: Some(AlphaTestConfig {
                func: AlphaTestFunc::Never,
                ref_bits: 0.75_f32.to_bits(),
            }),
            ..RasterizerState::default()
        },
        &lim,
        &tc,
    )
    .unwrap();
    assert_eq!(k_at_never_a, k_at_never_b);
    assert_eq!(
        k_at_never_a.rasterizer_state.alpha_test,
        Some(AlphaTestConfig {
            func: AlphaTestFunc::Never,
            ref_bits: 0,
        })
    );
}

#[test]
fn switch2_tic_format_42_x8z24_maps_to_depth() {
    use super::formats::{map_tic_format_to_vk, tic_format_aspect};
    use viberden_hw_spec::maxwell::{ComponentType, TextureFormat};

    let u = ComponentType::Unorm;
    let ui = ComponentType::Uint;
    let tf = TextureFormat::from_raw(42).unwrap();
    assert_eq!(tf.raw(), 0x2A);
    assert_eq!(tic_format_aspect(tf), vk::ImageAspectFlags::DEPTH);
    for ct in [[u, u, u, u], [u, ui, ui, ui], [u, ui, u, u]] {
        assert_eq!(
            map_tic_format_to_vk(tf, ct, false),
            Ok(vk::Format::D32_SFLOAT)
        );
        assert!(map_tic_format_to_vk(tf, ct, true).is_err());
    }
    assert!(map_tic_format_to_vk(tf, [ui, ui, ui, ui], false).is_err());
}

#[test]
fn present_sample_view_format_aliases_srgb_rts_to_unorm() {
    assert_eq!(
        Maxwell3dVkSession::present_sample_view_format(vk::Format::R8G8B8A8_SRGB),
        vk::Format::R8G8B8A8_UNORM
    );
    assert_eq!(
        Maxwell3dVkSession::present_sample_view_format(vk::Format::B8G8R8A8_SRGB),
        vk::Format::B8G8R8A8_UNORM
    );
    assert_eq!(
        Maxwell3dVkSession::present_sample_view_format(vk::Format::R8G8B8A8_UNORM),
        vk::Format::R8G8B8A8_UNORM
    );
    assert_eq!(
        Maxwell3dVkSession::present_sample_view_format(vk::Format::B8G8R8A8_UNORM),
        vk::Format::B8G8R8A8_UNORM
    );
    assert_eq!(
        Maxwell3dVkSession::present_sample_view_format(vk::Format::A2B10G10R10_UNORM_PACK32),
        vk::Format::A2B10G10R10_UNORM_PACK32
    );
}

#[test]
fn normalize_present_crop_elides_full_surface_identity_crop() {
    assert_eq!(
        Maxwell3dVkSession::normalize_present_crop(Some([0, 0, 2560, 1440]), 2560, 1440),
        None
    );
    assert_eq!(
        Maxwell3dVkSession::normalize_present_crop(Some([0, 0, 1920, 1080]), 2560, 1440),
        Some([0, 0, 1920, 1080])
    );
    assert_eq!(
        Maxwell3dVkSession::normalize_present_crop(Some([16, 0, 2544, 1440]), 2560, 1440),
        Some([16, 0, 2544, 1440])
    );
    assert_eq!(
        Maxwell3dVkSession::normalize_present_crop(None, 2560, 1440),
        None
    );
}
