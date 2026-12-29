//! Session tests by subject, with the shader encoders and layouts they share.

mod compute;
mod draw;
mod formats;
mod pipeline;
mod ssbos;
mod targets;
mod textures;
mod validation;

use std::sync::Arc;

use ash::vk;
use viberden_gpu_core::PixelFormat;
use viberden_hw_spec::maxwell::MaxwellRtFormat;
use viberden_policy::PolicySet;
use viberden_shader::frontend::maxwell::pack_bundles;
use viberden_shader::{MaxwellHeader, PixelImap, ShaderStage};

use super::limits::Maxwell3dDeviceLimits;
use super::vertex::{
    Maxwell3dTopology, Maxwell3dVertexAttribute, Maxwell3dVertexFormat, Maxwell3dVertexLayout,
};
use super::viewport::{Maxwell3dScissor, Maxwell3dViewport};
use super::{Maxwell3dDrawDesc, Maxwell3dSessionConfig, Maxwell3dVkSession};
use crate::maxwell_3d_state::{
    BlendState, DepthState, ListRestart, Maxwell3dMipCopyRegion, Maxwell3dSamplerConfig,
    Maxwell3dTextureUpload, RasterizerState, StencilState,
};
use crate::{VkHeadlessConfig, VkHeadlessContext};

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

fn new_async_session(width: u32, height: u32) -> Maxwell3dVkSession {
    let policies = PolicySet::resolve(&[], Some("async_pipeline_compile=graphics")).effective;
    let cfg =
        Maxwell3dSessionConfig::from_policy_set(width, height, PixelFormat::Rgba8Unorm, &policies);
    Maxwell3dVkSession::new(val_ctx(), &cfg).unwrap()
}

fn test_device_limits() -> Maxwell3dDeviceLimits {
    Maxwell3dDeviceLimits {
        shader_float16: true,
        shader_fp32_denorm_flush: true,
        mesh_shader: false,
        mesh_subgroup_size_32: false,
        list_restart: ListRestart::default(),
        max_mesh_draw_groups: 0,
        max_task_payload_bytes: 0,
        max_mesh_output_vertices: 0,
        max_mesh_output_primitives: 0,
        max_vertex_input_attributes: 16,
        max_vertex_input_bindings: 16,
        max_vertex_input_attribute_offset: 2047,
        max_vertex_input_binding_stride: 2048,
        max_uniform_buffer_range: 65_536,
        max_descriptor_set_uniform_buffers_dynamic: 8,
        max_descriptor_set_storage_buffers_dynamic: 4,
        max_per_stage_descriptor_storage_buffers: 16,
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
        storage_buffer_array_indexing: true,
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
        texel_window: None,
        vk_format,
        is_bc,
        aspect,
        target: viberden_shader::TexTarget::Color2D,
        width,
        height,
        depth: 1,
        array_layers: 1,
        view_layers: 1,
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
