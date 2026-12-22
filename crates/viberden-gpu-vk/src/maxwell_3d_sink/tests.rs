use std::collections::BTreeMap;
use std::sync::atomic::Ordering;

use ash::vk;
use viberden_gpu_core::maxwell::{
    BlockLinearSubrect, BlockLinearSurfaceDesc, DEFAULT_MAX_SURFACE_BYTES, GpuExecError,
    GpuExecLimits, GpuMemoryBus, MAX_CONST_BUFFER_SLOTS, Maxwell3dBlendState,
    Maxwell3dClearSnapshot, Maxwell3dConstBufferBinding, Maxwell3dDepthState,
    Maxwell3dDescriptorPool, Maxwell3dDrawSink, Maxwell3dDrawSnapshot,
    Maxwell3dIndexBufferSnapshot, Maxwell3dRenderTarget, Maxwell3dScissor as CoreScissor,
    Maxwell3dShaderProgramSnapshot, Maxwell3dSurfaceClip, Maxwell3dSurfaceLayout,
    Maxwell3dVertexAttrib, Maxwell3dVertexStream, Maxwell3dViewport as CoreViewport,
    Maxwell3dViewportSnapshot, Maxwell3dWindowOrigin, Maxwell3dWindowOriginMode,
    Maxwell3dZetaTarget, MaxwellChannelExecutor, NUM_BIND_GROUP_STAGES,
    block_linear_footprint_bytes, maxwell3d_reg, swizzle_subrect, unswizzle_subrect,
};
use viberden_gpu_core::pipeline::GpuVAddrRange;
use viberden_hw_spec::maxwell::{MaxwellRtFormat, MaxwellZetaFormat, TicDescriptor, i2m_reg};
use viberden_policy::PolicySet;
use viberden_session::ResolutionScale;
use viberden_shader::frontend::maxwell::pack_bundles;
use viberden_shader::{
    CbufBinding, MAX_SSBO_BIND_RANGE, MaxwellHeader, PixelImap, ShaderStage, TexTarget,
    Texture2dBinding, texture_2d_descriptor_binding,
};
use viberden_types::{ByteLen, ChannelHandle, GpuVAddr, WorkSeq};

use super::cbufs::{fetch_stage_cbufs, fetch_stage_cbufs_with_counter};
use super::exact_draw::validate_draw_preconditions;
use super::geometry::resolve_worker_draw_kind;
use super::ranges::PhysRangeCache;
use super::shader_code::{
    MAX_SHADER_CODE_BYTES, fetch_maxwell_shader_bytecode, forward_branch_target,
};
use super::ssbos::{
    SsboWritebackEntry, StageSsboAcc, fetch_stage_ssbos, fetch_stage_ssbos_with_root_tables,
    merge_depth_fallback_logs, trim_greedy_draw_ssbos_against_non_ssbos,
    validate_coalesced_ssbo_span,
};
use super::state::{
    map_draw_blend_state, map_draw_depth_state, map_draw_rasterizer_state, map_draw_scissor,
    map_draw_stencil_state, map_maxwell_blend_factor, map_maxwell_blend_op, map_maxwell_compare_op,
    map_maxwell_cull_face, map_maxwell_front_face, map_maxwell_rt_format, map_maxwell_stencil_op,
    map_maxwell_topology, map_maxwell_vertex_format, map_maxwell_vertex_layout,
    map_maxwell_vertex_layout_for_inputs, map_maxwell_viewport, resolve_draw_rasterizer_and_bias,
    resolve_fixed_point_size_bits, resolve_lower_left_frag_coord_height_bits,
    validate_zeta_matches,
};
use super::storage_images::{
    StageStorageImageAcc, check_cross_class_storage_image_aliases,
    check_cross_class_storage_image_aliases_with_extra_tex, fetch_all_draw_storage_images,
    fetch_all_draw_storage_images_with_gob_swap, fetch_stage_graphics_storage_images,
    write_storage_image_readbacks_to_bus,
};
use super::surface_io::{
    apply_zeta_clear_rect_ds, decode_supported_zeta_format, fetch_initial_zeta_for_draw,
    is_full_target_rect, merge_masked_color_rect, pack_zeta_depth_stencil, read_rt_pixels_from_bus,
    read_rt_pixels_with_swizzled, read_zeta_d32_from_bus, read_zeta_raw_from_bus,
    resolve_clear_rect, rt_pixel_width_and_format, supports_partial_clear_format,
    unpack_zeta_depth_stencil, write_rt_readback_to_bus, write_rt_readback_with_swizzled,
    write_zeta_d32_to_bus, write_zeta_raw_to_bus,
};
use super::texture_cache::{
    DrawScratchBuffers, TEXTURE_VOLATILE_COOLDOWN_HITS, TEXTURE_VOLATILE_PROMOTION_THRESHOLD,
    is_cacheable_texture_footprint,
};
use super::textures::{
    ResidentTexLookupCtx, compute_unnormalized_tex_masks, fetch_maxwell_textures_2d,
    fetch_maxwell_textures_2d_inner, fetch_maxwell_textures_2d_with_cache,
    try_resolve_resident_tex_binding,
};
use super::tic::{
    DecodedTexture2d, MAX_CACHEABLE_TEXTURE_BYTES, adjust_tile_size, build_sampler_from_tsc,
    ceil_div_u32, check_surface_limit, compute_block_linear_mip_layout,
    compute_tic_cache_footprint, decode_astc_2d_mip_chain, map_tsc_compare_op,
    map_tsc_max_anisotropy, read_from_snapshot, read_tic_texture_data,
    read_tic_texture_data_with_gob_swap_diag,
};
use super::worker::{
    ActiveSessionKey, OwnedSharedSsboGroup, WorkerDrawKind, WorkerHandle, WorkerMsg,
    map_worker_shared_ssbos, map_worker_storage_images, session_needs_recreate_for_samples,
    should_publish_resident_snapshot, worker_tess_stages,
};
use super::{
    BIND_GROUP_STAGE_FRAGMENT, VkMaxwell3dSink, VkMaxwell3dSinkConfig, vk_err_to_exec_err,
};
use crate::VkBackendError;
use crate::maxwell_3d::{
    Maxwell3dScissor, Maxwell3dTopology, Maxwell3dVertexAttribute, Maxwell3dVertexFormat,
    Maxwell3dVertexLayout, Maxwell3dVertexStreamLayout, Maxwell3dViewport, ResidentTexBinding,
    ResidentTexSource,
};
use crate::maxwell_3d_state::{
    BlendFactor, BlendOp, CompareOp, CullMode, FrontFace, Maxwell3dAddressMode, Maxwell3dFilter,
    Maxwell3dSamplerConfig, RasterizerState, f32_to_z24,
};

const PRED_PT: u64 = 7 << 16;

fn enc_exit() -> u64 {
    (0xE300u64 << 48) | PRED_PT | 0x0F
}

fn enc_nop() -> u64 {
    (0x50B0u64 << 48) | PRED_PT
}

fn enc_bra(pred_idx: u8, negated: bool, rel_bytes: i32) -> u64 {
    let field = u64::from(pred_idx & 7) | (u64::from(negated) << 3);
    let imm24 = u64::from(rel_bytes.cast_unsigned() & 0x00FF_FFFF);
    (0xE240u64 << 48) | (imm24 << 20) | (field << 16) | 0x0F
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

fn enc_ldc_b32(dest: u8, binding: u8, byte_off: u16) -> u64 {
    (0xEF90u64 << 48)
        | (4u64 << 48)
        | (u64::from(binding & 0x1F) << 36)
        | (u64::from(byte_off) << 20)
        | PRED_PT
        | (255u64 << 8)
        | u64::from(dest)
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

fn build_shader_stream(header: [u8; 80], insns: &[u64]) -> Vec<u8> {
    let mut out = Vec::from(header);
    out.extend_from_slice(&pack_bundles(insns));
    out
}

#[derive(Default)]
struct SparseBus {
    mem: BTreeMap<u64, u8>,
    syncpoints: Vec<u32>,
}

impl SparseBus {
    fn map_zero(&mut self, va: u64, len: usize) {
        for i in 0..len {
            self.mem.insert(va.wrapping_add(i as u64), 0);
        }
    }

    fn write_bytes(&mut self, va: u64, data: &[u8]) {
        for (i, &b) in data.iter().enumerate() {
            self.mem.insert(va.wrapping_add(i as u64), b);
        }
    }

    fn write_words(&mut self, va: u64, words: &[u32]) {
        for (i, &w) in words.iter().enumerate() {
            let off = u64::try_from(i).unwrap().wrapping_mul(4);
            self.write_bytes(va.wrapping_add(off), &w.to_le_bytes());
        }
    }

    fn read_bytes(&self, va: u64, len: usize) -> Vec<u8> {
        (0..len)
            .map(|i| *self.mem.get(&va.wrapping_add(i as u64)).unwrap())
            .collect()
    }
}

impl GpuMemoryBus for SparseBus {
    fn read_gpu(&mut self, gpu_va: GpuVAddr, dst: &mut [u8]) -> Result<(), GpuExecError> {
        let len = ByteLen::new(dst.len() as u64);
        for (i, slot) in dst.iter_mut().enumerate() {
            let addr = gpu_va.get().wrapping_add(i as u64);
            *slot = *self
                .mem
                .get(&addr)
                .ok_or(GpuExecError::UnmappedGpuVa { gpu_va, len })?;
        }
        Ok(())
    }

    fn write_gpu(&mut self, gpu_va: GpuVAddr, src: &[u8]) -> Result<(), GpuExecError> {
        let len = ByteLen::new(src.len() as u64);
        for (i, &b) in src.iter().enumerate() {
            let addr = gpu_va.get().wrapping_add(i as u64);
            let slot = self
                .mem
                .get_mut(&addr)
                .ok_or(GpuExecError::UnmappedGpuVa { gpu_va, len })?;
            *slot = b;
        }
        Ok(())
    }

    fn increment_syncpoint(&mut self, id: u32) -> Result<(), GpuExecError> {
        self.syncpoints.push(id);
        Ok(())
    }

    fn timestamp_ns(&self) -> u64 {
        1_000_000
    }
}

fn make_gpfifo_entry(addr: u64, word_count: usize) -> u64 {
    let lo = u32::try_from(addr & 0xFFFF_FFFC).unwrap();
    let hi = u32::try_from((addr >> 32) & 0xFF).unwrap();
    let len_bits = (u32::try_from(word_count).unwrap() & 0x001F_FFFF) << 10;
    u64::from(lo) | (u64::from(hi | len_bits) << 32)
}

fn push_one(words: &mut Vec<u32>, method: u16, arg: u32) {
    let hdr = (1u32 << 29) | (1u32 << 16) | u32::from(method);
    words.push(hdr);
    words.push(arg);
}

fn push_inc(words: &mut Vec<u32>, method: u16, args: &[u32]) {
    let count = u32::try_from(args.len()).unwrap();
    let hdr = (1u32 << 29) | (count << 16) | u32::from(method);
    words.push(hdr);
    words.extend_from_slice(args);
}

fn push_non_inc(words: &mut Vec<u32>, method: u16, args: &[u32]) {
    let count = u32::try_from(args.len()).unwrap();
    let hdr = (3u32 << 29) | (count << 16) | u32::from(method);
    words.push(hdr);
    words.extend_from_slice(args);
}

fn va_hi(va: u64) -> u32 {
    u32::try_from((va >> 32) & 0xFFFF_FFFF).unwrap()
}

fn va_lo(va: u64) -> u32 {
    u32::try_from(va & 0xFFFF_FFFF).unwrap()
}

fn encode_f32s(vals: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(vals.len().saturating_mul(4));
    for &v in vals {
        out.extend_from_slice(&v.to_le_bytes());
    }
    out
}

fn make_tic_a8b8g8r8(
    addr: u64,
    width: u32,
    height: u32,
    is_block_linear: bool,
    pitch_or_block_h: u32,
    tex_type: u32,
) -> [u32; 8] {
    // format=0x08 (A8B8G8R8), comp=[Unorm(2);4], swizzle=[R(2),G(3),B(4),A(5)]
    let w0 = 0x08u32
        | (2 << 7)
        | (2 << 10)
        | (2 << 13)
        | (2 << 16)
        | (2 << 19)
        | (3 << 22)
        | (4 << 25)
        | (5 << 28);
    let w1 = va_lo(addr);
    let hdr_ver = if is_block_linear { 3u32 } else { 2u32 };
    let w2 = (va_hi(addr) & 0xFFFF) | (hdr_ver << 21);
    let w3 = if is_block_linear {
        (pitch_or_block_h & 7) << 3
    } else {
        (pitch_or_block_h >> 5) & 0xFFFF
    };
    let w4 = (width.wrapping_sub(1) & 0xFFFF) | ((tex_type & 0xF) << 23);
    let w5 = (height.wrapping_sub(1) & 0xFFFF) | (1 << 31);
    [w0, w1, w2, w3, w4, w5, 0, 0]
}

fn make_tsc(wrap_u: u32, wrap_v: u32, mag: u32, min: u32) -> [u32; 8] {
    let w0 = (wrap_u & 7) | ((wrap_v & 7) << 3) | (2 << 6);
    let w1 = (mag & 3) | ((min & 3) << 4) | (1 << 6);
    [w0, w1, 0, 0, 0, 0, 0, 0]
}

fn encode_vertex_attrib(location: u8, stream: u8, offset: u16, size: u8, format: u8) -> u32 {
    let _ = location;
    u32::from(stream & 0x1F)
        | (u32::from(offset & 0x3FFF) << 7)
        | (u32::from(size & 0x3F) << 21)
        | (u32::from(format & 0x07) << 27)
}

fn push_bind_rt0(
    words: &mut Vec<u32>,
    addr: u64,
    width_or_pitch: u32,
    height: u32,
    format: u32,
    tile_mode: u32,
) {
    push_inc(
        words,
        maxwell3d_reg::RT_BASE,
        &[
            va_hi(addr),
            va_lo(addr),
            width_or_pitch,
            height,
            format,
            tile_mode,
            1,
        ],
    );
    push_one(words, maxwell3d_reg::RT_CONTROL, 1);
}

fn push_bind_viewport(words: &mut Vec<u32>, w: u32, h: u32) {
    let half_w = f32::from(u16::try_from(w).unwrap()) * 0.5;
    let half_h = f32::from(u16::try_from(h).unwrap()) * 0.5;
    push_inc(
        words,
        maxwell3d_reg::VIEWPORT_TRANSFORM_BASE,
        &[
            half_w.to_bits(),
            half_h.to_bits(),
            1.0f32.to_bits(),
            half_w.to_bits(),
            half_h.to_bits(),
            0.0f32.to_bits(),
        ],
    );
    push_inc(
        words,
        maxwell3d_reg::VIEWPORT_BASE,
        &[w << 16, h << 16, 0.0f32.to_bits(), 1.0f32.to_bits()],
    );
}

fn push_programs_and_vb(
    words: &mut Vec<u32>,
    prog_base: u64,
    vs_off: u32,
    fs_off: u32,
    vb_va: u64,
    vb_len: usize,
    stride: u32,
) {
    push_inc(
        words,
        maxwell3d_reg::PROGRAM_REGION_BASE,
        &[va_hi(prog_base), va_lo(prog_base)],
    );
    push_inc(words, maxwell3d_reg::PIPELINES_BASE + 0x10, &[1, vs_off]);
    push_inc(words, maxwell3d_reg::PIPELINES_BASE + 0x50, &[1, fs_off]);
    push_inc(
        words,
        maxwell3d_reg::VERTEX_STREAMS_BASE,
        &[(1 << 12) | stride, va_hi(vb_va), va_lo(vb_va)],
    );
    let vb_limit = vb_va
        .wrapping_add(u64::try_from(vb_len).unwrap())
        .wrapping_sub(1);
    push_inc(
        words,
        maxwell3d_reg::VERTEX_STREAM_LIMITS_BASE,
        &[va_hi(vb_limit), va_lo(vb_limit)],
    );
}

fn bl_full_rect(width_bytes: u32, height: u32) -> BlockLinearSubrect {
    BlockLinearSubrect {
        surface: BlockLinearSurfaceDesc {
            width_bytes,
            height,
            depth: 1,
            block_height_log2: 0,
            block_depth_log2: 0,
        },
        origin_x_bytes: 0,
        origin_y: 0,
        origin_z: 0,
        extent_x_bytes: width_bytes,
        num_lines: height,
        pitch_linear: width_bytes,
        reverse_linear_rows: false,
    }
}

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
fn shader_fetcher_handles_bra_unmapped_tail_and_fail_closed_cases() {
    let mut bus = SparseBus::default();
    // Zero VA and unmapped VA fail closed.
    assert!(fetch_maxwell_shader_bytecode(GpuVAddr::ZERO, ShaderStage::Vertex, &mut bus).is_err());
    assert!(
        fetch_maxwell_shader_bytecode(GpuVAddr::new(0x1000), ShaderStage::Vertex, &mut bus)
            .is_err()
    );

    // Stage mismatch fails closed.
    let fs_hdr = MaxwellHeader::synthetic_fragment(&[], 0xF, false);
    let fs_stream = build_shader_stream(fs_hdr, &[enc_exit()]);
    bus.write_bytes(0x2000, &fs_stream);
    assert!(
        fetch_maxwell_shader_bytecode(GpuVAddr::new(0x2000), ShaderStage::Vertex, &mut bus)
            .is_err()
    );
    assert_eq!(
        fetch_maxwell_shader_bytecode(GpuVAddr::new(0x2000), ShaderStage::Fragment, &mut bus)
            .unwrap(),
        fs_stream
    );

    // Forward BRA jumping past an earlier EXIT continues fetching through the target EXIT.
    // Bundle 0: slot0(off=8)=BRA +24 -> target 40 (bundle 1 slot0), slot1(off=16)=EXIT, slot2(off=24)=NOP
    // Bundle 1: slot0(off=40)=NOP, slot1(off=48)=EXIT
    let vs_hdr = MaxwellHeader::synthetic_vertex(&[], 0xF, &[]);
    let bra_stream = build_shader_stream(
        vs_hdr,
        &[
            enc_bra(0, false, 24),
            enc_exit(),
            enc_nop(),
            enc_nop(),
            enc_exit(),
        ],
    );
    bus.write_bytes(0x4000, &bra_stream);
    assert_eq!(
        fetch_maxwell_shader_bytecode(GpuVAddr::new(0x4000), ShaderStage::Vertex, &mut bus)
            .unwrap(),
        bra_stream
    );

    // Forward BRA targeting unmapped memory after an earlier EXIT stops cleanly on unmapped bundle.
    let unmapped_tail_stream =
        build_shader_stream(vs_hdr, &[enc_bra(0, false, 64), enc_exit(), enc_nop()]);
    bus.write_bytes(0x6000, &unmapped_tail_stream);
    assert_eq!(
        fetch_maxwell_shader_bytecode(GpuVAddr::new(0x6000), ShaderStage::Vertex, &mut bus)
            .unwrap(),
        unmapped_tail_stream
    );

    // Missing EXIT within ceiling fails closed.
    let mut no_exit = Vec::from(vs_hdr);
    let bundle_count = usize::try_from(MAX_SHADER_CODE_BYTES / 32).unwrap();
    let nop_bundle = pack_bundles(&[enc_nop(), enc_nop(), enc_nop()]);
    for _ in 0..bundle_count {
        no_exit.extend_from_slice(&nop_bundle);
    }
    bus.write_bytes(0x10_0000, &no_exit);
    assert!(
        fetch_maxwell_shader_bytecode(GpuVAddr::new(0x10_0000), ShaderStage::Vertex, &mut bus)
            .is_err()
    );
}

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "covers each texture layout with one fixture"
)]
fn texture_fetcher_and_rt_readback_cover_pitch_block_linear_and_fail_closed() {
    let mut bus = SparseBus::default();
    let (cb_va, header_va, sampler_va, pitch_tex_va, bl_tex_va) =
        (0x1000u64, 0x2000u64, 0x3000u64, 0x4000u64, 0x8000u64);

    let px: Vec<u8> = vec![
        10, 20, 30, 255, 40, 50, 60, 255, // row 0
        70, 80, 90, 255, 100, 110, 120, 255, // row 1
    ];
    bus.map_zero(pitch_tex_va, 64);
    bus.write_bytes(pitch_tex_va, &px[0..8]);
    bus.write_bytes(pitch_tex_va + 32, &px[8..16]);

    let bl_foot =
        usize::try_from(block_linear_footprint_bytes(8, 2, 1, 0, 0).unwrap().get()).unwrap();
    let mut tiled = vec![0u8; bl_foot];
    swizzle_subrect(&mut tiled, &px, bl_full_rect(8, 2)).unwrap();
    bus.write_bytes(bl_tex_va, &tiled);

    bus.write_words(
        header_va,
        &make_tic_a8b8g8r8(pitch_tex_va, 2, 2, false, 32, 1),
    );
    bus.write_words(
        header_va + 32,
        &make_tic_a8b8g8r8(bl_tex_va, 2, 2, true, 0, 7),
    );
    bus.write_words(sampler_va, &make_tsc(0, 1, 1, 2));
    bus.write_words(sampler_va + 32, &make_tsc(2, 0, 2, 1));
    let mut bad_tsc = make_tsc(3, 0, 1, 1);
    bad_tsc[4] = 0.5_f32.to_bits(); // non-standard custom border color fails closed
    bus.write_words(sampler_va + 64, &bad_tsc);
    bus.write_words(cb_va, &[0u32, 1u32 | (1u32 << 20), 2u32 << 20]);

    let mut cbufs = [None; MAX_CONST_BUFFER_SLOTS];
    cbufs[0] = Some(Maxwell3dConstBufferBinding {
        address: GpuVAddr::new(cb_va),
        size: 16,
    });
    let header_pool = Maxwell3dDescriptorPool {
        address: GpuVAddr::new(header_va),
        limit: 4,
    };
    let sampler_pool = Maxwell3dDescriptorPool {
        address: GpuVAddr::new(sampler_va),
        limit: 4,
    };
    let b0 = texture_2d_descriptor_binding(ShaderStage::Fragment, 0);
    let b1 = texture_2d_descriptor_binding(ShaderStage::Fragment, 1);
    let t2d = |binding, cbuf_byte_offset| Texture2dBinding {
        binding,
        cbuf_binding: None,
        cbuf_byte_offset,
        target: TexTarget::Color2D,
        query_only: false,
    };

    let decoded = fetch_maxwell_textures_2d(
        ShaderStage::Fragment,
        &[t2d(b0, 0), t2d(b1, 4)],
        &cbufs,
        0,
        false,
        header_pool,
        sampler_pool,
        &mut bus,
    )
    .unwrap();
    assert_eq!(decoded.len(), 2);
    assert_eq!(decoded[0].slot, 0);
    assert_eq!(&*decoded[0].pixels, px.as_slice());
    assert_eq!(
        decoded[0].sampler,
        Maxwell3dSamplerConfig {
            min_filter: Maxwell3dFilter::Linear,
            mag_filter: Maxwell3dFilter::Nearest,
            address_u: Maxwell3dAddressMode::Repeat,
            address_v: Maxwell3dAddressMode::MirroredRepeat,
            address_w: Maxwell3dAddressMode::ClampToEdge,
            max_lod_bits: 0.25_f32.to_bits(),
            ..Maxwell3dSamplerConfig::default()
        }
    );
    assert_eq!(decoded[1].slot, 1);
    assert_eq!(&*decoded[1].pixels, px.as_slice());
    assert_eq!(
        decoded[1].sampler,
        Maxwell3dSamplerConfig {
            min_filter: Maxwell3dFilter::Nearest,
            mag_filter: Maxwell3dFilter::Linear,
            address_u: Maxwell3dAddressMode::ClampToEdge,
            address_v: Maxwell3dAddressMode::Repeat,
            address_w: Maxwell3dAddressMode::ClampToEdge,
            max_lod_bits: 0.25_f32.to_bits(),
            ..Maxwell3dSamplerConfig::default()
        }
    );

    let single_b0 = |off: u32| [t2d(b0, off)];
    assert!(
        fetch_maxwell_textures_2d(
            ShaderStage::Fragment,
            &single_b0(8),
            &cbufs,
            0,
            false,
            header_pool,
            sampler_pool,
            &mut bus,
        )
        .is_err()
    );
    assert!(
        fetch_maxwell_textures_2d(
            ShaderStage::Fragment,
            &single_b0(0),
            &cbufs,
            1,
            false,
            header_pool,
            sampler_pool,
            &mut bus,
        )
        .is_err()
    );
    let oob_null = fetch_maxwell_textures_2d(
        ShaderStage::Fragment,
        &single_b0(4),
        &cbufs,
        0,
        false,
        Maxwell3dDescriptorPool {
            address: GpuVAddr::new(header_va),
            limit: 0,
        },
        sampler_pool,
        &mut bus,
    )
    .unwrap();
    assert_eq!(oob_null.len(), 1);
    assert_eq!((oob_null[0].width, oob_null[0].height), (1, 1));
    assert_eq!(oob_null[0].pixels.as_ref(), &[0u8, 0, 0, 0]);

    let rt_va = 0x2_0000u64;
    bus.map_zero(rt_va, 16);
    let rt_lin = Maxwell3dRenderTarget {
        layer_stride: 0,
        is_volume: false,
        slot: 0,
        address: GpuVAddr::new(rt_va),
        width: 8,
        height: 2,
        depth: 1,
        format: 0xCF,
        layout: Maxwell3dSurfaceLayout::Linear,
        range: GpuVAddrRange::new(GpuVAddr::new(rt_va), ByteLen::new(16)).unwrap(),
    };
    write_rt_readback_to_bus(&rt_lin, &px, &mut bus).unwrap();
    assert_eq!(bus.read_bytes(rt_va, 4), vec![10, 20, 30, 255]);
    assert!(write_rt_readback_to_bus(&rt_lin, &px[..12], &mut bus).is_err());
}

fn sample_draw_snapshot(rt: Maxwell3dRenderTarget) -> Maxwell3dDrawSnapshot {
    Maxwell3dDrawSnapshot {
        rt0: Some(rt),
        render_targets: vec![Some(rt)],
        zeta: None,
        viewport: Maxwell3dViewportSnapshot {
            scale: [2.0, 2.0, 1.0],
            translate: [2.0, 2.0, 0.0],
            clip: CoreViewport {
                x: 0,
                width: 4,
                y: 0,
                height: 4,
                depth_near_bits: 0.0f32.to_bits(),
                depth_far_bits: 1.0f32.to_bits(),
                clip_control: viberden_gpu_core::Maxwell3dViewportClipControl::default(),
            },
        },
        viewport_swizzle_raw: 0x6420,
        viewport_scale_offset_enable: true,
        depth_mode_minus_one_to_one: false,
        scissor: CoreScissor {
            enabled: false,
            min_x: 0,
            max_x: 0,
            min_y: 0,
            max_y: 0,
        },
        depth_state: Maxwell3dDepthState {
            test_enable: false,
            write_enable: false,
            compare_func: 2,
            bounds_test_enable: false,
            bounds_min_bits: 0,
            bounds_max_bits: 1.0_f32.to_bits(),
        },
        alpha_test: viberden_gpu_core::maxwell::Maxwell3dAlphaTestState::default(),
        stencil_state: viberden_gpu_core::maxwell::Maxwell3dStencilState::default(),
        blend_state: Maxwell3dBlendState {
            enable: false,
            color_op: 1,
            src_color_factor: 2,
            dst_color_factor: 1,
            alpha_op: 1,
            src_alpha_factor: 2,
            dst_alpha_factor: 1,
            color_write_mask: 0x0F,
        },
        blend_states: [Maxwell3dBlendState {
            enable: false,
            color_op: 1,
            src_color_factor: 2,
            dst_color_factor: 1,
            alpha_op: 1,
            src_alpha_factor: 2,
            dst_alpha_factor: 1,
            color_write_mask: 0x0F,
        }; 8],
        blend_color_bits: [0; 4],
        vertex_program: Maxwell3dShaderProgramSnapshot {
            enabled: true,
            gpu_va: GpuVAddr::new(0x9000),
            offset: 0,
        },
        tcs_program: Maxwell3dShaderProgramSnapshot {
            enabled: false,
            gpu_va: GpuVAddr::ZERO,
            offset: 0,
        },
        tes_program: Maxwell3dShaderProgramSnapshot {
            enabled: false,
            gpu_va: GpuVAddr::ZERO,
            offset: 0,
        },
        gs_program: Maxwell3dShaderProgramSnapshot {
            enabled: false,
            gpu_va: GpuVAddr::ZERO,
            offset: 0,
        },
        fragment_program: Maxwell3dShaderProgramSnapshot {
            enabled: true,
            gpu_va: GpuVAddr::new(0xA000),
            offset: 0,
        },
        const_buffers: [[None; MAX_CONST_BUFFER_SLOTS]; NUM_BIND_GROUP_STAGES],
        tic_pool: Maxwell3dDescriptorPool {
            address: GpuVAddr::ZERO,
            limit: 0,
        },
        tsc_pool: Maxwell3dDescriptorPool {
            address: GpuVAddr::ZERO,
            limit: 0,
        },
        vertex_streams: Vec::new(),
        vertex_attribs: Vec::new(),
        index_buffer: None,
        topology: 4,
        vertex_first: 0,
        vertex_count: 3,
        instance_count: 1,
        base_vertex: 0,
        base_instance: 0,
        draw_instance_offset: 0,
        cull_test_enable: false,
        front_face: 0x0901,
        cull_face: 0x0405,
        stencil_enable: false,
        color_mask_common: false,
        bindless_texture_cb_slot: 0,
        sampler_binding: 0,
        window_origin: Maxwell3dWindowOrigin::default(),
        surface_clip: Maxwell3dSurfaceClip::default(),
        framebuffer_srgb: true,
        point_size_bits: 1.0_f32.to_bits(),
        point_size_program_enable: false,
        point_sprite_enable: false,
        point_sprite_origin_top: false,
        rasterize_enable: true,
        polygon_mode_front: 0x1B02,
        polygon_mode_back: 0x1B02,
        polygon_offset: viberden_gpu_core::maxwell::Maxwell3dPolygonOffsetState::default(),
        primitive_restart: viberden_gpu_core::maxwell::Maxwell3dPrimitiveRestartState::default(),
        logic_op: viberden_gpu_core::maxwell::Maxwell3dLogicOpState {
            enable: false,
            op: 0x1503,
        },
        mandated_early_z: false,
        user_clip_enable: 0,
        user_clip_op: 0,
        msaa_mode: viberden_gpu_core::Maxwell3dMsaaMode::Ms1x1,
        is_ampere_shader: false,
        native_root_tables: None,
        transform_feedback: None,
    }
}

#[test]
fn lazy_worker_never_spawns_without_3d_ops_and_rejects_invalid_snapshots() {
    let mut sink = VkMaxwell3dSink::new(VkMaxwell3dSinkConfig::default());
    assert!(!sink.has_spawned_worker());
    assert!(format!("{sink:?}").contains("worker_spawned: false"));

    let mut bus = SparseBus::default();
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
    let base_clear = Maxwell3dClearSnapshot {
        rt_index: 0,
        layer: 0,
        rt: Some(rt),
        zeta: None,
        clear_color: [0.0, 0.0, 0.0, 1.0],
        clear_color_bits: [0, 0, 0, 1.0_f32.to_bits()],
        clear_depth: 1.0,
        clear_stencil: 0,
        clear_r: true,
        clear_g: true,
        clear_b: true,
        clear_a: true,
        clear_z: false,
        clear_s: false,
        scissor: None,
        window_origin: Maxwell3dWindowOrigin::default(),
        surface_clip: Maxwell3dSurfaceClip::default(),
        framebuffer_srgb: true,
    };

    let mut bad = base_clear.clone();
    bad.clear_s = true;
    assert!(sink.clear(&bad, &mut bus).is_err());
    bad = base_clear.clone();
    bad.rt_index = 8;
    assert!(sink.clear(&bad, &mut bus).is_err());
    bad = base_clear.clone();
    bad.scissor = Some(CoreScissor {
        enabled: true,
        min_x: 4,
        max_x: 8,
        min_y: 0,
        max_y: 4,
    });
    assert_eq!(sink.clear(&bad, &mut bus), Ok(()));
    assert!(!sink.has_spawned_worker());
    bad = base_clear.clone();
    bad.rt = None;
    assert_eq!(
        sink.clear(&bad, &mut bus),
        Err(GpuExecError::InvalidSurface("maxwell3d_clear_missing_rt"))
    );
    bad = base_clear.clone();
    bad.clear_z = true;
    assert!(sink.clear(&bad, &mut bus).is_err());
    bad.zeta = Some(Maxwell3dZetaTarget {
        layer_stride: 0,
        is_volume: false,
        address: GpuVAddr::new(0x2000),
        width: 4,
        height: 4,
        depth: 1,
        format: 0x0B,
        layout: Maxwell3dSurfaceLayout::Linear,
        enabled: true,
        range: GpuVAddrRange::new(GpuVAddr::new(0x2000), ByteLen::new(64)).unwrap(),
    });
    assert!(sink.clear(&bad, &mut bus).is_err());
    bad.zeta.as_mut().unwrap().format = 0x0A;
    bad.zeta.as_mut().unwrap().width = 8;
    assert!(sink.clear(&bad, &mut bus).is_err());

    let base_draw = sample_draw_snapshot(rt);
    let mut bad_draw = base_draw.clone();
    bad_draw.instance_count = 2;
    assert!(sink.draw(&bad_draw, &mut bus).is_err());
    bad_draw = base_draw.clone();
    bad_draw.scissor = CoreScissor {
        enabled: true,
        min_x: 4,
        max_x: 2,
        min_y: 0,
        max_y: 4,
    };
    assert!(sink.draw(&bad_draw, &mut bus).is_err());
    bad_draw = base_draw;
    bad_draw.index_buffer = Some(Maxwell3dIndexBufferSnapshot {
        gpu_va: GpuVAddr::new(0xB000),
        limit: GpuVAddr::new(0xB003),
        format_bytes: 1,
        first: 0,
        count: 3,
        range: GpuVAddrRange::new(GpuVAddr::new(0xB000), ByteLen::new(3)).unwrap(),
    });
    assert!(sink.draw(&bad_draw, &mut bus).is_err());

    assert!(!sink.has_spawned_worker());
    assert_eq!(sink.finish().unwrap().error_count, 0);
    assert!(matches!(
        vk_err_to_exec_err(&VkBackendError::UnsupportedPacket("x")),
        GpuExecError::UnsupportedOp { .. }
    ));
    assert!(matches!(
        vk_err_to_exec_err(&VkBackendError::FenceExhausted),
        GpuExecError::InvalidSurface(_)
    ));
}

#[test]
fn rtx_e2e_clear_cbuf_upload_and_draw_arrays_pitch_and_block_linear() {
    let mut bus = SparseBus::default();
    let mut exec = MaxwellChannelExecutor::new(
        ChannelHandle::from_raw_parts(1, 1).unwrap(),
        GpuExecLimits::default(),
    )
    .unwrap();
    let mut sink = VkMaxwell3dSink::new(VkMaxwell3dSinkConfig {
        validation: true,
        ..VkMaxwell3dSinkConfig::default()
    });

    let (w, h) = (16u32, 16u32);
    let prog_base = 0x0010_0000u64;
    let (vs_off, fs_off) = (0x0000u32, 0x0400u32);
    let (vb_va, cb_va) = (0x0020_0000u64, 0x0021_0000u64);
    let (rt_pitch_va, rt_bl_va) = (0x0030_0000u64, 0x0040_0000u64);
    let (pb1_va, pb2_va) = (0x0050_0000u64, 0x0051_0000u64);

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
    bus.write_bytes(prog_base + u64::from(vs_off), &vs);
    bus.write_bytes(prog_base + u64::from(fs_off), &fs);

    let verts = encode_f32s(&[
        -1.0, -1.0, 0.0, 1.0, 3.0, -1.0, 0.0, 1.0, -1.0, 3.0, 0.0, 1.0,
    ]);
    bus.write_bytes(vb_va, &verts);
    bus.map_zero(cb_va, 16);
    bus.map_zero(rt_pitch_va, usize::try_from(w * h * 4).unwrap());
    let bl_foot = usize::try_from(
        block_linear_footprint_bytes(w * 4, h, 1, 0, 0)
            .unwrap()
            .get(),
    )
    .unwrap();
    bus.map_zero(rt_bl_va, bl_foot);

    let mut pb1 = Vec::new();
    push_one(&mut pb1, 0x0000, 0xB197);
    push_bind_rt0(&mut pb1, rt_pitch_va, w * 4, h, 0xD5, 1 << 12);
    push_bind_viewport(&mut pb1, w, h);
    push_inc(
        &mut pb1,
        maxwell3d_reg::CLEAR_COLOR_BASE,
        &[0, 0, 1.0f32.to_bits(), 1.0f32.to_bits()],
    );
    push_one(&mut pb1, maxwell3d_reg::CLEAR_SURFACE, 0x3C);
    push_one(&mut pb1, maxwell3d_reg::CONST_BUFFER_SIZE, 16);
    push_one(
        &mut pb1,
        maxwell3d_reg::CONST_BUFFER_ADDRESS_HIGH,
        va_hi(cb_va),
    );
    push_one(
        &mut pb1,
        maxwell3d_reg::CONST_BUFFER_ADDRESS_LOW,
        va_lo(cb_va),
    );
    push_one(&mut pb1, maxwell3d_reg::CONST_BUFFER_OFFSET, 0);
    push_non_inc(
        &mut pb1,
        maxwell3d_reg::CONST_BUFFER_DATA_FIRST,
        &[0, 1.0f32.to_bits(), 0, 1.0f32.to_bits()],
    );
    let frag_bg = maxwell3d_reg::BIND_GROUPS_BASE + 4 * maxwell3d_reg::BIND_GROUP_STRIDE;
    push_one(&mut pb1, frag_bg + maxwell3d_reg::BIND_GROUP_CB_OFFSET, 1);
    push_programs_and_vb(
        &mut pb1,
        prog_base,
        vs_off,
        fs_off,
        vb_va,
        verts.len(),
        0x10,
    );
    push_one(
        &mut pb1,
        maxwell3d_reg::VERTEX_ATTRIB_FORMAT_BASE,
        encode_vertex_attrib(0, 0, 0, 0x01, 7),
    );
    push_one(&mut pb1, maxwell3d_reg::COLOR_MASK_BASE, 0x1111);
    push_one(&mut pb1, maxwell3d_reg::DRAW_BEGIN, 4);
    push_one(&mut pb1, maxwell3d_reg::VERTEX_BUFFER_FIRST, 0);
    push_one(&mut pb1, maxwell3d_reg::VERTEX_BUFFER_COUNT, 3);
    push_one(&mut pb1, maxwell3d_reg::DRAW_END, 0);

    bus.write_words(pb1_va, &pb1);
    let stats1 = exec
        .submit_gpfifo_with_3d_sink(
            WorkSeq::new(1),
            &[make_gpfifo_entry(pb1_va, pb1.len())],
            &mut bus,
            &mut sink,
        )
        .unwrap();
    assert_eq!((stats1.clears_3d, stats1.draws_3d), (1, 1));
    assert!(sink.has_spawned_worker());
    assert_eq!(
        bus.read_bytes(rt_pitch_va + u64::from((8 * w + 8) * 4), 4),
        vec![0, 255, 0, 255]
    );

    let mut pb2 = Vec::new();
    push_bind_rt0(&mut pb2, rt_bl_va, w, h, 0xCF, 0);
    push_one(&mut pb2, maxwell3d_reg::CLEAR_SURFACE, 0x3C);
    push_one(&mut pb2, maxwell3d_reg::CONST_BUFFER_OFFSET, 0);
    push_non_inc(
        &mut pb2,
        maxwell3d_reg::CONST_BUFFER_DATA_FIRST,
        &[1.0f32.to_bits(), 0, 0, 1.0f32.to_bits()],
    );
    push_one(&mut pb2, maxwell3d_reg::DRAW_BEGIN, 4);
    push_one(&mut pb2, maxwell3d_reg::VERTEX_BUFFER_FIRST, 0);
    push_one(&mut pb2, maxwell3d_reg::VERTEX_BUFFER_COUNT, 3);
    push_one(&mut pb2, maxwell3d_reg::DRAW_END, 0);

    bus.write_words(pb2_va, &pb2);
    let stats2 = exec
        .submit_gpfifo_with_3d_sink(
            WorkSeq::new(2),
            &[make_gpfifo_entry(pb2_va, pb2.len())],
            &mut bus,
            &mut sink,
        )
        .unwrap();
    assert_eq!((stats2.clears_3d, stats2.draws_3d), (1, 1));

    let tiled_out = bus.read_bytes(rt_bl_va, bl_foot);
    let mut linear_bgra = vec![0u8; usize::try_from(w * h * 4).unwrap()];
    unswizzle_subrect(&mut linear_bgra, &tiled_out, bl_full_rect(w * 4, h)).unwrap();
    let center_off = usize::try_from((8 * w + 8) * 4).unwrap();
    assert_eq!(&linear_bgra[center_off..center_off + 4], &[0, 0, 255, 255]);
    let alive = sink.worker_alive_flag().unwrap();
    assert!(alive.load(Ordering::Acquire));
    assert_eq!(sink.finish().unwrap().error_count, 0);
    assert!(!alive.load(Ordering::Acquire));
}

fn setup_texs_depth_blend_bus(bus: &mut SparseBus, w: u32, h: u32) -> (usize, usize) {
    let vs = build_shader_stream(
        MaxwellHeader::synthetic_vertex(&[(0, 0xF), (1, 0x3)], 0xF, &[(0, 0x3)]),
        &[
            enc_ald(0, 0x80, 3),
            enc_ast(0, 0x70, 3),
            enc_ald(4, 0x90, 1),
            enc_ast(4, 0x80, 1),
            enc_exit(),
        ],
    );
    let fs = build_shader_stream(
        MaxwellHeader::synthetic_fragment(
            &[(
                0,
                [
                    PixelImap::Perspective,
                    PixelImap::Perspective,
                    PixelImap::Unused,
                    PixelImap::Unused,
                ],
            )],
            0xF,
            false,
        ),
        &[
            enc_ipa(4, 0x20),
            enc_ipa(5, 0x21),
            enc_texs_rgba_2d(0, 2, 4, 5, 0),
            enc_exit(),
        ],
    );
    bus.write_bytes(0x0010_0000, &vs);
    bus.write_bytes(0x0010_0400, &fs);

    let tex_px: Vec<u8> = vec![
        255, 0, 0, 255, 0, 255, 0, 128, // row 0
        255, 0, 0, 255, 0, 255, 0, 128, // row 1
    ];
    let tex_foot =
        usize::try_from(block_linear_footprint_bytes(8, 2, 1, 0, 0).unwrap().get()).unwrap();
    let mut tex_tiled = vec![0u8; tex_foot];
    swizzle_subrect(&mut tex_tiled, &tex_px, bl_full_rect(8, 2)).unwrap();
    bus.write_bytes(0x0025_0000, &tex_tiled);
    bus.write_words(
        0x0023_0000,
        &make_tic_a8b8g8r8(0x0025_0000, 2, 2, true, 0, 1),
    );
    bus.write_words(0x0024_0000, &make_tsc(2, 2, 1, 1));
    bus.write_words(0x0022_0000, &[0u32, 0, 0, 0]);

    let verts = encode_f32s(&[
        -1.0, -1.0, 0.5, 1.0, 0.25, 0.25, 3.0, -1.0, 0.5, 1.0, 0.25, 0.25, -1.0, 3.0, 0.5, 1.0,
        0.25, 0.25, // Tri 0 (z=0.5, red)
        -1.0, -1.0, 0.8, 1.0, 0.75, 0.25, 3.0, -1.0, 0.8, 1.0, 0.75, 0.25, -1.0, 3.0, 0.8, 1.0,
        0.75, 0.25, // Tri 1 (z=0.8, occluded)
        -1.0, -1.0, 0.2, 1.0, 0.75, 0.25, 3.0, -1.0, 0.2, 1.0, 0.75, 0.25, -1.0, 3.0, 0.2, 1.0,
        0.75, 0.25, // Tri 2 (z=0.2, alpha-blended green)
    ]);
    bus.write_bytes(0x0020_0000, &verts);
    let idx_bytes: Vec<u8> = (0u16..9u16).flat_map(u16::to_le_bytes).collect();
    bus.write_bytes(0x0021_0000, &idx_bytes);
    let rt_bytes = usize::try_from(w.wrapping_mul(h).wrapping_mul(4)).unwrap();
    bus.map_zero(0x0030_0000, rt_bytes);
    bus.map_zero(0x0031_0000, rt_bytes);
    (verts.len(), idx_bytes.len())
}

#[test]
fn rtx_e2e_draw_indexed_texs_block_linear_depth_and_alpha_blend() {
    let mut bus = SparseBus::default();
    let mut exec = MaxwellChannelExecutor::new(
        ChannelHandle::from_raw_parts(1, 2).unwrap(),
        GpuExecLimits::default(),
    )
    .unwrap();
    let mut sink = VkMaxwell3dSink::new(VkMaxwell3dSinkConfig {
        validation: true,
        ..VkMaxwell3dSinkConfig::default()
    });
    let (w, h) = (16u32, 16u32);
    let (vb_len, ib_len) = setup_texs_depth_blend_bus(&mut bus, w, h);

    let (rt_va, zeta_va, pb_va) = (0x0030_0000u64, 0x0031_0000u64, 0x0050_0000u64);
    let (ib_va, cb_va, header_va, sampler_va) = (
        0x0021_0000u64,
        0x0022_0000u64,
        0x0023_0000u64,
        0x0024_0000u64,
    );
    let mut pb = Vec::new();
    push_one(&mut pb, 0x0000, 0xB197);
    push_bind_rt0(&mut pb, rt_va, w * 4, h, 0xD5, 1 << 12);
    push_inc(
        &mut pb,
        maxwell3d_reg::ZETA_BASE,
        &[va_hi(zeta_va), va_lo(zeta_va), 0x0A, 1 << 12, 0],
    );
    push_inc(&mut pb, maxwell3d_reg::ZETA_SIZE_BASE, &[w, h, 1]);
    push_one(&mut pb, maxwell3d_reg::ZETA_ENABLE, 1);
    push_bind_viewport(&mut pb, w, h);
    push_inc(
        &mut pb,
        maxwell3d_reg::CLEAR_COLOR_BASE,
        &[0, 0, 0, 1.0f32.to_bits()],
    );
    push_one(&mut pb, maxwell3d_reg::CLEAR_DEPTH, 1.0f32.to_bits());
    push_one(&mut pb, maxwell3d_reg::CLEAR_SURFACE, 0x3D);
    push_inc(
        &mut pb,
        maxwell3d_reg::TEX_HEADER_BASE,
        &[va_hi(header_va), va_lo(header_va), 4],
    );
    push_inc(
        &mut pb,
        maxwell3d_reg::TEX_SAMPLER_BASE,
        &[va_hi(sampler_va), va_lo(sampler_va), 4],
    );
    push_one(&mut pb, maxwell3d_reg::CONST_BUFFER_SIZE, 16);
    push_one(
        &mut pb,
        maxwell3d_reg::CONST_BUFFER_ADDRESS_HIGH,
        va_hi(cb_va),
    );
    push_one(
        &mut pb,
        maxwell3d_reg::CONST_BUFFER_ADDRESS_LOW,
        va_lo(cb_va),
    );
    let frag_bg = maxwell3d_reg::BIND_GROUPS_BASE + 4 * maxwell3d_reg::BIND_GROUP_STRIDE;
    push_one(&mut pb, frag_bg + maxwell3d_reg::BIND_GROUP_CB_OFFSET, 1);
    push_programs_and_vb(&mut pb, 0x0010_0000, 0, 0x0400, 0x0020_0000, vb_len, 0x18);
    push_one(
        &mut pb,
        maxwell3d_reg::VERTEX_ATTRIB_FORMAT_BASE,
        encode_vertex_attrib(0, 0, 0, 0x01, 7),
    );
    push_one(
        &mut pb,
        maxwell3d_reg::VERTEX_ATTRIB_FORMAT_BASE + 1,
        encode_vertex_attrib(1, 0, 16, 0x04, 7),
    );
    push_one(&mut pb, maxwell3d_reg::COLOR_MASK_BASE, 0x1111);
    push_one(&mut pb, maxwell3d_reg::DEPTH_TEST_ENABLE, 1);
    push_one(&mut pb, maxwell3d_reg::DEPTH_WRITE_ENABLE, 1);
    push_one(&mut pb, maxwell3d_reg::DEPTH_TEST_FUNC, 2);

    let ib_limit = ib_va
        .wrapping_add(u64::try_from(ib_len).unwrap())
        .wrapping_sub(1);
    push_inc(
        &mut pb,
        maxwell3d_reg::INDEX_BUFFER_BASE,
        &[
            va_hi(ib_va),
            va_lo(ib_va),
            va_hi(ib_limit),
            va_lo(ib_limit),
            1,
            0,
        ],
    );
    push_one(&mut pb, maxwell3d_reg::DRAW_BEGIN, 4);
    push_one(&mut pb, maxwell3d_reg::INDEX_BUFFER_COUNT, 3);
    push_one(&mut pb, maxwell3d_reg::DRAW_END, 0);

    push_one(&mut pb, maxwell3d_reg::INDEX_BUFFER_BASE + 5, 3);
    push_one(&mut pb, maxwell3d_reg::DRAW_BEGIN, 4);
    push_one(&mut pb, maxwell3d_reg::INDEX_BUFFER_COUNT, 3);
    push_one(&mut pb, maxwell3d_reg::DRAW_END, 0);

    push_one(&mut pb, maxwell3d_reg::BLEND_PER_TARGET_ENABLED, 0);
    push_inc(
        &mut pb,
        maxwell3d_reg::BLEND_BASE,
        &[1, 1, 5, 6, 1, 2, 0, 6],
    );
    push_one(&mut pb, maxwell3d_reg::BLEND_ENABLE_BASE, 1);
    push_one(&mut pb, maxwell3d_reg::INDEX_BUFFER_BASE + 5, 6);
    push_one(&mut pb, maxwell3d_reg::DRAW_BEGIN, 4);
    push_one(&mut pb, maxwell3d_reg::INDEX_BUFFER_COUNT, 3);
    push_one(&mut pb, maxwell3d_reg::DRAW_END, 0);

    bus.write_words(pb_va, &pb);
    let stats = exec
        .submit_gpfifo_with_3d_sink(
            WorkSeq::new(1),
            &[make_gpfifo_entry(pb_va, pb.len())],
            &mut bus,
            &mut sink,
        )
        .unwrap();
    assert_eq!((stats.clears_3d, stats.draws_3d), (1, 3));

    let px = bus.read_bytes(rt_va + u64::from((8 * w + 8) * 4), 4);
    assert!((126..=129).contains(&px[0]), "expected R~127, got {px:?}");
    assert!((126..=129).contains(&px[1]), "expected G~128, got {px:?}");
    assert_eq!(px[2], 0, "expected B=0, got {px:?}");
    assert_eq!(px[3], 255, "expected A=255, got {px:?}");
    assert_eq!(sink.finish().unwrap().error_count, 0);
}

#[test]
fn edge_cases_cover_shader_tic_viewport_scissor_blend_and_limits() {
    assert_eq!(
        Maxwell3dTopology::from_maxwell_raw(0x3),
        Ok(Maxwell3dTopology::LineStrip)
    );
    assert_eq!(Maxwell3dVertexFormat::Float1.byte_size(), 4);
    assert!(check_surface_limit(DEFAULT_MAX_SURFACE_BYTES).is_ok());
    assert!(check_surface_limit(DEFAULT_MAX_SURFACE_BYTES + 1).is_err());

    // Viewport non-finite & overflow guards
    let base_vp = Maxwell3dViewportSnapshot {
        scale: [8.0, 4.0, 1.0],
        translate: [8.0, 4.0, 0.0],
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
    let bad_vps = [
        Maxwell3dViewportSnapshot {
            scale: [8.0, f32::NAN, 1.0],
            ..base_vp
        },
        Maxwell3dViewportSnapshot {
            translate: [f32::NAN, 4.0, 0.0],
            ..base_vp
        },
        Maxwell3dViewportSnapshot {
            translate: [8.0, f32::NAN, 0.0],
            ..base_vp
        },
        Maxwell3dViewportSnapshot {
            clip: CoreViewport {
                depth_near_bits: f32::NAN.to_bits(),
                ..base_vp.clip
            },
            ..base_vp
        },
        Maxwell3dViewportSnapshot {
            clip: CoreViewport {
                depth_far_bits: f32::NAN.to_bits(),
                ..base_vp.clip
            },
            ..base_vp
        },
    ];
    for vp in &bad_vps {
        assert!(
            map_maxwell_viewport(
                vp,
                Maxwell3dWindowOrigin::default(),
                Maxwell3dSurfaceClip::default(),
            )
            .is_err()
        );
    }

    // forward_branch_target boundaries: self/backward, normal forward, sched-word alignment, is_cbuf.
    assert_eq!(forward_branch_target(8, enc_bra(0, false, -8)), None);
    assert_eq!(forward_branch_target(8, enc_bra(0, false, -16)), None);
    assert_eq!(forward_branch_target(8, enc_bra(0, false, 0)), Some(16));
    assert_eq!(forward_branch_target(8, enc_bra(0, false, 16)), Some(40)); // 8+8+16 = 32 -> 40
    assert_eq!(
        forward_branch_target(8, enc_bra(0, false, 0) | (1u64 << 5)),
        None
    );

    // Shader fetcher edge cases
    let mut bus = SparseBus::default();
    let vs_hdr = MaxwellHeader::synthetic_vertex(&[], 0xF, &[]);
    // 1) Unmapped bundle BEFORE any EXIT fails closed with UnmappedGpuVa (not treated as clean stop).
    let nop_only = build_shader_stream(vs_hdr, &[enc_nop()]);
    bus.write_bytes(0x1000, &nop_only);
    assert!(matches!(
        fetch_maxwell_shader_bytecode(GpuVAddr::new(0x1000), ShaderStage::Vertex, &mut bus),
        Err(GpuExecError::UnmappedGpuVa { .. })
    ));
    // 2) Non-BRA instruction with bits [43:20] set does NOT extend max_bra_target past EXIT.
    let fake_bra_nop = enc_nop() | (0x40u64 << 20);
    let two_bundle =
        build_shader_stream(vs_hdr, &[fake_bra_nop, enc_exit(), enc_nop(), enc_exit()]);
    bus.write_bytes(0x2000, &two_bundle);
    assert_eq!(
        fetch_maxwell_shader_bytecode(GpuVAddr::new(0x2000), ShaderStage::Vertex, &mut bus)
            .unwrap()
            .len(),
        80 + 32
    );
    // 3) Predicated EXIT and non-T flow_test EXIT do NOT terminate fetch early.
    let pred_exit = (0xE300u64 << 48) | 0x0F; // @P0 EXIT
    let non_t_exit = (0xE300u64 << 48) | PRED_PT; // flow_test=0
    let multi_exit = build_shader_stream(vs_hdr, &[pred_exit, non_t_exit, enc_nop(), enc_exit()]);
    bus.write_bytes(0x3000, &multi_exit);
    assert_eq!(
        fetch_maxwell_shader_bytecode(GpuVAddr::new(0x3000), ShaderStage::Vertex, &mut bus)
            .unwrap()
            .len(),
        80 + 64
    );
    // 4) EXIT placed strictly AT MAX_SHADER_CODE_BYTES is beyond ceiling and fails closed.
    let mut at_ceiling = Vec::from(vs_hdr);
    let nop_b = pack_bundles(&[enc_nop(), enc_nop(), enc_nop()]);
    for _ in 0..(MAX_SHADER_CODE_BYTES / 32) {
        at_ceiling.extend_from_slice(&nop_b);
    }
    at_ceiling.extend_from_slice(&pack_bundles(&[enc_exit()]));
    bus.write_bytes(0x10_0000, &at_ceiling);
    assert!(
        fetch_maxwell_shader_bytecode(GpuVAddr::new(0x10_0000), ShaderStage::Vertex, &mut bus)
            .is_err()
    );
}

#[test]
fn shader_fetch_tracks_pbk_ssy_pcnt_forward_targets_and_sched_alignment() {
    let mut bus = SparseBus::default();
    let vs_hdr = MaxwellHeader::synthetic_vertex(&[], 0xF, &[]);
    let enc_conv = |op12: u64, rel_bytes: i32| -> u64 {
        let off24 = u64::from(rel_bytes.cast_unsigned() & 0x00FF_FFFF);
        (op12 << 48) | (off24 << 20) | PRED_PT | 0x0F
    };

    // 1) PBK, SSY, and PCNT forward targets each extend fetch past an early unconditional EXIT.
    // Slot 0 (0x08): PBK/SSY/PCNT +24 -> 0x28 (bundle 1); Slot 1 (0x10): EXIT;
    // Slot 3 (0x28): EXIT. Must fetch 2 bundles (80 + 64 bytes).
    for (idx, op12) in [0xE2A0u64, 0xE290u64, 0xE2B0u64].into_iter().enumerate() {
        let va = 0x4000u64.wrapping_add(u64::try_from(idx).unwrap() * 0x1000);
        let stream = build_shader_stream(
            vs_hdr,
            &[enc_conv(op12, 24), enc_exit(), enc_nop(), enc_exit()],
        );
        bus.write_bytes(va, &stream);
        let fetched =
            fetch_maxwell_shader_bytecode(GpuVAddr::new(va), ShaderStage::Vertex, &mut bus)
                .unwrap();
        assert_eq!(fetched.len(), 80 + 64, "op12=0x{op12:04x}");
    }

    // 2) Forward target landing on a bundle scheduling boundary (% 32 == 0) aligns to +8,
    // forcing fetch of bundle 1 even when early EXIT sits at end of bundle 0 (0x18).
    // Slot 0 (0x08): PBK +16 -> 0x20 (aligned to 0x28); Slot 2 (0x18): EXIT; Slot 3 (0x28): EXIT.
    let sched_stream = build_shader_stream(
        vs_hdr,
        &[enc_conv(0xE2A0, 16), enc_nop(), enc_exit(), enc_exit()],
    );
    bus.write_bytes(0x7000, &sched_stream);
    assert_eq!(
        fetch_maxwell_shader_bytecode(GpuVAddr::new(0x7000), ShaderStage::Vertex, &mut bus)
            .unwrap()
            .len(),
        80 + 64
    );

    // 3) is_cbuf = 1 (bit 5) on PBK / BRA is ignored and does NOT extend fetch past early EXIT.
    for cbuf_insn in [
        enc_conv(0xE2A0, 24) | (1u64 << 5),
        enc_bra(7, false, 24) | (1u64 << 5),
    ] {
        let va = 0x8000;
        let stream = build_shader_stream(vs_hdr, &[cbuf_insn, enc_exit(), enc_nop(), enc_exit()]);
        bus.write_bytes(va, &stream);
        assert_eq!(
            fetch_maxwell_shader_bytecode(GpuVAddr::new(va), ShaderStage::Vertex, &mut bus)
                .unwrap()
                .len(),
            80 + 32
        );
    }
}

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "covers scissor, blend, and clear draw guards"
)]
fn edge_cases_cover_scissor_blend_and_clear_draw_guards() {
    let upper = Maxwell3dWindowOrigin::default();
    let lower = Maxwell3dWindowOrigin {
        mode: Maxwell3dWindowOriginMode::LowerLeft,
        flip_y: false,
    };
    let clip8 = Maxwell3dSurfaceClip {
        x: 0,
        width: 16,
        y: 0,
        height: 8,
    };
    assert_eq!(
        map_draw_scissor(
            CoreScissor {
                enabled: true,
                min_x: 1,
                max_x: 5,
                min_y: 1,
                max_y: 3
            },
            upper,
            clip8,
            16,
            8,
        ),
        Ok(Maxwell3dScissor {
            x: 1,
            y: 1,
            width: 4,
            height: 2
        })
    );
    // Asymmetric LowerLeft scissor: clip_h=8, Y=[1,3) -> [5,7) (y=5, height=2).
    assert_eq!(
        map_draw_scissor(
            CoreScissor {
                enabled: true,
                min_x: 1,
                max_x: 5,
                min_y: 1,
                max_y: 3
            },
            lower,
            clip8,
            16,
            8,
        ),
        Ok(Maxwell3dScissor {
            x: 1,
            y: 5,
            width: 4,
            height: 2
        })
    );
    // Zero-area LowerLeft draw scissor (min_y >= clip_h) is valid in Vulkan (discards all).
    assert_eq!(
        map_draw_scissor(
            CoreScissor {
                enabled: true,
                min_x: 0,
                max_x: 4,
                min_y: 8,
                max_y: 10
            },
            lower,
            clip8,
            16,
            8,
        ),
        Ok(Maxwell3dScissor {
            x: 0,
            y: 0,
            width: 4,
            height: 0
        })
    );
    assert_eq!(
        map_draw_scissor(
            CoreScissor {
                enabled: true,
                min_x: 4,
                max_x: 4,
                min_y: 0,
                max_y: 4
            },
            upper,
            clip8,
            16,
            16
        ),
        Ok(Maxwell3dScissor {
            x: 4,
            y: 0,
            width: 0,
            height: 4
        })
    );
    assert_eq!(
        map_draw_scissor(
            CoreScissor {
                enabled: true,
                min_x: 0,
                max_x: 4,
                min_y: 4,
                max_y: 4
            },
            upper,
            clip8,
            16,
            16
        ),
        Ok(Maxwell3dScissor {
            x: 0,
            y: 4,
            width: 4,
            height: 0
        })
    );
    assert!(
        map_draw_scissor(
            CoreScissor {
                enabled: true,
                min_x: 0,
                max_x: 4,
                min_y: 5,
                max_y: 2
            },
            upper,
            clip8,
            16,
            16
        )
        .is_err()
    );

    let disabled_blend = map_draw_blend_state(Maxwell3dBlendState {
        enable: false,
        color_op: 0,
        src_color_factor: 0,
        dst_color_factor: 0,
        alpha_op: 0,
        src_alpha_factor: 0,
        dst_alpha_factor: 0,
        color_write_mask: 0xF5,
    })
    .unwrap();
    assert!(!disabled_blend.enable);
    assert_eq!(disabled_blend.color_write_mask, 0x05);
    let enabled_blend = map_draw_blend_state(Maxwell3dBlendState {
        enable: true,
        color_op: 1,
        src_color_factor: 2,
        dst_color_factor: 1,
        alpha_op: 1,
        src_alpha_factor: 2,
        dst_alpha_factor: 1,
        color_write_mask: 0xFA,
    })
    .unwrap();
    assert!(enabled_blend.enable);
    assert_eq!(enabled_blend.color_write_mask, 0x0A);
}

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "covers TIC, RT, cbuf, clear, and draw boundaries"
)]
fn edge_cases_cover_tic_rt_cbuf_clear_and_draw_boundaries() {
    let mut bus = SparseBus::default();
    let (cb_va, header_va, sampler_va, tex_va) = (0x1000u64, 0x2000u64, 0x3000u64, 0x4000u64);
    bus.map_zero(tex_va, 128);
    bus.write_words(cb_va, &[0u32]);
    bus.write_words(sampler_va, &make_tsc(0, 0, 1, 1));
    let mut cbufs = [None; MAX_CONST_BUFFER_SLOTS];
    cbufs[0] = Some(Maxwell3dConstBufferBinding {
        address: GpuVAddr::new(cb_va),
        size: 4,
    });
    let header_pool = Maxwell3dDescriptorPool {
        address: GpuVAddr::new(header_va),
        limit: 0,
    };
    let sampler_pool = Maxwell3dDescriptorPool {
        address: GpuVAddr::new(sampler_va),
        limit: 0,
    };
    let b0 = texture_2d_descriptor_binding(ShaderStage::Fragment, 0);
    let bind_at = |off| {
        [Texture2dBinding {
            binding: b0,
            cbuf_binding: None,
            cbuf_byte_offset: off,
            target: TexTarget::Color2D,
            query_only: false,
        }]
    };

    // Exact boundary: index == pool.limit (0 == 0), end_off == size (4 == 4), pitch_bytes == row_bytes (32 == 8*4)
    bus.write_words(header_va, &make_tic_a8b8g8r8(tex_va, 8, 2, false, 32, 1));
    assert!(
        fetch_maxwell_textures_2d(
            ShaderStage::Fragment,
            &bind_at(0),
            &cbufs,
            0,
            false,
            header_pool,
            sampler_pool,
            &mut bus,
        )
        .is_ok()
    );
    // end_off > size fails
    assert!(
        fetch_maxwell_textures_2d(
            ShaderStage::Fragment,
            &bind_at(4),
            &cbufs,
            0,
            false,
            header_pool,
            sampler_pool,
            &mut bus,
        )
        .is_err()
    );
    // pitch_bytes < row_bytes (width=16 => row_bytes=64 > pitch=32) fails
    bus.write_words(header_va, &make_tic_a8b8g8r8(tex_va, 16, 2, false, 32, 1));
    assert!(
        fetch_maxwell_textures_2d(
            ShaderStage::Fragment,
            &bind_at(0),
            &cbufs,
            0,
            false,
            header_pool,
            sampler_pool,
            &mut bus,
        )
        .is_err()
    );
    // Reject unimplemented format (0x16), invalid component combo (A8B8G8R8+Float).
    let mut bad_tics = [
        make_tic_a8b8g8r8(tex_va, 8, 2, false, 32, 1),
        make_tic_a8b8g8r8(tex_va, 8, 2, false, 32, 1),
    ];
    bad_tics[0][0] = (bad_tics[0][0] & !0x7F) | 0x16; // unsupported format
    bad_tics[1][0] = (bad_tics[1][0] & !(7 << 7)) | (7 << 7); // A8B8G8R8 + Float
    for tic_w in &bad_tics {
        bus.write_words(header_va, tic_w);
        assert!(
            fetch_maxwell_textures_2d(
                ShaderStage::Fragment,
                &[Texture2dBinding {
                    binding: b0,
                    cbuf_binding: None,
                    cbuf_byte_offset: 0,
                    target: TexTarget::Color2D,
                    query_only: false,
                }],
                &cbufs,
                0,
                false,
                header_pool,
                sampler_pool,
                &mut bus,
            )
            .is_err()
        );
    }
    // A 1D buffer TIC decodes as a texel buffer of `width` elements.
    bus.write_words(header_va, &make_tic_a8b8g8r8(tex_va, 8, 2, false, 32, 6));
    let texel_buffer = fetch_maxwell_textures_2d(
        ShaderStage::Fragment,
        &[Texture2dBinding {
            target: TexTarget::Color1D,
            ..bind_at(0)[0]
        }],
        &cbufs,
        0,
        false,
        header_pool,
        sampler_pool,
        &mut bus,
    )
    .unwrap();
    assert!(texel_buffer[0].is_texel_buffer);
    assert_eq!(texel_buffer[0].width, 8);
    // Zero addr TIC binds a valid 1x1 null texture (0, 0, 0, 1).
    bus.write_words(header_va, &make_tic_a8b8g8r8(0, 8, 2, false, 32, 1));
    let null_res = fetch_maxwell_textures_2d(
        ShaderStage::Fragment,
        &[Texture2dBinding {
            binding: b0,
            cbuf_binding: None,
            cbuf_byte_offset: 0,
            target: TexTarget::Color2D,
            query_only: false,
        }],
        &cbufs,
        0,
        false,
        header_pool,
        sampler_pool,
        &mut bus,
    )
    .unwrap();
    assert_eq!((null_res[0].width, null_res[0].height), (1, 1));
    assert_eq!(null_res[0].pixels.as_ref(), &[0u8, 0, 0, 0]);

    // Non-identity swizzle is now decoded into vk::ComponentSwizzle (Wave 22C);
    // sparse TICs decode via zero-filled unmapped reads; MSAA != 1x1 still fails closed.
    let mut swizzle_tic = make_tic_a8b8g8r8(tex_va, 8, 2, false, 32, 1);
    swizzle_tic[0] = (swizzle_tic[0] & !(7 << 19)) | (3 << 19); // X=G
    bus.write_words(header_va, &swizzle_tic);
    let swiz_dec = fetch_maxwell_textures_2d(
        ShaderStage::Fragment,
        &[Texture2dBinding {
            binding: b0,
            cbuf_binding: None,
            cbuf_byte_offset: 0,
            target: TexTarget::Color2D,
            query_only: false,
        }],
        &cbufs,
        0,
        false,
        header_pool,
        sampler_pool,
        &mut bus,
    )
    .unwrap();
    assert_eq!(swiz_dec[0].swizzle[0], vk::ComponentSwizzle::G);

    let mut sparse_tic = make_tic_a8b8g8r8(tex_va, 8, 2, false, 32, 1);
    sparse_tic[5] |= 1 << 30; // is_sparse
    bus.write_words(header_va, &sparse_tic);
    assert!(
        fetch_maxwell_textures_2d(
            ShaderStage::Fragment,
            &[Texture2dBinding {
                binding: b0,
                cbuf_binding: None,
                cbuf_byte_offset: 0,
                target: TexTarget::Color2D,
                query_only: false,
            }],
            &cbufs,
            0,
            false,
            header_pool,
            sampler_pool,
            &mut bus,
        )
        .is_ok()
    );

    let mut msaa_tic = make_tic_a8b8g8r8(tex_va, 8, 2, false, 32, 1);
    msaa_tic[7] |= 1 << 8; // Msaa2x1
    bus.write_words(header_va, &msaa_tic);
    assert_eq!(
        fetch_maxwell_textures_2d(
            ShaderStage::Fragment,
            &[Texture2dBinding {
                binding: b0,
                cbuf_binding: None,
                cbuf_byte_offset: 0,
                target: TexTarget::Color2D,
                query_only: false,
            }],
            &cbufs,
            0,
            false,
            header_pool,
            sampler_pool,
            &mut bus,
        ),
        Err(GpuExecError::UnsupportedOp {
            op: "maxwell3d_tic_msaa"
        })
    );

    // rt_pixel_width_and_format boundaries
}

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "covers RT, cbuf, clear, and draw boundaries"
)]
fn edge_cases_cover_rt_cbuf_clear_and_draw_boundaries() {
    let mut bus = SparseBus::default();
    let cb_va = 0x1000u64;
    let mut cbufs = [None; MAX_CONST_BUFFER_SLOTS];
    cbufs[0] = Some(Maxwell3dConstBufferBinding {
        address: GpuVAddr::new(cb_va),
        size: 4,
    });
    let mut rt = Maxwell3dRenderTarget {
        layer_stride: 0,
        is_volume: false,
        slot: 0,
        address: GpuVAddr::new(0x1000),
        width: 4,
        height: 1,
        depth: 1,
        format: 0xD5,
        layout: Maxwell3dSurfaceLayout::Linear,
        range: GpuVAddrRange::new(GpuVAddr::new(0x1000), ByteLen::new(4)).unwrap(),
    };
    assert_eq!(
        rt_pixel_width_and_format(&rt),
        Ok((1, MaxwellRtFormat::A8B8G8R8Unorm))
    );
    rt.width = 2;
    assert!(rt_pixel_width_and_format(&rt).is_err());
    rt.width = 6;
    assert!(rt_pixel_width_and_format(&rt).is_err());
    rt.width = 4;
    rt.height = 0;
    assert!(rt_pixel_width_and_format(&rt).is_err());
    rt.height = 1;
    rt.address = GpuVAddr::ZERO;
    assert!(rt_pixel_width_and_format(&rt).is_err());

    // fetch_stage_cbufs: bound.size < min_bytes zero-pads tail; unbound slot returns zero-filled min_bytes.
    bus.map_zero(cb_va, 32);
    let mut out_cbufs = Vec::new();
    assert!(
        fetch_stage_cbufs(
            ShaderStage::Fragment,
            &[CbufBinding {
                binding: 0,
                descriptor_binding: 0,
                max_byte_offset: 0
            }],
            0,
            &cbufs, // size=4 < min_bytes=16 -> zero-padded to 16
            &mut bus,
            &mut out_cbufs,
        )
        .is_ok()
    );
    assert_eq!(out_cbufs[0].2.len(), 16);
    out_cbufs.clear();
    assert!(
        fetch_stage_cbufs(
            ShaderStage::Fragment,
            &[CbufBinding {
                binding: 1,
                descriptor_binding: 1,
                max_byte_offset: 0
            }],
            0,
            &cbufs, // unbound slot -> zero-filled 16 bytes
            &mut bus,
            &mut out_cbufs,
        )
        .is_ok()
    );
    assert_eq!(out_cbufs[0].2, vec![0u8; 16]);
    out_cbufs.clear();

    cbufs[0].as_mut().unwrap().size = 32; // size=32 > min_bytes=16
    assert!(
        fetch_stage_cbufs(
            ShaderStage::Fragment,
            &[CbufBinding {
                binding: 0,
                descriptor_binding: 0,
                max_byte_offset: 0
            }],
            0,
            &cbufs,
            &mut bus,
            &mut out_cbufs,
        )
        .is_ok()
    );

    // Clear partial-channel & layer guards + draw mode/depth guards
    let mut sink = VkMaxwell3dSink::new(VkMaxwell3dSinkConfig::default());
    let valid_rt = Maxwell3dRenderTarget {
        address: GpuVAddr::new(0x1000),
        width: 16,
        height: 4,
        ..rt
    };
    let base_clear = Maxwell3dClearSnapshot {
        rt_index: 0,
        layer: 0,
        rt: Some(valid_rt),
        zeta: None,
        clear_color: [0.0; 4],
        clear_color_bits: [0; 4],
        clear_depth: 1.0,
        clear_stencil: 0,
        clear_r: true,
        clear_g: true,
        clear_b: true,
        clear_a: true,
        clear_z: false,
        clear_s: false,
        scissor: None,
        window_origin: Maxwell3dWindowOrigin::default(),
        surface_clip: Maxwell3dSurfaceClip::default(),
        framebuffer_srgb: true,
    };
    for mask in [
        (false, true, true, true),
        (true, false, true, true),
        (true, true, false, true),
        (true, false, false, false),
        (false, true, false, false),
        (false, false, true, false),
        (false, false, false, true),
    ] {
        let mut c = base_clear.clone();
        (c.clear_r, c.clear_g, c.clear_b, c.clear_a) = mask;
        assert!(sink.clear(&c, &mut bus).is_err());
    }
    let mut c_layer = base_clear.clone();
    c_layer.layer = 1;
    // The target has one layer, so there is nothing to clear in layer 1.
    assert_eq!(sink.clear(&c_layer, &mut bus), Ok(()));
    assert!(!sink.has_spawned_worker());

    // Hardware no-op clear (no color/depth/stencil bits) succeeds without spawning Vulkan.
    let mut c_noop = base_clear.clone();
    c_noop.rt = None;
    c_noop.clear_r = false;
    c_noop.clear_g = false;
    c_noop.clear_b = false;
    c_noop.clear_a = false;
    assert_eq!(sink.clear(&c_noop, &mut bus), Ok(()));

    // Depth-only clear without ZETA, wrong ZETA format, or without active session fails closed.
    let mut c_depth = c_noop;
    c_depth.clear_z = true;
    assert_eq!(
        sink.clear(&c_depth, &mut bus),
        Err(GpuExecError::InvalidSurface("maxwell3d_missing_zeta"))
    );
    c_depth.zeta = Some(Maxwell3dZetaTarget {
        layer_stride: 0,
        is_volume: false,
        address: GpuVAddr::new(0x2000),
        width: 4,
        height: 4,
        depth: 1,
        format: 0x0B,
        layout: Maxwell3dSurfaceLayout::Linear,
        enabled: true,
        range: GpuVAddrRange::new(GpuVAddr::new(0x2000), ByteLen::new(64)).unwrap(),
    });
    assert_eq!(
        sink.clear(&c_depth, &mut bus),
        Err(GpuExecError::UnsupportedOp {
            op: "maxwell3d_zeta_format"
        })
    );
    c_depth.zeta.as_mut().unwrap().format = 0x0A;
    bus.map_zero(0x2000, 64);
    c_depth.clear_depth = 0.5;
    // Depth-only clear BEFORE any Vulkan session writes directly to guest RAM without spawning worker!
    assert_eq!(sink.clear(&c_depth, &mut bus), Ok(()));
    assert_eq!(bus.read_bytes(0x2000, 4), 0.5f32.to_le_bytes().to_vec());
    // Out-of-range clear_depth fails closed.
    c_depth.clear_depth = 1.5;
    assert_eq!(
        sink.clear(&c_depth, &mut bus),
        Err(GpuExecError::InvalidSurface(
            "maxwell3d_invalid_clear_depth"
        ))
    );
    assert!(!sink.has_spawned_worker());
}

#[test]
fn edge_cases_cover_draw_base_vertex_instance_rt_and_finish() {
    let mut bus = SparseBus::default();
    let mut sink = VkMaxwell3dSink::new(VkMaxwell3dSinkConfig::default());
    let valid_rt = Maxwell3dRenderTarget {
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
    let base_draw = sample_draw_snapshot(valid_rt);
    let unsupported_mode = Err(GpuExecError::UnsupportedOp {
        op: "maxwell3d_draw_unsupported_mode",
    });
    let mut d = base_draw.clone();
    d.instance_count = 0;
    assert_eq!(
        sink.draw(&d, &mut bus),
        Err(GpuExecError::InvalidSurface("maxwell3d_zero_instances"))
    );
    d = base_draw.clone();
    d.cull_test_enable = true;
    d.cull_face = 0x9999;
    assert_eq!(
        sink.draw(&d, &mut bus),
        Err(GpuExecError::UnsupportedOp {
            op: "maxwell3d_cull_face",
        })
    );
    d = base_draw.clone();
    d.front_face = 0x9999;
    assert_eq!(
        sink.draw(&d, &mut bus),
        Err(GpuExecError::UnsupportedOp {
            op: "maxwell3d_front_face",
        })
    );
    // Maxwell `GLOBAL_BASE_VERTEX_INDEX` applies only to indexed draws; non-indexed
    // `DrawArrays` keeps `VERTEX_BUFFER_FIRST` even when `base_vertex` is non-zero or negative.
    let mut arrays_cmd = base_draw.clone();
    arrays_cmd.index_buffer = None;
    arrays_cmd.vertex_first = 2;
    arrays_cmd.vertex_count = 6;
    for bv in [7i32, -3i32] {
        arrays_cmd.base_vertex = bv;
        match resolve_worker_draw_kind(&arrays_cmd, &mut bus).unwrap() {
            WorkerDrawKind::Arrays {
                vertex_count,
                first_vertex,
            } => {
                assert_eq!(vertex_count, 6);
                assert_eq!(first_vertex, 2);
            }
            WorkerDrawKind::Indexed { .. } => panic!("expected Arrays draw"),
        }
    }
    let mut idx_bus = SparseBus::default();
    idx_bus.map_zero(0x1000, 64);
    let mut indexed_cmd = base_draw.clone();
    indexed_cmd.index_buffer = Some(Maxwell3dIndexBufferSnapshot {
        gpu_va: GpuVAddr::new(0x1000),
        limit: GpuVAddr::new(0x100C),
        range: GpuVAddrRange::new(GpuVAddr::new(0x1000), ByteLen::new(12)).unwrap(),
        format_bytes: 4,
        first: 1,
        count: 3,
    });
    for bv in [7i32, -3i32] {
        indexed_cmd.base_vertex = bv;
        match resolve_worker_draw_kind(&indexed_cmd, &mut idx_bus).unwrap() {
            WorkerDrawKind::Indexed {
                index_count,
                first_index,
                vertex_offset,
                ..
            } => {
                assert_eq!(index_count, 3);
                assert_eq!(first_index, 1);
                assert_eq!(vertex_offset, bv);
            }
            WorkerDrawKind::Arrays { .. } => panic!("expected Indexed draw"),
        }
    }
    d = base_draw.clone();
    d.rt0 = None;
    // RT_CONTROL = 0x82: a null slot is masked out and the bound one still sizes the draw.
    d.render_targets = vec![None, Some(valid_rt)];
    let sparse = validate_draw_preconditions(&d, &bus).unwrap();
    assert_eq!((sparse.pixel_width, sparse.height), (4, 4));
    assert_eq!(sparse.formats.len(), 2);
    assert!(sparse.rts[0].is_none() && sparse.rts[1].is_some());
    d = base_draw.clone();
    d.render_targets = vec![Some(valid_rt); 9];
    assert_eq!(sink.draw(&d, &mut bus), unsupported_mode);
    d = base_draw.clone();
    d.rt0 = None;
    d.render_targets = vec![None];
    d.viewport.clip.width = 0;
    d.viewport.clip.height = 0;
    d.surface_clip.width = 0;
    d.surface_clip.height = 0;
    assert_eq!(
        sink.draw(&d, &mut bus),
        Err(GpuExecError::InvalidSurface(
            "maxwell3d_draw_without_targets"
        ))
    );
    d = base_draw.clone();
    d.render_targets.clear();
    d.viewport.clip.width = 0;
    d.viewport.clip.height = 0;
    d.surface_clip.width = 0;
    d.surface_clip.height = 0;
    assert_eq!(
        sink.draw(&d, &mut bus),
        Err(GpuExecError::InvalidSurface(
            "maxwell3d_draw_without_targets"
        ))
    );
    d = base_draw.clone();
    d.vertex_program.enabled = false;
    assert_eq!(sink.draw(&d, &mut bus), unsupported_mode);
    d = base_draw.clone();
    // Without a pixel stage the bound color targets stay untouched (Z-prepass, shadow passes).
    d.fragment_program.enabled = false;
    let no_fs = validate_draw_preconditions(&d, &bus).unwrap();
    assert_eq!(
        no_fs.rts,
        [] as [std::option::Option<viberden_gpu_core::Maxwell3dRenderTarget>; 0]
    );
    assert_eq!((no_fs.pixel_width, no_fs.height), (4, 4));
    d = base_draw;
    d.depth_state.write_enable = true;
    assert_eq!(
        sink.draw(&d, &mut bus),
        Err(GpuExecError::InvalidSurface("maxwell3d_missing_zeta"))
    );
    assert!(!sink.has_spawned_worker());

    // finish() propagates disconnected worker error instead of returning Ok(Default).
    let (dead_tx, dead_rx) = std::sync::mpsc::sync_channel(1);
    drop(dead_rx);
    let mut dead_sink = VkMaxwell3dSink::new(VkMaxwell3dSinkConfig::default());
    dead_sink.worker = Some(WorkerHandle {
        tx: dead_tx,
        alive: std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false)),
        depth_reconfigures: std::sync::Arc::new(std::sync::atomic::AtomicU64::new(0)),
        join: None,
    });
    assert!(dead_sink.finish().is_err());
}

#[test]
fn rtx_u32_indexed_draw_and_drop_shuts_down_worker_cleanly() {
    let mut bus = SparseBus::default();
    let mut exec = MaxwellChannelExecutor::new(
        ChannelHandle::from_raw_parts(1, 3).unwrap(),
        GpuExecLimits::default(),
    )
    .unwrap();
    let mut sink = VkMaxwell3dSink::new(VkMaxwell3dSinkConfig {
        validation: true,
        ..VkMaxwell3dSinkConfig::default()
    });
    let (w, h) = (8u32, 8u32);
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
    // Vertices 0..3 are degenerate/offscreen; vertices 3..6 form the fullscreen triangle,
    // selected via GLOBAL_BASE_VERTEX_INDEX (0x050D) = 3 with U32 indices [0, 1, 2].
    let verts = encode_f32s(&[
        -2.0, -2.0, 0.0, 1.0, -2.0, -2.0, 0.0, 1.0, -2.0, -2.0, 0.0, 1.0, // 0..3 offscreen
        -1.0, -1.0, 0.0, 1.0, 3.0, -1.0, 0.0, 1.0, -1.0, 3.0, 0.0, 1.0, // 3..6 fullscreen
    ]);
    bus.write_bytes(0x0020_0000, &verts);
    bus.write_words(0x0021_0000, &[0u32, 1, 2]);
    bus.write_words(0x0022_0000, &[0, 0, 1.0f32.to_bits(), 1.0f32.to_bits()]);
    bus.map_zero(
        0x0030_0000,
        usize::try_from(w.wrapping_mul(h).wrapping_mul(4)).unwrap(),
    );

    let mut pb = Vec::new();
    push_one(&mut pb, 0x0000, 0xB197);
    push_bind_rt0(&mut pb, 0x0030_0000, w * 4, h, 0xD5, 1 << 12);
    push_bind_viewport(&mut pb, w, h);
    push_inc(
        &mut pb,
        maxwell3d_reg::CLEAR_COLOR_BASE,
        &[0, 0, 0, 1.0f32.to_bits()],
    );
    push_one(&mut pb, maxwell3d_reg::CLEAR_SURFACE, 0x3C);
    push_one(&mut pb, maxwell3d_reg::CONST_BUFFER_SIZE, 16);
    push_one(&mut pb, maxwell3d_reg::CONST_BUFFER_ADDRESS_HIGH, 0);
    push_one(
        &mut pb,
        maxwell3d_reg::CONST_BUFFER_ADDRESS_LOW,
        0x0022_0000,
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
    // Index buffer format=2 => U32 (4 bytes), GLOBAL_BASE_VERTEX_INDEX (0x050D) = 3
    push_one(&mut pb, 0x050D, 3);
    push_inc(
        &mut pb,
        maxwell3d_reg::INDEX_BUFFER_BASE,
        &[0, 0x0021_0000, 0, 0x0021_000B, 2, 0],
    );
    push_one(&mut pb, maxwell3d_reg::DRAW_BEGIN, 4);
    push_one(&mut pb, maxwell3d_reg::INDEX_BUFFER_COUNT, 3);
    push_one(&mut pb, maxwell3d_reg::DRAW_END, 0);

    bus.write_words(0x0050_0000, &pb);
    exec.submit_gpfifo_with_3d_sink(
        WorkSeq::new(1),
        &[make_gpfifo_entry(0x0050_0000, pb.len())],
        &mut bus,
        &mut sink,
    )
    .unwrap();
    assert_eq!(
        bus.read_bytes(0x0030_0000 + u64::from((4 * w + 4) * 4), 4),
        vec![0, 0, 255, 255]
    );
    let alive = sink.worker_alive_flag().unwrap();
    assert!(alive.load(Ordering::Acquire));
    drop(sink);
    assert!(!alive.load(Ordering::Acquire));
}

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

fn setup_solid_cbuf_shaders_and_right_half_vb(bus: &mut SparseBus) -> usize {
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
    // Right-half quad (2 tris covering NDC x in [0, 1], y in [-1, 1]) + left-half quad (NDC x in [-1, 0])
    let verts = encode_f32s(&[
        // 0..6: right half (x >= 0)
        0.0, -1.0, 0.5, 1.0, 1.0, -1.0, 0.5, 1.0, 1.0, 1.0, 0.5, 1.0, // tri A
        0.0, -1.0, 0.5, 1.0, 1.0, 1.0, 0.5, 1.0, 0.0, 1.0, 0.5, 1.0, // tri B
        // 6..12: left half (x <= 0)
        -1.0, -1.0, 0.5, 1.0, 0.0, -1.0, 0.5, 1.0, 0.0, 1.0, 0.5, 1.0, // tri C
        -1.0, -1.0, 0.5, 1.0, 0.0, 1.0, 0.5, 1.0, -1.0, 1.0, 0.5, 1.0, // tri D
    ]);
    bus.write_bytes(0x0020_0000, &verts);
    verts.len()
}

fn push_bind_solid_cbuf_and_vb(pb: &mut Vec<u32>, cb_va: u64, vb_len: usize, color: [f32; 4]) {
    push_one(pb, maxwell3d_reg::CONST_BUFFER_SIZE, 16);
    push_one(pb, maxwell3d_reg::CONST_BUFFER_ADDRESS_HIGH, va_hi(cb_va));
    push_one(pb, maxwell3d_reg::CONST_BUFFER_ADDRESS_LOW, va_lo(cb_va));
    push_one(pb, maxwell3d_reg::CONST_BUFFER_OFFSET, 0);
    push_non_inc(
        pb,
        maxwell3d_reg::CONST_BUFFER_DATA_FIRST,
        &[
            color[0].to_bits(),
            color[1].to_bits(),
            color[2].to_bits(),
            color[3].to_bits(),
        ],
    );
    let frag_bg = maxwell3d_reg::BIND_GROUPS_BASE + 4 * maxwell3d_reg::BIND_GROUP_STRIDE;
    push_one(pb, frag_bg + maxwell3d_reg::BIND_GROUP_CB_OFFSET, 1);
    push_programs_and_vb(pb, 0x0010_0000, 0, 0x0400, 0x0020_0000, vb_len, 0x10);
    push_one(
        pb,
        maxwell3d_reg::VERTEX_ATTRIB_FORMAT_BASE,
        encode_vertex_attrib(0, 0, 0, 0x01, 7),
    );
    push_one(pb, maxwell3d_reg::COLOR_MASK_BASE, 0x1111);
}

#[test]
fn rtx_b1_clear_i2m_write_then_draw_preserves_guest_texels() {
    let mut bus = SparseBus::default();
    let mut exec = MaxwellChannelExecutor::new(
        ChannelHandle::from_raw_parts(1, 5).unwrap(),
        GpuExecLimits::default(),
    )
    .unwrap();
    let mut sink = VkMaxwell3dSink::new(VkMaxwell3dSinkConfig {
        validation: true,
        ..VkMaxwell3dSinkConfig::default()
    });
    let (w, h) = (16u32, 16u32);
    let vb_len = setup_solid_cbuf_shaders_and_right_half_vb(&mut bus);
    let (cb_va, rt_lin_va, rt_bl_va) = (0x0022_0000u64, 0x0030_0000u64, 0x0040_0000u64);
    bus.map_zero(cb_va, 16);
    bus.map_zero(
        rt_lin_va,
        usize::try_from(w.wrapping_mul(h).wrapping_mul(4)).unwrap(),
    );
    let bl_foot = usize::try_from(
        block_linear_footprint_bytes(w * 4, h, 1, 0, 0)
            .unwrap()
            .get(),
    )
    .unwrap();
    bus.map_zero(rt_bl_va, bl_foot);

    // Pass 1 (Pitch-linear 0xD5): CLEAR -> I2M writes yellow [255,255,0,255] at (2,4) -> draw right-half red
    let mut pb1 = Vec::new();
    push_one(&mut pb1, 0x0000, 0xB197);
    push_bind_rt0(&mut pb1, rt_lin_va, w * 4, h, 0xD5, 1 << 12);
    push_bind_viewport(&mut pb1, w, h);
    push_inc(
        &mut pb1,
        maxwell3d_reg::CLEAR_COLOR_BASE,
        &[0, 0, 0, 1.0f32.to_bits()],
    );
    push_one(&mut pb1, maxwell3d_reg::CLEAR_SURFACE, 0x3C);
    // Inline I2M linear write of 1 pixel (4 bytes) at (x=2, y=4) -> byte offset (4*16+2)*4
    let i2m_lin_dst = rt_lin_va + u64::from((4 * w + 2) * 4);
    push_one(&mut pb1, i2m_reg::LINE_LENGTH_IN, 4);
    push_one(&mut pb1, i2m_reg::LINE_COUNT, 1);
    push_one(&mut pb1, i2m_reg::DST_ADDR_HIGH, va_hi(i2m_lin_dst));
    push_one(&mut pb1, i2m_reg::DST_ADDR_LOW, va_lo(i2m_lin_dst));
    push_one(&mut pb1, i2m_reg::DST_PITCH, 4);
    push_one(&mut pb1, i2m_reg::LAUNCH_EXEC, 1); // linear = bit 0
    push_one(
        &mut pb1,
        i2m_reg::LOAD_INLINE_DATA,
        u32::from_le_bytes([255, 255, 0, 255]),
    );
    push_bind_solid_cbuf_and_vb(&mut pb1, cb_va, vb_len, [1.0, 0.0, 0.0, 1.0]);
    push_one(&mut pb1, maxwell3d_reg::DRAW_BEGIN, 4);
    push_one(&mut pb1, maxwell3d_reg::VERTEX_BUFFER_FIRST, 0);
    push_one(&mut pb1, maxwell3d_reg::VERTEX_BUFFER_COUNT, 6);
    push_one(&mut pb1, maxwell3d_reg::DRAW_END, 0);

    bus.write_words(0x0050_0000, &pb1);
    exec.submit_gpfifo_with_3d_sink(
        WorkSeq::new(1),
        &[make_gpfifo_entry(0x0050_0000, pb1.len())],
        &mut bus,
        &mut sink,
    )
    .unwrap();
    assert_eq!(bus.read_bytes(i2m_lin_dst, 4), vec![255, 255, 0, 255]);
    assert_eq!(
        bus.read_bytes(rt_lin_va + u64::from((4 * w + 12) * 4), 4),
        vec![255, 0, 0, 255]
    );

    // Pass 2 (Block-linear 0xCF BGRA8): CLEAR -> I2M block-linear writes BGRA [255,255,0,255] at (2,4) -> draw right-half green
    let mut pb2 = Vec::new();
    push_bind_rt0(&mut pb2, rt_bl_va, w, h, 0xCF, 0);
    push_one(&mut pb2, maxwell3d_reg::CLEAR_SURFACE, 0x3C);
    push_one(&mut pb2, i2m_reg::LINE_LENGTH_IN, 4);
    push_one(&mut pb2, i2m_reg::LINE_COUNT, 1);
    push_one(&mut pb2, i2m_reg::DST_ADDR_HIGH, va_hi(rt_bl_va));
    push_one(&mut pb2, i2m_reg::DST_ADDR_LOW, va_lo(rt_bl_va));
    push_one(&mut pb2, i2m_reg::DST_BLOCK_SIZE, 0);
    push_one(&mut pb2, i2m_reg::DST_WIDTH, w * 4);
    push_one(&mut pb2, i2m_reg::DST_HEIGHT, h);
    push_one(&mut pb2, i2m_reg::DST_DEPTH, 1);
    push_one(&mut pb2, i2m_reg::DST_LAYER, 0);
    push_one(&mut pb2, i2m_reg::DST_X, 2 * 4);
    push_one(&mut pb2, i2m_reg::DST_Y, 4);
    push_one(&mut pb2, i2m_reg::LAUNCH_EXEC, 0); // block-linear
    push_one(
        &mut pb2,
        i2m_reg::LOAD_INLINE_DATA,
        u32::from_le_bytes([255, 255, 0, 255]),
    );
    push_one(&mut pb2, maxwell3d_reg::CONST_BUFFER_OFFSET, 0);
    push_non_inc(
        &mut pb2,
        maxwell3d_reg::CONST_BUFFER_DATA_FIRST,
        &[0, 1.0f32.to_bits(), 0, 1.0f32.to_bits()],
    );
    push_one(&mut pb2, maxwell3d_reg::DRAW_BEGIN, 4);
    push_one(&mut pb2, maxwell3d_reg::VERTEX_BUFFER_FIRST, 0);
    push_one(&mut pb2, maxwell3d_reg::VERTEX_BUFFER_COUNT, 6);
    push_one(&mut pb2, maxwell3d_reg::DRAW_END, 0);

    bus.write_words(0x0051_0000, &pb2);
    exec.submit_gpfifo_with_3d_sink(
        WorkSeq::new(2),
        &[make_gpfifo_entry(0x0051_0000, pb2.len())],
        &mut bus,
        &mut sink,
    )
    .unwrap();
    let bl_rt = Maxwell3dRenderTarget {
        layer_stride: 0,
        is_volume: false,
        slot: 0,
        address: GpuVAddr::new(rt_bl_va),
        width: w,
        height: h,
        depth: 1,
        format: 0xCF,
        layout: Maxwell3dSurfaceLayout::BlockLinear {
            block_height_log2: 0,
            block_depth_log2: 0,
        },
        range: GpuVAddrRange::new(
            GpuVAddr::new(rt_bl_va),
            ByteLen::new(u64::try_from(bl_foot).unwrap()),
        )
        .unwrap(),
    };
    let bl_px = read_rt_pixels_from_bus(&bl_rt, &mut bus).unwrap();
    let left_off = usize::try_from((4 * w + 2) * 4).unwrap();
    let right_off = usize::try_from((4 * w + 12) * 4).unwrap();
    assert_eq!(&bl_px[left_off..left_off + 4], &[255, 255, 0, 255]);
    assert_eq!(&bl_px[right_off..right_off + 4], &[0, 255, 0, 255]);
    assert_eq!(sink.finish().unwrap().error_count, 0);
}

#[test]
fn rtx_b1_ping_pong_rt_a_b_a_without_intermediate_clear() {
    let mut bus = SparseBus::default();
    let mut exec = MaxwellChannelExecutor::new(
        ChannelHandle::from_raw_parts(1, 6).unwrap(),
        GpuExecLimits::default(),
    )
    .unwrap();
    let mut sink = VkMaxwell3dSink::new(VkMaxwell3dSinkConfig {
        validation: true,
        ..VkMaxwell3dSinkConfig::default()
    });
    let (w, h) = (16u32, 16u32);
    let vb_len = setup_solid_cbuf_shaders_and_right_half_vb(&mut bus);
    let (cb_va, rt_first_va, rt_second_va) = (0x0022_0000u64, 0x0030_0000u64, 0x0032_0000u64);
    let (zeta_first_va, zeta_second_va) = (0x0034_0000u64, 0x0036_0000u64);
    let rt_bytes = usize::try_from(w.wrapping_mul(h).wrapping_mul(4)).unwrap();
    bus.map_zero(cb_va, 16);
    bus.map_zero(rt_first_va, rt_bytes);
    bus.map_zero(rt_second_va, rt_bytes);
    bus.map_zero(zeta_first_va, rt_bytes);
    bus.map_zero(zeta_second_va, rt_bytes);

    // Step 1: Clear RT A (+ ZETA A) and draw left-half red (verts 6..12)
    // Step 2: Clear RT B (same w,h,format -> reuses session!) and draw full-right green (verts 0..6)
    // Step 3: Switch back to RT A (NO intermediate clear!) and draw right-half blue (verts 0..6)
    let mut pb = Vec::new();
    push_one(&mut pb, 0x0000, 0xB197);
    push_bind_rt0(&mut pb, rt_first_va, w * 4, h, 0xD5, 1 << 12);
    push_inc(
        &mut pb,
        maxwell3d_reg::ZETA_BASE,
        &[0, va_lo(zeta_first_va), 0x0A, 1 << 12, 0],
    );
    push_inc(&mut pb, maxwell3d_reg::ZETA_SIZE_BASE, &[w, h, 1]);
    push_one(&mut pb, maxwell3d_reg::ZETA_ENABLE, 1);
    push_bind_viewport(&mut pb, w, h);
    push_inc(
        &mut pb,
        maxwell3d_reg::CLEAR_COLOR_BASE,
        &[0, 0, 0, 1.0f32.to_bits()],
    );
    push_one(&mut pb, maxwell3d_reg::CLEAR_DEPTH, 1.0f32.to_bits());
    push_one(&mut pb, maxwell3d_reg::CLEAR_SURFACE, 0x3D);
    push_bind_solid_cbuf_and_vb(&mut pb, cb_va, vb_len, [1.0, 0.0, 0.0, 1.0]);
    push_one(&mut pb, maxwell3d_reg::DRAW_BEGIN, 4);
    push_one(&mut pb, maxwell3d_reg::VERTEX_BUFFER_FIRST, 6);
    push_one(&mut pb, maxwell3d_reg::VERTEX_BUFFER_COUNT, 6);
    push_one(&mut pb, maxwell3d_reg::DRAW_END, 0);

    push_bind_rt0(&mut pb, rt_second_va, w * 4, h, 0xD5, 1 << 12);
    push_one(&mut pb, maxwell3d_reg::CLEAR_SURFACE, 0x3C);
    push_one(&mut pb, maxwell3d_reg::CONST_BUFFER_OFFSET, 0);
    push_non_inc(
        &mut pb,
        maxwell3d_reg::CONST_BUFFER_DATA_FIRST,
        &[0, 1.0f32.to_bits(), 0, 1.0f32.to_bits()],
    );
    push_one(&mut pb, maxwell3d_reg::DRAW_BEGIN, 4);
    push_one(&mut pb, maxwell3d_reg::VERTEX_BUFFER_FIRST, 0);
    push_one(&mut pb, maxwell3d_reg::VERTEX_BUFFER_COUNT, 6);
    push_one(&mut pb, maxwell3d_reg::DRAW_END, 0);

    // Back to RT A with NO clear!
    push_bind_rt0(&mut pb, rt_first_va, w * 4, h, 0xD5, 1 << 12);
    push_one(&mut pb, maxwell3d_reg::CONST_BUFFER_OFFSET, 0);
    push_non_inc(
        &mut pb,
        maxwell3d_reg::CONST_BUFFER_DATA_FIRST,
        &[0, 0, 1.0f32.to_bits(), 1.0f32.to_bits()],
    );
    push_one(&mut pb, maxwell3d_reg::DRAW_BEGIN, 4);
    push_one(&mut pb, maxwell3d_reg::VERTEX_BUFFER_FIRST, 0);
    push_one(&mut pb, maxwell3d_reg::VERTEX_BUFFER_COUNT, 6);
    push_one(&mut pb, maxwell3d_reg::DRAW_END, 0);

    bus.write_words(0x0050_0000, &pb);
    exec.submit_gpfifo_with_3d_sink(
        WorkSeq::new(1),
        &[make_gpfifo_entry(0x0050_0000, pb.len())],
        &mut bus,
        &mut sink,
    )
    .unwrap();

    let left_px_off = u64::from((8 * w + 4) * 4);
    let right_px_off = u64::from((8 * w + 12) * 4);
    assert_eq!(
        bus.read_bytes(rt_first_va + left_px_off, 4),
        vec![255, 0, 0, 255]
    );
    assert_eq!(
        bus.read_bytes(rt_first_va + right_px_off, 4),
        vec![0, 0, 255, 255]
    );
    assert_eq!(
        bus.read_bytes(rt_second_va + right_px_off, 4),
        vec![0, 255, 0, 255]
    );

    // Switching to zero-filled zeta_second_va (depth=0.0) with depth_test LESS rejects z=0.5,
    // leaving RT A right-half blue (not overwritten by green)!
    let mut pb_second_z = Vec::new();
    push_inc(
        &mut pb_second_z,
        maxwell3d_reg::ZETA_BASE,
        &[0, va_lo(zeta_second_va), 0x0A, 1 << 12, 0],
    );
    push_one(&mut pb_second_z, maxwell3d_reg::CONST_BUFFER_OFFSET, 0);
    push_non_inc(
        &mut pb_second_z,
        maxwell3d_reg::CONST_BUFFER_DATA_FIRST,
        &[0, 1.0f32.to_bits(), 0, 1.0f32.to_bits()],
    );
    push_one(&mut pb_second_z, maxwell3d_reg::DEPTH_TEST_ENABLE, 1);
    push_one(&mut pb_second_z, maxwell3d_reg::DEPTH_TEST_FUNC, 2);
    push_one(&mut pb_second_z, maxwell3d_reg::DRAW_BEGIN, 4);
    push_one(&mut pb_second_z, maxwell3d_reg::VERTEX_BUFFER_FIRST, 0);
    push_one(&mut pb_second_z, maxwell3d_reg::VERTEX_BUFFER_COUNT, 6);
    push_one(&mut pb_second_z, maxwell3d_reg::DRAW_END, 0);
    bus.write_words(0x0052_0000, &pb_second_z);
    exec.submit_gpfifo_with_3d_sink(
        WorkSeq::new(2),
        &[make_gpfifo_entry(0x0052_0000, pb_second_z.len())],
        &mut bus,
        &mut sink,
    )
    .unwrap();
    assert_eq!(
        bus.read_bytes(rt_first_va + right_px_off, 4),
        vec![0, 0, 255, 255]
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
fn rtx_b1_scissored_draw_and_same_va_backing_swap() {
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
    let (w, h) = (16u32, 16u32);
    let vb_len = setup_solid_cbuf_shaders_and_right_half_vb(&mut bus);
    let (cb_va, rt_va) = (0x0022_0000u64, 0x0030_0000u64);
    let rt_bytes = usize::try_from(w.wrapping_mul(h).wrapping_mul(4)).unwrap();
    bus.map_zero(cb_va, 16);
    bus.map_zero(rt_va, rt_bytes);

    // 1) Clear red -> I2M writes blue at (2,4) -> draw green with SCISSOR_TEST[0] = (8..16, 0..16)
    let mut pb1 = Vec::new();
    push_one(&mut pb1, 0x0000, 0xB197);
    push_bind_rt0(&mut pb1, rt_va, w * 4, h, 0xD5, 1 << 12);
    push_bind_viewport(&mut pb1, w, h);
    push_inc(
        &mut pb1,
        maxwell3d_reg::CLEAR_COLOR_BASE,
        &[1.0f32.to_bits(), 0, 0, 1.0f32.to_bits()],
    );
    push_one(&mut pb1, maxwell3d_reg::CLEAR_SURFACE, 0x3C);
    let i2m_dst = rt_va + u64::from((4 * w + 2) * 4);
    push_one(&mut pb1, i2m_reg::LINE_LENGTH_IN, 4);
    push_one(&mut pb1, i2m_reg::LINE_COUNT, 1);
    push_one(&mut pb1, i2m_reg::DST_ADDR_HIGH, va_hi(i2m_dst));
    push_one(&mut pb1, i2m_reg::DST_ADDR_LOW, va_lo(i2m_dst));
    push_one(&mut pb1, i2m_reg::DST_PITCH, 4);
    push_one(&mut pb1, i2m_reg::LAUNCH_EXEC, 1);
    push_one(
        &mut pb1,
        i2m_reg::LOAD_INLINE_DATA,
        u32::from_le_bytes([0, 0, 255, 255]),
    );
    push_bind_solid_cbuf_and_vb(&mut pb1, cb_va, vb_len, [0.0, 1.0, 0.0, 1.0]);
    push_inc(
        &mut pb1,
        maxwell3d_reg::SCISSOR_BASE,
        &[1, 8 | (w << 16), h << 16],
    );
    push_one(&mut pb1, maxwell3d_reg::DRAW_BEGIN, 4);
    push_one(&mut pb1, maxwell3d_reg::VERTEX_BUFFER_FIRST, 0);
    push_one(&mut pb1, maxwell3d_reg::VERTEX_BUFFER_COUNT, 12);
    push_one(&mut pb1, maxwell3d_reg::DRAW_END, 0);

    bus.write_words(0x0050_0000, &pb1);
    exec.submit_gpfifo_with_3d_sink(
        WorkSeq::new(1),
        &[make_gpfifo_entry(0x0050_0000, pb1.len())],
        &mut bus,
        &mut sink,
    )
    .unwrap();
    assert_eq!(bus.read_bytes(i2m_dst, 4), vec![0, 0, 255, 255]);
    assert_eq!(bus.read_bytes(rt_va, 4), vec![255, 0, 0, 255]);
    assert_eq!(
        bus.read_bytes(rt_va + u64::from((8 * w + 12) * 4), 4),
        vec![0, 255, 0, 255]
    );

    // 2) Same-VA backing swap: Backing 1 (cyan) + right-half red -> swap rt_va to Backing 2 (magenta)
    //    + right-half blue (NO intermediate clear!) -> zero bleed between backings.
    let cyan: Vec<u8> = [0u8, 255, 255, 255].repeat(usize::try_from(w * h).unwrap());
    let magenta: Vec<u8> = [255u8, 0, 255, 255].repeat(usize::try_from(w * h).unwrap());
    bus.write_bytes(rt_va, &cyan);
    let mut pb2 = Vec::new();
    push_one(&mut pb2, maxwell3d_reg::SCISSOR_BASE, 0);
    push_one(&mut pb2, maxwell3d_reg::CONST_BUFFER_OFFSET, 0);
    push_non_inc(
        &mut pb2,
        maxwell3d_reg::CONST_BUFFER_DATA_FIRST,
        &[1.0f32.to_bits(), 0, 0, 1.0f32.to_bits()],
    );
    push_one(&mut pb2, maxwell3d_reg::DRAW_BEGIN, 4);
    push_one(&mut pb2, maxwell3d_reg::VERTEX_BUFFER_FIRST, 0);
    push_one(&mut pb2, maxwell3d_reg::VERTEX_BUFFER_COUNT, 6);
    push_one(&mut pb2, maxwell3d_reg::DRAW_END, 0);
    bus.write_words(0x0051_0000, &pb2);
    exec.submit_gpfifo_with_3d_sink(
        WorkSeq::new(2),
        &[make_gpfifo_entry(0x0051_0000, pb2.len())],
        &mut bus,
        &mut sink,
    )
    .unwrap();
    let backing1 = bus.read_bytes(rt_va, rt_bytes);
    bus.write_bytes(rt_va, &magenta);

    let mut pb3 = Vec::new();
    push_one(&mut pb3, maxwell3d_reg::CONST_BUFFER_OFFSET, 0);
    push_non_inc(
        &mut pb3,
        maxwell3d_reg::CONST_BUFFER_DATA_FIRST,
        &[0, 0, 1.0f32.to_bits(), 1.0f32.to_bits()],
    );
    push_one(&mut pb3, maxwell3d_reg::DRAW_BEGIN, 4);
    push_one(&mut pb3, maxwell3d_reg::VERTEX_BUFFER_FIRST, 0);
    push_one(&mut pb3, maxwell3d_reg::VERTEX_BUFFER_COUNT, 6);
    push_one(&mut pb3, maxwell3d_reg::DRAW_END, 0);
    bus.write_words(0x0052_0000, &pb3);
    exec.submit_gpfifo_with_3d_sink(
        WorkSeq::new(3),
        &[make_gpfifo_entry(0x0052_0000, pb3.len())],
        &mut bus,
        &mut sink,
    )
    .unwrap();
    let left_off = usize::try_from((8 * w + 4) * 4).unwrap();
    let right_off = usize::try_from((8 * w + 12) * 4).unwrap();
    assert_eq!(&backing1[left_off..left_off + 4], &[0, 255, 255, 255]);
    assert_eq!(&backing1[right_off..right_off + 4], &[255, 0, 0, 255]);
    assert_eq!(
        bus.read_bytes(rt_va + u64::try_from(left_off).unwrap(), 4),
        vec![255, 0, 255, 255]
    );
    assert_eq!(
        bus.read_bytes(rt_va + u64::try_from(right_off).unwrap(), 4),
        vec![0, 0, 255, 255]
    );
    assert_eq!(sink.finish().unwrap().error_count, 0);
}

#[test]
fn rtx_b2_multi_zeta_coherence_and_block_linear_zeta_round_trip() {
    let mut bus = SparseBus::default();
    let mut exec = MaxwellChannelExecutor::new(
        ChannelHandle::from_raw_parts(1, 9).unwrap(),
        GpuExecLimits::default(),
    )
    .unwrap();
    let mut sink = VkMaxwell3dSink::new(VkMaxwell3dSinkConfig {
        validation: true,
        ..VkMaxwell3dSinkConfig::default()
    });
    let (w, h) = (16u32, 16u32);
    let vb_len = setup_solid_cbuf_shaders_and_right_half_vb(&mut bus);
    let (cb_va, rt_va, z1_va, z2_va) = (
        0x0022_0000u64,
        0x0030_0000u64,
        0x0031_0000u64,
        0x0032_0000u64,
    );
    let rt_bytes = usize::try_from(w.wrapping_mul(h).wrapping_mul(4)).unwrap();
    let z2_bl_foot = usize::try_from(
        block_linear_footprint_bytes(w * 4, h, 1, 0, 0)
            .unwrap()
            .get(),
    )
    .unwrap();
    bus.map_zero(cb_va, 16);
    bus.map_zero(rt_va, rt_bytes);
    bus.map_zero(z1_va, rt_bytes);
    bus.map_zero(z2_va, z2_bl_foot);

    // #128 [B2] verbatim: Clear color + Z1(linear)=1.0 -> depth-only clear Z2(block-linear)=0.0
    // -> switch back to Z1 and draw red at z=0.5 (PASSES, updates Z1=0.5!)
    // -> switch to Z2 and draw green at z=0.5 (REJECTED by Z2=0.0, RT stays red!).
    let mut pb = Vec::new();
    push_one(&mut pb, 0x0000, 0xB197);
    push_bind_rt0(&mut pb, rt_va, w * 4, h, 0xD5, 1 << 12);
    push_inc(
        &mut pb,
        maxwell3d_reg::ZETA_BASE,
        &[0, va_lo(z1_va), 0x0A, 1 << 12, 0],
    );
    push_inc(&mut pb, maxwell3d_reg::ZETA_SIZE_BASE, &[w, h, 1]);
    push_one(&mut pb, maxwell3d_reg::ZETA_ENABLE, 1);
    push_bind_viewport(&mut pb, w, h);
    push_inc(
        &mut pb,
        maxwell3d_reg::CLEAR_COLOR_BASE,
        &[0, 0, 0, 1.0f32.to_bits()],
    );
    push_one(&mut pb, maxwell3d_reg::CLEAR_DEPTH, 1.0f32.to_bits());
    push_one(&mut pb, maxwell3d_reg::CLEAR_SURFACE, 0x3D);

    // Depth-only clear Z2 (block-linear, tile_mode=0) to 0.0
    push_inc(
        &mut pb,
        maxwell3d_reg::ZETA_BASE,
        &[0, va_lo(z2_va), 0x0A, 0, 0],
    );
    push_one(&mut pb, maxwell3d_reg::CLEAR_DEPTH, 0.0f32.to_bits());
    push_one(&mut pb, maxwell3d_reg::CLEAR_SURFACE, 0x01);

    // Switch back to Z1 (linear, 1.0), draw right-half red at z=0.5 with LESS + write
    push_inc(
        &mut pb,
        maxwell3d_reg::ZETA_BASE,
        &[0, va_lo(z1_va), 0x0A, 1 << 12, 0],
    );
    push_bind_solid_cbuf_and_vb(&mut pb, cb_va, vb_len, [1.0, 0.0, 0.0, 1.0]);
    push_one(&mut pb, maxwell3d_reg::DEPTH_TEST_ENABLE, 1);
    push_one(&mut pb, maxwell3d_reg::DEPTH_WRITE_ENABLE, 1);
    push_one(&mut pb, maxwell3d_reg::DEPTH_TEST_FUNC, 2);
    push_one(&mut pb, maxwell3d_reg::DRAW_BEGIN, 4);
    push_one(&mut pb, maxwell3d_reg::VERTEX_BUFFER_FIRST, 0);
    push_one(&mut pb, maxwell3d_reg::VERTEX_BUFFER_COUNT, 6);
    push_one(&mut pb, maxwell3d_reg::DRAW_END, 0);

    // Switch to Z2 (block-linear, 0.0), draw right-half green at z=0.5 -> REJECTED!
    push_inc(
        &mut pb,
        maxwell3d_reg::ZETA_BASE,
        &[0, va_lo(z2_va), 0x0A, 0, 0],
    );
    push_one(&mut pb, maxwell3d_reg::CONST_BUFFER_OFFSET, 0);
    push_non_inc(
        &mut pb,
        maxwell3d_reg::CONST_BUFFER_DATA_FIRST,
        &[0, 1.0f32.to_bits(), 0, 1.0f32.to_bits()],
    );
    push_one(&mut pb, maxwell3d_reg::DRAW_BEGIN, 4);
    push_one(&mut pb, maxwell3d_reg::VERTEX_BUFFER_FIRST, 0);
    push_one(&mut pb, maxwell3d_reg::VERTEX_BUFFER_COUNT, 6);
    push_one(&mut pb, maxwell3d_reg::DRAW_END, 0);

    bus.write_words(0x0050_0000, &pb);
    exec.submit_gpfifo_with_3d_sink(
        WorkSeq::new(1),
        &[make_gpfifo_entry(0x0050_0000, pb.len())],
        &mut bus,
        &mut sink,
    )
    .unwrap();
    let right_off = u64::from((8 * w + 12) * 4);
    assert_eq!(bus.read_bytes(rt_va + right_off, 4), vec![255, 0, 0, 255]);
    let z1_px = f32::from_le_bytes(bus.read_bytes(z1_va + right_off, 4).try_into().unwrap());
    assert!((z1_px - 0.5).abs() < 1e-4, "expected Z1~0.5, got {z1_px}");
    assert_eq!(sink.finish().unwrap().error_count, 0);
}

fn setup_b3_tex_selector_bus(bus: &mut SparseBus, w: u32, h: u32) -> usize {
    let vs = build_shader_stream(
        MaxwellHeader::synthetic_vertex(&[(0, 0xF), (1, 0x3)], 0xF, &[(0, 0x3)]),
        &[
            enc_ald(0, 0x80, 3),
            enc_ast(0, 0x70, 3),
            enc_ald(4, 0x90, 1),
            enc_ast(4, 0x80, 1),
            enc_exit(),
        ],
    );
    let fs = build_shader_stream(
        MaxwellHeader::synthetic_fragment(
            &[(
                0,
                [
                    PixelImap::Perspective,
                    PixelImap::Perspective,
                    PixelImap::Unused,
                    PixelImap::Unused,
                ],
            )],
            0xF,
            false,
        ),
        &[
            enc_ipa(4, 0x20),
            enc_ipa(5, 0x21),
            enc_texs_rgba_2d(0, 2, 4, 5, 0),
            enc_exit(),
        ],
    );
    bus.write_bytes(0x0010_0000, &vs);
    bus.write_bytes(0x0010_0400, &fs);
    let verts = encode_f32s(&[
        -1.0, -1.0, 0.0, 1.0, 0.5, 0.5, 3.0, -1.0, 0.0, 1.0, 0.5, 0.5, -1.0, 3.0, 0.0, 1.0, 0.5,
        0.5,
    ]);
    bus.write_bytes(0x0020_0000, &verts);
    let (cb0_va, cb2_va, header_va, sampler_va) = (
        0x0021_0000u64,
        0x0022_0000u64,
        0x0023_0000u64,
        0x0024_0000u64,
    );
    let (tex0_va, tex1_va, tex2_va, rt_va) = (
        0x0025_0000u64,
        0x0026_0000u64,
        0x0027_0000u64,
        0x0030_0000u64,
    );
    bus.map_zero(tex0_va, 32);
    bus.write_bytes(tex0_va, &[255, 0, 0, 255]);
    bus.map_zero(tex1_va, 32);
    bus.write_bytes(tex1_va, &[0, 0, 0, 255, 255, 255, 255, 255]);
    bus.map_zero(tex2_va, 32);
    bus.write_bytes(tex2_va, &[0, 255, 0, 255]);
    bus.write_words(header_va, &make_tic_a8b8g8r8(tex0_va, 1, 1, false, 32, 1));
    bus.write_words(
        header_va.wrapping_add(32),
        &make_tic_a8b8g8r8(tex1_va, 2, 1, false, 32, 1),
    );
    bus.write_words(
        header_va.wrapping_add(64),
        &make_tic_a8b8g8r8(tex2_va, 1, 1, false, 32, 1),
    );
    bus.write_words(sampler_va, &make_tsc(2, 2, 1, 1));
    bus.write_words(sampler_va.wrapping_add(32), &make_tsc(2, 2, 2, 2));
    bus.write_words(cb0_va, &[0u32, 0, 0, 0]);
    bus.write_words(cb2_va, &[2u32, 0, 0, 0]);
    bus.map_zero(
        rt_va,
        usize::try_from(w.wrapping_mul(h).wrapping_mul(4)).unwrap(),
    );
    verts.len()
}

#[test]
fn rtx_b3_texture_cb_slot_and_sampler_binding_selectors() {
    let mut bus = SparseBus::default();
    let mut exec = MaxwellChannelExecutor::new(
        ChannelHandle::from_raw_parts(1, 10).unwrap(),
        GpuExecLimits::default(),
    )
    .unwrap();
    let mut sink = VkMaxwell3dSink::new(VkMaxwell3dSinkConfig {
        validation: true,
        ..VkMaxwell3dSinkConfig::default()
    });
    let (w, h) = (16u32, 16u32);
    let vb_len = setup_b3_tex_selector_bus(&mut bus, w, h);
    let (cb0_va, cb2_va, header_va, sampler_va, rt_va) = (
        0x0021_0000u64,
        0x0022_0000u64,
        0x0023_0000u64,
        0x0024_0000u64,
        0x0030_0000u64,
    );

    let mut pb = Vec::new();
    push_one(&mut pb, 0x0000, 0xB197);
    push_bind_rt0(&mut pb, rt_va, w * 4, h, 0xD5, 1 << 12);
    push_bind_viewport(&mut pb, w, h);
    push_inc(
        &mut pb,
        maxwell3d_reg::CLEAR_COLOR_BASE,
        &[0, 0, 0, 1.0f32.to_bits()],
    );
    push_one(&mut pb, maxwell3d_reg::CLEAR_SURFACE, 0x3C);
    push_inc(
        &mut pb,
        maxwell3d_reg::TEX_HEADER_BASE,
        &[0, va_lo(header_va), 4],
    );
    push_inc(
        &mut pb,
        maxwell3d_reg::TEX_SAMPLER_BASE,
        &[0, va_lo(sampler_va), 4],
    );
    let frag_bg = maxwell3d_reg::BIND_GROUPS_BASE + 4 * maxwell3d_reg::BIND_GROUP_STRIDE;
    push_one(&mut pb, maxwell3d_reg::CONST_BUFFER_SIZE, 16);
    push_one(&mut pb, maxwell3d_reg::CONST_BUFFER_ADDRESS_HIGH, 0);
    push_one(
        &mut pb,
        maxwell3d_reg::CONST_BUFFER_ADDRESS_LOW,
        va_lo(cb0_va),
    );
    push_one(&mut pb, frag_bg + maxwell3d_reg::BIND_GROUP_CB_OFFSET, 1);
    push_one(
        &mut pb,
        maxwell3d_reg::CONST_BUFFER_ADDRESS_LOW,
        va_lo(cb2_va),
    );
    push_one(
        &mut pb,
        frag_bg + maxwell3d_reg::BIND_GROUP_CB_OFFSET,
        (2 << 4) | 1,
    );
    push_programs_and_vb(&mut pb, 0x0010_0000, 0, 0x0400, 0x0020_0000, vb_len, 0x18);
    push_one(
        &mut pb,
        maxwell3d_reg::VERTEX_ATTRIB_FORMAT_BASE,
        encode_vertex_attrib(0, 0, 0, 0x01, 7),
    );
    push_one(
        &mut pb,
        maxwell3d_reg::VERTEX_ATTRIB_FORMAT_BASE + 1,
        encode_vertex_attrib(1, 0, 16, 0x04, 7),
    );
    push_one(&mut pb, maxwell3d_reg::COLOR_MASK_BASE, 0x1111);

    push_one(&mut pb, 0x0982, 2);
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
    let center_va = rt_va + u64::from((8 * w + 8) * 4);
    assert_eq!(bus.read_bytes(center_va, 4), vec![0, 255, 0, 255]);

    let mut submit_sel = |bus: &mut SparseBus, seq: u64, pb_va: u64, reg: u16, val: u32| {
        let mut wds = Vec::new();
        push_one(&mut wds, reg, val);
        push_one(&mut wds, maxwell3d_reg::DRAW_BEGIN, 4);
        push_one(&mut wds, maxwell3d_reg::VERTEX_BUFFER_FIRST, 0);
        push_one(&mut wds, maxwell3d_reg::VERTEX_BUFFER_COUNT, 3);
        push_one(&mut wds, maxwell3d_reg::DRAW_END, 0);
        bus.write_words(pb_va, &wds);
        exec.submit_gpfifo_with_3d_sink(
            WorkSeq::new(seq),
            &[make_gpfifo_entry(pb_va, wds.len())],
            bus,
            &mut sink,
        )
        .unwrap();
    };
    submit_sel(&mut bus, 2, 0x0051_0000, 0x0982, 0);
    assert_eq!(bus.read_bytes(center_va, 4), vec![255, 0, 0, 255]);

    bus.write_words(cb0_va, &[1u32]);
    submit_sel(&mut bus, 3, 0x0052_0000, maxwell3d_reg::SAMPLER_BINDING, 0);
    let px_nearest = bus.read_bytes(center_va, 4);
    assert!(
        px_nearest[0] == 0 || px_nearest[0] == 255,
        "expected Nearest 0 or 255, got {px_nearest:?}"
    );

    submit_sel(&mut bus, 4, 0x0053_0000, maxwell3d_reg::SAMPLER_BINDING, 1);
    let px_linear = bus.read_bytes(center_va, 4);
    assert!(
        (126..=129).contains(&px_linear[0]),
        "expected Linear ~127/128, got {px_linear:?}"
    );
    assert_eq!(sink.finish().unwrap().error_count, 0);
}

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "existing B3/B4/ZETA fail-closed test grew 3 lines from Texture2dBinding::query_only"
)]
fn unit_b3_b4_and_zeta_helpers_fail_closed() {
    let mut bus = SparseBus::default();
    let (cb_va, header_va, sampler_va, tex_va) = (0x1000u64, 0x2000u64, 0x3000u64, 0x4000u64);
    bus.map_zero(tex_va, 128);
    bus.write_words(cb_va, &[0u32]);
    bus.write_words(sampler_va, &make_tsc(0, 0, 1, 1));
    let mut cbufs = [None; MAX_CONST_BUFFER_SLOTS];
    cbufs[0] = Some(Maxwell3dConstBufferBinding {
        address: GpuVAddr::new(cb_va),
        size: 4,
    });
    let header_pool = Maxwell3dDescriptorPool {
        address: GpuVAddr::new(header_va),
        limit: 0,
    };
    let sampler_pool = Maxwell3dDescriptorPool {
        address: GpuVAddr::new(sampler_va),
        limit: 0,
    };
    let b0 = texture_2d_descriptor_binding(ShaderStage::Fragment, 0);

    // #128 [B3] out-of-range bindless_texture_cb_slot = 18 fails closed.
    assert_eq!(
        fetch_maxwell_textures_2d(
            ShaderStage::Fragment,
            &[Texture2dBinding {
                binding: b0,
                cbuf_binding: None,
                cbuf_byte_offset: 0,
                target: TexTarget::Color2D,
                query_only: false,
            }],
            &cbufs,
            18,
            false,
            header_pool,
            sampler_pool,
            &mut bus,
        ),
        Err(GpuExecError::InvalidSurface(
            "maxwell3d_tex_cb_out_of_range"
        ))
    );

    // #128 [B3] invalid sampler_binding = 2 fails closed in draw().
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
    let mut bad_draw = sample_draw_snapshot(rt);
    bad_draw.sampler_binding = 2;
    assert_eq!(
        sink.draw(&bad_draw, &mut bus),
        Err(GpuExecError::UnsupportedOp {
            op: "maxwell3d_sampler_binding"
        })
    );

    // Wave 22C: unnormalized coords decode cleanly (normalized_coords = false);
    // pitch layout with mipmaps still fails closed with maxwell3d_tic_layout.
    let base_tic = make_tic_a8b8g8r8(tex_va, 8, 2, false, 32, 1);
    let mut unnorm = base_tic;
    unnorm[5] &= !(1 << 31);
    bus.write_words(header_va, &unnorm);
    let unnorm_dec = fetch_maxwell_textures_2d(
        ShaderStage::Fragment,
        &[Texture2dBinding {
            binding: b0,
            cbuf_binding: None,
            cbuf_byte_offset: 0,
            target: TexTarget::Color2D,
            query_only: false,
        }],
        &cbufs,
        0,
        false,
        header_pool,
        sampler_pool,
        &mut bus,
    )
    .unwrap();
    assert!(!unnorm_dec[0].normalized_coords);

    let mut mip_pitch = base_tic;
    (mip_pitch[3], mip_pitch[7]) = (mip_pitch[3] | (1 << 28), mip_pitch[7] | (1 << 4));
    bus.write_words(header_va, &mip_pitch);
    assert_eq!(
        fetch_maxwell_textures_2d(
            ShaderStage::Fragment,
            &[Texture2dBinding {
                binding: b0,
                cbuf_binding: None,
                cbuf_byte_offset: 0,
                target: TexTarget::Color2D,
                query_only: false,
            }],
            &cbufs,
            0,
            false,
            header_pool,
            sampler_pool,
            &mut bus,
        ),
        Err(GpuExecError::UnsupportedOp {
            op: "maxwell3d_tic_layout"
        })
    );

    // ZETA helpers validation & round-trip (Linear + BlockLinear)
    let mut bad_buf = vec![0u8; 64];
    assert_eq!(
        apply_zeta_clear_rect_ds(
            MaxwellZetaFormat::Z32Float,
            &mut bad_buf,
            4,
            Maxwell3dScissor::full_target(4, 4),
            Some(-0.1),
            None,
        ),
        Err(GpuExecError::InvalidSurface(
            "maxwell3d_invalid_clear_depth"
        ))
    );
    let mut z = Maxwell3dZetaTarget {
        layer_stride: 0,
        is_volume: false,
        address: GpuVAddr::new(0x8000),
        width: 2,
        height: 2,
        depth: 1,
        format: 0x0A,
        layout: Maxwell3dSurfaceLayout::Linear,
        enabled: true,
        range: GpuVAddrRange::new(GpuVAddr::new(0x8000), ByteLen::new(16)).unwrap(),
    };
    bus.map_zero(0x8000, 16);
    let d32: Vec<u8> = [0.75f32; 4].iter().flat_map(|v| v.to_le_bytes()).collect();
    write_zeta_d32_to_bus(&z, &d32, &mut bus).unwrap();
    assert_eq!(read_zeta_d32_from_bus(&z, &mut bus).unwrap(), d32);
    assert_eq!(
        write_zeta_d32_to_bus(&z, &d32[..12], &mut bus),
        Err(GpuExecError::InvalidSurface("maxwell3d_zeta_size_mismatch"))
    );
    z.format = 0x0B;
    assert_eq!(
        read_zeta_d32_from_bus(&z, &mut bus),
        Err(GpuExecError::UnsupportedOp {
            op: "maxwell3d_zeta_format"
        })
    );
    z.format = 0x0A;
    z.width = 0;
    assert!(read_zeta_d32_from_bus(&z, &mut bus).is_err());
    z.width = 2;
    z.height = 0;
    assert!(read_zeta_d32_from_bus(&z, &mut bus).is_err());
    z.height = 2;
    z.address = GpuVAddr::ZERO;
    assert!(read_zeta_d32_from_bus(&z, &mut bus).is_err());
}

#[test]
fn block_linear_writeback_preserves_gob_padding_and_larger_view_for_rt_and_zeta() {
    let va = 0x1000u64;
    let sentinel = 0xA5u8;
    let bl = Maxwell3dSurfaceLayout::BlockLinear {
        block_height_log2: 0,
        block_depth_log2: 0,
    };
    let gob_range = GpuVAddrRange::new(GpuVAddr::new(va), ByteLen::new(512)).unwrap();

    // 1. RT (`0xD5` RGBA8): 8x8 write into 512-byte GOB preserves [256..512) and 16x8 right half.
    {
        let mut bus = SparseBus::default();
        bus.write_bytes(va, &[sentinel; 512]);

        let rt_8x8 = Maxwell3dRenderTarget {
            layer_stride: 0,
            is_volume: false,
            slot: 0,
            address: GpuVAddr::new(va),
            width: 8,
            height: 8,
            depth: 1,
            format: 0xD5,
            layout: bl,
            range: gob_range,
        };
        let rt_16x8 = Maxwell3dRenderTarget {
            width: 16,
            ..rt_8x8
        };
        let px = [0x11u8, 0x22, 0x33, 0x44];
        let payload_8x8: Vec<u8> = std::iter::repeat_n(px, 64).flatten().collect();
        write_rt_readback_to_bus(&rt_8x8, &payload_8x8, &mut bus).unwrap();

        assert_eq!(bus.read_bytes(va + 256, 256), vec![sentinel; 256]);
        assert_eq!(
            read_rt_pixels_from_bus(&rt_8x8, &mut bus).unwrap(),
            payload_8x8
        );

        let view_16x8 = read_rt_pixels_from_bus(&rt_16x8, &mut bus).unwrap();
        assert_eq!(view_16x8.len(), 512);
        for y in 0..8usize {
            let row_off = y * 16 * 4;
            assert_eq!(
                &view_16x8[row_off..row_off + 32],
                &payload_8x8[y * 32..(y + 1) * 32]
            );
            assert_eq!(&view_16x8[row_off + 32..row_off + 64], &[sentinel; 32]);
        }
    }

    // 2. ZETA (`0x0A` D32_SFLOAT): 8x8 write into 512-byte GOB preserves [256..512) and 16x8 right half.
    {
        let mut bus = SparseBus::default();
        bus.write_bytes(va, &[sentinel; 512]);

        let zeta_8x8 = Maxwell3dZetaTarget {
            layer_stride: 0,
            is_volume: false,
            address: GpuVAddr::new(va),
            width: 8,
            height: 8,
            depth: 1,
            format: 0x0A,
            layout: bl,
            enabled: true,
            range: gob_range,
        };
        let zeta_16x8 = Maxwell3dZetaTarget {
            width: 16,
            ..zeta_8x8
        };
        let depth_word = 0.5f32.to_le_bytes();
        let payload_8x8: Vec<u8> = std::iter::repeat_n(depth_word, 64).flatten().collect();
        write_zeta_d32_to_bus(&zeta_8x8, &payload_8x8, &mut bus).unwrap();

        assert_eq!(bus.read_bytes(va + 256, 256), vec![sentinel; 256]);
        assert_eq!(
            read_zeta_d32_from_bus(&zeta_8x8, &mut bus).unwrap(),
            payload_8x8
        );

        let view_16x8 = read_zeta_d32_from_bus(&zeta_16x8, &mut bus).unwrap();
        assert_eq!(view_16x8.len(), 512);
        for y in 0..8usize {
            let row_off = y * 16 * 4;
            assert_eq!(
                &view_16x8[row_off..row_off + 32],
                &payload_8x8[y * 32..(y + 1) * 32]
            );
            assert_eq!(&view_16x8[row_off + 32..row_off + 64], &[sentinel; 32]);
        }
    }
}

#[test]
fn validation_enabled_and_last_vk_error_track_worker_errors_and_clear_on_success() {
    use std::sync::Arc;
    use std::sync::atomic::AtomicBool;
    use std::sync::mpsc;
    use std::thread;

    use super::worker::{WorkerHandle, WorkerMsg};

    let sink_off = VkMaxwell3dSink::new(VkMaxwell3dSinkConfig {
        validation: false,
        ..VkMaxwell3dSinkConfig::default()
    });
    assert!(!sink_off.validation_enabled());
    assert_eq!(sink_off.last_vk_error(), None);

    let mut sink = VkMaxwell3dSink::new(VkMaxwell3dSinkConfig {
        validation: true,
        ..VkMaxwell3dSinkConfig::default()
    });
    assert!(sink.validation_enabled());
    assert_eq!(sink.last_vk_error(), None);

    let mut bus = SparseBus::default();
    let rt_va = 0x0001_0000u64;
    bus.map_zero(rt_va, 16);
    let rt = Maxwell3dRenderTarget {
        layer_stride: 0,
        is_volume: false,
        slot: 0,
        address: GpuVAddr::new(rt_va),
        width: 8,
        height: 2,
        format: 0xD5,
        layout: Maxwell3dSurfaceLayout::Linear,
        depth: 1,
        range: GpuVAddrRange::new(GpuVAddr::new(rt_va), ByteLen::new(16)).unwrap(),
    };
    let clear_cmd = Maxwell3dClearSnapshot {
        rt_index: 0,
        layer: 0,
        clear_r: true,
        clear_g: true,
        clear_b: true,
        clear_a: true,
        clear_z: false,
        clear_s: false,
        clear_color: [0.0, 1.0, 0.0, 1.0],
        clear_color_bits: [0, 1.0_f32.to_bits(), 0, 1.0_f32.to_bits()],
        clear_depth: 1.0,
        clear_stencil: 0,
        rt: Some(rt),
        zeta: None,
        scissor: None,
        window_origin: Maxwell3dWindowOrigin::default(),
        surface_clip: Maxwell3dSurfaceClip::default(),
        framebuffer_srgb: true,
    };

    // 1. Disconnected worker on clear send -> records vk_worker_disconnected.
    {
        let (tx, rx) = mpsc::sync_channel(1);
        drop(rx);
        sink.worker = Some(WorkerHandle {
            tx,
            alive: Arc::new(AtomicBool::new(false)),
            depth_reconfigures: Arc::new(std::sync::atomic::AtomicU64::new(0)),
            join: None,
        });
        assert_eq!(
            sink.clear(&clear_cmd, &mut bus),
            Err(GpuExecError::InvalidSurface("vk_worker_disconnected"))
        );
        assert_eq!(sink.last_vk_error(), Some("vk_worker_disconnected"));
    }

    // 2. Worker replies with VkBackendError on clear, then Ok on next clear (clears error),
    //    then drops reply channel (records vk_worker_disconnected).
    {
        let (tx, rx) = mpsc::sync_channel::<WorkerMsg>(1);
        let join = thread::spawn(move || {
            if let Ok(WorkerMsg::Clear { reply, .. }) = rx.recv() {
                let _ = reply.send(Err(VkBackendError::ReadbackError(String::from(
                    "synthetic_vk_fail",
                ))));
            }
            if let Ok(WorkerMsg::Clear { reply, .. }) = rx.recv() {
                let _ = reply.send(Ok(vec![0u8; 16]));
            }
            if let Ok(WorkerMsg::Clear { reply, .. }) = rx.recv() {
                drop(reply);
            }
        });
        sink.worker = Some(WorkerHandle {
            tx,
            alive: Arc::new(AtomicBool::new(true)),
            depth_reconfigures: Arc::new(std::sync::atomic::AtomicU64::new(0)),
            join: Some(join),
        });

        assert_eq!(
            sink.clear(&clear_cmd, &mut bus),
            Err(GpuExecError::InvalidSurface("maxwell3d_vk_backend_error"))
        );
        assert_eq!(
            sink.last_vk_error(),
            Some("GPU readback error: synthetic_vk_fail")
        );

        assert_eq!(sink.clear(&clear_cmd, &mut bus), Ok(()));
        assert_eq!(sink.last_vk_error(), None);

        assert_eq!(
            sink.clear(&clear_cmd, &mut bus),
            Err(GpuExecError::InvalidSurface("vk_worker_disconnected"))
        );
        assert_eq!(sink.last_vk_error(), Some("vk_worker_disconnected"));
    }

    // 3. Disconnected worker on draw send -> records vk_worker_disconnected.
    {
        let vs = build_shader_stream(
            MaxwellHeader::synthetic_vertex(&[], 0xF, &[]),
            &[enc_exit()],
        );
        let fs = build_shader_stream(
            MaxwellHeader::synthetic_fragment(&[], 0xF, false),
            &[enc_exit()],
        );
        bus.write_bytes(0x0002_0000, &vs);
        bus.write_bytes(0x0002_0400, &fs);
        let mut draw_cmd = sample_draw_snapshot(rt);
        draw_cmd.vertex_program.gpu_va = GpuVAddr::new(0x0002_0000);
        draw_cmd.fragment_program.gpu_va = GpuVAddr::new(0x0002_0400);
        draw_cmd.vertex_streams.clear();
        draw_cmd.vertex_attribs.clear();

        let (tx, rx) = mpsc::sync_channel(1);
        drop(rx);
        sink.worker = Some(WorkerHandle {
            tx,
            alive: Arc::new(AtomicBool::new(false)),
            depth_reconfigures: Arc::new(std::sync::atomic::AtomicU64::new(0)),
            join: None,
        });
        sink.last_vk_error = None;
        assert_eq!(
            sink.draw(&draw_cmd, &mut bus),
            Err(GpuExecError::InvalidSurface("vk_worker_disconnected"))
        );
        assert_eq!(sink.last_vk_error(), Some("vk_worker_disconnected"));
    }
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
fn shader_translate_errors_record_last_vk_error_and_rt_zeta_overlap_fails_closed() {
    use super::state::validate_zeta_matches;

    // 1. validate_zeta_matches rejects overlapping RT0/ZETA ranges and accepts adjacent ones.
    let mut bus = SparseBus::default();
    let mk_zeta = |va: u64| Maxwell3dZetaTarget {
        layer_stride: 0,
        is_volume: false,
        address: GpuVAddr::new(va),
        width: 4,
        height: 4,
        depth: 1,
        format: 0x0A,
        layout: Maxwell3dSurfaceLayout::Linear,
        enabled: true,
        range: GpuVAddrRange::new(GpuVAddr::new(va), ByteLen::new(64)).unwrap(),
    };
    let rt_range = GpuVAddrRange::new(GpuVAddr::new(0x2000), ByteLen::new(64)).unwrap();

    // Exact same VA, partial overlap at start, partial overlap at end -> rejected.
    for bad_va in [0x2000u64, 0x1FC4, 0x203C] {
        assert_eq!(
            validate_zeta_matches(
                Some(mk_zeta(bad_va)),
                4,
                4,
                Some(rt_range),
                true,
                false,
                &bus
            ),
            Err(GpuExecError::InvalidSurface("maxwell3d_rt_zeta_overlap"))
        );
    }
    // Adjacent non-overlapping (rt_end == zeta_start and zeta_end == rt_start) -> accepted.
    assert_eq!(
        validate_zeta_matches(
            Some(mk_zeta(0x2040)),
            4,
            4,
            Some(rt_range),
            true,
            false,
            &bus
        ),
        Ok(MaxwellZetaFormat::Z32Float)
    );
    assert_eq!(
        validate_zeta_matches(
            Some(mk_zeta(0x1FC0)),
            4,
            4,
            Some(rt_range),
            true,
            false,
            &bus
        ),
        Ok(MaxwellZetaFormat::Z32Float)
    );

    // 2. VS and FS translate_maxwell_to_spirv failures populate last_vk_error with ShaderError.
    let rt_va = 0x0001_0000u64;
    bus.map_zero(rt_va, 16);
    let rt = Maxwell3dRenderTarget {
        layer_stride: 0,
        is_volume: false,
        slot: 0,
        address: GpuVAddr::new(rt_va),
        width: 8,
        height: 2,
        depth: 1,
        format: 0xD5,
        layout: Maxwell3dSurfaceLayout::Linear,
        range: GpuVAddrRange::new(GpuVAddr::new(rt_va), ByteLen::new(16)).unwrap(),
    };
    let ok_vertex = build_shader_stream(
        MaxwellHeader::synthetic_vertex(&[], 0xF, &[]),
        &[enc_exit()],
    );
    let ok_frag = build_shader_stream(
        MaxwellHeader::synthetic_fragment(&[], 0xF, false),
        &[enc_exit()],
    );
    let err_vertex = build_shader_stream(
        MaxwellHeader::synthetic_vertex(&[], 0xF, &[]),
        &[u64::MAX, enc_exit()],
    );
    let err_frag = build_shader_stream(
        MaxwellHeader::synthetic_fragment(&[], 0xF, false),
        &[u64::MAX, enc_exit()],
    );

    let mut draw_cmd = sample_draw_snapshot(rt);
    draw_cmd.vertex_program.gpu_va = GpuVAddr::new(0x0002_0000);
    draw_cmd.fragment_program.gpu_va = GpuVAddr::new(0x0002_0400);
    draw_cmd.vertex_streams.clear();
    draw_cmd.vertex_attribs.clear();

    let mut sink = VkMaxwell3dSink::new(VkMaxwell3dSinkConfig::default());

    // Invalid VS -> maxwell3d_vs_translate_failed + non-empty last_vk_error.
    bus.write_bytes(0x0002_0000, &err_vertex);
    bus.write_bytes(0x0002_0400, &ok_frag);
    assert_eq!(
        sink.draw(&draw_cmd, &mut bus),
        Err(GpuExecError::InvalidSurface(
            "maxwell3d_vs_translate_failed"
        ))
    );
    assert!(sink.last_vk_error().is_some_and(|msg| !msg.is_empty()));

    // Invalid FS -> maxwell3d_fs_translate_failed + non-empty last_vk_error.
    sink.last_vk_error = None;
    bus.write_bytes(0x0002_0000, &ok_vertex);
    bus.write_bytes(0x0002_0400, &err_frag);
    assert_eq!(
        sink.draw(&draw_cmd, &mut bus),
        Err(GpuExecError::InvalidSurface(
            "maxwell3d_fs_translate_failed"
        ))
    );
    assert!(sink.last_vk_error().is_some_and(|msg| !msg.is_empty()));
    assert!(!sink.has_spawned_worker());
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
fn backing_ranges_overlap_and_aliased_bus_reject_rt_zeta_alias_without_mutation() {
    use super::exact_draw::validate_draw_preconditions;
    use super::ranges::backing_ranges_overlap;

    struct AliasBus {
        backing_map: BTreeMap<u64, Vec<(u64, u64)>>,
        writes: usize,
    }
    impl GpuMemoryBus for AliasBus {
        fn read_gpu(&mut self, _va: GpuVAddr, dst: &mut [u8]) -> Result<(), GpuExecError> {
            dst.fill(0xA5);
            Ok(())
        }
        fn write_gpu(&mut self, _va: GpuVAddr, _src: &[u8]) -> Result<(), GpuExecError> {
            self.writes = self.writes.saturating_add(1);
            Ok(())
        }
        fn increment_syncpoint(&mut self, _id: u32) -> Result<(), GpuExecError> {
            Ok(())
        }
        fn timestamp_ns(&self) -> u64 {
            0
        }
        fn resolve_backing_ranges(
            &self,
            gpu_va: GpuVAddr,
            len: u64,
            out: &mut Vec<(u64, u64)>,
        ) -> Result<(), GpuExecError> {
            let segs = self
                .backing_map
                .get(&gpu_va.get())
                .ok_or(GpuExecError::UnmappedGpuVa {
                    gpu_va,
                    len: ByteLen::new(len),
                })?;
            out.extend_from_slice(segs);
            Ok(())
        }
    }

    // 1. Pure backing_ranges_overlap boundaries (unsorted, adjacent-then-overlap, invalid).
    assert_eq!(
        backing_ranges_overlap(&[(100, 50), (0, 50)], &[(50, 50), (200, 10)]),
        Ok(false)
    );
    // Adjacent first segment then overlapping second segment kills <= vs < mutant.
    assert_eq!(
        backing_ranges_overlap(&[(0, 64), (64, 64)], &[(64, 64)]),
        Ok(true)
    );
    // Reversed order where right advances first (b_end <= a_start), then overlaps later.
    assert_eq!(
        backing_ranges_overlap(&[(64, 64)], &[(0, 64), (64, 64)]),
        Ok(true)
    );
    for (a, b) in [
        (&[(0, 0)][..], &[(0, 4)][..]),
        (&[(0, 4)][..], &[(0, 0)][..]),
        (&[(u64::MAX, 1)][..], &[(0, 4)][..]),
        (&[(0, 4)][..], &[(u64::MAX, 1)][..]),
    ] {
        assert_eq!(
            backing_ranges_overlap(a, b),
            Err(GpuExecError::InvalidSurface(
                "maxwell3d_invalid_backing_range"
            ))
        );
    }

    // 2. Custom segmented/aliasing GpuMemoryBus: distinct GPU VAs resolving to overlapping
    //    or disjoint backing segments.
    let mut bus = AliasBus {
        backing_map: BTreeMap::new(),
        writes: 0,
    };
    // VA 0x10_0000 -> physical [0x1000..0x1020) + [0x2000..0x2020)
    // VA 0x20_0000 -> physical [0x3000..0x3020) + [0x2000..0x2020) (only 2nd segment aliases!)
    // VA 0x30_0000 -> physical [0x1020..0x1060) (adjacent & disjoint)
    bus.backing_map
        .insert(0x10_0000, vec![(0x1000, 32), (0x2000, 32)]);
    bus.backing_map
        .insert(0x20_0000, vec![(0x3000, 32), (0x2000, 32)]);
    bus.backing_map.insert(0x30_0000, vec![(0x1020, 64)]);

    let rt = Maxwell3dRenderTarget {
        layer_stride: 0,
        is_volume: false,
        slot: 0,
        address: GpuVAddr::new(0x10_0000),
        width: 16,
        height: 4,
        depth: 1,
        format: 0xD5,
        layout: Maxwell3dSurfaceLayout::Linear,
        range: GpuVAddrRange::new(GpuVAddr::new(0x10_0000), ByteLen::new(64)).unwrap(),
    };
    let aliased_zeta = Maxwell3dZetaTarget {
        layer_stride: 0,
        is_volume: false,
        address: GpuVAddr::new(0x20_0000),
        width: 4,
        height: 4,
        depth: 1,
        format: 0x0A,
        layout: Maxwell3dSurfaceLayout::Linear,
        enabled: true,
        range: GpuVAddrRange::new(GpuVAddr::new(0x20_0000), ByteLen::new(64)).unwrap(),
    };
    let disjoint_zeta = Maxwell3dZetaTarget {
        address: GpuVAddr::new(0x30_0000),
        range: GpuVAddrRange::new(GpuVAddr::new(0x30_0000), ByteLen::new(64)).unwrap(),
        ..aliased_zeta
    };

    // Combined clear with aliased distinct GPU VAs fails closed with ZERO writes to bus!
    let mut sink = VkMaxwell3dSink::new(VkMaxwell3dSinkConfig::default());
    let clear_cmd = Maxwell3dClearSnapshot {
        rt_index: 0,
        layer: 0,
        rt: Some(rt),
        zeta: Some(aliased_zeta),
        clear_color: [1.0, 0.0, 0.0, 1.0],
        clear_color_bits: [1.0_f32.to_bits(), 0, 0, 1.0_f32.to_bits()],
        clear_depth: 0.0,
        clear_stencil: 0,
        clear_r: true,
        clear_g: true,
        clear_b: true,
        clear_a: true,
        clear_z: true,
        clear_s: false,
        scissor: None,
        window_origin: Maxwell3dWindowOrigin::default(),
        surface_clip: Maxwell3dSurfaceClip::default(),
        framebuffer_srgb: true,
    };
    assert_eq!(
        sink.clear(&clear_cmd, &mut bus),
        Err(GpuExecError::InvalidSurface("maxwell3d_rt_zeta_overlap"))
    );
    assert_eq!(bus.writes, 0);
    assert!(!sink.has_spawned_worker());

    // Draw preconditions reject aliased distinct VAs and accept disjoint distinct VAs.
    let mut draw_cmd = sample_draw_snapshot(rt);
    draw_cmd.depth_state.test_enable = true;
    draw_cmd.zeta = Some(aliased_zeta);
    assert_eq!(
        validate_draw_preconditions(&draw_cmd, &bus),
        Err(GpuExecError::InvalidSurface("maxwell3d_rt_zeta_overlap"))
    );
    draw_cmd.zeta = Some(disjoint_zeta);
    assert!(validate_draw_preconditions(&draw_cmd, &bus).is_ok());
}

fn enc_mov32i(dest: u8, imm: u32) -> u64 {
    (0x0100u64 << 48) | (u64::from(imm) << 20) | PRED_PT | (0x0Fu64 << 12) | u64::from(dest)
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
fn rtx_w12_c5_window_origin_flip_y_and_lower_left_frag_coord_fail_closed() {
    let mut bus = SparseBus::default();
    let (prog_va, rt_va) = (0x0010_0000u64, 0x0030_0000u64);
    let vs = build_shader_stream(
        MaxwellHeader::synthetic_vertex(&[], 0xF, &[]),
        &[
            enc_mov32i(0, 0.0f32.to_bits()),
            enc_mov32i(1, 0.0f32.to_bits()),
            enc_mov32i(2, 0.0f32.to_bits()),
            enc_mov32i(3, 1.0f32.to_bits()),
            enc_ast(0, 0x70, 3),
            enc_exit(),
        ],
    );
    // FS reading AttrId::Position(0) (gl_FragCoord.x via IPA at byte offset 0x70 -> word 0x1C).
    let fs_frag_coord = build_shader_stream(
        MaxwellHeader::synthetic_fragment(&[], 0xF, false),
        &[
            enc_ipa(0, 0x1C),
            enc_mov32i(1, 0),
            enc_mov32i(2, 0),
            enc_mov32i(3, 1.0f32.to_bits()),
            enc_exit(),
        ],
    );
    // FS NOT reading AttrId::Position.
    let fs_solid = build_shader_stream(
        MaxwellHeader::synthetic_fragment(&[], 0xF, false),
        &[
            enc_mov32i(0, 1.0f32.to_bits()),
            enc_mov32i(1, 0),
            enc_mov32i(2, 0),
            enc_mov32i(3, 1.0f32.to_bits()),
            enc_exit(),
        ],
    );
    bus.write_bytes(prog_va, &vs);
    bus.write_bytes(prog_va + 0x400, &fs_frag_coord);
    bus.write_bytes(prog_va + 0x800, &fs_solid);
    bus.map_zero(rt_va, 4 * 4 * 4);

    let rt = Maxwell3dRenderTarget {
        layer_stride: 0,
        is_volume: false,
        slot: 0,
        address: GpuVAddr::new(rt_va),
        width: 16,
        height: 4,
        depth: 1,
        format: 0xD5,
        layout: Maxwell3dSurfaceLayout::Linear,
        range: GpuVAddrRange::new(GpuVAddr::new(rt_va), ByteLen::new(64)).unwrap(),
    };
    let mut base = sample_draw_snapshot(rt);
    base.vertex_program.gpu_va = GpuVAddr::new(prog_va);
    base.fragment_program.gpu_va = GpuVAddr::new(prog_va + 0x400);
    base.surface_clip = Maxwell3dSurfaceClip {
        x: 0,
        width: 4,
        y: 0,
        height: 4,
    };

    let mut sink = VkMaxwell3dSink::new(VkMaxwell3dSinkConfig {
        validation: true,
        ..VkMaxwell3dSinkConfig::default()
    });

    // 1) Reserved geometry_clip == 7 rejected before worker spawn.
    let mut bad_cc_cmd = base.clone();
    bad_cc_cmd.viewport.clip.clip_control =
        viberden_gpu_core::Maxwell3dViewportClipControl::from_raw(7 << 11);
    assert_eq!(
        sink.draw(&bad_cc_cmd, &mut bus),
        Err(GpuExecError::UnsupportedOp {
            op: "maxwell3d_viewport_clip_control"
        })
    );
    assert!(!sink.has_spawned_worker());

    // 2) flip_y == true succeeds and draws cleanly.
    let mut flip_cmd = base.clone();
    flip_cmd.window_origin = Maxwell3dWindowOrigin {
        mode: Maxwell3dWindowOriginMode::UpperLeft,
        flip_y: true,
    };
    sink.draw(&flip_cmd, &mut bus).unwrap();

    // 3) LowerLeft + FS reading AttrId::Position succeeds and draws cleanly.
    let mut ll_fc_cmd = base.clone();
    ll_fc_cmd.window_origin = Maxwell3dWindowOrigin {
        mode: Maxwell3dWindowOriginMode::LowerLeft,
        flip_y: false,
    };
    sink.draw(&ll_fc_cmd, &mut bus).unwrap();

    // 4) UpperLeft + FS reading AttrId::Position passes guard and draws cleanly.
    let mut ul_fc_cmd = base.clone();
    ul_fc_cmd.window_origin = Maxwell3dWindowOrigin {
        mode: Maxwell3dWindowOriginMode::UpperLeft,
        flip_y: false,
    };
    sink.draw(&ul_fc_cmd, &mut bus).unwrap();

    // 4) LowerLeft + FS NOT reading AttrId::Position passes guard and draws cleanly.
    let mut ll_solid_cmd = base;
    ll_solid_cmd.fragment_program.gpu_va = GpuVAddr::new(prog_va + 0x800);
    ll_solid_cmd.window_origin = Maxwell3dWindowOrigin {
        mode: Maxwell3dWindowOriginMode::LowerLeft,
        flip_y: false,
    };
    sink.draw(&ll_solid_cmd, &mut bus).unwrap();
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
fn fetch_maxwell_shader_bytecode_tracks_forward_pret_target() {
    let hdr = MaxwellHeader::synthetic_fragment(&[], 0xF, false);
    // Bundle 0: 0x08 PRET -> 0x28 (rel = +24, unpredicated bits [19:16]==0), 0x10 EXIT, 0x18 NOP
    // Bundle 1: 0x28 EXIT (return target)
    let pret_fwd = (0xE270u64 << 48) | (24u64 << 20);
    let nop = (0x50B0u64 << 48) | (7u64 << 16);
    let code = pack_bundles(&[pret_fwd, enc_exit(), nop, enc_exit()]);
    let mut bus = SparseBus::default();
    let va = 0x5000_0000u64;
    bus.write_bytes(va, &hdr);
    bus.write_bytes(va + 80, &code);
    let fetched =
        fetch_maxwell_shader_bytecode(GpuVAddr::new(va), ShaderStage::Fragment, &mut bus).unwrap();
    // Header (80) + 2 bundles (64) = 144 bytes; without PRET tracking it would stop at bundle 0 (112).
    assert_eq!(fetched.len(), 80 + 64);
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
#[expect(
    clippy::too_many_lines,
    reason = "covers each draw variant with one fixture"
)]
fn rtx_w13_c1_face_culling_front_face_instanced_and_base_vertex_draws() {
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
    let fs_green = build_shader_stream(
        MaxwellHeader::synthetic_fragment(&[], 0xF, false),
        &[
            enc_mov32i(0, 0),
            enc_mov32i(1, 1.0f32.to_bits()),
            enc_mov32i(2, 0),
            enc_mov32i(3, 1.0f32.to_bits()),
            enc_exit(),
        ],
    );
    bus.write_bytes(prog_va, &vs);
    bus.write_bytes(prog_va + 0x400, &fs_green);

    // Vertices 0..3: CW fullscreen triangle in Vulkan screen space (+Y down):
    // (-1,-1) -> (3,-1) -> (-1,3) has positive signed area (CW in Vulkan Y-down).
    // Vertices 3..6: CCW fullscreen triangle: (-1,-1) -> (-1,3) -> (3,-1).
    let mut verts = Vec::new();
    for f in [
        -1.0f32, -1.0, 0.0, 1.0, 3.0, -1.0, 0.0, 1.0, -1.0, 3.0, 0.0, 1.0, // CW (0..3)
        -1.0, -1.0, 0.0, 1.0, -1.0, 3.0, 0.0, 1.0, 3.0, -1.0, 0.0, 1.0, // CCW (3..6)
    ] {
        verts.extend_from_slice(&f.to_le_bytes());
    }
    bus.write_bytes(vb_va, &verts);
    bus.map_zero(rt_va, 4 * 4 * 4);

    let mut exec = MaxwellChannelExecutor::new(
        ChannelHandle::from_raw_parts(1, 43).unwrap(),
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

    let mut pb_init = Vec::new();
    push_one(&mut pb_init, 0x0000, 0xB197);
    push_bind_rt0(&mut pb_init, rt_va, 4 * 4, 4, 0xD5, 1 << 12);
    push_bind_viewport(&mut pb_init, 4, 4);
    push_programs_and_vb(&mut pb_init, prog_va, 0, 0x400, vb_va, verts.len(), 16);
    push_one(&mut pb_init, maxwell3d_reg::COLOR_MASK_BASE, 0x1111);
    push_one(
        &mut pb_init,
        maxwell3d_reg::VERTEX_ATTRIB_FORMAT_BASE,
        (7 << 27) | (0x01 << 21),
    );
    submit(&pb_init, &mut bus, &mut sink);

    // Matrix: (cull_enable, cull_face, front_face, first_vtx, stale_base_vtx, expected_drawn)
    // first_vtx=0 draws CW triangle (verts 0..3); first_vtx=3 draws CCW triangle (verts 3..6).
    // Non-zero stale `GLOBAL_BASE_VERTEX_INDEX` proves `DrawArrays` uses `VERTEX_BUFFER_FIRST`
    // directly without adding `0x050D`.
    for (cull_en, cull_face, front_face, first_vtx, stale_base, expect_drawn) in [
        (0u32, 0x0405u32, 0x0900u32, 0u32, 0u32, true), // culling off -> drawn
        (1, 0x0405, 0x0900, 0, 99, true), // cull Back, front=CW, tri=CW (ignores stale base=99) -> drawn
        (1, 0x0404, 0x0900, 0, 0, false), // cull Front, front=CW, tri=CW -> culled
        (1, 0x0405, 0x0901, 0, 3, false), // cull Back, front=CCW, tri=CW (ignores stale base=3) -> culled
        (1, 0x0405, 0x0901, 3, 0, true),  // cull Back, front=CCW, tri=CCW (first=3) -> drawn
        (1, 0x0408, 0x0901, 3, 0, false), // cull FrontAndBack -> culled
    ] {
        bus.write_bytes(rt_va, &[0u8; 4 * 4 * 4]);
        let mut pb = Vec::new();
        push_one(&mut pb, maxwell3d_reg::GL_CULL_TEST_ENABLED, cull_en);
        push_one(&mut pb, maxwell3d_reg::GL_CULL_FACE, cull_face);
        push_one(&mut pb, maxwell3d_reg::GL_FRONT_FACE, front_face);
        push_one(&mut pb, maxwell3d_reg::GLOBAL_BASE_VERTEX_INDEX, stale_base);
        push_one(&mut pb, maxwell3d_reg::DRAW_BEGIN, 4);
        push_one(&mut pb, maxwell3d_reg::VERTEX_BUFFER_FIRST, first_vtx);
        push_one(&mut pb, maxwell3d_reg::VERTEX_BUFFER_COUNT, 3);
        push_one(&mut pb, maxwell3d_reg::DRAW_END, 0);
        submit(&pb, &mut bus, &mut sink);
        assert_eq!(
            bus.read_bytes(rt_va, 4),
            if expect_drawn {
                [0, 255, 0, 255]
            } else {
                [0; 4]
            },
        );
    }

    // Direct instanced indexed draw snapshot: instance_count=2, base_instance=1, base_vertex=3
    // (indices [0, 1, 2] + base_vertex=3 selects the CCW triangle at verts 3..6).
    let ib_va = 0x5_0000u64;
    bus.write_words(ib_va, &[0, 1, 2]);
    bus.write_bytes(rt_va, &[0u8; 4 * 4 * 4]);
    let rt = Maxwell3dRenderTarget {
        layer_stride: 0,
        is_volume: false,
        slot: 0,
        address: GpuVAddr::new(rt_va),
        width: 16,
        height: 4,
        depth: 1,
        format: 0xD5,
        layout: Maxwell3dSurfaceLayout::Linear,
        range: GpuVAddrRange::new(GpuVAddr::new(rt_va), ByteLen::new(64)).unwrap(),
    };
    let mut inst_cmd = sample_draw_snapshot(rt);
    inst_cmd.vertex_program.gpu_va = GpuVAddr::new(prog_va);
    inst_cmd.fragment_program.gpu_va = GpuVAddr::new(prog_va + 0x400);
    inst_cmd.index_buffer = Some(Maxwell3dIndexBufferSnapshot {
        gpu_va: GpuVAddr::new(ib_va),
        limit: GpuVAddr::new(ib_va + 11),
        format_bytes: 4,
        first: 0,
        count: 3,
        range: GpuVAddrRange::new(GpuVAddr::new(ib_va), ByteLen::new(12)).unwrap(),
    });
    inst_cmd.vertex_streams = vec![Maxwell3dVertexStream {
        index: 0,
        gpu_va: GpuVAddr::new(vb_va),
        limit: GpuVAddr::new(vb_va + u64::try_from(verts.len()).unwrap() - 1),
        stride: 16,
        instanced: false,
        divisor: 0,
        range: GpuVAddrRange::new(
            GpuVAddr::new(vb_va),
            ByteLen::new(u64::try_from(verts.len()).unwrap()),
        )
        .unwrap(),
    }];
    inst_cmd.vertex_attribs = vec![Maxwell3dVertexAttrib {
        location: 0,
        stream: 0,
        constant: false,
        offset: 0,
        size: 0x01,
        format: 7,
        bgra: false,
    }];
    inst_cmd.instance_count = 2;
    inst_cmd.base_instance = 1;
    inst_cmd.base_vertex = 3;
    inst_cmd.cull_test_enable = true;
    inst_cmd.cull_face = 0x0405;
    inst_cmd.front_face = 0x0901;
    sink.draw(&inst_cmd, &mut bus).unwrap();
    assert_eq!(bus.read_bytes(rt_va, 4), vec![0, 255, 0, 255]);

    let report = sink.finish().unwrap();
    assert_eq!(report.error_count, 0);
    assert_eq!(report.warning_count, 0);
}

#[test]
fn rtx_w13_c2_two_stream_half2_pos_and_unorm8x4_color_draw() {
    let mut bus = SparseBus::default();
    let (prog_va, vb0_va, vb1_va, rt_va, cmd_va) = (
        0x0010_0000u64,
        0x0020_0000u64,
        0x0021_0000u64,
        0x0030_0000u64,
        0x0040_0000u64,
    );
    // VS reads generic 0 (pos.xy from stream 0 R16G16_SFLOAT, z=0, w=1) and
    // generic 1 (color.rgba from stream 1 R8G8B8A8_UNORM), forwarding color to output generic 0.
    let vs = build_shader_stream(
        MaxwellHeader::synthetic_vertex(&[(0, 0xF), (1, 0xF)], 0xF, &[(0, 0xF)]),
        &[
            enc_ald(0, 0x80, 3),
            enc_ast(0, 0x70, 3),
            enc_ald(4, 0x90, 3),
            enc_ast(4, 0x80, 3),
            enc_exit(),
        ],
    );
    let fs = build_shader_stream(
        MaxwellHeader::synthetic_fragment(&[(0, [PixelImap::Perspective; 4])], 0xF, false),
        &[
            enc_ipa(0, 0x20),
            enc_ipa(1, 0x21),
            enc_ipa(2, 0x22),
            enc_ipa(3, 0x23),
            enc_exit(),
        ],
    );
    bus.write_bytes(prog_va, &vs);
    bus.write_bytes(prog_va + 0x400, &fs);

    // Stream 0: 3 vertices of R16G16_SFLOAT: (-1.0=0xBC00, -1.0=0xBC00), (3.0=0x4200, -1.0), (-1.0, 3.0).
    let mut pos_bytes = Vec::new();
    for h in [0xBC00u16, 0xBC00, 0x4200, 0xBC00, 0xBC00, 0x4200] {
        pos_bytes.extend_from_slice(&h.to_le_bytes());
    }
    // Stream 1: 3 vertices of R8G8B8A8_UNORM: [0, 128, 255, 255].
    let color_bytes = [0u8, 128, 255, 255].repeat(3);
    bus.write_bytes(vb0_va, &pos_bytes);
    bus.write_bytes(vb1_va, &color_bytes);
    bus.map_zero(rt_va, 4 * 4 * 4);

    let mut exec = MaxwellChannelExecutor::new(
        ChannelHandle::from_raw_parts(1, 44).unwrap(),
        GpuExecLimits::default(),
    )
    .unwrap();
    let mut sink = VkMaxwell3dSink::new(VkMaxwell3dSinkConfig {
        validation: true,
        ..VkMaxwell3dSinkConfig::default()
    });

    let mut pb = Vec::new();
    push_one(&mut pb, 0x0000, 0xB197);
    push_bind_rt0(&mut pb, rt_va, 4 * 4, 4, 0xD5, 1 << 12);
    push_bind_viewport(&mut pb, 4, 4);
    push_programs_and_vb(&mut pb, prog_va, 0, 0x400, vb0_va, pos_bytes.len(), 4);
    // Bind stream 1 (VERTEX_STREAMS[1], stride 4, enabled bit 12) + VERTEX_STREAM_LIMITS[1].
    let vb1_limit = vb1_va + u64::try_from(color_bytes.len()).unwrap() - 1;
    push_inc(
        &mut pb,
        maxwell3d_reg::VERTEX_STREAMS_BASE + 4,
        &[(1 << 12) | 4, 0, u32::try_from(vb1_va).unwrap(), 0],
    );
    push_inc(
        &mut pb,
        maxwell3d_reg::VERTEX_STREAM_LIMITS_BASE + 2,
        &[0, u32::try_from(vb1_limit).unwrap()],
    );
    push_one(&mut pb, maxwell3d_reg::COLOR_MASK_BASE, 0x1111);
    // Attrib 0: stream 0, R16G16_SFLOAT (type=7, size=0x0F).
    push_one(
        &mut pb,
        maxwell3d_reg::VERTEX_ATTRIB_FORMAT_BASE,
        (7 << 27) | (0x0F << 21),
    );
    // Attrib 1: stream 1, R8G8B8A8_UNORM (type=2, size=0x0A).
    push_one(
        &mut pb,
        maxwell3d_reg::VERTEX_ATTRIB_FORMAT_BASE + 1,
        (2 << 27) | (0x0A << 21) | 1,
    );
    push_one(&mut pb, maxwell3d_reg::DRAW_BEGIN, 4);
    push_one(&mut pb, maxwell3d_reg::VERTEX_BUFFER_FIRST, 0);
    push_one(&mut pb, maxwell3d_reg::VERTEX_BUFFER_COUNT, 3);
    push_one(&mut pb, maxwell3d_reg::DRAW_END, 0);

    bus.write_words(cmd_va, &pb);
    exec.submit_gpfifo_with_3d_sink(
        WorkSeq::new(1),
        &[make_gpfifo_entry(cmd_va, pb.len())],
        &mut bus,
        &mut sink,
    )
    .unwrap();

    assert_eq!(bus.read_bytes(rt_va, 4), vec![0, 128, 255, 255]);
    let report = sink.finish().unwrap();
    assert_eq!(report.error_count, 0);
    assert_eq!(report.warning_count, 0);
}

#[test]
fn rtx_w13_delta_lower_left_culling_front_face() {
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
    let fs_green = build_shader_stream(
        MaxwellHeader::synthetic_fragment(&[], 0xF, false),
        &[
            enc_mov32i(0, 0),
            enc_mov32i(1, 1.0f32.to_bits()),
            enc_mov32i(2, 0),
            enc_mov32i(3, 1.0f32.to_bits()),
            enc_exit(),
        ],
    );
    bus.write_bytes(prog_va, &vs);
    bus.write_bytes(prog_va + 0x400, &fs_green);

    // Vertices 0..3: standard OpenGL CCW triangle (-0.8, -0.8), (+0.8, -0.8), (0.0, +0.8).
    // Vertices 3..6: standard OpenGL CW triangle  (-0.8, -0.8), (0.0, +0.8), (+0.8, -0.8).
    let mut verts = Vec::new();
    for f in [
        -0.8f32, -0.8, 0.0, 1.0, 0.8, -0.8, 0.0, 1.0, 0.0, 0.8, 0.0, 1.0, // CCW (0..3)
        -0.8, -0.8, 0.0, 1.0, 0.0, 0.8, 0.0, 1.0, 0.8, -0.8, 0.0, 1.0, // CW  (3..6)
    ] {
        verts.extend_from_slice(&f.to_le_bytes());
    }
    bus.write_bytes(vb_va, &verts);
    bus.map_zero(rt_va, 4 * 4 * 4);

    let mut exec = MaxwellChannelExecutor::new(
        ChannelHandle::from_raw_parts(1, 45).unwrap(),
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

    let mut pb_init = Vec::new();
    push_one(&mut pb_init, 0x0000, 0xB197);
    push_bind_rt0(&mut pb_init, rt_va, 4 * 4, 4, 0xD5, 1 << 12);
    push_bind_viewport(&mut pb_init, 4, 4);
    push_one(
        &mut pb_init,
        maxwell3d_reg::SURFACE_CLIP_HORIZONTAL,
        4 << 16,
    );
    push_one(&mut pb_init, maxwell3d_reg::SURFACE_CLIP_VERTICAL, 4 << 16);
    push_one(&mut pb_init, maxwell3d_reg::WINDOW_ORIGIN, 1); // LowerLeft, flip_y = 0
    push_one(&mut pb_init, maxwell3d_reg::GL_CULL_TEST_ENABLED, 1);
    push_one(&mut pb_init, maxwell3d_reg::GL_CULL_FACE, 0x0405); // Back
    push_programs_and_vb(&mut pb_init, prog_va, 0, 0x400, vb_va, verts.len(), 16);
    push_one(&mut pb_init, maxwell3d_reg::COLOR_MASK_BASE, 0x1111);
    push_one(
        &mut pb_init,
        maxwell3d_reg::VERTEX_ATTRIB_FORMAT_BASE,
        (7 << 27) | (0x01 << 21),
    );
    submit(&pb_init, &mut bus, &mut sink);

    for (first_vtx, front_face, expect_drawn) in [
        (0u32, 0x0901u32, true), // CCW tri + front_face=CCW -> DRAWN
        (0, 0x0900, false),      // CCW tri + front_face=CW  -> CULLED
        (3, 0x0901, false),      // CW  tri + front_face=CCW -> CULLED
        (3, 0x0900, true),       // CW  tri + front_face=CW  -> DRAWN
    ] {
        bus.write_bytes(rt_va, &[0u8; 4 * 4 * 4]);
        let mut pb = Vec::new();
        push_one(&mut pb, maxwell3d_reg::GL_FRONT_FACE, front_face);
        push_one(&mut pb, maxwell3d_reg::DRAW_BEGIN, 4);
        push_one(&mut pb, maxwell3d_reg::VERTEX_BUFFER_FIRST, first_vtx);
        push_one(&mut pb, maxwell3d_reg::VERTEX_BUFFER_COUNT, 3);
        push_one(&mut pb, maxwell3d_reg::DRAW_END, 0);
        submit(&pb, &mut bus, &mut sink);
        let center_px = bus.read_bytes(rt_va + (2 * 4 + 2) * 4, 4);
        let expected = if expect_drawn {
            vec![0, 255, 0, 255]
        } else {
            vec![0, 0, 0, 0]
        };
        assert_eq!(
            center_px, expected,
            "LowerLeft first_vtx={first_vtx} front_face=0x{front_face:x}"
        );
    }

    let report = sink.finish().unwrap();
    assert_eq!(report.error_count, 0);
    assert_eq!(report.warning_count, 0);
}

#[test]
fn rtx_w13_delta_b2_instance_sequence_arrays_and_indexed() {
    for mode in [
        viberden_policy::GpuResidencyMode::Exact,
        viberden_policy::GpuResidencyMode::Resident,
        viberden_policy::GpuResidencyMode::Verify,
    ] {
        check_instance_sequence(mode);
    }
}

fn check_instance_sequence(residency_mode: viberden_policy::GpuResidencyMode) {
    let mut bus = ResidentTestBus::new(0x8_0000_0000);
    let (prog_va, vb_va, ib_va, rt_va, cmd_va) = (
        0x0010_0000u64,
        0x0020_0000u64,
        0x0021_0000u64,
        0x0030_0000u64,
        0x0040_0000u64,
    );
    // SR_INSTANCE_ID counts on across Subsequent draws, but never includes the base instance (3).
    // VS reads pos (attr 0) and BuiltIn InstanceIndex (ALD 0x2F8 -> r4), outputs r4 to generic 0.
    let vs = build_shader_stream(
        MaxwellHeader::synthetic_vertex(&[(0, 0xF)], 0xF, &[(0, 0x1)]),
        &[
            enc_ald(0, 0x80, 3),
            enc_ast(0, 0x70, 3),
            enc_ald(4, 0x2F8, 0),
            enc_ast(4, 0x80, 0),
            enc_exit(),
        ],
    );
    // FS reads flat generic 0.x (IPA 0x20) and outputs u32 directly to R32Uint RT0.
    let fs = build_shader_stream(
        MaxwellHeader::synthetic_fragment(&[(0, [PixelImap::Constant; 4])], 0xF, false),
        &[
            enc_ipa(0, 0x20),
            enc_mov32i(1, 0),
            enc_mov32i(2, 0),
            enc_mov32i(3, 0),
            enc_exit(),
        ],
    );
    bus.inner.write_bytes(prog_va, &vs);
    bus.inner.write_bytes(prog_va.saturating_add(0x400), &fs);

    let mut verts = Vec::new();
    for f in [
        -1.0f32, -1.0, 0.0, 1.0, 3.0, -1.0, 0.0, 1.0, -1.0, 3.0, 0.0, 1.0,
    ] {
        verts.extend_from_slice(&f.to_le_bytes());
    }
    let ib_bytes: Vec<u8> = [0u16, 1, 2]
        .into_iter()
        .flat_map(u16::to_le_bytes)
        .collect();
    bus.inner.write_bytes(vb_va, &verts);
    bus.inner.write_bytes(ib_va, &ib_bytes);
    bus.inner.map_zero(rt_va, 4 * 4 * 4);

    let mut exec = MaxwellChannelExecutor::new(
        ChannelHandle::from_raw_parts(1, 46).unwrap(),
        GpuExecLimits::default(),
    )
    .unwrap();
    let mut sink = VkMaxwell3dSink::new(VkMaxwell3dSinkConfig {
        validation: true,
        residency_mode,
        ..VkMaxwell3dSinkConfig::default()
    });
    let mut seq = 1u64;
    let mut submit = |pb: &[u32], bus: &mut ResidentTestBus, sink: &mut VkMaxwell3dSink| {
        bus.inner.write_words(cmd_va, pb);
        exec.submit_gpfifo_with_3d_sink(
            WorkSeq::new(seq),
            &[make_gpfifo_entry(cmd_va, pb.len())],
            bus,
            sink,
        )
        .unwrap();
        sink.land_handle().land_all_dirty_surfaces(bus).unwrap();
        seq = seq.saturating_add(1);
    };

    let mut pb_init = Vec::new();
    push_one(&mut pb_init, 0x0000, 0xB197);
    push_bind_rt0(&mut pb_init, rt_va, 4 * 4, 4, 0xE4, 1 << 12); // R32Uint
    push_bind_viewport(&mut pb_init, 4, 4);
    push_programs_and_vb(&mut pb_init, prog_va, 0, 0x400, vb_va, verts.len(), 16);
    push_one(&mut pb_init, maxwell3d_reg::COLOR_MASK_BASE, 0x1111);
    push_one(
        &mut pb_init,
        maxwell3d_reg::VERTEX_ATTRIB_FORMAT_BASE,
        (7 << 27) | (0x01 << 21),
    );
    push_one(&mut pb_init, maxwell3d_reg::GLOBAL_BASE_INSTANCE_INDEX, 3);
    let ib_limit = u32::try_from(ib_va)
        .unwrap()
        .saturating_add(u32::try_from(ib_bytes.len()).unwrap())
        .saturating_sub(1);
    push_inc(
        &mut pb_init,
        maxwell3d_reg::INDEX_BUFFER_BASE,
        &[0, u32::try_from(ib_va).unwrap(), 0, ib_limit, 1, 0],
    );
    submit(&pb_init, &mut bus, &mut sink);

    // DrawArrays: Subsequent(1)->1 (also as the very first draw), First(0)->0, Unchanged(2) keeps it.
    for (inst_mode, expected) in [(1u32, 1u32), (2, 1), (0, 0), (1, 1), (0, 0)] {
        bus.cpu_write(rt_va, &[0u8; 4 * 4 * 4]);
        let mut pb = Vec::new();
        push_one(&mut pb, maxwell3d_reg::DRAW_BEGIN, (inst_mode << 26) | 4);
        push_one(&mut pb, maxwell3d_reg::VERTEX_BUFFER_FIRST, 0);
        push_one(&mut pb, maxwell3d_reg::VERTEX_BUFFER_COUNT, 3);
        push_one(&mut pb, maxwell3d_reg::DRAW_END, 0);
        submit(&pb, &mut bus, &mut sink);
        assert_eq!(
            bus.inner.read_bytes(rt_va, 4),
            expected.to_le_bytes(),
            "{residency_mode:?} mode {inst_mode}"
        );
    }

    // DrawIndexed: First(0)->0, Subsequent(1)->1, Unchanged(2)->1, First(0)->0.
    for (inst_mode, expected) in [(0u32, 0u32), (1, 1), (2, 1), (0, 0)] {
        bus.cpu_write(rt_va, &[0u8; 4 * 4 * 4]);
        let mut pb = Vec::new();
        push_one(&mut pb, maxwell3d_reg::DRAW_BEGIN, (inst_mode << 26) | 4);
        push_one(&mut pb, maxwell3d_reg::INDEX_BUFFER_COUNT, 3);
        push_one(&mut pb, maxwell3d_reg::DRAW_END, 0);
        submit(&pb, &mut bus, &mut sink);
        assert_eq!(
            bus.inner.read_bytes(rt_va, 4),
            expected.to_le_bytes(),
            "{residency_mode:?} mode {inst_mode}"
        );
    }

    assert_eq!(sink.rt_verify_mismatches(), 0);
    assert_eq!(sink.rt_verify_skipped(), 0);
    let report = sink.finish().unwrap();
    assert_eq!(report.error_count, 0);
    assert_eq!(report.warning_count, 0);
}

#[test]
fn rtx_w13_delta_b1_fmul_ftz_d2_no_intermediate_overflow() {
    let mut bus = SparseBus::default();
    let prog_va = 0x1_0000u64;
    let vb_va = 0x2_0000u64;
    let rt_va = 0x3_0000u64;
    let mut verts = Vec::new();
    for &(x, y) in &[(-1.0f32, -1.0), (3.0, -1.0), (-1.0, 3.0)] {
        for f in [x, y, 0.0f32, 1.0f32] {
            verts.extend_from_slice(&f.to_le_bytes());
        }
    }
    bus.write_bytes(vb_va, &verts);
    bus.write_bytes(rt_va, &[0u8; 4 * 4 * 4]);

    let vs = build_shader_stream(
        MaxwellHeader::synthetic_vertex(&[(0, 0xF)], 0xF, &[]),
        &[enc_ald(0, 0x080, 3), enc_ast(0, 0x070, 3), enc_exit()],
    );
    // FMUL.FTZ.D2 R0, R1, R2: scale=1 (D2=0.5) in [43:41], fmz=1 (FTZ) in [45:44].
    let enc_fmul_ftz_d2 = |dst: u8, src_a: u8, src_b: u8| -> u64 {
        (0x5C68u64 << 48)
            | (1u64 << 44)
            | (1u64 << 41)
            | (u64::from(src_b) << 20)
            | PRED_PT
            | (u64::from(src_a) << 8)
            | u64::from(dst)
    };
    let fs_max = build_shader_stream(
        MaxwellHeader::synthetic_fragment(&[], 0xF, false),
        &[
            enc_mov32i(1, f32::MAX.to_bits()),
            enc_mov32i(2, 2.0f32.to_bits()),
            enc_fmul_ftz_d2(0, 1, 2),
            enc_exit(),
        ],
    );
    let fs_ctrl = build_shader_stream(
        MaxwellHeader::synthetic_fragment(&[], 0xF, false),
        &[
            enc_mov32i(1, 1.0f32.to_bits()),
            enc_mov32i(2, 1.0f32.to_bits()),
            enc_fmul_ftz_d2(0, 1, 2),
            enc_exit(),
        ],
    );
    bus.write_bytes(prog_va, &vs);
    bus.write_bytes(prog_va + 0x400, &fs_max);
    bus.write_bytes(prog_va + 0x800, &fs_ctrl);

    let mut exec = MaxwellChannelExecutor::new(
        ChannelHandle::from_raw_parts(1, 47).unwrap(),
        GpuExecLimits::default(),
    )
    .unwrap();
    let mut sink = VkMaxwell3dSink::new(VkMaxwell3dSinkConfig {
        validation: true,
        ..VkMaxwell3dSinkConfig::default()
    });
    for (seq, (fs_off, expected_bits)) in
        (1u64..).zip([(0x400u32, f32::MAX.to_bits()), (0x800u32, 0.5f32.to_bits())])
    {
        bus.write_bytes(rt_va, &[0u8; 4 * 4 * 4]);
        let mut pb = Vec::new();
        push_one(&mut pb, 0x0000, 0xB197);
        push_bind_rt0(&mut pb, rt_va, 4 * 4, 4, 0xE5, 1 << 12);
        push_bind_viewport(&mut pb, 4, 4);
        push_programs_and_vb(&mut pb, prog_va, 0, fs_off, vb_va, verts.len(), 16);
        push_one(&mut pb, maxwell3d_reg::COLOR_MASK_BASE, 0x1111);
        push_one(
            &mut pb,
            maxwell3d_reg::VERTEX_ATTRIB_FORMAT_BASE,
            (7 << 27) | (0x01 << 21),
        );
        push_one(&mut pb, maxwell3d_reg::DRAW_BEGIN, 4);
        push_one(&mut pb, maxwell3d_reg::VERTEX_BUFFER_FIRST, 0);
        push_one(&mut pb, maxwell3d_reg::VERTEX_BUFFER_COUNT, 3);
        push_one(&mut pb, maxwell3d_reg::DRAW_END, 0);
        let pb_va = 0x4_0000 + seq * 0x1000;
        bus.write_words(pb_va, &pb);
        exec.submit_gpfifo_with_3d_sink(
            WorkSeq::new(seq),
            &[make_gpfifo_entry(pb_va, pb.len())],
            &mut bus,
            &mut sink,
        )
        .unwrap();
        let got = u32::from_le_bytes(bus.read_bytes(rt_va, 4).try_into().unwrap());
        assert_eq!(got, expected_bits, "fs_off=0x{fs_off:x}");
    }

    let report = sink.finish().unwrap();
    assert_eq!(report.error_count, 0);
    assert_eq!(report.warning_count, 0);
}

#[test]
fn stencil_op_mapping_and_zeta_ds_pack_unpack_round_trips() {
    use crate::maxwell_3d_state::{StencilFaceState, StencilOp, StencilState};
    use viberden_gpu_core::maxwell::{Maxwell3dStencilFaceState, Maxwell3dStencilState};

    for (raw, expected) in [
        (1u32, StencilOp::Keep),
        (0x1E00, StencilOp::Keep),
        (2, StencilOp::Zero),
        (0, StencilOp::Zero),
        (3, StencilOp::Replace),
        (0x1E01, StencilOp::Replace),
        (4, StencilOp::IncrementAndClamp),
        (0x1E02, StencilOp::IncrementAndClamp),
        (5, StencilOp::DecrementAndClamp),
        (0x1E03, StencilOp::DecrementAndClamp),
        (6, StencilOp::Invert),
        (0x150A, StencilOp::Invert),
        (7, StencilOp::IncrementAndWrap),
        (0x8507, StencilOp::IncrementAndWrap),
        (8, StencilOp::DecrementAndWrap),
        (0x8508, StencilOp::DecrementAndWrap),
    ] {
        assert_eq!(map_maxwell_stencil_op(raw), Ok(expected));
    }
    assert_eq!(
        map_maxwell_stencil_op(99),
        Err(GpuExecError::UnsupportedOp {
            op: "maxwell3d_stencil_op"
        })
    );

    assert_eq!(
        map_draw_stencil_state(false, Maxwell3dStencilState::default()),
        Ok(StencilState::default())
    );
    let mapped = map_draw_stencil_state(
        true,
        Maxwell3dStencilState {
            enable: true,
            two_side_enable: true,
            front: Maxwell3dStencilFaceState {
                op_fail: 1,
                op_zfail: 2,
                op_zpass: 3,
                func: 0x202,
                reference: 0x1AB,
                func_mask: 0x3F0,
                write_mask: 0x20F,
            },
            back: Maxwell3dStencilFaceState {
                op_fail: 4,
                op_zfail: 5,
                op_zpass: 8,
                func: 0x207,
                reference: 0x42,
                func_mask: 0xFF,
                write_mask: 0x77,
            },
        },
    )
    .unwrap();
    assert_eq!(
        mapped,
        StencilState {
            enable: true,
            front: StencilFaceState {
                fail_op: StencilOp::Keep,
                depth_fail_op: StencilOp::Zero,
                pass_op: StencilOp::Replace,
                compare_op: CompareOp::Equal,
                compare_mask: 0xF0,
                write_mask: 0x0F,
                reference: 0xAB,
            },
            back: StencilFaceState {
                fail_op: StencilOp::IncrementAndClamp,
                depth_fail_op: StencilOp::DecrementAndClamp,
                pass_op: StencilOp::DecrementAndWrap,
                compare_op: CompareOp::Always,
                compare_mask: 0xFF,
                write_mask: 0x77,
                reference: 0x42,
            },
        }
    );
}

#[test]
fn zeta_ds_pack_unpack_and_capability_guards() {
    // Z24UnormS8Uint (0x14, NVIDIA MSB->LSB): stencil in [7:0] (byte 0), depth in [31:8] (bytes 1..4).
    let mut z24s8 = vec![0u8; 8];
    apply_zeta_clear_rect_ds(
        MaxwellZetaFormat::Z24UnormS8Uint,
        &mut z24s8,
        2,
        Maxwell3dScissor::full_target(2, 1),
        Some(0.5),
        Some(0x3C),
    )
    .unwrap();
    assert_eq!(z24s8[0], 0x3C);
    assert_eq!(z24s8[4], 0x3C);
    let (d, s) =
        unpack_zeta_depth_stencil(MaxwellZetaFormat::Z24UnormS8Uint, &z24s8, true, true).unwrap();
    assert_eq!(s.as_deref(), Some(&[0x3C, 0x3C][..]));
    let d0 = u32::from_le_bytes(d.as_ref().unwrap()[0..4].try_into().unwrap());
    assert_eq!(d0, 0x0080_0000);
    pack_zeta_depth_stencil(
        MaxwellZetaFormat::Z24UnormS8Uint,
        &mut z24s8,
        None,
        Some(&[0x11, 0x22]),
    )
    .unwrap();
    assert_eq!(z24s8[0], 0x11);
    assert_eq!(z24s8[4], 0x22);
    let (d2, s2) =
        unpack_zeta_depth_stencil(MaxwellZetaFormat::Z24UnormS8Uint, &z24s8, true, true).unwrap();
    assert_eq!(s2.as_deref(), Some(&[0x11, 0x22][..]));
    assert_eq!(d2, d);

    // S8Z24Unorm (0x16, NVIDIA MSB->LSB): depth in [23:0] (bytes 0..3), stencil in [31:24] (byte 3).
    assert_eq!(
        decode_supported_zeta_format(0x16),
        Ok(MaxwellZetaFormat::S8Z24Unorm)
    );
    assert_eq!(
        decode_supported_zeta_format(0x13),
        Ok(MaxwellZetaFormat::Z16Unorm)
    );
    let mut s8z24 = vec![0u8; 4];
    apply_zeta_clear_rect_ds(
        MaxwellZetaFormat::S8Z24Unorm,
        &mut s8z24,
        1,
        Maxwell3dScissor::full_target(1, 1),
        Some(1.0),
        Some(0x9E),
    )
    .unwrap();
    assert_eq!(&s8z24[0..3], &[0xFF, 0xFF, 0xFF]);
    assert_eq!(s8z24[3], 0x9E);
    let (ds16, ss16) =
        unpack_zeta_depth_stencil(MaxwellZetaFormat::S8Z24Unorm, &s8z24, true, true).unwrap();
    assert_eq!(ss16.as_deref(), Some(&[0x9E][..]));
    assert_eq!(
        u32::from_le_bytes(ds16.unwrap()[0..4].try_into().unwrap()),
        0x00FF_FFFF
    );
    pack_zeta_depth_stencil(
        MaxwellZetaFormat::S8Z24Unorm,
        &mut s8z24,
        Some(&0u32.to_le_bytes()),
        Some(&[0x5A]),
    )
    .unwrap();
    assert_eq!(s8z24, vec![0x00, 0x00, 0x00, 0x5A]);

    // S8Uint (0x17): stencil only.
    let mut s8 = vec![0u8; 2];
    apply_zeta_clear_rect_ds(
        MaxwellZetaFormat::S8Uint,
        &mut s8,
        2,
        Maxwell3dScissor::full_target(2, 1),
        None,
        Some(0x77),
    )
    .unwrap();
    let (dn, ss) = unpack_zeta_depth_stencil(MaxwellZetaFormat::S8Uint, &s8, false, true).unwrap();
    assert!(dn.is_none());
    assert_eq!(ss.as_deref(), Some(&[0x77, 0x77][..]));
    pack_zeta_depth_stencil(
        MaxwellZetaFormat::S8Uint,
        &mut s8,
        None,
        Some(&[0x12, 0x34]),
    )
    .unwrap();
    assert_eq!(s8, vec![0x12, 0x34]);

    // Z32FloatX24S8Uint (0x19): bytes [0..4] depth, [4] stencil, [5..8] preserved padding.
    let mut z32s8 = vec![0, 0, 0, 0, 0, 0xAA, 0xBB, 0xCC];
    apply_zeta_clear_rect_ds(
        MaxwellZetaFormat::Z32FloatX24S8Uint,
        &mut z32s8,
        1,
        Maxwell3dScissor::full_target(1, 1),
        Some(0.25),
        Some(0x4D),
    )
    .unwrap();
    assert_eq!(&z32s8[0..4], &0.25f32.to_le_bytes());
    assert_eq!(z32s8[4], 0x4D);
    assert_eq!(&z32s8[5..8], &[0xAA, 0xBB, 0xCC]);
    let (d19, s19) =
        unpack_zeta_depth_stencil(MaxwellZetaFormat::Z32FloatX24S8Uint, &z32s8, true, true)
            .unwrap();
    assert_eq!(d19.as_deref(), Some(&0.25f32.to_le_bytes()[..]));
    assert_eq!(s19.as_deref(), Some(&[0x4D][..]));

    // Z16Unorm (0x13) is supported in unpack/pack/clear helpers.
    let mut z16_buf = vec![0u8; 2];
    assert!(
        apply_zeta_clear_rect_ds(
            MaxwellZetaFormat::Z16Unorm,
            &mut z16_buf,
            1,
            Maxwell3dScissor::full_target(1, 1),
            Some(0.5),
            None,
        )
        .is_ok()
    );
    let (z16_depth, z16_stencil) =
        unpack_zeta_depth_stencil(MaxwellZetaFormat::Z16Unorm, &z16_buf, true, false).unwrap();
    assert!(z16_depth.is_some());
    assert!(z16_stencil.is_none());
    assert!(
        pack_zeta_depth_stencil(
            MaxwellZetaFormat::Z16Unorm,
            &mut z16_buf,
            z16_depth.as_deref(),
            None,
        )
        .is_ok()
    );
}

#[test]
fn unpack_and_pack_zeta_round_trips_all_supported_formats() {
    // 1) Z32Float: 3 pixels (12 bytes) -> depth only.
    let z32_orig: Vec<u8> = [0.0f32, 0.375f32, 1.0f32]
        .into_iter()
        .flat_map(f32::to_le_bytes)
        .collect();
    let (d, s) =
        unpack_zeta_depth_stencil(MaxwellZetaFormat::Z32Float, &z32_orig, true, false).unwrap();
    assert_eq!(d.as_deref(), Some(z32_orig.as_slice()));
    assert!(s.is_none());
    let mut z32_packed = vec![0u8; z32_orig.len()];
    pack_zeta_depth_stencil(
        MaxwellZetaFormat::Z32Float,
        &mut z32_packed,
        d.as_deref(),
        None,
    )
    .unwrap();
    assert_eq!(z32_packed, z32_orig);

    // 2) Z24UnormS8Uint: byte 0 = stencil, bytes 1..4 = Z24.
    let z24s8_orig = vec![
        0x11, 0x22, 0x33, 0x44, // px0: stencil=0x11, z24=0x443322
        0xAA, 0xBB, 0xCC, 0xDD, // px1: stencil=0xAA, z24=0xDDCCBB
        0x00, 0xFF, 0x01, 0x7F, // px2: stencil=0x00, z24=0x7F01FF
    ];
    let (d, s) =
        unpack_zeta_depth_stencil(MaxwellZetaFormat::Z24UnormS8Uint, &z24s8_orig, true, true)
            .unwrap();
    assert_eq!(
        d.as_deref(),
        Some(
            &[
                0x22, 0x33, 0x44, 0x00, // px0
                0xBB, 0xCC, 0xDD, 0x00, // px1
                0xFF, 0x01, 0x7F, 0x00, // px2
            ][..]
        )
    );
    assert_eq!(s.as_deref(), Some(&[0x11, 0xAA, 0x00][..]));
    let mut z24s8_packed = vec![0xEEu8; z24s8_orig.len()];
    pack_zeta_depth_stencil(
        MaxwellZetaFormat::Z24UnormS8Uint,
        &mut z24s8_packed,
        d.as_deref(),
        s.as_deref(),
    )
    .unwrap();
    assert_eq!(z24s8_packed, z24s8_orig);

    // 3) S8Z24Unorm: bytes 0..3 = Z24, byte 3 = stencil.
    let s8z24_orig = vec![
        0x12, 0x34, 0x56, 0x78, // px0: z24=0x563412, stencil=0x78
        0x9A, 0xBC, 0xDE, 0xF0, // px1: z24=0xDEBC9A, stencil=0xF0
    ];
    let (d, s) =
        unpack_zeta_depth_stencil(MaxwellZetaFormat::S8Z24Unorm, &s8z24_orig, true, true).unwrap();
    assert_eq!(
        d.as_deref(),
        Some(&[0x12, 0x34, 0x56, 0x00, 0x9A, 0xBC, 0xDE, 0x00][..])
    );
    assert_eq!(s.as_deref(), Some(&[0x78, 0xF0][..]));
    let mut s8z24_packed = vec![0x55u8; s8z24_orig.len()];
    pack_zeta_depth_stencil(
        MaxwellZetaFormat::S8Z24Unorm,
        &mut s8z24_packed,
        d.as_deref(),
        s.as_deref(),
    )
    .unwrap();
    assert_eq!(s8z24_packed, s8z24_orig);

    // 4) S8Uint: 1 byte per pixel stencil only.
    let s8_orig = vec![0x01, 0x42, 0xFF, 0x80];
    let (d, s) =
        unpack_zeta_depth_stencil(MaxwellZetaFormat::S8Uint, &s8_orig, false, true).unwrap();
    assert!(d.is_none());
    assert_eq!(s.as_deref(), Some(s8_orig.as_slice()));
    let mut s8_packed = vec![0u8; s8_orig.len()];
    pack_zeta_depth_stencil(
        MaxwellZetaFormat::S8Uint,
        &mut s8_packed,
        None,
        s.as_deref(),
    )
    .unwrap();
    assert_eq!(s8_packed, s8_orig);

    // 5) Z32FloatX24S8Uint: bytes 0..4 = Z32, byte 4 = stencil, bytes 5..8 preserved.
    let z32s8_orig = vec![
        0x00, 0x00, 0x80, 0x3F, 0x5A, 0xAA, 0xBB, 0xCC, // px0
        0x00, 0x00, 0x00, 0x3F, 0xC3, 0x11, 0x22, 0x33, // px1
    ];
    let (d, s) = unpack_zeta_depth_stencil(
        MaxwellZetaFormat::Z32FloatX24S8Uint,
        &z32s8_orig,
        true,
        true,
    )
    .unwrap();
    assert_eq!(
        d.as_deref(),
        Some(&[0x00, 0x00, 0x80, 0x3F, 0x00, 0x00, 0x00, 0x3F][..])
    );
    assert_eq!(s.as_deref(), Some(&[0x5A, 0xC3][..]));
    let mut z32s8_packed = vec![
        0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xAA, 0xBB, 0xCC, // px0 padding pre-existing
        0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0x11, 0x22, 0x33, // px1 padding pre-existing
    ];
    pack_zeta_depth_stencil(
        MaxwellZetaFormat::Z32FloatX24S8Uint,
        &mut z32s8_packed,
        d.as_deref(),
        s.as_deref(),
    )
    .unwrap();
    assert_eq!(z32s8_packed, z32s8_orig);
}

#[test]
fn zeta_ds_capability_guards_and_bus_roundtrip() {
    // Capability guards & read/write_zeta_raw_from_bus.
    let mut bus = SparseBus::default();
    bus.map_zero(0x4000, 16);
    let z_s8 = Maxwell3dZetaTarget {
        layer_stride: 0,
        is_volume: false,
        address: GpuVAddr::new(0x4000),
        width: 2,
        height: 2,
        depth: 1,
        format: 0x17,
        layout: Maxwell3dSurfaceLayout::Linear,
        enabled: true,
        range: GpuVAddrRange::new(GpuVAddr::new(0x4000), ByteLen::new(4)).unwrap(),
    };
    write_zeta_raw_to_bus(&z_s8, &[1, 2, 3, 4], &mut bus).unwrap();
    assert_eq!(
        read_zeta_raw_from_bus(&z_s8, &mut bus).unwrap(),
        (MaxwellZetaFormat::S8Uint, vec![1, 2, 3, 4])
    );
    assert_eq!(
        read_zeta_d32_from_bus(&z_s8, &mut bus),
        Err(GpuExecError::UnsupportedOp {
            op: "maxwell3d_zeta_format"
        })
    );
    assert_eq!(
        write_zeta_d32_to_bus(&z_s8, &[1, 2, 3, 4], &mut bus),
        Err(GpuExecError::UnsupportedOp {
            op: "maxwell3d_zeta_format"
        })
    );

    let mut sink = VkMaxwell3dSink::new(VkMaxwell3dSinkConfig::default());
    let mut clr = Maxwell3dClearSnapshot {
        rt: None,
        zeta: Some(z_s8),
        rt_index: 0,
        layer: 0,
        clear_r: false,
        clear_g: false,
        clear_b: false,
        clear_a: false,
        clear_z: true,
        clear_s: false,
        clear_color: [0.0; 4],
        clear_color_bits: [0; 4],
        clear_depth: 1.0,
        clear_stencil: 0,
        scissor: None,
        window_origin: Maxwell3dWindowOrigin::default(),
        surface_clip: Maxwell3dSurfaceClip::default(),
        framebuffer_srgb: true,
    };
    assert_eq!(sink.clear(&clr, &mut bus), Ok(()));
    clr.clear_z = false;
    clr.clear_s = true;
    clr.zeta.as_mut().unwrap().format = 0x0A;
    assert_eq!(
        vk_err_to_exec_err(&VkBackendError::UnsupportedDeviceFeature(
            "maxwell3d_depth_d32_format_unsupported"
        )),
        GpuExecError::UnsupportedOp {
            op: "maxwell3d_zeta_d32_unsupported_on_device"
        }
    );
    assert_eq!(
        vk_err_to_exec_err(&VkBackendError::UnsupportedDeviceFeature(
            "maxwell3d_depth_d24_format_unsupported"
        )),
        GpuExecError::UnsupportedOp {
            op: "maxwell3d_zeta_d24_unsupported_on_device"
        }
    );
    assert_eq!(
        vk_err_to_exec_err(&VkBackendError::UnsupportedDeviceFeature(
            "maxwell3d_depth_bias_unsupported_on_emulated_d24"
        )),
        GpuExecError::UnsupportedOp {
            op: "maxwell3d_depth_bias_unsupported_on_emulated_d24"
        }
    );
    assert_eq!(
        vk_err_to_exec_err(&VkBackendError::UnsupportedDeviceFeature("other")),
        GpuExecError::UnsupportedOp {
            op: "maxwell3d_vk_unsupported"
        }
    );
    assert_eq!(sink.clear(&clr, &mut bus), Ok(()));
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
fn rtx_w14_instanced_vertex_stream_divisor_1() {
    let mut bus = SparseBus::default();
    let mut exec = MaxwellChannelExecutor::new(
        ChannelHandle::from_raw_parts(1, 9).unwrap(),
        GpuExecLimits::default(),
    )
    .unwrap();
    let mut sink = VkMaxwell3dSink::new(VkMaxwell3dSinkConfig {
        validation: true,
        ..VkMaxwell3dSinkConfig::default()
    });

    let rt_va = 0x0010_0000u64;
    let prog_va = 0x0030_0000u64;
    let vb0_va = 0x0040_0000u64;
    let vb1_va = 0x0041_0000u64;
    bus.map_zero(rt_va, 8 * 4 * 4);

    // VS: reads stream 0 loc 0 (pos, 0x80) -> gl_Position (0x70),
    //     reads stream 1 loc 1 (per-instance RGBA color, 0x90) -> varying 0 (0x80).
    let vs = build_shader_stream(
        MaxwellHeader::synthetic_vertex(&[(0, 0xF), (1, 0xF)], 0xF, &[(0, 0xF)]),
        &[
            enc_ald(0, 0x80, 3),
            enc_ast(0, 0x70, 3),
            enc_ald(4, 0x90, 3),
            enc_ast(4, 0x80, 3),
            enc_exit(),
        ],
    );
    // FS: interpolates varying 0 (word offsets 0x20..=0x23 -> byte 0x80..0x8C) -> RT0.
    let fs = build_shader_stream(
        MaxwellHeader::synthetic_fragment(&[(0, [PixelImap::Perspective; 4])], 0xF, false),
        &[
            enc_ipa(0, 0x20),
            enc_ipa(1, 0x21),
            enc_ipa(2, 0x22),
            enc_ipa(3, 0x23),
            enc_exit(),
        ],
    );
    bus.write_bytes(prog_va, &vs);
    bus.write_bytes(prog_va + 0x400, &fs);

    // Stream 0 (Vertex, stride 16): fullscreen triangle (3 vertices = 48 bytes).
    let pos_verts: Vec<u8> = [
        -1.0f32, -1.0, 0.0, 1.0, //
        3.0, -1.0, 0.0, 1.0, //
        -1.0, 3.0, 0.0, 1.0, //
    ]
    .iter()
    .flat_map(|v| v.to_le_bytes())
    .collect();
    // Stream 1 (Instance, divisor = 1, stride 4): 2 per-instance Unorm8x4 colors (8 bytes total < 3*4!).
    let inst_colors: [u8; 8] = [255, 0, 0, 255, 0, 255, 0, 255];
    bus.write_bytes(vb0_va, &pos_verts);
    bus.write_bytes(vb1_va, &inst_colors);

    let mut pb = Vec::new();
    push_one(&mut pb, 0x0000, 0xB197);
    push_bind_rt0(&mut pb, rt_va, 8 * 4, 4, 0xD5, 1 << 12);
    push_bind_viewport(&mut pb, 8, 4);
    push_programs_and_vb(&mut pb, prog_va, 0, 0x400, vb0_va, pos_verts.len(), 16);
    // Bind stream 1 as instanced (divisor = 1, stride = 4).
    let vb1_limit = u32::try_from(vb1_va).unwrap() + u32::try_from(inst_colors.len()).unwrap() - 1;
    push_inc(
        &mut pb,
        maxwell3d_reg::VERTEX_STREAMS_BASE + 4,
        &[(1 << 12) | 4, 0, u32::try_from(vb1_va).unwrap(), 1],
    );
    push_inc(
        &mut pb,
        maxwell3d_reg::VERTEX_STREAM_LIMITS_BASE + 2,
        &[0, vb1_limit],
    );
    push_one(&mut pb, maxwell3d_reg::VERTEX_STREAM_INSTANCES_BASE + 1, 1);
    push_one(&mut pb, maxwell3d_reg::COLOR_MASK_BASE, 0x1111);
    // Attrib 0: stream 0, Float4 (type=7, size=0x01).
    push_one(
        &mut pb,
        maxwell3d_reg::VERTEX_ATTRIB_FORMAT_BASE,
        (7 << 27) | (0x01 << 21),
    );
    // Attrib 1: stream 1, Unorm8x4 (type=2, size=0x0A).
    push_one(
        &mut pb,
        maxwell3d_reg::VERTEX_ATTRIB_FORMAT_BASE + 1,
        1 | (2 << 27) | (0x0A << 21),
    );
    // Instance 0 (DRAW_BEGIN First -> base_instance=0): scissored to left half [0..4, 0..4) -> RED.
    push_one(&mut pb, maxwell3d_reg::SCISSOR_BASE, 1);
    push_one(&mut pb, maxwell3d_reg::SCISSOR_BASE + 1, 4 << 16);
    push_one(&mut pb, maxwell3d_reg::SCISSOR_BASE + 2, 4 << 16);
    push_one(&mut pb, maxwell3d_reg::DRAW_BEGIN, 4);
    push_one(&mut pb, maxwell3d_reg::VERTEX_BUFFER_FIRST, 0);
    push_one(&mut pb, maxwell3d_reg::VERTEX_BUFFER_COUNT, 3);
    push_one(&mut pb, maxwell3d_reg::DRAW_END, 0);
    // Instance 1 (DRAW_BEGIN Subsequent -> base_instance=1): scissored to right half [4..8, 0..4) -> GREEN.
    push_one(&mut pb, maxwell3d_reg::SCISSOR_BASE + 1, 4 | (8 << 16));
    push_one(&mut pb, maxwell3d_reg::DRAW_BEGIN, 4 | (1 << 26));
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

    assert_eq!(bus.read_bytes(rt_va + (8 + 1) * 4, 4), vec![255, 0, 0, 255]);
    assert_eq!(bus.read_bytes(rt_va + (8 + 6) * 4, 4), vec![0, 255, 0, 255]);

    let report = sink.finish().unwrap();
    assert_eq!(report.error_count, 0);
    assert_eq!(report.warning_count, 0);
}

#[test]
fn rtx_w14_delta_b1_z24_equal_and_less_precision() {
    let mut bus = SparseBus::default();
    let mut exec = MaxwellChannelExecutor::new(
        ChannelHandle::from_raw_parts(1, 10).unwrap(),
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
    bus.map_zero(zeta_va, 4 * 4 * 8);

    let vs = build_shader_stream(
        MaxwellHeader::synthetic_vertex(&[(0, 0xF)], 0xF, &[]),
        &[enc_ald(0, 0x80, 3), enc_ast(0, 0x70, 3), enc_exit()],
    );
    let fs_red = build_shader_stream(
        MaxwellHeader::synthetic_fragment(&[], 0xF, false),
        &[
            enc_mov32i(0, 1.0f32.to_bits()),
            enc_mov32i(1, 0.0f32.to_bits()),
            enc_mov32i(2, 0.0f32.to_bits()),
            enc_mov32i(3, 1.0f32.to_bits()),
            enc_exit(),
        ],
    );
    bus.write_bytes(prog_va, &vs);
    bus.write_bytes(prog_va + 0x400, &fs_red);

    let verts: Vec<u8> = [
        -1.0f32, -1.0, 0.5, 1.0, //
        3.0, -1.0, 0.5, 1.0, //
        -1.0, 3.0, 0.5, 1.0, //
    ]
    .iter()
    .flat_map(|v| v.to_le_bytes())
    .collect();
    bus.write_bytes(vb_va, &verts);

    let mut seq = 1u64;
    for z_fmt in [0x14u32, 0x16, 0x0A, 0x19] {
        // 1) Clear RT0 black + ZETA Z=1.0, draw fullscreen Z=0.5 with ALWAYS + depth write.
        let mut pb = Vec::new();
        push_one(&mut pb, 0x0000, 0xB197);
        push_bind_rt0(&mut pb, rt_va, 4 * 4, 4, 0xD5, 1 << 12);
        push_inc(
            &mut pb,
            maxwell3d_reg::ZETA_BASE,
            &[0, u32::try_from(zeta_va).unwrap(), z_fmt, 1 << 12],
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
        push_one(&mut pb, maxwell3d_reg::CLEAR_DEPTH, 1.0f32.to_bits());
        push_one(&mut pb, maxwell3d_reg::CLEAR_SURFACE, 0x3D);
        push_one(&mut pb, maxwell3d_reg::DEPTH_TEST_ENABLE, 1);
        push_one(&mut pb, maxwell3d_reg::DEPTH_WRITE_ENABLE, 1);
        push_one(&mut pb, maxwell3d_reg::DEPTH_TEST_FUNC, 0x207); // Always
        push_one(&mut pb, maxwell3d_reg::DRAW_BEGIN, 4);
        push_one(&mut pb, maxwell3d_reg::VERTEX_BUFFER_FIRST, 0);
        push_one(&mut pb, maxwell3d_reg::VERTEX_BUFFER_COUNT, 3);
        push_one(&mut pb, maxwell3d_reg::DRAW_END, 0);
        // 2) Color-only clear (0x3C), then same Z=0.5 red triangle with EQUAL (0x202) -> 16/16 red.
        push_one(&mut pb, maxwell3d_reg::CLEAR_SURFACE, 0x3C);
        push_one(&mut pb, maxwell3d_reg::DEPTH_WRITE_ENABLE, 0);
        push_one(&mut pb, maxwell3d_reg::DEPTH_TEST_FUNC, 0x202); // Equal
        push_one(&mut pb, maxwell3d_reg::DRAW_BEGIN, 4);
        push_one(&mut pb, maxwell3d_reg::VERTEX_BUFFER_FIRST, 0);
        push_one(&mut pb, maxwell3d_reg::VERTEX_BUFFER_COUNT, 3);
        push_one(&mut pb, maxwell3d_reg::DRAW_END, 0);
        let pb_va = 0x0050_0000 + seq * 0x1000;
        bus.write_words(pb_va, &pb);
        exec.submit_gpfifo_with_3d_sink(
            WorkSeq::new(seq),
            &[make_gpfifo_entry(pb_va, pb.len())],
            &mut bus,
            &mut sink,
        )
        .unwrap();
        seq += 1;
        let eq_pixels = bus.read_bytes(rt_va, 4 * 4 * 4);
        let eq_red = eq_pixels
            .as_chunks::<4>()
            .0
            .iter()
            .filter(|px| **px == [255, 0, 0, 255])
            .count();
        assert_eq!(eq_red, 16, "EQUAL z_fmt=0x{z_fmt:x}");

        // 3) Color-only clear (0x3C), then same Z=0.5 red triangle with LESS (0x201) -> 0/16 red.
        let mut pb_less = Vec::new();
        push_one(&mut pb_less, maxwell3d_reg::CLEAR_SURFACE, 0x3C);
        push_one(&mut pb_less, maxwell3d_reg::DEPTH_TEST_FUNC, 0x201); // Less
        push_one(&mut pb_less, maxwell3d_reg::DRAW_BEGIN, 4);
        push_one(&mut pb_less, maxwell3d_reg::VERTEX_BUFFER_FIRST, 0);
        push_one(&mut pb_less, maxwell3d_reg::VERTEX_BUFFER_COUNT, 3);
        push_one(&mut pb_less, maxwell3d_reg::DRAW_END, 0);
        let pb_less_va = 0x0050_0000 + seq * 0x1000;
        bus.write_words(pb_less_va, &pb_less);
        exec.submit_gpfifo_with_3d_sink(
            WorkSeq::new(seq),
            &[make_gpfifo_entry(pb_less_va, pb_less.len())],
            &mut bus,
            &mut sink,
        )
        .unwrap();
        seq += 1;
        let lt_pixels = bus.read_bytes(rt_va, 4 * 4 * 4);
        let lt_red = lt_pixels
            .as_chunks::<4>()
            .0
            .iter()
            .filter(|px| **px == [255, 0, 0, 255])
            .count();
        assert_eq!(lt_red, 0, "LESS z_fmt=0x{z_fmt:x}");
    }

    let report = sink.finish().unwrap();
    assert_eq!(report.error_count, 0);
    assert_eq!(report.warning_count, 0);
}

#[test]
fn rtx_w14_delta_b1_z24_quantization_edges_preserve_stencil() {
    let mut bus = SparseBus::default();
    let mut exec = MaxwellChannelExecutor::new(
        ChannelHandle::from_raw_parts(1, 11).unwrap(),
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
    bus.map_zero(rt_va, 6 * 4);
    bus.map_zero(zeta_va, 6 * 4);

    let vs = build_shader_stream(
        MaxwellHeader::synthetic_vertex(&[(0, 0xF)], 0xF, &[]),
        &[enc_ald(0, 0x80, 3), enc_ast(0, 0x70, 3), enc_exit()],
    );
    let fs = build_shader_stream(
        MaxwellHeader::synthetic_fragment(&[], 0xF, false),
        &[
            enc_mov32i(0, 1.0f32.to_bits()),
            enc_mov32i(1, 1.0f32.to_bits()),
            enc_mov32i(2, 1.0f32.to_bits()),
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

    let edge_z24 = [
        0x0000_0000u32,
        0x0000_0001,
        0x007F_FFFF,
        0x0080_0000,
        0x00FF_FFFE,
        0x00FF_FFFF,
    ];
    let stencils = [0x11u8, 0x22, 0x33, 0x44, 0x55, 0x66];

    for (seq, z_fmt) in (1u64..).zip([0x14u32, 0x16]) {
        let mut init_zeta = Vec::with_capacity(6 * 4);
        for (&z24, &s) in edge_z24.iter().zip(&stencils) {
            let [z0, z1, z2, _] = z24.to_le_bytes();
            if z_fmt == 0x14 {
                init_zeta.extend_from_slice(&[s, z0, z1, z2]);
            } else {
                init_zeta.extend_from_slice(&[z0, z1, z2, s]);
            }
        }
        bus.write_bytes(zeta_va, &init_zeta);

        let mut pb = Vec::new();
        push_one(&mut pb, 0x0000, 0xB197);
        push_bind_rt0(&mut pb, rt_va, 6 * 4, 1, 0xD5, 1 << 12);
        push_inc(
            &mut pb,
            maxwell3d_reg::ZETA_BASE,
            &[0, u32::try_from(zeta_va).unwrap(), z_fmt, 1 << 12],
        );
        push_inc(&mut pb, maxwell3d_reg::ZETA_SIZE_BASE, &[6, 1, 1]);
        push_one(&mut pb, maxwell3d_reg::ZETA_ENABLE, 1);
        push_bind_viewport(&mut pb, 6, 1);
        push_programs_and_vb(&mut pb, prog_va, 0, 0x400, vb_va, verts.len(), 16);
        push_one(&mut pb, maxwell3d_reg::COLOR_MASK_BASE, 0x1111);
        push_one(
            &mut pb,
            maxwell3d_reg::VERTEX_ATTRIB_FORMAT_BASE,
            (7 << 27) | (0x01 << 21),
        );
        // Depth test Never + depth write enabled forces full D24 upload -> draw -> D24 readback
        // without altering any depth or stencil value.
        push_one(&mut pb, maxwell3d_reg::DEPTH_TEST_ENABLE, 1);
        push_one(&mut pb, maxwell3d_reg::DEPTH_WRITE_ENABLE, 1);
        push_one(&mut pb, maxwell3d_reg::DEPTH_TEST_FUNC, 0x200); // Never
        push_one(&mut pb, maxwell3d_reg::DRAW_BEGIN, 4);
        push_one(&mut pb, maxwell3d_reg::VERTEX_BUFFER_FIRST, 0);
        push_one(&mut pb, maxwell3d_reg::VERTEX_BUFFER_COUNT, 3);
        push_one(&mut pb, maxwell3d_reg::DRAW_END, 0);

        let pb_va = 0x0050_0000 + seq * 0x1000;
        bus.write_words(pb_va, &pb);
        exec.submit_gpfifo_with_3d_sink(
            WorkSeq::new(seq),
            &[make_gpfifo_entry(pb_va, pb.len())],
            &mut bus,
            &mut sink,
        )
        .unwrap();
        assert_eq!(
            bus.read_bytes(zeta_va, 6 * 4),
            init_zeta,
            "bit-exact Z24 + stencil round-trip failed for z_fmt=0x{z_fmt:x}"
        );
    }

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

#[test]
fn mrt_precondition_rejects_dim_mismatch_and_aliasing() {
    let mut bus = SparseBus::default();
    let rt0 = Maxwell3dRenderTarget {
        layer_stride: 0,
        is_volume: false,
        slot: 0,
        address: GpuVAddr::new(0x1000),
        width: 16, // 4 pixels * 4 B/px
        height: 4,
        format: 0xD5,
        layout: Maxwell3dSurfaceLayout::Linear,
        depth: 1,
        range: GpuVAddrRange::new(GpuVAddr::new(0x1000), ByteLen::new(64)).unwrap(),
    };
    let rt1_diff_dims = Maxwell3dRenderTarget {
        slot: 1,
        address: GpuVAddr::new(0x2000),
        width: 32, // 8 pixels * 4 B/px != 4
        height: 4,
        range: GpuVAddrRange::new(GpuVAddr::new(0x2000), ByteLen::new(128)).unwrap(),
        ..rt0
    };
    let mut cmd = sample_draw_snapshot(rt0);
    cmd.render_targets = vec![Some(rt0), Some(rt1_diff_dims)];
    let pre = validate_draw_preconditions(&cmd, &bus).unwrap();
    assert_eq!((pre.pixel_width, pre.height), (4, 4));

    let rt1_overlap = Maxwell3dRenderTarget {
        slot: 1,
        address: GpuVAddr::new(0x1020),
        range: GpuVAddrRange::new(GpuVAddr::new(0x1020), ByteLen::new(64)).unwrap(),
        ..rt0
    };
    cmd.render_targets = vec![Some(rt0), Some(rt1_overlap)];
    assert_eq!(
        validate_draw_preconditions(&cmd, &bus),
        Err(GpuExecError::InvalidSurface("maxwell3d_mrt_rt_overlap"))
    );

    let rt1_ok = Maxwell3dRenderTarget {
        slot: 1,
        address: GpuVAddr::new(0x2000),
        range: GpuVAddrRange::new(GpuVAddr::new(0x2000), ByteLen::new(64)).unwrap(),
        ..rt0
    };
    cmd.render_targets = vec![Some(rt0), Some(rt1_ok)];
    cmd.depth_state.test_enable = true;
    cmd.zeta = Some(Maxwell3dZetaTarget {
        layer_stride: 0,
        is_volume: false,
        address: GpuVAddr::new(0x2000), // overlaps RT1
        width: 4,
        height: 4,
        depth: 1,
        format: 0x0A,
        layout: Maxwell3dSurfaceLayout::Linear,
        enabled: true,
        range: GpuVAddrRange::new(GpuVAddr::new(0x2000), ByteLen::new(64)).unwrap(),
    });
    assert_eq!(
        validate_draw_preconditions(&cmd, &bus),
        Err(GpuExecError::InvalidSurface("maxwell3d_rt_zeta_overlap"))
    );

    let mut sink = VkMaxwell3dSink::new(VkMaxwell3dSinkConfig::default());
    assert_eq!(
        sink.draw(&cmd, &mut bus),
        Err(GpuExecError::InvalidSurface("maxwell3d_rt_zeta_overlap"))
    );
    assert!(!sink.has_spawned_worker());

    // Boundary: 8 distinct non-overlapping RTs pass precondition validation.
    cmd.depth_state.test_enable = false;
    cmd.zeta = None;
    cmd.render_targets = (0u8..8)
        .map(|slot| {
            let addr = 0x1_0000 + u64::from(slot) * 0x100;
            Some(Maxwell3dRenderTarget {
                slot,
                address: GpuVAddr::new(addr),
                range: GpuVAddrRange::new(GpuVAddr::new(addr), ByteLen::new(64)).unwrap(),
                ..rt0
            })
        })
        .collect();
    assert!(validate_draw_preconditions(&cmd, &bus).is_ok());
}

#[test]
fn rtx_w15_mrt_dual_rt_draw_and_clear() {
    let mut bus = SparseBus::default();
    let mut exec = MaxwellChannelExecutor::new(
        ChannelHandle::from_raw_parts(1, 13).unwrap(),
        GpuExecLimits::default(),
    )
    .unwrap();
    let mut sink = VkMaxwell3dSink::new(VkMaxwell3dSinkConfig {
        validation: true,
        ..VkMaxwell3dSinkConfig::default()
    });

    let rt0_va = 0x0010_0000u64;
    let rt1_va = 0x0011_0000u64;
    let prog_va = 0x0030_0000u64;
    let vb_va = 0x0040_0000u64;
    bus.map_zero(rt0_va, 4 * 4 * 4);
    // Pre-seed RT1 with distinct R/B sentinels so RT1's G+A color mask is proven live on RTX.
    let mut rt1_init = Vec::with_capacity(4 * 4 * 4);
    for _ in 0..16 {
        rt1_init.extend_from_slice(&[0x11, 0x22, 0x77, 0x44]);
    }
    bus.write_bytes(rt1_va, &rt1_init);

    let vs = build_shader_stream(
        MaxwellHeader::synthetic_vertex(&[(0, 0xF)], 0xF, &[]),
        &[enc_ald(0, 0x80, 3), enc_ast(0, 0x70, 3), enc_exit()],
    );
    // Dual color outputs: location 0 (R0..R3) = red, location 1 (R4..R7) = green.
    let fs = build_shader_stream(
        MaxwellHeader::synthetic_fragment(&[], 0xFF, false),
        &[
            enc_mov32i(0, 1.0f32.to_bits()),
            enc_mov32i(1, 0.0f32.to_bits()),
            enc_mov32i(2, 0.0f32.to_bits()),
            enc_mov32i(3, 1.0f32.to_bits()),
            enc_mov32i(4, 0.0f32.to_bits()),
            enc_mov32i(5, 1.0f32.to_bits()),
            enc_mov32i(6, 0.0f32.to_bits()),
            enc_mov32i(7, 1.0f32.to_bits()),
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

    let mut pb = Vec::new();
    push_one(&mut pb, 0x0000, 0xB197);
    // Bind RT0 (slot 0) and RT1 (slot 1).
    push_inc(
        &mut pb,
        maxwell3d_reg::RT_BASE,
        &[0, u32::try_from(rt0_va).unwrap(), 4 * 4, 4, 0xD5, 1 << 12],
    );
    push_inc(
        &mut pb,
        maxwell3d_reg::RT_BASE + maxwell3d_reg::RT_STRIDE,
        &[0, u32::try_from(rt1_va).unwrap(), 4 * 4, 4, 0xD5, 1 << 12],
    );
    // RT_CONTROL: count = 2, map0 = 0, map1 = 1.
    push_one(&mut pb, maxwell3d_reg::RT_CONTROL, 2 | (1 << 7));
    // Per-RT color masks: RT0 = RGBA (0x1111), RT1 = G + A only (0x1010).
    push_one(&mut pb, maxwell3d_reg::COLOR_MASK_COMMON, 0);
    push_one(&mut pb, maxwell3d_reg::COLOR_MASK_BASE, 0x1111);
    push_one(&mut pb, maxwell3d_reg::COLOR_MASK_BASE + 1, 0x1010);
    push_bind_viewport(&mut pb, 4, 4);
    push_programs_and_vb(&mut pb, prog_va, 0, 0x400, vb_va, verts.len(), 16);
    push_one(
        &mut pb,
        maxwell3d_reg::VERTEX_ATTRIB_FORMAT_BASE,
        (7 << 27) | (0x01 << 21),
    );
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

    let rt0_after_draw = bus.read_bytes(rt0_va, 4 * 4 * 4);
    let rt1_after_draw = bus.read_bytes(rt1_va, 4 * 4 * 4);
    for px in rt0_after_draw.as_chunks::<4>().0 {
        assert_eq!(px, &[255, 0, 0, 255]);
    }
    for px in rt1_after_draw.as_chunks::<4>().0 {
        assert_eq!(px, &[0x11, 255, 0x77, 255]);
    }

    // Scissored CLEAR_SURFACE targeting RT1 (rt_index = 1 -> bits [9:6] = 1 << 6) on left half [0..2, 0..4).
    let mut pb_clear = Vec::new();
    push_one(&mut pb_clear, maxwell3d_reg::SCISSOR_BASE, 1);
    push_one(&mut pb_clear, maxwell3d_reg::SCISSOR_BASE + 1, 2 << 16);
    push_one(&mut pb_clear, maxwell3d_reg::SCISSOR_BASE + 2, 4 << 16);
    push_one(&mut pb_clear, maxwell3d_reg::CLEAR_CONTROL, 1 << 8); // respect scissor
    push_inc(
        &mut pb_clear,
        maxwell3d_reg::CLEAR_COLOR_BASE,
        &[
            0.0f32.to_bits(),
            1.0f32.to_bits(),
            1.0f32.to_bits(),
            1.0f32.to_bits(),
        ],
    );
    push_one(&mut pb_clear, maxwell3d_reg::CLEAR_SURFACE, (1 << 6) | 0x3C);

    bus.write_words(0x0051_0000, &pb_clear);
    exec.submit_gpfifo_with_3d_sink(
        WorkSeq::new(2),
        &[make_gpfifo_entry(0x0051_0000, pb_clear.len())],
        &mut bus,
        &mut sink,
    )
    .unwrap();

    // RT0 must remain untouched; RT1 left half = cyan, right half = [0x11, 255, 0x77, 255].
    let rt0_after_clear = bus.read_bytes(rt0_va, 4 * 4 * 4);
    assert_eq!(rt0_after_clear, rt0_after_draw);
    let rt1_after_clear = bus.read_bytes(rt1_va, 4 * 4 * 4);
    for y in 0..4usize {
        for x in 0..4usize {
            let off = (y * 4 + x) * 4;
            let expected = if x < 2 {
                [0, 255, 255, 255]
            } else {
                [0x11, 255, 0x77, 255]
            };
            assert_eq!(&rt1_after_clear[off..off + 4], &expected, "at ({x}, {y})");
        }
    }

    let report = sink.finish().unwrap();
    assert_eq!(report.error_count, 0);
    assert_eq!(report.warning_count, 0);
}

#[test]
fn fetch_maxwell_textures_2d_resolves_explicit_bindless_cbuf_bank() {
    let mut bus = SparseBus::default();
    let (tex_va, hdr_va, smp_va, cb2_va) = (0x8000u64, 0x9000u64, 0xA000u64, 0xB000u64);
    bus.map_zero(tex_va, 64);
    bus.map_zero(hdr_va, 64);
    bus.map_zero(smp_va, 64);
    bus.map_zero(cb2_va, 16);
    bus.write_words(hdr_va, &make_tic_a8b8g8r8(tex_va, 8, 2, false, 32, 1));
    bus.write_words(smp_va, &make_tsc(2, 1, 1, 2));
    // Handle at c[2][4] selects TIC 0, TSC 0.
    bus.write_words(cb2_va + 4, &[0u32]);

    let mut cbufs = [None; 18];
    // Leave c[0] unbound (None) while tex_cb_index == 0 to prove cbuf_binding = Some(2) is used.
    cbufs[2] = Some(Maxwell3dConstBufferBinding {
        address: GpuVAddr::new(cb2_va),
        size: 16,
    });
    let header_pool = Maxwell3dDescriptorPool {
        address: GpuVAddr::new(hdr_va),
        limit: 1,
    };
    let sampler_pool = Maxwell3dDescriptorPool {
        address: GpuVAddr::new(smp_va),
        limit: 1,
    };
    let b0 = texture_2d_descriptor_binding(ShaderStage::Fragment, 0);
    let decoded = fetch_maxwell_textures_2d(
        ShaderStage::Fragment,
        &[Texture2dBinding {
            binding: b0,
            cbuf_binding: Some(2),
            cbuf_byte_offset: 4,
            target: TexTarget::Color2D,
            query_only: false,
        }],
        &cbufs,
        0,
        false,
        header_pool,
        sampler_pool,
        &mut bus,
    )
    .unwrap();
    assert_eq!(decoded.len(), 1);
    assert_eq!(decoded[0].slot, 0);
    assert_eq!(
        decoded[0].sampler.address_u,
        Maxwell3dAddressMode::ClampToEdge
    );

    // Explicit bindless cbuf_binding pointing to unbound bank 1 or OOB bank 18 fails closed.
    assert_eq!(
        fetch_maxwell_textures_2d(
            ShaderStage::Fragment,
            &[Texture2dBinding {
                binding: b0,
                cbuf_binding: Some(1),
                cbuf_byte_offset: 0,
                target: TexTarget::Color2D,
                query_only: false,
            }],
            &cbufs,
            0,
            false,
            header_pool,
            sampler_pool,
            &mut bus,
        ),
        Err(GpuExecError::InvalidSurface("maxwell3d_missing_tex_cbuf"))
    );
    assert_eq!(
        fetch_maxwell_textures_2d(
            ShaderStage::Fragment,
            &[Texture2dBinding {
                binding: b0,
                cbuf_binding: Some(18),
                cbuf_byte_offset: 0,
                target: TexTarget::Color2D,
                query_only: false,
            }],
            &cbufs,
            0,
            false,
            header_pool,
            sampler_pool,
            &mut bus,
        ),
        Err(GpuExecError::InvalidSurface(
            "maxwell3d_tex_cb_out_of_range"
        ))
    );
}

#[test]
fn shader_watchdog_reports_and_pipelines_evicted_are_surfaced() {
    let mut sink = VkMaxwell3dSink::new(VkMaxwell3dSinkConfig::default());
    assert_eq!(sink.shader_watchdog_reports(), 0);
    assert_eq!(sink.last_shader_watchdog(), None);
    assert_eq!(sink.pipelines_evicted(), 0);

    let fs = build_shader_stream(
        MaxwellHeader::synthetic_fragment(&[], 0xF, false),
        &[
            enc_mov32i(0, 1.0f32.to_bits()),
            enc_mov32i(1, 0.0f32.to_bits()),
            enc_mov32i(2, 0.0f32.to_bits()),
            enc_mov32i(3, 1.0f32.to_bits()),
            enc_exit(),
        ],
    );
    let cfg = viberden_shader::TranslateConfig {
        watchdog_threshold_ms: 0,
        ..viberden_shader::TranslateConfig::default()
    };
    let _ = sink
        .translate_stage_shader(&fs, &cfg, "maxwell3d_fs_translate_failed")
        .unwrap();
    assert!(sink.shader_watchdog_reports() >= 1);
    let last = sink.last_shader_watchdog().unwrap();
    assert!(
        last.contains("pass=")
            && last.contains("elapsed_ms=")
            && last.contains("ir_nodes=")
            && last.contains("hash="),
        "unexpected watchdog format: {last}"
    );

    sink.pipelines_evicted.store(3, Ordering::Relaxed);
    assert_eq!(sink.pipelines_evicted(), 3);
}

#[test]
fn failed_shader_dump_writes_bin_and_err_txt_on_translate_failure() {
    let dir = std::env::temp_dir().join(format!(
        "viberden-failed-shader-dump-{}",
        std::process::id()
    ));
    let _ = std::fs::remove_dir_all(&dir);
    let mut sink = VkMaxwell3dSink::new(VkMaxwell3dSinkConfig::default());
    sink.set_failed_shader_dump_dir(Some(dir.clone()));

    let bad_bytes = [0xDE_u8, 0xAD, 0xBE, 0xEF, 0x01, 0x02, 0x03, 0x04];
    let mut expected_hash: u64 = 0xcbf2_9ce4_8422_2325;
    for &b in &bad_bytes {
        expected_hash ^= u64::from(b);
        expected_hash = expected_hash.wrapping_mul(0x0000_0100_0000_01b3);
    }
    let expected_bin = dir.join(format!("vs_{expected_hash:016x}.bin"));
    let expected_err = dir.join(format!("vs_{expected_hash:016x}.err.txt"));

    let cfg = viberden_shader::TranslateConfig::default();
    let err = sink
        .translate_stage_shader(&bad_bytes, &cfg, "maxwell3d_vs_translate_failed")
        .unwrap_err();
    assert_eq!(
        err,
        GpuExecError::InvalidSurface("maxwell3d_vs_translate_failed")
    );
    assert_eq!(std::fs::read(&expected_bin).unwrap(), bad_bytes);
    let txt = std::fs::read_to_string(&expected_err).unwrap();
    assert!(txt.contains("stage=vs\n"));
    assert!(txt.contains("tag=maxwell3d_vs_translate_failed\n"));
    assert!(txt.contains("error="));

    let fs_err = sink
        .translate_stage_shader(&bad_bytes, &cfg, "maxwell3d_fs_translate_failed")
        .unwrap_err();
    assert_eq!(
        fs_err,
        GpuExecError::InvalidSurface("maxwell3d_fs_translate_failed")
    );
    assert!(dir.join(format!("fs_{expected_hash:016x}.bin")).is_file());
    assert_eq!(sink.failed_shader_dump_errors(), 0);
    assert_eq!(sink.last_failed_shader_dump_error(), None);
    let _ = std::fs::remove_dir_all(&dir);

    // 1) Dump path is an existing regular file -> `create_dir_all` fails and reports error.
    let file_blocker = std::env::temp_dir().join(format!(
        "viberden-failed-shader-blocker-{}.txt",
        std::process::id()
    ));
    std::fs::write(&file_blocker, b"not-a-dir").unwrap();
    sink.set_failed_shader_dump_dir(Some(file_blocker.clone()));
    let _ = sink
        .translate_stage_shader(&bad_bytes, &cfg, "maxwell3d_vs_translate_failed")
        .unwrap_err();
    assert_eq!(sink.failed_shader_dump_errors(), 1);
    assert!(
        sink.last_failed_shader_dump_error()
            .is_some_and(|e| e.contains("failed-shader dump dir"))
    );
    assert!(
        sink.last_vk_error()
            .is_some_and(|e| e.contains("failed shader dump I/O error:"))
    );
    let _ = std::fs::remove_file(&file_blocker);

    // 2) `<stem>.bin` is an existing directory -> `.bin` write fails and reports error.
    let bin_dir = std::env::temp_dir().join(format!(
        "viberden-failed-shader-binerr-{}",
        std::process::id()
    ));
    let _ = std::fs::remove_dir_all(&bin_dir);
    std::fs::create_dir_all(bin_dir.join(format!("vs_{expected_hash:016x}.bin"))).unwrap();
    sink.set_failed_shader_dump_dir(Some(bin_dir.clone()));
    let _ = sink
        .translate_stage_shader(&bad_bytes, &cfg, "maxwell3d_vs_translate_failed")
        .unwrap_err();
    assert_eq!(sink.failed_shader_dump_errors(), 2);
    assert!(
        sink.last_failed_shader_dump_error()
            .is_some_and(|e| e.contains("failed shader binary"))
    );
    let _ = std::fs::remove_dir_all(&bin_dir);

    // 3) `<stem>.err.txt` is an existing directory -> `.err.txt` write fails and reports error.
    let err_dir = std::env::temp_dir().join(format!(
        "viberden-failed-shader-txterr-{}",
        std::process::id()
    ));
    let _ = std::fs::remove_dir_all(&err_dir);
    std::fs::create_dir_all(err_dir.join(format!("vs_{expected_hash:016x}.err.txt"))).unwrap();
    sink.set_failed_shader_dump_dir(Some(err_dir.clone()));
    let _ = sink
        .translate_stage_shader(&bad_bytes, &cfg, "maxwell3d_vs_translate_failed")
        .unwrap_err();
    assert_eq!(sink.failed_shader_dump_errors(), 3);
    assert!(
        sink.last_failed_shader_dump_error()
            .is_some_and(|e| e.contains("failed shader error report"))
    );
    let _ = std::fs::remove_dir_all(&err_dir);
}

#[test]
fn fetch_stage_cbufs_zero_pads_dynamic_indexed_cbuf() {
    let mut bus = SparseBus::default();
    let cb_va = 0x4000u64;
    bus.map_zero(cb_va, 0x5000);
    bus.write_words(cb_va, &[0x1234_5678]);
    bus.write_words(cb_va + 0x3FFC, &[0xDEAD_BEEF]);
    let binding = [CbufBinding {
        binding: 2,
        descriptor_binding: 514,
        max_byte_offset: 0x3FF0,
    }];
    let mut cbufs = [None; 18];
    // Smaller than min_bytes (0x4000): zero-padded to 0x4000.
    cbufs[2] = Some(Maxwell3dConstBufferBinding {
        address: GpuVAddr::new(cb_va),
        size: 4,
    });
    let mut dyn_cbufs = Vec::new();
    fetch_stage_cbufs(
        ShaderStage::Fragment,
        &binding,
        1u32 << 2,
        &cbufs,
        &mut bus,
        &mut dyn_cbufs,
    )
    .unwrap();
    assert_eq!(dyn_cbufs.len(), 1);
    assert_eq!(dyn_cbufs[0].2.len(), 0x4000);
    assert_eq!(&dyn_cbufs[0].2[0..4], &0x1234_5678u32.to_le_bytes());
    assert!(dyn_cbufs[0].2[4..].iter().all(|&b| b == 0));

    // Exact boundary (bound.size == min_bytes == 0x4000): succeeds and reads full range.
    cbufs[2] = Some(Maxwell3dConstBufferBinding {
        address: GpuVAddr::new(cb_va),
        size: 0x4000,
    });
    dyn_cbufs.clear();
    fetch_stage_cbufs(
        ShaderStage::Fragment,
        &binding,
        1u32 << 2,
        &cbufs,
        &mut bus,
        &mut dyn_cbufs,
    )
    .unwrap();
    assert_eq!(dyn_cbufs[0].2.len(), 0x4000);
    assert_eq!(
        &dyn_cbufs[0].2[0x3FFC..0x4000],
        &0xDEAD_BEEFu32.to_le_bytes()
    );

    // Dynamic cbufs > min_bytes read bound.size.min(65536) without aborting.
    for oversized in [0x4001u32, 0x5000u32] {
        cbufs[2] = Some(Maxwell3dConstBufferBinding {
            address: GpuVAddr::new(cb_va),
            size: oversized,
        });
        dyn_cbufs.clear();
        fetch_stage_cbufs(
            ShaderStage::Fragment,
            &binding,
            1u32 << 2,
            &cbufs,
            &mut bus,
            &mut dyn_cbufs,
        )
        .unwrap();
        assert_eq!(dyn_cbufs[0].2.len(), usize::try_from(oversized).unwrap());
    }
}

#[test]
fn dynamic_cbuf_bound_past_its_mapping_reads_zero_for_unmapped_pages() {
    // FE binds 64 KiB dynamic cbufs whose backing ends earlier: the GPU reads zero there.
    let mut bus = SparseBus::default();
    let cb_va = 0x4000u64;
    bus.map_zero(cb_va, 0x1000);
    bus.write_words(cb_va, &[0x1234_5678]);
    bus.write_words(cb_va + 0xFFC, &[0xDEAD_BEEF]);
    let binding = [CbufBinding {
        binding: 2,
        descriptor_binding: 514,
        max_byte_offset: 0x10,
    }];
    let mut cbufs = [None; 18];
    cbufs[2] = Some(Maxwell3dConstBufferBinding {
        address: GpuVAddr::new(cb_va),
        size: 0x10000,
    });
    let counter = std::sync::atomic::AtomicU64::new(0);
    let mut out = Vec::new();
    fetch_stage_cbufs_with_counter(
        ShaderStage::Fragment,
        &binding,
        1u32 << 2,
        &cbufs,
        None,
        &mut bus,
        &mut out,
        Some(&counter),
    )
    .unwrap();
    let data = &out[0].2;
    assert_eq!(data.len(), 0x10000);
    assert_eq!(&data[0..4], &0x1234_5678u32.to_le_bytes());
    assert_eq!(&data[0xFFC..0x1000], &0xDEAD_BEEFu32.to_le_bytes());
    assert!(data[0x1000..].iter().all(|&b| b == 0));
    assert_eq!(counter.load(std::sync::atomic::Ordering::Relaxed), 1);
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
fn rtx_w17_blend_constants_src_alpha_saturate_and_separate_alpha() {
    let mut bus = SparseBus::default();
    let mut exec = MaxwellChannelExecutor::new(
        ChannelHandle::from_raw_parts(1, 14).unwrap(),
        GpuExecLimits::default(),
    )
    .unwrap();
    let mut sink = VkMaxwell3dSink::new(VkMaxwell3dSinkConfig {
        validation: true,
        ..VkMaxwell3dSinkConfig::default()
    });

    let rt_va = 0x0010_0000u64;
    let prog_va = 0x0030_0000u64;
    let vb_va = 0x0040_0000u64;
    // Pre-seed RT0 (4x4 RGBA8) with dst = [0x40, 0x80, 0x20, 0xC0] (~[0.25, 0.5, 0.125, 0.75]).
    let mut rt_init = Vec::with_capacity(4 * 4 * 4);
    for _ in 0..16 {
        rt_init.extend_from_slice(&[0x40, 0x80, 0x20, 0xC0]);
    }
    bus.write_bytes(rt_va, &rt_init);

    let vs = build_shader_stream(
        MaxwellHeader::synthetic_vertex(&[(0, 0xF)], 0xF, &[]),
        &[enc_ald(0, 0x80, 3), enc_ast(0, 0x70, 3), enc_exit()],
    );
    // src = [1.0, 0.5, 0.0, 0.5]
    let fs = build_shader_stream(
        MaxwellHeader::synthetic_fragment(&[], 0xF, false),
        &[
            enc_mov32i(0, 1.0f32.to_bits()),
            enc_mov32i(1, 0.5f32.to_bits()),
            enc_mov32i(2, 0.0f32.to_bits()),
            enc_mov32i(3, 0.5f32.to_bits()),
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

    // Pass 1: ConstantColor (0xC001) + Zero for RGB, OneMinusConstantAlpha (0xC004) + One (ReverseSubtract) for Alpha,
    // WITHOUT writing BLEND_PER_TARGET[0].separate_alpha (proves boot default separate_alpha = 1 works!).
    // blend_color = [0.5, 0.5, 1.0, 0.25]:
    //   R = 1.0 * 0.5 = 0.5 (~128)
    //   G = 0.5 * 0.5 = 0.25 (~64)
    //   B = 0.0 * 1.0 = 0.0 (0)
    //   A = dst_a * 1.0 - src_a * (1 - 0.25) = (192/255) - 0.5 * 0.75 = 0.75294 - 0.375 = 0.37794 (~96)
    let mut pb = Vec::new();
    push_one(&mut pb, 0x0000, 0xB197);
    push_bind_rt0(&mut pb, rt_va, 4 * 4, 4, 0xD5, 1 << 12);
    push_bind_viewport(&mut pb, 4, 4);
    push_programs_and_vb(&mut pb, prog_va, 0, 0x400, vb_va, verts.len(), 16);
    push_one(&mut pb, maxwell3d_reg::COLOR_MASK_BASE, 0x1111);
    push_one(
        &mut pb,
        maxwell3d_reg::VERTEX_ATTRIB_FORMAT_BASE,
        (7 << 27) | (0x01 << 21),
    );
    push_inc(
        &mut pb,
        maxwell3d_reg::BLEND_COLOR_BASE,
        &[
            0.5f32.to_bits(),
            0.5f32.to_bits(),
            1.0f32.to_bits(),
            0.25f32.to_bits(),
        ],
    );
    push_one(&mut pb, maxwell3d_reg::BLEND_PER_TARGET_ENABLED, 1);
    push_one(&mut pb, maxwell3d_reg::BLEND_ENABLE_BASE, 1);
    // Write BLEND_PER_TARGET[0] offsets +1..=+6 (deliberately skipping +0 separate_alpha).
    push_inc(
        &mut pb,
        maxwell3d_reg::BLEND_PER_TARGET_BASE + 1,
        &[
            0x8006, // Add_GL (color_op)
            0xC001, // ConstantColor_GL (color_source)
            0x4000, // Zero_GL (color_dest)
            0x800B, // ReverseSubtract_GL (alpha_op)
            0xC004, // OneMinusConstantAlpha_GL (alpha_source)
            0x4001, // One_GL (alpha_dest)
        ],
    );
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

    let px = bus.read_bytes(rt_va, 4);
    assert!(px[0].abs_diff(128) <= 1, "R={}", px[0]);
    assert!(px[1].abs_diff(64) <= 1, "G={}", px[1]);
    assert_eq!(px[2], 0, "B={}", px[2]);
    assert!(px[3].abs_diff(96) <= 1, "A={}", px[3]);

    // Pass 2: SrcAlphaSaturate (0x4308): f = min(src_a=0.5, 1 - dst_a=(1 - 96/255)=0.6235) = 0.5 -> R = 1.0 * 0.5 = 0.5 (~128).
    let mut pb2 = Vec::new();
    push_inc(
        &mut pb2,
        maxwell3d_reg::BLEND_PER_TARGET_BASE + 1,
        &[0x8006, 0x4308, 0x4000, 0x8006, 0x4001, 0x4000],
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
    let px2 = bus.read_bytes(rt_va, 4);
    assert!(px2[0].abs_diff(128) <= 1, "Pass2 R={}", px2[0]);
    assert!(px2[3].abs_diff(128) <= 1, "Pass2 A={}", px2[3]);

    let report = sink.finish().unwrap();
    assert_eq!(report.error_count, 0);
    assert_eq!(report.warning_count, 0);
}

fn enc_ldc_reg(dest: u8, src_reg: u8, binding: u8, byte_off: u16, size_code: u8) -> u64 {
    (0xEF90u64 << 48)
        | (u64::from(size_code) << 48)
        | (u64::from(binding & 0x1F) << 36)
        | (u64::from(byte_off) << 20)
        | (7u64 << 16)
        | (u64::from(src_reg) << 8)
        | u64::from(dest)
}

struct LdcBoundsHarness {
    bus: SparseBus,
    exec: MaxwellChannelExecutor,
    sink: VkMaxwell3dSink,
    rt_va: u64,
    cb_va: u64,
    rt_sentinel: u32,
}

impl LdcBoundsHarness {
    fn run_case(
        &mut self,
        seq: u64,
        fs_insns: &[u64],
        bound_cb_size: u32,
    ) -> Result<[u32; 4], GpuExecError> {
        let prog_va = 0x0030_0000u64;
        let vb_va = 0x0040_0000u64;
        let pb_va = 0x0050_0000u64.saturating_add(seq.saturating_mul(0x1000));
        let fs_off = 0x400u64.saturating_add(seq.saturating_mul(0x400));

        let rt_init: Vec<u8> = [self.rt_sentinel; 4 * 4 * 4]
            .iter()
            .flat_map(|w| w.to_le_bytes())
            .collect();
        self.bus.write_bytes(self.rt_va, &rt_init);

        let fs = build_shader_stream(MaxwellHeader::synthetic_fragment(&[], 0xF, false), fs_insns);
        self.bus.write_bytes(prog_va.saturating_add(fs_off), &fs);

        let mut pb = Vec::new();
        push_one(&mut pb, 0x0000, 0xB197);
        push_bind_rt0(&mut pb, self.rt_va, 4 * 16, 4, 0xC2, 1 << 12);
        push_bind_viewport(&mut pb, 4, 4);
        push_programs_and_vb(
            &mut pb,
            prog_va,
            0,
            u32::try_from(fs_off).unwrap(),
            vb_va,
            3 * 16,
            16,
        );
        push_one(&mut pb, maxwell3d_reg::COLOR_MASK_BASE, 0x1111);
        push_one(
            &mut pb,
            maxwell3d_reg::VERTEX_ATTRIB_FORMAT_BASE,
            (7 << 27) | (0x01 << 21),
        );
        push_one(&mut pb, maxwell3d_reg::CONST_BUFFER_SIZE, bound_cb_size);
        push_one(
            &mut pb,
            maxwell3d_reg::CONST_BUFFER_ADDRESS_HIGH,
            va_hi(self.cb_va),
        );
        push_one(
            &mut pb,
            maxwell3d_reg::CONST_BUFFER_ADDRESS_LOW,
            va_lo(self.cb_va),
        );
        let frag_bg = maxwell3d_reg::BIND_GROUPS_BASE + 4 * maxwell3d_reg::BIND_GROUP_STRIDE;
        push_one(&mut pb, frag_bg + maxwell3d_reg::BIND_GROUP_CB_OFFSET, 1);
        push_one(&mut pb, maxwell3d_reg::DRAW_BEGIN, 4);
        push_one(&mut pb, maxwell3d_reg::VERTEX_BUFFER_FIRST, 0);
        push_one(&mut pb, maxwell3d_reg::VERTEX_BUFFER_COUNT, 3);
        push_one(&mut pb, maxwell3d_reg::DRAW_END, 0);

        self.bus.write_words(pb_va, &pb);
        self.exec.submit_gpfifo_with_3d_sink(
            WorkSeq::new(seq),
            &[make_gpfifo_entry(pb_va, pb.len())],
            &mut self.bus,
            &mut self.sink,
        )?;
        let raw = self.bus.read_bytes(self.rt_va, 16);
        Ok([
            u32::from_le_bytes(raw[0..4].try_into().unwrap()),
            u32::from_le_bytes(raw[4..8].try_into().unwrap()),
            u32::from_le_bytes(raw[8..12].try_into().unwrap()),
            u32::from_le_bytes(raw[12..16].try_into().unwrap()),
        ])
    }
}

#[test]
fn rtx_w17_delta_dynamic_ldc_bounds_and_oob_zero() {
    let mut bus = SparseBus::default();
    let cb_va = 0x0020_0000u64;
    let prog_va = 0x0030_0000u64;
    let vb_va = 0x0040_0000u64;
    let val_low = 0x1010_2020u32;
    let val_3ff0 = 0xAAAA_3FF0u32;
    let val_straddle = 0xBBBB_3FFCu32;
    let val_page4 = 0xCCCC_4000u32;

    bus.map_zero(cb_va, 0x5000);
    bus.write_words(cb_va.saturating_add(0x0010), &[val_low]);
    bus.write_words(cb_va.saturating_add(0x3FF0), &[val_3ff0]);
    bus.write_words(cb_va.saturating_add(0x3FFC), &[val_straddle]);
    bus.write_words(cb_va.saturating_add(0x4000), &[val_page4]);

    let vs = build_shader_stream(
        MaxwellHeader::synthetic_vertex(&[(0, 0xF)], 0xF, &[]),
        &[enc_ald(0, 0x80, 3), enc_ast(0, 0x70, 3), enc_exit()],
    );
    bus.write_bytes(prog_va, &vs);
    let verts: Vec<u8> = [
        -1.0f32, -1.0, 0.5, 1.0, //
        3.0, -1.0, 0.5, 1.0, //
        -1.0, 3.0, 0.5, 1.0, //
    ]
    .iter()
    .flat_map(|v| v.to_le_bytes())
    .collect();
    bus.write_bytes(vb_va, &verts);

    let mut h = LdcBoundsHarness {
        bus,
        exec: MaxwellChannelExecutor::new(
            ChannelHandle::from_raw_parts(1, 15).unwrap(),
            GpuExecLimits::default(),
        )
        .unwrap(),
        sink: VkMaxwell3dSink::new(VkMaxwell3dSinkConfig {
            policies: PolicySet::resolve(&[], None).effective,
            validation: true,
            device_name_filter: None,
            ..VkMaxwell3dSinkConfig::default()
        }),
        rt_va: 0x0010_0000,
        cb_va,
        rt_sentinel: 0x1122_3344,
    };
    // Case 1: bound.size = 0x5000, dynamic LDC.B32 at 0x4000 -> succeeds (reads bound.size.min(65536)).
    let c1_fs = [
        enc_mov32i(4, 0x4000),
        enc_ldc_reg(0, 4, 0, 0, 4),
        enc_mov32i(1, 0),
        enc_mov32i(2, 0),
        enc_mov32i(3, 1),
        enc_exit(),
    ];
    assert!(h.run_case(1, &c1_fs, 0x5000).is_ok());

    // Case 2: bound.size = 0x5000, dynamic LDC.B64 at 0x3FFC -> succeeds.
    let c2_fs = [
        enc_mov32i(4, 0x3FFC),
        enc_ldc_reg(0, 4, 0, 0, 5),
        enc_mov32i(2, 0),
        enc_mov32i(3, 1),
        enc_exit(),
    ];
    assert!(h.run_case(2, &c2_fs, 0x5000).is_ok());

    // Case 3: bound.size = 0x5000, static c[0][0x10] + dynamic LDC.B32 -> succeeds.
    let c3_fs = [
        enc_ldc_reg(0, 255, 0, 0x0010, 4),
        enc_mov32i(4, 0x3FF0),
        enc_ldc_reg(1, 4, 0, 0, 4),
        enc_mov32i(2, 0),
        enc_mov32i(3, 1),
        enc_exit(),
    ];
    assert!(h.run_case(3, &c3_fs, 0x5000).is_ok());

    // Case 4: bound.size = 0x4000, dynamic LDC.B32 at 0x3FF0 (hit) and 0x4000 (OOB -> 0).
    let c4_fs = [
        enc_mov32i(4, 0x3FF0),
        enc_ldc_reg(0, 4, 0, 0, 4),
        enc_mov32i(5, 0x4000),
        enc_ldc_reg(1, 5, 0, 0, 4),
        enc_mov32i(2, 0),
        enc_mov32i(3, 1),
        enc_exit(),
    ];
    assert_eq!(h.run_case(4, &c4_fs, 0x4000).unwrap(), [val_3ff0, 0, 0, 1]);

    // Case 5: bound.size = 0x4000, dynamic LDC.B64 straddling 0x3FFC / 0x4000 -> (val_straddle, 0).
    let c5_fs = [
        enc_mov32i(4, 0x3FFC),
        enc_ldc_reg(0, 4, 0, 0, 5),
        enc_mov32i(2, 0),
        enc_mov32i(3, 1),
        enc_exit(),
    ];
    assert_eq!(
        h.run_case(5, &c5_fs, 0x4000).unwrap(),
        [val_straddle, 0, 0, 1]
    );

    // Case 6: bound.size = 0x4010, static c[0][0x4000] + dynamic LDC.B32 at 0x3FF0, 0x4000, OOB 0x4010.
    let c6_fs = [
        enc_ldc_reg(3, 255, 0, 0x4000, 4),
        enc_mov32i(4, 0x3FF0),
        enc_ldc_reg(0, 4, 0, 0, 4),
        enc_mov32i(5, 0x4000),
        enc_ldc_reg(1, 5, 0, 0, 4),
        enc_mov32i(6, 0x4010),
        enc_ldc_reg(2, 6, 0, 0, 4),
        enc_exit(),
    ];
    assert_eq!(
        h.run_case(6, &c6_fs, 0x4010).unwrap(),
        [val_3ff0, val_page4, 0, val_page4]
    );

    // Case 7: bound.size = 0x5000, static c[0][0x4000] + dynamic LDC.B32 -> succeeds.
    assert!(h.run_case(7, &c6_fs, 0x5000).is_ok());

    let report = h.sink.finish().unwrap();
    assert_eq!(report.error_count, 0);
    assert_eq!(report.warning_count, 0);
}

fn assert_w18_point_coord_corners(fb: &[u8], w: u32, expect_tl_g: u8, expect_br_g: u8) {
    let tl_off = (4u32.saturating_mul(w).saturating_add(4).saturating_mul(4)) as usize;
    let br_off = (11u32.saturating_mul(w).saturating_add(11).saturating_mul(4)) as usize;
    assert!(fb[tl_off].abs_diff(16) <= 1, "tl.r={}", fb[tl_off]);
    assert!(
        fb[tl_off.saturating_add(1)].abs_diff(expect_tl_g) <= 1,
        "tl.g={} expected={expect_tl_g}",
        fb[tl_off.saturating_add(1)]
    );
    assert!(fb[br_off].abs_diff(239) <= 1, "br.r={}", fb[br_off]);
    assert!(
        fb[br_off.saturating_add(1)].abs_diff(expect_br_g) <= 1,
        "br.g={} expected={expect_br_g}",
        fb[br_off.saturating_add(1)]
    );
}

fn run_w18_point_bottom_and_bad_size_checks(
    exec: &mut MaxwellChannelExecutor,
    bus: &mut SparseBus,
    sink: &mut VkMaxwell3dSink,
    rt_va: u32,
    cmd_va: u64,
    dims: (u32, u32, u32),
) {
    let (w, h, pitch) = dims;
    let fb_len = pitch.saturating_mul(h) as usize;
    bus.write_bytes(u64::from(rt_va), &vec![0u8; fb_len]);
    let mut bottom_pb = Vec::new();
    push_one(&mut bottom_pb, maxwell3d_reg::POINT_SPRITE, 0);
    push_one(&mut bottom_pb, maxwell3d_reg::POINT_SIZE, 8.0_f32.to_bits());
    push_one(&mut bottom_pb, maxwell3d_reg::DRAW_BEGIN, 0);
    push_one(&mut bottom_pb, maxwell3d_reg::VERTEX_BUFFER_FIRST, 0);
    push_one(&mut bottom_pb, maxwell3d_reg::VERTEX_BUFFER_COUNT, 1);
    push_one(&mut bottom_pb, maxwell3d_reg::DRAW_END, 0);
    let bottom_va = cmd_va.saturating_add(0x3000);
    bus.write_words(bottom_va, &bottom_pb);
    exec.submit_gpfifo_with_3d_sink(
        WorkSeq::new(4),
        &[make_gpfifo_entry(bottom_va, bottom_pb.len())],
        bus,
        sink,
    )
    .unwrap();
    let fb_bottom = bus.read_bytes(u64::from(rt_va), fb_len);
    assert_w18_point_coord_corners(&fb_bottom, w, 239, 16);

    let mut bad_pb = Vec::new();
    push_one(&mut bad_pb, maxwell3d_reg::POINT_SIZE, 0.0_f32.to_bits());
    push_one(&mut bad_pb, maxwell3d_reg::DRAW_BEGIN, 0);
    push_one(&mut bad_pb, maxwell3d_reg::VERTEX_BUFFER_FIRST, 0);
    push_one(&mut bad_pb, maxwell3d_reg::VERTEX_BUFFER_COUNT, 1);
    push_one(&mut bad_pb, maxwell3d_reg::DRAW_END, 0);
    let bad_va = cmd_va.saturating_add(0x4000);
    bus.write_words(bad_va, &bad_pb);
    assert!(
        exec.submit_gpfifo_with_3d_sink(
            WorkSeq::new(5),
            &[make_gpfifo_entry(bad_va, bad_pb.len())],
            bus,
            sink,
        )
        .is_ok()
    );
}

#[test]
fn rtx_w18_fixed_point_size_3_4_8_and_point_coord() {
    let mut bus = SparseBus::default();
    let (prog_va, vb_va, rt_va, cmd_va) = (
        0x0010_0000u32,
        0x0020_0000u32,
        0x0030_0000u32,
        0x0050_0000u64,
    );
    let (w, h) = (16u32, 16u32);
    let pitch = w * 4;
    bus.map_zero(u64::from(rt_va), (pitch * h) as usize);

    let vs = build_shader_stream(
        MaxwellHeader::synthetic_vertex(&[(0, 0xF)], 0xF, &[]),
        &[enc_ald(0, 0x80, 3), enc_ast(0, 0x70, 3), enc_exit()],
    );
    let fs_hdr = MaxwellHeader::synthetic_fragment(&[], 0x0000_000F, false);
    let ipa_s = (0xE000u64 << 48) | (0xB8u64 << 30) | PRED_PT | (255u64 << 8);
    let ipa_t = (0xE000u64 << 48) | (0xB9u64 << 30) | PRED_PT | (255u64 << 8) | 1;
    let fs = build_shader_stream(
        fs_hdr,
        &[
            ipa_s,
            ipa_t,
            enc_mov32i(2, 0.0_f32.to_bits()),
            enc_mov32i(3, 1.0_f32.to_bits()),
            enc_exit(),
        ],
    );
    bus.write_bytes(u64::from(prog_va), &vs);
    bus.write_bytes(u64::from(prog_va) + 0x1000, &fs);

    let vb: Vec<u8> = [0.0f32, 0.0, 0.0, 1.0]
        .iter()
        .flat_map(|f| f.to_le_bytes())
        .collect();
    bus.write_bytes(u64::from(vb_va), &vb);

    let mut exec = MaxwellChannelExecutor::new(
        ChannelHandle::from_raw_parts(1, 15).unwrap(),
        GpuExecLimits::default(),
    )
    .unwrap();
    let mut sink = VkMaxwell3dSink::new(VkMaxwell3dSinkConfig {
        validation: true,
        ..VkMaxwell3dSinkConfig::default()
    });

    for (seq, (pt_size, expected_count)) in [(3.0f32, 9usize), (4.0, 16), (8.0, 64)]
        .into_iter()
        .enumerate()
    {
        let mut pb = Vec::new();
        push_one(&mut pb, 0x0000, 0xB197);
        push_one(&mut pb, maxwell3d_reg::COLOR_MASK_BASE, 0x1111);
        push_one(&mut pb, maxwell3d_reg::RT_CONTROL, 1);
        push_inc(
            &mut pb,
            maxwell3d_reg::RT_BASE,
            &[0, rt_va, pitch, h, 0xD5, 1 << 12, 1, 0, 0],
        );
        push_inc(&mut pb, maxwell3d_reg::CLEAR_COLOR_BASE, &[0, 0, 0, 0]);
        push_one(&mut pb, maxwell3d_reg::CLEAR_SURFACE, 0x3C);
        push_inc(
            &mut pb,
            maxwell3d_reg::VIEWPORT_TRANSFORM_BASE,
            &[
                8.0_f32.to_bits(),
                8.0_f32.to_bits(),
                0.5_f32.to_bits(),
                8.0_f32.to_bits(),
                8.0_f32.to_bits(),
                0.5_f32.to_bits(),
            ],
        );
        push_inc(
            &mut pb,
            maxwell3d_reg::VIEWPORT_BASE,
            &[w << 16, h << 16, 0.0_f32.to_bits(), 1.0_f32.to_bits()],
        );
        push_inc(&mut pb, maxwell3d_reg::SCISSOR_BASE, &[1, w << 16, h << 16]);
        push_inc(&mut pb, maxwell3d_reg::PROGRAM_REGION_BASE, &[0, prog_va]);
        push_inc(&mut pb, maxwell3d_reg::PIPELINES_BASE + 0x10, &[1, 0]);
        push_inc(&mut pb, maxwell3d_reg::PIPELINES_BASE + 0x50, &[1, 0x1000]);
        push_inc(
            &mut pb,
            maxwell3d_reg::VERTEX_STREAMS_BASE,
            &[(1 << 12) | 16, 0, vb_va],
        );
        push_inc(
            &mut pb,
            maxwell3d_reg::VERTEX_STREAM_LIMITS_BASE,
            &[0, vb_va + 15],
        );
        push_one(
            &mut pb,
            maxwell3d_reg::VERTEX_ATTRIB_FORMAT_BASE,
            (7 << 27) | (0x01 << 21),
        );
        push_one(&mut pb, maxwell3d_reg::POINT_SIZE_ATTRIBUTE, 0x1B1);
        push_one(&mut pb, maxwell3d_reg::POINT_SPRITE, 1 << 2);
        push_one(&mut pb, maxwell3d_reg::POINT_SIZE, pt_size.to_bits());
        push_one(&mut pb, maxwell3d_reg::DRAW_BEGIN, 0);
        push_one(&mut pb, maxwell3d_reg::VERTEX_BUFFER_FIRST, 0);
        push_one(&mut pb, maxwell3d_reg::VERTEX_BUFFER_COUNT, 1);
        push_one(&mut pb, maxwell3d_reg::DRAW_END, 0);

        let pb_va = cmd_va + (seq as u64) * 0x1000;
        bus.write_words(pb_va, &pb);
        exec.submit_gpfifo_with_3d_sink(
            WorkSeq::new((seq as u64) + 1),
            &[make_gpfifo_entry(pb_va, pb.len())],
            &mut bus,
            &mut sink,
        )
        .unwrap();

        let fb = bus.read_bytes(u64::from(rt_va), (pitch * h) as usize);
        let drawn = fb
            .as_chunks::<4>()
            .0
            .iter()
            .filter(|px| px[3] == 255)
            .count();
        assert_eq!(drawn, expected_count, "point size {pt_size}");
        if expected_count == 64 {
            assert_w18_point_coord_corners(&fb, w, 16, 239);
        }
    }

    run_w18_point_bottom_and_bad_size_checks(
        &mut exec,
        &mut bus,
        &mut sink,
        rt_va,
        cmd_va,
        (w, h, pitch),
    );

    let report = sink.finish().unwrap();
    assert_eq!(report.error_count, 0);
    assert_eq!(report.warning_count, 0);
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

fn build_w18_depth_bounds_setup_pb(
    prog_va: u32,
    vb_va: u32,
    rt_va: u32,
    z_va: u32,
    w: u32,
    h: u32,
) -> Vec<u32> {
    let mut pb = Vec::new();
    push_one(&mut pb, 0x0000, 0xB197);
    push_one(&mut pb, maxwell3d_reg::COLOR_MASK_BASE, 0x1111);
    push_one(&mut pb, maxwell3d_reg::RT_CONTROL, 1);
    push_inc(
        &mut pb,
        maxwell3d_reg::RT_BASE,
        &[0, rt_va, w.saturating_mul(4), h, 0xD5, 1 << 12, 1, 0, 0],
    );
    push_inc(
        &mut pb,
        maxwell3d_reg::ZETA_BASE,
        &[0, z_va, 0x0A, 1 << 12, 0],
    );
    push_inc(&mut pb, maxwell3d_reg::ZETA_SIZE_BASE, &[w, h, 1]);
    push_one(&mut pb, maxwell3d_reg::ZETA_ENABLE, 1);
    push_inc(
        &mut pb,
        maxwell3d_reg::CLEAR_COLOR_BASE,
        &[0, 0, 1.0_f32.to_bits(), 1.0_f32.to_bits()],
    );
    push_one(&mut pb, maxwell3d_reg::CLEAR_DEPTH, 0.5_f32.to_bits());
    push_one(&mut pb, maxwell3d_reg::CLEAR_SURFACE, 0x3D);
    push_inc(
        &mut pb,
        maxwell3d_reg::VIEWPORT_TRANSFORM_BASE,
        &[
            2.0_f32.to_bits(),
            2.0_f32.to_bits(),
            0.5_f32.to_bits(),
            2.0_f32.to_bits(),
            2.0_f32.to_bits(),
            0.5_f32.to_bits(),
        ],
    );
    push_inc(
        &mut pb,
        maxwell3d_reg::VIEWPORT_BASE,
        &[w << 16, h << 16, 0.0_f32.to_bits(), 1.0_f32.to_bits()],
    );
    push_inc(&mut pb, maxwell3d_reg::SCISSOR_BASE, &[1, w << 16, h << 16]);
    push_inc(&mut pb, maxwell3d_reg::PROGRAM_REGION_BASE, &[0, prog_va]);
    push_inc(&mut pb, maxwell3d_reg::PIPELINES_BASE + 0x10, &[1, 0]);
    push_inc(&mut pb, maxwell3d_reg::PIPELINES_BASE + 0x50, &[1, 0x1000]);
    push_inc(
        &mut pb,
        maxwell3d_reg::VERTEX_STREAMS_BASE,
        &[(1 << 12) | 16, 0, vb_va],
    );
    push_inc(
        &mut pb,
        maxwell3d_reg::VERTEX_STREAM_LIMITS_BASE,
        &[0, vb_va.saturating_add(47)],
    );
    push_one(
        &mut pb,
        maxwell3d_reg::VERTEX_ATTRIB_FORMAT_BASE,
        (7 << 27) | (0x01 << 21),
    );
    push_one(&mut pb, maxwell3d_reg::DEPTH_BOUNDS_ENABLE, 1);
    push_inc(
        &mut pb,
        maxwell3d_reg::DEPTH_BOUNDS_BASE,
        &[0.625_f32.to_bits(), 0.875_f32.to_bits()],
    );
    push_one(&mut pb, maxwell3d_reg::DRAW_BEGIN, 4);
    push_one(&mut pb, maxwell3d_reg::VERTEX_BUFFER_FIRST, 0);
    push_one(&mut pb, maxwell3d_reg::VERTEX_BUFFER_COUNT, 3);
    push_one(&mut pb, maxwell3d_reg::DRAW_END, 0);
    pb
}

#[test]
fn rtx_w18_rasterize_discard_and_depth_bounds() {
    let mut bus = SparseBus::default();
    let (prog_va, vb_va, rt_va, z_va, cmd_va) = (
        0x0010_0000u32,
        0x0020_0000u32,
        0x0030_0000u32,
        0x0040_0000u32,
        0x0050_0000u64,
    );
    let (w, h) = (4u32, 4u32);
    let pitch = w * 4;
    bus.map_zero(u64::from(rt_va), (pitch * h) as usize);
    bus.map_zero(u64::from(z_va), (pitch * h) as usize);

    let vs = build_shader_stream(
        MaxwellHeader::synthetic_vertex(&[(0, 0xF)], 0xF, &[]),
        &[enc_ald(0, 0x80, 3), enc_ast(0, 0x70, 3), enc_exit()],
    );
    let fs = build_shader_stream(
        MaxwellHeader::synthetic_fragment(&[], 0xF, false),
        &[
            enc_mov32i(0, 1.0_f32.to_bits()),
            enc_mov32i(1, 0.0_f32.to_bits()),
            enc_mov32i(2, 0.0_f32.to_bits()),
            enc_mov32i(3, 1.0_f32.to_bits()),
            enc_exit(),
        ],
    );
    bus.write_bytes(u64::from(prog_va), &vs);
    bus.write_bytes(u64::from(prog_va) + 0x1000, &fs);
    // Fullscreen triangle at z = 0.25.
    let verts: Vec<u8> = [
        -1.0f32, -1.0, 0.25, 1.0, //
        3.0, -1.0, 0.25, 1.0, //
        -1.0, 3.0, 0.25, 1.0, //
    ]
    .iter()
    .flat_map(|v| v.to_le_bytes())
    .collect();
    bus.write_bytes(u64::from(vb_va), &verts);

    let mut exec = MaxwellChannelExecutor::new(
        ChannelHandle::from_raw_parts(1, 16).unwrap(),
        GpuExecLimits::default(),
    )
    .unwrap();
    let mut sink = VkMaxwell3dSink::new(VkMaxwell3dSinkConfig {
        validation: true,
        ..VkMaxwell3dSinkConfig::default()
    });

    // Hosts without `depthBounds` must refuse every draw that enables it, never ignore it.
    let host_bounds = {
        let ctx = crate::VkHeadlessContext::new(&crate::VkHeadlessConfig {
            require_validation: true,
            extra_instance_extensions: Vec::new(),
            extra_device_extensions: Vec::new(),
            device_name_filter: None,
        })
        .unwrap();
        ctx.depth_bounds_enabled()
    };
    let check_bounds_draw = |res: Result<_, GpuExecError>| match res {
        Ok(_) => assert!(host_bounds, "depth bounds ignored by a host without them"),
        Err(e) => {
            assert!(!host_bounds, "{e:?}");
            assert_eq!(
                e,
                GpuExecError::UnsupportedOp {
                    op: "maxwell3d_vk_unsupported"
                }
            );
        }
    };

    let setup = build_w18_depth_bounds_setup_pb(prog_va, vb_va, rt_va, z_va, w, h);
    let mut submit = |seq: u64, pb: &[u32], bus: &mut SparseBus| {
        let va = cmd_va.saturating_add(seq.saturating_mul(0x1000));
        bus.write_words(va, pb);
        exec.submit_gpfifo_with_3d_sink(
            WorkSeq::new(seq),
            &[make_gpfifo_entry(va, pb.len())],
            bus,
            &mut sink,
        )
    };
    check_bounds_draw(submit(1, &setup, &mut bus));
    assert_eq!(bus.read_bytes(u64::from(rt_va), 4), [0, 0, 255, 255]);

    // 2) RASTERIZE_ENABLE = 0 with bounds off writes nothing -> blue clear preserved.
    let mut pb2 = Vec::new();
    push_one(&mut pb2, maxwell3d_reg::DEPTH_BOUNDS_ENABLE, 0);
    push_one(&mut pb2, maxwell3d_reg::RASTERIZE_ENABLE, 0);
    push_one(&mut pb2, maxwell3d_reg::DRAW_BEGIN, 4);
    push_one(&mut pb2, maxwell3d_reg::VERTEX_BUFFER_COUNT, 3);
    push_one(&mut pb2, maxwell3d_reg::DRAW_END, 0);
    submit(2, &pb2, &mut bus).unwrap();
    assert_eq!(bus.read_bytes(u64::from(rt_va), 4), [0, 0, 255, 255]);

    // 3) RASTERIZE_ENABLE = 1 + depth bounds [0.375, 0.625] accepts buffer depth 0.5 -> red.
    let mut pb3 = Vec::new();
    push_one(&mut pb3, maxwell3d_reg::RASTERIZE_ENABLE, 1);
    push_one(&mut pb3, maxwell3d_reg::DEPTH_BOUNDS_ENABLE, 1);
    push_inc(
        &mut pb3,
        maxwell3d_reg::DEPTH_BOUNDS_BASE,
        &[0.375_f32.to_bits(), 0.625_f32.to_bits()],
    );
    push_one(&mut pb3, maxwell3d_reg::DRAW_BEGIN, 4);
    push_one(&mut pb3, maxwell3d_reg::VERTEX_BUFFER_COUNT, 3);
    push_one(&mut pb3, maxwell3d_reg::DRAW_END, 0);
    check_bounds_draw(submit(3, &pb3, &mut bus));
    let accepted = if host_bounds {
        [255, 0, 0, 255]
    } else {
        [0, 0, 255, 255]
    };
    assert_eq!(bus.read_bytes(u64::from(rt_va), 4), accepted);

    // 4) Out-of-range depth bounds are clamped like the hardware does.
    let mut pb4 = Vec::new();
    push_inc(
        &mut pb4,
        maxwell3d_reg::DEPTH_BOUNDS_BASE,
        &[(-0.5_f32).to_bits(), 0.5_f32.to_bits()],
    );
    push_one(&mut pb4, maxwell3d_reg::DRAW_BEGIN, 4);
    push_one(&mut pb4, maxwell3d_reg::VERTEX_BUFFER_COUNT, 3);
    push_one(&mut pb4, maxwell3d_reg::DRAW_END, 0);
    check_bounds_draw(submit(4, &pb4, &mut bus));

    let report = sink.finish().unwrap();
    assert_eq!(report.error_count, 0);
    assert_eq!(report.warning_count, 0);
}

fn run_emulated_d24_sink_sample(
    exec: &mut MaxwellChannelExecutor,
    sink: &mut VkMaxwell3dSink,
    bus: &mut SparseBus,
    seq: &mut u64,
    z_fmt: u32,
    depth_val: f32,
) {
    let (rt_va, zeta_va, prog_va, vb_va) = (0x0010_0000u64, 0x0020_0000, 0x0030_0000, 0x0040_0000);
    let verts: Vec<u8> = [
        -1.0_f32, -1.0, depth_val, 1.0, //
        3.0, -1.0, depth_val, 1.0, //
        -1.0, 3.0, depth_val, 1.0, //
    ]
    .iter()
    .flat_map(|v| v.to_le_bytes())
    .collect();
    bus.write_bytes(vb_va, &verts);

    // Clear RT0 black + ZETA to depth_val (via CPU f32_to_z24) + draw EQUAL (must pass 16/16).
    let mut pb = Vec::new();
    push_one(&mut pb, 0x0000, 0xB197);
    push_bind_rt0(&mut pb, rt_va, 4 * 4, 4, 0xD5, 1 << 12);
    push_inc(
        &mut pb,
        maxwell3d_reg::ZETA_BASE,
        &[0, u32::try_from(zeta_va).unwrap(), z_fmt, 1 << 12],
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
    for off in 0u16..3 {
        push_one(
            &mut pb,
            maxwell3d_reg::CLEAR_COLOR_BASE.saturating_add(off),
            0.0_f32.to_bits(),
        );
    }
    push_one(
        &mut pb,
        maxwell3d_reg::CLEAR_COLOR_BASE.saturating_add(3),
        1.0_f32.to_bits(),
    );
    push_one(&mut pb, maxwell3d_reg::CLEAR_DEPTH, depth_val.to_bits());
    push_one(&mut pb, maxwell3d_reg::CLEAR_SURFACE, 0x3D);
    push_one(&mut pb, maxwell3d_reg::DEPTH_TEST_ENABLE, 1);
    push_one(&mut pb, maxwell3d_reg::DEPTH_WRITE_ENABLE, 0);
    push_one(&mut pb, maxwell3d_reg::DEPTH_TEST_FUNC, 0x202); // Equal
    push_one(&mut pb, maxwell3d_reg::DRAW_BEGIN, 4);
    push_one(&mut pb, maxwell3d_reg::VERTEX_BUFFER_FIRST, 0);
    push_one(&mut pb, maxwell3d_reg::VERTEX_BUFFER_COUNT, 3);
    push_one(&mut pb, maxwell3d_reg::DRAW_END, 0);
    let pb_va = 0x0050_0000u64.saturating_add(seq.saturating_mul(0x1000));
    bus.write_words(pb_va, &pb);
    exec.submit_gpfifo_with_3d_sink(
        WorkSeq::new(*seq),
        &[make_gpfifo_entry(pb_va, pb.len())],
        bus,
        sink,
    )
    .unwrap();
    *seq = seq.saturating_add(1);

    let eq_red = bus
        .read_bytes(rt_va, 4 * 4 * 4)
        .as_chunks::<4>()
        .0
        .iter()
        .filter(|px| **px == [255, 0, 0, 255])
        .count();
    assert_eq!(
        eq_red, 16,
        "EQUAL failed z_fmt=0x{z_fmt:x} depth={depth_val}"
    );

    // Color-only clear + LESS must reject all 16 pixels.
    let mut pb_lt = Vec::new();
    push_one(&mut pb_lt, maxwell3d_reg::CLEAR_SURFACE, 0x3C);
    push_one(&mut pb_lt, maxwell3d_reg::DEPTH_TEST_FUNC, 0x201); // Less
    push_one(&mut pb_lt, maxwell3d_reg::DRAW_BEGIN, 4);
    push_one(&mut pb_lt, maxwell3d_reg::VERTEX_BUFFER_FIRST, 0);
    push_one(&mut pb_lt, maxwell3d_reg::VERTEX_BUFFER_COUNT, 3);
    push_one(&mut pb_lt, maxwell3d_reg::DRAW_END, 0);
    let pb_lt_va = 0x0050_0000u64.saturating_add(seq.saturating_mul(0x1000));
    bus.write_words(pb_lt_va, &pb_lt);
    exec.submit_gpfifo_with_3d_sink(
        WorkSeq::new(*seq),
        &[make_gpfifo_entry(pb_lt_va, pb_lt.len())],
        bus,
        sink,
    )
    .unwrap();
    *seq = seq.saturating_add(1);

    let lt_red = bus
        .read_bytes(rt_va, 4 * 4 * 4)
        .as_chunks::<4>()
        .0
        .iter()
        .filter(|px| **px == [255, 0, 0, 255])
        .count();
    assert_eq!(lt_red, 0, "LESS failed z_fmt=0x{z_fmt:x} depth={depth_val}");
}

#[test]
fn rtx_d14_1_sink_emulated_d24_non_pow2_depths_and_observability() {
    let mut bus = SparseBus::default();
    let mut exec = MaxwellChannelExecutor::new(
        ChannelHandle::from_raw_parts(1, 31).unwrap(),
        GpuExecLimits::default(),
    )
    .unwrap();
    let mut sink = VkMaxwell3dSink::new_with_d24_unorm_s8(
        VkMaxwell3dSinkConfig {
            policies: PolicySet::resolve(&[], None).effective,
            validation: true,
            device_name_filter: None,
            ..VkMaxwell3dSinkConfig::default()
        },
        false,
    );
    assert!(!sink.is_d24_emulated_via_d32());
    assert_eq!(sink.d24_emulated_via_d32_count(), 0);
    assert_eq!(sink.depth_fallback_logs(), Vec::<String>::new());

    let (rt_va, zeta_va, prog_va) = (0x0010_0000u64, 0x0020_0000u64, 0x0030_0000u64);
    bus.map_zero(rt_va, 4 * 4 * 4);
    bus.map_zero(zeta_va, 4 * 4 * 4);

    let vs = build_shader_stream(
        MaxwellHeader::synthetic_vertex(&[(0, 0xF)], 0xF, &[]),
        &[enc_ald(0, 0x80, 3), enc_ast(0, 0x70, 3), enc_exit()],
    );
    let fs_red = build_shader_stream(
        MaxwellHeader::synthetic_fragment(&[], 0xF, false),
        &[
            enc_mov32i(0, 1.0_f32.to_bits()),
            enc_mov32i(1, 0.0_f32.to_bits()),
            enc_mov32i(2, 0.0_f32.to_bits()),
            enc_mov32i(3, 1.0_f32.to_bits()),
            enc_exit(),
        ],
    );
    bus.write_bytes(prog_va, &vs);
    bus.write_bytes(prog_va + 0x400, &fs_red);

    let mut seq = 1u64;
    for (z_fmt, depth_val) in [
        (0x14u32, 0.3_f32),
        (0x14u32, 1.0_f32 / 3.0_f32),
        (0x16u32, 1.0_f32),
        (0x16u32, 0.5_f32),
    ] {
        run_emulated_d24_sink_sample(&mut exec, &mut sink, &mut bus, &mut seq, z_fmt, depth_val);
    }

    // First draw opened session directly in emulated D24 -> count == 1, deduped log == 1.
    assert!(sink.is_d24_emulated_via_d32());
    assert_eq!(sink.d24_emulated_via_d32_count(), 1);
    assert_eq!(
        sink.depth_fallback_logs(),
        vec![String::from(
            crate::maxwell_3d::DEPTH_FALLBACK_D24_VIA_D32_LOG
        )]
    );
    assert!(format!("{sink:?}").contains("d24_emulated_via_d32: true"));

    // Switching to Z32_FLOAT (0x0A) flips is_d24_emulated_via_d32 to false while keeping logs/count.
    let mut pb_z32 = Vec::new();
    push_inc(
        &mut pb_z32,
        maxwell3d_reg::ZETA_BASE,
        &[0, u32::try_from(zeta_va).unwrap(), 0x0A, 1 << 12],
    );
    push_one(&mut pb_z32, maxwell3d_reg::CLEAR_SURFACE, 0x3D);
    push_one(&mut pb_z32, maxwell3d_reg::DEPTH_TEST_FUNC, 0x207); // Always
    push_one(&mut pb_z32, maxwell3d_reg::DRAW_BEGIN, 4);
    push_one(&mut pb_z32, maxwell3d_reg::VERTEX_BUFFER_FIRST, 0);
    push_one(&mut pb_z32, maxwell3d_reg::VERTEX_BUFFER_COUNT, 3);
    push_one(&mut pb_z32, maxwell3d_reg::DRAW_END, 0);
    let pb_z32_va = 0x0050_0000 + seq * 0x1000;
    bus.write_words(pb_z32_va, &pb_z32);
    exec.submit_gpfifo_with_3d_sink(
        WorkSeq::new(seq),
        &[make_gpfifo_entry(pb_z32_va, pb_z32.len())],
        &mut bus,
        &mut sink,
    )
    .unwrap();
    assert!(!sink.is_d24_emulated_via_d32());
    assert_eq!(sink.d24_emulated_via_d32_count(), 1);
    assert_eq!(sink.depth_fallback_logs().len(), 1);

    let report = sink.finish().unwrap();
    assert_eq!(report.error_count, 0);
    assert_eq!(report.warning_count, 0);
}

#[test]
fn rtx_w19_alpha_test_all_eight_compare_ops() {
    let mut bus = SparseBus::default();
    let (prog_va, vb_va, rt_va, cmd_va) = (
        0x0010_0000u32,
        0x0020_0000u32,
        0x0030_0000u32,
        0x0050_0000u64,
    );
    let (w, h) = (4u32, 4u32);
    bus.map_zero(u64::from(rt_va), (w * h * 4) as usize);

    let vs = build_shader_stream(
        MaxwellHeader::synthetic_vertex(&[(0, 0xF)], 0xF, &[]),
        &[enc_ald(0, 0x80, 3), enc_ast(0, 0x70, 3), enc_exit()],
    );
    // FS outputs red with alpha = 0.5.
    let fs = build_shader_stream(
        MaxwellHeader::synthetic_fragment(&[], 0xF, false),
        &[
            enc_mov32i(0, 1.0_f32.to_bits()),
            enc_mov32i(1, 0.0_f32.to_bits()),
            enc_mov32i(2, 0.0_f32.to_bits()),
            enc_mov32i(3, 0.5_f32.to_bits()),
            enc_exit(),
        ],
    );
    bus.write_bytes(u64::from(prog_va), &vs);
    bus.write_bytes(u64::from(prog_va) + 0x1000, &fs);
    let verts: Vec<u8> = [
        -1.0f32, -1.0, 0.0, 1.0, //
        3.0, -1.0, 0.0, 1.0, //
        -1.0, 3.0, 0.0, 1.0, //
    ]
    .iter()
    .flat_map(|v| v.to_le_bytes())
    .collect();
    bus.write_bytes(u64::from(vb_va), &verts);

    let mut exec = MaxwellChannelExecutor::new(
        ChannelHandle::from_raw_parts(1, 17).unwrap(),
        GpuExecLimits::default(),
    )
    .unwrap();
    let mut sink = VkMaxwell3dSink::new(VkMaxwell3dSinkConfig {
        validation: true,
        ..VkMaxwell3dSinkConfig::default()
    });

    // Against fragment alpha = 0.5 with ref = 0.5:
    // Never(0x200)=false, Less(0x201)=false, Equal(0x202)=true, LessOrEqual(0x203)=true,
    // Greater(0x204)=false, NotEqual(0x205)=false, GreaterOrEqual(0x206)=true, Always(0x207)=true.
    // Also verify Less(0x201) vs 0.75=true and Greater(0x204) vs 0.25=true and NotEqual(0x205) vs 0.25=true.
    let cases: &[(u32, f32, bool)] = &[
        (0x200, 0.5, false),
        (0x201, 0.5, false),
        (0x201, 0.75, true),
        (0x202, 0.5, true),
        (0x203, 0.5, true),
        (0x204, 0.5, false),
        (0x204, 0.25, true),
        (0x205, 0.5, false),
        (0x205, 0.25, true),
        (0x206, 0.5, true),
        (0x207, 0.5, true),
    ];
    for (idx, &(func, ref_val, expect_pass)) in cases.iter().enumerate() {
        let mut pb = Vec::new();
        if idx == 0 {
            push_one(&mut pb, 0x0000, 0xB197);
            push_one(&mut pb, maxwell3d_reg::COLOR_MASK_BASE, 0x1111);
            push_one(&mut pb, maxwell3d_reg::RT_CONTROL, 1);
            push_inc(
                &mut pb,
                maxwell3d_reg::RT_BASE,
                &[0, rt_va, w * 4, h, 0xD5, 1 << 12, 1, 0, 0],
            );
            push_inc(
                &mut pb,
                maxwell3d_reg::VIEWPORT_TRANSFORM_BASE,
                &[
                    2.0_f32.to_bits(),
                    2.0_f32.to_bits(),
                    0.5_f32.to_bits(),
                    2.0_f32.to_bits(),
                    2.0_f32.to_bits(),
                    0.5_f32.to_bits(),
                ],
            );
            push_inc(
                &mut pb,
                maxwell3d_reg::VIEWPORT_BASE,
                &[w << 16, h << 16, 0.0_f32.to_bits(), 1.0_f32.to_bits()],
            );
            push_inc(&mut pb, maxwell3d_reg::SCISSOR_BASE, &[1, w << 16, h << 16]);
            push_inc(&mut pb, maxwell3d_reg::PROGRAM_REGION_BASE, &[0, prog_va]);
            push_inc(&mut pb, maxwell3d_reg::PIPELINES_BASE + 0x10, &[1, 0]);
            push_inc(&mut pb, maxwell3d_reg::PIPELINES_BASE + 0x50, &[1, 0x1000]);
            push_inc(
                &mut pb,
                maxwell3d_reg::VERTEX_STREAMS_BASE,
                &[(1 << 12) | 16, 0, vb_va],
            );
            push_inc(
                &mut pb,
                maxwell3d_reg::VERTEX_STREAM_LIMITS_BASE,
                &[0, vb_va + 47],
            );
            push_one(
                &mut pb,
                maxwell3d_reg::VERTEX_ATTRIB_FORMAT_BASE,
                (7 << 27) | (0x01 << 21),
            );
        }
        push_inc(
            &mut pb,
            maxwell3d_reg::CLEAR_COLOR_BASE,
            &[0, 0, 1.0_f32.to_bits(), 1.0_f32.to_bits()],
        );
        push_one(&mut pb, maxwell3d_reg::CLEAR_SURFACE, 0x3C);
        push_one(&mut pb, maxwell3d_reg::ALPHA_TEST_ENABLED, 1);
        push_one(&mut pb, maxwell3d_reg::ALPHA_TEST_FUNC, func);
        push_one(&mut pb, maxwell3d_reg::ALPHA_TEST_REF, ref_val.to_bits());
        push_one(&mut pb, maxwell3d_reg::DRAW_BEGIN, 4);
        push_one(&mut pb, maxwell3d_reg::VERTEX_BUFFER_FIRST, 0);
        push_one(&mut pb, maxwell3d_reg::VERTEX_BUFFER_COUNT, 3);
        push_one(&mut pb, maxwell3d_reg::DRAW_END, 0);
        let va = cmd_va + (idx as u64) * 0x1000;
        bus.write_words(va, &pb);
        exec.submit_gpfifo_with_3d_sink(
            WorkSeq::new((idx as u64) + 1),
            &[make_gpfifo_entry(va, pb.len())],
            &mut bus,
            &mut sink,
        )
        .unwrap();
        let px = bus.read_bytes(u64::from(rt_va), 4);
        if expect_pass {
            assert_eq!(px[0], 255, "func={func:#x} ref={ref_val}");
            assert_eq!(px[2], 0, "func={func:#x} ref={ref_val}");
        } else {
            assert_eq!(px, [0, 0, 255, 255], "func={func:#x} ref={ref_val}");
        }
    }
    let report = sink.finish().unwrap();
    assert_eq!(report.error_count, 0);
    assert_eq!(report.warning_count, 0);
}

#[test]
fn rtx_w19_viewport_swizzle_and_depth_mode() {
    let mut bus = SparseBus::default();
    let (prog_va, vb_va, rt_va, cmd_va) = (
        0x0010_0000u32,
        0x0020_0000u32,
        0x0030_0000u32,
        0x0050_0000u64,
    );
    let (w, h) = (8u32, 8u32);
    bus.map_zero(u64::from(rt_va), (w * h * 4) as usize);

    let vs = build_shader_stream(
        MaxwellHeader::synthetic_vertex(&[(0, 0xF)], 0xF, &[]),
        &[enc_ald(0, 0x80, 3), enc_ast(0, 0x70, 3), enc_exit()],
    );
    let fs = build_shader_stream(
        MaxwellHeader::synthetic_fragment(&[], 0xF, false),
        &[
            enc_mov32i(0, 1.0_f32.to_bits()),
            enc_mov32i(1, 0.0_f32.to_bits()),
            enc_mov32i(2, 0.0_f32.to_bits()),
            enc_mov32i(3, 1.0_f32.to_bits()),
            enc_exit(),
        ],
    );
    bus.write_bytes(u64::from(prog_va), &vs);
    bus.write_bytes(u64::from(prog_va) + 0x1000, &fs);
    // Triangle in top-right quadrant: x in [0, 1], y in [-1, 0] (top half in Vulkan Y-down).
    let verts: Vec<u8> = [
        0.0f32, -1.0, -0.5, 1.0, //
        1.0, -1.0, -0.5, 1.0, //
        1.0, 0.0, -0.5, 1.0, //
    ]
    .iter()
    .flat_map(|v| v.to_le_bytes())
    .collect();
    bus.write_bytes(u64::from(vb_va), &verts);

    let mut exec = MaxwellChannelExecutor::new(
        ChannelHandle::from_raw_parts(1, 18).unwrap(),
        GpuExecLimits::default(),
    )
    .unwrap();
    let mut sink = VkMaxwell3dSink::new(VkMaxwell3dSinkConfig {
        validation: true,
        ..VkMaxwell3dSinkConfig::default()
    });

    let mut pb = Vec::new();
    push_one(&mut pb, 0x0000, 0xB197);
    push_one(&mut pb, maxwell3d_reg::COLOR_MASK_BASE, 0x1111);
    push_one(&mut pb, maxwell3d_reg::RT_CONTROL, 1);
    push_inc(
        &mut pb,
        maxwell3d_reg::RT_BASE,
        &[0, rt_va, w * 4, h, 0xD5, 1 << 12, 1, 0, 0],
    );
    push_inc(
        &mut pb,
        maxwell3d_reg::CLEAR_COLOR_BASE,
        &[0, 0, 1.0_f32.to_bits(), 1.0_f32.to_bits()],
    );
    push_one(&mut pb, maxwell3d_reg::CLEAR_SURFACE, 0x3C);
    push_inc(
        &mut pb,
        maxwell3d_reg::VIEWPORT_TRANSFORM_BASE,
        &[
            4.0_f32.to_bits(),
            4.0_f32.to_bits(),
            0.5_f32.to_bits(),
            4.0_f32.to_bits(),
            4.0_f32.to_bits(),
            0.5_f32.to_bits(),
            0x6430, // NegativeY swizzle: moves top-right (y<0) -> bottom-right (y>0)
        ],
    );
    push_inc(
        &mut pb,
        maxwell3d_reg::VIEWPORT_BASE,
        &[w << 16, h << 16, 0.0_f32.to_bits(), 1.0_f32.to_bits()],
    );
    push_inc(&mut pb, maxwell3d_reg::SCISSOR_BASE, &[1, w << 16, h << 16]);
    push_inc(&mut pb, maxwell3d_reg::PROGRAM_REGION_BASE, &[0, prog_va]);
    push_inc(&mut pb, maxwell3d_reg::PIPELINES_BASE + 0x10, &[1, 0]);
    push_inc(&mut pb, maxwell3d_reg::PIPELINES_BASE + 0x50, &[1, 0x1000]);
    push_inc(
        &mut pb,
        maxwell3d_reg::VERTEX_STREAMS_BASE,
        &[(1 << 12) | 16, 0, vb_va],
    );
    push_inc(
        &mut pb,
        maxwell3d_reg::VERTEX_STREAM_LIMITS_BASE,
        &[0, vb_va + 47],
    );
    push_one(
        &mut pb,
        maxwell3d_reg::VERTEX_ATTRIB_FORMAT_BASE,
        (7 << 27) | (0x01 << 21),
    );
    // DEPTH_MODE = MinusOneToOne (0) converts z = -0.5 -> +0.25 (inside [0, 1] clip volume).
    push_one(&mut pb, maxwell3d_reg::DEPTH_MODE, 0);
    push_one(&mut pb, maxwell3d_reg::DRAW_BEGIN, 4);
    push_one(&mut pb, maxwell3d_reg::VERTEX_BUFFER_FIRST, 0);
    push_one(&mut pb, maxwell3d_reg::VERTEX_BUFFER_COUNT, 3);
    push_one(&mut pb, maxwell3d_reg::DRAW_END, 0);
    bus.write_words(cmd_va, &pb);
    exec.submit_gpfifo_with_3d_sink(
        WorkSeq::new(1),
        &[make_gpfifo_entry(cmd_va, pb.len())],
        &mut bus,
        &mut sink,
    )
    .unwrap();

    let fb = bus.read_bytes(u64::from(rt_va), (w * h * 4) as usize);
    let tr = ((w + 6) * 4) as usize;
    let br = ((6 * w + 6) * 4) as usize;
    // NegativeY moved top-right to bottom-right!
    assert_eq!(&fb[tr..tr + 4], &[0, 0, 255, 255]);
    assert_eq!(&fb[br..br + 4], &[255, 0, 0, 255]);

    // Pass 2: Swap XY swizzle (0x6402: x=PosY, y=PosX) + VIEWPORT_SCALE_OFFSET_ENABLED=0
    // moves (x in [0,1], y in [-1,0]) -> (x' in [-1,0], y' in [0,1]) = bottom-left!
    let mut pb2 = Vec::new();
    push_one(&mut pb2, maxwell3d_reg::CLEAR_SURFACE, 0x3C);
    push_one(&mut pb2, maxwell3d_reg::VIEWPORT_TRANSFORM_BASE + 6, 0x6402);
    push_one(&mut pb2, maxwell3d_reg::VIEWPORT_SCALE_OFFSET_ENABLED, 0);
    push_one(&mut pb2, maxwell3d_reg::DRAW_BEGIN, 4);
    push_one(&mut pb2, maxwell3d_reg::VERTEX_BUFFER_COUNT, 3);
    push_one(&mut pb2, maxwell3d_reg::DRAW_END, 0);
    bus.write_words(cmd_va + 0x1000, &pb2);
    exec.submit_gpfifo_with_3d_sink(
        WorkSeq::new(2),
        &[make_gpfifo_entry(cmd_va + 0x1000, pb2.len())],
        &mut bus,
        &mut sink,
    )
    .unwrap();
    let fb2 = bus.read_bytes(u64::from(rt_va), (w * h * 4) as usize);
    let bl = ((6 * w + 1) * 4) as usize;
    assert_eq!(&fb2[bl..bl + 4], &[255, 0, 0, 255]);
    assert_eq!(&fb2[br..br + 4], &[0, 0, 255, 255]);

    let report = sink.finish().unwrap();
    assert_eq!(report.error_count, 0);
    assert_eq!(report.warning_count, 0);
}

fn build_omap_fs(omap_bits: u32, rgb: [f32; 3], extra_reg: u8, extra_val: u32) -> Vec<u8> {
    let mut hdr = MaxwellHeader::synthetic_fragment(&[], 0xF, false);
    hdr[76..80].copy_from_slice(&omap_bits.to_le_bytes());
    build_shader_stream(
        hdr,
        &[
            enc_mov32i(0, rgb[0].to_bits()),
            enc_mov32i(1, rgb[1].to_bits()),
            enc_mov32i(2, rgb[2].to_bits()),
            enc_mov32i(3, 1.0_f32.to_bits()),
            enc_mov32i(extra_reg, extra_val),
            enc_exit(),
        ],
    )
}

#[test]
fn rtx_w19_frag_depth_and_sample_mask() {
    let (w, h) = (8u32, 8u32);
    let (rt_va, zeta_va, vb_va, prog_va, cmd_va) = (
        0x0010_0000u32,
        0x0012_0000u32,
        0x0014_0000u32,
        0x0018_0000u32,
        0x0020_0000u64,
    );
    let mut bus = SparseBus::default();
    bus.map_zero(u64::from(rt_va), (w * h * 4) as usize);
    bus.map_zero(u64::from(zeta_va), (w * h * 4) as usize);

    let verts: Vec<u8> = [
        -1.0f32, -1.0, 0.2, 1.0, 3.0, -1.0, 0.2, 1.0, -1.0, 3.0, 0.2, 1.0,
    ]
    .iter()
    .flat_map(|f| f.to_le_bytes())
    .collect();
    bus.write_bytes(u64::from(vb_va), &verts);

    let vs = build_shader_stream(
        MaxwellHeader::synthetic_vertex(&[(0, 0xF)], 0xF, &[]),
        &[enc_ald(0, 0x80, 3), enc_ast(0, 0x70, 3), enc_exit()],
    );
    bus.write_bytes(u64::from(prog_va), &vs);
    for &(off, bits, rgb, reg, val) in &[
        (0x1000u32, 0x02u32, [1.0, 0.0, 0.0], 5u8, 0.8_f32.to_bits()),
        (0x2000, 0x02, [0.0, 1.0, 0.0], 5, 0.25_f32.to_bits()),
        (0x3000, 0x01, [1.0, 1.0, 0.0], 4, 0),
        (0x4000, 0x01, [1.0, 1.0, 0.0], 4, 1),
    ] {
        bus.write_bytes(
            u64::from(prog_va + off),
            &build_omap_fs(bits, rgb, reg, val),
        );
    }

    let mut exec = MaxwellChannelExecutor::new(
        ChannelHandle::from_raw_parts(1, 19).unwrap(),
        GpuExecLimits::default(),
    )
    .unwrap();
    let mut sink = VkMaxwell3dSink::new(VkMaxwell3dSinkConfig {
        validation: true,
        ..VkMaxwell3dSinkConfig::default()
    });

    let mut pb = Vec::new();
    push_one(&mut pb, 0x0000, 0xB197);
    push_one(&mut pb, maxwell3d_reg::COLOR_MASK_BASE, 0x1111);
    push_one(&mut pb, maxwell3d_reg::RT_CONTROL, 1);
    push_inc(
        &mut pb,
        maxwell3d_reg::RT_BASE,
        &[0, rt_va, w * 4, h, 0xD5, 1 << 12, 1, 0, 0],
    );
    push_inc(
        &mut pb,
        maxwell3d_reg::ZETA_BASE,
        &[0, zeta_va, 0x0A, 1 << 12, 0],
    );
    push_inc(&mut pb, maxwell3d_reg::ZETA_SIZE_BASE, &[w, h, 1]);
    push_one(&mut pb, maxwell3d_reg::ZETA_ENABLE, 1);
    push_inc(
        &mut pb,
        maxwell3d_reg::CLEAR_COLOR_BASE,
        &[0, 0, 1.0_f32.to_bits(), 1.0_f32.to_bits()],
    );
    push_one(&mut pb, maxwell3d_reg::CLEAR_DEPTH, 0.5_f32.to_bits());
    push_one(&mut pb, maxwell3d_reg::CLEAR_SURFACE, 0x3D);
    push_inc(
        &mut pb,
        maxwell3d_reg::VIEWPORT_TRANSFORM_BASE,
        &[
            4.0_f32.to_bits(),
            4.0_f32.to_bits(),
            0.5_f32.to_bits(),
            4.0_f32.to_bits(),
            4.0_f32.to_bits(),
            0.5_f32.to_bits(),
            0x6420,
        ],
    );
    push_inc(
        &mut pb,
        maxwell3d_reg::VIEWPORT_BASE,
        &[w << 16, h << 16, 0.0_f32.to_bits(), 1.0_f32.to_bits()],
    );
    push_inc(&mut pb, maxwell3d_reg::SCISSOR_BASE, &[1, w << 16, h << 16]);
    push_inc(&mut pb, maxwell3d_reg::PROGRAM_REGION_BASE, &[0, prog_va]);
    push_inc(&mut pb, maxwell3d_reg::PIPELINES_BASE + 0x10, &[1, 0]);
    push_inc(&mut pb, maxwell3d_reg::PIPELINES_BASE + 0x50, &[1, 0x1000]);
    push_inc(
        &mut pb,
        maxwell3d_reg::VERTEX_STREAMS_BASE,
        &[(1 << 12) | 16, 0, vb_va],
    );
    push_inc(
        &mut pb,
        maxwell3d_reg::VERTEX_STREAM_LIMITS_BASE,
        &[0, vb_va + 47],
    );
    push_one(
        &mut pb,
        maxwell3d_reg::VERTEX_ATTRIB_FORMAT_BASE,
        (7 << 27) | (0x01 << 21),
    );
    push_one(&mut pb, maxwell3d_reg::DEPTH_TEST_FUNC, 0x201);
    bus.write_words(cmd_va, &pb);
    exec.submit_gpfifo_with_3d_sink(
        WorkSeq::new(1),
        &[make_gpfifo_entry(cmd_va, pb.len())],
        &mut bus,
        &mut sink,
    )
    .unwrap();

    let cases: &[(u64, u32, bool, [u8; 4])] = &[
        (2, 0x1000, true, [0, 0, 255, 255]),
        (3, 0x2000, true, [0, 255, 0, 255]),
        (4, 0x3000, false, [0, 255, 0, 255]),
        (5, 0x4000, false, [255, 255, 0, 255]),
    ];
    for &(seq, fs_off, depth_on, expected_rgba) in cases {
        let mut pb_n = Vec::new();
        let d = u32::from(depth_on);
        push_one(&mut pb_n, maxwell3d_reg::DEPTH_TEST_ENABLE, d);
        push_one(&mut pb_n, maxwell3d_reg::DEPTH_WRITE_ENABLE, d);
        push_one(&mut pb_n, maxwell3d_reg::PIPELINES_BASE + 0x51, fs_off);
        push_one(&mut pb_n, maxwell3d_reg::DRAW_BEGIN, 4);
        push_one(&mut pb_n, maxwell3d_reg::VERTEX_BUFFER_FIRST, 0);
        push_one(&mut pb_n, maxwell3d_reg::VERTEX_BUFFER_COUNT, 3);
        push_one(&mut pb_n, maxwell3d_reg::DRAW_END, 0);
        let va = cmd_va.saturating_add(seq.saturating_mul(0x1000));
        bus.write_words(va, &pb_n);
        exec.submit_gpfifo_with_3d_sink(
            WorkSeq::new(seq),
            &[make_gpfifo_entry(va, pb_n.len())],
            &mut bus,
            &mut sink,
        )
        .unwrap();
        assert_eq!(bus.read_bytes(u64::from(rt_va), 4), expected_rgba);
        if seq == 3 {
            let zb = bus.read_bytes(u64::from(zeta_va), 4);
            let z = f32::from_le_bytes([zb[0], zb[1], zb[2], zb[3]]);
            assert!((z - 0.25).abs() < 1e-4, "expected FragDepth 0.25, got {z}");
        }
    }

    let report = sink.finish().unwrap();
    assert_eq!(report.error_count, 0);
    assert_eq!(report.warning_count, 0);
}

#[test]
fn w19_polygon_mode_logic_op_depth_bias_and_restart_mappers() {
    use super::state::{map_maxwell_logic_op, resolve_draw_depth_bias, resolve_draw_polygon_mode};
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
    use super::state::resolve_draw_depth_bias;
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
    use super::state::resolve_draw_primitive_restart;
    use crate::maxwell_3d_state::{PolygonMode, PrimitiveRestartMode};
    use viberden_gpu_core::maxwell::{
        Maxwell3dIndexBufferSnapshot, Maxwell3dPrimitiveRestartState,
    };
    // Primitive restart: non-indexed is no-op, U16/U32 strip accepted, bad index/topology rejected.
    let ib16 = Maxwell3dIndexBufferSnapshot {
        range: viberden_gpu_core::pipeline::GpuVAddrRange::new(
            GpuVAddr::new(0x1000),
            ByteLen::new(16),
        )
        .unwrap(),
        gpu_va: GpuVAddr::new(0x1000),
        limit: GpuVAddr::new(0x100F),
        format_bytes: 2,
        first: 0,
        count: 7,
    };
    let ib32 = Maxwell3dIndexBufferSnapshot {
        format_bytes: 4,
        ..ib16
    };
    let rs_u16 = Maxwell3dPrimitiveRestartState {
        enable: true,
        index: 0xFFFF,
    };
    assert_eq!(
        resolve_draw_primitive_restart(Maxwell3dTopology::TriangleStrip, None, rs_u16),
        Ok(PrimitiveRestartMode::Disabled)
    );
    assert_eq!(
        resolve_draw_primitive_restart(Maxwell3dTopology::TriangleStrip, Some(&ib16), rs_u16),
        Ok(PrimitiveRestartMode::Enabled)
    );
    assert_eq!(
        resolve_draw_primitive_restart(
            Maxwell3dTopology::LineStrip,
            Some(&ib32),
            Maxwell3dPrimitiveRestartState {
                enable: true,
                index: u32::MAX
            }
        ),
        Ok(PrimitiveRestartMode::Enabled)
    );
    assert!(matches!(
        resolve_draw_primitive_restart(Maxwell3dTopology::TriangleList, Some(&ib16), rs_u16),
        Err(GpuExecError::UnsupportedOp {
            op: "maxwell3d_primitive_restart_topology"
        })
    ));
    assert!(matches!(
        resolve_draw_primitive_restart(
            Maxwell3dTopology::TriangleStrip,
            Some(&ib16),
            Maxwell3dPrimitiveRestartState {
                enable: true,
                index: 0x1234
            }
        ),
        Err(GpuExecError::UnsupportedOp {
            op: "maxwell3d_primitive_restart_index"
        })
    ));

    // Verify resolve_draw_rasterizer_and_bias propagates all fields cleanly.
    let mut snap = sample_draw_snapshot(Maxwell3dRenderTarget {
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
    )
    .unwrap();
    assert_eq!(rs_out.fixed_point_size_bits, Some(3.0_f32.to_bits()));
    assert!(rs_out.rasterizer_discard_enable);
    assert!(rs_out.invert_point_coord_y);
    assert_eq!(rs_out.polygon_mode, PolygonMode::Line);
}

#[test]
fn rtx_w19_polygon_offset_primitive_restart_and_logic_op() {
    let (w, h) = (8u32, 8u32);
    let (rt_va, zeta_va, vb_va, ib_va, prog_va, cmd_va) = (
        0x0010_0000u32,
        0x0012_0000u32,
        0x0014_0000u32,
        0x0015_0000u32,
        0x0018_0000u32,
        0x0020_0000u64,
    );
    let mut bus = SparseBus::default();
    bus.map_zero(u64::from(rt_va), (w * h * 4) as usize);
    bus.map_zero(u64::from(zeta_va), (w * h * 4) as usize);

    // 6 vertices: left strip tri (x in [-1, -0.5]) + right strip tri (x in [0.5, 1]), gap in middle.
    let verts: Vec<u8> = [
        -1.0f32, -1.0, 0.5, 1.0, // 0
        -0.5, -1.0, 0.5, 1.0, // 1
        -1.0, 1.0, 0.5, 1.0, // 2
        0.5, -1.0, 0.5, 1.0, // 3
        1.0, -1.0, 0.5, 1.0, // 4
        1.0, 1.0, 0.5, 1.0, // 5
    ]
    .iter()
    .flat_map(|f| f.to_le_bytes())
    .collect();
    bus.write_bytes(u64::from(vb_va), &verts);
    let indices: Vec<u8> = [0u16, 1, 2, 0xFFFF, 3, 4, 5]
        .iter()
        .flat_map(|i| i.to_le_bytes())
        .collect();
    bus.write_bytes(u64::from(ib_va), &indices);

    let vs = build_shader_stream(
        MaxwellHeader::synthetic_vertex(&[(0, 0xF)], 0xF, &[]),
        &[enc_ald(0, 0x80, 3), enc_ast(0, 0x70, 3), enc_exit()],
    );
    let fs_red = build_shader_stream(
        MaxwellHeader::synthetic_fragment(&[], 0xF, false),
        &[
            enc_mov32i(0, 1.0_f32.to_bits()),
            enc_mov32i(1, 0.0_f32.to_bits()),
            enc_mov32i(2, 0.0_f32.to_bits()),
            enc_mov32i(3, 1.0_f32.to_bits()),
            enc_exit(),
        ],
    );
    bus.write_bytes(u64::from(prog_va), &vs);
    bus.write_bytes(u64::from(prog_va + 0x1000), &fs_red);

    let mut exec = MaxwellChannelExecutor::new(
        ChannelHandle::from_raw_parts(1, 20).unwrap(),
        GpuExecLimits::default(),
    )
    .unwrap();
    let mut sink = VkMaxwell3dSink::new(VkMaxwell3dSinkConfig {
        validation: true,
        ..VkMaxwell3dSinkConfig::default()
    });

    let mut pb = Vec::new();
    push_one(&mut pb, 0x0000, 0xB197);
    push_one(&mut pb, maxwell3d_reg::COLOR_MASK_BASE, 0x1111);
    push_one(&mut pb, maxwell3d_reg::RT_CONTROL, 1);
    push_inc(
        &mut pb,
        maxwell3d_reg::RT_BASE,
        &[0, rt_va, w * 4, h, 0xD5, 1 << 12, 1, 0, 0],
    );
    push_inc(
        &mut pb,
        maxwell3d_reg::ZETA_BASE,
        &[0, zeta_va, 0x0A, 1 << 12, 0],
    );
    push_inc(&mut pb, maxwell3d_reg::ZETA_SIZE_BASE, &[w, h, 1]);
    push_one(&mut pb, maxwell3d_reg::ZETA_ENABLE, 1);
    // Clear to blue (0, 0, 255, 255) and depth 0.5.
    push_inc(
        &mut pb,
        maxwell3d_reg::CLEAR_COLOR_BASE,
        &[0, 0, 1.0_f32.to_bits(), 1.0_f32.to_bits()],
    );
    push_one(&mut pb, maxwell3d_reg::CLEAR_DEPTH, 0.5_f32.to_bits());
    push_one(&mut pb, maxwell3d_reg::CLEAR_SURFACE, 0x3D);
    push_inc(
        &mut pb,
        maxwell3d_reg::VIEWPORT_TRANSFORM_BASE,
        &[
            4.0_f32.to_bits(),
            4.0_f32.to_bits(),
            0.5_f32.to_bits(),
            4.0_f32.to_bits(),
            4.0_f32.to_bits(),
            0.5_f32.to_bits(),
            0x6420,
        ],
    );
    push_inc(
        &mut pb,
        maxwell3d_reg::VIEWPORT_BASE,
        &[w << 16, h << 16, 0.0_f32.to_bits(), 1.0_f32.to_bits()],
    );
    push_inc(&mut pb, maxwell3d_reg::SCISSOR_BASE, &[1, w << 16, h << 16]);
    push_inc(&mut pb, maxwell3d_reg::PROGRAM_REGION_BASE, &[0, prog_va]);
    push_inc(&mut pb, maxwell3d_reg::PIPELINES_BASE + 0x10, &[1, 0]);
    push_inc(&mut pb, maxwell3d_reg::PIPELINES_BASE + 0x50, &[1, 0x1000]);
    push_inc(
        &mut pb,
        maxwell3d_reg::VERTEX_STREAMS_BASE,
        &[(1 << 12) | 16, 0, vb_va],
    );
    push_inc(
        &mut pb,
        maxwell3d_reg::VERTEX_STREAM_LIMITS_BASE,
        &[0, vb_va + 95],
    );
    push_one(
        &mut pb,
        maxwell3d_reg::VERTEX_ATTRIB_FORMAT_BASE,
        (7 << 27) | (0x01 << 21),
    );
    // Enable depth test Less + negative polygon offset depth bias so z=0.5 passes Less against 0.5!
    // Also enable LOGIC_OP Xor (red XOR blue = magenta with alpha 0) and PRIMITIVE_RESTART 0xFFFF!
    push_one(&mut pb, maxwell3d_reg::DEPTH_TEST_ENABLE, 1);
    push_one(&mut pb, maxwell3d_reg::DEPTH_TEST_FUNC, 0x201);
    push_one(&mut pb, maxwell3d_reg::POLYGON_OFFSET_FILL_ENABLE, 1);
    push_one(&mut pb, maxwell3d_reg::DEPTH_BIAS, (-200.0_f32).to_bits());
    push_one(&mut pb, maxwell3d_reg::LOGIC_OP_ENABLE, 1);
    push_one(&mut pb, maxwell3d_reg::LOGIC_OP_FUNC, 0x1506); // Xor
    push_one(&mut pb, maxwell3d_reg::PRIMITIVE_RESTART_ENABLE, 1);
    push_one(&mut pb, maxwell3d_reg::PRIMITIVE_RESTART_INDEX, 0xFFFF);
    // Indexed TriangleStrip (topology 5) with 7 U16 indices (format 1 = U16).
    push_inc(
        &mut pb,
        maxwell3d_reg::INDEX_BUFFER_BASE,
        &[0, ib_va, 0, ib_va + 13, 1, 0, 7],
    );
    push_one(&mut pb, maxwell3d_reg::DRAW_BEGIN, 5);
    push_one(&mut pb, maxwell3d_reg::INDEX_BUFFER_COUNT, 7);
    push_one(&mut pb, maxwell3d_reg::DRAW_END, 0);
    bus.write_words(cmd_va, &pb);
    exec.submit_gpfifo_with_3d_sink(
        WorkSeq::new(1),
        &[make_gpfifo_entry(cmd_va, pb.len())],
        &mut bus,
        &mut sink,
    )
    .unwrap();

    let fb = bus.read_bytes(u64::from(rt_va), (w * h * 4) as usize);
    let left = (w * 4) as usize;
    let mid = ((3 * w + 4) * 4) as usize;
    let right = ((w + 7) * 4) as usize;
    // Left & right triangles drew red XOR blue = (255, 0, 255, 0); middle stayed clear blue!
    assert_eq!(&fb[left..left + 4], &[255, 0, 255, 0]);
    assert_eq!(&fb[mid..mid + 4], &[0, 0, 255, 255]);
    assert_eq!(&fb[right..right + 4], &[255, 0, 255, 0]);

    let report = sink.finish().unwrap();
    assert_eq!(report.error_count, 0);
    assert_eq!(report.warning_count, 0);
}

#[test]
fn w19_unscaled_viewport_respects_surface_clip_and_lower_left_origin() {
    use super::state::map_maxwell_unscaled_viewport;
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

fn submit_alpha_nan_pass(
    exec: &mut MaxwellChannelExecutor,
    sink: &mut VkMaxwell3dSink,
    bus: &mut SparseBus,
    cmd_va: u64,
    seq: u64,
    fs_off: u32,
    ref_bits: u32,
) {
    let mut pb = Vec::new();
    push_one(&mut pb, maxwell3d_reg::CLEAR_SURFACE, 0x3C);
    push_inc(&mut pb, maxwell3d_reg::PIPELINES_BASE + 0x50, &[1, fs_off]);
    push_one(&mut pb, maxwell3d_reg::ALPHA_TEST_ENABLED, 1);
    push_one(&mut pb, maxwell3d_reg::ALPHA_TEST_FUNC, 0x205); // NotEqual
    push_one(&mut pb, maxwell3d_reg::ALPHA_TEST_REF, ref_bits);
    push_one(&mut pb, maxwell3d_reg::DRAW_BEGIN, 4);
    push_one(&mut pb, maxwell3d_reg::VERTEX_BUFFER_FIRST, 0);
    push_one(&mut pb, maxwell3d_reg::VERTEX_BUFFER_COUNT, 3);
    push_one(&mut pb, maxwell3d_reg::DRAW_END, 0);
    let va = cmd_va.saturating_add(seq.saturating_mul(0x1000));
    bus.write_words(va, &pb);
    exec.submit_gpfifo_with_3d_sink(
        WorkSeq::new(seq),
        &[make_gpfifo_entry(va, pb.len())],
        bus,
        sink,
    )
    .unwrap();
}

#[test]
fn rtx_w19_unscaled_viewport_lower_left_subrect_and_alpha_test_nan_discard() {
    let (w, h) = (8u32, 8u32);
    let (rt_va, vb_va, prog_va, cmd_va) = (
        0x0010_0000u32,
        0x0014_0000u32,
        0x0018_0000u32,
        0x0020_0000u64,
    );
    let mut bus = SparseBus::default();
    bus.map_zero(u64::from(rt_va), (w * h * 4) as usize);

    // Upper-half NDC triangle (y in [0, 1]). Under LowerLeft sub-rect clip (x=2,y=2,w=4,h=4),
    // y in [0, 1] maps to the TOP half of [2, 6] => rows y=2..3 (x=2..5), NOT rows y=4..5!
    let verts: Vec<u8> = [
        -1.0f32, 0.0, 0.0, 1.0, //
        1.0, 0.0, 0.0, 1.0, //
        -1.0, 2.0, 0.0, 1.0, //
    ]
    .iter()
    .flat_map(|f| f.to_le_bytes())
    .collect();
    bus.write_bytes(u64::from(vb_va), &verts);

    let vs = build_shader_stream(
        MaxwellHeader::synthetic_vertex(&[(0, 0xF)], 0xF, &[]),
        &[enc_ald(0, 0x80, 3), enc_ast(0, 0x70, 3), enc_exit()],
    );
    let fs_red = build_shader_stream(
        MaxwellHeader::synthetic_fragment(&[], 0xF, false),
        &[
            enc_mov32i(0, 1.0_f32.to_bits()),
            enc_mov32i(1, 0.0_f32.to_bits()),
            enc_mov32i(2, 0.0_f32.to_bits()),
            enc_mov32i(3, 0.5_f32.to_bits()),
            enc_exit(),
        ],
    );
    let fs_nan_alpha = build_shader_stream(
        MaxwellHeader::synthetic_fragment(&[], 0xF, false),
        &[
            enc_mov32i(0, 1.0_f32.to_bits()),
            enc_mov32i(1, 0.0_f32.to_bits()),
            enc_mov32i(2, 0.0_f32.to_bits()),
            enc_mov32i(3, f32::NAN.to_bits()),
            enc_exit(),
        ],
    );
    bus.write_bytes(u64::from(prog_va), &vs);
    bus.write_bytes(u64::from(prog_va + 0x1000), &fs_red);
    bus.write_bytes(u64::from(prog_va + 0x2000), &fs_nan_alpha);

    let mut exec = MaxwellChannelExecutor::new(
        ChannelHandle::from_raw_parts(1, 21).unwrap(),
        GpuExecLimits::default(),
    )
    .unwrap();
    let mut sink = VkMaxwell3dSink::new(VkMaxwell3dSinkConfig {
        validation: true,
        ..VkMaxwell3dSinkConfig::default()
    });

    // Pass 1: VIEWPORT_SCALE_OFFSET_ENABLED=0 + LowerLeft + sub-rect SURFACE_CLIP (x=2,y=2,w=4,h=4).
    let mut pb = Vec::new();
    push_one(&mut pb, 0x0000, 0xB197);
    push_one(&mut pb, maxwell3d_reg::COLOR_MASK_BASE, 0x1111);
    push_one(&mut pb, maxwell3d_reg::RT_CONTROL, 1);
    push_inc(
        &mut pb,
        maxwell3d_reg::RT_BASE,
        &[0, rt_va, w * 4, h, 0xD5, 1 << 12, 1, 0, 0],
    );
    push_inc(
        &mut pb,
        maxwell3d_reg::CLEAR_COLOR_BASE,
        &[0, 0, 1.0_f32.to_bits(), 1.0_f32.to_bits()],
    );
    push_one(&mut pb, maxwell3d_reg::CLEAR_SURFACE, 0x3C);
    push_one(&mut pb, maxwell3d_reg::WINDOW_ORIGIN, 1); // LowerLeft
    push_inc(
        &mut pb,
        maxwell3d_reg::SURFACE_CLIP_HORIZONTAL,
        &[(4 << 16) | 2, (4 << 16) | 2],
    );
    push_one(&mut pb, maxwell3d_reg::VIEWPORT_SCALE_OFFSET_ENABLED, 0);
    push_inc(&mut pb, maxwell3d_reg::SCISSOR_BASE, &[1, w << 16, h << 16]);
    push_inc(&mut pb, maxwell3d_reg::PROGRAM_REGION_BASE, &[0, prog_va]);
    push_inc(&mut pb, maxwell3d_reg::PIPELINES_BASE + 0x10, &[1, 0]);
    push_inc(&mut pb, maxwell3d_reg::PIPELINES_BASE + 0x50, &[1, 0x1000]);
    push_inc(
        &mut pb,
        maxwell3d_reg::VERTEX_STREAMS_BASE,
        &[(1 << 12) | 16, 0, vb_va],
    );
    push_inc(
        &mut pb,
        maxwell3d_reg::VERTEX_STREAM_LIMITS_BASE,
        &[0, vb_va + 47],
    );
    push_one(
        &mut pb,
        maxwell3d_reg::VERTEX_ATTRIB_FORMAT_BASE,
        (7 << 27) | (0x01 << 21),
    );
    push_one(&mut pb, maxwell3d_reg::DRAW_BEGIN, 4);
    push_one(&mut pb, maxwell3d_reg::VERTEX_BUFFER_FIRST, 0);
    push_one(&mut pb, maxwell3d_reg::VERTEX_BUFFER_COUNT, 3);
    push_one(&mut pb, maxwell3d_reg::DRAW_END, 0);
    bus.write_words(cmd_va, &pb);
    exec.submit_gpfifo_with_3d_sink(
        WorkSeq::new(1),
        &[make_gpfifo_entry(cmd_va, pb.len())],
        &mut bus,
        &mut sink,
    )
    .unwrap();
    let fb = bus.read_bytes(u64::from(rt_va), (w * h * 4) as usize);
    let px = |x: u32, y: u32| -> [u8; 4] {
        let off = ((y * w + x) * 4) as usize;
        [fb[off], fb[off + 1], fb[off + 2], fb[off + 3]]
    };
    assert_eq!(
        px(2, 2)[0],
        255,
        "LowerLeft top-left of sub-rect must be red"
    );
    assert_eq!(
        px(2, 5),
        [0, 0, 255, 255],
        "LowerLeft bottom of sub-rect must stay blue"
    );
    assert_eq!(
        px(0, 0),
        [0, 0, 255, 255],
        "outside sub-rect must stay blue"
    );

    // Pass 2 & 3 (B2 on physical AMD RX 9070 XT): both alpha=NaN and ref=NaN under NotEqual
    // must discard all fragments despite LLPC nnan fast-math.
    for (seq, fs_off, ref_bits) in [
        (2u64, 0x2000u32, 0.5_f32.to_bits()),
        (3u64, 0x1000u32, f32::NAN.to_bits()),
    ] {
        submit_alpha_nan_pass(
            &mut exec, &mut sink, &mut bus, cmd_va, seq, fs_off, ref_bits,
        );
        let fb_nan = bus.read_bytes(u64::from(rt_va), (w * h * 4) as usize);
        let off = ((2 * w + 2) * 4) as usize;
        assert_eq!(
            &fb_nan[off..off + 4],
            &[0, 0, 255, 255],
            "NaN alpha-test must discard on GPU (seq={seq})"
        );
    }

    let report = sink.finish().unwrap();
    assert_eq!(report.error_count, 0);
    assert_eq!(report.warning_count, 0);
}

#[test]
fn rtx_d14_1_omap_depth_quantizes_on_emulated_d24_and_depth_bias_follows_policy() {
    let (w, h) = (4u32, 4u32);
    let (rt_va, zeta_va, vb_va, prog_va, cmd_va) = (
        0x0010_0000u32,
        0x0012_0000u32,
        0x0014_0000u32,
        0x0018_0000u32,
        0x0020_0000u64,
    );
    let mut bus = SparseBus::default();
    bus.map_zero(u64::from(rt_va), (w * h * 4) as usize);
    bus.map_zero(u64::from(zeta_va), (w * h * 4) as usize);
    let verts: Vec<u8> = [
        -1.0f32, -1.0, 0.9, 1.0, //
        3.0, -1.0, 0.9, 1.0, //
        -1.0, 3.0, 0.9, 1.0, //
    ]
    .iter()
    .flat_map(|f| f.to_le_bytes())
    .collect();
    bus.write_bytes(u64::from(vb_va), &verts);

    let vs = build_shader_stream(
        MaxwellHeader::synthetic_vertex(&[(0, 0xF)], 0xF, &[]),
        &[enc_ald(0, 0x80, 3), enc_ast(0, 0x70, 3), enc_exit()],
    );
    // FS writes explicit non-pow2 FragDepth = 0.3 (vertex Z is 0.9, proving FragCoord.z prologue was omitted!).
    let mut fs_hdr = MaxwellHeader::synthetic_fragment(&[], 0xF, false);
    fs_hdr[76..80].copy_from_slice(&0x02u32.to_le_bytes()); // omap_depth = 1
    let fs_omap_depth = build_shader_stream(
        fs_hdr,
        &[
            enc_mov32i(0, 1.0_f32.to_bits()),
            enc_mov32i(1, 0.0_f32.to_bits()),
            enc_mov32i(2, 0.0_f32.to_bits()),
            enc_mov32i(3, 1.0_f32.to_bits()),
            enc_mov32i(5, 0.3_f32.to_bits()),
            enc_exit(),
        ],
    );
    bus.write_bytes(u64::from(prog_va), &vs);
    bus.write_bytes(u64::from(prog_va + 0x1000), &fs_omap_depth);

    let mut exec = MaxwellChannelExecutor::new(
        ChannelHandle::from_raw_parts(1, 22).unwrap(),
        GpuExecLimits::default(),
    )
    .unwrap();
    let mut sink = VkMaxwell3dSink::new_with_d24_unorm_s8(
        VkMaxwell3dSinkConfig {
            validation: true,
            ..VkMaxwell3dSinkConfig::default()
        },
        false,
    );

    // Pass 1: Clear D24 (0x14) to 0.3 + draw explicit omap_depth=0.3 with EQUAL -> must pass all 16 px.
    let mut pb = Vec::new();
    push_one(&mut pb, 0x0000, 0xB197);
    push_bind_rt0(&mut pb, u64::from(rt_va), w * 4, h, 0xD5, 1 << 12);
    push_inc(
        &mut pb,
        maxwell3d_reg::ZETA_BASE,
        &[0, zeta_va, 0x14, 1 << 12],
    );
    push_inc(&mut pb, maxwell3d_reg::ZETA_SIZE_BASE, &[w, h, 1]);
    push_one(&mut pb, maxwell3d_reg::ZETA_ENABLE, 1);
    push_bind_viewport(&mut pb, w, h);
    push_programs_and_vb(
        &mut pb,
        u64::from(prog_va),
        0,
        0x1000,
        u64::from(vb_va),
        verts.len(),
        16,
    );
    push_one(&mut pb, maxwell3d_reg::COLOR_MASK_BASE, 0x1111);
    push_one(
        &mut pb,
        maxwell3d_reg::VERTEX_ATTRIB_FORMAT_BASE,
        (7 << 27) | (0x01 << 21),
    );
    push_inc(
        &mut pb,
        maxwell3d_reg::CLEAR_COLOR_BASE,
        &[0, 0, 0, 1.0_f32.to_bits()],
    );
    push_one(&mut pb, maxwell3d_reg::CLEAR_DEPTH, 0.3_f32.to_bits());
    push_one(&mut pb, maxwell3d_reg::CLEAR_SURFACE, 0x3D);
    push_one(&mut pb, maxwell3d_reg::DEPTH_TEST_ENABLE, 1);
    push_one(&mut pb, maxwell3d_reg::DEPTH_WRITE_ENABLE, 1);
    push_one(&mut pb, maxwell3d_reg::DEPTH_TEST_FUNC, 0x202); // Equal
    push_one(&mut pb, maxwell3d_reg::DRAW_BEGIN, 4);
    push_one(&mut pb, maxwell3d_reg::VERTEX_BUFFER_FIRST, 0);
    push_one(&mut pb, maxwell3d_reg::VERTEX_BUFFER_COUNT, 3);
    push_one(&mut pb, maxwell3d_reg::DRAW_END, 0);
    bus.write_words(cmd_va, &pb);
    exec.submit_gpfifo_with_3d_sink(
        WorkSeq::new(1),
        &[make_gpfifo_entry(cmd_va, pb.len())],
        &mut bus,
        &mut sink,
    )
    .unwrap();
    assert!(sink.is_d24_emulated_via_d32());
    assert_eq!(bus.read_bytes(u64::from(rt_va), 4), [255, 0, 0, 255]);
    let z_word = u32::from_le_bytes(bus.read_bytes(u64::from(zeta_va), 4).try_into().unwrap());
    // 0x14 is S8Z24 (z24 in high 24 bits [31:8]).
    assert_eq!(z_word >> 8, f32_to_z24(0.3_f32));

    // Pass 2: POLYGON_OFFSET_FILL on emulated D24 draws under the default `EarlyZPreserved`
    // policy; the explicit shader depth still ignores the bias and passes EQUAL.
    bus.map_zero(u64::from(rt_va), (w * h * 4) as usize);
    let mut pb_bias = Vec::new();
    push_one(&mut pb_bias, maxwell3d_reg::POLYGON_OFFSET_FILL_ENABLE, 1);
    push_one(&mut pb_bias, maxwell3d_reg::DEPTH_BIAS, 2.0_f32.to_bits());
    push_one(&mut pb_bias, maxwell3d_reg::DRAW_BEGIN, 4);
    push_one(&mut pb_bias, maxwell3d_reg::VERTEX_BUFFER_FIRST, 0);
    push_one(&mut pb_bias, maxwell3d_reg::VERTEX_BUFFER_COUNT, 3);
    push_one(&mut pb_bias, maxwell3d_reg::DRAW_END, 0);
    let bias_pb_va = cmd_va + 0x1000;
    bus.write_words(bias_pb_va, &pb_bias);
    exec.submit_gpfifo_with_3d_sink(
        WorkSeq::new(2),
        &[make_gpfifo_entry(bias_pb_va, pb_bias.len())],
        &mut bus,
        &mut sink,
    )
    .unwrap();
    assert_eq!(bus.read_bytes(u64::from(rt_va), 4), [255, 0, 0, 255]);

    let report = sink.finish().unwrap();
    assert_eq!(report.error_count, 0);
    assert_eq!(report.warning_count, 0);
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

#[test]
fn rtx_w20a_depth_clamp_clip_range_and_omap_depth() {
    let (w, h) = (4u32, 4u32);
    let (rt_va, zeta_va, vb_va, prog_va, cmd_va) = (
        0x0010_0000u32,
        0x0012_0000u32,
        0x0014_0000u32,
        0x0018_0000u32,
        0x0020_0000u64,
    );
    let mut bus = SparseBus::default();
    bus.map_zero(u64::from(rt_va), (w * h * 4) as usize);
    bus.map_zero(u64::from(zeta_va), (w * h * 4) as usize);
    // Tri 0 (v0..3): z_ndc = -0.5 (past near); Tri 1 (v3..6): z_ndc = +1.5 (past far); Tri 2 (v6..9): z_ndc = 0.5.
    let verts: Vec<u8> = [
        -1.0f32, -1.0, -0.5, 1.0, 3.0, -1.0, -0.5, 1.0, -1.0, 3.0, -0.5, 1.0, //
        -1.0, -1.0, 1.5, 1.0, 3.0, -1.0, 1.5, 1.0, -1.0, 3.0, 1.5, 1.0, //
        -1.0, -1.0, 0.5, 1.0, 3.0, -1.0, 0.5, 1.0, -1.0, 3.0, 0.5, 1.0, //
    ]
    .iter()
    .flat_map(|f| f.to_le_bytes())
    .collect();
    bus.write_bytes(u64::from(vb_va), &verts);

    let vs = build_shader_stream(
        MaxwellHeader::synthetic_vertex(&[(0, 0xF)], 0xF, &[]),
        &[enc_ald(0, 0x80, 3), enc_ast(0, 0x70, 3), enc_exit()],
    );
    let fs_plain = build_shader_stream(
        MaxwellHeader::synthetic_fragment(&[], 0xF, false),
        &[
            enc_mov32i(0, 1.0_f32.to_bits()),
            enc_mov32i(1, 0),
            enc_mov32i(2, 0),
            enc_mov32i(3, 1.0_f32.to_bits()),
            enc_exit(),
        ],
    );
    // FS writing explicit FragDepth = 0.05 (below clip min_z 0.25) -> must clamp to 0.25.
    let mut fs_omap_hdr = MaxwellHeader::synthetic_fragment(&[], 0xF, false);
    fs_omap_hdr[76..80].copy_from_slice(&0x02u32.to_le_bytes()); // omap_depth = 1
    let fs_omap_lo = build_shader_stream(
        fs_omap_hdr,
        &[
            enc_mov32i(0, 0),
            enc_mov32i(1, 1.0_f32.to_bits()),
            enc_mov32i(2, 0),
            enc_mov32i(3, 1.0_f32.to_bits()),
            enc_mov32i(5, 0.05_f32.to_bits()),
            enc_exit(),
        ],
    );
    bus.write_bytes(u64::from(prog_va), &vs);
    bus.write_bytes(u64::from(prog_va + 0x1000), &fs_plain);
    bus.write_bytes(u64::from(prog_va + 0x2000), &fs_omap_lo);

    let mut exec = MaxwellChannelExecutor::new(
        ChannelHandle::from_raw_parts(1, 31).unwrap(),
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

    // Init RT0 + S8Z24 (0x14, exercises D-Δ14-1 on AMD) + clip range [0.25, 0.75] != transform [0.0, 1.0].
    let mut pb = Vec::new();
    push_one(&mut pb, 0x0000, 0xB197);
    push_bind_rt0(&mut pb, u64::from(rt_va), w * 4, h, 0xD5, 1 << 12);
    push_inc(
        &mut pb,
        maxwell3d_reg::ZETA_BASE,
        &[0, zeta_va, 0x14, 1 << 12, 0],
    );
    push_inc(&mut pb, maxwell3d_reg::ZETA_SIZE_BASE, &[w, h, 1]);
    push_one(&mut pb, maxwell3d_reg::ZETA_ENABLE, 1);
    push_inc(
        &mut pb,
        maxwell3d_reg::VIEWPORT_TRANSFORM_BASE,
        &[
            2.0_f32.to_bits(),
            2.0_f32.to_bits(),
            1.0_f32.to_bits(), // transform z range = [0.0, 1.0]
            2.0_f32.to_bits(),
            2.0_f32.to_bits(),
            0.0_f32.to_bits(),
        ],
    );
    push_inc(
        &mut pb,
        maxwell3d_reg::VIEWPORT_BASE,
        &[w << 16, h << 16, 0.25_f32.to_bits(), 0.75_f32.to_bits()],
    );
    push_inc(&mut pb, maxwell3d_reg::SCISSOR_BASE, &[1, w << 16, h << 16]);
    push_programs_and_vb(
        &mut pb,
        u64::from(prog_va),
        0,
        0x1000,
        u64::from(vb_va),
        verts.len(),
        16,
    );
    push_one(&mut pb, maxwell3d_reg::COLOR_MASK_BASE, 0x1111);
    push_one(
        &mut pb,
        maxwell3d_reg::VERTEX_ATTRIB_FORMAT_BASE,
        (7 << 27) | (0x01 << 21),
    );
    push_one(&mut pb, maxwell3d_reg::DEPTH_TEST_ENABLE, 1);
    push_one(&mut pb, maxwell3d_reg::DEPTH_WRITE_ENABLE, 1);
    push_one(&mut pb, maxwell3d_reg::DEPTH_TEST_FUNC, 0x207); // Always
    // Enable depth clamp (FrustumXY = 2 << 11) and draw past-near quad -> clamped to 0.25.
    push_one(&mut pb, maxwell3d_reg::VIEWPORT_CLIP_CONTROL, 2 << 11);
    push_one(&mut pb, maxwell3d_reg::CLEAR_DEPTH, 0.5_f32.to_bits());
    push_one(&mut pb, maxwell3d_reg::CLEAR_SURFACE, 0x3D);
    let push_draw = |words: &mut Vec<u32>, first: u32| {
        push_one(words, maxwell3d_reg::DRAW_BEGIN, 4);
        push_one(words, maxwell3d_reg::VERTEX_BUFFER_FIRST, first);
        push_one(words, maxwell3d_reg::VERTEX_BUFFER_COUNT, 3);
        push_one(words, maxwell3d_reg::DRAW_END, 0);
    };
    push_draw(&mut pb, 0);
    submit(&pb, &mut bus, &mut sink);
    let read_z24 = |b: &SparseBus| {
        u32::from_le_bytes(b.read_bytes(u64::from(zeta_va), 4).try_into().unwrap()) >> 8
    };
    assert_eq!(read_z24(&bus), f32_to_z24(0.25_f32));

    // Draw past-far quad -> clamped to 0.75 (clip range, NOT transform's 1.0!).
    let mut pb_far = Vec::new();
    push_draw(&mut pb_far, 3);
    submit(&pb_far, &mut bus, &mut sink);
    assert_eq!(read_z24(&bus), f32_to_z24(0.75_f32));

    // Shader-written omap_depth = 0.05 with depth clamp on -> clamped to clip min_z 0.25.
    let mut pb_omap = Vec::new();
    push_inc(
        &mut pb_omap,
        maxwell3d_reg::PIPELINES_BASE + 0x50,
        &[1, 0x2000],
    );
    push_draw(&mut pb_omap, 6);
    submit(&pb_omap, &mut bus, &mut sink);
    assert_eq!(read_z24(&bus), f32_to_z24(0.25_f32));

    let report = sink.finish().unwrap();
    assert_eq!(report.error_count, 0);
    assert_eq!(report.warning_count, 0);
}

#[test]
fn rtx_w20a_window_origin_flip_y_and_lower_left_frag_coord() {
    let (w, h) = (4u32, 4u32);
    let (rt_va, vb_va, prog_va, cmd_va) = (
        0x0010_0000u32,
        0x0014_0000u32,
        0x0018_0000u32,
        0x0020_0000u64,
    );
    let mut bus = SparseBus::default();
    bus.map_zero(u64::from(rt_va), (w * h * 4) as usize);
    // Tri 0 (v0..3): CCW triangle covering upper clip half (y in [0.0, 1.0]).
    // Tri 1 (v3..6): full-screen triangle for FragCoord.y readout.
    let verts: Vec<u8> = [
        -1.0f32, 0.0, 0.0, 1.0, 3.0, 0.0, 0.0, 1.0, -1.0, 2.0, 0.0, 1.0, //
        -1.0, -1.0, 0.0, 1.0, 3.0, -1.0, 0.0, 1.0, -1.0, 3.0, 0.0, 1.0, //
    ]
    .iter()
    .flat_map(|f| f.to_le_bytes())
    .collect();
    bus.write_bytes(u64::from(vb_va), &verts);

    let vs = build_shader_stream(
        MaxwellHeader::synthetic_vertex(&[(0, 0xF)], 0xF, &[]),
        &[enc_ald(0, 0x80, 3), enc_ast(0, 0x70, 3), enc_exit()],
    );
    let fs_green = build_shader_stream(
        MaxwellHeader::synthetic_fragment(&[], 0xF, false),
        &[
            enc_mov32i(0, 0),
            enc_mov32i(1, 1.0_f32.to_bits()),
            enc_mov32i(2, 0),
            enc_mov32i(3, 1.0_f32.to_bits()),
            enc_exit(),
        ],
    );
    // FS outputs FragCoord.y * 0.25 in R channel (IPA 0x74 -> R0, MOV32I R4=0.25, FMUL R0, R0, R4).
    let ipa_y = (0xE000u64 << 48) | (0x74u64 << 28) | (7u64 << 16) | (255u64 << 8);
    let fmul_r0_r4 = (0x5C68u64 << 48) | (4u64 << 20) | (7u64 << 16);
    let fs_fc_y = build_shader_stream(
        MaxwellHeader::synthetic_fragment(&[], 0xF, false),
        &[
            ipa_y,
            enc_mov32i(4, 0.25_f32.to_bits()),
            fmul_r0_r4,
            enc_mov32i(1, 0),
            enc_mov32i(2, 0),
            enc_mov32i(3, 1.0_f32.to_bits()),
            enc_exit(),
        ],
    );
    bus.write_bytes(u64::from(prog_va), &vs);
    bus.write_bytes(u64::from(prog_va + 0x1000), &fs_green);
    bus.write_bytes(u64::from(prog_va + 0x2000), &fs_fc_y);

    let mut exec = MaxwellChannelExecutor::new(
        ChannelHandle::from_raw_parts(1, 32).unwrap(),
        GpuExecLimits::default(),
    )
    .unwrap();
    let mut sink = VkMaxwell3dSink::new(VkMaxwell3dSinkConfig {
        validation: true,
        ..VkMaxwell3dSinkConfig::default()
    });

    // Pass 1: deko3d DkOrigin_LowerLeft -> WINDOW_ORIGIN = flip_y(0x10), scale_y = +H/2,
    // GL_CULL_TEST_ENABLED=1, GL_CULL_FACE=Back, GL_FRONT_FACE=CCW.
    // Clip y=+1 lands on the LAST row (y=3), and CCW tri is still FRONT (drawn, not culled)!
    let mut pb = Vec::new();
    push_one(&mut pb, 0x0000, 0xB197);
    push_bind_rt0(&mut pb, u64::from(rt_va), w * 4, h, 0xD5, 1 << 12);
    push_bind_viewport(&mut pb, w, h);
    push_inc(&mut pb, maxwell3d_reg::SCISSOR_BASE, &[1, w << 16, h << 16]);
    push_one(&mut pb, maxwell3d_reg::WINDOW_ORIGIN, 1 << 4); // UpperLeft + flip_y
    push_one(&mut pb, maxwell3d_reg::GL_CULL_TEST_ENABLED, 1);
    push_one(&mut pb, maxwell3d_reg::GL_CULL_FACE, 0x0405); // Back
    push_one(&mut pb, maxwell3d_reg::GL_FRONT_FACE, 0x0901); // CCW
    push_programs_and_vb(
        &mut pb,
        u64::from(prog_va),
        0,
        0x1000,
        u64::from(vb_va),
        verts.len(),
        16,
    );
    push_one(&mut pb, maxwell3d_reg::COLOR_MASK_BASE, 0x1111);
    push_one(
        &mut pb,
        maxwell3d_reg::VERTEX_ATTRIB_FORMAT_BASE,
        (7 << 27) | (0x01 << 21),
    );
    push_one(&mut pb, maxwell3d_reg::DRAW_BEGIN, 4);
    push_one(&mut pb, maxwell3d_reg::VERTEX_BUFFER_FIRST, 0);
    push_one(&mut pb, maxwell3d_reg::VERTEX_BUFFER_COUNT, 3);
    push_one(&mut pb, maxwell3d_reg::DRAW_END, 0);
    bus.write_words(cmd_va, &pb);
    exec.submit_gpfifo_with_3d_sink(
        WorkSeq::new(1),
        &[make_gpfifo_entry(cmd_va, pb.len())],
        &mut bus,
        &mut sink,
    )
    .unwrap();
    let fb = bus.read_bytes(u64::from(rt_va), (w * h * 4) as usize);
    let px = |buf: &[u8], x: u32, y: u32| -> [u8; 4] {
        let off = ((y * w + x) * 4) as usize;
        [buf[off], buf[off + 1], buf[off + 2], buf[off + 3]]
    };
    assert_eq!(
        px(&fb, 2, 3),
        [0, 255, 0, 255],
        "clip y=+1 must hit last row"
    );
    assert_eq!(px(&fb, 2, 0), [0, 0, 0, 0], "row 0 must stay untouched");

    // Pass 2: WINDOW_ORIGIN = LowerLeft (mode=1, flip_y=0), FS reads FragCoord.y / 4.0.
    // Top row (y=0) observes 3.5/4.0 = 0.875 (~223); bottom row (y=3) observes 0.5/4.0 = 0.125 (~32).
    let mut pb2 = Vec::new();
    push_one(&mut pb2, maxwell3d_reg::GL_CULL_TEST_ENABLED, 0);
    push_one(&mut pb2, maxwell3d_reg::WINDOW_ORIGIN, 1); // LowerLeft
    push_one(&mut pb2, maxwell3d_reg::SURFACE_CLIP_HORIZONTAL, w << 16);
    push_one(&mut pb2, maxwell3d_reg::SURFACE_CLIP_VERTICAL, h << 16);
    push_inc(&mut pb2, maxwell3d_reg::PIPELINES_BASE + 0x50, &[1, 0x2000]);
    push_one(&mut pb2, maxwell3d_reg::DRAW_BEGIN, 4);
    push_one(&mut pb2, maxwell3d_reg::VERTEX_BUFFER_FIRST, 3);
    push_one(&mut pb2, maxwell3d_reg::VERTEX_BUFFER_COUNT, 3);
    push_one(&mut pb2, maxwell3d_reg::DRAW_END, 0);
    bus.write_words(cmd_va + 0x1000, &pb2);
    exec.submit_gpfifo_with_3d_sink(
        WorkSeq::new(2),
        &[make_gpfifo_entry(cmd_va + 0x1000, pb2.len())],
        &mut bus,
        &mut sink,
    )
    .unwrap();
    let fb2 = bus.read_bytes(u64::from(rt_va), (w * h * 4) as usize);
    let top_r = px(&fb2, 1, 0)[0];
    let bot_r = px(&fb2, 1, 3)[0];
    assert!(
        (220..=226).contains(&top_r),
        "LowerLeft top row FragCoord.y/4 expected ~223, got {top_r}"
    );
    assert!(
        (30..=34).contains(&bot_r),
        "LowerLeft bottom row FragCoord.y/4 expected ~32, got {bot_r}"
    );

    let report = sink.finish().unwrap();
    assert_eq!(report.error_count, 0);
    assert_eq!(report.warning_count, 0);
}

#[test]
fn rtx_w20a_emulated_d24_depth_clamp_equal_and_less() {
    let (w, h) = (4u32, 4u32);
    let (rt_va, zeta_va, vb_va, prog_va) = (
        0x0010_0000u32,
        0x0012_0000u32,
        0x0014_0000u32,
        0x0018_0000u32,
    );
    let cmd_va = 0x0020_0000u64;
    let mut bus = SparseBus::default();
    bus.map_zero(u64::from(rt_va), (w * h * 4) as usize);
    bus.map_zero(u64::from(zeta_va), (w * h * 4) as usize);
    // Tri 0 (v0..3): z_ndc = -0.5 (past near); Tri 1 (v3..6): z_ndc = +1.5 (past far); Tri 2 (v6..9): z_ndc = 0.5.
    let verts: Vec<u8> = [
        -1.0f32, -1.0, -0.5, 1.0, 3.0, -1.0, -0.5, 1.0, -1.0, 3.0, -0.5, 1.0, //
        -1.0, -1.0, 1.5, 1.0, 3.0, -1.0, 1.5, 1.0, -1.0, 3.0, 1.5, 1.0, //
        -1.0, -1.0, 0.5, 1.0, 3.0, -1.0, 0.5, 1.0, -1.0, 3.0, 0.5, 1.0, //
    ]
    .iter()
    .flat_map(|f| f.to_le_bytes())
    .collect();
    bus.write_bytes(u64::from(vb_va), &verts);

    let vs = build_shader_stream(
        MaxwellHeader::synthetic_vertex(&[(0, 0xF)], 0xF, &[]),
        &[enc_ald(0, 0x80, 3), enc_ast(0, 0x70, 3), enc_exit()],
    );
    let build_fs = |omap_z: Option<f32>| {
        let mut hdr = MaxwellHeader::synthetic_fragment(&[], 0xF, false);
        let mut body = vec![
            enc_mov32i(0, 0),
            enc_mov32i(1, 1.0_f32.to_bits()),
            enc_mov32i(2, 0),
            enc_mov32i(3, 1.0_f32.to_bits()),
        ];
        if let Some(z) = omap_z {
            hdr[76..80].copy_from_slice(&0x02u32.to_le_bytes()); // omap_depth = 1
            body.push(enc_mov32i(5, z.to_bits()));
        }
        body.push(enc_exit());
        build_shader_stream(hdr, &body)
    };
    bus.write_bytes(u64::from(prog_va), &vs);
    bus.write_bytes(u64::from(prog_va + 0x1000), &build_fs(None));
    bus.write_bytes(u64::from(prog_va + 0x2000), &build_fs(Some(0.05_f32)));
    bus.write_bytes(u64::from(prog_va + 0x3000), &build_fs(Some(0.95_f32)));

    let mut exec = MaxwellChannelExecutor::new(
        ChannelHandle::from_raw_parts(1, 33).unwrap(),
        GpuExecLimits::default(),
    )
    .unwrap();
    let mut sink = VkMaxwell3dSink::new_with_d24_unorm_s8(
        VkMaxwell3dSinkConfig {
            validation: true,
            ..VkMaxwell3dSinkConfig::default()
        },
        false,
    );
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

    // Clip bounds [0.3125, 0.4375] (0x3EA0_0000, 0x3EE0_0000 -> quantize UP by 1 ULP in UNORM24).
    let (z_lo, z_hi) = (0.3125_f32, 0.4375_f32);
    let mut pb = Vec::new();
    push_one(&mut pb, 0x0000, 0xB197);
    push_bind_rt0(&mut pb, u64::from(rt_va), w * 4, h, 0xD5, 1 << 12);
    push_inc(
        &mut pb,
        maxwell3d_reg::ZETA_BASE,
        &[0, zeta_va, 0x14, 1 << 12, 0],
    );
    push_inc(&mut pb, maxwell3d_reg::ZETA_SIZE_BASE, &[w, h, 1]);
    push_one(&mut pb, maxwell3d_reg::ZETA_ENABLE, 1);
    push_bind_viewport(&mut pb, w, h);
    push_inc(
        &mut pb,
        maxwell3d_reg::VIEWPORT_BASE,
        &[w << 16, h << 16, z_lo.to_bits(), z_hi.to_bits()],
    );
    push_inc(&mut pb, maxwell3d_reg::SCISSOR_BASE, &[1, w << 16, h << 16]);
    push_programs_and_vb(
        &mut pb,
        u64::from(prog_va),
        0,
        0x1000,
        u64::from(vb_va),
        verts.len(),
        16,
    );
    push_one(&mut pb, maxwell3d_reg::COLOR_MASK_BASE, 0x1111);
    push_one(
        &mut pb,
        maxwell3d_reg::VERTEX_ATTRIB_FORMAT_BASE,
        (7 << 27) | (0x01 << 21),
    );
    push_one(&mut pb, maxwell3d_reg::DEPTH_TEST_ENABLE, 1);
    push_one(&mut pb, maxwell3d_reg::DEPTH_WRITE_ENABLE, 0);
    push_one(&mut pb, maxwell3d_reg::VIEWPORT_CLIP_CONTROL, 2 << 11); // FrustumXY -> clamp on
    submit(&pb, &mut bus, &mut sink);

    // For each (label, fs_off, first_vtx, clear_z): Equal (0x202) MUST pass; Less (0x201) MUST fail.
    for (label, fs_off, first_vtx, clear_z) in [
        ("interp_near", 0x1000u32, 0u32, z_lo),
        ("interp_far", 0x1000, 3, z_hi),
        ("omap_near", 0x2000, 6, z_lo),
        ("omap_far", 0x3000, 6, z_hi),
    ] {
        for (func, expect_pass) in [(0x202u32, true), (0x201, false)] {
            let mut step = Vec::new();
            push_inc(
                &mut step,
                maxwell3d_reg::CLEAR_COLOR_BASE,
                &[0, 0, 0, 1.0_f32.to_bits()],
            );
            push_one(&mut step, maxwell3d_reg::CLEAR_DEPTH, clear_z.to_bits());
            push_one(&mut step, maxwell3d_reg::CLEAR_SURFACE, 0x3D);
            push_inc(
                &mut step,
                maxwell3d_reg::PIPELINES_BASE + 0x50,
                &[1, fs_off],
            );
            push_one(&mut step, maxwell3d_reg::DEPTH_TEST_FUNC, func);
            push_one(&mut step, maxwell3d_reg::DRAW_BEGIN, 4);
            push_one(&mut step, maxwell3d_reg::VERTEX_BUFFER_FIRST, first_vtx);
            push_one(&mut step, maxwell3d_reg::VERTEX_BUFFER_COUNT, 3);
            push_one(&mut step, maxwell3d_reg::DRAW_END, 0);
            submit(&step, &mut bus, &mut sink);
            let px = bus.read_bytes(u64::from(rt_va), 4);
            let expected = if expect_pass {
                [0, 255, 0, 255]
            } else {
                [0, 0, 0, 255]
            };
            assert_eq!(px, expected, "{label} func=0x{func:x}");
        }
    }
    assert!(sink.is_d24_emulated_via_d32());
    let report = sink.finish().unwrap();
    assert_eq!(report.error_count, 0);
    assert_eq!(report.warning_count, 0);
}

#[test]
fn w22b_probe_and_fetch_stage_ssbos_sub_align_and_unmapped_fail_closed() {
    use super::ssbos::{fetch_all_draw_ssbos, fetch_stage_ssbos, probe_contiguous_mapped_ssbo};
    use super::state::resolve_draw_rasterizer_and_bias;
    use super::surface_io::write_draw_readbacks_to_bus;
    use viberden_shader::SsboBinding;

    let sink = VkMaxwell3dSink::new(VkMaxwell3dSinkConfig::default());
    assert_eq!(sink.ssbo_conservative_dirty_bytes(), 0);

    let mut bus = SparseBus::default();
    // Map a 48-byte contiguous region at 0x2_0000 with sentinel words.
    bus.map_zero(0x2_0000, 48);
    bus.write_bytes(0x2_0000, &0xAAAA_BBBBu32.to_le_bytes());
    bus.write_bytes(0x2_002C, &0xCCCC_DDDDu32.to_le_bytes());

    // Null / zero / oversized / unmapped base fail closed immediately.
    assert!(matches!(
        probe_contiguous_mapped_ssbo(0, 16, &mut bus),
        Err(GpuExecError::UnmappedGpuVa { .. })
    ));
    assert!(matches!(
        probe_contiguous_mapped_ssbo(0x2_0000, 0, &mut bus),
        Err(GpuExecError::UnmappedGpuVa { .. })
    ));
    assert!(matches!(
        probe_contiguous_mapped_ssbo(0x9_0000, 16, &mut bus),
        Err(GpuExecError::UnmappedGpuVa { .. })
    ));
    assert!(matches!(
        probe_contiguous_mapped_ssbo(0x2_0000, viberden_shader::MAX_SSBO_BIND_RANGE + 1, &mut bus),
        Err(GpuExecError::UnsupportedOp {
            op: "maxwell3d_ssbo_exceeds_16mib_cap"
        })
    ));
    // 6-byte mapped region with min_bytes = 5 rounds up to 8 -> fails closed on unmapped bytes 6..8.
    let mut bus6 = SparseBus::default();
    bus6.write_bytes(0x3_0000, &[1, 2, 3, 4, 5, 6]);
    assert!(matches!(
        probe_contiguous_mapped_ssbo(0x3_0000, 5, &mut bus6),
        Err(GpuExecError::UnmappedGpuVa { .. })
    ));

    // Contiguous probe finds exact 48-byte mapped region even from unaligned min_bytes = 5.
    let (probed, cap_hit) = probe_contiguous_mapped_ssbo(0x2_0000, 5, &mut bus).unwrap();
    assert!(!cap_hit);
    assert_eq!(probed.len(), 48);
    assert_eq!(&probed[0..4], &0xAAAA_BBBBu32.to_le_bytes());
    assert_eq!(&probed[44..48], &0xCCCC_DDDDu32.to_le_bytes());

    // fetch_stage_ssbos aligns guest VA 0x2_0004 down to 0x2_0000 (align=16) and records
    // logical writeback (binding, guest_va=0x2_0004, sub_offset=4).
    let mut cbuf0 = vec![0u8; 32];
    cbuf0[16..24].copy_from_slice(&0x2_0004u64.to_le_bytes());
    let ssbo = SsboBinding {
        binding: viberden_shader::ssbo_descriptor_binding(ShaderStage::Fragment, 0),
        cbuf_binding: 0,
        cbuf_byte_offset: 16,
        writable: true,
        min_byte_range: 8,
        write_extent: viberden_shader::SsboWriteExtent::default(),
    };
    let mut acc = StageSsboAcc::default();
    let cbufs_both = vec![
        (ShaderStage::Vertex, 0, vec![0u8; 32]),
        (ShaderStage::Fragment, 0, cbuf0),
    ];
    fetch_stage_ssbos(
        ShaderStage::Fragment,
        &[ssbo],
        &cbufs_both,
        16,
        &mut bus,
        &mut acc,
    )
    .unwrap();
    assert!(!acc.any_cap_hit);
    assert_eq!(acc.slices.len(), 1);
    assert_eq!(acc.slices[0].0, ShaderStage::Fragment);
    assert_eq!(acc.slices[0].1, ssbo.binding);
    assert_eq!(acc.slices[0].2.len(), 48);
    assert_eq!(acc.writebacks.len(), 1);
    assert_eq!(acc.writebacks[0].binding, ssbo.binding);
    assert_eq!(acc.writebacks[0].guest_va, GpuVAddr::new(0x2_0004));
    assert_eq!(acc.writebacks[0].sub_offset, 4);
    assert_eq!(acc.writebacks[0].upload_logical.len(), 44);

    let (all_s, all_wb, all_cap, all_probed) =
        fetch_all_draw_ssbos(&[], &[ssbo], &cbufs_both, 16, &mut bus).unwrap();
    assert!(!all_cap);
    assert_eq!(all_probed, 48);
    assert_eq!(all_s.len(), 1);
    assert_eq!(all_wb, acc.writebacks);

    // write_draw_readbacks_to_bus publishes ONLY [sub_offset..] to guest_va, leaving prefix untouched!
    let mut updated = vec![0u8; 48];
    updated[0..4].copy_from_slice(&0xBAD0_BAD0u32.to_le_bytes());
    updated[4..8].copy_from_slice(&0x1234_5678u32.to_le_bytes());
    let mut scratch = DrawScratchBuffers::default();
    write_draw_readbacks_to_bus(
        &[],
        &mut [],
        &mut [],
        0,
        0,
        None,
        &all_wb,
        (Vec::new(), None, None, vec![(ssbo.binding, updated)]),
        &mut bus,
        &mut scratch,
    )
    .unwrap();
    assert_eq!(
        bus.read_bytes(0x2_0000, 4),
        0xAAAA_BBBBu32.to_le_bytes(),
        "prefix [aligned_base..guest_va) in guest RAM must never be overwritten"
    );
    assert_eq!(bus.read_bytes(0x2_0004, 4), 0x1234_5678u32.to_le_bytes());

    // resolve_draw_rasterizer_and_bias propagates mandated_early_z.
    let mut snap = sample_draw_snapshot(Maxwell3dRenderTarget {
        layer_stride: 0,
        is_volume: false,
        slot: 0,
        address: GpuVAddr::new(0x1_0000),
        width: 16,
        height: 4,
        depth: 1,
        format: 0xD5,
        layout: Maxwell3dSurfaceLayout::Linear,
        range: GpuVAddrRange::new(GpuVAddr::new(0x1_0000), ByteLen::new(64)).unwrap(),
    });
    snap.mandated_early_z = true;
    let (rast, _) = resolve_draw_rasterizer_and_bias(
        &snap,
        Maxwell3dTopology::TriangleList,
        &RasterizerState::default(),
        None,
        false,
        None,
        None,
    )
    .unwrap();
    assert!(rast.mandated_early_z);
}

#[test]
fn w22b_b1_device_caps_propagation_and_12k_ssbo_probe() {
    use super::ssbos::{fetch_all_draw_ssbos, probe_contiguous_mapped_ssbo};
    use viberden_shader::SsboBinding;
    let ssbo = SsboBinding {
        binding: viberden_shader::ssbo_descriptor_binding(ShaderStage::Fragment, 0),
        cbuf_binding: 0,
        cbuf_byte_offset: 16,
        writable: true,
        min_byte_range: 8,
        write_extent: viberden_shader::SsboWriteExtent::default(),
    };
    // [B1] DeviceCaps propagation: effective_align = 32 -> guest_va 0x10010 aligns to 0x10000
    // (sub_offset = 16) and supports_buffer_f32_atomic_add = true propagates to translate_config.
    let mut sink = VkMaxwell3dSink::new(VkMaxwell3dSinkConfig::default());
    assert!(!sink.device_caps_synced);
    let custom_caps = viberden_shader::DeviceCaps {
        min_storage_buffer_offset_align: 32,
        supports_buffer_f32_atomic_add: true,
        supports_robust_buffer_access2: true,
        ..viberden_shader::DeviceCaps::default()
    };
    sink.apply_device_caps(custom_caps);
    assert!(sink.device_caps_synced);
    assert_eq!(
        sink.translate_config
            .device_caps
            .effective_ssbo_offset_align(),
        32
    );
    assert!(
        sink.translate_config
            .device_caps
            .supports_buffer_f32_atomic_add
    );

    let mut bus32 = SparseBus::default();
    let mut page12k = vec![0u8; 12_288];
    page12k[16..20].copy_from_slice(&0x5566_7788u32.to_le_bytes());
    page12k[12_284..12_288].copy_from_slice(&0x99AA_BBCCu32.to_le_bytes());
    bus32.write_bytes(0x1_0000, &page12k);
    // [B7] probe_contiguous_mapped_ssbo exponential expansion > 4096 B discovers full 12 KiB span.
    let (probed_12k, cap_12k) = probe_contiguous_mapped_ssbo(0x1_0000, 16, &mut bus32).unwrap();
    assert!(!cap_12k);
    assert_eq!(probed_12k.len(), 12_288);
    assert_eq!(&probed_12k[12_284..12_288], &0x99AA_BBCCu32.to_le_bytes());

    let mut cbuf32 = vec![0u8; 32];
    cbuf32[16..24].copy_from_slice(&0x1_0010u64.to_le_bytes());
    let (s32, wb32, cap32, probed32) = fetch_all_draw_ssbos(
        &[],
        &[ssbo],
        &[(ShaderStage::Fragment, 0, cbuf32)],
        sink.translate_config
            .device_caps
            .effective_ssbo_offset_align(),
        &mut bus32,
    )
    .unwrap();
    assert!(!cap32);
    assert_eq!(probed32, 12_288);
    assert_eq!(wb32.len(), 1);
    assert_eq!(wb32[0].binding, ssbo.binding);
    assert_eq!(wb32[0].guest_va, GpuVAddr::new(0x1_0010));
    assert_eq!(wb32[0].sub_offset, 16);
    assert_eq!(s32[0].2.len(), 12_288);
    assert_eq!(
        &s32[0].2[16..20],
        &0x5566_7788u32.to_le_bytes(),
        "sub_offset = 16 inside 32B-aligned SSBO base 0x10000"
    );
}

#[test]
fn w22b_b1_ssbo_16mib_cap_hit_and_log_dedup() {
    use super::ssbo_cache::{SSBO_BIND_RANGE_CAP_LOG, record_ssbo_bind_range_cap_hit};
    use super::ssbos::probe_contiguous_mapped_ssbo;
    struct VirtualWideBus {
        base: u64,
        len: u64,
    }
    impl GpuMemoryBus for VirtualWideBus {
        fn read_gpu(&mut self, gpu_va: GpuVAddr, dst: &mut [u8]) -> Result<(), GpuExecError> {
            let off = gpu_va
                .get()
                .checked_sub(self.base)
                .ok_or(GpuExecError::UnmappedGpuVa {
                    gpu_va,
                    len: ByteLen::new(u64::try_from(dst.len()).unwrap_or(4)),
                })?;
            let end = off
                .checked_add(u64::try_from(dst.len()).unwrap_or(u64::MAX))
                .ok_or(GpuExecError::UnmappedGpuVa {
                    gpu_va,
                    len: ByteLen::new(u64::try_from(dst.len()).unwrap_or(4)),
                })?;
            if end > self.len {
                return Err(GpuExecError::UnmappedGpuVa {
                    gpu_va,
                    len: ByteLen::new(u64::try_from(dst.len()).unwrap_or(4)),
                });
            }
            dst.fill(0);
            Ok(())
        }
        fn write_gpu(&mut self, _gpu_va: GpuVAddr, _src: &[u8]) -> Result<(), GpuExecError> {
            Ok(())
        }
        fn increment_syncpoint(&mut self, _id: u32) -> Result<(), GpuExecError> {
            Ok(())
        }
        fn timestamp_ns(&self) -> u64 {
            0
        }
    }
    let mut wide_bus = VirtualWideBus {
        base: 0x10_0000,
        len: viberden_shader::MAX_SSBO_BIND_RANGE + 16,
    };
    let (wide_bytes, wide_cap) =
        probe_contiguous_mapped_ssbo(0x10_0000, 16, &mut wide_bus).unwrap();
    assert_eq!(
        wide_bytes.len(),
        usize::try_from(viberden_shader::MAX_SSBO_BIND_RANGE).unwrap()
    );
    assert!(wide_cap);
    // Exact 16 MiB min_bytes is allowed (not > cap); exact 16 MiB backing does NOT hit cap.
    let (max_min_bytes, max_min_cap) = probe_contiguous_mapped_ssbo(
        0x10_0000,
        viberden_shader::MAX_SSBO_BIND_RANGE,
        &mut wide_bus,
    )
    .unwrap();
    assert_eq!(
        max_min_bytes.len(),
        usize::try_from(viberden_shader::MAX_SSBO_BIND_RANGE).unwrap()
    );
    assert!(max_min_cap);
    let mut exact_bus = VirtualWideBus {
        base: 0x10_0000,
        len: viberden_shader::MAX_SSBO_BIND_RANGE,
    };
    let (_, exact_cap) = probe_contiguous_mapped_ssbo(
        0x10_0000,
        viberden_shader::MAX_SSBO_BIND_RANGE,
        &mut exact_bus,
    )
    .unwrap();
    assert!(!exact_cap);
    // fetch_stage_ssbos propagates cap_hit via `|=`, flipping `false` -> `true`.
    let mut addr_buf = vec![0u8; 16];
    addr_buf[0..8].copy_from_slice(&0x10_0000u64.to_le_bytes());
    let cbufs = vec![(ShaderStage::Fragment, 0u32, addr_buf)];
    let ssbos = vec![viberden_shader::SsboBinding {
        binding: 160,
        cbuf_binding: 0,
        cbuf_byte_offset: 0,
        min_byte_range: 16,
        writable: false,
        write_extent: viberden_shader::SsboWriteExtent::default(),
    }];
    let mut acc = StageSsboAcc::default();
    fetch_stage_ssbos(
        ShaderStage::Fragment,
        &ssbos,
        &cbufs,
        16,
        &mut wide_bus,
        &mut acc,
    )
    .unwrap();
    assert!(acc.any_cap_hit);
    let mut sink = VkMaxwell3dSink::new(VkMaxwell3dSinkConfig::default());
    assert_eq!(sink.ssbo_bind_range_cap_hits(), 0);
    assert_eq!(sink.ssbo_cap_logs(), &[] as &[String]);
    record_ssbo_bind_range_cap_hit(
        false,
        &mut sink.ssbo_bind_range_cap_hits,
        &mut sink.ssbo_cap_logs,
    );
    assert_eq!(sink.ssbo_bind_range_cap_hits(), 0);
    record_ssbo_bind_range_cap_hit(
        true,
        &mut sink.ssbo_bind_range_cap_hits,
        &mut sink.ssbo_cap_logs,
    );
    record_ssbo_bind_range_cap_hit(
        true,
        &mut sink.ssbo_bind_range_cap_hits,
        &mut sink.ssbo_cap_logs,
    );
    assert_eq!(sink.ssbo_bind_range_cap_hits(), 2);
    assert_eq!(
        sink.ssbo_cap_logs(),
        &[String::from(SSBO_BIND_RANGE_CAP_LOG)]
    );
}

#[test]
fn w22b_b2_negative_static_ssbo_offset_passes_fetch_stage_ssbos() {
    // [B2] Negative static offset (-4) in shader translates to min_byte_range == 4
    // and passes fetch_stage_ssbos without falsely triggering the 16 MiB cap.
    let mut neg_bus = SparseBus::default();
    neg_bus.map_zero(0x4_0000, 32);
    let ldc64_r6 = (0xEF90u64 << 48) | (5u64 << 48) | (7u64 << 16) | (255u64 << 8) | 6;
    let ldg_neg4 = (0xEED0u64 << 48)
        | (4u64 << 48)
        | (1u64 << 45)
        | (7u64 << 16)
        | (0xFF_FFFCu64 << 20)
        | (6u64 << 8);
    let exit_insn: u64 = 0xE300_0000_0007_000F;
    let mut fs_neg = viberden_shader::MaxwellHeader::synthetic_fragment(&[], 0xF, false).to_vec();
    for w in [0u64, ldc64_r6, ldg_neg4, exit_insn] {
        fs_neg.extend_from_slice(&w.to_le_bytes());
    }
    let translated = viberden_shader::translate_maxwell_to_spirv(
        &fs_neg,
        &viberden_shader::TranslateConfig::default(),
    )
    .unwrap();
    assert_eq!(translated.resources.ssbos.len(), 1);
    assert_eq!(translated.resources.ssbos[0].min_byte_range, 4);
    let mut neg_cbuf = vec![0u8; 16];
    neg_cbuf[0..8].copy_from_slice(&0x4_000Cu64.to_le_bytes());
    let neg_cbufs = vec![(ShaderStage::Fragment, 0u32, neg_cbuf)];
    let mut neg_acc = StageSsboAcc::default();
    fetch_stage_ssbos(
        ShaderStage::Fragment,
        &translated.resources.ssbos,
        &neg_cbufs,
        16,
        &mut neg_bus,
        &mut neg_acc,
    )
    .unwrap();
    assert!(!neg_acc.any_cap_hit);
    assert_eq!(neg_acc.slices.len(), 1);
}

struct AliasingBus {
    inner: SparseBus,
    alias_va: u64,
    target_va: u64,
    alias_len: u64,
}

impl GpuMemoryBus for AliasingBus {
    fn read_gpu(&mut self, gpu_va: GpuVAddr, dst: &mut [u8]) -> Result<(), GpuExecError> {
        let va = if gpu_va.get() >= self.alias_va
            && gpu_va.get() < self.alias_va.saturating_add(self.alias_len)
        {
            self.target_va
                .saturating_add(gpu_va.get().saturating_sub(self.alias_va))
        } else {
            gpu_va.get()
        };
        self.inner.read_gpu(GpuVAddr::new(va), dst)
    }
    fn write_gpu(&mut self, gpu_va: GpuVAddr, src: &[u8]) -> Result<(), GpuExecError> {
        self.inner.write_gpu(gpu_va, src)
    }
    fn increment_syncpoint(&mut self, id: u32) -> Result<(), GpuExecError> {
        self.inner.increment_syncpoint(id)
    }
    fn timestamp_ns(&self) -> u64 {
        self.inner.timestamp_ns()
    }
    fn resolve_backing_ranges(
        &self,
        gpu_va: GpuVAddr,
        len_bytes: u64,
        out: &mut Vec<(u64, u64)>,
    ) -> Result<(), GpuExecError> {
        if gpu_va.get() >= self.alias_va
            && gpu_va.get() < self.alias_va.saturating_add(self.alias_len)
        {
            let phys = self
                .target_va
                .saturating_add(gpu_va.get().saturating_sub(self.alias_va));
            out.push((phys, len_bytes));
            return Ok(());
        }
        self.inner.resolve_backing_ranges(gpu_va, len_bytes, out)
    }
}

#[test]
fn w22p1_delta1_ssbo_overlapping_writable_alias_and_diff_writeback() {
    use super::ssbos::{diff_changed_byte_spans, fetch_all_draw_ssbos};
    use super::surface_io::write_draw_readbacks_to_bus;
    use viberden_shader::SsboBinding;

    // 1) diff_changed_byte_spans unit matrix (empty, unchanged, single, disjoint, full, mismatch).
    assert_eq!(diff_changed_byte_spans(&[], &[]), Ok(Vec::new()));
    assert_eq!(
        diff_changed_byte_spans(&[1, 2, 3, 4], &[1, 2, 3, 4]),
        Ok(Vec::new())
    );
    assert_eq!(
        diff_changed_byte_spans(&[1, 2, 3, 4], &[1, 9, 3, 4]).unwrap(),
        std::slice::from_ref(&(1..2))
    );
    assert_eq!(
        diff_changed_byte_spans(&[0, 1, 2, 3, 4, 5], &[9, 1, 8, 7, 4, 6]),
        Ok(vec![0..1, 2..4, 5..6])
    );
    assert_eq!(
        diff_changed_byte_spans(&[1, 2], &[3, 4]).unwrap(),
        std::slice::from_ref(&(0..2))
    );
    assert_eq!(
        diff_changed_byte_spans(&[1, 2], &[1]),
        Err(GpuExecError::InvalidSurface("maxwell3d_ssbo_writeback_oob"))
    );

    // 2) #256 [B1]: overlapping writable SSBOs fail closed (same-VA, reversed, RW+RO, cross-VA alias),
    //    while RO+RO overlapping and disjoint RW+RW are allowed.
    let mut inner = SparseBus::default();
    inner.map_zero(0x1_0000, 64);
    inner.map_zero(0x2_0000, 64);
    let initial_page = [0xA5u8; 64];
    inner.write_bytes(0x1_0000, &initial_page);
    let mut bus = AliasingBus {
        inner,
        alias_va: 0x5_0000,
        target_va: 0x1_0000,
        alias_len: 64,
    };
    let make_cbuf = |a: u64, b: u64| {
        let mut buf = vec![0u8; 16];
        buf[0..8].copy_from_slice(&a.to_le_bytes());
        buf[8..16].copy_from_slice(&b.to_le_bytes());
        vec![(ShaderStage::Fragment, 0u32, buf)]
    };
    let ssbo_pair = |w0: bool, w1: bool| {
        [
            SsboBinding {
                binding: viberden_shader::ssbo_descriptor_binding(ShaderStage::Fragment, 0),
                cbuf_binding: 0,
                cbuf_byte_offset: 0,
                writable: w0,
                min_byte_range: 4,
                write_extent: viberden_shader::SsboWriteExtent::default(),
            },
            SsboBinding {
                binding: viberden_shader::ssbo_descriptor_binding(ShaderStage::Fragment, 1),
                cbuf_binding: 0,
                cbuf_byte_offset: 8,
                writable: w1,
                min_byte_range: 4,
                write_extent: viberden_shader::SsboWriteExtent::default(),
            },
        ]
    };
    // Cross-VA physical alias (distinct GPU VAs mapping to the same physical page):
    // RW+RW, RW+RO, and RO+RW all fail closed pre-draw (#285 [B1], #286(a))!
    for (a, b, w0, w1) in [
        (0x1_0000u64, 0x5_0000u64, true, true), // Cross-VA physical alias RW+RW
        (0x5_0000, 0x1_0000, true, true),       // Cross-VA physical alias RW+RW reversed
        (0x1_0000, 0x5_0000, true, false),      // Cross-VA physical alias RW+RO
        (0x5_0000, 0x1_0000, false, true),      // Cross-VA physical alias RO+RW
    ] {
        let cbufs = make_cbuf(a, b);
        let ssbos = ssbo_pair(w0, w1);
        assert_eq!(
            fetch_all_draw_ssbos(&[], &ssbos, &cbufs, 16, &mut bus),
            Err(GpuExecError::UnsupportedOp {
                op: "maxwell3d_ssbo_overlapping_writable_alias"
            })
        );
        assert_eq!(bus.inner.read_bytes(0x1_0000, 64), initial_page);
    }
    // Same/overlapping GPU VA RW+RW, RW+RO, RO+RW coalesce into a single shared backing (#286(a)).
    for (a, b, w0, w1) in [
        (0x1_0000u64, 0x1_0000u64, true, true),
        (0x1_0000, 0x1_0004, true, true),
        (0x1_0004, 0x1_0000, true, true),
        (0x1_0000, 0x1_0004, true, false),
        (0x1_0000, 0x1_0004, false, true),
    ] {
        let cbufs = make_cbuf(a, b);
        let ssbos = ssbo_pair(w0, w1);
        let (_, writebacks, _, _) =
            fetch_all_draw_ssbos(&[], &ssbos, &cbufs, 16, &mut bus).unwrap();
        assert_eq!(writebacks.len(), 1);
        assert_eq!(bus.inner.read_bytes(0x1_0000, 64), initial_page);
    }
    // RO+RO overlapping (same-VA and cross-VA) and physically disjoint RW+RW are allowed.
    for (a, b, w0, w1) in [
        (0x1_0000u64, 0x1_0004u64, false, false),
        (0x1_0000, 0x5_0000, false, false),
        (0x1_0000, 0x2_0000, true, true),
    ] {
        let cbufs = make_cbuf(a, b);
        let ssbos = ssbo_pair(w0, w1);
        let (_, _, _, probed) = fetch_all_draw_ssbos(&[], &ssbos, &cbufs, 16, &mut bus).unwrap();
        assert_eq!(probed, 128);
    }

    // 3) #257 [B1]: diff-based writeback preserves concurrent CPU writes on untouched bytes!
    let mut cpu_bus = SparseBus::default();
    cpu_bus.map_zero(0x3_0000, 16);
    let init_words: [u32; 4] = [0x1111_1111, 0x2222_2222, 0x3333_3333, 0x4444_4444];
    let mut init_bytes = Vec::with_capacity(16);
    for w in init_words {
        init_bytes.extend_from_slice(&w.to_le_bytes());
    }
    cpu_bus.write_bytes(0x3_0000, &init_bytes);
    let cbufs = make_cbuf(0x3_0000, 0);
    let ssbo_rw = ssbo_pair(true, false)[0];
    let (slices, writebacks, _, probed_cpu) =
        fetch_all_draw_ssbos(&[], &[ssbo_rw], &cbufs, 16, &mut cpu_bus).unwrap();
    assert_eq!(probed_cpu, 16);

    // After fetch, before writeback: Guest CPU mutates word C (offset 8..12) to C_cpu.
    let c_cpu = 0xCCCC_CCCCu32.to_le_bytes();
    cpu_bus.write_bytes(0x3_0008, &c_cpu);

    // GPU draw modifies ONLY word A (offset 0..4) -> A_gpu (leaving B, C, D equal to upload snapshot).
    let mut gpu_readback = slices[0].2.clone();
    let a_gpu = 0xAAAA_AAAAu32.to_le_bytes();
    gpu_readback[0..4].copy_from_slice(&a_gpu);
    let mut scratch = DrawScratchBuffers::default();
    write_draw_readbacks_to_bus(
        &[],
        &mut [],
        &mut [],
        0,
        0,
        None,
        &writebacks,
        (
            Vec::new(),
            None,
            None,
            vec![(ssbo_rw.binding, gpu_readback)],
        ),
        &mut cpu_bus,
        &mut scratch,
    )
    .unwrap();

    // Word A has A_gpu, word B and D unchanged, and word C_cpu survived 100% intact!
    assert_eq!(cpu_bus.read_bytes(0x3_0000, 4), a_gpu);
    assert_eq!(
        cpu_bus.read_bytes(0x3_0004, 4),
        0x2222_2222u32.to_le_bytes()
    );
    assert_eq!(cpu_bus.read_bytes(0x3_0008, 4), c_cpu);
    assert_eq!(
        cpu_bus.read_bytes(0x3_000C, 4),
        0x4444_4444u32.to_le_bytes()
    );
}

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "multi-step SSBO alias and streaming writeback test"
)]
fn w23_ssbo_predraw_alias_reject_counter_and_disjoint_streaming_writeback() {
    use super::ssbos::record_ssbo_alias_reject;
    use super::surface_io::write_draw_readbacks_to_bus;
    use viberden_shader::SsboBinding;

    let mut sink = VkMaxwell3dSink::new(VkMaxwell3dSinkConfig::default());
    assert_eq!(sink.ssbo_alias_rejects(), 0);
    assert_eq!(sink.ssbo_probed_bytes(), 0);

    let mut inner = SparseBus::default();
    inner.map_zero(0x1_0000, 64);
    inner.map_zero(0x2_0000, 32);
    // #286 [B1] stale-read setup: word0 = 0xAA, word1 = 0x00, rest 0xA5.
    let mut initial_page = [0xA5u8; 64];
    initial_page[0..4].copy_from_slice(&0xAAu32.to_le_bytes());
    initial_page[4..8].copy_from_slice(&0x00u32.to_le_bytes());
    inner.write_bytes(0x1_0000, &initial_page);
    let mut bus = AliasingBus {
        inner,
        alias_va: 0x5_0000,
        target_va: 0x1_0000,
        alias_len: 64,
    };
    let make_cbuf = |a: u64, b: u64| {
        let mut buf = vec![0u8; 16];
        buf[0..8].copy_from_slice(&a.to_le_bytes());
        buf[8..16].copy_from_slice(&b.to_le_bytes());
        vec![(ShaderStage::Fragment, 0u32, buf)]
    };
    let ssbo_pair = |w0: bool, w1: bool| {
        [
            SsboBinding {
                binding: viberden_shader::ssbo_descriptor_binding(ShaderStage::Fragment, 0),
                cbuf_binding: 0,
                cbuf_byte_offset: 0,
                writable: w0,
                min_byte_range: 4,
                write_extent: viberden_shader::SsboWriteExtent::default(),
            },
            SsboBinding {
                binding: viberden_shader::ssbo_descriptor_binding(ShaderStage::Fragment, 1),
                cbuf_binding: 0,
                cbuf_byte_offset: 8,
                writable: w1,
                min_byte_range: 4,
                write_extent: viberden_shader::SsboWriteExtent::default(),
            },
        ]
    };

    // 1) Distinct GPU VAs aliasing the same physical page (RW+RW and RW+RO) fail closed
    //    pre-draw, incrementing BOTH ssbo_alias_rejects() and ssbo_probed_bytes() (#286 [D2])
    //    while leaving guest RAM untouched.
    for (expected_rejects, expected_probed, a, b, w0, w1) in [
        (1u64, 128u64, 0x1_0000u64, 0x5_0000u64, true, true), // Cross-VA RW+RW
        (2, 256, 0x1_0000, 0x5_0000, true, false),            // Cross-VA RW+RO
    ] {
        let err = sink.fetch_draw_ssbos_recorded(
            &[],
            &ssbo_pair(w0, w1),
            None,
            &make_cbuf(a, b),
            None,
            &mut bus,
        );
        assert_eq!(
            err,
            Err(GpuExecError::UnsupportedOp {
                op: "maxwell3d_ssbo_overlapping_writable_alias"
            })
        );
        assert_eq!(sink.ssbo_alias_rejects(), expected_rejects);
        assert_eq!(sink.ssbo_probed_bytes(), expected_probed);
        assert_eq!(bus.inner.read_bytes(0x1_0000, 64), initial_page);
        assert_eq!(bus.inner.read_bytes(0x1_0000, 4), 0xAAu32.to_le_bytes());
        assert_eq!(bus.inner.read_bytes(0x1_0004, 4), 0x00u32.to_le_bytes());
    }

    // 1b) Same/overlapping GPU VA RW+RW and RW+RO coalesce into ONE shared-backing group
    //     (#286(a)) without incrementing ssbo_alias_rejects.
    let coalesced_rw = sink
        .fetch_draw_ssbos_recorded(
            &[],
            &ssbo_pair(true, true),
            None,
            &make_cbuf(0x1_0000, 0x1_0000),
            None,
            &mut bus,
        )
        .unwrap();
    assert_eq!(coalesced_rw.slices.len(), 0);
    assert_eq!(coalesced_rw.shared_groups.len(), 1);
    assert_eq!(coalesced_rw.shared_groups[0].members.len(), 2);
    assert_eq!(coalesced_rw.writebacks.len(), 1);
    assert_eq!(sink.ssbo_alias_rejects(), 2);

    let coalesced_rw_ro = sink
        .fetch_draw_ssbos_recorded(
            &[],
            &ssbo_pair(true, false),
            None,
            &make_cbuf(0x1_0000, 0x1_0004),
            None,
            &mut bus,
        )
        .unwrap();
    assert_eq!(coalesced_rw_ro.slices.len(), 0);
    assert_eq!(coalesced_rw_ro.shared_groups.len(), 1);
    assert_eq!(coalesced_rw_ro.writebacks.len(), 1);
    assert_eq!(sink.ssbo_alias_rejects(), 2);

    // 2) Physically aliased RO+RO succeeds without incrementing ssbo_alias_rejects.
    let ro_fetched = sink
        .fetch_draw_ssbos_recorded(
            &[],
            &ssbo_pair(false, false),
            None,
            &make_cbuf(0x1_0000, 0x5_0000),
            None,
            &mut bus,
        )
        .unwrap();
    assert_eq!(ro_fetched.writebacks.len(), 0);
    assert_eq!(ro_fetched.probed_bytes, 128);
    assert_eq!(sink.ssbo_alias_rejects(), 2);
    assert_eq!(sink.ssbo_probed_bytes(), 640);

    // 3) Disjoint RW+RW (64 B + 32 B) succeeds and streams changed spans cleanly to guest RAM.
    let both_writable = ssbo_pair(true, true);
    let disjoint_fetched = sink
        .fetch_draw_ssbos_recorded(
            &[],
            &both_writable,
            None,
            &make_cbuf(0x1_0000, 0x2_0000),
            None,
            &mut bus,
        )
        .unwrap();
    let (slices, writebacks, probed) = (
        disjoint_fetched.slices,
        disjoint_fetched.writebacks,
        disjoint_fetched.probed_bytes,
    );
    assert_eq!(probed, 96);
    assert_eq!(sink.ssbo_alias_rejects(), 2);
    assert_eq!(sink.ssbo_probed_bytes(), 736);
    let mut rb0 = slices[0].2.to_vec();
    let mut rb1 = slices[1].2.to_vec();
    rb0[0..4].copy_from_slice(&0x1122_3344u32.to_le_bytes());
    rb1[0..4].copy_from_slice(&0x5566_7788u32.to_le_bytes());
    let mut scratch = DrawScratchBuffers::default();
    write_draw_readbacks_to_bus(
        &[],
        &mut [],
        &mut [],
        0,
        0,
        None,
        &writebacks,
        (
            Vec::new(),
            None,
            None,
            vec![
                (both_writable[0].binding, rb0),
                (both_writable[1].binding, rb1),
            ],
        ),
        &mut bus,
        &mut scratch,
    )
    .unwrap();
    assert_eq!(
        bus.inner.read_bytes(0x1_0000, 4),
        0x1122_3344u32.to_le_bytes()
    );
    assert_eq!(
        bus.inner.read_bytes(0x2_0000, 4),
        0x5566_7788u32.to_le_bytes()
    );

    // 4) Non-alias errors do NOT increment ssbo_alias_rejects.
    let mut rejects = 3u64;
    let other_err: Result<(), GpuExecError> =
        Err(GpuExecError::InvalidSurface("maxwell3d_ssbo_writeback_oob"));
    assert!(record_ssbo_alias_reject(other_err, &mut rejects).is_err());
    assert_eq!(rejects, 3);
}

#[test]
fn w26a1_astc_4k_budget_and_texture_decode_cache_coherency() {
    use super::texture_cache::TextureDecodeCache;
    use super::tic::{MAX_ASTC_DECODED_SURFACE_BYTES, check_astc_decoded_limit};
    use viberden_hw_spec::maxwell::TicDescriptor;
    struct CountingBus<'a> {
        inner: &'a mut SparseBus,
        reads: u64,
    }
    impl GpuMemoryBus for CountingBus<'_> {
        fn read_gpu(&mut self, gpu_va: GpuVAddr, dst: &mut [u8]) -> Result<(), GpuExecError> {
            self.reads = self.reads.saturating_add(1);
            self.inner.read_gpu(gpu_va, dst)
        }
        fn write_gpu(&mut self, gpu_va: GpuVAddr, src: &[u8]) -> Result<(), GpuExecError> {
            self.inner.write_gpu(gpu_va, src)
        }
        fn increment_syncpoint(&mut self, id: u32) -> Result<(), GpuExecError> {
            self.inner.increment_syncpoint(id)
        }
        fn timestamp_ns(&self) -> u64 {
            self.inner.timestamp_ns()
        }
    }

    // 4K RGBA8 = 4096 * 4096 * 4 = 64 MiB fits within 128 MiB ASTC decode budget (#292 [D1]).
    assert_eq!(MAX_ASTC_DECODED_SURFACE_BYTES, 128 * 1024 * 1024);
    assert!(check_astc_decoded_limit(64 * 1024 * 1024).is_ok());
    assert!(check_astc_decoded_limit(MAX_ASTC_DECODED_SURFACE_BYTES).is_ok());
    assert!(matches!(
        check_astc_decoded_limit(MAX_ASTC_DECODED_SURFACE_BYTES + 1),
        Err(GpuExecError::LimitExceeded {
            field: "max_astc_decoded_bytes",
            ..
        })
    ));

    // TextureDecodeCache: miss -> hit on identical guest bytes -> miss on guest RAM mutation.
    let mut bus = SparseBus::default();
    let tex_va = 0x0040_0000u64;
    let mut raw_pixels = vec![0u8; 64];
    raw_pixels[0..4].copy_from_slice(&[10, 20, 30, 255]);
    bus.write_bytes(tex_va, &raw_pixels);

    let header_words = make_tic_a8b8g8r8(tex_va, 4, 2, false, 32, 1);
    let tic = TicDescriptor::decode(header_words).unwrap();

    let mut cache = TextureDecodeCache::default();
    let mut scratch = DrawScratchBuffers::default();
    // Wrap SparseBus to count read_gpu calls: miss, hit, and invalidation MUST each issue
    // exactly 1 guest RAM read (zero redundant read, zero TOCTOU stale-pixel race).
    let mut cbus = CountingBus {
        inner: &mut bus,
        reads: 0,
    };
    let first = cache
        .get_or_decode(&tic, header_words, &mut cbus, &mut scratch)
        .unwrap();
    assert_eq!(cbus.reads, 1);
    assert_eq!(cache.misses, 1);
    assert_eq!(cache.hits, 0);
    assert_eq!(&first.pixels[0..4], &[10, 20, 30, 255]);

    let second = cache
        .get_or_decode(&tic, header_words, &mut cbus, &mut scratch)
        .unwrap();
    assert_eq!(cbus.reads, 2);
    assert_eq!(cache.misses, 1);
    assert_eq!(cache.hits, 1);
    assert!(std::sync::Arc::ptr_eq(&second.pixels, &first.pixels));
    assert_eq!(second.pixels, first.pixels);

    // Mutate 1 single byte in guest RAM -> cache MUST detect content_hash change on the
    // single read and decode fresh pixels (zero stale data, zero second read!).
    raw_pixels[0] = 200;
    cbus.inner.write_bytes(tex_va, &raw_pixels);
    let third = cache
        .get_or_decode(&tic, header_words, &mut cbus, &mut scratch)
        .unwrap();
    assert_eq!(cbus.reads, 3);
    assert_eq!(cache.misses, 2);
    assert_eq!(cache.hits, 1);
    assert!(!std::sync::Arc::ptr_eq(&third.pixels, &first.pixels));
    assert_eq!(&third.pixels[0..4], &[200, 20, 30, 255]);

    // Constant + footprint/read_and_hash_guest_bytes boundary + entry/byte-budget eviction guards.
    assert_eq!(MAX_CACHEABLE_TEXTURE_BYTES, 128 * 1024 * 1024);
    assert!(!is_cacheable_texture_footprint(0));
    assert!(is_cacheable_texture_footprint(MAX_CACHEABLE_TEXTURE_BYTES));
    assert!(!is_cacheable_texture_footprint(
        MAX_CACHEABLE_TEXTURE_BYTES + 1
    ));
    assert!(!session_needs_recreate_for_samples(
        crate::Maxwell3dSampleCount::S1,
        crate::Maxwell3dSampleCount::S1
    ));
    assert!(session_needs_recreate_for_samples(
        crate::Maxwell3dSampleCount::S1,
        crate::Maxwell3dSampleCount::S4
    ));
    assert_eq!(
        TextureDecodeCache::read_and_hash_guest_bytes(
            GpuVAddr::new(tex_va),
            0,
            false,
            &mut bus,
            &mut scratch,
        ),
        None
    );
    assert_eq!(
        TextureDecodeCache::read_and_hash_guest_bytes(
            GpuVAddr::new(tex_va),
            (MAX_CACHEABLE_TEXTURE_BYTES as u64) + 1,
            false,
            &mut bus,
            &mut scratch,
        ),
        None
    );
    // Snapshot reader OOB bounds fail closed.
    let mut oob_dst = [0u8; 4];
    assert!(read_from_snapshot(0x1000, &[0u8; 8], GpuVAddr::new(0x0FF8), &mut oob_dst).is_err());
    assert!(read_from_snapshot(0x1000, &[0u8; 8], GpuVAddr::new(0x1006), &mut oob_dst).is_err());
    // Byte-budget eviction: pre-bias total_bytes to the budget so inserting a 32-byte entry
    // collects the existing entry.
    let expected = usize::try_from(cache.budget.expected).unwrap();
    let tex_va2 = 0x0041_0000u64;
    bus.write_bytes(tex_va2, &raw_pixels);
    let header2 = make_tic_a8b8g8r8(tex_va2, 4, 2, false, 32, 1);
    let tic2 = TicDescriptor::decode(header2).unwrap();
    cache.total_bytes = expected;
    let _ = cache
        .get_or_decode(&tic2, header2, &mut bus, &mut scratch)
        .unwrap();
    assert_eq!(cache.entries.len(), 1);
    // Exact budget fit (total_bytes + 32 == expected) MUST NOT evict.
    let tex_va3 = 0x0042_0000u64;
    bus.write_bytes(tex_va3, &raw_pixels);
    let header3 = make_tic_a8b8g8r8(tex_va3, 4, 2, false, 32, 1);
    let tic3 = TicDescriptor::decode(header3).unwrap();
    cache.total_bytes = expected - 32;
    let _ = cache
        .get_or_decode(&tic3, header3, &mut bus, &mut scratch)
        .unwrap();
    assert_eq!(cache.entries.len(), 2);
    // No entry-count cap: a bindless heap keeps thousands of small textures cached at once.
    cache.total_bytes = 0;
    for i in 0..=256u64 {
        let va_i = 0x0050_0000u64 + (i * 64);
        bus.write_bytes(va_i, &raw_pixels);
        let hdr_i = make_tic_a8b8g8r8(va_i, 4, 2, false, 32, 1);
        let tic_i = TicDescriptor::decode(hdr_i).unwrap();
        let _ = cache
            .get_or_decode(&tic_i, hdr_i, &mut bus, &mut scratch)
            .unwrap();
    }
    assert_eq!(cache.entries.len(), 2 + 257);

    // VkMaxwell3dSink texture cache telemetry getters start at 0 and reflect cache state.
    let mut sink = VkMaxwell3dSink::new(VkMaxwell3dSinkConfig::default());
    assert_eq!(sink.texture_cache_hits(), 0);
    assert_eq!(sink.texture_cache_misses(), 0);
    sink.texture_cache.hits = 7;
    sink.texture_cache.misses = 3;
    assert_eq!(sink.texture_cache_hits(), 7);
    assert_eq!(sink.texture_cache_misses(), 3);
}

#[test]
#[expect(clippy::too_many_lines, reason = "covers each guard with one fixture")]
fn w26a1_d3_msaa_mode_and_patches_topology_guards() {
    use super::state::resolve_msaa_sample_count;
    use crate::Maxwell3dSampleCount;

    assert_eq!(map_maxwell_topology(0xE), Ok(Maxwell3dTopology::Patches));
    assert_eq!(
        resolve_msaa_sample_count(0, &[MaxwellRtFormat::A8B8G8R8Unorm]),
        Ok(Maxwell3dSampleCount::S1)
    );
    assert_eq!(
        resolve_msaa_sample_count(1, &[MaxwellRtFormat::A8B8G8R8Unorm]),
        Ok(Maxwell3dSampleCount::S2)
    );
    assert_eq!(
        resolve_msaa_sample_count(2, &[MaxwellRtFormat::A8B8G8R8Unorm]),
        Ok(Maxwell3dSampleCount::S4)
    );
    assert_eq!(
        resolve_msaa_sample_count(4, &[MaxwellRtFormat::A8B8G8R8Unorm]),
        Ok(Maxwell3dSampleCount::S8)
    );
    // Reserved MSAA mode 7 fails closed (#304 [D3]).
    assert_eq!(
        resolve_msaa_sample_count(7, &[MaxwellRtFormat::A8B8G8R8Unorm]),
        Err(GpuExecError::UnsupportedOp {
            op: "maxwell3d_msaa_mode_reserved"
        })
    );
    // Multisampled integer RT fails closed.
    assert_eq!(
        resolve_msaa_sample_count(2, &[MaxwellRtFormat::R32Uint]),
        Err(GpuExecError::UnsupportedOp {
            op: "maxwell3d_msaa_integer_rt"
        })
    );

    // Worker shared-SSBO & tessellation-stage mapping helpers + coalesced SSBO edge cases.
    let owned_groups = [OwnedSharedSsboGroup {
        readback_binding: 42,
        writable: true,
        bytes: vec![1, 2, 3, 4],
        members: vec![(ShaderStage::Fragment, 42, 0, 4)],
    }];
    let mapped = map_worker_shared_ssbos(&owned_groups);
    assert_eq!(mapped.len(), 1);
    assert_eq!(mapped[0].readback_binding, 42);
    assert_eq!(mapped[0].bytes, &[1, 2, 3, 4]);

    let tess =
        worker_tess_stages(Some(&[1u8; 80]), Some(&[2u8; 80])).expect("TCS+TES pair must map");
    assert_eq!(tess.tcs_bytecode[0], 1);
    assert_eq!(tess.tes_bytecode[0], 2);
    assert!(worker_tess_stages(Some(&[1u8; 80]), None).is_none());

    // validate_coalesced_ssbo_span exact MAX_SSBO_BIND_RANGE boundary.
    assert_eq!(
        validate_coalesced_ssbo_span(MAX_SSBO_BIND_RANGE).unwrap(),
        usize::try_from(MAX_SSBO_BIND_RANGE).unwrap()
    );
    assert!(validate_coalesced_ssbo_span(MAX_SSBO_BIND_RANGE + 1).is_err());

    // coalesce_overlapping_va_ssbos: adjacent [0x1000..0x1010] & [0x1010..0x1020] stay disjoint;
    // overlapping RO (binding 10) + RW (binding 11) picks RW binding 11 as readback_binding!
    let mut bus = SparseBus::default();
    bus.map_zero(0x1_0000, 64);
    let mk_range = |va: u64, len: u64| {
        viberden_gpu_core::GpuVAddrRange::new(GpuVAddr::new(va), ByteLen::new(len)).unwrap()
    };
    let adj_acc = StageSsboAcc {
        dirty_spans: Vec::new(),
        null_slices: Vec::new(),
        slices: vec![
            (ShaderStage::Fragment, 10, vec![0u8; 16].into()),
            (ShaderStage::Fragment, 11, vec![0u8; 16].into()),
        ],
        writebacks: vec![
            SsboWritebackEntry {
                binding: 10,
                guest_va: GpuVAddr::new(0x1_0000),
                sub_offset: 0,
                upload_logical: vec![0u8; 16],
            },
            SsboWritebackEntry {
                binding: 11,
                guest_va: GpuVAddr::new(0x1_0010),
                sub_offset: 0,
                upload_logical: vec![0u8; 16],
            },
        ],
        ranges: vec![
            (mk_range(0x1_0000, 16), true),
            (mk_range(0x1_0010, 16), true),
        ],
        min_ends: Vec::new(),
        any_cap_hit: false,
        probed_bytes: 32,
    };
    let adj = super::ssbos::coalesce_overlapping_va_ssbos(adj_acc, &mut bus, None).unwrap();
    assert_eq!(adj.shared_groups.len(), 0);
    assert_eq!(adj.writebacks.len(), 2);

    // [B4]/[D5]: Aligned overlapping RO (0x1_0000..0x1_0020) + RW (0x1_0010..0x1_0030)
    // picks RW binding 11 and preserves min_logical_va = 0x1_0010 (sub_offset = 16)!
    let ro_rw_acc = StageSsboAcc {
        dirty_spans: Vec::new(),
        null_slices: Vec::new(),
        slices: vec![
            (ShaderStage::Fragment, 10, vec![0u8; 32].into()),
            (ShaderStage::Fragment, 11, vec![0u8; 32].into()),
        ],
        writebacks: vec![SsboWritebackEntry {
            binding: 11,
            guest_va: GpuVAddr::new(0x1_0010),
            sub_offset: 0,
            upload_logical: vec![0u8; 32],
        }],
        ranges: vec![
            (mk_range(0x1_0000, 32), false),
            (mk_range(0x1_0010, 32), true),
        ],
        min_ends: Vec::new(),
        any_cap_hit: false,
        probed_bytes: 64,
    };
    let merged = super::ssbos::coalesce_overlapping_va_ssbos(ro_rw_acc, &mut bus, None).unwrap();
    assert_eq!(merged.shared_groups.len(), 1);
    assert_eq!(merged.shared_groups[0].readback_binding, 11);
    assert_eq!(merged.writebacks.len(), 1);
    assert_eq!(merged.writebacks[0].binding, 11);
    assert_eq!(merged.writebacks[0].guest_va, GpuVAddr::new(0x1_0010));
    assert_eq!(merged.writebacks[0].sub_offset, 16);
    assert_eq!(merged.writebacks[0].upload_logical.len(), 32);

    // Overlapping RW (0x1_0000, binding 10) + RW (0x1_0010, binding 11) keeps FIRST writable
    // binding (10) as readback_binding and min_logical_va = 0x1_0000 (sub_offset = 0).
    let dual_writable_acc = StageSsboAcc {
        dirty_spans: Vec::new(),
        null_slices: Vec::new(),
        slices: vec![
            (ShaderStage::Fragment, 10, vec![0u8; 32].into()),
            (ShaderStage::Fragment, 11, vec![0u8; 32].into()),
        ],
        writebacks: vec![
            SsboWritebackEntry {
                binding: 10,
                guest_va: GpuVAddr::new(0x1_0000),
                sub_offset: 0,
                upload_logical: vec![0u8; 32],
            },
            SsboWritebackEntry {
                binding: 11,
                guest_va: GpuVAddr::new(0x1_0010),
                sub_offset: 0,
                upload_logical: vec![0u8; 32],
            },
        ],
        ranges: vec![
            (mk_range(0x1_0000, 32), true),
            (mk_range(0x1_0010, 32), true),
        ],
        min_ends: Vec::new(),
        any_cap_hit: false,
        probed_bytes: 64,
    };
    let merged_rw =
        super::ssbos::coalesce_overlapping_va_ssbos(dual_writable_acc, &mut bus, None).unwrap();
    assert_eq!(merged_rw.shared_groups.len(), 1);
    assert_eq!(merged_rw.shared_groups[0].readback_binding, 10);
    assert_eq!(merged_rw.writebacks.len(), 1);
    assert_eq!(merged_rw.writebacks[0].binding, 10);
    assert_eq!(merged_rw.writebacks[0].guest_va, GpuVAddr::new(0x1_0000));
    assert_eq!(merged_rw.writebacks[0].sub_offset, 0);
}

#[test]
fn w22c_tsc_full_sampler_and_custom_border_fail_closed() {
    use viberden_hw_spec::maxwell::{DepthCompareFunc, TscDescriptor};

    // Full TSC: address_u=Border(3), address_v=MirrorOnceClampToEdge(5), address_w=Wrap(0),
    // compare_enable=1, compare_op=Less(1), max_aniso=3 (6x), mag=Linear(2), min=Linear(2),
    // mipmap=Linear(3), mip_lod_bias=1.5 (+384 in S4.8), min_lod=1.0 (256 in U4.8), max_lod=4.0 (1024),
    // border_color = opaque white [1.0, 1.0, 1.0, 1.0].
    let mut w = [0u32; 8];
    w[0] = 3 | (5 << 3) | (1 << 9) | (1 << 10) | (3 << 20);
    w[1] = 2 | (2 << 4) | (3 << 6) | (384 << 12);
    w[2] = 256 | (1024 << 12);
    w[4] = 1.0_f32.to_bits();
    w[5] = 1.0_f32.to_bits();
    w[6] = 1.0_f32.to_bits();
    w[7] = 1.0_f32.to_bits();
    let tsc = TscDescriptor::decode(w).unwrap();
    let cfg = build_sampler_from_tsc(&tsc).unwrap();
    assert_eq!(cfg.address_u, Maxwell3dAddressMode::ClampToBorder);
    assert_eq!(cfg.address_v, Maxwell3dAddressMode::MirrorClampToEdge);
    assert_eq!(cfg.address_w, Maxwell3dAddressMode::Repeat);
    assert_eq!(
        cfg.mipmap_mode,
        crate::maxwell_3d_state::Maxwell3dMipmapMode::Linear
    );
    assert_eq!(
        cfg.compare_op,
        Some(crate::maxwell_3d_state::CompareOp::Less)
    );
    assert_eq!(cfg.max_anisotropy_bits, 6.0_f32.to_bits());
    assert_eq!(cfg.mip_lod_bias_bits, 1.5_f32.to_bits());
    assert_eq!(cfg.min_lod_bits, 1.0_f32.to_bits());
    assert_eq!(cfg.max_lod_bits, 4.0_f32.to_bits());
    assert_eq!(
        cfg.border_color,
        crate::maxwell_3d_state::Maxwell3dBorderColor::FloatOpaqueWhite
    );

    // [D1] mipmap=Nearest(2) with raw min_lod=0, max_lod=0 preserves [0.0, 0.0] (no 1000.0 override).
    w[1] = 1 | (1 << 4) | (2 << 6);
    w[2] = 0;
    let cfg_zero = build_sampler_from_tsc(&TscDescriptor::decode(w).unwrap()).unwrap();
    assert_eq!(
        cfg_zero.mipmap_mode,
        crate::maxwell_3d_state::Maxwell3dMipmapMode::Nearest
    );
    assert_eq!(cfg_zero.min_lod_bits, 0.0_f32.to_bits());
    assert_eq!(cfg_zero.max_lod_bits, 0.0_f32.to_bits());

    // [B4] mipmap=None(1) with min_lod_clamp > 0 clamps to [0.0, 0.25] (maxLod >= minLod).
    w[1] = 1 | (1 << 4) | (1 << 6);
    w[2] = 512; // min_lod = 2.0, max_lod = 0.0
    let cfg_nomip = build_sampler_from_tsc(&TscDescriptor::decode(w).unwrap()).unwrap();
    assert_eq!(cfg_nomip.min_lod_bits, 0.0_f32.to_bits());
    assert_eq!(cfg_nomip.max_lod_bits, 0.25_f32.to_bits());

    // Custom non-standard border color fails closed when address mode uses ClampToBorder.
    w[4] = 0.5_f32.to_bits();
    let err = build_sampler_from_tsc(&TscDescriptor::decode(w).unwrap()).unwrap_err();
    assert_eq!(
        err,
        GpuExecError::UnsupportedOp {
            op: "maxwell3d_tsc_custom_border_color"
        }
    );

    // Cover all 8 map_tsc_compare_op variants and all 6 map_tsc_max_anisotropy encodings.
    let cmp_pairs = [
        (
            DepthCompareFunc::Never,
            crate::maxwell_3d_state::CompareOp::Never,
        ),
        (
            DepthCompareFunc::Less,
            crate::maxwell_3d_state::CompareOp::Less,
        ),
        (
            DepthCompareFunc::Equal,
            crate::maxwell_3d_state::CompareOp::Equal,
        ),
        (
            DepthCompareFunc::LessEqual,
            crate::maxwell_3d_state::CompareOp::LessOrEqual,
        ),
        (
            DepthCompareFunc::Greater,
            crate::maxwell_3d_state::CompareOp::Greater,
        ),
        (
            DepthCompareFunc::NotEqual,
            crate::maxwell_3d_state::CompareOp::NotEqual,
        ),
        (
            DepthCompareFunc::GreaterEqual,
            crate::maxwell_3d_state::CompareOp::GreaterOrEqual,
        ),
        (
            DepthCompareFunc::Always,
            crate::maxwell_3d_state::CompareOp::Always,
        ),
    ];
    for (func, exp) in cmp_pairs {
        assert_eq!(map_tsc_compare_op(func), exp);
    }
    for (raw, exp) in [
        (0u8, 1.0_f32),
        (1, 2.0),
        (2, 4.0),
        (3, 6.0),
        (4, 8.0),
        (5, 10.0),
        (6, 12.0),
        (7, 16.0),
    ] {
        assert_eq!(map_tsc_max_anisotropy(raw).to_bits(), exp.to_bits());
    }
    // Border mode on address_w alone triggers custom border validation; min_lod > 0 with max_lod == 0 preserves 0.0.
    let mut w_bw = [0u32; 8];
    w_bw[0] = 3 << 6; // address_w = Border
    w_bw[1] = 1 | (1 << 4) | (2 << 6); // mipmap = Nearest
    w_bw[2] = 256; // min_lod = 1.0, max_lod = 0.0
    w_bw[4] = 0.25_f32.to_bits();
    assert!(build_sampler_from_tsc(&TscDescriptor::decode(w_bw).unwrap()).is_err());
    w_bw[4] = 0;
    let cfg_bw = build_sampler_from_tsc(&TscDescriptor::decode(w_bw).unwrap()).unwrap();
    assert_eq!(cfg_bw.max_lod_bits, 1.0_f32.to_bits());
}

#[test]
fn w22c_delta1_b1_b2_tsc_reduction_mirror_once_border_and_tic_geometry() {
    use viberden_hw_spec::maxwell::{TicDescriptor, TscDescriptor};

    // [B1] Varying ONLY w1[11:10] (SamplerReduction): 0=WeightedAverage, 1=Min, 2=Max.
    let mut base = [0u32; 8];
    base[1] = 1 | (1 << 4) | (1 << 6); // mag=Nearest, min=Nearest, mipmap=None, reduction=WeightedAverage(0)
    assert!(build_sampler_from_tsc(&TscDescriptor::decode(base).unwrap()).is_ok());
    for (red_raw, expected) in [
        (1u32, vk::SamplerReductionMode::MIN),
        (2, vk::SamplerReductionMode::MAX),
    ] {
        let mut w = base;
        w[1] |= red_raw << 10;
        let cfg = build_sampler_from_tsc(&TscDescriptor::decode(w).unwrap()).unwrap();
        let info = cfg.reduction_mode_create_info().unwrap();
        assert_eq!(info.reduction_mode, expected);
    }

    // [B1] WrapMode::MirrorOnceBorder (raw = 6) fails closed on U, V, and W independently;
    // MirrorOnceClampToEdge (5) and MirrorOnceClampOgl (7) succeed.
    for shift in [0u32, 3, 6] {
        let mut w_bad = base;
        w_bad[0] = 6u32 << shift;
        assert_eq!(
            build_sampler_from_tsc(&TscDescriptor::decode(w_bad).unwrap()).unwrap_err(),
            GpuExecError::UnsupportedOp {
                op: "maxwell3d_tsc_mirror_once_border_unsupported"
            }
        );
        for ok_mode in [5u32, 7] {
            let mut w_ok = base;
            w_ok[0] = ok_mode << shift;
            assert!(build_sampler_from_tsc(&TscDescriptor::decode(w_ok).unwrap()).is_ok());
        }
    }

    // [B2] Pre-read TIC geometry validation fails closed BEFORE reading guest bytes
    // (empty unmapped SparseBus -> InvalidSurface, NOT UnmappedGpuVa!).
    let mut empty_bus = SparseBus::default();
    let tex_va = 0x5_0000u64;
    // 1) Non-square 4x2 cubemap -> maxwell3d_tex_cube_invalid_geometry
    let bad_cube = make_tic_a8b8g8r8(tex_va, 4, 2, true, 0, 3);
    assert_eq!(
        read_tic_texture_data(&TicDescriptor::decode(bad_cube).unwrap(), &mut empty_bus).err(),
        Some(GpuExecError::InvalidSurface(
            "maxwell3d_tex_cube_invalid_geometry"
        ))
    );
    // 2) 1x1 texture with mip_levels == 2 -> maxwell3d_tex_mip_levels_exceed_extent
    let mut bad_mips = make_tic_a8b8g8r8(tex_va, 1, 1, true, 0, 1);
    bad_mips[3] |= 1 << 28; // max_mip_level = 1
    bad_mips[7] = 1 << 4; // res_max_mip_level = 1
    assert_eq!(
        read_tic_texture_data(&TicDescriptor::decode(bad_mips).unwrap(), &mut empty_bus).err(),
        Some(GpuExecError::InvalidSurface(
            "maxwell3d_tex_mip_levels_exceed_extent"
        ))
    );
    // 3) BC1 (DXT1) on 1D texture fails closed pre-read (#280).
    let mut bc_1d = [0u32; 8];
    bc_1d[0] = 0x24 | (2 << 7) | (2 << 10) | (2 << 13) | (2 << 16); // Dxt1 Unorm
    bc_1d[1] = u32::try_from(tex_va).unwrap();
    bc_1d[2] = 3 << 21; // BlockLinear
    bc_1d[4] = 4 - 1; // width=4, OneD (0) at bits 26:23
    bc_1d[5] = 1 << 31; // height=1, normalized_coords=true
    assert_eq!(
        read_tic_texture_data(&TicDescriptor::decode(bc_1d).unwrap(), &mut empty_bus).err(),
        Some(GpuExecError::InvalidSurface(
            "maxwell3d_tex_bc_on_1d_unsupported"
        ))
    );
    // 4) Non-zero tile_width_in_gobs is supported: it passes geometry and reaches the read.
    let mut tw_tic = make_tic_a8b8g8r8(tex_va, 4, 4, true, 0, 1);
    tw_tic[3] |= 1 << 10;
    assert_eq!(
        read_tic_texture_data(&TicDescriptor::decode(tw_tic).unwrap(), &mut empty_bus).err(),
        Some(GpuExecError::UnmappedGpuVa {
            gpu_va: GpuVAddr::new(tex_va),
            len: ByteLen::new(512)
        })
    );
    // 5) #280 [D5] align_layer_size uses pixel height: BC1 64x64 7 mips bh=3 -> 0x2000.
    let (_, bc1_64_stride) =
        compute_block_linear_mip_layout(64, 64, 1, 4, 4, 8, 3, 0, false, false, 7).unwrap();
    assert_eq!(bc1_64_stride, 0x2000);
    // 6) #280 [D2] sRGB border color coherence: matching passes, mismatched/int fails closed.
    let mut srgb_ok = base;
    srgb_ok[0] = 3 | (1 << 13); // address_u=Border, srgb_conversion=1
    srgb_ok[4..8].copy_from_slice(&[1.0_f32.to_bits(); 4]);
    srgb_ok[2] |= 255 << 24; // srgb_r = 255
    srgb_ok[3] |= (255 << 12) | (255 << 20); // srgb_g = 255, srgb_b = 255
    assert!(build_sampler_from_tsc(&TscDescriptor::decode(srgb_ok).unwrap()).is_ok());
    let mut srgb_black = base;
    srgb_black[0] = 3 | (1 << 13);
    srgb_black[7] = 1.0_f32.to_bits(); // FloatOpaqueBlack + srgb_rgb=[0,0,0]
    assert!(build_sampler_from_tsc(&TscDescriptor::decode(srgb_black).unwrap()).is_ok());
    let mut srgb_mismatch = srgb_ok;
    srgb_mismatch[2] &= !(0xFF << 24); // srgb_r = 0 != 255
    assert_eq!(
        build_sampler_from_tsc(&TscDescriptor::decode(srgb_mismatch).unwrap()).unwrap_err(),
        GpuExecError::UnsupportedOp {
            op: "maxwell3d_tsc_custom_border_color"
        }
    );
    let mut srgb_int = base;
    srgb_int[0] = 3 | (1 << 13);
    srgb_int[7] = 1; // IntOpaqueBlack with srgb_conversion=1 -> fails closed
    assert_eq!(
        build_sampler_from_tsc(&TscDescriptor::decode(srgb_int).unwrap()).unwrap_err(),
        GpuExecError::UnsupportedOp {
            op: "maxwell3d_tsc_custom_border_color"
        }
    );

    // 7) Wave 23A: Block-linear ASTC_2D_4X4 8x8 with 2 mips decodes to RGBA8 UNORM.
    let mut astc_bus = SparseBus::default();
    let astc_va = 0x7_0000u64;
    astc_bus.map_zero(astc_va, 0x1000);
    // Write 4x4 green void-extent block at mip0 block(0,0) (offset 0) and blue at mip1 (offset 512).
    let ve_green: u128 = 0xFFFF_FFFF_FFFF_FDFCu128 | (0xFFFFu128 << 80) | (0xFFFFu128 << 112);
    let ve_blue: u128 = 0xFFFF_FFFF_FFFF_FDFCu128 | (0xFFFFu128 << 96) | (0xFFFFu128 << 112);
    astc_bus.write_bytes(astc_va, &ve_green.to_le_bytes());
    astc_bus.write_bytes(astc_va + 512, &ve_blue.to_le_bytes());
    let mut astc_tic = [0u32; 8];
    astc_tic[0] = 0x40 | (2 << 7) | (2 << 10) | (2 << 13) | (2 << 16); // ASTC_2D_4X4 Unorm
    astc_tic[1] = u32::try_from(astc_va).unwrap();
    astc_tic[2] = 3 << 21; // BlockLinear
    astc_tic[3] = 1 << 28; // max_mip_level = 1
    astc_tic[4] = (8 - 1) | (1 << 23); // width=8, TwoD
    astc_tic[5] = (8 - 1) | (1 << 31); // height=8, normalized=true
    astc_tic[7] = 1 << 4; // res_max_mip_level = 1
    let astc_dec =
        read_tic_texture_data(&TicDescriptor::decode(astc_tic).unwrap(), &mut astc_bus).unwrap();
    assert_eq!(astc_dec.vk_format, vk::Format::R8G8B8A8_UNORM);
    assert!(!astc_dec.is_bc);
    assert_eq!(astc_dec.mip_levels, 2);
    assert_eq!(astc_dec.pixels.len(), (8 * 8 + 4 * 4) * 4);
    assert_eq!(astc_dec.mip_regions[0].buffer_offset, 0);
    assert_eq!(astc_dec.mip_regions[1].buffer_offset, 8 * 8 * 4);
    assert_eq!(&astc_dec.pixels[0..4], &[0, 255, 0, 255]);
    assert_eq!(&astc_dec.pixels[256..260], &[0, 0, 255, 255]);
}

#[test]
fn w22c_b3_b5_b6_b7_d4_block_linear_mip_layout_and_guards() {
    // [B5] AdjustTileSize exact thresholds (non-POT blocks_y = 9, depth = 3, edge cases).
    assert_eq!(adjust_tile_size(0, 8, 16), 0);
    assert_eq!(adjust_tile_size(4, 8, 1), 0);
    assert_eq!(adjust_tile_size(2, 8, 8), 0);
    assert_eq!(adjust_tile_size(2, 8, 9), 1);
    assert_eq!(adjust_tile_size(2, 8, 16), 1);
    assert_eq!(adjust_tile_size(2, 8, 17), 2);
    assert_eq!(adjust_tile_size(2, 1, 1), 0);
    assert_eq!(adjust_tile_size(2, 1, 2), 1);
    assert_eq!(adjust_tile_size(2, 1, 3), 2);
    assert_eq!(adjust_tile_size(6, 8, 1024), 5);

    // [B5] Tegra X1 block-linear mipmap chain reference vectors (Vibeden util.cpp):
    // 1) 1024x1024 A8B8G8R8 bh=2 10 mips == 0x556000
    let (full_1k_mips, full_1k_stride) =
        compute_block_linear_mip_layout(1024, 1024, 1, 1, 1, 4, 2, 0, false, false, 10).unwrap();
    assert_eq!(full_1k_mips.len(), 10);
    assert_eq!(full_1k_stride, 0x0055_6000);
    // 2) 128x128 BC3 bh=2 8 mips == 0x6000
    let (bc3_mips, bc3_stride) =
        compute_block_linear_mip_layout(128, 128, 1, 4, 4, 16, 2, 0, false, false, 8).unwrap();
    assert_eq!(bc3_mips.len(), 8);
    assert_eq!(bc3_stride, 0x6000);
    // 3) Small array 4x4 A8B8G8R8 bh=2 3 mips == 1536 (NOT 2048!)
    let (_, small_arr_stride) =
        compute_block_linear_mip_layout(4, 4, 1, 1, 1, 4, 2, 0, false, false, 3).unwrap();
    assert_eq!(small_arr_stride, 1536);
    // 4) Single-mip (total_mips == 1) preserves bh=2 unshrunk even for 4x4.
    let (single_mips, single_stride) =
        compute_block_linear_mip_layout(4, 4, 1, 1, 1, 4, 2, 0, false, false, 1).unwrap();
    assert_eq!(single_mips[0].height_log2, 2);
    assert_eq!(single_stride, 2048);
    // 5) 1D with tic.height > 1 forces mh = 1 on every mip.
    let (one_d_mips, _) =
        compute_block_linear_mip_layout(16, 64, 1, 1, 1, 4, 1, 0, true, false, 3).unwrap();
    assert!(one_d_mips.iter().all(|m| m.height == 1 && m.blocks_y == 1));
    // 6) 3D with depth = 3 keeps bd = 2 on mip 0.
    let (vol_3d_mips, _) =
        compute_block_linear_mip_layout(8, 8, 3, 1, 1, 4, 0, 2, false, true, 2).unwrap();
    assert_eq!(vol_3d_mips[0].depth_log2, 2);
    assert_eq!(vol_3d_mips[1].depth_log2, 0);

    let mut bus = SparseBus::default();
    let tex_va = 0x5_0000u64;
    bus.map_zero(tex_va, 0x4000);

    // [B7] Pitch texture with mip_levels > 1, array_layers > 1, or is_3d fails closed.
    let mut pitch_mip = make_tic_a8b8g8r8(tex_va, 4, 4, false, 32, 1);
    pitch_mip[3] |= 1 << 28;
    pitch_mip[7] = 1 << 4;
    assert_eq!(
        read_tic_texture_data(
            &viberden_hw_spec::maxwell::TicDescriptor::decode(pitch_mip).unwrap(),
            &mut bus,
        )
        .err(),
        Some(GpuExecError::UnsupportedOp {
            op: "maxwell3d_tic_layout"
        })
    );
    let mut pitch_arr = make_tic_a8b8g8r8(tex_va, 4, 4, false, 32, 5);
    pitch_arr[5] = (4 - 1) | ((2 - 1) << 16) | (1 << 31);
    assert_eq!(
        read_tic_texture_data(
            &viberden_hw_spec::maxwell::TicDescriptor::decode(pitch_arr).unwrap(),
            &mut bus,
        )
        .err(),
        Some(GpuExecError::UnsupportedOp {
            op: "maxwell3d_tic_layout"
        })
    );
    let mut pitch_3d = make_tic_a8b8g8r8(tex_va, 4, 4, false, 32, 2);
    pitch_3d[5] = (4 - 1) | ((2 - 1) << 16) | (1 << 31);
    assert_eq!(
        read_tic_texture_data(
            &viberden_hw_spec::maxwell::TicDescriptor::decode(pitch_3d).unwrap(),
            &mut bus,
        )
        .err(),
        Some(GpuExecError::UnsupportedOp {
            op: "maxwell3d_tic_layout"
        })
    );

    // [B3] Odd-dim D16_UNORM (3x3, 2 mips) aligns mip1 buffer_offset to 4 (20, not 18).
    let mut d16_w = [0u32; 8];
    d16_w[0] = 0x3A | (2 << 7) | (2 << 10) | (2 << 13) | (2 << 16);
    d16_w[1] = u32::try_from(tex_va).unwrap();
    d16_w[2] = 3 << 21;
    d16_w[3] = 1 << 28;
    d16_w[4] = (3 - 1) | (1 << 23);
    d16_w[5] = (3 - 1) | (1 << 31);
    d16_w[7] = 1 << 4;
    let d16_dec = read_tic_texture_data(
        &viberden_hw_spec::maxwell::TicDescriptor::decode(d16_w).unwrap(),
        &mut bus,
    )
    .unwrap();
    assert_eq!(d16_dec.vk_format, vk::Format::D16_UNORM);
    assert_eq!(d16_dec.mip_regions[0].buffer_offset, 0);
    assert_eq!(d16_dec.mip_regions[1].buffer_offset, 20);

    // [D4] res_min_mip_level == res_max_mip_level < max_mip_level selects single mip level 1.
    let mut sub_mip = make_tic_a8b8g8r8(tex_va, 4, 4, true, 0, 1);
    sub_mip[3] |= 2 << 28; // max_mip_level = 2
    sub_mip[7] = 1 | (1 << 4); // res_min_mip_level = 1, res_max_mip_level = 1
    let sub_dec = read_tic_texture_data(
        &viberden_hw_spec::maxwell::TicDescriptor::decode(sub_mip).unwrap(),
        &mut bus,
    )
    .unwrap();
    assert_eq!(sub_dec.mip_levels, 1);
    assert_eq!((sub_dec.width, sub_dec.height), (2, 2));
    // res_min_mip_level > max_mip_level clamps to max_mip_level; Texture2DNoMipmap forces mip_levels = 1.
    let mut bad_mip = make_tic_a8b8g8r8(tex_va, 4, 4, true, 0, 1);
    bad_mip[7] = 2;
    let clamped_mip = read_tic_texture_data(
        &viberden_hw_spec::maxwell::TicDescriptor::decode(bad_mip).unwrap(),
        &mut bus,
    )
    .unwrap();
    assert_eq!(clamped_mip.mip_levels, 1);
    assert_eq!((clamped_mip.width, clamped_mip.height), (4, 4));
    let mut nomip_w = make_tic_a8b8g8r8(tex_va, 4, 4, true, 0, 7);
    nomip_w[3] |= 2 << 28;
    nomip_w[7] = 2 << 4;
    let nomip_dec = read_tic_texture_data(
        &viberden_hw_spec::maxwell::TicDescriptor::decode(nomip_w).unwrap(),
        &mut bus,
    )
    .unwrap();
    assert_eq!(nomip_dec.mip_levels, 1);
}

#[test]
fn w22c_b6_tic_target_mismatch_fails_closed() {
    let mut bus = SparseBus::default();
    let tex_va = 0x5_0000u64;
    bus.map_zero(tex_va, 0x4000);
    // [B6] fetch_maxwell_textures_2d fails closed when TIC target != shader expected target.
    let hdr_pool_va = 0x6_0000u64;
    let smp_pool_va = 0x6_1000u64;
    let cb_va = 0x6_2000u64;
    bus.map_zero(hdr_pool_va, 64);
    bus.map_zero(smp_pool_va, 64);
    bus.map_zero(cb_va, 64);
    let cube_w = make_tic_a8b8g8r8(tex_va, 4, 4, true, 0, 3);
    let cube_bytes: Vec<u8> = cube_w.iter().flat_map(|w| w.to_le_bytes()).collect();
    bus.write_bytes(hdr_pool_va, &cube_bytes);
    let mut tsc_ok = [0u32; 8];
    tsc_ok[1] = 1 | (1 << 4) | (1 << 6);
    let tsc_bytes: Vec<u8> = tsc_ok.iter().flat_map(|w| w.to_le_bytes()).collect();
    bus.write_bytes(smp_pool_va, &tsc_bytes);
    let fallback_textures = fetch_maxwell_textures_2d(
        ShaderStage::Fragment,
        &[viberden_shader::Texture2dBinding {
            binding: viberden_shader::texture_2d_descriptor_binding(ShaderStage::Fragment, 0),
            cbuf_binding: Some(0),
            cbuf_byte_offset: 0,
            target: TexTarget::Color2D,
            query_only: false,
        }],
        &[Some(Maxwell3dConstBufferBinding {
            address: GpuVAddr::new(cb_va),
            size: 64,
        })],
        0,
        true,
        Maxwell3dDescriptorPool {
            address: GpuVAddr::new(hdr_pool_va),
            limit: 1,
        },
        Maxwell3dDescriptorPool {
            address: GpuVAddr::new(smp_pool_va),
            limit: 1,
        },
        &mut bus,
    )
    .unwrap();
    assert_eq!(fallback_textures.len(), 1);
    assert_eq!(fallback_textures[0].width, 1);
    assert_eq!(fallback_textures[0].height, 1);
    assert_eq!(fallback_textures[0].pixels.as_ref(), &[0, 0, 0, 0]);
}

#[test]
fn w22c_tic_mipmaps_bc1_array_cube_3d_swizzle_and_unnorm_mask() {
    assert_eq!(ceil_div_u32(0, 4), 0);
    assert_eq!(ceil_div_u32(1, 4), 1);
    assert_eq!(ceil_div_u32(4, 4), 1);
    assert_eq!(ceil_div_u32(5, 4), 2);
    assert_eq!(ceil_div_u32(7, 1), 7);

    // Block-linear BC1 (DXT1, fmt=0x24) 8x8 with 2 mip levels (8x8 = 2x2 blocks, 4x4 = 1x1 block)
    // + swizzle [G, B, A, One] + normalized_coords = false.
    let mut bus = SparseBus::default();
    let tex_va = 0x5_0000u64;
    bus.map_zero(tex_va, 0x4000);
    let mut tic_w = [0u32; 8];
    // word0: fmt=0x24 (Dxt1), r/g/b/a=Unorm(2), swizzle x=G(3), y=B(4), z=A(5), w=OneFloat(7)
    tic_w[0] = 0x24
        | (2 << 7)
        | (2 << 10)
        | (2 << 13)
        | (2 << 16)
        | (3 << 19)
        | (4 << 22)
        | (5 << 25)
        | (7 << 28);
    tic_w[1] = u32::try_from(tex_va).unwrap();
    tic_w[2] = 3 << 21; // BlockLinear (header_version = 3)
    tic_w[3] = 1 << 28; // max_mip_level = 1 (bits 31:28)
    tic_w[4] = (8 - 1) | (1 << 23); // width=8, TwoD (1) at bits 26:23
    tic_w[5] = 8 - 1; // height=8, depth=1, normalized_coords=false (bit 31 = 0)
    tic_w[7] = 1 << 4; // res_max_mip_level = 1
    let tic = viberden_hw_spec::maxwell::TicDescriptor::decode(tic_w).unwrap();
    assert!(!tic.normalized_coords);
    let dec = read_tic_texture_data(&tic, &mut bus).unwrap();
    assert_eq!(dec.vk_format, vk::Format::BC1_RGBA_UNORM_BLOCK);
    assert!(dec.is_bc);
    assert_eq!(dec.mip_levels, 2);
    assert_eq!(dec.mip_regions.len(), 2);
    assert_eq!(dec.mip_regions[0].width, 8);
    assert_eq!(dec.mip_regions[1].width, 4);
    // mip0: 2*2*8 = 32 bytes; mip1: 1*1*8 = 8 bytes -> total 40 bytes.
    assert_eq!(dec.pixels.len(), 40);
    assert_eq!(
        dec.swizzle,
        [
            vk::ComponentSwizzle::G,
            vk::ComponentSwizzle::B,
            vk::ComponentSwizzle::A,
            vk::ComponentSwizzle::ONE,
        ]
    );

    // Cubemap (6 layers, tex_type=3 at w4[26:23]) decodes cleanly.
    let mut cube_w = tic_w;
    cube_w[3] = 0; // max_mip_level = 0
    cube_w[4] = (4 - 1) | (3 << 23); // width=4, Cubemap (3)
    cube_w[5] = (4 - 1) | (1 << 31); // height=4, normalized_coords=true
    cube_w[7] = 0;
    let cube_dec = read_tic_texture_data(
        &viberden_hw_spec::maxwell::TicDescriptor::decode(cube_w).unwrap(),
        &mut bus,
    )
    .unwrap();
    assert_eq!(cube_dec.target, TexTarget::ColorCube);
    assert_eq!(cube_dec.array_layers, 6);
    assert_eq!(cube_dec.pixels.len(), 6 * 8);

    // 3D texture (tex_type=2, 4x4x4 RGBA8, 2 mips, res_min_mip=1, res_max_mip=1) -> 2x2x2 = 32 bytes.
    let mut tex3d_w = make_tic_a8b8g8r8(tex_va, 4, 4, true, 0, 2);
    tex3d_w[3] |= (1 << 28) | (1 << 6); // max_mip_level=1, block_depth_log2=1
    tex3d_w[5] = (4 - 1) | ((4 - 1) << 16) | (1 << 31); // height=4, depth=4
    tex3d_w[7] = 1 | (1 << 4); // res_min_mip=1, res_max_mip=1
    let d3 = read_tic_texture_data(
        &viberden_hw_spec::maxwell::TicDescriptor::decode(tex3d_w).unwrap(),
        &mut bus,
    )
    .unwrap();
    assert_eq!(d3.target, TexTarget::Color3D);
    assert_eq!((d3.width, d3.height, d3.depth), (2, 2, 2));
    assert_eq!(d3.pixels.len(), 2 * 2 * 2 * 4);

    // Multi-layer Array2D (block_height_log2=2 -> gob_block=2048, mip0 foot=512 -> layer_stride=2048):
    // layer 0 has 0xAA, layer 1 at +2048 has 0xBB. Tests both array_layers > 1 and base_layer > 0!
    bus.write_bytes(tex_va, &[0xAAu8; 4]);
    bus.write_bytes(tex_va + 2048, &[0xBBu8; 4]);
    let mut arr_w = make_tic_a8b8g8r8(tex_va, 4, 4, true, 2, 5); // TwoDArray (5), block_h=2
    arr_w[5] = (4 - 1) | ((2 - 1) << 16) | (1 << 31); // height=4, depth(layers)=2
    let arr_dec = read_tic_texture_data(
        &viberden_hw_spec::maxwell::TicDescriptor::decode(arr_w).unwrap(),
        &mut bus,
    )
    .unwrap();
    assert_eq!(arr_dec.array_layers, 2);
    assert_eq!(arr_dec.pixels[0], 0xAA);
    assert_eq!(arr_dec.pixels[64], 0xBB);

    // A single-layer view with base_layer=1 (w4[18:16] = 1): the TIC address already names the
    // view's first layer, so base_layer is not added again. Address +2048 reads layer 1 (0xBB)...
    let mut bl1_w = make_tic_a8b8g8r8(tex_va + 2048, 4, 4, true, 2, 5);
    bl1_w[4] |= 1 << 16; // base_layer = 1
    bl1_w[5] = (4 - 1) | (1 << 31); // depth(layers)=1
    let bl1_dec = read_tic_texture_data(
        &viberden_hw_spec::maxwell::TicDescriptor::decode(bl1_w).unwrap(),
        &mut bus,
    )
    .unwrap();
    assert_eq!(bl1_dec.array_layers, 1);
    assert_eq!(bl1_dec.pixels[0], 0xBB);
    // ...and the same base_layer=1 view at the image base reads 0xAA, not base + 1*layer_stride.
    let mut bl1_base_w = make_tic_a8b8g8r8(tex_va, 4, 4, true, 2, 5);
    bl1_base_w[4] |= 1 << 16;
    bl1_base_w[5] = (4 - 1) | (1 << 31);
    let bl1_base_dec = read_tic_texture_data(
        &viberden_hw_spec::maxwell::TicDescriptor::decode(bl1_base_w).unwrap(),
        &mut bus,
    )
    .unwrap();
    assert_eq!(bl1_base_dec.pixels[0], 0xAA);

    // compute_unnormalized_tex_masks tracks VS/FS bits and ignores normalized / slot >= 128.
    let make_tex = |stage, slot, normalized_coords| DecodedTexture2d {
        is_texel_buffer: false,
        stage,
        slot,
        format: viberden_gpu_core::PixelFormat::Rgba8Unorm,
        width: 1,
        height: 1,
        depth: 1,
        array_layers: 1,
        mip_levels: 1,
        target: TexTarget::Color2D,
        vk_format: vk::Format::R8G8B8A8_UNORM,
        is_bc: false,
        aspect: vk::ImageAspectFlags::COLOR,
        swizzle: [vk::ComponentSwizzle::IDENTITY; 4],
        sampler: Maxwell3dSamplerConfig::default(),
        mip_regions: std::sync::Arc::from([]),
        pixels: std::sync::Arc::from([]),
        guest_range: None,
        guest_ranges: std::sync::Arc::from([]),
        content_id: 0,
        astc_gpu_block_dims: None,
        normalized_coords,
    };
    let (vs_m, fs_m) = compute_unnormalized_tex_masks(&[
        make_tex(ShaderStage::Vertex, 2, false),
        make_tex(ShaderStage::Vertex, 3, true),
        make_tex(ShaderStage::Fragment, 0, false),
        make_tex(ShaderStage::Fragment, 128, false),
    ]);
    assert_eq!(vs_m, 1u128 << 2);
    assert_eq!(fs_m, 1u128 << 0);
}

#[test]
fn rtx_w22b_sink_draw_ssbo_red_and_depth_fallback_sync() {
    // Closes Wave 22B [D1] (post-draw depth_fallback_logs sync) and [D2] (live VkMaxwell3dSink::draw
    // with SSBO RED.E.ADD.U32 writeback on emulated D24 + mandated_early_z).
    let mut bus = SparseBus::default();
    let mut exec = MaxwellChannelExecutor::new(
        ChannelHandle::from_raw_parts(1, 31).unwrap(),
        GpuExecLimits::default(),
    )
    .unwrap();
    let mut sink = VkMaxwell3dSink::new_with_d24_unorm_s8(
        VkMaxwell3dSinkConfig {
            policies: PolicySet::resolve(&[], None).effective,
            validation: true,
            device_name_filter: None,
            ..VkMaxwell3dSinkConfig::default()
        },
        false,
    );

    let (rt_va, zeta_va, prog_va, vb_va, cb_va, ssbo_va) = (
        0x0010_0000u64,
        0x0020_0000u64,
        0x0030_0000u64,
        0x0040_0000u64,
        0x0041_0000u64,
        0x0042_0000u64,
    );
    bus.map_zero(rt_va, 4 * 4 * 4);
    bus.map_zero(zeta_va, 4 * 4 * 4);
    bus.map_zero(ssbo_va, 64);

    let mut cb_bytes = [0u8; 16];
    cb_bytes[0..8].copy_from_slice(&ssbo_va.to_le_bytes());
    bus.write_bytes(cb_va, &cb_bytes);

    // Fullscreen triangle at z = 0.25 (< cleared depth 0.5).
    let mut vb_bytes = Vec::new();
    for (x, y, z, w) in [
        (-1.0_f32, -1.0_f32, 0.25_f32, 1.0_f32),
        (3.0_f32, -1.0_f32, 0.25_f32, 1.0_f32),
        (-1.0_f32, 3.0_f32, 0.25_f32, 1.0_f32),
    ] {
        for f in [x, y, z, w] {
            vb_bytes.extend_from_slice(&f.to_le_bytes());
        }
    }
    bus.write_bytes(vb_va, &vb_bytes);

    let vs = build_shader_stream(
        MaxwellHeader::synthetic_vertex(&[(0, 0xF)], 0xF, &[]),
        &[enc_ald(0, 0x80, 3), enc_ast(0, 0x70, 3), enc_exit()],
    );
    // Exact amberlith stencil RED.E.ADD.U32 [R0], R2 (0xebf9000000070002)
    let ldc64_r0 = (0xEF90u64 << 48) | (5u64 << 48) | (7u64 << 16) | (255u64 << 8);
    let red_e_add_u32: u64 = 0xEBF9_0000_0007_0002;
    let fs = build_shader_stream(
        MaxwellHeader::synthetic_fragment(&[], 0xF, false),
        &[
            ldc64_r0,
            enc_mov32i(2, 1),
            red_e_add_u32,
            enc_mov32i(0, 1.0_f32.to_bits()),
            enc_mov32i(1, 0.0_f32.to_bits()),
            enc_mov32i(2, 0.0_f32.to_bits()),
            enc_mov32i(3, 1.0_f32.to_bits()),
            enc_exit(),
        ],
    );
    bus.write_bytes(prog_va, &vs);
    bus.write_bytes(prog_va + 0x400, &fs);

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
    push_programs_and_vb(&mut pb, prog_va, 0, 0x400, vb_va, vb_bytes.len(), 16);
    push_one(&mut pb, maxwell3d_reg::COLOR_MASK_BASE, 0x1111);
    push_one(
        &mut pb,
        maxwell3d_reg::VERTEX_ATTRIB_FORMAT_BASE,
        (7 << 27) | (0x01 << 21),
    );
    push_one(&mut pb, maxwell3d_reg::CLEAR_DEPTH, 0.5_f32.to_bits());
    push_one(&mut pb, maxwell3d_reg::CLEAR_SURFACE, 0x3D);
    push_one(&mut pb, maxwell3d_reg::DEPTH_TEST_ENABLE, 1);
    push_one(&mut pb, maxwell3d_reg::DEPTH_WRITE_ENABLE, 1);
    push_one(&mut pb, maxwell3d_reg::DEPTH_TEST_FUNC, 0x201); // Less
    push_one(&mut pb, maxwell3d_reg::MANDATED_EARLY_Z, 1);
    push_inc(
        &mut pb,
        maxwell3d_reg::CONST_BUFFER_SIZE,
        &[16, 0, u32::try_from(cb_va).unwrap()],
    );
    push_one(
        &mut pb,
        maxwell3d_reg::BIND_GROUPS_BASE
            + 4 * maxwell3d_reg::BIND_GROUP_STRIDE
            + maxwell3d_reg::BIND_GROUP_CB_OFFSET,
        1,
    );
    push_one(&mut pb, maxwell3d_reg::DRAW_BEGIN, 4);
    push_one(&mut pb, maxwell3d_reg::VERTEX_BUFFER_FIRST, 0);
    push_one(&mut pb, maxwell3d_reg::VERTEX_BUFFER_COUNT, 3);
    push_one(&mut pb, maxwell3d_reg::DRAW_END, 0);

    let pb_va = 0x0050_0000u64;
    bus.write_words(pb_va, &pb);
    exec.submit_gpfifo_with_3d_sink(
        WorkSeq::new(1),
        &[make_gpfifo_entry(pb_va, pb.len())],
        &mut bus,
        &mut sink,
    )
    .unwrap();

    let mut counter_bytes = [0u8; 4];
    bus.read_gpu(GpuVAddr::new(ssbo_va), &mut counter_bytes)
        .unwrap();
    assert_eq!(u32::from_le_bytes(counter_bytes), 16);
    assert_eq!(sink.ssbo_probed_bytes(), 64);
    assert_eq!(sink.ssbo_alias_rejects(), 0);
    let logs = sink.depth_fallback_logs();
    assert!(
        logs.iter()
            .any(|l| l == crate::maxwell_3d::DEPTH_FALLBACK_D24_VIA_D32_LOG)
    );
    assert!(
        logs.iter()
            .any(|l| l == crate::maxwell_3d::DEPTH_FALLBACK_D24_EARLY_Z_UNQUANTIZED_LOG)
    );
    let report = sink.finish().unwrap();
    assert_eq!(report.error_count, 0);
    assert_eq!(report.warning_count, 0);
}

#[test]
fn w22c_d2_d5_clamp_linear_border_mirror_once_and_monotonic_depth_logs() {
    use viberden_hw_spec::maxwell::TscDescriptor;

    // [D2] WrapMode::Clamp (4) under Nearest (mag=1, min=1) -> ClampToEdge, does NOT validate border color.
    let mut w_nearest = [0u32; 8];
    w_nearest[0] = 4; // address_u = Clamp(4), v/w = Wrap(0)
    w_nearest[1] = 1 | (1 << 4) | (1 << 6); // mag=Nearest(1), min=Nearest(1), mip=None(1)
    w_nearest[4] = 0.25_f32.to_bits(); // custom border ignored when uses_border=false
    let tsc_nearest = TscDescriptor::decode(w_nearest).unwrap();
    let cfg_nearest = build_sampler_from_tsc(&tsc_nearest).unwrap();
    assert_eq!(cfg_nearest.address_u, Maxwell3dAddressMode::ClampToEdge);

    // [D2] WrapMode::Clamp (4) under mag_filter=Linear -> ClampToBorder + validates border color!
    let mut w_linear = w_nearest;
    w_linear[1] = 2 | (1 << 4) | (1 << 6); // mag=Linear(2), min=Nearest(1), mip=None(1)
    let tsc_linear_custom = TscDescriptor::decode(w_linear).unwrap();
    assert_eq!(
        build_sampler_from_tsc(&tsc_linear_custom),
        Err(GpuExecError::UnsupportedOp {
            op: "maxwell3d_tsc_custom_border_color"
        })
    );
    w_linear[4] = 0.0_f32.to_bits(); // standard transparent black passes
    let tsc_linear_ok = TscDescriptor::decode(w_linear).unwrap();
    let cfg_linear = build_sampler_from_tsc(&tsc_linear_ok).unwrap();
    assert_eq!(cfg_linear.address_u, Maxwell3dAddressMode::ClampToBorder);

    // When mag_filter=Nearest and only min_filter=Linear, WrapMode::Clamp stays ClampToEdge:
    let mut w_min_linear = w_linear;
    w_min_linear[1] = 1 | (2 << 4) | (1 << 6); // mag=Nearest(1), min=Linear(2), mip=None(1)
    let tsc_min_linear = TscDescriptor::decode(w_min_linear).unwrap();
    assert_eq!(
        build_sampler_from_tsc(&tsc_min_linear).unwrap().address_u,
        Maxwell3dAddressMode::ClampToEdge
    );

    // MirrorOnceBorder (6) stays fail-closed per Wave 22C Delta-1 (c3df890).
    let mut w_mob = [0u32; 8];
    w_mob[0] = 6 << 3; // address_v = MirrorOnceBorder(6)
    w_mob[1] = 1 | (1 << 4) | (1 << 6); // Nearest, mip=None(1)
    let tsc_mob = TscDescriptor::decode(w_mob).unwrap();
    assert_eq!(
        build_sampler_from_tsc(&tsc_mob),
        Err(GpuExecError::UnsupportedOp {
            op: "maxwell3d_tsc_mirror_once_border_unsupported"
        })
    );

    // [D5] merge_depth_fallback_logs is monotonic and deduplicated across session recreations.
    let mut merged = vec![String::from("log_a"), String::from("log_b")];
    merge_depth_fallback_logs(&mut merged, &[String::from("log_b")]);
    assert_eq!(merged, vec!["log_a", "log_b"]);
    merge_depth_fallback_logs(&mut merged, &[String::from("log_a"), String::from("log_c")]);
    assert_eq!(merged, vec!["log_a", "log_b", "log_c"]);
}

#[test]
fn w23a_b4_b5_astc_align_layer_size_and_pre_decode_limit() {
    use crate::maxwell_3d_state::Maxwell3dMipCopyRegion;
    // [B4] AlignLayerSize aligns base_height to a multiple of block_h before adjust_tile_size
    // (Vibeden util.cpp:306-309):
    // - ASTC_2D_5X5 16x7 bh=1: ceil(7/5)*5 = 10 > 8 -> bh stays 1 -> 0x400 (not 0x200).
    let (_, stride_5x5) =
        compute_block_linear_mip_layout(16, 7, 1, 5, 5, 16, 1, 0, false, false, 1).unwrap();
    assert_eq!(stride_5x5, 0x400);
    // - ASTC_2D_12X12 16x15 bh=2: ceil(15/12)*12 = 24 > 16 -> bh stays 2 -> 0x800 (not 0x400).
    let (_, stride_12x12) =
        compute_block_linear_mip_layout(16, 15, 1, 12, 12, 16, 2, 0, false, false, 1).unwrap();
    assert_eq!(stride_12x12, 0x800);
    // - BC1 64x64 7 mips bh=3 remains 0x2000.
    let (_, stride_bc1) =
        compute_block_linear_mip_layout(64, 64, 1, 4, 4, 8, 3, 0, false, false, 7).unwrap();
    assert_eq!(stride_bc1, 0x2000);

    // [B5] Pre-decode surface limit rejects oversized ASTC 12x12 BEFORE reading/decoding blocks:
    // 8192x4097 RGBA8 = 134_250_496 B > 128 MiB MAX_ASTC_DECODED_SURFACE_BYTES (Wave 26A1);
    // passing empty raw_bytes proves LimitExceeded fires before any slice lookup or decode call.
    let oversized_region = [Maxwell3dMipCopyRegion {
        mip_level: 0,
        width: 8192,
        height: 4097,
        depth: 1,
        buffer_offset: 0,
        buffer_row_length: 0,
        buffer_image_height: 0,
    }];
    let err = decode_astc_2d_mip_chain(&[], &oversized_region, 1, 12, 12, false, false, false)
        .unwrap_err();
    assert!(
        matches!(err, GpuExecError::LimitExceeded { .. }),
        "expected pre-decode LimitExceeded, got {err:?}"
    );
}

#[test]
fn w25a_zeta_msaa_mismatch_fails_closed() {
    let bus = SparseBus::default();
    let rt_range =
        viberden_gpu_core::GpuVAddrRange::new(GpuVAddr::new(0x2000), ByteLen::new(64)).unwrap();
    let mk_zeta = |w: u32, h: u32| viberden_gpu_core::Maxwell3dZetaTarget {
        layer_stride: 0,
        is_volume: false,
        address: GpuVAddr::new(0x4000),
        width: w,
        height: h,
        depth: 1,
        format: 0x0A,
        layout: viberden_gpu_core::Maxwell3dSurfaceLayout::Linear,
        enabled: true,
        range: viberden_gpu_core::GpuVAddrRange::new(GpuVAddr::new(0x4000), ByteLen::new(64))
            .unwrap(),
    };
    assert_eq!(
        validate_zeta_matches(Some(mk_zeta(4, 4)), 4, 4, Some(rt_range), true, false, &bus),
        Ok(MaxwellZetaFormat::Z32Float)
    );
    assert_eq!(
        validate_zeta_matches(Some(mk_zeta(8, 8)), 4, 4, Some(rt_range), true, false, &bus),
        Ok(MaxwellZetaFormat::Z32Float)
    );
    assert_eq!(
        validate_zeta_matches(Some(mk_zeta(6, 4)), 4, 4, Some(rt_range), true, false, &bus),
        Ok(MaxwellZetaFormat::Z32Float)
    );
    assert_eq!(
        validate_zeta_matches(Some(mk_zeta(0, 4)), 4, 4, Some(rt_range), true, false, &bus),
        Err(GpuExecError::InvalidSurface("maxwell3d_zeta_dims_mismatch"))
    );
}

#[test]
fn w25a_sink_storage_image_fetch_alias_zeta_and_writeback() {
    use super::BIND_GROUP_STAGE_FRAGMENT;
    use viberden_shader::ir::{
        StorageImageBinding, StorageImageDim, StorageImageFormat, StorageImageHandle,
    };
    use viberden_shader::{Texture2dBinding, storage_image_descriptor_binding};

    let mut bus = SparseBus::default();
    let (cb_va, header_pool_va, sampler_pool_va, img_va) = (
        0x0010_0000u64,
        0x0020_0000u64,
        0x0021_0000u64,
        0x0030_0000u64,
    );
    bus.map_zero(img_va, 64);
    // Handle word has high bits (1 << 20) set to kill `& 0x000F_FFFF` -> `^`/`|` mutants,
    // and selects TIC index 1 == pool.limit (kills `>` -> `>=`/`==`/`<` mutants).
    let handle_tic1: u32 = 1 | (1 << 20);
    bus.write_bytes(cb_va, &handle_tic1.to_le_bytes());

    // Write valid Pitch RGBA8 TIC at slot 1 (offset 32) and a Nearest TSC at slot 1.
    let header_w = make_tic_a8b8g8r8(img_va, 2, 2, false, 32, 1);
    for (i, w) in header_w.iter().enumerate() {
        bus.write_bytes(header_pool_va + 32 + (i as u64) * 4, &w.to_le_bytes());
    }
    let mut sampler_w = [0u32; 8];
    sampler_w[1] = 1 | (1 << 4) | (1 << 6); // Nearest
    for (i, w) in sampler_w.iter().enumerate() {
        bus.write_bytes(sampler_pool_va + 32 + (i as u64) * 4, &w.to_le_bytes());
    }

    let dummy_rt = Maxwell3dRenderTarget {
        layer_stride: 0,
        is_volume: false,
        slot: 0,
        address: GpuVAddr::new(0x0050_0000),
        width: 8,
        height: 2,
        depth: 1,
        format: 0xD5,
        layout: viberden_gpu_core::Maxwell3dSurfaceLayout::Linear,
        range: viberden_gpu_core::GpuVAddrRange::new(GpuVAddr::new(0x0050_0000), ByteLen::new(16))
            .unwrap(),
    };
    let mut cmd = sample_draw_snapshot(dummy_rt);
    cmd.rt0 = None;
    cmd.render_targets.clear();
    cmd.bindless_texture_cb_slot = 0;
    cmd.tic_pool = Maxwell3dDescriptorPool {
        address: GpuVAddr::new(header_pool_va),
        limit: 1,
    };
    cmd.tsc_pool = Maxwell3dDescriptorPool {
        address: GpuVAddr::new(sampler_pool_va),
        limit: 1,
    };
    cmd.const_buffers[BIND_GROUP_STAGE_FRAGMENT][0] = Some(Maxwell3dConstBufferBinding {
        address: GpuVAddr::new(cb_va),
        size: 16,
    });

    let binding = storage_image_descriptor_binding(ShaderStage::Fragment, 0);
    let img_b = StorageImageBinding {
        binding,
        handle: StorageImageHandle {
            cbuf_binding: None,
            cbuf_byte_offset: 0,
        },
        dim: StorageImageDim::Dim2D,
        format: StorageImageFormat::Rgba8,
        readable: false,
        writable: true,
    };

    // 1) fetch_all_draw_storage_images + map_worker_storage_images + write_storage_image_readbacks_to_bus.
    let (imgs, wbs, ranges) = fetch_all_draw_storage_images(&[], &[img_b], &cmd, &mut bus).unwrap();
    assert_eq!(imgs.len(), 1);
    assert_eq!(wbs.len(), 1);
    assert_eq!(ranges.len(), 1);
    let mapped = map_worker_storage_images(&imgs);
    assert_eq!(mapped.len(), 1);
    assert_eq!(mapped[0].descriptor_binding, binding);

    // Non-matching binding is ignored; matching binding writes exact bytes to guest RAM.
    let new_px = [0x11u8; 16];
    write_storage_image_readbacks_to_bus(&wbs, &[(binding + 1, vec![0xEE; 16])], &mut bus).unwrap();
    assert_eq!(bus.read_bytes(img_va, 4), [0, 0, 0, 0]);
    write_storage_image_readbacks_to_bus(&wbs, &[(binding, new_px.to_vec())], &mut bus).unwrap();
    assert_eq!(bus.read_bytes(img_va, 8), [0x11; 8]);

    // Dim3D, TIC index > limit, and cbuf_byte_offset + 4 > cb.size all fail closed.
    let bad_dim = StorageImageBinding {
        dim: StorageImageDim::Dim3D,
        ..img_b
    };
    assert!(fetch_all_draw_storage_images(&[], &[bad_dim], &cmd, &mut bus).is_err());
    let mut oob_cmd = cmd.clone();
    oob_cmd.tic_pool.limit = 0;
    assert!(fetch_all_draw_storage_images(&[], &[img_b], &oob_cmd, &mut bus).is_err());
    let mut oob_cb_cmd = cmd.clone();
    oob_cb_cmd.const_buffers[BIND_GROUP_STAGE_FRAGMENT][0] = Some(Maxwell3dConstBufferBinding {
        address: GpuVAddr::new(cb_va),
        size: 3, // < cbuf_byte_offset(0) + 4
    });
    assert_eq!(
        fetch_all_draw_storage_images(&[], &[img_b], &oob_cb_cmd, &mut bus).unwrap_err(),
        GpuExecError::InvalidSurface("maxwell3d_storage_image_cbuf_oob")
    );
    // Exact boundary size == 4 passes (kills `>` -> `>=` mutant).
    oob_cb_cmd.const_buffers[BIND_GROUP_STAGE_FRAGMENT][0] = Some(Maxwell3dConstBufferBinding {
        address: GpuVAddr::new(cb_va),
        size: 4,
    });
    assert!(fetch_all_draw_storage_images(&[], &[img_b], &oob_cb_cmd, &mut bus).is_ok());

    // 2) fetch_maxwell_textures_2d populates guest_range using real pitch footprint (32 * 2 = 64 B,
    //    NOT pixels.len() == 16 B!), and BlockLinear uses full 512 B GOB footprint.
    let tex_b = Texture2dBinding {
        binding: viberden_shader::texture_2d_descriptor_binding(ShaderStage::Fragment, 0),
        cbuf_binding: None,
        cbuf_byte_offset: 0,
        target: TexTarget::Color2D,
        query_only: false,
    };
    let mut tex_pool = cmd.tic_pool;
    tex_pool.limit = 2;
    let mut sampler_pool = cmd.tsc_pool;
    sampler_pool.limit = 2;
    let fetched_tex = fetch_maxwell_textures_2d(
        ShaderStage::Fragment,
        &[tex_b],
        &cmd.const_buffers[BIND_GROUP_STAGE_FRAGMENT],
        0,
        false,
        tex_pool,
        sampler_pool,
        &mut bus,
    )
    .unwrap();
    assert_eq!(fetched_tex.len(), 1);
    assert_eq!(fetched_tex[0].guest_range.unwrap().len(), ByteLen::new(64));

    // Cross-class aliasing: sampled tex, RO SSBO, RT, and active ZETA vs RW storage image.
    let mut alias_rejects = 0u64;
    assert!(
        check_cross_class_storage_image_aliases(
            &ranges,
            &[],
            &fetched_tex,
            &[],
            None,
            &bus,
            &mut alias_rejects,
        )
        .is_err()
    );
    assert_eq!(alias_rejects, 1);
}

#[test]
fn w25a_b2_cross_class_ro_ssbo_rt_and_zeta_aliases() {
    let bus = SparseBus::default();
    let img_va = 0x0030_0000u64;
    let ranges = vec![(
        viberden_gpu_core::GpuVAddrRange::new(GpuVAddr::new(img_va), ByteLen::new(64)).unwrap(),
        true,
    )];
    let ro_ssbo_range = (
        viberden_gpu_core::GpuVAddrRange::new(GpuVAddr::new(img_va + 48), ByteLen::new(16))
            .unwrap(),
        false,
    );
    let mut alias_rejects = 0u64;
    assert!(
        check_cross_class_storage_image_aliases(
            &ranges,
            &[ro_ssbo_range],
            &[],
            &[],
            None,
            &bus,
            &mut alias_rejects,
        )
        .is_err()
    );
    assert_eq!(alias_rejects, 1);
    let overlap_rt = Maxwell3dRenderTarget {
        layer_stride: 0,
        is_volume: false,
        slot: 0,
        address: GpuVAddr::new(img_va + 48),
        width: 8,
        height: 2,
        depth: 1,
        format: 0xD5,
        layout: viberden_gpu_core::Maxwell3dSurfaceLayout::Linear,
        range: ro_ssbo_range.0,
    };
    assert!(
        check_cross_class_storage_image_aliases(
            &ranges,
            &[],
            &[],
            &[Some(overlap_rt)],
            None,
            &bus,
            &mut alias_rejects,
        )
        .is_err()
    );
    assert_eq!(alias_rejects, 2);
    let overlap_zeta = viberden_gpu_core::Maxwell3dZetaTarget {
        layer_stride: 0,
        is_volume: false,
        address: GpuVAddr::new(img_va + 48),
        width: 2,
        height: 2,
        depth: 1,
        format: 0x0A,
        layout: viberden_gpu_core::Maxwell3dSurfaceLayout::Linear,
        enabled: true,
        range: ro_ssbo_range.0,
    };
    assert!(
        check_cross_class_storage_image_aliases(
            &ranges,
            &[],
            &[],
            &[],
            Some(overlap_zeta),
            &bus,
            &mut alias_rejects,
        )
        .is_err()
    );
    assert_eq!(alias_rejects, 3);
}

#[test]
fn w25a_sink_initial_zeta_and_draw_guard() {
    use crate::DepthState;

    let mut bus = SparseBus::default();
    let z_va = 0x0040_0000u64;
    bus.map_zero(z_va, 64);
    let dummy_rt = Maxwell3dRenderTarget {
        layer_stride: 0,
        is_volume: false,
        slot: 0,
        address: GpuVAddr::new(0x0050_0000),
        width: 8,
        height: 2,
        depth: 1,
        format: 0xD5,
        layout: viberden_gpu_core::Maxwell3dSurfaceLayout::Linear,
        range: viberden_gpu_core::GpuVAddrRange::new(GpuVAddr::new(0x0050_0000), ByteLen::new(16))
            .unwrap(),
    };
    let mut cmd = sample_draw_snapshot(dummy_rt);
    cmd.rt0 = None;
    cmd.render_targets.clear();
    cmd.zeta = Some(viberden_gpu_core::Maxwell3dZetaTarget {
        layer_stride: 0,
        is_volume: false,
        address: GpuVAddr::new(z_va),
        width: 2,
        height: 2,
        depth: 1,
        format: 0x0A, // Z32Float
        layout: viberden_gpu_core::Maxwell3dSurfaceLayout::Linear,
        enabled: true,
        range: viberden_gpu_core::GpuVAddrRange::new(GpuVAddr::new(z_va), ByteLen::new(16))
            .unwrap(),
    });
    let mut scratch = DrawScratchBuffers::default();
    let (none_z, _, _, _) = fetch_initial_zeta_for_draw(
        &cmd,
        DepthState::default(),
        false,
        2,
        2,
        false,
        &mut bus,
        &mut scratch,
    )
    .unwrap();
    assert!(none_z.is_none());
    for (ds, stencil) in [
        (
            DepthState {
                test_enable: true,
                ..DepthState::default()
            },
            false,
        ),
        (
            DepthState {
                write_enable: true,
                ..DepthState::default()
            },
            false,
        ),
        (
            DepthState {
                bounds_test_enable: true,
                ..DepthState::default()
            },
            false,
        ),
        (DepthState::default(), true),
    ] {
        if stencil {
            cmd.zeta.as_mut().unwrap().format = MaxwellZetaFormat::S8Z24Unorm as u32;
        }
        let (some_z, _, _, _) =
            fetch_initial_zeta_for_draw(&cmd, ds, stencil, 2, 2, false, &mut bus, &mut scratch)
                .unwrap();
        assert!(some_z.is_some());
    }

    // 4) VkMaxwell3dSink::draw fails closed on missing RT0 (kills `draw -> Ok(())` mutant).
    let mut sink = VkMaxwell3dSink::new(VkMaxwell3dSinkConfig::default());
    assert!(sink.draw(&cmd, &mut bus).is_err());
}

#[test]
fn w25a_b2_block_linear_guest_footprint() {
    let mut bus = SparseBus::default();
    let img_va = 0x0060_0000u64;
    bus.map_zero(img_va, 512);
    let bl_w = make_tic_a8b8g8r8(img_va, 2, 2, true, 0, 1);
    let tic = viberden_hw_spec::maxwell::TicDescriptor::decode(bl_w).unwrap();
    let decoded = read_tic_texture_data(&tic, &mut bus).unwrap();
    assert_eq!(decoded.pixels.len(), 16);
    assert_eq!(decoded.guest_footprint, 512);
}

#[test]
fn w25_delta1_d4_disjoint_ro_storage_image_allows_ro_ssbo_rt_overlap() {
    let mut bus = SparseBus::default();
    let img_va = 0x0070_0000_u64;
    let shared_va = 0x0080_0000_u64;
    bus.map_zero(img_va, 64);
    bus.map_zero(shared_va, 64);
    let img_range =
        viberden_gpu_core::GpuVAddrRange::new(GpuVAddr::new(img_va), ByteLen::new(64)).unwrap();
    let shared_range =
        viberden_gpu_core::GpuVAddrRange::new(GpuVAddr::new(shared_va), ByteLen::new(64)).unwrap();
    let rt = Maxwell3dRenderTarget {
        layer_stride: 0,
        is_volume: false,
        slot: 0,
        address: GpuVAddr::new(shared_va),
        width: 16,
        height: 4,
        depth: 1,
        format: 0xD5,
        layout: viberden_gpu_core::Maxwell3dSurfaceLayout::Linear,
        range: shared_range,
    };
    let mut alias_rejects = 0_u64;
    // Disjoint RO storage image + RO SSBO overlapping RT must PASS (#304 [D4]).
    assert!(
        check_cross_class_storage_image_aliases(
            &[(img_range, false)],
            &[(shared_range, false)],
            &[],
            &[Some(rt)],
            None,
            &bus,
            &mut alias_rejects,
        )
        .is_ok()
    );
    assert_eq!(alias_rejects, 0);
    // Overlapping writable storage image pair still fails closed.
    assert!(
        check_cross_class_storage_image_aliases(
            &[(img_range, true), (img_range, false)],
            &[],
            &[],
            &[],
            None,
            &bus,
            &mut alias_rejects,
        )
        .is_err()
    );
    assert_eq!(alias_rejects, 1);
}

fn build_user_clip_test_pb(
    vas: [u32; 3],
    dims: (u32, u32),
    clip_en: u32,
    clip_op: u32,
    do_clear: bool,
) -> Vec<u32> {
    let [rt_va, vb_va, prog_va] = vas;
    let (w, h) = dims;
    let mut pb = Vec::new();
    push_one(&mut pb, 0x0000, 0xB197);
    let pitch = w.wrapping_mul(4);
    push_bind_rt0(&mut pb, u64::from(rt_va), pitch, h, 0xD5, 1 << 12);
    push_inc(
        &mut pb,
        maxwell3d_reg::VIEWPORT_TRANSFORM_BASE,
        &[
            2.0_f32.to_bits(),
            2.0_f32.to_bits(),
            1.0_f32.to_bits(),
            2.0_f32.to_bits(),
            2.0_f32.to_bits(),
            0.0_f32.to_bits(),
        ],
    );
    push_inc(
        &mut pb,
        maxwell3d_reg::VIEWPORT_BASE,
        &[w << 16, h << 16, 0.0_f32.to_bits(), 1.0_f32.to_bits()],
    );
    push_inc(&mut pb, maxwell3d_reg::SCISSOR_BASE, &[1, w << 16, h << 16]);
    push_programs_and_vb(
        &mut pb,
        u64::from(prog_va),
        0,
        0x1000,
        u64::from(vb_va),
        48,
        16,
    );
    push_one(&mut pb, maxwell3d_reg::COLOR_MASK_BASE, 0x1111);
    push_one(
        &mut pb,
        maxwell3d_reg::VERTEX_ATTRIB_FORMAT_BASE,
        (7 << 27) | (0x01 << 21),
    );
    if do_clear {
        push_inc(
            &mut pb,
            maxwell3d_reg::CLEAR_COLOR_BASE,
            &[0, 0, 1.0_f32.to_bits(), 1.0_f32.to_bits()],
        );
        push_one(&mut pb, maxwell3d_reg::CLEAR_SURFACE, 0x3C);
    }
    push_one(&mut pb, maxwell3d_reg::USER_CLIP_ENABLE, clip_en);
    push_one(&mut pb, maxwell3d_reg::USER_CLIP_OP, clip_op);
    push_one(&mut pb, maxwell3d_reg::DRAW_BEGIN, 4);
    push_one(&mut pb, maxwell3d_reg::VERTEX_BUFFER_COUNT, 3);
    push_one(&mut pb, maxwell3d_reg::DRAW_END, 0);
    pb
}

#[test]
fn rtx_w25_delta1_user_clip_enable_live_draw() {
    let (w, h) = (4u32, 4u32);
    let (rt_va, vb_va, prog_va, cmd_va) = (
        0x0010_0000u32,
        0x0014_0000u32,
        0x0018_0000u32,
        0x0020_0000u64,
    );
    let mut bus = SparseBus::default();
    bus.map_zero(u64::from(rt_va), (w * h * 4) as usize);
    let verts: Vec<u8> = [
        -1.0f32, -1.0, 0.5, 1.0, 3.0, -1.0, 0.5, 1.0, -1.0, 3.0, 0.5, 1.0,
    ]
    .iter()
    .flat_map(|f| f.to_le_bytes())
    .collect();
    bus.write_bytes(u64::from(vb_va), &verts);

    // Same VS writes -1.0_f32 to ClipDistance[0] (0x2C0).
    let vs_clip = build_shader_stream(
        MaxwellHeader::synthetic_vertex(&[(0, 0xF)], 0xF, &[]),
        &[
            enc_ald(0, 0x80, 3),
            enc_ast(0, 0x70, 3),
            enc_mov32i(5, (-1.0_f32).to_bits()),
            enc_ast(5, 0x2C0, 0),
            enc_exit(),
        ],
    );
    let fs_green = build_shader_stream(
        MaxwellHeader::synthetic_fragment(&[], 0xF, false),
        &[
            enc_mov32i(0, 0),
            enc_mov32i(1, 1.0_f32.to_bits()),
            enc_mov32i(2, 0),
            enc_mov32i(3, 1.0_f32.to_bits()),
            enc_exit(),
        ],
    );
    bus.write_bytes(u64::from(prog_va), &vs_clip);
    bus.write_bytes(u64::from(prog_va + 0x1000), &fs_green);

    let build_pb = |clip_en: u32, clip_op: u32, do_clear: bool| {
        build_user_clip_test_pb([rt_va, vb_va, prog_va], (w, h), clip_en, clip_op, do_clear)
    };

    let mut exec = MaxwellChannelExecutor::new(
        ChannelHandle::from_raw_parts(1, 31).unwrap(),
        GpuExecLimits::default(),
    )
    .unwrap();
    let mut sink = VkMaxwell3dSink::new(VkMaxwell3dSinkConfig {
        validation: true,
        ..VkMaxwell3dSinkConfig::default()
    });

    // 1. USER_CLIP_ENABLE = 0 -> draws green [0, 255, 0, 255].
    let pb0 = build_pb(0, 0, true);
    bus.write_words(cmd_va, &pb0);
    exec.submit_gpfifo_with_3d_sink(
        WorkSeq::new(1),
        &[make_gpfifo_entry(cmd_va, pb0.len())],
        &mut bus,
        &mut sink,
    )
    .unwrap();
    assert_eq!(bus.read_bytes(u64::from(rt_va), 4), [0, 255, 0, 255]);

    // 2. USER_CLIP_ENABLE = 0x01, USER_CLIP_OP = 0 -> clips triangle, leaving blue clear [0, 0, 255, 255].
    let pb1 = build_pb(0x01, 0, true);
    bus.write_words(cmd_va, &pb1);
    exec.submit_gpfifo_with_3d_sink(
        WorkSeq::new(2),
        &[make_gpfifo_entry(cmd_va, pb1.len())],
        &mut bus,
        &mut sink,
    )
    .unwrap();
    assert_eq!(bus.read_bytes(u64::from(rt_va), 4), [0, 0, 255, 255]);

    // 3. USER_CLIP_ENABLE = 0x01, USER_CLIP_OP = 0x01 -> fails closed BEFORE draw; target stays intact.
    let mut pb2 = Vec::new();
    push_one(&mut pb2, maxwell3d_reg::USER_CLIP_ENABLE, 0x01);
    push_one(&mut pb2, maxwell3d_reg::USER_CLIP_OP, 0x01);
    push_one(&mut pb2, maxwell3d_reg::DRAW_BEGIN, 4);
    push_one(&mut pb2, maxwell3d_reg::VERTEX_BUFFER_COUNT, 3);
    push_one(&mut pb2, maxwell3d_reg::DRAW_END, 0);
    bus.write_words(cmd_va, &pb2);
    let err = exec
        .submit_gpfifo_with_3d_sink(
            WorkSeq::new(3),
            &[make_gpfifo_entry(cmd_va, pb2.len())],
            &mut bus,
            &mut sink,
        )
        .unwrap_err();
    assert_eq!(
        err,
        GpuExecError::UnsupportedOp {
            op: "maxwell3d_user_clip_op"
        }
    );
    assert_eq!(bus.read_bytes(u64::from(rt_va), 4), [0, 0, 255, 255]);

    // 4. supports_shader_clip_distance = false + user_clip_enable = 0x01 -> fails closed with UnsupportedFeature.
    let cfg_no_clip = viberden_shader::TranslateConfig {
        user_clip_enable: 0x01,
        ..viberden_shader::TranslateConfig::default()
    };
    assert!(matches!(
        viberden_shader::translate_maxwell_to_spirv(&vs_clip, &cfg_no_clip),
        Err(viberden_shader::ShaderError::UnsupportedFeature { .. })
    ));
    assert_eq!(sink.finish().unwrap().error_count, 0);

    // 5. Cold sink (no prior ClearSurface or worker spawn): first draw has USER_CLIP_ENABLE = 0x01
    //    so translate_stage_with_device_caps_sync must lazily sync real device caps on UnsupportedFeature.
    bus.write_bytes(u64::from(rt_va), &[0, 0, 255, 255].repeat((w * h) as usize));
    let pb_cold = build_pb(0x01, 0, false);
    bus.write_words(cmd_va, &pb_cold);
    let mut cold_exec = MaxwellChannelExecutor::new(
        ChannelHandle::from_raw_parts(2, 31).unwrap(),
        GpuExecLimits::default(),
    )
    .unwrap();
    let mut cold_sink = VkMaxwell3dSink::new(VkMaxwell3dSinkConfig {
        validation: true,
        ..VkMaxwell3dSinkConfig::default()
    });
    cold_exec
        .submit_gpfifo_with_3d_sink(
            WorkSeq::new(1),
            &[make_gpfifo_entry(cmd_va, pb_cold.len())],
            &mut bus,
            &mut cold_sink,
        )
        .unwrap();
    assert_eq!(bus.read_bytes(u64::from(rt_va), 4), [0, 0, 255, 255]);
    assert_eq!(cold_sink.finish().unwrap().error_count, 0);
}

#[test]
fn rtx_w26e_pushbuffer_msaa_fail_closed_preserves_guest_ram() {
    let (w, h) = (4u32, 4u32);
    let (rt_va, vb_va, prog_va, cmd_va) = (
        0x0010_0000u32,
        0x0014_0000u32,
        0x0018_0000u32,
        0x0020_0000u64,
    );
    let mut bus = SparseBus::default();
    bus.map_zero(u64::from(rt_va), (w * h * 4) as usize);
    let verts: Vec<u8> = [
        -1.0f32, -1.0, 0.5, 1.0, 3.0, -1.0, 0.5, 1.0, -1.0, 3.0, 0.5, 1.0,
    ]
    .iter()
    .flat_map(|f| f.to_le_bytes())
    .collect();
    bus.write_bytes(u64::from(vb_va), &verts);
    let vs = build_shader_stream(
        MaxwellHeader::synthetic_vertex(&[(0, 0xF)], 0xF, &[]),
        &[enc_ald(0, 0x80, 3), enc_ast(0, 0x70, 3), enc_exit()],
    );
    let fs = build_shader_stream(
        MaxwellHeader::synthetic_fragment(&[], 0xF, false),
        &[
            enc_mov32i(0, 0),
            enc_mov32i(1, 1.0_f32.to_bits()),
            enc_mov32i(2, 0),
            enc_mov32i(3, 1.0_f32.to_bits()),
            enc_exit(),
        ],
    );
    bus.write_bytes(u64::from(prog_va), &vs);
    bus.write_bytes(u64::from(prog_va + 0x1000), &fs);

    let mut pb = build_user_clip_test_pb([rt_va, vb_va, prog_va], (w, h), 0, 0, true);
    // Set ANTI_ALIAS_SAMPLES_MODE = 2 (Ms2x2 = 4x MSAA) right after CLEAR_SURFACE (blue) and before DRAW_BEGIN.
    let insert_at = pb.len() - 6;
    let mut msaa_pb = pb.split_off(insert_at);
    push_one(&mut pb, maxwell3d_reg::ANTI_ALIAS_SAMPLES_MODE, 2);
    pb.append(&mut msaa_pb);

    let mut exec = MaxwellChannelExecutor::new(
        ChannelHandle::from_raw_parts(1, 31).unwrap(),
        GpuExecLimits::default(),
    )
    .unwrap();
    let mut sink = VkMaxwell3dSink::new(VkMaxwell3dSinkConfig {
        validation: true,
        ..VkMaxwell3dSinkConfig::default()
    });
    bus.write_words(cmd_va, &pb);
    assert_eq!(
        exec.submit_gpfifo_with_3d_sink(
            WorkSeq::new(1),
            &[make_gpfifo_entry(cmd_va, pb.len())],
            &mut bus,
            &mut sink,
        )
        .unwrap_err(),
        GpuExecError::UnsupportedOp {
            op: "maxwell3d_sink_msaa_draw",
        }
    );
    // Prior blue CLEAR_SURFACE in guest RAM must remain 100% untouched.
    assert_eq!(bus.read_bytes(u64::from(rt_va), 4), [0, 0, 255, 255]);

    // Reserved ANTI_ALIAS_SAMPLES_MODE = 7 fails closed in gpu-core before reaching the sink.
    let mut pb_res = Vec::new();
    push_one(&mut pb_res, maxwell3d_reg::ANTI_ALIAS_SAMPLES_MODE, 7);
    push_one(&mut pb_res, maxwell3d_reg::DRAW_BEGIN, 4);
    push_one(&mut pb_res, maxwell3d_reg::VERTEX_BUFFER_COUNT, 3);
    push_one(&mut pb_res, maxwell3d_reg::DRAW_END, 0);
    bus.write_words(cmd_va, &pb_res);
    assert_eq!(
        exec.submit_gpfifo_with_3d_sink(
            WorkSeq::new(2),
            &[make_gpfifo_entry(cmd_va, pb_res.len())],
            &mut bus,
            &mut sink,
        )
        .unwrap_err(),
        GpuExecError::UnsupportedOp {
            op: "maxwell3d_msaa_mode_reserved",
        }
    );
    assert_eq!(bus.read_bytes(u64::from(rt_va), 4), [0, 0, 255, 255]);
    assert_eq!(sink.finish().unwrap().error_count, 0);
}

#[test]
fn rtx_w27c_sink_forwards_resolution_scale_and_device_filter() {
    assert_eq!(
        VkMaxwell3dSinkConfig::default().resolution_scale,
        ResolutionScale::Native
    );

    let (w, h) = (4u32, 4u32);
    let (rt_va, vb_va, prog_va, cmd_va) = (
        0x0010_0000u32,
        0x0014_0000u32,
        0x0018_0000u32,
        0x0020_0000u64,
    );
    let mut bus = SparseBus::default();
    bus.map_zero(u64::from(rt_va), (w * h * 4) as usize);
    let verts: Vec<u8> = [
        -1.0f32, -1.0, 0.5, 1.0, 3.0, -1.0, 0.5, 1.0, -1.0, 3.0, 0.5, 1.0,
    ]
    .iter()
    .flat_map(|f| f.to_le_bytes())
    .collect();
    bus.write_bytes(u64::from(vb_va), &verts);
    let vs = build_shader_stream(
        MaxwellHeader::synthetic_vertex(&[(0, 0xF)], 0xF, &[]),
        &[enc_ald(0, 0x80, 3), enc_ast(0, 0x70, 3), enc_exit()],
    );
    let fs = build_shader_stream(
        MaxwellHeader::synthetic_fragment(&[], 0xF, false),
        &[
            enc_mov32i(0, 0),
            enc_mov32i(1, 1.0_f32.to_bits()),
            enc_mov32i(2, 0),
            enc_mov32i(3, 1.0_f32.to_bits()),
            enc_exit(),
        ],
    );
    bus.write_bytes(u64::from(prog_va), &vs);
    bus.write_bytes(u64::from(prog_va + 0x1000), &fs);
    let pb = build_user_clip_test_pb([rt_va, vb_va, prog_va], (w, h), 0, 0, true);
    bus.write_words(cmd_va, &pb);

    // 1. ResolutionScale::Native renders & reads back cleanly with 0 VL errors.
    let mut exec = MaxwellChannelExecutor::new(
        ChannelHandle::from_raw_parts(1, 31).unwrap(),
        GpuExecLimits::default(),
    )
    .unwrap();
    let mut sink_1x = VkMaxwell3dSink::new(VkMaxwell3dSinkConfig {
        validation: true,
        resolution_scale: ResolutionScale::Native,
        ..VkMaxwell3dSinkConfig::default()
    });
    exec.submit_gpfifo_with_3d_sink(
        WorkSeq::new(1),
        &[make_gpfifo_entry(cmd_va, pb.len())],
        &mut bus,
        &mut sink_1x,
    )
    .unwrap();
    assert_eq!(bus.read_bytes(u64::from(rt_va), 4), [0, 255, 0, 255]);
    assert_eq!(sink_1x.finish().unwrap().error_count, 0);

    // 2. Non-native ResolutionScale fails closed explicitly until Maxwell3dVkSession exposes
    //    native-extent scaled raw RT upload/readback transfers.
    let mut exec_2x = MaxwellChannelExecutor::new(
        ChannelHandle::from_raw_parts(3, 31).unwrap(),
        GpuExecLimits::default(),
    )
    .unwrap();
    let mut sink_2x = VkMaxwell3dSink::new(VkMaxwell3dSinkConfig {
        validation: true,
        resolution_scale: ResolutionScale::Double,
        ..VkMaxwell3dSinkConfig::default()
    });
    assert!(
        exec_2x
            .submit_gpfifo_with_3d_sink(
                WorkSeq::new(1),
                &[make_gpfifo_entry(cmd_va, pb.len())],
                &mut bus,
                &mut sink_2x,
            )
            .is_err()
    );
    assert!(
        sink_2x
            .last_vk_error()
            .is_some_and(|e| e.contains("maxwell3d_sink_scaled_raw_transfer_unsupported"))
    );

    // 3. Non-matching `--gpu` device_name_filter fails closed cleanly.
    let mut exec_bad = MaxwellChannelExecutor::new(
        ChannelHandle::from_raw_parts(2, 31).unwrap(),
        GpuExecLimits::default(),
    )
    .unwrap();
    let mut sink_bad = VkMaxwell3dSink::new(VkMaxwell3dSinkConfig {
        validation: true,
        device_name_filter: Some(String::from("NonExistentGpuAdapter9999")),
        ..VkMaxwell3dSinkConfig::default()
    });
    assert!(
        exec_bad
            .submit_gpfifo_with_3d_sink(
                WorkSeq::new(1),
                &[make_gpfifo_entry(cmd_va, pb.len())],
                &mut bus,
                &mut sink_bad,
            )
            .is_err()
    );
}

#[test]
fn rtx_w27f_sink_disk_pipeline_cache_cold_save_warm_reload_and_corrupt_rebuild() {
    let (w, h) = (4u32, 4u32);
    let (rt_va, vb_va, prog_va, cmd_va) = (
        0x0010_0000u32,
        0x0014_0000u32,
        0x0018_0000u32,
        0x0020_0000u64,
    );
    let mut bus = SparseBus::default();
    bus.map_zero(u64::from(rt_va), (w * h * 4) as usize);
    let verts: Vec<u8> = [
        -1.0f32, -1.0, 0.5, 1.0, 3.0, -1.0, 0.5, 1.0, -1.0, 3.0, 0.5, 1.0,
    ]
    .iter()
    .flat_map(|f| f.to_le_bytes())
    .collect();
    bus.write_bytes(u64::from(vb_va), &verts);
    let vs = build_shader_stream(
        MaxwellHeader::synthetic_vertex(&[(0, 0xF)], 0xF, &[]),
        &[enc_ald(0, 0x80, 3), enc_ast(0, 0x70, 3), enc_exit()],
    );
    let fs = build_shader_stream(
        MaxwellHeader::synthetic_fragment(&[], 0xF, false),
        &[
            enc_mov32i(0, 0),
            enc_mov32i(1, 1.0_f32.to_bits()),
            enc_mov32i(2, 0),
            enc_mov32i(3, 1.0_f32.to_bits()),
            enc_exit(),
        ],
    );
    bus.write_bytes(u64::from(prog_va), &vs);
    bus.write_bytes(u64::from(prog_va + 0x1000), &fs);
    let pb = build_user_clip_test_pb([rt_va, vb_va, prog_va], (w, h), 0, 0, true);
    bus.write_words(cmd_va, &pb);

    let dir =
        std::env::temp_dir().join(format!("viberden_w27f_sink_pcache_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    let cache_path = dir.join("maxwell3d.vkcache");

    // 1. Cold run: cache absent -> compiles pipeline, draws green, saves on finish (0 VL).
    let mut exec1 = MaxwellChannelExecutor::new(
        ChannelHandle::from_raw_parts(1, 32).unwrap(),
        GpuExecLimits::default(),
    )
    .unwrap();
    let mut sink1 = VkMaxwell3dSink::new(VkMaxwell3dSinkConfig {
        validation: true,
        pipeline_cache_path: Some(cache_path.clone()),
        ..VkMaxwell3dSinkConfig::default()
    });
    exec1
        .submit_gpfifo_with_3d_sink(
            WorkSeq::new(1),
            &[make_gpfifo_entry(cmd_va, pb.len())],
            &mut bus,
            &mut sink1,
        )
        .unwrap();
    assert_eq!(sink1.pipeline_cache_loaded(), 0);
    assert_eq!(sink1.pipeline_cache_rebuilt(), 0);
    assert_eq!(sink1.pipeline_cache_saved(), 0);
    assert_eq!(sink1.pipeline_cache_save_errors(), 0);
    assert!(sink1.last_pipeline_cache_save_error().is_none());
    sink1.shutdown_worker();
    assert_eq!(sink1.pipeline_cache_saved(), 1);
    assert_eq!(sink1.pipeline_cache_save_errors(), 0);
    assert!(sink1.last_pipeline_cache_save_error().is_none());
    assert!(cache_path.is_file());

    // 2. Warm run: valid disk cache loaded -> draws green (0 VL) and re-saves on drop.
    let mut exec2 = MaxwellChannelExecutor::new(
        ChannelHandle::from_raw_parts(2, 32).unwrap(),
        GpuExecLimits::default(),
    )
    .unwrap();
    let mut sink2 = VkMaxwell3dSink::new(VkMaxwell3dSinkConfig {
        validation: true,
        pipeline_cache_path: Some(cache_path.clone()),
        ..VkMaxwell3dSinkConfig::default()
    });
    exec2
        .submit_gpfifo_with_3d_sink(
            WorkSeq::new(1),
            &[make_gpfifo_entry(cmd_va, pb.len())],
            &mut bus,
            &mut sink2,
        )
        .unwrap();
    assert_eq!(sink2.pipeline_cache_loaded(), 1);
    assert_eq!(sink2.pipeline_cache_rebuilt(), 0);
    assert_eq!(bus.read_bytes(u64::from(rt_va), 4), [0, 255, 0, 255]);
    let saved2 = std::sync::Arc::clone(&sink2.pipeline_cache_saved);
    drop(sink2);
    assert_eq!(saved2.load(Ordering::Relaxed), 1);

    // 3. Corrupt / UUID-mismatched cache file -> rejected & rebuilt clean (0 VL) + overwritten.
    std::fs::write(&cache_path, b"CORRUPT_NOT_VBPCA").unwrap();
    let mut exec3 = MaxwellChannelExecutor::new(
        ChannelHandle::from_raw_parts(3, 32).unwrap(),
        GpuExecLimits::default(),
    )
    .unwrap();
    let mut sink3 = VkMaxwell3dSink::new(VkMaxwell3dSinkConfig {
        validation: true,
        pipeline_cache_path: Some(cache_path.clone()),
        ..VkMaxwell3dSinkConfig::default()
    });
    exec3
        .submit_gpfifo_with_3d_sink(
            WorkSeq::new(1),
            &[make_gpfifo_entry(cmd_va, pb.len())],
            &mut bus,
            &mut sink3,
        )
        .unwrap();
    assert_eq!(sink3.pipeline_cache_loaded(), 0);
    assert_eq!(sink3.pipeline_cache_rebuilt(), 1);
    let saved3 = std::sync::Arc::clone(&sink3.pipeline_cache_saved);
    assert_eq!(sink3.finish().unwrap().error_count, 0);
    assert_eq!(saved3.load(Ordering::Relaxed), 1);

    // 4. Non-writable save path (existing directory) -> counted in pipeline_cache_save_errors, never silent!
    let mut exec4 = MaxwellChannelExecutor::new(
        ChannelHandle::from_raw_parts(4, 32).unwrap(),
        GpuExecLimits::default(),
    )
    .unwrap();
    let mut sink4 = VkMaxwell3dSink::new(VkMaxwell3dSinkConfig {
        validation: true,
        pipeline_cache_path: Some(dir.clone()),
        ..VkMaxwell3dSinkConfig::default()
    });
    exec4
        .submit_gpfifo_with_3d_sink(
            WorkSeq::new(1),
            &[make_gpfifo_entry(cmd_va, pb.len())],
            &mut bus,
            &mut sink4,
        )
        .unwrap();
    sink4.shutdown_worker();
    assert_eq!(sink4.pipeline_cache_saved(), 0);
    assert_eq!(sink4.pipeline_cache_save_errors(), 1);
    assert!(sink4.last_pipeline_cache_save_error().is_some());

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn w27f_compute_tic_cache_footprint_variants() {
    use viberden_hw_spec::maxwell::{TextureType, TicDescriptor, TicHeaderVersion};

    let header_words = make_tic_a8b8g8r8(0x0040_0000, 4, 2, false, 32, 1);
    let tic = TicDescriptor::decode(header_words).unwrap();

    let mut bl_tic = tic;
    bl_tic.header_version = TicHeaderVersion::BlockLinear;
    bl_tic.texture_type = TextureType::Texture2D;
    bl_tic.width = 8;
    bl_tic.height = 8;
    bl_tic.max_mip_level = 2;
    bl_tic.res_min_mip_level = 1;
    bl_tic.res_max_mip_level = 1;
    let bl_foot_mip1 = compute_tic_cache_footprint(&bl_tic).unwrap();
    assert!(bl_foot_mip1 > 0);

    let mut bl_tic_nomip = bl_tic;
    bl_tic_nomip.texture_type = TextureType::Texture2DNoMipmap;
    assert_ne!(
        compute_tic_cache_footprint(&bl_tic_nomip).unwrap(),
        bl_foot_mip1
    );

    let mut bl_tic_all = bl_tic;
    bl_tic_all.res_max_mip_level = 0; // < res_min_mip_level -> uses max_mip_level (2)
    assert!(compute_tic_cache_footprint(&bl_tic_all).unwrap() > bl_foot_mip1);

    let mut bl_tic_3d = bl_tic;
    bl_tic_3d.texture_type = TextureType::Texture3D;
    bl_tic_3d.depth = 4;
    bl_tic_3d.block_size_log2 = [0, 0, 0];
    bl_tic_3d.res_min_mip_level = 0;
    bl_tic_3d.res_max_mip_level = 1;
    bl_tic_3d.max_mip_level = 1;
    // 3D mip 1 halves depth (4 -> 2), so footprint is 2048 + 1024 = 3072 (whereas is_3d=false
    // keeps depth=4 on mip 1, giving 4096 — kills `target == TexTarget::Color3D` -> `!=`).
    assert_eq!(compute_tic_cache_footprint(&bl_tic_3d), Some(3072));

    let mut bad_mip_tic = bl_tic;
    bad_mip_tic.res_min_mip_level = 3;
    bad_mip_tic.max_mip_level = 2;
    assert_eq!(compute_tic_cache_footprint(&bad_mip_tic), None);

    // Pitch with res_min_mip_level=1 shifts height down (kills `>>` vs `<<`).
    let mut pitch_mip = tic;
    pitch_mip.texture_type = TextureType::Texture2D;
    pitch_mip.height = 4;
    pitch_mip.max_mip_level = 1;
    pitch_mip.res_min_mip_level = 1;
    pitch_mip.res_max_mip_level = 1;
    assert_eq!(
        compute_tic_cache_footprint(&pitch_mip),
        Some(u64::from(pitch_mip.pitch_bytes) * 2)
    );
}

#[test]
fn via_header_limit_and_null_texture_fallback() {
    let mut bus = SparseBus::default();
    let (cb_va, header_va, sampler_va, img_va) =
        (0x1_0000u64, 0x2_0000u64, 0x3_0000u64, 0x4_0000u64);
    // Handle at cbuf offset 0 -> header_id = 1 (and sampler_id = 1 when via_header_index = true).
    bus.write_bytes(cb_va, &1u32.to_le_bytes());
    bus.write_bytes(img_va, &[10u8, 20, 30, 40]);
    let tic_w = make_tic_a8b8g8r8(img_va, 1, 1, false, 32, 1);
    for (i, w) in tic_w.iter().enumerate() {
        bus.write_bytes(header_va + 32 + (i as u64) * 4, &w.to_le_bytes());
    }
    // Valid TSC at index 1.
    bus.write_words(sampler_va + 32, &make_tsc(2, 2, 1, 1));

    let mut cbufs = [None; 18];
    cbufs[0] = Some(Maxwell3dConstBufferBinding {
        address: GpuVAddr::new(cb_va),
        size: 16,
    });
    let tex_b = Texture2dBinding {
        binding: texture_2d_descriptor_binding(ShaderStage::Fragment, 0),
        cbuf_binding: None,
        cbuf_byte_offset: 0,
        target: TexTarget::Color2D,
        query_only: false,
    };
    let header_pool = Maxwell3dDescriptorPool {
        address: GpuVAddr::new(header_va),
        limit: 1,
    };
    // sampler_pool.limit == 0 must be ignored when via_header_index == true (uses header_pool.limit).
    let sampler_pool = Maxwell3dDescriptorPool {
        address: GpuVAddr::new(sampler_va),
        limit: 0,
    };
    let counter = std::sync::atomic::AtomicU64::new(0);
    let res = fetch_maxwell_textures_2d_with_cache(
        ShaderStage::Fragment,
        &[tex_b],
        &cbufs,
        0,
        true,
        header_pool,
        sampler_pool,
        &mut bus,
        None,
        Some(&counter),
        None,
    )
    .unwrap();
    assert_eq!(res.len(), 1);
    assert_eq!(res[0].pixels.as_ref(), &[10u8, 20, 30, 40]);
    assert_eq!(counter.load(std::sync::atomic::Ordering::Relaxed), 0);

    // OOB header_pool -> 1x1 null texture (0, 0, 0, 1) and counter incremented.
    let oob_header_pool = Maxwell3dDescriptorPool {
        address: GpuVAddr::new(header_va),
        limit: 0,
    };
    let oob = fetch_maxwell_textures_2d_with_cache(
        ShaderStage::Fragment,
        &[tex_b],
        &cbufs,
        0,
        true,
        oob_header_pool,
        sampler_pool,
        &mut bus,
        None,
        Some(&counter),
        None,
    )
    .unwrap();
    assert_eq!(oob.len(), 1);
    assert_eq!((oob[0].width, oob[0].height), (1, 1));
    assert_eq!(oob[0].pixels.as_ref(), &[0u8, 0, 0, 0]);
    assert!(counter.load(std::sync::atomic::Ordering::Relaxed) >= 1);

    // tic.address == 0 -> 1x1 null texture (0, 0, 0, 0).
    let zero_addr_tic = make_tic_a8b8g8r8(0, 4, 4, false, 32, 1);
    for (i, w) in zero_addr_tic.iter().enumerate() {
        bus.write_bytes(header_va + 32 + (i as u64) * 4, &w.to_le_bytes());
    }
    let null_tic = fetch_maxwell_textures_2d_with_cache(
        ShaderStage::Fragment,
        &[tex_b],
        &cbufs,
        0,
        true,
        header_pool,
        sampler_pool,
        &mut bus,
        None,
        Some(&counter),
        None,
    )
    .unwrap();
    assert_eq!((null_tic[0].width, null_tic[0].height), (1, 1));
    assert_eq!(null_tic[0].pixels.as_ref(), &[0u8, 0, 0, 0]);

    // [B4] Zeroed TIC/TSC ([0u32; 8]) checked before decode -> null texture + default sampler.
    for i in 0..8u64 {
        bus.write_bytes(header_va + 32 + i * 4, &0u32.to_le_bytes());
        bus.write_bytes(sampler_va + 32 + i * 4, &0u32.to_le_bytes());
    }
    let prev = counter.load(std::sync::atomic::Ordering::Relaxed);
    let zero_desc = fetch_maxwell_textures_2d_with_cache(
        ShaderStage::Fragment,
        &[tex_b],
        &cbufs,
        0,
        true,
        header_pool,
        sampler_pool,
        &mut bus,
        None,
        Some(&counter),
        None,
    )
    .unwrap();
    assert_eq!(counter.load(std::sync::atomic::Ordering::Relaxed), prev + 1);
    assert_eq!((zero_desc[0].width, zero_desc[0].height), (1, 1));
    assert_eq!(zero_desc[0].pixels.as_ref(), &[0u8, 0, 0, 0]);
    assert_eq!(zero_desc[0].sampler, Maxwell3dSamplerConfig::default());
}

#[test]
fn pre_swizzled_rt_and_zeta_writeback_preserves_padding_without_reread() {
    struct ReadCountingBus<'a> {
        inner: &'a mut SparseBus,
        reads: u64,
    }
    impl GpuMemoryBus for ReadCountingBus<'_> {
        fn read_gpu(&mut self, gpu_va: GpuVAddr, dst: &mut [u8]) -> Result<(), GpuExecError> {
            self.reads = self.reads.saturating_add(1);
            self.inner.read_gpu(gpu_va, dst)
        }
        fn write_gpu(&mut self, gpu_va: GpuVAddr, src: &[u8]) -> Result<(), GpuExecError> {
            self.inner.write_gpu(gpu_va, src)
        }
        fn increment_syncpoint(&mut self, id: u32) -> Result<(), GpuExecError> {
            self.inner.increment_syncpoint(id)
        }
        fn timestamp_ns(&self) -> u64 {
            self.inner.timestamp_ns()
        }
    }

    let mut bus = SparseBus::default();
    let rt_va = 0x0080_0000u64;
    // 2x2 RGBA8 block-linear (1 GOB = 512 bytes) with 0xAA sentinel padding.
    bus.write_bytes(rt_va, &[0xAAu8; 512]);
    let rt = Maxwell3dRenderTarget {
        layer_stride: 0,
        is_volume: false,
        slot: 0,
        address: GpuVAddr::new(rt_va),
        width: 2,
        height: 2,
        depth: 1,
        format: MaxwellRtFormat::A8B8G8R8Unorm as u32,
        layout: Maxwell3dSurfaceLayout::BlockLinear {
            block_height_log2: 0,
            block_depth_log2: 0,
        },
        range: GpuVAddrRange::new(GpuVAddr::new(rt_va), ByteLen::new(512)).unwrap(),
    };
    let (initial_linear, swizzled_rt) = read_rt_pixels_with_swizzled(&rt, &mut bus).unwrap();
    assert_eq!(initial_linear.len(), 16);
    let swizzled_rt = swizzled_rt.expect("BlockLinear RT must return swizzled buffer");
    assert_eq!(swizzled_rt.len(), 512);

    let new_pixels: Vec<u8> = (0..16u8).map(|i| i.wrapping_add(1)).collect();
    let mut counting = ReadCountingBus {
        inner: &mut bus,
        reads: 0,
    };
    write_rt_readback_with_swizzled(&rt, &new_pixels, Some(swizzled_rt), &mut counting).unwrap();
    assert_eq!(
        counting.reads, 0,
        "pre-swizzled RT writeback must not re-read guest RAM"
    );

    let read_back = read_rt_pixels_from_bus(&rt, &mut bus).unwrap();
    assert_eq!(read_back, new_pixels);
    // Verify block-linear padding bytes at the end of the GOB remained 0xAA.
    let gob_tail = bus.read_bytes(rt_va + 496, 16);
    assert_eq!(gob_tail, vec![0xAAu8; 16]);
}

#[test]
fn lote3b_resident_ro_texture_epoch_fast_hit_fallback_invalidation_volatile_and_verify() {
    struct EpochMockBus {
        inner: SparseBus,
        write_epoch: u64,
        page_epoch: u64,
        gmmu_gen: u64,
        read_calls: u64,
        arm_calls: u64,
        validate_calls: u64,
    }
    impl EpochMockBus {
        fn bump_unrelated_write(&mut self) {
            self.write_epoch = self.write_epoch.saturating_add(1);
        }
        fn write_texture_bytes(&mut self, va: u64, data: &[u8]) {
            self.inner.write_bytes(va, data);
            self.write_epoch = self.write_epoch.saturating_add(1);
            self.page_epoch = self.page_epoch.saturating_add(1);
        }
    }
    impl GpuMemoryBus for EpochMockBus {
        fn read_gpu(&mut self, gpu_va: GpuVAddr, dst: &mut [u8]) -> Result<(), GpuExecError> {
            self.read_calls = self.read_calls.saturating_add(1);
            self.inner.read_gpu(gpu_va, dst)
        }
        fn write_gpu(&mut self, gpu_va: GpuVAddr, src: &[u8]) -> Result<(), GpuExecError> {
            self.inner.write_gpu(gpu_va, src)
        }
        fn increment_syncpoint(&mut self, id: u32) -> Result<(), GpuExecError> {
            self.inner.increment_syncpoint(id)
        }
        fn timestamp_ns(&self) -> u64 {
            self.inner.timestamp_ns()
        }
        fn global_write_epoch(&self) -> Option<u64> {
            Some(self.write_epoch)
        }
        fn gmmu_mapping_generation(&self) -> Option<u64> {
            Some(self.gmmu_gen)
        }
        fn arm_ro_gpu_range(
            &mut self,
            gpu_va: GpuVAddr,
            _len: ByteLen,
        ) -> Result<
            Option<Vec<(viberden_types::PageIndex, viberden_types::ContentEpoch)>>,
            GpuExecError,
        > {
            self.arm_calls = self.arm_calls.saturating_add(1);
            Ok(Some(vec![(
                viberden_types::PageIndex::new(gpu_va.get() / 4096),
                viberden_types::ContentEpoch::new(self.page_epoch),
            )]))
        }
        fn validate_gpu_page_epochs(
            &self,
            stamps: &[(viberden_types::PageIndex, viberden_types::ContentEpoch)],
        ) -> bool {
            let _ = self.validate_calls;
            stamps
                .iter()
                .all(|&(_, e)| e == viberden_types::ContentEpoch::new(self.page_epoch))
        }
        fn validate_gpu_page_epochs_for_range(
            &self,
            _gpu_va: GpuVAddr,
            _len: ByteLen,
            stamps: &[(viberden_types::PageIndex, viberden_types::ContentEpoch)],
        ) -> bool {
            self.validate_gpu_page_epochs(stamps)
        }
    }

    let tex_va = 0x0040_0000u64;
    let mut raw_pixels = vec![0u8; 64];
    raw_pixels[0..4].copy_from_slice(&[11, 22, 33, 255]);
    let mut bus = EpochMockBus {
        inner: SparseBus::default(),
        write_epoch: 1,
        page_epoch: 1,
        gmmu_gen: 1,
        read_calls: 0,
        arm_calls: 0,
        validate_calls: 0,
    };
    bus.inner.write_bytes(tex_va, &raw_pixels);
    let header_words = make_tic_a8b8g8r8(tex_va, 4, 2, false, 32, 1);
    let tic = TicDescriptor::decode(header_words).unwrap();
    let mut cache = super::texture_cache::TextureDecodeCache::with_residency_mode(
        viberden_policy::GpuResidencyMode::Resident,
    );
    let mut scratch = DrawScratchBuffers::default();

    // 1) Miss: arm_ro_gpu_range -> read_gpu -> decode -> store epoch & stamps.
    let d0 = cache
        .get_or_decode(&tic, header_words, &mut bus, &mut scratch)
        .unwrap();
    assert_eq!(bus.arm_calls, 1);
    assert_eq!(bus.read_calls, 1);
    assert_eq!(cache.misses, 1);
    let exact0 = read_tic_texture_data(&tic, &mut bus.inner).unwrap();
    assert_eq!(d0.pixels, exact0.pixels);

    // 2) O(1) global_write_epoch hit: zero read_gpu, zero arm_ro_gpu_range.
    let d1 = cache
        .get_or_decode(&tic, header_words, &mut bus, &mut scratch)
        .unwrap();
    assert_eq!(bus.arm_calls, 1);
    assert_eq!(bus.read_calls, 1);
    assert_eq!(cache.epoch_fast_hits, 1);
    assert_eq!(d1.content_id, d0.content_id);
    assert_eq!(d1.pixels, exact0.pixels);

    // 3) Unrelated write bumps global_write_epoch, but page_epoch matches -> fallback hit!
    bus.bump_unrelated_write();
    let d2 = cache
        .get_or_decode(&tic, header_words, &mut bus, &mut scratch)
        .unwrap();
    assert_eq!(bus.arm_calls, 1);
    assert_eq!(bus.read_calls, 1);
    assert_eq!(cache.epoch_fallback_hits, 1);
    assert_eq!(d2.content_id, d0.content_id);

    // Next draw with same bumped global_write_epoch hits O(1) fast-path again!
    let _d2_fast = cache
        .get_or_decode(&tic, header_words, &mut bus, &mut scratch)
        .unwrap();
    assert_eq!(bus.read_calls, 1);
    assert_eq!(cache.epoch_fast_hits, 2);

    // 4) Repeated CPU writes to the texture invalidate 4 times -> promote to Volatile!
    for step in 1..=TEXTURE_VOLATILE_PROMOTION_THRESHOLD {
        raw_pixels[0] = 50_u8.wrapping_add(u8::try_from(step).unwrap());
        bus.write_texture_bytes(tex_va, &raw_pixels);
        let cached = cache
            .get_or_decode(&tic, header_words, &mut bus, &mut scratch)
            .unwrap();
        let exact = read_tic_texture_data(&tic, &mut bus.inner).unwrap();
        assert_eq!(
            cached.pixels, exact.pixels,
            "verify check: cached pixels must match exact uncached RAM read"
        );
    }
    assert_eq!(cache.volatile_promotions, 1);
    let arm_calls_at_promotion = bus.arm_calls;

    // 5) Once Volatile, subsequent draws must NOT re-arm RO pages, while staying bit-exact.
    raw_pixels[0] = 240;
    bus.write_texture_bytes(tex_va, &raw_pixels);
    let d_vol = cache
        .get_or_decode(&tic, header_words, &mut bus, &mut scratch)
        .unwrap();
    let exact_vol = read_tic_texture_data(&tic, &mut bus.inner).unwrap();
    assert_eq!(bus.arm_calls, arm_calls_at_promotion);
    assert_eq!(d_vol.pixels, exact_vol.pixels);
}

#[test]
fn b2_gmmu_remap_invalidates_resident_ro_cache_without_physical_writes() {
    struct GmmuRemapMockBus {
        inner: SparseBus,
        write_epoch: u64,
        page_epoch: u64,
        gmmu_gen: u64,
        phys_page: u64,
        read_calls: u64,
    }
    impl GpuMemoryBus for GmmuRemapMockBus {
        fn read_gpu(&mut self, gpu_va: GpuVAddr, dst: &mut [u8]) -> Result<(), GpuExecError> {
            self.read_calls = self.read_calls.saturating_add(1);
            self.inner.read_gpu(gpu_va, dst)
        }
        fn write_gpu(&mut self, gpu_va: GpuVAddr, src: &[u8]) -> Result<(), GpuExecError> {
            self.inner.write_gpu(gpu_va, src)
        }
        fn increment_syncpoint(&mut self, id: u32) -> Result<(), GpuExecError> {
            self.inner.increment_syncpoint(id)
        }
        fn timestamp_ns(&self) -> u64 {
            self.inner.timestamp_ns()
        }
        fn region_write_epoch_for_gpu_range(
            &self,
            _gpu_va: GpuVAddr,
            _len: ByteLen,
        ) -> Option<u64> {
            Some(self.write_epoch)
        }
        fn gmmu_mapping_generation(&self) -> Option<u64> {
            Some(self.gmmu_gen)
        }
        fn arm_ro_gpu_range(
            &mut self,
            _gpu_va: GpuVAddr,
            _len: ByteLen,
        ) -> Result<
            Option<Vec<(viberden_types::PageIndex, viberden_types::ContentEpoch)>>,
            GpuExecError,
        > {
            Ok(Some(vec![(
                viberden_types::PageIndex::new(self.phys_page),
                viberden_types::ContentEpoch::new(self.page_epoch),
            )]))
        }
        fn validate_gpu_page_epochs(
            &self,
            stamps: &[(viberden_types::PageIndex, viberden_types::ContentEpoch)],
        ) -> bool {
            stamps
                .iter()
                .all(|&(_, e)| e == viberden_types::ContentEpoch::new(self.page_epoch))
        }
        fn validate_gpu_page_epochs_for_range(
            &self,
            _gpu_va: GpuVAddr,
            _len: ByteLen,
            stamps: &[(viberden_types::PageIndex, viberden_types::ContentEpoch)],
        ) -> bool {
            stamps.iter().all(|&(page, _)| page.get() == self.phys_page)
                && self.validate_gpu_page_epochs(stamps)
        }
    }

    let tex_va = 0x0040_0000u64;
    let mut bus = GmmuRemapMockBus {
        inner: SparseBus::default(),
        write_epoch: 1,
        page_epoch: 1,
        gmmu_gen: 1,
        phys_page: 7,
        read_calls: 0,
    };
    let mut raw_old = vec![0u8; 64];
    raw_old[0..4].copy_from_slice(&[10, 10, 10, 255]);
    bus.inner.write_bytes(tex_va, &raw_old);

    let header_words = make_tic_a8b8g8r8(tex_va, 4, 2, false, 32, 1);
    let tic = TicDescriptor::decode(header_words).unwrap();
    let mut cache = super::texture_cache::TextureDecodeCache::with_residency_mode(
        viberden_policy::GpuResidencyMode::Resident,
    );
    let mut scratch = DrawScratchBuffers::default();

    let d0 = cache
        .get_or_decode(&tic, header_words, &mut bus, &mut scratch)
        .unwrap();
    assert_eq!(d0.pixels[0], 10);

    // Fast-hit while GMMU gen matches.
    let d1 = cache
        .get_or_decode(&tic, header_words, &mut bus, &mut scratch)
        .unwrap();
    assert_eq!(d1.pixels[0], 10);
    assert_eq!(cache.epoch_fast_hits, 1);

    // Remap same GPU VA to new physical backing with `200`, WITHOUT touching old physical pages
    // (`write_epoch` and `page_epoch` unchanged, only the translation changes).
    let mut raw_new = vec![0u8; 64];
    raw_new[0..4].copy_from_slice(&[200, 200, 200, 255]);
    bus.inner.write_bytes(tex_va, &raw_new);
    bus.gmmu_gen = 2;
    bus.phys_page = 8;

    let d2 = cache
        .get_or_decode(&tic, header_words, &mut bus, &mut scratch)
        .unwrap();
    assert_eq!(
        d2.pixels[0], 200,
        "GMMU remap must miss cache and return new data"
    );
    assert_eq!(cache.epoch_fast_hits, 1);
    assert_eq!(cache.epoch_fallback_hits, 0);
}

#[test]
fn d1_pitch_texture_unmapped_tail_falls_through_to_read_tic_texture_data() {
    struct UnmappedTailArmBus {
        inner: SparseBus,
        tail_va: u64,
    }
    impl GpuMemoryBus for UnmappedTailArmBus {
        fn read_gpu(&mut self, gpu_va: GpuVAddr, dst: &mut [u8]) -> Result<(), GpuExecError> {
            self.inner.read_gpu(gpu_va, dst)
        }
        fn write_gpu(&mut self, gpu_va: GpuVAddr, src: &[u8]) -> Result<(), GpuExecError> {
            self.inner.write_gpu(gpu_va, src)
        }
        fn increment_syncpoint(&mut self, id: u32) -> Result<(), GpuExecError> {
            self.inner.increment_syncpoint(id)
        }
        fn timestamp_ns(&self) -> u64 {
            self.inner.timestamp_ns()
        }
        fn region_write_epoch_for_gpu_range(
            &self,
            _gpu_va: GpuVAddr,
            _len: ByteLen,
        ) -> Option<u64> {
            Some(1)
        }
        fn gmmu_mapping_generation(&self) -> Option<u64> {
            Some(1)
        }
        fn arm_ro_gpu_range(
            &mut self,
            _gpu_va: GpuVAddr,
            _len: ByteLen,
        ) -> Result<
            Option<Vec<(viberden_types::PageIndex, viberden_types::ContentEpoch)>>,
            GpuExecError,
        > {
            Err(GpuExecError::UnmappedGpuVa {
                gpu_va: GpuVAddr::new(self.tail_va),
                len: ByteLen::new(48),
            })
        }
    }

    // 4x2 RGBA8 pitch=64: row 0 at +0..16, row 1 at +64..80; tail +80..128 is unmapped.
    let tex_va = 0x0050_0000u64;
    let mut bus = UnmappedTailArmBus {
        inner: SparseBus::default(),
        tail_va: tex_va + 80,
    };
    let row0 = [1u8, 2, 3, 255].repeat(4);
    let row1 = [4u8, 5, 6, 255].repeat(4);
    bus.inner.write_bytes(tex_va, &row0);
    bus.inner.write_bytes(tex_va + 64, &row1);

    let header_words = make_tic_a8b8g8r8(tex_va, 4, 2, false, 64, 1);
    let tic = TicDescriptor::decode(header_words).unwrap();
    let mut cache = super::texture_cache::TextureDecodeCache::with_residency_mode(
        viberden_policy::GpuResidencyMode::Resident,
    );
    let mut scratch = DrawScratchBuffers::default();

    let decoded = cache
        .get_or_decode(&tic, header_words, &mut bus, &mut scratch)
        .unwrap();
    assert_eq!(&decoded.pixels[0..4], &[1, 2, 3, 255]);
    assert_eq!(&decoded.pixels[16..20], &[4, 5, 6, 255]);
}

#[test]
fn d3_epoch_and_gmmu_gen_read_before_arm_ro_gpu_range() {
    struct ConcurrentArmBus {
        inner: SparseBus,
        write_epoch: std::cell::Cell<u64>,
        gmmu_gen: u64,
    }
    impl GpuMemoryBus for ConcurrentArmBus {
        fn read_gpu(&mut self, gpu_va: GpuVAddr, dst: &mut [u8]) -> Result<(), GpuExecError> {
            self.inner.read_gpu(gpu_va, dst)
        }
        fn write_gpu(&mut self, gpu_va: GpuVAddr, src: &[u8]) -> Result<(), GpuExecError> {
            self.inner.write_gpu(gpu_va, src)
        }
        fn increment_syncpoint(&mut self, id: u32) -> Result<(), GpuExecError> {
            self.inner.increment_syncpoint(id)
        }
        fn timestamp_ns(&self) -> u64 {
            self.inner.timestamp_ns()
        }
        fn region_write_epoch_for_gpu_range(
            &self,
            _gpu_va: GpuVAddr,
            _len: ByteLen,
        ) -> Option<u64> {
            Some(self.write_epoch.get())
        }
        fn gmmu_mapping_generation(&self) -> Option<u64> {
            Some(self.gmmu_gen)
        }
        fn arm_ro_gpu_range(
            &mut self,
            gpu_va: GpuVAddr,
            _len: ByteLen,
        ) -> Result<
            Option<Vec<(viberden_types::PageIndex, viberden_types::ContentEpoch)>>,
            GpuExecError,
        > {
            // Simulate a concurrent write happening during arm_ro_gpu_range.
            self.write_epoch.set(self.write_epoch.get() + 1);
            Ok(Some(vec![(
                viberden_types::PageIndex::new(gpu_va.get() / 4096),
                viberden_types::ContentEpoch::new(1),
            )]))
        }
        fn validate_gpu_page_epochs(
            &self,
            _stamps: &[(viberden_types::PageIndex, viberden_types::ContentEpoch)],
        ) -> bool {
            false
        }
        fn validate_gpu_page_epochs_for_range(
            &self,
            _gpu_va: GpuVAddr,
            _len: ByteLen,
            stamps: &[(viberden_types::PageIndex, viberden_types::ContentEpoch)],
        ) -> bool {
            self.validate_gpu_page_epochs(stamps)
        }
    }

    let tex_va = 0x0060_0000u64;
    let mut bus = ConcurrentArmBus {
        inner: SparseBus::default(),
        write_epoch: std::cell::Cell::new(1),
        gmmu_gen: 1,
    };
    bus.inner.write_bytes(tex_va, &[7u8; 64]);
    let header_words = make_tic_a8b8g8r8(tex_va, 4, 2, false, 32, 1);
    let tic = TicDescriptor::decode(header_words).unwrap();
    let mut cache = super::texture_cache::TextureDecodeCache::with_residency_mode(
        viberden_policy::GpuResidencyMode::Resident,
    );
    let mut scratch = DrawScratchBuffers::default();

    let _ = cache
        .get_or_decode(&tic, header_words, &mut bus, &mut scratch)
        .unwrap();
    // `pre_epoch` (1) was captured BEFORE `arm_ro_gpu_range` bumped `write_epoch` to 2.
    // Therefore the next draw MUST NOT take `epoch_fast_hits`!
    let _ = cache
        .get_or_decode(&tic, header_words, &mut bus, &mut scratch)
        .unwrap();
    assert_eq!(cache.epoch_fast_hits, 0);
}

#[test]
fn d5_d6_residency_modes_exact_and_verify() {
    struct ModeMockBus {
        inner: SparseBus,
        write_epoch: u64,
        gmmu_gen: u64,
        arm_calls: u64,
        read_calls: u64,
    }
    impl GpuMemoryBus for ModeMockBus {
        fn read_gpu(&mut self, gpu_va: GpuVAddr, dst: &mut [u8]) -> Result<(), GpuExecError> {
            self.read_calls = self.read_calls.saturating_add(1);
            self.inner.read_gpu(gpu_va, dst)
        }
        fn write_gpu(&mut self, gpu_va: GpuVAddr, src: &[u8]) -> Result<(), GpuExecError> {
            self.inner.write_gpu(gpu_va, src)
        }
        fn increment_syncpoint(&mut self, id: u32) -> Result<(), GpuExecError> {
            self.inner.increment_syncpoint(id)
        }
        fn timestamp_ns(&self) -> u64 {
            self.inner.timestamp_ns()
        }
        fn region_write_epoch_for_gpu_range(
            &self,
            _gpu_va: GpuVAddr,
            _len: ByteLen,
        ) -> Option<u64> {
            Some(self.write_epoch)
        }
        fn gmmu_mapping_generation(&self) -> Option<u64> {
            Some(self.gmmu_gen)
        }
        fn arm_ro_gpu_range(
            &mut self,
            gpu_va: GpuVAddr,
            _len: ByteLen,
        ) -> Result<
            Option<Vec<(viberden_types::PageIndex, viberden_types::ContentEpoch)>>,
            GpuExecError,
        > {
            self.arm_calls = self.arm_calls.saturating_add(1);
            Ok(Some(vec![(
                viberden_types::PageIndex::new(gpu_va.get() / 4096),
                viberden_types::ContentEpoch::new(1),
            )]))
        }
    }

    let tex_va = 0x0070_0000u64;
    let header_words = make_tic_a8b8g8r8(tex_va, 4, 2, false, 32, 1);
    let tic = TicDescriptor::decode(header_words).unwrap();
    let mut scratch = DrawScratchBuffers::default();

    // 1) Exact mode: never arms RO pages, always reads RAM.
    let mut bus_exact = ModeMockBus {
        inner: SparseBus::default(),
        write_epoch: 1,
        gmmu_gen: 1,
        arm_calls: 0,
        read_calls: 0,
    };
    bus_exact.inner.write_bytes(tex_va, &[5u8; 64]);
    let mut cache_exact = super::texture_cache::TextureDecodeCache::with_residency_mode(
        viberden_policy::GpuResidencyMode::Exact,
    );
    let _ = cache_exact
        .get_or_decode(&tic, header_words, &mut bus_exact, &mut scratch)
        .unwrap();
    let _ = cache_exact
        .get_or_decode(&tic, header_words, &mut bus_exact, &mut scratch)
        .unwrap();
    assert_eq!(bus_exact.arm_calls, 0);
    assert_eq!(bus_exact.read_calls, 2);
    assert_eq!(cache_exact.epoch_fast_hits, 0);

    // 2) Verify mode: catches silent RAM mutation when epoch didn't bump, increments `verify_mismatches`,
    //    and returns exact data.
    let mut bus_verify = ModeMockBus {
        inner: SparseBus::default(),
        write_epoch: 1,
        gmmu_gen: 1,
        arm_calls: 0,
        read_calls: 0,
    };
    bus_verify.inner.write_bytes(tex_va, &[5u8; 64]);
    let mut cache_verify = super::texture_cache::TextureDecodeCache::with_residency_mode(
        viberden_policy::GpuResidencyMode::Verify,
    );
    let d0 = cache_verify
        .get_or_decode(&tic, header_words, &mut bus_verify, &mut scratch)
        .unwrap();
    assert_eq!(d0.pixels[0], 5);
    assert_eq!(cache_verify.verify_mismatches, 0);

    // Mutate RAM silently without bumping `write_epoch`.
    bus_verify.inner.write_bytes(tex_va, &[99u8; 64]);
    let d1 = cache_verify
        .get_or_decode(&tic, header_words, &mut bus_verify, &mut scratch)
        .unwrap();
    assert_eq!(d1.pixels[0], 99);
    assert_eq!(cache_verify.verify_mismatches, 1);
}

#[test]
fn o3_volatile_cooldown_resets_invalidation_count_and_exits_volatile() {
    struct CooldownMockBus {
        inner: SparseBus,
        write_epoch: u64,
        page_epoch: u64,
        gmmu_gen: u64,
        arm_calls: u64,
    }
    impl CooldownMockBus {
        fn write_texture_bytes(&mut self, va: u64, data: &[u8]) {
            self.inner.write_bytes(va, data);
            self.write_epoch = self.write_epoch.saturating_add(1);
            self.page_epoch = self.page_epoch.saturating_add(1);
        }
    }
    impl GpuMemoryBus for CooldownMockBus {
        fn read_gpu(&mut self, gpu_va: GpuVAddr, dst: &mut [u8]) -> Result<(), GpuExecError> {
            self.inner.read_gpu(gpu_va, dst)
        }
        fn write_gpu(&mut self, gpu_va: GpuVAddr, src: &[u8]) -> Result<(), GpuExecError> {
            self.inner.write_gpu(gpu_va, src)
        }
        fn increment_syncpoint(&mut self, id: u32) -> Result<(), GpuExecError> {
            self.inner.increment_syncpoint(id)
        }
        fn timestamp_ns(&self) -> u64 {
            self.inner.timestamp_ns()
        }
        fn region_write_epoch_for_gpu_range(
            &self,
            _gpu_va: GpuVAddr,
            _len: ByteLen,
        ) -> Option<u64> {
            Some(self.write_epoch)
        }
        fn gmmu_mapping_generation(&self) -> Option<u64> {
            Some(self.gmmu_gen)
        }
        fn arm_ro_gpu_range(
            &mut self,
            gpu_va: GpuVAddr,
            _len: ByteLen,
        ) -> Result<
            Option<Vec<(viberden_types::PageIndex, viberden_types::ContentEpoch)>>,
            GpuExecError,
        > {
            self.arm_calls = self.arm_calls.saturating_add(1);
            Ok(Some(vec![(
                viberden_types::PageIndex::new(gpu_va.get() / 4096),
                viberden_types::ContentEpoch::new(self.page_epoch),
            )]))
        }
        fn validate_gpu_page_epochs(
            &self,
            stamps: &[(viberden_types::PageIndex, viberden_types::ContentEpoch)],
        ) -> bool {
            stamps
                .iter()
                .all(|&(_, e)| e == viberden_types::ContentEpoch::new(self.page_epoch))
        }
        fn validate_gpu_page_epochs_for_range(
            &self,
            _gpu_va: GpuVAddr,
            _len: ByteLen,
            stamps: &[(viberden_types::PageIndex, viberden_types::ContentEpoch)],
        ) -> bool {
            self.validate_gpu_page_epochs(stamps)
        }
    }

    let tex_va = 0x0080_0000u64;
    let mut bus = CooldownMockBus {
        inner: SparseBus::default(),
        write_epoch: 1,
        page_epoch: 1,
        gmmu_gen: 1,
        arm_calls: 0,
    };
    let mut raw = vec![1u8; 64];
    bus.inner.write_bytes(tex_va, &raw);
    let header_words = make_tic_a8b8g8r8(tex_va, 4, 2, false, 32, 1);
    let tic = TicDescriptor::decode(header_words).unwrap();
    let mut cache = super::texture_cache::TextureDecodeCache::with_residency_mode(
        viberden_policy::GpuResidencyMode::Resident,
    );
    let mut scratch = DrawScratchBuffers::default();

    // Initial miss.
    let _ = cache
        .get_or_decode(&tic, header_words, &mut bus, &mut scratch)
        .unwrap();

    // 3 invalidations (1 below threshold of 4).
    for i in 1..=3u8 {
        raw[0] = i + 10;
        bus.write_texture_bytes(tex_va, &raw);
        let _ = cache
            .get_or_decode(&tic, header_words, &mut bus, &mut scratch)
            .unwrap();
    }
    assert_eq!(cache.volatile_promotions, 0);

    // 64 consecutive unchanged hits -> resets `cpu_invalidation_count` to 0!
    for _ in 0..TEXTURE_VOLATILE_COOLDOWN_HITS {
        let _ = cache
            .get_or_decode(&tic, header_words, &mut bus, &mut scratch)
            .unwrap();
    }
    // Now 3 more invalidations should NOT promote to Volatile (since count was reset to 0).
    for i in 1..=3u8 {
        raw[0] = i + 20;
        bus.write_texture_bytes(tex_va, &raw);
        let _ = cache
            .get_or_decode(&tic, header_words, &mut bus, &mut scratch)
            .unwrap();
    }
    assert_eq!(cache.volatile_promotions, 0);

    // 1 more invalidation (4th) promotes to Volatile.
    raw[0] = 99;
    bus.write_texture_bytes(tex_va, &raw);
    let _ = cache
        .get_or_decode(&tic, header_words, &mut bus, &mut scratch)
        .unwrap();
    assert_eq!(cache.volatile_promotions, 1);

    // 64 consecutive identical content hashes -> exits Volatile!
    for _ in 0..TEXTURE_VOLATILE_COOLDOWN_HITS {
        let _ = cache
            .get_or_decode(&tic, header_words, &mut bus, &mut scratch)
            .unwrap();
    }
    let arms_before_rearm = bus.arm_calls;
    let _ = cache
        .get_or_decode(&tic, header_words, &mut bus, &mut scratch)
        .unwrap();
    assert_eq!(
        bus.arm_calls,
        arms_before_rearm + 1,
        "exiting Volatile must re-arm RO pages on next draw"
    );
}

struct ResidentTestBus {
    inner: SparseBus,
    phys_offset: u64,
    producer_ranges: std::collections::HashMap<u64, (Vec<(u64, u64)>, u64)>,
    mark_calls: u64,
    land_calls: u64,
    rejected_land_calls: u64,
    write_epoch: u64,
    /// Pages written through `cpu_write`; every other page is still at epoch 1.
    page_epochs: std::collections::HashMap<u64, u64>,
}

impl ResidentTestBus {
    fn new(phys_offset: u64) -> Self {
        Self {
            inner: SparseBus::default(),
            phys_offset,
            producer_ranges: std::collections::HashMap::new(),
            mark_calls: 0,
            land_calls: 0,
            rejected_land_calls: 0,
            write_epoch: 1,
            page_epochs: std::collections::HashMap::new(),
        }
    }

    /// Guest CPU write: unlike `inner.write_bytes`, it is visible to epoch-validated caches.
    fn cpu_write(&mut self, va: u64, bytes: &[u8]) {
        self.inner.write_bytes(va, bytes);
        self.write_epoch = self.write_epoch.saturating_add(1);
        for (page, _) in self.page_stamps(va, bytes.len() as u64) {
            self.page_epochs.insert(page.get(), self.write_epoch);
        }
    }

    fn page_stamps(
        &self,
        va: u64,
        len: u64,
    ) -> Vec<(viberden_types::PageIndex, viberden_types::ContentEpoch)> {
        let last = va.saturating_add(len.saturating_sub(1));
        (va / 4096..=last / 4096)
            .map(|page| {
                let epoch = self.page_epochs.get(&page).copied().unwrap_or(1);
                (
                    viberden_types::PageIndex::new(page),
                    viberden_types::ContentEpoch::new(epoch),
                )
            })
            .collect()
    }
}

impl GpuMemoryBus for ResidentTestBus {
    fn read_gpu(&mut self, gpu_va: GpuVAddr, dst: &mut [u8]) -> Result<(), GpuExecError> {
        self.inner.read_gpu(gpu_va, dst)
    }

    fn write_gpu(&mut self, gpu_va: GpuVAddr, src: &[u8]) -> Result<(), GpuExecError> {
        self.inner.write_gpu(gpu_va, src)
    }

    fn increment_syncpoint(&mut self, id: u32) -> Result<(), GpuExecError> {
        self.inner.increment_syncpoint(id)
    }

    fn timestamp_ns(&self) -> u64 {
        self.inner.timestamp_ns()
    }

    fn resolve_gpu_physical_ranges(
        &self,
        gpu_va: GpuVAddr,
        len: ByteLen,
        out: &mut Vec<(u64, u64)>,
    ) -> Result<(), GpuExecError> {
        if len.get() == 0 {
            return Ok(());
        }
        // The real bus fails on any unmapped byte; extent probes stop on that error.
        let end = gpu_va.get().saturating_add(len.get());
        let mapped = self.inner.mem.range(gpu_va.get()..end).count();
        if mapped as u64 != len.get() {
            return Err(GpuExecError::UnmappedGpuVa { gpu_va, len });
        }
        out.push((gpu_va.get().saturating_add(self.phys_offset), len.get()));
        Ok(())
    }

    fn mark_gpu_image_producer_ranges(
        &mut self,
        image_id: u64,
        phys_ranges: &[(u64, u64)],
        work_seq: WorkSeq,
    ) -> Result<(), GpuExecError> {
        self.mark_calls = self.mark_calls.saturating_add(1);
        self.producer_ranges
            .insert(image_id, (phys_ranges.to_vec(), work_seq.get()));
        Ok(())
    }

    fn land_gpu_image_producer_ranges(
        &mut self,
        image_id: u64,
        writes: &[(u64, &[u8])],
        still_current: bool,
    ) -> Result<bool, GpuExecError> {
        if !still_current {
            self.rejected_land_calls = self.rejected_land_calls.saturating_add(1);
            return Ok(false);
        }
        self.land_calls = self.land_calls.saturating_add(1);
        for &(phys_addr, bytes) in writes {
            let va = phys_addr.saturating_sub(self.phys_offset);
            self.inner.write_bytes(va, bytes);
        }
        let _ = self.producer_ranges.remove(&image_id);
        Ok(true)
    }

    fn global_write_epoch(&self) -> Option<u64> {
        Some(self.write_epoch)
    }

    fn gmmu_mapping_generation(&self) -> Option<u64> {
        Some(1)
    }

    fn region_write_epoch_for_gpu_range(&self, _gpu_va: GpuVAddr, _len: ByteLen) -> Option<u64> {
        Some(self.write_epoch)
    }

    fn arm_ro_gpu_range(
        &mut self,
        gpu_va: GpuVAddr,
        len: ByteLen,
    ) -> Result<Option<Vec<(viberden_types::PageIndex, viberden_types::ContentEpoch)>>, GpuExecError>
    {
        Ok(Some(self.page_stamps(gpu_va.get(), len.get())))
    }

    fn validate_gpu_page_epochs_for_range(
        &self,
        gpu_va: GpuVAddr,
        len: ByteLen,
        stamps: &[(viberden_types::PageIndex, viberden_types::ContentEpoch)],
    ) -> bool {
        self.page_stamps(gpu_va.get(), len.get()) == stamps
    }
}

#[test]
fn resident_clear_and_multi_draw_reuse_matches_exact_with_single_landing() {
    let (w, h) = (16u32, 16u32);
    let rt_va = 0x0030_0000u64;
    let rt_bytes = (w * h * 4) as usize;

    let make_rt = |va: u64| Maxwell3dRenderTarget {
        layer_stride: 0,
        is_volume: false,
        slot: 0,
        address: GpuVAddr::new(va),
        width: w * 4,
        height: h,
        depth: 1,
        format: 0xD5,
        layout: Maxwell3dSurfaceLayout::Linear,
        range: GpuVAddrRange::new(GpuVAddr::new(va), ByteLen::new(rt_bytes as u64)).unwrap(),
    };

    let mut exact_bus = ResidentTestBus::new(0x1_0000_0000);
    let _ = setup_texs_depth_blend_bus(&mut exact_bus.inner, w, h);
    exact_bus.inner.map_zero(rt_va, rt_bytes);
    let mut exact_sink = VkMaxwell3dSink::new(VkMaxwell3dSinkConfig {
        validation: true,
        residency_mode: viberden_policy::GpuResidencyMode::Exact,
        ..VkMaxwell3dSinkConfig::default()
    });

    let rt = make_rt(rt_va);
    let clear_cmd = Maxwell3dClearSnapshot {
        rt_index: 0,
        layer: 0,
        rt: Some(rt),
        zeta: None,
        clear_color: [0.25, 0.5, 0.75, 1.0],
        clear_color_bits: [
            0.25f32.to_bits(),
            0.5f32.to_bits(),
            0.75f32.to_bits(),
            1.0f32.to_bits(),
        ],
        clear_depth: 1.0,
        clear_stencil: 0,
        clear_r: true,
        clear_g: true,
        clear_b: true,
        clear_a: true,
        clear_z: false,
        clear_s: false,
        scissor: None,
        window_origin: Maxwell3dWindowOrigin::default(),
        surface_clip: Maxwell3dSurfaceClip::default(),
        framebuffer_srgb: false,
    };
    exact_sink.clear(&clear_cmd, &mut exact_bus).unwrap();
    let mut exact_pixels = vec![0u8; rt_bytes];
    exact_bus
        .read_gpu(GpuVAddr::new(rt_va), &mut exact_pixels)
        .unwrap();
    assert_eq!(exact_sink.finish().unwrap().error_count, 0);

    let mut res_bus = ResidentTestBus::new(0x1_0000_0000);
    let _ = setup_texs_depth_blend_bus(&mut res_bus.inner, w, h);
    res_bus.inner.map_zero(rt_va, rt_bytes);
    let mut res_sink = VkMaxwell3dSink::new(VkMaxwell3dSinkConfig {
        validation: true,
        residency_mode: viberden_policy::GpuResidencyMode::Resident,
        ..VkMaxwell3dSinkConfig::default()
    });
    let land_handle = res_sink.land_handle();

    // Clear + partial-rect clear reuse: 0 RAM landings until explicit land_all_dirty_surfaces.
    res_sink.clear(&clear_cmd, &mut res_bus).unwrap();
    let mut partial_clear = clear_cmd.clone();
    partial_clear.scissor = Some(CoreScissor {
        enabled: true,
        min_x: 0,
        max_x: 8,
        min_y: 0,
        max_y: 8,
    });
    res_sink.clear(&partial_clear, &mut res_bus).unwrap();
    assert!(res_sink.resident_rt_hits() > 0);
    assert_eq!(land_handle.dirty_surface_count(), 1);
    assert_eq!(res_bus.land_calls, 0);

    let landed = land_handle.land_all_dirty_surfaces(&mut res_bus).unwrap();
    assert_eq!(landed, 1);
    assert_eq!(res_sink.resident_rt_landings(), 1);
    assert_eq!(land_handle.dirty_surface_count(), 0);

    let mut res_pixels = vec![0u8; rt_bytes];
    res_bus
        .read_gpu(GpuVAddr::new(rt_va), &mut res_pixels)
        .unwrap();
    assert_eq!(res_pixels, exact_pixels);
    assert_eq!(res_sink.finish().unwrap().error_count, 0);
}

#[test]
fn resident_srgb_unorm_alias_views_share_single_vk_image() {
    let (w, h) = (8u32, 8u32);
    let rt_va = 0x0030_0000u64;
    let rt_bytes = (w * h * 4) as usize;
    let mut bus = ResidentTestBus::new(0x2_0000_0000);
    bus.inner.map_zero(rt_va, rt_bytes);

    let mut sink = VkMaxwell3dSink::new(VkMaxwell3dSinkConfig {
        validation: true,
        residency_mode: viberden_policy::GpuResidencyMode::Resident,
        ..VkMaxwell3dSinkConfig::default()
    });
    let rt = Maxwell3dRenderTarget {
        layer_stride: 0,
        is_volume: false,
        slot: 0,
        address: GpuVAddr::new(rt_va),
        width: w * 4,
        height: h,
        depth: 1,
        format: 0xD5,
        layout: Maxwell3dSurfaceLayout::Linear,
        range: GpuVAddrRange::new(GpuVAddr::new(rt_va), ByteLen::new(rt_bytes as u64)).unwrap(),
    };
    let mut cmd = Maxwell3dClearSnapshot {
        rt_index: 0,
        layer: 0,
        rt: Some(rt),
        zeta: None,
        clear_color: [0.5, 0.25, 0.125, 1.0],
        clear_color_bits: [0; 4],
        clear_depth: 1.0,
        clear_stencil: 0,
        clear_r: true,
        clear_g: true,
        clear_b: true,
        clear_a: true,
        clear_z: false,
        clear_s: false,
        scissor: None,
        window_origin: Maxwell3dWindowOrigin::default(),
        surface_clip: Maxwell3dSurfaceClip::default(),
        framebuffer_srgb: false,
    };
    sink.clear(&cmd, &mut bus).unwrap();
    cmd.framebuffer_srgb = true;
    sink.clear(&cmd, &mut bus).unwrap();

    assert_eq!(sink.land_handle().dirty_surface_count(), 1);
    assert_eq!(sink.resident_rt_misses(), 1);
    assert_eq!(sink.resident_rt_hits(), 1);
    assert_eq!(sink.finish().unwrap().error_count, 0);
}

#[test]
fn resident_color_and_zeta_stay_resident_together_across_clears() {
    let (w, h) = (8u32, 8u32);
    let rt_va = 0x0030_0000u64;
    let zeta_va = 0x0031_0000u64;
    let bytes = (w * h * 4) as usize;
    let mut bus = ResidentTestBus::new(0x3_0000_0000);
    bus.inner.map_zero(rt_va, bytes);
    bus.inner.map_zero(zeta_va, bytes);

    let mut sink = VkMaxwell3dSink::new(VkMaxwell3dSinkConfig {
        validation: true,
        residency_mode: viberden_policy::GpuResidencyMode::Resident,
        ..VkMaxwell3dSinkConfig::default()
    });
    let rt = Maxwell3dRenderTarget {
        layer_stride: 0,
        is_volume: false,
        slot: 0,
        address: GpuVAddr::new(rt_va),
        width: w * 4,
        height: h,
        depth: 1,
        format: 0xD5,
        layout: Maxwell3dSurfaceLayout::Linear,
        range: GpuVAddrRange::new(GpuVAddr::new(rt_va), ByteLen::new(bytes as u64)).unwrap(),
    };
    let zeta = Maxwell3dZetaTarget {
        layer_stride: 0,
        is_volume: false,
        address: GpuVAddr::new(zeta_va),
        width: w,
        height: h,
        depth: 1,
        format: 0x0A,
        layout: Maxwell3dSurfaceLayout::Linear,
        enabled: true,
        range: GpuVAddrRange::new(GpuVAddr::new(zeta_va), ByteLen::new(bytes as u64)).unwrap(),
    };
    let cmd = Maxwell3dClearSnapshot {
        rt_index: 0,
        layer: 0,
        rt: Some(rt),
        zeta: Some(zeta),
        clear_color: [0.0, 1.0, 0.0, 1.0],
        clear_color_bits: [0; 4],
        clear_depth: 0.5,
        clear_stencil: 0,
        clear_r: true,
        clear_g: true,
        clear_b: true,
        clear_a: true,
        clear_z: true,
        clear_s: false,
        scissor: None,
        window_origin: Maxwell3dWindowOrigin::default(),
        surface_clip: Maxwell3dSurfaceClip::default(),
        framebuffer_srgb: false,
    };
    sink.clear(&cmd, &mut bus).unwrap();
    sink.clear(&cmd, &mut bus).unwrap();
    assert_eq!(sink.land_handle().dirty_surface_count(), 2);
    assert_eq!(sink.resident_rt_misses(), 2);
    assert_eq!(sink.resident_rt_hits(), 2);

    let landed = sink
        .land_handle()
        .land_all_dirty_surfaces(&mut bus)
        .unwrap();
    assert_eq!(landed, 2);
    assert_eq!(sink.land_handle().dirty_surface_count(), 0);
    assert_eq!(sink.finish().unwrap().error_count, 0);
}

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "follows one surface from render target to texture"
)]
fn resident_rt_as_texture_and_feedback_loop_copy_zero_ram_bounce() {
    let mut bus = ResidentTestBus::new(0x4_0000_0000);
    let (w, h) = (16u32, 16u32);
    let (vb_len, ib_len) = setup_texs_depth_blend_bus(&mut bus.inner, w, h);
    let (rt0_va, rt1_va, zeta_va) = (0x0030_0000u64, 0x0032_0000u64, 0x0031_0000u64);
    let (ib_va, cb_va, header_va, sampler_va) = (
        0x0021_0000u64,
        0x0022_0000u64,
        0x0023_0000u64,
        0x0024_0000u64,
    );
    let rt_bytes = (w * h * 4) as usize;
    bus.inner.map_zero(rt0_va, rt_bytes);
    bus.inner.map_zero(rt1_va, rt_bytes);
    bus.inner.map_zero(zeta_va, rt_bytes);

    // Point TIC 0 at `rt0_va` (16x16 A8B8G8R8_UNORM).
    let tic_rt0 = make_tic_a8b8g8r8(rt0_va, w, h, false, w * 4, 1);
    let tic_bytes: Vec<u8> = tic_rt0.iter().flat_map(|w| w.to_le_bytes()).collect();
    bus.inner.write_bytes(header_va, &tic_bytes);

    let mut sink = VkMaxwell3dSink::new(VkMaxwell3dSinkConfig {
        validation: true,
        residency_mode: viberden_policy::GpuResidencyMode::Resident,
        ..VkMaxwell3dSinkConfig::default()
    });
    let rt0 = Maxwell3dRenderTarget {
        layer_stride: 0,
        is_volume: false,
        slot: 0,
        address: GpuVAddr::new(rt0_va),
        width: w * 4,
        height: h,
        depth: 1,
        format: 0xD5,
        layout: Maxwell3dSurfaceLayout::Linear,
        range: GpuVAddrRange::new(GpuVAddr::new(rt0_va), ByteLen::new(rt_bytes as u64)).unwrap(),
    };
    let rt1 = Maxwell3dRenderTarget {
        layer_stride: 0,
        is_volume: false,
        slot: 0,
        address: GpuVAddr::new(rt1_va),
        width: w * 4,
        height: h,
        depth: 1,
        format: 0xD5,
        layout: Maxwell3dSurfaceLayout::Linear,
        range: GpuVAddrRange::new(GpuVAddr::new(rt1_va), ByteLen::new(rt_bytes as u64)).unwrap(),
    };

    // 1. Clear RT0 and RT1 on GPU (resident).
    let clear_rt0 = Maxwell3dClearSnapshot {
        rt_index: 0,
        layer: 0,
        rt: Some(rt0),
        zeta: None,
        clear_color: [1.0, 0.0, 0.0, 1.0],
        clear_color_bits: [0; 4],
        clear_depth: 1.0,
        clear_stencil: 0,
        clear_r: true,
        clear_g: true,
        clear_b: true,
        clear_a: true,
        clear_z: false,
        clear_s: false,
        scissor: None,
        window_origin: Maxwell3dWindowOrigin::default(),
        surface_clip: Maxwell3dSurfaceClip::default(),
        framebuffer_srgb: false,
    };
    sink.clear(&clear_rt0, &mut bus).unwrap();
    let mut clear_rt1 = clear_rt0.clone();
    clear_rt1.rt = Some(rt1);
    sink.clear(&clear_rt1, &mut bus).unwrap();

    // 2. Draw into RT1 sampling RT0 -> resident_rt_as_tex_hits > 0.
    let mut draw_rt1 = sample_draw_snapshot(rt1);
    draw_rt1.viewport.clip.width = u16::try_from(w).unwrap();
    draw_rt1.viewport.clip.height = u16::try_from(h).unwrap();
    draw_rt1.scissor.max_x = u16::try_from(w).unwrap();
    draw_rt1.scissor.max_y = u16::try_from(h).unwrap();
    draw_rt1.tic_pool = Maxwell3dDescriptorPool {
        address: GpuVAddr::new(header_va),
        limit: 4,
    };
    draw_rt1.tsc_pool = Maxwell3dDescriptorPool {
        address: GpuVAddr::new(sampler_va),
        limit: 4,
    };
    let _ = (vb_len, ib_len, ib_va, cb_va);
    // Verify RT-as-texture lookup directly via `try_resolve_resident_tex_binding` and feedback guard.
    let snapshots = sink
        .query_resident_surfaces(&ActiveSessionKey::single(
            w,
            h,
            MaxwellRtFormat::A8B8G8R8Unorm,
            None,
            crate::maxwell_3d_state::Maxwell3dSampleCount::S1,
        ))
        .unwrap();
    let tic = TicDescriptor::decode(tic_rt0).unwrap();
    let rt1_write_ranges = vec![(rt1_va + 0x4_0000_0000, rt_bytes as u64)];
    let mut phys_cache = PhysRangeCache::default();
    let land_handle_direct = sink.land_handle();
    let mut lookup_direct = ResidentTexLookupCtx {
        snapshots: &snapshots,
        snapshot_first_phys: None,
        topology_epoch: 0,
        land_epoch: 0,
        active_write_ranges: &rt1_write_ranges,
        land_handle: &land_handle_direct,
        phys_range_cache: &mut phys_cache,
        out_bindings: Vec::new(),
        out_guest_ranges: Vec::new(),
        as_tex_hits: &sink.resident_rt_as_tex_hits,
        feedback_copies: &sink.resident_rt_feedback_copies,
        skipped_stale_resident: false,
        any_clean_resident_hit: false,
        out_heap_candidates: Vec::new(),
        out_heap_mip_candidates: Vec::new(),
    };
    assert!(
        try_resolve_resident_tex_binding(
            &tic,
            ShaderStage::Fragment,
            0,
            TexTarget::Color2D,
            Maxwell3dSamplerConfig::default(),
            false,
            &mut lookup_direct,
            &mut bus,
        )
        .unwrap()
        .0
    );
    assert_eq!(sink.resident_rt_as_tex_hits(), 1);
    assert_eq!(sink.resident_rt_feedback_copies(), 0);

    let rt0_write_ranges = vec![(rt0_va + 0x4_0000_0000, rt_bytes as u64)];
    let land_handle_fb = sink.land_handle();
    let mut lookup_feedback = ResidentTexLookupCtx {
        snapshots: &snapshots,
        snapshot_first_phys: None,
        topology_epoch: 0,
        land_epoch: 0,
        active_write_ranges: &rt0_write_ranges,
        land_handle: &land_handle_fb,
        phys_range_cache: &mut phys_cache,
        out_bindings: Vec::new(),
        out_guest_ranges: Vec::new(),
        as_tex_hits: &sink.resident_rt_as_tex_hits,
        feedback_copies: &sink.resident_rt_feedback_copies,
        skipped_stale_resident: false,
        any_clean_resident_hit: false,
        out_heap_candidates: Vec::new(),
        out_heap_mip_candidates: Vec::new(),
    };
    assert!(
        try_resolve_resident_tex_binding(
            &tic,
            ShaderStage::Fragment,
            0,
            TexTarget::Color2D,
            Maxwell3dSamplerConfig::default(),
            false,
            &mut lookup_feedback,
            &mut bus,
        )
        .unwrap()
        .0
    );
    assert_eq!(sink.resident_rt_feedback_copies(), 1);
    assert_eq!(bus.land_calls, 0);
    assert_eq!(sink.finish().unwrap().error_count, 0);
}

#[test]
fn resident_stale_producer_gen_landing_rejected_cleanly() {
    let mut bus = ResidentTestBus::new(0x5_0000_0000);
    let payload = [0xABu8; 64];
    bus.inner.write_bytes(0x1000, &[0x11u8; 64]);
    let committed = bus
        .land_gpu_image_producer_ranges(42, &[(0x5_0000_1000, &payload)], false)
        .unwrap();
    assert!(!committed);
    assert_eq!(bus.rejected_land_calls, 1);
    let mut check = [0u8; 64];
    bus.read_gpu(GpuVAddr::new(0x1000), &mut check).unwrap();
    assert_eq!(check, [0x11u8; 64]);
}

#[test]
fn resident_readonly_zeta_samples_directly_and_writable_zeta_copies() {
    let mut bus = ResidentTestBus::new(0x6_0000_0000);
    let (w, h) = (16u32, 16u32);
    let (vb_len, _ib_len) = setup_texs_depth_blend_bus(&mut bus.inner, w, h);
    let (rt_va, zeta_va) = (0x0030_0000u64, 0x0031_0000u64);
    let (header_va, sampler_va) = (0x0023_0000u64, 0x0024_0000u64);
    let bytes = (w * h * 4) as usize;
    bus.inner.map_zero(rt_va, bytes);
    bus.inner.map_zero(zeta_va, bytes);

    // Point TIC 0 at `zeta_va` with Z32_FLOAT depth format (`0x2F`) and Float component types.
    let mut tic_zeta = make_tic_a8b8g8r8(zeta_va, w, h, false, w * 4, 1);
    let float_ct = viberden_hw_spec::maxwell::ComponentType::Float as u32;
    tic_zeta[0] = (tic_zeta[0] & !0x0007_FFFF)
        | 0x2F
        | (float_ct << 7)
        | (float_ct << 10)
        | (float_ct << 13)
        | (float_ct << 16);
    let tic_bytes: Vec<u8> = tic_zeta.iter().flat_map(|w| w.to_le_bytes()).collect();
    bus.inner.write_bytes(header_va, &tic_bytes);

    let mut sink = VkMaxwell3dSink::new(VkMaxwell3dSinkConfig {
        validation: true,
        residency_mode: viberden_policy::GpuResidencyMode::Resident,
        ..VkMaxwell3dSinkConfig::default()
    });
    let rt = Maxwell3dRenderTarget {
        layer_stride: 0,
        is_volume: false,
        slot: 0,
        address: GpuVAddr::new(rt_va),
        width: w * 4,
        height: h,
        depth: 1,
        format: 0xD5,
        layout: Maxwell3dSurfaceLayout::Linear,
        range: GpuVAddrRange::new(GpuVAddr::new(rt_va), ByteLen::new(bytes as u64)).unwrap(),
    };
    let zeta = Maxwell3dZetaTarget {
        layer_stride: 0,
        is_volume: false,
        address: GpuVAddr::new(zeta_va),
        width: w,
        height: h,
        depth: 1,
        format: 0x0A,
        layout: Maxwell3dSurfaceLayout::Linear,
        enabled: true,
        range: GpuVAddrRange::new(GpuVAddr::new(zeta_va), ByteLen::new(bytes as u64)).unwrap(),
    };
    let clear_cmd = Maxwell3dClearSnapshot {
        rt_index: 0,
        layer: 0,
        rt: Some(rt),
        zeta: Some(zeta),
        clear_color: [0.0, 0.0, 0.0, 1.0],
        clear_color_bits: [0; 4],
        clear_depth: 0.5,
        clear_stencil: 0,
        clear_r: true,
        clear_g: true,
        clear_b: true,
        clear_a: true,
        clear_z: true,
        clear_s: false,
        scissor: None,
        window_origin: Maxwell3dWindowOrigin::default(),
        surface_clip: Maxwell3dSurfaceClip::default(),
        framebuffer_srgb: false,
    };
    sink.clear(&clear_cmd, &mut bus).unwrap();

    let mut draw_cmd = sample_draw_snapshot(rt);
    draw_cmd.zeta = Some(zeta);
    draw_cmd.depth_state.test_enable = true;
    draw_cmd.depth_state.write_enable = false;
    draw_cmd.stencil_enable = false;
    draw_cmd.vertex_program.gpu_va = GpuVAddr::new(0x0010_0000);
    draw_cmd.fragment_program.gpu_va = GpuVAddr::new(0x0010_0400);
    draw_cmd.const_buffers[BIND_GROUP_STAGE_FRAGMENT][0] = Some(Maxwell3dConstBufferBinding {
        address: GpuVAddr::new(0x0022_0000),
        size: 16,
    });
    let vb_u64 = u64::try_from(vb_len).unwrap();
    draw_cmd.vertex_streams = vec![Maxwell3dVertexStream {
        index: 0,
        gpu_va: GpuVAddr::new(0x0020_0000),
        limit: GpuVAddr::new(0x0020_0000 + vb_u64 - 1),
        stride: 0x18,
        divisor: 0,
        instanced: false,
        range: GpuVAddrRange::new(GpuVAddr::new(0x0020_0000), ByteLen::new(vb_u64)).unwrap(),
    }];
    draw_cmd.vertex_attribs = vec![
        Maxwell3dVertexAttrib {
            location: 0,
            stream: 0,
            offset: 0,
            format: 7,
            size: 0x01,
            bgra: false,
            constant: false,
        },
        Maxwell3dVertexAttrib {
            location: 1,
            stream: 0,
            offset: 16,
            format: 7,
            size: 0x12,
            bgra: false,
            constant: false,
        },
    ];
    draw_cmd.viewport.clip.width = u16::try_from(w).unwrap();
    draw_cmd.viewport.clip.height = u16::try_from(h).unwrap();
    draw_cmd.scissor.max_x = u16::try_from(w).unwrap();
    draw_cmd.scissor.max_y = u16::try_from(h).unwrap();
    draw_cmd.tic_pool = Maxwell3dDescriptorPool {
        address: GpuVAddr::new(header_va),
        limit: 4,
    };
    draw_cmd.tsc_pool = Maxwell3dDescriptorPool {
        address: GpuVAddr::new(sampler_va),
        limit: 4,
    };
    if let Err(e) = sink.draw(&draw_cmd, &mut bus) {
        panic!(
            "draw failed: {e:?}, last_vk_error={:?}",
            sink.last_vk_error()
        );
    }

    // Read-only depth can be attached and sampled at once, so nothing is copied.
    assert_eq!(sink.resident_rt_feedback_copies(), 0);
    assert!(sink.resident_rt_as_tex_hits() > 0);

    // Writing the depth being sampled is a feedback loop and needs a copy.
    draw_cmd.depth_state.write_enable = true;
    sink.draw(&draw_cmd, &mut bus).unwrap();
    assert!(sink.resident_rt_feedback_copies() > 0);
    assert_eq!(sink.finish().unwrap().error_count, 0);
}

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "end-to-end [B1] probe exercises initial read, red clear, and blue clear without helper fragmentation"
)]
fn probe_b1_texture_2d_no_mipmap_sees_updated_rt_after_clear() {
    let mut bus = ResidentTestBus::new(0x5_0000_0000);
    let (w, h) = (16u32, 16u32);
    let rt_va = 0x0030_0000u64;
    let header_va = 0x0023_0000u64;
    let sampler_va = 0x0024_0000u64;
    let cbuf_va = 0x0022_0000u64;
    let bytes = (w * h * 4) as usize;
    bus.inner.map_zero(rt_va, bytes);
    // `tex_type = 7` is `Texture2DNoMipmap`.
    let tic_nomip = make_tic_a8b8g8r8(rt_va, w, h, false, w * 4, 7);
    let decoded_tic = TicDescriptor::decode(tic_nomip).unwrap();
    assert_eq!(
        decoded_tic.texture_type,
        viberden_hw_spec::maxwell::TextureType::Texture2DNoMipmap
    );
    bus.inner.write_bytes(
        header_va,
        &tic_nomip
            .iter()
            .flat_map(|x| x.to_le_bytes())
            .collect::<Vec<_>>(),
    );
    bus.inner.write_bytes(
        sampler_va,
        &make_tsc(0, 0, 1, 1)
            .iter()
            .flat_map(|x| x.to_le_bytes())
            .collect::<Vec<_>>(),
    );
    bus.inner.write_bytes(cbuf_va, &0u32.to_le_bytes());

    let rt = Maxwell3dRenderTarget {
        layer_stride: 0,
        is_volume: false,
        slot: 0,
        address: GpuVAddr::new(rt_va),
        width: w * 4,
        height: h,
        depth: 1,
        format: 0xD5,
        layout: Maxwell3dSurfaceLayout::Linear,
        range: GpuVAddrRange::new(GpuVAddr::new(rt_va), ByteLen::new(bytes as u64)).unwrap(),
    };
    let mut clear_cmd = Maxwell3dClearSnapshot {
        rt_index: 0,
        layer: 0,
        rt: Some(rt),
        zeta: None,
        clear_color: [0.0, 0.0, 0.0, 1.0],
        clear_color_bits: [0; 4],
        clear_depth: 1.0,
        clear_stencil: 0,
        clear_r: true,
        clear_g: true,
        clear_b: true,
        clear_a: true,
        clear_z: false,
        clear_s: false,
        scissor: None,
        window_origin: Maxwell3dWindowOrigin::default(),
        surface_clip: Maxwell3dSurfaceClip::default(),
        framebuffer_srgb: false,
    };
    let mut sink = VkMaxwell3dSink::new(VkMaxwell3dSinkConfig {
        validation: true,
        residency_mode: viberden_policy::GpuResidencyMode::Resident,
        ..VkMaxwell3dSinkConfig::default()
    });
    sink.clear(&clear_cmd, &mut bus).unwrap();

    let bindings = [viberden_shader::Texture2dBinding {
        binding: texture_2d_descriptor_binding(ShaderStage::Fragment, 0),
        cbuf_binding: Some(0),
        cbuf_byte_offset: 0,
        target: viberden_shader::TexTarget::Color2D,
        query_only: false,
    }];
    let mut cbufs = [None; 16];
    cbufs[0] = Some(Maxwell3dConstBufferBinding {
        address: GpuVAddr::new(cbuf_va),
        size: 16,
    });
    let hdr_pool = Maxwell3dDescriptorPool {
        address: GpuVAddr::new(header_va),
        limit: 4,
    };
    let smp_pool = Maxwell3dDescriptorPool {
        address: GpuVAddr::new(sampler_va),
        limit: 4,
    };
    let session_key = ActiveSessionKey::single(
        w,
        h,
        MaxwellRtFormat::A8B8G8R8Unorm,
        None,
        crate::maxwell_3d_state::Maxwell3dSampleCount::S1,
    );

    // `Texture2DNoMipmap` binds the live surface, so each clear is what the next draw samples:
    // nothing is decoded from (stale) guest RAM.
    let mut phys_cache = PhysRangeCache::default();
    for (round, color) in [
        [0.0, 0.0, 0.0, 1.0],
        [1.0, 0.0, 0.0, 1.0],
        [0.0, 0.0, 1.0, 1.0],
    ]
    .into_iter()
    .enumerate()
    {
        clear_cmd.clear_color = color;
        sink.clear(&clear_cmd, &mut bus).unwrap();
        let snaps = sink.query_resident_surfaces(&session_key).unwrap();
        let land_handle = sink.land_handle();
        let mut ctx = ResidentTexLookupCtx {
            snapshots: &snaps,
            snapshot_first_phys: None,
            topology_epoch: 0,
            land_epoch: 0,
            active_write_ranges: &[],
            land_handle: &land_handle,
            phys_range_cache: &mut phys_cache,
            out_bindings: Vec::new(),
            out_guest_ranges: Vec::new(),
            as_tex_hits: &sink.resident_rt_as_tex_hits,
            feedback_copies: &sink.resident_rt_feedback_copies,
            skipped_stale_resident: false,
            any_clean_resident_hit: false,
            out_heap_candidates: Vec::new(),
            out_heap_mip_candidates: Vec::new(),
        };
        let decoded = fetch_maxwell_textures_2d_inner(
            ShaderStage::Fragment,
            &bindings,
            &cbufs,
            None,
            0,
            true,
            hdr_pool,
            smp_pool,
            false,
            &mut bus,
            Some(&mut sink.texture_cache),
            None,
            None,
            Some(&mut ctx),
        )
        .unwrap();
        assert!(decoded.is_empty(), "round {round}");
        assert_eq!(snaps.len(), 1);
        assert!(snaps[0].dirty_on_gpu);
        assert!(matches!(
            &ctx.out_bindings[..],
            [(
                ResidentTexBinding {
                    source: ResidentTexSource::Direct { surface_key, .. },
                    ..
                },
                _
            )] if *surface_key == snaps[0].key
        ));
    }
    sink.land_handle()
        .land_all_dirty_surfaces(&mut bus)
        .unwrap();
    assert_eq!(bus.inner.read_bytes(rt_va, 4), [0, 0, 255, 255]);
    assert_eq!(sink.finish().unwrap().error_count, 0);
}

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "end-to-end [B2] probe exercises both Direct color and Direct depth sampling with VL and exact comparison"
)]
fn probe_b2_direct_color_and_depth_sampling_passes_vl_and_matches_exact() {
    let (w, h) = (16u32, 16u32);
    let (rt0_va, rt1_va, zeta_va) = (0x0030_0000u64, 0x0032_0000u64, 0x0031_0000u64);
    let (header_va, sampler_va, cbuf_va) = (0x0023_0000u64, 0x0024_0000u64, 0x0022_0000u64);
    let bytes = (w * h * 4) as usize;

    let setup_bus = |bus: &mut ResidentTestBus| -> u64 {
        let (vb_len, _ib_len) = setup_texs_depth_blend_bus(&mut bus.inner, w, h);
        bus.inner.map_zero(rt0_va, bytes);
        bus.inner.map_zero(rt1_va, bytes);
        bus.inner.map_zero(zeta_va, bytes);
        bus.inner.write_bytes(
            sampler_va,
            &make_tsc(0, 0, 1, 1)
                .iter()
                .flat_map(|x| x.to_le_bytes())
                .collect::<Vec<_>>(),
        );
        bus.inner.write_bytes(cbuf_va, &0u32.to_le_bytes());
        vb_len as u64
    };

    let rt0 = Maxwell3dRenderTarget {
        layer_stride: 0,
        is_volume: false,
        slot: 0,
        address: GpuVAddr::new(rt0_va),
        width: w * 4,
        height: h,
        depth: 1,
        format: 0xD5,
        layout: Maxwell3dSurfaceLayout::Linear,
        range: GpuVAddrRange::new(GpuVAddr::new(rt0_va), ByteLen::new(bytes as u64)).unwrap(),
    };
    let rt1 = Maxwell3dRenderTarget {
        layer_stride: 0,
        is_volume: false,
        slot: 0,
        address: GpuVAddr::new(rt1_va),
        width: w * 4,
        height: h,
        depth: 1,
        format: 0xD5,
        layout: Maxwell3dSurfaceLayout::Linear,
        range: GpuVAddrRange::new(GpuVAddr::new(rt1_va), ByteLen::new(bytes as u64)).unwrap(),
    };
    let zeta = viberden_gpu_core::Maxwell3dZetaTarget {
        layer_stride: 0,
        is_volume: false,
        address: GpuVAddr::new(zeta_va),
        width: w,
        height: h,
        depth: 1,
        format: 0x0A,
        layout: Maxwell3dSurfaceLayout::Linear,
        enabled: true,
        range: GpuVAddrRange::new(GpuVAddr::new(zeta_va), ByteLen::new(bytes as u64)).unwrap(),
    };

    let tic_color = make_tic_a8b8g8r8(rt0_va, w, h, false, w * 4, 1);
    let mut tic_z = make_tic_a8b8g8r8(zeta_va, w, h, false, w * 4, 1);
    let float_ct = viberden_hw_spec::maxwell::ComponentType::Float as u32;
    tic_z[0] = (tic_z[0] & !0x0007_FFFF)
        | 0x2F
        | (float_ct << 7)
        | (float_ct << 10)
        | (float_ct << 13)
        | (float_ct << 16);

    let make_draw = |vb_u64: u64| {
        let mut draw_cmd = sample_draw_snapshot(rt1);
        draw_cmd.zeta = None;
        draw_cmd.depth_state.test_enable = false;
        draw_cmd.depth_state.write_enable = false;
        draw_cmd.vertex_program.gpu_va = GpuVAddr::new(0x0010_0000);
        draw_cmd.fragment_program.gpu_va = GpuVAddr::new(0x0010_0400);
        draw_cmd.const_buffers[BIND_GROUP_STAGE_FRAGMENT][0] = Some(Maxwell3dConstBufferBinding {
            address: GpuVAddr::new(cbuf_va),
            size: 16,
        });
        draw_cmd.vertex_streams = vec![Maxwell3dVertexStream {
            index: 0,
            gpu_va: GpuVAddr::new(0x0020_0000),
            limit: GpuVAddr::new(0x0020_0000 + vb_u64 - 1),
            stride: 0x18,
            divisor: 0,
            instanced: false,
            range: GpuVAddrRange::new(GpuVAddr::new(0x0020_0000), ByteLen::new(vb_u64)).unwrap(),
        }];
        draw_cmd.vertex_attribs = vec![
            Maxwell3dVertexAttrib {
                location: 0,
                stream: 0,
                offset: 0,
                format: 7,
                size: 0x01,
                bgra: false,
                constant: false,
            },
            Maxwell3dVertexAttrib {
                location: 1,
                stream: 0,
                offset: 16,
                format: 7,
                size: 0x12,
                bgra: false,
                constant: false,
            },
        ];
        draw_cmd.viewport.clip.width = u16::try_from(w).unwrap();
        draw_cmd.viewport.clip.height = u16::try_from(h).unwrap();
        draw_cmd.scissor.max_x = u16::try_from(w).unwrap();
        draw_cmd.scissor.max_y = u16::try_from(h).unwrap();
        draw_cmd.tic_pool = Maxwell3dDescriptorPool {
            address: GpuVAddr::new(header_va),
            limit: 4,
        };
        draw_cmd.tsc_pool = Maxwell3dDescriptorPool {
            address: GpuVAddr::new(sampler_va),
            limit: 4,
        };
        draw_cmd
    };

    let clear_rt0 = Maxwell3dClearSnapshot {
        rt_index: 0,
        layer: 0,
        rt: Some(rt0),
        zeta: None,
        clear_color: [0.5, 0.25, 0.75, 1.0],
        clear_color_bits: [0; 4],
        clear_depth: 1.0,
        clear_stencil: 0,
        clear_r: true,
        clear_g: true,
        clear_b: true,
        clear_a: true,
        clear_z: false,
        clear_s: false,
        scissor: None,
        window_origin: Maxwell3dWindowOrigin::default(),
        surface_clip: Maxwell3dSurfaceClip::default(),
        framebuffer_srgb: false,
    };
    let clear_rt1_zeta = Maxwell3dClearSnapshot {
        rt_index: 0,
        layer: 0,
        rt: Some(rt1),
        zeta: Some(zeta),
        clear_color: [0.0, 0.0, 0.0, 1.0],
        clear_color_bits: [0; 4],
        clear_depth: 0.25,
        clear_stencil: 0,
        clear_r: true,
        clear_g: true,
        clear_b: true,
        clear_a: true,
        clear_z: true,
        clear_s: false,
        scissor: None,
        window_origin: Maxwell3dWindowOrigin::default(),
        surface_clip: Maxwell3dSurfaceClip::default(),
        framebuffer_srgb: false,
    };

    // Run sequence on Exact vs Resident:
    // 1) Color RT0 direct sampling into RT1.
    // 2) ZETA direct sampling into RT1 (no depth attachment).
    let mut exact_bus = ResidentTestBus::new(0x6_0000_0000);
    let exact_vb = setup_bus(&mut exact_bus);
    let exact_draw = make_draw(exact_vb);
    let mut exact_sink = VkMaxwell3dSink::new(VkMaxwell3dSinkConfig {
        validation: true,
        residency_mode: viberden_policy::GpuResidencyMode::Exact,
        ..VkMaxwell3dSinkConfig::default()
    });
    exact_sink.clear(&clear_rt0, &mut exact_bus).unwrap();
    exact_sink.clear(&clear_rt1_zeta, &mut exact_bus).unwrap();
    exact_bus.cpu_write(
        header_va,
        &tic_color
            .iter()
            .flat_map(|x| x.to_le_bytes())
            .collect::<Vec<_>>(),
    );
    exact_sink.draw(&exact_draw, &mut exact_bus).unwrap();
    let mut exact_color_px = vec![0u8; bytes];
    exact_bus
        .read_gpu(GpuVAddr::new(rt1_va), &mut exact_color_px)
        .unwrap();
    exact_bus.cpu_write(
        header_va,
        &tic_z
            .iter()
            .flat_map(|x| x.to_le_bytes())
            .collect::<Vec<_>>(),
    );
    exact_sink.draw(&exact_draw, &mut exact_bus).unwrap();
    let mut exact_depth_px = vec![0u8; bytes];
    exact_bus
        .read_gpu(GpuVAddr::new(rt1_va), &mut exact_depth_px)
        .unwrap();
    assert_eq!(exact_sink.finish().unwrap().error_count, 0);

    let mut res_bus = ResidentTestBus::new(0x6_1000_0000);
    let res_vb = setup_bus(&mut res_bus);
    let res_draw = make_draw(res_vb);
    let mut sink = VkMaxwell3dSink::new(VkMaxwell3dSinkConfig {
        validation: true,
        residency_mode: viberden_policy::GpuResidencyMode::Resident,
        ..VkMaxwell3dSinkConfig::default()
    });
    sink.clear(&clear_rt0, &mut res_bus).unwrap();
    sink.clear(&clear_rt1_zeta, &mut res_bus).unwrap();
    res_bus.cpu_write(
        header_va,
        &tic_color
            .iter()
            .flat_map(|x| x.to_le_bytes())
            .collect::<Vec<_>>(),
    );
    sink.draw(&res_draw, &mut res_bus).unwrap();
    let color_hits = sink.resident_rt_as_tex_hits();
    assert!(color_hits > 0, "Color RT direct sampling must hit");
    // Land RT1 alone: a landed ZETA would be clean without page stamps, hence not sampled directly.
    let rt1_phys = [(0x6_1000_0000 + rt1_va, bytes as u64)];
    sink.land_handle()
        .land_overlapping_phys_ranges(&rt1_phys, &mut res_bus)
        .unwrap();
    let mut res_color_px = vec![0u8; bytes];
    res_bus
        .read_gpu(GpuVAddr::new(rt1_va), &mut res_color_px)
        .unwrap();
    assert_eq!(res_color_px, exact_color_px);

    res_bus.cpu_write(
        header_va,
        &tic_z
            .iter()
            .flat_map(|x| x.to_le_bytes())
            .collect::<Vec<_>>(),
    );
    sink.draw(&res_draw, &mut res_bus).unwrap();
    assert!(
        sink.resident_rt_as_tex_hits() > color_hits,
        "ZETA depth direct sampling must hit"
    );
    sink.land_handle()
        .land_all_dirty_surfaces(&mut res_bus)
        .unwrap();
    let mut res_depth_px = vec![0u8; bytes];
    res_bus
        .read_gpu(GpuVAddr::new(rt1_va), &mut res_depth_px)
        .unwrap();
    assert_eq!(res_depth_px, exact_depth_px);
    assert_eq!(sink.finish().unwrap().error_count, 0);
}

#[test]
fn probe_b3_same_phys_incompatible_format_color_and_zeta() {
    let (w, h) = (16u32, 16u32);
    let va = 0x0030_0000u64;
    let bytes = (w * h * 4) as usize;
    let mk_rt = |fmt: u32| Maxwell3dRenderTarget {
        layer_stride: 0,
        is_volume: false,
        slot: 0,
        address: GpuVAddr::new(va),
        width: w * 4,
        height: h,
        depth: 1,
        format: fmt,
        layout: Maxwell3dSurfaceLayout::Linear,
        range: GpuVAddrRange::new(GpuVAddr::new(va), ByteLen::new(bytes as u64)).unwrap(),
    };
    let mut clear_cmd = Maxwell3dClearSnapshot {
        rt_index: 0,
        layer: 0,
        rt: Some(mk_rt(MaxwellRtFormat::A8B8G8R8Unorm.raw())),
        zeta: None,
        clear_color: [0.5, 0.25, 0.75, 1.0],
        clear_color_bits: [0; 4],
        clear_depth: 1.0,
        clear_stencil: 0,
        clear_r: true,
        clear_g: true,
        clear_b: true,
        clear_a: true,
        clear_z: false,
        clear_s: false,
        scissor: None,
        window_origin: Maxwell3dWindowOrigin::default(),
        surface_clip: Maxwell3dSurfaceClip::default(),
        framebuffer_srgb: false,
    };
    let rgba8_full = clear_cmd.clone();
    // Same phys range, incompatible 4-bpp color format.
    clear_cmd.rt = Some(mk_rt(MaxwellRtFormat::A2B10G10R10Unorm.raw()));
    let a2b10_full = clear_cmd.clone();
    let mut rgba8_partial = rgba8_full.clone();
    rgba8_partial.scissor = Some(CoreScissor {
        enabled: true,
        min_x: 0,
        max_x: 8,
        min_y: 0,
        max_y: 8,
    });

    let run = |mode| {
        let mut bus = ResidentTestBus::new(0x7_0000_0000);
        bus.inner.map_zero(va, bytes);
        let mut sink = VkMaxwell3dSink::new(VkMaxwell3dSinkConfig {
            validation: true,
            residency_mode: mode,
            ..VkMaxwell3dSinkConfig::default()
        });
        sink.clear(&rgba8_full, &mut bus).unwrap();
        sink.clear(&a2b10_full, &mut bus).unwrap();
        // Nothing of the first surface survives a full overwrite, so it need not land.
        assert_eq!(bus.land_calls, 0);
        sink.clear(&rgba8_partial, &mut bus).unwrap();
        let lands = bus.land_calls;
        sink.land_handle()
            .land_all_dirty_surfaces(&mut bus)
            .unwrap();
        assert_eq!(sink.finish().unwrap().error_count, 0);
        (bus.inner.read_bytes(va, bytes), lands)
    };
    let (exact, _) = run(viberden_policy::GpuResidencyMode::Exact);
    let (resident, lands) = run(viberden_policy::GpuResidencyMode::Resident);
    assert_eq!(
        lands, 1,
        "a partial clear keeps the other format's pixels, so they must land first"
    );
    assert_eq!(resident, exact);
}

#[test]
fn probe_b4_mip_view_res_min_mip_level_1_returns_mip1_not_mip0() {
    let (w, h) = (16u32, 16u32);
    let rt_va = 0x0030_0000u64;
    let bytes = (w * h * 4) as usize;
    let mut bus = ResidentTestBus::new(0x8_0000_0000);
    bus.inner.map_zero(rt_va, bytes);
    let mut sink = VkMaxwell3dSink::new(VkMaxwell3dSinkConfig {
        validation: true,
        residency_mode: viberden_policy::GpuResidencyMode::Resident,
        ..VkMaxwell3dSinkConfig::default()
    });
    let rt = Maxwell3dRenderTarget {
        layer_stride: 0,
        is_volume: false,
        slot: 0,
        address: GpuVAddr::new(rt_va),
        width: w * 4,
        height: h,
        depth: 1,
        format: 0xD5,
        layout: Maxwell3dSurfaceLayout::Linear,
        range: GpuVAddrRange::new(GpuVAddr::new(rt_va), ByteLen::new(bytes as u64)).unwrap(),
    };
    let clear_cmd = Maxwell3dClearSnapshot {
        rt_index: 0,
        layer: 0,
        rt: Some(rt),
        zeta: None,
        clear_color: [1.0, 0.0, 0.0, 1.0],
        clear_color_bits: [0; 4],
        clear_depth: 1.0,
        clear_stencil: 0,
        clear_r: true,
        clear_g: true,
        clear_b: true,
        clear_a: true,
        clear_z: false,
        clear_s: false,
        scissor: None,
        window_origin: Maxwell3dWindowOrigin::default(),
        surface_clip: Maxwell3dSurfaceClip::default(),
        framebuffer_srgb: false,
    };
    sink.clear(&clear_cmd, &mut bus).unwrap();

    let snaps = sink
        .query_resident_surfaces(&ActiveSessionKey::single(
            w,
            h,
            MaxwellRtFormat::A8B8G8R8Unorm,
            None,
            crate::maxwell_3d_state::Maxwell3dSampleCount::S1,
        ))
        .unwrap();
    let mut tic_words = make_tic_a8b8g8r8(rt_va, w, h, false, w * 4, 1);
    // Set res_min_mip_level = 1 (`w7[0..4)`).
    tic_words[7] = 1;
    let tic = TicDescriptor::decode(tic_words).unwrap();
    assert_eq!(tic.res_min_mip_level, 1);
    let mut phys_cache = PhysRangeCache::default();
    let lh = sink.land_handle();
    let mut ctx = ResidentTexLookupCtx {
        snapshots: &snaps,
        snapshot_first_phys: None,
        topology_epoch: 0,
        land_epoch: 0,
        active_write_ranges: &[],
        land_handle: &lh,
        phys_range_cache: &mut phys_cache,
        out_bindings: Vec::new(),
        out_guest_ranges: Vec::new(),
        as_tex_hits: &sink.resident_rt_as_tex_hits,
        feedback_copies: &sink.resident_rt_feedback_copies,
        skipped_stale_resident: false,
        any_clean_resident_hit: false,
        out_heap_candidates: Vec::new(),
        out_heap_mip_candidates: Vec::new(),
    };
    assert!(
        !try_resolve_resident_tex_binding(
            &tic,
            ShaderStage::Fragment,
            0,
            TexTarget::Color2D,
            Maxwell3dSamplerConfig::default(),
            false,
            &mut ctx,
            &mut bus,
        )
        .unwrap()
        .0,
        "[B4] mip-1 view must NOT alias mip-0 resident surface"
    );
    assert_eq!(sink.finish().unwrap().error_count, 0);
}

#[test]
fn probe_d1_high_watermark_evicts_to_75pct() {
    let (w, h) = (4u32, 4u32);
    let bytes = (w * h * 4) as usize;
    let mut bus = ResidentTestBus::new(0x9_0000_0000);
    let mut sink = VkMaxwell3dSink::new(VkMaxwell3dSinkConfig {
        validation: false,
        residency_mode: viberden_policy::GpuResidencyMode::Resident,
        ..VkMaxwell3dSinkConfig::default()
    });
    let high = crate::resident_surfaces::RESIDENT_SURFACE_MAX_ENTRIES - 64;
    // The clear that finds `high` surfaces already resident is the one that trims.
    for i in 0..=high as u64 {
        let va = 0x0040_0000 + i * 0x1000;
        bus.inner.map_zero(va, bytes);
        let rt = Maxwell3dRenderTarget {
            layer_stride: 0,
            is_volume: false,
            slot: 0,
            address: GpuVAddr::new(va),
            width: w * 4,
            height: h,
            depth: 1,
            format: 0xD5,
            layout: Maxwell3dSurfaceLayout::Linear,
            range: GpuVAddrRange::new(GpuVAddr::new(va), ByteLen::new(bytes as u64)).unwrap(),
        };
        let clear_cmd = Maxwell3dClearSnapshot {
            rt_index: 0,
            layer: 0,
            rt: Some(rt),
            zeta: None,
            clear_color: [0.1, 0.2, 0.3, 1.0],
            clear_color_bits: [0; 4],
            clear_depth: 1.0,
            clear_stencil: 0,
            clear_r: true,
            clear_g: true,
            clear_b: true,
            clear_a: true,
            clear_z: false,
            clear_s: false,
            scissor: None,
            window_origin: Maxwell3dWindowOrigin::default(),
            surface_clip: Maxwell3dSurfaceClip::default(),
            framebuffer_srgb: false,
        };
        sink.clear(&clear_cmd, &mut bus).unwrap();
    }
    let snaps = sink
        .query_resident_surfaces(&ActiveSessionKey::single(
            w,
            h,
            MaxwellRtFormat::A8B8G8R8Unorm,
            None,
            crate::maxwell_3d_state::Maxwell3dSampleCount::S1,
        ))
        .unwrap();
    assert_eq!(snaps.len(), high / 4 * 3 + 1);
    assert_eq!(
        bus.land_calls,
        (high - high / 4 * 3) as u64,
        "every dirty victim lands before it is dropped"
    );
    assert_eq!(sink.finish().unwrap().error_count, 0);
}

#[test]
fn resident_draw_without_clear_triggers_rdc_capture_start() {
    let mut bus = ResidentTestBus::new(0x9_0000_0000);
    let (w, h) = (16u32, 16u32);
    let (vb_len, _ib_len) = setup_texs_depth_blend_bus(&mut bus.inner, w, h);
    let rt_va = 0x0030_0000u64;
    let bytes = (w * h * 4) as usize;
    bus.inner.map_zero(rt_va, bytes);

    let rt = Maxwell3dRenderTarget {
        layer_stride: 0,
        is_volume: false,
        slot: 0,
        address: GpuVAddr::new(rt_va),
        width: w * 4,
        height: h,
        depth: 1,
        format: 0xD5,
        layout: Maxwell3dSurfaceLayout::Linear,
        range: GpuVAddrRange::new(GpuVAddr::new(rt_va), ByteLen::new(bytes as u64)).unwrap(),
    };
    let capture = std::sync::Arc::new(crate::rdc_capture::RdcCapture::default());
    let mut sink = VkMaxwell3dSink::new(VkMaxwell3dSinkConfig {
        validation: true,
        residency_mode: viberden_policy::GpuResidencyMode::Resident,
        ..VkMaxwell3dSinkConfig::default()
    });
    sink.set_rdc_capture(Some(std::sync::Arc::clone(&capture)));
    // Warm up session so `vk_instance()` is live on the first draw without clear.
    let _ = sink
        .query_resident_surfaces(&ActiveSessionKey::single(
            w,
            h,
            MaxwellRtFormat::A8B8G8R8Unorm,
            None,
            crate::maxwell_3d_state::Maxwell3dSampleCount::S1,
        ))
        .unwrap();
    assert!(capture.request());
    capture.on_guest_present();
    assert_eq!(
        capture.state(),
        crate::rdc_capture::RdcCaptureState::Starting
    );

    let mut draw_cmd = sample_draw_snapshot(rt);
    draw_cmd.vertex_program.gpu_va = GpuVAddr::new(0x0010_0000);
    draw_cmd.fragment_program.gpu_va = GpuVAddr::new(0x0010_0400);
    draw_cmd.const_buffers[BIND_GROUP_STAGE_FRAGMENT][0] = Some(Maxwell3dConstBufferBinding {
        address: GpuVAddr::new(0x0022_0000),
        size: 16,
    });
    draw_cmd.tic_pool = Maxwell3dDescriptorPool {
        address: GpuVAddr::new(0x0023_0000),
        limit: 4,
    };
    draw_cmd.tsc_pool = Maxwell3dDescriptorPool {
        address: GpuVAddr::new(0x0024_0000),
        limit: 4,
    };
    let vb_u64 = u64::try_from(vb_len).unwrap();
    draw_cmd.vertex_streams = vec![Maxwell3dVertexStream {
        index: 0,
        gpu_va: GpuVAddr::new(0x0020_0000),
        limit: GpuVAddr::new(0x0020_0000 + vb_u64 - 1),
        stride: 0x18,
        divisor: 0,
        instanced: false,
        range: GpuVAddrRange::new(GpuVAddr::new(0x0020_0000), ByteLen::new(vb_u64)).unwrap(),
    }];
    draw_cmd.vertex_attribs = vec![
        Maxwell3dVertexAttrib {
            location: 0,
            stream: 0,
            offset: 0,
            format: 7,
            size: 0x01,
            bgra: false,
            constant: false,
        },
        Maxwell3dVertexAttrib {
            location: 1,
            stream: 0,
            offset: 16,
            format: 7,
            size: 0x12,
            bgra: false,
            constant: false,
        },
    ];
    sink.draw(&draw_cmd, &mut bus).unwrap();
    assert_ne!(
        capture.state(),
        crate::rdc_capture::RdcCaptureState::Starting,
        "#385 [D1]: resident draw without clear must step RdcCapture out of Starting"
    );
    assert_eq!(sink.finish().unwrap().error_count, 0);
}

#[test]
fn verify_resident_sampled_draw_compares_against_exact() {
    let mut bus = ResidentTestBus::new(0xA_0000_0000);
    let (w, h) = (16u32, 16u32);
    let (vb_len, _ib_len) = setup_texs_depth_blend_bus(&mut bus.inner, w, h);
    let (rt0_va, rt1_va) = (0x0030_0000u64, 0x0032_0000u64);
    let (header_va, sampler_va, cbuf_va) = (0x0023_0000u64, 0x0024_0000u64, 0x0022_0000u64);
    let bytes = (w * h * 4) as usize;
    bus.inner.map_zero(rt0_va, bytes);
    bus.inner.map_zero(rt1_va, bytes);
    let tic_rt0 = make_tic_a8b8g8r8(rt0_va, w, h, false, w * 4, 1);
    bus.inner.write_bytes(
        header_va,
        &tic_rt0
            .iter()
            .flat_map(|x| x.to_le_bytes())
            .collect::<Vec<_>>(),
    );
    bus.inner.write_bytes(
        sampler_va,
        &make_tsc(0, 0, 1, 1)
            .iter()
            .flat_map(|x| x.to_le_bytes())
            .collect::<Vec<_>>(),
    );
    bus.inner.write_bytes(cbuf_va, &0u32.to_le_bytes());

    let rt0 = Maxwell3dRenderTarget {
        layer_stride: 0,
        is_volume: false,
        slot: 0,
        address: GpuVAddr::new(rt0_va),
        width: w * 4,
        height: h,
        depth: 1,
        format: 0xD5,
        layout: Maxwell3dSurfaceLayout::Linear,
        range: GpuVAddrRange::new(GpuVAddr::new(rt0_va), ByteLen::new(bytes as u64)).unwrap(),
    };
    let rt1 = Maxwell3dRenderTarget {
        layer_stride: 0,
        is_volume: false,
        slot: 0,
        address: GpuVAddr::new(rt1_va),
        width: w * 4,
        height: h,
        depth: 1,
        format: 0xD5,
        layout: Maxwell3dSurfaceLayout::Linear,
        range: GpuVAddrRange::new(GpuVAddr::new(rt1_va), ByteLen::new(bytes as u64)).unwrap(),
    };

    let mut sink = VkMaxwell3dSink::new(VkMaxwell3dSinkConfig {
        validation: true,
        residency_mode: viberden_policy::GpuResidencyMode::Verify,
        ..VkMaxwell3dSinkConfig::default()
    });
    let clear_rt0 = Maxwell3dClearSnapshot {
        rt_index: 0,
        layer: 0,
        rt: Some(rt0),
        zeta: None,
        clear_color: [0.25, 0.5, 0.75, 1.0],
        clear_color_bits: [0; 4],
        clear_depth: 1.0,
        clear_stencil: 0,
        clear_r: true,
        clear_g: true,
        clear_b: true,
        clear_a: true,
        clear_z: false,
        clear_s: false,
        scissor: None,
        window_origin: Maxwell3dWindowOrigin::default(),
        surface_clip: Maxwell3dSurfaceClip::default(),
        framebuffer_srgb: false,
    };
    sink.clear(&clear_rt0, &mut bus).unwrap();
    let mut clear_rt1 = clear_rt0.clone();
    clear_rt1.rt = Some(rt1);
    clear_rt1.clear_color = [0.0, 0.0, 0.0, 1.0];
    sink.clear(&clear_rt1, &mut bus).unwrap();

    let vb_u64 = vb_len as u64;
    let mut draw_cmd = sample_draw_snapshot(rt1);
    draw_cmd.zeta = None;
    draw_cmd.depth_state.test_enable = false;
    draw_cmd.depth_state.write_enable = false;
    draw_cmd.vertex_program.gpu_va = GpuVAddr::new(0x0010_0000);
    draw_cmd.fragment_program.gpu_va = GpuVAddr::new(0x0010_0400);
    draw_cmd.const_buffers[BIND_GROUP_STAGE_FRAGMENT][0] = Some(Maxwell3dConstBufferBinding {
        address: GpuVAddr::new(cbuf_va),
        size: 16,
    });
    draw_cmd.vertex_streams = vec![Maxwell3dVertexStream {
        index: 0,
        gpu_va: GpuVAddr::new(0x0020_0000),
        limit: GpuVAddr::new(0x0020_0000 + vb_u64 - 1),
        stride: 0x18,
        divisor: 0,
        instanced: false,
        range: GpuVAddrRange::new(GpuVAddr::new(0x0020_0000), ByteLen::new(vb_u64)).unwrap(),
    }];
    draw_cmd.vertex_attribs = vec![
        Maxwell3dVertexAttrib {
            location: 0,
            stream: 0,
            offset: 0,
            format: 7,
            size: 0x01,
            bgra: false,
            constant: false,
        },
        Maxwell3dVertexAttrib {
            location: 1,
            stream: 0,
            offset: 16,
            format: 7,
            size: 0x12,
            bgra: false,
            constant: false,
        },
    ];
    draw_cmd.viewport.clip.width = u16::try_from(w).unwrap();
    draw_cmd.viewport.clip.height = u16::try_from(h).unwrap();
    draw_cmd.scissor.max_x = u16::try_from(w).unwrap();
    draw_cmd.scissor.max_y = u16::try_from(h).unwrap();
    draw_cmd.tic_pool = Maxwell3dDescriptorPool {
        address: GpuVAddr::new(header_va),
        limit: 4,
    };
    draw_cmd.tsc_pool = Maxwell3dDescriptorPool {
        address: GpuVAddr::new(sampler_va),
        limit: 4,
    };
    sink.draw(&draw_cmd, &mut bus).unwrap();

    assert!(sink.resident_rt_as_tex_hits() > 0);
    assert_eq!(sink.rt_verify_skipped(), 0);
    assert_eq!(sink.rt_verify_mismatches(), 0);
    assert_eq!(sink.finish().unwrap().error_count, 0);
}

#[test]
fn resident_blit_2d_stays_on_gpu_and_matches_exact_with_zero_landings() {
    use viberden_gpu_core::maxwell::{
        Fermi2dBlitSink, Fermi2dFilter, Fermi2dOperation, Fermi2dOrigin, Fermi2dRect,
        Fermi2dSurface, Fermi2dSurfaceLayout, Maxwell2dBlitOp,
    };
    let (w, h) = (16u32, 16u32);
    let (src_va, dst_va) = (0x0040_0000u64, 0x0041_0000u64);
    let bytes = (w * h * 4) as usize;

    let make_surf = |va: u64| Fermi2dSurface {
        address: GpuVAddr::new(va),
        width: w,
        height: h,
        depth: 1,
        layer: 0,
        format: 0xD5,
        layout: Fermi2dSurfaceLayout::Linear { pitch: w * 4 },
    };
    #[expect(
        clippy::default_trait_access,
        reason = "WritePos is internal to viberden-memory-model"
    )]
    let pos = Default::default();
    let op = Maxwell2dBlitOp {
        pos,
        channel: viberden_types::ChannelHandle::from_raw_parts(1, 1).unwrap(),
        reads: Vec::new(),
        guest_memory_writes: Vec::new(),
        operation: Fermi2dOperation::SrcCopy,
        filter: Fermi2dFilter::Point,
        origin: Fermi2dOrigin::Center,
        src: make_surf(src_va),
        dst: make_surf(dst_va),
        src_rect: Fermi2dRect {
            x0: 0,
            y0: 0,
            x1: w,
            y1: h,
        },
        dst_rect: Fermi2dRect {
            x0: 0,
            y0: 0,
            x1: w,
            y1: h,
        },
        clip_rect: None,
        src_x0: 0,
        src_y0: 0,
        du_dx: 1 << 32,
        dv_dy: 1 << 32,
    };
    let mut src_px = vec![0u8; bytes];
    for (i, px) in src_px.as_chunks_mut::<4>().0.iter_mut().enumerate() {
        *px = [u8::try_from(i % 256).unwrap(), 0x40, 0x80, 0xFF];
    }

    let mut exact_bus = ResidentTestBus::new(0x7_0000_0000);
    exact_bus.inner.write_bytes(src_va, &src_px);
    exact_bus.inner.map_zero(dst_va, bytes);
    let mut exact_2d =
        crate::fermi_2d_sink::VkFermi2dSink::new(crate::fermi_2d_sink::VkFermi2dSinkConfig {
            validation: true,
            ..crate::fermi_2d_sink::VkFermi2dSinkConfig::default()
        });
    exact_2d.blit_2d(&op, &mut exact_bus).unwrap();
    let mut exact_dst = vec![0u8; bytes];
    exact_bus
        .read_gpu(GpuVAddr::new(dst_va), &mut exact_dst)
        .unwrap();
    assert_eq!(exact_2d.finish().unwrap().error_count, 0);

    let mut res_bus = ResidentTestBus::new(0x7_0000_0000);
    res_bus.inner.write_bytes(src_va, &src_px);
    res_bus.inner.map_zero(dst_va, bytes);
    let mut sink = VkMaxwell3dSink::new(VkMaxwell3dSinkConfig {
        validation: true,
        residency_mode: viberden_policy::GpuResidencyMode::Resident,
        ..VkMaxwell3dSinkConfig::default()
    });
    assert!(sink.try_resident_blit_2d(&op, &mut res_bus).unwrap());
    assert_eq!(sink.resident_2d_blits(), 1);
    assert_eq!(res_bus.land_calls, 0);
    assert_eq!(sink.land_handle().dirty_surface_count(), 1);

    let landed = sink
        .land_handle()
        .land_all_dirty_surfaces(&mut res_bus)
        .unwrap();
    assert_eq!(landed, 1);
    let mut res_dst = vec![0u8; bytes];
    res_bus
        .read_gpu(GpuVAddr::new(dst_va), &mut res_dst)
        .unwrap();
    assert_eq!(res_dst, exact_dst);
    assert_eq!(sink.finish().unwrap().error_count, 0);
}

#[test]
fn resident_blit_2d_self_overlap_copy_passes_vl() {
    use viberden_gpu_core::maxwell::{
        Fermi2dFilter, Fermi2dOperation, Fermi2dOrigin, Fermi2dRect, Fermi2dSurface,
        Fermi2dSurfaceLayout, Maxwell2dBlitOp,
    };
    let (w, h) = (16u32, 16u32);
    let va = 0x0042_0000u64;
    let bytes = (w * h * 4) as usize;
    let surf = Fermi2dSurface {
        address: GpuVAddr::new(va),
        width: w,
        height: h,
        depth: 1,
        layer: 0,
        format: 0xCF,
        layout: Fermi2dSurfaceLayout::Linear { pitch: w * 4 },
    };
    #[expect(
        clippy::default_trait_access,
        reason = "WritePos is internal to viberden-memory-model"
    )]
    let pos = Default::default();
    let op = Maxwell2dBlitOp {
        pos,
        channel: viberden_types::ChannelHandle::from_raw_parts(1, 1).unwrap(),
        reads: Vec::new(),
        guest_memory_writes: Vec::new(),
        operation: Fermi2dOperation::SrcCopy,
        filter: Fermi2dFilter::Point,
        origin: Fermi2dOrigin::Center,
        src: surf,
        dst: surf,
        src_rect: Fermi2dRect {
            x0: 0,
            y0: 0,
            x1: w,
            y1: h,
        },
        dst_rect: Fermi2dRect {
            x0: 4,
            y0: 4,
            x1: 12,
            y1: 12,
        },
        clip_rect: None,
        src_x0: 0,
        src_y0: 0,
        du_dx: 1 << 32,
        dv_dy: 1 << 32,
    };
    let mut bus = ResidentTestBus::new(0x8_0000_0000);
    bus.inner.write_bytes(va, &vec![0x5Au8; bytes]);
    let mut sink = VkMaxwell3dSink::new(VkMaxwell3dSinkConfig {
        validation: true,
        residency_mode: viberden_policy::GpuResidencyMode::Resident,
        ..VkMaxwell3dSinkConfig::default()
    });
    assert!(sink.try_resident_blit_2d(&op, &mut bus).unwrap());
    assert_eq!(sink.resident_2d_blits(), 1);
    assert_eq!(sink.finish().unwrap().error_count, 0);
}

#[test]
fn resident_batched_multi_draw_clear_blit_matches_exact_and_flushes_on_readback() {
    use viberden_gpu_core::maxwell::{
        Fermi2dFilter, Fermi2dOperation, Fermi2dOrigin, Fermi2dRect, Fermi2dSurface,
        Fermi2dSurfaceLayout, Maxwell2dBlitOp,
    };
    let (w, h) = (16u32, 16u32);
    let (rt_va, dst_va) = (0x0044_0000u64, 0x0045_0000u64);
    let bytes = (w * h * 4) as usize;

    let mut bus = ResidentTestBus::new(0x9_0000_0000);
    bus.inner.map_zero(rt_va, bytes);
    bus.inner.map_zero(dst_va, bytes);

    let rt = Maxwell3dRenderTarget {
        layer_stride: 0,
        is_volume: false,
        slot: 0,
        address: GpuVAddr::new(rt_va),
        width: w * 4,
        height: h,
        depth: 1,
        format: 0xD5,
        layout: Maxwell3dSurfaceLayout::Linear,
        range: GpuVAddrRange::new(GpuVAddr::new(rt_va), ByteLen::new(bytes as u64)).unwrap(),
    };
    let clear_cmd = Maxwell3dClearSnapshot {
        rt_index: 0,
        layer: 0,
        rt: Some(rt),
        zeta: None,
        clear_color: [1.0, 0.5, 0.25, 1.0],
        clear_color_bits: [0; 4],
        clear_depth: 1.0,
        clear_stencil: 0,
        clear_r: true,
        clear_g: true,
        clear_b: true,
        clear_a: true,
        clear_z: false,
        clear_s: false,
        scissor: None,
        window_origin: Maxwell3dWindowOrigin::default(),
        surface_clip: Maxwell3dSurfaceClip::default(),
        framebuffer_srgb: false,
    };
    let make_surf = |va: u64| Fermi2dSurface {
        address: GpuVAddr::new(va),
        width: w,
        height: h,
        depth: 1,
        layer: 0,
        format: 0xD5,
        layout: Fermi2dSurfaceLayout::Linear { pitch: w * 4 },
    };
    #[expect(
        clippy::default_trait_access,
        reason = "WritePos is internal to viberden-memory-model"
    )]
    let pos = Default::default();
    let blit_op = Maxwell2dBlitOp {
        pos,
        channel: viberden_types::ChannelHandle::from_raw_parts(1, 1).unwrap(),
        reads: Vec::new(),
        guest_memory_writes: Vec::new(),
        operation: Fermi2dOperation::SrcCopy,
        filter: Fermi2dFilter::Point,
        origin: Fermi2dOrigin::Center,
        src: make_surf(rt_va),
        dst: make_surf(dst_va),
        src_rect: Fermi2dRect {
            x0: 0,
            y0: 0,
            x1: w,
            y1: h,
        },
        dst_rect: Fermi2dRect {
            x0: 0,
            y0: 0,
            x1: w,
            y1: h,
        },
        clip_rect: None,
        src_x0: 0,
        src_y0: 0,
        du_dx: 1 << 32,
        dv_dy: 1 << 32,
    };

    let mut sink = VkMaxwell3dSink::new(VkMaxwell3dSinkConfig {
        validation: true,
        residency_mode: viberden_policy::GpuResidencyMode::Resident,
        ..VkMaxwell3dSinkConfig::default()
    });
    // Batched clear + blit stay deferred in one CB until explicit landing/readback flushes them.
    sink.clear(&clear_cmd, &mut bus).unwrap();
    assert!(sink.try_resident_blit_2d(&blit_op, &mut bus).unwrap());
    assert_eq!(bus.mark_calls, 2);
    assert_eq!(bus.land_calls, 0);

    let landed = sink
        .land_handle()
        .land_all_dirty_surfaces(&mut bus)
        .unwrap();
    assert_eq!(landed, 2);
    let mut rt_out = vec![0u8; bytes];
    let mut dst_out = vec![0u8; bytes];
    bus.read_gpu(GpuVAddr::new(rt_va), &mut rt_out).unwrap();
    bus.read_gpu(GpuVAddr::new(dst_va), &mut dst_out).unwrap();
    assert_eq!(dst_out, rt_out);
    assert_eq!(sink.finish().unwrap().error_count, 0);
}

#[test]
fn resident_batching_combines_multiple_ops_into_single_submit() {
    use viberden_gpu_core::maxwell::{
        Fermi2dFilter, Fermi2dOperation, Fermi2dOrigin, Fermi2dRect, Fermi2dSurface,
        Fermi2dSurfaceLayout, Maxwell2dBlitOp,
    };
    let (w, h) = (16u32, 16u32);
    let (rt_va, dst_va) = (0x0044_0000u64, 0x0045_0000u64);
    let bytes = (w * h * 4) as usize;

    let mut bus = ResidentTestBus::new(0xA_0000_0000);
    bus.inner.map_zero(rt_va, bytes);
    bus.inner.map_zero(dst_va, bytes);

    let rt = Maxwell3dRenderTarget {
        layer_stride: 0,
        is_volume: false,
        slot: 0,
        address: GpuVAddr::new(rt_va),
        width: w * 4,
        height: h,
        depth: 1,
        format: 0xD5,
        layout: Maxwell3dSurfaceLayout::Linear,
        range: GpuVAddrRange::new(GpuVAddr::new(rt_va), ByteLen::new(bytes as u64)).unwrap(),
    };
    let make_clear = |clear_color: [f32; 4]| Maxwell3dClearSnapshot {
        rt_index: 0,
        layer: 0,
        rt: Some(rt),
        zeta: None,
        clear_color,
        clear_color_bits: [0; 4],
        clear_depth: 1.0,
        clear_stencil: 0,
        clear_r: true,
        clear_g: true,
        clear_b: true,
        clear_a: true,
        clear_z: false,
        clear_s: false,
        scissor: None,
        window_origin: Maxwell3dWindowOrigin::default(),
        surface_clip: Maxwell3dSurfaceClip::default(),
        framebuffer_srgb: false,
    };
    let make_surf = |va: u64| Fermi2dSurface {
        address: GpuVAddr::new(va),
        width: w,
        height: h,
        depth: 1,
        layer: 0,
        format: 0xD5,
        layout: Fermi2dSurfaceLayout::Linear { pitch: w * 4 },
    };
    #[expect(
        clippy::default_trait_access,
        reason = "WritePos is internal to viberden-memory-model"
    )]
    let pos = Default::default();
    let blit_op = Maxwell2dBlitOp {
        pos,
        channel: viberden_types::ChannelHandle::from_raw_parts(1, 1).unwrap(),
        reads: Vec::new(),
        guest_memory_writes: Vec::new(),
        operation: Fermi2dOperation::SrcCopy,
        filter: Fermi2dFilter::Point,
        origin: Fermi2dOrigin::Center,
        src: make_surf(rt_va),
        dst: make_surf(dst_va),
        src_rect: Fermi2dRect {
            x0: 0,
            y0: 0,
            x1: w,
            y1: h,
        },
        dst_rect: Fermi2dRect {
            x0: 0,
            y0: 0,
            x1: w,
            y1: h,
        },
        clip_rect: None,
        src_x0: 0,
        src_y0: 0,
        du_dx: 1 << 32,
        dv_dy: 1 << 32,
    };

    let mut sink = VkMaxwell3dSink::new(VkMaxwell3dSinkConfig {
        validation: true,
        residency_mode: viberden_policy::GpuResidencyMode::Resident,
        ..VkMaxwell3dSinkConfig::default()
    });
    // Queue 3 clears + 1 resident 2D blit (4 ops) without any intermediate flush.
    sink.clear(&make_clear([0.1, 0.2, 0.3, 1.0]), &mut bus)
        .unwrap();
    sink.clear(&make_clear([0.2, 0.3, 0.4, 1.0]), &mut bus)
        .unwrap();
    sink.clear(&make_clear([1.0, 0.5, 0.25, 1.0]), &mut bus)
        .unwrap();
    assert!(sink.try_resident_blit_2d(&blit_op, &mut bus).unwrap());
    assert_eq!(sink.resident_batch_flushes(), 0);

    let landed = sink
        .land_handle()
        .land_all_dirty_surfaces(&mut bus)
        .unwrap();
    assert_eq!(landed, 2);
    assert_eq!(sink.resident_batch_flushes(), 1);

    let mut rt_out = vec![0u8; bytes];
    let mut dst_out = vec![0u8; bytes];
    bus.read_gpu(GpuVAddr::new(rt_va), &mut rt_out).unwrap();
    bus.read_gpu(GpuVAddr::new(dst_va), &mut dst_out).unwrap();
    assert_eq!(dst_out, rt_out);
    assert_eq!(&dst_out[..4], &[255, 128, 64, 255]);
    assert_eq!(sink.finish().unwrap().error_count, 0);
}

#[test]
fn resident_blit_2d_srgb_unorm_alias_copy_stays_on_gpu_with_exact_bytes() {
    use viberden_gpu_core::maxwell::{
        Fermi2dFilter, Fermi2dOperation, Fermi2dOrigin, Fermi2dRect, Fermi2dSurface,
        Fermi2dSurfaceLayout, Maxwell2dBlitOp,
    };
    let (w, h) = (16u32, 16u32);
    let bytes = (w * h * 4) as usize;
    let rt_srgb_va = 0x0044_0000u64;
    let rt_unorm_va = 0x0045_0000u64;
    let dst_srgb_va = 0x0046_0000u64;
    let dst_unorm_va = 0x0047_0000u64;

    let mut bus = ResidentTestBus::new(0xB_0000_0000);
    for va in [rt_srgb_va, rt_unorm_va, dst_srgb_va, dst_unorm_va] {
        bus.inner.map_zero(va, bytes);
    }

    let make_clear = |va: u64, fmt: u32, framebuffer_srgb: bool| Maxwell3dClearSnapshot {
        rt_index: 0,
        layer: 0,
        rt: Some(Maxwell3dRenderTarget {
            layer_stride: 0,
            is_volume: false,
            slot: 0,
            address: GpuVAddr::new(va),
            width: w * 4,
            height: h,
            depth: 1,
            format: fmt,
            layout: Maxwell3dSurfaceLayout::Linear,
            range: GpuVAddrRange::new(GpuVAddr::new(va), ByteLen::new(bytes as u64)).unwrap(),
        }),
        zeta: None,
        clear_color: [0.5, 0.25, 0.125, 1.0],
        clear_color_bits: [0; 4],
        clear_depth: 1.0,
        clear_stencil: 0,
        clear_r: true,
        clear_g: true,
        clear_b: true,
        clear_a: true,
        clear_z: false,
        clear_s: false,
        scissor: None,
        window_origin: Maxwell3dWindowOrigin::default(),
        surface_clip: Maxwell3dSurfaceClip::default(),
        framebuffer_srgb,
    };
    let make_surf = |va: u64, fmt: u32| Fermi2dSurface {
        address: GpuVAddr::new(va),
        width: w,
        height: h,
        depth: 1,
        layer: 0,
        format: fmt,
        layout: Fermi2dSurfaceLayout::Linear { pitch: w * 4 },
    };
    #[expect(
        clippy::default_trait_access,
        reason = "WritePos is internal to viberden-memory-model"
    )]
    let pos = Default::default();
    let rect = Fermi2dRect {
        x0: 0,
        y0: 0,
        x1: w,
        y1: h,
    };

    let mut sink = VkMaxwell3dSink::new(VkMaxwell3dSinkConfig {
        validation: true,
        residency_mode: viberden_policy::GpuResidencyMode::Resident,
        ..VkMaxwell3dSinkConfig::default()
    });
    // Direction 1: sRGB RT (0xD6) read by a 1:1 UNORM 2D copy (0xD5): the 2D engine moves the
    // bytes, so the resident path copies the image raw instead of a converting vkCmdBlitImage.
    sink.clear(&make_clear(rt_srgb_va, 0xD6, true), &mut bus)
        .unwrap();
    let blit_srgb_to_unorm = Maxwell2dBlitOp {
        pos,
        channel: viberden_types::ChannelHandle::from_raw_parts(1, 1).unwrap(),
        reads: Vec::new(),
        guest_memory_writes: Vec::new(),
        operation: Fermi2dOperation::SrcCopy,
        filter: Fermi2dFilter::Point,
        origin: Fermi2dOrigin::Center,
        src: make_surf(rt_srgb_va, 0xD5),
        dst: make_surf(dst_unorm_va, 0xD5),
        src_rect: rect,
        dst_rect: rect,
        clip_rect: None,
        src_x0: 0,
        src_y0: 0,
        du_dx: 1 << 32,
        dv_dy: 1 << 32,
    };
    assert!(
        sink.try_resident_blit_2d(&blit_srgb_to_unorm, &mut bus)
            .unwrap()
    );

    // Direction 2: UNORM RT (0xD5) read by a 1:1 sRGB 2D copy (0xD6).
    sink.clear(&make_clear(rt_unorm_va, 0xD5, false), &mut bus)
        .unwrap();
    let blit_unorm_to_srgb = Maxwell2dBlitOp {
        src: make_surf(rt_unorm_va, 0xD6),
        dst: make_surf(dst_srgb_va, 0xD6),
        ..blit_srgb_to_unorm
    };
    assert!(
        sink.try_resident_blit_2d(&blit_unorm_to_srgb, &mut bus)
            .unwrap()
    );
    assert_eq!(sink.resident_2d_blits(), 2);
    sink.land_handle()
        .land_all_dirty_surfaces(&mut bus)
        .unwrap();
    let mut srgb_rt = [0u8; 4];
    let mut unorm_copy = [0u8; 4];
    let mut unorm_rt = [0u8; 4];
    let mut srgb_copy = [0u8; 4];
    bus.read_gpu(GpuVAddr::new(rt_srgb_va), &mut srgb_rt)
        .unwrap();
    bus.read_gpu(GpuVAddr::new(dst_unorm_va), &mut unorm_copy)
        .unwrap();
    bus.read_gpu(GpuVAddr::new(rt_unorm_va), &mut unorm_rt)
        .unwrap();
    bus.read_gpu(GpuVAddr::new(dst_srgb_va), &mut srgb_copy)
        .unwrap();
    // sRGB-encoded 0.5 is 188; a converting blit would store 128 in the UNORM copy.
    assert!(srgb_rt[0] > 170);
    assert_eq!(unorm_copy, srgb_rt);
    // UNORM8 of 0.5 may round either way (Vulkan conversion precision).
    assert!((127..=128).contains(&unorm_rt[0]));
    assert_eq!(srgb_copy, unorm_rt);
    assert_eq!(sink.finish().unwrap().error_count, 0);
}

#[test]
fn resident_blit_2d_overlapping_distinct_keys_falls_back_cleanly() {
    use viberden_gpu_core::maxwell::{
        Fermi2dFilter, Fermi2dOperation, Fermi2dOrigin, Fermi2dRect, Fermi2dSurface,
        Fermi2dSurfaceLayout, Maxwell2dBlitOp,
    };
    let (src_w, src_h, dst_h) = (16u32, 16u32, 8u32);
    let pitch = src_w * 4;
    let src_bytes = (pitch * src_h) as usize;
    let shared_va = 0x0044_0000u64;

    let mut bus = ResidentTestBus::new(0xC_0000_0000);
    bus.inner.map_zero(shared_va, src_bytes);

    let clear_cmd = Maxwell3dClearSnapshot {
        rt_index: 0,
        layer: 0,
        rt: Some(Maxwell3dRenderTarget {
            layer_stride: 0,
            is_volume: false,
            slot: 0,
            address: GpuVAddr::new(shared_va),
            width: pitch,
            height: src_h,
            depth: 1,
            format: 0xD5,
            layout: Maxwell3dSurfaceLayout::Linear,
            range: GpuVAddrRange::new(GpuVAddr::new(shared_va), ByteLen::new(src_bytes as u64))
                .unwrap(),
        }),
        zeta: None,
        clear_color: [0.0, 1.0, 0.0, 1.0],
        clear_color_bits: [0; 4],
        clear_depth: 1.0,
        clear_stencil: 0,
        clear_r: true,
        clear_g: true,
        clear_b: true,
        clear_a: true,
        clear_z: false,
        clear_s: false,
        scissor: None,
        window_origin: Maxwell3dWindowOrigin::default(),
        surface_clip: Maxwell3dSurfaceClip::default(),
        framebuffer_srgb: false,
    };
    let make_surf = |h: u32| Fermi2dSurface {
        address: GpuVAddr::new(shared_va),
        width: src_w,
        height: h,
        depth: 1,
        layer: 0,
        format: 0xD5,
        layout: Fermi2dSurfaceLayout::Linear { pitch },
    };
    #[expect(
        clippy::default_trait_access,
        reason = "WritePos is internal to viberden-memory-model"
    )]
    let pos = Default::default();
    let blit_op = Maxwell2dBlitOp {
        pos,
        channel: viberden_types::ChannelHandle::from_raw_parts(1, 1).unwrap(),
        reads: Vec::new(),
        guest_memory_writes: Vec::new(),
        operation: Fermi2dOperation::SrcCopy,
        filter: Fermi2dFilter::Point,
        origin: Fermi2dOrigin::Center,
        src: make_surf(src_h),
        dst: make_surf(dst_h),
        src_rect: Fermi2dRect {
            x0: 0,
            y0: 0,
            x1: src_w,
            y1: dst_h,
        },
        dst_rect: Fermi2dRect {
            x0: 0,
            y0: 0,
            x1: src_w,
            y1: dst_h,
        },
        clip_rect: None,
        src_x0: 0,
        src_y0: 0,
        du_dx: 1 << 32,
        dv_dy: 1 << 32,
    };

    let mut sink = VkMaxwell3dSink::new(VkMaxwell3dSinkConfig {
        validation: true,
        residency_mode: viberden_policy::GpuResidencyMode::Resident,
        ..VkMaxwell3dSinkConfig::default()
    });
    sink.clear(&clear_cmd, &mut bus).unwrap();
    assert!(!sink.try_resident_blit_2d(&blit_op, &mut bus).unwrap());
    assert_eq!(sink.resident_2d_blits(), 0);
    // Overlapping dirty src surface must have been landed before returning Ok(false).
    let mut landed_bytes = [0u8; 4];
    bus.read_gpu(GpuVAddr::new(shared_va), &mut landed_bytes)
        .unwrap();
    assert_eq!(landed_bytes, [0, 255, 0, 255]);
    assert_eq!(sink.finish().unwrap().error_count, 0);
}

#[cfg(windows)]
fn make_direct_present_clear(
    rt_va: u64,
    rt_w: u32,
    rt_h: u32,
    color: [f32; 4],
    scissor: Option<viberden_gpu_core::Maxwell3dScissor>,
) -> Maxwell3dClearSnapshot {
    let pitch = rt_w.saturating_mul(4);
    let rt_bytes = u64::from(pitch).saturating_mul(u64::from(rt_h));
    Maxwell3dClearSnapshot {
        rt_index: 0,
        layer: 0,
        rt: Some(Maxwell3dRenderTarget {
            slot: 0,
            address: GpuVAddr::new(rt_va),
            width: pitch,
            height: rt_h,
            depth: 1,
            is_volume: false,
            layer_stride: 0,
            format: 0xD5,
            layout: Maxwell3dSurfaceLayout::Linear,
            range: GpuVAddrRange::new(GpuVAddr::new(rt_va), ByteLen::new(rt_bytes)).unwrap(),
        }),
        zeta: None,
        clear_color: color,
        clear_color_bits: [0; 4],
        clear_depth: 1.0,
        clear_stencil: 0,
        clear_r: true,
        clear_g: true,
        clear_b: true,
        clear_a: true,
        clear_z: false,
        clear_s: false,
        scissor,
        window_origin: Maxwell3dWindowOrigin::default(),
        surface_clip: Maxwell3dSurfaceClip::default(),
        framebuffer_srgb: false,
    }
}

#[cfg(windows)]
fn screenshot_px_at(shot: &crate::PresentedScreenshot, x: usize, y: usize) -> [u8; 4] {
    let w = usize::try_from(shot.width).unwrap();
    let off = y.saturating_mul(w).saturating_add(x).saturating_mul(4);
    [
        shot.rgba8[off],
        shot.rgba8[off.saturating_add(1)],
        shot.rgba8[off.saturating_add(2)],
        shot.rgba8[off.saturating_add(3)],
    ]
}

#[cfg(windows)]
#[test]
fn resident_vram_direct_swapchain_present_and_flip_zero_vl_errors() {
    use viberden_gpu_core::{Maxwell3dScissor as CoreScissor, PresentFilterMode};
    use viberden_policy::GpuResidencyMode;
    use viberden_session::{DisplayConfig, PresentAaMode, VSyncMode};

    use super::VkMaxwell3dWindowPresentConfig;
    use crate::win32_headless::{ThreadDpiScope, Win32HiddenWindow};

    let _dpi = ThreadDpiScope::enter_per_monitor_v2();
    let win = Win32HiddenWindow::create().unwrap();
    win.resize(128, 128, 8192).unwrap();

    let (rt_w, rt_h) = (64u32, 64u32);
    let rt_bytes = usize::try_from(rt_w * rt_h * 4).unwrap();
    let rt_va = 0x0050_0000u64;

    let mut bus = ResidentTestBus::new(0xD_0000_0000);
    bus.inner.map_zero(rt_va, rt_bytes);
    let mut phys_ranges = Vec::new();
    bus.resolve_gpu_physical_ranges(
        GpuVAddr::new(rt_va),
        ByteLen::new(u64::try_from(rt_bytes).unwrap()),
        &mut phys_ranges,
    )
    .unwrap();

    let mut sink = VkMaxwell3dSink::new(VkMaxwell3dSinkConfig {
        validation: true,
        residency_mode: GpuResidencyMode::Resident,
        window_present: Some(VkMaxwell3dWindowPresentConfig {
            hwnd: win.hwnd(),
            display: DisplayConfig {
                present_filter: PresentFilterMode::ScaleForce,
                present_aa: PresentAaMode::None,
                vsync: VSyncMode::Fifo,
                background_rgba: [0, 0, 0, 255],
                ..DisplayConfig::default()
            },
        }),
        ..VkMaxwell3dSinkConfig::default()
    });
    let present_handle = sink
        .present_handle()
        .expect("present_handle must exist when window_present is configured");

    // Render top-half RED, bottom-half BLUE into resident Color RT (zero landings).
    sink.clear(
        &make_direct_present_clear(rt_va, rt_w, rt_h, [1.0, 0.0, 0.0, 1.0], None),
        &mut bus,
    )
    .unwrap();
    sink.clear(
        &make_direct_present_clear(
            rt_va,
            rt_w,
            rt_h,
            [0.0, 0.0, 1.0, 1.0],
            Some(CoreScissor {
                enabled: true,
                min_x: 0,
                min_y: 32,
                max_x: 64,
                max_y: 64,
            }),
        ),
        &mut bus,
    )
    .unwrap();
    assert_eq!(sink.resident_rt_landings(), 0);

    // 1. Direct zero-copy VRAM present (flip_v = false).
    assert!(
        present_handle
            .try_present_resident(phys_ranges.clone(), rt_w, rt_h, false)
            .unwrap()
    );
    assert_eq!(sink.resident_rt_landings(), 0);
    let stats1 = present_handle.stats();
    assert_eq!(stats1.resident_vram_presents, 1);
    assert_eq!(stats1.fallback_cpu_presents, 0);
    assert_eq!(stats1.frames_presented, 1);

    let shot_normal = present_handle.capture_screenshot().unwrap();
    assert_eq!((shot_normal.width, shot_normal.height), (128, 128));
    let top_normal = screenshot_px_at(&shot_normal, 64, 32);
    let bot_normal = screenshot_px_at(&shot_normal, 64, 96);
    assert!(top_normal[0] > 200 && top_normal[2] < 50, "{top_normal:?}");
    assert!(bot_normal[2] > 200 && bot_normal[0] < 50, "{bot_normal:?}");

    // 2. Direct zero-copy VRAM present with vertical flip (flip_v = true).
    assert!(
        present_handle
            .try_present_resident(phys_ranges.clone(), rt_w, rt_h, true)
            .unwrap()
    );
    assert_eq!(sink.resident_rt_landings(), 0);
    let shot_flipped = present_handle.capture_screenshot().unwrap();
    let top_flipped = screenshot_px_at(&shot_flipped, 64, 32);
    let bot_flipped = screenshot_px_at(&shot_flipped, 64, 96);
    assert!(
        top_flipped[2] > 200 && top_flipped[0] < 50,
        "{top_flipped:?}"
    );
    assert!(
        bot_flipped[0] > 200 && bot_flipped[2] < 50,
        "{bot_flipped:?}"
    );

    // 3. Post-present re-clear on the same resident Color RT (0 Sync Validation hazards).
    sink.clear(
        &make_direct_present_clear(rt_va, rt_w, rt_h, [0.0, 1.0, 0.0, 1.0], None),
        &mut bus,
    )
    .unwrap();
    assert!(
        present_handle
            .try_present_resident(phys_ranges, rt_w, rt_h, false)
            .unwrap()
    );
    let shot_green = present_handle.capture_screenshot().unwrap();
    let mid_green = screenshot_px_at(&shot_green, 64, 64);
    assert!(
        mid_green[1] > 200 && mid_green[0] < 50 && mid_green[2] < 50,
        "{mid_green:?}"
    );
    assert_eq!(sink.resident_rt_landings(), 0);

    // 4. Non-resident physical range returns Ok(false) and CPU fallback increments counter.
    assert!(
        !present_handle
            .try_present_resident(vec![(0x9_9999_0000, 0x4000)], rt_w, rt_h, false)
            .unwrap()
    );
    present_handle
        .present_rgba8_fallback(vec![255u8; 32 * 32 * 4], 32, 32, false)
        .unwrap();
    let stats_final = present_handle.stats();
    assert_eq!(stats_final.fallback_cpu_presents, 1);
    assert!(stats_final.resident_vram_presents >= 3);

    // 5. Clean teardown with 0 Validation Layer / Sync Validation errors and live external HWND.
    let report = sink.finish().unwrap();
    assert_eq!(report.error_count, 0, "{:?}", report.messages);
    assert_eq!(
        crate::win32_headless::query_hwnd_client_extent(win.hwnd()).unwrap(),
        (128, 128)
    );
    win.destroy();
}

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "end-to-end mixed-RT, depth-only, and high-water dummy growth parity test"
)]
fn resident_mixed_rt_formats_sizes_and_depth_only_zero_flushes_and_exact_parity() {
    let (rt64_va, rt32_va, rt96_va, zeta64_va, prog_va, vb_va) = (
        0x0010_0000u64,
        0x0020_0000u64,
        0x0030_0000u64,
        0x0040_0000u64,
        0x0050_0000u64,
        0x0060_0000u64,
    );
    let rt64_bytes = 64 * 64 * 4;
    let rt32_bytes = 32 * 32 * 8; // R16G16B16A16Float = 8 BPP
    let rt96_bytes = 96 * 96 * 4;
    let zeta64_bytes = 64 * 64 * 4;

    let vs = build_shader_stream(
        MaxwellHeader::synthetic_vertex(&[(0, 0xF)], 0xF, &[]),
        &[enc_ald(0, 0x80, 3), enc_ast(0, 0x70, 3), enc_exit()],
    );
    let make_solid_fs = |rgba: [f32; 4]| {
        build_shader_stream(
            MaxwellHeader::synthetic_fragment(&[], 0xF, false),
            &[
                enc_mov32i(0, rgba[0].to_bits()),
                enc_mov32i(1, rgba[1].to_bits()),
                enc_mov32i(2, rgba[2].to_bits()),
                enc_mov32i(3, rgba[3].to_bits()),
                enc_exit(),
            ],
        )
    };
    let fs_green = make_solid_fs([0.0, 1.0, 0.0, 1.0]);
    let fs_half_blue = make_solid_fs([0.0, 0.0, 1.0, 0.5]);
    let fs_hdr = make_solid_fs([0.75, 0.25, 0.5, 1.0]);

    let make_tri_vb = |z: f32| -> Vec<u8> {
        let mut out = Vec::with_capacity(3 * 16);
        for (x, y) in [
            (-1.0_f32, -1.0_f32),
            (3.0_f32, -1.0_f32),
            (-1.0_f32, 3.0_f32),
        ] {
            for f in [x, y, z, 1.0_f32] {
                out.extend_from_slice(&f.to_le_bytes());
            }
        }
        out
    };
    let vb_near = make_tri_vb(0.25);
    let vb_mid = make_tri_vb(0.5);

    let setup_bus = |bus: &mut ResidentTestBus| {
        bus.inner.map_zero(rt64_va, rt64_bytes);
        bus.inner.map_zero(rt32_va, rt32_bytes);
        bus.inner.map_zero(rt96_va, rt96_bytes);
        bus.inner.map_zero(zeta64_va, zeta64_bytes);
        bus.inner.write_bytes(prog_va, &vs);
        bus.inner.write_bytes(prog_va + 0x400, &fs_green);
        bus.inner.write_bytes(prog_va + 0x800, &fs_half_blue);
        bus.inner.write_bytes(prog_va + 0xC00, &fs_hdr);
        bus.inner.write_bytes(vb_va, &vb_near);
        bus.inner.write_bytes(vb_va + 0x100, &vb_mid);
    };

    let rt64 = Maxwell3dRenderTarget {
        layer_stride: 0,
        is_volume: false,
        slot: 0,
        address: GpuVAddr::new(rt64_va),
        width: 64 * 4,
        height: 64,
        depth: 1,
        format: MaxwellRtFormat::A8B8G8R8Unorm.raw(),
        layout: Maxwell3dSurfaceLayout::Linear,
        range: GpuVAddrRange::new(GpuVAddr::new(rt64_va), ByteLen::new(rt64_bytes as u64)).unwrap(),
    };
    let rt32_f16 = Maxwell3dRenderTarget {
        layer_stride: 0,
        is_volume: false,
        slot: 0,
        address: GpuVAddr::new(rt32_va),
        width: 32 * 8,
        height: 32,
        depth: 1,
        format: MaxwellRtFormat::R16G16B16A16Float.raw(),
        layout: Maxwell3dSurfaceLayout::Linear,
        range: GpuVAddrRange::new(GpuVAddr::new(rt32_va), ByteLen::new(rt32_bytes as u64)).unwrap(),
    };
    let rt96 = Maxwell3dRenderTarget {
        layer_stride: 0,
        is_volume: false,
        slot: 0,
        address: GpuVAddr::new(rt96_va),
        width: 96 * 4,
        height: 96,
        depth: 1,
        format: MaxwellRtFormat::A8B8G8R8Unorm.raw(),
        layout: Maxwell3dSurfaceLayout::Linear,
        range: GpuVAddrRange::new(GpuVAddr::new(rt96_va), ByteLen::new(rt96_bytes as u64)).unwrap(),
    };
    let zeta64 = viberden_gpu_core::Maxwell3dZetaTarget {
        layer_stride: 0,
        is_volume: false,
        address: GpuVAddr::new(zeta64_va),
        width: 64,
        height: 64,
        depth: 1,
        format: 0x14, // S8Z24Unorm -> D24UnormS8Uint
        layout: Maxwell3dSurfaceLayout::Linear,
        enabled: true,
        range: GpuVAddrRange::new(GpuVAddr::new(zeta64_va), ByteLen::new(zeta64_bytes as u64))
            .unwrap(),
    };

    let make_clear = |rt: Option<Maxwell3dRenderTarget>,
                      zeta: Option<viberden_gpu_core::Maxwell3dZetaTarget>,
                      color: [f32; 4],
                      depth: Option<f32>| {
        Maxwell3dClearSnapshot {
            rt_index: 0,
            layer: 0,
            rt,
            zeta,
            clear_color: color,
            clear_color_bits: [0; 4],
            clear_depth: depth.unwrap_or(1.0),
            clear_stencil: 0,
            clear_r: rt.is_some(),
            clear_g: rt.is_some(),
            clear_b: rt.is_some(),
            clear_a: rt.is_some(),
            clear_z: depth.is_some(),
            clear_s: depth.is_some(),
            scissor: None,
            window_origin: Maxwell3dWindowOrigin::default(),
            surface_clip: Maxwell3dSurfaceClip::default(),
            framebuffer_srgb: false,
        }
    };

    let make_draw = |rt: Option<Maxwell3dRenderTarget>,
                     zeta: Option<viberden_gpu_core::Maxwell3dZetaTarget>,
                     w: u16,
                     h: u16,
                     fs_off: u64,
                     vb_off: u64,
                     blend_enable: bool,
                     depth_enable: bool| {
        let mut cmd = sample_draw_snapshot(rt.unwrap_or(rt64));
        if let Some(r) = rt {
            cmd.rt0 = Some(r);
            cmd.render_targets = vec![Some(r)];
        } else {
            cmd.rt0 = None;
            cmd.render_targets = Vec::new();
        }
        cmd.zeta = zeta;
        cmd.depth_state.test_enable = depth_enable;
        cmd.depth_state.write_enable = depth_enable;
        cmd.depth_state.compare_func = 0x201; // Less
        cmd.blend_state.enable = blend_enable;
        cmd.blend_state.src_color_factor = 0x5; // SrcAlpha
        cmd.blend_state.dst_color_factor = 0x6; // OneMinusSrcAlpha
        cmd.blend_state.src_alpha_factor = 2; // One
        cmd.blend_state.dst_alpha_factor = 1; // Zero
        cmd.blend_states[0] = cmd.blend_state;
        cmd.vertex_program.gpu_va = GpuVAddr::new(prog_va);
        cmd.fragment_program.gpu_va = GpuVAddr::new(prog_va + fs_off);
        let vb_addr = vb_va + vb_off;
        cmd.vertex_streams = vec![Maxwell3dVertexStream {
            index: 0,
            gpu_va: GpuVAddr::new(vb_addr),
            limit: GpuVAddr::new(vb_addr + 47),
            stride: 16,
            divisor: 0,
            instanced: false,
            range: GpuVAddrRange::new(GpuVAddr::new(vb_addr), ByteLen::new(48)).unwrap(),
        }];
        cmd.vertex_attribs = vec![Maxwell3dVertexAttrib {
            location: 0,
            stream: 0,
            offset: 0,
            format: 7,
            size: 0x01,
            bgra: false,
            constant: false,
        }];
        cmd.viewport.scale = [f32::from(w) * 0.5, f32::from(h) * 0.5, 1.0];
        cmd.viewport.translate = [f32::from(w) * 0.5, f32::from(h) * 0.5, 0.0];
        cmd.viewport.clip.width = w;
        cmd.viewport.clip.height = h;
        cmd.scissor.max_x = w;
        cmd.scissor.max_y = h;
        cmd
    };

    let clear_64_z = make_clear(Some(rt64), Some(zeta64), [1.0, 0.0, 0.0, 1.0], Some(0.75));
    let draw_64_z = make_draw(Some(rt64), Some(zeta64), 64, 64, 0x400, 0x100, false, true);
    let clear_32_f16 = make_clear(Some(rt32_f16), None, [0.0, 0.0, 0.0, 1.0], None);
    let draw_32_f16 = make_draw(Some(rt32_f16), None, 32, 32, 0xC00, 0x0, false, false);
    let draw_64_blend_noz = make_draw(Some(rt64), None, 64, 64, 0x800, 0x0, true, false);

    // 1. Run mixed-format, mixed-size sequence on Exact oracle.
    let mut exact_bus = ResidentTestBus::new(0xE_0000_0000);
    setup_bus(&mut exact_bus);
    let mut exact_sink = VkMaxwell3dSink::new(VkMaxwell3dSinkConfig {
        validation: true,
        residency_mode: viberden_policy::GpuResidencyMode::Exact,
        ..VkMaxwell3dSinkConfig::default()
    });
    exact_sink.clear(&clear_64_z, &mut exact_bus).unwrap();
    exact_sink.draw(&draw_64_z, &mut exact_bus).unwrap();
    exact_sink.clear(&clear_32_f16, &mut exact_bus).unwrap();
    exact_sink.draw(&draw_32_f16, &mut exact_bus).unwrap();
    exact_sink.draw(&draw_64_blend_noz, &mut exact_bus).unwrap();
    let exact_report = exact_sink.finish().unwrap();
    assert_eq!(exact_report.error_count, 0, "{:?}", exact_report.messages);

    let mut exact_rt64 = vec![0u8; rt64_bytes];
    let mut exact_rt32 = vec![0u8; rt32_bytes];
    let mut exact_zeta64 = vec![0u8; zeta64_bytes];
    exact_bus
        .read_gpu(GpuVAddr::new(rt64_va), &mut exact_rt64)
        .unwrap();
    exact_bus
        .read_gpu(GpuVAddr::new(rt32_va), &mut exact_rt32)
        .unwrap();
    exact_bus
        .read_gpu(GpuVAddr::new(zeta64_va), &mut exact_zeta64)
        .unwrap();

    // Draws are queued to the worker, so its counter only means something once it has caught up.
    let synced_flushes = |sink: &mut VkMaxwell3dSink| {
        let (reply, done) = std::sync::mpsc::sync_channel(1);
        sink.ensure_worker_flushed()
            .unwrap()
            .send(WorkerMsg::QueryResidentSurfaces { reply })
            .unwrap();
        done.recv().unwrap().unwrap();
        sink.resident_batch_flushes()
    };

    // 2. Run the exact same mixed-format, mixed-size sequence in Resident mode.
    let mut res_bus = ResidentTestBus::new(0xE_1000_0000);
    setup_bus(&mut res_bus);
    let mut res_sink = VkMaxwell3dSink::new(VkMaxwell3dSinkConfig {
        validation: true,
        residency_mode: viberden_policy::GpuResidencyMode::Resident,
        ..VkMaxwell3dSinkConfig::default()
    });
    res_sink.clear(&clear_64_z, &mut res_bus).unwrap();
    res_sink.draw(&draw_64_z, &mut res_bus).unwrap();
    res_sink.clear(&clear_32_f16, &mut res_bus).unwrap();
    res_sink.draw(&draw_32_f16, &mut res_bus).unwrap();
    res_sink.draw(&draw_64_blend_noz, &mut res_bus).unwrap();

    // Zero spurious flushes across 64x64 RGBA8+D24S8 -> 32x32 RGBA16F(no-Z) -> 64x64 RGBA8(no-Z)!
    assert_eq!(
        synced_flushes(&mut res_sink),
        0,
        "switching RT sizes/formats must not flush the pending resident batch"
    );

    let landed = res_sink
        .land_handle()
        .land_all_dirty_surfaces(&mut res_bus)
        .unwrap();
    assert_eq!(landed, 3);
    assert_eq!(synced_flushes(&mut res_sink), 1);

    let mut res_rt64 = vec![0u8; rt64_bytes];
    let mut res_rt32 = vec![0u8; rt32_bytes];
    let mut res_zeta64 = vec![0u8; zeta64_bytes];
    res_bus
        .read_gpu(GpuVAddr::new(rt64_va), &mut res_rt64)
        .unwrap();
    res_bus
        .read_gpu(GpuVAddr::new(rt32_va), &mut res_rt32)
        .unwrap();
    res_bus
        .read_gpu(GpuVAddr::new(zeta64_va), &mut res_zeta64)
        .unwrap();
    assert_eq!(res_rt64, exact_rt64);
    assert_eq!(res_rt32, exact_rt32);
    assert_eq!(res_zeta64, exact_zeta64);

    // 3. Depth-only draw (no color RT) into 64x64 D24S8 at z=0.25 (< 0.5) must batch with 0 flushes.
    let draw_depth_only = make_draw(None, Some(zeta64), 64, 64, 0x400, 0x0, false, true);
    res_sink.draw(&draw_depth_only, &mut res_bus).unwrap();
    assert_eq!(synced_flushes(&mut res_sink), 1);

    // 4. Grow-only dummy depth target: drawing to a larger 96x96 RT with no depth grows dummy depth
    //    once, then alternating 96x96 -> 32x32 -> 64x64 -> 96x96 produces ZERO additional flushes.
    let clear_96 = make_clear(Some(rt96), None, [0.25, 0.5, 0.75, 1.0], None);
    let draw_96_noz = make_draw(Some(rt96), None, 96, 96, 0x400, 0x0, false, false);
    res_sink.clear(&clear_96, &mut res_bus).unwrap();
    res_sink.draw(&draw_96_noz, &mut res_bus).unwrap();
    let flushes_after_grow = synced_flushes(&mut res_sink);
    assert_eq!(
        flushes_after_grow, 2,
        "one grow-only flush for 96x96 dummy depth"
    );

    res_sink.draw(&draw_32_f16, &mut res_bus).unwrap();
    res_sink.draw(&draw_64_blend_noz, &mut res_bus).unwrap();
    res_sink.draw(&draw_96_noz, &mut res_bus).unwrap();
    res_sink.draw(&draw_depth_only, &mut res_bus).unwrap();
    assert_eq!(
        synced_flushes(&mut res_sink),
        flushes_after_grow,
        "once dummy targets reach 96x96 high-water mark, alternating sizes/formats must not flush"
    );

    res_sink
        .land_handle()
        .land_all_dirty_surfaces(&mut res_bus)
        .unwrap();
    let mut landed_z = vec![0u8; 4];
    res_bus
        .read_gpu(GpuVAddr::new(zeta64_va), &mut landed_z)
        .unwrap();
    let z24 = u32::from_le_bytes(landed_z.try_into().unwrap()) >> 8;
    assert_eq!(
        z24,
        f32_to_z24(0.25_f32),
        "depth-only draw must update resident ZETA to z=0.25"
    );

    let res_report = res_sink.finish().unwrap();
    assert_eq!(res_report.error_count, 0, "{:?}", res_report.messages);
    assert_eq!(res_report.warning_count, 0, "{:?}", res_report.messages);
}

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "sets up two resident RTs and verifies steady-state mirror_epoch stability across clears, draws, landing, and re-dirtying"
)]
fn resident_steady_state_draws_and_clears_keep_mirror_epoch_warm() {
    let (rt0_va, rt1_va, prog_va, vb_va) = (
        0x0010_0000u64,
        0x0020_0000u64,
        0x0030_0000u64,
        0x0040_0000u64,
    );
    let rt0_bytes = 32 * 32 * 4;
    let rt1_bytes = 16 * 16 * 8;

    let vs = build_shader_stream(
        MaxwellHeader::synthetic_vertex(&[(0, 0xF)], 0xF, &[]),
        &[enc_ald(0, 0x80, 3), enc_ast(0, 0x70, 3), enc_exit()],
    );
    let fs = build_shader_stream(
        MaxwellHeader::synthetic_fragment(&[], 0xF, false),
        &[
            enc_mov32i(0, 0.25_f32.to_bits()),
            enc_mov32i(1, 0.5_f32.to_bits()),
            enc_mov32i(2, 0.75_f32.to_bits()),
            enc_mov32i(3, 1.0_f32.to_bits()),
            enc_exit(),
        ],
    );
    let mut vb = Vec::with_capacity(48);
    for (x, y) in [
        (-1.0_f32, -1.0_f32),
        (3.0_f32, -1.0_f32),
        (-1.0_f32, 3.0_f32),
    ] {
        for f in [x, y, 0.0_f32, 1.0_f32] {
            vb.extend_from_slice(&f.to_le_bytes());
        }
    }

    let mut bus = ResidentTestBus::new(0xF_0000_0000);
    bus.inner.map_zero(rt0_va, rt0_bytes);
    bus.inner.map_zero(rt1_va, rt1_bytes);
    bus.inner.write_bytes(prog_va, &vs);
    bus.inner.write_bytes(prog_va + 0x400, &fs);
    bus.inner.write_bytes(vb_va, &vb);

    let rt0 = Maxwell3dRenderTarget {
        layer_stride: 0,
        is_volume: false,
        slot: 0,
        address: GpuVAddr::new(rt0_va),
        width: 32 * 4,
        height: 32,
        depth: 1,
        format: MaxwellRtFormat::A8B8G8R8Unorm.raw(),
        layout: Maxwell3dSurfaceLayout::Linear,
        range: GpuVAddrRange::new(GpuVAddr::new(rt0_va), ByteLen::new(rt0_bytes as u64)).unwrap(),
    };
    let rt1 = Maxwell3dRenderTarget {
        layer_stride: 0,
        is_volume: false,
        slot: 0,
        address: GpuVAddr::new(rt1_va),
        width: 16 * 8,
        height: 16,
        depth: 1,
        format: MaxwellRtFormat::R16G16B16A16Float.raw(),
        layout: Maxwell3dSurfaceLayout::Linear,
        range: GpuVAddrRange::new(GpuVAddr::new(rt1_va), ByteLen::new(rt1_bytes as u64)).unwrap(),
    };
    let make_clear = |rt: Maxwell3dRenderTarget, c: [f32; 4]| Maxwell3dClearSnapshot {
        rt_index: 0,
        layer: 0,
        rt: Some(rt),
        zeta: None,
        clear_color: c,
        clear_color_bits: [0; 4],
        clear_depth: 1.0,
        clear_stencil: 0,
        clear_r: true,
        clear_g: true,
        clear_b: true,
        clear_a: true,
        clear_z: false,
        clear_s: false,
        scissor: None,
        window_origin: Maxwell3dWindowOrigin::default(),
        surface_clip: Maxwell3dSurfaceClip::default(),
        framebuffer_srgb: false,
    };
    let make_draw = |rt: Maxwell3dRenderTarget, w: u16, h: u16| {
        let mut cmd = sample_draw_snapshot(rt);
        cmd.vertex_program.gpu_va = GpuVAddr::new(prog_va);
        cmd.fragment_program.gpu_va = GpuVAddr::new(prog_va + 0x400);
        cmd.vertex_streams = vec![Maxwell3dVertexStream {
            index: 0,
            gpu_va: GpuVAddr::new(vb_va),
            limit: GpuVAddr::new(vb_va + 47),
            stride: 16,
            divisor: 0,
            instanced: false,
            range: GpuVAddrRange::new(GpuVAddr::new(vb_va), ByteLen::new(48)).unwrap(),
        }];
        cmd.vertex_attribs = vec![Maxwell3dVertexAttrib {
            location: 0,
            stream: 0,
            offset: 0,
            format: 7,
            size: 0x01,
            bgra: false,
            constant: false,
        }];
        cmd.viewport.scale = [f32::from(w) * 0.5, f32::from(h) * 0.5, 1.0];
        cmd.viewport.translate = [f32::from(w) * 0.5, f32::from(h) * 0.5, 0.0];
        cmd.viewport.clip.width = w;
        cmd.viewport.clip.height = h;
        cmd.scissor.max_x = w;
        cmd.scissor.max_y = h;
        cmd
    };

    let mut sink = VkMaxwell3dSink::new(VkMaxwell3dSinkConfig {
        validation: true,
        residency_mode: viberden_policy::GpuResidencyMode::Resident,
        ..VkMaxwell3dSinkConfig::default()
    });

    // Cold clears insert RT0 and RT1 and mark both dirty; one subsequent draw warms the cache.
    sink.clear(&make_clear(rt0, [1.0, 0.0, 0.0, 1.0]), &mut bus)
        .unwrap();
    sink.clear(&make_clear(rt1, [0.0, 1.0, 0.0, 1.0]), &mut bus)
        .unwrap();
    let draw_rt0 = make_draw(rt0, 32, 32);
    let draw_rt1 = make_draw(rt1, 16, 16);
    sink.draw(&draw_rt0, &mut bus).unwrap();

    let steady_epoch = sink.mirror_epoch.load(Ordering::Acquire);
    assert_eq!(sink.cached_mirror_epoch, steady_epoch);

    // Steady-state alternating clears and draws on already-dirty RTs must NOT bump mirror_epoch.
    for _ in 0..8 {
        sink.clear(&make_clear(rt0, [0.2, 0.4, 0.6, 1.0]), &mut bus)
            .unwrap();
        sink.draw(&draw_rt0, &mut bus).unwrap();
        sink.clear(&make_clear(rt1, [0.6, 0.4, 0.2, 1.0]), &mut bus)
            .unwrap();
        sink.draw(&draw_rt1, &mut bus).unwrap();
    }
    assert_eq!(
        sink.mirror_epoch.load(Ordering::Acquire),
        steady_epoch,
        "steady-state ops on already-dirty resident RTs must not invalidate cached snapshots"
    );
    assert_eq!(sink.cached_mirror_epoch, steady_epoch);
    assert_eq!(sink.resident_batch_flushes(), 0);

    // Landing marks surfaces clean -> mirror_epoch MUST advance.
    assert_eq!(
        sink.land_handle()
            .land_all_dirty_surfaces(&mut bus)
            .unwrap(),
        2
    );
    let epoch_after_land = sink.mirror_epoch.load(Ordering::Acquire);
    assert!(epoch_after_land > steady_epoch);

    // Re-clearing a now-clean RT transitions dirty_on_gpu false -> true -> mirror_epoch MUST advance.
    sink.clear(&make_clear(rt0, [0.5, 0.5, 0.5, 1.0]), &mut bus)
        .unwrap();
    assert!(sink.mirror_epoch.load(Ordering::Acquire) > epoch_after_land);

    // Pure snapshot-publish predicate covers error, session recreation, and revision change.
    assert!(!should_publish_resident_snapshot(
        false,
        false,
        Some(5),
        Some(5)
    ));
    assert!(should_publish_resident_snapshot(
        true,
        false,
        Some(5),
        Some(5)
    ));
    assert!(should_publish_resident_snapshot(
        false,
        true,
        Some(5),
        Some(5)
    ));
    assert!(should_publish_resident_snapshot(
        false,
        false,
        Some(5),
        Some(6)
    ));

    let report = sink.finish().unwrap();
    assert_eq!(report.error_count, 0, "{:?}", report.messages);
    assert_eq!(report.warning_count, 0, "{:?}", report.messages);
}

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "verifies NativeRootTables cbuf, SSBO, bindless TIC42 texture, and storage image end-to-end"
)]
fn switch2_native_root_tables_cbuf_ssbo_texture_tic42_and_storage_image() {
    use std::sync::atomic::AtomicU64;
    use viberden_gpu_core::maxwell::{NativeRootTables, swizzle_subrect_with_gob_swap};
    use viberden_shader::ir::{
        StorageImageBinding, StorageImageDim, StorageImageFormat, StorageImageHandle,
    };
    use viberden_shader::{CbufBinding, SsboBinding, Texture2dBinding};

    let mut rt = NativeRootTables::new();
    // Bank 24: color constants
    rt.select(0); // bank 24, offset 0
    assert!(rt.load(0x1122_3344));
    assert!(rt.load(0x5566_7788));

    // Bank 25: 64-bit SSBO GPU VA = 0x2_0000
    let ssbo_va: u64 = 0x2_0000;
    rt.select(1); // bank 25, offset 0
    assert!(rt.load((ssbo_va & 0xFFFF_FFFF) as u32));
    assert!(rt.load((ssbo_va >> 32) as u32));

    // Bank 26: bindless texture handle (TIC=0, TSC=0) at offset 0x10
    rt.select(2 | (0x10 << 8));
    assert!(rt.load(0));

    // Bank 27: bindless storage image handle (TIC=1) at offset 0x08
    rt.select(3 | (0x08 << 8));
    assert!(rt.load(1));

    let mut bus = SparseBus::default();
    bus.write_bytes(ssbo_va, &[0xAB; 64]);

    // 1. fetch_stage_cbufs_with_counter reads bank 24 without touching guest RAM, and bank 28
    //    returns zeroed 256 bytes without failing.
    let mut cbufs_out = Vec::new();
    let zero_ctr = AtomicU64::new(0);
    fetch_stage_cbufs_with_counter(
        ShaderStage::Fragment,
        &[
            CbufBinding {
                binding: 24,
                descriptor_binding: viberden_shader::cbuf_descriptor_binding(
                    ShaderStage::Fragment,
                    24,
                ),
                max_byte_offset: 12,
            },
            CbufBinding {
                binding: 28,
                descriptor_binding: viberden_shader::cbuf_descriptor_binding(
                    ShaderStage::Fragment,
                    28,
                ),
                max_byte_offset: 0,
            },
        ],
        0,
        &[None; 18],
        Some(&rt),
        &mut bus,
        &mut cbufs_out,
        Some(&zero_ctr),
    )
    .unwrap();
    assert_eq!(cbufs_out.len(), 2);
    assert_eq!(cbufs_out[0].1, 24);
    assert_eq!(cbufs_out[0].2.len(), NativeRootTables::SIZE_BYTES);
    assert_eq!(&cbufs_out[0].2[0..4], &0x1122_3344u32.to_le_bytes());
    assert_eq!(&cbufs_out[0].2[4..8], &0x5566_7788u32.to_le_bytes());
    assert_eq!(cbufs_out[1].1, 28);
    assert_eq!(cbufs_out[1].2, vec![0u8; NativeRootTables::SIZE_BYTES]);
    assert_eq!(zero_ctr.load(Ordering::Relaxed), 0);

    // 2. fetch_stage_ssbos_with_root_tables reads 64-bit SSBO VA directly from root table bank 25.
    let mut ssbo_acc = StageSsboAcc::default();
    fetch_stage_ssbos_with_root_tables(
        ShaderStage::Fragment,
        &[SsboBinding {
            binding: viberden_shader::ssbo_descriptor_binding(ShaderStage::Fragment, 0),
            cbuf_binding: 25,
            cbuf_byte_offset: 0,
            min_byte_range: 16,
            writable: false,
            write_extent: viberden_shader::SsboWriteExtent::default(),
        }],
        &[] as &[(ShaderStage, u32, Vec<u8>)],
        Some(&rt),
        16,
        &mut bus,
        &mut ssbo_acc,
        None,
        None,
        None,
    )
    .unwrap();
    assert_eq!(ssbo_acc.slices.len(), 1);
    assert_eq!(&ssbo_acc.slices[0].2[..16], &[0xAB; 16]);

    // 3. TIC format 42 (0x2A, X8Z24) block-linear with Turing GOB swap + bindless handle from bank 26.
    let tic_pool_va = 0x4_0000u64;
    let sampler_pool_va = 0x5_0000u64;
    let depth_tex_va = 0x6_0000u64;
    // 16x2 X8Z24 depth texels: pixel (0,0)=0x00FF_FFFF (1.0), pixel (8,1)=0x0080_0000 (~0.5)
    let mut linear_depth = vec![0u8; 16 * 2 * 4];
    linear_depth[0..4].copy_from_slice(&0xAAFF_FFFFu32.to_le_bytes());
    let px_8_1 = (16 + 8) * 4;
    linear_depth[px_8_1..px_8_1 + 4].copy_from_slice(&0x557F_FFFFu32.to_le_bytes());
    let bl_rect = BlockLinearSubrect {
        surface: BlockLinearSurfaceDesc {
            width_bytes: 16 * 4,
            height: 2,
            depth: 1,
            block_height_log2: 0,
            block_depth_log2: 0,
        },
        origin_x_bytes: 0,
        origin_y: 0,
        origin_z: 0,
        extent_x_bytes: 16 * 4,
        num_lines: 2,
        pitch_linear: 16 * 4,
        reverse_linear_rows: false,
    };
    let depth_foot =
        usize::try_from(block_linear_footprint_bytes(64, 2, 1, 0, 0).unwrap().get()).unwrap();
    let mut turing_depth_tiled = vec![0u8; depth_foot];
    swizzle_subrect_with_gob_swap(&mut turing_depth_tiled, &linear_depth, bl_rect, true).unwrap();
    bus.write_bytes(depth_tex_va, &turing_depth_tiled);

    // TIC[0]: format=0x2A (42, X8Z24), R=Unorm(2), G=Uint(4), B=Unorm(2), A=Unorm(2) (Vibeden 040a1788)
    let tic0_w0 = 0x2Au32
        | (2 << 7)
        | (4 << 10)
        | (2 << 13)
        | (2 << 16)
        | (2 << 19)
        | (2 << 22)
        | (2 << 25)
        | (7 << 28);
    let tic0 = [
        tic0_w0,
        (depth_tex_va & 0xFFFF_FFFF) as u32,
        ((depth_tex_va >> 32) as u32) | (3 << 21), // BlockLinear
        0,
        15 | (1 << 23), // width=16, Texture2D
        1 | (1 << 31),  // height=2, normalized_coords=true
        0,
        0,
    ];
    for (i, w) in tic0.iter().enumerate() {
        bus.write_bytes(tic_pool_va + (i as u64) * 4, &w.to_le_bytes());
    }
    bus.write_bytes(sampler_pool_va, &[0u8; 32]);

    let hdr_pool = Maxwell3dDescriptorPool {
        address: GpuVAddr::new(tic_pool_va),
        limit: 4,
    };
    let smp_pool = Maxwell3dDescriptorPool {
        address: GpuVAddr::new(sampler_pool_va),
        limit: 4,
    };
    let texs = fetch_maxwell_textures_2d_inner(
        ShaderStage::Fragment,
        &[Texture2dBinding {
            binding: texture_2d_descriptor_binding(ShaderStage::Fragment, 0),
            cbuf_binding: Some(26),
            cbuf_byte_offset: 0x10,
            target: TexTarget::Color2D,
            query_only: false,
        }],
        &[None; 18],
        Some(&rt),
        0,
        true,
        hdr_pool,
        smp_pool,
        true,
        &mut bus,
        None,
        None,
        None,
        None,
    )
    .unwrap();
    assert_eq!(texs.len(), 1);
    assert_eq!(texs[0].vk_format, vk::Format::D32_SFLOAT);
    assert_eq!(texs[0].aspect, vk::ImageAspectFlags::DEPTH);
    let d00 = f32::from_le_bytes(texs[0].pixels[0..4].try_into().unwrap());
    let d81 = f32::from_le_bytes(texs[0].pixels[px_8_1..px_8_1 + 4].try_into().unwrap());
    assert!((d00 - 1.0).abs() < 1e-6, "expected 1.0, got {d00}");
    assert!(
        (d81 - (8_388_607.0_f32 / 16_777_215.0_f32)).abs() < 1e-6,
        "expected ~0.5, got {d81}"
    );

    // 4. Storage image bindless handle from root table bank 27.
    let img_va = 0x7_0000u64;
    bus.write_bytes(img_va, &[0x12, 0x34, 0x56, 0x78]);
    let tic1_w0 = 0x08u32
        | (2 << 7)
        | (2 << 10)
        | (2 << 13)
        | (2 << 16)
        | (2 << 19)
        | (3 << 22)
        | (4 << 25)
        | (5 << 28);
    let tic1 = [
        tic1_w0,
        (img_va & 0xFFFF_FFFF) as u32,
        ((img_va >> 32) as u32) | (2 << 21), // Pitch
        1,                                   // pitch = 32 B
        1 << 23,                             // width=1, Texture2D
        1 << 31,                             // height=1
        0,
        0,
    ];
    for (i, w) in tic1.iter().enumerate() {
        bus.write_bytes(tic_pool_va + 32 + (i as u64) * 4, &w.to_le_bytes());
    }
    let mut img_acc = StageStorageImageAcc::default();
    fetch_stage_graphics_storage_images(
        ShaderStage::Fragment,
        &[StorageImageBinding {
            binding: viberden_shader::storage_image_descriptor_binding(ShaderStage::Fragment, 0),
            handle: StorageImageHandle {
                cbuf_binding: Some(27),
                cbuf_byte_offset: 0x08,
            },
            dim: StorageImageDim::Dim2D,
            format: StorageImageFormat::Rgba8,
            readable: true,
            writable: false,
        }],
        &[None; 18],
        Some(&rt),
        0,
        hdr_pool,
        true,
        &mut bus,
        &mut img_acc,
    )
    .unwrap();
    assert_eq!(img_acc.images.len(), 1);
    assert_eq!(img_acc.images[0].pixels, vec![0x12, 0x34, 0x56, 0x78]);
}

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "end-to-end Ampere SM86 3D draw with NativeRootTables bank 24, resident RT, and Turing GOB swap"
)]
fn switch2_ampere_3d_draw_root_table_bank_24_resident_rt_and_gob_swap() {
    use viberden_gpu_core::GpuVAddrRange;
    use viberden_gpu_core::maxwell::{NativeRootTables, unswizzle_subrect_with_gob_swap};
    use viberden_shader::frontend::ampere::pack_instructions;

    const fn pt_w0(op12: u32, dst: u8, src0: u8) -> u32 {
        (op12 & 0xFFF) | (7 << 12) | ((dst as u32) << 16) | ((src0 as u32) << 24)
    }
    const fn enc_ald(dst: u8, byte_off: u16, comps: u8) -> [u32; 4] {
        let w1 = 255u32 | (((byte_off as u32) & 0x3FF) << 8);
        let w2 = ((comps.saturating_sub(1) as u32) & 3) << 10;
        [pt_w0(0x321, dst, 255), w1, w2, 0]
    }
    const fn enc_ast(src: u8, byte_off: u16, comps: u8) -> [u32; 4] {
        let w1 = (src as u32) | (((byte_off as u32) & 0x3FF) << 8);
        let w2 = 255u32 | (((comps.saturating_sub(1) as u32) & 3) << 10);
        [pt_w0(0x322, 0, 255), w1, w2, 0]
    }
    const fn enc_ldc_b32(dst: u8, bank: u8, byte_off: u16) -> [u32; 4] {
        let w1 = ((byte_off as u32) << 6) | ((bank as u32 & 0x1F) << 22);
        let w2 = 4u32 << 9; // width = B32
        [pt_w0(0xB82, dst, 255), w1, w2, 0]
    }
    const fn enc_ampere_exit() -> [u32; 4] {
        [pt_w0(0x94D, 0, 0), 0, 7 << 23, 0]
    }

    let vs_hdr = MaxwellHeader::synthetic_vertex(&[(0, 0xF)], 0xF, &[]);
    let mut vs_stream = vs_hdr.to_vec();
    vs_stream.resize(128, 0);
    vs_stream.extend_from_slice(&pack_instructions(&[
        enc_ald(0, 0x80, 4),
        enc_ast(0, 0x70, 4),
        enc_ampere_exit(),
    ]));

    let fs_hdr = MaxwellHeader::synthetic_fragment(&[], 0xF, false);
    let mut fs_stream = fs_hdr.to_vec();
    fs_stream.resize(128, 0);
    fs_stream.extend_from_slice(&pack_instructions(&[
        enc_ldc_b32(0, 24, 0x00),
        enc_ldc_b32(1, 24, 0x04),
        enc_ldc_b32(2, 24, 0x08),
        enc_ldc_b32(3, 24, 0x0C),
        enc_ampere_exit(),
    ]));

    let w = 16u32;
    let h = 16u32;
    let row_bytes = w * 4;
    let rt_footprint = usize::try_from(
        block_linear_footprint_bytes(row_bytes, h, 1, 0, 0)
            .unwrap()
            .get(),
    )
    .unwrap();

    let rt_va = 0x10_0000u64;
    let prog_va = 0x20_0000u64;
    let vb_va = 0x30_0000u64;

    let mut bus = ResidentTestBus::new(0xF_0000_0000);
    bus.inner.map_zero(rt_va, rt_footprint);
    bus.inner.write_bytes(prog_va, &vs_stream);
    bus.inner.write_bytes(prog_va + 0x400, &fs_stream);

    // Triangle covering left half of 16x16 RT (NDC x in [-1, 0], y in [-1, 1]):
    // leaves right half untouched so Turing GOB bit-5/6 swap is observably distinct from Maxwell!
    let verts: [[f32; 4]; 3] = [
        [-1.0, -1.0, 0.0, 1.0],
        [0.0, -1.0, 0.0, 1.0],
        [-1.0, 3.0, 0.0, 1.0],
    ];
    let mut vb_bytes = Vec::with_capacity(48);
    for v in verts {
        for c in v {
            vb_bytes.extend_from_slice(&c.to_le_bytes());
        }
    }
    bus.inner.write_bytes(vb_va, &vb_bytes);

    let rt = Maxwell3dRenderTarget {
        layer_stride: 0,
        is_volume: false,
        slot: 0,
        address: GpuVAddr::new(rt_va),
        width: w,
        height: h,
        depth: 1,
        format: MaxwellRtFormat::A8B8G8R8Unorm.raw(),
        layout: Maxwell3dSurfaceLayout::BlockLinear {
            block_height_log2: 0,
            block_depth_log2: 0,
        },
        range: GpuVAddrRange::new(GpuVAddr::new(rt_va), ByteLen::new(rt_footprint as u64)).unwrap(),
    };

    let mut sink = VkMaxwell3dSink::new(VkMaxwell3dSinkConfig {
        validation: true,
        residency_mode: viberden_policy::GpuResidencyMode::Resident,
        turing_gob_swap: true,
        ..VkMaxwell3dSinkConfig::default()
    });

    // 1. Clear resident RT to solid blue [0, 0, 255, 255].
    let clear_cmd = Maxwell3dClearSnapshot {
        rt_index: 0,
        layer: 0,
        rt: Some(rt),
        zeta: None,
        clear_color: [0.0, 0.0, 1.0, 1.0],
        clear_color_bits: [0; 4],
        clear_depth: 1.0,
        clear_stencil: 0,
        clear_r: true,
        clear_g: true,
        clear_b: true,
        clear_a: true,
        clear_z: false,
        clear_s: false,
        scissor: None,
        window_origin: Maxwell3dWindowOrigin::default(),
        surface_clip: Maxwell3dSurfaceClip::default(),
        framebuffer_srgb: false,
    };
    sink.clear(&clear_cmd, &mut bus).unwrap();

    // 2. Populate Ampere NativeRootTables bank 24 with RGBA [1.0, 64/255, 128/255, 1.0].
    let mut root_tables = NativeRootTables::new();
    root_tables.select(0); // bank 24, offset 0
    assert!(root_tables.load(1.0_f32.to_bits()));
    assert!(root_tables.load((64.0_f32 / 255.0_f32).to_bits()));
    assert!(root_tables.load((128.0_f32 / 255.0_f32).to_bits()));
    assert!(root_tables.load(1.0_f32.to_bits()));

    let mut draw_cmd = sample_draw_snapshot(rt);
    draw_cmd.viewport.scale = [8.0, 8.0, 1.0];
    draw_cmd.viewport.translate = [8.0, 8.0, 0.0];
    draw_cmd.viewport.clip.width = u16::try_from(w).unwrap();
    draw_cmd.viewport.clip.height = u16::try_from(h).unwrap();
    draw_cmd.vertex_program.gpu_va = GpuVAddr::new(prog_va);
    draw_cmd.fragment_program.gpu_va = GpuVAddr::new(prog_va + 0x400);
    draw_cmd.vertex_streams = vec![Maxwell3dVertexStream {
        index: 0,
        gpu_va: GpuVAddr::new(vb_va),
        limit: GpuVAddr::new(vb_va + 47),
        stride: 16,
        divisor: 0,
        instanced: false,
        range: GpuVAddrRange::new(GpuVAddr::new(vb_va), ByteLen::new(48)).unwrap(),
    }];
    draw_cmd.vertex_attribs = vec![Maxwell3dVertexAttrib {
        location: 0,
        stream: 0,
        offset: 0,
        format: 7,  // Float
        size: 0x01, // 32_32_32_32
        bgra: false,
        constant: false,
    }];
    draw_cmd.vertex_count = 3;
    draw_cmd.is_ampere_shader = true;
    draw_cmd.native_root_tables = Some(Box::new(root_tables));

    sink.draw(&draw_cmd, &mut bus).unwrap();

    // 3. Land dirty resident RT back to guest RAM (with Turing GOB swap enabled!).
    let landed = sink
        .land_handle()
        .land_all_dirty_surfaces(&mut bus)
        .unwrap();
    assert_eq!(landed, 1);

    let guest_tiled = bus.inner.read_bytes(rt_va, rt_footprint);
    let bl_rect = BlockLinearSubrect {
        surface: BlockLinearSurfaceDesc {
            width_bytes: row_bytes,
            height: h,
            depth: 1,
            block_height_log2: 0,
            block_depth_log2: 0,
        },
        origin_x_bytes: 0,
        origin_y: 0,
        origin_z: 0,
        extent_x_bytes: row_bytes,
        num_lines: h,
        pitch_linear: row_bytes,
        reverse_linear_rows: false,
    };
    let mut linear_turing = vec![0u8; (row_bytes * h) as usize];
    unswizzle_subrect_with_gob_swap(&mut linear_turing, &guest_tiled, bl_rect, true).unwrap();
    let mut linear_maxwell = vec![0u8; (row_bytes * h) as usize];
    unswizzle_subrect_with_gob_swap(&mut linear_maxwell, &guest_tiled, bl_rect, false).unwrap();

    // Pixel (1, 1) is inside the Ampere triangle -> [255, 64, 128, 255] from root table bank 24.
    let p_in = ((w + 1) * 4) as usize;
    assert_eq!(&linear_turing[p_in..p_in + 4], &[255, 64, 128, 255]);
    // Pixel (14, 1) is outside the triangle -> clear color [0, 0, 255, 255].
    let p_out = ((w + 14) * 4) as usize;
    assert_eq!(&linear_turing[p_out..p_out + 4], &[0, 0, 255, 255]);
    // Confirm Turing GOB swap produced distinct swizzled layout from Maxwell!
    assert_ne!(linear_turing, linear_maxwell);

    let report = sink.finish().unwrap();
    assert_eq!(report.error_count, 0, "{:?}", report.messages);
    assert_eq!(report.warning_count, 0, "{:?}", report.messages);
}

#[test]
fn probe25_targetless_3d_draw_exact_and_resident_with_ssbo_writeback() {
    use viberden_policy::GpuResidencyMode;
    use viberden_shader::frontend::ampere::pack_instructions;

    const fn pt_w0(op12: u32, dst: u8, src0: u8) -> u32 {
        (op12 & 0xFFF) | (7 << 12) | ((dst as u32) << 16) | ((src0 as u32) << 24)
    }
    const fn enc_uldc64(udst: u8, bank: u8, byte_off: u16) -> [u32; 4] {
        let w1 = ((byte_off as u32) << 6) | ((bank as u32 & 0x1F) << 22);
        let w2 = 5u32 << 9; // width = B64
        [pt_w0(0xAB9, udst & 0x3F, 63), w1, w2, 0]
    }
    const fn enc_ampere_mov32i(dst: u8, imm: u32) -> [u32; 4] {
        [pt_w0(0x802, dst, 0), imm, 0xF << 8, 0]
    }
    const fn enc_stg_uniform_b32(idx_reg: u8, data_reg: u8, base_ur: u8, off24: i32) -> [u32; 4] {
        let off = off24.cast_unsigned() & 0xFF_FFFF;
        let w1 = (data_reg as u32) | (off << 8);
        let w2 = (base_ur as u32 & 0x3F) | (1 << 8) | (4 << 9) | (1 << 27);
        [pt_w0(0x986, 0, idx_reg), w1, w2, 0]
    }
    const fn enc_ampere_exit() -> [u32; 4] {
        [pt_w0(0x94D, 0, 0), 0, 7 << 23, 0]
    }

    // Ampere VS that writes 0xDEAD_BEEF to SSBO at c[0][0x00] and exits, paired with EXIT FS.
    let vs_hdr = MaxwellHeader::synthetic_vertex(&[], 0xF, &[]);
    let mut vs_code = vs_hdr.to_vec();
    vs_code.resize(128, 0);
    vs_code.extend_from_slice(&pack_instructions(&[
        enc_uldc64(0, 0, 0x00),
        enc_ampere_mov32i(4, 0xDEAD_BEEF),
        enc_stg_uniform_b32(255, 4, 0, 0),
        enc_ampere_exit(),
    ]));
    let fs_hdr = MaxwellHeader::synthetic_fragment(&[], 0xF, false);
    let mut fs_code = fs_hdr.to_vec();
    fs_code.resize(128, 0);
    fs_code.extend_from_slice(&pack_instructions(&[enc_ampere_exit()]));

    for mode in [GpuResidencyMode::Exact, GpuResidencyMode::Resident] {
        let mut bus = ResidentTestBus::new(0xF_0000_0000);
        let vs_va = 0x10_0000u64;
        let fs_va = 0x11_0000u64;
        let cb0_va = 0x12_0000u64;
        let ssbo_va = 0x13_0000u64;
        let vbuf_va = 0x14_0000u64;
        bus.inner.write_bytes(vs_va, &vs_code);
        bus.inner.write_bytes(fs_va, &fs_code);
        bus.inner.map_zero(cb0_va, 64);
        bus.inner.write_bytes(cb0_va, &ssbo_va.to_le_bytes());
        bus.inner.map_zero(ssbo_va, 64);
        bus.inner.map_zero(vbuf_va, 64);

        let dummy_rt = Maxwell3dRenderTarget {
            layer_stride: 0,
            is_volume: false,
            slot: 0,
            address: GpuVAddr::new(0x20_0000),
            width: 16,
            height: 4,
            depth: 1,
            format: 0xD5,
            layout: Maxwell3dSurfaceLayout::Linear,
            range: GpuVAddrRange::new(GpuVAddr::new(0x20_0000), ByteLen::new(64)).unwrap(),
        };
        let mut cmd = sample_draw_snapshot(dummy_rt);
        // Targetless draw: NO color RTs AND NO ZETA!
        cmd.rt0 = None;
        cmd.render_targets.clear();
        cmd.zeta = None;
        cmd.rasterize_enable = false; // also exercises rasterizer discard with 0 targets
        cmd.viewport.clip.width = 0;
        cmd.viewport.clip.height = 0;
        cmd.surface_clip.width = 0;
        cmd.surface_clip.height = 0;
        cmd.vertex_program = Maxwell3dShaderProgramSnapshot {
            enabled: true,
            offset: 0,
            gpu_va: GpuVAddr::new(vs_va),
        };
        cmd.fragment_program = Maxwell3dShaderProgramSnapshot {
            enabled: true,
            offset: 0,
            gpu_va: GpuVAddr::new(fs_va),
        };
        cmd.const_buffers[0][0] = Some(Maxwell3dConstBufferBinding {
            address: GpuVAddr::new(cb0_va),
            size: 64,
        });
        cmd.vertex_streams = Vec::new();
        cmd.vertex_attribs = Vec::new();
        cmd.vertex_count = 3;
        cmd.is_ampere_shader = true;

        let mut sink = VkMaxwell3dSink::new(VkMaxwell3dSinkConfig {
            residency_mode: mode,
            validation: true,
            ..VkMaxwell3dSinkConfig::default()
        });
        sink.draw(&cmd, &mut bus).unwrap();
        assert_eq!(
            bus.inner.read_bytes(ssbo_va, 4),
            0xDEAD_BEEFu32.to_le_bytes(),
            "mode={mode:?} targetless draw must execute VS SSBO writeback"
        );

        // Also verify targetless draw WITH rasterization enabled + valid viewport clip!
        bus.inner.write_bytes(ssbo_va, &0u32.to_le_bytes());
        cmd.rasterize_enable = true;
        cmd.viewport.clip.width = 8;
        cmd.viewport.clip.height = 8;
        sink.draw(&cmd, &mut bus).unwrap();
        assert_eq!(
            bus.inner.read_bytes(ssbo_va, 4),
            0xDEAD_BEEFu32.to_le_bytes(),
            "mode={mode:?} targetless rasterized draw must succeed"
        );

        let report = sink.finish().unwrap();
        assert_eq!(report.error_count, 0, "{mode:?}: {:?}", report.messages);
        assert_eq!(report.warning_count, 0, "{mode:?}: {:?}", report.messages);
    }
}

#[test]
fn probe25_tic_formats_z32_x24s8_x8b8g8r8_uint_and_diag_logging() {
    use viberden_hw_spec::maxwell::TicDescriptor;
    let mut bus = SparseBus::default();
    let tex_va = 0x40_0000u64;
    bus.map_zero(tex_va, 0x2000);

    // Write 2x2 Z32_X24S8 (0x30) pitch texels: f32 depth [0.25, 0.5, 0.75, 1.0] + stencil bytes.
    let depths = [0.25f32, 0.5, 0.75, 1.0];
    let mut row0 = Vec::new();
    for &d in &depths[0..2] {
        row0.extend_from_slice(&d.to_le_bytes());
        row0.extend_from_slice(&[0xAB, 0, 0, 0]);
    }
    let mut row1 = Vec::new();
    for &d in &depths[2..4] {
        row1.extend_from_slice(&d.to_le_bytes());
        row1.extend_from_slice(&[0xCD, 0, 0, 0]);
    }
    bus.write_bytes(tex_va, &row0);
    bus.write_bytes(tex_va + 32, &row1);

    let make_pitch_tic = |fmt_raw: u32, comp0: u32, comp1: u32, comp2: u32, comp3: u32| {
        let mut w = [0u32; 8];
        w[0] = (fmt_raw & 0x7F)
            | (comp0 << 7)
            | (comp1 << 10)
            | (comp2 << 13)
            | (comp3 << 16)
            | (2 << 19)
            | (3 << 22)
            | (4 << 25)
            | (5 << 28);
        w[1] = u32::try_from(tex_va & 0xFFFF_FFFF).unwrap();
        w[2] = ((tex_va >> 32) as u32 & 0xFFFF) | (2 << 21); // Pitch (2)
        w[3] = 1; // pitch = 1 * 32 = 32 bytes
        w[4] = 1 | (1 << 23); // width - 1 = 1 (2 px), Texture2D (1)
        w[5] = 1 | (1 << 31); // height - 1 = 1 (2 px), normalized_coords = true
        TicDescriptor::decode(w).unwrap()
    };

    // Z32_X24S8 (0x30) and R32B24G8 (0x05): compact 8 B/texel -> 4 B/texel D32_SFLOAT.
    for raw in [0x30u32, 0x05u32] {
        let tic = make_pitch_tic(raw, 7, 4, 2, 2); // Float, Uint, Unorm, Unorm
        let dec = read_tic_texture_data_with_gob_swap_diag(&tic, false, &mut bus, None).unwrap();
        assert_eq!(dec.vk_format, vk::Format::D32_SFLOAT);
        assert_eq!(dec.aspect, vk::ImageAspectFlags::DEPTH);
        assert_eq!(dec.pixels.len(), 16);
        for (i, &expected) in depths.iter().enumerate() {
            let got = f32::from_le_bytes(dec.pixels[i * 4..(i + 1) * 4].try_into().unwrap());
            assert_eq!(got.to_bits(), expected.to_bits());
        }
    }

    // X8B8G8R8 (0x07) UNORM + A8B8G8R8 (0x08) UINT.
    let tic_x8 = make_pitch_tic(0x07, 2, 2, 2, 2);
    let dec_x8 = read_tic_texture_data_with_gob_swap_diag(&tic_x8, false, &mut bus, None).unwrap();
    assert_eq!(dec_x8.vk_format, vk::Format::R8G8B8A8_UNORM);
    let tic_uint = make_pitch_tic(0x08, 4, 4, 4, 4); // UINT
    let dec_uint =
        read_tic_texture_data_with_gob_swap_diag(&tic_uint, false, &mut bus, None).unwrap();
    assert_eq!(dec_uint.vk_format, vk::Format::R8G8B8A8_UINT);

    // Unknown TIC format (0x3F) fails closed AND records full diagnostic into `last_vk_error`.
    let tic_unknown = make_pitch_tic(0x3F, 2, 2, 2, 2);
    let mut diag: Option<String> = None;
    let Err(err) =
        read_tic_texture_data_with_gob_swap_diag(&tic_unknown, false, &mut bus, Some(&mut diag))
    else {
        panic!("unknown TIC format 0x3F must fail closed");
    };
    assert_eq!(
        err,
        GpuExecError::UnsupportedOp {
            op: "maxwell3d_tic_format"
        }
    );
    let msg = diag.expect("unknown TIC format must populate diagnostic");
    assert!(msg.contains("raw=0x3f"), "unexpected diag: {msg}");
    assert!(msg.contains("components="), "unexpected diag: {msg}");
}

#[test]
fn probe25_3d_greedy_ssbo_tail_trim_overcap_and_cross_class() {
    let mut bus = SparseBus::default();
    let mk_range = |va: u64, len: u64| {
        viberden_gpu_core::GpuVAddrRange::new(GpuVAddr::new(va), ByteLen::new(len)).unwrap()
    };
    let va0 = 0x2000_0000u64;
    let va1 = va0 + 10 * 1024 * 1024;
    let acc = StageSsboAcc {
        dirty_spans: Vec::new(),
        null_slices: Vec::new(),
        slices: vec![
            (
                ShaderStage::Fragment,
                40,
                vec![0u8; 16 * 1024 * 1024].into(),
            ),
            (
                ShaderStage::Fragment,
                41,
                vec![0u8; 16 * 1024 * 1024].into(),
            ),
        ],
        writebacks: vec![
            SsboWritebackEntry {
                binding: 40,
                guest_va: GpuVAddr::new(va0),
                sub_offset: 0,
                upload_logical: vec![0u8; 16 * 1024 * 1024],
            },
            SsboWritebackEntry {
                binding: 41,
                guest_va: GpuVAddr::new(va1),
                sub_offset: 0,
                upload_logical: vec![0u8; 16 * 1024 * 1024],
            },
        ],
        ranges: vec![
            (mk_range(va0, 16 * 1024 * 1024), true),
            (mk_range(va1, 16 * 1024 * 1024), true),
        ],
        min_ends: vec![va0 + 128, va1 + 128],
        any_cap_hit: true,
        probed_bytes: 32 * 1024 * 1024,
    };
    let mut diag = None;
    let mut fetched =
        super::ssbos::coalesce_overlapping_va_ssbos(acc, &mut bus, Some(&mut diag)).unwrap();
    assert!(diag.is_none());
    assert_eq!(fetched.shared_groups.len(), 0);
    assert_eq!(fetched.slices.len(), 2);
    assert_eq!(fetched.ranges[0].0.len().get(), 10 * 1024 * 1024);

    // Trim greedy SSBO 1 tail before an adjacent storage image at va1 + 0x400 (>= min_end).
    let img_r = mk_range(va1 + 0x400, 0x200);
    trim_greedy_draw_ssbos_against_non_ssbos(&mut fetched, &[img_r]);
    assert_eq!(fetched.ranges[1].0.len().get(), 0x400);
    let mut rejects = 0u64;
    assert!(
        check_cross_class_storage_image_aliases_with_extra_tex(
            &[(img_r, true)],
            &fetched.ranges,
            &[],
            &[],
            &[],
            None,
            &bus,
            &mut rejects,
            Some(&mut diag),
        )
        .is_ok()
    );
    assert_eq!(rejects, 0);

    // Genuine overlap inside min_end (va1 + 32 < va1 + 128) is NOT trimmed and fails closed.
    let bad_img_r = mk_range(va1 + 32, 0x200);
    trim_greedy_draw_ssbos_against_non_ssbos(&mut fetched, &[bad_img_r]);
    let err = check_cross_class_storage_image_aliases_with_extra_tex(
        &[(bad_img_r, false)],
        &fetched.ranges,
        &[],
        &[],
        &[],
        None,
        &bus,
        &mut rejects,
        Some(&mut diag),
    )
    .unwrap_err();
    assert_eq!(
        err,
        GpuExecError::UnsupportedOp {
            op: "maxwell3d_ssbo_overlapping_writable_alias"
        }
    );
    assert_eq!(rejects, 1);
    assert!(
        diag.as_deref()
            .is_some_and(|m| m.contains("storage_image="))
    );
}

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "verifies 1D/1DArray/2DArray/3D/sRGB-twin graphics storage images and Buffer1D fail-closed diagnostics"
)]
fn probe26_graphics_storage_image_non_2d_dims_and_srgb_linear_twin() {
    use viberden_shader::ir::{
        StorageImageBinding, StorageImageDim, StorageImageFormat, StorageImageHandle,
    };

    let mut bus = SparseBus::default();
    let tic_pool_va = 0x2_0000u64;
    let cb_va = 0x3_0000u64;
    let img_va = 0x10_0000u64;
    bus.map_zero(img_va, 0x8000);

    let write_bl_tic = |bus: &mut SparseBus,
                        slot: u32,
                        fmt_raw: u32,
                        comp: u32,
                        srgb: bool,
                        w: u32,
                        h: u32,
                        d: u32,
                        tex_type: u32| {
        let mut words = [0u32; 8];
        words[0] = (fmt_raw & 0x7F)
            | (comp << 7)
            | (comp << 10)
            | (comp << 13)
            | (comp << 16)
            | (2 << 19)
            | (3 << 22)
            | (4 << 25)
            | (5 << 28);
        words[1] = u32::try_from(img_va & 0xFFFF_FFFF).unwrap();
        words[2] = 3 << 21; // BlockLinear (3)
        words[3] = 0; // block_size_log2 = [0, 0, 0]
        words[4] = (w - 1) | (u32::from(srgb) << 22) | ((tex_type & 0xF) << 23);
        words[5] = (h - 1) | ((d - 1) << 16) | (1 << 31);
        let mut raw = [0u8; 32];
        for (i, word) in words.iter().enumerate() {
            raw[i * 4..(i + 1) * 4].copy_from_slice(&word.to_le_bytes());
        }
        bus.write_bytes(tic_pool_va + u64::from(slot) * 32, &raw);
    };

    // 0: 1D (tex_type=0) RGBA8
    write_bl_tic(&mut bus, 0, 0x08, 2, false, 4, 1, 1, 0);
    // 1: 1DArray (tex_type=4) RGBA8, 2 layers
    write_bl_tic(&mut bus, 1, 0x08, 2, false, 4, 1, 2, 4);
    // 2: 2DArray (tex_type=5) B10G11R11 Float, 2 layers
    write_bl_tic(&mut bus, 2, 0x21, 7, false, 2, 2, 2, 5);
    // 3: 3D (tex_type=2) R16 Float, depth=2
    write_bl_tic(&mut bus, 3, 0x1B, 7, false, 2, 2, 2, 2);
    // 4: 2D (tex_type=1) A8B8G8R8 sRGB -> linear R8G8B8A8_UNORM
    write_bl_tic(&mut bus, 4, 0x08, 2, true, 2, 2, 1, 1);

    let mut cb_bytes = Vec::new();
    for slot in 0u32..5 {
        cb_bytes.extend_from_slice(&slot.to_le_bytes());
    }
    bus.write_bytes(cb_va, &cb_bytes);

    let dummy_rt = Maxwell3dRenderTarget {
        layer_stride: 0,
        is_volume: false,
        slot: 0,
        address: GpuVAddr::new(0x50_0000),
        width: 16,
        height: 4,
        depth: 1,
        format: 0xD5,
        layout: Maxwell3dSurfaceLayout::Linear,
        range: GpuVAddrRange::new(GpuVAddr::new(0x50_0000), ByteLen::new(64)).unwrap(),
    };
    let mut cmd = sample_draw_snapshot(dummy_rt);
    cmd.tic_pool = Maxwell3dDescriptorPool {
        address: GpuVAddr::new(tic_pool_va),
        limit: 8,
    };
    cmd.const_buffers[BIND_GROUP_STAGE_FRAGMENT][0] = Some(Maxwell3dConstBufferBinding {
        address: GpuVAddr::new(cb_va),
        size: 64,
    });

    let bindings = [
        StorageImageBinding {
            binding: 224,
            handle: StorageImageHandle {
                cbuf_binding: Some(0),
                cbuf_byte_offset: 0,
            },
            dim: StorageImageDim::Dim1D,
            format: StorageImageFormat::Rgba8,
            readable: true,
            writable: true,
        },
        StorageImageBinding {
            binding: 225,
            handle: StorageImageHandle {
                cbuf_binding: Some(0),
                cbuf_byte_offset: 4,
            },
            dim: StorageImageDim::Array1D,
            format: StorageImageFormat::Rgba8,
            readable: true,
            writable: true,
        },
        StorageImageBinding {
            binding: 226,
            handle: StorageImageHandle {
                cbuf_binding: Some(0),
                cbuf_byte_offset: 8,
            },
            dim: StorageImageDim::Array2D,
            format: StorageImageFormat::Unknown,
            readable: true,
            writable: true,
        },
        StorageImageBinding {
            binding: 227,
            handle: StorageImageHandle {
                cbuf_binding: Some(0),
                cbuf_byte_offset: 12,
            },
            dim: StorageImageDim::Dim3D,
            format: StorageImageFormat::Unknown,
            readable: true,
            writable: true,
        },
        StorageImageBinding {
            binding: 228,
            handle: StorageImageHandle {
                cbuf_binding: Some(0),
                cbuf_byte_offset: 16,
            },
            dim: StorageImageDim::Dim2D,
            format: StorageImageFormat::Unknown,
            readable: true,
            writable: true,
        },
    ];

    let mut diag = None;
    let (images, writebacks, _) = fetch_all_draw_storage_images_with_gob_swap(
        &[],
        &bindings,
        None,
        &cmd,
        false,
        true,
        &mut bus,
        Some(&mut diag),
    )
    .unwrap();
    assert!(diag.is_none());
    assert_eq!(images.len(), 5);
    assert_eq!(writebacks.len(), 5);
    assert_eq!(
        (
            images[0].target,
            images[0].width,
            images[0].height,
            images[0].depth,
            images[0].array_layers
        ),
        (TexTarget::Color1D, 4, 1, 1, 1)
    );
    assert_eq!(
        (
            images[1].target,
            images[1].width,
            images[1].height,
            images[1].depth,
            images[1].array_layers
        ),
        (TexTarget::ColorArray1D, 4, 1, 1, 2)
    );
    assert_eq!(
        (
            images[2].target,
            images[2].vk_format,
            images[2].array_layers,
            images[2].pixels.len()
        ),
        (
            TexTarget::ColorArray2D,
            vk::Format::B10G11R11_UFLOAT_PACK32,
            2,
            32
        )
    );
    assert_eq!(
        (
            images[3].target,
            images[3].vk_format,
            images[3].depth,
            images[3].pixels.len()
        ),
        (TexTarget::Color3D, vk::Format::R16_SFLOAT, 2, 16)
    );
    assert_eq!(
        (images[4].target, images[4].vk_format),
        (TexTarget::Color2D, vk::Format::R8G8B8A8_UNORM)
    );

    // Buffer1D still fails closed with `maxwell3d_storage_image_dim` + diagnostic.
    let buf_img = StorageImageBinding {
        dim: StorageImageDim::Buffer1D,
        ..bindings[0]
    };
    let err = fetch_all_draw_storage_images_with_gob_swap(
        &[],
        &[buf_img],
        None,
        &cmd,
        false,
        true,
        &mut bus,
        Some(&mut diag),
    )
    .unwrap_err();
    assert_eq!(
        err,
        GpuExecError::UnsupportedOp {
            op: "maxwell3d_storage_image_dim"
        }
    );
    assert!(diag.as_deref().is_some_and(|m| m.contains("Buffer1D")));
}
