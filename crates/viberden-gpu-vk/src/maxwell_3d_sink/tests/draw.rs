//! Exact draws and worker lifetime.

use std::sync::atomic::Ordering;

use ash::vk;
use viberden_gpu_core::maxwell::{
    DEFAULT_MAX_SURFACE_BYTES, GpuExecError, GpuExecLimits, MAX_CONST_BUFFER_SLOTS,
    Maxwell3dBlendState, Maxwell3dClearSnapshot, Maxwell3dConstBufferBinding,
    Maxwell3dDescriptorPool, Maxwell3dDrawSink, Maxwell3dIndexBufferSnapshot,
    Maxwell3dRenderTarget, Maxwell3dScissor as CoreScissor, Maxwell3dSurfaceClip,
    Maxwell3dSurfaceLayout, Maxwell3dViewport as CoreViewport, Maxwell3dViewportSnapshot,
    Maxwell3dWindowOrigin, Maxwell3dWindowOriginMode, Maxwell3dZetaTarget, MaxwellChannelExecutor,
    block_linear_footprint_bytes, maxwell3d_reg, swizzle_subrect, unswizzle_subrect,
};
use viberden_gpu_core::pipeline::GpuVAddrRange;
use viberden_hw_spec::maxwell::{MaxwellRtFormat, MaxwellZetaFormat, i2m_reg};
use viberden_policy::GpuResidencyMode;
use viberden_session::ResolutionScale;
use viberden_shader::frontend::maxwell::pack_bundles;
use viberden_shader::{
    CbufBinding, MAX_SSBO_BIND_RANGE, MaxwellHeader, PixelImap, ShaderStage, TexTarget,
    Texture2dBinding, texture_2d_descriptor_binding,
};
use viberden_types::{ByteLen, ChannelHandle, GpuVAddr, WorkSeq};

use super::super::cbufs::fetch_stage_cbufs;
use super::super::exact_draw::validate_draw_preconditions;
use super::super::geometry::resolve_worker_draw_kind;
use super::super::shader_code::{
    MAX_SHADER_CODE_BYTES, fetch_maxwell_shader_bytecode, forward_branch_target,
};
use super::super::ssbos::{SsboWritebackEntry, StageSsboAcc, validate_coalesced_ssbo_span};
use super::super::state::{
    map_draw_blend_state, map_draw_scissor, map_maxwell_topology, map_maxwell_viewport,
};
use super::super::surface_io::{read_rt_pixels_from_bus, rt_pixel_width_and_format};
use super::super::textures::{common_sample_grid, fetch_maxwell_textures_2d};
use super::super::tic::check_surface_limit;
use super::super::translate::passthrough_words;
use super::super::worker::{
    OwnedSharedSsboGroup, WorkerDrawKind, WorkerHandle, map_worker_shared_ssbos, worker_tess_stages,
};
use super::super::{VkMaxwell3dSink, VkMaxwell3dSinkConfig, vk_err_to_exec_err};
use super::fixed_function::build_user_clip_test_pb;
use super::{
    PRED_PT, ResidentTestBus, SparseBus, bl_full_rect, build_shader_stream, enc_ald, enc_ast,
    enc_bra, enc_exit, enc_ipa, enc_ldc_b32, enc_mov32i, enc_nop, enc_texs_rgba_2d, encode_f32s,
    encode_vertex_attrib, make_gpfifo_entry, make_tic_a8b8g8r8, make_tsc, push_bind_rt0,
    push_bind_viewport, push_inc, push_non_inc, push_one, push_programs_and_vb,
    sample_draw_snapshot, va_hi, va_lo,
};
use crate::VkBackendError;
use crate::maxwell_3d::{Maxwell3dScissor, Maxwell3dTopology, Maxwell3dVertexFormat};
use crate::maxwell_3d_state::{ListRestart, SampleGrid};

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

pub(super) fn setup_texs_depth_blend_bus(bus: &mut SparseBus, w: u32, h: u32) -> (usize, usize) {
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
    // sparse TICs decode via zero-filled unmapped reads.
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

    // A multisampled texture is the grid of its samples, whether or not the shader names one.
    let mut msaa_tic = make_tic_a8b8g8r8(tex_va, 4, 2, false, 32, 1);
    msaa_tic[7] |= 1 << 8; // Msaa2x1
    bus.write_words(header_va, &msaa_tic);
    let read_msaa = |target, query_only, bus: &mut SparseBus| {
        fetch_maxwell_textures_2d(
            ShaderStage::Fragment,
            &[Texture2dBinding {
                binding: b0,
                cbuf_binding: None,
                cbuf_byte_offset: 0,
                target,
                query_only,
            }],
            &cbufs,
            0,
            false,
            header_pool,
            sampler_pool,
            bus,
        )
        .map(|textures| {
            let tex = &textures[0];
            (tex.target, tex.width, tex.height, tex.sample_grid)
        })
    };
    let two_across = Some(SampleGrid([2, 1]));
    for query_only in [false, true] {
        for (shader, bound, sample_grid) in [
            (TexTarget::Color2D, TexTarget::Color2D, None),
            (TexTarget::Color2DMs, TexTarget::Color2D, two_across),
            (
                TexTarget::ColorArray2DMs,
                TexTarget::ColorArray2D,
                two_across,
            ),
        ] {
            assert_eq!(
                read_msaa(shader, query_only, &mut bus),
                Ok((bound, 8, 2, sample_grid))
            );
        }
    }
    // Sampler coordinates in pixels do not fit the grid; a fetch of a sample has none.
    msaa_tic[5] &= !(1 << 31);
    bus.write_words(header_va, &msaa_tic);
    assert_eq!(
        read_msaa(TexTarget::Color2D, false, &mut bus),
        Err(GpuExecError::UnsupportedOp {
            op: "maxwell3d_tic_msaa_unnormalized"
        })
    );
    assert!(read_msaa(TexTarget::Color2DMs, false, &mut bus).is_ok());

    // One draw is translated for one grid; textures read otherwise do not take part.
    let four = Some(SampleGrid([2, 2]));
    assert_eq!(common_sample_grid([None, None]), Ok(None));
    assert_eq!(common_sample_grid([None, four, None, four]), Ok(four));
    assert_eq!(
        common_sample_grid([four, two_across]),
        Err(GpuExecError::UnsupportedOp {
            op: "tex_sample_grids_differ"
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
#[expect(
    clippy::too_many_lines,
    reason = "one draw after another on the same sink"
)]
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
        match resolve_worker_draw_kind(&arrays_cmd, ListRestart::default(), &mut bus).unwrap() {
            WorkerDrawKind::Arrays {
                vertex_count,
                first_vertex,
                ..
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
        match resolve_worker_draw_kind(&indexed_cmd, ListRestart::default(), &mut idx_bus).unwrap()
        {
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
    // Where the host does not restart lists, only the whole primitives of each run are left.
    let marked: [u16; 9] = [0, 1, 2, 3, 0xFFFF, 4, 5, 6, 7];
    let bytes: Vec<u8> = marked.iter().flat_map(|i| i.to_le_bytes()).collect();
    idx_bus.write_bytes(0x1000, &bytes);
    indexed_cmd.index_buffer = Some(Maxwell3dIndexBufferSnapshot {
        gpu_va: GpuVAddr::new(0x1000),
        limit: GpuVAddr::new(0x1011),
        range: GpuVAddrRange::new(GpuVAddr::new(0x1000), ByteLen::new(18)).unwrap(),
        format_bytes: 2,
        first: 0,
        count: 9,
    });
    indexed_cmd.primitive_restart.enable = true;
    indexed_cmd.primitive_restart.index = 0xFFFF;
    indexed_cmd.patch_vertices = 4;
    for (topology, expected) in [
        (0, &[0, 1, 2, 3, 4, 5, 6, 7][..]),
        (1, &[0, 1, 2, 3, 4, 5, 6, 7]),
        (4, &[0, 1, 2, 4, 5, 6]),
        (0xE, &[0, 1, 2, 3, 4, 5, 6, 7]),
    ] {
        indexed_cmd.topology = topology;
        let kind = resolve_worker_draw_kind(&indexed_cmd, ListRestart::default(), &mut idx_bus);
        let Ok(WorkerDrawKind::Indexed { indices, .. }) = kind else {
            panic!("expected Indexed draw")
        };
        let words: Vec<u32> = indices
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| u32::from_le_bytes(*c))
            .collect();
        assert_eq!(words, expected, "{topology}");
        let able = ListRestart {
            lists: true,
            patches: true,
        };
        let kind = resolve_worker_draw_kind(&indexed_cmd, able, &mut idx_bus);
        let Ok(WorkerDrawKind::Indexed { indices, .. }) = kind else {
            panic!("expected Indexed draw")
        };
        assert_eq!(indices, bytes, "{topology}");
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
    dead_sink.image.worker = Some(WorkerHandle {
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

pub(super) fn setup_solid_cbuf_shaders_and_right_half_vb(bus: &mut SparseBus) -> usize {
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

pub(super) fn push_bind_solid_cbuf_and_vb(
    pb: &mut Vec<u32>,
    cb_va: u64,
    vb_len: usize,
    color: [f32; 4],
) {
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
fn validation_enabled_and_last_vk_error_track_worker_errors_and_clear_on_success() {
    use std::sync::Arc;
    use std::sync::atomic::AtomicBool;
    use std::sync::mpsc;
    use std::thread;

    use super::super::worker::{WorkerHandle, WorkerMsg};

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
        sink.image.worker = Some(WorkerHandle {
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
        sink.image.worker = Some(WorkerHandle {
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
        sink.image.worker = Some(WorkerHandle {
            tx,
            alive: Arc::new(AtomicBool::new(false)),
            depth_reconfigures: Arc::new(std::sync::atomic::AtomicU64::new(0)),
            join: None,
        });
        sink.image.last_vk_error = None;
        sink.data.last_vk_error = None;
        assert_eq!(
            sink.draw(&draw_cmd, &mut bus),
            Err(GpuExecError::InvalidSurface("vk_worker_disconnected"))
        );
        assert_eq!(sink.last_vk_error(), Some("vk_worker_disconnected"));
    }
}

#[test]
fn shader_translate_errors_record_last_vk_error_and_rt_zeta_overlap_fails_closed() {
    use super::super::state::validate_zeta_matches;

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
    sink.image.last_vk_error = None;
    sink.data.last_vk_error = None;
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

    // The draw knows which targets it uses once it has its programs: this one writes both.
    let vs = build_shader_stream(
        MaxwellHeader::synthetic_vertex(&[(0, 0xF)], 0xF, &[]),
        &[enc_ald(0, 0x80, 3), enc_ast(0, 0x70, 3), enc_exit()],
    );
    let fs = build_shader_stream(
        MaxwellHeader::synthetic_fragment(&[], 0xFF, false),
        &[enc_exit()],
    );
    bus.write_bytes(0x5_0000, &vs);
    bus.write_bytes(0x5_1000, &fs);
    cmd.vertex_program.gpu_va = GpuVAddr::new(0x5_0000);
    cmd.fragment_program.gpu_va = GpuVAddr::new(0x5_1000);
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
fn rtx_a_pass_through_geometry_program_draws_what_the_vertex_program_wrote() {
    for (salt, mode) in [
        (0, GpuResidencyMode::Exact),
        (1, GpuResidencyMode::Resident),
    ] {
        pass_through_geometry_draws(mode, salt);
    }
}

fn pass_through_geometry_draws(residency_mode: GpuResidencyMode, salt: u32) {
    let (rt_va, prog_va, vb_va) = (0x0010_0000u64, 0x0030_0000u64, 0x0040_0000u64);
    let mut bus = ResidentTestBus::new(0x6_0000_0000);
    let mut exec = MaxwellChannelExecutor::new(
        ChannelHandle::from_raw_parts(1, 13).unwrap(),
        GpuExecLimits::default(),
    )
    .unwrap();
    let mut sink = VkMaxwell3dSink::new(VkMaxwell3dSinkConfig {
        validation: true,
        residency_mode,
        ..VkMaxwell3dSinkConfig::default()
    });
    bus.inner.map_zero(rt_va, 4 * 4 * 4);
    // A driver keeps what it compiled before, even what older versions of this code made it spoil. So
    // each run has programs of its own, with a red and a blue that differ as half floats and that 8
    // bits round to 0.
    let run = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap_or_default()
        .subsec_micros()
        ^ salt;
    let unseen = |n: u32| f32::from_bits((1.0f32 / 1024.0).to_bits() | (n << 13));
    let (red, blue) = (unseen(run % 1000), unseen(run / 1000));
    let vs = build_shader_stream(
        MaxwellHeader::synthetic_vertex(&[(0, 0xF)], 0xF, &[(0, 0xF)]),
        &[
            enc_ald(0, 0x80, 3),
            enc_ast(0, 0x70, 3),
            enc_mov32i(4, red.to_bits()),
            enc_mov32i(5, 1.0f32.to_bits()),
            enc_mov32i(6, 0.0f32.to_bits()),
            enc_mov32i(7, 1.0f32.to_bits()),
            enc_ast(4, 0x80, 3),
            enc_exit(),
        ],
    );
    let fs = build_shader_stream(
        MaxwellHeader::synthetic_fragment(
            &[(0, [viberden_shader::PixelImap::ScreenLinear; 4])],
            0xF,
            false,
        ),
        &[
            enc_mov32i(0, red.to_bits()),
            enc_ipa(1, 0x21),
            enc_mov32i(2, blue.to_bits()),
            enc_ipa(3, 0x23),
            enc_exit(),
        ],
    );
    // The program names the viewports that receive the triangle: none, then the first.
    let geometry = |mask: u32| {
        let mut header = MaxwellHeader::synthetic_geometry(
            viberden_shader::GeometryOutputTopology::TriangleStrip,
            1,
            1,
            0,
        );
        header[3] |= 1;
        build_shader_stream(
            header,
            &[enc_mov32i(1, mask), enc_ast(1, 0x3A0, 0), enc_exit()],
        )
    };
    bus.inner.write_bytes(prog_va, &vs);
    bus.inner.write_bytes(prog_va + 0x400, &fs);
    bus.inner.write_bytes(prog_va + 0x800, &geometry(0));
    bus.inner.write_bytes(prog_va + 0xC00, &geometry(1));
    let verts: Vec<u8> = [
        -1.0f32, -1.0, 0.5, 1.0, //
        3.0, -1.0, 0.5, 1.0, //
        -1.0, 3.0, 0.5, 1.0, //
    ]
    .iter()
    .flat_map(|v| v.to_le_bytes())
    .collect();
    bus.inner.write_bytes(vb_va, &verts);

    for (seq, gs_off, pixel) in [(1, 0x800, [0u8; 4]), (2, 0xC00, [0, 255, 0, 255])] {
        let mut pb = Vec::new();
        push_one(&mut pb, 0x0000, 0xB197);
        push_bind_rt0(&mut pb, rt_va, 4 * 4, 4, 0xD5, 1 << 12);
        push_bind_viewport(&mut pb, 4, 4);
        push_programs_and_vb(&mut pb, prog_va, 0, 0x400, vb_va, verts.len(), 16);
        push_inc(&mut pb, maxwell3d_reg::PIPELINES_BASE + 0x40, &[1, gs_off]);
        push_one(
            &mut pb,
            maxwell3d_reg::VERTEX_ATTRIB_FORMAT_BASE,
            (7 << 27) | (0x01 << 21),
        );
        push_one(&mut pb, maxwell3d_reg::DRAW_BEGIN, 4);
        push_one(&mut pb, maxwell3d_reg::VERTEX_BUFFER_FIRST, 0);
        push_one(&mut pb, maxwell3d_reg::VERTEX_BUFFER_COUNT, 3);
        push_one(&mut pb, maxwell3d_reg::DRAW_END, 0);
        bus.inner.write_words(0x0050_0000, &pb);
        exec.submit_gpfifo_with_3d_sink(
            WorkSeq::new(seq),
            &[make_gpfifo_entry(0x0050_0000, pb.len())],
            &mut bus,
            &mut sink,
        )
        .unwrap();
        sink.land_handle()
            .land_all_dirty_surfaces(&mut bus)
            .unwrap();
        for px in bus.inner.read_bytes(rt_va, 4 * 4 * 4).as_chunks::<4>().0 {
            assert_eq!(
                px, &pixel,
                "{residency_mode:?} program at {gs_off:#x}, run {run}"
            );
        }
    }
    assert_eq!(sink.finish().unwrap().error_count, 0);
}

#[test]
fn only_a_pass_through_program_copies_and_it_leaves_out_the_skipped_words() {
    use viberden_shader::{AttrId, AttributeWords, GeometryOutputTopology};
    let written = [AttrId::Position(0), AttrId::Generic(0, 0)];
    let mut header =
        MaxwellHeader::synthetic_geometry(GeometryOutputTopology::TriangleStrip, 3, 1, 0);
    let mut skipped = [0; 8];
    let copied = |header: [u8; 80], skipped| {
        passthrough_words(
            &build_shader_stream(header, &[enc_exit()]),
            &written,
            skipped,
        )
    };
    assert_eq!(copied(header, skipped), AttributeWords::default());
    header[3] |= 1;
    assert_eq!(copied(header, skipped), AttributeWords::of(&written));
    skipped[1] = 1; // generic 0, component 0
    assert_eq!(
        copied(header, skipped),
        AttributeWords::of(&[AttrId::Position(0)])
    );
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
#[expect(clippy::too_many_lines, reason = "covers each guard with one fixture")]
fn w26a1_d3_msaa_mode_and_patches_topology_guards() {
    use super::super::state::resolve_msaa_sample_count;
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
        keep_writes_on_gpu: false,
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
    let adj = super::super::ssbos::coalesce_overlapping_va_ssbos(adj_acc, &mut bus, None).unwrap();
    assert_eq!(adj.shared_groups.len(), 0);
    assert_eq!(adj.writebacks.len(), 2);

    // [B4]/[D5]: Aligned overlapping RO (0x1_0000..0x1_0020) + RW (0x1_0010..0x1_0030)
    // picks RW binding 11 and preserves min_logical_va = 0x1_0010 (sub_offset = 16)!
    let ro_rw_acc = StageSsboAcc {
        keep_writes_on_gpu: false,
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
    let merged =
        super::super::ssbos::coalesce_overlapping_va_ssbos(ro_rw_acc, &mut bus, None).unwrap();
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
        keep_writes_on_gpu: false,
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
        super::super::ssbos::coalesce_overlapping_va_ssbos(dual_writable_acc, &mut bus, None)
            .unwrap();
    assert_eq!(merged_rw.shared_groups.len(), 1);
    assert_eq!(merged_rw.shared_groups[0].readback_binding, 10);
    assert_eq!(merged_rw.writebacks.len(), 1);
    assert_eq!(merged_rw.writebacks[0].binding, 10);
    assert_eq!(merged_rw.writebacks[0].guest_va, GpuVAddr::new(0x1_0000));
    assert_eq!(merged_rw.writebacks[0].sub_offset, 0);
}

/// A target of 4x4 pixels with 2x2 samples each is 8x8 texels in guest memory, one per sample.
#[test]
fn rtx_a_multisampled_target_is_drawn_on_its_grid_of_samples() {
    const BLUE: [u8; 4] = [0, 0, 255, 255];
    let (rt_va, vb_va, prog_va, cmd_va) = (
        0x0010_0000u32,
        0x0014_0000u32,
        0x0018_0000u32,
        0x0020_0000u64,
    );
    let mut bus = SparseBus::default();
    bus.map_zero(u64::from(rt_va), 8 * 8 * 4);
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
    // Red and green are the position in the target, in pixels over 4. Alpha is one half.
    let read_position =
        |reg: u64, at: u64| (0xE000u64 << 48) | (at << 28) | (7u64 << 16) | (255u64 << 8) | reg;
    let quarter = |reg: u64| (0x5C68u64 << 48) | (4u64 << 20) | (7u64 << 16) | (reg << 8) | reg;
    let fs = build_shader_stream(
        MaxwellHeader::synthetic_fragment(&[], 0xF, false),
        &[
            enc_mov32i(4, 0.25_f32.to_bits()),
            read_position(0, 0x70),
            quarter(0),
            read_position(1, 0x74),
            quarter(1),
            enc_mov32i(2, 0),
            enc_mov32i(3, 0.5_f32.to_bits()),
            enc_exit(),
        ],
    );
    bus.write_bytes(u64::from(prog_va), &vs);
    bus.write_bytes(u64::from(prog_va + 0x1000), &fs);

    let mut exec = MaxwellChannelExecutor::new(
        ChannelHandle::from_raw_parts(1, 31).unwrap(),
        GpuExecLimits::default(),
    )
    .unwrap();
    let mut sink = VkMaxwell3dSink::new(VkMaxwell3dSinkConfig {
        validation: true,
        ..VkMaxwell3dSinkConfig::default()
    });
    let mut run = |bus: &mut SparseBus, seq: u64, pb: &[u32]| {
        bus.write_words(cmd_va, pb);
        exec.submit_gpfifo_with_3d_sink(
            WorkSeq::new(seq),
            &[make_gpfifo_entry(cmd_va, pb.len())],
            bus,
            &mut sink,
        )
    };
    let texels = |bus: &SparseBus| -> Vec<[u8; 4]> {
        bus.read_bytes(u64::from(rt_va), 8 * 8 * 4)
            .as_chunks()
            .0
            .to_vec()
    };
    // Middle of sample `i` along an axis: 0.25, 0.75, 1.25... pixels of 4.
    let place = |i: usize| u8::try_from((i * 2 + 1) * 255 / 16).unwrap();

    // The viewport and the scissor count pixels: columns 1 and 2 of 4 are samples 2 to 5 of 8.
    let mut pb = build_user_clip_test_pb([rt_va, vb_va, prog_va], (8, 8), 0, 0, true);
    let mut draw = pb.split_off(pb.len() - 6);
    push_one(&mut pb, maxwell3d_reg::ANTI_ALIAS_SAMPLES_MODE, 2);
    push_inc(&mut pb, maxwell3d_reg::VIEWPORT_BASE, &[4 << 16, 4 << 16]);
    push_inc(
        &mut pb,
        maxwell3d_reg::SCISSOR_BASE,
        &[1, (3 << 16) | 1, 4 << 16],
    );
    pb.append(&mut draw);
    run(&mut bus, 1, &pb).unwrap();
    for (i, texel) in texels(&bus).into_iter().enumerate() {
        let (x, y) = (i % 8, i / 8);
        if !(2..6).contains(&x) {
            assert_eq!(texel, BLUE, "({x}, {y})");
            continue;
        }
        assert!(texel[0].abs_diff(place(x)) <= 1, "({x}, {y}): {texel:?}");
        assert!(texel[1].abs_diff(place(y)) <= 1, "({x}, {y}): {texel:?}");
    }

    // Alpha to coverage: half alpha keeps two of the four samples, here the upper two.
    let mut pb = build_user_clip_test_pb([rt_va, vb_va, prog_va], (8, 8), 0, 0, true);
    let mut draw = pb.split_off(pb.len() - 6);
    push_inc(&mut pb, maxwell3d_reg::VIEWPORT_BASE, &[4 << 16, 4 << 16]);
    push_one(&mut pb, maxwell3d_reg::ANTI_ALIAS_ALPHA_CONTROL, 1);
    pb.append(&mut draw);
    run(&mut bus, 2, &pb).unwrap();
    for (i, texel) in texels(&bus).into_iter().enumerate() {
        assert_eq!(texel != BLUE, i / 8 % 2 == 0, "({}, {})", i % 8, i / 8);
    }

    // A reserved mode is refused before it draws.
    let before = texels(&bus);
    let mut pb = Vec::new();
    push_one(&mut pb, maxwell3d_reg::ANTI_ALIAS_SAMPLES_MODE, 7);
    push_one(&mut pb, maxwell3d_reg::DRAW_BEGIN, 4);
    push_one(&mut pb, maxwell3d_reg::VERTEX_BUFFER_COUNT, 3);
    push_one(&mut pb, maxwell3d_reg::DRAW_END, 0);
    assert_eq!(
        run(&mut bus, 3, &pb).unwrap_err(),
        GpuExecError::UnsupportedOp {
            op: "maxwell3d_msaa_mode_reserved",
        }
    );
    assert_eq!(texels(&bus), before);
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
#[expect(
    clippy::too_many_lines,
    reason = "one cache file goes through every state it can be found in"
)]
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

    // The pipelines also reach the disk while the session is still running.
    std::fs::remove_file(&cache_path).unwrap();
    let mut live_exec = MaxwellChannelExecutor::new(
        ChannelHandle::from_raw_parts(5, 32).unwrap(),
        GpuExecLimits::default(),
    )
    .unwrap();
    let mut live_sink = VkMaxwell3dSink::new(VkMaxwell3dSinkConfig {
        validation: true,
        pipeline_cache_path: Some(cache_path.clone()),
        pipeline_cache_save_interval: std::time::Duration::ZERO,
        ..VkMaxwell3dSinkConfig::default()
    });
    live_exec
        .submit_gpfifo_with_3d_sink(
            WorkSeq::new(1),
            &[make_gpfifo_entry(cmd_va, pb.len())],
            &mut bus,
            &mut live_sink,
        )
        .unwrap();
    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(20);
    while live_sink.pipeline_cache_saved() == 0 && std::time::Instant::now() < deadline {
        std::thread::sleep(std::time::Duration::from_millis(5));
    }
    assert_eq!(live_sink.pipeline_cache_saved(), 1);
    assert_eq!(live_sink.pipeline_cache_save_errors(), 0);
    assert!(cache_path.is_file());
    live_sink.shutdown_worker();
    assert_eq!(live_sink.pipeline_cache_saved(), 2);
    // What only the worker held is gone, so another submit may not go on without it.
    let after_shutdown = live_exec.submit_gpfifo_with_3d_sink(
        WorkSeq::new(2),
        &[make_gpfifo_entry(cmd_va, pb.len())],
        &mut bus,
        &mut live_sink,
    );
    assert!(after_shutdown.is_err());
    assert_eq!(
        live_sink.last_vk_error(),
        Some("vk_worker_shut_down"),
        "no second worker"
    );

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
    let saved2 = std::sync::Arc::clone(&sink2.image.pipeline_cache_saved);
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
    let saved3 = std::sync::Arc::clone(&sink3.image.pipeline_cache_saved);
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
