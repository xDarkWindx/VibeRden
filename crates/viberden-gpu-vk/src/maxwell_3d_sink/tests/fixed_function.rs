//! Rasterizer, blend and depth features of exact draws.

use viberden_gpu_core::maxwell::{
    GpuExecError, GpuExecLimits, Maxwell3dDrawSink, Maxwell3dIndexBufferSnapshot,
    Maxwell3dRenderTarget, Maxwell3dSurfaceLayout, Maxwell3dVertexAttrib, Maxwell3dVertexStream,
    MaxwellChannelExecutor, maxwell3d_reg,
};
use viberden_gpu_core::pipeline::GpuVAddrRange;
use viberden_policy::PolicySet;
use viberden_shader::{MaxwellHeader, PixelImap};
use viberden_types::{ByteLen, ChannelHandle, GpuVAddr, WorkSeq};

use super::super::{VkMaxwell3dSink, VkMaxwell3dSinkConfig};
use super::{
    PRED_PT, ResidentTestBus, SparseBus, build_shader_stream, enc_ald, enc_ast, enc_exit, enc_ipa,
    enc_mov32i, make_gpfifo_entry, push_bind_rt0, push_bind_viewport, push_inc, push_one,
    push_programs_and_vb, sample_draw_snapshot,
};
use crate::maxwell_3d_state::f32_to_z24;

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
    let builds = std::sync::Arc::<crate::ShaderBuildCounters>::default();
    let mut sink = VkMaxwell3dSink::new(VkMaxwell3dSinkConfig {
        validation: true,
        shader_builds: std::sync::Arc::clone(&builds),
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

    // 5) and 6) The limits belong to the draw, not to the pipeline: moving them changes what
    // passes and builds nothing.
    let built = builds.snapshot().built;
    for (seq, lo, hi, want) in [
        (5u64, 0.625_f32, 0.875_f32, [0, 0, 255, 255]),
        (6, 0.4375, 0.5625, accepted),
    ] {
        let mut pb = Vec::new();
        push_one(&mut pb, maxwell3d_reg::CLEAR_SURFACE, 0x3C);
        push_inc(
            &mut pb,
            maxwell3d_reg::DEPTH_BOUNDS_BASE,
            &[lo.to_bits(), hi.to_bits()],
        );
        push_one(&mut pb, maxwell3d_reg::DRAW_BEGIN, 4);
        push_one(&mut pb, maxwell3d_reg::VERTEX_BUFFER_COUNT, 3);
        push_one(&mut pb, maxwell3d_reg::DRAW_END, 0);
        check_bounds_draw(submit(seq, &pb, &mut bus));
        assert_eq!(bus.read_bytes(u64::from(rt_va), 4), want, "{lo}..{hi}");
    }
    assert_eq!(builds.snapshot().built, built);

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
fn rtx_w19_polygon_offset_primitive_restart_and_logic_op() {
    draw_two_triangles_across_a_restart(5, 0xFFFF, &[0, 1, 2, 0xFFFF, 3, 4, 5]);
}

#[test]
fn a_restart_drops_the_triangle_a_list_leaves_unfinished() {
    draw_two_triangles_across_a_restart(4, 0xFFFF, &[0, 1, 2, 5, 0xFFFF, 3, 4, 5]);
}

#[test]
fn a_draw_restarts_at_the_index_the_guest_chose() {
    draw_two_triangles_across_a_restart(5, 7, &[0, 1, 2, 7, 3, 4, 5]);
    draw_two_triangles_across_a_restart(4, 7, &[0, 1, 2, 5, 7, 3, 4, 5]);
}

fn draw_two_triangles_across_a_restart(topology: u32, restart_index: u32, indices: &[u16]) {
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
    let index_count = u32::try_from(indices.len()).unwrap();
    let indices: Vec<u8> = indices.iter().flat_map(|i| i.to_le_bytes()).collect();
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
    // Also enable LOGIC_OP Xor (red XOR blue = magenta with alpha 0) and PRIMITIVE_RESTART!
    push_one(&mut pb, maxwell3d_reg::DEPTH_TEST_ENABLE, 1);
    push_one(&mut pb, maxwell3d_reg::DEPTH_TEST_FUNC, 0x201);
    push_one(&mut pb, maxwell3d_reg::POLYGON_OFFSET_FILL_ENABLE, 1);
    push_one(&mut pb, maxwell3d_reg::DEPTH_BIAS, (-200.0_f32).to_bits());
    push_one(&mut pb, maxwell3d_reg::LOGIC_OP_ENABLE, 1);
    push_one(&mut pb, maxwell3d_reg::LOGIC_OP_FUNC, 0x1506); // Xor
    push_one(&mut pb, maxwell3d_reg::PRIMITIVE_RESTART_ENABLE, 1);
    push_one(
        &mut pb,
        maxwell3d_reg::PRIMITIVE_RESTART_INDEX,
        restart_index,
    );
    // Index format 1 = U16.
    push_inc(
        &mut pb,
        maxwell3d_reg::INDEX_BUFFER_BASE,
        &[0, ib_va, 0, ib_va + index_count * 2 - 1, 1, 0, index_count],
    );
    push_one(&mut pb, maxwell3d_reg::DRAW_BEGIN, topology);
    push_one(&mut pb, maxwell3d_reg::INDEX_BUFFER_COUNT, index_count);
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

pub(super) fn build_user_clip_test_pb(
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
