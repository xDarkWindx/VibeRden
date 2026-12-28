//! Constant and storage buffers.

use viberden_gpu_core::maxwell::{
    GpuExecError, GpuExecLimits, GpuMemoryBus, GpuMemoryReader, Maxwell3dConstBufferBinding,
    Maxwell3dDrawSink, Maxwell3dRenderTarget, Maxwell3dShaderProgramSnapshot,
    Maxwell3dSurfaceLayout, MaxwellChannelExecutor, maxwell3d_reg,
};
use viberden_gpu_core::pipeline::GpuVAddrRange;
use viberden_policy::PolicySet;
use viberden_shader::{CbufBinding, MaxwellHeader, ShaderStage};
use viberden_types::{ByteLen, ChannelHandle, GpuVAddr, WorkSeq};

use super::super::cbufs::{fetch_stage_cbufs, fetch_stage_cbufs_with_counter};
use super::super::ssbos::{
    SsboWritebackEntry, StageSsboAcc, fetch_stage_ssbos, fetch_stage_ssbos_with_root_tables,
    trim_greedy_draw_ssbos_against_non_ssbos,
};
use super::super::storage_images::{
    check_cross_class_storage_image_aliases, check_cross_class_storage_image_aliases_with_extra_tex,
};
use super::super::texture_cache::DrawScratchBuffers;
use super::super::tic::read_tic_texture_data;
use super::super::{VkMaxwell3dSink, VkMaxwell3dSinkConfig};
use super::{
    AliasingBus, ResidentTestBus, SparseBus, build_shader_stream, enc_ald, enc_ast, enc_exit,
    enc_mov32i, make_gpfifo_entry, make_tic_a8b8g8r8, push_bind_rt0, push_bind_viewport, push_inc,
    push_one, push_programs_and_vb, sample_draw_snapshot, va_hi, va_lo,
};
use crate::maxwell_3d::Maxwell3dTopology;
use crate::maxwell_3d_state::{ListRestart, RasterizerState};
use crate::resident_surfaces::DirtySurfaceIndex;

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
    let val_7234 = 0xDDDD_7234u32;
    let val_fffc = 0xEEEE_FFFCu32;

    bus.map_zero(cb_va, 0x1_0000);
    bus.write_words(cb_va.saturating_add(0x7234), &[val_7234]);
    bus.write_words(cb_va.saturating_add(0xFFFC), &[val_fffc]);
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
    // Case 1: bound.size = 0x5000, dynamic LDC.B32 at 0x4000 -> the word past 16 KiB.
    let c1_fs = [
        enc_mov32i(4, 0x4000),
        enc_ldc_reg(0, 4, 0, 0, 4),
        enc_mov32i(1, 0),
        enc_mov32i(2, 0),
        enc_mov32i(3, 1),
        enc_exit(),
    ];
    assert_eq!(h.run_case(1, &c1_fs, 0x5000).unwrap(), [val_page4, 0, 0, 1]);

    // Case 2: bound.size = 0x5000, dynamic LDC.B64 at 0x3FFC -> both sides of the 16 KiB line.
    let c2_fs = [
        enc_mov32i(4, 0x3FFC),
        enc_ldc_reg(0, 4, 0, 0, 5),
        enc_mov32i(2, 0),
        enc_mov32i(3, 1),
        enc_exit(),
    ];
    assert_eq!(
        h.run_case(2, &c2_fs, 0x5000).unwrap(),
        [val_straddle, val_page4, 0, 1]
    );

    // Case 3: bound.size = 0x5000, static c[0][0x10] + dynamic LDC.B32.
    let c3_fs = [
        enc_ldc_reg(0, 255, 0, 0x0010, 4),
        enc_mov32i(4, 0x3FF0),
        enc_ldc_reg(1, 4, 0, 0, 4),
        enc_mov32i(2, 0),
        enc_mov32i(3, 1),
        enc_exit(),
    ];
    assert_eq!(
        h.run_case(3, &c3_fs, 0x5000).unwrap(),
        [val_low, val_3ff0, 0, 1]
    );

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

    // Case 7: bound.size = 0x5000, static c[0][0x4000] + dynamic LDC.B32.
    assert_eq!(
        h.run_case(7, &c6_fs, 0x5000).unwrap(),
        [val_3ff0, val_page4, 0, val_page4]
    );

    // Case 8: the largest buffer. Ocarina keeps 144-byte materials in one and draws its leaves with
    // the ones past 28 KiB. The last word reads back, and one step further gives zero.
    let c8_fs = [
        enc_mov32i(4, 0x7234),
        enc_ldc_reg(0, 4, 0, 0, 4),
        enc_mov32i(5, 0xFFFC),
        enc_ldc_reg(1, 5, 0, 0, 4),
        enc_mov32i(6, 0x1_0000),
        enc_ldc_reg(2, 6, 0, 0, 4),
        enc_mov32i(3, 1),
        enc_exit(),
    ];
    assert_eq!(
        h.run_case(8, &c8_fs, 0x1_0000).unwrap(),
        [val_7234, val_fffc, 0, 1]
    );

    // Case 9: same shader, but the guest bound less: what it did not bind reads as zero.
    assert_eq!(h.run_case(9, &c8_fs, 0x7300).unwrap(), [val_7234, 0, 0, 1]);

    let report = h.sink.finish().unwrap();
    assert_eq!(report.error_count, 0);
    assert_eq!(report.warning_count, 0);
}

#[test]
fn w22b_probe_and_fetch_stage_ssbos_sub_align_and_unmapped_fail_closed() {
    use super::super::ssbos::{
        fetch_all_draw_ssbos, fetch_stage_ssbos, probe_contiguous_mapped_ssbo,
    };
    use super::super::state::resolve_draw_rasterizer_and_bias;
    use super::super::surface_io::write_draw_readbacks_to_bus;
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
        array: None,
        size_follows: false,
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
        ListRestart::default(),
    )
    .unwrap();
    assert!(rast.mandated_early_z);
}

#[test]
fn w22b_b1_device_caps_propagation_and_12k_ssbo_probe() {
    use super::super::ssbos::{fetch_all_draw_ssbos, probe_contiguous_mapped_ssbo};
    use viberden_shader::SsboBinding;
    let ssbo = SsboBinding {
        binding: viberden_shader::ssbo_descriptor_binding(ShaderStage::Fragment, 0),
        cbuf_binding: 0,
        cbuf_byte_offset: 16,
        writable: true,
        min_byte_range: 8,
        write_extent: viberden_shader::SsboWriteExtent::default(),
        array: None,
        size_follows: false,
    };
    // [B1] DeviceCaps propagation: effective_align = 32 -> guest_va 0x10010 aligns to 0x10000
    // (sub_offset = 16) and supports_buffer_f32_atomic_add = true propagates to translate_config.
    let mut sink = VkMaxwell3dSink::new(VkMaxwell3dSinkConfig::default());
    assert!(!sink.data.device_caps_synced);
    let custom_caps = viberden_shader::DeviceCaps {
        min_storage_buffer_offset_align: 32,
        supports_buffer_f32_atomic_add: true,
        supports_robust_buffer_access2: true,
        ..viberden_shader::DeviceCaps::default()
    };
    sink.apply_device_caps(custom_caps);
    assert!(sink.data.device_caps_synced);
    assert_eq!(
        sink.data
            .translate_config
            .device_caps
            .effective_ssbo_offset_align(),
        32
    );
    assert!(
        sink.data
            .translate_config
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
        sink.data
            .translate_config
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
    use super::super::ssbo_cache::{SSBO_BIND_RANGE_CAP_LOG, record_ssbo_bind_range_cap_hit};
    use super::super::ssbos::probe_contiguous_mapped_ssbo;
    struct VirtualWideBus {
        base: u64,
        len: u64,
    }
    impl GpuMemoryReader for VirtualWideBus {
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
    }
    impl GpuMemoryBus for VirtualWideBus {
        fn write_gpu(&mut self, _gpu_va: GpuVAddr, _src: &[u8]) -> Result<(), GpuExecError> {
            Ok(())
        }
        fn increment_syncpoint(&mut self, _id: u32) -> Result<(), GpuExecError> {
            Ok(())
        }
        fn gpu_ticks(&self) -> u64 {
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
        array: None,
        size_follows: false,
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
        &mut sink.data.ssbo_bind_range_cap_hits,
        &mut sink.data.ssbo_cap_logs,
    );
    assert_eq!(sink.ssbo_bind_range_cap_hits(), 0);
    record_ssbo_bind_range_cap_hit(
        true,
        &mut sink.data.ssbo_bind_range_cap_hits,
        &mut sink.data.ssbo_cap_logs,
    );
    record_ssbo_bind_range_cap_hit(
        true,
        &mut sink.data.ssbo_bind_range_cap_hits,
        &mut sink.data.ssbo_cap_logs,
    );
    assert_eq!(sink.ssbo_bind_range_cap_hits(), 2);
    assert_eq!(
        sink.ssbo_cap_logs(),
        &[String::from(SSBO_BIND_RANGE_CAP_LOG)]
    );
}

#[test]
fn a_buffer_ends_at_the_size_the_guest_declared() {
    const VA: u64 = 0x4_0000;
    let mut bus = SparseBus::default();
    bus.map_zero(VA, 0x1000);
    let mut bound = |size_follows: bool, start: u64, size: u64| {
        let ssbo = viberden_shader::SsboBinding {
            binding: 160,
            cbuf_binding: 0,
            cbuf_byte_offset: 0x10,
            min_byte_range: 16,
            writable: true,
            write_extent: viberden_shader::SsboWriteExtent::default(),
            array: None,
            size_follows,
        };
        let mut cbuf = vec![0u8; 0x10];
        cbuf.extend_from_slice(&start.to_le_bytes());
        cbuf.extend_from_slice(&size.to_le_bytes());
        let mut acc = StageSsboAcc::default();
        fetch_stage_ssbos(
            ShaderStage::Fragment,
            &[ssbo],
            &[(ShaderStage::Fragment, 0u32, cbuf)],
            16,
            &mut bus,
            &mut acc,
        )
        .unwrap();
        assert_eq!(acc.slices[0].2.len() as u64, acc.ranges[0].0.len().get());
        assert_eq!(
            acc.writebacks[0].upload_logical.len() as u64,
            acc.ranges[0].0.len().get() - start % 16
        );
        acc.ranges[0].0.len().get()
    };
    assert_eq!(bound(true, VA, 0x101), 0x104);
    // The bytes before the buffer, down to where the device can bind it, are not part of its size.
    assert_eq!(bound(true, VA + 12, 0x100), 0x10C);
    // The shader is known to read 16 bytes.
    assert_eq!(bound(true, VA, 4), 16);
    // Not a size: nothing, more than is mapped, or something else.
    for size in [0, 0x2000, 1 << 32 | 0x100] {
        assert_eq!(bound(true, VA, size), 0x1000, "{size:#x}");
    }
    assert_eq!(bound(false, VA, 0x100), 0x1000);
}

/// The size is known before the buffer is read, so the rest of its heap stays unread.
#[test]
fn a_buffer_that_a_draw_writes_is_read_up_to_its_declared_size() {
    const VA: u64 = 0x4_0000;
    struct CountingBus {
        inner: ResidentTestBus,
        read: usize,
    }
    impl GpuMemoryReader for CountingBus {
        fn read_gpu(&mut self, gpu_va: GpuVAddr, dst: &mut [u8]) -> Result<(), GpuExecError> {
            self.read += dst.len();
            self.inner.read_gpu(gpu_va, dst)
        }
    }
    impl GpuMemoryBus for CountingBus {
        fn write_gpu(&mut self, gpu_va: GpuVAddr, src: &[u8]) -> Result<(), GpuExecError> {
            self.inner.write_gpu(gpu_va, src)
        }
        fn increment_syncpoint(&mut self, id: u32) -> Result<(), GpuExecError> {
            self.inner.increment_syncpoint(id)
        }
        fn gpu_ticks(&self) -> u64 {
            self.inner.gpu_ticks()
        }
        fn resolve_gpu_physical_ranges(
            &self,
            gpu_va: GpuVAddr,
            len: ByteLen,
            out: &mut Vec<(u64, u64)>,
        ) -> Result<(), GpuExecError> {
            self.inner.resolve_gpu_physical_ranges(gpu_va, len, out)
        }
    }
    let mut bus = CountingBus {
        inner: ResidentTestBus::new(0x10_0000),
        read: 0,
    };
    bus.inner.inner.map_zero(VA, 0x4000);
    for (size, len) in [(0x100u64, 0x100usize), (0x8000, 0x4000), (0, 0x4000)] {
        let ssbo = viberden_shader::SsboBinding {
            binding: 160,
            cbuf_binding: 0,
            cbuf_byte_offset: 0,
            min_byte_range: 16,
            writable: true,
            write_extent: viberden_shader::SsboWriteExtent::default(),
            array: None,
            size_follows: true,
        };
        let cbuf = [VA.to_le_bytes(), size.to_le_bytes()].concat();
        let mut acc = StageSsboAcc::default();
        bus.read = 0;
        fetch_stage_ssbos(
            ShaderStage::Fragment,
            &[ssbo],
            &[(ShaderStage::Fragment, 0u32, cbuf)],
            16,
            &mut bus,
            &mut acc,
        )
        .unwrap();
        assert_eq!((acc.slices[0].2.len(), bus.read), (len, len), "{size:#x}");
    }
}

/// What follows a buffer may belong to a drawn surface, and so may a part of the buffer.
#[test]
fn a_drawn_surface_cuts_the_buffer_of_a_draw_only_past_its_declared_size() {
    const VA: u64 = 0x4_0000;
    let mut bus = ResidentTestBus::new(0x10_0000);
    bus.inner.map_zero(VA, 0x4000);
    let surfaces = DirtySurfaceIndex::default();
    let drawn_at = VA + bus.phys_offset + 0x1000;
    surfaces.pre_mark(1, std::sync::Arc::from([(drawn_at, 0x1000)]));
    for (size_follows, size, len) in [
        (true, 0x1800u64, 0x1800usize),
        (true, 0x800, 0x800),
        (false, 0x1800, 0x1000),
    ] {
        let ssbo = viberden_shader::SsboBinding {
            binding: 160,
            cbuf_binding: 0,
            cbuf_byte_offset: 0,
            min_byte_range: 16,
            writable: true,
            write_extent: viberden_shader::SsboWriteExtent::default(),
            array: None,
            size_follows,
        };
        let cbuf = [VA.to_le_bytes(), size.to_le_bytes()].concat();
        let mut acc = StageSsboAcc::default();
        fetch_stage_ssbos_with_root_tables(
            ShaderStage::Fragment,
            &[ssbo],
            &[(ShaderStage::Fragment, 0u32, cbuf)],
            None,
            16,
            &mut bus,
            &mut acc,
            None,
            Some(&surfaces),
            None,
        )
        .unwrap();
        assert_eq!(acc.slices[0].2.len(), len, "{size_follows} {size:#x}");
    }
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

#[test]
#[expect(clippy::too_many_lines, reason = "one buffer in every kind of overlap")]
fn w22p1_delta1_ssbo_overlapping_writable_alias_and_diff_writeback() {
    use super::super::ssbos::{diff_changed_byte_spans, fetch_all_draw_ssbos};
    use super::super::surface_io::write_draw_readbacks_to_bus;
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
                array: None,
                size_follows: false,
            },
            SsboBinding {
                binding: viberden_shader::ssbo_descriptor_binding(ShaderStage::Fragment, 1),
                cbuf_binding: 0,
                cbuf_byte_offset: 8,
                writable: w1,
                min_byte_range: 4,
                write_extent: viberden_shader::SsboWriteExtent::default(),
                array: None,
                size_follows: false,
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
    use super::super::ssbos::record_ssbo_alias_reject;
    use super::super::surface_io::write_draw_readbacks_to_bus;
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
                array: None,
                size_follows: false,
            },
            SsboBinding {
                binding: viberden_shader::ssbo_descriptor_binding(ShaderStage::Fragment, 1),
                cbuf_binding: 0,
                cbuf_byte_offset: 8,
                writable: w1,
                min_byte_range: 4,
                write_extent: viberden_shader::SsboWriteExtent::default(),
                array: None,
                size_follows: false,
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
        let err = sink.data.fetch_draw_ssbos_recorded(
            ShaderStage::Vertex,
            &[],
            &ssbo_pair(w0, w1),
            None,
            &make_cbuf(a, b),
            None,
            true,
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
        .data
        .fetch_draw_ssbos_recorded(
            ShaderStage::Vertex,
            &[],
            &ssbo_pair(true, true),
            None,
            &make_cbuf(0x1_0000, 0x1_0000),
            None,
            true,
            &mut bus,
        )
        .unwrap();
    assert_eq!(coalesced_rw.slices.len(), 0);
    assert_eq!(coalesced_rw.shared_groups.len(), 1);
    assert_eq!(coalesced_rw.shared_groups[0].members.len(), 2);
    assert_eq!(coalesced_rw.writebacks.len(), 1);
    assert_eq!(sink.ssbo_alias_rejects(), 2);

    let coalesced_rw_ro = sink
        .data
        .fetch_draw_ssbos_recorded(
            ShaderStage::Vertex,
            &[],
            &ssbo_pair(true, false),
            None,
            &make_cbuf(0x1_0000, 0x1_0004),
            None,
            true,
            &mut bus,
        )
        .unwrap();
    assert_eq!(coalesced_rw_ro.slices.len(), 0);
    assert_eq!(coalesced_rw_ro.shared_groups.len(), 1);
    assert_eq!(coalesced_rw_ro.writebacks.len(), 1);
    assert_eq!(sink.ssbo_alias_rejects(), 2);

    // 2) Physically aliased RO+RO succeeds without incrementing ssbo_alias_rejects.
    let ro_fetched = sink
        .data
        .fetch_draw_ssbos_recorded(
            ShaderStage::Vertex,
            &[],
            &ssbo_pair(false, false),
            None,
            &make_cbuf(0x1_0000, 0x5_0000),
            None,
            true,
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
        .data
        .fetch_draw_ssbos_recorded(
            ShaderStage::Vertex,
            &[],
            &both_writable,
            None,
            &make_cbuf(0x1_0000, 0x2_0000),
            None,
            true,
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
        sink.flush_dirty_ssbos(&mut bus).unwrap();
        assert_eq!(
            bus.inner.read_bytes(ssbo_va, 4),
            0xDEAD_BEEFu32.to_le_bytes(),
            "mode={mode:?} targetless draw must execute VS SSBO writeback"
        );

        // Also verify targetless draw WITH rasterization enabled + valid viewport clip!
        bus.cpu_write(ssbo_va, &0u32.to_le_bytes());
        cmd.rasterize_enable = true;
        cmd.viewport.clip.width = 8;
        cmd.viewport.clip.height = 8;
        sink.draw(&cmd, &mut bus).unwrap();
        sink.flush_dirty_ssbos(&mut bus).unwrap();
        assert_eq!(
            bus.inner.read_bytes(ssbo_va, 4),
            0xDEAD_BEEFu32.to_le_bytes(),
            "mode={mode:?} targetless rasterized draw must succeed"
        );

        // Ocarina (0400486024DEC000) leaves the pointers of optional outputs of a mesh program at
        // zero: the program runs, and what it writes there is lost.
        bus.cpu_write(cb0_va, &0u64.to_le_bytes());
        bus.cpu_write(ssbo_va, &7u32.to_le_bytes());
        sink.draw(&cmd, &mut bus).unwrap();
        sink.flush_dirty_ssbos(&mut bus).unwrap();
        assert_eq!(bus.inner.read_bytes(ssbo_va, 4), 7u32.to_le_bytes());

        let report = sink.finish().unwrap();
        assert_eq!(report.error_count, 0, "{mode:?}: {:?}", report.messages);
        assert_eq!(report.warning_count, 0, "{mode:?}: {:?}", report.messages);
    }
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
        keep_writes_on_gpu: false,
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
        super::super::ssbos::coalesce_overlapping_va_ssbos(acc, &mut bus, Some(&mut diag)).unwrap();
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

/// A storage buffer whose address is an entry of a table in GPU memory: the constant buffer holds
/// the pointer to the table. A null or unmapped pointer reads as a null buffer, as on hardware.
#[test]
fn table_entry_ssbo_address_is_read_through_the_table() {
    use super::super::ssbos::ssbo_guest_address;
    use viberden_shader::SsboBinding;

    let mut bus = SparseBus::default();
    bus.map_zero(0x2_0000, 64);
    bus.write_bytes(0x2_0018, &0x5_4320u64.to_le_bytes());
    let mut cbuf = vec![0u8; 32];
    cbuf[8..16].copy_from_slice(&0x2_0000u64.to_le_bytes());
    cbuf[16..24].copy_from_slice(&0x9_0000u64.to_le_bytes());
    let at = |cbuf_byte_offset: u32| SsboBinding {
        binding: 0,
        cbuf_binding: 0,
        cbuf_byte_offset,
        writable: false,
        min_byte_range: 4,
        write_extent: viberden_shader::SsboWriteExtent::default(),
        array: None,
        size_follows: false,
    };
    let entry = |holder| at(viberden_shader::ir::pack_table_entry(holder, 0x18).unwrap());

    // Without an entry the pointer itself is the address.
    assert_eq!(
        ssbo_guest_address(&at(8), &cbuf, None, &mut bus),
        Ok(0x2_0000)
    );
    assert_eq!(
        ssbo_guest_address(&entry(8), &cbuf, None, &mut bus),
        Ok(0x5_4320)
    );
    // The table changes while the constant buffer stays the same.
    bus.write_bytes(0x2_0018, &0x6_0000u64.to_le_bytes());
    assert_eq!(
        ssbo_guest_address(&entry(8), &cbuf, None, &mut bus),
        Ok(0x6_0000)
    );
    // Null pointer, then a pointer to unmapped memory.
    assert_eq!(ssbo_guest_address(&entry(0), &cbuf, None, &mut bus), Ok(0));
    assert_eq!(ssbo_guest_address(&entry(16), &cbuf, None, &mut bus), Ok(0));
    // The pointer lies past the end of the constant buffer.
    assert_eq!(
        ssbo_guest_address(&entry(32), &cbuf, None, &mut bus),
        Err(GpuExecError::InvalidSurface("maxwell3d_ssbo_cbuf_oob"))
    );
}

#[test]
fn land_list_words_marks_caches_used_since_sync() {
    let mut bus = SparseBus::default();
    let dst_va = 0x10_0000_u64;
    bus.write_bytes(dst_va, &0_u32.to_le_bytes());

    let mut sink = VkMaxwell3dSink::new(VkMaxwell3dSinkConfig {
        residency_mode: viberden_policy::GpuResidencyMode::Resident,
        ..VkMaxwell3dSinkConfig::default()
    });
    sink.data.caches_used_since_sync = false;
    let seq_before = sink.data.submit_seq;

    // Without cache use, sync is a no-op.
    sink.on_cpu_memory_sync();
    assert_eq!(sink.data.submit_seq, seq_before);

    // land_list_words probes ssbo_content_cache with current submit_seq; it must mark the flag
    // so the next CPU memory sync advances submit_seq before any subsequent draw reuses stale bytes.
    sink.land_list_words(GpuVAddr::new(dst_va), 0, 0, 1, &mut bus)
        .unwrap();
    assert!(sink.data.caches_used_since_sync);

    sink.on_cpu_memory_sync();
    assert_ne!(sink.data.submit_seq, seq_before);
    assert!(!sink.data.caches_used_since_sync);

    let _ = sink.finish();
}
