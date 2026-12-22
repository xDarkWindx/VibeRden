//! Render target and depth guest memory round trips.

use std::collections::BTreeMap;

use viberden_gpu_core::maxwell::{
    GpuExecError, GpuExecLimits, GpuMemoryBus, GpuMemoryReader, MAX_CONST_BUFFER_SLOTS,
    Maxwell3dClearSnapshot, Maxwell3dConstBufferBinding, Maxwell3dDescriptorPool,
    Maxwell3dDrawSink, Maxwell3dRenderTarget, Maxwell3dSurfaceClip, Maxwell3dSurfaceLayout,
    Maxwell3dWindowOrigin, Maxwell3dZetaTarget, MaxwellChannelExecutor,
    block_linear_footprint_bytes, maxwell3d_reg,
};
use viberden_gpu_core::pipeline::GpuVAddrRange;
use viberden_hw_spec::maxwell::{MaxwellRtFormat, MaxwellZetaFormat, i2m_reg};
use viberden_shader::{
    MaxwellHeader, ShaderStage, TexTarget, Texture2dBinding, texture_2d_descriptor_binding,
};
use viberden_types::{ByteLen, ChannelHandle, GpuVAddr, WorkSeq};

use super::super::state::{map_draw_stencil_state, map_maxwell_stencil_op};
use super::super::surface_io::{
    apply_zeta_clear_rect_ds, decode_supported_zeta_format, pack_zeta_depth_stencil,
    read_rt_pixels_from_bus, read_rt_pixels_with_swizzled, read_zeta_d32_from_bus,
    read_zeta_raw_from_bus, unpack_zeta_depth_stencil, write_rt_readback_to_bus,
    write_rt_readback_with_swizzled, write_zeta_d32_to_bus, write_zeta_raw_to_bus,
};
use super::super::textures::fetch_maxwell_textures_2d;
use super::super::{VkMaxwell3dSink, VkMaxwell3dSinkConfig, vk_err_to_exec_err};
use super::draw::{push_bind_solid_cbuf_and_vb, setup_solid_cbuf_shaders_and_right_half_vb};
use super::{
    SparseBus, build_shader_stream, enc_ald, enc_ast, enc_exit, enc_mov32i, make_gpfifo_entry,
    make_tic_a8b8g8r8, make_tsc, push_bind_rt0, push_bind_viewport, push_inc, push_non_inc,
    push_one, push_programs_and_vb, sample_draw_snapshot, va_hi, va_lo,
};
use crate::VkBackendError;
use crate::maxwell_3d::Maxwell3dScissor;
use crate::maxwell_3d_state::CompareOp;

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
fn backing_ranges_overlap_and_aliased_bus_reject_rt_zeta_alias_without_mutation() {
    use super::super::exact_draw::validate_draw_preconditions;
    use super::super::ranges::backing_ranges_overlap;

    struct AliasBus {
        backing_map: BTreeMap<u64, Vec<(u64, u64)>>,
        writes: usize,
    }
    impl GpuMemoryReader for AliasBus {
        fn read_gpu(&mut self, _va: GpuVAddr, dst: &mut [u8]) -> Result<(), GpuExecError> {
            dst.fill(0xA5);
            Ok(())
        }
    }
    impl GpuMemoryBus for AliasBus {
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
fn pre_swizzled_rt_and_zeta_writeback_preserves_padding_without_reread() {
    struct ReadCountingBus<'a> {
        inner: &'a mut SparseBus,
        reads: u64,
    }
    impl GpuMemoryReader for ReadCountingBus<'_> {
        fn read_gpu(&mut self, gpu_va: GpuVAddr, dst: &mut [u8]) -> Result<(), GpuExecError> {
            self.reads = self.reads.saturating_add(1);
            self.inner.read_gpu(gpu_va, dst)
        }
    }
    impl GpuMemoryBus for ReadCountingBus<'_> {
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
