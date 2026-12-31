//! Texture decoding, sampling and the texture cache.

use ash::vk;
use viberden_gpu_core::maxwell::{
    GpuExecError, GpuExecLimits, GpuMemoryBus, GpuMemoryReader, MAX_CONST_BUFFER_SLOTS,
    Maxwell3dConstBufferBinding, Maxwell3dDescriptorPool, Maxwell3dRenderTarget,
    Maxwell3dSurfaceLayout, MaxwellChannelExecutor, block_linear_footprint_bytes, maxwell3d_reg,
    swizzle_subrect,
};
use viberden_gpu_core::pipeline::GpuVAddrRange;
use viberden_hw_spec::maxwell::TicDescriptor;
use viberden_shader::{
    MaxwellHeader, PixelImap, ShaderStage, TexTarget, Texture2dBinding,
    texture_2d_descriptor_binding,
};
use viberden_types::{ByteLen, ChannelHandle, GpuVAddr, WorkSeq};

use super::super::ssbos::merge_depth_fallback_logs;
use super::super::surface_io::write_rt_readback_to_bus;
use super::super::texture_cache::{
    DrawScratchBuffers, TEXTURE_VOLATILE_COOLDOWN_HITS, TEXTURE_VOLATILE_PROMOTION_THRESHOLD,
    is_cacheable_texture_footprint,
};
use super::super::textures::{
    compute_unnormalized_tex_masks, fetch_maxwell_textures_2d,
    fetch_maxwell_textures_2d_with_cache, resolve_tic_texture,
};
use super::super::tic::{
    DecodedTexture2d, MAX_CACHEABLE_TEXTURE_BYTES, TexelSource as _, TextureSnapshot,
    adjust_tile_size, build_sampler_from_tsc, ceil_div_u32, check_surface_limit,
    compute_block_linear_mip_layout, compute_tic_cache_footprint, decode_astc_2d_mip_chain,
    decode_tic_metadata_only, map_tsc_compare_op, map_tsc_max_anisotropy, read_tic_texture_data,
    read_tic_texture_data_with_gob_swap_diag, sampled_levels, tic_host_swizzle,
};
use super::super::worker::session_needs_recreate_for_samples;
use super::super::{VkMaxwell3dSink, VkMaxwell3dSinkConfig};
use super::{
    SparseBus, bl_full_rect, build_shader_stream, enc_ald, enc_ast, enc_exit, enc_ipa,
    enc_texs_rgba_2d, encode_f32s, encode_vertex_attrib, make_gpfifo_entry, make_tic_a8b8g8r8,
    make_tsc, push_bind_rt0, push_bind_viewport, push_inc, push_one, push_programs_and_vb, va_lo,
};
use crate::maxwell_3d_state::{Maxwell3dAddressMode, Maxwell3dFilter, Maxwell3dSamplerConfig};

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
fn a_replayed_read_costs_only_the_texture_that_it_read() {
    use super::super::bindless_heap::BatchTexPrepare;
    use super::super::texture_cache::TextureDecodeCache;
    /// Counts the reads that the undo journal corrected, as the bus of `ImageStage` does.
    struct ReplayBus {
        inner: SparseBus,
        replays_reads: bool,
        replays: u64,
    }
    impl GpuMemoryReader for ReplayBus {
        fn read_gpu(&mut self, gpu_va: GpuVAddr, dst: &mut [u8]) -> Result<(), GpuExecError> {
            self.replays += u64::from(self.replays_reads);
            self.inner.read_gpu(gpu_va, dst)
        }
    }
    impl GpuMemoryBus for ReplayBus {
        fn write_gpu(&mut self, gpu_va: GpuVAddr, src: &[u8]) -> Result<(), GpuExecError> {
            self.inner.write_gpu(gpu_va, src)
        }
        fn increment_syncpoint(&mut self, id: u32) -> Result<(), GpuExecError> {
            self.inner.increment_syncpoint(id)
        }
        fn gpu_ticks(&self) -> u64 {
            self.inner.gpu_ticks()
        }
        fn undo_reverts(&self) -> u64 {
            self.replays
        }
    }

    let tex_va = 0x0040_0000u64;
    let mut raw_pixels = vec![0u8; 64];
    raw_pixels[0..4].copy_from_slice(&[10, 20, 30, 255]);
    // Something else that this command read was corrected already.
    let mut bus = ReplayBus {
        inner: SparseBus::default(),
        replays_reads: false,
        replays: 3,
    };
    bus.inner.write_bytes(tex_va, &raw_pixels);
    let header_words = make_tic_a8b8g8r8(tex_va, 4, 2, false, 32, 1);
    let tic = TicDescriptor::decode(header_words).unwrap();
    let mut cache = TextureDecodeCache::default();
    let mut scratch = DrawScratchBuffers::default();
    let mut look = |cache: &mut TextureDecodeCache, bus: &mut ReplayBus| {
        let decoded = cache.get_or_decode(&tic, header_words, bus, &mut scratch);
        (decoded.unwrap().pixels[0], cache.misses, cache.hits)
    };

    // The bytes of the texture were not: it is kept as ever.
    assert_eq!(look(&mut cache, &mut bus), (10, 1, 0));
    assert_eq!(look(&mut cache, &mut bus), (10, 1, 1));

    // Bytes from the journal are those of this command only. They neither find the texture that
    // is kept nor take its place, even where they are the same.
    bus.replays_reads = true;
    assert_eq!(look(&mut cache, &mut bus), (10, 2, 1));
    raw_pixels[0] = 200;
    bus.inner.write_bytes(tex_va, &raw_pixels);
    assert_eq!(look(&mut cache, &mut bus), (200, 3, 1));

    // Once the later write is behind, what is read is what is there.
    bus.replays_reads = false;
    assert_eq!(look(&mut cache, &mut bus), (200, 4, 1));
    assert_eq!(look(&mut cache, &mut bus), (200, 4, 2));

    // The same for those that are decoded many at a time.
    let mut batch = |bus: &mut ReplayBus| {
        let prepared = cache.prepare_batch_decode(&tic, header_words, bus, false);
        match prepared.unwrap() {
            BatchTexPrepare::Hit(decoded) => Some(decoded.pixels[0]),
            BatchTexPrepare::Pending(_) => Some(0),
            BatchTexPrepare::Uncacheable => None,
        }
    };
    assert_eq!(batch(&mut bus), Some(200));
    bus.replays_reads = true;
    assert_eq!(batch(&mut bus), None);
    bus.replays_reads = false;
    raw_pixels[0] = 90;
    bus.inner.write_bytes(tex_va, &raw_pixels);
    assert_eq!(batch(&mut bus), Some(0));
}

#[test]
fn w26a1_astc_4k_budget_and_texture_decode_cache_coherency() {
    use super::super::texture_cache::TextureDecodeCache;
    use super::super::tic::{MAX_ASTC_DECODED_SURFACE_BYTES, check_astc_decoded_limit};
    use viberden_hw_spec::maxwell::TicDescriptor;
    struct CountingBus<'a> {
        inner: &'a mut SparseBus,
        reads: u64,
    }
    impl GpuMemoryReader for CountingBus<'_> {
        fn read_gpu(&mut self, gpu_va: GpuVAddr, dst: &mut [u8]) -> Result<(), GpuExecError> {
            self.reads = self.reads.saturating_add(1);
            self.inner.read_gpu(gpu_va, dst)
        }
    }
    impl GpuMemoryBus for CountingBus<'_> {
        fn write_gpu(&mut self, gpu_va: GpuVAddr, src: &[u8]) -> Result<(), GpuExecError> {
            self.inner.write_gpu(gpu_va, src)
        }
        fn increment_syncpoint(&mut self, id: u32) -> Result<(), GpuExecError> {
            self.inner.increment_syncpoint(id)
        }
        fn gpu_ticks(&self) -> u64 {
            self.inner.gpu_ticks()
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
    // Ocarina (0400486024DEC000) samples a 12288x12288 D16 shadow atlas in every world draw.
    let shadow_atlas = 12_288 * 12_288 * 2;
    assert!(is_cacheable_texture_footprint(shadow_atlas));
    assert!(check_surface_limit(shadow_atlas).is_ok());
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
    let mut snapshot = TextureSnapshot {
        base: GpuVAddr::new(0x1000),
        bytes: &[0u8; 8],
    };
    for va in [0x0FF8, 0x1006].map(GpuVAddr::new) {
        assert!(snapshot.read(va, &mut oob_dst).is_err());
        assert!(snapshot.bytes(va, 4, &mut Vec::new()).is_err());
    }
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
    sink.image.texture_cache.hits = 7;
    sink.image.texture_cache.misses = 3;
    assert_eq!(sink.texture_cache_hits(), 7);
    assert_eq!(sink.texture_cache_misses(), 3);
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
    // 2) BC1 (DXT1) on 1D texture fails closed pre-read (#280).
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
        texel_window: None,
        stage,
        slot,
        format: viberden_gpu_core::PixelFormat::Rgba8Unorm,
        width: 1,
        height: 1,
        depth: 1,
        array_layers: 1,
        view_layers: 1,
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
        sample_grid: None,
    };
    let (vs_m, fs_m) = compute_unnormalized_tex_masks(
        &[
            make_tex(ShaderStage::Vertex, 2, false),
            make_tex(ShaderStage::Vertex, 3, true),
            make_tex(ShaderStage::Fragment, 0, false),
            make_tex(ShaderStage::Fragment, 128, false),
        ],
        ShaderStage::Vertex,
    );
    assert_eq!(vs_m, 1u128 << 2);
    assert_eq!(fs_m, 1u128 << 0);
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
    impl GpuMemoryReader for EpochMockBus {
        fn read_gpu(&mut self, gpu_va: GpuVAddr, dst: &mut [u8]) -> Result<(), GpuExecError> {
            self.read_calls = self.read_calls.saturating_add(1);
            self.inner.read_gpu(gpu_va, dst)
        }
    }
    impl GpuMemoryBus for EpochMockBus {
        fn write_gpu(&mut self, gpu_va: GpuVAddr, src: &[u8]) -> Result<(), GpuExecError> {
            self.inner.write_gpu(gpu_va, src)
        }
        fn increment_syncpoint(&mut self, id: u32) -> Result<(), GpuExecError> {
            self.inner.increment_syncpoint(id)
        }
        fn gpu_ticks(&self) -> u64 {
            self.inner.gpu_ticks()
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
    let mut cache = super::super::texture_cache::TextureDecodeCache::with_residency_mode(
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
    impl GpuMemoryReader for GmmuRemapMockBus {
        fn read_gpu(&mut self, gpu_va: GpuVAddr, dst: &mut [u8]) -> Result<(), GpuExecError> {
            self.read_calls = self.read_calls.saturating_add(1);
            self.inner.read_gpu(gpu_va, dst)
        }
    }
    impl GpuMemoryBus for GmmuRemapMockBus {
        fn write_gpu(&mut self, gpu_va: GpuVAddr, src: &[u8]) -> Result<(), GpuExecError> {
            self.inner.write_gpu(gpu_va, src)
        }
        fn increment_syncpoint(&mut self, id: u32) -> Result<(), GpuExecError> {
            self.inner.increment_syncpoint(id)
        }
        fn gpu_ticks(&self) -> u64 {
            self.inner.gpu_ticks()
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
    let mut cache = super::super::texture_cache::TextureDecodeCache::with_residency_mode(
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

/// Without pages only the number of writes to its regions tells the heap of a later one.
#[test]
fn a_write_in_the_middle_of_a_read_is_not_in_the_number_that_the_heap_gets() {
    use crate::maxwell_3d_sink::racing_bus::{PAGE, RacingBus, VA};
    const LEN: usize = 6 * PAGE;
    let words = make_tic_a8b8g8r8(VA, 512, 12, false, 2048, 1);
    let tic = TicDescriptor::decode(words).unwrap();
    let mut late = 0;
    for seed in 0..600 {
        let mut bus = RacingBus::new(seed);
        // It watches nothing.
        let mut cache = super::super::texture_cache::TextureDecodeCache::with_residency_mode(
            viberden_policy::GpuResidencyMode::Exact,
        );
        let mut scratch = DrawScratchBuffers::default();
        for round in 0..20 {
            bus.race();
            let texture = (cache.get_or_decode(&tic, words, &mut bus, &mut scratch)).unwrap();
            let range =
                viberden_gpu_core::GpuVAddrRange::new(tic.address, ByteLen::new(LEN as u64));
            let range = range.unwrap();
            let watch = cache.heap_watch((0, texture.content_id), range, &bus);
            let (.., written, pages) = watch.unwrap();
            assert!(pages.is_empty());
            // The stores of other cores show in the next submission.
            if bus.settle() {
                continue;
            }
            let now = bus.region_write_epoch_for_gpu_range(range.gpu_va(), range.len());
            if now == Some(written) {
                assert!(texture.pixels[..] == bus.ram()[..LEN], "{seed} {round}");
            } else {
                late += 1;
            }
        }
    }
    assert!(late > 0, "nobody wrote");
}

/// The pages of a texture whose memory moved are others, though it still has the same bytes.
#[test]
fn a_texture_is_watched_on_the_pages_that_it_was_moved_to() {
    use viberden_types::{ContentEpoch, PageIndex};

    /// A texture on the first page of one of two regions of physical memory.
    struct MovedBus {
        inner: SparseBus,
        region: usize,
        pages: [u64; 2],
    }
    impl MovedBus {
        fn epoch_of(&self, page: PageIndex) -> ContentEpoch {
            ContentEpoch::new(self.pages[usize::try_from(page.get() >> 9).unwrap()])
        }
    }
    impl GpuMemoryReader for MovedBus {
        fn read_gpu(&mut self, gpu_va: GpuVAddr, dst: &mut [u8]) -> Result<(), GpuExecError> {
            self.inner.read_gpu(gpu_va, dst)
        }
    }
    impl GpuMemoryBus for MovedBus {
        fn write_gpu(&mut self, gpu_va: GpuVAddr, src: &[u8]) -> Result<(), GpuExecError> {
            self.inner.write_gpu(gpu_va, src)
        }
        fn increment_syncpoint(&mut self, id: u32) -> Result<(), GpuExecError> {
            self.inner.increment_syncpoint(id)
        }
        fn gpu_ticks(&self) -> u64 {
            0
        }
        fn gmmu_mapping_generation(&self) -> Option<u64> {
            Some(self.region as u64)
        }
        fn global_write_epoch(&self) -> Option<u64> {
            self.armed_invalidation_epoch()
        }
        fn armed_invalidation_epoch(&self) -> Option<u64> {
            Some(self.pages.iter().sum())
        }
        fn physical_region_armed_invalidation_epoch(&self, region_idx: usize) -> Option<u64> {
            self.pages.get(region_idx).copied()
        }
        fn arm_ro_gpu_range(
            &mut self,
            _gpu_va: GpuVAddr,
            _len: ByteLen,
        ) -> Result<Option<Vec<(PageIndex, ContentEpoch)>>, GpuExecError> {
            let page = PageIndex::new((self.region as u64) << 9);
            Ok(Some(vec![(page, self.epoch_of(page))]))
        }
        fn validate_gpu_page_epochs(&self, stamps: &[(PageIndex, ContentEpoch)]) -> bool {
            (stamps.iter()).all(|&(page, epoch)| self.epoch_of(page) == epoch)
        }
        fn validate_gpu_page_epochs_for_range(
            &self,
            _gpu_va: GpuVAddr,
            _len: ByteLen,
            stamps: &[(PageIndex, ContentEpoch)],
        ) -> bool {
            (stamps.iter()).all(|&(page, _)| page.get() >> 9 == self.region as u64)
                && self.validate_gpu_page_epochs(stamps)
        }
    }

    for are_old_pages_written in [true, false] {
        let address = 0x0040_0000_u64;
        let mut bus = MovedBus {
            inner: SparseBus::default(),
            region: 0,
            pages: [1; 2],
        };
        bus.inner.write_bytes(address, &[0x40; 64]);
        let words = make_tic_a8b8g8r8(address, 4, 2, false, 32, 1);
        let tic = TicDescriptor::decode(words).unwrap();
        let mut cache = super::super::texture_cache::TextureDecodeCache::with_residency_mode(
            viberden_policy::GpuResidencyMode::Resident,
        );
        let mut scratch = DrawScratchBuffers::default();
        let first = (cache.get_or_decode(&tic, words, &mut bus, &mut scratch)).unwrap();
        assert!(cache.validate_content_id_pages(first.content_id, &bus));

        bus.region = 1;
        let moved = (cache.get_or_decode(&tic, words, &mut bus, &mut scratch)).unwrap();
        assert_eq!(moved.content_id, first.content_id);
        // A write to the pages that it had changes nothing, one to those that it has does.
        if are_old_pages_written {
            bus.pages[0] += 1;
            assert!(cache.validate_content_id_pages(moved.content_id, &bus));
        }
        bus.pages[1] += 1;
        assert!(!cache.validate_content_id_pages(moved.content_id, &bus));
    }
}

#[test]
fn d1_pitch_texture_unmapped_tail_falls_through_to_read_tic_texture_data() {
    struct UnmappedTailArmBus {
        inner: SparseBus,
        tail_va: u64,
    }
    impl GpuMemoryReader for UnmappedTailArmBus {
        fn read_gpu(&mut self, gpu_va: GpuVAddr, dst: &mut [u8]) -> Result<(), GpuExecError> {
            self.inner.read_gpu(gpu_va, dst)
        }
    }
    impl GpuMemoryBus for UnmappedTailArmBus {
        fn write_gpu(&mut self, gpu_va: GpuVAddr, src: &[u8]) -> Result<(), GpuExecError> {
            self.inner.write_gpu(gpu_va, src)
        }
        fn increment_syncpoint(&mut self, id: u32) -> Result<(), GpuExecError> {
            self.inner.increment_syncpoint(id)
        }
        fn gpu_ticks(&self) -> u64 {
            self.inner.gpu_ticks()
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
    let mut cache = super::super::texture_cache::TextureDecodeCache::with_residency_mode(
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
    impl GpuMemoryReader for ConcurrentArmBus {
        fn read_gpu(&mut self, gpu_va: GpuVAddr, dst: &mut [u8]) -> Result<(), GpuExecError> {
            self.inner.read_gpu(gpu_va, dst)
        }
    }
    impl GpuMemoryBus for ConcurrentArmBus {
        fn write_gpu(&mut self, gpu_va: GpuVAddr, src: &[u8]) -> Result<(), GpuExecError> {
            self.inner.write_gpu(gpu_va, src)
        }
        fn increment_syncpoint(&mut self, id: u32) -> Result<(), GpuExecError> {
            self.inner.increment_syncpoint(id)
        }
        fn gpu_ticks(&self) -> u64 {
            self.inner.gpu_ticks()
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
    let mut cache = super::super::texture_cache::TextureDecodeCache::with_residency_mode(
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
    impl GpuMemoryReader for ModeMockBus {
        fn read_gpu(&mut self, gpu_va: GpuVAddr, dst: &mut [u8]) -> Result<(), GpuExecError> {
            self.read_calls = self.read_calls.saturating_add(1);
            self.inner.read_gpu(gpu_va, dst)
        }
    }
    impl GpuMemoryBus for ModeMockBus {
        fn write_gpu(&mut self, gpu_va: GpuVAddr, src: &[u8]) -> Result<(), GpuExecError> {
            self.inner.write_gpu(gpu_va, src)
        }
        fn increment_syncpoint(&mut self, id: u32) -> Result<(), GpuExecError> {
            self.inner.increment_syncpoint(id)
        }
        fn gpu_ticks(&self) -> u64 {
            self.inner.gpu_ticks()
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
    let mut cache_exact = super::super::texture_cache::TextureDecodeCache::with_residency_mode(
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
    let mut cache_verify = super::super::texture_cache::TextureDecodeCache::with_residency_mode(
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
    impl GpuMemoryReader for CooldownMockBus {
        fn read_gpu(&mut self, gpu_va: GpuVAddr, dst: &mut [u8]) -> Result<(), GpuExecError> {
            self.inner.read_gpu(gpu_va, dst)
        }
    }
    impl GpuMemoryBus for CooldownMockBus {
        fn write_gpu(&mut self, gpu_va: GpuVAddr, src: &[u8]) -> Result<(), GpuExecError> {
            self.inner.write_gpu(gpu_va, src)
        }
        fn increment_syncpoint(&mut self, id: u32) -> Result<(), GpuExecError> {
            self.inner.increment_syncpoint(id)
        }
        fn gpu_ticks(&self) -> u64 {
            self.inner.gpu_ticks()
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
    let mut cache = super::super::texture_cache::TextureDecodeCache::with_residency_mode(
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

/// Resident cache plus guest memory holding one small texture, already handed to the worker.
fn uploaded_texture_cache() -> (
    super::super::texture_cache::TextureDecodeCache,
    SparseBus,
    [u32; 8],
    u64,
) {
    let tex_va = 0x0040_0000_u64;
    let mut bus = SparseBus::default();
    bus.write_bytes(tex_va, &[7_u8; 64]);
    let words = make_tic_a8b8g8r8(tex_va, 4, 2, false, 32, 1);
    let mut cache = super::super::texture_cache::TextureDecodeCache::with_residency_mode(
        viberden_policy::GpuResidencyMode::Resident,
    );
    let tex = decode_resident(&mut cache, &mut bus, words);
    cache.mark_uploaded(tex);
    assert!(cache.is_uploaded(tex));
    (cache, bus, words, tex)
}

fn decode_resident(
    cache: &mut super::super::texture_cache::TextureDecodeCache,
    bus: &mut SparseBus,
    words: [u32; 8],
) -> u64 {
    let tic = TicDescriptor::decode(words).unwrap();
    let mut scratch = DrawScratchBuffers::default();
    let tex = cache.get_or_decode(&tic, words, bus, &mut scratch).unwrap();
    tex.content_id
}

#[test]
fn a_worker_error_drops_the_images_the_cache_forgets() {
    // Ocarina of Time: every worker error made the cache forget the 3.7k textures of the heap, and
    // the worker kept them, so each draw added 2.7 GiB of copies until the PC ran out of memory.
    let (mut cache, mut bus, words, first) = uploaded_texture_cache();
    cache.pin_content_id(first);
    cache.on_worker_error();
    assert_eq!(cache.take_evictions_for_draw(), vec![first]);
    let second = decode_resident(&mut cache, &mut bus, words);
    assert_ne!(
        second, first,
        "the texture is uploaded again under a new id"
    );

    // A fresh worker holds nothing, so there is nothing to tell it.
    let (mut cache, mut bus, words, first) = uploaded_texture_cache();
    cache.on_worker_reset();
    assert_eq!(cache.take_evictions_for_draw(), []);
    let second = decode_resident(&mut cache, &mut bus, words);
    assert_ne!(second, first, "the fresh worker needs its own upload");
}

#[test]
fn a_texture_that_lost_its_place_before_it_was_sent_leaves_too() {
    // Ocarina of Time on 8 GB: the heap alone is over the ceiling, so each new texture took the
    // place of the one before it in the same draw. The worker kept them all, 33 GB in 97 frames.
    let (mut cache, mut bus, words, _) = uploaded_texture_cache();
    cache.take_evictions_for_draw();
    bus.write_bytes(0x0040_0000, &[9_u8; 64]);
    let lost = decode_resident(&mut cache, &mut bus, words);
    cache.take_evictions_for_draw();
    bus.write_bytes(0x0040_0000, &[5_u8; 64]);
    let kept = decode_resident(&mut cache, &mut bus, words);
    assert_ne!(lost, kept);
    assert_eq!(cache.take_evictions_for_draw(), [], "it was never sent");

    let before = cache.eviction_gen;
    cache.mark_uploaded(lost);
    cache.mark_uploaded(kept);
    assert_ne!(cache.eviction_gen, before, "nobody may use it again");
    assert_eq!(
        cache.take_evictions_for_draw(),
        [],
        "the draw being built may still name it"
    );
    assert_eq!(cache.take_evictions_for_draw(), vec![lost]);
    assert!(cache.is_uploaded(kept));
}

#[test]
fn a_heap_over_the_budget_leaves_room_for_other_textures() {
    // Ocarina of Time on 8 GB: with the heap over the budget each new texture threw out all that
    // draws bound by themselves, which were decoded and sent again in every frame.
    let mut bus = SparseBus::default();
    let mut cache = super::super::texture_cache::TextureDecodeCache::with_residency_mode(
        viberden_policy::GpuResidencyMode::Resident,
    );
    cache.budget = crate::cache_budget::CacheBudget {
        expected: 20 * 32,
        minimum: 15 * 32,
    };
    let mut texture = |cache: &mut _, at: u64| texture_of(cache, &mut bus, at, 1);
    for at in 0..20 {
        let id = texture(&mut cache, at);
        cache.pin_content_id(id);
    }
    assert_eq!(cache.total_bytes, 20 * 32);

    let others: Vec<u64> = (20..25).map(|at| texture(&mut cache, at)).collect();
    let again: Vec<u64> = (20..25).map(|at| texture(&mut cache, at)).collect();
    assert_eq!(others, again);
    // A quarter of the budget is full. The oldest ones go, and not all of them.
    texture(&mut cache, 25);
    assert_eq!(cache.total_bytes, 22 * 32);
    assert_eq!(texture(&mut cache, 24), others[4]);

    // The heap is another one, so that nothing has to stay.
    cache.clear_pinned_content_ids();
    texture(&mut cache, 26);
    assert_eq!(cache.total_bytes, 15 * 32);
}

#[test]
fn the_room_beside_a_heap_shrinks_with_the_heap_and_with_the_budget() {
    // 20 textures of a heap that fill the budget, and 4 beside them.
    let filled = || {
        let mut bus = SparseBus::default();
        let mut cache = super::super::texture_cache::TextureDecodeCache::with_residency_mode(
            viberden_policy::GpuResidencyMode::Resident,
        );
        cache.budget = crate::cache_budget::CacheBudget {
            expected: 20 * 32,
            minimum: 15 * 32,
        };
        for at in 0..24 {
            let id = texture_of(&mut cache, &mut bus, at, 1);
            if at < 20 {
                cache.pin_content_id(id);
            }
        }
        assert_eq!(cache.total_bytes, 24 * 32);
        (cache, bus)
    };

    // There is room for a fifth one, and not once one of the heap has other pixels.
    let (mut cache, mut bus) = filled();
    texture_of(&mut cache, &mut bus, 24, 1);
    assert_eq!(cache.total_bytes, 25 * 32);
    texture_of(&mut cache, &mut bus, 0, 2);
    assert_eq!(cache.total_bytes, 21 * 32);

    // Nor on a device that gives half as much.
    let (mut cache, mut bus) = filled();
    cache.set_device_local_bytes(0);
    cache.budget = crate::cache_budget::CacheBudget {
        expected: 10 * 32,
        minimum: 7 * 32,
    };
    texture_of(&mut cache, &mut bus, 24, 1);
    assert_eq!(cache.total_bytes, 21 * 32);
}

/// Decodes a texture of 32 bytes that are all `fill`.
fn texture_of(
    cache: &mut super::super::texture_cache::TextureDecodeCache,
    bus: &mut SparseBus,
    at: u64,
    fill: u8,
) -> u64 {
    let va = 0x0040_0000 + at * 0x100;
    bus.write_bytes(va, &[fill; 64]);
    decode_resident(cache, bus, make_tic_a8b8g8r8(va, 4, 2, false, 32, 1))
}

#[test]
fn a_replaced_pinned_texture_leaves_after_the_draw_that_rebinds_it() {
    let (mut cache, mut bus, words, old) = uploaded_texture_cache();
    cache.pin_content_id(old);
    bus.write_bytes(0x0040_0000, &[9_u8; 64]);
    let new = decode_resident(&mut cache, &mut bus, words);
    assert_ne!(new, old);
    assert_eq!(
        cache.take_evictions_for_draw(),
        [],
        "the draw being built may still name the old id"
    );
    assert_eq!(cache.take_evictions_for_draw(), vec![old]);
    assert_eq!(cache.take_evictions_for_draw(), []);

    // An unpinned one leaves at once, and one the worker never got is not mentioned.
    let (mut cache, mut bus, words, old) = uploaded_texture_cache();
    bus.write_bytes(0x0040_0000, &[9_u8; 64]);
    decode_resident(&mut cache, &mut bus, words);
    assert_eq!(cache.take_evictions_for_draw(), vec![old]);
    bus.write_bytes(0x0040_0000, &[5_u8; 64]);
    decode_resident(&mut cache, &mut bus, words);
    assert_eq!(cache.take_evictions_for_draw(), []);
}

#[test]
fn twin_descriptors_in_one_batch_share_a_content_id() {
    use super::super::bindless_heap::BatchTexPrepare;
    use super::super::texture_cache::TextureDecodeCache;
    let tex_va = 0x0040_0000_u64;
    let mut bus = SparseBus::default();
    bus.write_bytes(tex_va, &[7_u8; 64]);
    let words = make_tic_a8b8g8r8(tex_va, 4, 2, false, 32, 1);
    let tic = TicDescriptor::decode(words).unwrap();
    let mut cache =
        TextureDecodeCache::with_residency_mode(viberden_policy::GpuResidencyMode::Resident);
    let prepare = |cache: &mut TextureDecodeCache, bus: &mut SparseBus| {
        let Ok(BatchTexPrepare::Pending(p)) = cache.prepare_batch_decode(&tic, words, bus, false)
        else {
            panic!("an unseen texture must be decoded");
        };
        (p, read_tic_texture_data(&tic, bus).unwrap())
    };
    let (first, first_data) = prepare(&mut cache, &mut bus);
    let (twin, twin_data) = prepare(&mut cache, &mut bus);
    bus.write_bytes(tex_va, &[8_u8; 64]);
    let (changed, changed_data) = prepare(&mut cache, &mut bus);

    let a = cache.commit_batch_decode(first, first_data);
    let b = cache.commit_batch_decode(twin, twin_data);
    assert_eq!(a.content_id, b.content_id);
    assert_eq!((cache.misses, cache.hits), (1, 1));
    let c = cache.commit_batch_decode(changed, changed_data);
    assert_ne!(
        c.content_id, a.content_id,
        "other bytes are another texture"
    );
}

/// `heap_texture_read=known`. A shader that names the texture still gets what the GPU wrote, and so
/// does a slot after some looks, or once the CPU wrote there or nothing is owed.
#[test]
fn a_heap_slot_keeps_its_texture_while_the_gpu_owes_a_buffer_there() {
    use super::super::bindless_heap::BatchTexPrepare;
    use super::super::texture_cache::TextureDecodeCache;
    use crate::maxwell_3d::Vk3dPerfAtomics;
    use std::sync::Arc;
    use std::sync::atomic::Ordering;

    const TEX: u64 = 0x0040_0000;
    let words = make_tic_a8b8g8r8(TEX, 4, 2, false, 32, 1);
    let tic = TicDescriptor::decode(words).unwrap();
    let batch =
        |cache: &mut TextureDecodeCache, bus: &mut SparseBus, landed_image: bool| match cache
            .prepare_batch_decode(&tic, words, bus, landed_image)
        {
            Ok(BatchTexPrepare::Hit(decoded)) => decoded.pixels[0],
            Ok(BatchTexPrepare::Pending(pending)) => {
                let data = read_tic_texture_data(&tic, bus).unwrap();
                cache.commit_batch_decode(pending, data).pixels[0]
            }
            _ => panic!("a small texture is always kept"),
        };
    let resolved = |cache: &mut TextureDecodeCache, bus: &mut SparseBus, heap: bool| {
        let pool = Maxwell3dDescriptorPool {
            address: GpuVAddr::new(0x1000),
            limit: 8,
        };
        let mut scratch = DrawScratchBuffers::default();
        let texture = resolve_tic_texture(
            ShaderStage::Fragment,
            1,
            TexTarget::Color2D,
            false,
            1,
            pool,
            1,
            Some(words),
            Maxwell3dSamplerConfig::default(),
            false,
            heap,
            bus,
            Some(cache),
            None,
            Some(&mut scratch),
            None,
            None,
        );
        texture.unwrap().unwrap().pixels[0]
    };
    let scene = |keeps: bool| {
        let mut bus = SparseBus::default();
        bus.write_bytes(TEX, &[7; 64]);
        let mut cache =
            TextureDecodeCache::with_residency_mode(viberden_policy::GpuResidencyMode::Resident);
        cache.keeps_heap_textures = keeps;
        cache.perf = Some(Arc::new(Vk3dPerfAtomics::default()));
        assert_eq!(batch(&mut cache, &mut bus, false), 7);
        // Reading it brings these to memory.
        let span = [(0, 0x40)];
        cache
            .dirty_ssbos
            .insert_dirty_spans(TEX, 9, 1, &span, &span, &[(0, TEX, 0x40)]);
        bus.write_bytes(TEX, &[9; 64]);
        (cache, bus)
    };
    let known = |cache: &TextureDecodeCache| {
        let perf = cache.perf.as_ref().unwrap();
        perf.known_heap_textures.load(Ordering::Relaxed)
    };

    let (mut cache, mut bus) = scene(false);
    assert_eq!(batch(&mut cache, &mut bus, false), 9);
    assert_eq!(resolved(&mut cache, &mut bus, true), 9);
    assert_eq!(known(&cache), 0);
    assert_eq!(bus.speculative_reads, 0);

    let (mut cache, mut bus) = scene(true);
    assert_eq!(batch(&mut cache, &mut bus, false), 7);
    assert_eq!(resolved(&mut cache, &mut bus, true), 7);
    assert_eq!(known(&cache), 2);
    // The shader asks for this one, and there an image came to memory for it.
    let slot_reads = bus.speculative_reads;
    assert!(slot_reads > 0);
    assert_eq!(resolved(&mut cache, &mut bus, false), 9);
    assert_eq!(bus.speculative_reads, slot_reads);
    let _ = cache.dirty_ssbos.take_all();
    bus.write_bytes(TEX, &[10; 64]);
    assert_eq!(resolved(&mut cache, &mut bus, true), 10);
    assert!(bus.speculative_reads > slot_reads);
    let (mut cache, mut bus) = scene(true);
    assert_eq!(batch(&mut cache, &mut bus, true), 9);

    // It is read again now and then, and ever more rarely while the GPU goes on writing there. The
    // same bytes count as a look too.
    let (mut cache, mut bus) = scene(true);
    let mut shown = 7;
    for (limit, bytes) in [(64, 9), (128, 9), (256, 11), (512, 12), (512, 13)] {
        bus.write_bytes(TEX, &[bytes; 64]);
        let before = known(&cache);
        for _ in 0..limit {
            assert_eq!(batch(&mut cache, &mut bus, false), shown);
        }
        assert_eq!(known(&cache), before.saturating_add(limit));
        assert_eq!(batch(&mut cache, &mut bus, false), bytes);
        assert_eq!(known(&cache), before.saturating_add(limit));
        shown = bytes;
    }
    // A shader read it before the looks were used up, so the next ones are few again.
    assert_eq!(batch(&mut cache, &mut bus, false), 13);
    bus.write_bytes(TEX, &[14; 64]);
    assert_eq!(resolved(&mut cache, &mut bus, false), 14);
    bus.write_bytes(TEX, &[15; 64]);
    for _ in 0..64 {
        assert_eq!(batch(&mut cache, &mut bus, false), 14);
    }
    assert_eq!(batch(&mut cache, &mut bus, false), 15);

    // The CPU wrote there after the GPU did.
    let (mut cache, mut bus) = scene(true);
    assert!(cache.dirty_ssbos.try_record_overlays(&[(TEX, &[1; 4])]));
    assert_eq!(batch(&mut cache, &mut bus, false), 9);

    // Nothing is owed any more.
    let (mut cache, mut bus) = scene(true);
    let _ = cache.dirty_ssbos.take_all();
    assert_eq!(batch(&mut cache, &mut bus, false), 9);
}

#[test]
fn packed_16_bit_textures_read_each_guest_channel_from_its_own_bits() {
    use vk::ComponentSwizzle as S;
    // First bit of the guest R, G, B, A, and of the host channels, within the 16-bit texel.
    for (format, guest, host) in [
        // A4B4G4R4 on B4G4R4A4_UNORM_PACK16.
        (
            0x12u32,
            [0, 4, 8, 12],
            [(S::R, 4), (S::G, 8), (S::B, 12), (S::A, 0)],
        ),
        // A1B5G5R5 on A1R5G5B5_UNORM_PACK16.
        (
            0x14,
            [0, 5, 10, 15],
            [(S::R, 10), (S::G, 5), (S::B, 0), (S::A, 15)],
        ),
    ] {
        let bit = |channel: S| host.iter().find(|(c, _)| *c == channel).unwrap().1;
        let mut words = make_tic_a8b8g8r8(0x1000, 8, 8, true, 0, 1);
        words[0] = (words[0] & !0x7F) | format;
        let plain = TicDescriptor::decode(words).unwrap();
        assert_eq!(tic_host_swizzle(&plain).map(bit), guest);
        // X takes the guest B, W is the constant one.
        words[0] = (words[0] & !(7 << 19) & !(7 << 28)) | (4 << 19) | (7 << 28);
        let mixed = tic_host_swizzle(&TicDescriptor::decode(words).unwrap());
        assert_eq!(bit(mixed[0]), guest[2]);
        assert_eq!(mixed[3], S::ONE);
    }
}

#[test]
fn a_texture_ends_at_the_level_of_one_texel_whatever_its_header_names() {
    let va = 0x5_0000_u64;
    // (width, height, depth, type, first level, last level) -> levels that are read.
    for ((width, height, depth, kind, first, last), levels) in [
        ((1, 1, 1, 1, 0, 1), (0, 0)),
        ((8, 8, 1, 1, 0, 9), (0, 3)),
        ((8, 8, 1, 1, 0, 2), (0, 2)),
        ((8, 8, 1, 1, 2, 9), (2, 3)),
        // The first one stays where it is, and has one texel too.
        ((8, 8, 1, 1, 6, 9), (6, 6)),
        ((2, 16, 1, 1, 0, 9), (0, 4)),
        // Height and layers are not sizes that shrink here, and depth is one there.
        ((8, 64, 1, 0, 0, 9), (0, 3)),
        ((4, 4, 32, 5, 0, 9), (0, 2)),
        ((4, 4, 32, 2, 0, 9), (0, 5)),
        // No levels below the first one.
        ((8, 8, 1, 7, 0, 9), (0, 0)),
    ] {
        let mut words = make_tic_a8b8g8r8(va, width, height, true, 0, kind);
        words[3] |= 9 << 28;
        words[5] |= (depth - 1) << 16;
        words[7] = first | (last << 4);
        let tic = TicDescriptor::decode(words).unwrap();
        assert_eq!(sampled_levels(&tic), levels, "{tic:?}");
        if kind == 1 {
            let mut bus = SparseBus::default();
            bus.map_zero(va, 0x4000);
            let decoded = read_tic_texture_data(&tic, &mut bus).unwrap();
            let count = levels.1 - levels.0 + 1;
            assert_eq!(decoded.mip_levels, count, "{tic:?}");
            assert_eq!(
                decode_tic_metadata_only(&tic).unwrap().mip_levels,
                count,
                "{tic:?}"
            );
        }
    }
}
