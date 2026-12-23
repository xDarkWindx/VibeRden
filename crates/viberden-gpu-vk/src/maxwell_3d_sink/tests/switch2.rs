//! Switch 2 root tables and Ampere draws.

use std::sync::atomic::Ordering;

use ash::vk;
use viberden_gpu_core::maxwell::{
    BlockLinearSubrect, BlockLinearSurfaceDesc, Maxwell3dClearSnapshot, Maxwell3dDescriptorPool,
    Maxwell3dDrawSink, Maxwell3dRenderTarget, Maxwell3dSurfaceClip, Maxwell3dSurfaceLayout,
    Maxwell3dVertexAttrib, Maxwell3dVertexStream, Maxwell3dWindowOrigin,
    block_linear_footprint_bytes,
};
use viberden_hw_spec::maxwell::MaxwellRtFormat;
use viberden_shader::{MaxwellHeader, ShaderStage, TexTarget, texture_2d_descriptor_binding};
use viberden_types::{ByteLen, GpuVAddr};

use super::super::cbufs::fetch_stage_cbufs_with_counter;
use super::super::ssbos::{StageSsboAcc, fetch_stage_ssbos_with_root_tables};
use super::super::storage_images::{StageStorageImageAcc, fetch_stage_graphics_storage_images};
use super::super::textures::fetch_maxwell_textures_2d_inner;
use super::super::{VkMaxwell3dSink, VkMaxwell3dSinkConfig};
use super::{ResidentTestBus, SparseBus, sample_draw_snapshot};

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
            array: None,
            size_follows: false,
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
