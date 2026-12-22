//! Storage images and their aliases.

use ash::vk;
use viberden_gpu_core::maxwell::{
    GpuExecError, Maxwell3dConstBufferBinding, Maxwell3dDescriptorPool, Maxwell3dDrawSink,
    Maxwell3dRenderTarget, Maxwell3dSurfaceLayout,
};
use viberden_gpu_core::pipeline::GpuVAddrRange;
use viberden_hw_spec::maxwell::MaxwellZetaFormat;
use viberden_shader::{ShaderStage, TexTarget};
use viberden_types::{ByteLen, GpuVAddr};

use super::super::state::validate_zeta_matches;
use super::super::storage_images::{
    check_cross_class_storage_image_aliases, fetch_all_draw_storage_images,
    fetch_all_draw_storage_images_with_gob_swap, write_storage_image_readbacks_to_bus,
};
use super::super::surface_io::fetch_initial_zeta_for_draw;
use super::super::texture_cache::DrawScratchBuffers;
use super::super::textures::fetch_maxwell_textures_2d;
use super::super::worker::map_worker_storage_images;
use super::super::{BIND_GROUP_STAGE_FRAGMENT, VkMaxwell3dSink, VkMaxwell3dSinkConfig};
use super::{SparseBus, make_tic_a8b8g8r8, sample_draw_snapshot};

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
    use super::super::BIND_GROUP_STAGE_FRAGMENT;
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
