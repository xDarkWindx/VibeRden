//! Texture uploads, sampling and samplers.

use std::sync::Arc;

use ash::vk;
use viberden_gpu_core::PixelFormat;
use viberden_shader::{MaxwellHeader, ShaderStage};

use super::super::fused_draw::DrawTransient;
use super::super::limits::{DepthFormatSupport, Maxwell3dDeviceLimits};
use super::super::requests::HeapDrawInput;
use super::super::textures::{MAX_RESIDENT_SAMPLERS, validate_texture_view_geometry};
use super::super::vertex::Maxwell3dTopology;
use super::super::viewport::{Maxwell3dScissor, Maxwell3dViewport};
use super::super::{Maxwell3dDrawDesc, Maxwell3dVkSession};
use super::{
    PRED_PT, build_stream, enc_ald, enc_ast, enc_exit, enc_ipa, enc_mov32i, encode_f32s,
    fs_sample_texs_slot0, fs_solid_color, fullscreen_triangle_verts, new_session, pixel_at,
    pos_only_layout, pos_uv_layout, vs_passthrough_pos, vs_pos_uv, w22c_draw_fs_2x2,
    w22c_make_2d_upload, w22c_open_2x2_rgba_session,
};
use crate::VkBackendError;
use crate::bindless_heap::HEAP_BIND_STAGE;
use crate::maxwell_3d_state::{
    BlendState, CompareOp, DepthState, MAX_TEXTURE_2D_SLOTS, Maxwell3dAddressMode, Maxwell3dFilter,
    Maxwell3dMipCopyRegion, Maxwell3dSamplerConfig, Maxwell3dTexture2dUpload,
    Maxwell3dTextureUpload, RasterizerState, StencilState,
};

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
        texel_window: None,
        vk_format: vk::Format::R8G8B8A8_UNORM,
        is_bc: false,
        aspect: vk::ImageAspectFlags::COLOR,
        target: viberden_shader::TexTarget::Color2D,
        width: 1,
        height: 1,
        depth: 1,
        array_layers: 1,
        view_layers: 1,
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
        view_layers: 6,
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
fn gpu_texture_content_id_hit_skips_reupload_and_miss_reuploads() {
    let mut session = new_session(4, 4, PixelFormat::Rgba8Unorm);
    let pixels = [0xFFu8; 16];
    let mut upload = Maxwell3dTextureUpload {
        is_texel_buffer: false,
        texel_window: None,
        vk_format: vk::Format::R8G8B8A8_UNORM,
        is_bc: false,
        aspect: vk::ImageAspectFlags::COLOR,
        target: viberden_shader::TexTarget::Color2D,
        width: 2,
        height: 2,
        depth: 1,
        array_layers: 1,
        view_layers: 1,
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
fn evict_resident_textures_by_content_ids_evicts_currently_bound_slot() {
    let mut session = new_session(2, 2, PixelFormat::Rgba8Unorm);
    let tex_pixels = [10u8, 20, 30, 255].repeat(4);
    let tex_upload = Maxwell3dTextureUpload {
        is_texel_buffer: false,
        texel_window: None,
        width: 2,
        height: 2,
        depth: 1,
        array_layers: 1,
        view_layers: 1,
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
fn a_texture_that_the_cache_let_go_lives_while_the_heap_names_it() {
    let mut session = new_session(2, 2, PixelFormat::Rgba8Unorm);
    let texels = [10u8, 20, 30, 255].repeat(4);
    let texture = Maxwell3dTextureUpload {
        is_texel_buffer: false,
        texel_window: None,
        width: 2,
        height: 2,
        depth: 1,
        array_layers: 1,
        view_layers: 1,
        mip_levels: 1,
        target: viberden_shader::TexTarget::Color2D,
        is_bc: false,
        vk_format: vk::Format::R8G8B8A8_UNORM,
        aspect: vk::ImageAspectFlags::COLOR,
        swizzle: [vk::ComponentSwizzle::IDENTITY; 4],
        mip_regions: std::sync::Arc::from([Maxwell3dMipCopyRegion {
            mip_level: 0,
            width: 2,
            height: 2,
            depth: 1,
            buffer_offset: 0,
            buffer_row_length: 0,
            buffer_image_height: 0,
        }]),
        data: &texels,
        astc_gpu_block_dims: None,
        sampler: Maxwell3dSamplerConfig::default(),
    };
    let views = [5, 6, 7, 8].map(|tic: u32| {
        let slot = (ShaderStage::Fragment, 0);
        (session.upload_texture_with_content_id(slot.0, slot.1, &texture, u64::from(tic))).unwrap();
        let bound = (session.bound_textures).remove(&(slot.0.as_u8(), slot.1));
        let bound = bound.unwrap();
        let view = bound.view;
        session.bound_textures.insert((HEAP_BIND_STAGE, tic), bound);
        view
    });
    let gone = views[0];
    // Puts the texture `tic` in the heap, and takes those of `cleared` out.
    let sync = |session: &mut Maxwell3dVkSession, tic: u32, cleared: &[u32], patch: bool| {
        let textures = [(tic, texture.clone(), u64::from(tic))];
        let input = HeapDrawInput {
            pool_slots: 16,
            places: &[],
            textures: &textures,
            resident_bindings: Vec::new(),
            cleared_tics: cleared,
            samplers: &[],
            resident_only: patch,
        };
        session.sync_bindless_heap(Some(&input)).unwrap();
    };
    let named = |session: &Maxwell3dVkSession, view| {
        let heap = session.bindless_heap.as_ref().unwrap();
        heap.any_slot_contains_view(view)
    };
    sync(&mut session, 5, &[], false);
    let mut retired_textures = Vec::new();
    session.evict_resident_textures_by_content_ids(&[5], &mut retired_textures);
    assert_eq!(retired_textures.len(), 1);
    session.retire(DrawTransient {
        retired_textures,
        ..DrawTransient::empty()
    });
    // The set that recorded work uses stays as it is, so another one gets the same views.
    sync(&mut session, 6, &[], true);
    assert_eq!(session.validation_report().unwrap().error_count, 0);
    assert!(named(&session, gone));

    // No draw reads it any more once that work has ended and its slot is empty.
    let heap = session.bindless_heap.as_mut().unwrap();
    heap.on_batch_submitted(1);
    heap.on_fence_completed(1);
    sync(&mut session, 7, &[5], true);
    assert!(named(&session, gone));
    session.recycle_transient(&mut DrawTransient::empty());
    assert!(!named(&session, gone));
    assert!(session.heap_images.is_empty());
    sync(&mut session, 8, &[], true);

    // Work that was waited for right after it was handed in uses no set any more.
    let idle = |session: &Maxwell3dVkSession| {
        let heap = session.bindless_heap.as_ref().unwrap();
        heap.active_is_idle()
    };
    assert!(!idle(&session));
    let commands = session.begin_command_buffer().unwrap();
    session.submit_and_wait(commands).unwrap();
    assert!(idle(&session));
    let report = session.finish().unwrap();
    assert_eq!(report.error_count, 0, "{:?}", report.messages);
}
