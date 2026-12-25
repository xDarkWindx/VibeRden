//! Format mapping and presentation helpers.

use ash::vk;
use viberden_gpu_core::PixelFormat;
use viberden_hw_spec::maxwell::MaxwellRtFormat;

use super::super::Maxwell3dVkSession;
use super::super::formats::{is_astc_2d_tic_format, is_bc_vk_format, tic_format_aspect};
use super::super::pipeline::compute_pipeline_key;
use super::super::targets::{blend_reads_dst_alpha, validate_rt_blend_support};
use super::super::vertex::Maxwell3dTopology;
use super::{fs_solid_color, pos_only_layout, test_device_limits, vs_passthrough_pos};
use crate::VkBackendError;
use crate::maxwell_3d_state::{
    BlendFactor, BlendState, DepthState, MaxwellDepthFormat, RasterizerState, StencilState,
};

#[test]
fn rt_format_vk_mapping_color_output_type_and_pixel_format_conversions() {
    use viberden_hw_spec::maxwell::{ALL_MAXWELL_RT_FORMATS, RenderTargetNumericClass};
    use viberden_shader::ColorOutputType;

    use super::super::formats::{
        color_output_type_for_rt, map_rt_format_to_vk, pixel_format_to_maxwell_rt,
    };

    for fmt in ALL_MAXWELL_RT_FORMATS {
        let vk_fmt = map_rt_format_to_vk(fmt);
        assert_ne!(vk_fmt, vk::Format::UNDEFINED, "unmapped {fmt:?}");
        let expected_out = match fmt.numeric() {
            RenderTargetNumericClass::Uint => ColorOutputType::Uint,
            RenderTargetNumericClass::Sint => ColorOutputType::Sint,
            _ => ColorOutputType::Float,
        };
        assert_eq!(color_output_type_for_rt(fmt), expected_out);
    }
    // Exact spot checks across all 54 variants / numeric & bit-width classes.
    assert_eq!(
        map_rt_format_to_vk(MaxwellRtFormat::R32G32B32A32Float),
        vk::Format::R32G32B32A32_SFLOAT
    );
    assert_eq!(
        map_rt_format_to_vk(MaxwellRtFormat::R32G32B32X32Uint),
        vk::Format::R32G32B32A32_UINT
    );
    assert_eq!(
        map_rt_format_to_vk(MaxwellRtFormat::R32G32B32X32Sint),
        vk::Format::R32G32B32A32_SINT
    );
    assert_eq!(
        map_rt_format_to_vk(MaxwellRtFormat::R16G16B16A16Float),
        vk::Format::R16G16B16A16_SFLOAT
    );
    assert_eq!(
        map_rt_format_to_vk(MaxwellRtFormat::A8R8G8B8Srgb),
        vk::Format::B8G8R8A8_SRGB
    );
    assert_eq!(
        map_rt_format_to_vk(MaxwellRtFormat::A8B8G8R8Uint),
        vk::Format::R8G8B8A8_UINT
    );
    assert_eq!(
        map_rt_format_to_vk(MaxwellRtFormat::B10G11R11Float),
        vk::Format::B10G11R11_UFLOAT_PACK32
    );
    assert_eq!(
        map_rt_format_to_vk(MaxwellRtFormat::R32Uint),
        vk::Format::R32_UINT
    );
    assert_eq!(
        map_rt_format_to_vk(MaxwellRtFormat::R32Sint),
        vk::Format::R32_SINT
    );
    assert_eq!(
        map_rt_format_to_vk(MaxwellRtFormat::R5G6B5Unorm),
        vk::Format::R5G6B5_UNORM_PACK16
    );
    assert_eq!(
        map_rt_format_to_vk(MaxwellRtFormat::R8Unorm),
        vk::Format::R8_UNORM
    );

    assert_eq!(
        pixel_format_to_maxwell_rt(PixelFormat::Rgba8Unorm),
        Ok(MaxwellRtFormat::A8B8G8R8Unorm)
    );
    assert_eq!(
        pixel_format_to_maxwell_rt(PixelFormat::Bgra8Unorm),
        Ok(MaxwellRtFormat::A8R8G8B8Unorm)
    );
    assert_eq!(
        pixel_format_to_maxwell_rt(PixelFormat::Rgb565Unorm),
        Err(VkBackendError::UnsupportedSwapchainFormat(
            PixelFormat::Rgb565Unorm
        ))
    );

    // Pipeline key distinguishes Float/Uint/Sint FS output types and rejects blend on integer RT.
    let vs = vs_passthrough_pos();
    let fs = fs_solid_color(1.0, 0.0, 0.0, 1.0);
    let layout = pos_only_layout();
    let limits = test_device_limits();
    let cfg = viberden_shader::TranslateConfig::default();
    let k_f = compute_pipeline_key(
        &vs,
        &fs,
        &[Some(MaxwellRtFormat::A8B8G8R8Unorm)],
        MaxwellDepthFormat::D32SfloatS8Uint,
        Maxwell3dTopology::TriangleList,
        &layout,
        DepthState::default(),
        StencilState::default(),
        &[BlendState::default()],
        &RasterizerState::default(),
        &limits,
        &cfg,
    )
    .unwrap();
    let k_u = compute_pipeline_key(
        &vs,
        &fs,
        &[Some(MaxwellRtFormat::R32Uint)],
        MaxwellDepthFormat::D32SfloatS8Uint,
        Maxwell3dTopology::TriangleList,
        &layout,
        DepthState::default(),
        StencilState::default(),
        &[BlendState::default()],
        &RasterizerState::default(),
        &limits,
        &cfg,
    )
    .unwrap();
    let k_s = compute_pipeline_key(
        &vs,
        &fs,
        &[Some(MaxwellRtFormat::R32Sint)],
        MaxwellDepthFormat::D32SfloatS8Uint,
        Maxwell3dTopology::TriangleList,
        &layout,
        DepthState::default(),
        StencilState::default(),
        &[BlendState::default()],
        &RasterizerState::default(),
        &limits,
        &cfg,
    )
    .unwrap();
    assert_ne!(k_f.fs_cache_key, k_u.fs_cache_key);
    assert_ne!(k_u.fs_cache_key, k_s.fs_cache_key);
    assert_eq!(
        compute_pipeline_key(
            &vs,
            &fs,
            &[Some(MaxwellRtFormat::R32Uint)],
            MaxwellDepthFormat::D32SfloatS8Uint,
            Maxwell3dTopology::TriangleList,
            &layout,
            DepthState::default(),
            StencilState::default(),
            &[BlendState::alpha_blend()],
            &RasterizerState::default(),
            &limits,
            &cfg,
        ),
        Err(VkBackendError::UnsupportedPacket("blend_on_integer_rt"))
    );
}

#[test]
fn validate_rt_blend_support_and_dst_alpha_helpers() {
    assert_eq!(
        validate_rt_blend_support(false, MaxwellRtFormat::A8B8G8R8Unorm, false),
        Ok(())
    );
    assert_eq!(
        validate_rt_blend_support(true, MaxwellRtFormat::A8B8G8R8Unorm, true),
        Ok(())
    );
    assert_eq!(
        validate_rt_blend_support(true, MaxwellRtFormat::R32Uint, false),
        Ok(())
    );
    assert_eq!(
        validate_rt_blend_support(true, MaxwellRtFormat::A8B8G8R8Unorm, false),
        Err(VkBackendError::UnsupportedPacket(
            "unsupported_maxwell_rt_vk_blend_format"
        ))
    );

    let base = BlendState {
        enable: true,
        ..BlendState::default()
    };
    assert!(!blend_reads_dst_alpha(base));
    for factor in [BlendFactor::DstAlpha, BlendFactor::OneMinusDstAlpha] {
        assert!(blend_reads_dst_alpha(BlendState {
            src_color: factor,
            ..base
        }));
        assert!(blend_reads_dst_alpha(BlendState {
            dst_color: factor,
            ..base
        }));
        assert!(blend_reads_dst_alpha(BlendState {
            src_alpha: factor,
            ..base
        }));
        assert!(blend_reads_dst_alpha(BlendState {
            dst_alpha: factor,
            ..base
        }));
    }
    // Vulkan 1.3 §17.13: DstColor/OneMinusDstColor read Ad only in the alpha equation.
    for factor in [BlendFactor::DstColor, BlendFactor::OneMinusDstColor] {
        assert!(!blend_reads_dst_alpha(BlendState {
            src_color: factor,
            ..base
        }));
        assert!(!blend_reads_dst_alpha(BlendState {
            dst_color: factor,
            ..base
        }));
        assert!(blend_reads_dst_alpha(BlendState {
            src_alpha: factor,
            ..base
        }));
        assert!(blend_reads_dst_alpha(BlendState {
            dst_alpha: factor,
            ..base
        }));
    }
}

#[test]
fn w22_all_hw_spec_formats_map_deterministically_to_vk_or_unsupported() {
    use viberden_hw_spec::maxwell::{
        ALL_KNOWN_TEXTURE_FORMATS, ALL_MAXWELL_RT_FORMATS, ALL_MAXWELL_ZETA_FORMATS, ComponentType,
        MaxwellFormatAspect, MaxwellZetaFormat, TextureFormat,
    };

    use super::super::formats::{
        UnsupportedHostFormatReason, map_rt_format_to_vk, map_tic_format_to_vk,
        map_zeta_format_to_host_depth,
    };
    use crate::maxwell_3d_state::resolve_host_depth_vk_format;

    // 1) Every Maxwell RT format in viberden-hw-spec maps to a concrete non-UNDEFINED VkFormat.
    for fmt in ALL_MAXWELL_RT_FORMATS {
        let vk_fmt = map_rt_format_to_vk(fmt);
        assert_ne!(vk_fmt, vk::Format::UNDEFINED, "unmapped RT {fmt:?}");
        let info = fmt.format_info();
        assert_eq!(info.aspect, MaxwellFormatAspect::Color);
        assert_eq!(info.bytes_per_block, fmt.bytes_per_pixel());
        assert!(!info.is_compressed);
    }

    // 2) Every Maxwell Zeta format in viberden-hw-spec maps to either a concrete VkFormat
    //    (via MaxwellDepthFormat) or an explicit UnsupportedHostFormatReason.
    let mut supported_zeta = 0usize;
    let mut unsupported_zeta = 0usize;
    for fmt in ALL_MAXWELL_ZETA_FORMATS {
        let info = fmt.format_info();
        assert_eq!(info.bytes_per_block, fmt.bytes_per_pixel());
        match map_zeta_format_to_host_depth(fmt) {
            Ok(host_depth) => {
                let (vk_fmt, emulated) =
                    resolve_host_depth_vk_format(host_depth, true, true).unwrap();
                assert_ne!(vk_fmt, vk::Format::UNDEFINED, "unmapped Zeta {fmt:?}");
                assert!(!emulated);
                supported_zeta += 1;
            }
            Err(UnsupportedHostFormatReason::ZetaFormatNotImplemented) => {
                assert!(matches!(
                    fmt,
                    MaxwellZetaFormat::Z16Unorm
                        | MaxwellZetaFormat::X8Z24Unorm
                        | MaxwellZetaFormat::V8Z24Unorm
                ));
                unsupported_zeta += 1;
            }
            Err(other) => panic!("unexpected reason for Zeta {fmt:?}: {other:?}"),
        }
    }
    assert_eq!(supported_zeta, 8);
    assert_eq!(unsupported_zeta, 0);

    // 3) Every catalogued TIC TextureFormat in viberden-hw-spec carries format_info and maps
    //    deterministically to either a concrete VkFormat or TicFormatNotImplemented.
    let mut supported_tic = 0usize;
    let mut unsupported_tic = 0usize;
    for fmt in ALL_KNOWN_TEXTURE_FORMATS {
        assert!(
            fmt.format_info().is_some(),
            "missing format_info for {fmt:?}"
        );
        match map_tic_format_to_vk(fmt, [ComponentType::Unorm; 4], false) {
            Ok(vk_fmt) => {
                assert_ne!(vk_fmt, vk::Format::UNDEFINED);
                supported_tic += 1;
            }
            Err(UnsupportedHostFormatReason::TicFormatNotImplemented) => {
                assert_ne!(fmt, TextureFormat::A8B8G8R8);
                unsupported_tic += 1;
            }
            Err(other) => panic!("unexpected reason for TIC {fmt:?}: {other:?}"),
        }
        // Invalid format/component combos fail closed deterministically.
        assert_eq!(
            map_tic_format_to_vk(fmt, [ComponentType::Unorm; 4], true),
            match fmt {
                TextureFormat::A8B8G8R8 => Ok(vk::Format::R8G8B8A8_SRGB),
                f if is_astc_2d_tic_format(f) => Ok(vk::Format::R8G8B8A8_SRGB),
                TextureFormat::DXT1 => Ok(vk::Format::BC1_RGBA_SRGB_BLOCK),
                TextureFormat::DXT23 => Ok(vk::Format::BC2_SRGB_BLOCK),
                TextureFormat::DXT45 => Ok(vk::Format::BC3_SRGB_BLOCK),
                TextureFormat::BC7U => Ok(vk::Format::BC7_SRGB_BLOCK),
                _ => Err(UnsupportedHostFormatReason::TicFormatNotImplemented),
            }
        );
    }
    assert!(
        supported_tic >= 14,
        "expected >=14 UNORM/BC/depth TIC formats"
    );
    assert!(unsupported_tic > 0);
    // Spot-check BC1-BC7, SNORM/FLOAT, depth, and fail-closed integer/packed formats.
    assert_eq!(
        map_tic_format_to_vk(TextureFormat::DXT1, [ComponentType::Unorm; 4], false),
        Ok(vk::Format::BC1_RGBA_UNORM_BLOCK)
    );
    assert_eq!(
        map_tic_format_to_vk(TextureFormat::DXT23, [ComponentType::Unorm; 4], false),
        Ok(vk::Format::BC2_UNORM_BLOCK)
    );
    assert_eq!(
        map_tic_format_to_vk(TextureFormat::DXT45, [ComponentType::Unorm; 4], false),
        Ok(vk::Format::BC3_UNORM_BLOCK)
    );
    assert_eq!(
        map_tic_format_to_vk(TextureFormat::DXN1, [ComponentType::Snorm; 4], false),
        Ok(vk::Format::BC4_SNORM_BLOCK)
    );
    assert_eq!(
        map_tic_format_to_vk(TextureFormat::DXN2, [ComponentType::Snorm; 4], false),
        Ok(vk::Format::BC5_SNORM_BLOCK)
    );
    assert_eq!(
        map_tic_format_to_vk(TextureFormat::BC6H_SF16, [ComponentType::Float; 4], false),
        Ok(vk::Format::BC6H_SFLOAT_BLOCK)
    );
    assert_eq!(
        map_tic_format_to_vk(TextureFormat::BC6H_UF16, [ComponentType::Float; 4], false),
        Ok(vk::Format::BC6H_UFLOAT_BLOCK)
    );
    assert_eq!(
        map_tic_format_to_vk(TextureFormat::BC7U, [ComponentType::Unorm; 4], false),
        Ok(vk::Format::BC7_UNORM_BLOCK)
    );
    assert_eq!(
        map_tic_format_to_vk(
            TextureFormat::R32G32B32A32,
            [ComponentType::Float; 4],
            false
        ),
        Ok(vk::Format::R32G32B32A32_SFLOAT)
    );
    assert_eq!(
        map_tic_format_to_vk(TextureFormat::B10G11R11, [ComponentType::Float; 4], false),
        Ok(vk::Format::B10G11R11_UFLOAT_PACK32)
    );
    assert_eq!(
        map_tic_format_to_vk(TextureFormat::E5B9G9R9, [ComponentType::Float; 4], false),
        Ok(vk::Format::E5B9G9R9_UFLOAT_PACK32)
    );
    assert_eq!(
        map_tic_format_to_vk(TextureFormat::A8B8G8R8, [ComponentType::Float; 4], false),
        Err(UnsupportedHostFormatReason::TicFormatNotImplemented)
    );
    assert!(is_bc_vk_format(vk::Format::BC1_RGBA_UNORM_BLOCK));
    assert!(is_bc_vk_format(vk::Format::BC7_SRGB_BLOCK));
    assert!(!is_bc_vk_format(vk::Format::R8G8B8A8_UNORM));
    assert_eq!(
        tic_format_aspect(TextureFormat::R32),
        vk::ImageAspectFlags::COLOR
    );
    assert_eq!(
        tic_format_aspect(TextureFormat::Z32),
        vk::ImageAspectFlags::DEPTH
    );
    assert_eq!(
        tic_format_aspect(TextureFormat::Z16),
        vk::ImageAspectFlags::DEPTH
    );
}

#[test]
fn w22c_map_tic_format_exhaustive_and_validate_upload() {
    use super::super::formats::map_tic_format_to_vk;
    use viberden_hw_spec::maxwell::{ComponentType, TextureFormat};

    let u = ComponentType::Unorm;
    let s = ComponentType::Snorm;
    let f = ComponentType::Float;
    let ui = ComponentType::Uint;
    let si = ComponentType::Sint;
    // Exhaustive table-driven check of supported map_tic_format_to_vk arms
    // (UNORM/SNORM/UINT/SINT/FLOAT/sRGB/depth/BC).
    let tic_cases: [(u8, [ComponentType; 4], bool, vk::Format); 50] = [
        (0x08, [s, s, s, s], false, vk::Format::R8G8B8A8_SNORM),
        (0x08, [ui, ui, ui, ui], false, vk::Format::R8G8B8A8_UINT),
        (0x08, [si, si, si, si], false, vk::Format::R8G8B8A8_SINT),
        (0x07, [u, u, u, u], false, vk::Format::R8G8B8A8_UNORM),
        (0x07, [u, u, u, u], true, vk::Format::R8G8B8A8_SRGB),
        (0x07, [s, s, s, s], false, vk::Format::R8G8B8A8_SNORM),
        (0x07, [ui, ui, ui, ui], false, vk::Format::R8G8B8A8_UINT),
        (0x07, [si, si, si, si], false, vk::Format::R8G8B8A8_SINT),
        (0x1D, [u, u, u, u], false, vk::Format::R8_UNORM),
        (0x1D, [s, s, s, s], false, vk::Format::R8_SNORM),
        (0x1D, [ui, ui, ui, ui], false, vk::Format::R8_UINT),
        (0x1D, [si, si, si, si], false, vk::Format::R8_SINT),
        (0x18, [u, u, u, u], false, vk::Format::R8G8_UNORM),
        (0x18, [s, s, s, s], false, vk::Format::R8G8_SNORM),
        (0x18, [ui, ui, ui, ui], false, vk::Format::R8G8_UINT),
        (0x18, [si, si, si, si], false, vk::Format::R8G8_SINT),
        (0x15, [u, u, u, u], false, vk::Format::B5G6R5_UNORM_PACK16),
        (0x12, [u, u, u, u], false, vk::Format::B4G4R4A4_UNORM_PACK16),
        (0x14, [u, u, u, u], false, vk::Format::A1R5G5B5_UNORM_PACK16),
        (0x1B, [u, u, u, u], false, vk::Format::R16_UNORM),
        (0x1B, [s, s, s, s], false, vk::Format::R16_SNORM),
        (0x1B, [ui, ui, ui, ui], false, vk::Format::R16_UINT),
        (0x1B, [si, si, si, si], false, vk::Format::R16_SINT),
        (0x1B, [f, f, f, f], false, vk::Format::R16_SFLOAT),
        (0x0C, [u, u, u, u], false, vk::Format::R16G16_UNORM),
        (0x0C, [s, s, s, s], false, vk::Format::R16G16_SNORM),
        (0x0C, [ui, ui, ui, ui], false, vk::Format::R16G16_UINT),
        (0x0C, [si, si, si, si], false, vk::Format::R16G16_SINT),
        (0x0C, [f, f, f, f], false, vk::Format::R16G16_SFLOAT),
        (0x03, [u, u, u, u], false, vk::Format::R16G16B16A16_UNORM),
        (0x03, [s, s, s, s], false, vk::Format::R16G16B16A16_SNORM),
        (0x03, [ui, ui, ui, ui], false, vk::Format::R16G16B16A16_UINT),
        (0x03, [si, si, si, si], false, vk::Format::R16G16B16A16_SINT),
        (0x03, [f, f, f, f], false, vk::Format::R16G16B16A16_SFLOAT),
        (0x0F, [f, f, f, f], false, vk::Format::R32_SFLOAT),
        (0x0F, [ui, ui, ui, ui], false, vk::Format::R32_UINT),
        (0x0F, [si, si, si, si], false, vk::Format::R32_SINT),
        (0x04, [f, f, f, f], false, vk::Format::R32G32_SFLOAT),
        (0x04, [ui, ui, ui, ui], false, vk::Format::R32G32_UINT),
        (0x04, [si, si, si, si], false, vk::Format::R32G32_SINT),
        (0x01, [ui, ui, ui, ui], false, vk::Format::R32G32B32A32_UINT),
        (0x01, [si, si, si, si], false, vk::Format::R32G32B32A32_SINT),
        (
            0x09,
            [u, u, u, u],
            false,
            vk::Format::A2B10G10R10_UNORM_PACK32,
        ),
        (
            0x09,
            [ui, ui, ui, ui],
            false,
            vk::Format::A2B10G10R10_UINT_PACK32,
        ),
        (0x2F, [f, f, f, f], false, vk::Format::D32_SFLOAT),
        (0x2F, [f, ui, ui, ui], false, vk::Format::D32_SFLOAT),
        (0x05, [f, ui, u, u], false, vk::Format::D32_SFLOAT),
        (0x30, [f, ui, u, u], false, vk::Format::D32_SFLOAT),
        (0x0D, [u, ui, u, u], false, vk::Format::D32_SFLOAT),
        (0x0E, [ui, u, u, u], false, vk::Format::D32_SFLOAT),
    ];
    for (raw, ct, srgb, exp) in tic_cases {
        let tf = TextureFormat::from_raw(u32::from(raw)).unwrap();
        assert_eq!(map_tic_format_to_vk(tf, ct, srgb), Ok(exp));
        if !(srgb || raw == 0x07 && matches!(ct[0], ComponentType::Unorm)) {
            assert!(map_tic_format_to_vk(tf, ct, true).is_err());
        }
    }
    assert_eq!(
        map_tic_format_to_vk(TextureFormat::Z16, [u, u, u, u], false),
        Ok(vk::Format::D16_UNORM)
    );
    assert_eq!(
        map_tic_format_to_vk(TextureFormat::Z16, [u, ui, ui, ui], false),
        Ok(vk::Format::D16_UNORM)
    );
    // Fail closed on mixed component_types and invalid component type pairings.
    for (tf, ct) in [
        (TextureFormat::A8B8G8R8, [u, s, u, u]),
        (TextureFormat::G8R8, [u, s, u, u]),
        (TextureFormat::R16G16, [f, u, f, f]),
        (TextureFormat::R16G16B16A16, [u, u, u, s]),
        (TextureFormat::R32, [u, u, u, u]),
        (TextureFormat::R32G32, [s, s, s, s]),
        (TextureFormat::A2B10G10R10, [si, si, si, si]),
        (TextureFormat::B5G6R5, [u, u, s, u]),
        (TextureFormat::A1B5G5R5, [u, u, u, s]),
        (TextureFormat::A4B4G4R4, [ui, ui, ui, ui]),
        (TextureFormat::DXT1, [u, u, u, s]),
        (TextureFormat::DXT23, [u, s, u, u]),
        (TextureFormat::DXT23, [s, s, s, s]),
        (TextureFormat::DXT45, [u, s, u, u]),
        (TextureFormat::DXT45, [s, s, s, s]),
        (TextureFormat::DXN1, [u, s, u, u]),
        (TextureFormat::DXN2, [u, s, u, u]),
        (TextureFormat::BC6H_SF16, [f, f, u, f]),
        (TextureFormat::BC6H_UF16, [f, u, f, f]),
        (TextureFormat::BC7U, [u, s, u, u]),
        (TextureFormat::Z24S8, [u, ui, ui, ui]),
        (TextureFormat::S8Z24, [ui, u, ui, ui]),
        (TextureFormat::ZF32_X24S8, [ui, ui, ui, ui]),
        (TextureFormat::Z32, [f, s, ui, ui]),
        (TextureFormat::Z16, [u, s, ui, ui]),
        (TextureFormat::B10G11R11, [f, f, u, f]),
        (TextureFormat::E5B9G9R9, [f, f, u, f]),
    ] {
        assert!(
            map_tic_format_to_vk(tf, ct, false).is_err(),
            "{tf:?} {ct:?} must fail closed"
        );
    }
    assert!(map_tic_format_to_vk(TextureFormat::B10G11R11, [f; 4], true).is_err());
    assert!(map_tic_format_to_vk(TextureFormat::E5B9G9R9, [f; 4], true).is_err());
    assert_eq!(
        map_tic_format_to_vk(TextureFormat::DXN1, [u; 4], false),
        Ok(vk::Format::BC4_UNORM_BLOCK)
    );
    assert_eq!(
        map_tic_format_to_vk(TextureFormat::DXN2, [u; 4], false),
        Ok(vk::Format::BC5_UNORM_BLOCK)
    );
}

#[test]
fn w23a_compressed_format_component_and_srgb_guards() {
    use super::super::formats::{UnsupportedHostFormatReason, map_tic_format_to_vk};
    use viberden_hw_spec::maxwell::descriptors::{ComponentType, TextureFormat};
    for bad_fmt in [
        TextureFormat::DXT1,
        TextureFormat::BC7U,
        TextureFormat::ASTC_2D_4X4,
    ] {
        assert_eq!(
            map_tic_format_to_vk(bad_fmt, [ComponentType::Snorm; 4], false),
            Err(UnsupportedHostFormatReason::TicFormatNotImplemented)
        );
    }
    for bc6h in [TextureFormat::BC6H_SF16, TextureFormat::BC6H_UF16] {
        assert_eq!(
            map_tic_format_to_vk(bc6h, [ComponentType::Float; 4], true),
            Err(UnsupportedHostFormatReason::TicFormatNotImplemented)
        );
        assert_eq!(
            map_tic_format_to_vk(bc6h, [ComponentType::Unorm; 4], false),
            Err(UnsupportedHostFormatReason::TicFormatNotImplemented)
        );
    }
}

#[test]
fn switch2_tic_format_42_x8z24_maps_to_depth() {
    use super::super::formats::{map_tic_format_to_vk, tic_format_aspect};
    use viberden_hw_spec::maxwell::{ComponentType, TextureFormat};

    let u = ComponentType::Unorm;
    let ui = ComponentType::Uint;
    let tf = TextureFormat::from_raw(42).unwrap();
    assert_eq!(tf.raw(), 0x2A);
    assert_eq!(tic_format_aspect(tf), vk::ImageAspectFlags::DEPTH);
    for ct in [[u, u, u, u], [u, ui, ui, ui], [u, ui, u, u]] {
        assert_eq!(
            map_tic_format_to_vk(tf, ct, false),
            Ok(vk::Format::D32_SFLOAT)
        );
        assert!(map_tic_format_to_vk(tf, ct, true).is_err());
    }
    assert!(map_tic_format_to_vk(tf, [ui, ui, ui, ui], false).is_err());
}

#[test]
fn present_sample_view_format_aliases_srgb_rts_to_unorm() {
    assert_eq!(
        Maxwell3dVkSession::present_sample_view_format(vk::Format::R8G8B8A8_SRGB),
        vk::Format::R8G8B8A8_UNORM
    );
    assert_eq!(
        Maxwell3dVkSession::present_sample_view_format(vk::Format::B8G8R8A8_SRGB),
        vk::Format::B8G8R8A8_UNORM
    );
    assert_eq!(
        Maxwell3dVkSession::present_sample_view_format(vk::Format::R8G8B8A8_UNORM),
        vk::Format::R8G8B8A8_UNORM
    );
    assert_eq!(
        Maxwell3dVkSession::present_sample_view_format(vk::Format::B8G8R8A8_UNORM),
        vk::Format::B8G8R8A8_UNORM
    );
    assert_eq!(
        Maxwell3dVkSession::present_sample_view_format(vk::Format::A2B10G10R10_UNORM_PACK32),
        vk::Format::A2B10G10R10_UNORM_PACK32
    );
}

#[test]
fn normalize_present_crop_elides_full_surface_identity_crop() {
    assert_eq!(
        Maxwell3dVkSession::normalize_present_crop(Some([0, 0, 2560, 1440]), 2560, 1440),
        None
    );
    assert_eq!(
        Maxwell3dVkSession::normalize_present_crop(Some([0, 0, 1920, 1080]), 2560, 1440),
        Some([0, 0, 1920, 1080])
    );
    assert_eq!(
        Maxwell3dVkSession::normalize_present_crop(Some([16, 0, 2544, 1440]), 2560, 1440),
        Some([16, 0, 2544, 1440])
    );
    assert_eq!(
        Maxwell3dVkSession::normalize_present_crop(None, 2560, 1440),
        None
    );
}
