//! Storage buffers in shaders.

use std::sync::Arc;

use viberden_gpu_core::PixelFormat;
use viberden_hw_spec::maxwell::MaxwellRtFormat;
use viberden_policy::PolicySet;
use viberden_shader::{MaxwellHeader, ShaderStage};

use super::super::requests::ResidentSsboUpdate;
use super::super::ssbos::{EarlyCopy, FinishedEarlyCopy, SsboPart};
use super::super::vertex::{
    Maxwell3dTopology, Maxwell3dVertexAttribute, Maxwell3dVertexFormat, Maxwell3dVertexInputRate,
    Maxwell3dVertexLayout, Maxwell3dVertexStreamLayout,
};
use super::super::viewport::{Maxwell3dScissor, Maxwell3dViewport};
use super::super::{Maxwell3dDrawDesc, Maxwell3dSessionConfig, Maxwell3dVkSession, SsboReadback};
use super::{
    PRED_PT, build_stream, enc_exit, enc_mov32i, fullscreen_triangle_verts, new_async_session,
    pos_only_layout, vs_passthrough_pos,
};
use crate::maxwell_3d_state::{BlendState, DepthState, RasterizerState, StencilState};
use crate::{VkBackendError, VkHeadlessConfig, VkHeadlessContext};

#[test]
fn rtx_w22b_robust_buffer_access2_absent_fails_closed() {
    let ctx = VkHeadlessContext::new_with_robust_buffer_access2(
        &VkHeadlessConfig {
            require_validation: true,
            extra_instance_extensions: Vec::new(),
            extra_device_extensions: Vec::new(),
            device_name_filter: None,
        },
        false,
    )
    .unwrap();
    assert!(!ctx.robust_buffer_access2_enabled());
    let policies = PolicySet::resolve(&[], None).effective;
    let cfg = Maxwell3dSessionConfig::from_policy_set(4, 4, PixelFormat::Rgba8Unorm, &policies);
    let mut session = Maxwell3dVkSession::new(ctx, &cfg).unwrap();
    assert!(!session.device_limits().robust_buffer_access2);
    session.clear_target(Some([0.0; 4]), None).unwrap();

    let ldc64_r0 = (0xEF90u64 << 48) | (5u64 << 48) | PRED_PT | (0x10u64 << 20) | (255u64 << 8);
    let fs_red = build_stream(
        MaxwellHeader::synthetic_fragment(&[], 0xF, false),
        &[
            ldc64_r0,
            enc_mov32i(2, 1),
            0xEBF9_0000_0007_0002u64, // @PT RED.E.ADD.U32 [R0], R2
            enc_mov32i(0, 1.0_f32.to_bits()),
            enc_mov32i(1, 0.0_f32.to_bits()),
            enc_mov32i(2, 0.0_f32.to_bits()),
            enc_mov32i(3, 1.0_f32.to_bits()),
            enc_exit(),
        ],
    );
    let vs = vs_passthrough_pos();
    let layout = pos_only_layout();
    let verts = fullscreen_triangle_verts();
    let mut cbuf0 = vec![0u8; 32];
    cbuf0[16..24].copy_from_slice(&0x10000u64.to_le_bytes());
    let desc = Maxwell3dDrawDesc {
        vs_bytecode: &vs,
        gs_bytecode: None,
        fs_bytecode: &fs_red,
        topology: Maxwell3dTopology::TriangleList,
        vertex_layout: &layout,
        vertex_buffers: &[(0, &verts)],
        cbufs: &[(ShaderStage::Fragment, 0, &cbuf0)],
        viewport: Maxwell3dViewport::full_target(4, 4).unwrap(),
        scissor: Maxwell3dScissor::full_target(4, 4),
        depth_state: DepthState::default(),
        stencil_state: StencilState::default(),
        blend_state: BlendState::default(),
        rasterizer_state: RasterizerState::default(),
    };
    let ssbo_binding = viberden_shader::ssbo_descriptor_binding(ShaderStage::Fragment, 0);
    let ssbo_buf = [0u8; 64];
    let err = session
        .draw_arrays_instanced_mrt_with_ssbos(
            &desc,
            &[],
            &[(ShaderStage::Fragment, ssbo_binding, &ssbo_buf)],
            3,
            1,
            0,
            0,
        )
        .unwrap_err();
    assert_eq!(
        err,
        VkBackendError::MissingBaselineFeature(
            "VK_EXT_robustness2::robustBufferAccess2 required for SSBO bindings"
        )
    );
    session.finish().unwrap();
}

#[test]
fn rtx_w22b_d_w21_3_imad_hi_neg_ab_gpu_numerical() {
    use super::super::formats::Maxwell3dClearColor;

    let ctx = VkHeadlessContext::new(&VkHeadlessConfig {
        require_validation: true,
        extra_instance_extensions: Vec::new(),
        extra_device_extensions: Vec::new(),
        device_name_filter: None,
    })
    .unwrap();
    let policies = PolicySet::resolve(&[], None).effective;
    let cfg = Maxwell3dSessionConfig::from_policy_set_rt(
        4,
        4,
        MaxwellRtFormat::R32G32B32A32Uint,
        &policies,
    );
    let mut session = Maxwell3dVkSession::new(ctx, &cfg).unwrap();
    session
        .clear_target_typed(Some(Maxwell3dClearColor::Uint([0, 0, 0, 0])), None)
        .unwrap();

    let enc_imad_hi_neg_ab = |dst: u64, src_a: u64, src_b: u64| -> u64 {
        (0x5A00u64 << 48)
            | (1u64 << 54) // hi
            | (1u64 << 52) // neg_ab
            | PRED_PT
            | (255u64 << 39) // src_c = RZ
            | (src_b << 20)
            | (src_a << 8)
            | dst
    };
    let fs = build_stream(
        MaxwellHeader::synthetic_fragment(&[], 0xF, false),
        &[
            enc_mov32i(4, 1),
            enc_mov32i(5, 0x0001_0000),
            enc_mov32i(6, 0x0001_0001),
            enc_mov32i(7, 0),
            enc_imad_hi_neg_ab(0, 4, 4), // -(1 * 1) >> 32 = 0xFFFF_FFFF (borrow=1)
            enc_imad_hi_neg_ab(1, 5, 5), // -(0x10000 * 0x10000) >> 32 = 0xFFFF_FFFF (lo==0, borrow=0)
            enc_imad_hi_neg_ab(2, 5, 6), // -(0x10000 * 0x10001) >> 32 = 0xFFFF_FFFE (borrow=1)
            enc_imad_hi_neg_ab(3, 7, 7), // -(0 * 0) >> 32 = 0x0000_0000 (lo==0, borrow=0)
            enc_exit(),
        ],
    );
    let vs = vs_passthrough_pos();
    let layout = pos_only_layout();
    let verts = fullscreen_triangle_verts();
    let desc = Maxwell3dDrawDesc {
        vs_bytecode: &vs,
        gs_bytecode: None,
        fs_bytecode: &fs,
        topology: Maxwell3dTopology::TriangleList,
        vertex_layout: &layout,
        vertex_buffers: &[(0, &verts)],
        cbufs: &[],
        viewport: Maxwell3dViewport::full_target(4, 4).unwrap(),
        scissor: Maxwell3dScissor::full_target(4, 4),
        depth_state: DepthState::default(),
        stencil_state: StencilState::default(),
        blend_state: BlendState::default(),
        rasterizer_state: RasterizerState::default(),
    };
    session.draw_arrays(&desc, 3, 0).unwrap();
    let raw = session.readback_color_raw().unwrap();
    let r0 = u32::from_le_bytes(raw[0..4].try_into().unwrap());
    let r1 = u32::from_le_bytes(raw[4..8].try_into().unwrap());
    let r2 = u32::from_le_bytes(raw[8..12].try_into().unwrap());
    let r3 = u32::from_le_bytes(raw[12..16].try_into().unwrap());
    assert_eq!(r0, 0xFFFF_FFFF, "IMAD.HI neg_ab (1*1) must borrow");
    assert_eq!(
        r1, 0xFFFF_FFFF,
        "IMAD.HI neg_ab (0x10000^2, lo==0) must not borrow"
    );
    assert_eq!(
        r2, 0xFFFF_FFFE,
        "IMAD.HI neg_ab (0x10000*0x10001) must borrow"
    );
    assert_eq!(r3, 0x0000_0000, "IMAD.HI neg_ab (0*0) must be 0");
    session.finish().unwrap();
}

#[test]
fn rtx_w22b_ssbo_stg_ldg_atom_red_coherence_and_oob_robustness2() {
    use super::super::formats::Maxwell3dClearColor;

    let ctx = VkHeadlessContext::new(&VkHeadlessConfig {
        require_validation: true,
        extra_instance_extensions: Vec::new(),
        extra_device_extensions: Vec::new(),
        device_name_filter: None,
    })
    .unwrap();
    assert!(ctx.robust_buffer_access2_enabled());
    let policies = PolicySet::resolve(&[], None).effective;
    let cfg = Maxwell3dSessionConfig::from_policy_set_rt(
        4,
        4,
        MaxwellRtFormat::R32G32B32A32Uint,
        &policies,
    );
    let mut session = Maxwell3dVkSession::new(ctx, &cfg).unwrap();
    session
        .clear_target_typed(Some(Maxwell3dClearColor::Uint([0; 4])), None)
        .unwrap();

    let ldc64_r0 = (0xEF90u64 << 48) | (5u64 << 48) | PRED_PT | (0x10u64 << 20) | (255u64 << 8);
    let stg_off8_r4 = (0xEED8u64 << 48) | (4u64 << 48) | (1u64 << 45) | PRED_PT | (8u64 << 20) | 4;
    // Predicated RED under @!PT (pred = 15 = !PT -> always false) at offset 0xC.
    let pred_false_red =
        (0xEBF9_0000_0007_0002u64 & !(0xFu64 << 16)) | (0xFu64 << 16) | (0xCu64 << 28);
    let fs_write = build_stream(
        MaxwellHeader::synthetic_fragment(&[], 0xF, false),
        &[
            ldc64_r0,
            enc_mov32i(2, 1),
            enc_mov32i(4, 0xCAFE_BABE),
            0xEBF9_0000_0007_0002u64, // @PT RED.E.ADD.U32 [R0], R2
            0xEBF9_0000_4007_0002u64, // @PT RED.E.ADD.U32 [R0 + 0x4], R2
            stg_off8_r4,              // @PT STG.E.U32 [R0 + 0x8], R4
            pred_false_red,           // @!PT RED.E.ADD.U32 [R0 + 0xC], R2 (must NOT execute)
            enc_mov32i(0, 1),
            enc_mov32i(1, 0),
            enc_mov32i(2, 0),
            enc_mov32i(3, 1),
            enc_exit(),
        ],
    );

    let vs = vs_passthrough_pos();
    let layout = pos_only_layout();
    let verts = fullscreen_triangle_verts();
    // Guest VA = 0x10004 -> sub_offset = 4 inside 16B-aligned SSBO!
    let mut cbuf0 = vec![0u8; 32];
    cbuf0[16..24].copy_from_slice(&0x10004u64.to_le_bytes());
    let ssbo_binding = viberden_shader::ssbo_descriptor_binding(ShaderStage::Fragment, 0);
    let mut ssbo_init = vec![0u8; 64];
    ssbo_init[0..4].copy_from_slice(&0x1111_2222u32.to_le_bytes());

    let desc_write = Maxwell3dDrawDesc {
        vs_bytecode: &vs,
        gs_bytecode: None,
        fs_bytecode: &fs_write,
        topology: Maxwell3dTopology::TriangleList,
        vertex_layout: &layout,
        vertex_buffers: &[(0, &verts)],
        cbufs: &[(ShaderStage::Fragment, 0, &cbuf0)],
        viewport: Maxwell3dViewport::full_target(4, 4).unwrap(),
        scissor: Maxwell3dScissor::full_target(4, 4),
        depth_state: DepthState::default(),
        stencil_state: StencilState::default(),
        blend_state: BlendState::default(),
        rasterizer_state: RasterizerState::default(),
    };
    let readbacks = session
        .draw_arrays_instanced_mrt_with_ssbos(
            &desc_write,
            &[],
            &[(ShaderStage::Fragment, ssbo_binding, &ssbo_init)],
            3,
            1,
            0,
            0,
        )
        .unwrap();
    assert_eq!(readbacks.len(), 1);
    assert_eq!(readbacks[0].0, ssbo_binding);
    assert_eq!(session.ssbo_conservative_dirty_bytes(), 64);
    let after_write = &readbacks[0].1;
    let w = |i: usize| u32::from_le_bytes(after_write[i * 4..(i + 1) * 4].try_into().unwrap());
    assert_eq!(w(0), 0x1111_2222, "prefix before sub_offset=4 untouched");
    assert_eq!(w(1), 16, "RED [R0] incremented once per 4x4 fragment");
    assert_eq!(w(2), 16, "RED [R0+4] incremented once per 4x4 fragment");
    assert_eq!(w(3), 0xCAFE_BABE, "STG [R0+8] wrote exact u32");
    assert_eq!(w(4), 0, "false-predicated RED [R0+12] must not modify SSBO");

    // Draw 2: GPU LDG coherence + OOB robustness2 (offset 0x200 > 64B -> reads 0, OOB STG dropped).
    let ldc64_r6 = (0xEF90u64 << 48) | (5u64 << 48) | PRED_PT | (0x10u64 << 20) | (255u64 << 8) | 6;
    let ldg_r0_r6_8 =
        (0xEED0u64 << 48) | (4u64 << 48) | (1u64 << 45) | PRED_PT | (8u64 << 20) | (6u64 << 8);
    let ldg_r1_r6_oob = (0xEED0u64 << 48)
        | (4u64 << 48)
        | (1u64 << 45)
        | PRED_PT
        | (0x200u64 << 20)
        | (6u64 << 8)
        | 1;
    let stg_r6_oob_r0 =
        (0xEED8u64 << 48) | (4u64 << 48) | (1u64 << 45) | PRED_PT | (0x200u64 << 20) | (6u64 << 8);
    let fs_read = build_stream(
        MaxwellHeader::synthetic_fragment(&[], 0xF, false),
        &[
            ldc64_r6,
            ldg_r0_r6_8,
            ldg_r1_r6_oob,
            stg_r6_oob_r0,
            enc_mov32i(2, 0),
            enc_mov32i(3, 0),
            enc_exit(),
        ],
    );
    let desc_read = Maxwell3dDrawDesc {
        fs_bytecode: &fs_read,
        ..desc_write
    };
    let readbacks2 = session
        .draw_arrays_instanced_mrt_with_ssbos(
            &desc_read,
            &[],
            &[(ShaderStage::Fragment, ssbo_binding, after_write)],
            3,
            1,
            0,
            0,
        )
        .unwrap();
    assert_eq!(
        readbacks2[0].1, *after_write,
        "OOB STG must not corrupt SSBO"
    );
    let rt_raw = session.readback_color_raw().unwrap();
    let out_r0 = u32::from_le_bytes(rt_raw[0..4].try_into().unwrap());
    let out_r1 = u32::from_le_bytes(rt_raw[4..8].try_into().unwrap());
    assert_eq!(out_r0, 0xCAFE_BABE, "GPU LDG must observe Draw 1 STG");
    assert_eq!(out_r1, 0, "OOB LDG with robustBufferAccess2 must read 0");
    session.finish().unwrap();
}

#[test]
fn rtx_w22b_subword_ldg_unaligned_guest_va() {
    use super::super::formats::Maxwell3dClearColor;

    let ctx = VkHeadlessContext::new(&VkHeadlessConfig {
        require_validation: true,
        extra_instance_extensions: Vec::new(),
        extra_device_extensions: Vec::new(),
        device_name_filter: None,
    })
    .unwrap();
    let policies = PolicySet::resolve(&[], None).effective;
    let cfg = Maxwell3dSessionConfig::from_policy_set_rt(
        4,
        4,
        MaxwellRtFormat::R32G32B32A32Uint,
        &policies,
    );
    let mut session = Maxwell3dVkSession::new(ctx, &cfg).unwrap();
    session
        .clear_target_typed(Some(Maxwell3dClearColor::Uint([0; 4])), None)
        .unwrap();

    let ldc64_r6 = (0xEF90u64 << 48) | (5u64 << 48) | PRED_PT | (0x10u64 << 20) | (255u64 << 8) | 6;
    // LDG.E.U16 R0, [R6 + 0] (guest_va = 0x10002 -> bytes [2..4] = 0xBEEF)
    let ldg_u16_0 = (0xEED0u64 << 48) | (2u64 << 48) | (1u64 << 45) | PRED_PT | (6u64 << 8);
    // LDG.E.U8 R1, [R6 + 1] (guest_va = 0x10003 -> byte [3] = 0xBE)
    let ldg_u8_1 = (0xEED0u64 << 48) | (1u64 << 45) | PRED_PT | (1u64 << 20) | (6u64 << 8) | 1;
    // LDG.E.U8 R2, [R6 + 2] (guest_va = 0x10004 -> byte [4] = 0x5A)
    let ldg_u8_2 = (0xEED0u64 << 48) | (1u64 << 45) | PRED_PT | (2u64 << 20) | (6u64 << 8) | 2;
    let fs = build_stream(
        MaxwellHeader::synthetic_fragment(&[], 0xF, false),
        &[
            ldc64_r6,
            ldg_u16_0,
            ldg_u8_1,
            ldg_u8_2,
            enc_mov32i(3, 0),
            enc_exit(),
        ],
    );
    let vs = vs_passthrough_pos();
    let layout = pos_only_layout();
    let verts = fullscreen_triangle_verts();
    let mut cbuf0 = vec![0u8; 32];
    cbuf0[16..24].copy_from_slice(&0x10002u64.to_le_bytes());
    let ssbo_binding = viberden_shader::ssbo_descriptor_binding(ShaderStage::Fragment, 0);
    let mut ssbo_bytes = vec![0u8; 32];
    ssbo_bytes[0..4].copy_from_slice(&0xBEEF_CAFEu32.to_le_bytes());
    ssbo_bytes[4..8].copy_from_slice(&0x1234_565Au32.to_le_bytes());

    let desc = Maxwell3dDrawDesc {
        vs_bytecode: &vs,
        gs_bytecode: None,
        fs_bytecode: &fs,
        topology: Maxwell3dTopology::TriangleList,
        vertex_layout: &layout,
        vertex_buffers: &[(0, &verts)],
        cbufs: &[(ShaderStage::Fragment, 0, &cbuf0)],
        viewport: Maxwell3dViewport::full_target(4, 4).unwrap(),
        scissor: Maxwell3dScissor::full_target(4, 4),
        depth_state: DepthState::default(),
        stencil_state: StencilState::default(),
        blend_state: BlendState::default(),
        rasterizer_state: RasterizerState::default(),
    };
    let _ = session
        .draw_arrays_instanced_mrt_with_ssbos(
            &desc,
            &[],
            &[(ShaderStage::Fragment, ssbo_binding, &ssbo_bytes)],
            3,
            1,
            0,
            0,
        )
        .unwrap();
    let raw = session.readback_color_raw().unwrap();
    assert_eq!(u32::from_le_bytes(raw[0..4].try_into().unwrap()), 0xBEEF);
    assert_eq!(u32::from_le_bytes(raw[4..8].try_into().unwrap()), 0xBE);
    assert_eq!(u32::from_le_bytes(raw[8..12].try_into().unwrap()), 0x5A);
    session.finish().unwrap();
}

#[test]
fn rtx_w22b_ssbo_logical_bounds_and_prefix_sentinels() {
    use super::super::formats::Maxwell3dClearColor;

    let ctx = VkHeadlessContext::new(&VkHeadlessConfig {
        require_validation: true,
        extra_instance_extensions: Vec::new(),
        extra_device_extensions: Vec::new(),
        device_name_filter: None,
    })
    .unwrap();
    let policies = PolicySet::resolve(&[], None).effective;
    let cfg = Maxwell3dSessionConfig::from_policy_set_rt(
        1,
        1,
        MaxwellRtFormat::R32G32B32A32Uint,
        &policies,
    );
    let mut session = Maxwell3dVkSession::new(ctx, &cfg).unwrap();
    session
        .clear_target_typed(Some(Maxwell3dClearColor::Uint([0; 4])), None)
        .unwrap();

    // Exact #249 [B1] + #253 scenario:
    // guest_va = 0x1000C, logical_size = 8, align = 16 -> aligned_base = 0x10000, sub_offset = 12,
    // physical_range = 20 bytes:
    //   [0..4]   = 0xDEAD_0000 (prefix sentinel)
    //   [4..8]   = 0xDEAD_0004 (prefix sentinel)
    //   [8..12]  = 0xDEAD_0008 (prefix sentinel at relative -4!)
    //   [12..16] = 0x0000_0100 (logical +0)
    //   [16..20] = 0x0000_0200 (logical +4, last valid u32)
    let ldc64_r6 = (0xEF90u64 << 48) | (5u64 << 48) | PRED_PT | (0x10u64 << 20) | (255u64 << 8) | 6;
    let mov_reg =
        |dst: u64, src: u64| (0x5C98u64 << 48) | PRED_PT | (0xFu64 << 39) | (src << 20) | dst;
    let neg4_24 = 0xFF_FFFCu64;
    let neg4_20 = 0xF_FFFCu64;
    let ldg_sz = |sz: u64, dst: u64, addr: u64, off: u64| {
        (0xEED0u64 << 48) | (sz << 48) | (1u64 << 45) | PRED_PT | (off << 20) | (addr << 8) | dst
    };
    let stg_sz = |sz: u64, data: u64, addr: u64, off: u64| {
        (0xEED8u64 << 48) | (sz << 48) | (1u64 << 45) | PRED_PT | (off << 20) | (addr << 8) | data
    };
    let red_add = |addr: u64, off20: u64, val: u64| {
        (0xEBF8u64 << 48) | (1u64 << 48) | (off20 << 28) | PRED_PT | (addr << 8) | val
    };
    let atom_add = |dst: u64, addr: u64, off20: u64, val: u64| {
        (0xED00u64 << 48) | (1u64 << 48) | (off20 << 28) | (val << 20) | PRED_PT | (addr << 8) | dst
    };
    // Dynamic base R8:R9 = R6:R7 + (-4) via IADD R8, R6, R10; MOV R9, R7.
    let iadd_r8_r6_r10 = (0x5C10u64 << 48) | PRED_PT | (10u64 << 20) | (6u64 << 8) | 8;

    let fs = build_stream(
        MaxwellHeader::synthetic_fragment(&[], 0xF, false),
        &[
            ldc64_r6,
            enc_mov32i(10, (-4i32).cast_unsigned()),
            enc_mov32i(12, 0xBAD0_1111),
            enc_mov32i(13, 0xBAD0_2222),
            enc_mov32i(14, 1),
            iadd_r8_r6_r10,
            mov_reg(9, 7),
            // Static & dynamic prefix (-4 -> physical +8): must ALL be dropped / return 0!
            stg_sz(4, 12, 6, neg4_24),    // static STG.32 [R6 - 4]
            stg_sz(4, 12, 8, 0),          // dynamic STG.32 [R8 + 0]
            stg_sz(5, 12, 6, neg4_24),    // static STG.64 [R6 - 4] (must NOT wrap lane 1 to +0!)
            red_add(6, neg4_20, 14),      // static RED [R6 - 4]
            red_add(8, 0, 14),            // dynamic RED [R8 + 0]
            atom_add(15, 6, neg4_20, 14), // static ATOM [R6 - 4] -> R15 must be 0
            // Upper-bound straddle (#253): STG.64 at +4 (bytes 16..24 > 20) must leave +4 intact!
            stg_sz(5, 12, 6, 4),
            // Upper OOB (+8 -> physical +20): must be dropped!
            stg_sz(4, 12, 6, 8),
            red_add(6, 8, 14),
            // Valid +0: RED adds 1 (0x100 -> 0x101).
            red_add(6, 0, 14),
            // Outputs:
            // R0 = LDG.32 [R6 - 4] | R15 (ATOM [R6 - 4] return; both must be 0, [D2])
            // R1 = LDG.32 [R6 + 8] (must be 0)
            // R2:R3 = LDG.64 [R6 + 4] (upper-bound straddle -> BOTH lanes must be 0!)
            ldg_sz(4, 0, 6, neg4_24),
            (0x5C47u64 << 48) | (1u64 << 41) | PRED_PT | (15u64 << 20), // LOP.OR PT, R0, R0, R15
            ldg_sz(4, 1, 6, 8),
            ldg_sz(5, 2, 6, 4),
            enc_exit(),
        ],
    );
    let vs = vs_passthrough_pos();
    let layout = pos_only_layout();
    let verts = fullscreen_triangle_verts();
    let mut cbuf0 = vec![0u8; 32];
    cbuf0[16..24].copy_from_slice(&0x1000Cu64.to_le_bytes());
    let ssbo_binding = viberden_shader::ssbo_descriptor_binding(ShaderStage::Fragment, 0);
    let ssbo_init: Vec<u8> = [0xDEAD_0000u32, 0xDEAD_0004, 0xDEAD_0008, 0x100, 0x200]
        .into_iter()
        .flat_map(u32::to_le_bytes)
        .collect();

    let desc = Maxwell3dDrawDesc {
        vs_bytecode: &vs,
        gs_bytecode: None,
        fs_bytecode: &fs,
        topology: Maxwell3dTopology::TriangleList,
        vertex_layout: &layout,
        vertex_buffers: &[(0, &verts)],
        cbufs: &[(ShaderStage::Fragment, 0, &cbuf0)],
        viewport: Maxwell3dViewport::full_target(1, 1).unwrap(),
        scissor: Maxwell3dScissor::full_target(1, 1),
        depth_state: DepthState::default(),
        stencil_state: StencilState::default(),
        blend_state: BlendState::default(),
        rasterizer_state: RasterizerState::default(),
    };
    let rb = session
        .draw_arrays_instanced_mrt_with_ssbos(
            &desc,
            &[],
            &[(ShaderStage::Fragment, ssbo_binding, &ssbo_init)],
            3,
            1,
            0,
            0,
        )
        .unwrap();
    let out_words: Vec<u32> = rb[0]
        .1
        .as_chunks::<4>()
        .0
        .iter()
        .map(|c| u32::from_le_bytes(*c))
        .collect();
    assert_eq!(
        out_words,
        vec![
            0xDEAD_0000,
            0xDEAD_0004,
            0xDEAD_0008,
            0x0000_0101,
            0x0000_0200
        ],
        "prefix sentinels + straddling STG.64 +4 untouched; only valid RED +0 applied"
    );
    let rt_raw = session.readback_color_raw().unwrap();
    let rt_words: Vec<u32> = rt_raw
        .as_chunks::<4>()
        .0
        .iter()
        .map(|c| u32::from_le_bytes(*c))
        .collect();
    assert_eq!(
        rt_words,
        vec![0, 0, 0, 0],
        "LDG -4, ATOM -4, LDG +8, LDG.64 +4 all 0"
    );
    assert_eq!(session.finish().unwrap().error_count, 0);
}

#[test]
fn rtx_w22b_b1_ssbo_subword_ldg_u8_u16_tail_and_oob() {
    use super::super::formats::Maxwell3dClearColor;

    let ctx = VkHeadlessContext::new(&VkHeadlessConfig {
        require_validation: true,
        extra_instance_extensions: Vec::new(),
        extra_device_extensions: Vec::new(),
        device_name_filter: None,
    })
    .unwrap();
    let policies = PolicySet::resolve(&[], None).effective;
    let cfg = Maxwell3dSessionConfig::from_policy_set_rt(
        1,
        1,
        MaxwellRtFormat::R32G32B32A32Uint,
        &policies,
    );
    let mut session = Maxwell3dVkSession::new(ctx, &cfg).unwrap();
    session
        .clear_target_typed(Some(Maxwell3dClearColor::Uint([0; 4])), None)
        .unwrap();
    let ldc64_r6 = (0xEF90u64 << 48) | (5u64 << 48) | PRED_PT | (255u64 << 8) | 6;
    let ldg_sz = |sz: u64, dst: u64, addr: u64, off: u64| {
        (0xEED0u64 << 48) | (sz << 48) | (1u64 << 45) | PRED_PT | (off << 20) | (addr << 8) | dst
    };
    let neg1_24 = 0xFF_FFFFu64;
    // Tight 8-byte SSBO (sub_off = 0, phys_bytes = 8):
    // R0 = LDG.E.U8  [R6 + 7] -> 0x88 (last byte, must NOT be dropped!)
    // R1 = LDG.E.U16 [R6 + 6] -> 0x8877 (last halfword, must NOT be dropped!)
    // R2 = LDG.E.U16 [R6 + 7] -> 0 (straddling halfword at phys_bytes - 1 -> 0!)
    // R3 = LDG.E.U8  [R6 + 8] | LDG.E.U8 [R6 - 1] -> 0 (both OOB!)
    let fs = build_stream(
        MaxwellHeader::synthetic_fragment(&[], 0xF, false),
        &[
            ldc64_r6,
            ldg_sz(0, 0, 6, 7),
            ldg_sz(2, 1, 6, 6),
            ldg_sz(2, 2, 6, 7),
            ldg_sz(0, 3, 6, 8),
            ldg_sz(0, 4, 6, neg1_24),
            (0x5C47u64 << 48) | (1u64 << 41) | PRED_PT | (4u64 << 20) | (3u64 << 8) | 3, // LOP.OR PT, R3, R3, R4
            enc_exit(),
        ],
    );
    let vs = vs_passthrough_pos();
    let layout = pos_only_layout();
    let verts = fullscreen_triangle_verts();
    let mut cbuf0 = vec![0u8; 16];
    cbuf0[0..8].copy_from_slice(&0x10000u64.to_le_bytes());
    let ssbo_binding = viberden_shader::ssbo_descriptor_binding(ShaderStage::Fragment, 0);
    let ssbo_init = [0x11u8, 0x22, 0x33, 0x44, 0x55, 0x66, 0x77, 0x88];
    let desc = Maxwell3dDrawDesc {
        vs_bytecode: &vs,
        gs_bytecode: None,
        fs_bytecode: &fs,
        topology: Maxwell3dTopology::TriangleList,
        vertex_layout: &layout,
        vertex_buffers: &[(0, &verts)],
        cbufs: &[(ShaderStage::Fragment, 0, &cbuf0)],
        viewport: Maxwell3dViewport::full_target(1, 1).unwrap(),
        scissor: Maxwell3dScissor::full_target(1, 1),
        depth_state: DepthState::default(),
        stencil_state: StencilState::default(),
        blend_state: BlendState::default(),
        rasterizer_state: RasterizerState::default(),
    };
    session
        .draw_arrays_instanced_mrt_with_ssbos(
            &desc,
            &[],
            &[(ShaderStage::Fragment, ssbo_binding, &ssbo_init)],
            3,
            1,
            0,
            0,
        )
        .unwrap();
    let rt_raw = session.readback_color_raw().unwrap();
    let rt_words: Vec<u32> = rt_raw
        .as_chunks::<4>()
        .0
        .iter()
        .map(|c| u32::from_le_bytes(*c))
        .collect();
    assert_eq!(rt_words, vec![0x88, 0x8877, 0, 0]);
    assert_eq!(session.finish().unwrap().error_count, 0);
}

#[test]
fn rtx_w26a1_shared_backing_ssbo_aliasing() {
    use super::super::Maxwell3dSharedSsboGroup;
    use super::super::pipeline_disk_cache::{
        load_pipeline_cache_from_disk, save_pipeline_cache_to_disk,
    };

    let ctx = VkHeadlessContext::new(&VkHeadlessConfig {
        require_validation: true,
        extra_instance_extensions: Vec::new(),
        extra_device_extensions: Vec::new(),
        device_name_filter: None,
    })
    .unwrap();
    let policies = PolicySet::resolve(&[], None).effective;
    let cfg = Maxwell3dSessionConfig::from_policy_set(1, 1, PixelFormat::Rgba8Unorm, &policies);
    let mut session = Maxwell3dVkSession::new(ctx, &cfg).unwrap();

    // FS with TWO RW SSBO bindings (c[0][0..8] and c[0][8..16]) pointing to the SAME shared
    // VkBuffer: writes 0x1234_5678 through SSBO 0, reads it back through SSBO 1, ORs 0x0000_0001
    // (via LOP32I/IADD32I -> 0x1234_5679), and stores back through SSBO 1.
    let enc_ldc64 = |dest: u8, cb: u8, off: u16| -> u64 {
        (0xEF90_u64 << 48)
            | (5u64 << 48)
            | (u64::from(cb & 0x1F) << 36)
            | (u64::from(off) << 20)
            | PRED_PT
            | (0xFFu64 << 8)
            | u64::from(dest)
    };
    let ldg_u32 = |dest: u8, addr: u8, off: u32| -> u64 {
        (0xEED4_u64 << 48)
            | (1u64 << 45)
            | (u64::from(off & 0x00FF_FFFF) << 20)
            | PRED_PT
            | (u64::from(addr) << 8)
            | u64::from(dest)
    };
    let stg_u32 = |addr: u8, val: u8, off: u32| -> u64 {
        (0xEEDC_u64 << 48)
            | (1u64 << 45)
            | (u64::from(off & 0x00FF_FFFF) << 20)
            | PRED_PT
            | (u64::from(addr) << 8)
            | u64::from(val)
    };
    let iadd32i = |dest: u8, src: u8, imm: u32| -> u64 {
        (0x1C00_u64 << 48)
            | (u64::from(imm) << 20)
            | PRED_PT
            | (u64::from(src) << 8)
            | u64::from(dest)
    };

    let vs = vs_passthrough_pos();
    let fs = build_stream(
        MaxwellHeader::synthetic_fragment(&[], 0xF, false),
        &[
            enc_ldc64(2, 0, 0),         // R2..R3 = SSBO 0 ptr
            enc_ldc64(4, 0, 8),         // R4..R5 = SSBO 1 ptr (same shared VkBuffer!)
            enc_mov32i(6, 0x1234_5678), // R6 = 0x1234_5678
            stg_u32(2, 6, 0),           // SSBO0[0] = 0x1234_5678
            ldg_u32(7, 4, 0),           // R7 = SSBO1[0] (reads 0x1234_5678 coherently!)
            iadd32i(7, 7, 1),           // R7 = 0x1234_5679
            stg_u32(4, 7, 4),           // SSBO1[1] = 0x1234_5679
            enc_mov32i(0, 1.0_f32.to_bits()),
            enc_mov32i(1, 0.0_f32.to_bits()),
            enc_mov32i(2, 0.0_f32.to_bits()),
            enc_mov32i(3, 1.0_f32.to_bits()),
            enc_exit(),
        ],
    );

    let layout = Maxwell3dVertexLayout {
        streams: vec![Maxwell3dVertexStreamLayout {
            binding: 0,
            stride: 8,
            input_rate: Maxwell3dVertexInputRate::Vertex,
        }],
        attributes: vec![Maxwell3dVertexAttribute {
            location: 0,
            binding: 0,
            format: Maxwell3dVertexFormat::Float2,
            offset: 0,
        }],
    };
    let tri: Vec<u8> = [-1.0_f32, -1.0, 3.0, -1.0, -1.0, 3.0]
        .iter()
        .flat_map(|f| f.to_le_bytes())
        .collect();
    let cb0 = vec![0u8; 32];
    let desc = Maxwell3dDrawDesc {
        vs_bytecode: &vs,
        gs_bytecode: None,
        fs_bytecode: &fs,
        topology: Maxwell3dTopology::TriangleList,
        vertex_layout: &layout,
        vertex_buffers: &[(0, &tri)],
        cbufs: &[(ShaderStage::Fragment, 0, &cb0)],
        viewport: Maxwell3dViewport::full_target(1, 1).unwrap(),
        scissor: Maxwell3dScissor::full_target(1, 1),
        depth_state: DepthState::default(),
        stencil_state: StencilState::default(),
        blend_state: BlendState::default(),
        rasterizer_state: RasterizerState::default(),
    };
    let b0 = viberden_shader::ssbo_descriptor_binding(ShaderStage::Fragment, 0);
    let b1 = viberden_shader::ssbo_descriptor_binding(ShaderStage::Fragment, 1);
    let shared_bytes = vec![0u8; 64];
    let members = [
        (ShaderStage::Fragment, b0, 0u64, 64u64),
        (ShaderStage::Fragment, b1, 0u64, 64u64),
    ];
    let shared_groups = [Maxwell3dSharedSsboGroup {
        readback_binding: b0,
        writable: true,
        bytes: &shared_bytes,
        members: &members,
    }];
    session.clear_target(Some([0.0; 4]), None).unwrap();
    let (ssbo_rb, _) = session
        .draw_arrays_instanced_mrt_with_shared_resources(
            &desc,
            &[],
            &[],
            &shared_groups,
            &[],
            3,
            1,
            0,
            0,
        )
        .unwrap();
    assert_eq!(ssbo_rb.len(), 1);
    assert_eq!(ssbo_rb[0].0, b0);
    let w0 = u32::from_le_bytes(ssbo_rb[0].1[0..4].try_into().unwrap());
    let w1 = u32::from_le_bytes(ssbo_rb[0].1[4..8].try_into().unwrap());
    assert_eq!(w0, 0x1234_5678);
    assert_eq!(w1, 0x1234_5679);

    // Also verify pipeline_cache_identity + export + disk round-trip on live RX 9070 XT.
    let ident = session.pipeline_cache_identity().unwrap();
    let driver_blob = session.export_pipeline_cache_bytes().unwrap();
    let cache_path = std::env::temp_dir().join(format!(
        "viberden-w26a1-live-pcache-{}.vbpca",
        std::process::id()
    ));
    save_pipeline_cache_to_disk(&cache_path, &ident, &driver_blob).unwrap();
    let (reloaded, diag) = load_pipeline_cache_from_disk(&cache_path, &ident);
    assert_eq!(reloaded.as_deref(), Some(driver_blob.as_slice()));
    assert!(diag.is_none());
    let _ = std::fs::remove_file(&cache_path);

    assert_eq!(session.finish().unwrap().error_count, 0);
}

fn upload_of(content_id: u64, bytes: Vec<u8>) -> ResidentSsboUpdate {
    ResidentSsboUpdate::Upload {
        content_id,
        bytes: Arc::new(bytes),
        host_cached: true,
    }
}

/// What the GPU changed on `spans` of a buffer that it wrote.
fn back(
    session: &mut Maxwell3dVkSession,
    content_id: u64,
    spans: &[(u64, u64)],
) -> Vec<SsboReadback> {
    let spans = spans.to_vec();
    session
        .readback_dirty_resident_ssbos(Some(&[SsboPart { content_id, spans }]))
        .unwrap()
}

/// Where the device buffer differs from the bytes the CPU side believes it holds.
fn gpu_differences(
    session: &mut Maxwell3dVkSession,
    content_id: u64,
    len: usize,
) -> Vec<(usize, Vec<u8>)> {
    session
        .resident_ssbos
        .mark_dirty_range(content_id, 0, len)
        .unwrap();
    let mut readbacks = back(session, content_id, &[(0, len as u64)]);
    assert_eq!(readbacks.len(), 1);
    readbacks.remove(0).1
}

#[test]
fn a_buffer_upload_goes_out_with_the_batch_whose_arena_holds_its_bytes() {
    let mut session = new_async_session(4, 4);
    session
        .upload_resident_ssbos(&[upload_of(1, vec![0x5A; 4096])])
        .unwrap();
    // Preparing the rest of a draw may submit the batch, and its arena serves the uploads that come
    // after the next one. A long copy keeps the device busy while that arena is written again.
    session.submit_pending_batch_async().unwrap();
    session.wait_all_in_flight_batches().unwrap();
    session
        .upload_resident_ssbos(&[upload_of(2, vec![0xEE; 64 << 20])])
        .unwrap();
    session
        .upload_resident_ssbos(&[upload_of(3, vec![0xEE; 4096])])
        .unwrap();
    session.submit_pending_batch_async().unwrap();
    session
        .upload_resident_ssbos(&[upload_of(4, vec![0xEE; 4096])])
        .unwrap();
    assert_eq!(gpu_differences(&mut session, 1, 4096), Vec::new());
    session.finish().unwrap();
}

#[test]
fn the_last_of_several_writes_to_the_same_bytes_is_the_one_the_buffer_keeps() {
    let mut session = new_async_session(4, 4);
    session
        .upload_resident_ssbos(&[
            upload_of(1, vec![1; 64]),
            ResidentSsboUpdate::Patch {
                content_id: 1,
                patches: vec![(0, vec![2; 0x34]), (0x30, vec![3; 0x10])],
                overlay_patch_seq: None,
            },
        ])
        .unwrap();
    assert_eq!(gpu_differences(&mut session, 1, 64), Vec::new());
    session.finish().unwrap();
}

const PART: u64 = 0x1_0000;

/// What the buffer of [`session_with_written_buffer`] has at `offset`, never zero.
fn written_byte(offset: usize) -> u8 {
    u8::try_from(offset % 251).unwrap().saturating_add(1)
}

/// A session with a buffer of four parts that the GPU wrote over zeros.
fn session_with_written_buffer() -> Maxwell3dVkSession {
    let mut session = new_async_session(4, 4);
    let len = usize::try_from(4 * PART).unwrap();
    session
        .upload_resident_ssbos(&[upload_of(1, (0..len).map(written_byte).collect())])
        .unwrap();
    session.submit_pending_batch_async().unwrap();
    let buffer = session.resident_ssbos.buffers.get_mut(&1).unwrap();
    buffer.shadow = Some(vec![0; len]);
    let written = session.resident_ssbos.mark_dirty_range(1, 0, len);
    written.unwrap();
    session
}

/// The bytes that `readbacks` have of that buffer.
fn changed(readbacks: &[SsboReadback]) -> Vec<(u64, u64)> {
    let mut found = Vec::new();
    for (content_id, bytes) in readbacks {
        assert_eq!(*content_id, 1);
        for (start, bytes) in bytes {
            assert!(
                (*start..)
                    .zip(bytes)
                    .all(|(at, &byte)| byte == written_byte(at))
            );
            let start = *start as u64;
            crate::spans::merge(
                &mut found,
                &[(start, start.saturating_add(bytes.len() as u64))],
            );
        }
    }
    found
}

/// Submits a batch that has something to do.
fn submit(session: &mut Maxwell3dVkSession) {
    session
        .upload_resident_ssbos(&[upload_of(2, vec![0; 16])])
        .unwrap();
    session.submit_pending_batch_async().unwrap();
}

/// What only the GPU has of that buffer.
fn owed(session: &Maxwell3dVkSession) -> &[(usize, usize)] {
    &session.resident_ssbos.buffers[&1].dirty_spans
}

fn ask_early(session: &mut Maxwell3dVkSession, span: (u64, u64), write_seq: u64) {
    let part = SsboPart {
        content_id: 1,
        spans: vec![span],
    };
    session
        .resident_ssbos
        .ask_early_copies(&[EarlyCopy { part, write_seq }]);
}

#[test]
fn only_the_part_of_a_buffer_that_was_asked_for_comes_back() {
    let mut session = session_with_written_buffer();
    let middle = (PART, 2 * PART);
    assert_eq!(changed(&back(&mut session, 1, &[middle])), [middle]);
    let part = usize::try_from(PART).unwrap();
    assert_eq!(owed(&session), [(0, part), (2 * part, 4 * part)]);
    assert_eq!(changed(&back(&mut session, 1, &[middle])), []);
    let rest = back(&mut session, 1, &[(0, 4 * PART)]);
    assert_eq!(changed(&rest), [(0, PART), (2 * PART, 4 * PART)]);
    assert_eq!(owed(&session), []);
    assert_eq!(changed(&back(&mut session, 1, &[(0, 4 * PART)])), []);
    session.finish().unwrap();
}

#[test]
fn an_early_copy_has_only_what_is_read_and_serves_each_part_of_it() {
    let mut session = session_with_written_buffer();
    ask_early(&mut session, (PART, 3 * PART), 5);
    submit(&mut session);
    let early = &session.resident_ssbos.eager_readbacks[&1];
    assert_eq!(early.plan.total_bytes, 2 * PART);
    let fence = early.fence;
    submit(&mut session);
    let early = &session.resident_ssbos.eager_readbacks[&1];
    assert_eq!(early.fence, fence, "nothing was written since");

    // Somebody asks for a part of it, which needs no other copy.
    let submissions = session.resident_batch_flushes();
    let first = (PART, 2 * PART);
    assert_eq!(changed(&back(&mut session, 1, &[first])), [first]);
    assert_eq!(session.resident_batch_flushes(), submissions);
    submit(&mut session);
    let early = &session.resident_ssbos.eager_readbacks[&1];
    assert_eq!(early.fence, fence, "it has what is left to read");

    // The rest of it lands on its own, and what was not asked for stays.
    session.wait_all_in_flight_batches().unwrap();
    let mut landed = Vec::new();
    let drained = session.drain_completed_eager_ssbo_readbacks(|copy| {
        let (id, number, part) = (copy.content_id, copy.write_seq, copy.part);
        assert_eq!((id, number, part), (1, 5, &[(PART, 3 * PART)][..]));
        // Somebody took the first half of it.
        assert_eq!(copy.copied, [(2 * PART, 3 * PART)]);
        landed.push((id, copy.changes.to_vec()));
        true
    });
    drained.unwrap();
    assert_eq!(changed(&landed), [(2 * PART, 3 * PART)]);
    assert!(session.resident_ssbos.eager_readbacks.is_empty());
    let part = usize::try_from(PART).unwrap();
    assert_eq!(owed(&session), [(0, part), (3 * part, 4 * part)]);
    let rest = back(&mut session, 1, &[(0, 4 * PART)]);
    assert_eq!(changed(&rest), [(0, PART), (3 * PART, 4 * PART)]);

    // Having been read once does not make it come back early for ever.
    let len = usize::try_from(4 * PART).unwrap();
    let written = session.resident_ssbos.mark_dirty_range(1, 0, len);
    written.unwrap();
    submit(&mut session);
    assert!(session.resident_ssbos.eager_readbacks.is_empty());
    session.finish().unwrap();
}

#[test]
fn an_early_copy_does_not_serve_what_was_written_after_it() {
    let mut session = session_with_written_buffer();
    ask_early(&mut session, (0, PART), 5);
    submit(&mut session);
    assert!(session.resident_ssbos.eager_readbacks.contains_key(&1));
    let written = session.resident_ssbos.mark_dirty_range(1, 16, 4);
    written.unwrap();
    let submissions = session.resident_batch_flushes();
    let part = (0, PART);
    assert_eq!(changed(&back(&mut session, 1, &[part])), [part]);
    assert_eq!(session.resident_batch_flushes(), submissions + 1);

    // The next batch copies the same bytes again if they were written.
    let mut fences = Vec::new();
    for _ in 0..2 {
        let written = session.resident_ssbos.mark_dirty_range(1, 16, 4);
        written.unwrap();
        ask_early(&mut session, part, 6);
        submit(&mut session);
        fences.push(session.resident_ssbos.eager_readbacks[&1].fence);
    }
    assert!(fences.is_sorted_by(|a, b| a < b), "{fences:?}");
    session.finish().unwrap();
}

#[test]
fn an_early_copy_does_not_serve_what_was_patched_after_it() {
    let mut session = session_with_written_buffer();
    ask_early(&mut session, (0, PART), 5);
    submit(&mut session);
    assert!(session.resident_ssbos.eager_readbacks.contains_key(&1));
    session.wait_all_in_flight_batches().unwrap();
    // The `Patch` arm advances `write_gen`, invalidating the pre-patch early copy so neither
    // early landing (`collect_completed_eager_ssbo_readbacks`) nor demand readback
    // (`early_copies_of`) can serve stale bytes.
    session
        .upload_resident_ssbos(&[ResidentSsboUpdate::Patch {
            content_id: 1,
            patches: vec![(16, vec![0; 4])],
            overlay_patch_seq: Some(1),
        }])
        .unwrap();
    assert!(
        session
            .collect_completed_eager_ssbo_readbacks()
            .unwrap()
            .is_empty(),
        "early copy made before Patch must not be collected after Patch advances write_gen"
    );
    let submissions = session.resident_batch_flushes();
    let part = (0, PART);
    let readback = back(&mut session, 1, &[part]);
    assert_eq!(
        session.resident_batch_flushes(),
        submissions + 1,
        "demand readback must not reuse the pre-Patch early copy"
    );
    assert_eq!(readback.len(), 1);
    let stale_bytes_came_back = readback.iter().any(|(_, spans)| {
        spans
            .iter()
            .any(|(start, bytes)| *start < 20 && start.saturating_add(bytes.len()) > 16)
    });
    assert!(
        !stale_bytes_came_back,
        "readback must reflect the patched zeros at 16..20, not pre-patch GPU bytes"
    );
    session.finish().unwrap();
}

#[test]
fn an_early_copy_of_one_part_does_not_stand_for_another() {
    let mut session = session_with_written_buffer();
    ask_early(&mut session, (0, PART), 5);
    submit(&mut session);
    let second = (PART, 2 * PART);
    let wait_for = |session: &mut Maxwell3dVkSession, spans: Vec<(u64, u64)>| {
        let content_id = 1;
        let parts = vec![SsboPart { content_id, spans }];
        session.finish_early_copies(parts).unwrap();
    };
    wait_for(&mut session, vec![second]);
    let submissions = session.resident_batch_flushes();
    wait_for(&mut session, vec![(0, PART), second]);
    for part in [second, (0, PART)] {
        assert_eq!(changed(&back(&mut session, 1, &[part])), [part]);
    }
    assert_eq!(session.resident_batch_flushes(), submissions);
    session.finish().unwrap();
}

#[test]
fn a_copy_that_memory_refuses_is_offered_once_and_serves_whoever_asks() {
    let mut session = session_with_written_buffer();
    // Without the number of the write there is nothing to offer.
    for write_seq in [5, 0] {
        ask_early(&mut session, (0, 2 * PART), write_seq);
        submit(&mut session);
        assert!(session.has_pending_eager_readbacks());
        session.wait_all_in_flight_batches().unwrap();
        let mut offers = 0;
        for _ in 0..2 {
            let refuse = |_: &FinishedEarlyCopy<'_>| {
                offers += 1;
                false
            };
            session
                .drain_completed_eager_ssbo_readbacks(refuse)
                .unwrap();
            assert!(!session.has_pending_eager_readbacks());
        }
        assert_eq!(offers, u32::from(write_seq > 0));
        assert!(session.resident_ssbos.eager_readbacks.contains_key(&1));
        submit(&mut session);
        let submissions = session.resident_batch_flushes();
        for part in [(0, PART), (PART, 2 * PART)] {
            assert_eq!(changed(&back(&mut session, 1, &[part])), [part]);
        }
        assert_eq!(session.resident_batch_flushes(), submissions);

        // All of it came to memory, so the next batch that ends lets go of it.
        submit(&mut session);
        session.wait_all_in_flight_batches().unwrap();
        assert!(session.resident_ssbos.eager_readbacks.is_empty());
        let buffer = session.resident_ssbos.buffers.get_mut(&1).unwrap();
        buffer.shadow = Some(vec![0; usize::try_from(4 * PART).unwrap()]);
        buffer.puller_write_seq = 0;
        let written = session.resident_ssbos.mark_dirty_range(1, 0, 4 * 0x1_0000);
        written.unwrap();
    }
    session.finish().unwrap();
}

#[test]
fn a_refused_copy_is_left_alone_while_that_of_another_buffer_comes() {
    let mut session = session_with_written_buffer();
    let len = usize::try_from(PART).unwrap();
    session
        .upload_resident_ssbos(&[upload_of(3, vec![7; len])])
        .unwrap();
    session.submit_pending_batch_async().unwrap();
    let buffer = session.resident_ssbos.buffers.get_mut(&3).unwrap();
    buffer.shadow = Some(vec![0; len]);
    let written = session.resident_ssbos.mark_dirty_range(3, 0, len);
    written.unwrap();
    let mut offered = Vec::new();
    for content_id in [1, 3] {
        let part = SsboPart {
            content_id,
            spans: vec![(0, PART)],
        };
        let early = EarlyCopy { part, write_seq: 5 };
        session.resident_ssbos.ask_early_copies(&[early]);
        submit(&mut session);
        session.wait_all_in_flight_batches().unwrap();
        let refuse = |copy: &FinishedEarlyCopy<'_>| {
            offered.push(copy.content_id);
            false
        };
        session
            .drain_completed_eager_ssbo_readbacks(refuse)
            .unwrap();
    }
    assert_eq!(offered, [1, 3]);
    session.finish().unwrap();
}

#[test]
fn a_copy_of_a_buffer_that_was_replaced_does_not_serve_the_new_one() {
    let mut session = session_with_written_buffer();
    ask_early(&mut session, (0, PART), 5);
    submit(&mut session);
    let len = usize::try_from(4 * PART).unwrap();
    let new = upload_of(1, vec![7; len]);
    session.upload_resident_ssbos(&[new]).unwrap();
    // As many writes as the old one had.
    let written = session.resident_ssbos.mark_dirty_range(1, 0, len);
    written.unwrap();
    assert_eq!(changed(&back(&mut session, 1, &[(0, PART)])), []);
    session.finish().unwrap();
}

#[test]
fn a_buffer_asked_for_again_is_copied_early_once() {
    let mut session = session_with_written_buffer();
    let len = usize::try_from(4 * PART).unwrap();
    let to_copy = |session: &Maxwell3dVkSession| -> Vec<u64> {
        let buffers = session.resident_ssbos.without_early_copy();
        buffers.map(|(id, _)| id).collect()
    };
    for write_seq in 5..8 {
        assert!(to_copy(&session).is_empty(), "nobody asked");
        ask_early(&mut session, (0, PART), write_seq);
        ask_early(&mut session, (2 * PART, 3 * PART), write_seq);
        assert_eq!(to_copy(&session), [1]);
        submit(&mut session);
        assert!(to_copy(&session).is_empty(), "the copy is on its way");
        session.wait_all_in_flight_batches().unwrap();
        let drained = session.drain_completed_eager_ssbo_readbacks(|_| true);
        drained.unwrap();
        let written = session.resident_ssbos.mark_dirty_range(1, 0, len);
        written.unwrap();
    }

    let other = upload_of(3, vec![0; len]);
    session.upload_resident_ssbos(&[other]).unwrap();
    let written = session.resident_ssbos.mark_dirty_range(3, 0, len);
    written.unwrap();
    let part = SsboPart {
        content_id: 3,
        spans: vec![(0, PART)],
    };
    let write_seq = 8;
    let copies = [EarlyCopy { part, write_seq }];
    session.resident_ssbos.ask_early_copies(&copies);
    ask_early(&mut session, (0, PART), write_seq);
    assert_eq!(to_copy(&session), [3, 1]);
    session.finish().unwrap();
}
