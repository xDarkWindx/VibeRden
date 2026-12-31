//! End-to-end Maxwell `SM_53` -> SSA IR -> SPIR-V 1.3 tests with real `spirv-val` validation and
//! deterministic Golden Corpus hash pinning (`docs/architecture.md` §8.3).

use std::env;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};

use viberden_shader::frontend::maxwell::pack_bundles;
use viberden_shader::ir::collect_resources;
use viberden_shader::{
    AttrId, CbufBinding, CmpOp, ColorOutputType, DeviceCaps, Inst, IrPassBudget, IrProgram, IrType,
    MAX_COLOR_OUTPUT_TARGETS, MaxwellHeader, PixelImap, ShaderError, ShaderStage,
    ShaderUnknownOpcodePolicy, SysVal, TRANSLATOR_REVISION, Texture2dBinding, TranslateConfig,
    cbuf_descriptor_binding, emit_spirv, emit_spirv_with_config, hash_spirv_words,
    texture_2d_descriptor_binding, translate_maxwell_to_spirv, validate_spirv_structure,
};

const PRED_PT: u64 = 7 << 16;

fn with_pred(word: u64, pred_idx: u8, negated: bool) -> u64 {
    let field = u64::from(pred_idx & 7) | (u64::from(negated) << 3);
    (word & !(0x0Fu64 << 16)) | (field << 16)
}

fn enc_exit() -> u64 {
    // flow_test = 0x0F (FlowTest::T, always) in bits [4:0]
    (0xE300u64 << 48) | PRED_PT | 0x0F
}

fn enc_kil(pred_idx: u8, negated: bool) -> u64 {
    // flow_test = 0x0F (FlowTest::T, always) in bits [4:0]
    with_pred((0xE330u64 << 48) | 0x0F, pred_idx, negated)
}

fn enc_nop() -> u64 {
    (0x50B0u64 << 48) | PRED_PT
}

fn enc_bra_rel(rel_bytes: i32, pred_idx: u8, negated: bool) -> u64 {
    let off24 = u64::from(rel_bytes.cast_unsigned() & 0x00FF_FFFF);
    // flow_test = 0x0F (FlowTest::T, unconditional CC) in bits [4:0]
    with_pred((0xE240u64 << 48) | (off24 << 20) | 0x0F, pred_idx, negated)
}

fn enc_mov32i(dest: u8, imm: u32) -> u64 {
    (0x0100u64 << 48) | (u64::from(imm) << 20) | PRED_PT | (0x0Fu64 << 12) | u64::from(dest)
}

fn enc_mov_reg(dest: u8, src: u8) -> u64 {
    (0x5C98u64 << 48) | (0x0Fu64 << 39) | (u64::from(src) << 20) | PRED_PT | u64::from(dest)
}

fn enc_ldc_b32(dest: u8, binding: u8, byte_off: u16) -> u64 {
    // size = 4 (B32) at [50:48], mode = 0 at [45:44], index at [40:36], offset at [35:20], src_reg = RZ (255) at [15:8]
    (0xEF90u64 << 48)
        | (4u64 << 48)
        | (u64::from(binding & 0x1F) << 36)
        | (u64::from(byte_off) << 20)
        | PRED_PT
        | (255u64 << 8)
        | u64::from(dest)
}

fn enc_ald(dest: u8, byte_off: u16, size_code: u8) -> u64 {
    // size at [48:47], offset at [29:20], index_reg = RZ (255) at [15:8]
    (0xEFD8u64 << 48)
        | (u64::from(size_code & 3) << 47)
        | (u64::from(byte_off & 0x3FF) << 20)
        | PRED_PT
        | (255u64 << 8)
        | u64::from(dest)
}

fn enc_ast(src: u8, byte_off: u16, size_code: u8) -> u64 {
    (0xEFF0u64 << 48)
        | (u64::from(size_code & 3) << 47)
        | (u64::from(byte_off & 0x3FF) << 20)
        | PRED_PT
        | (255u64 << 8)
        | u64::from(src)
}

fn enc_ipa(dest: u8, attr_word: u8) -> u64 {
    (0xE000u64 << 48) | (u64::from(attr_word) << 30) | PRED_PT | (255u64 << 8) | u64::from(dest)
}

fn enc_fadd_cbuf(dest: u8, src_a: u8, binding: u8, word_off: u16) -> u64 {
    (0x4C58u64 << 48)
        | (u64::from(binding & 0x1F) << 34)
        | (u64::from(word_off & 0x3FFF) << 20)
        | PRED_PT
        | (u64::from(src_a) << 8)
        | u64::from(dest)
}

fn enc_fmul_imm(dest: u8, src_a: u8, val: f32) -> u64 {
    let bits = val.to_bits();
    let sign = u64::from((bits >> 31) & 1);
    let low19 = u64::from((bits >> 12) & 0x7_FFFF);
    (0x3868u64 << 48)
        | (sign << 56)
        | (low19 << 20)
        | PRED_PT
        | (u64::from(src_a) << 8)
        | u64::from(dest)
}

fn enc_ffma_cr(dest: u8, src_a: u8, binding: u8, word_off: u16, src_c: u8) -> u64 {
    (0x4980u64 << 48)
        | (u64::from(src_c) << 39)
        | (u64::from(binding & 0x1F) << 34)
        | (u64::from(word_off & 0x3FFF) << 20)
        | PRED_PT
        | (u64::from(src_a) << 8)
        | u64::from(dest)
}

fn enc_fsetp_imm(pred_true: u8, pred_false: u8, src_a: u8, cmp_op: u8, val: f32) -> u64 {
    let bits = val.to_bits();
    let sign = u64::from((bits >> 31) & 1);
    let low19 = u64::from((bits >> 12) & 0x7_FFFF);
    // bop = 0 (AND) with PT (7) at [41:39]
    (0x36B0u64 << 48)
        | (sign << 56)
        | (u64::from(cmp_op & 0x0F) << 48)
        | (7u64 << 39)
        | (low19 << 20)
        | PRED_PT
        | (u64::from(src_a) << 8)
        | (u64::from(pred_true & 7) << 3)
        | u64::from(pred_false & 7)
}

fn enc_isetp_imm(
    pred_true: u8,
    pred_false: u8,
    src_a: u8,
    cmp_op: u8,
    signed: bool,
    imm19: u32,
) -> u64 {
    (0x3660u64 << 48)
        | (u64::from(cmp_op & 7) << 49)
        | (u64::from(signed) << 48)
        | (7u64 << 39)
        | (u64::from(imm19 & 0x7_FFFF) << 20)
        | PRED_PT
        | (u64::from(src_a) << 8)
        | (u64::from(pred_true & 7) << 3)
        | u64::from(pred_false & 7)
}

fn enc_sel_reg(dest: u8, src_a: u8, src_b: u8, pred_idx: u8, neg: bool) -> u64 {
    (0x5CA0u64 << 48)
        | (u64::from(neg) << 42)
        | (u64::from(pred_idx & 7) << 39)
        | (u64::from(src_b) << 20)
        | PRED_PT
        | (u64::from(src_a) << 8)
        | u64::from(dest)
}

fn enc_iadd_reg(dest: u8, src_a: u8, src_b: u8) -> u64 {
    (0x5C10u64 << 48)
        | (u64::from(src_b) << 20)
        | PRED_PT
        | (u64::from(src_a) << 8)
        | u64::from(dest)
}

fn enc_iadd3_reg(dest: u8, src_a: u8, src_b: u8, src_c: u8) -> u64 {
    (0x5CC0u64 << 48)
        | (u64::from(src_c) << 39)
        | (u64::from(src_b) << 20)
        | PRED_PT
        | (u64::from(src_a) << 8)
        | u64::from(dest)
}

fn enc_lop_reg(dest: u8, src_a: u8, src_b: u8, bit_op: u8) -> u64 {
    (0x5C40u64 << 48)
        | (7u64 << 48)
        | (u64::from(bit_op & 3) << 41)
        | (u64::from(src_b) << 20)
        | PRED_PT
        | (u64::from(src_a) << 8)
        | u64::from(dest)
}

fn enc_lop3_reg(dest: u8, src_a: u8, src_b: u8, src_c: u8, lut: u8) -> u64 {
    (0x5BE0u64 << 48)
        | (7u64 << 48)
        | (u64::from(src_c) << 39)
        | (u64::from(lut) << 28)
        | (u64::from(src_b) << 20)
        | PRED_PT
        | (u64::from(src_a) << 8)
        | u64::from(dest)
}

fn build_stream(header: [u8; 80], insns: &[u64]) -> Vec<u8> {
    let mut out = Vec::from(header);
    out.extend_from_slice(&pack_bundles(insns));
    out
}

#[expect(
    clippy::disallowed_methods,
    reason = "integration test resolves optional VULKAN_SDK spirv-val tool path"
)]
fn locate_spirv_val() -> PathBuf {
    if let Ok(sdk) = env::var("VULKAN_SDK") {
        for sub in ["Bin/spirv-val.exe", "bin/spirv-val"] {
            let candidate = Path::new(&sdk).join(sub);
            if candidate.exists() {
                return candidate;
            }
        }
    }
    if Command::new("spirv-val")
        .arg("--version")
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .status()
        .is_ok()
    {
        return PathBuf::from("spirv-val");
    }
    PathBuf::from(r"C:\VulkanSDK\1.4.363.0\Bin\spirv-val.exe")
}

fn run_spirv_val(label: &str, words: &[u32]) -> Result<(), String> {
    validate_spirv_structure(words)
        .map_err(|e| format!("structural SPIR-V validator failed for {label}: {e}"))?;

    let mut bytes = Vec::with_capacity(words.len().saturating_mul(4));
    for &w in words {
        bytes.extend_from_slice(&w.to_le_bytes());
    }

    let tool = locate_spirv_val();
    let mut child = Command::new(&tool)
        .args(["--target-env", "vulkan1.3", "-"])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .map_err(|e| format!("failed to launch `{}` for {label}: {e}", tool.display()))?;

    if let Some(mut stdin) = child.stdin.take() {
        stdin
            .write_all(&bytes)
            .map_err(|e| format!("failed to pipe SPIR-V to spirv-val for {label}: {e}"))?;
    }
    let output = child
        .wait_with_output()
        .map_err(|e| format!("failed waiting on spirv-val for {label}: {e}"))?;
    if !output.status.success() {
        return Err(format!(
            "spirv-val failed for `{label}` (status={}):\nstdout: {}\nstderr: {}",
            output.status,
            String::from_utf8_lossy(&output.stdout),
            String::from_utf8_lossy(&output.stderr)
        ));
    }
    Ok(())
}

fn assert_spirv_val_ok(label: &str, words: &[u32]) {
    let res = run_spirv_val(label, words);
    assert_eq!(res, Ok(()));
}

fn fixture_vertex_passthrough() -> Vec<u8> {
    let hdr = MaxwellHeader::synthetic_vertex(&[(0, 0xF)], 0xF, &[]);
    build_stream(
        hdr,
        &[
            enc_ald(0, 0x80, 3), // ALD.128 R0..R3, a[0x80] (Generic0.xyzw)
            enc_ast(0, 0x70, 3), // AST.128 a[0x70], R0..R3 (Position.xyzw)
            enc_exit(),
        ],
    )
}

fn fixture_vertex_cbuf_transform() -> Vec<u8> {
    let hdr = MaxwellHeader::synthetic_vertex(&[(0, 0xF)], 0xF, &[(0, 0xF)]);
    build_stream(
        hdr,
        &[
            enc_ald(0, 0x80, 3),        // R0..R3 = Generic0.xyzw
            enc_ldc_b32(4, 0, 0x00),    // R4 = c[0][0x00]
            enc_ffma_cr(0, 0, 0, 1, 4), // R0 = R0 * c[0][0x04] + R4
            enc_fadd_cbuf(1, 1, 0, 2),  // R1 = R1 + c[0][0x08]
            enc_fmul_imm(2, 2, 0.5),    // R2 = R2 * 0.5
            enc_ast(0, 0x70, 3),        // Position = R0..R3
            enc_ast(0, 0x80, 3),        // Generic0 = R0..R3
            enc_exit(),
        ],
    )
}

fn fixture_fragment_solid_color() -> Vec<u8> {
    let hdr = MaxwellHeader::synthetic_fragment(&[], 0x0000_000F, false);
    build_stream(
        hdr,
        &[
            enc_mov32i(0, 1.0f32.to_bits()),
            enc_mov32i(1, 0.25f32.to_bits()),
            enc_mov32i(2, 0.5f32.to_bits()),
            enc_mov32i(3, 1.0f32.to_bits()),
            enc_exit(),
        ],
    )
}

fn fixture_fragment_interpolated_kil() -> Vec<u8> {
    let hdr =
        MaxwellHeader::synthetic_fragment(&[(0, [PixelImap::Perspective; 4])], 0x0000_000F, true);
    build_stream(
        hdr,
        &[
            enc_ipa(0, 32),                 // R0 = Generic0.x
            enc_ipa(1, 33),                 // R1 = Generic0.y
            enc_ipa(2, 34),                 // R2 = Generic0.z
            enc_ipa(3, 35),                 // R3 = Generic0.w
            enc_fsetp_imm(0, 7, 3, 1, 0.5), // P0 = (R3 < 0.5)
            enc_kil(0, false),              // @P0 KIL
            enc_exit(),
        ],
    )
}

fn fixture_predicated_alu_and_bra() -> Vec<u8> {
    let hdr = MaxwellHeader::synthetic_fragment(&[], 0x0000_000F, false);
    // Bundle 0: offset 8, 16, 24
    // Bundle 1: offset 40, 48, 56
    // Bundle 2: offset 72, 80, 88
    // Bundle 3: offset 104, 112, 120
    // BRA at offset 80 -> next_pc = 88; rel_bytes = +16 -> target offset = 104!
    build_stream(
        hdr,
        &[
            enc_mov32i(0, 1.0f32.to_bits()),        // 8
            enc_mov32i(1, 2.0f32.to_bits()),        // 16
            enc_mov32i(4, 10),                      // 24
            enc_mov32i(5, 20),                      // 40
            enc_isetp_imm(0, 1, 4, 1, false, 15),   // 48: P0 = (10 < 15), P1 = !P0
            enc_sel_reg(6, 4, 5, 0, false),         // 56: R6 = P0 ? R4 : R5
            enc_iadd_reg(7, 6, 5),                  // 72: R7 = R6 + R5
            enc_bra_rel(16, 1, false),              // 80: @P1 BRA -> offset 104
            enc_iadd3_reg(8, 4, 5, 7),              // 88: R8 = R4 + R5 + R7
            enc_lop_reg(9, 7, 5, 2),                // 104 (BRA target): R9 = R7 ^ R5
            enc_lop3_reg(10, 4, 5, 9, 0x96),        // 112: R10 = R4 ^ R5 ^ R9
            with_pred(enc_mov_reg(2, 0), 0, false), // 120: @P0 MOV R2, R0
            enc_mov32i(3, 1.0f32.to_bits()),        // 136
            enc_nop(),                              // 144
            enc_exit(),                             // 152
        ],
    )
}

#[test]
fn spirv_val_validates_all_emitted_maxwell_shaders() {
    let cfg = TranslateConfig::default();

    let vs_pass = translate_maxwell_to_spirv(&fixture_vertex_passthrough(), &cfg).unwrap();
    assert_eq!(vs_pass.stage, ShaderStage::Vertex);
    assert_eq!(vs_pass.resources.input_attrs.len(), 4);
    assert_eq!(vs_pass.resources.output_attrs.len(), 4);
    assert_spirv_val_ok("vertex_passthrough", &vs_pass.spirv);

    let vs_cbuf = translate_maxwell_to_spirv(&fixture_vertex_cbuf_transform(), &cfg).unwrap();
    assert_eq!(
        vs_cbuf.resources.cbufs,
        vec![CbufBinding {
            binding: 0,
            descriptor_binding: 0,
            max_byte_offset: 8,
        }]
    );
    assert!(
        vs_cbuf
            .resources
            .output_attrs
            .contains(&AttrId::Position(0))
    );
    assert!(
        vs_cbuf
            .resources
            .output_attrs
            .contains(&AttrId::Generic(0, 3))
    );
    assert_spirv_val_ok("vertex_cbuf_transform", &vs_cbuf.spirv);

    let fs_solid = translate_maxwell_to_spirv(&fixture_fragment_solid_color(), &cfg).unwrap();
    assert_eq!(fs_solid.stage, ShaderStage::Fragment);
    assert!(!fs_solid.resources.uses_discard);
    assert_spirv_val_ok("fragment_solid_color", &fs_solid.spirv);

    let fs_kil = translate_maxwell_to_spirv(&fixture_fragment_interpolated_kil(), &cfg).unwrap();
    assert!(fs_kil.resources.uses_discard);
    assert_spirv_val_ok("fragment_interpolated_kil", &fs_kil.spirv);

    let fs_alu = translate_maxwell_to_spirv(&fixture_predicated_alu_and_bra(), &cfg).unwrap();
    assert_spirv_val_ok("fragment_predicated_alu_and_bra", &fs_alu.spirv);
}

#[test]
fn unknown_opcode_policy_rejects_in_exact_and_mitigates_in_zero_nop() {
    let hdr = MaxwellHeader::synthetic_fragment(&[], 0x0000_000F, false);
    let bad_insn = 0xFFFF_0000_0007_0000u64;
    let stream = build_stream(hdr, &[bad_insn, enc_exit()]);

    let exact_cfg = TranslateConfig::default();
    assert_eq!(
        translate_maxwell_to_spirv(&stream, &exact_cfg),
        Err(ShaderError::UnknownOpcode {
            offset: 8,
            word: bad_insn,
        })
    );

    let mitigated_cfg = TranslateConfig {
        unknown_opcode_policy: ShaderUnknownOpcodePolicy::ZeroNop,
        ..TranslateConfig::default()
    };
    let res = translate_maxwell_to_spirv(&stream, &mitigated_cfg).unwrap();
    assert_eq!(res.stats.unknown_opcodes_mitigated, 1);
    assert_spirv_val_ok("mitigated_unknown_opcode", &res.spirv);
}

fn fixture_fmul_ftz_d2() -> Vec<u8> {
    let hdr = MaxwellHeader::synthetic_fragment(&[], 0x0000_000F, false);
    let fmul_d2 =
        (0x5C68u64 << 48) | (1u64 << 44) | (1u64 << 41) | (2u64 << 20) | PRED_PT | (1u64 << 8);
    build_stream(
        hdr,
        &[
            enc_mov32i(1, 3.0f32.to_bits()),
            enc_mov32i(2, 5.0f32.to_bits()),
            fmul_d2,
            enc_exit(),
        ],
    )
}

fn fixture_pred_falloff_bra() -> Vec<u8> {
    let hdr = MaxwellHeader::synthetic_fragment(&[], 0x0000_000F, false);
    let nop = (0x50B0u64 << 48) | PRED_PT;
    build_stream(
        hdr,
        &[enc_mov32i(0, 0x3F80_0000), nop, enc_bra_rel(-24, 0, false)],
    )
}

fn fixture_bfe_brev_unsigned_and_signed() -> Vec<u8> {
    let hdr = MaxwellHeader::synthetic_fragment(&[], 0x0000_000F, false);
    let bfe_brev_u = (0x5C00u64 << 48) | (1u64 << 40) | (2u64 << 20) | PRED_PT | (1u64 << 8) | 3;
    let bfe_brev_s = bfe_brev_u | (1u64 << 48) | 4;
    build_stream(
        hdr,
        &[
            enc_mov32i(1, 0xA55A_1234),
            enc_mov32i(2, 0x0000_0804),
            bfe_brev_u,
            bfe_brev_s,
            enc_iadd_reg(0, 3, 4),
            enc_exit(),
        ],
    )
}

fn fixture_f2i_s32_f32_trunc_neg() -> Vec<u8> {
    let hdr = MaxwellHeader::synthetic_fragment(&[], 0x0000_000F, false);
    // Exact uam-compiled F2I.S32.F32.TRUNC R0, -R0 (neg=bit 45, trunc=[40:39]=3, S32=bit 12, @PT).
    // Writes directly to R0 so fragment ColorTarget(0, 0) consumes the converted output.
    let f2i_trunc_neg = 0x5cb0_2180_0007_1a00u64;
    build_stream(
        hdr,
        &[enc_mov32i(0, 3.75f32.to_bits()), f2i_trunc_neg, enc_exit()],
    )
}

// Golden corpus digests pinned to TRANSLATOR_REVISION.
// Any change to emitted SPIR-V without bumping TRANSLATOR_REVISION fails this test (§8.3).
const EXPECTED_GOLDEN_HASHES: [(&str, [u8; 32]); 15] = [
    (
        "vertex_passthrough",
        [
            0xcc, 0x2f, 0xc8, 0xd5, 0x6e, 0x4c, 0xe7, 0x16, 0xa4, 0x1b, 0xb5, 0x77, 0xed, 0xeb,
            0xec, 0x39, 0x9f, 0xc5, 0x76, 0xb1, 0xe1, 0x64, 0x06, 0x70, 0x12, 0x8f, 0xb3, 0x3c,
            0x4b, 0x8b, 0xbf, 0x6d,
        ],
    ),
    (
        "vertex_cbuf_transform",
        [
            0x7d, 0x94, 0x0c, 0xb3, 0xfc, 0xbc, 0xef, 0xb8, 0xd4, 0x74, 0xb6, 0x0e, 0x99, 0xb2,
            0xe8, 0x1d, 0xdb, 0x83, 0x26, 0xef, 0x69, 0xd8, 0x1c, 0x73, 0x81, 0x50, 0x4d, 0x47,
            0x99, 0xa5, 0x2a, 0x56,
        ],
    ),
    (
        "fragment_solid_color",
        [
            0x49, 0xc5, 0x80, 0xf5, 0x7c, 0x87, 0xd5, 0x9c, 0xa4, 0xcf, 0x7f, 0x3f, 0xa7, 0x68,
            0x95, 0x4d, 0x9f, 0x0a, 0x95, 0x02, 0x37, 0x2e, 0x6a, 0xb1, 0xb8, 0xbb, 0x14, 0x0f,
            0x9a, 0xf9, 0xea, 0x2c,
        ],
    ),
    (
        "fragment_interpolated_kil",
        [
            0xf0, 0x8f, 0x76, 0x09, 0x32, 0x48, 0x93, 0xd2, 0x24, 0x93, 0x4d, 0xf8, 0x37, 0xa2,
            0x69, 0xd4, 0x7f, 0x43, 0xb3, 0x1d, 0x1e, 0x81, 0x0b, 0x11, 0x88, 0xb5, 0x17, 0x59,
            0xf1, 0x91, 0xa7, 0xb9,
        ],
    ),
    (
        "fragment_predicated_alu_and_bra",
        [
            0xb6, 0xe6, 0x09, 0xcc, 0xcb, 0xec, 0x80, 0x70, 0x54, 0xff, 0x46, 0xe5, 0xf7, 0xeb,
            0x44, 0xee, 0x7b, 0x89, 0xe2, 0x8c, 0x3a, 0x3d, 0x2c, 0x18, 0x47, 0xc5, 0x60, 0xfa,
            0xff, 0xc0, 0xb3, 0x82,
        ],
    ),
    (
        "comprehensive_fp_variants",
        [
            0x05, 0x3f, 0xfd, 0xee, 0x36, 0x3e, 0xab, 0xd3, 0xf4, 0xa2, 0x21, 0xbe, 0xac, 0x79,
            0x68, 0x62, 0xe3, 0xb3, 0x6c, 0x86, 0x55, 0xc2, 0xfe, 0x0d, 0x9d, 0xb3, 0xda, 0x66,
            0x1f, 0x6b, 0xaf, 0xa7,
        ],
    ),
    (
        "comprehensive_int_and_pred_variants",
        [
            0xac, 0x8b, 0x66, 0xf7, 0xd9, 0x7e, 0xc6, 0xef, 0x24, 0x11, 0x8c, 0xaa, 0x25, 0x4d,
            0x4d, 0x19, 0xff, 0x12, 0x92, 0xb3, 0xe6, 0xfc, 0x97, 0x2e, 0x32, 0xa2, 0xc7, 0x76,
            0xf0, 0x90, 0x5a, 0x1c,
        ],
    ),
    (
        "fmul_ftz_d2",
        [
            0xd1, 0xb6, 0x9f, 0x1b, 0x3e, 0xf7, 0xb1, 0x78, 0x24, 0xa2, 0xc3, 0x10, 0x51, 0xe3,
            0xa4, 0xaa, 0x3f, 0x47, 0x45, 0xfe, 0x65, 0x38, 0xfd, 0xc7, 0xb7, 0x7b, 0x24, 0xfd,
            0x2a, 0x7a, 0x13, 0x9c,
        ],
    ),
    (
        "pred_falloff_bra",
        [
            0x8b, 0xa8, 0x12, 0xff, 0x1f, 0x7c, 0xc9, 0xaf, 0x14, 0x19, 0x97, 0x8d, 0x87, 0xc3,
            0xed, 0x19, 0x6b, 0x15, 0xb9, 0xef, 0x40, 0x09, 0x95, 0x5e, 0xe8, 0xed, 0x0a, 0xdd,
            0x0f, 0x60, 0xd4, 0x5b,
        ],
    ),
    (
        "bfe_brev_unsigned_and_signed",
        [
            0x81, 0x54, 0x6f, 0xe6, 0x16, 0xa5, 0xc1, 0x5b, 0x64, 0xc6, 0x43, 0x29, 0xb2, 0x9e,
            0x26, 0x08, 0x4f, 0x45, 0x72, 0x90, 0xb1, 0xb6, 0x18, 0x81, 0xca, 0x71, 0xfd, 0x1a,
            0x21, 0xbb, 0xeb, 0x58,
        ],
    ),
    (
        "i2f_s32_rn_neg",
        [
            0xe9, 0xfc, 0x8d, 0x2f, 0x8e, 0xf5, 0x42, 0x17, 0x94, 0x6d, 0x23, 0x54, 0x97, 0xa6,
            0x5f, 0x56, 0x8b, 0x8d, 0x48, 0x9e, 0x01, 0x6c, 0x86, 0x16, 0xf1, 0xdc, 0xac, 0xe6,
            0x9b, 0xf0, 0xd5, 0xfb,
        ],
    ),
    (
        "f2i_s32_f32_trunc_neg",
        [
            0x2c, 0x58, 0x79, 0xce, 0xd1, 0x5a, 0x39, 0x58, 0x14, 0x6a, 0xec, 0x78, 0x92, 0x3f,
            0xdf, 0x9e, 0xab, 0xff, 0x1c, 0x3b, 0xca, 0x95, 0xb5, 0x8e, 0xc0, 0x75, 0x74, 0xed,
            0xa2, 0x6d, 0x05, 0x26,
        ],
    ),
    (
        "dynamic_ldc_b32_b64",
        [
            0x4a, 0xca, 0xc1, 0x30, 0xd0, 0x69, 0x7c, 0xff, 0xf4, 0x87, 0xd8, 0xdb, 0x69, 0x86,
            0x75, 0xac, 0x23, 0x5f, 0x32, 0x37, 0x80, 0xe7, 0x80, 0x34, 0x81, 0xe8, 0xa1, 0x20,
            0xfe, 0x1a, 0xb4, 0xd7,
        ],
    ),
    (
        "imad_hi_neg_ab",
        [
            0xe9, 0x6d, 0x00, 0xc6, 0x42, 0xf7, 0xc5, 0x80, 0xf4, 0xb8, 0xf9, 0x9f, 0x16, 0xa5,
            0xe5, 0x48, 0x63, 0x85, 0x50, 0xf3, 0x90, 0x6f, 0xff, 0xdb, 0x01, 0xe3, 0x15, 0xb6,
            0x20, 0x35, 0xd9, 0xd5,
        ],
    ),
    (
        "vertex_instance_id",
        [
            0xe1, 0x27, 0xab, 0x64, 0x31, 0x84, 0x35, 0xba, 0x84, 0xa5, 0x53, 0x53, 0xfe, 0x6b,
            0x84, 0x50, 0xd7, 0x5f, 0xfe, 0xa2, 0x23, 0xf9, 0xda, 0xe0, 0xa8, 0x77, 0xfa, 0x7f,
            0x5e, 0x0d, 0xe7, 0x48,
        ],
    ),
];

fn fixture_imad_hi_neg_ab() -> Vec<u8> {
    let hdr = MaxwellHeader::synthetic_fragment(&[], 0x0000_000F, false);
    // IMAD.HI.S32.S32 R0, -R1, R2, R3 (hi=54, signed_b=53, neg_ab=52, signed_a=48) -> output R0..R3.
    let imad_hi_neg_ab = (0x5A00u64 << 48)
        | (1u64 << 54)
        | (1u64 << 53)
        | (1u64 << 52)
        | (1u64 << 48)
        | (3u64 << 39)
        | (2u64 << 20)
        | PRED_PT
        | (1u64 << 8);
    build_stream(
        hdr,
        &[
            enc_mov32i(1, 0x0001_0001),
            enc_mov32i(2, 0x0001_0001),
            enc_mov32i(3, 5),
            imad_hi_neg_ab,
            enc_exit(),
        ],
    )
}

fn fixture_dynamic_ldc_b32_b64() -> Vec<u8> {
    let hdr = MaxwellHeader::synthetic_fragment(&[], 0x0000_000F, false);
    // Dynamic LDC.B32 R0, c[0][R4 + 0x10] and LDC.B64 R2, c[0][R4 + 0x00] consumed by fragment output.
    let ldc_b32 = (0xEF90u64 << 48) | (4u64 << 48) | (0x10u64 << 20) | PRED_PT | (4u64 << 8);
    let ldc_b64 = (0xEF90u64 << 48) | (5u64 << 48) | PRED_PT | (4u64 << 8) | 2;
    build_stream(hdr, &[enc_mov32i(4, 0x3FF0), ldc_b32, ldc_b64, enc_exit()])
}

fn fixture_i2f_s32_rn_neg() -> Vec<u8> {
    let hdr = MaxwellHeader::synthetic_fragment(&[], 0x0000_000F, false);
    // I2F.F32.S32 RN NEG (bit 45 = neg, bit 49 = 0 no abs, bit 13 = signed, src/dst = 32-bit).
    let i2f_s32_neg = (0x5CB8u64 << 48)
        | (1u64 << 45)
        | (1u64 << 20)
        | PRED_PT
        | (1u64 << 13)
        | (2u64 << 10)
        | (2u64 << 8);
    build_stream(
        hdr,
        &[
            enc_mov32i(1, (-7i32).cast_unsigned()),
            i2f_s32_neg,
            enc_mov32i(1, 0.0f32.to_bits()),
            enc_mov32i(2, 0.0f32.to_bits()),
            enc_mov32i(3, 1.0f32.to_bits()),
            enc_exit(),
        ],
    )
}

#[test]
fn golden_corpus_pins_emitted_spirv_to_translator_revision() {
    assert_eq!(TRANSLATOR_REVISION, 51);
    let cfg = TranslateConfig::default();

    let fixtures: [(&str, Vec<u8>); 15] = [
        ("vertex_passthrough", fixture_vertex_passthrough()),
        ("vertex_cbuf_transform", fixture_vertex_cbuf_transform()),
        ("fragment_solid_color", fixture_fragment_solid_color()),
        (
            "fragment_interpolated_kil",
            fixture_fragment_interpolated_kil(),
        ),
        (
            "fragment_predicated_alu_and_bra",
            fixture_predicated_alu_and_bra(),
        ),
        ("comprehensive_fp_variants", fixture_comprehensive_fp()),
        (
            "comprehensive_int_and_pred_variants",
            fixture_comprehensive_int(),
        ),
        ("fmul_ftz_d2", fixture_fmul_ftz_d2()),
        ("pred_falloff_bra", fixture_pred_falloff_bra()),
        (
            "bfe_brev_unsigned_and_signed",
            fixture_bfe_brev_unsigned_and_signed(),
        ),
        ("i2f_s32_rn_neg", fixture_i2f_s32_rn_neg()),
        ("f2i_s32_f32_trunc_neg", fixture_f2i_s32_f32_trunc_neg()),
        ("dynamic_ldc_b32_b64", fixture_dynamic_ldc_b32_b64()),
        ("imad_hi_neg_ab", fixture_imad_hi_neg_ab()),
        ("vertex_instance_id", fixture_vertex_instance_id()),
    ];

    let mut mismatches = Vec::new();
    for ((name, bytes), (exp_name, expected)) in fixtures.iter().zip(EXPECTED_GOLDEN_HASHES.iter())
    {
        assert_eq!(name, exp_name);
        let res = translate_maxwell_to_spirv(bytes, &cfg).unwrap();
        assert_spirv_val_ok(name, &res.spirv);
        let actual = hash_spirv_words(&res.spirv, TRANSLATOR_REVISION);
        if &actual != expected {
            mismatches.push(format!("{name}: {actual:#04x?}"));
        }
    }
    assert!(
        mismatches.is_empty(),
        "golden corpus mismatch at TRANSLATOR_REVISION={TRANSLATOR_REVISION}:\n{}",
        mismatches.join("\n")
    );
}

fn fixture_vertex_instance_id() -> Vec<u8> {
    build_stream(
        MaxwellHeader::synthetic_vertex(&[(0, 0xF)], 0xF, &[(0, 0x1)]),
        &[
            enc_ald(0, 0x80, 3),
            enc_ast(0, 0x70, 3),
            enc_ald(4, 0x2F8, 0),
            enc_ast(4, 0x80, 0),
            enc_exit(),
        ],
    )
}

fn fixture_comprehensive_fp() -> Vec<u8> {
    let hdr =
        MaxwellHeader::synthetic_fragment(&[(0, [PixelImap::Perspective; 4])], 0x0000_000F, true);
    let insns = [
        // IPA with multiply (mode=1) and sat (bit 51) + FragCoord read (PositionX = word 28)
        enc_ipa(0, 28) | (1u64 << 54) | (1u64 << 51) | (255u64 << 20),
        // MOV_cbuf, MOV_imm (negative imm20), LDC B64 (size=5)
        (0x4C98u64 << 48) | (0x0Fu64 << 39) | (1u64 << 20) | PRED_PT | 0x01,
        (0x3898u64 << 48) | (1u64 << 56) | (0x0Fu64 << 39) | (5u64 << 20) | PRED_PT | 0x02,
        (0xEF90u64 << 48) | (5u64 << 48) | (8u64 << 20) | PRED_PT | (255u64 << 8) | 0x04,
        // FADD reg/imm with abs_a, neg_a, abs_b, neg_b, sat
        (0x5C58u64 << 48)
            | (1u64 << 50)
            | (1u64 << 49)
            | (1u64 << 48)
            | (1u64 << 46)
            | (1u64 << 45)
            | (1u64 << 20)
            | PRED_PT,
        (0x3858u64 << 48) | (1u64 << 56) | (0x3F800u64 << 20) | PRED_PT,
        // FMUL reg/cbuf with neg_b, sat
        (0x5C68u64 << 48) | (1u64 << 50) | (1u64 << 48) | (1u64 << 20) | PRED_PT,
        (0x4C68u64 << 48) | (2u64 << 20) | PRED_PT,
        // FFMA reg/rc/imm with neg_b, neg_c, sat
        (0x5980u64 << 48)
            | (1u64 << 50)
            | (1u64 << 49)
            | (1u64 << 48)
            | (2u64 << 39)
            | (1u64 << 20)
            | PRED_PT,
        (0x5180u64 << 48) | (1u64 << 39) | (3u64 << 20) | PRED_PT,
        (0x3280u64 << 48) | (1u64 << 39) | (0x3F800u64 << 20) | PRED_PT,
        // FSETP reg/cbuf/imm covering False, Eq, Le, Gt, Ne, Ge, True, abs/neg, neg_bop_pred, bop OR/XOR
        (0x5BB0u64 << 48)
            | (1u64 << 45)
            | (1u64 << 44)
            | (1u64 << 43)
            | (1u64 << 42)
            | (7u64 << 39)
            | (1u64 << 20)
            | PRED_PT
            | (1u64 << 7)
            | (1u64 << 6)
            | 0x01,
        (0x4BB0u64 << 48) | (2u64 << 48) | (2u64 << 45) | PRED_PT | (1u64 << 3) | 0x02,
        enc_fsetp_imm(2, 3, 0, 3, 1.0),
        // Read P3 (dest_b of previous FSETP) via predicated MOV so dest_b is observed!
        with_pred(enc_mov_reg(1, 0), 3, false),
        enc_fsetp_imm(3, 4, 0, 4, 1.0),
        enc_fsetp_imm(4, 5, 0, 5, 1.0),
        enc_fsetp_imm(5, 6, 0, 6, 1.0),
        enc_fsetp_imm(6, 7, 0, 15, 1.0),
        // IPA with idx_flag=1 and index_reg=RZ (valid) and idx_flag=0 with index_reg=R0 (valid)
        enc_ipa(2, 32) | (1u64 << 38),
        (0xE000u64 << 48) | (32u64 << 30) | PRED_PT | 0x02,
        // Write to RZ (discarded) and always-false predicate (@!PT) skipped completely
        enc_mov32i(255, 0x1234_5678),
        with_pred(enc_mov32i(0, 0xDEAD_BEEF), 7, true),
        // Predicated EXIT then unconditional KIL
        with_pred(enc_exit(), 0, false),
        enc_kil(7, false),
    ];
    build_stream(hdr, &insns)
}

fn fixture_comprehensive_int() -> Vec<u8> {
    let hdr = MaxwellHeader::synthetic_fragment(&[], 0x0000_000F, false);
    let insns = [
        enc_mov32i(4, 10),
        enc_mov32i(5, 20),
        // IADD cbuf/imm with neg_a, neg_b, and .PO (neg_a & neg_b)
        (0x4C10u64 << 48) | (1u64 << 49) | PRED_PT | (4u64 << 8) | 0x06,
        (0x3810u64 << 48) | (1u64 << 48) | (7u64 << 20) | PRED_PT | (6u64 << 8) | 0x06,
        (0x5C10u64 << 48) | (3u64 << 48) | (4u64 << 20) | PRED_PT | (6u64 << 8) | 0x06,
        // IADD3 cbuf/imm with neg_a, neg_b, neg_c
        (0x4CC0u64 << 48)
            | (1u64 << 51)
            | (1u64 << 50)
            | (1u64 << 49)
            | (5u64 << 39)
            | PRED_PT
            | (6u64 << 8)
            | 0x07,
        (0x38C0u64 << 48) | (5u64 << 39) | (3u64 << 20) | PRED_PT | (7u64 << 8) | 0x07,
        // LOP cbuf/imm with AND/OR/PASS_B + inv_a/inv_b + dest_pred=PT (7 << 48)
        (0x4C40u64 << 48)
            | (7u64 << 48)
            | (1u64 << 40)
            | (1u64 << 39)
            | PRED_PT
            | (6u64 << 8)
            | 0x08,
        (0x3840u64 << 48)
            | (7u64 << 48)
            | (1u64 << 41)
            | (0xFFu64 << 20)
            | PRED_PT
            | (8u64 << 8)
            | 0x08,
        (0x5C40u64 << 48)
            | (7u64 << 48)
            | (3u64 << 41)
            | (7u64 << 20)
            | PRED_PT
            | (8u64 << 8)
            | 0x08,
        // LOP3 cbuf/imm
        (0x0200u64 << 48) | (0xE8u64 << 48) | (7u64 << 39) | PRED_PT | (6u64 << 8) | 0x09,
        (0x3C00u64 << 48)
            | (0x6Au64 << 48)
            | (7u64 << 39)
            | (0x0Fu64 << 20)
            | PRED_PT
            | (6u64 << 8)
            | 0x09,
        // ISETP reg/cbuf/imm covering signed/unsigned and all compare ops + predicated write
        with_pred(
            (0x5B60u64 << 48) | (7u64 << 39) | (7u64 << 20) | (6u64 << 8) | 0x07,
            1,
            false,
        ),
        (0x4B60u64 << 48)
            | (2u64 << 49)
            | (1u64 << 48)
            | (1u64 << 45)
            | (1u64 << 42)
            | PRED_PT
            | (6u64 << 8)
            | (1u64 << 3)
            | 0x07,
        enc_isetp_imm(2, 7, 6, 3, true, 10),
        enc_isetp_imm(3, 7, 6, 4, false, 10),
        enc_isetp_imm(4, 7, 6, 5, false, 10),
        enc_isetp_imm(5, 7, 6, 6, true, 10),
        enc_isetp_imm(6, 7, 6, 7, false, 10),
        // SEL cbuf/imm with neg_pred
        (0x4CA0u64 << 48) | (1u64 << 42) | PRED_PT | (6u64 << 8) | 0x0A,
        (0x38A0u64 << 48)
            | (1u64 << 42)
            | (1u64 << 39)
            | (5u64 << 20)
            | PRED_PT
            | (6u64 << 8)
            | 0x0A,
        enc_exit(),
    ];
    build_stream(hdr, &insns)
}

#[test]
fn spirv_val_validates_comprehensive_fp_variants() {
    let res = translate_maxwell_to_spirv(&fixture_comprehensive_fp(), &TranslateConfig::default())
        .unwrap();
    assert_spirv_val_ok("comprehensive_fp_variants", &res.spirv);
}

#[test]
fn spirv_val_validates_comprehensive_int_and_pred_variants() {
    let res = translate_maxwell_to_spirv(&fixture_comprehensive_int(), &TranslateConfig::default())
        .unwrap();
    assert_spirv_val_ok("comprehensive_int_and_pred_variants", &res.spirv);
}

#[test]
fn lower_rejects_unsupported_stages_and_unmodeled_flags() {
    let cfg = TranslateConfig::default();

    // TessControl stage fails closed without DeviceCaps::supports_tessellation_shader.
    let mut tess_hdr = [0u8; 80];
    tess_hdr[0..4].copy_from_slice(&(1u32 | (2 << 10)).to_le_bytes());
    let tess_stream = build_stream(tess_hdr, &[enc_exit()]);
    assert!(matches!(
        translate_maxwell_to_spirv(&tess_stream, &cfg),
        Err(ShaderError::UnsupportedFeature { .. })
    ));

    let vs_hdr = MaxwellHeader::synthetic_vertex(&[], 0xF, &[]);
    let fs_hdr = MaxwellHeader::synthetic_fragment(&[], 0xF, false);

    let bad_fs_insns: &[u64] = &[
        (0x5C98u64 << 48) | PRED_PT,                    // MOV bad mask
        (0x0100u64 << 48) | PRED_PT,                    // MOV32I bad mask
        (0xEF90u64 << 48) | (5u64 << 48) | PRED_PT | 1, // LDC dynamic B64 unaligned dest
        (0xEF90u64 << 48) | (4u64 << 48) | (1u64 << 44) | PRED_PT | (255u64 << 8), // LDC mode != 0
        (0xEF90u64 << 48) | (4u64 << 48) | (20u64 << 36) | PRED_PT | (255u64 << 8), // LDC binding>=18
        (0xEFD8u64 << 48) | (1u64 << 31) | (0x80u64 << 20) | PRED_PT | (255u64 << 8), // ALD patch
        (0xEFD8u64 << 48) | (2u64 << 20) | PRED_PT | (255u64 << 8), // ALD unaligned offset
        (0xEFD8u64 << 48) | (0x10u64 << 20) | PRED_PT | (255u64 << 8), // ALD unsupported offset
        (0xEFF0u64 << 48) | (0x80u64 << 20) | PRED_PT,              // AST indexed
        (0xEFF0u64 << 48) | (1u64 << 31) | (0x80u64 << 20) | PRED_PT | (255u64 << 8), // AST patch
        (0x5C10u64 << 48) | (1u64 << 43) | (3u64 << 48) | PRED_PT,  // IADD X+PO
        (0x5C10u64 << 48) | (1u64 << 50) | PRED_PT,                 // IADD SAT
        (0x5CC0u64 << 48) | (1u64 << 48) | PRED_PT,                 // IADD3 X
        (0x5C40u64 << 48) | (1u64 << 43) | PRED_PT,                 // LOP X
        (0x5BE0u64 << 48) | (1u64 << 38) | PRED_PT,                 // LOP3 X
        (0x5BB0u64 << 48) | (3u64 << 45) | PRED_PT,                 // FSETP invalid bop=3
        (0x5B50u64 << 48) | (1u64 << 43) | (1u64 << 47) | PRED_PT,  // ISET X+CC
        (0x4C58u64 << 48) | (20u64 << 34) | PRED_PT,                // cbuf binding >= 18
        enc_bra_rel(-32, 7, false),                                 // OOB negative BRA target
        enc_bra_rel(200, 7, false),                                 // unmatched BRA target
    ];
    for &insn in bad_fs_insns {
        let stream = build_stream(fs_hdr, &[insn, enc_exit()]);
        assert!(
            matches!(
                translate_maxwell_to_spirv(&stream, &cfg),
                Err(ShaderError::UnsupportedFeature { .. })
            ),
            "expected UnsupportedFeature for 0x{insn:016x}"
        );
    }

    // KIL outside fragment stage
    let vs_kil = build_stream(vs_hdr, &[enc_kil(7, false), enc_exit()]);
    assert!(matches!(
        translate_maxwell_to_spirv(&vs_kil, &cfg),
        Err(ShaderError::UnsupportedFeature { .. })
    ));

    // Partial fragment output mask (0x5 = R and B only) emits exactly 2 ColorTarget outputs.
    let partial_hdr = MaxwellHeader::synthetic_fragment(&[], 0x0000_0005, false);
    let partial_stream = build_stream(partial_hdr, &[enc_exit()]);
    let partial_res = translate_maxwell_to_spirv(&partial_stream, &cfg).unwrap();
    assert_eq!(
        partial_res.resources.output_attrs,
        vec![AttrId::ColorTarget(0, 0), AttrId::ColorTarget(0, 2)]
    );
    assert_spirv_val_ok("partial_rt_mask", &partial_res.spirv);
}

#[test]
fn spirv_val_validates_bra_phi_dominance_predicated_ast_exit_and_unordered_fsetp() {
    let cfg = TranslateConfig::default();

    // [B2a] @P0 BRA target where fallthrough writes R0 and target reads R0 for ColorTarget(0) via OpPhi!
    let fs_hdr = MaxwellHeader::synthetic_fragment(&[], 0x0000_000F, false);
    let phi_res = translate_maxwell_to_spirv(
        &build_stream(
            fs_hdr,
            &[
                enc_mov32i(0, 0.25f32.to_bits()),
                enc_mov32i(1, 0.5f32.to_bits()),
                enc_fsetp_imm(0, 7, 0, 13, 0.5), // NEU = 13 -> OpFUnordNotEqual (183)
                enc_bra_rel(24, 0, false),       // offset 40, next=48, +24 -> 72
                enc_mov32i(0, 1.0f32.to_bits()), // offset 48 (fallthrough modifies R0)
                enc_nop(),                       // offset 56
                enc_exit(),                      // offset 72 (merge block emits R0 via OpPhi)
            ],
        ),
        &cfg,
    )
    .unwrap();
    assert!(
        phi_res.spirv.iter().any(|&w| (w & 0xFFFF) == 245),
        "expected OpPhi (245) in merge block"
    );
    assert!(
        phi_res.spirv.iter().any(|&w| (w & 0xFFFF) == 183),
        "expected OpFUnordNotEqual (183) for FSETP.NEU"
    );
    assert_spirv_val_ok("bra_phi_dominance_and_funord", &phi_res.spirv);

    // [B2b] Two conditional BRAs targeting the same offset now lower via general CFG and validate!
    let dup_bra_stream = build_stream(
        fs_hdr,
        &[
            enc_bra_rel(24, 0, false), // 8 -> next 16 + 24 = 40
            enc_bra_rel(16, 1, false), // 16 -> next 24 + 16 = 40
            enc_nop(),                 // 24
            enc_exit(),                // 40
        ],
    );
    let dup_res = translate_maxwell_to_spirv(&dup_bra_stream, &cfg).unwrap();
    assert_spirv_val_ok("dup_bra_general_cfg", &dup_res.spirv);

    // [B3a] Predicated @P0 AST in vertex shader.
    let vs_hdr = MaxwellHeader::synthetic_vertex(&[(0, 0xF)], 0xF, &[(0, 0xF)]);
    let pred_ast_stream = build_stream(
        vs_hdr,
        &[
            enc_ald(0, 0x80, 3),
            enc_fsetp_imm(0, 7, 0, 4, 0.0),
            with_pred(enc_ast(0, 0x80, 3), 0, false),
            enc_ast(0, 0x70, 3),
            enc_exit(),
        ],
    );
    let ast_res = translate_maxwell_to_spirv(&pred_ast_stream, &cfg).unwrap();
    assert_spirv_val_ok("predicated_ast_vertex", &ast_res.spirv);

    // [B3b] Predicated @P0 EXIT in fragment shader.
    let pred_exit_stream = build_stream(
        fs_hdr,
        &[
            enc_mov32i(0, 1.0f32.to_bits()),
            enc_fsetp_imm(0, 7, 0, 2, 1.0),
            with_pred(enc_exit(), 0, false),
            enc_mov32i(0, 0.0f32.to_bits()),
            enc_exit(),
        ],
    );
    let exit_res = translate_maxwell_to_spirv(&pred_exit_stream, &cfg).unwrap();
    assert_spirv_val_ok("predicated_exit_fragment", &exit_res.spirv);
}

fn spirv_has_op_decorate(words: &[u32], decoration: u32) -> bool {
    const OP_DECORATE: u16 = 71;
    let mut i = 5usize;
    while let Some(&w) = words.get(i) {
        let count = usize::try_from(w >> 16).unwrap_or(1).max(1);
        let op = u16::try_from(w & 0xFFFF).unwrap_or(0);
        if op == OP_DECORATE
            && count >= 3
            && words.get(i.saturating_add(2)).copied() == Some(decoration)
        {
            return true;
        }
        i = i.saturating_add(count);
    }
    false
}

#[test]
fn spirv_val_validates_exit_kil_flow_test_and_stage_io_rules() {
    let cfg = TranslateConfig::default();
    let fs_hdr = MaxwellHeader::synthetic_fragment(&[], 0x0000_000F, true);

    // [B1] EXIT.F (0xE300_0000_0007_0000) is a no-op so MOV32I R0, 1.0 + EXIT.T executes.
    let one_bits = 1.0f32.to_bits();
    let exit_f_stream = build_stream(
        fs_hdr,
        &[
            0xE300_0000_0007_0000, // EXIT.F
            enc_mov32i(0, one_bits),
            0xE300_0000_0007_000F, // EXIT.T
        ],
    );
    let exit_f_res = translate_maxwell_to_spirv(&exit_f_stream, &cfg).unwrap();
    assert!(
        exit_f_res.spirv.contains(&one_bits),
        "EXIT.F must not terminate before MOV32I R0, 1.0"
    );
    assert_spirv_val_ok("exit_f_then_color_write", &exit_f_res.spirv);

    // [B1] KIL.F (0xE330_0000_0007_0000) emits NO OpKill (opcode 252).
    let kil_f_stream = build_stream(
        fs_hdr,
        &[
            0xE330_0000_0007_0000, // KIL.F
            enc_mov32i(0, one_bits),
            enc_exit(),
        ],
    );
    let kil_f_res = translate_maxwell_to_spirv(&kil_f_stream, &cfg).unwrap();
    assert!(!kil_f_res.resources.uses_discard);
    assert!(
        !kil_f_res.spirv.iter().any(|&w| (w & 0xFFFF) == 252),
        "KIL.F must not emit OpKill"
    );
    assert_spirv_val_ok("kil_f_noop", &kil_f_res.spirv);

    // [B1] CC flow_test (0x01) on EXIT and KIL lowers cleanly and validates.
    let exit_cc_res = translate_maxwell_to_spirv(
        &build_stream(fs_hdr, &[0xE300_0000_0007_0001, enc_exit()]),
        &cfg,
    )
    .unwrap();
    assert_spirv_val_ok("exit_cc_0x01", &exit_cc_res.spirv);
    let kil_cc_res = translate_maxwell_to_spirv(
        &build_stream(fs_hdr, &[0xE330_0000_0007_0001, enc_exit()]),
        &cfg,
    )
    .unwrap();
    assert_spirv_val_ok("kil_cc_0x01", &kil_cc_res.spirv);

    // [B2] Valid FS ALD Position (FragCoord) passes spirv-val.
    let fs_fragcoord = build_stream(fs_hdr, &[enc_ald(0, 0x70, 3), enc_exit()]);
    let fc_res = translate_maxwell_to_spirv(&fs_fragcoord, &cfg).unwrap();
    assert_spirv_val_ok("fragment_ald_fragcoord", &fc_res.spirv);

    // [B2] VS ALD Position, FS AST Position, FS AST Generic, ALD.O (bit 32) fail closed.
    let vs_hdr = MaxwellHeader::synthetic_vertex(&[(0, 0xF)], 0xF, &[]);
    assert!(matches!(
        translate_maxwell_to_spirv(
            &build_stream(vs_hdr, &[enc_ald(0, 0x70, 0), enc_exit()]),
            &cfg
        ),
        Err(ShaderError::UnsupportedFeature { .. })
    ));
    assert!(matches!(
        translate_maxwell_to_spirv(
            &build_stream(fs_hdr, &[enc_ast(0, 0x70, 0), enc_exit()]),
            &cfg
        ),
        Err(ShaderError::UnsupportedFeature { .. })
    ));
    assert!(matches!(
        translate_maxwell_to_spirv(
            &build_stream(fs_hdr, &[enc_ast(0, 0x80, 0), enc_exit()]),
            &cfg
        ),
        Err(ShaderError::UnsupportedFeature { .. })
    ));
    assert!(matches!(
        translate_maxwell_to_spirv(
            &build_stream(vs_hdr, &[enc_ald(0, 0x80, 0) | (1u64 << 32), enc_exit()]),
            &cfg
        ),
        Err(ShaderError::UnsupportedFeature { .. })
    ));

    // Fragment omap_depth, omap_sample_mask, and both translate and validate cleanly.
    for bits in [0x01u32, 0x02u32, 0x03u32] {
        let mut hdr = MaxwellHeader::synthetic_fragment(&[], 0xF, false);
        hdr[76..80].copy_from_slice(&bits.to_le_bytes());
        let res = translate_maxwell_to_spirv(&build_stream(hdr, &[enc_exit()]), &cfg).unwrap();
        assert_spirv_val_ok(&format!("exit_omap_bits_{bits:x}"), &res.spirv);
    }
}

#[test]
fn spirv_val_validates_fragment_interpolation_decorations_and_fp_modifier_guards() {
    const DEC_NO_PERSPECTIVE: u32 = 13;
    const DEC_FLAT: u32 = 14;
    let cfg = TranslateConfig::default();

    // [B4] Constant -> Flat (14), ScreenLinear -> NoPerspective (13), Perspective -> neither.
    let hdr_flat =
        MaxwellHeader::synthetic_fragment(&[(0, [PixelImap::Constant; 4])], 0x0000_000F, false);
    let res_flat =
        translate_maxwell_to_spirv(&build_stream(hdr_flat, &[enc_ipa(0, 32), enc_exit()]), &cfg)
            .unwrap();
    assert!(spirv_has_op_decorate(&res_flat.spirv, DEC_FLAT));
    assert!(!spirv_has_op_decorate(&res_flat.spirv, DEC_NO_PERSPECTIVE));
    assert_spirv_val_ok("fragment_ipa_flat", &res_flat.spirv);

    let hdr_nopersp =
        MaxwellHeader::synthetic_fragment(&[(0, [PixelImap::ScreenLinear; 4])], 0x0000_000F, false);
    let res_nopersp = translate_maxwell_to_spirv(
        &build_stream(hdr_nopersp, &[enc_ipa(0, 32), enc_exit()]),
        &cfg,
    )
    .unwrap();
    assert!(!spirv_has_op_decorate(&res_nopersp.spirv, DEC_FLAT));
    assert!(spirv_has_op_decorate(
        &res_nopersp.spirv,
        DEC_NO_PERSPECTIVE
    ));
    assert_spirv_val_ok("fragment_ipa_noperspective", &res_nopersp.spirv);

    let hdr_persp =
        MaxwellHeader::synthetic_fragment(&[(0, [PixelImap::Perspective; 4])], 0x0000_000F, false);
    let res_persp = translate_maxwell_to_spirv(
        &build_stream(hdr_persp, &[enc_ipa(0, 32), enc_exit()]),
        &cfg,
    )
    .unwrap();
    assert!(!spirv_has_op_decorate(&res_persp.spirv, DEC_FLAT));
    assert!(!spirv_has_op_decorate(&res_persp.spirv, DEC_NO_PERSPECTIVE));
    assert_spirv_val_ok("fragment_ipa_perspective", &res_persp.spirv);

    // Distinct SPIR-V outputs for distinct interpolation modes.
    assert_ne!(res_flat.spirv, res_nopersp.spirv);
    assert_ne!(res_flat.spirv, res_persp.spirv);
    assert_ne!(res_nopersp.spirv, res_persp.spirv);

    // Mixed modes across two generic slots (slot 0 Flat, slot 1 NoPerspective).
    let hdr_mixed = MaxwellHeader::synthetic_fragment(
        &[
            (0, [PixelImap::Constant; 4]),
            (1, [PixelImap::ScreenLinear; 4]),
        ],
        0x0000_000F,
        false,
    );
    let res_mixed = translate_maxwell_to_spirv(
        &build_stream(hdr_mixed, &[enc_ipa(0, 32), enc_ipa(1, 36), enc_exit()]),
        &cfg,
    )
    .unwrap();
    assert!(spirv_has_op_decorate(&res_mixed.spirv, DEC_FLAT));
    assert!(spirv_has_op_decorate(&res_mixed.spirv, DEC_NO_PERSPECTIVE));
    assert_spirv_val_ok("fragment_ipa_mixed_flat_nopersp", &res_mixed.spirv);

    // Reading an Unused slot fails closed.
    let hdr_unused = MaxwellHeader::synthetic_fragment(&[], 0x0000_000F, false);
    assert!(matches!(
        translate_maxwell_to_spirv(
            &build_stream(hdr_unused, &[enc_ipa(0, 32), enc_exit()]),
            &cfg
        ),
        Err(ShaderError::UnsupportedFeature { .. })
    ));

    // [B5] FMUL scale without FTZ and invalid FMZ/scale fail closed.
    let bad_fp: &[u64] = &[
        (0x5C68u64 << 48) | (1u64 << 41) | PRED_PT, // FMUL scale without FTZ
        (0x5C68u64 << 48) | (7u64 << 41) | (1u64 << 44) | PRED_PT, // FMUL invalid scale 7
        (0x5C68u64 << 48) | (3u64 << 44) | PRED_PT, // FMUL invalid fmz 3
        (0x5980u64 << 48) | (3u64 << 53) | PRED_PT, // FFMA invalid fmz_mode 3
    ];
    for &insn in bad_fp {
        assert!(
            matches!(
                translate_maxwell_to_spirv(&build_stream(hdr_unused, &[insn, enc_exit()]), &cfg),
                Err(ShaderError::UnsupportedFeature { .. })
            ),
            "expected fail-closed for FP modifier word 0x{insn:016x}"
        );
    }
}

#[test]
fn spirv_val_validates_stage2_math_bitfield_conversions_and_xmad() {
    let cfg = TranslateConfig::default();
    let fs_hdr = MaxwellHeader::synthetic_fragment(&[], 0x0000_000F, false);

    let insns = [
        enc_mov32i(0, 2.0f32.to_bits()),
        enc_mov32i(1, 0.5f32.to_bits()),
        enc_mov32i(4, 0x1234_5678),
        enc_mov32i(5, 0x0000_0804), // offset=4, count=8
        // MUFU: COS(0), SIN(1), EX2(2), LG2(3), RCP(4), RSQ(5), SQRT(8) + abs/neg/sat
        (0x5080u64 << 48) | PRED_PT,
        (0x5080u64 << 48) | (1u64 << 20) | PRED_PT,
        (0x5080u64 << 48) | (2u64 << 20) | PRED_PT,
        (0x5080u64 << 48) | (3u64 << 20) | PRED_PT,
        (0x5080u64 << 48) | (4u64 << 20) | PRED_PT,
        (0x5080u64 << 48) | (5u64 << 20) | PRED_PT,
        (0x5080u64 << 48) | (1u64 << 50) | (1u64 << 48) | (1u64 << 46) | (8u64 << 20) | PRED_PT,
        // FMNMX reg/cbuf/imm with neg_pred
        (0x5C60u64 << 48) | (7u64 << 39) | (1u64 << 20) | PRED_PT,
        (0x4C60u64 << 48) | (1u64 << 42) | (7u64 << 39) | PRED_PT,
        (0x3860u64 << 48) | (7u64 << 39) | (0x3F800u64 << 20) | PRED_PT,
        // IMNMX reg/cbuf/imm signed & unsigned
        (0x5C20u64 << 48)
            | (1u64 << 48)
            | (7u64 << 39)
            | (5u64 << 20)
            | PRED_PT
            | (4u64 << 8)
            | 0x04,
        (0x4C20u64 << 48) | (7u64 << 39) | PRED_PT | (4u64 << 8) | 0x04,
        (0x3820u64 << 48) | (7u64 << 39) | (9u64 << 20) | PRED_PT | (4u64 << 8) | 0x04,
        // SHL reg/cbuf/imm (wrapped & clamped)
        (0x5C48u64 << 48) | (1u64 << 39) | (5u64 << 20) | PRED_PT | (4u64 << 8) | 0x06,
        (0x4C48u64 << 48) | PRED_PT | (6u64 << 8) | 0x06,
        (0x3848u64 << 48) | (3u64 << 20) | PRED_PT | (6u64 << 8) | 0x06,
        // SHR reg/cbuf/imm (logical & arithmetic, wrapped & clamped)
        (0x5C28u64 << 48) | (1u64 << 48) | (5u64 << 20) | PRED_PT | (6u64 << 8) | 0x06,
        (0x4C28u64 << 48) | (1u64 << 39) | PRED_PT | (6u64 << 8) | 0x06,
        (0x3828u64 << 48) | (2u64 << 20) | PRED_PT | (6u64 << 8) | 0x06,
        // SHF left/right reg/imm (U32, U64, S64, wrapped & clamped)
        (0x5BF8u64 << 48)
            | (1u64 << 50)
            | (5u64 << 39)
            | (4u64 << 20)
            | PRED_PT
            | (6u64 << 8)
            | 0x07,
        (0x36F8u64 << 48)
            | (5u64 << 39)
            | (2u64 << 37)
            | (4u64 << 20)
            | PRED_PT
            | (6u64 << 8)
            | 0x07,
        (0x5CF8u64 << 48)
            | (5u64 << 39)
            | (3u64 << 37)
            | (4u64 << 20)
            | PRED_PT
            | (6u64 << 8)
            | 0x07,
        (0x38F8u64 << 48)
            | (1u64 << 50)
            | (5u64 << 39)
            | (2u64 << 37)
            | (4u64 << 20)
            | PRED_PT
            | (6u64 << 8)
            | 0x07,
        // BFE reg/cbuf/imm signed & unsigned
        (0x5C00u64 << 48) | (1u64 << 48) | (5u64 << 20) | PRED_PT | (4u64 << 8) | 0x08,
        (0x4C00u64 << 48) | PRED_PT | (4u64 << 8) | 0x08,
        (0x3800u64 << 48) | (0x0804u64 << 20) | PRED_PT | (4u64 << 8) | 0x08,
        // BFI reg/cr/rc/imm
        (0x5BF0u64 << 48) | (4u64 << 39) | (5u64 << 20) | PRED_PT | (8u64 << 8) | 0x08,
        (0x4BF0u64 << 48) | (4u64 << 39) | PRED_PT | (8u64 << 8) | 0x08,
        (0x53F0u64 << 48) | (5u64 << 39) | PRED_PT | (8u64 << 8) | 0x08,
        (0x36F0u64 << 48) | (4u64 << 39) | (0x0804u64 << 20) | PRED_PT | (8u64 << 8) | 0x08,
        enc_exit(),
    ];
    let res = translate_maxwell_to_spirv(&build_stream(fs_hdr, &insns), &cfg).unwrap();
    assert_spirv_val_ok("stage2_math_and_bitfield", &res.spirv);
}

#[test]
fn spirv_val_validates_stage2_conversions_and_xmad() {
    let cfg = TranslateConfig::default();
    let fs_hdr = MaxwellHeader::synthetic_fragment(&[], 0x0000_000F, false);
    let insns = [
        enc_mov32i(1, 0.5f32.to_bits()),
        enc_mov32i(4, 0x1234_5678),
        enc_mov32i(5, 0x0000_0804),
        enc_mov32i(8, 42),
        // I2F reg/cbuf/imm signed/unsigned + abs/neg
        (0x5CB8u64 << 48)
            | (1u64 << 49)
            | (1u64 << 45)
            | (8u64 << 20)
            | PRED_PT
            | (1u64 << 13)
            | (2u64 << 10)
            | (2u64 << 8)
            | 0x01,
        (0x4CB8u64 << 48) | PRED_PT | (2u64 << 10) | (2u64 << 8) | 0x01,
        (0x38B8u64 << 48) | (7u64 << 20) | PRED_PT | (2u64 << 10) | (2u64 << 8) | 0x01,
        // F2I reg/cbuf signed/unsigned + all 4 rounding modes
        (0x5CB0u64 << 48)
            | (1u64 << 49)
            | (1u64 << 45)
            | (1u64 << 20)
            | PRED_PT
            | (1u64 << 12)
            | (2u64 << 10)
            | (2u64 << 8)
            | 0x09,
        (0x5CB0u64 << 48)
            | (1u64 << 39)
            | (1u64 << 20)
            | PRED_PT
            | (2u64 << 10)
            | (2u64 << 8)
            | 0x09,
        (0x5CB0u64 << 48)
            | (2u64 << 39)
            | (1u64 << 20)
            | PRED_PT
            | (2u64 << 10)
            | (2u64 << 8)
            | 0x09,
        (0x4CB0u64 << 48)
            | (3u64 << 39)
            | PRED_PT
            | (1u64 << 12)
            | (2u64 << 10)
            | (2u64 << 8)
            | 0x09,
        // F2F reg/cbuf/imm: pass, round, floor, ceil, trunc, sat
        (0x5CA8u64 << 48)
            | (1u64 << 50)
            | (1u64 << 49)
            | (1u64 << 45)
            | (1u64 << 20)
            | PRED_PT
            | (2u64 << 10)
            | (2u64 << 8)
            | 0x02,
        (0x5CA8u64 << 48)
            | (8u64 << 39)
            | (2u64 << 20)
            | PRED_PT
            | (2u64 << 10)
            | (2u64 << 8)
            | 0x02,
        (0x5CA8u64 << 48)
            | (9u64 << 39)
            | (2u64 << 20)
            | PRED_PT
            | (2u64 << 10)
            | (2u64 << 8)
            | 0x02,
        (0x4CA8u64 << 48) | (10u64 << 39) | PRED_PT | (2u64 << 10) | (2u64 << 8) | 0x02,
        (0x38A8u64 << 48)
            | (11u64 << 39)
            | (0x3FC00u64 << 20)
            | PRED_PT
            | (2u64 << 10)
            | (2u64 << 8)
            | 0x02,
        // I2I reg/cbuf/imm: abs + neg
        (0x5CE0u64 << 48)
            | (1u64 << 49)
            | (1u64 << 45)
            | (9u64 << 20)
            | PRED_PT
            | (2u64 << 10)
            | (2u64 << 8)
            | 0x09,
        (0x4CE0u64 << 48) | PRED_PT | (2u64 << 10) | (2u64 << 8) | 0x09,
        (0x38E0u64 << 48) | (12u64 << 20) | PRED_PT | (2u64 << 10) | (2u64 << 8) | 0x09,
        // XMAD reg/cr/rc/imm: Default, CLO, CHI, CBCC, psl, mrg, half_a/half_b, signed
        (0x5B00u64 << 48)
            | (1u64 << 53)
            | (1u64 << 49)
            | (1u64 << 48)
            | (4u64 << 39)
            | (1u64 << 37)
            | (1u64 << 36)
            | (1u64 << 35)
            | (5u64 << 20)
            | PRED_PT
            | (9u64 << 8)
            | 0x0A,
        (0x5B00u64 << 48)
            | (1u64 << 50)
            | (4u64 << 39)
            | (5u64 << 20)
            | PRED_PT
            | (10u64 << 8)
            | 0x0A,
        (0x5B00u64 << 48)
            | (2u64 << 50)
            | (4u64 << 39)
            | (5u64 << 20)
            | PRED_PT
            | (10u64 << 8)
            | 0x0A,
        (0x5B00u64 << 48)
            | (4u64 << 50)
            | (4u64 << 39)
            | (5u64 << 20)
            | PRED_PT
            | (10u64 << 8)
            | 0x0A,
        (0x4E00u64 << 48)
            | (1u64 << 56)
            | (1u64 << 55)
            | (1u64 << 52)
            | (4u64 << 39)
            | PRED_PT
            | (10u64 << 8)
            | 0x0A,
        (0x5100u64 << 48) | (1u64 << 52) | (4u64 << 39) | PRED_PT | (10u64 << 8) | 0x0A,
        (0x3600u64 << 48) | (4u64 << 39) | (16u64 << 20) | PRED_PT | (10u64 << 8) | 0x03,
        enc_exit(),
    ];

    let res = translate_maxwell_to_spirv(&build_stream(fs_hdr, &insns), &cfg).unwrap();
    assert_spirv_val_ok("stage2_math_bitfield_conversions_xmad", &res.spirv);
}

#[test]
fn spirv_val_validates_stage2_sysvals_ipa_and_textures_2d() {
    let cfg = TranslateConfig::default();

    // 1. Vertex shader reading ALD VertexId (0x2FC) and InstanceId (0x2F8).
    let vs_hdr = MaxwellHeader::synthetic_vertex(&[], 0xF, &[]);
    let vs_stream = build_stream(
        vs_hdr,
        &[
            enc_ald(0, 0x2FC, 0), // R0 = VertexIndex
            enc_ald(1, 0x2F8, 0), // R1 = InstanceIndex
            enc_ald(1, 0x2F8, 0), // Read twice: the push constant block is declared once
            // Convert R0, R1 to f32 via I2F.F32.U32 and store Position
            (0x5CB8u64 << 48) | PRED_PT | (2u64 << 10) | (2u64 << 8),
            (0x5CB8u64 << 48) | (1u64 << 20) | PRED_PT | (2u64 << 10) | (2u64 << 8) | 0x01,
            enc_mov32i(2, 0.0f32.to_bits()),
            enc_mov32i(3, 1.0f32.to_bits()),
            enc_ast(0, 0x70, 3),
            enc_exit(),
        ],
    );
    let vs_res = translate_maxwell_to_spirv(&vs_stream, &cfg).unwrap();
    assert!(vs_res.resources.sys_vals.contains(&SysVal::VertexIndex));
    assert!(vs_res.resources.sys_vals.contains(&SysVal::InstanceIndex));
    assert_spirv_val_ok("stage2_vertex_sysvals", &vs_res.spirv);

    // 2. Fragment shader with S2R SR_LANEID, IPA (Perspective & ScreenLinear), TEXS, TEX, and TLD.
    let fs_hdr = MaxwellHeader::synthetic_fragment(
        &[
            (0, [PixelImap::Perspective; 4]),
            (1, [PixelImap::ScreenLinear; 4]),
        ],
        0x0000_000F,
        false,
    );
    let fs_stream = build_stream(
        fs_hdr,
        &[
            // S2R R10, SR_LANEID (0)
            (0xF0C8u64 << 48) | PRED_PT | 0x0A,
            // IPA Generic0.xy (Perspective -> multiplies by FragCoord.w)
            enc_ipa(4, 32),
            enc_ipa(5, 33),
            // IPA Generic1.xy (ScreenLinear -> no FragCoord.w multiply)
            enc_ipa(6, 36),
            enc_ipa(7, 37),
            // TEXS.2D.F32 R0..R1, R2..R3, R4, R5, cbuf_offset=8 (word=8 -> byte=32), swizzle=4 (RGBA)
            (0xD000u64 << 48)
                | (1u64 << 59)
                | (1u64 << 53)
                | (4u64 << 50)
                | (8u64 << 36)
                | (2u64 << 28)
                | (5u64 << 20)
                | PRED_PT
                | (4u64 << 8),
            // TEXS.2D.F32 RG-only (dest_b = RZ=255, swizzle=4 -> R|G)
            (0xD000u64 << 48)
                | (1u64 << 59)
                | (1u64 << 53)
                | (4u64 << 50)
                | (8u64 << 36)
                | (255u64 << 28)
                | (5u64 << 20)
                | PRED_PT
                | (4u64 << 8)
                | 0x08,
            // TEX.2D R0..R3, R6..R7, cbuf_offset=12 (byte=48), mask=0xF, sparse=PT(7)
            (0xC000u64 << 48)
                | (7u64 << 51)
                | (12u64 << 36)
                | (0xFu64 << 31)
                | (2u64 << 28)
                | PRED_PT
                | (6u64 << 8),
            // TLD.2D R0..R3, R10..R11, lod=R10 (bit 55=1), cbuf_offset=16 (byte=64), mask=0xF, sparse=PT(7)
            (0xDC00u64 << 48)
                | (1u64 << 55)
                | (7u64 << 51)
                | (16u64 << 36)
                | (0xFu64 << 31)
                | (2u64 << 28)
                | (10u64 << 20)
                | PRED_PT
                | (10u64 << 8),
            // TLD.2D without explicit LOD (bit 55=0)
            (0xDC00u64 << 48)
                | (7u64 << 51)
                | (16u64 << 36)
                | (0x3u64 << 31)
                | (2u64 << 28)
                | PRED_PT
                | (10u64 << 8),
            enc_exit(),
        ],
    );
    let fs_res = translate_maxwell_to_spirv(&fs_stream, &cfg).unwrap();
    assert!(
        fs_res
            .resources
            .sys_vals
            .contains(&SysVal::SubgroupLocalInvocationId)
    );
    assert!(fs_res.resources.input_attrs.contains(&AttrId::Position(3)));
    let t2d = |binding, cbuf_byte_offset| Texture2dBinding {
        binding,
        cbuf_binding: None,
        cbuf_byte_offset,
        target: viberden_shader::TexTarget::Color2D,
        query_only: false,
    };
    assert_eq!(
        fs_res.resources.textures_2d,
        vec![t2d(1120, 32), t2d(1121, 48), t2d(1122, 64)]
    );
    assert_spirv_val_ok("stage2_fragment_s2r_ipa_tex", &fs_res.spirv);

    // 3. Compute IR program exercising LocalInvocationId(0..3) and WorkgroupId(0..3) with spirv-val.
    let mut comp = IrProgram::new(ShaderStage::Compute);
    let blk = comp.new_block();
    let tx = comp.emit(
        blk,
        Some(IrType::U32),
        Inst::LoadSysVal(SysVal::LocalInvocationId(0)),
    );
    let ty = comp.emit(
        blk,
        Some(IrType::U32),
        Inst::LoadSysVal(SysVal::LocalInvocationId(1)),
    );
    let tz = comp.emit(
        blk,
        Some(IrType::U32),
        Inst::LoadSysVal(SysVal::LocalInvocationId(2)),
    );
    let wx = comp.emit(
        blk,
        Some(IrType::U32),
        Inst::LoadSysVal(SysVal::WorkgroupId(0)),
    );
    let wy = comp.emit(
        blk,
        Some(IrType::U32),
        Inst::LoadSysVal(SysVal::WorkgroupId(1)),
    );
    let wz = comp.emit(
        blk,
        Some(IrType::U32),
        Inst::LoadSysVal(SysVal::WorkgroupId(2)),
    );
    let s1 = comp.emit(blk, Some(IrType::U32), Inst::IAdd(tx, ty));
    let s2 = comp.emit(blk, Some(IrType::U32), Inst::IAdd(tz, wx));
    let s3 = comp.emit(blk, Some(IrType::U32), Inst::IAdd(wy, wz));
    let _ = comp.emit(blk, Some(IrType::U32), Inst::IAdd(s1, s2));
    let _ = comp.emit(blk, Some(IrType::U32), Inst::IAdd(s2, s3));
    let _ = comp.emit(blk, None, Inst::Return);
    let mut budget = IrPassBudget::new(64);
    collect_resources(&mut comp, &mut budget).unwrap();
    let comp_spv = emit_spirv(&comp, &DeviceCaps::default()).unwrap();
    assert_spirv_val_ok("stage2_compute_sysvals", &comp_spv);
}

#[test]
fn stage2_rejects_unmodeled_modes_and_direct_emit_lists_entrypoint_vars() {
    let cfg = TranslateConfig::default();
    let fs_hdr = MaxwellHeader::synthetic_fragment(&[], 0xF, false);

    let bad_insns: &[u64] = &[
        (0x5080u64 << 48) | (6u64 << 20) | PRED_PT, // MUFU RCP64H
        (0x5C60u64 << 48) | (1u64 << 47) | PRED_PT, // FMNMX CC
        (0x5C20u64 << 48) | (1u64 << 43) | PRED_PT, // IMNMX mode != 0
        (0x5C48u64 << 48) | (1u64 << 43) | PRED_PT, // SHL X
        (0x5C28u64 << 48) | (1u64 << 43) | PRED_PT, // SHR XMODE
        (0x5BF8u64 << 48) | (1u64 << 48) | PRED_PT, // SHF X
        (0x5BF8u64 << 48) | (1u64 << 37) | PRED_PT, // SHF undefined max_shift
        (0x5CB8u64 << 48) | (1u64 << 41) | PRED_PT | (2u64 << 10) | (2u64 << 8), // I2F U32 selector
        (0x5CE0u64 << 48) | PRED_PT | (3u64 << 10) | (2u64 << 8), // I2I 64-bit src
        (0x5B00u64 << 48) | (1u64 << 38) | PRED_PT, // XMAD X
        (0x5B00u64 << 48) | (3u64 << 50) | PRED_PT, // XMAD CSFU
        (0xF0C8u64 << 48) | (1u64 << 20) | PRED_PT, // S2R SR_CLOCK (unsupported)
        enc_ipa(0, 32) | (1u64 << 52),              // IPA Centroid sample_mode != 0
        enc_ipa(0, 32) | (3u64 << 54),              // IPA SC interp_mode == 3
        (0xD000u64 << 48) | (1u64 << 59) | (14u64 << 53) | PRED_PT, // TEXS invalid enc 14
        (0xD000u64 << 48) | (1u64 << 59) | (1u64 << 53) | (7u64 << 50) | PRED_PT, // TEXS bad RGBA swizzle
        (0xD000u64 << 48) | (1u64 << 59) | (1u64 << 53) | (4u64 << 50) | PRED_PT | 1, // TEXS unaligned dest_a
        (0xC000u64 << 48) | (7u64 << 51) | (5u64 << 28) | PRED_PT, // TEX 3D array
        (0xC000u64 << 48) | (7u64 << 51) | (4u64 << 55) | (2u64 << 28) | PRED_PT, // TEX invalid blod=4
        (0xDC00u64 << 48) | (7u64 << 51) | (1u64 << 54) | (2u64 << 28) | PRED_PT, // TLD clamp
        (0xC800u64 << 48) | (2u64 << 54) | (7u64 << 51) | (2u64 << 28) | PRED_PT, // TLD4 PTP offset
    ];
    for &insn in bad_insns {
        let stream = build_stream(fs_hdr, &[insn, enc_exit()]);
        assert!(
            matches!(
                translate_maxwell_to_spirv(&stream, &cfg),
                Err(ShaderError::UnsupportedFeature { .. })
            ),
            "expected UnsupportedFeature for 0x{insn:016x}"
        );
    }

    // 64-bit integer and F64 sources are modeled in 32-bit IR.
    for (name, insn) in [
        (
            "i2f_f32_u64",
            (0x5CB8u64 << 48) | PRED_PT | (3u64 << 10) | (2u64 << 8),
        ),
        (
            "f2i_u32_f64",
            (0x5CB0u64 << 48) | PRED_PT | (3u64 << 10) | (2u64 << 8),
        ),
    ] {
        let stream = build_stream(fs_hdr, &[insn, enc_exit()]);
        let res = translate_maxwell_to_spirv(&stream, &cfg).unwrap();
        assert_spirv_val_ok(name, &res.spirv);
    }

    // [D4] Direct call to emit_spirv (without collect_resources) still lists all I/O vars in OpEntryPoint.
    let mut direct = IrProgram::new(ShaderStage::Vertex);
    let blk = direct.new_block();
    let v = direct.emit(
        blk,
        Some(IrType::F32),
        Inst::LoadAttr {
            attr: AttrId::Generic(0, 0),
        },
    );
    let _ = direct.emit(
        blk,
        None,
        Inst::StoreAttr {
            attr: AttrId::Position(0),
            value: v,
        },
    );
    let _ = direct.emit(blk, None, Inst::Return);
    let spv = emit_spirv(&direct, &DeviceCaps::default()).unwrap();
    assert_spirv_val_ok("direct_emit_without_collect_resources", &spv);
}

#[test]
fn spirv_val_validates_w8b_delta_stage_bindings_f2i_sat_and_bfe_bfi_edges() {
    const OP_DECORATE: u32 = 71;
    const DEC_BINDING: u32 = 33;
    let has_binding = |words: &[u32], binding: u32| {
        words
            .windows(4)
            .any(|w| (w[0] & 0xFFFF) == OP_DECORATE && w[2] == DEC_BINDING && w[3] == binding)
    };
    let cfg = TranslateConfig::default();

    // 1. Per-stage DescriptorSet 0 binding layout: Vertex cbuf 0 = 0, Fragment cbuf 0 = 512, tex 0 = 544.
    let vs = translate_maxwell_to_spirv(&fixture_vertex_cbuf_transform(), &cfg).unwrap();
    assert_eq!(
        vs.resources.cbufs[0].descriptor_binding,
        cbuf_descriptor_binding(ShaderStage::Vertex, 0)
    );
    assert!(has_binding(&vs.spirv, 0));
    assert!(!has_binding(&vs.spirv, 512));

    let fs_hdr =
        MaxwellHeader::synthetic_fragment(&[(0, [PixelImap::Perspective; 4])], 0x0000_000F, false);
    let fs_cbuf_tex = build_stream(
        fs_hdr,
        &[
            // LDC R0, c[0x0][0x0] (guest cbuf slot 0 -> descriptor binding 512)
            (0xEF90u64 << 48) | (4u64 << 48) | PRED_PT | (255u64 << 8),
            // TEXS.2D.F32.RGBA R0, R2, R0, R0, 0x8 (tex 0 -> descriptor binding 544)
            (0xD000u64 << 48)
                | (1u64 << 59)
                | (1u64 << 53)
                | (4u64 << 50)
                | (2u64 << 28)
                | (8u64 << 36)
                | PRED_PT,
            enc_exit(),
        ],
    );
    let fs = translate_maxwell_to_spirv(&fs_cbuf_tex, &cfg).unwrap();
    assert_eq!(
        fs.resources.cbufs[0].descriptor_binding,
        cbuf_descriptor_binding(ShaderStage::Fragment, 0)
    );
    assert_eq!(
        fs.resources.textures_2d[0].binding,
        texture_2d_descriptor_binding(ShaderStage::Fragment, 0)
    );
    assert!(has_binding(&fs.spirv, 1024));
    assert!(has_binding(&fs.spirv, 1120));
    assert!(!has_binding(&fs.spirv, 0));
    assert_spirv_val_ok("w8b_delta_fragment_stage_disjoint_bindings", &fs.spirv);

    // 2. F2I signed & unsigned saturation on dynamic cbuf input + 2^31, -2^31, 2^32, ±Inf, NaN.
    let f2i_s = |dst: u64, src: u64| {
        (0x5CB0u64 << 48) | (1u64 << 12) | (2u64 << 10) | (2u64 << 8) | PRED_PT | (src << 20) | dst
    };
    let f2i_u = |dst: u64, src: u64| {
        (0x5CB0u64 << 48) | (2u64 << 10) | (2u64 << 8) | PRED_PT | (src << 20) | dst
    };
    let f2i_stream = build_stream(
        fs_hdr,
        &[
            (0xEF90u64 << 48) | (4u64 << 48) | PRED_PT | (255u64 << 8) | 1, // R1 = c[0][0]
            enc_mov32i(2, 0x4F00_0000),                                     // +2^31
            enc_mov32i(3, 0xCF00_0000),                                     // -2^31
            enc_mov32i(4, 0x4F80_0000),                                     // +2^32
            enc_mov32i(5, f32::INFINITY.to_bits()),                         // +Inf
            enc_mov32i(6, f32::NEG_INFINITY.to_bits()),                     // -Inf
            enc_mov32i(7, f32::NAN.to_bits()),                              // NaN
            f2i_s(0, 1),
            f2i_u(0, 1),
            f2i_s(0, 2),
            f2i_s(0, 3),
            f2i_u(0, 4),
            f2i_s(0, 5),
            f2i_u(0, 5),
            f2i_s(0, 6),
            f2i_u(0, 6),
            f2i_s(0, 7),
            f2i_u(0, 7),
            enc_exit(),
        ],
    );
    let f2i_res = translate_maxwell_to_spirv(&f2i_stream, &cfg).unwrap();
    assert_spirv_val_ok("w8b_delta_f2i_saturation_edges", &f2i_res.spirv);

    // 3. BFE & BFI UB-free clamping across offset = 31/32/33, count = 0/8/32, crossing (24,16).
    let bfe_s = |dst: u64, base: u64, pack: u64| {
        (0x5C00u64 << 48) | (1u64 << 48) | PRED_PT | (base << 8) | (pack << 20) | dst
    };
    let bfe_u = |dst: u64, base: u64, pack: u64| {
        (0x5C00u64 << 48) | PRED_PT | (base << 8) | (pack << 20) | dst
    };
    let bfi = |dst: u64, ins: u64, pack: u64, base: u64| {
        (0x5BF0u64 << 48) | PRED_PT | (ins << 8) | (pack << 20) | (base << 39) | dst
    };
    let bfe_bfi_stream = build_stream(
        fs_hdr,
        &[
            enc_mov32i(1, 0x8000_0001), // negative base
            enc_mov32i(2, 0x1234_5678), // positive base
            enc_mov32i(3, 0x081F),      // offset=31, count=8
            enc_mov32i(4, 0x0820),      // offset=32, count=8
            enc_mov32i(5, 0x2021),      // offset=33, count=32
            enc_mov32i(6, 0x0004),      // offset=4, count=0
            enc_mov32i(7, 0x1018),      // offset=24, count=16 (crossing)
            bfe_s(0, 1, 3),
            bfe_s(0, 1, 4),
            bfe_s(0, 1, 5),
            bfe_s(0, 2, 4),
            bfe_s(0, 1, 6),
            bfe_u(0, 1, 4),
            bfe_u(0, 2, 7),
            bfi(0, 2, 3, 1),
            bfi(0, 2, 4, 1),
            bfi(0, 2, 5, 1),
            bfi(0, 2, 6, 1),
            bfi(0, 2, 7, 1),
            enc_exit(),
        ],
    );
    let bfe_bfi_res = translate_maxwell_to_spirv(&bfe_bfi_stream, &cfg).unwrap();
    assert_spirv_val_ok("w8b_delta_bfe_bfi_edge_cases", &bfe_bfi_res.spirv);
}

#[test]
fn uam_unreachable_dead_bra_pad_after_exit_and_kil_validates_with_spirv_val() {
    let cfg = TranslateConfig::default();
    let vs_hdr = MaxwellHeader::synthetic_vertex(&[], 0xF, &[]);
    let fs_hdr = MaxwellHeader::synthetic_fragment(&[], 0xF, false);
    let bra_self = enc_bra_rel(-8, 7, false);

    // 1. Unconditional EXIT followed by unreachable BRA . in same bundle and next bundle.
    let vs_same_bundle = build_stream(
        vs_hdr,
        &[
            enc_mov32i(0, 0x3F80_0000),
            enc_ast(0, 0x70, 0),
            enc_exit(),
            bra_self,
        ],
    );
    let r1 = translate_maxwell_to_spirv(&vs_same_bundle, &cfg).unwrap();
    assert_spirv_val_ok("w12_c1_exit_dead_bra_next_bundle", &r1.spirv);

    let vs_in_bundle = build_stream(vs_hdr, &[enc_mov32i(0, 0x3F80_0000), enc_exit(), bra_self]);
    let r1b = translate_maxwell_to_spirv(&vs_in_bundle, &cfg).unwrap();
    assert_spirv_val_ok("w12_c1_exit_dead_bra_same_bundle", &r1b.spirv);

    // 2. Forward @P0 BRA target, unconditional EXIT, dead BRA . pad between EXIT and target.
    // 0x08: MOV32I R1, 1; 0x10: ISETP P0, R1, 0; 0x18: @P0 BRA +0x18 (-> 0x38);
    // 0x28: EXIT; 0x30: BRA . (dead pad); 0x38: MOV32I R0, 1.0 (target); 0x48: EXIT; 0x50: BRA .
    let vs_forward_pad = build_stream(
        vs_hdr,
        &[
            enc_mov32i(1, 1),
            enc_isetp_imm(0, 7, 1, 2, false, 0),
            enc_bra_rel(24, 0, false),  // 0x18 + 8 + 24 = 0x38
            enc_exit(),                 // 0x28
            bra_self,                   // 0x30 (dead pad)
            enc_mov32i(0, 0x3F80_0000), // 0x38 (target)
            enc_exit(),                 // 0x48
            bra_self,                   // 0x50 (dead pad)
        ],
    );
    let r2 = translate_maxwell_to_spirv(&vs_forward_pad, &cfg).unwrap();
    assert_spirv_val_ok("w12_c1_forward_bra_dead_bra_pad", &r2.spirv);

    // 3. Unconditional KIL (Fragment stage) followed by unreachable BRA . pad.
    let fs_kil_pad = build_stream(fs_hdr, &[enc_kil(7, false), bra_self, enc_nop()]);
    let r3 = translate_maxwell_to_spirv(&fs_kil_pad, &cfg).unwrap();
    assert_spirv_val_ok("w12_c1_kil_dead_bra_pad", &r3.spirv);
}

#[test]
fn typed_fragment_color_outputs_uint_and_sint_validate_with_spirv_val() {
    // Fragment shader writing RT0 (R0..R3) and RT1 (R4..R7) with integer values.
    let fs_hdr = MaxwellHeader::synthetic_fragment(&[], 0x0000_00FF, false);
    let stream = build_stream(
        fs_hdr,
        &[
            enc_mov32i(0, 0x0000_00FF),
            enc_mov32i(1, 0x0000_0080),
            enc_mov32i(2, 0x0000_0040),
            enc_mov32i(3, 0x0000_0001),
            enc_mov32i(4, 0xFFFF_FF80),
            enc_mov32i(5, 0x0000_007F),
            enc_mov32i(6, 0x0000_0000),
            enc_mov32i(7, 0xFFFF_FFFF),
            enc_exit(),
        ],
    );

    let cfg_unsigned = TranslateConfig {
        color_output_types: [ColorOutputType::Uint; MAX_COLOR_OUTPUT_TARGETS],
        ..TranslateConfig::default()
    };
    let res_unsigned = translate_maxwell_to_spirv(&stream, &cfg_unsigned).unwrap();
    assert_spirv_val_ok("w12_c2_fragment_uint_outputs", &res_unsigned.spirv);

    let cfg_signed = TranslateConfig {
        color_output_types: [ColorOutputType::Sint; MAX_COLOR_OUTPUT_TARGETS],
        ..TranslateConfig::default()
    };
    let res_signed = translate_maxwell_to_spirv(&stream, &cfg_signed).unwrap();
    assert_spirv_val_ok("w12_c2_fragment_sint_outputs", &res_signed.spirv);

    let mut mixed_types = [ColorOutputType::Float; MAX_COLOR_OUTPUT_TARGETS];
    mixed_types[0] = ColorOutputType::Uint;
    mixed_types[1] = ColorOutputType::Sint;
    let cfg_mixed = TranslateConfig {
        color_output_types: mixed_types,
        ..TranslateConfig::default()
    };
    let res_mixed = translate_maxwell_to_spirv(&stream, &cfg_mixed).unwrap();
    assert_spirv_val_ok("w12_c2_fragment_mixed_uint_sint_outputs", &res_mixed.spirv);

    assert_ne!(res_unsigned.cache_key, res_signed.cache_key);
    assert_ne!(res_unsigned.cache_key, res_mixed.cache_key);
    assert_ne!(res_signed.cache_key, res_mixed.cache_key);
}

#[test]
fn spirv_val_validates_f2i_ftz_all_rounding_modes_signed_and_unsigned() {
    let cfg = TranslateConfig::default();
    let fs_hdr = MaxwellHeader::synthetic_fragment(&[], 0x0000_000F, false);
    let f2i_ftz = |dst: u64, src: u64, signed: bool, rmode: u64| {
        (0x5CB0u64 << 48)
            | (1u64 << 44) // FTZ
            | ((rmode & 3) << 39)
            | (u64::from(signed) << 12)
            | (2u64 << 10)
            | (2u64 << 8)
            | PRED_PT
            | (src << 20)
            | dst
    };
    let stream = build_stream(
        fs_hdr,
        &[
            enc_mov32i(1, 0x0000_0001), // smallest positive subnormal f32
            enc_mov32i(2, 0x807F_FFFF), // largest magnitude negative subnormal f32
            f2i_ftz(0, 1, true, 0),     // S32 RoundEven
            f2i_ftz(0, 2, true, 1),     // S32 Floor
            f2i_ftz(0, 1, true, 2),     // S32 Ceil
            f2i_ftz(0, 2, true, 3),     // S32 Trunc
            f2i_ftz(0, 1, false, 0),    // U32 RoundEven
            f2i_ftz(0, 2, false, 1),    // U32 Floor
            f2i_ftz(0, 1, false, 2),    // U32 Ceil
            f2i_ftz(0, 2, false, 3),    // U32 Trunc
            enc_exit(),
        ],
    );
    let res = translate_maxwell_to_spirv(&stream, &cfg).unwrap();
    assert_spirv_val_ok("w13_c1_f2i_ftz_all_rounding_modes", &res.spirv);
}

#[test]
fn spirv_val_validates_general_cfg_pbk_ssy_pcnt_loops_and_switch() {
    let cfg = TranslateConfig::default();
    let fs_hdr = MaxwellHeader::synthetic_fragment(&[], 0x0000_000F, false);
    let enc_rel = |op12: u64, rel: i32, p: u8, neg: bool| -> u64 {
        let off24 = u64::from(rel.cast_unsigned() & 0x00FF_FFFF);
        with_pred((op12 << 48) | (off24 << 20) | 0x0F, p, neg)
    };
    let enc_pbk = |rel: i32| enc_rel(0xE2A0, rel, 0, false);
    let enc_ssy = |rel: i32| enc_rel(0xE290, rel, 0, false);
    let enc_pcnt = |rel: i32| enc_rel(0xE2B0, rel, 0, false);
    let enc_brk = |p: u8, neg: bool| with_pred((0xE340u64 << 48) | 0x0F, p, neg);
    let enc_cont = |p: u8, neg: bool| with_pred((0xE350u64 << 48) | 0x0F, p, neg);
    let enc_sync = |p: u8, neg: bool| with_pred((0xF0F8u64 << 48) | 0x0F, p, neg);

    // 1. PBK + multi-case switch + BRK -> shared merge -> EXIT.
    let sw_stream = build_stream(
        fs_hdr,
        &[
            enc_ldc_b32(1, 0, 0),                // 0x08
            enc_isetp_imm(0, 7, 1, 2, false, 1), // 0x10: P0 = (R1 == 1)
            enc_pbk(56),                         // 0x18 -> 0x58 (EXIT)
            enc_bra_rel(16, 0, false),           // 0x28 -> 0x40 -> 0x48 (sched-aligned)
            enc_mov32i(0, 0x3F80_0000),          // 0x30
            enc_brk(7, false),                   // 0x38
            enc_mov32i(0, 0x3F00_0000),          // 0x48
            enc_brk(7, false),                   // 0x50
            enc_exit(),                          // 0x58
        ],
    );
    let r_sw = translate_maxwell_to_spirv(&sw_stream, &cfg).unwrap();
    assert_spirv_val_ok("w13_c2_pbk_switch_brk", &r_sw.spirv);

    // 2. SSY + if/else + SYNC.
    let ssy_stream = build_stream(
        fs_hdr,
        &[
            enc_ldc_b32(1, 0, 0),                // 0x08
            enc_isetp_imm(0, 7, 1, 2, false, 0), // 0x10
            enc_ssy(48),                         // 0x18 -> 0x50
            enc_bra_rel(16, 0, false),           // 0x28 -> 0x40 -> 0x48
            enc_mov32i(0, 0x3F80_0000),          // 0x30
            enc_sync(7, false),                  // 0x38
            enc_mov32i(0, 0x0000_0000),          // 0x48
            enc_exit(),                          // 0x50 (SYNC target)
        ],
    );
    let r_ssy = translate_maxwell_to_spirv(&ssy_stream, &cfg).unwrap();
    assert_spirv_val_ok("w13_c2_ssy_if_else_sync", &r_ssy.spirv);

    // 3. PCNT + counted backward loop BRA + CONT + BRK unwinding inner SSY.
    let loop_stream = build_stream(
        fs_hdr,
        &[
            enc_mov32i(1, 4),           // 0x08: R1 = 4
            enc_mov32i(2, 0xFFFF_FFFF), // 0x10: R2 = -1
            enc_pbk(80),                // 0x18 -> 0x70
            // Loop header at 0x28:
            enc_pcnt(56),                        // 0x28 -> 0x68
            enc_ssy(48),                         // 0x30 -> 0x68
            enc_iadd_reg(1, 1, 2),               // 0x38: R1 -= 1
            enc_isetp_imm(0, 1, 1, 2, false, 0), // 0x48: P0 = (R1 == 0), P1 = !P0
            enc_brk(0, false),                   // 0x50: if R1 == 0 break (unwinds SSY, PCNT, PBK)
            enc_cont(7, false),                  // 0x58: unwinds SSY & PCNT -> 0x68
            enc_bra_rel(-72, 7, false),          // 0x68 -> 0x28 (stack = [PBK])
            enc_exit(),                          // 0x70
        ],
    );
    let r_loop = translate_maxwell_to_spirv(&loop_stream, &cfg).unwrap();
    assert_spirv_val_ok("w13_c2_pcnt_loop_cont_brk_unwind", &r_loop.spirv);

    // 4. Overlapping if/else BRA + conditional EXIT + conditional KIL + sched-boundary target.
    let overlap_stream = build_stream(
        fs_hdr,
        &[
            enc_ldc_b32(1, 0, 0),                // 0x08
            enc_isetp_imm(0, 1, 1, 2, false, 0), // 0x10
            enc_bra_rel(16, 0, false),           // 0x18 -> 0x30
            enc_bra_rel(24, 1, false),           // 0x28 -> 0x48 (overlapping!)
            enc_kil(0, false),                   // 0x30 (conditional KIL inline)
            with_pred(enc_exit(), 1, false),     // 0x38 (conditional EXIT)
            enc_mov32i(0, 0x3F80_0000),          // 0x48
            enc_exit(),                          // 0x50
        ],
    );
    let r_ov = translate_maxwell_to_spirv(&overlap_stream, &cfg).unwrap();
    assert_spirv_val_ok("w13_c2_overlap_bra_cond_exit_kil", &r_ov.spirv);
}

#[test]
fn spirv_val_validates_w13_int_alu_compare_and_pred_ops() {
    let cfg = TranslateConfig::default();
    let fs_hdr = MaxwellHeader::synthetic_fragment(&[], 0x0000_000F, false);
    let insns = [
        enc_mov32i(1, 10),
        enc_mov32i(2, 20),
        enc_mov32i(3, 30),
        enc_isetp_imm(0, 1, 1, 2, false, 10),
        enc_isetp_imm(2, 7, 2, 1, true, 25),
        // Exact amberlith intmath ISET_cbuf word + ISET_reg (.BF) + ISET_imm
        0x4b54_0388_0007_ff01u64,
        (0x5B50u64 << 48)
            | (1u64 << 49)
            | (1u64 << 48)
            | (1u64 << 45)
            | (1u64 << 44)
            | (1u64 << 42)
            | PRED_PT
            | (2u64 << 20)
            | (1u64 << 8)
            | 4,
        (0x3650u64 << 48)
            | (6u64 << 49)
            | (2u64 << 45)
            | (7u64 << 39)
            | (5u64 << 20)
            | PRED_PT
            | (1u64 << 8)
            | 4,
        // ICMP reg, rc, cr, imm
        (0x5B40u64 << 48)
            | (4u64 << 49)
            | (1u64 << 48)
            | (3u64 << 39)
            | (2u64 << 20)
            | PRED_PT
            | (1u64 << 8)
            | 5,
        (0x5340u64 << 48) | (5u64 << 49) | (3u64 << 39) | (1u64 << 20) | PRED_PT | (1u64 << 8) | 5,
        (0x4B40u64 << 48) | (2u64 << 49) | (3u64 << 39) | (2u64 << 20) | PRED_PT | (1u64 << 8) | 5,
        (0x3640u64 << 48) | (3u64 << 49) | (3u64 << 39) | (99u64 << 20) | PRED_PT | (1u64 << 8) | 5,
        // ISCADD reg (neg_a), cbuf (neg_b), imm (po), 32i
        (0x5C18u64 << 48) | (1u64 << 49) | (3u64 << 39) | (2u64 << 20) | PRED_PT | (1u64 << 8) | 6,
        (0x4C18u64 << 48) | (1u64 << 48) | (2u64 << 39) | (1u64 << 20) | PRED_PT | (6u64 << 8) | 6,
        (0x3818u64 << 48)
            | (1u64 << 49)
            | (1u64 << 48)
            | (4u64 << 39)
            | (7u64 << 20)
            | PRED_PT
            | (6u64 << 8)
            | 6,
        (0x1400u64 << 48) | (5u64 << 53) | (0x1234_5678u64 << 20) | PRED_PT | (6u64 << 8) | 6,
        // IADD32I (normal, neg_a, po)
        (0x1C00u64 << 48) | (0x0000_0042u64 << 20) | PRED_PT | (6u64 << 8) | 7,
        (0x1C00u64 << 48) | (1u64 << 56) | (0x0000_0010u64 << 20) | PRED_PT | (7u64 << 8) | 7,
        (0x1C00u64 << 48) | (3u64 << 55) | (0x0000_0020u64 << 20) | PRED_PT | (7u64 << 8) | 7,
        // LOP32I (AND+inv_a, OR+inv_b, XOR, PASS_B)
        (0x0400u64 << 48) | (1u64 << 55) | (0x00FF_00FFu64 << 20) | PRED_PT | (7u64 << 8) | 8,
        (0x0400u64 << 48)
            | (1u64 << 56)
            | (1u64 << 53)
            | (0x0F0F_0F0Fu64 << 20)
            | PRED_PT
            | (8u64 << 8)
            | 8,
        (0x0400u64 << 48) | (2u64 << 53) | (0xAAAA_5555u64 << 20) | PRED_PT | (8u64 << 8) | 8,
        (0x0400u64 << 48) | (3u64 << 53) | (0x1122_3344u64 << 20) | PRED_PT | (8u64 << 8) | 8,
        // PSETP + PSET (bf=0 & bf=1)
        (0x5090u64 << 48)
            | (2u64 << 45)
            | (1u64 << 42)
            | (2u64 << 39)
            | (1u64 << 29)
            | (1u64 << 24)
            | PRED_PT
            | (1u64 << 15)
            | (3u64 << 3)
            | 4,
        (0x5088u64 << 48) | (1u64 << 45) | (4u64 << 39) | (3u64 << 29) | PRED_PT | 9,
        (0x5088u64 << 48) | (1u64 << 44) | (7u64 << 39) | (3u64 << 29) | PRED_PT,
        // LEA_lo reg, cbuf (neg), imm
        (0x5BD0u64 << 48) | (7u64 << 48) | (2u64 << 39) | (8u64 << 20) | PRED_PT | (9u64 << 8) | 1,
        (0x4BD0u64 << 48)
            | (7u64 << 48)
            | (1u64 << 45)
            | (4u64 << 39)
            | (3u64 << 20)
            | PRED_PT
            | (1u64 << 8)
            | 2,
        (0x36D0u64 << 48) | (7u64 << 48) | (3u64 << 39) | (16u64 << 20) | PRED_PT | (2u64 << 8) | 3,
        enc_exit(),
    ];
    let res = translate_maxwell_to_spirv(&build_stream(fs_hdr, &insns), &cfg).unwrap();
    assert_spirv_val_ok("w13_c5_int_alu_compare_pred_ops", &res.spirv);
}

#[test]
fn spirv_val_validates_w13_c6a_flo_popc_prmt_p2r_r2p() {
    let cfg = TranslateConfig::default();
    let fs_hdr = MaxwellHeader::synthetic_fragment(&[], 0x0000_000F, false);
    let insns = [
        enc_mov32i(1, 0x1234_5678),
        enc_mov32i(2, 0x9ABC_DEF0),
        enc_mov32i(3, 0x9832),
        // FLO reg (unsigned), cbuf (signed + tilde + shift), imm
        (0x5C30u64 << 48) | (1u64 << 20) | PRED_PT | 4,
        (0x4C30u64 << 48) | (1u64 << 48) | (1u64 << 41) | (1u64 << 40) | (1u64 << 20) | PRED_PT | 5,
        (0x3830u64 << 48) | (0x400u64 << 20) | PRED_PT | 6,
        // POPC reg, cbuf (tilde), imm
        (0x5C08u64 << 48) | (1u64 << 20) | PRED_PT | 7,
        (0x4C08u64 << 48) | (1u64 << 40) | (2u64 << 20) | PRED_PT | 8,
        (0x3808u64 << 48) | (0x5555u64 << 20) | PRED_PT | 9,
        // PRMT reg, rc, cr, imm
        (0x5BC0u64 << 48) | (2u64 << 39) | (3u64 << 20) | PRED_PT | (1u64 << 8) | 0x0A,
        (0x53C0u64 << 48) | (3u64 << 39) | (1u64 << 20) | PRED_PT | (1u64 << 8) | 0x0B,
        (0x4BC0u64 << 48) | (2u64 << 39) | (2u64 << 20) | PRED_PT | (1u64 << 8) | 0x0C,
        (0x36C0u64 << 48) | (2u64 << 39) | (0xF765u64 << 20) | PRED_PT | (1u64 << 8) | 0x0D,
        // R2P reg, cbuf, imm + P2R imm (byte_sel=1)
        (0x5CF0u64 << 48) | (1u64 << 41) | (3u64 << 20) | PRED_PT | (10u64 << 8),
        (0x4CF0u64 << 48) | (2u64 << 41) | (1u64 << 20) | PRED_PT | (11u64 << 8),
        (0x38F0u64 << 48) | (0x7Fu64 << 20) | PRED_PT | (12u64 << 8),
        (0x38E8u64 << 48) | (1u64 << 41) | (0x7Fu64 << 20) | PRED_PT | (13u64 << 8),
        // Consume FLO/POPC outputs so SPIR-V emission of BitCount/FindUMsb/FindSMsb is exercised.
        enc_iadd_reg(0, 4, 5),
        enc_iadd_reg(0, 0, 7),
        enc_exit(),
    ];
    let res = translate_maxwell_to_spirv(&build_stream(fs_hdr, &insns), &cfg).unwrap();
    assert_spirv_val_ok("w13_c6a_flo_popc_prmt_p2r_r2p", &res.spirv);
}

#[test]
fn spirv_val_validates_w13_c6b_fset_fcmp_fp32i_rro_and_ftz_fmz_scale() {
    let cfg = TranslateConfig::default();
    let fs_hdr = MaxwellHeader::synthetic_fragment(&[], 0x0000_000F, false);
    let half_bits = u64::from(0.5f32.to_bits());
    let two_bits = u64::from(2.0f32.to_bits());
    let insns = [
        enc_mov32i(1, 1.5f32.to_bits()),
        enc_mov32i(2, (-0.25f32).to_bits()),
        enc_mov32i(3, 3.0f32.to_bits()),
        // FSET reg (FTZ + BF + mods), cbuf, imm
        (0x5800u64 << 48)
            | (1u64 << 55)
            | (1u64 << 54)
            | (1u64 << 53)
            | (1u64 << 52)
            | (1u64 << 48)
            | (1u64 << 45)
            | (1u64 << 44)
            | (1u64 << 43)
            | (7u64 << 39)
            | (2u64 << 20)
            | PRED_PT
            | (1u64 << 8)
            | 4,
        (0x4800u64 << 48) | (2u64 << 48) | (7u64 << 39) | (1u64 << 20) | PRED_PT | (1u64 << 8) | 5,
        (0x3000u64 << 48)
            | (6u64 << 48)
            | (7u64 << 39)
            | (0x3F800u64 << 20)
            | PRED_PT
            | (1u64 << 8)
            | 6,
        // FCMP reg (FTZ), rc, cr, imm
        (0x5BA0u64 << 48)
            | (4u64 << 48)
            | (1u64 << 47)
            | (3u64 << 39)
            | (2u64 << 20)
            | PRED_PT
            | (1u64 << 8)
            | 7,
        (0x53A0u64 << 48) | (2u64 << 48) | (3u64 << 39) | (1u64 << 20) | PRED_PT | (1u64 << 8) | 7,
        (0x4BA0u64 << 48) | (5u64 << 48) | (3u64 << 39) | (2u64 << 20) | PRED_PT | (1u64 << 8) | 7,
        (0x36A0u64 << 48)
            | (1u64 << 48)
            | (3u64 << 39)
            | (0x3F800u64 << 20)
            | PRED_PT
            | (1u64 << 8)
            | 7,
        // FADD32I (FTZ + mods), FMUL32I (FMZ), FFMA32I (FMZ + neg_a/neg_c)
        (0x0800u64 << 48)
            | (1u64 << 57)
            | (1u64 << 56)
            | (1u64 << 55)
            | (1u64 << 54)
            | (1u64 << 53)
            | (half_bits << 20)
            | PRED_PT
            | (1u64 << 8),
        (0x1E00u64 << 48) | (2u64 << 53) | (two_bits << 20) | PRED_PT | 1,
        (0x0C00u64 << 48)
            | (1u64 << 57)
            | (1u64 << 56)
            | (2u64 << 53)
            | (half_bits << 20)
            | PRED_PT
            | (1u64 << 8)
            | 2,
        // RRO reg (abs+neg) & cbuf
        (0x5C90u64 << 48) | (1u64 << 49) | (1u64 << 45) | (2u64 << 20) | PRED_PT | 3,
        (0x4C90u64 << 48) | (1u64 << 20) | PRED_PT | 3,
        // FADD.FTZ, FMUL.FTZ.scale, FMUL.FMZ, FFMA.FMZ
        (0x5C58u64 << 48) | (1u64 << 44) | (2u64 << 20) | PRED_PT | (1u64 << 8),
        (0x5C68u64 << 48) | (1u64 << 44) | (6u64 << 41) | (2u64 << 20) | PRED_PT | (1u64 << 8) | 1,
        (0x5C68u64 << 48) | (2u64 << 44) | (2u64 << 20) | PRED_PT | (1u64 << 8) | 2,
        (0x5980u64 << 48) | (2u64 << 53) | (3u64 << 39) | (2u64 << 20) | PRED_PT | (1u64 << 8) | 3,
        enc_exit(),
    ];
    let res = translate_maxwell_to_spirv(&build_stream(fs_hdr, &insns), &cfg).unwrap();
    assert_spirv_val_ok("w13_c6b_fset_fcmp_fp32i_rro_ftz_fmz_scale", &res.spirv);
}

#[test]
fn spirv_val_validates_w13_c8_imul_imul32i_imad_and_pret_ret() {
    let cfg = TranslateConfig::default();
    let fs_hdr = MaxwellHeader::synthetic_fragment(&[], 0x0000_000F, false);
    // 1. Straight-line IMUL (lo, UMulHi, SMulHi, S32.U32, U32.S32), IMUL32I (exact amberlith words),
    // and IMAD (reg, cr, rc, imm).
    let alu_insns = [
        enc_mov32i(1, 0x8000_0003),
        enc_mov32i(2, 0x0000_0007),
        enc_mov32i(3, 0x0000_0005),
        // IMUL reg lo, hi U32.U32, cbuf hi S32.S32, imm hi S32.U32, reg hi U32.S32
        (0x5C38u64 << 48) | (2u64 << 20) | PRED_PT | (1u64 << 8) | 4,
        (0x5C38u64 << 48) | (1u64 << 39) | (2u64 << 20) | PRED_PT | (1u64 << 8) | 5,
        (0x4C38u64 << 48) | (3u64 << 40) | (1u64 << 39) | (1u64 << 20) | PRED_PT | (1u64 << 8) | 6,
        (0x3838u64 << 48) | (1u64 << 40) | (1u64 << 39) | (13u64 << 20) | PRED_PT | (1u64 << 8) | 7,
        (0x5C38u64 << 48) | (1u64 << 41) | (1u64 << 39) | (2u64 << 20) | PRED_PT | (1u64 << 8) | 8,
        // Exact amberlith IMUL32I words
        0x1f20_c6f4_5450_0001u64 | PRED_PT,
        0x1f25_5555_5567_0003u64,
        // IMAD reg, cr (hi S32.S32 + neg_ab), rc (hi U32.U32 + neg_c), imm (hi S32.U32 + neg_ab + neg_c)
        (0x5A00u64 << 48) | (3u64 << 39) | (2u64 << 20) | PRED_PT | (1u64 << 8) | 9,
        (0x4A00u64 << 48)
            | (1u64 << 54)
            | (1u64 << 53)
            | (1u64 << 52)
            | (1u64 << 48)
            | (3u64 << 39)
            | (1u64 << 20)
            | PRED_PT
            | (1u64 << 8)
            | 0x0A,
        (0x5200u64 << 48)
            | (1u64 << 54)
            | (1u64 << 51)
            | (3u64 << 39)
            | (2u64 << 20)
            | PRED_PT
            | (1u64 << 8)
            | 0x0B,
        (0x3400u64 << 48)
            | (1u64 << 54)
            | (1u64 << 52)
            | (1u64 << 51)
            | (1u64 << 48)
            | (3u64 << 39)
            | (21u64 << 20)
            | PRED_PT
            | (1u64 << 8)
            | 0x0C,
        // Consume results into R0 so OpUMulExtended/OpSMulExtended are live in SPIR-V.
        enc_iadd_reg(0, 4, 5),
        enc_iadd_reg(0, 0, 6),
        enc_iadd_reg(0, 0, 7),
        enc_iadd_reg(0, 0, 8),
        enc_iadd_reg(0, 0, 9),
        enc_iadd_reg(0, 0, 0x0A),
        enc_iadd_reg(0, 0, 0x0B),
        enc_iadd_reg(0, 0, 0x0C),
        enc_exit(),
    ];
    let r_alu = translate_maxwell_to_spirv(&build_stream(fs_hdr, &alu_insns), &cfg).unwrap();
    assert_spirv_val_ok("w13_c8_imul_imul32i_imad", &r_alu.spirv);

    // 2. PRET (unpredicated, bits [19:16]==0) + BRA subroutine + RET -> EXIT.
    let pret_insn = |rel_bytes: i32| -> u64 {
        let off24 = u64::from(rel_bytes.cast_unsigned() & 0x00FF_FFFF);
        (0xE270u64 << 48) | (off24 << 20)
    };
    let ret_insn = (0xE320u64 << 48) | PRED_PT | 0x0F;
    let pret_insns = [
        pret_insn(8),               // 0x08 -> 0x18
        enc_bra_rel(16, 7, false),  // 0x10 -> 0x28
        enc_exit(),                 // 0x18 (return target)
        enc_mov32i(0, 0x3F80_0000), // 0x28 (subroutine body)
        ret_insn,                   // 0x30 (returns to 0x18)
    ];
    let r_pret = translate_maxwell_to_spirv(&build_stream(fs_hdr, &pret_insns), &cfg).unwrap();
    assert_spirv_val_ok("w13_c8_pret_ret_subroutine", &r_pret.spirv);

    // 3. Predicated BRA and predicated BRK at slot 2 falling off end of fragment shader both validate with spirv-val.
    let nop = (0x50B0u64 << 48) | PRED_PT;
    let bra_falloff_stream = build_stream(
        fs_hdr,
        &[
            enc_mov32i(0, 0x3F80_0000), // 0x08
            nop,                        // 0x10
            enc_bra_rel(-24, 0, false), // 0x18 -> 0x08 (last word; false path falls off end)
        ],
    );
    let r_bra_falloff = translate_maxwell_to_spirv(&bra_falloff_stream, &cfg).unwrap();
    assert_spirv_val_ok("w13_delta_pred_bra_falloff", &r_bra_falloff.spirv);

    let pbk_8 = (0xE2A0u64 << 48) | (8u64 << 20);
    let brk_p0 = (0xE340u64 << 48) | 0x0F;
    let break_falloff_stream = build_stream(
        fs_hdr,
        &[
            pbk_8,                     // 0x08 -> 0x18
            enc_bra_rel(32, 7, false), // 0x10 -> 0x38
            enc_exit(),                // 0x18 (PBK target)
            nop,                       // 0x28
            nop,                       // 0x30
            brk_p0,                    // 0x38 (last word; !P0 falls off end)
        ],
    );
    let r_break_falloff = translate_maxwell_to_spirv(&break_falloff_stream, &cfg).unwrap();
    assert_spirv_val_ok("w13_delta_pred_brk_falloff", &r_break_falloff.spirv);

    // 4. Predicated EXIT falling off end + FMUL.FTZ.D2 + BFE.BREV (unsigned & signed) validate with spirv-val.
    let cond_exit_stream = build_stream(
        fs_hdr,
        &[
            pbk_8,                    // 0x08 (forces general CFG)
            nop,                      // 0x10
            (0xE300u64 << 48) | 0x0F, // 0x18 (@P0 EXIT at final slot; !P0 falls off end)
        ],
    );
    let r_cond_exit = translate_maxwell_to_spirv(&cond_exit_stream, &cfg).unwrap();
    assert_spirv_val_ok("w14_c1_pred_exit_falloff", &r_cond_exit.spirv);

    let r_d2 = translate_maxwell_to_spirv(&fixture_fmul_ftz_d2(), &cfg).unwrap();
    assert_spirv_val_ok("w14_c1_fmul_ftz_d2", &r_d2.spirv);

    let r_brev = translate_maxwell_to_spirv(&fixture_bfe_brev_unsigned_and_signed(), &cfg).unwrap();
    assert_spirv_val_ok("w14_c1_bfe_brev", &r_brev.spirv);
}

#[test]
fn spirv_val_validates_w14_c2_tlds_txd_and_txq() {
    let cfg = TranslateConfig::default();
    let fs_hdr = MaxwellHeader::synthetic_fragment(&[], 0x0000_000F, false);
    // 1. TLDS (enc 2 RG_LUT + real amberlith enc 5 RGBA_LUT) + TXD 2D -> no ImageQuery capability!
    let tlds_txd = [
        enc_mov32i(0, 0),
        enc_mov32i(1, 0),
        enc_mov32i(4, 0.5f32.to_bits()),
        enc_mov32i(5, 0.5f32.to_bits()),
        enc_mov32i(6, 0.01f32.to_bits()),
        enc_mov32i(7, 0.0f32.to_bits()),
        enc_mov32i(8, 0.0f32.to_bits()),
        enc_mov32i(9, 0.01f32.to_bits()),
        // TLDS enc 2 RG_LUT
        (0xD200u64 << 48)
            | (1u64 << 59)
            | (2u64 << 53)
            | (4u64 << 50)
            | (6u64 << 36)
            | (255u64 << 28)
            | (1u64 << 20)
            | PRED_PT
            | 0x0A,
        // Real amberlith TLDS enc 5 RGBA_LUT words
        0xda50_1a40_2017_0000u64,
        0xda50_0040_0087_0802u64,
        // TXD 2D
        (0xDE00u64 << 48)
            | (7u64 << 51)
            | (5u64 << 36)
            | (0xFu64 << 31)
            | (2u64 << 28)
            | (6u64 << 20)
            | PRED_PT
            | (4u64 << 8),
        enc_exit(),
    ];
    let r_tlds_txd = translate_maxwell_to_spirv(&build_stream(fs_hdr, &tlds_txd), &cfg).unwrap();
    assert_spirv_val_ok("w14_c2_tlds_and_txd", &r_tlds_txd.spirv);
    assert_eq!(r_tlds_txd.resources.textures_2d.len(), 4);

    // 2. TXQ Dimension mode (width, height, depth, levels) emits ImageQuery capability & passes spirv-val!
    let txq_insns = [
        enc_mov32i(4, 0), // lod = 0
        (0xDF48u64 << 48) | (7u64 << 36) | (0xFu64 << 31) | (1u64 << 22) | PRED_PT | (4u64 << 8),
        enc_exit(),
    ];
    let r_txq = translate_maxwell_to_spirv(&build_stream(fs_hdr, &txq_insns), &cfg).unwrap();
    assert_spirv_val_ok("w14_c2_txq_dimension", &r_txq.spirv);
    assert_eq!(r_txq.resources.textures_2d.len(), 1);
    assert_eq!(r_txq.resources.textures_2d[0].cbuf_byte_offset, 28);
}

#[test]
fn spirv_val_validates_w15_c1_i2f_i2i_and_f2f_conversions() {
    let cfg = TranslateConfig::default();
    let fs_hdr = MaxwellHeader::synthetic_fragment(&[], 0x0000_000F, false);
    let insns = [
        enc_mov32i(1, 0x8000_0005),
        enc_mov32i(2, 0x0000_0001), // f32 subnormal
        // I2F S8 sel=3 + abs, S16 sel=2 + abs, U32 RP, S32 RM, S32 RP, U32 RZ
        (0x5CB8u64 << 48)
            | (1u64 << 49)
            | (3u64 << 41)
            | (1u64 << 20)
            | PRED_PT
            | (1u64 << 13)
            | (2u64 << 8)
            | 3,
        (0x5CB8u64 << 48)
            | (1u64 << 49)
            | (2u64 << 41)
            | (1u64 << 20)
            | PRED_PT
            | (1u64 << 13)
            | (1u64 << 10)
            | (2u64 << 8)
            | 4,
        (0x5CB8u64 << 48) | (2u64 << 39) | (1u64 << 20) | PRED_PT | (2u64 << 10) | (2u64 << 8) | 5,
        (0x5CB8u64 << 48)
            | (1u64 << 39)
            | (1u64 << 20)
            | PRED_PT
            | (1u64 << 13)
            | (2u64 << 10)
            | (2u64 << 8)
            | 6,
        (0x5CB8u64 << 48)
            | (2u64 << 39)
            | (1u64 << 20)
            | PRED_PT
            | (1u64 << 13)
            | (2u64 << 10)
            | (2u64 << 8)
            | 7,
        (0x5CB8u64 << 48) | (3u64 << 39) | (1u64 << 20) | PRED_PT | (2u64 << 10) | (2u64 << 8) | 8,
        // I2I U8->U16, S16->U8 SAT, S32->S8 SAT, U32->S16 SAT
        (0x5CE0u64 << 48) | (2u64 << 41) | (1u64 << 20) | PRED_PT | (1u64 << 8) | 9,
        (0x5CE0u64 << 48)
            | (1u64 << 50)
            | (2u64 << 41)
            | (1u64 << 20)
            | PRED_PT
            | (1u64 << 13)
            | (1u64 << 10)
            | 0x0A,
        (0x5CE0u64 << 48)
            | (1u64 << 50)
            | (1u64 << 20)
            | PRED_PT
            | (1u64 << 13)
            | (1u64 << 12)
            | (2u64 << 10)
            | 0x0B,
        (0x5CE0u64 << 48)
            | (1u64 << 50)
            | (1u64 << 20)
            | PRED_PT
            | (1u64 << 12)
            | (2u64 << 10)
            | (1u64 << 8)
            | 0x0C,
        // F2F.FTZ + ROUND + SAT
        (0x5CA8u64 << 48)
            | (1u64 << 50)
            | (1u64 << 44)
            | (8u64 << 39)
            | (2u64 << 20)
            | PRED_PT
            | (2u64 << 10)
            | (2u64 << 8),
        enc_exit(),
    ];
    let res = translate_maxwell_to_spirv(&build_stream(fs_hdr, &insns), &cfg).unwrap();
    assert_spirv_val_ok("w15_c1_i2f_i2i_f2f_conversions", &res.spirv);
}

#[test]
fn spirv_val_validates_w15_c2_bindless_textures_2d() {
    let cfg = TranslateConfig::default();
    let fs_hdr =
        MaxwellHeader::synthetic_fragment(&[(0, [PixelImap::Perspective; 4])], 0x0000_000F, false);

    let ldc_u32 = |rd: u64, byte_off: u64| -> u64 {
        (0xEF90u64 << 48)
            | (4u64 << 48)
            | ((byte_off & 0xFFFF) << 20)
            | PRED_PT
            | (255u64 << 8)
            | rd
    };
    let insns = [
        // Load UV coords into R4..R5 and bindless handles into R6..R9.
        enc_ipa(4, 32),
        enc_ipa(5, 33),
        ldc_u32(6, 0x20),
        ldc_u32(7, 0x24),
        ldc_u32(8, 0x28),
        ldc_u32(9, 0x2C),
        // TEX_b: handle in R6, coords R4..R5 -> R0..R3.
        (0xDE80u64 << 48)
            | (7u64 << 51)
            | (0xFu64 << 31)
            | (2u64 << 28)
            | (6u64 << 20)
            | PRED_PT
            | (4u64 << 8),
        // TLD_b (has_lod=1): handle in R7, lod in R8 (reusing R8 as u32), coords R4..R5 -> R10..R13.
        (0xDD00u64 << 48)
            | (1u64 << 55)
            | (7u64 << 51)
            | (0xFu64 << 31)
            | (2u64 << 28)
            | (7u64 << 20)
            | PRED_PT
            | (4u64 << 8)
            | 0x0A,
        // TXD_b: handle in R8, coords R9..R10, derivs R0..R3 -> R14..R17.
        (0xDE40u64 << 48)
            | (7u64 << 51)
            | (0xFu64 << 31)
            | (2u64 << 28)
            | PRED_PT
            | (8u64 << 8)
            | 0x0E,
        // TXQ_b: handle in R9, lod in R10, Dimension mode, mask 0b1011 -> R18..R20.
        (0xDF50u64 << 48) | (0b1011u64 << 31) | (1u64 << 22) | PRED_PT | (9u64 << 8) | 0x12,
        enc_exit(),
    ];
    let res = translate_maxwell_to_spirv(&build_stream(fs_hdr, &insns), &cfg).unwrap();
    let offsets: Vec<u32> = res
        .resources
        .textures_2d
        .iter()
        .map(|t| t.cbuf_byte_offset)
        .collect();
    assert_eq!(offsets, vec![0x20, 0x24, 0x28, 0x2C]);
    assert_spirv_val_ok("w15_c2_bindless_textures_2d", &res.spirv);
}

#[test]
fn spirv_val_validates_w16_fmnmx_ftz_and_i2f_directed_neg() {
    let cfg = TranslateConfig::default();
    let fs_hdr = MaxwellHeader::synthetic_fragment(&[], 0x0000_000F, false);
    let insns = [
        enc_mov32i(1, 0x0000_0001), // subnormal f32
        enc_mov32i(2, 0x3F80_0000), // 1.0f
        // FMNMX.FTZ R0, R1, R2, PT
        (0x5C60u64 << 48) | (1u64 << 44) | (7u64 << 39) | (2u64 << 20) | PRED_PT | (1u64 << 8),
        // I2F.F32.S32.RM -R1 -> R3
        (0x5CB8u64 << 48)
            | (1u64 << 45)
            | (1u64 << 39)
            | (1u64 << 20)
            | PRED_PT
            | (1u64 << 13)
            | (2u64 << 10)
            | (2u64 << 8)
            | 3,
        enc_exit(),
    ];
    let res = translate_maxwell_to_spirv(&build_stream(fs_hdr, &insns), &cfg).unwrap();
    assert_spirv_val_ok("w16_fmnmx_ftz_and_i2f_directed_neg", &res.spirv);
}

#[test]
fn spirv_val_validates_w16_c2_f2f_f16_conversions() {
    let cfg = TranslateConfig::default();
    let fs_hdr = MaxwellHeader::synthetic_fragment(&[], 0x0000_000F, false);
    let insns = [
        enc_mov32i(1, 0x3C00_4000), // H0=2.0h, H1=1.0h
        // F2F.F32.F16 R2, R1.H1
        (0x5CA8u64 << 48) | (1u64 << 41) | (1u64 << 20) | PRED_PT | (1u64 << 10) | (2u64 << 8) | 2,
        // F2F.F16.F32 R3, R2
        (0x5CA8u64 << 48) | (2u64 << 20) | PRED_PT | (2u64 << 10) | (1u64 << 8) | 3,
        // F2F.F16.F16.ROUND R0, R3
        (0x5CA8u64 << 48) | (8u64 << 39) | (3u64 << 20) | PRED_PT | (1u64 << 10) | (1u64 << 8),
        enc_exit(),
    ];
    let res = translate_maxwell_to_spirv(&build_stream(fs_hdr, &insns), &cfg).unwrap();
    assert_spirv_val_ok("w16_c2_f2f_f16_conversions", &res.spirv);
}

#[test]
fn spirv_val_validates_w16_c4_dynamic_ldc() {
    let cfg = TranslateConfig::default();
    let fs_hdr = MaxwellHeader::synthetic_fragment(&[], 0x0000_000F, false);
    let insns = [
        enc_mov32i(4, 16),
        // LDC.32 R0, c[0][R4 + 0x10] (exact amberlith pattern at offset 0x00e8)
        (0xEF90u64 << 48) | (4u64 << 48) | (0x10u64 << 20) | PRED_PT | (4u64 << 8),
        // LDC.64 R2, c[1][R4 + 0x00]
        (0xEF90u64 << 48) | (5u64 << 48) | (1u64 << 36) | PRED_PT | (4u64 << 8) | 2,
        enc_exit(),
    ];
    let res = translate_maxwell_to_spirv(&build_stream(fs_hdr, &insns), &cfg).unwrap();
    assert_eq!(res.resources.dynamic_cbuf_mask, 0b11);
    assert_spirv_val_ok("w16_c4_dynamic_ldc", &res.spirv);
}

#[test]
fn spirv_val_validates_w18_point_size_and_point_coord() {
    let vs_hdr = MaxwellHeader::synthetic_vertex(&[], 0xF, &[]);
    // VS writing gl_Position + gl_PointSize (AST 0x6C)
    let ast_pos_x = (0xEFF0u64 << 48) | (0x70u64 << 20) | PRED_PT | (255u64 << 8);
    let ast_ps = (0xEFF0u64 << 48) | (0x6Cu64 << 20) | PRED_PT | (255u64 << 8) | 1;
    let vs_stream = build_stream(
        vs_hdr,
        &[
            enc_mov32i(0, 0.0_f32.to_bits()),
            enc_mov32i(1, 5.0_f32.to_bits()),
            ast_pos_x,
            ast_ps,
            enc_exit(),
        ],
    );
    let res_prog = translate_maxwell_to_spirv(&vs_stream, &TranslateConfig::default()).unwrap();
    assert_spirv_val_ok("w18_vs_program_point_size", &res_prog.spirv);

    let cfg_fixed = TranslateConfig {
        fixed_state_point_size: Some(8.0_f32.to_bits()),
        ..TranslateConfig::default()
    };
    let res_fixed = translate_maxwell_to_spirv(&vs_stream, &cfg_fixed).unwrap();
    assert_ne!(res_prog.cache_key, res_fixed.cache_key);
    assert_spirv_val_ok("w18_vs_fixed_point_size_override", &res_fixed.spirv);

    // FS reading gl_PointCoord.x/y via IPA 0x2E0 (0xB8) and 0x2E4 (0xB9)
    let fs_hdr = MaxwellHeader::synthetic_fragment(&[], 0x0000_000F, false);
    let ipa_s = (0xE000u64 << 48) | (0xB8u64 << 30) | PRED_PT | (255u64 << 8);
    let ipa_t = (0xE000u64 << 48) | (0xB9u64 << 30) | PRED_PT | (255u64 << 8) | 1;
    let fs_stream = build_stream(fs_hdr, &[ipa_s, ipa_t, enc_exit()]);
    let res_fs = translate_maxwell_to_spirv(&fs_stream, &TranslateConfig::default()).unwrap();
    assert_spirv_val_ok("w18_fs_point_coord", &res_fs.spirv);
    // Fragment stage ignores fixed_state_point_size (must NOT emit Output BuiltIn PointSize).
    let res_fs_with_ps = translate_maxwell_to_spirv(&fs_stream, &cfg_fixed).unwrap();
    assert_eq!(res_fs.spirv, res_fs_with_ps.spirv);
    assert_spirv_val_ok("w18_fs_ignores_fixed_point_size", &res_fs_with_ps.spirv);

    // Fragment invert_point_coord_y (POINT_SPRITE.origin == Bottom) emits OpFSub (131) ONLY on PointCoord.y.
    let op_fsub: u16 = 131;
    let count_op = |words: &[u32], opcode: u16| -> usize {
        let mut idx = 5usize;
        let mut hits = 0usize;
        while let Some(&w) = words.get(idx) {
            let count = usize::try_from(w >> 16).unwrap_or(1).max(1);
            let op = u16::try_from(w & 0xFFFF).unwrap_or(0);
            if op == opcode {
                hits = hits.saturating_add(1);
            }
            idx = idx.saturating_add(count);
        }
        hits
    };
    assert_eq!(count_op(&res_fs.spirv, op_fsub), 0);
    let cfg_inv = TranslateConfig {
        invert_point_coord_y: true,
        ..TranslateConfig::default()
    };
    let res_fs_inv = translate_maxwell_to_spirv(&fs_stream, &cfg_inv).unwrap();
    assert_ne!(res_fs.cache_key, res_fs_inv.cache_key);
    assert_eq!(count_op(&res_fs_inv.spirv, op_fsub), 1);
    assert_spirv_val_ok("w18_fs_point_coord_bottom_invert", &res_fs_inv.spirv);

    // PointCoord.x alone must NEVER be inverted even when invert_point_coord_y is true.
    let fs_x_only = build_stream(fs_hdr, &[ipa_s, enc_exit()]);
    let res_fs_x_inv = translate_maxwell_to_spirv(&fs_x_only, &cfg_inv).unwrap();
    assert_eq!(count_op(&res_fs_x_inv.spirv, op_fsub), 0);
    assert_spirv_val_ok("w18_fs_point_coord_x_not_inverted", &res_fs_x_inv.spirv);
}

#[test]
fn spirv_val_validates_fragment_quantize_frag_depth_unorm24_with_pos_locals_and_discard() {
    let cfg_q24 = TranslateConfig {
        quantize_frag_depth_unorm24: true,
        ..TranslateConfig::default()
    };

    // 1) Synthetic IR Fragment shader combining AttrId::Position(0) + AttrId::Position(2),
    //    function-scope local variables, and Inst::Discard (OpKill).
    let mut prog = IrProgram::new(ShaderStage::Fragment);
    let loc_f = prog.new_local(IrType::F32);
    let b0 = prog.new_block();
    let b_kill = prog.new_block();
    let b_keep = prog.new_block();
    let px = prog.emit(
        b0,
        Some(IrType::F32),
        Inst::LoadAttr {
            attr: AttrId::Position(0),
        },
    );
    let pz = prog.emit(
        b0,
        Some(IrType::F32),
        Inst::LoadAttr {
            attr: AttrId::Position(2),
        },
    );
    let _ = prog.emit(
        b0,
        None,
        Inst::StoreLocal {
            local: loc_f,
            value: px,
        },
    );
    let half = prog.emit(b0, Some(IrType::F32), Inst::ConstF32(0.5_f32.to_bits()));
    let do_kill = prog.emit(
        b0,
        Some(IrType::U1),
        Inst::CmpF32 {
            op: CmpOp::Lt,
            ordered: true,
            lhs: pz,
            rhs: half,
        },
    );
    let _ = prog.emit(
        b0,
        None,
        Inst::CondBranch {
            cond: do_kill,
            true_block: b_kill,
            false_block: b_keep,
            merge_block: b_keep,
        },
    );
    let _ = prog.emit(b_kill, None, Inst::Discard);
    let loaded = prog.emit(b_keep, Some(IrType::F32), Inst::LoadLocal(loc_f));
    let _ = prog.emit(
        b_keep,
        None,
        Inst::StoreAttr {
            attr: AttrId::ColorTarget(0, 0),
            value: loaded,
        },
    );
    let _ = prog.emit(b_keep, None, Inst::Return);
    collect_resources(&mut prog, &mut IrPassBudget::new(256)).unwrap();

    let spv_q24 = emit_spirv_with_config(&prog, &DeviceCaps::default(), &cfg_q24).unwrap();
    assert_spirv_val_ok(
        "fs_quantize_frag_depth_unorm24_pos_locals_discard",
        &spv_q24,
    );
    let spv_default =
        emit_spirv_with_config(&prog, &DeviceCaps::default(), &TranslateConfig::default()).unwrap();
    assert_spirv_val_ok("fs_default_pos_locals_discard", &spv_default);
    assert_ne!(spv_q24, spv_default);

    // 2) Full Maxwell SASS -> SPIR-V translation with quantize_frag_depth_unorm24 enabled
    //    (solid color, interpolated+KIL, and comprehensive_fp which reads FragCoord via IPA 28).
    for (label, stream) in [
        ("fs_solid_q24", fixture_fragment_solid_color()),
        ("fs_kil_q24", fixture_fragment_interpolated_kil()),
        ("fs_comprehensive_fp_q24", fixture_comprehensive_fp()),
    ] {
        let res_off = translate_maxwell_to_spirv(&stream, &TranslateConfig::default()).unwrap();
        let res_on = translate_maxwell_to_spirv(&stream, &cfg_q24).unwrap();
        assert_ne!(res_off.cache_key, res_on.cache_key);
        assert_ne!(res_off.spirv, res_on.spirv);
        assert_spirv_val_ok(label, &res_on.spirv);
    }

    // 3) Vertex shader ignores quantize_frag_depth_unorm24 (identical key and SPIR-V).
    let vs_stream = fixture_vertex_passthrough();
    let vs_off = translate_maxwell_to_spirv(&vs_stream, &TranslateConfig::default()).unwrap();
    let vs_on = translate_maxwell_to_spirv(&vs_stream, &cfg_q24).unwrap();
    assert_eq!(vs_off.cache_key, vs_on.cache_key);
    assert_eq!(vs_off.spirv, vs_on.spirv);
}

#[test]
fn spirv_val_validates_w19_alpha_test_all_compare_ops() {
    let fs_hdr = MaxwellHeader::synthetic_fragment(&[], 0x0000_000F, false);
    let fs_stream = build_stream(
        fs_hdr,
        &[
            enc_mov32i(0, 1.0_f32.to_bits()),
            enc_mov32i(1, 0.0_f32.to_bits()),
            enc_mov32i(2, 0.0_f32.to_bits()),
            enc_mov32i(3, 0.5_f32.to_bits()),
            enc_exit(),
        ],
    );
    let base = translate_maxwell_to_spirv(&fs_stream, &TranslateConfig::default()).unwrap();
    for func in [
        viberden_shader::AlphaTestFunc::Never,
        viberden_shader::AlphaTestFunc::Less,
        viberden_shader::AlphaTestFunc::Equal,
        viberden_shader::AlphaTestFunc::LessOrEqual,
        viberden_shader::AlphaTestFunc::Greater,
        viberden_shader::AlphaTestFunc::NotEqual,
        viberden_shader::AlphaTestFunc::GreaterOrEqual,
        viberden_shader::AlphaTestFunc::Always,
    ] {
        let cfg = TranslateConfig {
            alpha_test: Some(viberden_shader::AlphaTestConfig {
                func,
                ref_bits: 0.5_f32.to_bits(),
            }),
            ..TranslateConfig::default()
        };
        let res = translate_maxwell_to_spirv(&fs_stream, &cfg).unwrap();
        assert_spirv_val_ok(&format!("w19_alpha_test_{func:?}"), &res.spirv);
        if func == viberden_shader::AlphaTestFunc::Always {
            assert_eq!(res.spirv, base.spirv);
        } else {
            assert_ne!(res.spirv, base.spirv);
        }
    }
    // D-W19-3: non-Always/Never alpha-test on integer RT0 fails closed explicitly.
    let mut cfg_uint = TranslateConfig {
        alpha_test: Some(viberden_shader::AlphaTestConfig {
            func: viberden_shader::AlphaTestFunc::Greater,
            ref_bits: 0.5_f32.to_bits(),
        }),
        ..TranslateConfig::default()
    };
    cfg_uint.color_output_types[0] = viberden_shader::ColorOutputType::Uint;
    assert_eq!(
        translate_maxwell_to_spirv(&fs_stream, &cfg_uint),
        Err(ShaderError::UnsupportedFeature {
            offset: 0,
            detail: "alpha_test_non_float_rt0",
        })
    );
}

#[test]
fn spirv_val_validates_w20a_lower_left_frag_coord_y() {
    // Fragment shader reading FragCoord.x/y (IPA 0x70, 0x74) -> RT0.xy.
    let fs_hdr = MaxwellHeader::synthetic_fragment(&[], 0xF, false);
    let ipa_x = (0xE040u64 << 48) | (0x70u64 << 28) | PRED_PT | (255u64 << 8);
    let ipa_y = (0xE040u64 << 48) | (0x74u64 << 28) | PRED_PT | (255u64 << 8) | 1;
    let fs_stream = build_stream(
        fs_hdr,
        &[
            ipa_x,
            ipa_y,
            enc_mov32i(2, 0),
            enc_mov32i(3, 1.0_f32.to_bits()),
            enc_exit(),
        ],
    );
    let cfg = TranslateConfig {
        lower_left_frag_coord_height_bits: Some(720.0_f32.to_bits()),
        ..TranslateConfig::default()
    };
    let res = translate_maxwell_to_spirv(&fs_stream, &cfg).unwrap();
    assert_spirv_val_ok("w20a_lower_left_frag_coord_y", &res.spirv);
}

#[test]
fn spirv_val_validates_w19_viewport_swizzle_and_depth_mode() {
    let vs_hdr = MaxwellHeader::synthetic_vertex(&[(0, 0xF)], 0xF, &[]);
    let ald_pos = (0xEFD8u64 << 48) | (3u64 << 47) | (0x80u64 << 20) | PRED_PT | (255u64 << 8);
    let ast_pos = (0xEFF0u64 << 48) | (3u64 << 47) | (0x70u64 << 20) | PRED_PT | (255u64 << 8);
    let vs_stream = build_stream(vs_hdr, &[ald_pos, ast_pos, enc_exit()]);

    let base = translate_maxwell_to_spirv(&vs_stream, &TranslateConfig::default()).unwrap();
    let cfg_negy = TranslateConfig {
        viewport_swizzle: viberden_shader::ViewportSwizzle::from_maxwell_raw(0x6430),
        ..TranslateConfig::default()
    };
    let res_negy = translate_maxwell_to_spirv(&vs_stream, &cfg_negy).unwrap();
    assert_ne!(base.spirv, res_negy.spirv);
    assert_spirv_val_ok("w19_vs_swizzle_negy", &res_negy.spirv);
    // The last vector built is the position written on return: which component of the guest
    // position each lane takes and whether it is negated.
    let position_lanes = |spirv: &[u32]| -> Vec<Option<(u32, bool)>> {
        let mut lanes = std::collections::HashMap::new();
        let mut last = Vec::new();
        let mut idx = 5usize;
        while idx < spirv.len() {
            let wc = (spirv[idx] >> 16) as usize;
            match (spirv[idx] & 0xFFFF, wc) {
                (81, 5) => {
                    lanes.insert(spirv[idx + 2], (spirv[idx + 4], false));
                }
                (127, 4) => {
                    if let Some(&(lane, negated)) = lanes.get(&spirv[idx + 3]) {
                        lanes.insert(spirv[idx + 2], (lane, !negated));
                    }
                }
                (80, 7) => {
                    last = spirv[idx + 3..idx + 7]
                        .iter()
                        .map(|id| lanes.get(id).copied())
                        .collect();
                }
                _ => {}
            }
            idx += wc.max(1);
        }
        last
    };
    // NegativeY: 0x6430 = lanes [0, 3, 4, 6].
    assert_eq!(
        position_lanes(&res_negy.spirv),
        [
            Some((0, false)),
            Some((1, true)),
            Some((2, false)),
            Some((3, false))
        ]
    );

    let cfg_swap_xy = TranslateConfig {
        viewport_swizzle: viberden_shader::ViewportSwizzle::from_maxwell_raw(0x6402),
        convert_depth_mode_minus_one_to_one: true,
        ..TranslateConfig::default()
    };
    let res_swap = translate_maxwell_to_spirv(&vs_stream, &cfg_swap_xy).unwrap();
    assert_ne!(res_negy.spirv, res_swap.spirv);
    assert_spirv_val_ok("w19_vs_swizzle_swap_xy_and_depth_mode", &res_swap.spirv);
    // SwapXY: 0x6402 = lanes [2, 0, 4, 6]. Z is computed from Z and W, so it is no plain lane.
    assert_eq!(
        position_lanes(&res_swap.spirv),
        [Some((1, false)), Some((0, false)), None, Some((3, false))]
    );
}

/// The host clips depth to `[0, w]`, so the stage that feeds the rasterizer converts it, whichever
/// stage that is.
#[test]
fn the_last_stage_before_the_rasterizer_converts_the_depth_range() {
    let position = (0xEFF0u64 << 48) | (3u64 << 47) | (0x70u64 << 20) | PRED_PT | (255u64 << 8);
    let emit = (0xF6E0u64 << 48) | (1u64 << 39) | PRED_PT | (255u64 << 8) | 255;
    let mut cfg = TranslateConfig::default();
    cfg.device_caps.supports_tessellation_shader = true;
    cfg.device_caps.supports_geometry_shader = true;
    let converted = TranslateConfig {
        convert_depth_mode_minus_one_to_one: true,
        ..cfg.clone()
    };
    let geometry = MaxwellHeader::synthetic_geometry(
        viberden_shader::GeometryOutputTopology::TriangleStrip,
        3,
        1,
        0xF,
    );
    for (label, stream, conversions) in [
        (
            "depth_range_tess_eval",
            build_stream(
                MaxwellHeader::synthetic_tess_eval(0xF),
                &[position, enc_exit()],
            ),
            1,
        ),
        (
            "depth_range_geometry",
            build_stream(geometry, &[position, emit, position, emit, enc_exit()]),
            2,
        ),
    ] {
        let as_is = translate_maxwell_to_spirv(&stream, &cfg).unwrap();
        let res = translate_maxwell_to_spirv(&stream, &converted).unwrap();
        assert_spirv_val_ok(label, &res.spirv);
        assert_ne!(as_is.cache_key, res.cache_key, "{label}");
        // `(z + w) * 0.5`, once for each vertex.
        for op in [129, 133] {
            assert_eq!(count_spirv_op(&as_is.spirv, op), 0, "{label}");
            assert_eq!(count_spirv_op(&res.spirv, op), conversions, "{label}");
        }
    }
}

/// A pass-through geometry program with `body`, which copies the position and generic 0.
fn passthrough_geometry(
    body: &[u64],
) -> Result<viberden_shader::TranslateResult, viberden_shader::ShaderError> {
    passthrough_of(viberden_shader::GeometryInputTopology::Triangles, body)
}

fn passthrough_of(
    geometry_input_topology: viberden_shader::GeometryInputTopology,
    body: &[u64],
) -> Result<viberden_shader::TranslateResult, viberden_shader::ShaderError> {
    use viberden_shader::AttributeWords;
    let mut header = MaxwellHeader::synthetic_geometry(
        viberden_shader::GeometryOutputTopology::TriangleStrip,
        1,
        1,
        0,
    );
    header[3] |= 1;
    let written: Vec<AttrId> = (0..4)
        .map(AttrId::Position)
        .chain((0..4).map(|c| AttrId::Generic(0, c)))
        .chain((0..4).map(|c| AttrId::Generic(1, c)))
        .collect();
    let skipped: Vec<AttrId> = (0..4).map(|c| AttrId::Generic(1, c)).collect();
    let mut cfg = TranslateConfig {
        geometry_passthrough: AttributeWords::of(&written).without(AttributeWords::of(&skipped)),
        geometry_input_topology,
        ..TranslateConfig::default()
    };
    cfg.device_caps.supports_geometry_shader = true;
    cfg.device_caps.supports_multi_viewport = true;
    translate_maxwell_to_spirv(&build_stream(header, body), &cfg)
}

/// `OpExecutionMode %main OutputVertices n`.
fn output_vertices(spirv: &[u32]) -> Option<u32> {
    let mut left = spirv.get(5..)?;
    loop {
        match *left {
            [0x0004_0010, _, 26, vertices, ..] => return Some(vertices),
            [word, ..] => left = left.get(((word >> 16) as usize).max(1)..)?,
            [] => return None,
        }
    }
}

#[test]
fn a_pass_through_geometry_program_copies_its_vertices_on_exit() {
    const EMIT_VERTEX: u16 = 218;
    const END_PRIMITIVE: u16 = 219;
    let res = passthrough_geometry(&[enc_exit()]).unwrap();
    assert_spirv_val_ok("passthrough_plain", &res.spirv);
    assert_eq!(count_spirv_op(&res.spirv, EMIT_VERTEX), 3);
    assert_eq!(count_spirv_op(&res.spirv, END_PRIMITIVE), 1);
    // The header says 1 here: it counts what the code itself emits.
    assert_eq!(output_vertices(&res.spirv), Some(3));
    let copied: Vec<AttrId> = (0..4)
        .map(AttrId::Position)
        .chain((0..4).map(|c| AttrId::Generic(0, c)))
        .collect();
    assert_eq!(res.resources.output_attrs, copied);
    assert_eq!(res.resources.input_attrs, copied);

    // The vertices to copy are not the first three of a triangle with its neighbours.
    for other in [
        viberden_shader::GeometryInputTopology::TrianglesAdjacency,
        viberden_shader::GeometryInputTopology::Lines,
    ] {
        assert!(passthrough_of(other, &[enc_exit()]).is_err(), "{other:?}");
    }
}

#[test]
fn a_viewport_mask_says_where_a_pass_through_primitive_goes() {
    const EMIT_VERTEX: u16 = 218;
    let store = |reg: u64| (0xEFF0u64 << 48) | (0x3A0 << 20) | PRED_PT | (255 << 8) | reg;
    let on_p0 = |word: u64| word & !(7 << 16);

    // Every program stores 0 or 1: one copy, only while the mask is not 0, and no other viewport.
    for (label, body) in [
        (
            "passthrough_mask_one",
            vec![enc_mov32i(1, 1), store(1), enc_exit()],
        ),
        (
            "passthrough_mask_guarded",
            vec![on_p0(enc_mov32i(1, 1)), on_p0(store(1)), enc_exit()],
        ),
    ] {
        let res = passthrough_geometry(&body).unwrap();
        assert_spirv_val_ok(label, &res.spirv);
        assert_eq!(count_spirv_op(&res.spirv, EMIT_VERTEX), 3, "{label}");
        assert_eq!(output_vertices(&res.spirv), Some(3), "{label}");
        assert!(res.resources.emits_vertices, "{label}");
        assert!(!res.resources.output_attrs.contains(&AttrId::ViewportIndex));
    }

    // Both exits copy, each under the mask it leaves with.
    let res = passthrough_geometry(&[
        enc_mov32i(1, 1),
        store(1),
        on_p0(enc_exit()),
        store(255),
        enc_exit(),
    ])
    .unwrap();
    assert_spirv_val_ok("passthrough_two_exits", &res.spirv);
    assert_eq!(count_spirv_op(&res.spirv, EMIT_VERTEX), 6);
    assert_eq!(output_vertices(&res.spirv), Some(3));

    // No viewport at all: nothing comes out, and the next stage still finds the outputs declared.
    let res = passthrough_geometry(&[store(255), enc_exit()]).unwrap();
    assert_spirv_val_ok("passthrough_mask_zero", &res.spirv);
    assert_eq!(count_spirv_op(&res.spirv, EMIT_VERTEX), 0);
    assert!(!res.resources.emits_vertices);
    assert!(res.resources.output_attrs.contains(&AttrId::Generic(0, 3)));

    // A path that stores nothing leaves the primitive in the first viewport, whatever the others
    // store: under a predicate, around a branch, and before an exit.
    let skip = enc_bra_rel(8, 0, false);
    for (label, body, vertices) in [
        ("none", vec![on_p0(store(255)), enc_exit()], 3),
        ("second", vec![on_p0(store(1)), enc_exit()], 6),
        ("branch", vec![skip, store(255), enc_exit()], 3),
        (
            "early_exit",
            vec![on_p0(enc_exit()), store(255), enc_exit()],
            6,
        ),
        (
            "loop",
            vec![
                // Over the store, which has a control word before it.
                enc_bra_rel(24, 0, false),
                enc_mov32i(1, 0b10),
                store(1),
                enc_bra_rel(-40, 1, false),
                enc_exit(),
            ],
            6,
        ),
    ] {
        let body = [vec![enc_mov32i(1, 0b10)], body].concat();
        let res = passthrough_geometry(&body).unwrap();
        assert_spirv_val_ok(&format!("passthrough_unless_{label}"), &res.spirv);
        assert_eq!(count_spirv_op(&res.spirv, EMIT_VERTEX), vertices, "{label}");
        assert!(res.resources.emits_vertices, "{label}");
    }

    // Two viewports: the primitive goes to both.
    let res = passthrough_geometry(&[enc_mov32i(1, 0b101), store(1), enc_exit()]).unwrap();
    assert_spirv_val_ok("passthrough_two_viewports", &res.spirv);
    assert_eq!(count_spirv_op(&res.spirv, EMIT_VERTEX), 6);
    assert_eq!(output_vertices(&res.spirv), Some(6));
    assert!(res.resources.output_attrs.contains(&AttrId::ViewportIndex));

    // A mask that is only known when the program runs is refused, not guessed.
    let load = (0xEFD8u64 << 48) | (0x80 << 20) | PRED_PT | (255 << 8) | (255 << 39) | 1;
    assert!(matches!(
        passthrough_geometry(&[load, store(1), enc_exit()]),
        Err(viberden_shader::ShaderError::UnsupportedFeature { detail, .. })
            if detail.contains("viewport mask")
    ));
}

#[test]
fn spirv_val_validates_w19_fragment_omap_depth_and_sample_mask() {
    let cfg = TranslateConfig::default();
    let body = [
        enc_mov32i(0, 1.0_f32.to_bits()),
        enc_mov32i(1, 0.0_f32.to_bits()),
        enc_mov32i(2, 0.0_f32.to_bits()),
        enc_mov32i(3, 1.0_f32.to_bits()),
        enc_mov32i(4, 0x0000_0001),
        enc_mov32i(5, 0.25_f32.to_bits()),
        enc_exit(),
    ];
    for (label, rt0_mask, bits) in [
        ("w19_omap_sample_mask_only", 0xF_u32, 0x01u32),
        ("w19_omap_depth_only", 0xF_u32, 0x02u32),
        ("w19_omap_depth_and_sample_mask", 0xF_u32, 0x03u32),
        ("w19_omap_depth_and_mask_no_color", 0x0_u32, 0x03u32),
    ] {
        let mut fs_hdr = MaxwellHeader::synthetic_fragment(&[], rt0_mask, false);
        fs_hdr[76..80].copy_from_slice(&bits.to_le_bytes());
        let stream = build_stream(fs_hdr, &body);
        let res = translate_maxwell_to_spirv(&stream, &cfg).unwrap();
        assert_spirv_val_ok(label, &res.spirv);
        assert_eq!(
            res.resources.output_attrs.contains(&AttrId::SampleMask),
            (bits & 1) != 0
        );
        assert_eq!(
            res.resources.output_attrs.contains(&AttrId::FragDepth),
            (bits & 2) != 0
        );
    }
}

fn count_spirv_op(spirv: &[u32], opcode: u16) -> usize {
    let mut idx = 5usize;
    let mut count = 0usize;
    while let Some(&word) = spirv.get(idx) {
        let wc = (word >> 16) as usize;
        if (word & 0xFFFF) as u16 == opcode {
            count = count.saturating_add(1);
        }
        idx = idx.saturating_add(wc.max(1));
    }
    count
}

#[test]
fn spirv_val_validates_w19_alpha_test_nan_guard_and_never_without_rt0() {
    let op_kill: u16 = 252;
    let op_bitcast: u16 = 124;
    let op_bitwise_and: u16 = 199;
    let op_ugreater_than: u16 = 172;
    let op_select: u16 = 169;
    let op_logical_not: u16 = 168;
    let op_logical_and: u16 = 167;
    let op_ford_not_equal: u16 = 182;

    // 1) Finite ref emits IEEE-754 bitwise NaN guard around OpFOrd* and passes spirv-val.
    let fs_color_stream = build_stream(
        MaxwellHeader::synthetic_fragment(&[], 0xF, false),
        &[
            enc_mov32i(0, 1.0_f32.to_bits()),
            enc_mov32i(1, 0.0_f32.to_bits()),
            enc_mov32i(2, 0.0_f32.to_bits()),
            enc_mov32i(3, f32::NAN.to_bits()),
            enc_exit(),
        ],
    );
    let cfg_ne = TranslateConfig {
        alpha_test: Some(viberden_shader::AlphaTestConfig {
            func: viberden_shader::AlphaTestFunc::NotEqual,
            ref_bits: 0.5_f32.to_bits(),
        }),
        ..TranslateConfig::default()
    };
    let res_ne = translate_maxwell_to_spirv(&fs_color_stream, &cfg_ne).unwrap();
    assert_spirv_val_ok("w19_alpha_test_nan_alpha_bit_guard", &res_ne.spirv);
    assert!(count_spirv_op(&res_ne.spirv, op_bitcast) >= 1);
    assert!(count_spirv_op(&res_ne.spirv, op_bitwise_and) >= 1);
    assert!(count_spirv_op(&res_ne.spirv, op_ugreater_than) >= 1);
    assert!(count_spirv_op(&res_ne.spirv, op_select) >= 1);
    assert!(count_spirv_op(&res_ne.spirv, op_logical_not) >= 1);
    assert!(count_spirv_op(&res_ne.spirv, op_logical_and) >= 1);
    assert_eq!(count_spirv_op(&res_ne.spirv, op_ford_not_equal), 1);

    // 2) NaN ref statically emits unconditional OpKill and NEVER emits OpFOrd*.
    let cfg_nan_ref = TranslateConfig {
        alpha_test: Some(viberden_shader::AlphaTestConfig {
            func: viberden_shader::AlphaTestFunc::NotEqual,
            ref_bits: f32::NAN.to_bits(),
        }),
        ..TranslateConfig::default()
    };
    let res_nan_ref = translate_maxwell_to_spirv(&fs_color_stream, &cfg_nan_ref).unwrap();
    assert_spirv_val_ok(
        "w19_alpha_test_nan_ref_unconditional_kill",
        &res_nan_ref.spirv,
    );
    assert_eq!(count_spirv_op(&res_nan_ref.spirv, op_kill), 1);
    assert_eq!(count_spirv_op(&res_nan_ref.spirv, op_ford_not_equal), 0);

    // 3) Depth-only FS (rt0_mask = 0, omap_depth = 1) with AlphaTestFunc::Never emits OpKill.
    let mut fs_depth_hdr = MaxwellHeader::synthetic_fragment(&[], 0x0, false);
    fs_depth_hdr[76..80].copy_from_slice(&0x02u32.to_le_bytes());
    let fs_depth_stream = build_stream(
        fs_depth_hdr,
        &[enc_mov32i(0, 0.25_f32.to_bits()), enc_exit()],
    );
    let cfg_never = TranslateConfig {
        alpha_test: Some(viberden_shader::AlphaTestConfig {
            func: viberden_shader::AlphaTestFunc::Never,
            ref_bits: 0.5_f32.to_bits(),
        }),
        ..TranslateConfig::default()
    };
    let res_never = translate_maxwell_to_spirv(&fs_depth_stream, &cfg_never).unwrap();
    assert_spirv_val_ok("w19_alpha_test_never_depth_only_no_rt0", &res_never.spirv);
    assert_eq!(count_spirv_op(&res_never.spirv, op_kill), 1);
}

#[test]
fn spirv_val_validates_d14_1_omap_depth_with_quantize_frag_depth_unorm24() {
    let op_decorate: u16 = 71;
    let op_ext_inst: u16 = 12;
    let dec_built_in: u32 = 11;
    let dec_no_contraction: u32 = 42;
    let builtin_frag_coord: u32 = 15;
    let builtin_frag_depth: u32 = 22;
    let glsl_round_even: u32 = 2;

    let mut fs_hdr = MaxwellHeader::synthetic_fragment(&[], 0xF, false);
    fs_hdr[76..80].copy_from_slice(&0x02u32.to_le_bytes()); // omap_depth = 1
    let stream = build_stream(
        fs_hdr,
        &[
            enc_mov32i(0, 1.0_f32.to_bits()),
            enc_mov32i(1, 0.0_f32.to_bits()),
            enc_mov32i(2, 0.0_f32.to_bits()),
            enc_mov32i(3, 1.0_f32.to_bits()),
            enc_mov32i(4, 0.3_f32.to_bits()),
            enc_exit(),
        ],
    );
    let cfg_q24 = TranslateConfig {
        quantize_frag_depth_unorm24: true,
        ..TranslateConfig::default()
    };
    let res_off = translate_maxwell_to_spirv(&stream, &TranslateConfig::default()).unwrap();
    let res_on = translate_maxwell_to_spirv(&stream, &cfg_q24).unwrap();
    assert_ne!(res_off.spirv, res_on.spirv);
    assert_spirv_val_ok("d14_1_omap_depth_quantize_unorm24", &res_on.spirv);

    // Must NOT declare BuiltIn FragCoord (prologue omitted when IR writes FragDepth),
    // MUST declare BuiltIn FragDepth, 4 NoContraction decorations, and RoundEven.
    let mut frag_coord_decs = 0usize;
    let mut frag_depth_decs = 0usize;
    let mut no_contraction_decs = 0usize;
    let mut round_even_ops = 0usize;
    let mut idx = 5usize;
    while idx < res_on.spirv.len() {
        let wc = (res_on.spirv[idx] >> 16) as usize;
        let op = (res_on.spirv[idx] & 0xFFFF) as u16;
        if op == op_decorate && wc >= 3 {
            let dec = res_on.spirv[idx + 2];
            if dec == dec_built_in && wc >= 4 {
                if res_on.spirv[idx + 3] == builtin_frag_coord {
                    frag_coord_decs += 1;
                } else if res_on.spirv[idx + 3] == builtin_frag_depth {
                    frag_depth_decs += 1;
                }
            } else if dec == dec_no_contraction {
                no_contraction_decs += 1;
            }
        } else if op == op_ext_inst && wc >= 5 && res_on.spirv[idx + 4] == glsl_round_even {
            round_even_ops += 1;
        }
        idx += wc.max(1);
    }
    assert_eq!(frag_coord_decs, 0, "FragCoord prologue must be omitted");
    assert_eq!(frag_depth_decs, 1);
    assert_eq!(no_contraction_decs, 4);
    assert_eq!(round_even_ops, 1);
}

#[test]
fn spirv_val_validates_w22b_amberlith_stencil_red_and_global_mem_atomics() {
    let fs_hdr = MaxwellHeader::synthetic_fragment(&[], 0xF, false);
    // LDC.64 R0, c[0x0][0x10]: op=0xEF90, sz=5 (U64 -> bits [50:48]), bank=0, off=0x10, src=RZ(255), dst=R0.
    let ldc64_r0_c0_10 =
        (0xEF90u64 << 48) | (5u64 << 48) | PRED_PT | (0x10u64 << 20) | (255u64 << 8);
    // Exact amberlith stencil opcodes:
    //   0xebf9000000070002 = @PT RED.E.ADD.U32 [R0], R2
    //   0xebf9000040070002 = @PT RED.E.ADD.U32 [R0 + 0x4], R2
    let red_0 = 0xEBF9_0000_0007_0002u64;
    let red_4 = 0xEBF9_0000_4007_0002u64;
    let stream_red = build_stream(
        fs_hdr,
        &[
            ldc64_r0_c0_10,
            enc_mov32i(2, 1),
            red_0,
            red_4,
            enc_mov32i(0, 1.0_f32.to_bits()),
            enc_mov32i(1, 0.0_f32.to_bits()),
            enc_mov32i(2, 0.0_f32.to_bits()),
            enc_mov32i(3, 1.0_f32.to_bits()),
            enc_exit(),
        ],
    );
    let cfg = TranslateConfig::default();
    let res = translate_maxwell_to_spirv(&stream_red, &cfg).unwrap();
    assert_spirv_val_ok("w22b_amberlith_stencil_red", &res.spirv);
    assert!(res.resources.uses_ssbo_writes);
    assert_eq!(res.resources.ssbos.len(), 1);
    assert_eq!(res.resources.ssbos[0].cbuf_binding, 0);
    assert_eq!(res.resources.ssbos[0].cbuf_byte_offset, 0x10);
    assert!(!res.resources.ssbos[0].size_follows);
    assert!(res.resources.ssbos[0].writable);
    assert_eq!(
        res.resources.ssbos[0].binding,
        viberden_shader::ssbo_descriptor_binding(ShaderStage::Fragment, 0)
    );

    // Predicated RED + LDG (B32 + sub-32-bit U8/U16) + STG + ATOM (all U32/S32 ops) + ATOM.CAS.
    let ldg_r3_r0_8 = (0xEED0u64 << 48) | (4u64 << 48) | (1u64 << 45) | PRED_PT | (8u64 << 20) | 3;
    let ldg_u8_r6 = (0xEED0u64 << 48) | (1u64 << 45) | PRED_PT | (1u64 << 20) | 6;
    let ldg_u16_r7 = (0xEED0u64 << 48) | (2u64 << 48) | (1u64 << 45) | PRED_PT | (2u64 << 20) | 7;
    let stg_r0_12_r3 =
        (0xEED8u64 << 48) | (4u64 << 48) | (1u64 << 45) | PRED_PT | (12u64 << 20) | 3;
    let atom_op = |op_code: u64, size_code: u64, off: u64, dst: u64, val: u64| {
        (0xED00u64 << 48)
            | (1u64 << 48) // .E
            | (op_code << 52)
            | (size_code << 49)
            | PRED_PT
            | (off << 28)
            | (val << 20)
            | dst
    };
    let atom_cas = (0xEEF0u64 << 48)
        | (1u64 << 48) // .E, U32
        | PRED_PT
        | (16u64 << 28)
        | (4u64 << 20)
        | 5;
    // Predicated RED under @P0 (P0 = R3 != 0)
    let isetp_ne_p0 =
        (0x5B60u64 << 48) | (5u64 << 49) | PRED_PT | (255u64 << 20) | (3u64 << 8) | (7u64 << 3);
    let pred_red = red_0 & !(0xFu64 << 16); // pred = P0 (0), not PT (7)
    let stream_all = build_stream(
        fs_hdr,
        &[
            ldc64_r0_c0_10,
            ldg_r3_r0_8,
            ldg_u8_r6,
            ldg_u16_r7,
            stg_r0_12_r3,
            enc_mov32i(4, 7),
            atom_op(0, 0, 0, 5, 4), // ADD U32
            atom_op(1, 0, 4, 5, 4), // MIN U32
            atom_op(1, 1, 4, 5, 4), // MIN S32
            atom_op(2, 0, 4, 5, 4), // MAX U32
            atom_op(2, 1, 4, 5, 4), // MAX S32
            atom_op(5, 0, 4, 5, 4), // AND U32
            atom_op(6, 0, 4, 5, 4), // OR U32
            atom_op(7, 0, 4, 5, 4), // XOR U32
            atom_op(8, 0, 4, 5, 4), // EXCH U32
            atom_cas,
            isetp_ne_p0,
            pred_red,
            enc_mov32i(0, 1.0_f32.to_bits()),
            enc_mov32i(1, 0.0_f32.to_bits()),
            enc_mov32i(2, 0.0_f32.to_bits()),
            enc_mov32i(3, 1.0_f32.to_bits()),
            enc_exit(),
        ],
    );
    let mut cfg_align256 = TranslateConfig::default();
    cfg_align256.device_caps.min_storage_buffer_offset_align = 256;
    let res_all = translate_maxwell_to_spirv(&stream_all, &cfg_align256).unwrap();
    assert_spirv_val_ok("w22b_ldg_stg_atom_cas_pred_red", &res_all.spirv);

    // RED.E.ADD.F32: fails closed without supports_buffer_f32_atomic_add, validates when enabled.
    let red_f32 = (0xEBF8u64 << 48) | (1u64 << 48) | (3u64 << 20) | PRED_PT | 2;
    let stream_f32 = build_stream(
        fs_hdr,
        &[
            ldc64_r0_c0_10,
            enc_mov32i(2, 1.0_f32.to_bits()),
            red_f32,
            enc_mov32i(0, 1.0_f32.to_bits()),
            enc_mov32i(1, 0.0_f32.to_bits()),
            enc_mov32i(2, 0.0_f32.to_bits()),
            enc_mov32i(3, 1.0_f32.to_bits()),
            enc_exit(),
        ],
    );
    assert!(matches!(
        translate_maxwell_to_spirv(&stream_f32, &TranslateConfig::default()),
        Err(ShaderError::UnsupportedFeature { .. })
    ));
    let mut cfg_f32 = TranslateConfig::default();
    cfg_f32.device_caps.supports_buffer_f32_atomic_add = true;
    let f32_out = translate_maxwell_to_spirv(&stream_f32, &cfg_f32).unwrap();
    assert_spirv_val_ok("w22b_red_add_f32_ext", &f32_out.spirv);
}

#[test]
fn spirv_val_validates_w22b_local_shared_memory_and_barriers() {
    // 1. Local memory LDL/STL > 1 KiB (offset 1600 B -> word 400 -> 401+ words) in Fragment stage.
    let fs_hdr = MaxwellHeader::synthetic_fragment(&[], 0xF, false);
    let stl_r2_off1600 =
        (0xEF50u64 << 48) | (4u64 << 48) | PRED_PT | (1600u64 << 20) | (255u64 << 8) | 2;
    let ldl_r0_off1600 =
        (0xEF40u64 << 48) | (4u64 << 48) | PRED_PT | (1600u64 << 20) | (255u64 << 8);
    let stream_local = build_stream(
        fs_hdr,
        &[
            enc_mov32i(2, 1.0_f32.to_bits()),
            stl_r2_off1600,
            ldl_r0_off1600,
            enc_mov32i(1, 0.0_f32.to_bits()),
            enc_mov32i(2, 0.0_f32.to_bits()),
            enc_mov32i(3, 1.0_f32.to_bits()),
            enc_exit(),
        ],
    );
    let cfg = TranslateConfig::default();
    let res_local = translate_maxwell_to_spirv(&stream_local, &cfg).unwrap();
    assert_spirv_val_ok("w22b_ldl_stl_fragment_gt_1k", &res_local.spirv);
    assert!(res_local.resources.local_mem_words >= 401);

    // 2. Shared memory LDS/STS > 1 KiB + predicated ATOMS (verifies OpPhi exit-label patching) + BAR + MEMBAR.
    let shared_st =
        (0xEF58u64 << 48) | (4u64 << 48) | PRED_PT | (1600u64 << 20) | (255u64 << 8) | 2;
    let shared_ld =
        (0xEF48u64 << 48) | (4u64 << 48) | PRED_PT | (1600u64 << 20) | (255u64 << 8) | 3;
    let isetp_ne_p0 =
        (0x5B60u64 << 48) | (5u64 << 49) | PRED_PT | (255u64 << 20) | (3u64 << 8) | (7u64 << 3);
    // @P0 ATOMS.ADD.U32 R4, [RZ+0x4], R2
    let atoms_add_p0 = (0xEC00u64 << 48) | (1u64 << 30) | (2u64 << 20) | (255u64 << 8) | 4;
    let bar_sync_0 = (0xF0A8u64 << 48) | (0x80u64 << 32) | (1u64 << 43) | (1u64 << 44) | PRED_PT;
    let membar_cta = (0xEF98u64 << 48) | PRED_PT;
    let membar_gl = (0xEF98u64 << 48) | PRED_PT | (1u64 << 8);
    let comp_words = [
        enc_mov32i(2, 42),
        shared_st,
        bar_sync_0,
        membar_cta,
        shared_ld,
        isetp_ne_p0,
        atoms_add_p0,
        bar_sync_0 & !PRED_PT, // @P0
        membar_gl,
        enc_exit(),
    ];
    let mut comp_bytes = Vec::new();
    for chunk in comp_words.chunks(3) {
        comp_bytes.extend_from_slice(&0u64.to_le_bytes());
        for &w in chunk {
            comp_bytes.extend_from_slice(&w.to_le_bytes());
        }
        for _ in chunk.len()..3 {
            comp_bytes.extend_from_slice(&enc_nop().to_le_bytes());
        }
    }
    let comp_hdr = MaxwellHeader::parse(&MaxwellHeader::synthetic_vertex(&[], 0, &[])).unwrap();
    let comp_hdr = MaxwellHeader {
        stage: ShaderStage::Compute,
        ..comp_hdr
    };
    let res_comp = viberden_shader::translate_maxwell_parts(&comp_hdr, &comp_bytes, &cfg).unwrap();
    assert_spirv_val_ok(
        "w22b_compute_shared_gt_1k_atoms_bar_membar",
        &res_comp.spirv,
    );
    assert!(res_comp.resources.shared_mem_words >= 401);
    // Two of BAR, two of MEMBAR.
    assert_eq!(count_spirv_op(&res_comp.spirv, 224), 2);
    assert_eq!(count_spirv_op(&res_comp.spirv, 225), 2);
}

#[test]
fn spirv_val_validates_w22b_mandated_early_z_and_fails_closed_with_frag_depth() {
    let fs_hdr = MaxwellHeader::synthetic_fragment(&[], 0xF, false);
    let stream = build_stream(
        fs_hdr,
        &[
            enc_mov32i(0, 1.0_f32.to_bits()),
            enc_mov32i(1, 0.0_f32.to_bits()),
            enc_mov32i(2, 0.0_f32.to_bits()),
            enc_mov32i(3, 1.0_f32.to_bits()),
            enc_exit(),
        ],
    );
    let cfg_off = TranslateConfig::default();
    let cfg_on = TranslateConfig {
        mandated_early_z: true,
        ..TranslateConfig::default()
    };
    let r_off = translate_maxwell_to_spirv(&stream, &cfg_off).unwrap();
    let r_on = translate_maxwell_to_spirv(&stream, &cfg_on).unwrap();
    assert_ne!(r_off.cache_key, r_on.cache_key);
    assert_ne!(r_off.spirv, r_on.spirv);
    assert_spirv_val_ok("w22b_mandated_early_z", &r_on.spirv);

    // Must fail closed when combined with quantize_frag_depth_unorm24 (DepthReplacing).
    let cfg_conflict = TranslateConfig {
        mandated_early_z: true,
        quantize_frag_depth_unorm24: true,
        ..TranslateConfig::default()
    };
    assert!(matches!(
        translate_maxwell_to_spirv(&stream, &cfg_conflict),
        Err(ShaderError::UnsupportedFeature { .. })
    ));

    // Must also fail closed when shader explicitly writes FragDepth (omap_depth = 1).
    let mut fs_depth_hdr = MaxwellHeader::synthetic_fragment(&[], 0xF, false);
    fs_depth_hdr[76..80].copy_from_slice(&0x02u32.to_le_bytes());
    let stream_depth = build_stream(
        fs_depth_hdr,
        &[
            enc_mov32i(0, 1.0_f32.to_bits()),
            enc_mov32i(1, 0.0_f32.to_bits()),
            enc_mov32i(2, 0.0_f32.to_bits()),
            enc_mov32i(3, 1.0_f32.to_bits()),
            enc_mov32i(4, 0.5_f32.to_bits()),
            enc_exit(),
        ],
    );
    assert!(matches!(
        translate_maxwell_to_spirv(&stream_depth, &cfg_on),
        Err(ShaderError::UnsupportedFeature { .. })
    ));
}

#[test]
fn spirv_val_validates_w22b_ssbo_ldg64_stg64_subword_and_predicated_atom() {
    let fs_hdr = MaxwellHeader::synthetic_fragment(&[], 0xF, false);
    // LDG.E.sz dest, [addr + imm24] (0xEED0 | bit 45 = .E; sz: 0=U8, 2=U16, 4=B32, 5=B64)
    let enc_ldg = |dest: u64, addr: u64, sz: u64, imm24: i32| -> u64 {
        (0xEED0u64 << 48)
            | (sz << 48)
            | (1u64 << 45)
            | ((u64::from(imm24.cast_unsigned()) & 0xFF_FFFF) << 20)
            | PRED_PT
            | (addr << 8)
            | dest
    };
    let enc_stg64 = |src: u64, addr: u64, imm24: i32| -> u64 {
        (0xEED8u64 << 48)
            | (5u64 << 48)
            | (1u64 << 45)
            | ((u64::from(imm24.cast_unsigned()) & 0xFF_FFFF) << 20)
            | PRED_PT
            | (addr << 8)
            | src
    };
    // @P0 ATOM.E.ADD.U32 R10, [R6], R12 (bit 48 = .E)
    let atom_pred_p0: u64 = (0xED00u64 << 48) | (1u64 << 48) | (12u64 << 20) | (6u64 << 8) | 0xAu64;
    // ISETP.NE.AND P0, PT, R12, RZ, PT
    let isetp_ne: u64 =
        (0x5B60u64 << 48) | (5u64 << 49) | PRED_PT | (255u64 << 20) | (12u64 << 8) | (7u64 << 3);
    let stream = build_stream(
        fs_hdr,
        &[
            enc_ldc_b32(6, 0, 0),
            enc_ldc_b32(7, 0, 4),
            enc_mov32i(12, 1),
            enc_ldg(0, 6, 0, 3),  // LDG.E.U8 R0, [R6 + 3]
            enc_ldg(1, 6, 2, 2),  // LDG.E.U16 R1, [R6 + 2]
            enc_ldg(2, 6, 4, -4), // LDG.E.32 R2, [R6 - 4]
            enc_ldg(8, 6, 5, 0),  // LDG.E.64 R8, [R6 + 0]
            enc_stg64(8, 6, 0),   // STG.E.64 [R6 + 0], R8
            isetp_ne,
            atom_pred_p0,
            enc_mov32i(3, 1.0_f32.to_bits()),
            enc_exit(),
        ],
    );
    let res = translate_maxwell_to_spirv(&stream, &TranslateConfig::default()).unwrap();
    assert_eq!(res.resources.ssbos.len(), 1);
    assert_eq!(res.resources.ssbos[0].min_byte_range, 8);
    assert_spirv_val_ok("w22b_ssbo_ldg64_stg64_subword_pred_atom", &res.spirv);
}

/// `RZ` stands for every register of a tuple: `STG.128 [R6], RZ` clears 16 bytes, `LDG.64 RZ`
/// only touches memory. Any other tuple starts at a multiple of its size.
#[test]
fn a_multi_word_global_access_takes_the_zero_register() {
    let fs_hdr = MaxwellHeader::synthetic_fragment(&[], 0xF, false);
    let access = |op: u64, size: u64, reg: u64| -> u64 {
        (op << 48) | (size << 48) | (1u64 << 45) | PRED_PT | (6u64 << 8) | reg
    };
    let (ldg, stg, b64, b128) = (0xEED0u64, 0xEED8u64, 5u64, 6u64);
    let translate = |word: u64| {
        let stream = build_stream(
            fs_hdr,
            &[
                enc_ldc_b32(6, 0, 0),
                enc_ldc_b32(7, 0, 4),
                word,
                enc_mov32i(3, 1.0_f32.to_bits()),
                enc_exit(),
            ],
        );
        translate_maxwell_to_spirv(&stream, &TranslateConfig::default())
    };
    for (name, op, size) in [
        ("ldg64_rz", ldg, b64),
        ("ldg128_rz", ldg, b128),
        ("stg64_rz", stg, b64),
        ("stg128_rz", stg, b128),
    ] {
        let res = translate(access(op, size, 255)).unwrap();
        assert_spirv_val_ok(name, &res.spirv);
        assert_eq!(res.resources.ssbos[0].writable, op == stg, "{name}");
        assert!(translate(access(op, size, 9)).is_err(), "{name} from R9");
    }
}

/// A material table keeps texture indices the shader reads at run time: such a handle indexes the
/// bindless heap. A handle that is one constant buffer word is still bound by its location, also when
/// another block loads it.
#[test]
fn a_texture_handle_computed_at_run_time_reads_through_the_bindless_heap() {
    let mut heap = TranslateConfig::default();
    heap.device_caps.supports_bindless_texture_heap = true;
    let fs_hdr = MaxwellHeader::synthetic_fragment(&[], 0xF, false);
    // TEX.B R0, [R2], handle R4, 2D, RGBA
    let tex_b = (0xDE80u64 << 48)
        | (7u64 << 51)
        | (0xFu64 << 31)
        | (2u64 << 28)
        | (4u64 << 20)
        | PRED_PT
        | (2u64 << 8);
    let lop32i_and = |imm: u64| (0x0400u64 << 48) | (imm << 20) | PRED_PT | (4u64 << 8) | 4;
    let bra = |rel: u64| (0xE240u64 << 48) | (rel << 20) | PRED_PT | 0x0F;

    let table = build_stream(
        fs_hdr,
        &[
            enc_ldc_b32(4, 2, 0x20),
            lop32i_and(0x7FFF),
            tex_b,
            enc_exit(),
        ],
    );
    let res = translate_maxwell_to_spirv(&table, &heap).unwrap();
    assert_eq!(res.resources.textures_2d, []);
    assert_eq!(
        res.resources.bindless_heap_bindings,
        1 << viberden_shader::TexTarget::Color2D.heap_binding().unwrap()
    );
    assert_spirv_val_ok("run_time_handle_heap", &res.spirv);
    assert!(translate_maxwell_to_spirv(&table, &TranslateConfig::default()).is_err());

    // 0x08 LDC, 0x10 BRA 0x28, 0x18 (not reached), 0x28 TEX.B
    let known = build_stream(
        fs_hdr,
        &[
            enc_ldc_b32(4, 2, 0x20),
            bra(0x10),
            enc_exit(),
            tex_b,
            enc_exit(),
        ],
    );
    let res = translate_maxwell_to_spirv(&known, &heap).unwrap();
    assert_eq!(res.resources.bindless_heap_bindings, 0);
    assert_eq!(res.resources.textures_2d.len(), 1);
    assert_eq!(res.resources.textures_2d[0].cbuf_binding, Some(2));
    assert_eq!(res.resources.textures_2d[0].cbuf_byte_offset, 0x20);
}

/// An access and the pointer it uses can run under one predicate. The registers keep what they held
/// before when it is false, but then the access does not run either, so the pointer is known.
#[test]
fn a_pointer_loaded_under_the_predicate_of_the_access_is_resolved() {
    let fs_hdr = MaxwellHeader::synthetic_fragment(&[], 0xF, false);
    let isetp_ne: u64 =
        (0x5B60u64 << 48) | (5u64 << 49) | PRED_PT | (255u64 << 20) | (12u64 << 8) | (7u64 << 3);
    let p0 = |word| with_pred(word, 0, false);
    let not_p0 = |word| with_pred(word, 0, true);
    let c0 = |byte: u64| (byte / 4) << 20;
    // LDG.E.32 R0, [R6]; STG.E.32 [R6], R12
    let ldg = (0xEED4u64 << 48) | (1u64 << 45) | PRED_PT | (6u64 << 8);
    let stg = (0xEEDCu64 << 48) | (1u64 << 45) | PRED_PT | (6u64 << 8) | 0xC;
    let mov = |dest: u64, byte| (0x4C98u64 << 48) | (15u64 << 39) | c0(byte) | PRED_PT | dest;
    // ISCADD.CC R6, R12, c0[byte], 2; IADD.X R7, RZ, c0[byte + 4]
    let iscadd_cc = |byte| {
        (0x4C18u64 << 48) | (1u64 << 47) | (2u64 << 39) | c0(byte) | PRED_PT | (12u64 << 8) | 6
    };
    let iadd_x =
        |byte: u64| (0x4C10u64 << 48) | (1u64 << 43) | c0(byte + 4) | PRED_PT | (255u64 << 8) | 7;
    let translate = |body: &[u64]| {
        let mut words = vec![enc_mov32i(12, 1), isetp_ne];
        words.extend_from_slice(body);
        words.push(enc_exit());
        translate_maxwell_to_spirv(&build_stream(fs_hdr, &words), &TranslateConfig::default())
    };
    let whole = translate(&[p0(mov(6, 0x110)), p0(mov(7, 0x114)), p0(ldg)]).unwrap();
    assert_eq!(whole.resources.ssbos.len(), 1);
    assert_eq!(whole.resources.ssbos[0].cbuf_byte_offset, 0x110);
    assert!(whole.resources.ssbos[0].size_follows);
    assert_spirv_val_ok("predicated_pointer_whole", &whole.spirv);

    let indexed = translate(&[p0(iscadd_cc(0x310)), p0(iadd_x(0x310)), p0(stg)]).unwrap();
    assert_eq!(indexed.resources.ssbos.len(), 1);
    assert_eq!(indexed.resources.ssbos[0].cbuf_byte_offset, 0x310);
    assert_spirv_val_ok("predicated_pointer_indexed", &indexed.spirv);

    // With the opposite predicate, or none, the pointer the access reads is not the one loaded.
    for access in [not_p0(ldg), ldg] {
        assert!(translate(&[p0(mov(6, 0x110)), p0(mov(7, 0x114)), access]).is_err());
    }
}

#[test]
fn spirv_val_validates_w22a_lop3_dest_pred_and_iadd_cc_x() {
    let fs_hdr = MaxwellHeader::synthetic_fragment(&[], 0xF, false);
    // LOP3.LUT P0, R2, R0, R1, RZ, 0xEA, NZ (pred_op=3, dest_pred=P0)
    let lop3_nz = (0x5BE0u64 << 48)
        | (255u64 << 39)
        | (3u64 << 36)
        | (0xEAu64 << 28)
        | (1u64 << 20)
        | PRED_PT
        | 2;
    // IADD.CC R0, R0, R1 -> IADD.X R1, R2, RZ -> IADD32I.CC -> IADD32I.X
    let iadd_cc = (0x5C10u64 << 48) | (1u64 << 47) | PRED_PT | (1u64 << 20);
    let iadd_x = (0x5C10u64 << 48) | (1u64 << 43) | PRED_PT | (255u64 << 20) | (2u64 << 8) | 1;
    let iadd32i_cc = (0x1C00u64 << 48) | (1u64 << 52) | (0xFFFF_FFFFu64 << 20) | PRED_PT | 2;
    let iadd32i_x = (0x1C00u64 << 48) | (1u64 << 53) | (1u64 << 20) | PRED_PT | (2u64 << 8) | 3;
    let stream = build_stream(
        fs_hdr,
        &[
            enc_mov32i(0, 0xFFFF_FFF0),
            enc_mov32i(1, 0x20),
            lop3_nz,
            iadd_cc,
            iadd_x,
            iadd32i_cc,
            iadd32i_x,
            enc_exit(),
        ],
    );
    let res = translate_maxwell_to_spirv(&stream, &TranslateConfig::default()).unwrap();
    assert_spirv_val_ok("w22a_lop3_dest_pred_and_iadd_cc_x", &res.spirv);
}

#[test]
fn spirv_val_validates_w22a_lea_hi_and_fswzadd() {
    let fs_hdr = MaxwellHeader::synthetic_fragment(&[], 0xF, false);
    // LEA.HI R0, R1, R2, R3, 0 (scale=0) and scale=4 with neg=1, plus LEA.HI cbuf
    let lea_hi_s0 =
        (0x5BD8u64 << 48) | (7u64 << 48) | (3u64 << 39) | (2u64 << 20) | PRED_PT | (1u64 << 8);
    let lea_hi_s4_neg = (0x5BD8u64 << 48)
        | (7u64 << 48)
        | (3u64 << 39)
        | (1u64 << 37)
        | (4u64 << 28)
        | (2u64 << 20)
        | PRED_PT
        | (1u64 << 8)
        | 1;
    let lea_hi_cbuf = (0x1800u64 << 48)
        | (2u64 << 51)
        | (7u64 << 48)
        | (3u64 << 39)
        | (4u64 << 20)
        | PRED_PT
        | (1u64 << 8)
        | 2;
    // FSWZADD.FTZ R3, R0, R1, [0xE4]
    let fswz = (0x50F8u64 << 48) | (1u64 << 44) | (0xE4u64 << 28) | (1u64 << 20) | PRED_PT | 3;
    let stream = build_stream(
        fs_hdr,
        &[
            enc_mov32i(1, 0x8000_0000),
            enc_mov32i(2, 0x10),
            enc_mov32i(3, 0x0000_0005),
            lea_hi_s0,
            lea_hi_s4_neg,
            lea_hi_cbuf,
            fswz,
            enc_exit(),
        ],
    );
    let res = translate_maxwell_to_spirv(&stream, &TranslateConfig::default()).unwrap();
    assert_spirv_val_ok("w22a_lea_hi_and_fswzadd", &res.spirv);
}

#[test]
fn spirv_val_validates_w22a_fp16_vector_ops() {
    let fs_hdr = MaxwellHeader::synthetic_fragment(&[], 0xF, false);
    // HADD2.FTZ.SAT reg (MRG_H0), HMUL2.FMZ reg, HFMA2.FMZ 32I, HSET2.BF reg, HSETP2.H_AND reg.
    let hadd2 =
        (0x5D10u64 << 48) | (2u64 << 49) | (1u64 << 39) | (1u64 << 32) | (1u64 << 20) | PRED_PT;
    let hmul2 = (0x5D08u64 << 48) | (2u64 << 39) | (1u64 << 20) | PRED_PT | 1;
    let hfma2_32i =
        (0x2800u64 << 48) | (2u64 << 55) | (0x3C00_3C00u64 << 20) | PRED_PT | (1u64 << 8) | 2;
    let hset2 =
        (0x5D18u64 << 48) | (1u64 << 49) | (7u64 << 39) | (4u64 << 35) | (1u64 << 20) | PRED_PT | 3;
    let pred_set2 = (0x5D20u64 << 48)
        | (1u64 << 49)
        | (7u64 << 39)
        | (1u64 << 35)
        | (1u64 << 20)
        | PRED_PT
        | (1u64 << 6)
        | 1;
    let stream = build_stream(
        fs_hdr,
        &[
            enc_mov32i(0, 0x3C00_4000),
            enc_mov32i(1, 0x3800_3C00),
            enc_mov32i(2, 0x4200_3C00),
            hadd2,
            hmul2,
            hfma2_32i,
            hset2,
            pred_set2,
            enc_exit(),
        ],
    );
    let res = translate_maxwell_to_spirv(&stream, &TranslateConfig::default()).unwrap();
    assert_spirv_val_ok("w22a_fp16_vector_ops", &res.spirv);
}

fn f16_to_f32_bits(h: u16) -> u32 {
    let sign = u32::from(h & 0x8000) << 16;
    let exp = u32::from((h >> 10) & 0x1F);
    let mut frac = u32::from(h & 0x03FF);
    if exp == 0 {
        if frac == 0 {
            return sign;
        }
        let mut e = 113u32;
        while (frac & 0x0400) == 0 {
            frac <<= 1;
            e = e.saturating_sub(1);
        }
        return sign | (e << 23) | ((frac & 0x03FF) << 13);
    }
    if exp == 31 {
        return if frac == 0 {
            sign | 0x7F80_0000
        } else {
            sign | 0x7FC0_0000 | (frac << 13)
        };
    }
    sign | (exp.saturating_add(112) << 23) | (frac << 13)
}

#[derive(Clone, Copy)]
enum SpvEvalVal {
    Scalar(u32),
    Bool(bool),
    Vec2(u32, u32),
    Vec4([u32; 4]),
}

impl SpvEvalVal {
    fn as_u32(self) -> Result<u32, String> {
        match self {
            Self::Scalar(v) => Ok(v),
            _ => Err("expected scalar u32".into()),
        }
    }

    fn as_f32(self) -> Result<f32, String> {
        Ok(f32::from_bits(self.as_u32()?))
    }

    fn as_bool(self) -> Result<bool, String> {
        match self {
            Self::Bool(b) => Ok(b),
            _ => Err("expected bool".into()),
        }
    }
}

type EvalMap = std::collections::BTreeMap<u32, SpvEvalVal>;

fn ev_arg(args: &[u32], idx: usize) -> Result<u32, String> {
    args.get(idx)
        .copied()
        .ok_or_else(|| format!("missing arg {idx}"))
}

fn ev_val(vals: &EvalMap, args: &[u32], idx: usize) -> Result<SpvEvalVal, String> {
    let id = ev_arg(args, idx)?;
    vals.get(&id)
        .copied()
        .ok_or_else(|| format!("missing SSA id {id}"))
}

fn eval_spv_ext_inst(args: &[u32], vals: &EvalMap) -> Result<SpvEvalVal, String> {
    match ev_arg(args, 3)? {
        4 => Ok(SpvEvalVal::Scalar(
            ev_val(vals, args, 4)?.as_f32()?.abs().to_bits(),
        )),
        38 => Ok(SpvEvalVal::Scalar(
            ev_val(vals, args, 4)?
                .as_u32()?
                .min(ev_val(vals, args, 5)?.as_u32()?),
        )),
        41 => Ok(SpvEvalVal::Scalar(
            ev_val(vals, args, 4)?
                .as_u32()?
                .max(ev_val(vals, args, 5)?.as_u32()?),
        )),
        50 => {
            let a = ev_val(vals, args, 4)?.as_f32()?;
            let b = ev_val(vals, args, 5)?.as_f32()?;
            let c = ev_val(vals, args, 6)?.as_f32()?;
            Ok(SpvEvalVal::Scalar(a.mul_add(b, c).to_bits()))
        }
        62 => {
            let packed = ev_val(vals, args, 4)?.as_u32()?;
            let lo = u16::try_from(packed & 0xFFFF).unwrap_or(0);
            let hi = u16::try_from(packed >> 16).unwrap_or(0);
            Ok(SpvEvalVal::Vec2(f16_to_f32_bits(lo), f16_to_f32_bits(hi)))
        }
        other => Err(format!("unsupported GLSL ext inst {other}")),
    }
}

fn eval_spv_alu(
    op: u16,
    args: &[u32],
    vals: &EvalMap,
    shifts_checked: &mut usize,
) -> Result<Option<SpvEvalVal>, String> {
    let val = match op {
        41 => SpvEvalVal::Bool(true),
        42 => SpvEvalVal::Bool(false),
        43 => SpvEvalVal::Scalar(ev_arg(args, 2)?),
        124 => ev_val(vals, args, 2)?,
        12 => eval_spv_ext_inst(args, vals)?,
        80 if args.len() == 6 => SpvEvalVal::Vec4([
            ev_val(vals, args, 2)?.as_u32()?,
            ev_val(vals, args, 3)?.as_u32()?,
            ev_val(vals, args, 4)?.as_u32()?,
            ev_val(vals, args, 5)?.as_u32()?,
        ]),
        81 => {
            let idx = ev_arg(args, 3)?;
            let comp = match ev_val(vals, args, 2)? {
                SpvEvalVal::Vec2(lo, hi) => {
                    if idx == 0 {
                        lo
                    } else {
                        hi
                    }
                }
                SpvEvalVal::Vec4(v) => *v.get(idx as usize).ok_or("oob vec4 extract")?,
                _ => return Err("CompositeExtract on non-vector".into()),
            };
            SpvEvalVal::Scalar(comp)
        }
        127 => SpvEvalVal::Scalar((-ev_val(vals, args, 2)?.as_f32()?).to_bits()),
        128 => SpvEvalVal::Scalar(
            ev_val(vals, args, 2)?
                .as_u32()?
                .wrapping_add(ev_val(vals, args, 3)?.as_u32()?),
        ),
        129 => SpvEvalVal::Scalar(
            (ev_val(vals, args, 2)?.as_f32()? + ev_val(vals, args, 3)?.as_f32()?).to_bits(),
        ),
        130 => SpvEvalVal::Scalar(
            ev_val(vals, args, 2)?
                .as_u32()?
                .wrapping_sub(ev_val(vals, args, 3)?.as_u32()?),
        ),
        133 => SpvEvalVal::Scalar(
            (ev_val(vals, args, 2)?.as_f32()? * ev_val(vals, args, 3)?.as_f32()?).to_bits(),
        ),
        166 => {
            SpvEvalVal::Bool(ev_val(vals, args, 2)?.as_bool()? || ev_val(vals, args, 3)?.as_bool()?)
        }
        167 => {
            SpvEvalVal::Bool(ev_val(vals, args, 2)?.as_bool()? && ev_val(vals, args, 3)?.as_bool()?)
        }
        168 => SpvEvalVal::Bool(!ev_val(vals, args, 2)?.as_bool()?),
        169 => {
            if ev_val(vals, args, 2)?.as_bool()? {
                ev_val(vals, args, 3)?
            } else {
                ev_val(vals, args, 4)?
            }
        }
        170 => {
            SpvEvalVal::Bool(ev_val(vals, args, 2)?.as_u32()? == ev_val(vals, args, 3)?.as_u32()?)
        }
        171 => {
            SpvEvalVal::Bool(ev_val(vals, args, 2)?.as_u32()? != ev_val(vals, args, 3)?.as_u32()?)
        }
        172 => {
            SpvEvalVal::Bool(ev_val(vals, args, 2)?.as_u32()? > ev_val(vals, args, 3)?.as_u32()?)
        }
        174 => {
            SpvEvalVal::Bool(ev_val(vals, args, 2)?.as_u32()? >= ev_val(vals, args, 3)?.as_u32()?)
        }
        176 => {
            SpvEvalVal::Bool(ev_val(vals, args, 2)?.as_u32()? < ev_val(vals, args, 3)?.as_u32()?)
        }
        178 => {
            SpvEvalVal::Bool(ev_val(vals, args, 2)?.as_u32()? <= ev_val(vals, args, 3)?.as_u32()?)
        }
        180 => SpvEvalVal::Bool(
            ev_val(vals, args, 2)?
                .as_f32()?
                .partial_cmp(&ev_val(vals, args, 3)?.as_f32()?)
                == Some(std::cmp::Ordering::Equal),
        ),
        184 => {
            SpvEvalVal::Bool(ev_val(vals, args, 2)?.as_f32()? < ev_val(vals, args, 3)?.as_f32()?)
        }
        186 => {
            SpvEvalVal::Bool(ev_val(vals, args, 2)?.as_f32()? > ev_val(vals, args, 3)?.as_f32()?)
        }
        194 | 196 => {
            let lhs = ev_val(vals, args, 2)?.as_u32()?;
            let sh = ev_val(vals, args, 3)?.as_u32()?;
            if sh >= 32 {
                return Err(format!(
                    "SPIR-V shift UB: shift operand {sh} >= 32 (op={op})"
                ));
            }
            *shifts_checked = shifts_checked.saturating_add(1);
            SpvEvalVal::Scalar(if op == 194 { lhs >> sh } else { lhs << sh })
        }
        197 => {
            SpvEvalVal::Scalar(ev_val(vals, args, 2)?.as_u32()? | ev_val(vals, args, 3)?.as_u32()?)
        }
        199 => {
            SpvEvalVal::Scalar(ev_val(vals, args, 2)?.as_u32()? & ev_val(vals, args, 3)?.as_u32()?)
        }
        _ => return Ok(None),
    };
    Ok(Some(val))
}

/// Deterministically executes a straight-line emitted SPIR-V fragment module and returns
/// `(rt0_x_u32_bits, shift_ops_checked)`. Fails immediately if any shift operand is `>= 32`.
fn eval_spirv_fragment_rt0_u32(words: &[u32]) -> Result<(u32, usize), String> {
    let mut vals = EvalMap::new();
    let mut loc0_ids = Vec::new();
    let mut rt0_var = None;
    let mut rt0_x_ptr = None;
    let mut rt0_out = None;
    let mut shifts_checked = 0usize;
    let mut i = 5usize;
    while let Some(&w) = words.get(i) {
        let wc = (w >> 16) as usize;
        let op = (w & 0xFFFF) as u16;
        let start = i.saturating_add(1);
        let end = i.saturating_add(wc);
        let args = words
            .get(start..end)
            .ok_or("truncated SPIR-V instruction")?;
        i = end;
        match op {
            71 if args.get(1) == Some(&30) && args.get(2) == Some(&0) => {
                loc0_ids.push(ev_arg(args, 0)?);
            }
            59 if args.get(2) == Some(&3)
                && args.get(1).is_some_and(|id| loc0_ids.contains(id)) =>
            {
                rt0_var = Some(ev_arg(args, 1)?);
            }
            65 if rt0_var == args.get(2).copied()
                && args.len() >= 4
                && ev_val(&vals, args, 3)?.as_u32()? == 0 =>
            {
                rt0_x_ptr = Some(ev_arg(args, 1)?);
            }
            62 if rt0_x_ptr == args.first().copied() => {
                rt0_out = Some(ev_val(&vals, args, 1)?.as_u32()?);
            }
            62 if rt0_var == args.first().copied() => {
                if let SpvEvalVal::Vec4(v) = ev_val(&vals, args, 1)? {
                    rt0_out = Some(v[0]);
                }
            }
            _ => {
                if let Some(v) = eval_spv_alu(op, args, &vals, &mut shifts_checked)? {
                    vals.insert(ev_arg(args, 1)?, v);
                }
            }
        }
    }
    Ok((
        rt0_out.ok_or("fragment shader did not store RT0")?,
        shifts_checked,
    ))
}

#[test]
fn spirv_eval_validates_w22a_delta1_b1_b2_and_d() {
    let run_fs = |insns: &[u64], tag: &str| -> (u32, usize) {
        let hdr = MaxwellHeader::synthetic_fragment(&[], 0xF, false);
        let stream = build_stream(hdr, insns);
        let res = translate_maxwell_to_spirv(&stream, &TranslateConfig::default()).unwrap();
        assert_spirv_val_ok(tag, &res.spirv);
        eval_spirv_fragment_rt0_u32(&res.spirv).unwrap()
    };

    // [B1] HADD2_reg: 0x3C00 (1.0h) + 0x0C00 (2^-12), merge=F32 (1<<49), FTZ=0, SAT=0 -> 0x3F80_0000 (not 0x3F80_0800).
    let hadd2_f32 = (0x5D10u64 << 48) | (1u64 << 49) | (2u64 << 20) | PRED_PT | (1u64 << 8);
    let (out_hadd, shifts) = run_fs(
        &[
            enc_mov32i(1, 0x0000_3C00),
            enc_mov32i(2, 0x0000_0C00),
            hadd2_f32,
            enc_exit(),
        ],
        "w22a_d1_b1_hadd2_f32",
    );
    assert_eq!(out_hadd, 0x3F80_0000);
    assert!(shifts > 0);

    // [B1] HMUL2_reg: 0x3C01 * 0x3C01 = (1+2^-10)^2 -> rounds in FP16 to 0x3C02 -> widens to 0x3F80_4000 (not 0x3F80_4004).
    let hmul2_f32 = (0x5D08u64 << 48) | (1u64 << 49) | (2u64 << 20) | PRED_PT | (1u64 << 8);
    let (out_hmul, _) = run_fs(
        &[
            enc_mov32i(1, 0x0000_3C01),
            enc_mov32i(2, 0x0000_3C01),
            hmul2_f32,
            enc_exit(),
        ],
        "w22a_d1_b1_hmul2_f32",
    );
    assert_eq!(out_hmul, 0x3F80_4000);

    // [B1] HFMA2_reg: 0x3C00 * 0x3C00 + 0x0C00, merge=F32 -> 0x3F80_0000.
    let hfma2_f32 =
        (0x5D00u64 << 48) | (1u64 << 49) | (3u64 << 39) | (2u64 << 20) | PRED_PT | (1u64 << 8);
    let (out_hfma, _) = run_fs(
        &[
            enc_mov32i(1, 0x0000_3C00),
            enc_mov32i(2, 0x0000_3C00),
            enc_mov32i(3, 0x0000_0C00),
            hfma2_f32,
            enc_exit(),
        ],
        "w22a_d1_b1_hfma2_f32",
    );
    assert_eq!(out_hfma, 0x3F80_0000);

    // [B2] HADD2_reg half-domain FTZ: 0x0001 + 0x0000 -> FTZ=1 gives 0x0000, FTZ=0 gives 0x0001.
    let hadd2_pack = (0x5D10u64 << 48) | (2u64 << 20) | PRED_PT | (1u64 << 8);
    let hadd2_pack_ftz = hadd2_pack | (1u64 << 39);
    let (sub_in_ftz, _) = run_fs(
        &[
            enc_mov32i(1, 0x0000_0001),
            enc_mov32i(2, 0x0000_0000),
            hadd2_pack_ftz,
            enc_exit(),
        ],
        "w22a_d1_b2_sub_in_ftz1",
    );
    assert_eq!(sub_in_ftz & 0xFFFF, 0x0000);
    let (sub_in_noftz, _) = run_fs(
        &[
            enc_mov32i(1, 0x0000_0001),
            enc_mov32i(2, 0x0000_0000),
            hadd2_pack,
            enc_exit(),
        ],
        "w22a_d1_b2_sub_in_ftz0",
    );
    assert_eq!(sub_in_noftz & 0xFFFF, 0x0001);

    // [B2] Two normal halfs summing to half subnormal: 0x0401 + 0x8400 -> FTZ=1 gives 0x0000, FTZ=0 gives 0x0001.
    let (sub_out_ftz, _) = run_fs(
        &[
            enc_mov32i(1, 0x0000_0401),
            enc_mov32i(2, 0x0000_8400),
            hadd2_pack_ftz,
            enc_exit(),
        ],
        "w22a_d1_b2_sub_out_ftz1",
    );
    assert_eq!(sub_out_ftz & 0xFFFF, 0x0000);
    let (sub_out_noftz, _) = run_fs(
        &[
            enc_mov32i(1, 0x0000_0401),
            enc_mov32i(2, 0x0000_8400),
            hadd2_pack,
            enc_exit(),
        ],
        "w22a_d1_b2_sub_out_ftz0",
    );
    assert_eq!(sub_out_noftz & 0xFFFF, 0x0001);

    // [B2] Promoted F32 operand distinction: HSET2_reg swz_a=H1_H0, swz_b=F32 (1<<28), cmp_op=LT (1<<35).
    // 0.0 < 2^-149 (F32 subnormal 0x0000_0001): FTZ=0 -> true (0xFFFF_FFFF), FTZ=1 -> false (0x0000_0000).
    let hset2_prom = (0x5D18u64 << 48)
        | (7u64 << 39)
        | (1u64 << 35)
        | (1u64 << 28)
        | (2u64 << 20)
        | PRED_PT
        | (1u64 << 8);
    let (prom_noftz, _) = run_fs(
        &[
            enc_mov32i(1, 0x0000_0000),
            enc_mov32i(2, 0x0000_0001),
            hset2_prom,
            enc_exit(),
        ],
        "w22a_d1_b2_prom_ftz0",
    );
    assert_eq!(prom_noftz, 0xFFFF_FFFF);
    let (prom_ftz, _) = run_fs(
        &[
            enc_mov32i(1, 0x0000_0000),
            enc_mov32i(2, 0x0000_0001),
            hset2_prom | (1u64 << 50),
            enc_exit(),
        ],
        "w22a_d1_b2_prom_ftz1",
    );
    assert_eq!(prom_ftz, 0x0000_0000);
    // Promoted HADD2 with FTZ=1 preserves widened half subnormal 0x0001 (2^-24) because F32 FTZ threshold is 2^-126.
    let hadd2_prom_ftz = hadd2_pack_ftz | (1u64 << 28);
    let (prom_half_sub, _) = run_fs(
        &[
            enc_mov32i(1, 0x0000_0001),
            enc_mov32i(2, 0x0000_0000),
            hadd2_prom_ftz,
            enc_exit(),
        ],
        "w22a_d1_b2_prom_keeps_half_sub",
    );
    assert_eq!(prom_half_sub & 0xFFFF, 0x0001);

    // [D] Verify zero shift >= 32 in emit_f32_to_f16_rn for 1.0, 0.0, subnormal, 65504.0, and NaN.
    let f2f_f16_f32 = (0x5CA8u64 << 48) | (2u64 << 10) | (1u64 << 8) | PRED_PT | (1u64 << 20);
    for (name, bits, expected_lo) in [
        ("1.0", 0x3F80_0000u32, 0x3C00u32),
        ("0.0", 0x0000_0000u32, 0x0000u32),
        ("sub", 0x3380_0000u32, 0x0001u32),
        ("65504", 0x477F_E000u32, 0x7BFFu32),
        ("nan", 0x7FC0_0001u32, 0x7E00u32),
    ] {
        let (out, sh_cnt) = run_fs(&[enc_mov32i(1, bits), f2f_f16_f32, enc_exit()], name);
        assert!(sh_cnt > 0);
        if name == "nan" {
            assert_eq!(out & 0x7E00, 0x7E00);
        } else {
            assert_eq!(out & 0xFFFF, expected_lo, "mismatch for {name}");
        }
    }
}

#[test]
fn spirv_val_validates_w22c_all_texs_modes_f16_and_unnormalized_coords() {
    let fs_hdr = MaxwellHeader::synthetic_fragment(&[], 0xF, false);
    let cfg = TranslateConfig::default();

    // Validate all 14 TEXS encodings (0..=13) in BOTH F32 (bit 59=1) and F16 (bit 59=0).
    for enc in 0u64..=13u64 {
        for f32_bit in [1u64, 0u64] {
            // dest_a=R0, dest_b=R2, swizzle=4 (RGBA), src_a=R4 (aligned 2), src_b=R6 (aligned 2), cbuf=0.
            let texs = (0xD000u64 << 48)
                | (f32_bit << 59)
                | (enc << 53)
                | (4u64 << 50)
                | (2u64 << 28)
                | (6u64 << 20)
                | PRED_PT
                | (4u64 << 8);
            let stream = build_stream(
                fs_hdr,
                &[
                    enc_mov32i(4, 0.5_f32.to_bits()),
                    enc_mov32i(5, 0.25_f32.to_bits()),
                    enc_mov32i(6, 0.75_f32.to_bits()),
                    enc_mov32i(7, 0.5_f32.to_bits()),
                    texs,
                    enc_exit(),
                ],
            );
            let res = translate_maxwell_to_spirv(&stream, &cfg).unwrap();
            assert_spirv_val_ok(&format!("w22c_texs_enc{enc}_f32_{f32_bit}"), &res.spirv);
        }
    }

    // Unnormalized coordinates (unnormalized_tex_mask = 1) on 1D, 2D, Array2D, 3D.
    let cfg_unnorm = TranslateConfig {
        unnormalized_tex_mask: 1,
        ..TranslateConfig::default()
    };
    for enc in [0u64, 1, 7, 10] {
        let texs = (0xD000u64 << 48)
            | (1u64 << 59)
            | (enc << 53)
            | (4u64 << 50)
            | (2u64 << 28)
            | (6u64 << 20)
            | PRED_PT
            | (4u64 << 8);
        let stream = build_stream(
            fs_hdr,
            &[
                enc_mov32i(4, 4.0_f32.to_bits()),
                enc_mov32i(5, 8.0_f32.to_bits()),
                enc_mov32i(6, 2.0_f32.to_bits()),
                texs,
                enc_exit(),
            ],
        );
        let res_norm = translate_maxwell_to_spirv(&stream, &cfg).unwrap();
        let res_unnorm = translate_maxwell_to_spirv(&stream, &cfg_unnorm).unwrap();
        assert_ne!(res_norm.cache_key, res_unnorm.cache_key);
        assert_ne!(res_norm.spirv, res_unnorm.spirv);
        assert_spirv_val_ok(&format!("w22c_unnorm_texs_enc{enc}"), &res_unnorm.spirv);
    }
}

#[test]
fn spirv_val_validates_w22c_tex_tld_tlds_tld4_txd_txq_full_matrix() {
    let fs_hdr = MaxwellHeader::synthetic_fragment(&[], 0xF, false);
    let mut cfg = TranslateConfig::default();
    cfg.device_caps.supports_image_cube_array = true;
    cfg.device_caps.supports_image_gather_extended = true;

    // 1. TEX: all valid blod (0,1,2,3,6,7), constant AOFFI, shadow DC, and CubeArray.
    for (idx, (ttype, blod, aoffi, dc)) in [
        (0u64, 1u64, false, false), // 1D LZ
        (1, 2, true, false),        // Array1D LB + AOFFI
        (2, 3, true, true),         // 2D LL + AOFFI + DC
        (3, 6, false, true),        // Array2D LBA + DC
        (4, 7, true, false),        // 3D LLA + AOFFI
        (6, 0, false, false),       // Cube implicit
        (7, 3, false, false),       // CubeArray LL
    ]
    .into_iter()
    .enumerate()
    {
        let tex = (0xC000u64 << 48)
            | (blod << 55)
            | (u64::from(aoffi) << 54)
            | (7u64 << 51)
            | (u64::from(dc) << 50)
            | (0xFu64 << 31)
            | (ttype << 28)
            | (8u64 << 20)
            | PRED_PT
            | (4u64 << 8);
        let stream = build_stream(
            fs_hdr,
            &[
                enc_mov32i(4, 0.5_f32.to_bits()),
                enc_mov32i(5, 0.5_f32.to_bits()),
                enc_mov32i(6, 0.5_f32.to_bits()),
                enc_mov32i(7, 0.5_f32.to_bits()),
                enc_mov32i(8, 1.0_f32.to_bits()),  // lod/bias
                enc_mov32i(9, 0x0000_0123),        // aoffi (+3, +2, +1)
                enc_mov32i(10, 0.5_f32.to_bits()), // dref
                tex,
                enc_exit(),
            ],
        );
        let res = translate_maxwell_to_spirv(&stream, &cfg).unwrap();
        assert_spirv_val_ok(&format!("w22c_tex_case_{idx}"), &res.spirv);
    }

    // CubeArray fails closed when device_caps.supports_image_cube_array == false.
    let tex_cube_arr = (0xC000u64 << 48)
        | (3u64 << 55)
        | (7u64 << 51)
        | (0xFu64 << 31)
        | (7u64 << 28)
        | (8u64 << 20)
        | PRED_PT
        | (4u64 << 8);
    assert!(matches!(
        translate_maxwell_to_spirv(
            &build_stream(fs_hdr, &[tex_cube_arr, enc_exit()]),
            &TranslateConfig::default()
        ),
        Err(ShaderError::UnsupportedFeature { .. })
    ));

    // 2. TLDS all 9 encodings (0,1,2,4,5,6,7,8,12) + F16.
    for enc in [0u64, 1, 2, 4, 5, 6, 7, 8, 12] {
        for f32_bit in [1u64, 0u64] {
            let tlds = (0xD200u64 << 48)
                | (f32_bit << 59)
                | (enc << 53)
                | (4u64 << 50)
                | (2u64 << 28)
                | (6u64 << 20)
                | PRED_PT
                | (4u64 << 8);
            let stream = build_stream(
                fs_hdr,
                &[
                    enc_mov32i(4, 1),
                    enc_mov32i(5, 2),
                    enc_mov32i(6, 0),
                    enc_mov32i(7, 0x12),
                    tlds,
                    enc_exit(),
                ],
            );
            let res = translate_maxwell_to_spirv(&stream, &cfg).unwrap();
            assert_spirv_val_ok(&format!("w22c_tlds_enc{enc}_f32_{f32_bit}"), &res.spirv);
        }
    }
}

#[test]
fn spirv_val_validates_w22c_tld4_txd_and_txq_3d() {
    let fs_hdr = MaxwellHeader::synthetic_fragment(&[], 0xF, false);
    let mut cfg = TranslateConfig::default();
    cfg.device_caps.supports_image_cube_array = true;
    cfg.device_caps.supports_image_gather_extended = true;

    // 3. TLD4 + TLD4S (color + shadow DC, constant + dynamic 6-bit AOFFI, F32 & F16 inverted bit 55).
    for (name, insn) in [
        (
            "tld4_2d_aoffi_const",
            (0xC800u64 << 48)
                | (1u64 << 56) // G component
                | (1u64 << 54) // AOFFI
                | (7u64 << 51)
                | (0xFu64 << 31)
                | (2u64 << 28)
                | (8u64 << 20)
                | PRED_PT
                | (4u64 << 8),
        ),
        (
            "tld4_2d_dc",
            (0xC800u64 << 48)
                | (7u64 << 51)
                | (1u64 << 50) // DC
                | (0xFu64 << 31)
                | (2u64 << 28)
                | (8u64 << 20)
                | PRED_PT
                | (4u64 << 8),
        ),
        (
            "tld4s_f32_aoffi_dc",
            (0xDF00u64 << 48)
                | (2u64 << 52) // B component
                | (1u64 << 51) // AOFFI
                | (1u64 << 50) // DC
                | (2u64 << 28)
                | (6u64 << 20)
                | PRED_PT
                | (4u64 << 8),
        ),
        (
            "tld4s_f16",
            (0xDF00u64 << 48)
                | (1u64 << 55) // INVERTED polarity: 1 = F16!
                | (2u64 << 28)
                | (6u64 << 20)
                | PRED_PT
                | (4u64 << 8),
        ),
    ] {
        let stream = build_stream(
            fs_hdr,
            &[
                enc_mov32i(4, 0.5_f32.to_bits()),
                enc_mov32i(5, 0.5_f32.to_bits()),
                enc_mov32i(6, 0x0000_0201), // 6-bit AOFFI: (+1, +2)
                enc_mov32i(7, 0.5_f32.to_bits()),
                enc_mov32i(8, 0x0000_3F01), // 6-bit AOFFI: (+1, -1)
                insn,
                enc_exit(),
            ],
        );
        let res = translate_maxwell_to_spirv(&stream, &cfg).unwrap();
        assert_spirv_val_ok(name, &res.spirv);
    }

    // 4. TXD 1D/Array1D/2D/Array2D + AOFFI, and TXQ on 3D texture.
    let txd_arr2d_aoffi = (0xDE00u64 << 48)
        | (7u64 << 51)
        | (1u64 << 35) // aoffi
        | (0xFu64 << 31)
        | (3u64 << 28) // Array2D
        | (8u64 << 20)
        | PRED_PT
        | (4u64 << 8);
    let stream_txd = build_stream(
        fs_hdr,
        &[
            enc_mov32i(4, 0.5_f32.to_bits()),
            enc_mov32i(5, 0.5_f32.to_bits()),
            enc_mov32i(6, 0x0012_0001), // layer=1, aoffi at bits 16..24 = (+2, +1)
            enc_mov32i(8, 0.1_f32.to_bits()),
            enc_mov32i(9, 0.0_f32.to_bits()),
            enc_mov32i(10, 0.0_f32.to_bits()),
            enc_mov32i(11, 0.1_f32.to_bits()),
            txd_arr2d_aoffi,
            enc_exit(),
        ],
    );
    let res_txd = translate_maxwell_to_spirv(&stream_txd, &cfg).unwrap();
    assert_spirv_val_ok("w22c_txd_array2d_aoffi", &res_txd.spirv);

    // TXQ Dimension on a 3D texture (inherits 3D target from TEXS.3D on same cbuf offset 0).
    let texs_3d = (0xD000u64 << 48)
        | (1u64 << 59)
        | (10u64 << 53)
        | (4u64 << 50)
        | (2u64 << 28)
        | (6u64 << 20)
        | PRED_PT
        | (4u64 << 8);
    let txq_dim = (0xDF48u64 << 48) | (0xFu64 << 31) | (1u64 << 22) | PRED_PT | (8u64 << 8);
    let stream_txq3d = build_stream(fs_hdr, &[texs_3d, txq_dim, enc_exit()]);
    let res_txq3d = translate_maxwell_to_spirv(&stream_txq3d, &cfg).unwrap();
    assert_spirv_val_ok("w22c_txq_3d_inherits_target", &res_txq3d.spirv);

    // [B1] TLDS enc 6 (2DMS) + TXQ 0xF (levels) validates with spirv-val (emits ConstU32(1), not OpImageQueryLevels).
    let tlds_2dms = (0xD200u64 << 48)
        | (1u64 << 59)
        | (6u64 << 53)
        | (4u64 << 50)
        | (2u64 << 28)
        | (6u64 << 20)
        | PRED_PT
        | (4u64 << 8);
    let stream_ms_txq = build_stream(fs_hdr, &[tlds_2dms, txq_dim, enc_exit()]);
    let res_ms_txq = translate_maxwell_to_spirv(&stream_ms_txq, &cfg).unwrap();
    assert_spirv_val_ok("w22c_b1_tlds_2dms_txq_levels", &res_ms_txq.spirv);

    // [D3] TXD with unnormalized_tex_mask = 1 validates with spirv-val.
    let mut cfg_un = cfg;
    cfg_un.unnormalized_tex_mask = 1;
    let res_txd_un = translate_maxwell_to_spirv(&stream_txd, &cfg_un).unwrap();
    assert_spirv_val_ok("w22c_d3_txd_unnormalized", &res_txd_un.spirv);
}

#[test]
fn spirv_val_validates_w22c_predicated_and_dynamic_aoffi() {
    let fs_hdr = MaxwellHeader::synthetic_fragment(&[], 0xF, false);
    let cfg = TranslateConfig::default();
    let pred_p0 = 0u64 << 16; // @P0
    let pred_not_p0 = 8u64 << 16; // @!P0
    // Dynamic P0 via LDC R10, c[0][0] + ISETP.NE.AND P0, PT, R10, RZ, PT.
    let ldc_r10 = (0xEF90u64 << 48) | (4u64 << 48) | PRED_PT | (255u64 << 8) | 0x0A;
    let isetp_p0 =
        (0x5B60u64 << 48) | (5u64 << 49) | (7u64 << 39) | (255u64 << 20) | PRED_PT | (10u64 << 8);
    // @!P0 MOV32I R5, 0x0000_0FF1 (amberlith lod fs_4baecc27741451bc exact pattern)
    let mov_r5_not_p0 = (enc_mov32i(5, 0x0000_0FF1) & !(0xFu64 << 16)) | pred_not_p0;
    let tex_not_p0 = (0xC000u64 << 48)
        | (1u64 << 54) // aoffi
        | (7u64 << 51) // sparse_pred = PT
        | (0xFu64 << 31)
        | (2u64 << 28) // 2D
        | (5u64 << 20) // meta = R5
        | pred_not_p0
        | (4u64 << 8);

    // 1. Straight-line SSA: @!P0 MOV32I R5, 0x0FF1 + @!P0 TEX.2D.AOFFI
    let s_ssa = build_stream(
        fs_hdr,
        &[
            ldc_r10,
            isetp_p0,
            enc_mov32i(4, 0.5_f32.to_bits()),
            mov_r5_not_p0,
            tex_not_p0,
            enc_exit(),
        ],
    );
    let r_ssa = translate_maxwell_to_spirv(&s_ssa, &cfg).unwrap();
    assert_spirv_val_ok("w22c_aoffi_pred_not_p0_ssa", &r_ssa.spirv);

    // 2. General CFG with SSY / @P0 BRA / SYNC + @!P0 MOV32I R5, 0x0FF1 + @!P0 TEX.2D.AOFFI
    let ssy = (0xE290u64 << 48) | (0x20u64 << 20); // SSY +0x20
    let bra_p0 = (0xE240u64 << 48) | (0x10u64 << 20) | pred_p0; // @P0 BRA +0x10
    let sync = (0xF0F8u64 << 48) | PRED_PT; // SYNC
    let s_cfg = build_stream(
        fs_hdr,
        &[
            ldc_r10,
            isetp_p0,
            ssy,
            bra_p0,
            enc_mov32i(4, 0.25_f32.to_bits()),
            sync,
            mov_r5_not_p0,
            tex_not_p0,
            enc_exit(),
        ],
    );
    let r_cfg = translate_maxwell_to_spirv(&s_cfg, &cfg).unwrap();
    assert_spirv_val_ok("w22c_aoffi_pred_not_p0_general_cfg", &r_cfg.spirv);

    // 3. Opposite polarity @P0 branch resolves if_false (0x0012).
    let tex_p0 = (tex_not_p0 & !(0xFu64 << 16)) | pred_p0;
    let s_opp = build_stream(
        fs_hdr,
        &[
            ldc_r10,
            isetp_p0,
            enc_mov32i(5, 0x0000_0012),
            mov_r5_not_p0,
            tex_p0,
            enc_exit(),
        ],
    );
    let r_opp = translate_maxwell_to_spirv(&s_opp, &cfg).unwrap();
    assert_spirv_val_ok("w22c_aoffi_pred_p0_opposite_branch", &r_opp.spirv);

    // 4. Predicated TXD.2D.AOFFI (@!P0 MOV32I R6, 0x0012_0000 + @!P0 TXD, R6 = base_reg R4 + 2)
    let mov_r6_not_p0 = (enc_mov32i(6, 0x0012_0000) & !(0xFu64 << 16)) | pred_not_p0;
    let txd_not_p0 = (0xDE00u64 << 48)
        | (7u64 << 51)
        | (1u64 << 35) // aoffi
        | (0xFu64 << 31)
        | (2u64 << 28) // 2D
        | (6u64 << 20)
        | pred_not_p0
        | (4u64 << 8);
    let s_txd = build_stream(
        fs_hdr,
        &[ldc_r10, isetp_p0, mov_r6_not_p0, txd_not_p0, enc_exit()],
    );
    let r_txd = translate_maxwell_to_spirv(&s_txd, &cfg).unwrap();
    assert_spirv_val_ok("w22c_aoffi_pred_not_p0_txd", &r_txd.spirv);

    // 5. Truly dynamic AOFFI becomes a coordinate shift (OpImageSample takes no runtime Offset).
    let ldc_r5 = (0xEF90u64 << 48) | (4u64 << 48) | PRED_PT | (255u64 << 8) | 5;
    let tex_unpred = (tex_not_p0 & !(0xFu64 << 16)) | PRED_PT;
    let s_dyn = build_stream(fs_hdr, &[ldc_r5, tex_unpred, enc_exit()]);
    let r_dyn = translate_maxwell_to_spirv(&s_dyn, &cfg).unwrap();
    assert_spirv_val_ok("w22c_aoffi_dynamic_coordinate_shift", &r_dyn.spirv);
}

#[test]
fn spirv_val_validates_w23b_clip_distance_layer_and_viewport_index() {
    let enc_ast = |src: u64, off: u64, elems_m1: u64| -> u64 {
        (0xEFF0u64 << 48) | (elems_m1 << 47) | (off << 20) | PRED_PT | (255u64 << 8) | src
    };
    let enc_ald = |dst: u64, off: u64, elems_m1: u64| -> u64 {
        (0xEFD8u64 << 48) | (elems_m1 << 47) | (off << 20) | PRED_PT | (255u64 << 8) | dst
    };

    // Vertex shader writing Position + ClipDistance[0..8] + Layer (0x64) + ViewportIndex (0x68).
    let vs_hdr = MaxwellHeader::synthetic_vertex(&[], 0xF, &[]);
    let vs_stream = build_stream(
        vs_hdr,
        &[
            enc_mov32i(0, 1.0_f32.to_bits()),
            enc_mov32i(1, 0.5_f32.to_bits()),
            enc_mov32i(2, 0.25_f32.to_bits()),
            enc_mov32i(3, 1.0_f32.to_bits()),
            enc_mov32i(4, 2),
            enc_mov32i(5, 3),
            enc_ast(0, 0x70, 3),  // Position xyzw
            enc_ast(0, 0x2C0, 3), // ClipDistance[0..4]
            enc_ast(0, 0x2D0, 3), // ClipDistance[4..8]
            enc_ast(4, 0x64, 0),  // Layer
            enc_ast(5, 0x68, 0),  // ViewportIndex
            enc_exit(),
        ],
    );
    // Must fail closed when DeviceCaps::supports_shader_viewport_index_layer == false.
    assert!(translate_maxwell_to_spirv(&vs_stream, &TranslateConfig::default()).is_err());

    let mut cfg = TranslateConfig::default();
    cfg.device_caps.supports_shader_viewport_index_layer = true;
    cfg.device_caps.supports_shader_clip_distance = true;
    cfg.user_clip_enable = 0xFF;
    let vs_res = translate_maxwell_to_spirv(&vs_stream, &cfg).unwrap();
    assert_spirv_val_ok("w23b_vs_clip_layer_viewport", &vs_res.spirv);

    // Fragment shader reading ClipDistance[0], ClipDistance[7], Layer (0x64), and ViewportIndex (0x68).
    let fs_hdr = MaxwellHeader::synthetic_fragment(&[], 0xF, false);
    let fs_stream = build_stream(
        fs_hdr,
        &[
            enc_ald(0, 0x2C0, 0), // ClipDistance[0]
            enc_ald(1, 0x2DC, 0), // ClipDistance[7]
            enc_ald(2, 0x64, 0),  // Layer (u32)
            enc_ald(3, 0x68, 0),  // ViewportIndex (u32)
            enc_exit(),
        ],
    );
    let mut fs_cfg = TranslateConfig::default();
    fs_cfg.device_caps.supports_shader_clip_distance = true;
    fs_cfg.device_caps.supports_geometry_shader = true;
    fs_cfg.device_caps.supports_multi_viewport = true;
    let fs_res = translate_maxwell_to_spirv(&fs_stream, &fs_cfg).unwrap();
    assert_spirv_val_ok("w23b_fs_clip_layer_viewport", &fs_res.spirv);

    // Isolated capability gates (#290 [B1]): each builtin must fail closed with default caps
    // and pass spirv-val when its exact Vulkan DeviceCaps gate is enabled.
    let fs_clip_only = build_stream(fs_hdr, &[enc_ald(0, 0x2C0, 0), enc_exit()]);
    assert!(matches!(
        translate_maxwell_to_spirv(&fs_clip_only, &TranslateConfig::default()),
        Err(viberden_shader::ShaderError::UnsupportedFeature { .. })
    ));
    let mut cap_clip = TranslateConfig::default();
    cap_clip.device_caps.supports_shader_clip_distance = true;
    let fs_clip_res = translate_maxwell_to_spirv(&fs_clip_only, &cap_clip).unwrap();
    assert_spirv_val_ok("w23_d1_fs_clip_distance_only", &fs_clip_res.spirv);

    let fs_layer_only = build_stream(fs_hdr, &[enc_ald(0, 0x64, 0), enc_exit()]);
    assert!(matches!(
        translate_maxwell_to_spirv(&fs_layer_only, &TranslateConfig::default()),
        Err(viberden_shader::ShaderError::UnsupportedFeature { .. })
    ));
    let mut cap_geom = TranslateConfig::default();
    cap_geom.device_caps.supports_geometry_shader = true;
    let fs_layer_res = translate_maxwell_to_spirv(&fs_layer_only, &cap_geom).unwrap();
    assert_spirv_val_ok("w23_d1_fs_layer_only", &fs_layer_res.spirv);

    let fs_vp_only = build_stream(fs_hdr, &[enc_ald(0, 0x68, 0), enc_exit()]);
    assert!(matches!(
        translate_maxwell_to_spirv(&fs_vp_only, &TranslateConfig::default()),
        Err(viberden_shader::ShaderError::UnsupportedFeature { .. })
    ));
    let mut cap_mvp = TranslateConfig::default();
    cap_mvp.device_caps.supports_multi_viewport = true;
    let fs_vp_res = translate_maxwell_to_spirv(&fs_vp_only, &cap_mvp).unwrap();
    assert_spirv_val_ok("w23_d1_fs_viewport_index_only", &fs_vp_res.spirv);

    let vs_clip_only = build_stream(
        vs_hdr,
        &[
            enc_mov32i(0, 1.0f32.to_bits()),
            enc_ast(0, 0x70, 3),
            enc_ast(0, 0x2C0, 0),
            enc_exit(),
        ],
    );
    // With user_clip_enable == 0, VS ClipDistance write is discarded without requiring ClipDistance cap.
    let vs_clip_disabled =
        translate_maxwell_to_spirv(&vs_clip_only, &TranslateConfig::default()).unwrap();
    assert_spirv_val_ok("w25b_vs_clip_disabled_default", &vs_clip_disabled.spirv);
    // With user_clip_enable != 0, ClipDistance requires supports_shader_clip_distance.
    let cfg_clip_en_no_cap = TranslateConfig {
        user_clip_enable: 0x01,
        ..TranslateConfig::default()
    };
    assert!(matches!(
        translate_maxwell_to_spirv(&vs_clip_only, &cfg_clip_en_no_cap),
        Err(viberden_shader::ShaderError::UnsupportedFeature { .. })
    ));
    let mut cap_clip_vs = cap_clip;
    cap_clip_vs.user_clip_enable = 0x01;
    let vs_clip_res = translate_maxwell_to_spirv(&vs_clip_only, &cap_clip_vs).unwrap();
    assert_spirv_val_ok("w23_d1_vs_clip_distance_only", &vs_clip_res.spirv);

    // VS AST on PrimitiveId (0x60) must fail closed with UnsupportedFeature.
    let vs_prim_id = build_stream(vs_hdr, &[enc_ast(0, 0x60, 0), enc_exit()]);
    assert!(matches!(
        translate_maxwell_to_spirv(&vs_prim_id, &cfg),
        Err(viberden_shader::ShaderError::UnsupportedFeature { .. })
    ));

    // VS ALD on ClipDistance / Layer / ViewportIndex and FS IPA on Layer / ViewportIndex must fail closed.
    let vs_bad_ald = build_stream(vs_hdr, &[enc_ald(0, 0x2C0, 0), enc_exit()]);
    assert!(translate_maxwell_to_spirv(&vs_bad_ald, &cfg).is_err());
    let fs_bad_ipa = build_stream(
        fs_hdr,
        &[
            (0xE000u64 << 48) | ((0x64u64 / 4) << 30) | PRED_PT,
            enc_exit(),
        ],
    );
    assert!(translate_maxwell_to_spirv(&fs_bad_ipa, &cfg).is_err());
}

#[test]
fn spirv_val_validates_w23b_storage_images_suld_sust_suatom() {
    let fs_hdr = MaxwellHeader::synthetic_fragment(&[], 0xF, false);
    let mut cfg = TranslateConfig::default();
    cfg.device_caps.supports_storage_image_read_without_format = true;
    cfg.device_caps.supports_storage_image_write_without_format = true;

    // 1. SULD.D + SUST.D across 1D (0), Buffer1D (1), Array1D (2), 2D (3), Array2D (4), 3D (5),
    //    bound (bit 51 = 1) and typed (bit 52 = 1), sizes R8ui..Rgba32ui.
    for (dim_idx, (sz, bound_slot)) in [
        (0u64, (4u64, 1u64)), // 1D, R32ui
        (1u64, (0u64, 2u64)), // Buffer1D, R8ui
        (2u64, (1u64, 3u64)), // Array1D, R8i
        (3u64, (5u64, 4u64)), // 2D, Rg32ui
        (4u64, (6u64, 5u64)), // Array2D, Rgba32ui
        (5u64, (3u64, 6u64)), // 3D, R16i
    ] {
        let suld_d = (0xEB00u64 << 48)
            | (1u64 << 52)
            | (1u64 << 51)
            | (bound_slot << 36)
            | (dim_idx << 33)
            | (sz << 20)
            | PRED_PT
            | (4u64 << 8);
        let sust_d = (0xEB20u64 << 48)
            | (1u64 << 52)
            | (1u64 << 51)
            | (bound_slot << 36)
            | (dim_idx << 33)
            | (sz << 20)
            | PRED_PT
            | (4u64 << 8);
        let stream = build_stream(
            fs_hdr,
            &[
                enc_mov32i(4, 1),
                enc_mov32i(5, 2),
                enc_mov32i(6, 3),
                suld_d,
                sust_d,
                enc_exit(),
            ],
        );
        let res = translate_maxwell_to_spirv(&stream, &cfg).unwrap();
        assert_eq!(res.resources.storage_images.len(), 1);
        assert!(res.resources.storage_images[0].binding >= 256 + 224);
        assert!(res.resources.uses_storage_image_writes);
        assert_spirv_val_ok(&format!("w23b_suld_sust_d_dim{dim_idx}_sz{sz}"), &res.spirv);
    }

    // 2. SULD.P + SUST.P (typeless Unknown format, bindless via LDC R8, c[0][0x10]).
    let suld_p = (0xEB00u64 << 48)
        | (8u64 << 39)
        | (3u64 << 33) // 2D
        | (0xFu64 << 20) // RGBA swizzle
        | PRED_PT
        | (4u64 << 8);
    let sust_p = (0xEB20u64 << 48)
        | (8u64 << 39)
        | (3u64 << 33)
        | (0x5u64 << 20) // R | B swizzle
        | PRED_PT
        | (4u64 << 8);
    let stream_p = build_stream(
        fs_hdr,
        &[
            enc_ldc_b32(8, 0, 0x10),
            enc_mov32i(4, 1),
            enc_mov32i(5, 2),
            suld_p,
            sust_p,
            enc_exit(),
        ],
    );
    // Must fail closed when without-format caps are disabled.
    assert!(translate_maxwell_to_spirv(&stream_p, &TranslateConfig::default()).is_err());
    let res_p = translate_maxwell_to_spirv(&stream_p, &cfg).unwrap();
    assert_eq!(res_p.resources.storage_images.len(), 1);
    assert_eq!(
        res_p.resources.storage_images[0].handle.cbuf_binding,
        Some(0)
    );
    assert_spirv_val_ok("w23b_suld_sust_p_bindless", &res_p.spirv);

    // 3. SUATOM (bound U32 ADD/MIN/MAX/AND/OR/XOR/EXCH + bindless S32 SMIN/SMAX) + predicated SUATOM.
    let suatom_u32_add = (0xEA00u64 << 48)
        | (1u64 << 36) // bound_offset = 1
        | (3u64 << 33) // 2D
        | (10u64 << 20) // operand R10
        | PRED_PT
        | (4u64 << 8);
    let suatom_s32_min = (0xEA00u64 << 48)
        | (1u64 << 54) // bindless
        | (1u64 << 51) // S32
        | (8u64 << 39) // bindless reg R8
        | (4u64 << 33) // Array2D
        | (1u64 << 29) // MIN
        | (10u64 << 20)
        | PRED_PT
        | (4u64 << 8)
        | 1;
    let stream_atom = build_stream(
        fs_hdr,
        &[
            enc_ldc_b32(8, 0, 0x20),
            enc_mov32i(4, 1),
            enc_mov32i(5, 2),
            enc_mov32i(6, 0),
            enc_mov32i(10, 7),
            suatom_u32_add,
            suatom_s32_min,
            enc_exit(),
        ],
    );
    let res_atom = translate_maxwell_to_spirv(&stream_atom, &TranslateConfig::default()).unwrap();
    assert_eq!(res_atom.resources.storage_images.len(), 2);
    assert_spirv_val_ok("w23b_suatom_u32_s32", &res_atom.spirv);

    // Size 6 (`SD32`) leaves the type to the descriptor: the 32 bits of `U32`. 64-bit stays out.
    let sized = |size: u64| {
        let atom = (suatom_s32_min & !(7u64 << 51)) | (size << 51);
        let code = [enc_ldc_b32(8, 0, 0x20), atom, enc_exit()];
        translate_maxwell_to_spirv(&build_stream(fs_hdr, &code), &TranslateConfig::default())
    };
    assert_eq!(sized(6).unwrap().spirv, sized(0).unwrap().spirv);
    assert!(sized(2).is_err());

    // 4. Fail-closed: SUATOM.CAS, non-IGN clamp, BA mode, empty swizzle.
    for bad in [
        (0xEA80u64 << 48) | PRED_PT, // SUATOM.CAS
        suld_p | (1u64 << 49),       // clamp != IGN
        (0xEB00u64 << 48) | (1u64 << 52) | (1u64 << 51) | (1u64 << 23) | PRED_PT, // SULD.D.BA
        suld_p & !(0xFu64 << 20),    // SULD.P swizzle == 0
    ] {
        let s = build_stream(fs_hdr, &[enc_ldc_b32(8, 0, 0x10), bad, enc_exit()]);
        assert!(translate_maxwell_to_spirv(&s, &cfg).is_err());
    }
}

#[test]
fn spirv_val_validates_w24b_subgroups_vote_shfl_and_s2r_masks() {
    let fs_hdr = MaxwellHeader::synthetic_fragment(&[], 0xF, false);
    let enc_s2r = |dst: u64, sr: u64| (0xF0C8u64 << 48) | (sr << 20) | PRED_PT | dst;
    let enc_vote = |dst: u64, pb: u64, pa: u64, neg: bool, op: u64| {
        (0x50D8u64 << 48)
            | (op << 48)
            | (pb << 45)
            | (u64::from(neg) << 42)
            | (pa << 39)
            | PRED_PT
            | dst
    };
    let enc_shfl = |dst: u64, src: u64, mode: u64, pred: u64, idx: u64, mask: u64| {
        (0xEF10u64 << 48)
            | (pred << 48)
            | (mode << 30)
            | (1u64 << 29)
            | ((mask & 0x1FFF) << 34)
            | (1u64 << 28)
            | ((idx & 0x1F) << 20)
            | PRED_PT
            | (src << 8)
            | dst
    };

    let stream = build_stream(
        fs_hdr,
        &[
            enc_s2r(0, 0),  // SR_LANEID
            enc_s2r(1, 56), // SR_EQMASK
            enc_s2r(2, 57), // SR_LTMASK
            enc_s2r(3, 58), // SR_LEMASK
            enc_s2r(4, 59), // SR_GTMASK
            enc_s2r(5, 60), // SR_GEMASK
            enc_vote(6, 0, 7, false, 0),
            enc_vote(7, 1, 0, true, 1),
            enc_vote(8, 2, 1, false, 2),
            enc_shfl(0, 6, 0, 0, 2, 0x1F),
            enc_shfl(1, 7, 1, 1, 1, 0x00),
            enc_shfl(2, 8, 2, 2, 1, 0x1F),
            enc_shfl(3, 5, 3, 3, 1, 0x1F),
            enc_exit(),
        ],
    );

    // Validate both Wave32 (NVIDIA) and Wave64 (AMD) codegen with real spirv-val.
    let cfg32 = TranslateConfig::default();
    let res32 = translate_maxwell_to_spirv(&stream, &cfg32).unwrap();
    assert_spirv_val_ok("w24b_subgroups_wave32", &res32.spirv);

    let mut cfg64 = TranslateConfig::default();
    cfg64.device_caps.subgroup_size = 64;
    let res64 = translate_maxwell_to_spirv(&stream, &cfg64).unwrap();
    assert_spirv_val_ok("w24b_subgroups_wave64", &res64.spirv);
}

#[test]
fn spirv_val_validates_w24b_geometry_shader_and_primitive_id() {
    use viberden_shader::{GeometryInputTopology, GeometryOutputTopology};

    let enc_ald_v = |dst: u64, vreg: u64, off: u64, elems_m1: u64| -> u64 {
        (0xEFD8u64 << 48)
            | (elems_m1 << 47)
            | (vreg << 39)
            | (off << 20)
            | PRED_PT
            | (255u64 << 8)
            | dst
    };
    let enc_ast = |src: u64, off: u64, elems_m1: u64| -> u64 {
        (0xEFF0u64 << 48) | (elems_m1 << 47) | (off << 20) | PRED_PT | (255u64 << 8) | src
    };
    let enc_out_imm = |emit: bool, cut: bool, stream: u64| -> u64 {
        (0xF6E0u64 << 48)
            | (u64::from(cut) << 40)
            | (u64::from(emit) << 39)
            | ((stream & 0xF_FFFF) << 20)
            | PRED_PT
            | (255u64 << 8)
            | 255
    };

    // 1. Geometry shader: Triangles -> TriangleStrip (max 3 vertices, 2 invocations),
    //    reading per-vertex Position, PointSize, ClipDistance[0], Generic(0), scalar PrimitiveId,
    //    writing Position, PointSize, ClipDistance[0], Layer, ViewportIndex, PrimitiveId, Generic(0),
    //    emitting 3 vertices and ending primitive.
    let gs_hdr =
        MaxwellHeader::synthetic_geometry(GeometryOutputTopology::TriangleStrip, 3, 2, 0xF);
    let gs_stream = build_stream(
        gs_hdr,
        &[
            enc_mov32i(10, 0),
            enc_mov32i(11, 1),
            enc_ald_v(0, 10, 0x70, 3),   // Position[R10].xyzw
            enc_ald_v(4, 11, 0x80, 3),   // Generic0[R11].xyzw
            enc_ald_v(8, 10, 0x6C, 0),   // PointSize[R10]
            enc_ald_v(9, 10, 0x2C0, 0),  // ClipDistance[R10][0]
            enc_ald_v(12, 255, 0x60, 0), // PrimitiveId (scalar)
            enc_ast(0, 0x70, 3),         // out Position
            enc_ast(4, 0x80, 3),         // out Generic0
            enc_ast(8, 0x6C, 0),         // out PointSize
            enc_ast(9, 0x2C0, 0),        // out ClipDistance[0]
            enc_ast(12, 0x60, 0),        // out PrimitiveId
            enc_ast(12, 0x64, 0),        // out Layer
            enc_ast(12, 0x68, 0),        // out ViewportIndex
            enc_out_imm(true, false, 0), // EMIT
            enc_out_imm(true, false, 0), // EMIT
            enc_out_imm(true, true, 0),  // EMIT + CUT
            enc_exit(),
        ],
    );
    for (in_topo, out_topo) in [
        (
            GeometryInputTopology::Points,
            GeometryOutputTopology::Points,
        ),
        (
            GeometryInputTopology::Lines,
            GeometryOutputTopology::LineStrip,
        ),
        (
            GeometryInputTopology::LinesAdjacency,
            GeometryOutputTopology::LineStrip,
        ),
        (
            GeometryInputTopology::Triangles,
            GeometryOutputTopology::TriangleStrip,
        ),
        (
            GeometryInputTopology::TrianglesAdjacency,
            GeometryOutputTopology::TriangleStrip,
        ),
    ] {
        let mut hdr = MaxwellHeader::synthetic_geometry(out_topo, 3, 1, 0xF);
        let mut s = gs_stream.clone();
        s[..80].copy_from_slice(&hdr);
        // Must fail closed under DeviceCaps::default() (supports_geometry_shader == false).
        assert!(matches!(
            translate_maxwell_to_spirv(&s, &TranslateConfig::default()),
            Err(viberden_shader::ShaderError::UnsupportedFeature { .. })
        ));
        let mut cfg = TranslateConfig {
            geometry_input_topology: in_topo,
            ..TranslateConfig::default()
        };
        cfg.device_caps.supports_geometry_shader = true;
        cfg.device_caps.supports_shader_clip_distance = true;
        // GS OutputViewportIndex must fail closed when supports_multi_viewport == false.
        assert!(matches!(
            translate_maxwell_to_spirv(&s, &cfg),
            Err(viberden_shader::ShaderError::UnsupportedFeature { .. })
        ));
        cfg.device_caps.supports_multi_viewport = true;
        let res = translate_maxwell_to_spirv(&s, &cfg).unwrap();
        assert_spirv_val_ok(&format!("w24b_gs_{in_topo:?}_{out_topo:?}"), &res.spirv);
        // Ensure zero-vertex / invalid output topology fail closed.
        hdr[16] = 0;
        hdr[17] = 0;
        s[..80].copy_from_slice(&hdr);
        assert!(translate_maxwell_to_spirv(&s, &cfg).is_err());
    }

    // 2. Fragment shader reading BuiltIn PrimitiveId (0x60) fails closed without
    //    supports_geometry_shader and validates with spirv-val when enabled.
    let fs_hdr = MaxwellHeader::synthetic_fragment(&[], 0xF, false);
    let fs_prim = build_stream(fs_hdr, &[enc_ald_v(0, 255, 0x60, 0), enc_exit()]);
    assert!(matches!(
        translate_maxwell_to_spirv(&fs_prim, &TranslateConfig::default()),
        Err(viberden_shader::ShaderError::UnsupportedFeature { .. })
    ));
    let mut fs_geom_cfg = TranslateConfig::default();
    fs_geom_cfg.device_caps.supports_geometry_shader = true;
    let fs_res = translate_maxwell_to_spirv(&fs_prim, &fs_geom_cfg).unwrap();
    assert_spirv_val_ok("w24b_fs_primitive_id", &fs_res.spirv);

    // 3. GS indexed ALD with vertex_reg = RZ (defaults to vertex 0) validates cleanly with spirv-val.
    let enc_ald_indexed =
        (0xEFD8u64 << 48) | (255u64 << 39) | (0x70u64 << 20) | PRED_PT | (10u64 << 8);
    let gs_indexed_ald = build_stream(
        gs_hdr,
        &[
            enc_mov32i(10, 0x80),
            enc_ald_indexed,
            enc_ast(0, 0x70, 3),
            enc_out_imm(true, true, 0),
            enc_exit(),
        ],
    );
    let mut gs_idx_cfg = TranslateConfig {
        geometry_input_topology: GeometryInputTopology::Triangles,
        ..TranslateConfig::default()
    };
    gs_idx_cfg.device_caps.supports_geometry_shader = true;
    let res_gs_idx = translate_maxwell_to_spirv(&gs_indexed_ald, &gs_idx_cfg).unwrap();
    assert_spirv_val_ok("w24b_gs_indexed_ald", &res_gs_idx.spirv);
}

#[test]
fn spirv_val_validates_w26d_gs_isberd_and_out_errors() {
    let gs_hdr = MaxwellHeader::synthetic_geometry(
        viberden_shader::GeometryOutputTopology::TriangleStrip,
        3,
        2,
        0xF,
    );
    let fs_hdr = MaxwellHeader::synthetic_fragment(&[], 0xF, false);
    let mut fs_geom_cfg = TranslateConfig::default();
    fs_geom_cfg.device_caps.supports_geometry_shader = true;
    let enc_ald_v = |dst: u64, vreg: u64, off: u64, elems_m1: u64| -> u64 {
        (0xEFD8u64 << 48)
            | (elems_m1 << 47)
            | (vreg << 39)
            | (off << 20)
            | PRED_PT
            | (255u64 << 8)
            | dst
    };
    let enc_ast = |src: u64, off: u64, elems_m1: u64| -> u64 {
        (0xEFF0u64 << 48) | (elems_m1 << 47) | (off << 20) | PRED_PT | (255u64 << 8) | src
    };
    let enc_out_imm = |emit: bool, cut: bool, stream: u64| -> u64 {
        (0xF6E0u64 << 48)
            | (u64::from(cut) << 40)
            | (u64::from(emit) << 39)
            | ((stream & 0xF_FFFF) << 20)
            | PRED_PT
            | (255u64 << 8)
            | 255
    };
    let enc_isberd = |dst: u64, src: u64, skew: bool| -> u64 {
        (0xEFD0u64 << 48) | (u64::from(skew) << 31) | PRED_PT | (src << 8) | dst
    };
    let gs_isberd = build_stream(
        gs_hdr,
        &[
            enc_mov32i(4, 0),
            enc_isberd(10, 4, false),
            enc_isberd(11, 4, true),
            enc_ald_v(0, 10, 0x70, 3),
            enc_ald_v(4, 11, 0x80, 3),
            enc_ast(0, 0x70, 3),
            enc_ast(4, 0x80, 3),
            enc_out_imm(true, true, 0),
            enc_exit(),
        ],
    );
    let mut gs_isberd_cfg = TranslateConfig {
        geometry_input_topology: viberden_shader::GeometryInputTopology::Triangles,
        ..TranslateConfig::default()
    };
    gs_isberd_cfg.device_caps.supports_geometry_shader = true;
    let res_isberd32 = translate_maxwell_to_spirv(&gs_isberd, &gs_isberd_cfg).unwrap();
    assert_spirv_val_ok("w26d_gs_isberd_wave32", &res_isberd32.spirv);
    gs_isberd_cfg.device_caps.subgroup_size = 64;
    let res_isberd64 = translate_maxwell_to_spirv(&gs_isberd, &gs_isberd_cfg).unwrap();
    assert_spirv_val_ok("w26d_gs_isberd_wave64", &res_isberd64.spirv);
    let gs_bad_stream = build_stream(gs_hdr, &[enc_out_imm(true, false, 1), enc_exit()]);
    assert!(translate_maxwell_to_spirv(&gs_bad_stream, &fs_geom_cfg).is_err());
    let fs_out = build_stream(fs_hdr, &[enc_out_imm(true, false, 0), enc_exit()]);
    assert!(translate_maxwell_to_spirv(&fs_out, &fs_geom_cfg).is_err());
    let mut bad_topo_hdr = gs_hdr;
    bad_topo_hdr[15] = 0x03; // unsupported output topology 3
    let gs_bad_topo = build_stream(bad_topo_hdr, &[enc_exit()]);
    assert!(translate_maxwell_to_spirv(&gs_bad_topo, &fs_geom_cfg).is_err());
}

#[test]
fn spirv_val_validates_w25b_user_clip_enable() {
    use viberden_shader::{ShaderCacheKey, ShaderStage};

    let enc_ast = |src: u64, off: u64, elems_m1: u64| -> u64 {
        (0xEFF0u64 << 48) | (elems_m1 << 47) | (off << 20) | PRED_PT | (255u64 << 8) | src
    };
    let vs_hdr = MaxwellHeader::synthetic_vertex(&[], 0xF, &[]);
    // VS writing Position + ClipDistance[0] and ClipDistance[2] (leaving plane 1 unwritten) + ClipDistance[5] (disabled).
    let vs_stream = build_stream(
        vs_hdr,
        &[
            enc_mov32i(0, 0.5_f32.to_bits()),
            enc_mov32i(1, 0.25_f32.to_bits()),
            enc_mov32i(2, 0.75_f32.to_bits()),
            enc_mov32i(3, 1.0_f32.to_bits()),
            enc_ast(0, 0x70, 3),  // Position
            enc_ast(0, 0x2C0, 0), // ClipDistance[0]
            enc_ast(1, 0x2C8, 0), // ClipDistance[2]
            enc_ast(2, 0x2D4, 0), // ClipDistance[5]
            enc_exit(),
        ],
    );

    // 1. user_clip_enable == 0: discards all ClipDistance writes, zero OpCapability ClipDistance (32) or BuiltIn ClipDistance (3).
    let res0 = translate_maxwell_to_spirv(&vs_stream, &TranslateConfig::default()).unwrap();
    assert_spirv_val_ok("w25b_user_clip_0", &res0.spirv);
    let has_cap_clip = |words: &[u32]| {
        let mut pos = 5usize;
        while pos < words.len() {
            let wc = (words[pos] >> 16) as usize;
            if (words[pos] & 0xFFFF) == 17 && wc >= 2 && words[pos + 1] == 32 {
                return true;
            }
            pos += wc.max(1);
        }
        false
    };
    assert!(!has_cap_clip(&res0.spirv));

    // 2. user_clip_enable == 0x05 (planes 0 and 2): active_len == 3, plane 1 initialized to +1.0_f32, plane 5 discarded.
    let cfg_no_cap = TranslateConfig {
        user_clip_enable: 0x05,
        ..TranslateConfig::default()
    };
    assert!(matches!(
        translate_maxwell_to_spirv(&vs_stream, &cfg_no_cap),
        Err(viberden_shader::ShaderError::UnsupportedFeature { .. })
    ));
    let mut cfg05 = cfg_no_cap.clone();
    cfg05.device_caps.supports_shader_clip_distance = true;
    let res05 = translate_maxwell_to_spirv(&vs_stream, &cfg05).unwrap();
    assert_spirv_val_ok("w25b_user_clip_0x05", &res05.spirv);
    assert!(has_cap_clip(&res05.spirv));
    // Verify OpTypeArray length constant == 3 (8 - 0x05u8.leading_zeros()).
    let mut const3_id = None;
    let mut has_arr3 = false;
    let mut pos = 5usize;
    while pos < res05.spirv.len() {
        let wc = (res05.spirv[pos] >> 16) as usize;
        let op = res05.spirv[pos] & 0xFFFF;
        if op == 43 && wc == 4 && res05.spirv[pos + 3] == 3 {
            const3_id = Some(res05.spirv[pos + 2]);
        }
        if op == 28 && wc == 4 && Some(res05.spirv[pos + 3]) == const3_id {
            has_arr3 = true;
        }
        pos += wc.max(1);
    }
    assert!(has_arr3);

    // 3. Cache key sensitivity on user_clip_enable.
    let k0 = ShaderCacheKey::compute_for_config(
        &vs_stream[80..],
        ShaderStage::Vertex,
        &vs_hdr,
        &TranslateConfig::default(),
    );
    let k5 = ShaderCacheKey::compute_for_config(
        &vs_stream[80..],
        ShaderStage::Vertex,
        &vs_hdr,
        &cfg_no_cap,
    );
    assert_ne!(k0, k5);
}

#[test]
fn spirv_val_validates_w25b_tessellation_tcs() {
    let enc_s2r = |dst: u64, sr: u64| -> u64 { (0xF0C8u64 << 48) | (sr << 20) | PRED_PT | dst };
    let enc_ald_v = |dst: u64, v_reg: u64, off: u64, elems_m1: u64| -> u64 {
        (0xEFD8u64 << 48)
            | (elems_m1 << 47)
            | (v_reg << 39)
            | (off << 20)
            | PRED_PT
            | (255u64 << 8)
            | dst
    };
    let enc_ast_v = |src: u64, v_reg: u64, off: u64, elems_m1: u64| -> u64 {
        (0xEFF0u64 << 48)
            | (elems_m1 << 47)
            | (v_reg << 39)
            | (off << 20)
            | PRED_PT
            | (255u64 << 8)
            | src
    };
    let enc_ast_p = |src: u64, off: u64, elems_m1: u64| -> u64 {
        (0xEFF0u64 << 48)
            | (elems_m1 << 47)
            | (255u64 << 39)
            | (1u64 << 31)
            | (off << 20)
            | PRED_PT
            | (255u64 << 8)
            | src
    };
    let enc_bar_sync =
        || -> u64 { (0xF0A8u64 << 48) | (1u64 << 44) | (1u64 << 43) | (1u64 << 39) | PRED_PT };

    let mut tess_cfg = TranslateConfig::default();
    tess_cfg.device_caps.supports_tessellation_shader = true;

    // TCS: S2R SR_INVOCATION_ID(17), per-vertex ALD/AST Position + Generic0 + PointSize,
    // AST.P TessLevelOuter[0..4], TessLevelInner[0..2], PatchGeneric0, BAR.SYNC, PrimitiveId.
    let tcs_hdr = MaxwellHeader::synthetic_tess_control(3);
    let tcs_stream = build_stream(
        tcs_hdr,
        &[
            enc_s2r(10, 17),            // R10 = InvocationId
            enc_ald_v(0, 10, 0x70, 3),  // R0..R3 = gl_in[R10].gl_Position
            enc_ald_v(4, 10, 0x80, 3),  // R4..R7 = in_generic0[R10]
            enc_ald_v(8, 10, 0x6C, 0),  // R8 = gl_in[R10].gl_PointSize
            enc_ald_v(9, 255, 0x60, 0), // R9 = gl_PrimitiveID
            enc_ast_v(0, 10, 0x70, 3),  // gl_out[R10].gl_Position = R0..R3
            enc_ast_v(4, 10, 0x80, 3),  // out_generic0[R10] = R4..R7
            enc_ast_v(8, 10, 0x6C, 0),  // gl_out[R10].gl_PointSize = R8
            enc_bar_sync(),             // barrier()
            enc_mov32i(12, 4.0_f32.to_bits()),
            enc_mov32i(13, 4.0_f32.to_bits()),
            enc_mov32i(14, 4.0_f32.to_bits()),
            enc_mov32i(15, 4.0_f32.to_bits()),
            enc_ast_p(12, 0x00, 3), // TessLevelOuter[0..4]
            enc_ast_p(12, 0x10, 1), // TessLevelInner[0..2]
            enc_ast_p(12, 0x18, 3), // PatchGeneric0
            enc_exit(),
        ],
    );
    // Negative default-caps check (supports_tessellation_shader == false).
    assert!(matches!(
        translate_maxwell_to_spirv(&tcs_stream, &TranslateConfig::default()),
        Err(ShaderError::UnsupportedFeature { .. })
    ));
    let tcs_res = translate_maxwell_to_spirv(&tcs_stream, &tess_cfg).unwrap();
    assert_spirv_val_ok("w25b_tcs_full", &tcs_res.spirv);

    // Invalid output_vertices (0 when both SPH and config are 0, and 33) must fail closed.
    let bad_tcs_0 = build_stream(MaxwellHeader::synthetic_tess_control(0), &[enc_exit()]);
    let mut tess_cfg_zero = tess_cfg.clone();
    tess_cfg_zero.tessellation.output_vertices = 0;
    assert!(matches!(
        translate_maxwell_to_spirv(&bad_tcs_0, &tess_cfg_zero),
        Err(ShaderError::InvalidHeader { .. })
    ));
    // Fallback to config.tessellation.output_vertices when SPH count is 0.
    let mut tess_cfg_4 = tess_cfg.clone();
    tess_cfg_4.tessellation.output_vertices = 4;
    let tcs_fallback = translate_maxwell_to_spirv(&bad_tcs_0, &tess_cfg_4).unwrap();
    assert_spirv_val_ok("w25b_tcs_cfg_fallback_4", &tcs_fallback.spirv);
    let bad_tcs_33 = build_stream(MaxwellHeader::synthetic_tess_control(33), &[enc_exit()]);
    assert!(matches!(
        translate_maxwell_to_spirv(&bad_tcs_33, &tess_cfg),
        Err(ShaderError::InvalidHeader { .. })
    ));
}

#[test]
fn spirv_val_validates_w25b_tessellation_tes() {
    use viberden_shader::{
        ShaderCacheKey, ShaderStage, TessellationConfig, TessellationDomain, TessellationSpacing,
        TessellationWinding,
    };

    let enc_ald_v = |dst: u64, v_reg: u64, off: u64, elems_m1: u64| -> u64 {
        (0xEFD8u64 << 48)
            | (elems_m1 << 47)
            | (v_reg << 39)
            | (off << 20)
            | PRED_PT
            | (255u64 << 8)
            | dst
    };
    let enc_ald_p = |dst: u64, off: u64, elems_m1: u64| -> u64 {
        (0xEFD8u64 << 48)
            | (elems_m1 << 47)
            | (255u64 << 39)
            | (1u64 << 31)
            | (off << 20)
            | PRED_PT
            | (255u64 << 8)
            | dst
    };
    let enc_ast_v = |src: u64, v_reg: u64, off: u64, elems_m1: u64| -> u64 {
        (0xEFF0u64 << 48)
            | (elems_m1 << 47)
            | (v_reg << 39)
            | (off << 20)
            | PRED_PT
            | (255u64 << 8)
            | src
    };

    let mut tess_cfg = TranslateConfig::default();
    tess_cfg.device_caps.supports_tessellation_shader = true;

    // TES: TessCoord (0x2F0, 0x2F4), per-vertex ALD Position/Generic0/PointSize,
    // ALD.P TessLevelOuter/Inner/PatchGeneric0, PrimitiveId, AST Position + Generic0.
    let eval_hdr = MaxwellHeader::synthetic_tess_eval(0xF);
    let eval_stream = build_stream(
        eval_hdr,
        &[
            enc_ald_v(0, 255, 0x2F0, 1), // R0, R1 = TessCoord.xy
            enc_ald_v(2, 255, 0x70, 3),  // R2..R5 = gl_in[0].gl_Position
            enc_ald_v(6, 255, 0x80, 3),  // R6..R9 = in_generic0[0]
            enc_ald_v(10, 255, 0x6C, 0), // R10 = gl_in[0].gl_PointSize
            enc_ald_v(11, 255, 0x60, 0), // R11 = gl_PrimitiveID
            enc_ald_p(12, 0x00, 3),      // R12..R15 = TessLevelOuter[0..4]
            enc_ald_p(16, 0x10, 1),      // R16..R17 = TessLevelInner[0..2]
            enc_ald_p(18, 0x18, 3),      // R18..R21 = PatchGeneric0
            enc_ast_v(2, 255, 0x70, 3),  // gl_Position = R2..R5
            enc_ast_v(6, 255, 0x80, 3),  // out_generic0 = R6..R9
            enc_exit(),
        ],
    );
    // Negative default-caps check (supports_tessellation_shader == false).
    assert!(matches!(
        translate_maxwell_to_spirv(&eval_stream, &TranslateConfig::default()),
        Err(ShaderError::UnsupportedFeature { .. })
    ));

    // Validate all domain/spacing/winding/point_mode combinations with spirv-val.
    for (name, tess) in [
        (
            "w25b_tes_tri_equal_ccw",
            TessellationConfig {
                domain: TessellationDomain::Triangles,
                spacing: TessellationSpacing::Equal,
                winding: TessellationWinding::Ccw,
                point_mode: false,
                output_vertices: 0,
            },
        ),
        (
            "w25b_tes_quads_fraceven_cw_pts",
            TessellationConfig {
                domain: TessellationDomain::Quads,
                spacing: TessellationSpacing::FractionalEven,
                winding: TessellationWinding::Cw,
                point_mode: true,
                output_vertices: 0,
            },
        ),
        (
            "w25b_tes_isolines_fracodd_ccw",
            TessellationConfig {
                domain: TessellationDomain::Isolines,
                spacing: TessellationSpacing::FractionalOdd,
                winding: TessellationWinding::Ccw,
                point_mode: false,
                output_vertices: 0,
            },
        ),
    ] {
        let mut cfg = tess_cfg.clone();
        cfg.tessellation = tess;
        let res = translate_maxwell_to_spirv(&eval_stream, &cfg).unwrap();
        assert_spirv_val_ok(name, &res.spirv);
    }

    // Cache key sensitivity on supports_tessellation_shader and TessellationConfig.
    let k_default = ShaderCacheKey::compute_for_config(
        &eval_stream[80..],
        ShaderStage::TessEval,
        &eval_hdr,
        &TranslateConfig::default(),
    );
    let k_enabled = ShaderCacheKey::compute_for_config(
        &eval_stream[80..],
        ShaderStage::TessEval,
        &eval_hdr,
        &tess_cfg,
    );
    let mut tess_cfg_quads = tess_cfg;
    tess_cfg_quads.tessellation.domain = TessellationDomain::Quads;
    let k_quads = ShaderCacheKey::compute_for_config(
        &eval_stream[80..],
        ShaderStage::TessEval,
        &eval_hdr,
        &tess_cfg_quads,
    );
    assert_ne!(k_default, k_enabled);
    assert_ne!(k_enabled, k_quads);
}

#[test]
fn spirv_val_validates_tmml_sr_invocation_info_indexed_ald_ipa_and_tld4_ptp() {
    let fs_hdr = MaxwellHeader::synthetic_fragment(&[], 0xF, false);
    let cfg = TranslateConfig::default();

    // 1. TMML (OpImageQueryLod = 105) in Fragment validates with spirv-val.
    let tmml_2d =
        (0xDF58u64 << 48) | (3u64 << 31) | (2u64 << 28) | (10u64 << 36) | PRED_PT | (2u64 << 8);
    let tmml_stream = build_stream(
        fs_hdr,
        &[
            enc_mov32i(2, 0.5_f32.to_bits()),
            enc_mov32i(3, 0.5_f32.to_bits()),
            tmml_2d,
            enc_exit(),
        ],
    );
    let tmml_res = translate_maxwell_to_spirv(&tmml_stream, &cfg).unwrap();
    assert_spirv_val_ok("tmml_2d", &tmml_res.spirv);

    // 2. SR_INVOCATION_INFO (BuiltIn PatchVertices = 14) in TCS & TES validates with spirv-val.
    let s2r_inv_info = (0xF0C8u64 << 48) | (29u64 << 20) | PRED_PT;
    let mut tess_cfg = TranslateConfig::default();
    tess_cfg.device_caps.supports_tessellation_shader = true;
    let tess_ctrl_stream = build_stream(
        MaxwellHeader::synthetic_tess_control(3),
        &[s2r_inv_info, enc_exit()],
    );
    let tess_ctrl_res = translate_maxwell_to_spirv(&tess_ctrl_stream, &tess_cfg).unwrap();
    assert_spirv_val_ok("tcs_sr_invocation_info", &tess_ctrl_res.spirv);
    let tess_eval_stream = build_stream(
        MaxwellHeader::synthetic_tess_eval(0xF),
        &[s2r_inv_info, enc_exit()],
    );
    let tess_eval_res = translate_maxwell_to_spirv(&tess_eval_stream, &tess_cfg).unwrap();
    assert_spirv_val_ok("tes_sr_invocation_info", &tess_eval_res.spirv);

    // 3. Indexed ALD (Vertex) & Indexed IPA (Fragment) validate with spirv-val (scalar OpSelect in SPIR-V 1.3).
    let vs_hdr = MaxwellHeader::synthetic_vertex(&[], 0xF, &[]);
    let ald_idx_vs = (0xEFD8u64 << 48) | (0x80u64 << 20) | PRED_PT | (4u64 << 8);
    let vs_idx_stream = build_stream(vs_hdr, &[enc_mov32i(4, 0x80), ald_idx_vs, enc_exit()]);
    let vs_idx_res = translate_maxwell_to_spirv(&vs_idx_stream, &cfg).unwrap();
    assert_spirv_val_ok("vs_indexed_ald", &vs_idx_res.spirv);

    let ipa_idx_fs = (0xE000u64 << 48) | (1u64 << 38) | (32u64 << 30) | PRED_PT | (4u64 << 8);
    let fs_idx_stream = build_stream(fs_hdr, &[enc_mov32i(4, 0x80), ipa_idx_fs, enc_exit()]);
    let fs_idx_res = translate_maxwell_to_spirv(&fs_idx_stream, &cfg).unwrap();
    assert_spirv_val_ok("fs_indexed_ipa", &fs_idx_res.spirv);

    // 4. TLD4.PTP (2D ok with supports_image_gather_extended, Cube rejected).
    let tld4_ptp_2d = (0xC800u64 << 48)
        | (2u64 << 54)
        | (7u64 << 51)
        | (2u64 << 28)
        | (10u64 << 36)
        | PRED_PT
        | (4u64 << 20)
        | (2u64 << 8);
    let tld4_ptp_cube = (0xC800u64 << 48)
        | (2u64 << 54)
        | (7u64 << 51)
        | (6u64 << 28)
        | (10u64 << 36)
        | PRED_PT
        | (4u64 << 20)
        | (2u64 << 8);
    let mut gather_cfg = TranslateConfig::default();
    gather_cfg.device_caps.supports_image_gather_extended = true;
    let tld4_2d_stream = build_stream(
        fs_hdr,
        &[
            enc_mov32i(2, 0.5_f32.to_bits()),
            enc_mov32i(3, 0.5_f32.to_bits()),
            enc_mov32i(4, 0),
            enc_mov32i(5, 0),
            tld4_ptp_2d,
            enc_exit(),
        ],
    );
    let tld4_2d_res = translate_maxwell_to_spirv(&tld4_2d_stream, &gather_cfg).unwrap();
    assert_spirv_val_ok("tld4_ptp_2d", &tld4_2d_res.spirv);
    let tld4_cube_stream = build_stream(
        fs_hdr,
        &[
            enc_mov32i(2, 0.5_f32.to_bits()),
            enc_mov32i(3, 0.5_f32.to_bits()),
            enc_mov32i(4, 0),
            enc_mov32i(5, 0),
            tld4_ptp_cube,
            enc_exit(),
        ],
    );
    assert!(matches!(
        translate_maxwell_to_spirv(&tld4_cube_stream, &gather_cfg),
        Err(viberden_shader::ShaderError::UnsupportedFeature { .. })
    ));
}

#[test]
fn spirv_val_validates_demote_to_helper_invocation_and_is_helper_ext() {
    let fs_hdr = MaxwellHeader::synthetic_fragment(&[], 0xF, false);
    let p0 = 0u64 << 16;
    // Conditional KIL (@P0 KIL.T), followed by S2R R0, SR_THREAD_KILL (sysreg 19), then EXIT.
    let cond_kil = (0xE330u64 << 48) | p0 | 0x0F;
    let uncond_kil = (0xE330u64 << 48) | PRED_PT | 0x0F;
    let s2r_thread_kill = (0xF0C8u64 << 48) | (19u64 << 20) | PRED_PT;

    let cond_stream = build_stream(fs_hdr, &[cond_kil, s2r_thread_kill, enc_exit()]);
    let uncond_stream = build_stream(fs_hdr, &[uncond_kil, s2r_thread_kill, enc_exit()]);

    // 1) demote=false: OpKill (252) + BuiltIn HelperInvocation, validates with spirv-val.
    let cfg_kill = TranslateConfig::default();
    let res_cond_kill = translate_maxwell_to_spirv(&cond_stream, &cfg_kill).unwrap();
    assert_spirv_val_ok("fs_cond_kil_op_kill", &res_cond_kill.spirv);
    assert!(count_spirv_op(&res_cond_kill.spirv, 252) >= 1);
    assert_eq!(count_spirv_op(&res_cond_kill.spirv, 5380), 0);

    let res_uncond_kill = translate_maxwell_to_spirv(&uncond_stream, &cfg_kill).unwrap();
    assert_spirv_val_ok("fs_uncond_kil_op_kill", &res_uncond_kill.spirv);
    assert!(count_spirv_op(&res_uncond_kill.spirv, 252) >= 1);

    // 2) demote=true without DeviceCaps::supports_demote_to_helper_invocation fails closed.
    let cfg_demote_no_cap = TranslateConfig {
        demote_to_helper_invocation: true,
        ..TranslateConfig::default()
    };
    assert!(matches!(
        translate_maxwell_to_spirv(&cond_stream, &cfg_demote_no_cap),
        Err(viberden_shader::ShaderError::UnsupportedFeature { .. })
    ));

    // 3) demote=true with DeviceCaps: OpDemoteToHelperInvocation (5380) + OpIsHelperInvocationEXT (5381),
    //    no OpKill (252), continues into post-KIL SR_THREAD_KILL, validates with spirv-val.
    let cfg_demote = TranslateConfig {
        demote_to_helper_invocation: true,
        device_caps: viberden_shader::DeviceCaps {
            supports_demote_to_helper_invocation: true,
            ..viberden_shader::DeviceCaps::default()
        },
        ..TranslateConfig::default()
    };

    let res_cond_demote = translate_maxwell_to_spirv(&cond_stream, &cfg_demote).unwrap();
    assert_spirv_val_ok("fs_cond_kil_demote_and_helper_ext", &res_cond_demote.spirv);
    assert_eq!(count_spirv_op(&res_cond_demote.spirv, 252), 0);
    assert!(count_spirv_op(&res_cond_demote.spirv, 5380) >= 1);
    assert!(count_spirv_op(&res_cond_demote.spirv, 5381) >= 1);

    let res_uncond_demote = translate_maxwell_to_spirv(&uncond_stream, &cfg_demote).unwrap();
    assert_spirv_val_ok(
        "fs_uncond_kil_demote_and_helper_ext",
        &res_uncond_demote.spirv,
    );
    assert_eq!(count_spirv_op(&res_uncond_demote.spirv, 252), 0);
    assert!(count_spirv_op(&res_uncond_demote.spirv, 5380) >= 1);
    assert!(count_spirv_op(&res_uncond_demote.spirv, 5381) >= 1);

    // 4) FrontFacing with demote=true does NOT emit OpIsHelperInvocationEXT (5381),
    //    and demote=false distinguishes FrontFacing (BuiltIn 15) from HelperInvocation (BuiltIn 23).
    let ipa_ff = (0xE000u64 << 48) | (0xFFu64 << 30) | PRED_PT;
    let ff_stream = build_stream(fs_hdr, &[ipa_ff, enc_exit()]);
    let res_ff_demote = translate_maxwell_to_spirv(&ff_stream, &cfg_demote).unwrap();
    assert_spirv_val_ok("fs_front_facing_demote", &res_ff_demote.spirv);
    assert_eq!(count_spirv_op(&res_ff_demote.spirv, 5381), 0);

    let res_ff_kill = translate_maxwell_to_spirv(&ff_stream, &cfg_kill).unwrap();
    assert_spirv_val_ok("fs_front_facing_kill", &res_ff_kill.spirv);
    let has_builtin = |spv: &[u32], builtin: u32| -> bool {
        // OpDecorate (71, word_count=4 -> 0x0004_0047), <id>, BuiltIn (11), <builtin>
        spv.windows(4)
            .any(|w| w[0] == ((4 << 16) | 0x0047) && w[2] == 11 && w[3] == builtin)
    };
    assert!(has_builtin(&res_ff_kill.spirv, 17));
    assert!(!has_builtin(&res_ff_kill.spirv, 23));
    assert!(has_builtin(&res_cond_kill.spirv, 23));
    assert!(!has_builtin(&res_cond_kill.spirv, 17));
}

#[test]
fn maxwell_iset_cc_x_and_isetp_x_validate_with_spirv_val() {
    let fs_hdr = MaxwellHeader::synthetic_fragment(&[], 0xF, false);
    let cfg = TranslateConfig::default();

    let mov32i = |dst: u64, val: u32| {
        (0x0100u64 << 48) | (u64::from(val) << 20) | PRED_PT | (0xFu64 << 12) | dst
    };
    let iadd_cc = (0x5C10u64 << 48) | (1u64 << 47) | PRED_PT | (1u64 << 20) | 2;
    let iset_reg =
        |dst: u64, src_a: u64, src_b: u64, cmp: u64, signed: bool, x: bool, cc: bool, bf: bool| {
            (0x5B50u64 << 48)
                | (cmp << 49)
                | (u64::from(signed) << 48)
                | (u64::from(cc) << 47)
                | (u64::from(bf) << 44)
                | (u64::from(x) << 43)
                | (7u64 << 39)
                | (src_b << 20)
                | PRED_PT
                | (src_a << 8)
                | dst
        };
    let isetp_reg_x = |pa: u64, pb: u64, src_a: u64, src_b: u64, cmp: u64, signed: bool| {
        (0x5B60u64 << 48)
            | (cmp << 49)
            | (u64::from(signed) << 48)
            | (1u64 << 43)
            | (7u64 << 39)
            | (src_b << 20)
            | PRED_PT
            | (src_a << 8)
            | (pa << 3)
            | pb
    };

    let mut insns = vec![
        mov32i(0, 10),
        mov32i(1, 20),
        iadd_cc,
        // ISET.CC (int mask and .BF float 1.0)
        iset_reg(3, 0, 1, 1, true, false, true, false),
        iset_reg(4, 0, 1, 4, false, false, true, true),
    ];
    for cmp in 0..=7u64 {
        insns.push(iset_reg(5, 0, 1, cmp, cmp & 1 != 0, true, false, false));
        insns.push(isetp_reg_x(0, 1, 0, 1, cmp, cmp & 1 != 0));
    }
    insns.push(enc_exit());

    let stream = build_stream(fs_hdr, &insns);
    let res = translate_maxwell_to_spirv(&stream, &cfg).expect("ISET.CC/X + ISETP.X translate");
    assert_spirv_val_ok("maxwell_iset_cc_x_and_isetp_x", &res.spirv);

    // ISET with both X and CC remains fail-closed.
    let bad = build_stream(
        fs_hdr,
        &[iset_reg(3, 0, 1, 2, false, true, true, false), enc_exit()],
    );
    assert!(matches!(
        translate_maxwell_to_spirv(&bad, &cfg),
        Err(ShaderError::UnsupportedFeature { .. })
    ));
}

#[test]
fn maxwell_hw_fp32_denorm_flush_validates_with_spirv_val() {
    let fs_hdr = MaxwellHeader::synthetic_fragment(&[], 0xF, false);
    let fadd_ftz = (0x5C58u64 << 48) | (1u64 << 44) | (2u64 << 20) | PRED_PT | (1u64 << 8);
    let stream = build_stream(fs_hdr, &[fadd_ftz, enc_exit()]);
    let hw_cfg = TranslateConfig {
        device_caps: DeviceCaps {
            supports_fp32_denorm_flush: true,
            ..DeviceCaps::default()
        },
        ..TranslateConfig::default()
    };
    let res = translate_maxwell_to_spirv(&stream, &hw_cfg).expect("hw fp32 ftz translate");
    assert_spirv_val_ok("maxwell_hw_fp32_denorm_flush", &res.spirv);
}

#[test]
fn maxwell_xfb_split_generic_outputs_validate_with_spirv_val() {
    use std::sync::Arc;
    use viberden_shader::{
        AttrId, Inst, IrPassBudget, IrProgram, IrType, XfbConfig, XfbVarying,
        emit_spirv_with_config, ir::collect_resources,
    };

    let mut prog = IrProgram::new(ShaderStage::Vertex);
    let blk = prog.new_block();
    let v0 = prog.emit(blk, Some(IrType::F32), Inst::ConstF32(1.0_f32.to_bits()));
    let v1 = prog.emit(blk, Some(IrType::F32), Inst::ConstF32(2.0_f32.to_bits()));
    let v2 = prog.emit(blk, Some(IrType::F32), Inst::ConstF32(3.0_f32.to_bits()));
    for (loc, comp, val) in [(0, 0, v0), (0, 1, v1), (0, 2, v2), (1, 0, v0), (2, 0, v1)] {
        let _ = prog.emit(
            blk,
            None,
            Inst::StoreAttr {
                attr: AttrId::Generic(loc, comp),
                value: val,
            },
        );
    }
    let _ = prog.emit(blk, None, Inst::Return);
    collect_resources(&mut prog, &mut IrPassBudget::new(64)).unwrap();

    let caps = DeviceCaps {
        supports_transform_feedback: true,
        ..DeviceCaps::default()
    };
    let xfb_skin = Arc::new(XfbConfig {
        varyings: vec![
            (
                32,
                XfbVarying {
                    buffer: 0,
                    stream: 0,
                    components: 3,
                    offset: 0,
                    stride: 20,
                },
            ),
            (
                36,
                XfbVarying {
                    buffer: 0,
                    stream: 0,
                    components: 1,
                    offset: 12,
                    stride: 20,
                },
            ),
            (
                40,
                XfbVarying {
                    buffer: 0,
                    stream: 0,
                    components: 1,
                    offset: 16,
                    stride: 20,
                },
            ),
        ],
    });
    let cfg_skin = TranslateConfig {
        device_caps: caps,
        xfb: Some(xfb_skin),
        ..TranslateConfig::default()
    };
    let spv_skin = emit_spirv_with_config(&prog, &caps, &cfg_skin).expect("xfb skin emit");
    assert_spirv_val_ok("maxwell_xfb_skinning_split_generics", &spv_skin);

    // Unaligned component capture: Generic(0).yz (attr 33, components 2, Component 1).
    let xfb_unaligned = Arc::new(XfbConfig {
        varyings: vec![(
            33,
            XfbVarying {
                buffer: 0,
                stream: 0,
                components: 2,
                offset: 0,
                stride: 8,
            },
        )],
    });
    let cfg_unaligned = TranslateConfig {
        device_caps: caps,
        xfb: Some(xfb_unaligned),
        ..TranslateConfig::default()
    };
    let spv_unaligned =
        emit_spirv_with_config(&prog, &caps, &cfg_unaligned).expect("xfb unaligned emit");
    assert_spirv_val_ok("maxwell_xfb_unaligned_generic_yz", &spv_unaligned);
}

#[test]
fn spirv_val_accepts_quad_reads_by_derivative() {
    let config = TranslateConfig {
        device_caps: DeviceCaps {
            supports_fragment_subgroups: false,
            ..DeviceCaps::default()
        },
        ..TranslateConfig::default()
    };
    // SHFL R4, R0 with constants inside the quad, by index and as a butterfly.
    let shuffle = |mode: u64, index: u64| {
        (0xEF10u64 << 48)
            | (7 << 48)
            | (0x1C03 << 34)
            | (mode << 30)
            | (3 << 28)
            | (index << 20)
            | PRED_PT
            | 4
    };
    // FSWZADD R1, R4, R0 with the operations of `ddx`.
    let difference = (0x50F8u64 << 48) | (0x99 << 28) | PRED_PT | (4 << 8) | 1;
    for (mode, index) in (0..4).map(|i| (0, i)).chain((0..4).map(|i| (3, i))) {
        let hdr = MaxwellHeader::synthetic_fragment(&[], 0x0000_000F, false);
        let stream = build_stream(hdr, &[shuffle(mode, index), difference, enc_exit()]);
        let out = translate_maxwell_to_spirv(&stream, &config).unwrap();
        assert_spirv_val_ok(&format!("quad_{mode}_{index}"), &out.spirv);
    }
    // What a shader asks of its whole group, the last to a color so that all of it stays.
    let s2r = |register: u64, dst: u64| (0xF0C8u64 << 48) | (register << 20) | PRED_PT | dst;
    let hdr = MaxwellHeader::synthetic_fragment(&[], 0x0000_000F, false);
    let group = [
        s2r(0, 0),
        s2r(56, 1),
        s2r(57, 2),
        s2r(60, 3),
        (0x50D9u64 << 48) | (7 << 45) | (7 << 39) | PRED_PT, // VOTE.ANY R0, PT
        (0xEF17u64 << 48) | (0x1E << 34) | (1 << 29) | (2 << 20) | PRED_PT | (1 << 8) | 1, // SHFL.IDX
        enc_exit(),
    ];
    let out = translate_maxwell_to_spirv(&build_stream(hdr, &group), &config).unwrap();
    assert_spirv_val_ok("group_of_one_pixel", &out.spirv);
}
