//! End-to-end Ampere `SM_86`/`SM_87` 128-bit SASS -> SSA IR -> SPIR-V 1.3 tests validated
//! against real `spirv-val`.

use std::env;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};

use viberden_shader::frontend::ampere::pack_instructions;
use viberden_shader::{
    GeometryOutputTopology, MaxwellHeader, PixelImap, ShaderCacheKey, ShaderError, ShaderIsa,
    ShaderStage, ShaderUnknownOpcodePolicy, TranslateConfig, cbuf_descriptor_binding,
    translate_ampere_compute_to_spirv, translate_ampere_to_spirv, translate_to_spirv,
    validate_spirv_structure,
};

#[expect(
    clippy::disallowed_methods,
    reason = "integration test resolves optional VULKAN_SDK spirv-val tool path"
)]
fn find_spirv_val() -> PathBuf {
    if let Ok(explicit) = env::var("SPIRV_VAL_PATH") {
        return PathBuf::from(explicit);
    }
    if let Ok(sdk) = env::var("VULKAN_SDK") {
        for sub in ["Bin/spirv-val.exe", "bin/spirv-val"] {
            let candidate = Path::new(&sdk).join(sub);
            if candidate.is_file() {
                return candidate;
            }
        }
    }
    PathBuf::from("spirv-val")
}

fn run_spirv_val(label: &str, words: &[u32]) -> Result<(), String> {
    validate_spirv_structure(words)
        .map_err(|e| format!("{label}: structural SPIR-V fail: {e}"))?;
    let mut bytes = Vec::with_capacity(words.len().saturating_mul(4));
    for &w in words {
        bytes.extend_from_slice(&w.to_le_bytes());
    }
    let tool = find_spirv_val();
    let mut child = Command::new(&tool)
        .args(["--target-env", "vulkan1.3", "-"])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .map_err(|e| format!("{label}: failed to spawn {}: {e}", tool.display()))?;
    if let Some(stdin) = child.stdin.as_mut() {
        stdin
            .write_all(&bytes)
            .map_err(|e| format!("{label}: write spirv bytes failed: {e}"))?;
    }
    let output = child
        .wait_with_output()
        .map_err(|e| format!("{label}: wait spirv-val failed: {e}"))?;
    if !output.status.success() {
        return Err(format!(
            "{label}: spirv-val failed:\nstdout: {}\nstderr: {}",
            String::from_utf8_lossy(&output.stdout),
            String::from_utf8_lossy(&output.stderr)
        ));
    }
    Ok(())
}

fn assert_spirv_val_passes(label: &str, words: &[u32]) {
    assert_eq!(run_spirv_val(label, words), Ok(()));
}

// ---- 128-bit Ampere SM86 instruction encoders for test fixtures ----

const fn w0(op12: u32, pred: u8, neg: bool, dst: u8, src0: u8) -> u32 {
    (op12 & 0xFFF)
        | ((pred as u32 & 7) << 12)
        | ((neg as u32) << 15)
        | ((dst as u32) << 16)
        | ((src0 as u32) << 24)
}

const fn pt_w0(op12: u32, dst: u8, src0: u8) -> u32 {
    w0(op12, 7, false, dst, src0)
}

const fn enc_exit() -> [u32; 4] {
    // EXIT (0x94D), guard=PT, second_pred=PT (bits 87..90 = 7 -> word2 bits 23..26 = 7)
    [pt_w0(0x94D, 0, 0), 0, 7 << 23, 0]
}

const fn enc_kill(pred: u8, neg: bool) -> [u32; 4] {
    [w0(0x95B, pred, neg, 0, 0), 0, 7 << 23, 0]
}

const fn enc_nop() -> [u32; 4] {
    [pt_w0(0x918, 0, 0), 0, 0, 0]
}

const fn enc_warpsync() -> [u32; 4] {
    [pt_w0(0x948, 0, 0), 0xFFFF_FFFF, 7 << 23, 0]
}

const fn enc_depbar() -> [u32; 4] {
    [pt_w0(0x91A, 0, 0), 0xD << 12, 0, 0]
}

const fn enc_bra(rel_bytes: i64, pred: u8, neg: bool) -> [u32; 4] {
    let raw = rel_bytes.cast_unsigned();
    let lo_bytes = raw.to_le_bytes();
    let w1 = u32::from_le_bytes([lo_bytes[0], lo_bytes[1], lo_bytes[2], lo_bytes[3]]) & !3u32;
    let hi = u32::from_le_bytes([lo_bytes[4], lo_bytes[5], lo_bytes[6], lo_bytes[7]]);
    let w2 = (hi & 0x3_FFFF) | (7 << 23);
    [w0(0x947, pred, neg, 0, 0), w1, w2, 0]
}

const fn enc_bssy(barrier: u8, rel_bytes: i32) -> [u32; 4] {
    let w1 = rel_bytes.cast_unsigned() & !3u32;
    [pt_w0(0x945, barrier & 0xF, 0), w1, 7 << 23, 0]
}

const fn enc_bsync(barrier: u8) -> [u32; 4] {
    [pt_w0(0x941, barrier & 0xF, 0), 0, 7 << 23, 0]
}

const fn enc_call(rel_bytes: i64) -> [u32; 4] {
    let raw = rel_bytes.cast_unsigned();
    let lo_bytes = raw.to_le_bytes();
    let w1 = u32::from_le_bytes([lo_bytes[0], lo_bytes[1], lo_bytes[2], lo_bytes[3]]) & !3u32;
    let hi = u32::from_le_bytes([lo_bytes[4], lo_bytes[5], lo_bytes[6], lo_bytes[7]]);
    let w2 = (hi & 0x3_FFFF) | (1 << 22) | (7 << 23);
    [pt_w0(0x944, 0, 0), w1, w2, 0]
}

const fn enc_ret() -> [u32; 4] {
    [pt_w0(0x950, 0, 0), 0, (1 << 22) | (7 << 23), 0]
}

const fn enc_mov32i(dst: u8, imm: u32) -> [u32; 4] {
    [pt_w0(0x802, dst, 0), imm, 0xF << 8, 0]
}

const fn enc_umov_imm(udst: u8, imm: u32) -> [u32; 4] {
    [pt_w0(0x882, udst & 0x3F, 0), imm, 0, 0]
}

const fn enc_uldc(udst: u8, bank: u8, byte_off: u16, width: u8) -> [u32; 4] {
    // 0xAB9 static ULDC: offset in bits 38..53 (w1[21:6]), bank in 54..58 (w1[26:22]), width in 73..75 (w2[11:9])
    let w1 = ((byte_off as u32) << 6) | ((bank as u32 & 0x1F) << 22);
    let w2 = (width as u32 & 7) << 9;
    [pt_w0(0xAB9, udst & 0x3F, 63), w1, w2, 0]
}

const fn enc_uldc_indexed(udst: u8, idx_ur: u8, bank: u8, byte_off: u16, width: u8) -> [u32; 4] {
    // 0xABB UR-indexed ULDC: bit 91 (w2[27]) = 1
    let w1 = ((byte_off as u32) << 6) | ((bank as u32 & 0x1F) << 22);
    let w2 = ((width as u32 & 7) << 9) | (1 << 27);
    [pt_w0(0xABB, udst & 0x3F, idx_ur & 0x3F), w1, w2, 0]
}

const fn enc_ald(dst: u8, byte_off: u16, comps: u8) -> [u32; 4] {
    // 0x321 ALD: idx_reg=RZ(255) at 24..31, vtx_reg=RZ(255) at 32..39, addr at 40..49 (w1[17:8]), comps-1 at 74..75 (w2[11:10])
    let w1 = 255u32 | (((byte_off as u32) & 0x3FF) << 8);
    let w2 = ((comps.saturating_sub(1) as u32) & 3) << 10;
    [pt_w0(0x321, dst, 255), w1, w2, 0]
}

const fn enc_ast(src: u8, byte_off: u16, comps: u8) -> [u32; 4] {
    // 0x322 AST: idx_reg=RZ(255), data_reg at 32..39, addr at 40..49, vtx_reg=RZ(255) at 64..71
    let w1 = (src as u32) | (((byte_off as u32) & 0x3FF) << 8);
    let w2 = 255u32 | (((comps.saturating_sub(1) as u32) & 3) << 10);
    [pt_w0(0x322, 0, 255), w1, w2, 0]
}

const fn enc_ipa(dst: u8, attr_word: u8) -> [u32; 4] {
    // 0x326 IPA: offset_reg=RZ(255) at 32..39, attr_index at 64..71, pred_out=PT(7) at 81..83
    [pt_w0(0x326, dst, 0), 255, (attr_word as u32) | (7 << 17), 0]
}

const fn enc_iadd3_reg(dst: u8, a: u8, b: u8, c: u8, ovf0: u8, extended: bool, cin0: u8) -> [u32; 4] {
    // 0x210 IADD3 reg: form=1, base=0x010
    let c0_neg = if extended { 0u32 } else { 1u32 };
    let w2 = (c as u32)
        | ((extended as u32) << 10)
        | (7 << 13)
        | (1 << 16)
        | ((ovf0 as u32 & 7) << 17)
        | (7 << 20)
        | ((cin0 as u32 & 7) << 23)
        | (c0_neg << 26);
    [pt_w0(0x210, dst, a), b as u32, w2, 0]
}

const fn enc_uiadd3_imm(udst: u8, ua: u8, imm: u32, uc: u8) -> [u32; 4] {
    // 0x890 UIADD3 imm: form=4, base=0x090, bit 91=1
    let w2 = (uc as u32 & 0x3F)
        | (7 << 13)
        | (1 << 16)
        | (7 << 17)
        | (7 << 20)
        | (7 << 23)
        | (1 << 26)
        | (1 << 27);
    [pt_w0(0x890, udst & 0x3F, ua & 0x3F), imm, w2, 0]
}

const fn enc_imad_reg(dst: u8, a: u8, b: u8, c: u8) -> [u32; 4] {
    // 0x224 IMAD reg: form=1, base=0x024
    let w2 = (c as u32) | (7 << 17) | (7 << 23) | (1 << 26);
    [pt_w0(0x224, dst, a), b as u32, w2, 0]
}

const fn enc_lop3_reg(dst: u8, a: u8, b: u8, c: u8, lut: u8) -> [u32; 4] {
    // 0x212 LOP3 reg: lut at 72..79 (w2[15:8]), pred_dest=7 at 81..83, pred_in=0xF at 87..90
    let w2 = (c as u32) | ((lut as u32) << 8) | (7 << 17) | (0xF << 23);
    [pt_w0(0x212, dst, a), b as u32, w2, 0]
}

const fn enc_shf_l_imm(dst: u8, low: u8, shift: u32, high: u8, dst_high: bool) -> [u32; 4] {
    // 0x819 SHF imm: type=1 (U32) at 73..74 (w2[10:9]), dst_high at 80 (w2[16])
    let w2 = (high as u32) | (1 << 9) | ((dst_high as u32) << 16);
    [pt_w0(0x819, dst, low), shift, w2, 0]
}

const fn enc_ffma_reg(dst: u8, a: u8, b: u8, c: u8, sat: bool) -> [u32; 4] {
    // 0x223 FFMA reg
    let w2 = (c as u32) | ((sat as u32) << 13);
    [pt_w0(0x223, dst, a), b as u32, w2, 0]
}

const fn enc_mufu(dst: u8, src: u8, op: u8) -> [u32; 4] {
    // 0x308 MUFU reg: form=1, base=0x108, op at 74..79 (w2[15:10])
    [pt_w0(0x308, dst, 0), src as u32, (op as u32) << 10, 0]
}

const fn enc_fsetp_reg(dest_p: u8, a: u8, b: u8, cmp: u8) -> [u32; 4] {
    // 0x20B FSETP reg: set_op=0 (AND), cmp at 76..79 (w2[15:12]), dest_a at 81..83, dest_b=7, accum=PT
    let w2 = ((cmp as u32 & 0xF) << 12) | ((dest_p as u32 & 7) << 17) | (7 << 20) | (7 << 23);
    [pt_w0(0x20B, 0, a), b as u32, w2, 0]
}

const fn enc_isetp_imm(dest_p: u8, a: u8, imm: u32, cmp: u8, signed: bool) -> [u32; 4] {
    // 0x80C ISETP imm: signed at 73, cmp at 76..78, dest_a at 81..83, dest_b=7, accum=PT
    let w2 = (7 << 4)
        | ((signed as u32) << 9)
        | ((cmp as u32 & 7) << 12)
        | ((dest_p as u32 & 7) << 17)
        | (7 << 20)
        | (7 << 23);
    [pt_w0(0x80C, 0, a), imm, w2, 0]
}

const fn enc_uisetp_imm(dest_up: u8, ua: u8, imm: u32, cmp: u8) -> [u32; 4] {
    // 0x88C UISETP imm: bit 91=1
    let w2 = (7 << 4)
        | ((cmp as u32 & 7) << 12)
        | ((dest_up as u32 & 7) << 17)
        | (7 << 20)
        | (7 << 23)
        | (1 << 27);
    [pt_w0(0x88C, 0, ua & 0x3F), imm, w2, 0]
}

const fn enc_usel_reg(udst: u8, ua: u8, ub: u8, cond_up: u8) -> [u32; 4] {
    // 0x287 USEL reg: cond at 87..89, bit 91=1
    let w2 = ((cond_up as u32 & 7) << 23) | (1 << 27);
    [pt_w0(0x287, udst & 0x3F, ua & 0x3F), ub as u32 & 0x3F, w2, 0]
}

const fn enc_s2r(dst: u8, special: u8) -> [u32; 4] {
    [pt_w0(0x919, dst, 0), 0, (special as u32) << 8, 0]
}

const fn enc_s2ur(udst: u8, special: u8) -> [u32; 4] {
    [pt_w0(0x9C3, udst & 0x3F, 0), 0, (special as u32) << 8, 0]
}

const fn enc_r2ur(udst: u8, src: u8) -> [u32; 4] {
    [pt_w0(0x3C2, udst & 0x3F, src), 0, 7 << 17, 0]
}

const fn enc_ldg_uniform(dst: u8, idx_reg: u8, base_ur: u8, offset24: i32, mem_type: u8) -> [u32; 4] {
    // 0x981 LDG uniform: uniform at 32..37, offset at 40..63, uniform_pair=1 at 72, type at 73..75,
    // residency=7 at 81..83, use_uniform=1 at 91
    let off = (offset24.cast_unsigned()) & 0xFF_FFFF;
    let w1 = (base_ur as u32 & 0x3F) | (off << 8);
    let w2 = (1 << 8) | ((mem_type as u32 & 7) << 9) | (7 << 17) | (1 << 27);
    [pt_w0(0x981, dst, idx_reg), w1, w2, 0]
}

const fn enc_stg_uniform(idx_reg: u8, data_reg: u8, base_ur: u8, offset24: i32, mem_type: u8) -> [u32; 4] {
    // 0x986 STG uniform: data at 32..39, offset at 40..63, uniform at 64..69, uniform_pair=1 at 72,
    // type at 73..75, use_uniform=1 at 91
    let off = (offset24.cast_unsigned()) & 0xFF_FFFF;
    let w1 = (data_reg as u32) | (off << 8);
    let w2 = (base_ur as u32 & 0x3F) | (1 << 8) | ((mem_type as u32 & 7) << 9) | (1 << 27);
    [pt_w0(0x986, 0, idx_reg), w1, w2, 0]
}

const fn enc_atomg_uniform(dst: u8, idx_reg: u8, data_reg: u8, base_ur: u8, atom_op: u8) -> [u32; 4] {
    // 0x9A8 ATOMG uniform: type=0 (U32), pred_out=7 at 81..83, atom_op at 87..90, use_uniform=1 at 91
    let w1 = data_reg as u32;
    let w2 = (base_ur as u32 & 0x3F)
        | (1 << 8)
        | (7 << 17)
        | ((atom_op as u32 & 0xF) << 23)
        | (1 << 27);
    [pt_w0(0x9A8, dst, idx_reg), w1, w2, 0]
}

#[expect(
    clippy::too_many_arguments,
    reason = "test encoder mirrors all Ampere TEX instruction fields"
)]
const fn enc_tex_bindless_ur(
    dest: u8,
    dest_b: u8,
    src_a: u8,
    src_b: u8,
    handle_ur: u8,
    dim: u8,
    mask: u8,
    lod_mode: u8,
) -> [u32; 4] {
    // 0xF60 TEX bindless UR: handle_ur at 40..45 (w1[13:8]), scalar=1 at 60 (w1[28]),
    // dim at 61..63 (w1[31:29]), dest_b at 64..71, mask at 72..75, residency=7 at 81..83,
    // lod_mode at 87..89, bit 91=1
    let w1 = (src_b as u32)
        | ((handle_ur as u32 & 0x3F) << 8)
        | (1 << 28)
        | ((dim as u32 & 7) << 29);
    let w2 = (dest_b as u32)
        | ((mask as u32 & 0xF) << 8)
        | (7 << 17)
        | ((lod_mode as u32 & 7) << 23)
        | (1 << 27);
    [pt_w0(0xF60, dest, src_a), w1, w2, 0]
}

const fn enc_tld_bindless_ur(
    dest: u8,
    dest_b: u8,
    src_a: u8,
    src_b: u8,
    handle_ur: u8,
    dim: u8,
    mask: u8,
) -> [u32; 4] {
    // 0xF66 TLD bindless UR, lod_mode=1 (zero LOD)
    let w1 = (src_b as u32)
        | ((handle_ur as u32 & 0x3F) << 8)
        | (1 << 28)
        | ((dim as u32 & 7) << 29);
    let w2 = (dest_b as u32) | ((mask as u32 & 0xF) << 8) | (7 << 17) | (1 << 23) | (1 << 27);
    [pt_w0(0xF66, dest, src_a), w1, w2, 0]
}

const fn enc_lds(dst: u8, addr_reg: u8, off: u32) -> [u32; 4] {
    // 0x984 LDS B32 (type=4 at 73..75)
    let w1 = (off & 0xFF_FFFF) << 8;
    let w2 = 4 << 9;
    [pt_w0(0x984, dst, addr_reg), w1, w2, 0]
}

const fn enc_sts(addr_reg: u8, data_reg: u8, off: u32) -> [u32; 4] {
    // 0x388 STS B32
    let w1 = (data_reg as u32) | ((off & 0xFF_FFFF) << 8);
    let w2 = 4 << 9;
    [pt_w0(0x388, 0, addr_reg), w1, w2, 0]
}

const fn enc_atoms_iadd(dst: u8, addr_reg: u8, data_reg: u8) -> [u32; 4] {
    // 0x38C ATOMS U32 IAdd (atom_op=0 at 87..90)
    [pt_w0(0x38C, dst, addr_reg), data_reg as u32, 0, 0]
}

const fn enc_ldl(dst: u8, addr_reg: u8, off: u32) -> [u32; 4] {
    let w1 = (off & 0xFF_FFFF) << 8;
    let w2 = 4 << 9;
    [pt_w0(0x983, dst, addr_reg), w1, w2, 0]
}

const fn enc_stl(addr_reg: u8, data_reg: u8, off: u32) -> [u32; 4] {
    let w1 = (data_reg as u32) | ((off & 0xFF_FFFF) << 8);
    let w2 = 4 << 9;
    [pt_w0(0x387, 0, addr_reg), w1, w2, 0]
}

const fn enc_bar_sync() -> [u32; 4] {
    [pt_w0(0xB1D, 0, 0), 0, 0, 0]
}

const fn enc_membar(scope: u8) -> [u32; 4] {
    [pt_w0(0x992, 0, 0), 0, (scope as u32 & 7) << 12, 0]
}

const fn enc_suld_2d(dest: u8, coord_reg: u8, bank: u8, cbuf_off_words: u16, mask: u8) -> [u32; 4] {
    // 0xB97 SULD 2D (dim=3 at 61..63)
    let w1 = ((cbuf_off_words as u32 & 0x3FFF) << 8)
        | ((bank as u32 & 0x1F) << 22)
        | (3 << 29);
    let w2 = ((mask as u32 & 0xF) << 8) | (7 << 17);
    [pt_w0(0xB97, dest, coord_reg), w1, w2, 0]
}

const fn enc_sust_2d(
    coord_reg: u8,
    data_reg: u8,
    bank: u8,
    cbuf_off_words: u16,
    mask: u8,
) -> [u32; 4] {
    // 0xB9B SUST 2D (dim=3 at 61..63)
    let w1 = (data_reg as u32)
        | ((cbuf_off_words as u32 & 0x3FFF) << 8)
        | ((bank as u32 & 0x1F) << 22)
        | (3 << 29);
    let w2 = (mask as u32 & 0xF) << 8;
    [pt_w0(0xB9B, 0, coord_reg), w1, w2, 0]
}

fn build_ampere_stream(header: [u8; 80], insns: &[[u32; 4]]) -> Vec<u8> {
    let mut out = Vec::with_capacity(80usize.saturating_add(insns.len().saturating_mul(16)));
    out.extend_from_slice(&header);
    out.extend_from_slice(&pack_instructions(insns));
    out
}

#[test]
fn ampere_vertex_shader_root_tables_alu_and_uniform_datapath_validates_with_spirv_val() {
    let vs_hdr = MaxwellHeader::synthetic_vertex(&[(0, 0xF)], 0xF, &[(0, 0xF)]);
    let insns: &[[u32; 4]] = &[
        // Read Generic(0) xyzw -> R0..R3 and VertexIndex -> R4
        enc_ald(0, 0x80, 4),
        enc_ald(4, 0x2FC, 1),
        // Uniform datapath: UR0 = 16, UR1 = c[24][0x00] (Ampere NativeRootTables bank 24!),
        // UR2 = c[24][UR0 + 0x04] (UR-indexed dynamic cbuf load!), UIADD3 / UISETP / USEL
        enc_umov_imm(0, 16),
        enc_uldc(1, 24, 0x00, 4),
        enc_uldc_indexed(2, 0, 24, 0x04, 4),
        enc_uiadd3_imm(3, 1, 4, 2),
        enc_uisetp_imm(0, 3, 100, 1), // UP0 = UR3 < 100
        enc_usel_reg(4, 1, 2, 0),
        // Integer ALU: IADD3 with carry-out P0 + IADD3.X with carry-in P0, IMAD, LOP3, SHF
        enc_mov32i(5, 3),
        enc_iadd3_reg(6, 4, 5, 255, 0, false, 7),
        enc_iadd3_reg(7, 6, 5, 255, 7, true, 0),
        enc_imad_reg(8, 6, 5, 7),
        enc_lop3_reg(9, 8, 5, 4, 0x96), // A ^ B ^ C
        enc_shf_l_imm(10, 9, 2, 255, false),
        // Conversions & FP ALU: I2F, FFMA, MUFU (RCP/RSQ/SQRT/SIN/COS/EX2/LG2)
        [pt_w0(0x306, 11, 0), 10, (1 << 10) | (2 << 11) | (2 << 20), 0], // I2F.S32->F32 R11, R10
        enc_ffma_reg(0, 0, 11, 1, false),
        enc_mufu(1, 1, 4), // RCP
        enc_mufu(2, 2, 5), // RSQ
        enc_mufu(3, 3, 8), // SQRT
        enc_mufu(12, 0, 1), // SIN
        enc_mufu(13, 0, 0), // COS
        enc_mufu(14, 1, 2), // EX2
        enc_mufu(15, 2, 3), // LG2
        enc_ffma_reg(0, 12, 13, 0, true),
        // Write Position (0x70) and Generic(0) (0x80)
        enc_ast(0, 0x70, 4),
        enc_ast(12, 0x80, 4),
        enc_exit(),
    ];

    let stream = build_ampere_stream(vs_hdr, insns);
    let cfg = TranslateConfig::default();
    let res = translate_ampere_to_spirv(&stream, &cfg).expect("Ampere VS translation");
    assert_eq!(res.stage, ShaderStage::Vertex);
    assert!(
        res.resources
            .cbufs
            .iter()
            .any(|c| c.binding == 24 && c.descriptor_binding == cbuf_descriptor_binding(ShaderStage::Vertex, 24))
    );
    assert_ne!(res.resources.dynamic_cbuf_mask & (1u32 << 24), 0);
    assert_spirv_val_passes("ampere_vertex_root_tables", &res.spirv);

    // Also verify unified `translate_to_spirv` dispatcher with `ShaderIsa::Ampere`.
    let cfg_amp = TranslateConfig {
        isa: ShaderIsa::Ampere,
        ..TranslateConfig::default()
    };
    let res2 = translate_to_spirv(&stream, &cfg_amp).expect("translate_to_spirv Ampere");
    assert_eq!(res.spirv, res2.spirv);
    assert_eq!(res.cache_key, res2.cache_key);
}

#[test]
fn ampere_fragment_bindless_ur_tex_half_alu_bssy_bsync_bra_kill_validates_with_spirv_val() {
    let mut fs_hdr = MaxwellHeader::synthetic_fragment(
        &[(0, [PixelImap::Perspective; 4])],
        0x0000_000F,
        true,
    );
    // Enable ps_omap_depth (byte 76 bit 1)
    fs_hdr[76..80].copy_from_slice(&0x0000_0002u32.to_le_bytes());

    let insns: &[[u32; 4]] = &[
        // 0: IPA R0, attr0.x (0x80/4 = 32)
        enc_ipa(0, 32),
        // 1: IPA R1, attr0.y (0x84/4 = 33)
        enc_ipa(1, 33),
        // 2: ULDC UR4, c[25][0x10] (bindless texture handle in Ampere root table bank 25!)
        enc_uldc(4, 25, 0x10, 4),
        // 3: TEX R0..R3 (dest=0, dest_b=2) from UR4 (2D, mask=0xF, implicit LOD)
        enc_tex_bindless_ur(0, 2, 0, 1, 4, 1, 0xF, 0),
        // 4: Half-precision ALU: F2FP R8, R0, R1 -> HADD2 / HMUL2 / HFMA2 / HMNMX2
        [pt_w0(0x23E, 8, 0), 1, 0, 0], // F2FP.PACK_AB R8, R0, R1
        [pt_w0(0x230, 9, 8), 8, 0, 0], // HADD2 R9, R8, R8
        [pt_w0(0x232, 10, 9), 8, 0, 0], // HMUL2 R10, R9, R8
        [pt_w0(0x231, 11, 10), 8, 9, 0], // HFMA2 R11, R10, R8, R9
        // 8: F2I.S32 R12, R0 (RN) + FRND R13, R1 (FLOOR) + F2F.F16.F32 R14, R2
        [pt_w0(0x305, 12, 0), 0, (1 << 8) | (2 << 11) | (2 << 20), 0],
        [pt_w0(0x307, 13, 0), 1, (2 << 11) | (1 << 14) | (2 << 20), 0],
        [pt_w0(0x304, 14, 0), 2, (1 << 11) | (2 << 20), 0],
        // 11: FSETP.LT P0, R3, R13
        enc_fsetp_reg(0, 3, 13, 1),
        // 12: BSSY B0 -> index 18 (rel = (18 - 13) * 16 = +80)
        enc_bssy(0, 80),
        // 13: @P0 BRA -> index 16 (rel = (16 - 14) * 16 = +32)
        enc_bra(32, 0, false),
        // 14: Then arm: write alpha = 1.0, BSYNC B0
        enc_mov32i(3, 1.0f32.to_bits()),
        enc_bsync(0),
        // 16: Else arm: conditional KILL on @P0, BSYNC B0
        enc_kill(0, false),
        enc_bsync(0),
        // 18: Merge target: write FragDepth in R5 (rt0=R0..R3, sample_mask slot=R4, depth=R5)
        enc_mov32i(5, 0.5f32.to_bits()),
        // 19: EXIT
        enc_exit(),
    ];

    let stream = build_ampere_stream(fs_hdr, insns);
    let cfg = TranslateConfig::default();
    let res = translate_ampere_to_spirv(&stream, &cfg).expect("Ampere FS translation");
    assert_eq!(res.stage, ShaderStage::Fragment);
    assert!(res.resources.uses_discard);
    assert!(
        res.resources
            .textures_2d
            .iter()
            .any(|t| t.cbuf_binding == Some(25) && t.cbuf_byte_offset == 0x10)
    );
    assert_spirv_val_passes("ampere_fragment_bindless_bssy_kill", &res.spirv);
}

#[test]
fn ampere_compute_ldg_stg_atomg_lds_sts_ldl_stl_surface_and_loop_validates_with_spirv_val() {
    let insns: &[[u32; 4]] = &[
        // 0: S2R R0 = TID.X (33), S2UR UR6 = CTAID.X (37), R2UR UR7 = R0
        enc_s2r(0, 33),
        enc_s2ur(6, 37),
        enc_r2ur(7, 0),
        // 3: ULDC.64 UR0:UR1 = c[24][0x00] (SSBO 64-bit base pointer in bank 24!)
        enc_uldc(0, 24, 0x00, 5),
        // 4: R2 = R0 << 2 (byte offset), R10 = 0 (loop counter)
        enc_shf_l_imm(2, 0, 2, 255, false),
        enc_mov32i(10, 0),
        // 6: Loop header: LDG.E R4, [UR0 + R2 + 0] (UR0:UR1 provenance propagated across loop!)
        enc_ldg_uniform(4, 2, 0, 0, 4),
        // 7: R4 = R4 + R10
        enc_iadd3_reg(4, 4, 10, 255, 7, false, 7),
        // 8: STG.E [UR0 + R2 + 4], R4
        enc_stg_uniform(2, 4, 0, 4, 4),
        // 9: ATOMG.E.ADD R5, [UR0 + R2], R4
        enc_atomg_uniform(5, 2, 4, 0, 0),
        // 10: Shared memory STS / BAR.SYNC / LDS / ATOMS + MEMBAR
        enc_sts(2, 5, 0),
        enc_bar_sync(),
        enc_lds(6, 2, 0),
        enc_atoms_iadd(7, 2, 6),
        enc_membar(0),
        // 15: Local memory STL / LDL
        enc_stl(2, 7, 0),
        enc_ldl(8, 2, 0),
        // 17: Storage image SULD / SUST on bank 26
        enc_suld_2d(12, 0, 26, 0, 0xF),
        enc_sust_2d(0, 12, 26, 4, 0xF),
        // 19: WARPSYNC + DEPBAR + NOP
        enc_warpsync(),
        enc_depbar(),
        enc_nop(),
        // 22: R10 = R10 + 1; ISETP.LT P0, R10, 4; @P0 BRA -> index 6 (rel = (6 - 25) * 16 = -304)
        enc_iadd3_reg(10, 10, 8, 255, 7, false, 7),
        enc_isetp_imm(0, 10, 4, 1, false),
        enc_bra(-304, 0, false),
        // 25: EXIT
        enc_exit(),
    ];

    let code = pack_instructions(insns);
    let cfg = TranslateConfig {
        compute_local_size: [8, 8, 1],
        ..TranslateConfig::default()
    };
    let res = translate_ampere_compute_to_spirv(&code, 256, &cfg).expect("Ampere CS translation");
    assert_eq!(res.stage, ShaderStage::Compute);
    assert!(
        res.resources
            .ssbos
            .iter()
            .any(|s| s.cbuf_binding == 24 && s.cbuf_byte_offset == 0 && s.writable)
    );
    assert!(res.resources.shared_mem_words > 0);
    assert!(res.resources.local_mem_words > 0);
    assert_eq!(res.resources.storage_images.len(), 2);
    assert_spirv_val_passes("ampere_compute_mem_loop", &res.spirv);
}

#[test]
fn ampere_call_ret_subroutine_geometry_out_and_tld_validate_with_spirv_val() {
    // 1. Subroutine CALL + RET in Fragment shader + bindless TLD
    let fs_hdr = MaxwellHeader::synthetic_fragment(&[], 0x0000_000F, false);
    let fs_insns: &[[u32; 4]] = &[
        // 0: ULDC UR2, c[27][0x08]; MOV32I R0, 0; MOV32I R1, 0
        enc_uldc(2, 27, 0x08, 4),
        enc_mov32i(0, 0),
        enc_mov32i(1, 0),
        // 3: CALL -> index 5 (rel = (5 - 4) * 16 = +16)
        enc_call(16),
        // 4: EXIT
        enc_exit(),
        // 5: Subroutine: TLD R0..R3 from UR2, RET
        enc_tld_bindless_ur(0, 2, 0, 1, 2, 1, 0xF),
        enc_ret(),
    ];
    let fs_stream = build_ampere_stream(fs_hdr, fs_insns);
    let fs_res = translate_ampere_to_spirv(&fs_stream, &TranslateConfig::default())
        .expect("Ampere CALL/RET + TLD");
    assert_spirv_val_passes("ampere_call_ret_tld", &fs_res.spirv);

    // 2. Geometry shader with OUT.EMIT + OUT.CUT
    let gs_hdr = MaxwellHeader::synthetic_geometry(GeometryOutputTopology::TriangleStrip, 3, 1, 0xF);
    let gs_insns: &[[u32; 4]] = &[
        enc_mov32i(0, 0.0f32.to_bits()),
        enc_mov32i(1, 0.0f32.to_bits()),
        enc_mov32i(2, 0.0f32.to_bits()),
        enc_mov32i(3, 1.0f32.to_bits()),
        enc_ast(0, 0x70, 4),
        // OUT.EMIT.CUT (0x924: bits 78..79 = 3 -> w2[15:14] = 3)
        [pt_w0(0x924, 4, 255), 0, 3 << 14, 0],
        enc_exit(),
    ];
    let gs_stream = build_ampere_stream(gs_hdr, gs_insns);
    let gs_cfg = TranslateConfig {
        device_caps: viberden_shader::DeviceCaps {
            supports_geometry_shader: true,
            ..Default::default()
        },
        ..Default::default()
    };
    let gs_res = translate_ampere_to_spirv(&gs_stream, &gs_cfg).expect("Ampere GS OUT");
    assert_spirv_val_passes("ampere_geometry_out", &gs_res.spirv);
}

#[test]
fn ampere_unknown_opcode_policy_and_cache_key_separation() {
    let fs_hdr = MaxwellHeader::synthetic_fragment(&[], 0x0000_000F, false);
    // 0x0FF is an unimplemented/invalid Ampere 12-bit opcode
    let bad_insns: &[[u32; 4]] = &[[pt_w0(0x0FF, 0, 0), 0, 0, 0], enc_exit()];
    let stream = build_ampere_stream(fs_hdr, bad_insns);

    // Exact mode MUST fail closed with ShaderError::UnknownOpcode
    let exact_cfg = TranslateConfig::default();
    assert!(matches!(
        translate_ampere_to_spirv(&stream, &exact_cfg),
        Err(ShaderError::UnknownOpcode { offset: 0, .. })
    ));

    // ZeroNop mode mitigates and records counter
    let zeronop_cfg = TranslateConfig {
        unknown_opcode_policy: ShaderUnknownOpcodePolicy::ZeroNop,
        ..TranslateConfig::default()
    };
    let mitigated =
        translate_ampere_to_spirv(&stream, &zeronop_cfg).expect("ZeroNop mitigates unknown op");
    assert_eq!(mitigated.stats.unknown_opcodes_mitigated, 1);
    assert_spirv_val_passes("ampere_zeronop_mitigated", &mitigated.spirv);

    // Cache key MUST separate Maxwell vs Ampere for identical bytes
    let code = [0u8; 32];
    let cfg_maxwell = TranslateConfig::default();
    let cfg_ampere = TranslateConfig {
        isa: ShaderIsa::Ampere,
        ..TranslateConfig::default()
    };
    let k_maxwell =
        ShaderCacheKey::compute_for_config(&code, ShaderStage::Fragment, &fs_hdr, &cfg_maxwell);
    let k_ampere =
        ShaderCacheKey::compute_for_config(&code, ShaderStage::Fragment, &fs_hdr, &cfg_ampere);
    assert_ne!(k_maxwell, k_ampere);
}
