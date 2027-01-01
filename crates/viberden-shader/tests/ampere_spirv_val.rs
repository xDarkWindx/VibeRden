//! End-to-end Ampere `SM_86`/`SM_87` 128-bit SASS -> SSA IR -> SPIR-V 1.3 tests validated
//! against real `spirv-val`.

use std::env;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};

use viberden_shader::frontend::ampere::pack_instructions;
use viberden_shader::ir::{CmpOp, Inst, IrProgram, PointerArray, ValueId, pack_table_entry};
use viberden_shader::mesh::{MeshProgramState, attach_mesh_state};
use viberden_shader::{
    AtomicOp, BINDLESS_HEAP_PLACES_BINDING, BINDLESS_HEAP_SET, DeviceCaps, GeometryOutputTopology,
    MAXWELL_HEADER_BYTES, MaxwellHeader, PixelImap, ShaderCacheKey, ShaderError, ShaderIsa,
    ShaderStage, ShaderUnknownOpcodePolicy, TexTarget, TranslateConfig, attach_ampere_jump_tables,
    cbuf_descriptor_binding, discover_ampere_jump_tables, split_array_binding,
    ssbo_descriptor_binding, translate_ampere_compute_to_spirv, translate_ampere_to_spirv,
    translate_to_spirv, validate_spirv_structure,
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
    validate_spirv_structure(words).map_err(|e| format!("{label}: structural SPIR-V fail: {e}"))?;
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

const fn enc_iadd3_reg(
    dst: u8,
    a: u8,
    b: u8,
    c: u8,
    ovf0: u8,
    extended: bool,
    cin0: u8,
) -> [u32; 4] {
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
    // 0x819 SHF imm: type=1 (U64) at 73..74 (w2[10:9]), dst_high at 80 (w2[16])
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
    [
        pt_w0(0x287, udst & 0x3F, ua & 0x3F),
        ub as u32 & 0x3F,
        w2,
        0,
    ]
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

const fn enc_ldg_uniform(
    dst: u8,
    idx_reg: u8,
    base_ur: u8,
    offset24: i32,
    mem_type: u8,
) -> [u32; 4] {
    // 0x981 LDG uniform: uniform at 32..37, offset at 40..63, uniform_pair=1 at 72, type at 73..75,
    // residency=7 at 81..83, use_uniform=1 at 91
    let off = (offset24.cast_unsigned()) & 0xFF_FFFF;
    let w1 = (base_ur as u32 & 0x3F) | (off << 8);
    let w2 = (1 << 8) | ((mem_type as u32 & 7) << 9) | (7 << 17) | (1 << 27);
    [pt_w0(0x981, dst, idx_reg), w1, w2, 0]
}

const fn enc_stg_uniform(
    idx_reg: u8,
    data_reg: u8,
    base_ur: u8,
    offset24: i32,
    mem_type: u8,
) -> [u32; 4] {
    // 0x986 STG uniform: data at 32..39, offset at 40..63, uniform at 64..69, uniform_pair=1 at 72,
    // type at 73..75, use_uniform=1 at 91
    let off = (offset24.cast_unsigned()) & 0xFF_FFFF;
    let w1 = (data_reg as u32) | (off << 8);
    let w2 = (base_ur as u32 & 0x3F) | (1 << 8) | ((mem_type as u32 & 7) << 9) | (1 << 27);
    [pt_w0(0x986, 0, idx_reg), w1, w2, 0]
}

const fn enc_atomg_uniform(
    dst: u8,
    idx_reg: u8,
    data_reg: u8,
    base_ur: u8,
    atom_op: u8,
) -> [u32; 4] {
    // 0x9A8 ATOMG uniform: type=0 (U32), pred_out=7 at 81..83, atom_op at 87..90, use_uniform=1 at 91
    let w1 = data_reg as u32;
    let w2 =
        (base_ur as u32 & 0x3F) | (1 << 8) | (7 << 17) | ((atom_op as u32 & 0xF) << 23) | (1 << 27);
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
    let w1 =
        (src_b as u32) | ((handle_ur as u32 & 0x3F) << 8) | (1 << 28) | ((dim as u32 & 7) << 29);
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
    let w1 =
        (src_b as u32) | ((handle_ur as u32 & 0x3F) << 8) | (1 << 28) | ((dim as u32 & 7) << 29);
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
    let w1 = ((cbuf_off_words as u32 & 0x3FFF) << 8) | ((bank as u32 & 0x1F) << 22) | (3 << 29);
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
        [
            pt_w0(0x306, 11, 0),
            10,
            (1 << 10) | (2 << 11) | (2 << 20),
            0,
        ], // I2F.S32->F32 R11, R10
        enc_ffma_reg(0, 0, 11, 1, false),
        enc_mufu(1, 1, 4),  // RCP
        enc_mufu(2, 2, 5),  // RSQ
        enc_mufu(3, 3, 8),  // SQRT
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
    assert!(res.resources.cbufs.iter().any(|c| c.binding == 24
        && c.descriptor_binding == cbuf_descriptor_binding(ShaderStage::Vertex, 24)));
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
    let mut fs_hdr =
        MaxwellHeader::synthetic_fragment(&[(0, [PixelImap::Perspective; 4])], 0x0000_000F, true);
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
        [pt_w0(0x23E, 8, 0), 1, 0, 0],   // F2FP.PACK_AB R8, R0, R1
        [pt_w0(0x230, 9, 8), 8, 0, 0],   // HADD2 R9, R8, R8
        [pt_w0(0x232, 10, 9), 8, 0, 0],  // HMUL2 R10, R9, R8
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
fn ampere_fragment_scalar_gpr_bindless_tex_reads_handle_after_b_group() {
    // FE fs_846d8b433d35323d @0xc7d0: scalar `TEX.B` cube with A=R34, B=R32. The coordinates are
    // R34, R35, R32 and the handle is the register after the B group (R33, loaded by LDC).
    let fs_hdr =
        MaxwellHeader::synthetic_fragment(&[(0, [PixelImap::Perspective; 4])], 0x0000_000F, true);
    let insns: &[[u32; 4]] = &[
        enc_ipa(34, 32),
        enc_ipa(35, 33),
        enc_ipa(32, 34),
        // LDC R33, c[9][0x340] (the game's word with Ra = RZ so the offset is static).
        [0xFF21_7B82, 0x0240_D000, 0x0000_0800, 0x000E_2400],
        // TEX.B.SCR (scalar, register handle, cube, mask=xyz) R44 / R33 from R34, R32: game word.
        [0x222C_7361, 0x7800_0020, 0x049E_0721, 0x001F_4A00],
        enc_mov32i(0, 0),
        enc_mov32i(1, 0),
        enc_mov32i(2, 0),
        enc_mov32i(3, 0),
        enc_exit(),
    ];
    let stream = build_ampere_stream(fs_hdr, insns);
    let res = translate_ampere_to_spirv(&stream, &TranslateConfig::default())
        .expect("scalar GPR-bindless TEX must resolve its handle register");
    assert!(
        res.resources
            .textures_2d
            .iter()
            .any(|t| t.cbuf_binding == Some(9) && t.cbuf_byte_offset == 0x340),
        "textures={:?}",
        res.resources.textures_2d
    );
    assert_spirv_val_passes("ampere_fragment_scalar_gpr_bindless_tex", &res.spirv);
}

#[test]
fn ampere_fragment_vector_gpr_bindless_tex_reads_handle_before_lod() {
    // FE fs_846d8b433d35323d @0xc7e0: vector `TEX.B` (3D, explicit LOD) with coordinates R28..R30.
    // The operand list after the coordinates is the handle (R36 = B) and then the LOD (R37).
    let fs_hdr =
        MaxwellHeader::synthetic_fragment(&[(0, [PixelImap::Perspective; 4])], 0x0000_000F, true);
    let insns: &[[u32; 4]] = &[
        enc_ipa(28, 32),
        enc_ipa(29, 33),
        enc_ipa(30, 34),
        // LDC R36, c[9][0x300] (the game's word with Ra = RZ so the offset is static).
        [0xFF24_7B82, 0x0240_C000, 0x0000_0800, 0x000E_2400],
        enc_mov32i(37, 0),
        // TEX.B (vector, register handle, explicit LOD) R28 / R36 from R28: game words.
        [0x1C1C_7361, 0x6800_0024, 0x059E_071E, 0x0021_4200],
        enc_mov32i(0, 0),
        enc_mov32i(1, 0),
        enc_mov32i(2, 0),
        enc_mov32i(3, 0),
        enc_exit(),
    ];
    let stream = build_ampere_stream(fs_hdr, insns);
    let res = translate_ampere_to_spirv(&stream, &TranslateConfig::default())
        .expect("vector GPR-bindless TEX must take its handle from B");
    assert!(
        res.resources
            .textures_2d
            .iter()
            .any(|t| t.cbuf_binding == Some(9) && t.cbuf_byte_offset == 0x300),
        "textures={:?}",
        res.resources.textures_2d
    );
    assert_spirv_val_passes("ampere_fragment_vector_gpr_bindless_tex", &res.spirv);
}

fn heap_config() -> TranslateConfig {
    let mut device_caps = TranslateConfig::default().device_caps;
    device_caps.supports_bindless_texture_heap = true;
    TranslateConfig {
        device_caps,
        ..TranslateConfig::default()
    }
}

/// The operands of every instruction `op`, the result type and id included.
fn operands(spirv: &[u32], op: u16) -> Vec<&[u32]> {
    let mut found = Vec::new();
    let (_, mut left) = spirv.split_at(5);
    while let [first, ..] = *left {
        let (instruction, rest) = left.split_at((first >> 16) as usize);
        left = rest;
        if first & 0xFFFF == u32::from(op) {
            found.extend(instruction.get(1..));
        }
    }
    found
}

#[test]
fn ampere_fragment_dynamic_cbuf_handle_reads_through_bindless_heap() {
    const DECORATE: u16 = 71;
    const ACCESS_CHAIN: u16 = 65;
    const LOAD: u16 = 61;
    const ARRAY_LENGTH: u16 = 68;
    const SUB: u16 = 130;
    const EXT_INST: u16 = 12;
    // FE fs_846d8b433d35323d @0xc7e0 with its real handle load `LDC R36, c[9][R39 + 0x300]`: the
    // offset is a register, so the handle is not one cbuf word and is read through the heap.
    let fs_hdr =
        MaxwellHeader::synthetic_fragment(&[(0, [PixelImap::Perspective; 4])], 0x0000_000F, true);
    let insns: &[[u32; 4]] = &[
        enc_ipa(28, 32),
        enc_ipa(29, 33),
        enc_ipa(30, 34),
        enc_ipa(39, 35),
        // LDC R36, c[9][R39 + 0x300]
        [0x2724_7B82, 0x0240_C000, 0x0000_0800, 0x000E_2400],
        enc_mov32i(37, 0),
        // TEX.B (vector, register handle, explicit LOD) R28 / R36 from R28: game words.
        [0x1C1C_7361, 0x6800_0024, 0x059E_071E, 0x0021_4200],
        enc_mov32i(0, 0),
        enc_mov32i(1, 0),
        enc_mov32i(2, 0),
        enc_mov32i(3, 0),
        enc_exit(),
    ];
    let stream = build_ampere_stream(fs_hdr, insns);
    let res = translate_ampere_to_spirv(&stream, &heap_config())
        .expect("a dynamic cbuf handle must read through the bindless heap");
    assert_eq!(res.resources.textures_2d, []);
    assert_eq!(
        res.resources.bindless_heap_bindings,
        1 << TexTarget::ColorCube.heap_binding().unwrap()
    );
    assert_spirv_val_passes("ampere_fragment_dynamic_cbuf_handle_heap", &res.spirv);

    // The image comes from the place that the buffer gives for the slot, whose last word serves
    // every slot past the end.
    let variable = |binding: u32| {
        let has = |what: &[u32]| operands(&res.spirv, DECORATE).contains(&what);
        (0..res.spirv[3])
            .find(|&id| has(&[id, 34, BINDLESS_HEAP_SET]) && has(&[id, 33, binding]))
            .unwrap()
    };
    let result = |op: u16, id: u32| {
        let of = |line: &&[u32]| line[1] == id;
        operands(&res.spirv, op).into_iter().find(of).unwrap()
    };
    let chains = operands(&res.spirv, ACCESS_CHAIN);
    let index_into = |variable: u32| {
        let of = |line: &&&[u32]| line[2] == variable;
        *chains.iter().find(of).unwrap().last().unwrap()
    };
    let images = variable(TexTarget::ColorCube.heap_binding().unwrap());
    let places = variable(BINDLESS_HEAP_PLACES_BINDING);
    let place = result(LOAD, index_into(images));
    assert_eq!(result(ACCESS_CHAIN, place[2])[2], places);
    let clamped = result(EXT_INST, index_into(places));
    let last = result(SUB, clamped[5]);
    assert_eq!(result(ARRAY_LENGTH, last[2])[2..], [places, 0]);
    assert!(
        translate_ampere_to_spirv(&stream, &TranslateConfig::default()).is_err(),
        "without the heap the untraceable handle must still fail closed"
    );
}

#[test]
fn ampere_fragment_scalar_bindless_tex_with_offset_takes_offset_after_handle() {
    // FE fs_846d8b433d35323d @0x9b20: scalar 2D `TEX.B` with a texel offset. The operand list is
    // x,y = R28,R29 (A), the handle R30 (B) and then the offset R31.
    let fs_hdr =
        MaxwellHeader::synthetic_fragment(&[(0, [PixelImap::Perspective; 4])], 0x0000_000F, true);
    let insns: &[[u32; 4]] = &[
        enc_ipa(28, 32),
        enc_ipa(29, 33),
        enc_ipa(30, 34),
        enc_mov32i(31, 0x0000_0011),
        // TEX.B R30 / R30 from R28: game words.
        [0x1C1E_7361, 0x3800_001E, 0x041E_11FF, 0x000F_4200],
        enc_mov32i(0, 0),
        enc_mov32i(1, 0),
        enc_mov32i(2, 0),
        enc_mov32i(3, 0),
        enc_exit(),
    ];
    let stream = build_ampere_stream(fs_hdr, insns);
    let res = translate_ampere_to_spirv(&stream, &heap_config())
        .expect("the texel offset follows the handle");
    assert_eq!(
        res.resources.bindless_heap_bindings,
        1 << TexTarget::Color2D.heap_binding().unwrap()
    );
    assert_spirv_val_passes("ampere_fragment_scalar_bindless_tex_offset", &res.spirv);
}

#[test]
fn ampere_fragment_predicated_demote_kill_branches_to_merge() {
    // FE fs_e605cb426dbd4953: a predicated KILL lowered as demote must still leave its then-block
    // with a branch, because OpDemoteToHelperInvocation is not a block terminator.
    let fs_hdr =
        MaxwellHeader::synthetic_fragment(&[(0, [PixelImap::Perspective; 4])], 0x0000_000F, true);
    let insns: &[[u32; 4]] = &[
        enc_ipa(0, 32),
        enc_ipa(1, 33),
        enc_fsetp_reg(0, 0, 1, 1),
        enc_kill(0, false),
        enc_mov32i(2, 0),
        enc_mov32i(3, 0),
        enc_exit(),
    ];
    let stream = build_ampere_stream(fs_hdr, insns);
    let mut device_caps = TranslateConfig::default().device_caps;
    device_caps.supports_demote_to_helper_invocation = true;
    let cfg = TranslateConfig {
        demote_to_helper_invocation: true,
        device_caps,
        ..TranslateConfig::default()
    };
    let res = translate_ampere_to_spirv(&stream, &cfg).expect("demoted KILL must translate");
    assert!(res.resources.uses_discard);
    assert_spirv_val_passes("ampere_fragment_predicated_demote_kill", &res.spirv);
}

#[test]
fn ampere_compute_ldg_stg_atomg_lds_sts_ldl_stl_surface_and_loop_validates_with_spirv_val() {
    let mut barrier_under_p0 = enc_bar_sync();
    barrier_under_p0[0] &= !0xF000;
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
        // 25: @P0 BAR.SYNC, EXIT
        barrier_under_p0,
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
fn ampere_compute_register_indexed_shared_memory_spans_declared_launch_size() {
    // STS/LDS [R2] with R2 = TID.X << 2: the static scan sees no offset, so only the launch's
    // declared shared size can cover these accesses (the FE upscaler stages ~10 KiB this way).
    let code = pack_instructions(&[
        enc_s2r(0, 33),
        enc_shf_l_imm(2, 0, 2, 255, false),
        enc_sts(2, 0, 0),
        enc_lds(6, 2, 0),
        enc_exit(),
    ]);
    let declared = TranslateConfig {
        compute_local_size: [256, 1, 1],
        compute_shared_memory_bytes: 0x2A00,
        ..TranslateConfig::default()
    };
    let res = translate_ampere_compute_to_spirv(&code, 0, &declared).expect("declared shared CS");
    assert_eq!(res.resources.shared_mem_words, 0x2A00 / 4);
    assert_spirv_val_passes("ampere_compute_declared_shared", &res.spirv);

    let undeclared = TranslateConfig {
        compute_shared_memory_bytes: 0,
        ..declared
    };
    let res_floor =
        translate_ampere_compute_to_spirv(&code, 0, &undeclared).expect("undeclared shared CS");
    assert_eq!(res_floor.resources.shared_mem_words, 256);
    assert_ne!(res.cache_key, res_floor.cache_key);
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
    let gs_hdr =
        MaxwellHeader::synthetic_geometry(GeometryOutputTopology::TriangleStrip, 3, 1, 0xF);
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

    // UnknownOpcode Display preserves backward-compatible prefix while surfacing op12
    let err = translate_ampere_to_spirv(&stream, &exact_cfg).unwrap_err();
    let msg = err.to_string();
    assert!(msg.contains("unknown Maxwell opcode"), "got: {msg}");
    assert!(msg.contains("op12=0x0ff"), "got: {msg}");
}

// ---- Probe #25 Ampere gap tests: LDSM, MOVM, LDGSTS, BPT.TRAP, F2I (all widths), BRX/BRXU, TXQ.B ----

const fn enc_ldsm(
    dst: u8,
    addr_reg: u8,
    uniform_reg: Option<u8>,
    offset: u32,
    count_select: u32,
    transpose: bool,
    pred: u8,
) -> [u32; 4] {
    let ureg = match uniform_reg {
        Some(u) => u as u32 & 0x3F,
        None => 0,
    };
    let w1 = ureg | ((offset & 0x00FF_FFFF) << 8);
    let w2 = ((count_select & 3) << 8)
        | ((transpose as u32) << 14)
        | ((uniform_reg.is_some() as u32) << 27);
    [w0(0x83B, pred, false, dst, addr_reg), w1, w2, 0]
}

const fn enc_movm(dst: u8, src: u8) -> [u32; 4] {
    [pt_w0(0x23A, dst, src), 0, 0, 0]
}

#[expect(
    clippy::too_many_arguments,
    reason = "test encoder mirrors all Ampere LDGSTS instruction fields"
)]
const fn enc_ldgsts(
    shared_reg: u8,
    global_reg: u8,
    global_imm12: i16,
    shared_off_16b: i16,
    width_code: u32,
    enable_pred: u8,
    enable_neg: bool,
    promoted: bool,
) -> [u32; 4] {
    let g_imm = (global_imm12.cast_unsigned() as u32) & 0xFFF;
    let s_imm = (shared_off_16b.cast_unsigned() as u32) & 0xFFFF;
    let w1 = g_imm | (s_imm << 16);
    let w2 = if promoted {
        0x0810_0140
            | ((width_code & 7) << 9)
            | (1 << 12)
            | (((enable_pred as u32) & 7) << 23)
            | ((enable_neg as u32) << 26)
    } else {
        0x0C10_0000
            | ((width_code & 7) << 9)
            | (1 << 12)
            | ((enable_neg as u32) << 6)
            | (((enable_pred as u32) & 7) << 23)
    };
    [pt_w0(0xFAE, shared_reg, global_reg), w1, w2, 0]
}

const fn enc_bpt_trap(pred: u8, neg: bool) -> [u32; 4] {
    // Matches live Probe #25 encoding 0x00000004_0000795c (with w2 = 0x00300000).
    [w0(0x95C, pred, neg, 0, 0), 4, 0x0030_0000, 0]
}

#[expect(
    clippy::too_many_arguments,
    reason = "test encoder mirrors all Ampere F2I register instruction fields"
)]
const fn enc_f2i_reg(
    op12: u32,
    dst: u8,
    src_reg: u8,
    dst_signed: bool,
    dst_size: u32,
    rounding: u32,
    src_size: u32,
    high_half: bool,
) -> [u32; 4] {
    let w1 = (src_reg as u32) | ((high_half as u32) << 28);
    let w2 = (dst_signed as u32) << 8
        | ((dst_size & 3) << 11)
        | ((rounding & 3) << 14)
        | (1 << 16)
        | ((src_size & 3) << 20);
    [pt_w0(op12, dst, 0), w1, w2, 0]
}

#[expect(
    clippy::too_many_arguments,
    reason = "test encoder mirrors all Ampere F2I cbuf instruction fields"
)]
const fn enc_f2i_cbuf(
    op12: u32,
    dst: u8,
    bank: u32,
    byte_off: u32,
    dst_signed: bool,
    dst_size: u32,
    rounding: u32,
    src_size: u32,
) -> [u32; 4] {
    let w1 = ((byte_off & 0xFFFF) << 6) | ((bank & 0x1F) << 22);
    let w2 = (dst_signed as u32) << 8
        | ((dst_size & 3) << 11)
        | ((rounding & 3) << 14)
        | (1 << 16)
        | ((src_size & 3) << 20);
    [pt_w0(op12, dst, 0), w1, w2, 0]
}

const fn enc_imnmx_imm(dst: u8, src: u8, imm: u32) -> [u32; 4] {
    [pt_w0(0x817, dst, src), imm, 7 << 23, 0]
}

const fn enc_imad_imm(dst: u8, src: u8, imm: u32) -> [u32; 4] {
    [pt_w0(0x824, dst, src), imm, 0x078E_00FF, 0]
}

const fn enc_ldc(dst: u8, offset_reg: u8, bank: u32, byte_off: u32) -> [u32; 4] {
    let w1 = ((byte_off & 0xFFFF) << 6) | ((bank & 0x1F) << 22);
    [pt_w0(0xB82, dst, offset_reg), w1, 4 << 9, 0]
}

const fn enc_brx(reg: u8, rel_bytes: i64) -> [u32; 4] {
    let raw = rel_bytes.cast_unsigned();
    let lo_bytes = raw.to_le_bytes();
    let w1 = u32::from_le_bytes([lo_bytes[0], lo_bytes[1], lo_bytes[2], lo_bytes[3]]) & !3u32;
    let hi = u32::from_le_bytes([lo_bytes[4], lo_bytes[5], lo_bytes[6], lo_bytes[7]]);
    let w2 = (hi & 0x3_FFFF) | (7 << 23);
    [pt_w0(0x949, 0, reg), w1, w2, 0]
}

const fn enc_brxu(ureg: u8, rel_bytes: i64) -> [u32; 4] {
    let raw = rel_bytes.cast_unsigned();
    let lo_bytes = raw.to_le_bytes();
    let w1 = u32::from_le_bytes([lo_bytes[0], lo_bytes[1], lo_bytes[2], lo_bytes[3]]) & !3u32;
    let hi = u32::from_le_bytes([lo_bytes[4], lo_bytes[5], lo_bytes[6], lo_bytes[7]]);
    let w2 = (hi & 0x3_FFFF) | (7 << 23) | (1 << 27);
    [pt_w0(0x958, 0, ureg & 0x3F), w1, w2, 0]
}

const fn enc_uisetp_lt_imm(dst_up: u8, src_ur: u8, imm: u32) -> [u32; 4] {
    // UISETP.LT.U32 dst_up, UPT, src_ur, imm, UPT
    let w2 = (1 << 12) | ((dst_up as u32 & 7) << 17) | (7 << 20) | (7 << 23) | (1 << 27);
    [pt_w0(0x88C, 0, src_ur & 0x3F), imm, w2, 0]
}

const fn enc_usel_imm(dst_ur: u8, src_ur: u8, imm: u32, cond_up: u8) -> [u32; 4] {
    let w2 = (((cond_up as u32) & 7) << 23) | (1 << 27);
    [pt_w0(0x887, dst_ur & 0x3F, src_ur & 0x3F), imm, w2, 0]
}

const fn enc_ushf_l_imm(dst_ur: u8, src_ur: u8, shift: u32) -> [u32; 4] {
    [
        pt_w0(0x899, dst_ur & 0x3F, src_ur & 0x3F),
        shift,
        0x0800_063F,
        0,
    ]
}

const fn enc_txq_bindless(dst: u8, src_pair: u8, mask: u32) -> [u32; 4] {
    [
        pt_w0(0x370, dst, src_pair),
        0x0800_0000,
        0xFF | ((mask & 0xF) << 8),
        0,
    ]
}

#[test]
fn ampere_ldsm_movm_and_ldgsts_compute_validate_with_spirv_val() {
    let insns: &[[u32; 4]] = &[
        // Global SSBO base pointer in UR4:UR5 -> R4:R5 (via c[24][0x00])
        enc_uldc(4, 24, 0x00, 5),
        [pt_w0(0xC02, 4, 0), 4, (0xF << 8) | (1 << 27), 0],
        [pt_w0(0xC02, 5, 0), 5, (0xF << 8) | (1 << 27), 0],
        // Uniform shared offset UR6 = 0x10
        enc_umov_imm(6, 0x10),
        // Shared base R2 = TID.X * 16
        enc_s2r(2, 33),
        enc_shf_l_imm(2, 2, 4, 255, false),
        // Dynamic enable predicate P0 = (R2 < 256)
        enc_isetp_imm(0, 2, 256, 1, false),
        // LDGSTS.E.BYPASS.128 descriptor form with dynamic predicate P0
        enc_ldgsts(2, 4, 16, 1, 6, 0, false, false),
        // LDGSTS.E.BYPASS.64 promoted form with PT
        enc_ldgsts(2, 4, -16, 2, 5, 7, false, true),
        // LDGSTS.E.BYPASS.32 always-disabled (!PT) zero-fill path
        enc_ldgsts(2, 4, 0, 3, 4, 7, true, false),
        enc_bar_sync(),
        // LDSM.16.M88.1 (1 matrix, normal)
        enc_ldsm(8, 2, None, 0, 0, false, 7),
        // LDSM.16.M88.2 (2 matrices, normal)
        enc_ldsm(10, 2, None, 0x20, 1, false, 7),
        // LDSM.16.M88.4.T (4 matrices, transposed + uniform offset UR6)
        enc_ldsm(12, 2, Some(6), 0x40, 2, true, 7),
        // MOVM.16.MT88
        enc_movm(16, 8),
        // Store result to SSBO
        enc_stg_uniform(255, 16, 4, 0, 4),
        enc_exit(),
    ];
    let code = pack_instructions(insns);
    let cfg = TranslateConfig {
        compute_local_size: [32, 1, 1],
        ..TranslateConfig::default()
    };
    let res = translate_ampere_compute_to_spirv(&code, 0, &cfg).expect("LDSM/MOVM/LDGSTS CS");
    assert!(res.resources.shared_mem_words > 0);
    assert!(
        res.resources
            .ssbos
            .iter()
            .any(|s| s.cbuf_binding == 24 && s.cbuf_byte_offset == 0 && s.writable)
    );
    assert_spirv_val_passes("ampere_ldsm_movm_ldgsts", &res.spirv);

    // Fail-closed: predicated LDSM must be rejected
    let pred_ldsm = pack_instructions(&[enc_ldsm(8, 2, None, 0, 1, false, 0), enc_exit()]);
    assert!(matches!(
        translate_ampere_compute_to_spirv(&pred_ldsm, 0, &cfg),
        Err(ShaderError::UnsupportedFeature { offset: 0, .. })
    ));

    // Fail-closed: misaligned LDGSTS global address pair must be rejected
    let bad_ldgsts = pack_instructions(&[enc_ldgsts(2, 3, 0, 0, 6, 7, false, false), enc_exit()]);
    assert!(matches!(
        translate_ampere_compute_to_spirv(&bad_ldgsts, 0, &cfg),
        Err(ShaderError::UnsupportedFeature { offset: 0, .. })
    ));
}

#[test]
fn ampere_bpt_trap_guarded_and_predicated_validate_with_spirv_val() {
    let insns: &[[u32; 4]] = &[
        // 0: ULDC.64 UR4:UR5, c[24][0x00]
        enc_uldc(4, 24, 0x00, 5),
        // 1: S2R R0, TID.X
        enc_s2r(0, 33),
        // 2: ISETP.LT.U32 P0, R0, 64
        enc_isetp_imm(0, 0, 64, 1, false),
        // 3: @P0 BRA safe (index 5 -> rel = +16)
        enc_bra(16, 0, false),
        // 4: BPT.TRAP (exact Probe #25 word 0x00000004_0000795C)
        enc_bpt_trap(7, false),
        // 5 (safe): ISETP.EQ.U32 P1, R0, 63
        enc_isetp_imm(1, 0, 63, 2, false),
        // 6: @P1 BPT.TRAP (predicated trap)
        enc_bpt_trap(1, false),
        // 7: STG [UR4 + 0], R0
        enc_stg_uniform(255, 0, 4, 0, 4),
        // 8: EXIT
        enc_exit(),
    ];
    let code = pack_instructions(insns);
    let cfg = TranslateConfig {
        compute_local_size: [64, 1, 1],
        ..TranslateConfig::default()
    };
    let res = translate_ampere_compute_to_spirv(&code, 0, &cfg).expect("BPT.TRAP compute");
    assert_spirv_val_passes("ampere_bpt_trap", &res.spirv);

    // Fail-closed: non-TRAP BPT mode (w1 != 4) must be rejected
    let bad_bpt = pack_instructions(&[[pt_w0(0x95C, 0, 0), 1, 0, 0], enc_exit()]);
    assert!(matches!(
        translate_ampere_compute_to_spirv(&bad_bpt, 0, &cfg),
        Err(ShaderError::UnsupportedFeature { offset: 0, .. })
    ));
}

#[test]
fn ampere_f2i_all_source_and_destination_widths_validate_with_spirv_val() {
    let fs_hdr = MaxwellHeader::synthetic_fragment(&[], 0x0000_000F, false);
    let insns: &[[u32; 4]] = &[
        // Seed F16, F32, and F64 source values
        enc_mov32i(2, 0x3C00_4000), // packed F16 (2.0, 1.0)
        enc_mov32i(3, 123.75f32.to_bits()),
        enc_mov32i(4, 0x0000_0000), // F64 low (42.5 = 0x40454000_00000000)
        enc_mov32i(5, 0x4045_4000), // F64 high
        enc_umov_imm(2, 99.5f32.to_bits()),
        // F16 -> S8, U8, S16, U16, S32, U32, S64, U64
        enc_f2i_reg(0x305, 6, 2, true, 0, 0, 1, false),
        enc_f2i_reg(0x305, 7, 2, false, 0, 1, 1, true),
        enc_f2i_reg(0x305, 8, 2, true, 1, 2, 1, false),
        enc_f2i_reg(0x305, 9, 2, false, 1, 3, 1, true),
        enc_f2i_reg(0x305, 10, 2, true, 2, 0, 1, false),
        enc_f2i_reg(0x305, 11, 2, false, 2, 3, 1, true),
        enc_f2i_reg(0x311, 12, 2, true, 3, 3, 1, false),
        enc_f2i_reg(0x311, 14, 2, false, 3, 3, 1, true),
        // F32 -> S8, U8, S16, U16, S32, U32, S64, U64 (incl. exact 0x311 F2I.FTZ.U64.TRUNC w2=0x0021D800)
        enc_f2i_reg(0x305, 16, 3, true, 0, 0, 2, false),
        enc_f2i_reg(0x305, 17, 3, false, 0, 1, 2, false),
        enc_f2i_reg(0x305, 18, 3, true, 1, 2, 2, false),
        enc_f2i_reg(0x305, 19, 3, false, 1, 3, 2, false),
        enc_f2i_reg(0x305, 20, 3, true, 2, 0, 2, false),
        enc_f2i_reg(0x305, 21, 3, false, 2, 3, 2, false),
        enc_f2i_reg(0x311, 22, 3, true, 3, 3, 2, false),
        [pt_w0(0x311, 24, 0), 3, 0x0021_D800, 0],
        // F64 (reg pair & cbuf pair) -> S32, U32, S64, U64
        enc_f2i_reg(0x311, 26, 4, true, 2, 3, 3, false),
        enc_f2i_reg(0x311, 27, 4, false, 2, 0, 3, false),
        enc_f2i_reg(0x311, 28, 4, true, 3, 1, 3, false),
        enc_f2i_cbuf(0xB11, 30, 0, 0x10, false, 3, 3, 3),
        // Uniform UF2I (0x25C): F32 -> U32 and F32 -> S64
        enc_f2i_reg(0x25C, 4, 2, false, 2, 3, 2, false),
        enc_f2i_reg(0x25C, 6, 2, true, 3, 3, 2, false),
        // Write combined outputs to RT0
        [pt_w0(0x202, 0, 0), 24, 0xF << 8, 0],
        [pt_w0(0x202, 1, 0), 25, 0xF << 8, 0],
        [pt_w0(0x202, 2, 0), 28, 0xF << 8, 0],
        [pt_w0(0x202, 3, 0), 30, 0xF << 8, 0],
        enc_exit(),
    ];
    let stream = build_ampere_stream(fs_hdr, insns);
    let res =
        translate_ampere_to_spirv(&stream, &TranslateConfig::default()).expect("F2I all widths");
    assert_spirv_val_passes("ampere_f2i_all_widths", &res.spirv);

    // Fail-closed: unaligned 64-bit F2I destination must be rejected
    let bad = build_ampere_stream(
        fs_hdr,
        &[enc_f2i_reg(0x311, 3, 2, false, 3, 3, 2, false), enc_exit()],
    );
    assert!(matches!(
        translate_ampere_to_spirv(&bad, &TranslateConfig::default()),
        Err(ShaderError::UnsupportedFeature { offset: 0, .. })
    ));
}

#[test]
fn ampere_brx_and_brxu_jump_tables_validate_with_spirv_val() {
    let fs_hdr = MaxwellHeader::synthetic_fragment(&[], 0x0000_000F, false);

    // Pattern A: IMNMX + BSSY + SHF.L 2 + LDC c[1][R6 + 0x20] + self-relative BRX (Fire Emblem pattern)
    // Instruction indices:
    //  0 (0x00): LDC R4, c[0][0x00] (selector)
    //  1 (0x10): IMNMX R4, R4, 3, PT (4 entries: 0..=3)
    //  2 (0x20): BSSY B0 -> idx 14 (0xE0): rel = 0xE0 - 0x30 = +0xB0
    //  3 (0x30): SHF.L R6, R4, 2, RZ
    //  4 (0x40): LDC R4, c[1][R6 + 0x20]
    //  5 (0x50): BRX R4, -0x60  (0x50 + 0x10 - 0x60 == 0 => absolute byte offsets!)
    //  6 (0x60): Case 0: MOV32I R0, 1.0; BRA -> idx 13 (0xD0)
    //  8 (0x80): Case 1: MOV32I R0, 2.0; BRA -> idx 13 (0xD0)
    // 10 (0xA0): Case 2: MOV32I R0, 3.0; BRA -> idx 13 (0xD0)
    // 12 (0xC0): Case 3: MOV32I R0, 4.0 (falls through to BSYNC)
    // 13 (0xD0): BSYNC B0
    // 14 (0xE0): MOV32I R1..R3, EXIT
    let insns_a: &[[u32; 4]] = &[
        enc_ldc(4, 255, 0, 0x00),
        enc_imnmx_imm(4, 4, 3),
        enc_bssy(0, 0xB0),
        enc_shf_l_imm(6, 4, 2, 255, false),
        enc_ldc(4, 6, 1, 0x20),
        enc_brx(4, -0x60),
        enc_mov32i(0, 1.0f32.to_bits()),
        enc_bra(0x50, 7, false),
        enc_mov32i(0, 2.0f32.to_bits()),
        enc_bra(0x30, 7, false),
        enc_mov32i(0, 3.0f32.to_bits()),
        enc_bra(0x10, 7, false),
        enc_mov32i(0, 4.0f32.to_bits()),
        enc_bsync(0),
        enc_mov32i(1, 0.0f32.to_bits()),
        enc_mov32i(2, 0.0f32.to_bits()),
        enc_mov32i(3, 1.0f32.to_bits()),
        enc_exit(),
    ];
    let raw_stream_a = build_ampere_stream(fs_hdr, insns_a);

    // Without attached table, BRX must fail closed
    assert!(matches!(
        translate_ampere_to_spirv(&raw_stream_a, &TranslateConfig::default()),
        Err(ShaderError::UnsupportedFeature { offset: 0x50, .. })
    ));

    // Discover table metadata statically
    let discovered_a = discover_ampere_jump_tables(&raw_stream_a[MAXWELL_HEADER_BYTES..]);
    assert_eq!(discovered_a.len(), 1);
    assert_eq!(discovered_a[0].branch_offset, 0x50);
    assert_eq!(discovered_a[0].register, 4);
    assert!(!discovered_a[0].uniform);
    assert_eq!(discovered_a[0].bank, 1);
    assert_eq!(discovered_a[0].byte_offset, 0x20);
    assert_eq!(discovered_a[0].entries, 4);
    assert_eq!(discovered_a[0].target(0x60), Some(0x60));

    let mut stream_a1 = raw_stream_a.clone();
    let table_a1 = [0x60u32, 0x80, 0xA0, 0xC0];
    attach_ampere_jump_tables(&mut stream_a1, MAXWELL_HEADER_BYTES, |bank, off| {
        assert_eq!(bank, 1);
        let idx = usize::try_from((off - 0x20) / 4).map_err(|_| "bad idx")?;
        table_a1.get(idx).copied().ok_or("oob")
    })
    .expect("attach jump table A1");
    let res_a1 = translate_ampere_to_spirv(&stream_a1, &TranslateConfig::default())
        .expect("BRX SHF.L2 translation");
    assert_spirv_val_passes("ampere_brx_shf_l2", &res_a1.spirv);

    // Changing a table entry MUST change ShaderCacheKey
    let mut stream_a2 = raw_stream_a.clone();
    let table_a2 = [0xC0u32, 0xA0, 0x80, 0x60];
    attach_ampere_jump_tables(&mut stream_a2, MAXWELL_HEADER_BYTES, |_bank, off| {
        let idx = usize::try_from((off - 0x20) / 4).map_err(|_| "bad idx")?;
        table_a2.get(idx).copied().ok_or("oob")
    })
    .expect("attach jump table A2");
    let res_a2 = translate_ampere_to_spirv(&stream_a2, &TranslateConfig::default())
        .expect("BRX A2 translation");
    assert_ne!(res_a1.cache_key, res_a2.cache_key);

    // Out-of-bounds table entry MUST fail closed
    let mut stream_oob = raw_stream_a;
    attach_ampere_jump_tables(&mut stream_oob, MAXWELL_HEADER_BYTES, |_, _| {
        Ok::<u32, ()>(0x9000)
    })
    .expect("attach OOB table");
    assert!(matches!(
        translate_ampere_to_spirv(&stream_oob, &TranslateConfig::default()),
        Err(ShaderError::UnsupportedFeature { offset: 0x50, .. })
    ));

    // Pattern B: IMNMX + IMAD.SHL 4 (0x824) + LDC + BRX
    let insns_b: &[[u32; 4]] = &[
        enc_ldc(4, 255, 0, 0x00),
        enc_imnmx_imm(4, 4, 1),
        enc_imad_imm(6, 4, 4),
        enc_ldc(4, 6, 1, 0x40),
        enc_brx(4, -0x50),
        enc_mov32i(0, 1.0f32.to_bits()),
        enc_exit(),
        enc_mov32i(0, 0.5f32.to_bits()),
        enc_exit(),
    ];
    let mut stream_b = build_ampere_stream(fs_hdr, insns_b);
    let table_b = [0x50u32, 0x70];
    attach_ampere_jump_tables(&mut stream_b, MAXWELL_HEADER_BYTES, |bank, off| {
        assert_eq!(bank, 1);
        let idx = usize::try_from((off - 0x40) / 4).map_err(|_| "bad idx")?;
        table_b.get(idx).copied().ok_or("oob")
    })
    .expect("attach jump table B");
    let res_b = translate_ampere_to_spirv(&stream_b, &TranslateConfig::default())
        .expect("BRX IMAD*4 translation");
    assert_spirv_val_passes("ampere_brx_imad_mul4", &res_b.spirv);

    // Pattern C: UISETP (0x88C) + 3 intervening non-uniform insns + USEL (0x887) + USHF.L 2 + ULDC + BRXU (0x958)
    let insns_c: &[[u32; 4]] = &[
        enc_uldc(2, 0, 0x00, 4),
        enc_uisetp_lt_imm(0, 2, 1),
        enc_mov32i(1, 0.0f32.to_bits()),
        enc_mov32i(2, 0.0f32.to_bits()),
        enc_mov32i(3, 1.0f32.to_bits()),
        enc_usel_imm(2, 2, 1, 0),
        enc_ushf_l_imm(4, 2, 2),
        enc_uldc_indexed(6, 4, 1, 0x60, 4),
        enc_brxu(6, -0x90),
        enc_mov32i(0, 1.0f32.to_bits()),
        enc_exit(),
        enc_mov32i(0, 0.25f32.to_bits()),
        enc_exit(),
    ];
    let mut stream_c = build_ampere_stream(fs_hdr, insns_c);
    let disc_c = discover_ampere_jump_tables(&stream_c[MAXWELL_HEADER_BYTES..]);
    assert_eq!(disc_c.len(), 1);
    assert!(disc_c[0].uniform);
    assert_eq!(disc_c[0].register, 6);
    assert_eq!(disc_c[0].entries, 2);
    let table_c = [0x90u32, 0xB0];
    attach_ampere_jump_tables(&mut stream_c, MAXWELL_HEADER_BYTES, |bank, off| {
        assert_eq!(bank, 1);
        let idx = usize::try_from((off - 0x60) / 4).map_err(|_| "bad idx")?;
        table_c.get(idx).copied().ok_or("oob")
    })
    .expect("attach jump table C");
    let res_c = translate_ampere_to_spirv(&stream_c, &TranslateConfig::default())
        .expect("BRXU UISETP+USEL scanback translation");
    assert_spirv_val_passes("ampere_brxu_uisetp_usel", &res_c.spirv);
}

#[expect(
    clippy::too_many_arguments,
    reason = "test encoder mirrors all Ampere HMMA instruction fields"
)]
const fn enc_hmma(
    dst: u8,
    a: u8,
    b: u8,
    c: u8,
    deep: bool,
    dst_f32: bool,
    src_c_f32: bool,
    pred: u8,
) -> [u32; 4] {
    let w2 =
        (c as u32) | ((deep as u32) << 11) | ((dst_f32 as u32) << 12) | ((src_c_f32 as u32) << 14);
    [w0(0x23C, pred, false, dst, a), b as u32, w2, 0]
}

const fn enc_hset2_imm(dst: u8, src_a: u8, imm_f16x2: u32, cmp: u32, bf: bool) -> [u32; 4] {
    let w2 = ((bf as u32) << 7) | ((cmp & 0xF) << 12) | (7 << 23);
    [pt_w0(0x433, dst, src_a), imm_f16x2, w2, 0]
}

#[expect(
    clippy::too_many_arguments,
    reason = "test encoder mirrors all Ampere I2F instruction fields"
)]
const fn enc_i2f_reg(
    op12: u32,
    dst: u8,
    src_reg: u8,
    signed: bool,
    dst_size: u32,
    rounding: u32,
    src_size: u32,
    select: u32,
) -> [u32; 4] {
    let w1 = (src_reg as u32) | ((select & 3) << 28);
    let w2 = ((signed as u32) << 10)
        | ((dst_size & 3) << 11)
        | ((rounding & 3) << 14)
        | ((src_size & 3) << 20);
    [pt_w0(op12, dst, 0), w1, w2, 0]
}

#[expect(
    clippy::too_many_arguments,
    reason = "test encoder mirrors all Ampere I2F cbuf instruction fields"
)]
const fn enc_i2f_cbuf(
    op12: u32,
    dst: u8,
    bank: u32,
    byte_off: u32,
    signed: bool,
    dst_size: u32,
    rounding: u32,
    src_size: u32,
) -> [u32; 4] {
    let w1 = ((byte_off & 0xFFFF) << 6) | ((bank & 0x1F) << 22);
    let w2 = ((signed as u32) << 10)
        | ((dst_size & 3) << 11)
        | ((rounding & 3) << 14)
        | ((src_size & 3) << 20);
    [pt_w0(op12, dst, 0), w1, w2, 0]
}

#[test]
fn ampere_hmma_1688_16816_f16_f32_hset2_and_mufu_tanh_validate_with_spirv_val() {
    let insns: &[[u32; 4]] = &[
        // Global SSBO base in UR4:UR5
        enc_uldc(4, 24, 0x00, 5),
        // Seed A (R0..R3), B (R4..R5), F16 C (R8..R9), F32 C (R12..R15)
        enc_mov32i(0, 0x3C00_3C00),
        enc_mov32i(1, 0x3C00_3C00),
        enc_mov32i(2, 0x3C00_3C00),
        enc_mov32i(3, 0x3C00_3C00),
        enc_mov32i(4, 0x3C00_3C00),
        enc_mov32i(5, 0x3C00_3C00),
        enc_mov32i(8, 0x0000_0000),
        enc_mov32i(9, 0x0000_0000),
        // HMMA.1688.F16 with C = RZ -> R8:R9
        enc_hmma(8, 0, 4, 255, false, false, false, 7),
        // HMMA.16816.F16 accumulating into R8:R9 (D aliases C)
        enc_hmma(8, 0, 4, 8, true, false, false, 7),
        // HMMA.16816.F32.F16 (F16 C in R8:R9 -> F32 D in R12..R15)
        enc_hmma(12, 0, 4, 8, true, true, false, 7),
        // HMMA.1688.F32.F32 (F32 C in R12..R15 -> F32 D in R12..R15)
        enc_hmma(12, 0, 4, 12, false, true, true, 7),
        // HSET2 imm (0x433) both mask mode and .BF mode
        enc_hset2_imm(16, 8, 0x3C00_3C00, 4, false),
        enc_hset2_imm(17, 9, 0x0000_0000, 6, true),
        // MUFU.TANH (op = 9) on F32 and F16
        [pt_w0(0x308, 18, 0), 12, 9 << 10, 0],
        [pt_w0(0x308, 19, 0), 16, (1 << 9) | (9 << 10), 0],
        // Store results via STG
        enc_stg_uniform(255, 18, 4, 0, 4),
        enc_stg_uniform(255, 19, 4, 4, 4),
        enc_exit(),
    ];
    let code = pack_instructions(insns);
    let cfg = TranslateConfig {
        compute_local_size: [128, 1, 1],
        ..TranslateConfig::default()
    };
    let res = translate_ampere_compute_to_spirv(&code, 0, &cfg).expect("HMMA/HSET2/TANH CS");
    assert_spirv_val_passes("ampere_hmma_hset2_tanh", &res.spirv);

    // Fail-closed: predicated HMMA rejected
    let pred_hmma =
        pack_instructions(&[enc_hmma(8, 0, 4, 255, false, false, false, 0), enc_exit()]);
    assert!(matches!(
        translate_ampere_compute_to_spirv(&pred_hmma, 0, &cfg),
        Err(ShaderError::UnsupportedFeature { offset: 0, .. })
    ));

    // Fail-closed: non-FP16 input type (BF16/TF32 bits 82..83 != 0) rejected
    let bf16_hmma = pack_instructions(&[[pt_w0(0x23C, 8, 0), 4, 255 | (1 << 18), 0], enc_exit()]);
    assert!(matches!(
        translate_ampere_compute_to_spirv(&bf16_hmma, 0, &cfg),
        Err(ShaderError::UnsupportedFeature { offset: 0, .. })
    ));

    // Fail-closed: unaligned A register for HMMA.16816 (requires 4-alignment) rejected
    let unaligned_hmma =
        pack_instructions(&[enc_hmma(8, 2, 4, 255, true, false, false, 7), enc_exit()]);
    assert!(matches!(
        translate_ampere_compute_to_spirv(&unaligned_hmma, 0, &cfg),
        Err(ShaderError::UnsupportedFeature { offset: 0, .. })
    ));
}

#[test]
fn ampere_i2f_all_source_and_destination_widths_validate_with_spirv_val() {
    let fs_hdr = MaxwellHeader::synthetic_fragment(&[], 0x0000_000F, false);
    let insns: &[[u32; 4]] = &[
        // Seed 32-bit and 64-bit integer inputs
        enc_mov32i(2, 0x0102_0304),
        enc_mov32i(4, 0xFFFF_FFF0), // 64-bit lo
        enc_mov32i(5, 0x0000_0001), // 64-bit hi
        enc_umov_imm(2, 12345),
        // S8/U8/S16/U16/S32/U32 -> F16, F32, F64
        enc_i2f_reg(0x306, 6, 2, true, 1, 0, 0, 1),
        enc_i2f_reg(0x306, 7, 2, false, 2, 0, 0, 2),
        enc_i2f_reg(0x306, 8, 2, true, 1, 0, 1, 1),
        enc_i2f_reg(0x306, 9, 2, false, 2, 0, 1, 0),
        enc_i2f_reg(0x306, 10, 2, true, 2, 1, 2, 0),
        enc_i2f_reg(0x306, 11, 2, false, 2, 2, 2, 0),
        enc_i2f_reg(0x312, 12, 2, true, 3, 0, 2, 0),
        // S64/U64 -> F16, F32 (all 4 rounding modes, incl. exact Probe #26 word 0x00309000), F64
        [pt_w0(0x312, 14, 0), 4, 0x0030_9000, 0], // I2F.F32.U64.RP R14, R4:R5
        enc_i2f_reg(0x312, 15, 4, false, 2, 0, 3, 0), // U64 -> F32 RN
        enc_i2f_reg(0x312, 16, 4, true, 2, 1, 3, 0), // S64 -> F32 RM
        enc_i2f_reg(0x312, 17, 4, true, 2, 2, 3, 0), // S64 -> F32 RP
        enc_i2f_reg(0x312, 18, 4, true, 2, 3, 3, 0), // S64 -> F32 RZ
        enc_i2f_reg(0x312, 19, 4, false, 1, 0, 3, 0), // U64 -> F16 RN
        enc_i2f_reg(0x312, 20, 4, true, 3, 0, 3, 0), // S64 -> F64 pair R20:R21
        enc_i2f_cbuf(0xB12, 22, 0, 0x10, false, 3, 2, 3), // cbuf U64 -> F64 RP
        // Uniform UI2F (0x25A): U32 -> F32 and U32 -> F64
        enc_i2f_reg(0x25A, 4, 2, false, 2, 0, 2, 0),
        enc_i2f_reg(0x25A, 6, 2, false, 3, 0, 2, 0),
        // Route outputs to RT0
        [pt_w0(0x202, 0, 0), 14, 0xF << 8, 0],
        [pt_w0(0x202, 1, 0), 17, 0xF << 8, 0],
        [pt_w0(0x202, 2, 0), 20, 0xF << 8, 0],
        [pt_w0(0x202, 3, 0), 23, 0xF << 8, 0],
        enc_exit(),
    ];
    let stream = build_ampere_stream(fs_hdr, insns);
    let res =
        translate_ampere_to_spirv(&stream, &TranslateConfig::default()).expect("I2F all widths");
    assert_spirv_val_passes("ampere_i2f_all_widths", &res.spirv);

    // Fail-closed: unaligned 64-bit F64 destination must be rejected
    let bad = build_ampere_stream(
        fs_hdr,
        &[enc_i2f_reg(0x312, 3, 4, false, 3, 0, 3, 0), enc_exit()],
    );
    assert!(matches!(
        translate_ampere_to_spirv(&bad, &TranslateConfig::default()),
        Err(ShaderError::UnsupportedFeature { offset: 0, .. })
    ));
}

#[test]
fn ampere_bindless_txq_validates_with_spirv_val() {
    let fs_hdr = MaxwellHeader::synthetic_fragment(&[], 0x0000_000F, false);
    let insns: &[[u32; 4]] = &[
        // R4 = bindless texture handle from c[0][0x10], R5 = LOD 0
        enc_ldc(4, 255, 0, 0x10),
        enc_mov32i(5, 0),
        // Bindless TXQ (0x370) querying width, height, and mip levels (mask = 0b1011)
        enc_txq_bindless(0, 4, 0xB),
        enc_mov32i(3, 1.0f32.to_bits()),
        enc_exit(),
    ];
    let stream = build_ampere_stream(fs_hdr, insns);
    let res =
        translate_ampere_to_spirv(&stream, &TranslateConfig::default()).expect("bindless TXQ");
    assert_eq!(res.resources.textures_2d.len(), 1);
    assert_spirv_val_passes("ampere_txq_bindless", &res.spirv);
}

#[test]
fn ampere_ipa_pass_returns_the_perspective_plane_value() {
    // Pokopia/Ocarina pattern: IPA.PASS a[0x7c] (1/w), IPA.PASS a[0x80] (attr/w on hardware),
    // MUFU.RCP, FMUL. The host input is perspective-correct, so IPA of a perspective generic
    // must be multiplied by gl_FragCoord.w; a flat (constant) generic must not.
    use viberden_shader::frontend::ampere::lower_ampere;
    use viberden_shader::ir::{AttrId, Inst};
    let lowered = |imap: PixelImap| {
        let hdr = MaxwellHeader::synthetic_fragment(&[(0, [imap; 4])], 0x0000_000F, true);
        let header = MaxwellHeader::parse(&hdr).expect("fragment header");
        let code = pack_instructions(&[enc_ipa(0, 32), enc_exit()]);
        lower_ampere(&header, &code, &TranslateConfig::default())
            .expect("lower")
            .program
    };
    let premultiplied = |imap: PixelImap| {
        let program = lowered(imap);
        let insts: Vec<&Inst> = program
            .blocks
            .iter()
            .flat_map(|b| b.insts.iter().map(|n| &n.inst))
            .collect();
        let loads_inverse_w = insts.iter().any(|i| {
            matches!(
                i,
                Inst::LoadAttr {
                    attr: AttrId::Position(3)
                }
            )
        });
        let multiplies = insts.iter().any(|i| matches!(i, Inst::FMul(..)));
        loads_inverse_w && multiplies
    };
    assert!(premultiplied(PixelImap::Perspective));
    assert!(!premultiplied(PixelImap::Constant));
    let hdr =
        MaxwellHeader::synthetic_fragment(&[(0, [PixelImap::Perspective; 4])], 0x0000_000F, true);
    let res = translate_ampere_to_spirv(
        &build_ampere_stream(hdr, &[enc_ipa(0, 32), enc_exit()]),
        &TranslateConfig::default(),
    )
    .expect("translate");
    assert_spirv_val_passes("ampere_ipa_perspective_plane", &res.spirv);
}

#[test]
fn ampere_ldg_stg_take_register_pointer_over_memory_descriptor_ur() {
    // SM80+ code loads the global memory descriptor `c[0][0x118]` into a UR for every LDG/STG
    // (`[R2.64 + UR4]`); the buffer pointer is the register pair loaded from `c[0][0x160]`.
    let ldc64_r2 = {
        let [w0, w1, _, w3] = enc_ldc(2, 255, 0, 0x160);
        [w0, w1, 5 << 9, w3]
    };
    let insns: &[[u32; 4]] = &[
        enc_uldc(4, 0, 0x118, 5),
        ldc64_r2,
        enc_ldg_uniform(6, 2, 4, 0, 4),
        enc_stg_uniform(2, 6, 4, 4, 4),
        enc_exit(),
    ];
    let code = pack_instructions(insns);
    let cfg = TranslateConfig {
        compute_local_size: [8, 8, 1],
        ..TranslateConfig::default()
    };
    let res = translate_ampere_compute_to_spirv(&code, 256, &cfg).expect("Ampere CS translation");
    let slots: Vec<(u32, u32)> = res
        .resources
        .ssbos
        .iter()
        .map(|s| (s.cbuf_binding, s.cbuf_byte_offset))
        .collect();
    assert!(slots.contains(&(0, 0x160)), "{slots:?}");
    assert!(!slots.contains(&(0, 0x118)), "{slots:?}");
    assert_spirv_val_passes(
        "ampere_ldg_stg_register_pointer_over_descriptor",
        &res.spirv,
    );
}

const fn enc_ldg_desc_pred(
    pred: u8,
    neg: bool,
    dst: u8,
    addr_reg: u8,
    desc_ur: u8,
    offset24: i32,
    mem_type: u8,
) -> [u32; 4] {
    // 0x981 SM80+ LDG desc[URn][Ra.64]: desc_ur at 32..37, offset at 40..63, type at 73..75,
    // desc flag at 76 (w2[12]), reg_pair at 90 (w2[26]), use_uniform at 91 (w2[27]).
    let off = (offset24.cast_unsigned()) & 0xFF_FFFF;
    let w1 = (desc_ur as u32 & 0x3F) | (off << 8);
    let w2 = ((mem_type as u32 & 7) << 9) | (1 << 12) | (7 << 17) | (1 << 26) | (1 << 27);
    [w0(0x981, pred, neg, dst, addr_reg), w1, w2, 0]
}

const fn enc_stg_desc_pred(
    pred: u8,
    neg: bool,
    addr_reg: u8,
    data_reg: u8,
    desc_ur: u8,
    offset24: i32,
    mem_type: u8,
) -> [u32; 4] {
    // 0x986 SM80+ STG desc[URn][Ra.64]: data at 32..39, offset at 40..63, desc_ur at 64..69,
    // type at 73..75, desc flag at 76 (w2[12]), reg_pair at 90 (w2[26]), use_uniform at 91 (w2[27]).
    let off = (offset24.cast_unsigned()) & 0xFF_FFFF;
    let w1 = (data_reg as u32) | (off << 8);
    let w2 =
        (desc_ur as u32 & 0x3F) | ((mem_type as u32 & 7) << 9) | (1 << 12) | (1 << 26) | (1 << 27);
    [w0(0x986, pred, neg, 0, addr_reg), w1, w2, 0]
}

const fn enc_imad_wide_cbuf_pred(
    pred: u8,
    neg: bool,
    dst: u8,
    a: u8,
    b_reg: u8,
    bank: u8,
    byte_off: u16,
) -> [u32; 4] {
    // 0x625 IMAD.WIDE form 3 (src2=cbuf): dst pair, a=reg, b=reg (w2[7:0]), c=cbuf (w1)
    let w1 = ((byte_off as u32) << 6) | ((bank as u32 & 0x1F) << 22);
    let w2 = (b_reg as u32) | (7 << 17) | (0xF << 23);
    [w0(0x625, pred, neg, dst, a), w1, w2, 0]
}

#[expect(
    clippy::too_many_arguments,
    reason = "one parameter per encoded instruction field"
)]
const fn enc_iadd3_cbuf_pred(
    pred: u8,
    neg: bool,
    dst: u8,
    a: u8,
    bank: u8,
    byte_off: u16,
    c: u8,
    ovf0: u8,
) -> [u32; 4] {
    // 0xA10 IADD3 form 5 (src1=cbuf)
    let w1 = ((byte_off as u32) << 6) | ((bank as u32 & 0x1F) << 22);
    let w2 = (c as u32)
        | (7 << 13)
        | (1 << 16)
        | ((ovf0 as u32 & 7) << 17)
        | (7 << 20)
        | (7 << 23)
        | (1 << 26);
    [w0(0xA10, pred, neg, dst, a), w1, w2, 0]
}

/// `op` with a constant buffer word as the second source: `R[dst] = R[a] * c[bank][byte_off] + R[c]`.
const fn enc_mul_add_cbuf(op: u32, dst: u8, a: u8, bank: u8, byte_off: u16, c: u8) -> [u32; 4] {
    let w1 = ((byte_off as u32) << 6) | ((bank as u32 & 0x1F) << 22);
    let w2 = (c as u32) | (7 << 17) | (0xF << 23);
    [pt_w0(op, dst, a), w1, w2, 0]
}

/// Constant buffer locations of the storage buffers that a compute program with `insns` binds.
#[expect(
    clippy::panic,
    reason = "a program that does not translate fails the test"
)]
fn storage_pointers(label: &str, insns: &[[u32; 4]]) -> Vec<(u32, u32)> {
    let cfg = TranslateConfig {
        compute_local_size: [32, 1, 1],
        ..TranslateConfig::default()
    };
    let res = translate_ampere_compute_to_spirv(&pack_instructions(insns), 256, &cfg)
        .unwrap_or_else(|e| panic!("{label}: {e:?}"));
    assert_spirv_val_passes(label, &res.spirv);
    res.resources
        .ssbos
        .iter()
        .map(|s| (s.cbuf_binding, s.cbuf_byte_offset))
        .collect()
}

/// Ocarina's culling programs append to a list whose counter is 12 bytes into the buffer, and write
/// the address as `1 * c[0][0xC0] + c[1][0]`. Taking the addend for the pointer bound address 12,
/// which is not mapped, so the counter stayed at zero and the plants were never drawn. Bank 1 holds
/// the constants of the compiler, bank 0 the pointers of the driver.
#[test]
fn a_pointer_multiplied_by_one_is_the_base_of_the_sum() {
    const IMAD: u32 = 0xA24;
    const IMAD_WIDE: u32 = 0xA25;
    let counter = [
        enc_uldc(8, 0, 0x118, 5),
        enc_ldc64(6, 255, 1, 0),
        enc_mov32i(4, 1),
        enc_mul_add_cbuf(IMAD_WIDE, 2, 4, 0, 0xC0, 6),
        enc_mul_add_cbuf(IMAD, 5, 4, 0, 0xC4, 255),
        enc_iadd3_reg(3, 3, 5, 255, 7, false, 7),
        enc_stg_desc_pred(7, false, 2, 4, 8, 0, 4),
    ];
    let entry = [
        enc_ldc64(10, 255, 0, 0xC0),
        enc_ldg_desc_pred(7, false, 12, 10, 8, 16, 4),
    ];
    let list = vec![(0, 0xC0)];
    let program = |parts: &[&[[u32; 4]]]| -> Vec<[u32; 4]> {
        let mut insns = parts.concat();
        insns.push(enc_exit());
        insns
    };
    // The access that tells which term is the pointer may come after the sum.
    for (label, insns) in [
        (
            "sum_after_the_plain_access",
            program(&[&counter[..1], &entry, &counter[1..]]),
        ),
        ("sum_before_the_plain_access", program(&[&counter, &entry])),
        ("sum_alone", program(&[&counter])),
        (
            "one_from_another_block",
            program(&[
                &counter[..3],
                &[
                    enc_isetp_imm(0, 255, 0, 2, false),
                    enc_bra(16, 0, false),
                    enc_nop(),
                ],
                &counter[3..],
            ]),
        ),
    ] {
        assert_eq!(storage_pointers(label, &insns), list, "{label}");
    }

    // The addend is the pointer when its high word is the one that the access goes through.
    let addend = program(&[&[
        enc_uldc(8, 0, 0x118, 5),
        enc_ldc64(6, 255, 0, 0xC0),
        enc_mov32i(4, 1),
        enc_mul_add_cbuf(IMAD_WIDE, 2, 4, 1, 0, 6),
        enc_stg_desc_pred(7, false, 2, 4, 8, 0, 4),
    ]]);
    assert_eq!(storage_pointers("pointer_as_addend", &addend), list);

    // With any other factor the product is an offset, even from a word that is a pointer elsewhere.
    let scaled = program(&[&[
        enc_uldc(8, 0, 0x118, 5),
        enc_ldc64(6, 255, 0, 0xC0),
        enc_mov32i(4, 2),
        enc_mul_add_cbuf(IMAD_WIDE, 2, 4, 1, 0, 6),
        enc_stg_desc_pred(7, false, 2, 4, 8, 0, 4),
    ]]);
    assert_eq!(storage_pointers("scaled_offset", &scaled), list);
}

const fn enc_lea_hi_cbuf(dst: u8, a: u8, bank: u8, byte_off: u16, shift: u8) -> [u32; 4] {
    // 0xA11 LEA.HI form 5 (src1=cbuf), sign_ext=1 (bit 73), dst_high=1 (bit 80)
    let w1 = ((byte_off as u32) << 6) | ((bank as u32 & 0x1F) << 22);
    let w2 = 255u32 | (1 << 9) | (((shift as u32) & 0x1F) << 11) | (1 << 16) | (7 << 17);
    [pt_w0(0xA11, dst, a), w1, w2, 0]
}

#[test]
fn a_lea_that_changes_the_shifted_value_is_refused() {
    let lea = enc_lea_hi_cbuf(3, 0, 0, 0x184, 2);
    let mut changed = lea;
    changed[2] |= 1 << 8;
    let cfg = TranslateConfig::default();
    let translate =
        |insn| translate_ampere_compute_to_spirv(&pack_instructions(&[insn, enc_exit()]), 0, &cfg);
    assert!(translate(lea).is_ok());
    assert!(matches!(
        translate(changed),
        Err(ShaderError::UnsupportedFeature { offset: 0, .. })
    ));
}

const fn enc_sts_typed(addr_reg: u8, data_reg: u8, offset24: i32, mem_type: u8) -> [u32; 4] {
    // 0x388 STS: addr at 24..31, data at 32..39, offset at 40..63, mem_type at 73..75 (w2[11:9])
    let off = (offset24.cast_unsigned()) & 0xFF_FFFF;
    let w1 = (data_reg as u32) | (off << 8);
    let w2 = (mem_type as u32 & 7) << 9;
    [pt_w0(0x388, 0, addr_reg), w1, w2, 0]
}

#[test]
fn ampere_desc_ur_ldg_stg_guarded_origin_and_atomic_subword_stores_validate() {
    use viberden_shader::MaxwellSphType;
    use viberden_shader::frontend::ampere::lower_ampere;
    use viberden_shader::ir::AtomicOp;

    let insns: &[[u32; 4]] = &[
        // UR8:UR9 = L2 cache descriptor c[0][0x118]
        enc_uldc(8, 0, 0x118, 5),
        enc_s2r(4, 0x21), // tid.x
        enc_mov32i(5, 16),
        enc_isetp_imm(0, 4, 64, 4, false), // P0 = tid.x > 64
        // Predicated pointer derivation + desc[UR8] LDG.128 + atomic subword STG.U16 + STS.U16
        enc_imad_wide_cbuf_pred(0, true, 2, 4, 5, 0, 0x178),
        enc_ldg_desc_pred(0, true, 12, 2, 8, 0, 6), // LDG.E.128 R12, desc[UR8][R2.64]
        enc_stg_desc_pred(0, true, 2, 12, 8, 2, 2), // STG.E.U16 desc[UR8][R2.64+2], R12
        enc_sts_typed(4, 12, 0, 2),                 // STS.U16 [R4], R12
        enc_exit(),
    ];
    let code = pack_instructions(insns);
    let cfg = TranslateConfig {
        compute_local_size: [64, 1, 1],
        ..TranslateConfig::default()
    };
    let res = translate_ampere_compute_to_spirv(&code, 1024, &cfg).expect("Ampere CS translation");
    let slots: Vec<(u32, u32)> = res
        .resources
        .ssbos
        .iter()
        .map(|s| (s.cbuf_binding, s.cbuf_byte_offset))
        .collect();
    assert_eq!(
        slots,
        vec![(0, 0x178)],
        "desc[UR8] must not bind c[0][0x118]"
    );
    assert_spirv_val_passes("ampere_desc_ur_guarded_atomic_subword", &res.spirv);

    // Inspect lowered IR: STG.U16 and STS.U16 must emit atomic And+Or updates instead of racy
    // non-atomic read-modify-write, and c[0][0x118] must not be folded into SSBO byte offsets.
    let header = MaxwellHeader {
        sph_type: MaxwellSphType::Vtg,
        version: 3,
        stage: ShaderStage::Compute,
        mrt_enable: false,
        kills_pixels: false,
        does_global_store: true,
        sass_version: 2,
        does_load_or_store: true,
        does_fp64: false,
        local_memory_size: 1024,
        local_memory_crs_size: 0,
        gs_threads_per_input_primitive: 0,
        gs_output_topology_raw: 0,
        gs_max_output_vertices: 0,
        imap_position_mask: 0,
        omap_position_mask: 0,
        vtg_imap_generic: [0u8; 32],
        vtg_omap_generic: [0u8; 32],
        ps_imap_generic: [0u8; 32],
        ps_omap_target: 0,
        ps_omap_sample_mask: false,
        ps_omap_depth: false,
        raw: [0u8; MAXWELL_HEADER_BYTES],
    };
    let prog = lower_ampere(&header, &code, &cfg).expect("lower").program;
    let lowered: Vec<&Inst> = prog
        .blocks
        .iter()
        .flat_map(|b| b.insts.iter().map(|n| &n.inst))
        .collect();
    assert!(
        !lowered
            .iter()
            .any(|i| matches!(i, Inst::StoreGlobalU32 { .. })),
        "STG.U16 must use atomic And+Or, not non-atomic StoreGlobalU32"
    );
    assert!(
        lowered.iter().any(|i| matches!(
            i,
            Inst::AtomicGlobalU32 {
                op: AtomicOp::And,
                ..
            }
        )) && lowered.iter().any(|i| matches!(
            i,
            Inst::AtomicGlobalU32 {
                op: AtomicOp::Or,
                ..
            }
        )),
        "STG.U16 must emit AtomicGlobalU32 And+Or"
    );
    assert!(
        lowered.iter().any(|i| matches!(
            i,
            Inst::AtomicSharedU32 {
                op: AtomicOp::And,
                ..
            }
        )) && lowered.iter().any(|i| matches!(
            i,
            Inst::AtomicSharedU32 {
                op: AtomicOp::Or,
                ..
            }
        )),
        "STS.U16 must emit AtomicSharedU32 And+Or"
    );

    // Fail-closed: desc[UR8][R2.64] when R2 has no cbuf origin must fail instead of falling
    // back to UR8 (c[0][0x118]).
    let bad_insns: &[[u32; 4]] = &[
        enc_uldc(8, 0, 0x118, 5),
        enc_s2r(2, 0x21),
        enc_ldg_desc_pred(7, false, 12, 2, 8, 0, 4),
        enc_exit(),
    ];
    let bad_code = pack_instructions(bad_insns);
    assert!(matches!(
        translate_ampere_compute_to_spirv(&bad_code, 256, &cfg),
        Err(ShaderError::UnsupportedFeature { .. })
    ));
}

#[test]
fn ampere_loop_induction_pointer_high_word_and_predicate_spill_origins_validate() {
    // Exercises:
    // 1. Multi-hop preheader -> loop induction pointer (`R6 += c[0][0x208]` under `@P3`) where
    //    `c[0][0x160]` is proven by an earlier LDG (`known_ssbos` disambiguation + same-base
    //    guarded update + multi-hop forward-then-sound CFG origin propagation).
    // 2. Predicated pointer computed under `@!P2`, then `P2` overwritten before `@!P0 STG`
    //    (predicate spill/restore via `P2R`/`LOP3` -> `sole_guarded_reg_origins`).
    // 3. Mixed scalar+pointer `IADD3` (`c[0][0x168]` + `c[0][0x180]`) resolved via paired high
    //    word `LEA.HI` from `c[0][0x184]`.
    let insns: &[[u32; 4]] = &[
        // 0x00: UR8 = desc, R4 = tid.x
        enc_uldc(8, 0, 0x118, 5),
        enc_s2r(4, 0x21),
        // 0x20: Unambiguous LDG from c[0][0x160] so (0, 0x160) enters known_ssbos
        enc_iadd3_cbuf_pred(7, false, 14, 4, 0, 0x160, 255, 7),
        enc_ldg_desc_pred(7, false, 16, 14, 8, 0, 4),
        // 0x40: R8 = R14 + c[0][0x208] (2-origin add disambiguated by known_ssbos -> 0x160)
        enc_iadd3_cbuf_pred(7, false, 8, 14, 0, 0x208, 255, 7),
        enc_isetp_imm(3, 4, 4, 1, false), // P3 = tid.x < 4
        // 0x60: branch over loop (creates preheader block at 0x70 -> loop block at 0x80)
        enc_bra(0x50, 3, true), // @!P3 BRA -> 0xC0
        // 0x70 (preheader block): R6 = R8 (2-hop copy into loop header)
        enc_imad_reg(6, 255, 255, 8),
        // 0x80 (loop header/body): LDG desc[UR8][R6], @P3 R6 += c[0][0x208], loop back to 0x80
        enc_ldg_desc_pred(7, false, 18, 6, 8, 0, 4),
        enc_iadd3_cbuf_pred(3, false, 6, 6, 0, 0x208, 255, 7),
        enc_isetp_imm(3, 18, 0, 5, false),
        enc_bra(-0x40, 3, false), // @P3 BRA -> 0x80
        // 0xC0 (post-loop): @!P2 computes R10 from c[0][0x178]; P2 overwritten; @!P0 STG [R10]
        enc_isetp_imm(2, 4, 8, 4, false),
        enc_iadd3_cbuf_pred(2, true, 10, 4, 0, 0x178, 255, 7),
        enc_isetp_imm(2, 4, 16, 1, false), // overwrite P2
        enc_isetp_imm(0, 4, 8, 4, false),  // equivalent predicate restored into P0
        enc_stg_desc_pred(0, true, 10, 18, 8, 0, 4),
        // 0x110: Mixed scalar (0x168) + pointer (0x180) in R2, high word R3 = LEA.HI c[0][0x184]
        enc_iadd3_cbuf_pred(7, false, 0, 4, 0, 0x168, 255, 7),
        enc_iadd3_cbuf_pred(7, false, 2, 0, 0, 0x180, 255, 0),
        enc_lea_hi_cbuf(3, 0, 0, 0x184, 0),
        enc_stg_desc_pred(7, false, 2, 16, 8, 0, 4),
        // 0x150: Epilogue 3-operand live-in scalar `R4 = R16 + c[0][0x188] + R4`
        enc_iadd3_cbuf_pred(7, false, 4, 16, 0, 0x188, 4, 7),
        enc_stg_desc_pred(7, false, 4, 18, 8, 0, 4),
        enc_exit(),
    ];
    let code = pack_instructions(insns);
    let cfg = TranslateConfig {
        compute_local_size: [32, 1, 1],
        ..TranslateConfig::default()
    };
    let res = translate_ampere_compute_to_spirv(&code, 256, &cfg).expect("Ampere CS translation");
    let mut slots: Vec<(u32, u32)> = res
        .resources
        .ssbos
        .iter()
        .map(|s| (s.cbuf_binding, s.cbuf_byte_offset))
        .collect();
    slots.sort_unstable();
    assert_eq!(slots, vec![(0, 0x160), (0, 0x178), (0, 0x180), (0, 0x188)]);
    assert_spirv_val_passes("ampere_loop_induction_high_word_pred_spill", &res.spirv);
}

#[test]
fn ampere_tex_vector_extra_regs_and_tld_aoffi_validate_with_spirv_val() {
    use viberden_shader::frontend::ampere::lower_ampere;
    use viberden_shader::ir::Inst;

    // 1. Non-scalar TEX with both explicit LOD + depth compare reads distinct consecutive
    //    registers `src_b` (LOD) and `src_b + 1` (dref).
    // 2. TLD 2D.LL.AOFFI (bit 76 = 1, lod_mode = 3) unpacks signed 4-bit offsets from `src_b + 1`.
    // 3. Split TEX with `dest_b == RZ (255)` discards channels 2..3 instead of clobbering `dest+2`.
    let fs_hdr = MaxwellHeader::synthetic_fragment(&[], 0x0000_000F, false);
    let tex_drop_hi = enc_tex_bindless_ur(0, 255, 10, 11, 2, 1, 0xF, 0);
    let tex_vec_lod_dref = {
        // Non-scalar (bit 60 = 0), 2D (dim=1), mask=1, dref (bit 78 = 1), explicit LOD (lod_mode=3)
        let w1 = 0x0Cu32 | ((2u32 & 0x3F) << 8) | (1u32 << 29);
        let w2 = 255u32 | (1u32 << 8) | (1u32 << 14) | (7u32 << 17) | (3u32 << 23) | (1u32 << 27);
        [pt_w0(0xF60, 14, 10), w1, w2, 0]
    };
    let tld_2d_ll_aoffi = {
        // 0xB66 bound TLD 2D.LL.AOFFI: bank=0, off=0x20 (word 8), bit 60=1, dim=1,
        // dest=16, dest_b=22 (channels 0..1 -> R16..R17, channels 2..3 -> R22..R23),
        // mask=0xF, bit 76 (AOFFI)=1, lod_mode=3
        let w1 = 0x14u32 | (8u32 << 8) | (1u32 << 28) | (1u32 << 29);
        let w2 = 0x16u32 | (0xFu32 << 8) | (1u32 << 12) | (7u32 << 17) | (3u32 << 23);
        [pt_w0(0xB66, 16, 18), w1, w2, 0]
    };
    let insns: &[[u32; 4]] = &[
        enc_uldc(2, 0, 0x10, 4),
        enc_mov32i(2, 0x3F80_0000), // sentinel 1.0f in R2 must survive tex_drop_hi!
        enc_mov32i(10, 0.25f32.to_bits()),
        enc_mov32i(11, 0.75f32.to_bits()),
        enc_mov32i(12, 1.0f32.to_bits()), // LOD for vec TEX
        enc_mov32i(13, 0.5f32.to_bits()), // dref for vec TEX
        tex_drop_hi,
        tex_vec_lod_dref,
        enc_mov32i(18, 4),    // TLD x
        enc_mov32i(19, 8),    // TLD y
        enc_mov32i(20, 0),    // TLD lod
        enc_mov32i(21, 0x12), // TLD AOFFI (+2, +1)
        tld_2d_ll_aoffi,
        // Route R2 (untouched sentinel), R14 (vec TEX dref), R16, R23 to RT0
        [pt_w0(0x202, 0, 0), 2, 0xF << 8, 0],
        [pt_w0(0x202, 1, 0), 14, 0xF << 8, 0],
        [pt_w0(0x202, 2, 0), 16, 0xF << 8, 0],
        [pt_w0(0x202, 3, 0), 23, 0xF << 8, 0],
        enc_exit(),
    ];
    let stream = build_ampere_stream(fs_hdr, insns);
    let res = translate_ampere_to_spirv(&stream, &TranslateConfig::default())
        .expect("TEX vector extra regs + TLD.AOFFI");
    assert_spirv_val_passes("ampere_tex_vec_and_tld_aoffi", &res.spirv);

    let header = MaxwellHeader::parse(&fs_hdr).expect("fragment header");
    let code = pack_instructions(insns);
    let prog = lower_ampere(&header, &code, &TranslateConfig::default())
        .expect("lower")
        .program;
    let lowered: Vec<&Inst> = prog
        .blocks
        .iter()
        .flat_map(|b| b.insts.iter().map(|n| &n.inst))
        .collect();
    assert!(
        lowered.iter().any(|i| matches!(
            i,
            Inst::FetchTex {
                offset: [Some(_), Some(_), None],
                ..
            }
        )),
        "TLD.AOFFI must populate 2D texel offset in FetchTex"
    );
    // Vector TEX with explicit LOD (1.0 in R12) + dref (0.5 in R13) must read distinct values.
    let vec_dref_distinct = lowered.iter().any(|i| {
        matches!(
            i,
            Inst::SampleTex {
                lod: viberden_shader::ir::TexLodMode::ExplicitLod(l),
                dref: Some(d),
                ..
            } if l != d
        )
    });
    assert!(
        vec_dref_distinct,
        "non-scalar TEX with LOD + dref must read consecutive registers from src_b"
    );
    // Output color target 0 channel 0 (from R2) must still come from the constant 1.0f sentinel,
    // proving `dest_b == RZ` discarded channels 2..3 without clobbering R2.
    let rt0_r_val = lowered.iter().find_map(|i| match i {
        Inst::StoreAttr {
            attr: viberden_shader::ir::AttrId::ColorTarget(0, 0),
            value,
        } => Some(*value),
        _ => None,
    });
    let const_one_used = rt0_r_val.is_some_and(|v| {
        prog.blocks.iter().flat_map(|b| b.insts.iter()).any(|n| {
            n.id == v
                && matches!(
                    n.inst,
                    Inst::BitcastU32ToF32(src) if prog.blocks.iter().flat_map(|b| b.insts.iter()).any(|m| m.id == src && matches!(m.inst, Inst::ConstU32(0x3F80_0000)))
                )
        })
    });
    assert!(
        const_one_used,
        "TEX with dest_b == RZ must discard channels 2..3 and preserve live R2"
    );
}

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "one table of operand layouts and the checks each row goes through"
)]
fn ampere_tex_offset_has_one_component_per_axis_and_follows_the_lod() {
    use viberden_shader::frontend::ampere::lower_ampere;
    use viberden_shader::ir::{Inst, TexLodMode, ValueId};

    // Ocarina (0400486024DEC000) samples a 3D texture with a texel offset. Every operand register
    // holds a different value, so a wrong register shows up as a wrong value.
    struct Case {
        label: &'static str,
        dim: u32,
        scalar: bool,
        lod_mode: u32,
        depth: bool,
        /// Values from R10 (A) and from R20 (B).
        a: &'static [u32],
        b: &'static [u32],
        coords: &'static [u32],
        lod: Option<u32>,
        dref: Option<u32>,
        offset: [Option<i32>; 3],
    }
    let cases = [
        Case {
            label: "3D vector LL",
            dim: 2,
            scalar: false,
            lod_mode: 3,
            depth: false,
            a: &[101, 102, 103],
            b: &[104, 0x7F1],
            coords: &[101, 102, 103],
            lod: Some(104),
            dref: None,
            offset: [Some(1), Some(-1), Some(7)],
        },
        Case {
            label: "3D scalar implicit",
            dim: 2,
            scalar: true,
            lod_mode: 0,
            depth: false,
            a: &[101, 102],
            b: &[103, 0x8E2],
            coords: &[101, 102, 103],
            lod: None,
            dref: None,
            offset: [Some(2), Some(-2), Some(-8)],
        },
        Case {
            label: "2D scalar bias",
            dim: 1,
            scalar: true,
            lod_mode: 2,
            depth: false,
            a: &[101, 102],
            b: &[104, 0x021],
            coords: &[101, 102],
            lod: Some(104),
            dref: None,
            offset: [Some(1), Some(2), None],
        },
        Case {
            label: "2D scalar depth",
            dim: 1,
            scalar: true,
            lod_mode: 0,
            depth: true,
            a: &[101, 102],
            b: &[0x021, 105],
            coords: &[101, 102],
            lod: None,
            dref: Some(105),
            offset: [Some(1), Some(2), None],
        },
    ];
    for case in cases {
        let mask = if case.depth { 1 } else { 0xF };
        // 0xB60 bound TEX: bank 0, word 8; second destination R2.
        let w1 = 0x14_u32 | (8 << 8) | (u32::from(case.scalar) << 28) | (case.dim << 29);
        let w2 = 2u32
            | (mask << 8)
            | (1 << 12)
            | (u32::from(case.depth) << 14)
            | (7 << 17)
            | (case.lod_mode << 23);
        let mut insns: Vec<[u32; 4]> = Vec::new();
        for (base, values) in [(10u8, case.a), (20u8, case.b)] {
            for (reg, &value) in (base..).zip(values) {
                insns.push(enc_mov32i(reg, value));
            }
        }
        insns.push([pt_w0(0xB60, 0, 10), w1, w2, 0]);
        insns.push(enc_exit());
        let fs_hdr = MaxwellHeader::synthetic_fragment(&[], 0x0000_000F, false);
        let stream = build_ampere_stream(fs_hdr, &insns);
        let res = translate_ampere_to_spirv(&stream, &TranslateConfig::default())
            .unwrap_or_else(|err| panic!("{}: {err}", case.label));
        assert_spirv_val_passes(case.label, &res.spirv);

        let header = MaxwellHeader::parse(&fs_hdr).expect("fragment header");
        let prog = lower_ampere(
            &header,
            &pack_instructions(&insns),
            &TranslateConfig::default(),
        )
        .expect("lower")
        .program;
        let nodes: Vec<_> = prog.blocks.iter().flat_map(|b| b.insts.iter()).collect();
        let inst_of = |id: ValueId| nodes.iter().find(|n| n.id == id).map(|n| &n.inst);
        let value_of = |id: ValueId| match inst_of(id) {
            Some(Inst::ConstU32(value)) => Some(*value),
            Some(Inst::BitcastU32ToF32(src)) => match inst_of(*src) {
                Some(Inst::ConstU32(value)) => Some(*value),
                _ => None,
            },
            _ => None,
        };
        let signed_field = |id: ValueId| match inst_of(id) {
            Some(Inst::BitFieldExtract {
                base,
                offset,
                count,
                signed: true,
            }) => {
                let (base, first, count) =
                    (value_of(*base)?, value_of(*offset)?, value_of(*count)?);
                let top = 32 - first - count;
                Some((base << top).cast_signed() >> (32 - count))
            }
            _ => None,
        };
        let Some(Inst::SampleTex {
            coords,
            lod,
            dref,
            offset,
            ..
        }) = nodes
            .iter()
            .map(|n| &n.inst)
            .find(|i| matches!(i, Inst::SampleTex { .. }))
        else {
            panic!("{}: no SampleTex", case.label);
        };
        let got: Vec<_> = coords.iter().flatten().map(|&c| value_of(c)).collect();
        let want: Vec<_> = case.coords.iter().copied().map(Some).collect();
        assert_eq!(got, want, "{}: coordinates", case.label);
        let lod = match lod {
            TexLodMode::Bias(v) | TexLodMode::ExplicitLod(v) => value_of(*v),
            TexLodMode::Implicit => None,
        };
        assert_eq!(lod, case.lod, "{}: LOD", case.label);
        assert_eq!(dref.and_then(value_of), case.dref, "{}: dref", case.label);
        assert_eq!(
            offset.map(|v| v.and_then(signed_field)),
            case.offset,
            "{}: texel offset",
            case.label
        );
    }
}

/// Lowers a compute program to IR.
fn lower_compute(
    insns: &[[u32; 4]],
) -> Result<viberden_shader::frontend::ampere::AmpereLowerOutput, ShaderError> {
    let mut header = MaxwellHeader::parse(&MaxwellHeader::synthetic_vertex(&[], 0, &[]))?;
    header.stage = ShaderStage::Compute;
    viberden_shader::frontend::ampere::lower_ampere(
        &header,
        &pack_instructions(insns),
        &TranslateConfig::default(),
    )
}

/// Instructions of `program` in block order.
fn ir_insts(program: &IrProgram) -> Vec<&Inst> {
    program
        .blocks
        .iter()
        .flat_map(|b| b.insts.iter().map(|n| &n.inst))
        .collect()
}

#[test]
fn ampere_shading_rate_index_write_is_reported_and_keeps_the_other_outputs() {
    // 191 of the 394 vertex shaders Ocarina (0400486024DEC000) builds in its first area write
    // a[0x5c], the shading-rate table index. Refusing them removed most of the world.
    let hdr = MaxwellHeader::synthetic_vertex(&[(0, 0xF)], 0xF, &[]);
    let translate = |insns: &[[u32; 4]]| {
        translate_ampere_to_spirv(
            &build_ampere_stream(hdr, insns),
            &TranslateConfig::default(),
        )
        .expect("translate")
    };
    let with_rate = translate(&[enc_ast(255, 0x5C, 1), enc_ast(0, 0x70, 4), enc_exit()]);
    assert!(with_rate.resources.ignores_shading_rate);
    assert_spirv_val_passes("ampere_shading_rate_index", &with_rate.spirv);
    let without = translate(&[enc_ast(0, 0x70, 4), enc_exit()]);
    assert!(!without.resources.ignores_shading_rate);
    assert_eq!(
        with_rate.resources.output_attrs,
        without.resources.output_attrs
    );
}

#[test]
fn ampere_red_type_three_is_the_float_add() {
    use viberden_shader::ir::AtomicOp;
    // Game word: RED.ADD.F32.FTZ.RN [UR4], R9 (type 3). Type 5 is a 64-bit integer.
    let red = |kind: u32| [0xFF00_798E, 9, 0x0C10_E104 | (kind << 9), 0x0021_E800];
    let lower = |kind: u32| lower_compute(&[enc_uldc(4, 24, 0x00, 5), red(kind), enc_exit()]);
    let lowered = lower(3).expect("float add");
    assert!(ir_insts(&lowered.program).iter().any(|i| matches!(
        i,
        Inst::AtomicGlobalU32 {
            op: AtomicOp::F32Add,
            ..
        }
    )));
    for kind in [2, 4, 5, 6] {
        assert!(lower(kind).is_err(), "RED type {kind}");
    }
}

#[test]
fn ampere_ipa_reads_the_attribute_offset_from_a_uniform_register() {
    // Game word: IPA.PASS R39, a[UR4 + 0x84].
    let hdr =
        MaxwellHeader::synthetic_fragment(&[(0, [PixelImap::Perspective; 4])], 0x0000_000F, true);
    let ipa = [0x0427_7526, 0x0000_00FF, 0x080E_0021, 0x000E_6200];
    let insns = [enc_uldc(4, 1, 0x10, 4), ipa, enc_exit()];
    let header = MaxwellHeader::parse(&hdr).expect("fragment header");
    let program = viberden_shader::frontend::ampere::lower_ampere(
        &header,
        &pack_instructions(&insns),
        &TranslateConfig::default(),
    )
    .expect("lower")
    .program;
    let lowered = ir_insts(&program);
    let offset = lowered
        .iter()
        .find_map(|i| match i {
            Inst::LoadAttrIndexed { byte_offset, .. } => Some(*byte_offset),
            _ => None,
        })
        .expect("indexed load");
    let Some(Inst::IAdd(base, addend)) = program.get_inst(offset).map(|n| &n.inst) else {
        panic!("offset is not a sum");
    };
    assert!(matches!(
        program.get_inst(*base).map(|n| &n.inst),
        Some(Inst::LoadCbuf { .. })
    ));
    assert!(matches!(
        program.get_inst(*addend).map(|n| &n.inst),
        Some(Inst::ConstU32(0x84))
    ));
    let res = translate_ampere_to_spirv(
        &build_ampere_stream(hdr, &insns),
        &TranslateConfig::default(),
    )
    .expect("translate");
    assert_spirv_val_passes("ampere_ipa_uniform_offset", &res.spirv);
}

#[test]
fn ampere_f2ip_packs_rb_low_and_ra_high_with_the_encoded_rounding() {
    // Game word: F2IP.U8.F32.TRUNC R9, R9, R9 (mesh program). Distinct registers tell the bytes apart.
    let lower = |word2: u32, ra: u8| {
        lower_compute(&[
            enc_uldc(0, 24, 0x00, 5),
            enc_mov32i(1, 0x4120_0000), // 10.0
            enc_mov32i(2, 0x42C8_0000), // 100.0
            [pt_w0(0x243, 9, ra), 2, word2, 0],
            enc_stg_uniform(255, 9, 0, 0, 4),
            enc_exit(),
        ])
    };
    let source_of = |program: &IrProgram, mut id: ValueId| loop {
        match program.get_inst(id).map(|n| &n.inst) {
            Some(Inst::ConstF32(bits) | Inst::ConstU32(bits)) => return *bits,
            Some(
                Inst::ConvertFToU(v)
                | Inst::FMin(v, _)
                | Inst::FMax(v, _)
                | Inst::FTrunc(v)
                | Inst::BitcastU32ToF32(v)
                | Inst::Select { if_false: v, .. },
            ) => id = *v,
            other => panic!("unexpected {other:?}"),
        }
    };
    let program = lower(0x0000_C4FF, 1).expect("packed bytes").program;
    let packed = ir_insts(&program).into_iter().find_map(|i| match i {
        Inst::BitOr(low, high) => Some((*low, *high)),
        _ => None,
    });
    let (low, high) = packed.expect("two bytes");
    assert_eq!(source_of(&program, low), 0x42C8_0000);
    let Some(Inst::Shl(high, by)) = program.get_inst(high).map(|n| &n.inst) else {
        panic!("Ra is not shifted");
    };
    assert_eq!(source_of(&program, *by), 8);
    assert_eq!(source_of(&program, *high), 0x4120_0000);
    // Ra = RZ leaves the high byte clear.
    let single = lower(0x0000_C4FF, 255).expect("one byte").program;
    assert!(
        !ir_insts(&single)
            .iter()
            .any(|i| matches!(i, Inst::BitOr(..)))
    );
    // Any other form (here a signed destination) stays refused.
    assert!(lower(0x0000_C5FF, 1).is_err());
}

#[test]
fn ampere_shfl_takes_the_segment_mask_from_a_register() {
    // Game word: SHFL.UP PT, R12, R12, 0x1, RZ. RZ is the all-zero mask of the immediate form.
    let translate = |shfl: [u32; 4]| {
        let code = pack_instructions(&[
            enc_uldc(0, 24, 0x00, 5),
            enc_s2r(12, 33),
            enc_mov32i(3, 0x0F07),
            shfl,
            enc_stg_uniform(255, 12, 0, 0, 4),
            enc_exit(),
        ]);
        translate_ampere_compute_to_spirv(&code, 256, &TranslateConfig::default())
    };
    let from_register = translate([0x130C_7989, 0x0420_0000, 0x000E_00FF, 0]).expect("0x989");
    assert_spirv_val_passes("ampere_shfl_register_mask", &from_register.spirv);
    let program = |shfl: [u32; 4]| {
        lower_compute(&[enc_mov32i(3, 0x0F07), shfl, enc_exit()])
            .expect("lower")
            .program
    };
    // Segment 0xF and clamp 0x7 & !0xF == 0, computed from the register.
    let masked = program([0x130C_7989, 0x0420_0000, 0x000E_0003, 0]);
    let insts = ir_insts(&masked);
    assert!(insts.iter().any(|i| matches!(i, Inst::ShrU(mask, _)
        if matches!(masked.get_inst(*mask).map(|n| &n.inst), Some(Inst::ConstU32(0x0F07))))));
    assert!(insts.iter().any(|i| matches!(
        i,
        Inst::SubgroupShuffle {
            mode: viberden_shader::ir::ShuffleMode::Up,
            ..
        }
    )));
}

#[test]
fn ampere_tld4_ptp_gives_every_gathered_texel_its_own_offset() {
    // Game word: TLD4.R.PTP R13:R12, R10, R0, 0x0 (2D), with offsets in R0:R1.
    let gather = [0x0A0C_7B63, 0x3000_3000, 0x001E_AF0D, 0x000F_C200];
    let insns = |offsets: [u32; 2]| {
        [
            enc_mov32i(10, 0x3F00_0000),
            enc_mov32i(11, 0x3E80_0000),
            enc_mov32i(0, offsets[0]),
            enc_mov32i(1, offsets[1]),
            gather,
            enc_exit(),
        ]
    };
    let program = lower_compute(&insns([0x0102_3F00, 0x203F_1F01]))
        .expect("lower")
        .program;
    let found = ir_insts(&program).into_iter().find_map(|i| match i {
        Inst::GatherTexPtp { ptp_offsets, .. } => Some(*ptp_offsets),
        _ => None,
    });
    assert_eq!(found, Some([[0, -1], [2, 1], [1, 31], [-1, -32]]));
}

#[test]
fn ampere_tld4_refuses_an_empty_mask_and_the_reserved_offset_mode() {
    let gather = |mask: u32, offset_mode: u32| {
        let ctl = 0x001E_000D | (mask << 8) | (offset_mode << 12);
        lower_compute(&[[0x0A0C_7B63, 0x3000_3000, ctl, 0x000F_C200], enc_exit()])
    };
    assert!(gather(0xF, 0).is_ok());
    for (mask, offset_mode) in [(0, 0), (0xF, 3)] {
        assert!(
            matches!(
                gather(mask, offset_mode),
                Err(ShaderError::UnsupportedFeature { detail, .. })
                    if detail.contains("mask or offset mode")
            ),
            "mask {mask:#x}, offset mode {offset_mode}"
        );
    }
}

#[test]
fn ampere_shfl_splits_the_immediate_mask_into_segment_and_clamp() {
    // SHFL.IDX PT, R12, R12, 0x1, mask: segment 0x12 in bits 8..=12, clamp 0x0F in bits 0..=4.
    let shfl = [0x130C_7F89, 0x0032_0F00, 0x000E_0000, 0];
    let program = lower_compute(&[shfl, enc_exit()]).expect("lower").program;
    let constant = |id: &viberden_shader::ir::ValueId| match program.get_inst(*id).map(|n| &n.inst)
    {
        Some(Inst::ConstU32(v)) => Some(*v),
        _ => None,
    };
    let (mut ands, mut ors) = (Vec::new(), Vec::new());
    for inst in ir_insts(&program) {
        match inst {
            Inst::BitAnd(_, rhs) => ands.extend(constant(rhs)),
            Inst::BitOr(_, rhs) => ors.extend(constant(rhs)),
            _ => {}
        }
    }
    assert!(ands.contains(&0x12), "segment of the lane: {ands:x?}");
    assert!(ands.contains(&!0x12), "requested lane: {ands:x?}");
    assert_eq!(ors, [0x0D], "last lane of the segment");
}

#[test]
fn threads_that_leave_a_region_early_vote_with_the_others() {
    const fn enc_break(barrier: u8, pred: u8) -> [u32; 4] {
        [w0(0x942, pred, false, barrier & 0xF, 0), 0, 7 << 23, 0]
    }
    // VOTE.ANY R4, PT, P0
    let vote = [pt_w0(0x806, 4, 0), 0, (1 << 8) | (7 << 17), 0];
    let insns = [
        enc_ald(0, 0x80, 1),
        enc_isetp_imm(0, 0, 5, 1, false),
        // 2: BSSY B0 -> 11
        enc_bssy(0, 8 * 16),
        // 3: BSSY B1 -> 8
        enc_bssy(1, 4 * 16),
        // 4: threads that fail go straight to where all of them meet
        enc_break(1, 0),
        enc_bra(4 * 16, 0, false),
        enc_mov32i(2, 7),
        // 7: the others leave B1 first
        enc_bsync(1),
        enc_mov32i(3, 9),
        enc_nop(),
        // 10: everybody
        enc_bsync(0),
        vote,
        enc_ast(4, 0x80, 1),
        enc_exit(),
    ];
    let bytes = MaxwellHeader::synthetic_vertex(&[(0, 0xF)], 0xF, &[(0, 0x1)]);
    let header = MaxwellHeader::parse(&bytes).expect("header");
    let program = viberden_shader::frontend::ampere::lower_ampere(
        &header,
        &pack_instructions(&insns),
        &TranslateConfig::default(),
    )
    .expect("lower")
    .program;
    let votes = ir_insts(&program)
        .iter()
        .filter(|i| matches!(i, Inst::SubgroupBallot { .. }))
        .count();
    assert_eq!(votes, 1, "each copy of the vote counts only some threads");
}

/// The barrier `B1` is used again after a region of `B0` that had a `B1` of its own inside. Nobody
/// waits on `B0` any more when the threads meet, whether they left its region by a jump or not.
#[test]
fn a_barrier_number_used_again_keeps_no_other_barrier_alive() {
    const fn enc_break(barrier: u8, pred: u8) -> [u32; 4] {
        [w0(0x942, pred, false, barrier & 0xF, 0), 0, 7 << 23, 0]
    }
    // VOTE.ANY R4, PT, P0
    let vote = [pt_w0(0x806, 4, 0), 0, (1 << 8) | (7 << 17), 0];
    let insns = [
        enc_ald(0, 0x80, 1),
        enc_isetp_imm(0, 0, 5, 1, false),
        // 2: BSSY B0 -> 6, with BSSY B1 -> 5 inside
        enc_bssy(0, 3 * 16),
        enc_bssy(1, 16),
        enc_bsync(1),
        enc_bsync(0),
        // 6: BSSY B1 -> 14, with BSSY B0 -> 12 inside
        enc_bssy(1, 7 * 16),
        enc_bssy(0, 4 * 16),
        // 8: threads that pass leave both for 13
        enc_break(0, 0),
        enc_bra(3 * 16, 0, false),
        enc_mov32i(2, 7),
        enc_bsync(0),
        enc_mov32i(3, 9),
        // 13: everybody
        enc_bsync(1),
        vote,
        // 15: BSSY B1 -> 17
        enc_bssy(1, 16),
        enc_bsync(1),
        enc_ast(4, 0x80, 1),
        enc_exit(),
    ];
    let bytes = MaxwellHeader::synthetic_vertex(&[(0, 0xF)], 0xF, &[(0, 0x1)]);
    let header = MaxwellHeader::parse(&bytes).expect("header");
    let program = viberden_shader::frontend::ampere::lower_ampere(
        &header,
        &pack_instructions(&insns),
        &TranslateConfig::default(),
    )
    .expect("lower")
    .program;
    let votes = ir_insts(&program)
        .iter()
        .filter(|i| matches!(i, Inst::SubgroupBallot { .. }))
        .count();
    assert_eq!(votes, 1, "each copy of the vote counts only some threads");
}

#[test]
fn ampere_uvote_writes_the_ballot_to_a_uniform_register() {
    // UVOTE.ANY UPT, UR4, UPT, then the uniform register is stored.
    let uvote = [0x0004_7886, 0, 0x038E_0100, 0];
    let program = lower_compute(&[
        enc_uldc(8, 24, 0x00, 5),
        uvote,
        // MOV R12, UR4.
        [0x000C_7C02, 4, 0x0800_0F00, 0],
        enc_stg_uniform(255, 12, 8, 0, 4),
        enc_exit(),
    ])
    .expect("lower")
    .program;
    let stored = ir_insts(&program).into_iter().find_map(|i| match i {
        Inst::StoreGlobalU32 { value, .. } => Some(*value),
        _ => None,
    });
    let stored = stored.expect("store");
    assert!(matches!(
        program.get_inst(stored).map(|n| &n.inst),
        Some(Inst::SubgroupBallot { .. })
    ));
}

#[test]
fn ampere_ipa_without_an_offset_register_reads_a_fixed_attribute() {
    let hdr =
        MaxwellHeader::synthetic_fragment(&[(0, [PixelImap::Perspective; 4])], 0x0000_000F, true);
    let header = MaxwellHeader::parse(&hdr).expect("fragment header");
    let indexed = |offset_reg: u32| {
        let ipa = [0xFF27_7326, offset_reg, 0x080E_0021, 0x000E_6200];
        let program = viberden_shader::frontend::ampere::lower_ampere(
            &header,
            &pack_instructions(&[ipa, enc_exit()]),
            &TranslateConfig::default(),
        )
        .expect("lower")
        .program;
        ir_insts(&program)
            .iter()
            .any(|i| matches!(i, Inst::LoadAttrIndexed { .. }))
    };
    assert!(!indexed(0xFF), "RZ is no offset");
    assert!(indexed(5));
}

#[test]
fn ampere_red_finds_the_buffer_from_the_high_word_of_a_uniform_pair() {
    // UR4 is not a plain cbuf word any more, UR5 still is the pointer's high word c[0][0x1c].
    let red = |pair: u32| [0xFF00_798E, 9, 0x0C10_E604 | (pair << 8), 0x0021_E800];
    let lower = |pair: u32| lower_compute(&[enc_uldc(5, 0, 0x1C, 4), red(pair), enc_exit()]);
    let lowered = lower(1).expect("64-bit address");
    assert!(ir_insts(&lowered.program).iter().any(|i| matches!(
        i,
        Inst::AtomicGlobalU32 {
            cbuf_byte_offset: 0x18,
            ..
        }
    )));
    assert!(lower(0).is_err(), "a 32-bit address has no high word");
}

const fn enc_ldc64(dst: u8, offset_reg: u8, bank: u32, byte_off: u32) -> [u32; 4] {
    let [a, b, _, d] = enc_ldc(dst, offset_reg, bank, byte_off);
    [a, b, 5 << 9, d]
}

/// `insn` under the guard `P<pred>`.
const fn under(pred: u8, insn: [u32; 4]) -> [u32; 4] {
    let [a, b, c, d] = insn;
    [(a & !0xF000) | ((pred as u32) << 12), b, c, d]
}

/// `MOV Rdst, Rsrc`.
const fn enc_mov_reg(dst: u8, src: u8) -> [u32; 4] {
    [pt_w0(0x202, dst, 0), src as u32, 0xF << 8, 0]
}

const fn ldg(dst: u8, addr_reg: u8, offset24: i32, mem_type: u8) -> [u32; 4] {
    enc_ldg_desc_pred(7, false, dst, addr_reg, 4, offset24, mem_type)
}

fn ssbo_locations(result: &viberden_shader::TranslateResult) -> Vec<(u32, u32, bool)> {
    let ssbos = result.resources.ssbos.iter();
    ssbos
        .map(|s| (s.cbuf_binding, s.cbuf_byte_offset, s.writable))
        .collect()
}

/// `(set binding, element, constant buffer offset, writable)` of each buffer.
fn array_elements(result: &viberden_shader::TranslateResult) -> Vec<(u32, u32, u32, bool)> {
    let ssbos = result.resources.ssbos.iter();
    ssbos
        .map(|s| {
            let (binding, element) = split_array_binding(s.binding);
            (binding, element, s.cbuf_byte_offset, s.writable)
        })
        .collect()
}

fn descriptor_indexing_config() -> TranslateConfig {
    TranslateConfig {
        device_caps: DeviceCaps {
            supports_descriptor_indexing: true,
            ..DeviceCaps::default()
        },
        ..TranslateConfig::default()
    }
}

#[test]
fn ampere_pointer_survives_copies_under_other_predicates() {
    // Mesh programs of Ocarina (0400486024DEC000) compute a pointer under P0, copy it under P2 and
    // read through it under P3, all the same condition. The register may hold the high word of
    // another address before that.
    let insns = [
        enc_ldc64(2, 255, 0, 0x780),
        enc_mov_reg(6, 3),
        under(0, enc_ldc64(2, 255, 0, 0x788)),
        under(1, enc_mov_reg(6, 2)),
        under(1, enc_mov_reg(7, 3)),
        under(2, ldg(8, 6, 0x54, 4)),
        enc_exit(),
    ];
    let guarded_only = [&insns[2..]].concat();
    let result = translate_ampere_compute_to_spirv(
        &pack_instructions(&guarded_only),
        0,
        &TranslateConfig::default(),
    )
    .expect("translate");
    assert_eq!(ssbo_locations(&result), [(0, 0x788, false)]);

    let after_high_word = [
        enc_ldc64(2, 255, 0, 0x788),
        enc_mov_reg(6, 3),
        under(1, enc_mov_reg(6, 2)),
        under(1, enc_mov_reg(7, 3)),
        under(2, ldg(8, 6, 0x54, 4)),
        enc_exit(),
    ];
    let result = translate_ampere_compute_to_spirv(
        &pack_instructions(&after_high_word),
        0,
        &TranslateConfig::default(),
    )
    .expect("translate");
    assert_eq!(ssbo_locations(&result), [(0, 0x788, false)]);
}

#[test]
fn ampere_pointer_array_is_an_array_of_descriptors() {
    // R12 = index * 16; c[4][R12 + 0x80] leads to a table whose entry at 8 is a pointer. The
    // pointer is used in a later block, and the element has to reach it.
    let insns = [
        enc_ldc(3, 255, 0, 0x10),
        enc_shf_l_imm(12, 3, 4, 255, false),
        enc_bra(16, 0, false),
        enc_nop(),
        enc_ldc64(4, 12, 4, 0x80),
        enc_bra(16, 0, false),
        enc_nop(),
        ldg(6, 4, 8, 5),
        ldg(8, 6, 4, 6),
        enc_stg_desc_pred(7, false, 6, 8, 4, 0x40, 4),
        enc_exit(),
    ];
    let code = pack_instructions(&insns);
    let config = descriptor_indexing_config();
    let result = translate_ampere_compute_to_spirv(&code, 0, &config).expect("translate");
    assert_spirv_val_passes("ampere_pointer_array", &result.spirv);
    let elements = (0..16).map(|i| (i, 0x80 + i * 16));
    let expected: Vec<_> = elements
        .clone()
        .map(|(i, at)| {
            (
                ssbo_descriptor_binding(ShaderStage::Compute, 0),
                i,
                at,
                false,
            )
        })
        .chain(elements.map(|(i, at)| {
            let entry = pack_table_entry(at, 8).expect("entry");
            let binding = ssbo_descriptor_binding(ShaderStage::Compute, 16);
            (binding, i, entry, true)
        }))
        .collect();
    assert_eq!(array_elements(&result), expected);
    let refused = translate_ampere_compute_to_spirv(&code, 0, &TranslateConfig::default());
    assert!(refused.is_err());
}

/// The opposite of the guard `P<pred>`, for [`under`].
const fn not(pred: u8) -> u8 {
    pred | 8
}

/// Constant buffer offsets of the pointers that the program only reads through.
fn read_only_offsets(result: &viberden_shader::TranslateResult) -> Vec<u32> {
    let read_only = array_elements(result).into_iter().filter(|e| !e.3);
    read_only.map(|(_, _, at, _)| at).collect()
}

#[test]
fn ampere_pointer_chosen_by_a_condition_binds_both_buffers() {
    // R4 = P0 ? c[4][0x80] : c[4][0xB0], also through a copy, and with the condition of the second
    // write in another predicate.
    let choose = [
        enc_ldc(3, 255, 0, 0x10),
        enc_isetp_imm(0, 3, 0, 2, false),
        under(0, enc_ldc64(4, 255, 4, 0x80)),
        under(not(0), enc_ldc64(4, 255, 4, 0xB0)),
    ];
    let read = |pointer: u8| {
        [
            ldg(6, pointer, 8, 4),
            enc_ldc64(8, 255, 0, 0x780),
            enc_stg_desc_pred(7, false, 8, 6, 4, 0, 4),
            enc_exit(),
        ]
    };
    let copy = [enc_mov_reg(10, 4), enc_mov_reg(11, 5)];
    for (label, insns) in [
        ("ampere_pointer_select", [&choose[..], &read(4)].concat()),
        (
            "ampere_pointer_select_copy",
            [&choose[..], &copy, &read(10)].concat(),
        ),
    ] {
        let code = pack_instructions(&insns);
        let config = descriptor_indexing_config();
        let result = translate_ampere_compute_to_spirv(&code, 0, &config).expect(label);
        assert_spirv_val_passes(label, &result.spirv);
        // The program keeps its own addresses in bank 4, those of the driver are in bank 0.
        let ssbos = &result.resources.ssbos;
        assert!(
            ssbos
                .iter()
                .all(|s| s.size_follows == (s.cbuf_binding == 0))
        );
        // Those two and nothing else of the constant buffer.
        assert_eq!(read_only_offsets(&result), [0x80, 0xB0], "{label}");
    }

    // Without the second write the register may hold anything: only one buffer is known.
    let one = [&choose[..3], &under_all(0, &read(4))[..]].concat();
    let config = descriptor_indexing_config();
    let result = translate_ampere_compute_to_spirv(&pack_instructions(&one), 0, &config)
        .expect("one pointer");
    assert_eq!(
        ssbo_locations(&result),
        [(0, 0x780, true), (4, 0x80, false)]
    );
}

#[test]
fn ampere_a_kernel_takes_addresses_without_a_size() {
    let sized = |first: [u32; 4]| {
        let insns = [
            first,
            enc_ldc64(4, 255, 0, 0x180),
            enc_stg_desc_pred(7, false, 4, 1, 4, 0, 4),
            enc_exit(),
        ];
        let config = TranslateConfig::default();
        let result = translate_ampere_compute_to_spirv(&pack_instructions(&insns), 0, &config)
            .expect("translate");
        assert_eq!(ssbo_locations(&result), [(0, 0x180, true)]);
        result.resources.ssbos[0].size_follows
    };
    assert!(sized(enc_ldc(1, 255, 0, 0x20)));
    // Its stack pointer.
    assert!(!sized(enc_ldc(1, 255, 0, 0x28)));
}

fn under_all(pred: u8, insns: &[[u32; 4]]) -> Vec<[u32; 4]> {
    insns.iter().map(|&insn| under(pred, insn)).collect()
}

#[test]
fn ampere_r2ur_writes_only_when_a_lane_runs_it() {
    let lower = |guard: u8| {
        let insns = [
            enc_ldc(3, 255, 0, 0x10),
            enc_isetp_imm(0, 3, 0, 2, false),
            under(guard, enc_r2ur(4, 3)),
            enc_exit(),
        ];
        lower_compute(&insns).expect("lower").program
    };
    let kept = |program: &IrProgram| {
        ir_insts(program)
            .into_iter()
            .filter(|inst| match inst {
                Inst::Select { cond, .. } => matches!(
                    program.get_inst(*cond).map(|node| &node.inst),
                    Some(Inst::CmpU32 { op: CmpOp::Ne, lhs, .. }) if matches!(
                        program.get_inst(*lhs).map(|node| &node.inst),
                        Some(Inst::SubgroupBallot { .. })
                    )
                ),
                _ => false,
            })
            .count()
    };
    assert_eq!(kept(&lower(7)), 0);
    assert_eq!(kept(&lower(0)), 1);
}

#[test]
fn ampere_buffer_loads_need_no_branch_with_robust_access() {
    const OP_SELECTION_MERGE: u32 = 247;
    let insns = [
        enc_ldc(3, 255, 0, 0x10),
        enc_ldc64(4, 255, 0, 0x780),
        ldg(6, 4, 8, 4),
        ldg(7, 4, 0x20, 4),
        enc_ldc64(8, 255, 0, 0x790),
        enc_stg_desc_pred(7, false, 8, 6, 4, 0, 4),
        enc_stg_desc_pred(7, false, 8, 7, 4, 4, 4),
        enc_exit(),
    ];
    let branches = |supports_robust_buffer_access2: bool| {
        let config = TranslateConfig {
            device_caps: DeviceCaps {
                supports_robust_buffer_access2,
                ..DeviceCaps::default()
            },
            ..TranslateConfig::default()
        };
        let result = translate_ampere_compute_to_spirv(&pack_instructions(&insns), 0, &config)
            .expect("translate");
        assert_spirv_val_passes("ampere_robust_loads", &result.spirv);
        let mut words = &result.spirv[5..];
        let mut found = 0;
        while let Some(&word) = words.first() {
            found += usize::from(word & 0xFFFF == OP_SELECTION_MERGE);
            words = &words[(word >> 16) as usize..];
        }
        found
    };
    // The stores keep their guard.
    assert_eq!(branches(true), 2);
    assert_eq!(branches(false), 4);
}

#[test]
fn ampere_pointer_arrays_that_overlap_share_their_descriptors() {
    // c[6][R12 + 0x18], c[6][R12 + 0x18 + 3 * 48] and c[6][R12 + 0x20], with R12 = index * 48. The
    // last one is another field of the same records, so it shares nothing.
    let insns = [
        enc_ldc(3, 255, 0, 0x10),
        enc_imad_imm(12, 3, 48),
        enc_ldc64(4, 12, 6, 0x18),
        enc_ldc64(6, 12, 6, 0x18 + 3 * 48),
        enc_ldc64(8, 12, 6, 0x20),
        ldg(10, 4, 0, 4),
        enc_stg_desc_pred(7, false, 6, 10, 4, 0, 4),
        ldg(11, 8, 0, 4),
        enc_stg_desc_pred(7, false, 6, 11, 4, 4, 4),
        enc_exit(),
    ];
    let code = pack_instructions(&insns);
    let config = descriptor_indexing_config();
    let result = translate_ampere_compute_to_spirv(&code, 0, &config).expect("translate");
    assert_spirv_val_passes("ampere_pointer_arrays_that_overlap", &result.spirv);
    let expected: Vec<_> = (0..19)
        .map(|i| {
            (
                ssbo_descriptor_binding(ShaderStage::Compute, 0),
                i,
                0x18 + i * 48,
                true,
            )
        })
        .chain((0..16).map(|i| {
            let binding = ssbo_descriptor_binding(ShaderStage::Compute, 19);
            (binding, i, 0x20 + i * 48, false)
        }))
        .collect();
    assert_eq!(array_elements(&result), expected);
}

#[test]
fn ampere_pointer_array_access_keeps_its_element() {
    let lowered = lower_compute(&[
        enc_ldc(3, 255, 0, 0x10),
        enc_imad_imm(12, 3, 48),
        enc_ldc64(4, 12, 6, 0x18),
        ldg(6, 4, 0x20, 4),
        enc_exit(),
    ])
    .expect("lower");
    let program = &lowered.program;
    let inst = |v: ValueId| program.get_inst(v).map(|n| &n.inst);
    let accesses: Vec<_> = ir_insts(program)
        .into_iter()
        .filter_map(|i| match *i {
            Inst::LoadGlobalU32 {
                cbuf_binding,
                cbuf_byte_offset,
                byte_offset,
                ..
            } => Some((cbuf_binding, cbuf_byte_offset, byte_offset)),
            _ => None,
        })
        .collect();
    let array = PointerArray {
        first: 0x18,
        stride: 48,
        entry: None,
    };
    let [(6, location, offset)] = accesses[..] else {
        panic!("{accesses:?}");
    };
    assert_eq!(PointerArray::unpack(location), Some(array));
    let Some(&Inst::ElementOffset {
        element,
        byte_offset,
    }) = inst(offset)
    else {
        panic!("the access does not say which element it is for");
    };
    // The element is the offset that the pointer was read at.
    let pointer_words = ir_insts(program).into_iter().filter(
        |i| matches!(i, Inst::LoadCbufDynamic { byte_offset, .. } if *byte_offset == element),
    );
    assert_eq!(pointer_words.count(), 1);
    // The offset counts from the start of the binding: address - (pointer & -align).
    let Some(&Inst::ISub(_, start)) = inst(byte_offset) else {
        panic!("offset is not measured from a start");
    };
    let Some(&Inst::BitAnd(_, mask)) = inst(start) else {
        panic!("start is not aligned down");
    };
    assert_eq!(inst(mask), Some(&Inst::ConstU32(!15)));
}

#[test]
fn ampere_sured_is_an_atomic_without_a_result() {
    // Game word: SURED.D.2D.OR.U32 c[0][0x210], R4, R0. The bits of the destination are zero.
    let insns = [
        enc_mov32i(0, 0x1234),
        [0x0400_759F, 0x6000_8400, 0x0310_E000, 0x0001_E200],
        enc_sts_typed(255, 0, 0, 4),
        enc_exit(),
    ];
    let program = lower_compute(&insns).expect("lower").program;
    let lowered = ir_insts(&program);
    assert!(lowered.iter().any(|i| matches!(
        i,
        Inst::ImageAtomicU32 {
            op: AtomicOp::Or,
            ..
        }
    )));
    let stored = lowered.iter().find_map(|i| match i {
        Inst::StoreSharedU32 { value, .. } => program.get_inst(*value).map(|n| &n.inst),
        _ => None,
    });
    assert_eq!(stored, Some(&Inst::ConstU32(0x1234)));
}

#[test]
fn ampere_tld4_ptp_with_run_time_offsets_gathers_once_per_texel() {
    let insns = [
        enc_mov32i(10, 0x3F00_0000),
        enc_mov32i(11, 0x3E80_0000),
        enc_ldc(0, 255, 3, 0x20),
        enc_ldc(1, 255, 3, 0x24),
        [0x0A0C_7B63, 0x3000_3000, 0x001E_AF0D, 0x000F_C200],
        enc_exit(),
    ];
    let program = lower_compute(&insns).expect("lower").program;
    let constant = |v: ValueId| match program.get_inst(v).map(|n| &n.inst) {
        Some(&Inst::ConstU32(c)) => Some(c),
        _ => None,
    };
    let field = |v: Option<ValueId>| match program.get_inst(v?).map(|n| &n.inst)? {
        &Inst::BitFieldExtract {
            base,
            offset,
            count,
            signed: true,
        } => {
            let Some(&Inst::LoadCbuf { byte_offset, .. }) = program.get_inst(base).map(|n| &n.inst)
            else {
                return None;
            };
            Some((byte_offset, constant(offset)?, constant(count)?))
        }
        _ => None,
    };
    let mut gathers = Vec::new();
    for node in program.blocks.iter().flat_map(|b| &b.insts) {
        if let Inst::GatherTex { offset, .. } = &node.inst {
            let texel = ir_insts(&program).into_iter().find_map(|i| match i {
                Inst::Vec4ExtractF32 { vec, component } if *vec == node.id => Some(*component),
                _ => None,
            });
            gathers.push((field(offset[0]), field(offset[1]), texel));
        }
    }
    let expected = [(0x20, 0), (0x20, 16), (0x24, 0), (0x24, 16)].map(|(word, bit)| {
        let axis = |bit| Some((word, bit, 6));
        (axis(bit), axis(bit + 8), Some(3))
    });
    assert_eq!(gathers, expected);
}

/// A result of a texture instruction as the shader sees it: which component of which sample.
#[derive(Debug, PartialEq, Eq)]
enum TexResult {
    /// Not written by the instruction.
    Untouched(u32),
    /// `(sample, component)`, the samples counted in program order.
    Full((usize, u8)),
    /// Two results in one register, the low half first.
    Halves((usize, u8), (usize, u8)),
}

/// What `R12..R16` hold after `insn`, having held their own numbers.
#[expect(
    clippy::expect_used,
    clippy::panic,
    reason = "a program that does not decode as written fails the test"
)]
fn texture_results(setup: &[[u32; 4]], insn: [u32; 4]) -> Vec<TexResult> {
    let mut insns = setup.to_vec();
    insns.extend((12..16).map(|r| enc_mov32i(r, u32::from(r))));
    insns.push(insn);
    insns.extend((12..16).map(|r| enc_sts(255, r, u32::from(r) * 4)));
    insns.push(enc_exit());
    let program = lower_compute(&insns).expect("lower").program;
    let value_of = |v: ValueId| program.get_inst(v).map(|n| &n.inst);
    let samples: Vec<ValueId> = program
        .blocks
        .iter()
        .flat_map(|b| &b.insts)
        .filter(|n| {
            matches!(
                n.inst,
                Inst::GatherTex { .. } | Inst::GatherTexPtp { .. } | Inst::SampleTexGrad { .. }
            )
        })
        .map(|n| n.id)
        .collect();
    let component = |v: ValueId| match value_of(v) {
        Some(Inst::Vec4ExtractF32 { vec, component }) => {
            let sample = samples.iter().position(|s| s == vec).expect("a sample");
            (sample, *component)
        }
        other => panic!("not a component of a sample: {other:?}"),
    };
    ir_insts(&program)
        .into_iter()
        .filter_map(|i| match i {
            Inst::StoreSharedU32 { value, .. } => Some(match value_of(*value) {
                Some(&Inst::ConstU32(untouched)) => TexResult::Untouched(untouched),
                Some(&Inst::BitcastF32ToU32(full)) => TexResult::Full(component(full)),
                Some(&Inst::PackHalf2x16(low, high)) => {
                    TexResult::Halves(component(low), component(high))
                }
                other => panic!("unexpected value {other:?}"),
            }),
            _ => None,
        })
        .collect()
}

#[test]
fn ampere_gather_and_gradient_samples_write_two_half_results_per_register() {
    use TexResult::{Full, Halves, Untouched};
    const F16: u32 = 1 << 15;
    const PTP: u32 = 2 << 12;
    let with = |op: u32, second: u8, modifiers: u32| {
        // Coordinates in R10:R11, offsets or derivatives from R0, all four components.
        let w2 = u32::from(second) | (0xF << 8) | modifiers;
        [0x0A0C_7000 | op, 0x3000_3000, w2, 0x000F_C200]
    };
    let constant = [enc_mov32i(0, 0x0102_3F00), enc_mov32i(1, 0x203F_1F01)];
    let run_time = [enc_ldc(0, 255, 3, 0x20), enc_ldc(1, 255, 3, 0x24)];
    for (name, setup, op, modifiers, texels) in [
        (
            "TLD4",
            &constant,
            0xB63,
            0,
            [(0, 0), (0, 1), (0, 2), (0, 3)],
        ),
        (
            "PTP",
            &constant,
            0xB63,
            PTP,
            [(0, 0), (0, 1), (0, 2), (0, 3)],
        ),
        // One gather per texel, each giving its last component.
        (
            "run-time PTP",
            &run_time,
            0xB63,
            PTP,
            [(0, 3), (1, 3), (2, 3), (3, 3)],
        ),
        ("TXD", &constant, 0xB6C, 0, [(0, 0), (0, 1), (0, 2), (0, 3)]),
    ] {
        let [a, b, c, d] = texels;
        assert_eq!(
            texture_results(setup, with(op, 14, modifiers)),
            [Full(a), Full(b), Full(c), Full(d)],
            "{name}"
        );
        assert_eq!(
            texture_results(setup, with(op, 13, modifiers | F16)),
            [Halves(a, b), Halves(c, d), Untouched(14), Untouched(15)],
            "{name}.F16"
        );
        // The second register discarded.
        assert_eq!(
            texture_results(setup, with(op, 255, modifiers | F16)),
            [Halves(a, b), Untouched(13), Untouched(14), Untouched(15)],
            "{name}.F16 RZ"
        );
    }
}

/// `ISBEWR.O{.MAP | .ATTR}.32 [addr_reg + offset], data`.
const fn enc_isbewr(addr_reg: u8, data: u8, offset: u32, attributes: bool) -> [u32; 4] {
    let region = if attributes { 3 << 12 } else { 0 };
    let w2 = (1 << 11) | region | (1 << 15);
    [
        pt_w0(0x927, 0, addr_reg),
        data as u32 | (offset << 8),
        w2,
        0,
    ]
}

/// `ISBERD.ATTR.32 dst, [offset]` of the region a task hands to the mesh.
const fn enc_isberd(dst: u8, offset: u32) -> [u32; 4] {
    [pt_w0(0x923, dst, 255), offset << 8, 7 << 11, 0]
}

#[test]
fn ampere_task_and_mesh_programs_validate_with_spirv_val() {
    // Position (0..4) and generic 0.xy per vertex, 64 vertices and 126 triangles at most.
    let header = MaxwellHeader::synthetic_vertex(&[], 0xF, &[(0, 0x3)]);
    let state = |stage| MeshProgramState {
        stage,
        shader_a: 4 | 64 << 4 | 126 << 13,
        shader_b: 32 << 20,
        init: 32 | 16 << 12 | 16 << 22,
        consumer_generics: 1,
        consumer_primitive_id: false,
        primitive_header: [0; MAXWELL_HEADER_BYTES],
    };
    let mesh = [
        enc_isberd(2, 8),
        enc_isbewr(255, 2, 0, true),
        enc_isbewr(255, 2, 0, false),
        enc_exit(),
    ];
    let task = [
        enc_mov32i(3, 5),
        enc_isbewr(255, 3, 4, true),
        enc_isbewr(255, 3, 8, true),
        enc_exit(),
    ];
    let config = TranslateConfig {
        device_caps: DeviceCaps {
            supports_mesh_shader: true,
            ..DeviceCaps::default()
        },
        ..TranslateConfig::default()
    };
    for (stage, insns) in [(ShaderStage::Mesh, mesh), (ShaderStage::Task, task)] {
        let program = build_ampere_stream(header, &insns);
        let program = attach_mesh_state(&program, &state(stage)).expect("attach");
        let result = translate_ampere_to_spirv(&program, &config).expect("translate");
        assert_eq!(result.stage, stage);
        assert_spirv_val_passes("ampere_task_and_mesh", &result.spirv);
        // Without the extension there is no other way to run it.
        assert!(translate_ampere_to_spirv(&program, &TranslateConfig::default()).is_err());
    }
}
